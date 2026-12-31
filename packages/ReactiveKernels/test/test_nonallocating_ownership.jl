using ReactiveKernels
using MutatingFunctions
import Enzyme
using LinearAlgebra: Hermitian, Symmetric, cholesky, PosDefException
using Test
using ReactiveKernels: plate, scan

# Cache ownership and result typing of `prepare_nonallocating`: a cache slot is
# a write destination only for storage the kernel owns, a declared plate output
# fixes the buffer's element type, and exemplar arguments type the program from
# the runtime argument types.

function ownership_allocations(k, args)
    k(args...)
    k(args...)
    @allocated k(args...)
end

# A lazy observation domain whose representation depends on the plan type: a
# range for one, row slices of a stored index matrix for the other.
struct RangeIndexPlan
    n::Int
    shifts::Vector{Int}
end
struct RowIndexPlan
    rows::Matrix{Int}
end
ownership_domain(p::RangeIndexPlan) = 1:p.n
ownership_domain(p::RowIndexPlan) = eachrow(p.rows)
ownership_lag(t, p::RangeIndexPlan, j) = t - p.shifts[j]
ownership_lag(row, ::RowIndexPlan, j) = row[j]

const LAZY_DOMAIN = @kernel lazy_domain(plan, w::Vector{Float64},
                                        u::Vector{Float64}) = begin
    observations = ownership_domain(plan)
    y::Vector{Float64} = plate(observations) do t
        sum(w[j] * get(u, ownership_lag(t, plan, j), 0.0) for j in eachindex(w);
            init = 0.0)
    end
    odd::Vector{Float64} = y[1:2:end]
    even = y[2:2:end]
    trajectory::AbstractVector{Float64} = scan(even; init = 0.0,
                                               include_init = true) do c, v
        next = 0.5 * c + v
        (next, next)
    end
    return odd, trajectory
end

const FIELD_SCALE = @kernel field_scale(sched, factor::Float64) = begin
    xs = sched.xs
    ys::Vector{Float64} = xs .* factor
    total::Float64 = sum(ys)
end

const TYPED_FIELD = @kernel typed_field(
        sched::NamedTuple{(:xs,),Tuple{Vector{Float64}}}) = begin
    xs = sched.xs
    total::Float64 = sum(xs)
end

const ROW_COUNT = @kernel row_count(plan) = begin
    rows = ownership_domain(plan)
    n = length(rows)
end

@traceable function ownership_withrow(A, i, v)
    B = copy(A)
    for j in eachindex(v)
        B[i + 1, j] = v[j]
    end
    B
end

const PUT_ROW = @kernel ownership_putrow(A, i, v) = begin
    result = ownership_withrow(A, i, v)
end

# A lower-triangular factor built from a fresh `zeros` array by one loop over
# packed entries: scalar locals carry the entry's position and a running
# product, a branch moves to the next column, and integer powers and `sqrt`
# compute each entry. Its diagonal starts from `ones` the same way, with a
# temporary local to the loop and `+=`-style updates.
@traceable function ownership_running_factor(z, K, P)
    out = zeros(Float64, K, K)
    out[1, 1] = 1.0
    i, j, w = 1, 2, 1.0
    for p in 1:P
        out[j, i] = z[p] * w
        w = w * sqrt(1 - z[p]^2)
        if i + 1 < j
            i = i + 1
        else
            out[j, j] = w
            i, j, w = 1, j + 1, 1.0
        end
    end
    out
end

@traceable function ownership_running_diagonal(z, K, P)
    out = ones(K)
    i, j, d = 1, 2, 1.0
    for p in 1:P
        t = sqrt(1 - z[p]^2)
        d *= t
        if i + 1 < j
            i += 1
        else
            out[j] = d
            i, j, d = 1, j + 1, 1.0
        end
    end
    out
end

const FILL_FACTOR = @kernel ownership_fillfactor(z, K, P) = begin
    factor = ownership_running_factor(z, K, P)
    diagonal = ownership_running_diagonal(z, K, P)
end

const OWNED_CHOLESKY = @kernel ownership_cholesky(A, triangle) = begin
    result = cholesky(Symmetric(A, triangle))
end
const CHOLESKY_ENTRY = @kernel ownership_cholesky_entry(A) = begin
    factor = cholesky(Symmetric(A)).L
    entry = factor[2, 1]
end
const OWNED_LOWER = @kernel ownership_lower(A) = begin
    result = rk_cholesky_lower(A)
end
const OWNED_LOWER_FAILURE = @kernel ownership_lower_failure(A) = begin
    result = rk_cholesky_lower(A, ReactiveKernels.FactorizationFailure("no factor"))
end
const OWNED_TRY_SOLVE = @kernel ownership_try_solve(A, b) = begin
    factored = rk_try_cholesky_lower(A)
    L = factored[1]
    solved = rk_try_triangular_solve(L, b)
    z = solved[1]
    ok = solved[2]
    loss = ok ? sum(abs2, z) + L[1, 1] : sum(abs2, b) + A[1, 1]
end

@testset "nonallocating cache ownership and result typing" begin
    @testset "a failed factorization and solve reuse their arrays" begin
        run(kernel, A, b) = (kernel(A, b); nothing)
        for n in (3, 40)
            good = [i == j ? 2.0 : 0.4 / (n + abs(i - j)) for i in 1:n, j in 1:n]
            bad = copy(good)
            bad[n, n] = -1
            b = collect(1.0:n)
            kernel = prepare_nonallocating(OWNED_TRY_SOLVE, good, b; want=(:L, :z, :ok))
            for A in (good, bad, good), rhs in (b, -b)
                L, z, ok = kernel(A, rhs)
                expected, factored = rk_try_cholesky_lower(A)
                @test ok === factored === (A !== bad)
                @test isequal(Matrix(L), Matrix(expected))
                @test isequal(z, first(rk_try_triangular_solve(expected, rhs)))
            end
            run(kernel, bad, b)
            @test @allocated(run(kernel, good, b)) == 0
            @test @allocated(run(kernel, bad, b)) == 0
            # A failed factor passes a zero derivative, whatever its pivot. A NaN
            # pivot needs an Enzyme repair (`benchmark/enzyme_failed_potrf_mwe.jl`).
            repaired = isdefined(Enzyme, :has_dogfood_repair) &&
                Enzyme.has_dogfood_repair(:failed_potrf_zero_adjoint)
            loss = prepare_nonallocating(OWNED_TRY_SOLVE, good, b; want=:loss)
            for pivot in (-1.0, 0.0, NaN)
                failed = copy(good)
                failed[n, n] = pivot
                dA, db = zero(failed), zero(b)
                Enzyme.autodiff(Enzyme.Reverse, Enzyme.Duplicated(loss, Enzyme.make_zero(loss)), Enzyme.Active,
                    Enzyme.Duplicated(failed, dA), Enzyme.Duplicated(b, db))
                @test db == 2b
                @test dA == [i == j == 1 for i in 1:n, j in 1:n] broken = !repaired && isnan(pivot)
            end
            # Another size reseeds the arrays, and the input is never written.
            @test last(kernel(bad[1:2, 1:2], b[1:2])) && bad[n, n] == -1
        end
    end
    @testset "Cholesky workspaces respect triangle, shape and input ownership" begin
        A = [4.0 1.0; 2.0 5.0]
        chol = prepare_nonallocating(OWNED_CHOLESKY, A, :U; want=:result)
        lower = prepare_nonallocating(OWNED_LOWER, A; want=:result)
        original = copy(A)
        first_chol = chol(A, :U)
        first_lower = lower(A)
        entry = prepare_nonallocating(CHOLESKY_ENTRY, A; want=:entry)
        @test entry(A) == cholesky(Symmetric(A)).L[2, 1]
        # LinearAlgebra 1.10 materializes the transposed L of an upper
        # factor. Later versions return a view over its factors.
        if Base.mightalias(parent(first_chol.L), first_chol.factors)
            @test ownership_allocations(entry, (A,)) == 0
        end
        @test first_chol.L == cholesky(Symmetric(A)).L
        @test first_lower == rk_cholesky_lower(A)
        @test A == original
        A[2, 1] = -0.5
        original = copy(A)
        changed_chol = chol(A, :L)
        parent(first_lower)[1, 2] = NaN
        changed_lower = lower(A)
        @test changed_chol.factors === first_chol.factors
        @test parent(changed_lower) === parent(first_lower)
        @test changed_chol.L == cholesky(Symmetric(A, :L)).L
        @test parent(changed_lower) == parent(rk_cholesky_lower(A))
        @test A == original

        # A previous result can itself be the next call's covariance.
        for (run, reference, storage) in (
                (B -> chol(B, :L).L, B -> cholesky(Symmetric(B, :L)).L, changed_chol.factors),
                (lower, rk_cholesky_lower, parent(changed_lower)))
            before = copy(storage)
            factor = run(storage)
            @test isequal(storage, before)
            @test factor == reference(before)
        end
        for B in (zeros(0, 0), [9.0;;], [6.0 0.0; 0.0 3.0])
            @test chol(B, :U).L == cholesky(Symmetric(B)).L
            @test lower(B) == rk_cholesky_lower(B)
        end
        B = view(Float32.(A), :, :)
        chol32 = prepare_nonallocating(OWNED_CHOLESKY, B, :U; want=:result)
        lower32 = prepare_nonallocating(OWNED_LOWER, B; want=:result)
        f32, l32 = chol32(B, :U), lower32(B)
        B[1, 1] += 1
        @test chol32(B, :U).factors === f32.factors
        @test parent(lower32(B)) === parent(l32)
        @test f32.L == cholesky(Symmetric(B)).L
        @test l32 == rk_cholesky_lower(B)
        @test_throws PosDefException lower([-1.0;;])
        # A chosen failure keeps the reused array.
        A = [4.0 0.0; 2.0 5.0]
        checked = prepare_nonallocating(OWNED_LOWER_FAILURE, A; want=:result)
        L = checked(A)
        @test L == rk_cholesky_lower(A) && parent(checked(2A)) === parent(L)
        @test L == rk_cholesky_lower(2A)
        @test_throws ReactiveKernels.FactorizationFailure checked([-1.0 0.0; 0.0 1.0])
        @test_throws PosDefException chol([-1.0;;], :U)
        @test lower([9.0;;])[1, 1] == chol([9.0;;], :U).L[1, 1] == 3.0
    end

    @testset "Hermitian Cholesky reuses the selected triangle's workspace" begin
        spec = @kernel hermitian_factor(A) = begin
            factor = cholesky(A)
        end
        for T in (Float32, Float64, ComplexF32, ComplexF64)
            A = T[5 1; 2 6]
            if T <: Complex
                A .+= im .* [3 1; 2 4]
            end
            original = copy(A)
            run = prepare_nonallocating(spec, Hermitian(A); want=:factor)
            storage = run(Hermitian(A)).factors
            for uplo in (:L, :U)
                input = Hermitian(A, uplo)
                @test run(input).factors === storage
                @test run(input).U == cholesky(input).U
                @test A == original
            end
            # The returned buffer may come back as a later input.
            copyto!(storage, A)
            alias = Hermitian(storage, :L)
            result = run(alias)
            @test result.factors !== storage
            @test result.L == cholesky(alias).L
            @test storage == original
            @test isempty(run(Hermitian(zeros(T, 0, 0))).factors)
            @test_throws PosDefException run(Hermitian(fill(-one(T), 1, 1)))
            @test run(Hermitian(A)).U == cholesky(Hermitian(A)).U
        end
    end

    @testset "indexed writes fill an independent copy" begin
        p = prepare(PUT_ROW; have = (:A, :i, :v), want = :result)
        A = reshape(collect(1.0:32), 4, 8)
        original = copy(A)
        v = ones(8)
        run = prepare_nonallocating(p, A, 0, v)
        @test run(A, 0, v) == ownership_withrow(A, 0, v)
        @test ownership_allocations(run, (A, 0, v)) == 0
        # Runtime extents, including a partial row and an empty index domain.
        for (matrix, i, row) in ((A, 2, [3.0, 4.0]), (A, 99, Float64[]),
                                 (zeros(2, 19), 1, ones(19)))
            @test run(matrix, i, row) == ownership_withrow(matrix, i, row)
            @test ownership_allocations(run, (matrix, i, row)) == 0
        end
        @test_throws BoundsError run(A, 4, v)
        @test_throws BoundsError run(A, 0, ones(9))
        old = run(A, 0, v)
        saved = copy(old)
        next = run(old, 2, v)
        @test next == ownership_withrow(saved, 2, v)
        @test !Base.mightalias(next, old)
        @test old == saved

        # The source row overlaps the row being replaced, in reverse order.
        row = view(A, 2, 8:-1:1)
        views = prepare_nonallocating(p, A, 1, row)
        borrowed = views(A, 1, row)
        @test borrowed == ownership_withrow(original, 1, row)
        @test ownership_allocations(views, (A, 1, row)) == 0
        @test A == original
        # A view into the previous destination is also a live input.
        rhs = view(borrowed, 2, 8:-1:1)
        snapshot = copy(borrowed)
        expected = ownership_withrow(A, 0, rhs)
        result = views(A, 0, rhs)
        @test result == expected
        @test !Base.mightalias(result, rhs)
        @test borrowed == snapshot
    end
    @testset "indexed writes fill a fresh zeros or ones array" begin
        z3, z6 = [0.3, -0.2, 0.5], [0.1, 0.4, -0.3, 0.2, -0.6, 0.25]
        for (want, helper) in ((:factor, ownership_running_factor),
                               (:diagonal, ownership_running_diagonal))
            p = prepare(FILL_FACTOR; have = (:z, :K, :P), want = want)
            run = prepare_nonallocating(p, z3, 3, 3)
            @test run(z3, 3, 3) == helper(z3, 3, 3)
            @test ownership_allocations(run, (z3, 3, 3)) == 0
            # Runtime dimensions, including a factor with no packed entries.
            for (z, K, P) in ((z6, 4, 6), (Float64[], 1, 0), (-z3, 3, 3))
                @test run(z, K, P) == helper(z, K, P)
                @test ownership_allocations(run, (z, K, P)) == 0
            end
            @test_throws BoundsError run(z3, 2, 3)
            @test_throws DomainError run([2.0, 0.0, 0.0], 3, 3)
            # The stores read a view into the previous result: it gets a fresh
            # array, and the previous result stays intact.
            exemplar = view(helper(z3, 3, 3), 1:3)
            views = prepare_nonallocating(p, exemplar, 3, 3)
            old = views(view(z6, 1:3), 3, 3)
            @test ownership_allocations(views, (view(z6, 1:3), 3, 3)) == 0
            old = views(view(z6, 1:3), 3, 3)
            saved = copy(old)
            column = view(old, 1:3)
            expected = helper(copy(column), 3, 3)
            next = views(column, 3, 3)
            @test next == expected
            @test !Base.mightalias(next, column)
            @test old == saved
        end
    end
    @testset "a range-valued step is recomputed, not written into" begin
        k = prepare_nonallocating(LAZY_DOMAIN; want = :y)
        reference = prepare(LAZY_DOMAIN; want = :y)
        first_args = (RangeIndexPlan(9, [0, 2, 4]), [1.0, 0.5, 0.25],
                      collect(1.0:9.0))
        second_args = (RangeIndexPlan(11, [0, 3]), [2.0, 1.0], collect(1.0:11.0))
        @test k(first_args...) == reference(first_args...)
        @test k(first_args...) == reference(first_args...)
        @test k(second_args...) == reference(second_args...)
        rows = (RowIndexPlan([1 3; 2 4; 5 0]), [1.0, 0.25], collect(1.0:6.0))
        @test k(rows...) == reference(rows...)
        @test k(first_args...) == reference(first_args...)
    end

    @testset "steps never write into caller-owned inputs" begin
        for (label, k) in (("untyped", prepare_nonallocating(FIELD_SCALE;
                                                              want = :total)),
                           ("exemplar", prepare_nonallocating(FIELD_SCALE,
                                (; xs = [0.0], tag = 0), 1.0; want = :total)))
            @testset "$label field read" begin
                first_input = (; xs = [1.0, 2.0, 3.0], tag = 1)
                second_input = (; xs = [10.0, 20.0, 30.0], tag = 2)
                @test k(first_input, 2.0) == 12.0
                @test k(second_input, 2.0) == 120.0
                @test first_input.xs == [1.0, 2.0, 3.0]
                @test second_input.xs == [10.0, 20.0, 30.0]
            end
        end
        typed = prepare_nonallocating(TYPED_FIELD)
        first_input = (; xs = [1.0, 2.0, 3.0])
        second_input = (; xs = [10.0, 20.0, 30.0])
        @test typed(first_input) == 6.0
        @test typed(second_input) == 60.0
        @test first_input.xs == [1.0, 2.0, 3.0]

        counted = prepare_nonallocating(ROW_COUNT)
        first_plan = RowIndexPlan([1 2; 3 4])
        second_plan = RowIndexPlan([5 6; 7 8; 9 10])
        @test counted(first_plan) == 2
        @test counted(second_plan) == 3
        @test first_plan.rows == [1 2; 3 4]
        @test counted(RangeIndexPlan(4, Int[])) == 4
    end

    @testset "reactive in-place slots never write into caller inputs" begin
        g = Graph()
        source = value!(g, :source, Any)
        field = value!(g, :field, Vector{Float64})
        add!(g, source => field, s -> s.xs)
        program = prepare_reactive_nonallocating(g; have = (source,),
                                                 want = (field,))
        first_input = (; xs = [1.0, 2.0])
        second_input = (; xs = [10.0, 20.0])
        state = program(first_input)
        handle = statevalue(state, field)
        @test get!(state, handle) == [1.0, 2.0]
        set!(state, statevalue(state, source), second_input)
        @test get!(state, handle) == [10.0, 20.0]
        @test first_input.xs == [1.0, 2.0]
        @test !occursin("__cache_apply__((__slots__",
                        string(code_expr(program, field)))
    end

    @testset "a reshape shares only the current producer's storage" begin
        spec = @kernel shaped_values(x::Vector{Float64}, m::Int, n::Int) = begin
            data = x .* 2
            shaped = reshape(data, m, n)
        end
        k = prepare_nonallocating(spec; want = :shaped)
        for (m, n) in ((3, 4), (4, 3), (1, 7), (0, 5))
            x = Float64.(1:m*n)
            y = k(x, m, n)
            @test y == reshape(2 .* x, m, n)
            @test k(x, m, n) === y
            @test ownership_allocations(k, (x, m, n)) == 0
            @test x == Float64.(1:m*n)
        end
        @test_throws DimensionMismatch k(zeros(7), 3, 2)

        @static if hasfield(Array, :ref)
            both = prepare_nonallocating(spec; want = (:data, :shaped))
            x = collect(1.0:4.0)
            data, _ = both(x, 2, 2)
            sizehint!(data, 30)
            data, original = both(x, 2, 2)
            popfirst!(data)
            push!(data, -1.0)
            data, current = both(x, 2, 2)
            @test current !== original
            @test current == reshape(2 .* x, 2, 2)
            @test Base.mightalias(data, current)
        end

        borrowed = @kernel shaped_input(x::Vector{Float64}) = begin
            shaped = reshape(x, 2, 2)
        end
        plain = prepare_nonallocating(borrowed; want = :shaped)
        a, b = ones(4), zeros(4)
        aview = plain(a)
        bview = plain(b)
        aview[1] = 2
        @test a == [2, 1, 1, 1]
        @test all(iszero, bview)
        @test Base.mightalias(b, bview)
    end

    @testset "registered destinations still reuse owned buffers" begin
        g = Graph()
        x = value!(g, :x, Vector{Float64})
        copied = value!(g, :copied, Vector{Float64})
        add!(g, x => copied, copy)
        k = prepare_nonallocating(plan(g; have = (x,), want = (copied,)))
        input = [1.0, 2.0]
        first_result = k(input)
        @test first_result !== input
        @test k([3.0, 4.0]) === first_result
        @test first_result == [3.0, 4.0]
        @test input == [1.0, 2.0]
    end

    @testset "a declared plate output fixes the buffer element type" begin
        args = (RangeIndexPlan(9, [0, 2, 4]), [1.0, 0.5, 0.25], collect(1.0:9.0))
        for want in (:y, :odd, (:odd, :trajectory))
            k = prepare_nonallocating(LAZY_DOMAIN; want = want)
            reference = prepare(LAZY_DOMAIN; want = want)(args...)
            result = k(args...)
            @test typeof(result) == typeof(reference)
            @test result == reference
        end
        k = prepare_nonallocating(LAZY_DOMAIN; want = :y)
        y = k(args...)
        @test y isa Vector{Float64}
        # The kernel keeps that buffer, of the declared element type.
        @test any(slot -> slot isa Base.RefValue && slot[] === y, k.caches)
        @test k(args...) === y
    end

    @testset "a gathered power broadcast only writes its own result" begin
        spec = @kernel gathered_powers(x::Vector{Float64}, g::Vector{Int},
                powers::Vector{Int}) = begin
            probability = x[g] .^ powers .* x[g]
            terms = plate(eachindex(g)) do i
                probability[i]
            end
            total::Float64 = sum(terms)
        end
        k = prepare_nonallocating(spec; have = (:x, :g, :powers), want = :total)
        products = prepare_nonallocating(spec; have = (:x, :g, :powers), want = :probability)
        g = [3, 1, 1, 2]
        powers = [0, 3, 1, 2]
        x = [0.2, 0.3, 0.4]
        other = reverse(x)
        for values in (x, other, x)
            expected = values[g] .^ powers .* values[g]
            @test products(values, g, powers) == expected
            # SIMD can regroup the additions. For these four rounded products,
            # all addition orders give just the two Float64s bracketing their sum.
            s = sum(BigFloat, expected)
            total = k(values, g, powers)
            @test total === Float64(s, RoundDown) || total === Float64(s, RoundUp)
            @test ownership_allocations(k, (values, g, powers)) == 0
        end
        @test x == [0.2, 0.3, 0.4]
        @test other == [0.4, 0.3, 0.2]
        @test g == [3, 1, 1, 2]
        @test powers == [0, 3, 1, 2]
    end

    @testset "exemplar arguments type the program" begin
        args = ((; xs = [1.0, 2.0, 3.0], tag = 1), 2.0)
        exemplar = prepare_nonallocating(FIELD_SCALE, args...; want = :ys)
        untyped = prepare_nonallocating(FIELD_SCALE; want = :ys)
        # After the constants, callables and caches tables and the cache driver.
        signature = code_expr(exemplar).args[1].args
        @test signature[5] == Expr(:(::), :sched, typeof(args[1]))
        @test signature[6] == Expr(:(::), :factor, Float64)
        @test exemplar(args...) == prepare(FIELD_SCALE; want = :ys)(args...)
        @test exemplar((; xs = [4.0, 5.0], tag = 3), 0.5) == [2.0, 2.5]
        @test ownership_allocations(exemplar, args) == 0
        println("NONALLOCATING_ALLOC_BYTES\texemplar_field_scale\t",
                ownership_allocations(exemplar, args), "\tuntyped\t",
                ownership_allocations(untyped, args))

        @test_throws ArgumentError exemplar((; xs = [1.0f0], tag = 1), 2.0)
        @test_throws ArgumentError prepare_nonallocating(FIELD_SCALE,
                                                         args[1]; want = :ys)
        @test_throws ArgumentError prepare_nonallocating(TYPED_FIELD,
                                                         (; xs = [1]))

        plan_args = (RangeIndexPlan(9, [0, 2, 4]), [1.0, 0.5, 0.25],
                     collect(1.0:9.0))
        k = prepare_nonallocating(LAZY_DOMAIN, plan_args...;
                                  want = (:odd, :trajectory))
        reference = prepare(LAZY_DOMAIN; want = (:odd, :trajectory))
        @test k(plan_args...) == reference(plan_args...)
        other = (RangeIndexPlan(11, [0, 3]), [2.0, 1.0], collect(1.0:11.0))
        @test k(other...) == reference(other...)
        @test_throws ArgumentError k(RowIndexPlan([1 2; 3 4]), [1.0, 0.5],
                                     collect(1.0:4.0))

        prepared = prepare(FIELD_SCALE; have = (:sched, :factor), want = :ys)
        from_prepared = prepare_nonallocating(prepared, args...)
        @test from_prepared(args...) == prepared(args...)
        @test ownership_allocations(from_prepared, args) == 0
    end
end

module BufferedIntoTests

using ReactiveKernels, MutatingFunctions, Test
using LinearAlgebra: I

@kernel product(A, x) = begin
    y = A * x
end
@kernel typed_product(A::Matrix{Float64}, x::Vector{Float64}) = begin
    y = A * x
end
@kernel joined(a, b, c) = begin
    y = (a .- b) .+ c
end
@kernel centered(a, b, c) = begin
    y = a .- (b .+ c) ./ 2
end
@kernel linked(a, b) = begin
    z = a .* b
    y = z .+ a
end
@kernel shared(a, b) = begin
    z = a .* b
    u = z .+ a
    y = z .* u
end
@kernel add_zero(a) = begin
    y = a .+ zero(a)
end
@kernel nested(a::Vector{Float64}, b::Vector{Float64}) = begin
    z = a .* b
    y = z .* (z .+ a)
end
@kernel may_throw(a) = begin
    z = sqrt.(a)
    y = z .+ a
end
@kernel staged(A, x, c) = begin
    ax = A * x
    y = ax .- c
end
@kernel pointwise(a, h, g) = begin
    y = a .+ (h / 2) .* g
end
@kernel undotted(a, h, b) = begin
    y = a + h * b
end
# One elementwise form each, for vectors and for matrices.
@kernel chosen(a, h, b) = begin
    z = a .+ h .* b
    y = ifelse.(a .< b, z, -z)
end
@kernel chosen_alone(a, h, b) = begin
    y = ifelse.(a .< b, a, h)
end
@kernel masked(a, h, b) = begin
    z = ifelse.((a .> 0) .& .!(b .>= h), a, zero(a))
    y = z .* z
end
@kernel powered(a, h, b) = begin
    z = a .^ 2
    y = z .- h .* b
end
@kernel minus(a, h, b) = begin
    y = a - b
end
@kernel negated(a, h, b) = begin
    z = h * a
    y = -z
end
@kernel summed(a, h, b) = begin
    z = a .* b
    y = a + b + z
end
@kernel halved(a, h, b) = begin
    k = h / 2
    z = a - k * b
    y = z .* k
end
@kernel unit_shift(a, h, b) = begin
    z = a .* h
    y = z .+ b
end
# One number's exponential, computed before the loop.
@kernel shrunk(a, h, b) = begin
    z = a .+ b
    y = z ./ exp(h)
end
@kernel grown(a, h, b) = begin
    s = exp(h)
    y = a .+ s .* b
end
# A number behind a step, which may throw or not.
@kernel late_root(a, h, b) = begin
    z = a .* b
    y = z .* sqrt(h)
end
@kernel late_half(a, h, b) = begin
    z = a .* b
    y = z .* (h / 2)
end
@kernel exponential(a, h, b) = begin
    z = exp.(a)
    y = z .+ h .* b
end
@kernel shifted_diagonal(a, h, b) = begin
    z = a .* b
    y = z + h * I
end
@kernel ragged_copy(x) = begin
    y = reverse(x)
end
@kernel product_entry(A, x, i) = begin
    ax = A * x
    y = fill(sum(view(ax, i)), 1)
end

@noinline writer_bytes(w::W, dst, xs::T) where {W,T} = @allocated w(dst, xs...)
@noinline retained_bytes(f::F, dst, xs::T) where {F,T} = @allocated copyto!(dst, f(xs...))

# A destination is allowed to retain the source passed to its copy protocol.
struct RetainsSource{T} <: AbstractVector{T}
    data::Vector{T}
    source::Base.RefValue{Vector{T}}
end
Base.size(d::RetainsSource) = size(d.data)
function Base.copyto!(d::RetainsSource{T}, src::Vector{T}) where {T}
    d.source[] = src
    copyto!(d.data, src)
    d
end

@testset "linked vector steps write only the caller's destination" begin
    for T in (Float32, Float64)
        a, b = T[1, -0.0, -3.5], T[0.5, 2, -1]
        for (spec, args) in ((linked, (a, b)), (shared, (a, b)), (add_zero, (a,)))
            have = Tuple(spec.have_names)
            w = prepare_into(spec, args...; have, want = :y)
            @test (@inferred writes_directly(w)) === true
            reference = prepare(spec; have, want = :y)
            @test w.scratch === nothing
            ast = w.joined.ast
            dstarg = ast.args[1].args[2]
            calls = [s.args[2] for s in ast.args[2].args if Meta.isexpr(s, :(=)) &&
                     ReactiveKernels._joined_buffers(s.args[2]) !== nothing]
            buffers = ReactiveKernels._joined_buffers(only(calls))
            @test last(buffers) === dstarg && all(isnothing, buffers[1:end-1])
            for xs in (args, map(empty, args), map(x -> repeat(x, 500), args))
                dst = similar(first(xs))
                @test (@inferred w(dst, xs...)) === dst
                @test isequal(dst, reference(xs...))
                writer_bytes(w, dst, xs)
                @test writer_bytes(w, dst, xs) == 0
            end
        end
    end

    a, b = [0.25, 2., 4.], [1., 2., -1.]
    w = prepare_into(linked, a, b; have = (:a, :b), want = :y)
    dst = fill(9., 3)
    @test_throws DimensionMismatch w(dst, a, b[1:2])
    @test_throws DimensionMismatch w(dst, a[1:2], b[1:2])
    @test_throws DomainError prepare_into(may_throw, b; want = :y)(dst, b)
    @test dst == fill(9., 3)
    @test_throws ArgumentError w(view(a, :), a, b)
    @test w(dst, a, [2.]) == 3a
    @test w(view(dst, :), [1.], b) == b .+ 1
    @test isempty(w(Float64[], Float64[], [2.]))
    ints = fill(7, 3)
    @test_throws InexactError w(ints, a, b)
    @test ints == fill(7, 3)
    declared = prepare_into(nested; want = :y)
    @test writes_directly(declared)
    @test declared.joined !== nothing
    @test declared(dst, a, b) == (a .* b) .* (a .* b .+ a)
    @test_throws ArgumentError w(dst, a, Float32.(b))
    retained = RetainsSource(similar(a), Ref(similar(a)))
    @test w(retained, a, b) === retained
    @test retained.source[] == a .* b .+ a
    held = prepare_into(linked, a; have = (:a, :b), want = :y, bound = (; b))
    @test writes_directly(held)
    @test held.scratch === nothing && held.joined !== nothing
    @test_throws ArgumentError held(b, a)
    b[1] = -3.
    @test held(dst, a) == a .* b .+ a
    @test writer_bytes(held, dst, (a,)) == 0
end

@testset "writers join the elementwise forms that a nonallocating kernel joins" begin
    forms = (chosen, chosen_alone, masked, powered, undotted, minus, negated, summed, halved,
             unit_shift, late_half, shrunk, grown)
    for T in (Float32, Float64), spec in forms, shape in ((7,), (3, 5), (40, 50))
        a = reshape(T[isodd(i) ? i / 4 : -i / 3 for i in 1:prod(shape)], shape)
        b, h = reverse(a) .+ T(0.5), T(0.75)
        have, xs = (:a, :h, :b), (a, h, b)
        w = prepare_into(spec, xs...; have, want = :y)
        # A division by one number's exponential rounds as the loop does, in the last digit.
        reference = spec === shrunk ? prepare_nonallocating(spec, xs...; have, want = :y) :
            prepare(spec; have, want = :y)
        @test reference(xs...) ≈ prepare(spec; have, want = :y)(xs...)
        @test writes_directly(w)
        dst = similar(a)
        @test (@inferred w(dst, xs...)) === dst
        @test isequal(dst, reference(xs...))
        writer_bytes(w, dst, xs)
        @test writer_bytes(w, dst, xs) == 0
        none = (similar(a, map(zero, shape)), h, similar(b, map(zero, shape)))
        @test isempty(w(similar(first(none)), none...))
        # The columns of a view of some rows do not follow each other in memory.
        wide = fill(T(9), (shape[1] + 2, Base.tail(shape)...))
        rows = view(wide, 2:shape[1]+1, ntuple(_ -> :, length(shape) - 1)...)
        @test w(rows, xs...) === rows
        @test spec === shrunk ? rows ≈ reference(xs...) : isequal(rows, reference(xs...))
        @test all(==(9), selectdim(wide, 1, 1)) && all(==(9), selectdim(wide, 1, shape[1] + 2))
        writer_bytes(w, rows, xs)
        @test writer_bytes(w, rows, xs) == 0
        @test_throws ArgumentError w(a, xs...)
        @test_throws DimensionMismatch w(similar(a, shape .+ 1), xs...)
    end

    # An undotted sum repeats nothing, a dotted one does.
    h, a, one_entry = 0.5, [1., 2., 3.], [4.]
    dst = fill(9., 3)
    for spec in (undotted, minus, summed, halved)
        w = prepare_into(spec, a, h, a; have = (:a, :h, :b), want = :y)
        f = prepare_nonallocating(spec, a, h, a; have = (:a, :h, :b), want = :y)
        for xs in ((a, h, one_entry), (one_entry, h, a), (a, h, a[1:2]), (Float64[], h, one_entry))
            @test_throws DimensionMismatch w(dst, xs...)
            @test_throws DimensionMismatch f(xs...)
        end
        @test dst == fill(9., 3)
    end
    w = prepare_into(unit_shift, a, h, a; have = (:a, :h, :b), want = :y)
    @test w(dst, a, h, one_entry) == h .* a .+ 4
    @test w(dst, one_entry, h, a) == 2 .+ a
    M, row = [1. 2 3; 4 5 6], [10. 20 30]
    w = prepare_into(unit_shift, M, h, M; have = (:a, :h, :b), want = :y)
    @test w(similar(M), M, h, row) == h .* M .+ row
    @test w(similar(M), row, h, M) == h .* row .+ M
    @test_throws DimensionMismatch w(similar(M), M, h, ones(2, 2))
    @test_throws DimensionMismatch w(similar(M), M, h, permutedims(M))
    @test_throws DimensionMismatch w(similar(permutedims(M)), M, h, M)

    # What the loop cannot take keeps its buffers and its first error.
    late = prepare_into(late_root, a, h, a; have = (:a, :h, :b), want = :y)
    @test !writes_directly(late)
    @test late(dst, a, 4., a) == 2 .* a .^ 2
    @test_throws DimensionMismatch late(dst, a, -1., a[1:2])
    @test_throws DomainError late(dst, a, -1., a)
    curved = prepare_into(exponential, a, h, a; have = (:a, :h, :b), want = :y)
    @test !writes_directly(curved)
    @test curved(dst, a, h, a) == exp.(a) .+ h .* a
    S = [1. 2; 3 4]
    diagonal = prepare_into(shifted_diagonal, S, h, S; have = (:a, :h, :b), want = :y)
    @test !writes_directly(diagonal)
    @test diagonal(zeros(2, 2), S, h, S) == S .* S + h * I
end

@testset "caller-owned writers reuse private numerical results" begin
    for T in (Float32, Float64)
        x = T.(1:8)
        b, c = x .- 1, 2x
        A = reshape(T.(1:64), 8, 8)
        for (spec, xs, expected) in (
                (product, (A, x), A * x),
                (joined, (x, b, c), (x .- b) .+ c),
                (centered, (x, b, c), x .- (b .+ c) ./ 2),
                (staged, (A, x, c), A * x .- c),
                (undotted, (x, T(0.5), b), x + T(0.5) * b),
                (pointwise, (x, T(0.25), c), x .+ T(0.125) .* c))
            k = prepare(spec; have = Tuple(spec.have_names), want = :y)
            w, f = prepare_into(k, xs...), prepare_nonallocating(k, xs...)
            @test writes_directly(w) == !(spec in (product, staged))
            dst = similar(expected)
            @test (@inferred w(dst, xs...)) === dst
            @test isequal(dst, expected)
            writer_bytes(w, dst, xs)
            retained_bytes(f, dst, xs)
            @test writer_bytes(w, dst, xs) == retained_bytes(f, dst, xs) == 0
        end
    end

    # A Float64 scale promotes the intermediate, so the addition mixes two element
    # types. It writes nothing straight into the caller's array.
    mixed = prepare_into(undotted, Float32[], 0.5, Float32[])
    @test !writes_directly(mixed)
    @test mixed(zeros(2), Float32[2, 4], 0.5, Float32[1, 3]) == [2.5, 5.5]

    x = collect(1.:8.)
    A = reshape(collect(1.:64.), 8, 8)
    k = prepare(product; have = (:A, :x), want = :y)
    w = prepare_into(k, A, x)
    kept = w(similar(x), A, x)
    declared = prepare_into(typed_product)
    @test !writes_directly(declared)
    @test declared(similar(x), A, x) == kept
    writer_bytes(declared, similar(x), (A, x))
    @test writer_bytes(declared, similar(x), (A, x)) == 0
    # The checks of declared inputs still run, and an error leaves the storage usable.
    @test_throws DimensionMismatch declared(similar(x), A, ones(7))
    @test declared(zeros(3), ones(3, 3), ones(3)) == fill(3.0, 3)
    @test declared(similar(x), A, x) == kept && writer_bytes(declared, similar(x), (A, x)) == 0
    for n in (0, 1, 5, 64, 8)
        m, a = reshape(collect(1.:n^2), n, n), ones(n)
        @test w(similar(a), m, a) == m * a
        @test kept == A * x
        @test writer_bytes(w, similar(a), (m, a)) == 0
    end
    @test typeof(w.scratch.kernel.f) === typeof(prepare_into(k, zeros(3, 3), zeros(3)).scratch.kernel.f)
    @test w(zeros(Float32, 8), Float32.(A), Float32.(x)) == Float32.(A) * Float32.(x)
    store = [x; zeros(8)]
    @test w(view(store, 9:16), A, view(store, 1:8)) == kept
    @test_throws ArgumentError w(view(store, 2:9), A, view(store, 1:8))
    @test_throws ArgumentError w(x, A, x)
    bound = prepare_into(product, x; bound = (; A))
    @test bound(similar(x), x) == kept
    @test_throws ArgumentError bound(view(A, :, 1), x)
    ints = fill(71, 2)
    @test_throws InexactError w(ints, [1.0 0; 0 0.5], [1., 1.])
    @test ints == [71, 71]
    @test_throws DimensionMismatch w(ints, A, x)
    @test ints == [71, 71]
    @test !(@atomic w.scratch.busy)
    @test w(ints, [1.0 0; 0 2.0], [2., 3.]) === ints
    @test ints == [2, 6]

    dst = RetainsSource(zeros(8), Ref(Float64[]))
    @test w(dst, A, x) === dst
    w(zeros(8), A, -x)
    @test dst.source[] == A * x

    entry_kernel = prepare(product_entry; have = (:A, :x, :i), want = :y)
    entry! = prepare_into(entry_kernel, A, x, 1)
    @test entry!.scratch !== nothing
    @test entry!(zeros(1), A, x, 1) == kept[1:1]
    err = try
        entry!(zeros(1), A, x, length(x) + 1)
        nothing
    catch e
        e
    end
    @test err isa BoundsError
    @test entry!(zeros(1), A, -x, 1) == -kept[1:1]
    @test err.a == kept

    rows = [[1.0], [2.0, 3.0]]
    write_rows! = prepare_into(ragged_copy, rows)
    saved = write_rows!(similar(rows), rows)
    @test saved[1] === rows[2]
    write_rows!(similar(rows), [[4.0], [5.0]])
    @test saved == [[2.0, 3.0], [1.0]]

    # Enter the public writer while another call holds its workspace. The
    # second call can finish immediately and leaves the first result intact.
    w(zeros(8), A, x)
    @atomic w.scratch.busy = true
    try
        @test w(zeros(8), A, -x) == -(A * x)
        @test only(w.scratch.kernel.caches)[] == A * x
    finally
        @atomic w.scratch.busy = false
    end

    passed = prepare(product; have = (:A, :x), want = :y,
        passes = (ast -> Expr(:function, ast.args[1], Expr(:block, :(return x))),))
    @test prepare_into(passed, A, x)(similar(x), A, x) == x

    function change_outer(ast)
        local_body = Expr(:block, Expr(:(=), :z, Expr(:call, GlobalRef(Base, :reverse), :x)), :z)
        body = Expr(:block, :(z = x), Expr(:(=), :tmp, Expr(:let, Expr(:block), local_body)),
                    :(return z))
        Expr(:function, ast.args[1], body)
    end
    scoped = prepare(product; have = (:A, :x), want = :y, passes = (change_outer,))
    @test prepare_into(scoped, A, x)(similar(x), A, x) == scoped(A, x) == reverse(x)
end

end
