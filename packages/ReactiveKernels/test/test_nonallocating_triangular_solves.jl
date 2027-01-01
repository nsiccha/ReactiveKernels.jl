using ReactiveKernels, MutatingFunctions, DifferentiationInterface, LinearAlgebra, Test
import Enzyme

module TriangularSolveFixture
using ReactiveKernels, LinearAlgebra
# The reporter's kernels: a Cholesky factor and one solve with it, written with
# the factor itself, its transpose, a wrapper of the transpose, and a broadcast
# over the solve.
@kernel forward(metric, z) = begin
    lower = rk_cholesky_lower(metric)
    result = lower \ z
end
@kernel backward(metric, z) = begin
    lower = rk_cholesky_lower(metric)
    result = transpose(lower) \ z
end
@kernel wrapped(metric, z) = begin
    lower = rk_cholesky_lower(metric)
    result = UpperTriangular(transpose(lower)) \ z
end
@kernel broadcasted(metric, z) = begin
    lower = rk_cholesky_lower(metric)
    result = oftype.(z, transpose(lower) \ z)
end
@kernel right(metric, z) = begin
    lower = rk_cholesky_lower(metric)
    result = z / lower
end
@kernel right_transposed(metric, z) = begin
    lower = rk_cholesky_lower(metric)
    result = 2.0 .* (z / transpose(lower))
end
@kernel wrapped_lower(entries, z) = begin
    result = LowerTriangular(entries) \ z
end
@kernel given_lower(lower, z) = begin
    result = lower \ z
end
@kernel dense(metric, z) = begin
    result = metric \ z
end
@kernel factored(metric, z) = begin
    factor = cholesky(Symmetric(metric))
    result = factor \ z
end
@kernel stateful(metric::Matrix{Float64}, z::Vector{Float64}) = begin
    lower::LowerTriangular{Float64,Matrix{Float64}} = rk_cholesky_lower(metric)
    result::Vector{Float64} = lower \ z
end
@kernel left_loss(metric::Matrix{Float64}, z::Vector{Float64}) = begin
    lower = rk_cholesky_lower(metric)
    whitened = lower \ z
    loss = sum(abs2, whitened) + sum(exp.(transpose(lower) \ z))
end
@kernel right_loss(metric::Matrix{Float64}, z::Matrix{Float64}) = begin
    lower = rk_cholesky_lower(metric)
    whitened = z / transpose(lower)
    loss = sum(abs2, whitened)
end
end

const TSF = TriangularSolveFixture
triangular_metric(d) = Matrix(SymTridiagonal([0.5 + 1.5 * i / d for i in 1:d],
                                             fill(0.125, d - 1)))
triangular_vector(d) = [cos(3i) for i in 1:d]
triangular_matrix(d) = [sin(i + 2j) for i in 1:d, j in 1:d]
function triangular_bytes(k::K, a, b) where {K}
    k(a, b)
    k(a, b)
    @allocated k(a, b)
end
triangular_step(f) = ReactiveKernels._SolveStep(f)
triangular_apply!(cache, f::F, A, B) where {F} =
    MutatingFunctions.apply!!(cache, triangular_step(f), A, B)
function triangular_step_bytes(cache, f::F, A, B) where {F}
    triangular_apply!(cache, f, A, B)
    @allocated triangular_apply!(cache, f, A, B)
end

@testset "triangular solves reuse their result's storage" begin
    @testset "$name" for (name, rhs) in (:forward => triangular_vector,
            :backward => triangular_vector, :wrapped => triangular_vector,
            :broadcasted => triangular_vector, :forward => triangular_matrix,
            :right => triangular_matrix, :right_transposed => triangular_matrix)
        plain = prepare(getfield(TSF, name); have = (:metric, :z), want = :result)
        for d in (1, 3, 40)
            metric, z = triangular_metric(d), rhs(d)
            before = copy(z)
            k = prepare_nonallocating(plain, metric, z)
            @test k(metric, z) == plain(metric, z)
            @test triangular_bytes(k, metric, z) == 0
            # Another size takes fresh storage, and then reuses that.
            other, w = triangular_metric(d + 2), rhs(d + 2)
            @test k(other, w) == plain(other, w)
            @test triangular_bytes(k, other, w) == 0
            # A borrowed result can be the next right-hand side.
            borrowed = k(metric, z)
            owned = copy(borrowed)
            @test k(metric, borrowed) == plain(metric, owned)
            @test z == before
        end
    end

    @testset "the step gives Julia's result" begin
        A = [4.0 1.0 0.5; 2.0 5.0 -1.0; 0.25 3.0 6.0]
        b, B = [1.0, -2.0, 0.5], [1.0 2.0; 3.0 -4.0; 0.0 5.0]
        for T in (Float32, Float64, ComplexF32, ComplexF64),
                wrap in (LowerTriangular, UpperTriangular, UnitLowerTriangular,
                         UnitUpperTriangular),
                form in (identity, transpose, adjoint, M -> view(M, 1:3, 1:3))
            M = wrap(form(T <: Complex ? T.(A .+ im .* A') : T.(A)))
            for r in (T.(b), view(T.(b), 1:3), T.(B), transpose(T.(permutedims(B))))
                reference = M \ r
                cache = fill!(similar(reference), NaN)
                @test triangular_apply!(cache, \, M, r) === cache
                @test cache == reference
                @test triangular_step_bytes(cache, \, M, r) == 0
            end
            l = T.(permutedims(B))
            reference = l / M
            cache = fill!(similar(reference), NaN)
            @test triangular_apply!(cache, /, l, M) === cache
            @test cache == reference
            @test triangular_step_bytes(cache, /, l, M) == 0
        end
        L = LowerTriangular(A)
        # Mixed element types, another shape, and shared storage.
        @test triangular_apply!(zeros(3), \, L, Float32.(b)) == L \ Float32.(b)
        for cache in (zeros(4), zeros(3, 1), zeros(Float32, 3))
            result = triangular_apply!(cache, \, L, b)
            @test result == L \ b && result !== cache && iszero(cache)
        end
        reference = L \ b
        @test triangular_apply!(b, \, L, b) == reference
        @test b == [1.0, -2.0, 0.5]
        square = copy(A)
        @test triangular_apply!(square, \, LowerTriangular(square), copy(A)) == L \ A
        @test square == A
        # Julia's own errors.
        thrown(f) = try f() catch e; e end
        # On Julia 1.12 the text of a `DimensionMismatch` is a `LazyString`, and two equal ones are not `==`.
        kind_and_text(e) = (typeof(e), sprint(showerror, e))
        singular = LowerTriangular([1.0 0 0; 1 0 0; 1 1 1])
        for (M, r) in ((L, [1.0, 2.0]), (singular, b))
            expected = thrown(() -> M \ r)
            @test expected isa Exception
            @test kind_and_text(thrown(() -> triangular_apply!(similar(r), \, M, r))) == kind_and_text(expected)
        end
    end

    # `lu` exchanges the rows of this matrix, which cost the solve 13 digits.
    @testset "large entries below the diagonal" begin
        entries = [i == j ? 0.1 : sin(i + 2j) for i in 1:20, j in 1:20]
        lower, z = LowerTriangular(entries), triangular_vector(20)
        exact = LowerTriangular(big.(entries)) \ big.(z)
        for (spec, matrix, name) in ((TSF.wrapped_lower, entries, :entries),
                                     (TSF.given_lower, lower, :lower))
            plain = prepare(spec; have = (name, :z), want = :result)
            k = prepare_nonallocating(plain, matrix, z)
            k(matrix, z)
            @test k(matrix, z) == plain(matrix, z) == lower \ z
            @test k(matrix, z) ≈ exact rtol = 1e-12
        end
    end

    @testset "any solve takes a new size" begin
        for spec in (TSF.dense, TSF.factored)
            plain = prepare(spec; have = (:metric, :z), want = :result)
            k = prepare_nonallocating(plain, triangular_metric(3), triangular_vector(3))
            for d in (3, 5, 2, 3)
                metric, z = triangular_metric(d), triangular_vector(d)
                @test k(metric, z) == plain(metric, z)
            end
        end
        program = prepare_reactive_nonallocating(TSF.stateful; have = (:metric, :z),
                                                 want = :result)
        plain = prepare(TSF.stateful; have = (:metric, :z), want = :result)
        state = program(triangular_metric(3), triangular_vector(3))
        port(name) = statevalue(program, getproperty(TSF.stateful, name))
        for d in (3, 5, 2, 3)
            metric, z = triangular_metric(d), triangular_vector(d)
            set!(state, port(:metric), metric)
            set!(state, port(:z), z)
            @test get!(state, port(:result)) == plain(metric, z)
        end
    end

    @testset "reverse through a triangular solve" begin
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        for (spec, rhs) in ((TSF.left_loss, triangular_vector),
                            (TSF.right_loss, triangular_matrix)), active in (:metric, :z)
            metric, z = triangular_metric(4), rhs(4)
            plain = prepare(spec; have = (:metric, :z), want = :loss)
            buffered = prepare_nonallocating(plain, metric, z)
            @test any(op -> op isa ReactiveKernels._SolveStep, buffered.callables)
            expected = prepare_ad(plain, backend, metric, z; active)
            actual = prepare_ad(buffered, backend, metric, z; active)
            input = active === :metric ? metric : z
            grad, reference = similar(input), similar(input)
            for scale in (1.0, 1.5, 1.0)
                point = scale .* input
                args = active === :metric ? (point, z) : (metric, point)
                value, _ = ad_value_and_gradient!(actual, grad, args...)
                oracle, _ = ad_value_and_gradient!(expected, reference, args...)
                @test value ≈ oracle
                @test grad ≈ reference
            end
        end
    end
end
