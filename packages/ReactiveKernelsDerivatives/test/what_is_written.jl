# What the package records for the core about its functions: which argument each writes, if any. The core
# gives a call no copy of the others, so a record that is wrong would be a wrong result without an error.
using ReactiveKernels, ReactiveKernelsDerivatives, Test, LinearAlgebra
import MutatingFunctions
isdefined(@__MODULE__, :allocated) || include("differences.jl")

module Written
using ReactiveKernels, LinearAlgebra
const V, M = Vector{Float64}, Matrix{Float64}
v(n) = sin.(1.0:n)
m(rows, columns) = [cos(i + 2j) for i in 1:rows, j in 1:columns]
spd(n) = [i == j ? n + 1.0 : 1 / (i + j) for i in 1:n, j in 1:n]
"Arguments for each recorded function: at least one call of each of its methods."
const CALLS = Dict{Symbol,Vector{Tuple}}(
    # Keep the argument types distinct. Both BigInts are mutable.
    :of_kind => Tuple[(1.0f0, 0.125), (1.0, -0.0f0), (big(7), big(-3))],
    :add_at! => [(v(4), 2.0, 3), (m(3, 4), 2.0, 2, 3), (v(4), v(3), [1, 1, 4]), (v(4), v(2), 2:3), (v(4), 2.0, [1, 1, 3]),
        (v(4), m(2, 3), [1 1 4; 3 2 1]), (v(4), 2.0, [1 1; 4 3]),
        (m(3, 4), m(2, 2), [1, 3], 2:3), (m(3, 4), v(3), :, 2), (m(3, 4), v(4), 2, :), (m(3, 4), m(3, 4), :, :), (zeros(3, 4, 2), v(3), :, 2, 1)],
    :add_if! => [(v(4), true, 2.0, 3), (m(3, 4), true, 2.0, 2, 3)],
    :add_all! => [(m(3, 4), m(3, 4)), (m(3, 4), 2.0)],
    :column_dots! => [(v(6), m(3, 6), v(3))],
    :add_at_maximum! => [(v(4), v(4), maximum(v(4)), 2.0), (m(3, 4), m(3, 4), maximum(m(3, 4)), 2.0), (v(4), v(4), NaN, 2.0)],
    :add_at_minimum! => [(v(4), v(4), minimum(v(4)), 2.0), (m(3, 4), m(3, 4), minimum(m(3, 4)), 2.0)],
    :add_at_maximum_of_rows! => [(m(3, 4), m(3, 4), maximum(m(3, 4); dims = 2), m(3, 1))],
    :add_at_minimum_of_rows! => [(m(3, 4), m(3, 4), minimum(m(3, 4); dims = 2), m(3, 1))],
    :add_at_maximum_of_columns! => [(m(3, 4), m(3, 4), maximum(m(3, 4); dims = 1), m(1, 4))],
    :add_at_minimum_of_columns! => [(m(3, 4), m(3, 4), minimum(m(3, 4); dims = 1), m(1, 4))],
    :add_running! => [(v(4), v(4))], :add_running_down! => [(m(3, 4), m(3, 4))], :add_running_across! => [(m(3, 4), m(3, 4))],
    :add_row_sums! => [(v(3), m(3, 4))], :add_column_sums! => [(v(4), m(3, 4))],
    :add_in_order! => [(v(6), m(2, 3)), (m(2, 3), v(6))],
    :copy_entries! => [(v(4), m(1, 4)), (m(4, 1), v(4))],
    :read_column_entries! => [(v(4), m(3, 4), [1, 3, 2, 1])], :add_at_column_entries! => [(m(3, 4), [1, 3, 2, 1], v(4))],
    :copy_diagonal! => [(v(3), m(3, 3))], :add_entries! => [(m(3, 4), m(3, 4))],
    :add_lower! => [(m(3, 3), m(3, 3))], :add_upper! => [(m(3, 3), m(3, 3))], :add_folded! => [(m(3, 3), m(3, 3), :U, 0.5), (m(3, 3), m(3, 3), :L)],
    :add_to_diagonal! => [(m(3, 3), v(3)), (m(3, 3), 2.0, 2)], :add_unit! => [(m(3, 3), 2.0, NaN, 3)],
    :add_inverse_diagonal! => [(m(3, 3), -1.0, spd(3)), (m(3, 3), -1.0, UpperTriangular(spd(3)))],
    :add_outer! => [(m(3, 4), 0.5, Float32.(v(3)), v(4)), (m(3, 4), 0.5, v(3), v(4)), (m(3, 4), 0.5, m(3, 2), m(4, 2))],
    :add_lower_outer! => [(m(3, 3), 0.5, v(3), v(3)), (m(3, 3), 0.5, m(3, 2), m(3, 2))],
    :add_upper_outer! => [(m(3, 3), 0.5, v(3), v(3)), (m(3, 3), 0.5, m(3, 2), m(3, 2))],
    :add_diagonal_outer! => [(v(3), 0.5, m(3, 2), m(3, 2))],
    :add_symmetric_outer! => [(m(3, 3), :U, 0.5, Float32.(m(3, 2)), m(3, 2)), (m(3, 3), :U, 0.5, m(3, 2), m(3, 2)), (m(3, 3), :L, 0.5, v(3), v(3))],
    :add_symmetric_square! => [(m(3, 3), :U, 0.5, Float32.(m(3, 2))), (m(3, 3), :U, 0.5, m(3, 2)), (m(3, 3), :L, 0.5, v(3))],
    :add_squares! => [(m(3, 3), Float32.(m(3, 2))), (m(3, 3), m(3, 2)), (m(60, 60), m(60, 5))],
    :add_solved! => [(m(3, 3), :U, 0.5, m(3, 3), true), (m(3, 3), :L, 0.5, m(3, 2), false)],
    # Below and above the size from which the blocked reverse runs, and more than one block.
    :add_inverse! => [((zeros(n, n), cholesky(Symmetric(spd(n), uplo)), -1) for n in (3, 110), uplo in (:U, :L))..., (zeros(3, 3), LowerTriangular(spd(3)), -1)],
    :factor_back! => [((m(n, n), cholesky(Symmetric(spd(n), uplo))) for n in (3, 70), uplo in (:U, :L))..., (m(3, 3), LowerTriangular(spd(3)))],
    :solve_both_sides! => [(cholesky(spd(3)).U, m(3, 3)), (UpperTriangular(spd(3)), m(3, 3))],
    :add_entry! => [(v(4), 3, 2.0)], :set_entry! => [(v(4), 3, 2.0)],
    # The source of `put_copy!` is no `v(3)`: `v(4)` begins with the same entries, and a copy would change nothing.
    :put_product! => [(v(3), m(3, 4), v(4))], :put_copy! => [(v(4), 2 * v(3))], :put_squares! => [(v(4), v(3))],
    :add_scaled_vector! => [(v(4), 0.5, v(4), v(4))], :scale_left! => [(v(4), 0.5, v(4))], :scale_right! => [(v(4), v(4), 0.5)],
    :put_probabilities! => [(v(4), v(4))], :put_rotation! => [(v(4), v(4), 1)],
    :add_prefix! => [(v(4), v(3), 3), (v(4), 2.0, 3)], :add_squares_prefix! => [(v(4), v(3), 3, v(4)), (v(4), 2.0, 3, v(4))],
    :add_product_entries! => [(v(3), v(3), 2.0)])

"Bit for bit the same, also inside of a triangle or a factorization."
same(a, b) = typeof(a) === typeof(b) && (a isa Array ? size(a) == size(b) && all(k -> same(a[k], b[k]), eachindex(a)) :
    isbits(a) || a isa Union{Symbol,Function} ? a === b : all(k -> same(getfield(a, k), getfield(b, k)), 1:nfields(a)))

# Kernels whose gradient hands their own inputs to such a function as a later argument, and others that got copies.
@kernel product(q::V, A::M, B::M) = begin; lp::Float64 = sum(abs2, A * (B * q)); end
@kernel solved(q::V, A::M, B::M) = begin; lp::Float64 = -sum(abs2, UpperTriangular(A) \ (B * q)) / 2 - logdet(UpperTriangular(A)); end
@kernel factored(q::V, A::M, B::M) = begin
    C = cholesky(Symmetric(A))
    lp::Float64 = -dot(q, C \ q) / 2 - logdet(C) / 2 + sum(abs2, B * B')
end
@kernel largest(q::V, A::M, B::M) = begin; lp::Float64 = maximum(q) * sum(maximum(A; dims = 2)) - minimum(B) + sum(q[2:end]); end
@kernel columns(q::V, A::M, B::M) = begin; lp::Float64 = sum(sin, A .- q) + sum(cos, B .* q') + sum(sum(exp.(A .* B); dims = 1) .* q'); end
@kernel by_index(q::V, A::M, B::M, k::Vector{Int}) = begin; lp::Float64 = sum(q[k] .* q) + sum(abs2, A[k, :]) + sum(cumsum(q)) + sum(diag(B) .* q[k]); end
@kernel in_a_loop(q::V, A::M, B::M, k::Vector{Int}) = begin
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(k)
            s += dot(view(A, :, i), q) * maximum(B[k[i], :]) + q[k[i]]
        end
        s
    end
end
const GRADIENTS = [(product, (:q, :A, :B)), (solved, (:q, :A, :B)), (factored, (:q, :A, :B)), (largest, (:q, :A, :B)), (columns, (:q, :A, :B)),
    (by_index, (:q, :A, :B)), (in_a_loop, (:q, :A, :B))]
points(kernel, n) = (v(n), spd(n), m(n, n), [mod1(3i, n) for i in 1:n])[1:length(kernel.have_names)]

# Data whose entries are no numbers, beside an active vector.
@kernel places(q::V, A::Matrix{CartesianIndex{2}}) = begin; lp::Float64 = diag(A)[1][1] * q[1]; end
@kernel missings(q::V, A::Matrix{Union{Missing,Float64}}) = begin; lp::Float64 = length(diag(A)) * q[1]; end
@kernel places_in_a_loop(q::V, A::Matrix{CartesianIndex{2}}) = begin
    lp::Float64 = begin; s = 0.0; for i in 1:2; w = vec(A[i:i, :]); s += w[1][1] * q[i]; end; s; end
end
# A helper that copies entries, which are arrays, with a function of the package.
import ReactiveKernelsDerivatives
@traceable changed_entry(y) = (z = ReactiveKernelsDerivatives.copy_entries!(similar(y), y); z[1][1] = 9.0; z[1][1] + z[2][1])
@kernel shared_entries(y::Vector{Vector{Float64}}) = begin; a::Float64 = changed_entry(y); lp::Float64 = a + 100 * y[1][1]; end

# An author's own: the core copies what it may write, as before.
raise!(x, y) = (x[1] += y[1]; y[2] = 0.0; sum(x) + sum(y))
@kernel raised(q::V, y::V) = begin
    first_::Float64 = raise!(copy(q), y)
    second::Float64 = sum(q .* y)
    lp::Float64 = first_ + second
end
end

const RECORDED = let found = Pair{Function,Any}[]
    # The table itself, so that a function recorded later is asked for here too.
    for method in methods(ReactiveKernels._traceable_form)
        F, key = Base.unwrap_unionall(method.sig).parameters[2:3]
        key === Val{:writes} && push!(found, F.parameters[1].instance => ReactiveKernels._traceable_form(F.parameters[1], Val(:writes)))
    end
    filter(((f, _),) -> parentmodule(f) === ReactiveKernelsDerivatives, found)
end
"The position of the argument written, or `nothing` for the number returned by a `gives_number!` record."
function recorded_position((names, body, _))
    body === 0 && return nothing
    store = body.args[findfirst(x -> Meta.isexpr(x, :(=)), body.args)]
    something(findfirst(==(store.args[1].args[1]), names))
end
@testset "what each function writes is what is recorded" begin
    @test length(RECORDED) >= 35
    @test sort!([nameof(f) for (f, _) in RECORDED]) == sort!(collect(keys(Written.CALLS)))
end
@testset "$(nameof(f)) writes only what is recorded" for (f, record) in RECORDED
    calls, at = Written.CALLS[nameof(f)], recorded_position(record)
    @test Set(which(f, map(Core.Typeof, args)) for args in calls) == Set(methods(f))
    for args in calls
        given = deepcopy(args)
        result = f(given...)
        if at === nothing
            @test result isa Number
            @test all(k -> isequal(given[k], args[k]), eachindex(args))
            if f === ReactiveKernelsDerivatives.of_kind
                @test typeof(result) === typeof(first(args))
                # Each example is exactly representable in the target type.
                @test isequal(result, last(args))
            end
            continue
        end
        # `add_all!` stands as a statement and gives nothing.
        @test result === given[at] || result === nothing
        @test !Written.same(given[at], args[at])
        @test all(k -> k == at || Written.same(given[k], args[k]), eachindex(args))
    end
end
@testset "entries that are arrays are shared, and the core knows it" begin
    kernel, given = Written.shared_entries, [[1.0], [2.0]]
    for f in (prepare(kernel), prepare_nonallocating(kernel, given))
        # The helper writes into an entry that both arrays would hold.
        @test f(given) == 9.0 + 2.0 + 100 * 1.0
        @test given == [[1.0], [2.0]]
    end
end
@testset "a solve that could write into its matrix is not taken" begin
    # Since Julia 1.11 one with a `Tridiagonal` does. It could throw a `MethodError` after that, so none is asked for.
    U = Tridiagonal([0.1, 0.2], [4.0, 5.0, 6.0], [0.3, 0.4])
    @test !applicable(ReactiveKernelsDerivatives.solve_both_sides!, U, Written.m(3, 3))
    @test applicable(ReactiveKernelsDerivatives.solve_both_sides!, UpperTriangular(Written.m(3, 3)), Written.m(3, 3))
end
@testset "data without numbers in it is still taken: $name" for (name, kernel, A, value, slope) in (
        (:places, Written.places, fill(CartesianIndex(2, 1), 2, 2), 6.0, [2.0, 0.0]),
        (:missings, Written.missings, Union{Missing,Float64}[3.0 missing; 1.0 2.0], 6.0, [2.0, 0.0]),
        (:places_in_a_loop, Written.places_in_a_loop, fill(CartesianIndex(2, 1), 2, 2), 16.0, [2.0, 2.0]))
    g, q = gradient_kernel(kernel; active = :q), [3.0, 5.0]
    @test prepare(g)(q, A) == (value, slope)
    @test prepare_nonallocating(g, q, A)(q, A) == (value, slope)
end
@testset "a gradient leaves its inputs as they were, without a copy of them: $(kernel_name)" for (kernel_name, (kernel, active)) in
        zip((:product, :solved, :factored, :largest, :columns, :by_index, :in_a_loop), Written.GRADIENTS)
    g = gradient_kernel(kernel; active, want = :lp)
    steps = plan(g)
    @test ReactiveKernels._owned_inputs(steps) === steps
    before = Written.points(kernel, 4)
    fresh, reusing = prepare(g), prepare_nonallocating(g, before...)
    for n in (4, 7), f in (fresh, reusing)
        points = Written.points(kernel, n)
        given = deepcopy(points)
        one = deepcopy(f(given...))
        @test Written.same(given, points)
        # Nothing of the first call is left in the second.
        @test all(map(isequal, Tuple(deepcopy(f(given...))), Tuple(one)))
        @test Written.same(given, points)
    end
end
@testset "a function of the author's gets its copy" begin
    kernel = extract(Written.raised; want = :lp)
    steps = plan(kernel)
    @test ReactiveKernels._owned_inputs(steps) !== steps
    q, y = [1.0, 2.0], [3.0, 4.0]
    for f in (prepare(kernel), prepare_nonallocating(kernel, q, y)), _ in 1:2
        @test f(q, y) == 20.0
        @test q == [1.0, 2.0] && y == [3.0, 4.0]
    end
end
