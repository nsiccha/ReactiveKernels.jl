# Triangles, symmetric matrices, Cholesky factorizations and solves with them. Toy
# data. Each gradient is compared with a central difference of the density itself
# and, where Enzyme takes the density, with Enzyme.

using ReactiveKernels, ReactiveKernelsDerivatives, Test, LinearAlgebra
import ReactiveKernelsJS, MutatingFunctions, Enzyme
import ReactiveKernelsWGSL
using DifferentiationInterface: AutoEnzyme
using ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice

include("triangle_sums.jl")

module Matrices
using ReactiveKernels, LinearAlgebra
const V, M = Vector{Float64}, Matrix{Float64}
const DISTANCES = Dict{Int,M}(n => M([abs2(i - j) / 4 for i in 1:n, j in 1:n]) for n in (1, 4, 150))

@kernel normal_factor(A::M, m::V, y::V) = begin
    z = LowerTriangular(A) \ (y .- m)
    lp::Float64 = -sum(abs2, z) / 2 - sum(log, diag(A))
end
@kernel normal_covariance(A::M, m::V, y::V) = begin
    r = y .- m
    C = cholesky(Symmetric(A))
    lp::Float64 = -dot(r, C \ r) / 2 - sum(log, diag(C.factors))
end
@kernel normal_lower_triangle(A::M, m::V, y::V) = begin
    r = y .- m
    C = cholesky(Symmetric(A, :L))
    lp::Float64 = -dot(r, C \ r) / 2 - logdet(C) / 2
end
@kernel normal_checked(A::M, m::V, y::V) = begin
    L = rk_cholesky_lower(A)
    z = L \ (y .- m)
    lp::Float64 = -sum(abs2, z) / 2 - sum(log, diag(L))
end
@kernel normal_precision(A::M, m::V, y::V) = begin
    z = transpose(LowerTriangular(A)) * (y .- m)
    lp::Float64 = -sum(abs2, z) / 2 + sum(log, diag(A))
end
@kernel lower_of_factor(A::M, m::V, y::V) = begin
    L = cholesky(Symmetric(A)).L
    f = L * m
    lp::Float64 = -sum(abs2, y .- f) / 2 + logdet(L)
end
@kernel upper_of_factor(A::M, m::V, y::V) = begin
    U = cholesky(Symmetric(A)).U
    lp::Float64 = sum(sin, U * m) + sum(abs2, U' \ y) + sum(abs2, U)
end
@kernel lower_inline(K::M, m::V, y::V) = begin
    z = cholesky(Symmetric(K)).L \ (y .- m)
    lp::Float64 = sum(abs2, z)
end
@kernel lower_named(K::M, m::V, y::V) = begin
    L = cholesky(Symmetric(K)).L
    z = L \ (y .- m)
    lp::Float64 = sum(abs2, z)
end
@kernel upper_inline(K::M, m::V, y::V) = begin
    z = cholesky(Symmetric(K)).U \ (y .- m)
    lp::Float64 = sum(abs2, z)
end
@kernel upper_named(K::M, m::V, y::V) = begin
    U = cholesky(Symmetric(K)).U
    z = U \ (y .- m)
    lp::Float64 = sum(abs2, z)
end
@kernel product_inline(K::M, m::V, y::V) = begin
    z = cholesky(Symmetric(K)).L * (y .- m)
    lp::Float64 = sum(abs2, z)
end
@kernel product_named(K::M, m::V, y::V) = begin
    L = cholesky(Symmetric(K)).L
    z = L * (y .- m)
    lp::Float64 = sum(abs2, z)
end
@kernel chosen_factor(K::M, v::V, name::Symbol) = begin
    z = getproperty(cholesky(Symmetric(K)), name) \ v
    lp::Float64 = sum(abs2, z)
end

# The property can even have the same name as a field of a different type.
struct Scale
    weight::V
end
Base.getproperty(s::Scale, name::Symbol) = name === :weight ? first(getfield(s, :weight)) : getfield(s, name)
@kernel weighted(x::Float64, s::Scale) = begin
    lp::Float64 = s.weight * x
end

struct HiddenWeight
    weight::Float64
end
Base.getproperty(h::HiddenWeight, k::Symbol) = k === :weight ? Base.inferencebarrier(getfield(h, :weight)) : getfield(h, k)
@kernel hidden_weight(x::Float64, h::HiddenWeight) = begin
    lp::Float64 = x * h.weight
end
@kernel guarded_arm(x::Float64, h::HiddenWeight, take::Bool) = begin
    lp::Float64 = take ? h.weight * x : -x
end
@kernel in_loop(x::Float64, h::HiddenWeight, n::Int) = begin
    lp::Float64 = begin
        t = 0.0
        for i in 1:n
            t += x * h.weight
        end
        t
    end
end

# The result can even change type from one call to the next.
struct ChangingWeight
    weight::Float64
    whole::Bool
end
Base.getproperty(h::ChangingWeight, k::Symbol) = k === :weight && getfield(h, :whole) ? 3 : getfield(h, k)
@kernel changing_weight(x::Float64, h::ChangingWeight) = begin
    lp::Float64 = x * h.weight
end
@kernel type_of_weight(x::Float64, h::ChangingWeight) = begin
    lp::Float64 = typeof(h.weight) === Float64 ? x : -x
end
@kernel type_of_named_weight(x::Float64, h::ChangingWeight) = begin
    w = h.weight
    lp::Float64 = typeof(w) === Float64 ? x : -x
end
@kernel added_weight(x::Float64, h::ChangingWeight) = begin
    lp::Float64 = x + h.weight
end
@kernel weight_alone(x::Float64, h::ChangingWeight) = begin
    lp::Float64 = zero(x) + h.weight
end

@kernel upper_solve(A::M, m::V, y::V) = begin
    z = UpperTriangular(A) \ (y .- m)
    lp::Float64 = -sum(abs2, z) / 2 - logdet(UpperTriangular(A))
end
@kernel many_right_sides(A::M, m::V, y::V) = begin
    R = y * m'
    C = cholesky(Symmetric(A))
    lp::Float64 = sum(sin, C \ R) + sum(cos, LowerTriangular(A) \ R)
end
# A structure in a call that knows nothing of it.
@kernel sum_of_triangle(A::M, m::V, y::V) = begin
    lp::Float64 = sum(LowerTriangular(A)) + sum(UpperTriangular(A)) * y[1] + sum(tril(A) .* triu(A))
end
@kernel triangle_by_entry(A::M, m::V, y::V) = begin
    B = y * m'
    lp::Float64 = sum(LowerTriangular(A) .* B) + sum(exp, LowerTriangular(A)) + sum(abs2, UpperTriangular(A))
end
@kernel symmetric_entries(A::M, m::V, y::V) = begin
    S = Symmetric(A)
    lp::Float64 = S[2, 1] * y[1] + S[1, 2] + S[2, 2] + sum(S) + sum(sin, Symmetric(A, :L))
end
@kernel symmetric_product(A::M, m::V, y::V) = begin
    lp::Float64 = dot(y, Symmetric(A) * m) + sum(sin, Symmetric(A, :L) * y)
end
@kernel scaled_triangle(A::M, m::V, y::V) = begin
    L = exp(y[1]) * LowerTriangular(A)
    lp::Float64 = sum(sin, L * m) + sum(abs2, (L * 2) \ y) - sum(sin, -L) + sum(L / 3)
end
@kernel used_twice(A::M, m::V, y::V) = begin
    L = LowerTriangular(A)
    z = L \ y
    lp::Float64 = sum(sin, A) + sum(sin, z) + sum(cos, L * m) + logdet(cholesky(Symmetric(A)))
end
@kernel shared_cotangent(A::M, m::V, y::V) = begin
    L = rk_cholesky_lower(A)
    K = L * transpose(L) + Symmetric(A)
    lp::Float64 = logdet(cholesky(Symmetric(K))) + sum(abs2, L)
end
@kernel diagonal_matrix(A::M, m::V, y::V) = begin
    D = Diagonal(m)
    lp::Float64 = sum(sin, D * y) + sum(cos, D * A) + sum(abs2, A * Diagonal(A)) + sum(sin, Matrix(D))
end
@kernel factor_in_branch(A::M, m::V, y::V) = begin
    C = y[1] > 0 ? cholesky(Symmetric(A)) : cholesky(Symmetric(2 .* A))
    lp::Float64 = logdet(C)
end
@kernel from_parameters(A::M, m::V, y::V) = begin
    K = exp(m[1]) .* exp.(-exp(y[1]) .* DISTANCES[length(m)]) .+ 0.5 .* Matrix(I, length(m), length(m))
    lp::Float64 = -dot(y, cholesky(K) \ y) / 2 - logdet(cholesky(K)) / 2
end
@kernel diagonal_of_wrapped(A::M, m::V, y::V) = begin
    L = LowerTriangular(A)
    lp::Float64 = sum(Diagonal(L)) + sum(sin, Diagonal(L) * y) + sum(cos, Diagonal(Symmetric(A))) +
        sum(Diagonal(cholesky(Symmetric(A)).L) * m) + sum(sin, diag(Diagonal(y))) + sum(exp, diag(copy(Symmetric(A, :L))))
end
# Only the value of `S` says which triangle its factorization reads.
@kernel triangle_unseen(A::M, m::V, y::V) = begin
    S = copy(Symmetric(A, :L))
    C = cholesky(S)
    lp::Float64 = -dot(y, C \ y) / 2 - logdet(C) / 2 + sum(sin, C \ m) + logdet(cholesky(Symmetric(Symmetric(A, :L))))
end
@kernel row_times_matrix(A::M, m::V, y::V) = begin
    lp::Float64 = sum(m' * A) + (m' * A) * y + sum(sin, y' * LowerTriangular(A))
end
const KERNELS = (; diagonal_of_wrapped, triangle_unseen, row_times_matrix, normal_factor, normal_covariance, normal_lower_triangle, normal_checked, normal_precision,
    lower_of_factor, upper_of_factor, upper_solve, many_right_sides, sum_of_triangle, triangle_by_entry,
    symmetric_entries, symmetric_product, scaled_triangle, used_twice, shared_cotangent, diagonal_matrix, factor_in_branch, from_parameters)
end

# Positive definite whichever triangle is read, and the two triangles differ.
matrix_of(n) = Float64[(i == j) * (2.5 + i / n) + sin(i + 2j) / n for i in 1:n, j in 1:n]
points_of(n) = (matrix_of(n), Float64[cos(i) for i in 1:n], Float64[1 / 2 + sin(i) for i in 1:n])

include("differences.jl")
isdefined(@__MODULE__, :shader_unless) || include("shaders.jl")
const M64, M32 = Matrix{Float64}, Matrix{Float32}

# A program with buffers can add a sum up in a loop that the core joins, in the loop's own order and without rounding each
# product first. The last digits of a slope that is such a sum can differ then, and whether they do depends on the numbers
# and on the processor. The core compares its own programs in the same way and within the same limit
# (`test/test_nonallocating_reduced_broadcasts.jl` there). Without such a loop every bit has to agree.
has_joined_loop(k) = occursin("_joined_run", string(code_expr(k)))
same_sum(a, b) = isequal(a, b) || isapprox(a, b; rtol = 8 * eps(typeof(b)) * 32)
same_slopes(a, b, joined) = joined ? size(a) == size(b) && all(map(same_sum, a, b)) : isequal(a, b)

module MatrixShifts
using ReactiveKernels, LinearAlgebra
const V, M = Vector{Float64}, Matrix{Float64}
@kernel last_shift(q::V, y::V) = begin
    S = q * q' + y * y' + 2.0 * I
    lp::Float64 = sum(abs2, S)
end
@kernel first_shift(q::V, y::V) = begin
    lp::Float64 = sum(abs2, 2.0 * I + q * q' + y * y')
end
@kernel middle_shift(q::V, y::V) = begin
    lp::Float64 = sum(abs2, q * q' + 2.0 * I + y * y')
end
@kernel four_terms(q::V, y::V) = begin
    lp::Float64 = sum(abs2, Symmetric(q * q') + q[1] * I + y * y' + I)
end
@kernel mixed(A::M, B::Matrix{Int}) = begin
    lp::Float64 = sum(abs2, A + B + I)
end
@kernel in_loop(A::M, B::M, w::V) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(w)
            t += sum(A + B + I) * w[i]
        end
        t
    end
end
@kernel two_shifts(q::V, A::M) = begin
    lp::Float64 = sum(q[1] * I + q[2] * I + A)
end

# The first binary + has a method of the author's.
struct Twice <: AbstractMatrix{Float64} end
Base.size(::Twice) = (2, 2)
Base.getindex(::Twice, i::Int, j::Int) = 2.0
Base.:+(A::M, ::Twice) = 2 .* A
@kernel own(A::M, B::Twice) = begin
    lp::Float64 = sum(A + B + I)
end
end

@testset "a diagonal shift in a sum of three or more matrices" begin
    for (kernel, f) in ((MatrixShifts.last_shift, (q, y) -> sum(abs2, q * q' + y * y' + 2.0 * I)),
                        (MatrixShifts.first_shift, (q, y) -> sum(abs2, 2.0 * I + q * q' + y * y')),
                        (MatrixShifts.middle_shift, (q, y) -> sum(abs2, q * q' + 2.0 * I + y * y')),
                        (MatrixShifts.four_terms, (q, y) -> sum(abs2, Symmetric(q * q') + q[1] * I + y * y' + I)))
        g = gradient_kernel(kernel; active = (:q, :y))
        run = prepare(g)
        for n in (1, 3)
            _, q, y = points_of(n)
            value, dq, dy = run(q, y)
            @test value ≈ f(q, y)
            @test close_to(dq, difference(f, (q, y), 1); tolerance = 1e-8)
            @test close_to(dy, difference(f, (q, y), 2); tolerance = 1e-8)
        end
    end
    g = gradient_kernel(MatrixShifts.mixed; active = :A)
    mixed = prepare(g)
    # (1e16 - 1e16) + 1 gives 1. Adding 1 to the second term first gives 0.
    A, B = fill(1e16, 1, 1), fill(-10^16, 1, 1)
    @test mixed(A, B) == (1.0, fill(2.0, 1, 1))
    @test mixed(zeros(0, 0), zeros(Int, 0, 0)) == (0.0, zeros(0, 0))
    @test_throws DimensionMismatch zeros(2, 3) + zeros(Int, 2, 3) + I
    @test_throws DimensionMismatch mixed(zeros(2, 3), zeros(Int, 2, 3))

    A, B = matrix_of(2), ones(2, 2)
    loop = prepare(gradient_kernel(MatrixShifts.in_loop; active = :A))
    for w in (Float64[], [0.5], [2.0, -0.5, 1.0])
        value, slope = loop(A, B, w)
        f(X) = sum((sum(X + B + I) * wi for wi in w); init = 0.0)
        @test value ≈ f(A)
        @test close_to(slope, difference(f, (A,), 1); tolerance = 1e-8)
    end
    # Julia's three-argument + can pass A to the author's binary method.
    # Keep the check for writes to an input described in gradient_kernel.
    @test A + MatrixShifts.Twice() + I == 2 .* A + I
    @test_throws "`+` gets an array beside a `Twice`" gradient_kernel(MatrixShifts.own; active = :A)
    # Until the reverse can read a combined active shift, it must not discard either slope.
    @test_throws "a multiple of `I` that is not written as `s * I`" gradient_kernel(MatrixShifts.two_shifts; active = :q)
end

@testset "properties in an expression" begin
    for (inline, named) in ((Matrices.lower_inline, Matrices.lower_named),
                            (Matrices.upper_inline, Matrices.upper_named),
                            (Matrices.product_inline, Matrices.product_named))
        density = prepare(extract(inline; want = :lp))
        g = gradient_kernel(inline; active = :m)
        split = gradient_kernel(named; active = :m)
        passed, separate = prepare(g), prepare(split)
        both = prepare(gradient_kernel(inline; active = (:K, :m)))
        both_named = prepare(gradient_kernel(named; active = (:K, :m)))
        for n in (2, 4)
            K, m, y = args = points_of(n)
            value, dm = passed(args...)
            @test value ≈ density(args...)
            @test close_to(dm, difference(density, args, 2); tolerance = 1e-8)
            @test separate(args...) == (value, dm)
            @test prepare(g; bound = (; K))(m, y) == (value, dm)
            @test prepare(split; bound = (; K))(m, y) == (value, dm)
            primal, dK, slope = both(args...)
            @test primal ≈ value
            @test slope ≈ dm
            @test close_to(dK, difference(density, args, 1); tolerance = 1e-8)
            @test both_named(args...) == (primal, dK, slope)
        end
    end
    @test prepare(gradient_kernel(Matrices.weighted; active = :x))(2.0, Matrices.Scale([3.5])) == (7.0, 3.5)

    # A name supplied at run time can select either triangle. The reverse needs a concrete type for the solve.
    @test_throws "the type of the result of `getproperty` does not follow from its arguments' types" gradient_kernel(Matrices.chosen_factor; active = :v)
end

@testset "a getter whose result type is not known" begin
    g = gradient_kernel(Matrices.hidden_weight; active = :x)
    h = Matrices.HiddenWeight(3.5)
    passed = prepare(g)
    @test passed(2.0, h) === (7.0, 3.5)
    @test passed(2.0, Matrices.HiddenWeight(-1.5)) === (-3.0, -1.5)
    @test prepare(g; bound = (; h))(2.0) === (7.0, 3.5)

    arm = prepare(gradient_kernel(Matrices.guarded_arm; active = :x))
    loop = prepare(gradient_kernel(Matrices.in_loop; active = :x))
    @test arm(2.0, h, false) === (-2.0, -1.0)
    @test arm(2.0, h, true) === (7.0, 3.5)
    @test loop(2.0, h, 0) === (0.0, 0.0)
    @test loop(2.0, h, 3) === (21.0, 10.5)

    # The same prepared calls must follow the getter as its result changes type.
    fractional, whole = Matrices.ChangingWeight(3.5, false), Matrices.ChangingWeight(3.5, true)
    for (kernel, floating, integer) in ((Matrices.changing_weight, (7.0, 3.5), (6.0, 3.0)),
                                       (Matrices.type_of_weight, (2.0, 1.0), (-2.0, -1.0)),
                                       (Matrices.type_of_named_weight, (2.0, 1.0), (-2.0, -1.0)),
                                       (Matrices.added_weight, (5.5, 1.0), (5.0, 1.0)),
                                       (Matrices.weight_alone, (3.5, 0.0), (3.0, 0.0)))
        grad = gradient_kernel(kernel; active = :x)
        both, slope = prepare(grad), prepare(grad; want = :x_bar)
        for (holder, expected) in ((whole, integer), (fractional, floating), (whole, integer))
            @test both(2.0, holder) == expected
            @test slope(2.0, holder) == last(expected)
        end
    end
end

@testset "a structured matrix" begin
@testset "$name, $n rows" for (name, kernel) in pairs(Matrices.KERNELS), n in (4, 1, 150)
    n == 1 && name === :symmetric_entries && continue
    args = points_of(n)
    g = gradient_kernel(kernel; active = (:A, :m, :y))
    value, slopes... = prepare(g)(args...)
    density = prepare(extract(kernel; want = :lp))
    f(args...) = density(args...)
    @test value ≈ f(args...)
    for k in 1:3
        if n < 150
            @test close_to(slopes[k], difference(f, args, k); tolerance = 1e-8)
        else
            # Here two blocks of the reverse run and more: one difference along a direction.
            towards = [sin(3i) / sqrt(length(args[k])) for i in LinearIndices(args[k])]
            along(h) = f(args[1:k-1]..., args[k] .+ h .* towards, args[k+1:end]...)
            h = 1e-3
            expected = (8 * (along(h) - along(-h)) - (along(2h) - along(-2h))) / 12h
            @test dot(slopes[k], towards) ≈ expected rtol = 1e-7 atol = 1e-7
        end
    end
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = (:A, :m, :y), want = :lp)(args...)
    if name === :sum_of_triangle
        # By hand: Enzyme 0.13.233 has another slope.
        A, m, y = args
        true_ones = ([(i >= j) + (i <= j) * y[1] + (i == j) * 2A[i, j] for i in 1:n, j in 1:n], zero(m), [k == 1 ? sum(UpperTriangular(A)) : 0.0 for k in 1:n])
        like_enzyme(slopes, Tuple(theirs[2]), true_ones)
    else
        @test all(close_to(a, b; tolerance = 1e-11) for (a, b) in zip(slopes, Tuple(theirs[2])))
    end
end

@testset "no bytes, and the buffers follow the sizes: $name" for (name, kernel) in pairs(Matrices.KERNELS)
    g = gradient_kernel(kernel; active = (:A, :m, :y))
    fresh, reusing = prepare(g), prepare_nonallocating(g, points_of(4)...)
    reusing(points_of(4)...)
    # The value may be added up in another order.
    # `copy` of a symmetric matrix has no buffer, in the density neither: one matrix.
    copies(points) = name in (:diagonal_of_wrapped, :triangle_unseen) ? allocated(copy, points[1:1]) : 0
    joined = has_joined_loop(reusing)
    alike(ours, theirs) = ours[1] ≈ theirs[1] && all(((a, b),) -> same_slopes(a, b, joined), zip(Tuple(ours)[2:end], Tuple(theirs)[2:end]))
    @test allocated(reusing, points_of(4)) <= copies(points_of(4))
    first_ones = deepcopy(reusing(points_of(4)...))
    @test alike(first_ones, fresh(points_of(4)...))
    other = map(x -> x .* 1.25, points_of(4))
    @test alike(deepcopy(reusing(other...)), fresh(other...))
    @test alike(deepcopy(reusing(points_of(150)...)), fresh(points_of(150)...))
    @test allocated(reusing, points_of(150)) <= copies(points_of(150))
    # The same program with the same numbers, in every bit: nothing is left from the call before.
    @test all(map(isequal, Tuple(deepcopy(reusing(points_of(4)...))), Tuple(first_ones)))
end

# These read `y[1]`, `m[1]` or an entry of `A`.
reads_an_entry = (:symmetric_entries, :scaled_triangle, :factor_in_branch, :from_parameters, :sum_of_triangle)
@testset "no rows at all: $name" for (name, kernel) in pairs(Matrices.KERNELS)
    name in reads_an_entry && continue
    g, args = gradient_kernel(kernel; active = (:A, :m, :y)), points_of(0)
    reusing = prepare_nonallocating(g, args...)
    # All but these four have a mapped sum, such as `sum(log, x)`, that Julia refuses for no numbers. The gradient throws there as the density does.
    is_zero, density = name in (:normal_lower_triangle, :lower_of_factor, :upper_solve, :shared_cotangent), prepare(kernel; want = :lp)
    is_zero ? (@test density(args...) == 0) : @test_throws "reducing over an empty collection" density(args...)
    for slope in (prepare(g), reusing)
        if !is_zero
            @test_throws "reducing over an empty collection" slope(args...)
            @test_throws ArgumentError slope(args...)
            continue
        end
        value, slopes... = slope(args...)
        @test value == 0
        @test map(size, slopes) == ((0, 0), (0,), (0,))
    end
    joined = has_joined_loop(reusing)
    @test all(((a, b),) -> same_slopes(a, b, joined), zip(Tuple(deepcopy(reusing(points_of(4)...)))[2:end], Tuple(prepare(g)(points_of(4)...))[2:end]))
end

@testset "`Matrix{T}(…)` keeps its `T`" begin
    @kernel typed(A::Matrix{Float32}, s::Float32) = begin
        lp::Float64 = sum(Matrix{Float64}(LowerTriangular(A)) ./ 3) + sum(Matrix{Float32}(I, 2, 2) ./ 3 .* A) +
            sum(sin, A .+ s .* Matrix{Float64}(I, 2, 2)) + sum(Matrix(LowerTriangular(A)) ./ 3)
    end
    @kernel by_another_name(A::Matrix{Float32}, s::Float32) = begin
        lp::Float64 = sum(M64(LowerTriangular(A)) ./ 3) + sum(M32(I, 2, 2) ./ 3 .* A) +
            sum(sin, A .+ s .* M64(I, 2, 2)) + sum(Matrix(LowerTriangular(A)) ./ 3)
    end
    A, s = Float32[1.1 0.2; 0.7 2.3], 0.4f0
    @test Tuple(prepare(gradient_kernel(by_another_name; active = (:A, :s)))(A, s)) == Tuple(prepare(gradient_kernel(typed; active = (:A, :s)))(A, s))
    value, A_bar, s_bar = prepare(gradient_kernel(typed; active = (:A, :s)))(A, s)
    @test value === prepare(extract(typed; want = :lp))(A, s)
    exact = cos.(Float64.(A) .+ s .* [1 0; 0 1])
    @test A_bar isa Matrix{Float32}
    @test A_bar ≈ exact .+ [1 0; 2/3 1] rtol = 1e-6
    @test s_bar isa Float32
    @test s_bar ≈ exact[1, 1] + exact[2, 2] rtol = 1e-6
end

# `cholesky(K)` and what the reverse takes from it are written once each.
@testset "a factorization that is written twice runs once" begin
    @kernel by_entries(A::Matrix{Float64}, y::Vector{Float64}) = begin
        lp::Float64 = sum(sin, cholesky(Symmetric(A)).L * y) + logdet(cholesky(Symmetric(A)))
    end
    for (kernel, active, back, other) in ((Matrices.from_parameters, (:m, :y), "add_inverse!(", "factor_back!("),
            (by_entries, (:A, :y), "factor_back!(", "add_inverse!("))
        written = join((string(r.source) for r in gradient_kernel(kernel; active).graph.recipes), "\n")
        @test count("cholesky(", written) == count(back, written) == 1
        @test !occursin(other, written)
    end
    A, _, y = points_of(4)
    density = prepare(extract(by_entries; want = :lp))
    _, A_bar, y_bar = prepare(gradient_kernel(by_entries; active = (:A, :y)))(A, y)
    @test close_to(A_bar, difference(density, (A, y), 1); tolerance = 1e-8)
    @test close_to(y_bar, difference(density, (A, y), 2); tolerance = 1e-8)
end

# The gradient of a normal density needs its factor for a solve and an inverse only.
@testset "no way back through the factorization where none is needed" begin
    written(name) = join((string(r.source) for r in gradient_kernel(Matrices.KERNELS[name]; active = (:A, :m, :y)).graph.recipes), "\n")
    for name in (:normal_covariance, :normal_lower_triangle, :normal_checked)
        @test !occursin("factor_back!", written(name))
    end
    @test occursin("factor_back!", written(:lower_of_factor))
end

@testset "`s .* Matrix(I, n, n)` has to have the size of what it is added to" begin
    @kernel jitter(A::Matrix{Float64}, s::Float64, n::Int) = begin
        lp::Float64 = sum(sin, A .+ s .* Matrix(I, n, n)) + sum(cos, exp(s) .* Matrix(I, n, n) .+ A)
    end
    g, A = prepare(gradient_kernel(jitter; active = (:A, :s))), matrix_of(4)
    f(A, s, n) = Base.invokelatest(prepare(extract(jitter; want = :lp)), A, s, n)
    _, A_bar, s_bar = g(A, 0.3, 4)
    @test close_to(A_bar, difference(f, (A, 0.3, 4), 1); tolerance = 1e-8)
    @test s_bar ≈ (f(A, 0.3 + 1e-5, 4) - f(A, 0.3 - 1e-5, 4)) / 2e-5 rtol = 1e-7
    @test_throws DimensionMismatch g(A, 0.3, 3)
end

# `1.0I` is `1.0 * I`, and other numbers in its place count.
@testset "`Matrix(s * I, n, n)`" begin
    @kernel multiples(q::Vector{Float64}, B::Matrix{Float64}, n::Int) = begin
        lp::Float64 = sum(sin, Matrix(exp(q[1]) * I, n, n) .+ B) + sum(cos, Matrix(2.5I, n, n) .* q[2]) +
            sum(Matrix{Float64}(2I, n, n) .* B) * q[3] + sum(exp, q[1] .* B .+ q[2] .* Matrix(1.0I, n, n))
    end
    # A `Bool` is a number like any other, and the matrix need not be square.
    @kernel flags(q::Vector{Float64}, B::Matrix{Float64}, n::Int) = begin
        on::Bool = q[1] > 0
        lp::Float64 = sum(Matrix(on * I, n, n) .* B) * q[1] + sum(sin, Matrix{Float64}((q[2] > 1) * I, n, n) .+ q[2] .* B) +
            sum(exp, Matrix(q[3] * I, n, 3)) + sum(Matrix(q[2] * I, 2, n))
    end
    for (kernel, n, sign) in ((multiples, 4, 1), (multiples, 1, 1), (flags, 4, 1), (flags, 4, -1), (flags, 1, 1), (flags, 1, -1))
        g, q, B = gradient_kernel(kernel; active = :q), sign .* [0.1, 0.2, -1.0], matrix_of(n)
        f(q, B, n) = Base.invokelatest(prepare(extract(kernel; want = :lp)), q, B, n)
        value, slope = prepare(g)(q, B, n)
        @test value ≈ f(q, B, n)
        @test close_to(slope, difference(f, (q, B, n), 1); tolerance = 1e-8)
        theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(q, B, n)
        @test close_to(slope, theirs[2]; tolerance = 1e-11)
        reusing = prepare_nonallocating(g, q, B, n)
        reusing(q, B, n)
        @test allocated(reusing, (q, B, n)) == 0
    end
    # The unit matrix is kept from call to call, in the entries that the author names. The one of 32
    # bits meets `B` with a dot: Julia 1.10 makes buffers of its own for a product of two types.
    @kernel times_unit(q::Vector{Float64}, B::Matrix{Float64}, n::Int) = begin
        lp::Float64 = sum(sin, (q[1] .* B) * Matrix(1.0I, n, n)) + q[2] * sum(B .* Matrix{Float32}(I, n, n))
    end
    for n in (3, 1)
        q, B = [0.3, 1.7], matrix_of(n)
        reusing = prepare_nonallocating(gradient_kernel(times_unit; active = :q), q, B, n)
        value, slope = reusing(q, B, n)
        @test value ≈ sum(sin, 0.3 .* B) + 1.7 * tr(B)
        @test slope ≈ [sum(B .* cos.(0.3 .* B)), tr(B)]
        @test allocated(reusing, (q, B, n)) == 0
    end
    # Beside the diagonal there are zeros, also for an infinite number on it.
    @kernel infinite(q::Vector{Float64}, B::Matrix{Float64}) = begin
        lp::Float64 = sum(exp, Matrix(q[1] * I, 3, 3) .* 1.0) + sum(B) * q[2]
    end
    @test prepare(gradient_kernel(infinite; active = :q))([-Inf, 2.0], ones(3, 3)) == (6 + 18, [0, 9])
    # The number on the diagonal is added in place, without a second matrix.
    @kernel covariance(q::Vector{Float64}, B::Matrix{Float64}) = begin
        K::Matrix{Float64} = exp(q[1]) .* B .+ exp(q[2]) .* Matrix(1.0I, 4, 4) .+ Matrix(exp(q[3]) * I, 4, 4)
        lp::Float64 = logdet(cholesky(Symmetric(K)))
    end
    written = join((string(r.source) for r in gradient_kernel(covariance; active = :q).graph.recipes), "\n")
    @test count("shifted(", written) == 2 && !occursin("unit", written)
end

@testset "number types" begin
    @kernel whole_numbers(A::Matrix{Float64}, y::Vector{Int32}, Y::Matrix{UInt8}) = begin
        C = cholesky(Symmetric(A))
        lp::Float64 = dot(y, C \ y) + sum(abs2, LowerTriangular(A) \ y) + sum(sin, C \ Y)
    end
    A, y, Y = matrix_of(4), Int32[3, 0, -2, 5], UInt8[250 1; 3 0; 0 7; 9 255]
    value, slope = prepare(gradient_kernel(whole_numbers; active = :A))(A, y, Y)
    f(A, y, Y) = Base.invokelatest(prepare(extract(whole_numbers; want = :lp)), A, y, Y)
    @test value ≈ f(A, y, Y)
    @test close_to(slope, difference(f, (A, y, Y), 1); tolerance = 1e-8)

    # Half the digits in one operand: the result has them all, as in Julia.
    @kernel mixed(A::Matrix{Float32}, y::Vector{Float64}, z::Vector{Float32}) = begin
        L = rk_cholesky_lower(A)
        lp::Float64 = dot(y, cholesky(Symmetric(A)) \ y) + sum(abs2, L \ z) + sum(abs2, LowerTriangular(A) \ y)
    end
    y, z = [0.3, -0.2, 0.9, 1.1], Float32[0.1, 0.5, -0.7, 0.2]
    ours = prepare(gradient_kernel(mixed; active = (:A, :y, :z)))(Float32.(A), y, z)
    @test map(typeof, Tuple(ours)) == (Float64, Matrix{Float32}, Vector{Float64}, Vector{Float32})
    @kernel all_in_64(A::Matrix{Float64}, y::Vector{Float64}, z::Vector{Float64}) = begin
        L = rk_cholesky_lower(A)
        lp::Float64 = dot(y, cholesky(Symmetric(A)) \ y) + sum(abs2, L \ z) + sum(abs2, LowerTriangular(A) \ y)
    end
    exact = prepare(gradient_kernel(all_in_64; active = (:A, :y, :z)))(Float64.(Float32.(A)), y, Float64.(z))
    @test all(close_to(a, b; tolerance = 1e-5) for (a, b) in zip(Tuple(ours)[2:end], Tuple(exact)[2:end]))
end

@testset "the errors of the density are the errors of the gradient" begin
    A, m, y = points_of(4)
    run(name, A) = prepare(gradient_kernel(Matrices.KERNELS[name]; active = (:A, :m, :y)))(A, m, y)
    @test_throws PosDefException run(:normal_covariance, -A)
    @test_throws PosDefException run(:normal_checked, fill(NaN, 4, 4))
    singular = try prepare(extract(Matrices.normal_factor; want = :lp))(zeros(4, 4), m, y) catch e; e end
    @test_throws typeof(singular) run(:normal_factor, zeros(4, 4))
    @test_throws DimensionMismatch run(:normal_covariance, A[:, 1:3])
    @test_throws DimensionMismatch run(:normal_factor, matrix_of(3))
    # `cholesky` of a matrix that is not marked as symmetric looks whether it is.
    @kernel unmarked(A::Matrix{Float64}) = begin; lp::Float64 = logdet(cholesky(A)); end
    @test_throws PosDefException prepare(gradient_kernel(unmarked; active = :A))(A)
    S = Matrix(Symmetric(A))
    # The formula: `inv(S)`, with both places of an entry in the triangle that is read.
    @test prepare(gradient_kernel(unmarked; active = :A))(S)[2] ≈ triu(2 .* inv(S)) - Diagonal(diag(inv(S)))
    @test close_to(prepare(gradient_kernel(unmarked; active = :A))(S)[2],
        ad_value_and_gradient_kernel(unmarked, AutoEnzyme(); active = :A, want = :lp)(S)[2]; tolerance = 1e-11)
    @test isnan(run(:normal_factor, A .* NaN)[1])
end

@testset "data that arrives with a structure" begin
    @kernel given(L::LowerTriangular{Float64,Matrix{Float64}}, C::Cholesky{Float64,Matrix{Float64}}, y::Vector{Float64}) = begin
        lp::Float64 = sum(abs2, L \ y) + dot(y, C \ y) + sum(sin, L * y) + logdet(C)
    end
    A, _, y = points_of(4)
    args = (LowerTriangular(A), cholesky(Symmetric(A)), y)
    value, slope = prepare(gradient_kernel(given; active = :y))(args...)
    f(args...) = Base.invokelatest(prepare(extract(given; want = :lp)), args...)
    @test close_to(slope, difference(f, args, 3); tolerance = 1e-8)
    for active in (:L, :C)
        @test_throws GradientError gradient_kernel(given; active)
    end
end

message(f) = try f(); "no error" catch e; e isa GradientError ? sprint(showerror, e) : rethrow() end
@testset "what is refused, by name" begin
    @kernel all_factors(A::Matrix{Float64}) = begin; lp::Float64 = sum(cholesky(Symmetric(A)).factors); end
    @kernel eigenvalues(A::Matrix{Float64}) = begin; lp::Float64 = sum(eigvals(Symmetric(A))); end
    @kernel unit(A::Matrix{Float64}) = begin; lp::Float64 = sum(sin, UnitLowerTriangular(A) \ [1.0, 2.0]); end
    @kernel inverse(A::Matrix{Float64}) = begin; lp::Float64 = sum(inv(A)); end
    @kernel held_unseen(A::Matrix{Float64}) = begin; lp::Float64 = sum(cholesky(copy(Symmetric(A, :L))).L); end
    @kernel held_twice(A::Matrix{Float64}) = begin; lp::Float64 = sum(cholesky(Symmetric(Symmetric(A, :L))).U); end
    for (kernel, name) in ((held_unseen, "`.L` or `.U` of a factorization"), (held_twice, "`.L` or `.U` of a factorization"),
            (all_factors, "factors"), (eigenvalues, "eigvals"), (unit, "UnitLowerTriangular"),
            (inverse, "inv"))
        @test occursin(name, message(() -> gradient_kernel(kernel; active = :A)))
    end
end

# JavaScript has no triangle and no factorization yet, and says so for the density and for
# its gradient. The row for WebGPU shows nothing about its printer: these kernels are
# declared for numbers of 64 bits and get 32 here, which is refused before.
@testset "not in JavaScript and not in WebGPU: $name" for (name, kernel) in pairs(Matrices.KERNELS)
    for k in (extract(kernel; want = :lp), gradient_kernel(kernel; active = (:A, :m, :y)))
        @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(k; name = :f)
        @test_throws ProcedureError wgsl_source(k, map(x -> Float32.(x), points_of(4))...)
    end
end
end

# A factorization that a branch assigns, or that waits for a check, keeps its gradient.
module FactorsInBranches
using ReactiveKernels, LinearAlgebra
const M, V = Matrix{Float64}, Vector{Float64}
@kernel assigned_in_arms(A::M, y::V, k::Int) = begin
    lp::Float64 = begin
        scale = 1.0
        if k > 0
            C = cholesky(Symmetric(A))
            scale = 2.0
        else
            C = cholesky(Symmetric(A + 0.5 * I))
        end
        -scale * sum(abs2, y) / 2 - logdet(C) / 2
    end
end
@kernel solve_with_chosen(A::M, y::V, k::Int) = begin
    C = k > 0 ? cholesky(Symmetric(A)) : cholesky(Symmetric(A + 0.5 * I))
    lp::Float64 = -dot(y, C \ y) / 2
end
@kernel assigned_when(A::M, y::V, k::Int) = begin
    lp::Float64 = begin
        L = cholesky(Symmetric(A)).L
        if k > 0
            L = cholesky(Symmetric(A + 0.5 * I)).L
        end
        -sum(abs2, L \ y) / 2 - logdet(L)
    end
end
# What the arms read is made outside, and one arm reads less than the other.
@kernel factor_from_outside(A::M, y::V, k::Int) = begin
    C = cholesky(Symmetric(A))
    L = cholesky(Symmetric(A + I)).L
    D = Diagonal(y)
    lp::Float64 = logdet(L) + (k > 0 ? -dot(y, C \ y) / 2 - logdet(C) : k == 0 ? sum(abs2, L \ y) + sum(sin, D * y) : y[1])
end
@kernel after_a_check(A::M, y::V, k::Int) = begin
    lp::Float64 = begin
        size(A, 1) == length(y) || throw(DimensionMismatch("`A` and `y`"))
        C = cholesky(Symmetric(A))
        k >= 0 || throw(DomainError(k, "k must not be negative"))
        -dot(y, C \ y) / 2 - logdet(C) / 2
    end
end
@kernel checked_factor(A::M, y::V, k::Int) = begin
    C = begin
        k >= 0 || throw(DomainError(k, "k must not be negative"))
        cholesky(Symmetric(A))
    end
    lp::Float64 = -dot(y, C \ y) / 2 - logdet(C.L)
end
@kernel number_from_an_arm(A::M, y::V, k::Int) = begin
    lp::Float64 = sum(abs2, y) + (k > 0 ? logdet(cholesky(Symmetric(A))) : tr(A) * y[1])
end
end

@testset "factorizations and branches: $name, k = $k" for (name, ks) in (
        :assigned_in_arms => (1, 0), :assigned_when => (1, 0), :factor_from_outside => (1, 0, -1), :after_a_check => (1,), :checked_factor => (1,), :number_from_an_arm => (1, 0)), k in ks
    kernel = getglobal(FactorsInBranches, name)
    A, _, y = points_of(4)
    density = prepare(extract(kernel; want = :lp))
    lp, A_bar, y_bar = prepare(gradient_kernel(kernel; active = (:A, :y)))(A, y, k)
    @test lp ≈ density(A, y, k)
    @test close_to(A_bar, difference(density, (A, y, k), 1); tolerance = 1e-8)
    @test close_to(y_bar, difference(density, (A, y, k), 2); tolerance = 1e-8)
end
@testset "a factorization after a check that fails" begin
    slope = prepare(gradient_kernel(FactorsInBranches.after_a_check; active = (:A, :y)))
    A, _, y = points_of(4)
    @test_throws DomainError slope(A, y, -1)
    @test_throws DimensionMismatch slope(A, y[1:3], 1)
    @test_throws "that a branch chooses" gradient_kernel(FactorsInBranches.solve_with_chosen; active = (:A, :y))
end

# Plates over what linear algebra gives, and what their cells share.
module PlatesAndMatrices
using ReactiveKernels, LinearAlgebra
const M, V = Matrix{Float64}, Vector{Float64}
@kernel cells_of_a_solve(A::M, m::V, y::V) = begin
    L = cholesky(Symmetric(A)).L
    z = L \ (y .- m)
    scales = diag(L)
    cells = plate(z, scales) do zi, si
        -zi^2 / 2 - log(si)
    end
    lp::Float64 = sum(cells)
end
@kernel cells_of_sums(A::M, m::V, y::V) = begin
    s = vec(sum(A; dims = 2))
    totals = sum(exp.(A); dims = 1)
    cells = plate(s, y) do si, yi
        sin(si) * yi
    end
    more = plate(totals) do t
        log(t)
    end
    lp::Float64 = sum(cells) + sum(more .* A) + sum(m)
end
@kernel shared_by_the_cells(A::M, m::V, y::V) = begin
    C = cholesky(Symmetric(A))
    half = logdet(C) / 2
    mu = Symmetric(A) * m
    cells = plate(y, mu) do yi, mi
        yi * mi - half * yi^2
    end
    lp::Float64 = sum(cells)
end
@kernel over_two_shapes(A::M, m::V, y::V) = begin
    s = sum(A; dims = 2)
    cells = plate(A, s) do a, si
        a * si
    end
    lp::Float64 = sum(cells)
end
end
@testset "plates and matrices: $name, $n rows" for name in (:cells_of_a_solve, :cells_of_sums, :shared_by_the_cells), n in (4, 1)
    kernel, args = getglobal(PlatesAndMatrices, name), points_of(n)
    g, density = gradient_kernel(kernel; active = (:A, :m, :y)), prepare(extract(kernel; want = :lp))
    value, slopes... = prepare(g)(args...)
    f(args...) = density(args...)
    @test value ≈ f(args...)
    @test all(k -> close_to(slopes[k], difference(f, args, k); tolerance = 1e-8), 1:3)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = (:A, :m, :y), want = :lp)(args...)
    @test all(close_to(a, b; tolerance = 1e-11) for (a, b) in zip(slopes, Tuple(theirs[2])))
    reusing = prepare_nonallocating(g, args...)
    reusing(args...)
    @test allocated(reusing, args) == 0
end
@testset "a plate over a matrix and the sums of its rows is refused" begin
    @test_throws "one number per row or column" gradient_kernel(PlatesAndMatrices.over_two_shapes; active = (:A, :m, :y))
end

# The way back through a branch stands behind its own steps, and gives single entries
# as numbers. What a triangle or a factorization hands on is a whole matrix.
module ArmsAndMatrices
using ReactiveKernels, LinearAlgebra
using ReactiveKernels.LogExpFunctions: logaddexp
const M, V = Matrix{Float64}, Vector{Float64}
@kernel one_number(A::M, m::V, y::V) = begin
    C, L = cholesky(Symmetric(A)), LowerTriangular(A)
    a = if y[1] > 0
        logdet(C) + sum(abs2, L \ y)
    else
        sum(sin, L) + y[1]
    end
    lp::Float64 = sin(a) * m[1]
end
@kernel entries_and_triangles(A::M, m::V, y::V) = begin
    a = if y[1] > 0
        A[1, 1]^2 + logdet(cholesky(Symmetric(A))) + logdet(cholesky(Symmetric(A, :L))) + logdet(LowerTriangular(A))
    else
        A[1, 1] * y[1]
    end
    lp::Float64 = a^2 + sum(y) * sum(m)
end
@kernel two_numbers(A::M, m::V, y::V) = begin
    C = cholesky(Symmetric(A))
    lp::Float64 = begin
        if y[1] > 0
            a = logdet(C)
            d = sum(C \ y)
        else
            a = y[1]
            d = tr(A)
        end
        a * d + sum(m)
    end
end
@kernel a_matrix(A::M, m::V, y::V) = begin
    S = if y[1] > 0
        A * A'
    else
        LowerTriangular(A) * A
    end
    lp::Float64 = sum(sin, S) + dot(m, S * y)
end
@kernel softplus_over_axes(A::M, m::V, y::V) = begin
    lp::Float64 = sum(log1p.(exp.(A .+ m))) + sum(logaddexp.(A, m) .* A) + sum(sin, logaddexp.(y', A)) +
        sum(cos, logaddexp.(m', y')) + sum(log1p.(exp.(sum(A; dims = 1))) .* A)
end
const KERNELS = (; one_number, entries_and_triangles, two_numbers, a_matrix, softplus_over_axes)
end
@testset "branches and matrices" begin
@testset "$name, $n rows, sign $sign" for (name, kernel) in pairs(ArmsAndMatrices.KERNELS), n in (4, 1), sign in (1, -1)
    A, m, y = points_of(n)
    args = (A, m, sign .* y)
    g, density = gradient_kernel(kernel; active = (:A, :m, :y)), prepare(extract(kernel; want = :lp))
    value, slopes... = prepare(g)(args...)
    f(args...) = density(args...)
    @test value ≈ f(args...)
    @test all(k -> close_to(slopes[k], difference(f, args, k); tolerance = 1e-7), 1:3)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = (:A, :m, :y), want = :lp)(args...)
    @test all(close_to(a, b; tolerance = 1e-11) for (a, b) in zip(slopes, Tuple(theirs[2])))
    reusing = prepare_nonallocating(g, args...)
    @test all(close_to(a, b; tolerance = 1e-13) for (a, b) in zip(Tuple(reusing(args...))[2:end], slopes))
    reusing(args...)
    @test allocated(reusing, args) == 0
end
end

# Loops that fill a matrix, or read the entries of a factor, and what must not wait there:
# a later write can change what a cotangent is computed from.
module LoopsAndMatrices
using ReactiveKernels, LinearAlgebra
const M, V = Matrix{Float64}, Vector{Float64}
@kernel covariance_by_loop(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        n = length(y)
        K = zeros(n, n)
        for i in 1:n, j in 1:n
            K[i, j] = exp(-abs2(m[i] - m[j])) + (i == j) * (1 + exp(y[1]))
        end
        C = cholesky(Symmetric(K))
        -dot(y, C \ y) / 2 - logdet(C) / 2 + sum(A)
    end
end
@kernel covariance_apart(A::M, m::V, y::V) = begin
    K::M = begin
        B = zeros(length(y), length(y))
        for i in 1:length(y), j in 1:length(y)
            B[i, j] = m[i] * m[j] + (i == j) * (2 + A[i, j]^2)
        end
        B
    end
    L = rk_cholesky_lower(K)
    lp::Float64 = -sum(abs2, L \ y) / 2 - sum(log, diag(L))
end
@kernel entries_of_the_factor(A::M, m::V, y::V) = begin
    L = cholesky(Symmetric(A)).L
    u::V = begin
        u = zeros(length(y))
        for i in 1:length(y), j in 1:i
            u[i] += L[i, j] * y[j]
        end
        u
    end
    t = sum(u .* m)
    lp::Float64 = t^2 + sum(log, diag(L))
end
@kernel entries_of_a_plain_factor(A::M, m::V, y::V) = begin
    L = rk_cholesky_lower(A)
    u::V = begin
        u = zeros(length(y))
        for i in 1:length(y), j in 1:i
            u[i] += L[i, j] * y[j]
        end
        u
    end
    t = sum(u .* m)
    lp::Float64 = t^2 + sum(log, diag(L)) - sum(abs2, L \ y)
end
@kernel entries_of_a_symmetric(A::M, m::V, y::V) = begin
    S = Symmetric(A, :L)
    u::V = begin
        u = zeros(length(y))
        for i in 1:length(y), j in 1:length(y)
            u[i] += S[i, j] * y[j]
        end
        u
    end
    t = sum(u .* m .^ 2)
    lp::Float64 = t + dot(y, S * m)
end
@kernel beside_a_loop(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        t = 0.0
        for yi in y
            t += yi * m[1]
        end
        t + logdet(cholesky(Symmetric(A))) + sum(abs2, LowerTriangular(A) \ y) + tr(A) * m[1]
    end
end
@kernel factor_in_a_loop(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        t = 0.0
        for k in 1:3
            t += logdet(cholesky(Symmetric(A))) * y[1] * k
        end
        t
    end
end
# Each pass hands its part to the factorization, which is neither a number nor an array.
@kernel factor_before_a_loop(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        C = cholesky(Symmetric(A))
        t = 0.0
        for k in 1:length(y)
            t += logdet(C) * y[k] + dot(m, C \ y) * k
        end
        t
    end
end
@kernel factor_apart_from_a_loop(A::M, m::V, y::V) = begin
    C = cholesky(Symmetric(A))
    t = begin
        t = 0.0
        for k in 1:length(y)
            t += logdet(C) * y[k] + dot(m, C \ y) * k
        end
        t
    end
    lp::Float64 = t + logdet(C) * m[1]
end
# A single sum runs with a slope of 1 and is multiplied afterwards, unless a pass hands its
# part to something that is not a number: also where that is a factorization alone.
@kernel factor_alone_in_a_sum(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        C = cholesky(Symmetric(A))
        t = 0.0
        for k in 1:length(y)
            t += logdet(C) * k
        end
        sin(t) * m[1]
    end
end
@kernel solve_alone_in_a_sum(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        C = cholesky(Symmetric(A))
        t = 0.0
        for k in 1:length(y)
            t += logdet(C) * y[k] + dot(m, C \ y) * k
        end
        exp(t / 4)
    end
end
@kernel triangle_alone_in_a_sum(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        L = LowerTriangular(A)
        t = 0.0
        for k in 1:length(y)
            t += sum(abs2, L \ y) * k
        end
        sin(t) * m[1]
    end
end
@kernel shift_in_a_sum(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        J = exp(A[1, 1]) * I
        t = 0.0
        for k in 1:length(y)
            t += logdet(cholesky(Symmetric(A + J))) * k
        end
        sin(t) * m[1]
    end
end
# The factorization and the shift come from outside the loop's statement.
@kernel factor_apart_then_met(A::M, m::V, y::V) = begin
    C = cholesky(Symmetric(A))
    t = begin
        t = 0.0
        for k in 1:length(y)
            t += logdet(C) * y[k] + dot(m, C \ y) * k
        end
        t
    end
    lp::Float64 = sin(t) * m[1] + logdet(C)
end
@kernel shift_from_outside(A::M, m::V, y::V) = begin
    J = exp(A[1, 1]) * I
    t = begin
        t = 0.0
        for k in 1:length(y)
            t += sum(abs2, A + J) * k
        end
        t
    end
    lp::Float64 = sin(t / 1000) * m[1]
end
# One sum over both loops, which then meets other numbers in the same statement.
@kernel one_sum_over_a_factor(A::M, m::V, y::V) = begin
    L = cholesky(Symmetric(A)).L
    t = begin
        t = 0.0
        for i in 1:length(y), j in 1:i
            t += L[i, j] * y[j] * m[i]
        end
        t
    end
    lp::Float64 = t^2 + sum(log, diag(L))
end
@kernel one_sum_over_a_symmetric(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        S = Symmetric(A, :L)
        t = 0.0
        for i in 1:length(y), j in 1:length(y)
            t += S[i, j] * y[j] * m[i]^2
        end
        sin(t) * m[1]
    end
end
@kernel inner_sum_over_a_factor(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        L = rk_cholesky_lower(A)
        t = 0.0
        for i in 1:length(y)
            s = 0.0
            for j in 1:length(y)
                s += L[i, j] * y[j]
            end
            t += s
        end
        exp(t / 4) * m[1]
    end
end
# The loop reads each triangle on both sides of its diagonal.
@kernel entries_of_triangles(A::M, m::V, y::V) = begin
    L, U = LowerTriangular(A), UpperTriangular(A)
    u::V = begin
        u = zeros(length(y))
        for i in 1:length(y), j in 1:length(y)
            u[i] += L[i, j] * y[j] + U[i, j]^2 * m[j]
        end
        u
    end
    lp::Float64 = sum(u .* m)
end
@kernel entries_of_a_diagonal(A::M, m::V, y::V) = begin
    D = Diagonal(m)
    u::V = begin
        u = zeros(length(y))
        for i in 1:length(y), j in 1:length(y)
            u[i] += D[i, j] * y[j] + A[i, j]
        end
        u
    end
    lp::Float64 = sum(u .* m)
end
@kernel entries_of_rows(A::M, m::V, y::V) = begin
    row, turned = m', transpose(A)
    u::V = begin
        u = zeros(length(y))
        for i in 1:length(y), j in 1:length(y)
            u[i] += row[1, j] * turned[i, j] * y[i]
        end
        u
    end
    lp::Float64 = sum(abs2, u)
end
@kernel view_then_write(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        B = copy(A)
        S = Symmetric(B)
        B[1, 1] = m[1]
        sum(S * y)
    end
end
@kernel solve_then_write(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        z = copy(y)
        u = LowerTriangular(A) \ z
        z[1] = m[1]
        dot(u, z)
    end
end
@kernel product_then_write(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        z = copy(y)
        u = Symmetric(A) * z
        z[1] = m[1]
        dot(u, z)
    end
end
@kernel factor_then_write(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        B = copy(A)
        L = rk_cholesky_lower(B)
        B[1, 1] = m[1]
        sum(abs2, L \ y) + sum(sin, B)
    end
end
@kernel sums_beside_a_loop(A::M, m::V, y::V) = begin
    lp::Float64 = begin
        s = sum(A; dims = 1)
        t = 0.0
        for i in 1:length(y)
            t += s[1, i] * y[i]
        end
        t + sum(s .* A) + sum(A .* m)
    end
end
const KERNELS = (; covariance_by_loop, covariance_apart, entries_of_the_factor, entries_of_a_plain_factor, entries_of_a_symmetric,
    beside_a_loop, factor_in_a_loop, factor_before_a_loop, factor_apart_from_a_loop, factor_then_write, sums_beside_a_loop,
    factor_alone_in_a_sum, factor_apart_then_met, shift_from_outside,
    one_sum_over_a_factor, one_sum_over_a_symmetric, inner_sum_over_a_factor, entries_of_triangles, entries_of_a_diagonal, entries_of_rows)
end
@testset "loops and matrices" begin
symmetric_points(n) = ((A, m, y) = points_of(n); (Matrix(Symmetric(A)), m, y))
@testset "$name, $n rows" for (name, kernel) in pairs(LoopsAndMatrices.KERNELS), n in (4, 1)
    args = symmetric_points(n)
    g, density = gradient_kernel(kernel; active = (:A, :m, :y)), prepare(extract(kernel; want = :lp))
    value, slopes... = prepare(g)(args...)
    f(args...) = density(args...)
    @test value ≈ f(args...)
    theirs = Tuple(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = (:A, :m, :y), want = :lp)(args...)[2])
    @test all(close_to(a, b; tolerance = 1e-10) for (a, b) in zip(slopes, theirs))
    @test all(k -> close_to(slopes[k], difference(f, args, k); tolerance = 1e-7), 1:3)
    reusing = prepare_nonallocating(g, args...)
    @test all(close_to(a, b; tolerance = 1e-13) for (a, b) in zip(Tuple(reusing(args...))[2:end], slopes))
    reusing(args...)
    # A loop and a factorization in one statement make their matrices anew.
    name in (:covariance_apart, :entries_of_the_factor, :entries_of_a_plain_factor) && @test allocated(reusing, args) == 0
end
@testset "refused: $name" for (name, why) in (:view_then_write => "which another value may share",
        :solve_then_write => "after the statement has written over them", :product_then_write => "after the statement has written over them",
        :solve_alone_in_a_sum => "from every pass", :triangle_alone_in_a_sum => "from every pass", :shift_in_a_sum => "from every pass")
    @test_throws why gradient_kernel(getglobal(LoopsAndMatrices, name); active = (:A, :m, :y))
end
end

module MatricesInTuples
using ReactiveKernels, LinearAlgebra
@kernel in_a_tuple(A::Matrix{Float64}) = begin; lp::Float64 = sum(first((LowerTriangular(A), 1))); end
@kernel two_in_a_tuple(A::Matrix{Float64}, y::Vector{Float64}) = begin
    C, S = cholesky(Symmetric(A)), Symmetric(A, :L)
    held = (factor = C, both = (S, y))
    lp::Float64 = logdet(held.factor) + sum(abs2, held.factor.L \ held.both[2]) + dot(y, held.both[1] * y)
end
end
@testset "a matrix or a factorization in a tuple" begin
    A, _, y = points_of(4)
    A = Matrix(Symmetric(A))
    for (kernel, args, active) in ((MatricesInTuples.in_a_tuple, (A,), (:A,)), (MatricesInTuples.two_in_a_tuple, (A, y), (:A, :y)))
        g, density = gradient_kernel(kernel; active), prepare(extract(kernel; want = :lp))
        value, slopes... = prepare(g)(args...)
        f(args...) = density(args...)
        @test value ≈ f(args...)
        theirs = Tuple(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active, want = :lp)(args...)[2])
        @test all(close_to(a, b; tolerance = 1e-11) for (a, b) in zip(slopes, theirs))
        @test all(k -> close_to(slopes[k], difference(f, args, k); tolerance = 1e-7), eachindex(args))
        reusing = prepare_nonallocating(g, args...)
        reusing(args...); reusing(args...)
        @test allocated(reusing, args) == 0
    end
end

# A normal density over the columns of a matrix. With many columns for each row, the
# product of the solution with itself comes before the second solve.
module NormalColumns
using ReactiveKernels, LinearAlgebra
const V, M = Vector{Float64}, Matrix{Float64}
@kernel upper(A::M, m::V, Y::M) = begin
    C = cholesky(Symmetric(A))
    lp::Float64 = -sum(abs2, C.L \ (Y .- m)) / 2 - size(Y, 2) * logdet(C) / 2
end
@kernel lower_weighted(A::M, m::V, Y::M) = begin
    C = cholesky(Symmetric(A, :L))
    lp::Float64 = -exp(m[1]) * sum(abs2, C.L \ (m .- Y)) - size(Y, 2) * logdet(C) / 2
end
@kernel weight_inside(A::M, m::V, Y::M) = begin
    C = cholesky(Symmetric(A))
    lp::Float64 = -sum(abs2.(C.L \ (Y .- m)) .* (1 / m[3])) - size(Y, 2) * logdet(C) / 2
end
@kernel checked(A::M, m::V, Y::M) = begin
    L = rk_cholesky_lower(A)
    lp::Float64 = -sum(abs2, L \ (Y .- m)) / 2 - size(Y, 2) * sum(log, diag(L))
end
@kernel mean_beside(A::M, m::V, Y::M) = begin
    C = cholesky(Symmetric(A))
    lp::Float64 = -sum(abs2, C.L \ Y) / 2 - size(Y, 2) * logdet(C) / 2 - sum(abs2, m)
end
@kernel factor_given(A::M, m::V, Y::M) = begin
    lp::Float64 = -sum(abs2, LowerTriangular(A) \ (Y .- m)) / 2 - size(Y, 2) * sum(log, diag(A))
end
# Here the reverse reads every column of the second solution.
@kernel mean_of_each(A::M, m::V, Y::M) = begin
    C = cholesky(Symmetric(A))
    lp::Float64 = -sum(abs2, C.L \ (Y .- m .* sum(Y; dims = 1))) / 2 - size(Y, 2) * logdet(C) / 2
end
@kernel residuals_twice(A::M, m::V, Y::M) = begin
    C, R = cholesky(Symmetric(A)), Y .- m
    lp::Float64 = -sum(abs2, C.L \ R) / 2 - size(Y, 2) * logdet(C) / 2 + sum(sin.(R))
end
@kernel weight_of_each(A::M, m::V, Y::M) = begin
    C = cholesky(Symmetric(A))
    lp::Float64 = -sum(abs2.(C.L \ (Y .- m)) .* abs2.(sum(Y; dims = 1))) - size(Y, 2) * logdet(C) / 2
end
const KERNELS = (; upper, lower_weighted, weight_inside, checked, mean_beside, factor_given, mean_of_each, residuals_twice, weight_of_each)
@kernel in_32(A::Matrix{Float32}, m::Vector{Float32}, Y::Matrix{Float32}) = begin
    C = cholesky(Symmetric(A))
    lp::Float32 = -sum(abs2, C.L \ (Y .- m)) / 2 - size(Y, 2) * logdet(C) / 2
end
end
columns_of(d, n) = Float64[sin(0.7i * j) + cos(1.7i) / 2 for j in 1:d, i in 1:n]

@testset "a normal density over columns: $name" for (name, kernel) in pairs(NormalColumns.KERNELS)
    edge = 3 * ReactiveKernelsDerivatives.COLUMNS_FOR_EACH_ROW
    A, m = Matrix(Symmetric(matrix_of(3))), [0.1, -0.2, 0.3]
    g, density = gradient_kernel(kernel; active = (:A, :m)), prepare(extract(kernel; want = :lp))
    f(args...) = density(args...)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = (:A, :m), want = :lp)
    ours, reusing = prepare(g), prepare_nonallocating(g, A, m, columns_of(3, edge))
    joined = has_joined_loop(reusing)
    for n in (0, 1, edge - 1, edge, edge + 1, 10, 100, 500, 1000)
        args = (A, m, columns_of(3, n))
        value, slopes... = ours(args...)
        @test value ≈ f(args...)
        @test all(k -> close_to(slopes[k], difference(f, args, k); tolerance = 1e-7), 1:2)
        @test all(close_to(a, b; tolerance = 1e-11) for (a, b) in zip(slopes, Tuple(theirs(args...)[2])))
        reusing(args...); reusing(args...)
        @test allocated(reusing, args) == 0
        @test all(((a, b),) -> same_slopes(a, b, joined), zip(Tuple(reusing(args...))[2:end], slopes))
    end
    written = join((string(r.source) for r in g.graph.recipes), "\n")
    @test occursin("squares_solved", written) == (name in (:upper, :lower_weighted, :weight_inside, :checked, :mean_beside))
end

@testset "a normal density over columns that the gradient flows through too: $n" for n in (2, 40)
    args = (Matrix(Symmetric(matrix_of(3))), [0.1, -0.2, 0.3], columns_of(3, n))
    g, density = gradient_kernel(NormalColumns.upper; active = (:A, :m, :Y)), prepare(extract(NormalColumns.upper; want = :lp))
    slopes = prepare(g)(args...)[2:4]
    f(args...) = density(args...)
    @test all(k -> close_to(slopes[k], difference(f, args, k); tolerance = 1e-7), 1:3)
    theirs = ad_value_and_gradient_kernel(NormalColumns.upper, AutoEnzyme(); active = (:A, :m, :Y), want = :lp)(args...)
    @test all(close_to(a, b; tolerance = 1e-11) for (a, b) in zip(slopes, Tuple(theirs[2])))
    @test !occursin("squares_solved", string([r.source for r in g.graph.recipes]))
end
@testset "a normal density over few columns with many rows, and many of both" begin
    ours, density = gradient_kernel(NormalColumns.upper; active = (:A, :m)), prepare(extract(NormalColumns.upper; want = :lp))
    theirs = ad_value_and_gradient_kernel(NormalColumns.upper, AutoEnzyme(); active = (:A, :m), want = :lp)
    f(args...) = density(args...)
    for (d, n) in ((40, 10), (40, 200), (60, 150))
        args = (Matrix(Symmetric(matrix_of(d))), columns_of(d, 1)[:], columns_of(d, n))
        reusing = prepare_nonallocating(ours, args...)
        slopes = reusing(args...)[2:3]
        @test all(k -> close_to(slopes[k], difference(f, args, k); tolerance = 1e-7), 1:2)
        @test all(close_to(a, b; tolerance = 1e-11) for (a, b) in zip(slopes, Tuple(theirs(args...)[2])))
        @test allocated(reusing, args) == 0
    end
end
@testset "a normal density over columns in 32 bits, and no printer: $n" for n in (2, 40)
    args = (Matrix(Symmetric(matrix_of(3))), [0.1, -0.2, 0.3], columns_of(3, n))
    g = gradient_kernel(NormalColumns.in_32; active = (:A, :m))
    ours = prepare(g)(map(x -> Float32.(x), args)...)
    @test map(typeof, Tuple(ours)) == (Float32, M32, Vector{Float32})
    exact = prepare(gradient_kernel(NormalColumns.upper; active = (:A, :m)))(args...)
    @test all(close_to(a, b; tolerance = 1e-5) for (a, b) in zip(Tuple(ours)[2:3], Tuple(exact)[2:3]))
    @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(g; name = :f)
    # The shader has no storage for the factorization. The diagnostic names the failing call.
    numbers = map(x -> Float32.(x), args)
    # Julia qualifies the type name when only this module imports LinearAlgebra.
    factor = Cholesky{Float32, Matrix{Float32}}
    needs_factor() = any(r -> occursin("`$factor`, for which an item has no storage", string(r)), ReactiveKernelsWGSL.wgsl_refusals(g, numbers...))
    source = shader_unless(e -> e isa ReactiveKernelsWGSL.WGSLEmissionError &&
        occursin(r"`add_inverse!` takes no others, and is called with arguments of the types .*Cholesky", e.message) &&
        needs_factor(), g, numbers...)
    @test source === nothing || occursin("@compute", source.shader)
end
@testset "a normal density over no columns, with an infinite weight" begin
    args = (Matrix(Symmetric(matrix_of(3))), [0.1, -0.2, 0.0], zeros(3, 0))
    slopes = prepare(gradient_kernel(NormalColumns.weight_inside; active = (:A, :m)))(args...)[2:3]
    @test slopes == (zeros(3, 3), zeros(3))
end

# `Z * Z'` is only multiplied by the inverse of the factor and never solved with, so its own
# condition does not matter. The reference is the closed form in numbers of 256 bits.
@testset "a normal density over columns, a covariance close to singular: $what" for (what, S) in (
        "two rows alike" => [1.0 1-1e-10 0.3; 1-1e-10 1.0 0.3; 0.3 0.3 1.0],
        "far apart in size" => [1e-12 3e-7 0.0; 3e-7 1.0 2e5; 0.0 2e5 1e12])
    m, n = [0.1, -0.2, 0.3], 200
    Y = m .+ cholesky(Symmetric(S)).L * columns_of(3, n)
    R, inverse = big.(Y) .- big.(m), inv(big.(S))
    whole = (inverse * R * R' * inverse - n * inverse) / 2
    exact = ([i < j ? 2 * whole[i, j] : i == j ? whole[i, j] : big(0.0) for i in 1:3, j in 1:3], inverse * vec(sum(R; dims = 2)))
    # Each entry in the size of its row and column, so that the small ones count too.
    size_of = (sqrt.(diag(inverse) * diag(inverse)') .* n, sqrt.(diag(inverse)) .* n)
    off(slopes) = [Float64(maximum(abs.(slopes[k] .- exact[k]) ./ size_of[k])) for k in 1:2]
    kernel = NormalColumns.upper
    ours = off(prepare(gradient_kernel(kernel; active = (:A, :m)))(S, m, Y)[2:3])
    theirs = off(Tuple(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = (:A, :m), want = :lp)(S, m, Y)[2]))
    @test all(ours .<= 10 .* max.(theirs, eps()))
end

# Julia's `Diagonal(A)` calls `diag(A)`, and that calls `diag(A, 0)`. With a method of the author's for one of them the value is another one.
module OwnDiagonals
    using ReactiveKernels, LinearAlgebra
    const V, M = Vector{Float64}, Matrix{Float64}
    const S, WHOLE = "Symmetric(q * q' + 3.0I)", "A .* q'"
    const PART = "view($WHOLE, 1:2, 1:2)"
    const INSIDE = ["sum(Diagonal(cholesky($S).L))", "sum(Diagonal($WHOLE))", "sum(Diagonal($WHOLE) * y)", "sum(log.(diag(cholesky($S).L)))", "sum(diag(Symmetric($WHOLE)))", "sum(diag(UpperTriangular($WHOLE)))"]
    # Of a transposed matrix Julia reads the entries itself.
    const NOT_INSIDE = ["sum(diag(($WHOLE)'))", "sum(Diagonal(q) * y)", "tr($WHOLE)", "logdet(cholesky($S))", "sum(cholesky(Diagonal(exp.(q))) \\ y)"]
    # Of data Julia's own call stays.
    const OF_DATA = ["sum(Diagonal(A) * q)", "sum(diag(Symmetric(A)) .* q)"]
    const CASES = (:(LinearAlgebra.diag(X::M) = 100 .* X[:, 1]) => (INSIDE, ["sum(diag($WHOLE))"; NOT_INSIDE; OF_DATA]),
        :(LinearAlgebra.diag(X::M, k::Int) = 2 .* X[:, 1]) => (["sum(diag($WHOLE))"; INSIDE], [NOT_INSIDE; OF_DATA]),
        # `C.L` is a copy in Julia, and the transpose of `C.U` in the gradient.
        :(LinearAlgebra.diag(X::LowerTriangular{Float64,M}) = 7 .* X[:, 1]) => (["sum(Diagonal(cholesky($S).L))"], ["sum(diag($WHOLE))"; "sum(diag(UpperTriangular($WHOLE)))"; NOT_INSIDE; OF_DATA]),
        # Whether `tr` of a view comes to `diag` depends on the version of Julia.
        :(LinearAlgebra.diag(X::SubArray{Float64,2}) = 5 .* X[:, 1]) => (["sum(Diagonal($PART))"; VERSION < v"1.12-" ? ["tr($PART)"] : String[]], ["sum(diag($WHOLE))"; INSIDE; VERSION < v"1.12-" ? String[] : ["tr($PART)"]]),
        :(LinearAlgebra.diag(X::Matrix{Float32}) = X[:, 1]) => (String[], ["sum(diag($WHOLE))"; INSIDE; "tr($PART)"]))
end
# A triangle over a vector that is transposed has no matrix below it.
@kernel triangle_of_a_row(q::Vector{Float64}, A::LowerTriangular{Float64,Adjoint{Float64,Vector{Float64}}}, B::UpperTriangular{Float64,Transpose{Float64,Vector{Float64}}}) = begin
    lp::Float64 = sum(diag(A) .* q) + 3.0 * sum(diag(B) .* q) + sum(Diagonal(A) * q)
end
@testset "the diagonal of a triangle over a row" begin
    A, B = LowerTriangular([2.0]'), UpperTriangular(transpose([5.0]))
    @test prepare(gradient_kernel(triangle_of_a_row; active = :q))([1.5], A, B) == (28.5, [19.0])
end
@testset "an own method: $(first(method.args))" for (method, (refused, taken)) in OwnDiagonals.CASES
    args = ([0.7, -0.4, 1.3], [1.5, 0.2, -0.8], [1.1 0.3 -0.7; 0.2 1.9 0.5; -0.4 0.6 1.4])
    Core.eval(OwnDiagonals, method)
    own = [m for m in Base.invokelatest(methods, diag) if m.module === OwnDiagonals]
    @test length(own) == 1
    try
        for line in [refused; taken]
            ex = Meta.parse(line)
            kernel = Core.eval(OwnDiagonals, :(@kernel $(gensym(:line))(q::V, y::V, A::M) = begin; lp::Float64 = $ex; end))
            if line in refused
                @test_throws "a method of yours for `diag`" Base.invokelatest(gradient_kernel, kernel; active = :q)
                continue
            end
            plain = Core.eval(OwnDiagonals, :((q, y, A) -> $ex))
            value, slope = Base.invokelatest(Base.invokelatest(prepare, Base.invokelatest(gradient_kernel, kernel; active = :q)), args...)
            @test value ≈ Base.invokelatest(plain, args...)
            @test close_to(slope, difference(q -> Base.invokelatest(plain, q, args[2:3]...), (args[1],), 1); tolerance = 1e-6)
        end
    finally
        foreach(Base.delete_method, own)
    end
end

# Calls that the gradient writes in another form, most of them over data, where a method of the author's runs in one of the two alone. The call of
# the author's stays over data, and where a gradient flows it is followed or refused. The numbers are the values before that and in Julia.
module OtherForms
    using ReactiveKernels, LinearAlgebra
    const V, M = Vector{Float64}, Matrix{Float64}
    const S, WHOLE = "Symmetric(A)", "Symmetric(q * q')"
    const ITERATE = :(Base.iterate(X::Symmetric{Float64,M}, s = 1) = s > 4 ? nothing : (2 * X[s], s + 1))
    # Each method with the lines that are refused beside it, and those that are taken.
    const CASES = (
        # `cholesky(A)` is written as `cholesky(Symmetric(A))`: 2.62 for 0.49.
        :(LinearAlgebra.cholesky(X::Symmetric{Float64,M}) = cholesky(Hermitian(Matrix(X) + 5.0I))) => (String[], ["logdet(cholesky(A)) * q[1]", "sum(cholesky(A) \\ q)"]),
        :(LinearAlgebra.Symmetric(X::M) = Symmetric(X + 5.0I, :U)) => (String[], ["logdet(cholesky(A)) * q[1]"]),
        # The logarithms of the diagonal are added up by a `sum`: 1.42 for -0.84.
        :(Base.sum(v::V) = 5.0 * v[1]) => (["logdet(cholesky(Diagonal(exp.(q))))", "sum(Diagonal(q))"],
            ["logdet(cholesky(Diagonal(y))) * q[1]", "sum(Diagonal(y)) * q[1]", "sum(identity, Diagonal(q))"]),
        # Only the vector reductions reached by the diagonal sum matter.
        :(Base.mapreduce(::typeof(identity), ::typeof(Base.add_sum), v::V) = 5.0 * v[1]) => (["sum(Diagonal(q))"], String[]),
        :(Base.maximum(v::V) = v[1]) => (String[], ["sum(Diagonal(q))"]),
        # `sum(S; dims = 1)` is written as that of `Matrix(S)`, and `sum(f, S; dims = 1)` as that of `f.(S)`.
        :(Base.maximum(X::M; dims = :) = 2 .* X[1:1, :]) => (["sum(maximum($WHOLE; dims = 1) * y)"], ["sum(maximum($S; dims = 1) * q)", "sum(sum($WHOLE; dims = 1) * y)", "sum(sum(abs2, $S; dims = 1) * q)"]),
        :(Base.mapreduce(f, op, X::M; dims = :) = 9 .* X[1:1, :]) => (["sum(sum($WHOLE; dims = 1) * y)", "sum(sum(abs2, $S; dims = 1) * q)"], ["sum(sum($S; dims = 1) * q)", "sum(maximum($S; dims = 1) * q)", "sum(sum(LowerTriangular(A); dims = 1) * q)", "dot(vec(sum(LowerTriangular(A); dims = 2)), q)"]),
        :(Base.sum(X::Symmetric{Float64,M}; dims = :) = 2 .* sum(Matrix(X); dims)) => (String[], ["sum(sum($S; dims = 1) * q)", "sum(sum(A; dims = 1) * q)", "sum(sum(q * q'; dims = 1) * y)"]),
        :(Base.maximum(X::Symmetric{Float64,M}; dims = :) = 2 .* maximum(Matrix(X); dims)) => (String[], ["sum(maximum($S; dims = 1) * q)"]),
        # `Matrix{Float64}(S)` is written as a copy of the entries: 0.10 for 0.20, and where a gradient flows through it 0.29 for 0.58.
        :((::Type{Matrix{Float64}})(X::Symmetric{Float64,M}) = 2 .* X.data) => (["sum(Matrix{Float64}($WHOLE) * y)"], ["sum(Matrix{Float64}($S) * q)", "sum(Matrix{Float64}(LowerTriangular(A .* q')) * y)"]),
        :((::Type{Matrix{Float64}})(X::LowerTriangular{Float64,M}) = 2 .* X.data) => (["sum(Matrix(LowerTriangular(A .* q')) * y)"], ["sum(Matrix{Float64}(LowerTriangular(A)) * q)", "sum(Matrix(LowerTriangular(A)) * q)", "sum(Matrix{Float64}($S) * q)"]),
        # Since Julia 1.14 `abs2.(S)` of a `Symmetric` is a `Symmetric` too, for which this method runs, so the call of the author's stays.
        (VERSION < v"1.14-" ? () : (ITERATE => (String[], ["sum(abs2, $S) * q[1]"]),))...)
    # Still wrong: a method that runs inside of Julia's own code for a call. The gradient computes what Julia would without that method.
    const WRONG = (
        :(Base.adjoint(X::Symmetric{Float64,M}) = Symmetric(2 .* X.data)) => "y' * $S * q", # 0.87 for 1.73
        :(Base.adjoint(v::V) = transpose(2 .* v)) => "y' * $S * q", # 0.87 for 1.73
        :(Base.getindex(X::Symmetric{Float64,M}, i::Int, j::Int) = 2 * X.data[min(i, j), max(i, j)]) => "sum($WHOLE .* y)", # a slope of 1.42 for 2.84
        # 3.50 for 14.00. Taken since Julia 1.14, see `CASES`.
        (VERSION < v"1.14-" ? (ITERATE => "sum(abs2, $S) * q[1]",) : ())...,
        :(Base.parent(X::Symmetric{Float64,M}) = 2 .* X.data) => "sum($WHOLE * y)", # a slope of 1.42 for 2.84
        # Julia 1.12 makes no copy here. 2.52 for 3.92.
        (VERSION < v"1.11-" ? (:(Base.copy(X::M) = X .+ 1.0) => "sum(Matrix($S)) * q[1]",) : ())...)
    # Not seen yet: a method that writes into the data it is given, where the author's call stays over data. Never run these with `AT`, whose matrix they change.
    const WRITES = (
        :(Base.sum(X::Symmetric{Float64,M}; dims = :) = (X.data[1, 1] = 77.0; sum(X.data; dims))) => "sum(sum($S; dims = 1) * q)",
        :(Base.maximum(X::Symmetric{Float64,M}; dims = :) = (X.data[1, 1] = 77.0; maximum(X.data; dims))) => "sum(maximum($S; dims = 1) * q)",
        :(Base.mapreduce(f, op, X::Symmetric{Float64,M}; dims = :) = (X.data[1, 1] = 77.0; X.data[1:1, :])) => "sum(sum($S; dims = 1) * q)",
        :((::Type{Matrix{Float64}})(X::LowerTriangular{Float64,M}) = (X.data[1, 1] = 77.0; X.data)) => "sum(Matrix(LowerTriangular(A)) * q)")
    const AT = ([0.7, -0.4], [1.5, 0.2], [1.1 0.3; 0.3 1.9])
    kernel_of(line) = Core.eval(@__MODULE__, :(@kernel $(gensym(:line))(q::V, y::V, A::M) = begin; lp::Float64 = $(Meta.parse(line)); end))
    plain_of(line) = Core.eval(@__MODULE__, :((q, y, A) -> $(Meta.parse(line))))
    own_ones() = Set{Method}(m for f in (cholesky, Symmetric, sum, maximum, mapreduce, Matrix{Float64}, adjoint, getindex, iterate, parent, copy, Core.kwcall)
        for m in Base.invokelatest(methods, f) if m.module === @__MODULE__)
    "Run `f` while the author has `method`."
    function beside(f, method)
        Core.eval(@__MODULE__, method)
        own = own_ones()
        isempty(own) && error("no method was added")
        try Base.invokelatest(f) finally foreach(Base.delete_method, own) end
    end
end
@testset "another form beside an own method: $(first(method.args))" for (method, (refused, taken)) in OtherForms.CASES
    OtherForms.beside(method) do
        for line in refused
            @test_throws r"a method of yours" gradient_kernel(OtherForms.kernel_of(line); active = :q)
        end
        for line in taken
            plain = OtherForms.plain_of(line)
            value, slope = Base.invokelatest(prepare(gradient_kernel(OtherForms.kernel_of(line); active = :q)), OtherForms.AT...)
            @test value ≈ Base.invokelatest(plain, OtherForms.AT...)
            @test close_to(slope, difference(q -> Base.invokelatest(plain, q, OtherForms.AT[2:3]...), OtherForms.AT[1:1], 1); tolerance = 1e-6)
        end
    end
end
@testset "known wrong beside an own method: $(first(method.args))" for (method, line) in OtherForms.WRONG
    OtherForms.beside(method) do
        plain = OtherForms.plain_of(line)
        value, slope = Base.invokelatest(prepare(gradient_kernel(OtherForms.kernel_of(line); active = :q)), OtherForms.AT...)
        # Outside of `@test_broken`, which takes any error for a broken test.
        right = value ≈ Base.invokelatest(plain, OtherForms.AT...) &&
            close_to(slope, difference(q -> Base.invokelatest(plain, q, OtherForms.AT[2:3]...), OtherForms.AT[1:1], 1); tolerance = 1e-6)
        @test_broken right
    end
end
@testset "known, an own method that writes: $(first(method.args))" for (method, line) in OtherForms.WRITES
    OtherForms.beside(method) do
        # Outside of `@test_broken`, which takes any error for a broken test.
        said = try
            gradient_kernel(OtherForms.kernel_of(line); active = :q)
            "no error"
        catch e
            e isa GradientError ? sprint(showerror, e) : rethrow()
        end
        refused = occursin("writes into an array it is given", said)
        @test_broken refused
    end
end
