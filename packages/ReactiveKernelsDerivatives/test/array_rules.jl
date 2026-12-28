# A function of arrays whose reverse ReactiveKernels owns, as `rk_symmetric_eigvecs`, or one that
# `derivative_rule` makes from a graph with a reverse in it. The gradient calls the two halves of
# that graph. The value is held against the kernel, the slopes against differences, then Enzyme's.
module ArrayRules
using ReactiveKernels, ReactiveKernelsDerivatives, LinearAlgebra, Test
using DifferentiationInterface: AutoEnzyme
using MutatingFunctions
import Enzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")
const V, M = Vector{Float64}, Matrix{Float64}

# `y = X * b .+ s` has a reverse in the vector `b` and in the number `s`, and none in the data `X`.
@kernel line_graph(X::M, b::V, s::Float64, y_bar::V) = begin
    y::V = X * b .+ s
    b_bar::V = transpose(X) * y_bar
    s_bar::Float64 = sum(y_bar)
    return y, b_bar, s_bar
end
const line = derivative_rule(line_graph; primal = :y, covector = :y_bar, cotangents = (X = nothing, b = :b_bar, s = :s_bar), name = :line)
@kernel energy_graph(b::V, e_bar::Float64) = begin
    e::Float64 = sum(abs2, b) / 2
    b_bar::V = e_bar .* b
    return e, b_bar
end
const energy = derivative_rule(energy_graph; primal = :e, covector = :e_bar, cotangents = (b = :b_bar,), name = :energy)
# A rule for forward mode alone.
@kernel forward_graph(b::V, b_dot::V) = begin
    e::Float64 = sum(abs2, b) / 2
    e_dot::Float64 = sum(b .* b_dot)
    return e, e_dot
end
const forward_only = derivative_rule(forward_graph; primal = :e, directions = (b = :b_dot,), tangent = :e_dot, name = :forward_only)

last_value(S, x) = (R = rk_symmetric_eigvals(S); R[end] * x)
# `S` is symmetric with three different eigenvalues, also where `q` moves a little.
const S = :(S::M = exp.(X .* q[1]) + q[2] .* Matrix{Float64}(I, 3, 3))
const SYMMETRIC, WIDE = -[0.0 1.0 4.0; 1.0 0.0 2.0; 4.0 2.0 0.0], [0.5 -0.3; 1.2 0.7; -0.4 1.1]
const OF_A_MATRIX = [
    :(begin; $S; R = rk_symmetric_eigvals(S); sum(log.(R)) + R[1] * q[2]; end),
    :(begin; $S; Q = rk_symmetric_eigvecs(S); sum(abs2, Q[1, :] .* q[1]) + sum((Q .^ 2) .* X); end),
    # Both of one matrix, as in a Gaussian process over a grid.
    :(begin; $S; Q = rk_symmetric_eigvecs(S); R = rk_symmetric_eigvals(S); -0.5 * sum((Q' * X) .^ 2 ./ (R .+ q[1])); end),
    # One number as the slope of every entry.
    :(begin; $S; sum(rk_symmetric_eigvals(S)); end),
    :(begin; $S; q[1] > 0 ? sum(rk_symmetric_eigvals(S) .* q[2]) : q[2]; end),
    :(begin; $S; last_value(S, q[2]); end),
    :(sum(rk_symmetric_eigvals(X)) * q[1]),
]
const OF_TWO = [
    :(sum(abs2, line(X, sin.(q), q[1]^2))), :(sum(line(X, [1.0, 2.0], q[1]^2))), :(begin; y = line(X, q, 1.0); y[2] * q[1]; end),
    :(energy(sin.(q)) * q[2]), :(energy(line(X, q, 0.0)) + energy(q)),
    :(begin; s = 0.0; for k in 1:3; s += energy(q .* k); end; s; end),
    # As many passes as the data has rows. They do not depend on each other.
    :(begin; s = 0.0; for k in 1:size(X, 1); s += energy(q .* k); end; s; end),
    # The same call twice, and the value of an arm used behind the branch.
    :(energy(q) + energy(q) * q[1]), :(begin; e = q[1] > 0 ? energy(q) : q[2]; e^2; end),
    :(begin; e = q[1] < 0 ? energy(q) : q[2]; e^2; end),
]
plain(block) = eval(:((q, X) -> $block))
kernel_of(block) = eval(:(@kernel $(gensym(:ruled))(q::V, X::M) = begin; lp::Float64 = $block; end))
theirs(kernel, args...) = Base.invokelatest(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp), args...)

@testset "the reverse of a rule: $block" for (blocks, X) in ((OF_A_MATRIX, SYMMETRIC), (OF_TWO, WIDE)), block in blocks
    q = [0.3, 0.8]
    f, kernel = plain(block), kernel_of(block)
    value, slopes = Base.invokelatest(prepare(gradient_kernel(kernel; active = :q, want = :lp)), q, X)
    @test value === Base.invokelatest(f, q, X)
    true_ones = Base.invokelatest(difference, f, (q, X), 1)
    like_enzyme((slopes,), (last(theirs(kernel, q, X)),), (true_ones,); tolerance = 1e-10, known = 1e-7)
end
# Only the upper triangle is read: an entry above the diagonal stands for two places and has the slope
# of both, and an entry below it has the slope 0.
@testset "the matrix itself is the parameter" begin
    @eval @kernel of_the_matrix(A::M, X::M) = begin; lp::Float64 = sum(rk_symmetric_eigvals(A) .* [1.0, 2.0, 4.0]); end
    A = [2.0 0.1 0.3; 0.1 1.0 -0.2; 0.3 -0.2 0.5]
    value, slopes = Base.invokelatest(prepare(gradient_kernel(of_the_matrix; active = :A, want = :lp)), A, A)
    values, vectors = eigen(Symmetric(A))
    @test value === sum(values .* [1.0, 2.0, 4.0])
    G = vectors * Diagonal([1.0, 2.0, 4.0]) * vectors'
    @test slopes ≈ triu(G) + triu(G, 1) rtol = 1e-12
    of_values(A) = sum(eigen(Symmetric(A)).values .* [1.0, 2.0, 4.0])
    @test slopes ≈ difference(of_values, (A,), 1) rtol = 1e-7
end

# The slope is right as well where one triangle moves and the other does not.
@testset "only one triangle depends on the parameter: $block" for block in (
        :(sum(rk_symmetric_eigvals(triu(X .* q[1]) + X) .* [1.0, 2.0, 4.0])),
        :(sum(rk_symmetric_eigvecs(triu(exp.(X .* q[1]))) .^ 2 .* X)),
        :(sum(rk_symmetric_eigvals(X .* q[1] - triu(X .* q[1]) + X) .* [1.0, 2.0, 4.0]) + q[1]))
    f, kernel = plain(block), kernel_of(block)
    X = [2.0 0.4 0.3; 0.4 1.0 -0.2; 0.3 -0.2 0.5]
    value, slopes = Base.invokelatest(prepare(gradient_kernel(kernel; active = :q, want = :lp)), [0.4], X)
    @test value === Base.invokelatest(f, [0.4], X)
    @test slopes ≈ Base.invokelatest(difference, f, ([0.4], X), 1) rtol = 1e-7
    @test slopes ≈ last(theirs(kernel, [0.4], X)) rtol = 1e-12
end

# `energy` keeps the array that it is given for the way back, which is a buffer here.
@testset "prepared without allocations: $block" for (block, X) in (OF_A_MATRIX[3] => SYMMETRIC, :(energy(sin.(q)) * q[2]) => WIDE,
        :(energy(sin.(q)) * sum(exp.(q)) * sum(abs2, cos.(q))) => WIDE)
    f, g = plain(block), gradient_kernel(kernel_of(block); active = :q, want = :lp)
    reusing = Base.invokelatest(prepare_nonallocating, g, [0.3, 0.8], X)
    for q in ([0.3, 0.8], [0.7, 0.9], [0.3, 0.8])
        value, slopes = Base.invokelatest(reusing, q, X)
        @test value ≈ Base.invokelatest(f, q, X) rtol = 1e-14
        @test slopes ≈ Base.invokelatest(difference, f, (q, X), 1) rtol = 1e-6
    end
end

# The rule has no reverse there, and what it is given or gives must not change before the way back.
@kernel in_a_plate(q::V, X::M) = begin
    A::M = X .* q[1]
    cells = plate(eachcol(A)) do a
        energy(a)
    end
    lp::Float64 = sum(cells)
end
@testset "a rule that is refused" begin
    refused(block, words) = @test_throws words gradient_kernel(kernel_of(block); active = :q, want = :lp)
    refused(:(sum(line(X .* q[1], q, 1.0))), "`line` has no reverse in `X` and `b`")
    refused(:(forward_only(q)), "`forward_only` has no reverse in `b`")
    refused(:(sum(energy.(q))), "`energy`: the reverse of this function is written for one call, not for a dot")
    refused(:(begin; A = zeros(2); for i in 1:2; A[i] = q[i]; end; e = energy(A); for i in 1:2; A[i] = 2 * q[i]; end; e + sum(A); end), "a write into `A`, which another value may share")
    refused(:(energy((q[1], q[2]))), "`energy`")
    # Each pass writes over the array that the rule keeps for the way back.
    refused(:(begin; A = zeros(2); s = 0.0; for k in 1:3; for i in 1:2; A[i] = q[i] * k; end; s += energy(A); end; s; end), "a loop whose reverse needs a")
    refused(:(begin; A = zeros(2); s = 0.0; e = 0.0; for k in 1:3; for i in 1:2; A[i] = q[i] * k; end; s += e * q[1]; e = energy(A); end; s; end), "a loop whose reverse needs a")
    # Each pass reads the one before, so the way back needs what every pass kept.
    refused(:(begin; s = 1.0; for k in 1:size(X, 1); s = s * energy(q .* k); end; s; end), "a loop whose reverse needs a")
    @test_throws "`energy` of a value for each cell of a plate" gradient_kernel(in_a_plate; active = :q)
    refused(:(begin; y = line(X, q, 0.0); for i in 1:3; y[i] = 2 * q[1]; end; sum(y); end), "a write into `y`")
end
end
