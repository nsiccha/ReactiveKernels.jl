# A vector read at a matrix of positions, `x[M]`: a matrix of the size of `M`, whose
# slopes add up in `x` where a position occurs more than once.

using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

module Gathers
using ReactiveKernels
for T in (Float64, Float32)
    V, X = Vector{T}, Matrix{T}
    for (name, body) in (
            # Each entry has a weight of its own.
            :weighted => :(sum(w .* q[M])),
            :alone => :(sum(q[M])),
            :read_again => :(sum(q[M] .^ 2 .* w) + q[1] * q[2]),
            :of_moving => :(sum(w .* exp.(q)[M] .* q[2])),
            # As in a graded response model: one matrix for the rows and one for the columns.
            :by_row_and_column => :(sum(log.(1 .+ exp.(w .* (q[M] .- q[N]))))),
            :in_a_product => :(sum(abs2, q[M] * w')),
            :viewed => :(sum(w .* view(q, M))),
            :in_a_loop => :(begin
                s = zero($T)
                for k in 1:3
                    s += k * q[1] * sum(q[M])
                end
                s
            end))
        @eval @kernel $(Symbol(name, T === Float64 ? "" : "32"))(q::$V, w::$X, M::Matrix{Int}, N::Matrix{Int}) = begin
            lp::$T = $body
        end
    end
end
@kernel at_unsigned(q::Vector{Float64}, w::Matrix{Float64}, M::Matrix{UInt8}) = begin
    lp::Float64 = sum(w .* q[M])
end
@kernel at_flags(q::Matrix{Float64}, w::Vector{Float64}, M::Matrix{Bool}) = begin
    lp::Float64 = sum(w .* q[M])
end
@kernel vector_at_flags(q::Vector{Float64}, w::Vector{Float64}, M::Matrix{Bool}) = begin
    lp::Float64 = sum(w .* q[M])
end
# The read is the same in every pass and leaves the loop, which may have no pass.
@kernel in_a_loop_over(q::Vector{Float64}, u::Vector{Float64}, M::Matrix{Int}) = begin
    lp::Float64 = begin
        s = 0.0
        for k in eachindex(u)
            s += u[k] * q[1] * sum(q[M])
        end
        s
    end
end
# Data read at a matrix, or at the entries that a matrix of flags picks.
@kernel data_vector(q::Vector{Float64}, y::Vector{Float64}, M::Matrix{Int}) = begin
    lp::Float64 = q[1] * sum(abs2, y[M] .- q[2])
end
@kernel data_matrix(q::Vector{Float64}, Y::Matrix{Float64}, M::Matrix{Int}) = begin
    lp::Float64 = q[1] * sum(abs2, Y[M] .- q[2])
end
@kernel data_at_flags(q::Vector{Float64}, Y::Matrix{Float64}, F::Matrix{Bool}) = begin
    lp::Float64 = q[1] * sum(abs2, Y[F] .- q[2])
end
@kernel transposed(q::Vector{Float64}, w::Matrix{Float64}, M::Matrix{Int}) = begin
    lp::Float64 = sum(w .* q[transpose(M)])
end
@kernel of_a_view(q::Vector{Float64}, w::Matrix{Float64}, M::Matrix{Int}) = begin
    lp::Float64 = sum(w .* q[view(M, :, 1:2)])
end
# An author's own matrix of whole numbers, whose reads write.
struct Own <: AbstractMatrix{Int}
    a::Matrix{Float64}
end
Base.size(s::Own) = size(s.a)
Base.getindex(s::Own, i::Int, j::Int) = (s.a[1] = 9.0; i)
@kernel at_an_own_matrix(q::Vector{Float64}, w::Matrix{Float64}, M::Own) = begin
    lp::Float64 = sum(w .* q[M])
end
# A column of a matrix, read at a matrix of positions.
@kernel of_a_column(A::Matrix{Float64}, w::Matrix{Float64}, M::Matrix{Int}, j::Int) = begin
    c = A[:, j]
    lp::Float64 = sum(w .* c[M] .^ 2)
end
@kernel of_each_column(A::Matrix{Float64}, w::Matrix{Float64}, M::Matrix{Int}) = begin
    lp::Float64 = begin
        s = 0.0
        for j in axes(A, 2)
            c = A[:, j]
            s += j * sum(w .* c[M] .^ 2)
        end
        s
    end
end
end

bytes_of(f, args) = kept_bytes(f, args...)
const NAMES = (:weighted, :alone, :read_again, :of_moving, :by_row_and_column, :in_a_product, :viewed, :in_a_loop)
# 2 stands three times in `M`, and 4 nowhere.
const POSITIONS = ([1 2 2; 3 2 1], [3 3 1; 2 1 1])

# Sums of 3,600 numbers of 32 bits: of the slopes that add up in a loop, Enzyme's are 6e-5 from
# the exact ones and these 1.4e-5.
@testset "a vector at a matrix of positions: $name, $T" for T in (Float64, Float32), name in NAMES
    kernel = getglobal(Gathers, Symbol(name, T === Float64 ? "" : "32"))
    q, w, tolerance = T[0.3, -0.4, 0.5, 0.7], T[0.5 -1 2; 1.5 0.25 -0.5], T === Float64 ? 1e-13 : 1e-4
    g, theirs = gradient_kernel(kernel; active = :q), ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    f = prepare(extract(kernel; want = :lp))
    for (weights, places) in ((w, POSITIONS), (repeat(w, 200, 3), map(M -> repeat(M, 200, 3), POSITIONS)), (zeros(T, 0, 3), (zeros(Int, 0, 3), zeros(Int, 0, 3))))
        args = (q, weights, places...)
        value, slopes = prepare(g)(args...)
        @test value isa T && slopes isa Vector{T}
        @test value ≈ f(args...) rtol = tolerance
        @test slopes ≈ theirs(args...)[2] rtol = tolerance
        if T === Float64
            h(k) = 1e-6 .* (1:4 .== k)
            @test slopes ≈ [(f(q .+ h(k), args[2:end]...) - f(q .- h(k), args[2:end]...)) / 2e-6 for k in 1:4] rtol = 1e-7 atol = 1e-7
        end
        fixed = prepare_nonallocating(g, args...)
        @test fixed(args...)[2] ≈ slopes rtol = tolerance
        @test bytes_of(fixed, args) == 0
    end
end

@testset "a vector at a matrix of positions: slopes by hand" begin
    q, w = [0.3, -0.4, 0.5, 0.7], [0.5 -1 2; 1.5 0.25 -0.5]
    g = prepare(gradient_kernel(Gathers.weighted; active = :q))
    # 1 at (1, 1) and (2, 3); 2 at (1, 2), (1, 3) and (2, 2); 3 at (2, 1).
    @test g(q, w, POSITIONS...)[2] ≈ [0.5 - 0.5, -1 + 2 + 0.25, 1.5, 0]
    @test g(q, zeros(0, 0), zeros(Int, 0, 0), zeros(Int, 0, 0)) == (0.0, zeros(4))
    @test isnan(g([NaN, 1, 1, 1], w, POSITIONS...)[1])
    @test_throws BoundsError g(q, w, [1 2 5; 3 2 1], POSITIONS[2])
    @test_throws DimensionMismatch g(q, w[:, 1:2], POSITIONS...)
    @test prepare(gradient_kernel(Gathers.at_unsigned; active = :q))(q, w, UInt8.(POSITIONS[1]))[2] ≈ [0, 1.25, 1.5, 0]
    # A matrix of flags picks entries and is no matrix of positions.
    @test_throws GradientError gradient_kernel(Gathers.at_flags; active = :q)
    @test_throws GradientError gradient_kernel(Gathers.vector_at_flags; active = :q)
end

differences(f, x; h = 1e-6) = map(eachindex(x)) do k
    up, down = copy(x), copy(x)
    up[k] += h; down[k] -= h
    (f(up) - f(down)) / 2h
end

@testset "a vector at a matrix of positions: with reused buffers a wrong position throws" begin
    q, w = [0.3, -0.4, 0.5, 0.7], [0.5 -1 2; 1.5 0.25 -0.5]
    fixed = prepare_nonallocating(gradient_kernel(Gathers.weighted; active = :q), q, w, POSITIONS...)
    slopes = copy(fixed(q, w, POSITIONS...)[2])
    for wrong in (0, 5)
        @test_throws BoundsError fixed(q, w, [1 2 wrong; 3 2 1], POSITIONS[2])
    end
    @test fixed(q, w, POSITIONS...)[2] == slopes
end

@testset "a vector at a matrix of positions: other kinds of matrices" begin
    q, w, M = [0.3, -0.4, 0.5, 0.7], [0.5 -1 2; 1.5 0.25 -0.5], POSITIONS[1]
    turned, viewed = prepare(gradient_kernel(Gathers.transposed; active = :q)), prepare(gradient_kernel(Gathers.of_a_view; active = :q))
    # `transpose(M)` is [1 3; 2 2; 2 1], and `view(M, :, 1:2)` is [1 2; 3 2].
    @test turned(q, [0.5 -1; 2 1.5; 0.25 -0.5], M)[2] ≈ [0.5 - 0.5, 2 + 1.5 + 0.25, -1, 0]
    @test viewed(q, w[:, 1:2], M)[2] ≈ [0.5, -1 + 0.25, 1.5, 0]
    @test_throws r"writes? into|reads a `Own` with Julia's code|a read of" gradient_kernel(Gathers.at_an_own_matrix; active = :q)
end

# Julia repeats an axis of length 1. The reverse does not, and says so.
@testset "a vector at a matrix of positions: one row against two" begin
    q, w = [0.3, -0.4, 0.5, 0.7], [0.5 -1 2; 1.5 0.25 -0.5]
    g = gradient_kernel(Gathers.weighted; active = :q)
    for M in ([1 2 2], reshape([1, 2], 2, 1)), f in (prepare(g), prepare_nonallocating(g, q, w, POSITIONS...))
        @test_throws DimensionMismatch f(q, w, M, M)
    end
end

@testset "data at a matrix, $name" for (name, y, places) in ((:data_vector, [1.5, 2.5, -1.0], ([1 2 2; 3 2 1], [3 3 1; 1 2 1])),
        (:data_matrix, [1.5 2.5; -1.0 0.5], ([1 4 2; 3 2 1], [4 4 1; 1 3 1])), (:data_at_flags, [1.5 2.5; -1.0 0.5], ([true false; true true], [false false; true false], [false false; false false])))
    q, kernel = [0.7, 0.2], getglobal(Gathers, name)
    g = gradient_kernel(kernel; active = :q)
    ordinary, fixed = prepare(g), prepare_nonallocating(g, q, y, first(places))
    for M in places
        value, slopes = 0.7 * sum(abs2, y[M] .- 0.2; init = 0.0), [sum(abs2, y[M] .- 0.2; init = 0.0), -1.4 * sum(y[M] .- 0.2; init = 0.0)]
        for f in (ordinary, fixed)
            @test first(f(q, y, M)) ≈ value
            @test last(f(q, y, M)) ≈ slopes
        end
    end
    # The matrix that is read at positions is made in storage that the gradient keeps. How many entries flags pick can change.
    name === :data_at_flags || for M in (last(places), repeat(last(places), 200, 3))
        @test bytes_of(prepare_nonallocating(g, q, y, M), (q, y, M)) == 0
    end
end

@testset "a vector at a matrix of positions: one gradient, other positions" begin
    q, w = [0.3, -0.4, 0.5, 0.7], [0.5 -1 2; 1.5 0.25 -0.5]
    g = gradient_kernel(Gathers.weighted; active = :q)
    ordinary, fixed = prepare(g), prepare_nonallocating(g, q, w, POSITIONS...)
    by_hand(w, M) = [sum(w[M .== k]; init = 0.0) for k in 1:4]
    # Of the size of the first ones, of another size, and the first ones again.
    for (weights, M) in ((w, [4 4 1; 4 3 3]), ([2.0 -3.0], [3 3]), (repeat(w, 3, 2), repeat([1 4 2; 2 2 4], 3, 2)), (w, POSITIONS[1]))
        @test ordinary(q, weights, M, M)[2] ≈ by_hand(weights, M)
        @test fixed(q, weights, M, M)[2] ≈ by_hand(weights, M)
    end
end

@testset "a vector at a matrix of positions: in a loop with $(length(u)) passes" for u in ([0.5, -1.0, 2.0], Float64[])
    q, M = [0.3, -0.4, 0.5, 0.7], POSITIONS[1]
    g, theirs = gradient_kernel(Gathers.in_a_loop_over; active = :q), ad_value_and_gradient_kernel(Gathers.in_a_loop_over, AutoEnzyme(); active = :q, want = :lp)
    f = prepare(extract(Gathers.in_a_loop_over; want = :lp))
    value, slopes = prepare(g)(q, u, M)
    @test value ≈ f(q, u, M) rtol = 1e-13
    @test slopes ≈ theirs(q, u, M)[2] rtol = 1e-13
    @test slopes ≈ differences(x -> f(x, u, M), q) rtol = 1e-7 atol = 1e-7
    # Without a pass nothing is read, so a wrong position is not looked at.
    wrong = [1 2 5; 3 2 1]
    isempty(u) ? (@test prepare(g)(q, u, wrong) == (0.0, zeros(4))) : (@test_throws BoundsError prepare(g)(q, u, wrong))
end

@testset "a column at a matrix of positions: $name" for (name, rest) in ((:of_a_column, (2,)), (:of_each_column, ()))
    A, w, M = [0.3 -0.2; -0.4 0.6; 0.5 1.1; 0.7 -0.9], [0.5 -1 2; 1.5 0.25 -0.5], POSITIONS[1]
    kernel = getglobal(Gathers, name)
    g, theirs = gradient_kernel(kernel; active = :A), ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :A, want = :lp)
    f = prepare(extract(kernel; want = :lp))
    value, slopes = prepare(g)(A, w, M, rest...)
    @test value ≈ f(A, w, M, rest...) rtol = 1e-13
    @test slopes isa Matrix{Float64}
    @test slopes ≈ theirs(A, w, M, rest...)[2] rtol = 1e-13
    @test vec(slopes) ≈ differences(x -> f(x, w, M, rest...), A) rtol = 1e-7 atol = 1e-7
    @test_throws BoundsError prepare(g)(A, w, [1 2 5; 3 2 1], rest...)
end
