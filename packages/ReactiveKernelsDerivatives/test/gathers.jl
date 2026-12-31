# A vector read at a matrix of positions, `x[M]`: a matrix of the size of `M`, whose
# slopes add up in `x` where a position occurs more than once.

using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme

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
end

@noinline bytes_of(f::F, args::A) where {F,A} = (f(args...); @allocated f(args...))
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
end
