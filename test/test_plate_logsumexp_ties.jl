module PlateLogSumExpTieTests
using Test, ReactiveKernels, Enzyme
using LogExpFunctions: logsumexp

@kernel shifted_scores(offsets::Vector{Float64}, slopes::Vector{Float64}, a::Float64) = begin
    scores = plate(offsets, slopes, Ref(a)) do offset, slope, a
        offset + slope * a
    end
    return logsumexp(scores)
end

@testset "streamed log-sum-exp retains the mass of large finite ties" begin
    k = prepare(shifted_scores)
    offsets, slopes = fill(1e20, 3), [1.0, -1.0, -1.0]
    # The binary fold rounded log(2) away at the second cell, so the third
    # cell received half the derivative and the result was -0.5.
    @test k(offsets, slopes, 0.0) == logsumexp(offsets)
    d(o, s) = last(Enzyme.gradient(Enzyme.Reverse, k, Enzyme.Const(o), Enzyme.Const(s), 0.0))
    @test d(offsets, slopes) ≈ sum(slopes) / 3
    for (o, s, want) in ((Float64[], Float64[], 0.0), ([2.0], [-1.0], -1.0),
            ([-Inf, -Inf], [2.0, -1.0], 0.0), ([Inf, Inf], [2.0, -1.0], 2.0),
            ([NaN, 1.0], [2.0, -1.0], 0.0), ([0.0, -40.0], [1.0, -1.0], 1.0))
        @test isequal(k(o, s, 0.0), logsumexp(o))
        @test d(o, s) ≈ want
    end
end
end
