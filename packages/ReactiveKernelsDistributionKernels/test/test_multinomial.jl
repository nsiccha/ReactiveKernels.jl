module MultinomialGraphTests
using Test, ReactiveKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    multinomial, multinomial_logdensity
import Distributions, Enzyme
import DifferentiationInterface as DI

@kernel multinomial_events(events::Vector{Vector{Int}}, n::Int, p::Vector{Float64}) = begin
    scores = plate(events, Ref(n), Ref(p)) do y, n, q
        multinomial(n, q).logpdf(y)
    end
    return sum(scores)
end

@testset "Multinomial graph support and derivatives" begin
    density = prepare(multinomial_logdensity)
    for p in ([0.2, 0.5, 0.3], [0.0, 0.4, 0.6]), y in ([2, 3, 1], [0, 6, 0], [0, 0, 0])
        n = sum(y)
        @test density(y, n, p) ≈ Distributions.logpdf(Distributions.Multinomial(n, p), y)
        for total in (n - 1, n + 1)
            total >= 0 && @test density(y, total, p) == -Inf
        end
    end
    # A positive count at a zero probability is outside the support.
    @test density([1, 2, 3], 6, [0.0, 0.4, 0.6]) == -Inf
    for y in ([1.5, 3.5, 1.0], [-1, 6, 1], [NaN, 3, 3], [Inf, 3, 3])
        @test density(y, 6, [0.2, 0.5, 0.3]) == -Inf
    end
    for y in ([2, 3], [2, 3, 1, 0])
        @test_throws DimensionMismatch density(y, sum(y), [0.2, 0.5, 0.3])
    end
    @test_throws DomainError density([2, 3, 1], -1, [0.2, 0.5, 0.3])
    @test_throws DomainError density([2, 3, 1], 6, [-0.2, 0.9, 0.3])
    @test_throws DomainError density([2, 3, 1], 6, [0.2, 0.5, 0.4])
    # An integer p is that many equally likely categories, as in Distributions.
    @test density([2, 3, 1], 6, 3) ≈
        Distributions.logpdf(Distributions.Multinomial(6, 3), [2, 3, 1])

    backend = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    for count in (1, 64)
        data = [isodd(i) ? [2, 3, 1] : [0, 6, 0] for i in 1:count]
        saved = deepcopy(data)
        p = [0.2, 0.5, 0.3]
        f = prepare(multinomial_events; bound = (events = data, n = 6))
        reference = sum(Distributions.logpdf(Distributions.Multinomial(6, p), y) for y in data)
        @test f(p) ≈ reference
        # The count-only coefficient reads no probability: bound data fixes it.
        @test occursin("bound_plate_logpdf__coefficient", string(code_expr(f)))
        g = DI.gradient(f, backend, p)
        @test g ≈ [sum(y[i] for y in data) / p[i] for i in eachindex(p)] rtol = 1e-12
        @test data == saved
        @test p == [0.2, 0.5, 0.3]
    end
    # 0 log(0): a zero count at a zero probability has a finite derivative.
    f = prepare(multinomial_events; bound = (events = [[0, 2, 4], [0, 6, 0]], n = 6))
    p = [0.0, 0.4, 0.6]
    @test f(p) ≈ sum(Distributions.logpdf(Distributions.Multinomial(6, p), y)
        for y in ([0, 2, 4], [0, 6, 0]))
    g = DI.gradient(f, backend, p)
    @test all(isfinite, g)
    @test g[2:3] ≈ [8 / 0.4, 4 / 0.6]
end
end
