module DirichletMultinomialGraphTests
using Test, ReactiveKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    dirichlet_multinomial, dirichlet_multinomial_logdensity
import Distributions, SpecialFunctions, Enzyme
import DifferentiationInterface as DI

@kernel dm_events(events::Vector{Vector{Int}}, n::Int, alpha::Vector{Float64}) = begin
    scores = plate(events, Ref(n), Ref(alpha)) do y,n,a
        dirichlet_multinomial(n,a).logpdf(y)
    end
    return sum(scores)
end

@testset "DirichletMultinomial graph support and derivatives" begin
    density = prepare(dirichlet_multinomial_logdensity)
    for alpha in ([0.2,0.5,0.3], [1.2,2.5,0.7]), y in ([2,3,1], [0,6,0])
        n = sum(y)
        @test density(y,n,alpha) ≈ Distributions.logpdf(Distributions.DirichletMultinomial(n,alpha),y)
        for total in (n-1,n+1)
            @test density(y,total,alpha) == -Inf
        end
    end
    for y in ([1.5,3.5,1.0], [-1,6,1], [NaN,3,3], [Inf,3,3])
        @test density(y,6,[0.2,0.5,0.3]) == -Inf
    end
    for y in ([2,3], [2,3,1,0])
        @test_throws DimensionMismatch density(y,6,[0.2,0.5,0.3])
    end
    @test_throws DomainError density([2,3,1],0,[0.2,0.5,0.3])
    @test_throws DomainError density([2,3,1],6,[-0.2,0.5,0.3])
    @test density([2,3,1],6,3) ≈ Distributions.logpdf(Distributions.DirichletMultinomial(6,3),[2,3,1])
    for count in (1,64)
        data = [isodd(i) ? [2,3,1] : [0,6,0] for i in 1:count]
        saved = deepcopy(data)
        alpha = [0.2,0.5,0.3]
        f = prepare(dm_events;bound=(events=data,n=6))
        reference = sum(Distributions.logpdf(Distributions.DirichletMultinomial(6,alpha),y)
            for y in data)
        @test f(alpha) ≈ reference
        evaluator = string(code_expr(f))
        @test occursin("bound_plate_logpdf__coefficient",evaluator)
        @test !occursin("coefficient.normalizers",evaluator)
        g = DI.gradient(f,DI.AutoEnzyme(;mode=Enzyme.Reverse),alpha)
        a0 = sum(alpha)
        expected = [sum(SpecialFunctions.digamma(a0)-SpecialFunctions.digamma(6+a0) +
            SpecialFunctions.digamma(y[i]+alpha[i])-SpecialFunctions.digamma(alpha[i]) for y in data)
            for i in eachindex(alpha)]
        @test g ≈ expected rtol=1e-10 atol=1e-10
        h = 1e-5
        fd = [(f(alpha .+ (1:3 .== i).*h)-f(alpha .- (1:3 .== i).*h))/(2h) for i in 1:3]
        @test g ≈ fd rtol=1e-8 atol=1e-7
        @test data == saved
        @test alpha == [0.2,0.5,0.3]
        other_data = [[6,0,0] for _ in 1:count]
        rebound = prepare(dm_events;bound=(events=other_data,n=6))
        @test rebound(alpha) ≈ count*Distributions.logpdf(
            Distributions.DirichletMultinomial(6,alpha),[6,0,0])
        @test f(alpha) ≈ reference
    end
end

@testset "DirichletMultinomial at large concentrations" begin
    # Each cell was loggamma(y + a) - loggamma(a) and the shared term
    # loggamma(alpha_sum) - loggamma(n + alpha_sum); both cancel at a large
    # concentration (73 nats off at kappa = 1e16, the density positive). The
    # oracle is the density at the exact Float64 inputs, with its slope in each
    # log concentration. With alpha = kappa * pi the law tends to the
    # multinomial of pi.
    density = prepare(dirichlet_multinomial_logdensity)
    backend = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    oracle(f) = setprecision(f, BigFloat, 1024)
    lg, psi = SpecialFunctions.loggamma, SpecialFunctions.digamma
    reference(y, n, alpha) = oracle() do
        A = big.(alpha)
        A0 = sum(A)
        (Float64(lg(big(n) + 1) + lg(A0) - lg(n + A0) +
             sum(lg(y[i] + A[i]) - lg(big(y[i]) + 1) - lg(A[i]) for i in eachindex(A))),
         Float64[A[i] * (psi(A0) - psi(n + A0) + psi(y[i] + A[i]) - psi(A[i]))
             for i in eachindex(A)])
    end
    pis = [0.2, 0.5, 0.3]
    for y in ([2, 3, 1], [0, 6, 0], [40, 7, 30], [64, 1, 65], [700, 20, 300]),
            kappa in (1e2, 1e3, 1e6, 1e9, 1e12, 1e16, 1e20, 2.5e23)
        alpha = kappa .* pis
        n = sum(y)
        expected, slopes = reference(y, n, alpha)
        tol = 256 * eps() * (n + 1) * log(kappa)
        value = density(y, n, alpha)
        @test value ≈ expected atol = tol
        g = DI.gradient(a -> density(y, n, a), backend, alpha)
        @test alpha .* g ≈ slopes atol = tol
        multinomial = lg(n + 1.0) + sum(y[i] * log(pis[i]) - lg(y[i] + 1.0) for i in 1:3)
        @test abs(value - multinomial) <= n^2 / minimum(alpha) + tol
    end
    # Every concentration just below the threshold (the retained log-gammas),
    # concentrations on both sides of it in one vector (`logrising` in every
    # cell), and a total whose shared term cancels although every
    # concentration is below it.
    for alpha in ([prevfloat(256.0), 255.0, 0.4], [255.0, 256.0, 1e8],
            [prevfloat(256.0), 3e9, 0.4], fill(250.0, 2000))
        y = zeros(Int, length(alpha))
        y[1:3] .= (3, 70, 1)
        n = sum(y)
        expected, slopes = reference(y, n, alpha)
        tol = 256 * eps() * (n + 1) * log(sum(alpha))
        @test density(y, n, alpha) ≈ expected atol = tol
        g = DI.gradient(a -> density(y, n, a), backend, alpha)
        @test alpha .* g ≈ slopes atol = tol
    end
    # No concentrations: no counts sum to a positive total.
    @test density(Int[], 3, Float64[]) == -Inf
    # Many events sharing one large concentration, data bound.
    data = [isodd(i) ? [2, 3, 1] : [0, 6, 0] for i in 1:64]
    f = prepare(dm_events; bound = (events = data, n = 6))
    for kappa in (1e12, 1e20)
        alpha = kappa .* pis
        @test f(alpha) ≈ sum(first(reference(y, 6, alpha)) for y in data) rtol = 1e-13
    end
end
end
