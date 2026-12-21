module FlatPPLLawTests

using Test
import ReactiveKernelsDistributionKernels: flatppl_law, DistributionKernelSources as D

normal(x,y) = x + y

@testset "FlatPPL constructor identity and positional arguments" begin
    for (kernel, target, args) in (
            (D.normal, "Normal", ("mu","sigma")),
            (D.cauchy, "Cauchy", ("mu","s")),
            (D.laplace, "Laplace", ("mu","s")),
            (D.logistic, "Logistic", ("mu","s")),
            (D.lognormal, "LogNormal", ("loc","s")),
            (D.gamma, "Gamma", ("k","rate")),
            (D.inverse_gamma, "InverseGamma", ("alpha","beta")),
            (D.beta, "Beta", ("alpha","beta")),
            (D.chi_squared, "ChiSquared", ("df",)),
            (D.weibull, "Weibull", ("k","s")),
            (D.binomial, "Binomial", ("n","p")),
            (D.bernoulli, "Bernoulli", ("p",)),
            (D.poisson, "Poisson", ("rate",)))
        @test flatppl_law(kernel,args) == "$target($(join(args,", ")))"
        vector = flatppl_law(kernel,args; broadcast=true)
        if target in ("LogNormal", "Gamma", "InverseGamma", "Beta", "Weibull")
            @test vector == "broadcast((x, y) -> $target(x, y), $(join(args,", ")))"
        elseif target == "ChiSquared"
            @test vector == "broadcast(x -> ChiSquared(x), df)"
        else
            @test vector == "$target.($(join(args,", ")))"
        end
        @test_throws ArgumentError flatppl_law(kernel,(); broadcast=true)
        @test_throws ArgumentError flatppl_law(kernel,())
    end
    @test flatppl_law(D.uniform, ("lo","hi")) == "Uniform(interval(lo, hi))"
    @test flatppl_law(D.exponential, ("a + b",)) == "Exponential(1.0 / (a + b))"
    @test flatppl_law(D.exponential, ("s",); broadcast=true) ==
          "broadcast(x -> Exponential(1.0 / (x)), s)"
    @test_throws ArgumentError flatppl_law(D.exponential, ("s", "t"); broadcast=true)
    @test flatppl_law(D.student_t, ("d","m","s")) == "locscale(StudentT(d), m, s)"
    @test flatppl_law(D.negative_binomial2, ("mu","phi")) == "NegativeBinomial(phi, ((phi) / (mu)))"
    @test flatppl_law(D.negative_binomial, ("r","p")) == "NegativeBinomial(r, ((p) / (1.0 - (p))))"
    @test flatppl_law(D._categorical_distribution, ("prob",)) == "Categorical(prob)"
    @test flatppl_law(D.dirichlet, ("alpha",)) == "Dirichlet(alpha)"
    @test_throws ArgumentError flatppl_law(D.dirichlet, ("alpha",); broadcast=true)
    @test_throws ArgumentError flatppl_law(normal, ("mu","sigma"))
    @test_throws ArgumentError flatppl_law(D.normal, (0.0,1.0))
end
end
