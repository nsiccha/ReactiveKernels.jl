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

@testset "Response coordinates stay inside the scalar law" begin
    for (f, args, natural, linked, scalar, vector) in (
            (D.poisson, ("a + b",), (:rate,), (:log_rate,), "Poisson(exp(a + b))",
             "broadcast(x -> Poisson(exp(x)), a + b)"),
            (D.bernoulli, ("eta",), (:p,), (:logit,), "Bernoulli(invlogit(eta))",
             "broadcast(x -> Bernoulli(invlogit(x)), eta)"),
            (D.binomial, ("n","eta"), (:n,:p), (:n,:logit), "Binomial(n, invlogit(eta))",
             "broadcast((x, y) -> Binomial(x, invlogit(y)), n, eta)"))
        for broadcast in (false,true)
            @test flatppl_law(f, args; broadcast, ports=natural) == flatppl_law(f, args; broadcast)
            @test flatppl_law(f, args; broadcast, ports=linked) == (broadcast ? vector : scalar)
            @test_throws ArgumentError flatppl_law(f, (); broadcast, ports=linked)
        end
    end
    @test_throws ArgumentError flatppl_law(D.binomial, ("x","n"); ports=(:logit,:n))
    @test_throws ArgumentError flatppl_law(D.poisson, ("x",); ports=(:logit,))
    @test_throws ArgumentError flatppl_law(D.bernoulli, ("x",); ports=(:log_rate,))
    @test_throws ArgumentError flatppl_law(normal, ("x",); ports=(:logit,))
end
end
