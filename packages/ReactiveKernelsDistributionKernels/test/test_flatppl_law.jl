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

@testset "Response means, scales and shapes" begin
    for (f, ports, law) in (
            (D.negative_binomial2, (:mu, :phi), "NegativeBinomial(y, ((y) / (x)))"),
            (D.negative_binomial2, (:log_mu, :phi), "NegativeBinomial(y, ((y) / (exp(x))))"),
            (D.gamma, (:mu, :shape), "Gamma(y, ((y) / (x)))"),
            (D.gamma, (:log_mu, :shape), "Gamma(y, exp(log(y) - (x)))"),
            (D.gamma, (:scale, :shape), "Gamma(y, (1.0 / (x)))"),
            (D.gamma, (:log_scale, :shape), "Gamma(y, exp(-(x)))"),
            (D.beta, (:mu, :precision), "Beta(((y) * (x)), ((y) * (1.0 - (x))))"),
            (D.beta, (:logit_mu, :precision), "Beta(((y) * invlogit(x)), ((y) * invlogit(-(x))))"),
            (D.weibull, (:theta, :k), "Weibull(y, x)"),
            (D.weibull, (:log_theta, :k), "Weibull(y, exp(x))"))
        @test flatppl_law(f, ("x", "y"); ports) == law
        @test flatppl_law(f, ("eta + offset", "aux"); ports, broadcast=true) ==
              "broadcast((x, y) -> $law, eta + offset, aux)"
        for broadcast in (false, true)
            @test_throws ArgumentError flatppl_law(f, ("x",); ports, broadcast)
            @test_throws ArgumentError flatppl_law(f, ("x", "y"); ports=(:mu, :unknown), broadcast)
        end
    end
    @test flatppl_law(D.beta, ("a + b", "s + t"); ports=(:logit_mu, :precision)) ==
          "Beta(((s + t) * invlogit(a + b)), ((s + t) * invlogit(-(a + b))))"
    @test flatppl_law(D.gamma, ("a + b", "s + t"); ports=(:log_mu, :shape)) ==
          "Gamma(s + t, exp(log(s + t) - (a + b)))"
    @test flatppl_law(D.gamma, ("a + b", "s + t"); ports=(:log_scale, :shape)) ==
          "Gamma(s + t, exp(-(a + b)))"
    for (f, ports) in ((D.beta, (:a, :b)), (D.gamma, (:shape, :rate)), (D.weibull, (:k, :theta)))
        for broadcast in (false, true)
            @test flatppl_law(f, ("x", "y"); ports, broadcast) ==
                  flatppl_law(f, ("x", "y"); broadcast)
        end
    end
    @test_throws ArgumentError flatppl_law(D.gamma, ("s", "x"); ports=(:shape, :mu))
    @test_throws ArgumentError flatppl_law(normal, ("x", "y"); ports=(:mu, :phi))
end
end
