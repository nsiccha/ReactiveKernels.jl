module FlatPPLLawTests

using Test
import ReactiveKernelsFlatPPL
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

import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate
using .D: _checked_trial_distribution_parameter, _checked_distribution_parameter

@kernel shape(a) = begin
    w = exp(a)
    y = _checked_trial_distribution_parameter(w / (1.0 + w), false)
end
@kernel shapes(a, b) = begin
    w = exp.(a)
    y = plate(w, b) do w, b
        _checked_trial_distribution_parameter(w * (b * b), true)
    end
end
@kernel square(a) = begin
    y = _checked_trial_distribution_parameter(a * a, true)
end
@kernel selected(a) = begin
    y = _checked_trial_distribution_parameter(ifelse(a > 0, sqrt(abs(a)), 2.0), false)
end
@kernel open_shape(a) = begin
    y = _checked_trial_distribution_parameter(a, false)
end
@kernel shifted(a) = begin
    y = _checked_trial_distribution_parameter(exp(a) - 1.0, false)
end
@kernel half_selected(a) = begin
    y = _checked_trial_distribution_parameter(ifelse(a > 0, exp(a), a), false)
end
@kernel ordinary(a) = begin
    y = _checked_distribution_parameter(exp(a), false)
end

emit(k, d; kw...) = RK.flatppl_source(k, d; want=:y, kw...)
native(k, d) = RK.prepare(k; want=:y)(values(d)...)
# Julia spells the operations of these texts the same way, except those defined
# here. Its ifelse evaluates both values too, and its log rejects a negative number.
function target(src, d)
    m = Module()
    Core.eval(m, :(bound = $((; (Symbol(c) => v for (c, v) in src.constants)...))))
    Core.eval(m, :(const inf = Inf; const lany = any; divide(a, b) = a / b; const loggamma = $(D.SpecialFunctions.loggamma)))
    Core.eval(m, Meta.parseall(src.text))
    Base.invokelatest(getfield(m, :kernel), (d[i] for i in src.inputs)...)
end

@testset "A trial parameter check answers NaN where Julia rejects the point" begin
    src = emit(shape, (; a=0.3))
    for a in (0.3, -300.0, -700.0, 30.0)
        @test target(src, (; a)) == native(shape, (; a)) > 0
    end
    for a in (-800.0, 800.0, NaN)
        @test_throws RK.DistributionParameterFailure native(shape, (; a))
        @test isnan(target(src, (; a)))
    end
    d = (a=[0.3, -1.0], b=[-2.0, 0.0])
    @test target(emit(shapes, d), d) == native(shapes, d) == [exp(0.3) * 4, 0.0]
    @test isequal(target(emit(shapes, d), (a=[0.3, NaN], b=d.b)), [exp(0.3) * 4, NaN])
    @test target(emit(square, (; a=0.0)), (; a=-3.0)) == 9.0
    for a in (4.0, -4.0)
        @test target(emit(selected, (; a)), (; a)) == native(selected, (; a)) == 2.0
    end
    # Julia stops with an error at a negative number, which NaN would hide.
    for k in (open_shape, shifted, half_selected)
        @test_throws DomainError native(k, (; a=-0.3))
        @test_throws "could be negative" emit(k, (; a=0.3))
    end
    @test_throws "FlatPPL has no exceptions" emit(ordinary, (; a=0.3))
    src = emit(open_shape, (; a=0.3); nonnegative=(:a,))
    @test target(src, (; a=0.3)) == 0.3
    @test isnan(target(src, (; a=0.0)))
end

@kernel arm_shape(k::Int, a::Float64, b::Float64) = begin
    y = k == 1 ? log(_checked_trial_distribution_parameter(exp(a) * (b * b), false)) : a
end
@kernel arm_open(k::Int, a::Float64) = begin
    y = k == 1 ? log(_checked_trial_distribution_parameter(a, false)) : 0.0
end
@kernel arm_dotted(k::Int, a::Vector{Float64}) = begin
    y = k == 1 ? sum(_checked_trial_distribution_parameter.(exp.(a), true)) : 0.0
end
@kernel law_per_row(code::Vector{Int}, n::Vector{Int}, eta::Vector{Float64}, b::Float64) = begin
    y = plate(code, n, eta) do c, k, e
        c == 1 ? D.poisson(; rate=_checked_trial_distribution_parameter(exp(e), true)).logpdf(k) :
            D.gamma(; shape=_checked_trial_distribution_parameter(exp(b), false),
                rate=_checked_trial_distribution_parameter(exp(e), false)).logpdf(k + 0.5)
    end
end
@kernel zero_inflated(n::Vector{Int}, eta::Vector{Float64}, zi::Float64) = begin
    y = plate(n, eta) do k, e
        D.zero_inflated_poisson(; rate=_checked_trial_distribution_parameter(exp(e), true), zi).logpdf(k)
    end
end
@kernel zero_inflated_trials(k::Vector{Int}, n::Vector{Int}, eta::Vector{Float64}, zi::Float64) = begin
    y = plate(k, n, eta) do i, m, e
        D.zero_inflated_binomial(; n=m, logit=e, zi).logpdf(i)
    end
end

@testset "A trial parameter check in an arm answers only for that arm" begin
    d = (k=1, a=0.3, b=-2.0)
    src = emit(arm_shape, d)
    for k in (1, 2)
        @test target(src, (; d..., k)) == native(arm_shape, (; d..., k))
    end
    # A point that Julia rejects in this arm has a value in the other one.
    for e in ((; d..., b=0.0), (; d..., a=-800.0), (; d..., a=NaN))
        @test_throws RK.DistributionParameterFailure native(arm_shape, e)
        @test isnan(target(src, e))
        @test isequal(target(src, (; e..., k=2)), native(arm_shape, (; e..., k=2)))
    end
    @test_throws DomainError native(arm_open, (k=1, a=-0.3))
    @test_throws "could be negative" emit(arm_open, (k=1, a=0.3))
    src = emit(arm_open, (k=1, a=0.3); nonnegative=(:a,))
    @test target(src, (k=1, a=0.3)) == log(0.3)
    @test target(src, (k=2, a=0.0)) == 0.0
    for k in (1, 2)
        e = (; k, a=[0.3, -1.0])
        @test target(emit(arm_dotted, e), e) == native(arm_dotted, e)
    end
end

@testset "Each row selects its own checked law" begin
    d = (code=[1, 2, 1], n=[0, 3, 2], eta=[0.1, 0.4, -0.3], b=0.5)
    src = emit(law_per_row, d)
    @test target(src, d) ≈ native(law_per_row, d)
    @test src.text == emit(law_per_row, (code=ones(Int, 300), n=ones(Int, 300), eta=ones(300), b=0.5)).text
    # Only the row of the second law reads b. The density guards shape > 0, so
    # it answers -Inf for the NaN of the check. A sampler rejects both.
    e = (; d..., b=-800.0)
    @test_throws RK.DistributionParameterFailure native(law_per_row, e)
    @test isfinite.(target(src, e)) == [true, false, true]
end

@testset "Zero-inflated counts" begin
    d = (n=[0, 2, 0], eta=[0.1, 0.4, 7.0], zi=0.2)
    @test target(emit(zero_inflated, d), d) ≈ native(zero_inflated, d)
    d = (k=[0, 2, 4, 0], n=[3, 5, 4, 0], eta=[0.1, 0.4, -0.3, 0.2], zi=0.2)
    @test target(emit(zero_inflated_trials, d), d) ≈ native(zero_inflated_trials, d)
end
end
