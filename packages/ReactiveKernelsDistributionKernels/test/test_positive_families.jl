module PositiveFamilyTests
using Test, ReactiveKernels
import Distributions as D
import Enzyme
import SpecialFunctions
import ReactiveKernelsDistributionKernels.DistributionKernelSources as S
include("beta_end_slopes.jl")

const cases = (
    (S.gumbel, D.Gumbel, (:location, :scale), (0.2, 0.7)),
    (S.rayleigh, D.Rayleigh, (:scale,), (0.7,)),
    (S.chi, D.Chi, (:nu,), (2.7,)),
    (S.chi_squared, D.Chisq, (:nu,), (2.7,)),
    (S.inverse_gaussian, D.InverseGaussian, (:mu, :lambda), (1.3, 0.7)),
    (S.beta_prime, D.BetaPrime, (:alpha, :beta), (1.3, 0.7)),
    (S.f_dist, D.FDist, (:nu1, :nu2), (2.7, 4.1)),
    (S.inverse_gamma, D.InverseGamma, (:shape, :scale), (1.3, 0.7)),
    (S.weibull, D.Weibull, (:k, :theta), (1.3, 0.7)),
    (S.student_t, (nu, location, scale) -> location + scale * D.TDist(nu),
        (:nu, :location, :scale), (2.7, 0.2, 0.7)),
)

function difference(f, args, i)
    h = 1e-5 * max(1.0, abs(args[i]))
    plus = ntuple(j -> args[j] + (j == i ? h : 0.0), length(args))
    minus = ntuple(j -> args[j] - (j == i ? h : 0.0), length(args))
    (f(plus...) - f(minus...)) / (2h)
end

# The ends of [0, 1] are in the support. A density there is finite where the
# shape on that side is one, infinite below one and zero above it.
@testset "beta density at and next to the ends of its interval" begin
    shapes = prepare(S.beta.logpdf; have = (:x, :a, :b), want = :logpdf)
    linked = prepare(S.beta.logpdf; have = (:x, :logit_mu, :precision), want = :logpdf)
    points = (0.0, -0.0, 1.0, nextfloat(0.0), prevfloat(1.0), 0.25,
              -nextfloat(0.0), nextfloat(1.0), -0.1, 1.1, -Inf, Inf)
    for (a, b) in [vec([(a, b) for a in (0.5, 1.0, 2.0), b in (0.5, 1.0, 2.0)]); (2.0, 3.0)], x in points
        logit_mu, precision = log(a) - log(b), a + b
        @test shapes(x, a, b) ≈ D.logpdf(D.Beta(a, b), x)
        # The log odds state shapes that can be one rounding away from (a, b),
        # and the density at an end depends on whether a shape is one.
        linked_a, linked_b = S._beta_logit_shapes(logit_mu, precision)
        @test linked(x, logit_mu, precision) ≈ D.logpdf(D.Beta(linked_a, linked_b), x)
    end
    @test shapes(0.0, 1.0, 2.0) == log(2.0)
    @test linked(0.0, 0.0, 2.0) == linked(1.0, 0.0, 2.0) == 0.0
    @test shapes(0.0, -1.0, 2.0) === shapes(1.0, 1.0, NaN) === -Inf
    # Infinite log odds leave a shape of zero and NaN ones no shape.
    @testset "log odds $logit_mu" for logit_mu in (Inf, -Inf, NaN), precision in (1e-310, 1.0, 2.0, Inf), x in points
        @test linked(x, logit_mu, precision) === -Inf
    end
    # An infinite shape leaves NaN at the ends as it does between them.
    @testset "shapes $a and $b" for (a, b) in ((Inf, 1.0), (1.0, Inf), (Inf, Inf), (Inf, 2.0), (2.0, Inf)), x in (0.0, 0.25, 1.0)
        @test isequal(shapes(x, a, b), D.logpdf(D.Beta(a, b), x))
    end
    # Finite log odds leave two positive shapes, also where one rounds to zero.
    # The other shape rounds to the precision, so a precision of 1 makes it
    # exactly one here and the density at its end finite.
    for (logit_mu, near, far) in ((1000.0, 1.0, 0.0), (-1000.0, 0.0, 1.0))
        @test linked(near, logit_mu, 2.0) === linked(near, logit_mu, 1.0) === Inf
        @test linked(far, logit_mu, 2.0) === -Inf
        @test linked(far, logit_mu, 1.0) ≈ linked(0.25, logit_mu, 1.0) + (logit_mu > 0 ? log1p(-0.25) : log(0.25)) rtol = 1e-12
    end
    from_mean = prepare(S.beta.logpdf; have = (:x, :mu, :precision), want = :logpdf)
    for x in (0.0, 0.25, 1.0)
        @test from_mean(x, 0.0, 2.0) === from_mean(x, 1.0, 2.0) === from_mean(x, NaN, 2.0) === -Inf
        @test from_mean(x, 0.5, 2.0) == 0.0
    end
end

@testset "beta slopes at the ends of its interval are the limits from inside" begin
    law = prepare(S.beta.logpdf; have = (:x, :a, :b), want = :logpdf)
    slopes(f, point) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active, Enzyme.Active.(point)...)[1]
    # The reference: just inside, the slopes are near these numbers or grow without a bound.
    for (x, a, b) in BETA_END_POINTS
        inside = slopes(law, (x == 0 ? 1e-300 : prevfloat(1.0), a, b))
        @test all(isinf(limit) ? sign(near) == sign(limit) && abs(near) > 15 : isapprox(near, limit; atol = 1e-10)
            for (near, limit) in zip(inside, beta_end_slopes(x, a, b)))
    end
    # Enzyme differentiates `log1p(-x)` to an infinity of the wrong sign at 1.
    wrong_sign = Dict(((1.0, a, b), 1) => (b > 1 ? Inf : -Inf) for (a, b) in ((1.0, 2.0), (2.0, 3.0), (1.0, 0.5), (0.5, 0.5), (0.5, 2.0)))
    @testset "by the shapes" begin
        test_beta_slopes([slopes(law, point) for point in BETA_END_POINTS], BETA_END_POINTS, beta_end_slopes, wrong_sign)
    end
    @testset "by the log odds" begin
        linked = prepare(S.beta.logpdf; have = (:x, :logit_mu, :precision), want = :logpdf)
        # At a precision of 2 both shapes are one. The compiler then puts 0 for
        # `shape - 1` in the arm of `shape == 1`, and Enzyme's slope loses `log(0)`:
        # `benchmark/enzyme_slope_in_equality_branch.jl`.
        known = Dict(((0.0, 0.0, 1.0), 2) => NaN, ((0.0, 0.0, 4.0), 2) => NaN,
            ((1.0, 0.0, 1.0), 1) => -Inf, ((1.0, 0.0, 4.0), 1) => Inf,
            (((x, 0.0, 2.0), 2) => 0.0 for x in (0.0, 1.0))..., (((x, 0.0, 2.0), 3) => 1.0 for x in (0.0, 1.0))...)
        test_beta_slopes([slopes(linked, point) for point in BETA_ODDS_END_POINTS], BETA_ODDS_END_POINTS, beta_odds_end_slopes, known)
    end
end

@testset "owned families: densities, probability tails and ordinary Reverse" begin
    for (object, constructor, haves, params) in cases
        @testset "$constructor $endpoint" for endpoint in (:logpdf, :cdf, :ccdf, :logcdf, :logccdf)
            f = prepare(getproperty(object, endpoint); have=(haves..., :x), want=endpoint)
            reference = getproperty(D, endpoint)
            @testset "x=$x" for x in (0.03, 0.7, 1.3, 1.8, 10.0)
                oracle(args...) = reference(constructor(args[1:end-1]...), args[end])
                args = (params..., x)
                @test f(args...) ≈ oracle(args...) rtol=2e-10 atol=1e-12
                if endpoint in (:logpdf, :logcdf, :logccdf)
                    derivatives = Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active,
                        Enzyme.Active.(args)...)[1]
                    for i in eachindex(args)
                        @test derivatives[i] ≈ difference(oracle, args, i) rtol=3e-5 atol=2e-7
                    end
                end
            end
        end
    end
end

@testset "support and exact zero limits" begin
    for (object, constructor, haves, params) in cases
        density = prepare(object.logpdf; have=(haves..., :x), want=:logpdf)
        lower = prepare(object.logcdf; have=(haves..., :x), want=:logcdf)
        upper = prepare(object.logccdf; have=(haves..., :x), want=:logccdf)
        @test density(params..., Inf) == -Inf
        @test lower(params..., Inf) == 0.0
        @test upper(params..., Inf) == -Inf
        @test lower(params..., -Inf) == -Inf
        @test upper(params..., -Inf) == 0.0
        if !(object in (S.gumbel, S.student_t))
            @test density(params..., -1.0) == -Inf
            @test lower(params..., 0.0) == -Inf
            @test upper(params..., 0.0) == 0.0
        end
    end
    for shape in (0.4, 1.0, 2.7), x in (-0.0, 0.0)
        for (object, haves, params, law) in (
            (S.weibull, (:k,:theta), (shape,0.7), D.Weibull(shape,0.7)),
            (S.chi, (:nu,), (shape,), D.Chi(shape)),
            (S.chi_squared, (:nu,), (2shape,), D.Chisq(2shape)),
            (S.beta_prime, (:alpha,:beta), (shape,0.7), D.BetaPrime(shape,0.7)),
            (S.f_dist, (:nu1,:nu2), (2shape,4.1), D.FDist(2shape,4.1)))
            f = prepare(object.logpdf; have=(haves...,:x), want=:logpdf)
            @test f(params...,x) ≈ D.logpdf(law,x)
        end
    end
end

@testset "shape parameters outside their domain reject as gamma's do" begin
    # A sampled shape can leave the domain. chi and inverse_gamma evaluated
    # loggamma of it unguarded: finite where Gamma(shape) > 0 (nu = -3,
    # shape = -1.5), a DomainError where it is negative (nu = -1,
    # shape = -0.5). Their densities now reject it, -Inf with a zero slope,
    # as chi_squared's and gamma's do; their tails are those laws' at x^2
    # and at 1/x, whatever those give there.
    outcome(f, args...) = try
        f(args...)
    catch e
        typeof(e)
    end
    shapes = (-3.0, -2.5, -1.5, -1.0, -0.5, -0.0, 0.0, NaN)
    # logbeta and loggamma can be finite at negative shapes, or throw.
    # Check each shape separately, including the laws with constant density
    # on valid parameters (zero trials or a one-dimensional factor).
    beta = prepare(S.beta.logpdf; have=(:a,:b,:x), want=:logpdf)
    counts = prepare(S.beta_binomial.logpdf; have=(:n,:alpha,:beta,:observed), want=:logpdf)
    simplex = prepare(S.dirichlet.logpdf; have=(:alpha,:x), want=:logpdf)
    corr = prepare(S.lkj_corr_cholesky.logpdf; have=(:eta,:L), want=:logpdf)
    x3 = [0.2, 0.5, 0.3]
    L = [1.0 0.0; 0.6 0.8]
    @test beta(1.5, 3.0, 0.5) ≈ D.logpdf(D.Beta(1.5, 3.0), 0.5)
    @test counts(4, 1.5, 3.0, 2) ≈ D.logpdf(D.BetaBinomial(4, 1.5, 3.0), 2)
    @test simplex([1.5, 3.0, 2.0], x3) ≈ D.logpdf(D.Dirichlet([1.5, 3.0, 2.0]), x3)
    # Positive entries keep their logarithm even below floatmin. For two
    # dimensions, the normalizer's shape is eta itself, however small.
    tiny = nextfloat(0.0)
    @test simplex([2.0, 1.0], [tiny, 1.0]) ≈ log(2.0) + log(tiny)
    @test corr(1e-20, [1.0 0.0; 0.0 1.0]) ≈ -SpecialFunctions.logbeta(0.5, 1e-20)
    @test corr(1.0, L) ≈ -log(2.0)
    @test corr(1.0, [1.0;;]) == 0.0
    for shape in shapes
        for (a, b) in ((shape, 3.0), (3.0, shape))
            @test outcome(beta, a, b, 0.5) === -Inf
            @test outcome(counts, 4, a, b, 2) === -Inf
            @test outcome(counts, 0, a, b, 0) === -Inf
            @test outcome(simplex, [a, b, 2.0], x3) === -Inf
        end
        @test outcome(corr, shape, [1.0;;]) === -Inf
        @test outcome(corr, shape, L) === -Inf
    end
    @test Enzyme.autodiff(Enzyme.Reverse, beta, Enzyme.Active,
        Enzyme.Active(-1.5), Enzyme.Active(3.0), Enzyme.Active(0.5))[1] == (0.0, 0.0, 0.0)
    @test Enzyme.autodiff(Enzyme.Reverse, counts, Enzyme.Active, Enzyme.Const(4),
        Enzyme.Active(-1.5), Enzyme.Active(3.0), Enzyme.Const(2))[1][2:3] == (0.0, 0.0)
    da = zeros(3)
    Enzyme.autodiff(Enzyme.Reverse, simplex, Enzyme.Active,
        Enzyme.Duplicated([-1.5, 3.0, 2.0], da), Enzyme.Const(x3))
    @test all(iszero, da)
    @test Enzyme.autodiff(Enzyme.Reverse, corr, Enzyme.Active,
        Enzyme.Active(-1.5), Enzyme.Const(L))[1][1] == 0.0
    points = (-1.0, 0.0, 0.5, 1.0, 2.0, Inf)
    density = prepare(S.chi.logpdf; have=(:nu,:x), want=:logpdf)
    squared = prepare(S.chi_squared.logpdf; have=(:nu,:x), want=:logpdf)
    inverse = prepare(S.inverse_gamma.logpdf; have=(:shape,:scale,:x), want=:logpdf)
    direct = prepare(S.gamma.logpdf; have=(:shape,:rate,:x), want=:logpdf)
    for shape in shapes, x in points
        @test outcome(density, 2shape, x) === -Inf
        @test outcome(squared, 2shape, x^2) === -Inf
        @test outcome(inverse, shape, 0.7, x) === -Inf
        @test outcome(direct, shape, 0.7, x) === -Inf
        isnan(shape) && continue
        @test Enzyme.autodiff(Enzyme.Reverse, density, Enzyme.Active,
            Enzyme.Active(2shape), Enzyme.Active(x))[1] == (0.0, 0.0)
        @test Enzyme.autodiff(Enzyme.Reverse, inverse, Enzyme.Active,
            Enzyme.Active(shape), Enzyme.Active(0.7), Enzyme.Active(x))[1] ==
            (0.0, 0.0, 0.0)
    end
    for endpoint in (:logcdf, :logccdf, :cdf, :ccdf)
        f = prepare(getproperty(S.chi, endpoint); have=(:nu,:x), want=endpoint)
        g = prepare(getproperty(S.chi_squared, endpoint); have=(:nu,:x), want=endpoint)
        for shape in shapes, x in (-1.0, 0.0, 0.5, 1.0, 2.0)
            @test isequal(outcome(f, 2shape, x), outcome(g, 2shape, abs(x) * x))
        end
    end
    # 1/X ~ Gamma(shape, rate = scale): each log tail is gamma's other one,
    # the same gamma tail call at scale / x.
    for (endpoint, reflected) in ((:logcdf, :logccdf), (:logccdf, :logcdf))
        h = prepare(getproperty(S.inverse_gamma, endpoint);
            have=(:shape,:scale,:x), want=endpoint)
        k = prepare(getproperty(S.gamma, reflected); have=(:shape,:rate,:x), want=reflected)
        for shape in shapes, x in (0.5, 1.0, 2.0)
            @test isequal(outcome(h, shape, 1.0, x), outcome(k, shape, 1.0, 1 / x))
        end
    end
    q = prepare(S.chi.quantile; have=(:nu,:p), want=:quantile)
    q_squared = prepare(S.chi_squared.quantile; have=(:nu,:p), want=:quantile)
    for shape in shapes, p in (0.3, 0.9)
        expected = outcome(q_squared, 2shape, p)
        @test isequal(outcome(q, 2shape, p),
            expected isa Float64 ? outcome(sqrt, expected) : expected)
    end
end

# At an observation of ±Inf or NaN the zero slope also needs Enzyme's select
# repairs. LLVM computes the discarded arm anyway, such as log(x) at x = NaN in
# chi_squared or (x - location) / scale at x = Inf in student_t, and Enzyme
# without these repairs reverses it as 0 * Inf = NaN in the x or scale slot
# (skill enzyme-use, "Reverse NaN through guarded arithmetic"). The repairs are
# on Enzyme's dogfood line, and RK does not route around a backend defect
# (CONTRIBUTING.md, "Derivative authority"). With registered Enzyme 0.13.221
# that NaN is recorded as broken, and only at those observations.
const SELECT_REPAIRS = (:select_strong_zero, :select_nonfinite_products, :strong_zero_rules)
const select_repaired = isdefined(Enzyme, :has_dogfood_repair) &&
    all(Enzyme.has_dogfood_repair, SELECT_REPAIRS)

function check_rejection(density, params, i)
    # Nonintegers expose finite wrong answers that poles of loggamma hide.
    for bad in (-Inf, -2.5, -1.5, -0.5, -0.0, 0.0, NaN), x in (-1.0, 0.0, 1.0, Inf, NaN)
        args = (Base.setindex(params, bad, i)..., x)
        @test density(args...) == -Inf
        derivatives = Enzyme.autodiff(Enzyme.Reverse, density, Enzyme.Active,
            Enzyme.Active.(args)...)[1]
        zero_slope = all(iszero, derivatives)
        if zero_slope || select_repaired || isfinite(x)
            @test zero_slope
        else
            @test_broken zero_slope
        end
    end
end

@testset "invalid positive parameters reject with zero gradient" begin
    for (object, constructor, haves, params) in cases
        density = prepare(object.logpdf; have=(haves..., :x), want=:logpdf)
        for i in eachindex(haves)
            haves[i] === :location && continue
            @testset "$constructor $(haves[i])" begin
                check_rejection(density, params, i)
            end
        end
    end
    standard = prepare(S.standard_student_t.logpdf; have=(:nu, :z), want=:logpdf)
    check_rejection(standard, (2.7,), 1)
end

@testset "a negative log parameter still represents a positive value" begin
    for (object, constructor, haves, params) in cases
        indices = findall(p -> p in (:scale, :mu, :theta, :k), haves)
        @testset "$constructor log_$(haves[i])" for i in indices
            linked = Base.setindex(haves, Symbol(:log_, haves[i]), i)
            density = prepare(object.logpdf; have=(linked..., :x), want=:logpdf)
            values = Base.setindex(params, -1.5, i)
            args = (values..., 1.0)
            oracle(a...) = D.logpdf(constructor(Base.setindex(a[1:end-1], exp(a[i]), i)...), a[end])
            @test density(args...) ≈ oracle(args...)
            derivatives = Enzyme.autodiff(Enzyme.Reverse, density, Enzyme.Active,
                Enzyme.Active.(args)...)[1]
            for j in eachindex(args)
                @test derivatives[j] ≈ difference(oracle, args, j) rtol=3e-5 atol=2e-7
            end
            for j in eachindex(haves)
                (j == i || haves[j] === :location) && continue
                check_rejection(density, values, j)
            end
        end
    end
    # A finite log scale can exponentiate to zero. At shape 2 and x = 1
    # the inverse gamma log density is 2log_scale - exp(log_scale).
    inverse = prepare(S.inverse_gamma.logpdf; have=(:shape, :log_scale, :x), want=:logpdf)
    @test inverse(2.0, -800.0, 1.0) == -1600.0
    @test Enzyme.autodiff(Enzyme.Reverse, inverse, Enzyme.Active,
        Enzyme.Active(2.0), Enzyme.Active(-800.0), Enzyme.Active(1.0))[1][2] == 2.0
end

@testset "log tails beyond probability range" begin
    for endpoint in (:logpdf,:logcdf,:logccdf)
        f = prepare(getproperty(S.standard_student_t,endpoint);have=(:nu,:z),want=endpoint)
        for z in (-40.0,-1.0,0.0,1.0,40.0)
            @test f(Inf,z) ≈ getproperty(D,endpoint)(D.Normal(),z)
        end
    end
    # Analytic independent controls: Cauchy = T(1), BetaPrime(1,1), F(2,2).
    for object in (S.beta_prime, S.f_dist)
        ports = object === S.beta_prime ? (:alpha,:beta,:x) : (:nu1,:nu2,:x)
        shapes = object === S.beta_prime ? (1.0,1.0) : (2.0,2.0)
        for endpoint in (:logpdf,:logcdf,:logccdf)
            f = prepare(getproperty(object,endpoint);have=ports,want=endpoint)
            for x in (1e-200,1e-20,1.0,1e20,1e200)
                expected = setprecision(BigFloat, 1024) do
                    b = BigFloat(x)
                    Float64(endpoint === :logpdf ? -2log1p(b) :
                        endpoint === :logcdf ? log(b)-log1p(b) : -log1p(b))
                end
                @test f(shapes...,x) ≈ expected atol=1e-12 rtol=2e-14
            end
        end
    end
    for endpoint in (:logcdf,:logccdf)
        t = prepare(getproperty(S.standard_student_t, endpoint);have=(:nu,:z),want=endpoint)
        for z in (-1e200,-1e20,-1.0,0.0,1.0,1e20,1e200)
            expected = setprecision(BigFloat, 1024) do
                b = BigFloat(z)
                p = b < 0 ? atan(-inv(b))/big(pi) : 1-atan(inv(b))/big(pi)
                Float64(log(endpoint === :logcdf ? p : 1-p))
            end
            @test t(1.0,z) ≈ expected atol=1e-12 rtol=2e-14
        end
    end
    upper = prepare(S.gumbel.logccdf;have=(:location,:scale,:x),want=:logccdf)
    @test upper(0.0,1.0,1000.0) == -1000.0
    @test Enzyme.autodiff(Enzyme.Reverse, upper, Enzyme.Active,
        Enzyme.Const(0.0), Enzyme.Const(1.0), Enzyme.Active(1000.0))[1][3] == -1.0
end

@testset "inverse Gaussian tails retain the scaled-normal difference" begin
    f = prepare(S.inverse_gaussian.logccdf; have=(:mu,:lambda,:x), want=:logccdf)
    for (mu,lambda) in ((1.0,1.0),(1.3,0.7),(1.0,1e-200)),
        x in (0.03,1.0,128.0,130.0,1e6,1e20,1e200)
        expected = setprecision(BigFloat, 1536) do
            m,l,y = BigFloat.((mu,lambda,x))
            u = sqrt(l/(2y))
            a,b = u*(y/m-1),u*(y/m+1)
            Float64(-a^2-log(big(2)) + log(SpecialFunctions.erfcx(a)-SpecialFunctions.erfcx(b)))
        end
        @test Base.invokelatest(f,mu,lambda,x) ≈ expected rtol=3e-13 atol=2e-12
    end
    # Both sides of the large-a series branch, including the active endpoint.
    for x in (128.0,130.0,1e6)
        derivative = Enzyme.autodiff(Enzyme.Reverse,f,Enzyme.Active,
            Enzyme.Const(1.0),Enzyme.Const(1.0),Enzyme.Active(x))[1][3]
        h = 1e-5*x
        fd = (f(1.0,1.0,x+h)-f(1.0,1.0,x-h))/(2h)
        @test derivative ≈ fd rtol=2e-8
    end
end

@testset "general beta log-tail normalization" begin
    # Broader than the original Student-t slice: independent library values
    # across both shape axes, including integer-shape termination points.
    for a in (0.05,0.5,1.,2.,10.,100.,1000.), b in (0.05,0.5,1.,3.,10.,100.,1000.),
        x in (1e-10,1e-4,0.1,0.4,0.5,0.9,1-1e-4,1-1e-10), upper in (false,true)
        got = S._beta_log_tail(a,b,log(x),log1p(-x),SpecialFunctions.logbeta(a,b),upper)
        probability = SpecialFunctions.beta_inc(a,b,x)[upper ? 2 : 1]
        if probability > 1e-200
            @test got ≈ log(probability) atol=5e-11 rtol=5e-11
        end
        @test !isnan(got)
    end
end
end
