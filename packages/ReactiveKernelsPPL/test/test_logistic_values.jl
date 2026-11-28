# `logistic` is the inverse logit wherever a value is computed: undotted over a
# scalar, as `exp` is, and dotted over an array. A scalar definition, a scalar
# times a dotted vector, a distribution argument, a prior argument, a
# data-only definition, a plate cell and a recurrence all read it as a value,
# and a count rate or mean is any value, inline as named. A location summand
# computed from `logistic`, or from `ifelse.`, is a scalar. Densities and
# Enzyme reverse gradients match Distributions oracles. Self-contained: runs
# standalone.
using DifferentiationInterface
using Distributions: Bernoulli, Binomial, NegativeBinomial, Normal, Poisson,
    logpdf
using Enzyme
using LogExpFunctions: logistic
using ReactiveKernels
using ReactiveKernelsPPL
using Test

const _LV_X = [-1.2, -0.4, 0.1, 0.6, 1.3, 0.0, 0.8, -0.7]
const _LV_POS = [0.5, 1.5, 2.0, 0.3, 1.1, 0.9, 2.5, 1.7]
const _LV_Y = [0, 1, 1, 0, 1, 0, 1, 1]
const _LV_W = [0, 2, 1, 0, 3, 1, 4, 2]
const _LV_C = [0, 5, 0, 2, 4, 1, 3, 1]
const _LV_G = [1, 2, 3, 1, 2, 3, 1, 2]

function _lv_model(ast, data; conditioned)
    values = Dict{Symbol,Any}(pairs(data))
    plan = bind_data(lower_rkppl(ast, values; conditioned), values)
    built = build_kernel(plan)
    kernel = prepare_query(built, plan, :sampler)
    return (; plan, built, kernel)
end

_lv_value(f, u) = Base.invokelatest(f.kernel, u)

function _lv_gradient(f, u)
    ad = Base.invokelatest(prepare_ad, f.kernel,
        AutoEnzyme(; mode = Enzyme.Reverse), u; active = :unconstrained)
    return Base.invokelatest(ReactiveKernels.ad_value_and_gradient!,
        ad, similar(u), u)
end

function _lv_findiff(f, u)
    h = cbrt(eps(Float64))
    return [(f(u .+ [j == i ? h : 0.0 for j in eachindex(u)]) -
             f(u .- [j == i ? h : 0.0 for j in eachindex(u)])) / (2h)
        for i in eachindex(u)]
end

function _lv_check(f, oracle, points)
    for u in points
        @test _lv_value(f, u) ≈ oracle(u) rtol = 2e-12
        value, gradient = _lv_gradient(f, u)
        @test value ≈ oracle(u) rtol = 2e-12
        @test gradient ≈ _lv_findiff(oracle, u) rtol = 2e-5 atol = 2e-7
    end
end

_lv_normals(u) = sum(logpdf.(Normal(), u))

@testset "logistic is a scalar value function" begin
    @test :logistic in admitted_functions()

    # A scalar definition, as `p_egkg = logistic(logit_p)`.
    f = _lv_model(quote
        a ~ Normal(0, 1)
        p = logistic(a)
        y .~ Bernoulli.(p)
    end, (; y = _LV_Y); conditioned = (:y,))
    _lv_check(f, u -> _lv_normals(u) +
        sum(logpdf.(Bernoulli(logistic(u[1])), _LV_Y)), ([0.3], [-1.7], [2.4]))

    # A scalar times a dotted vector, as `e = logistic(z) .* exp.(r)`.
    f = _lv_model(quote
        z ~ Normal(0, 1)
        r[1:3] .~ Normal.(0, 1)
        e = logistic(z) .* exp.(r)
        rate = e[g]
        w .~ Poisson.(rate)
    end, (; w = _LV_W, g = _LV_G); conditioned = (:w,))
    _lv_check(f, u -> _lv_normals(u) +
        sum(logpdf.(Poisson.(logistic(u[1]) .* exp.(u[2:4][_LV_G])), _LV_W)),
        ([0.3, -0.2, 0.1, 0.4], [-1.1, 0.5, -0.3, 0.9]))

    # Beside data in a rate, as `Poisson(logistic(rho) * anlagen)`, named and
    # inline, and inline in a Binomial probability.
    rate_oracle(u) = _lv_normals(u) +
        sum(logpdf.(Poisson.(logistic(u[1]) .* _LV_POS), _LV_W))
    f = _lv_model(quote
        a ~ Normal(0, 1)
        rate = logistic(a) .* x
        w .~ Poisson.(rate)
    end, (; w = _LV_W, x = _LV_POS); conditioned = (:w,))
    _lv_check(f, rate_oracle, ([0.3], [-2.2]))
    f = _lv_model(quote
        a ~ Normal(0, 1)
        w .~ Poisson.(logistic(a) .* x)
    end, (; w = _LV_W, x = _LV_POS); conditioned = (:w,))
    _lv_check(f, rate_oracle, ([0.3], [-2.2]))
    f = _lv_model(quote
        a ~ Normal(0, 1)
        c .~ Binomial.(5, logistic(a))
    end, (; c = _LV_C); conditioned = (:c,))
    _lv_check(f, u -> _lv_normals(u) +
        sum(logpdf.(Binomial(5, logistic(u[1])), _LV_C)), ([0.3], [-0.8]))

    # A count rate or mean is any value, inline as named (rkppl-use §9): a
    # gather, an n-ary product, a NegativeBinomial2 mean, a product of a
    # link and a sum, a dotted function that is not a link, a mixture
    # component's rate.
    f = _lv_model(quote
        z ~ Normal(0, 1)
        r[1:3] .~ Normal.(0, 1)
        e = logistic(z) .* exp.(r)
        w .~ Poisson.(e[g])
    end, (; w = _LV_W, g = _LV_G); conditioned = (:w,))
    _lv_check(f, u -> _lv_normals(u) +
        sum(logpdf.(Poisson.(logistic(u[1]) .* exp.(u[2:4][_LV_G])), _LV_W)),
        ([0.3, -0.2, 0.1, 0.4],))
    f = _lv_model(quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        w .~ Poisson.(.*(0.25, logistic(a), exp.(b .* x) .* p))
    end, (; w = _LV_W, x = _LV_X, p = _LV_POS); conditioned = (:w,))
    _lv_check(f, u -> _lv_normals(u) + sum(logpdf.(Poisson.(0.25 .*
        logistic(u[1]) .* exp.(u[2] .* _LV_X) .* _LV_POS), _LV_W)),
        ([0.3, 0.2], [-1.0, -0.4]))
    nb2(mu, phi) = NegativeBinomial(phi, phi / (phi + mu))
    f = _lv_model(quote
        a ~ Normal(0, 1)
        s ~ Normal(0, 1)
        w .~ NegativeBinomial2.(logistic(a) .* x, exp(s))
    end, (; w = _LV_W, x = _LV_POS); conditioned = (:w,))
    _lv_check(f, u -> _lv_normals(u) +
        sum(logpdf.(nb2.(logistic(u[1]) .* _LV_POS, exp(u[2])), _LV_W)),
        ([0.3, 0.2], [-0.7, 1.1]))
    f = _lv_model(quote
        d ~ Normal(0, 1)
        o ~ Normal(0, 1)
        s ~ Normal(0, 1)
        w .~ NegativeBinomial2.(exp.(d) .* .+(exp.(o) .* x, 0.5 .* x), exp(s))
    end, (; w = _LV_W, x = _LV_POS); conditioned = (:w,))
    _lv_check(f, u -> _lv_normals(u) + sum(logpdf.(nb2.(exp(u[1]) .*
        (exp(u[2]) .* _LV_POS .+ 0.5 .* _LV_POS), exp(u[3])), _LV_W)),
        ([0.3, -0.4, 0.2],))
    f = _lv_model(quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        eta = a .+ b .* x
        w .~ Poisson.(abs.(eta) .+ 0.1)
    end, (; w = _LV_W, x = _LV_X); conditioned = (:w,))
    _lv_check(f, u -> _lv_normals(u) + sum(logpdf.(Poisson.(
        abs.(u[1] .+ u[2] .* _LV_X) .+ 0.1), _LV_W)), ([0.3, 0.2],))
    f = _lv_model(quote
        a ~ Normal(0, 1)
        w .~ MixtureModel.(vcat.(Poisson.(logistic(a) .* x), Poisson.(1.0)),
            Ref([0.3, 0.7]))
    end, (; w = _LV_W, x = _LV_POS); conditioned = (:w,))
    _lv_check(f, u -> _lv_normals(u) + sum(log.(0.3 .* exp.(logpdf.(
        Poisson.(logistic(u[1]) .* _LV_POS), _LV_W)) .+
        0.7 .* exp.(logpdf.(Poisson(1.0), _LV_W)))), ([0.3], [-1.6]))
    # An undotted inverse link over a scalar is the dotted link's value.
    f = _lv_model(quote
        a ~ Normal(0, 1)
        w .~ Poisson.(exp(a))
    end, (; w = _LV_W); conditioned = (:w,))
    _lv_check(f, u -> _lv_normals(u) + sum(logpdf.(Poisson(exp(u[1])), _LV_W)),
        ([0.3],))

    # A prior argument.
    f = _lv_model(quote
        a ~ Normal(0, 1)
        b ~ Normal(logistic(a), 1)
        y .~ Normal.(b, 1)
    end, (; y = _LV_X); conditioned = (:y,))
    _lv_check(f, u -> logpdf(Normal(), u[1]) +
        logpdf(Normal(logistic(u[1]), 1), u[2]) +
        sum(logpdf.(Normal(u[2], 1), _LV_X)), ([0.3, 0.1], [-1.4, 0.7]))

    # A data-only definition is evaluated once, at binding.
    f = _lv_model(quote
        a ~ Normal(0, 1)
        q = logistic(s)
        y .~ Normal.(a + q, 1)
    end, (; y = _LV_X, s = 0.4); conditioned = (:y,))
    _lv_check(f, u -> _lv_normals(u) +
        sum(logpdf.(Normal(u[1] + logistic(0.4), 1), _LV_X)), ([0.3],))

    # A plate cell, through a cell local and inline in the observation.
    cell_oracle(u) = _lv_normals(u) +
        sum(logpdf.(Bernoulli.(logistic.(u[1] .+ u[2] .* _LV_X)), _LV_Y))
    f = _lv_model(quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            p = logistic(a + b * x[i])
            y[i] ~ Bernoulli(p)
        end
    end, (; y = _LV_Y, x = _LV_X); conditioned = (:y,))
    _lv_check(f, cell_oracle, ([0.3, -0.5], [1.2, 0.8]))
    f = _lv_model(quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ Bernoulli(logistic(a + b * x[i]))
        end
    end, (; y = _LV_Y, x = _LV_X); conditioned = (:y,))
    _lv_check(f, cell_oracle, ([0.3, -0.5],))

    # A scalar probability under `.~` broadcasts, as in Julia, also as a
    # mixture component.
    f = _lv_model(quote
        a ~ Normal(0, 1)
        y .~ Bernoulli.(logistic(a + 0.5))
    end, (; y = _LV_Y); conditioned = (:y,))
    _lv_check(f, u -> _lv_normals(u) +
        sum(logpdf.(Bernoulli(logistic(u[1] + 0.5)), _LV_Y)), ([0.3], [-1.1]))
    f = _lv_model(quote
        a ~ Normal(0, 1)
        y .~ MixtureModel.(vcat.(Bernoulli.(logistic(a)), Bernoulli.(0.2)),
            Ref([0.4, 0.6]))
    end, (; y = _LV_Y); conditioned = (:y,))
    _lv_check(f, u -> _lv_normals(u) + sum(y -> log(0.4 *
        exp(logpdf(Bernoulli(logistic(u[1])), y)) +
        0.6 * exp(logpdf(Bernoulli(0.2), y))), _LV_Y), ([0.3], [-0.9]))

    # A recurrence's seeds and steps, at top level and in a plate cell.
    function scan_path(a, n)
        h = zeros(n)
        for t in 2:n
            h[t] = logistic(h[t - 1] + a)
        end
        return h
    end
    f = _lv_model(quote
        a ~ Normal(0, 1)
        @scan begin
            h[1] = logistic(a) - logistic(a)
            for t in 2:T
                h[t] = logistic(h[t - 1] + a)
            end
        end
        y .~ Normal.(h, 1)
    end, (; y = _LV_X, T = 8); conditioned = (:y,))
    _lv_check(f, u -> _lv_normals(u) +
        sum(logpdf.(Normal.(scan_path(u[1], 8), 1), _LV_X)), ([0.3], [-1.3]))
    groups = [_LV_X[1:3], _LV_X[4:8]]
    f = _lv_model(quote
        a ~ Normal(0, 1)
        @plate for g in eachindex(ys)
            @scan begin
                h[1] = 0.0
                for t in 2:length(ys[g])
                    h[t] = logistic(h[t - 1] + a)
                end
            end
            loc[g] = h
            ys[g] .~ Normal.(loc[g], 1)
        end
    end, (; ys = groups); conditioned = (:ys,))
    _lv_check(f, u -> _lv_normals(u) + sum(ys -> sum(logpdf.(
        Normal.(scan_path(u[1], length(ys)), 1), ys)), groups), ([0.3],))

    # The value is the stable inverse logit: a finite gradient at a large
    # argument, where Enzyme through `LogExpFunctions.logistic` returns NaN
    # (reactivekernels-use §7ac).
    f = _lv_model(quote
        a ~ Normal(0, 1)
        rate = logistic(a) .* x
        w .~ Poisson.(rate)
    end, (; w = _LV_W, x = _LV_POS); conditioned = (:w,))
    value, gradient = _lv_gradient(f, [1000.0])
    @test isfinite(value) && all(isfinite, gradient)
    @test gradient ≈ [-1000.0] rtol = 1e-12

    # refused: undotted elementwise math over an array is a Julia MethodError,
    # as `exp(eta)` is (P3)
    @test_throws SurfaceLoweringError lower_rkppl(quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        eta = a .+ b .* x
        p = logistic(eta)
        y .~ Bernoulli.(p)
    end, (:y, :x); conditioned = (:y,))
    # refused: an undotted inverse link over a vector in a probability is a
    # Julia MethodError, though the dotted link is the same program (P3)
    for (resp, rhs) in ((:y, :(Bernoulli.(logistic(eta)))),
            (:y, :(Bernoulli.(exp(eta)))), (:c, :(Binomial.(5, normcdf(eta)))),
            (:w, :(ZeroInflatedPoisson.(exp.(eta), logistic(eta)))),
            (:w, :(Poisson.(exp(eta)))),
            (:w, :(NegativeBinomial2.(exp(eta), 2.0))))
        err = try
            lower_rkppl(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                eta = a .+ b .* x
                $resp .~ $rhs
            end, (resp, :x); conditioned = (resp,))
            nothing
        catch e
            e
        end
        @test err isa SurfaceLoweringError
        @test occursin("over a vector needs dots", sprint(showerror, err))
    end
end

# A location summand computed from a `logistic` value is a scalar, as one
# computed from `exp` is: named, inline, undotted, beside a product
# definition and from data. Binding failed with `term references missing
# column _rkppl_leaf_1` (snag rkppl-leaf-colum-59c22941).
@testset "a logistic value in a location summand" begin
    xs = [-0.6, 0.1, 0.8, 1.4]
    rows = [1, 3, 2, 4, 3]
    y = [0.9, 1.6, 1.1, 1.8, 1.4]
    data = (; x = xs, rows, y)
    points = ([0.3, -0.4], [-1.1, 0.8])
    located(loc) = u -> _lv_normals(u) + sum(logpdf.(Normal.(loc(u...), 0.7), y))
    p(a) = logistic.(a .+ logistic.(xs)[rows])
    e(a, b) = logistic(b) * exp(a)

    # BRM's emission: a vector definition plus a product reading a product
    # definition, the factor named, inline or a dotted `exp`.
    for (factor, value) in ((:(exp.(a)), exp), (:s, logistic),
            (:(logistic.(a)), logistic))
        f = _lv_model(quote
            q = logistic.(x)
            a ~ Normal(0, 1)
            b ~ Normal(0, 1)
            p = logistic.(a .+ q[rows])
            e = logistic.(b) .* exp.(a)
            s = logistic.(a)
            y .~ Normal.(p .+ e .* $factor, 0.7)
        end, data; conditioned = (:y,))
        _lv_check(f, located((a, b) -> p(a) .+ e(a, b) * value(a)), points)
    end

    xr = xs[rows]
    for (loc, oracle) in (
            (:(x[rows] .+ e), (a, b) -> xr .+ e(a, b)),
            (:(x[rows] .+ logistic.(a)), (a, b) -> xr .+ logistic(a)),
            (:(x[rows] .+ b .* logistic.(a)), (a, b) -> xr .+ b * logistic(a)),
            (:(x[rows] .+ 2 .* logistic(a)), (a, b) -> xr .+ 2 * logistic(a)),
            (:(x[rows] .+ b .* m), (a, b) -> xr .+ b * logistic(sum(xs) / 4)))
        f = _lv_model(quote
            a ~ Normal(0, 1)
            b ~ Normal(0, 1)
            e = logistic.(b) .* exp.(a)
            m = logistic(mean(x))
            y .~ Normal.($loc, 0.7)
        end, data; conditioned = (:y,))
        _lv_check(f, located(oracle), points)
    end
end

# A location summand computed from `ifelse.` over scalars is a scalar too,
# named or inline, with any comparison as its condition: OutputSignatures
# 0.1.6 describes comparisons and `ifelse`, and binding re-proves the offset
# through it. On OutputSignatures 0.1.5 binding failed the same way (todo
# 2026-10-29T00-33-10-774-023xag3). The points sit on both sides of each
# condition, away from its kink.
@testset "an ifelse value in a location summand" begin
    xs = [-0.6, 0.1, 0.8, 1.4]
    rows = [1, 3, 2, 4, 3]
    y = [0.9, 1.6, 1.1, 1.8, 1.4]
    data = (; x = xs, rows, y)
    points = ([0.3, -0.4], [-1.1, 0.8])
    located(loc) = u -> _lv_normals(u) + sum(logpdf.(Normal.(loc(u...), 0.7), y))
    xr = xs[rows]
    s(a, b) = ifelse(a > 0, a, b)
    t(a, b) = ifelse(a <= b, exp(a), logistic(b))
    for (loc, oracle) in (
            (:(x[rows] .+ b .* s), (a, b) -> xr .+ b * s(a, b)),
            (:(x[rows] .+ s), (a, b) -> xr .+ s(a, b)),
            (:(x[rows] .+ 2 .* ifelse.(a .> 0, a, b)), (a, b) -> xr .+ 2 * s(a, b)),
            (:(x[rows] .+ b .* ifelse.(a .<= b, exp.(a), logistic.(b))),
                (a, b) -> xr .+ b * t(a, b)))
        f = _lv_model(quote
            a ~ Normal(0, 1)
            b ~ Normal(0, 1)
            s = ifelse.(a .> 0, a, b)
            y .~ Normal.($loc, 0.7)
        end, data; conditioned = (:y,))
        _lv_check(f, located(oracle), points)
    end
end

# A logit mean's complement, the second shape `(1 - mu) * kappa` of a
# mean-precision Beta or BetaBinomial2, is read from the linear predictor by
# ReactiveKernels' stable rewrites (snag `rk-stable-rewrit-f6a60366`): the
# written `1 .- logistic.(eta)` cancels to zero from eta ≈ 37, where the log
# density is -Inf. The first coordinate is the linear predictor (`x` and any
# group effect are zero), against a 512-bit oracle of the density up to a
# constant, through both samplers and their Enzyme reverse gradients. A scalar
# mean, a gathered group effect and the ordinary sampler's declarations were
# reached in snag `rk-0-1-409-logis-00ccd623`.
import SpecialFunctions

const _LV_BB_Y = [3, 30, 0, 57, 1]
const _LV_BB_N = [10, 60, 12, 57, 400]
const _LV_PROP = [0.2, 0.7, 0.4, 0.6, 0.3]
const _LV_BB_POS = [1, 2, 3, 1, 2]

_lv_rising(x, k) = sum(log(x + i) for i in 0:k-1; init = big(0.0))
function _lv_bb_oracle(eta::BigFloat)
    a = 20 / (1 + exp(-eta)); b = 20 / (1 + exp(eta))
    -eta^2 / (2 * big(1000.0)^2) + sum(_lv_rising(a, y) + _lv_rising(b, n - y) -
        _lv_rising(big(20.0), n) for (y, n) in zip(_LV_BB_Y, _LV_BB_N))
end
function _lv_beta_oracle(eta::BigFloat)
    a = 5 / (1 + exp(-eta)); b = 5 / (1 + exp(eta))
    -eta^2 / (2 * big(1000.0)^2) + sum((a - 1) * log(big(p)) + (b - 1) * log1p(-big(p)) -
        SpecialFunctions.loggamma(a) - SpecialFunctions.loggamma(b) +
        SpecialFunctions.loggamma(big(5.0)) for p in _LV_PROP)
end
# Two Beta components over one mean, with precisions 5 and 9 and equal weights.
function _lv_beta_component(p, eta::BigFloat, kappa)
    a = kappa / (1 + exp(-eta)); b = kappa / (1 + exp(eta))
    exp((a - 1) * log(big(p)) + (b - 1) * log1p(-big(p)) - SpecialFunctions.loggamma(a) -
        SpecialFunctions.loggamma(b) + SpecialFunctions.loggamma(big(kappa)))
end
_lv_beta_mixture_oracle(eta::BigFloat) = -eta^2 / (2 * big(1000.0)^2) +
    sum(log((_lv_beta_component(p, eta, 5.0) + _lv_beta_component(p, eta, 9.0)) / 2)
        for p in _LV_PROP)
_lv_slope(oracle, eta) = (h = big(1e-40); (oracle(eta + h) - oracle(eta - h)) / 2h)

@testset "a logit mean's complement stays accurate in the tails" begin
    setprecision(BigFloat, 512) do
        models = (
            (_lv_bb_oracle, :(begin
                a ~ Normal(0, 1000)
                mu = a .+ x
                y .~ BetaBinomial2.(n, logistic.(mu), 20.0)
            end), (; y = _LV_BB_Y, n = _LV_BB_N, x = zeros(5)), (:y, :n, :x)),
            # A user-written mean-precision Beta over an inline predictor.
            (_lv_beta_oracle, :(begin
                a ~ Normal(0, 1000)
                m = logistic.(a .+ x)
                prop .~ Beta.(m .* 5.0, (1 .- m) .* 5.0)
            end), (; prop = _LV_PROP, x = zeros(5)), (:prop, :x)),
            # The same mean in both components of a mixture, whose cells bind
            # the law as the response above does. Both components lose their
            # mass in the tails together, so the sum shows either one's error.
            (_lv_beta_mixture_oracle, :(begin
                a ~ Normal(0, 1000)
                m = logistic.(a .+ x)
                prop .~ MixtureModel.(vcat.(Beta.(m .* 5.0, (1 .- m) .* 5.0),
                    Beta.(m .* 9.0, (1 .- m) .* 9.0)), Ref([0.5, 0.5]))
            end), (; prop = _LV_PROP, x = zeros(5)), (:prop, :x)),
            # A scalar mean beside vector data, as every intercept-only model
            # has it (snag `rk-0-1-409-logis-00ccd623`): a scalar parameter,
            # then BRM's emitted programs with the mean named and inline, and
            # its mean-precision Beta.
            (_lv_bb_oracle, :(begin
                a ~ Normal(0, 1000)
                y .~ BetaBinomial2.(n, logistic.(a), 20.0)
            end), (; y = _LV_BB_Y, n = _LV_BB_N), (:y, :n)),
            (_lv_bb_oracle, :(begin
                eta_Intercept ~ Normal(0.0, 1000.0)
                eta = eta_Intercept
                p = logistic.(eta)
                y .~ BetaBinomial2.(n, p, PHI_)
            end), (; y = _LV_BB_Y, n = _LV_BB_N, PHI_ = 20.0), (:y, :n, :PHI_)),
            (_lv_bb_oracle, :(begin
                eta_Intercept ~ Normal(0.0, 1000.0)
                eta = eta_Intercept
                y .~ BetaBinomial2.(n, logistic.(eta), PHI_)
            end), (; y = _LV_BB_Y, n = _LV_BB_N, PHI_ = 20.0), (:y, :n, :PHI_)),
            (_lv_beta_oracle, :(begin
                mu_Intercept ~ Normal(0.0, 1000.0)
                logit_mu = mu_Intercept
                mu = logistic.(logit_mu)
                prop .~ Beta.(mu .* KAPPA_, (1 .- mu) .* KAPPA_)
            end), (; prop = _LV_PROP, KAPPA_ = 5.0), (:prop, :KAPPA_)),
            # A group effect gathered per row in the predictor, as BRM emits
            # a varying intercept (`logistic.(when .+ place[pos])`): inline,
            # and as a named gather beside a design product. The first
            # coordinate is the linear predictor; the others stay at zero.
            (_lv_bb_oracle, :(begin
                a ~ Normal(0, 1000)
                z[1:3] .~ Normal.(0, 1)
                y .~ BetaBinomial2.(n, logistic.(a .+ z[pos]), 20.0)
            end), (; y = _LV_BB_Y, n = _LV_BB_N, pos = _LV_BB_POS), (:y, :n, :pos)),
            (_lv_beta_oracle, :(begin
                a ~ Normal(0.0, 1000.0)
                z[1:3] .~ Normal.(0, 1)
                mu = logistic.(a .+ z[pos])
                prop .~ Beta.(mu .* KAPPA_, (1 .- mu) .* KAPPA_)
            end), (; prop = _LV_PROP, KAPPA_ = 5.0, pos = _LV_BB_POS), (:prop, :KAPPA_, :pos)),
            (_lv_beta_oracle, :(begin
                b[1:2] .~ Normal.(0.0, 1000.0)
                when = X * b
                z[1:3] .~ Normal.(0, 1)
                place = z[pos]
                mu = logistic.(when .+ place)
                prop .~ Beta.(mu .* KAPPA_, (1 .- mu) .* KAPPA_)
            end), (; prop = _LV_PROP, KAPPA_ = 5.0, pos = _LV_BB_POS,
                    X = hcat(ones(5), zeros(5))), (:prop, :KAPPA_, :pos, :X)),
        )
        # The default sampler runs the non-allocating program and
        # `nonallocating = false` the ordinary one; each spells the mean
        # differently, and both are rewritten.
        for (oracle, ast, data, conditioned) in models, nonallocating in (:auto, false)
            values = Dict{Symbol,Any}(pairs(data))
            bound = bind_data(lower_rkppl(ast, values; conditioned), values)
            built = build_kernel(bound)
            n = built.layout.total
            at(eta) = (u = zeros(n); u[1] = eta; u)
            sampler = prepare_sampler(built, bound, at(0.0);
                backend = AutoEnzyme(; mode = Enzyme.Reverse), nonallocating)
            g = zeros(n)
            lp0, _ = sampler_value_and_gradient!(sampler, g, at(0.0))
            reference = oracle(big(0.0))
            for eta in (-700.0, -100.0, -40.0, -2.0, 0.0, 2.0, 20.0, 37.0, 40.0, 100.0, 700.0)
                lp, _ = sampler_value_and_gradient!(sampler, g, at(eta))
                @test lp - lp0 ≈ Float64(oracle(big(eta)) - reference) atol = 1e-11
                @test g[1] ≈ Float64(_lv_slope(oracle, big(eta))) rtol = 1e-12
                @test all(isfinite, g)
            end
        end
    end
end
