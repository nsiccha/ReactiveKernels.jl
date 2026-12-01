module LinkCoordinateTests

using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme
using SpecialFunctions: logbeta
using ReactiveKernelsDistributionKernels: DistributionKernelSources as DK
import Distributions as D
include(pkgdir(ReactiveKernels, "test", "jax_python.jl"))
@isdefined(jax_raw_data) || include(joinpath(@__DIR__, "jax_ppl_data.jl"))

# Compute the tails in extended precision. The original real-scale formulas
# remain an independent oracle when the Float64 inverse link would round away.
function linked_check(rhs, obs, eta, reference)
    source = quote
        a ~ Normal(0.0, 100.0)
        y .~ $rhs
    end
    data = (; y = obs, x = zeros(length(obs)))
    bound = bind_data(lower_rkppl(source, data; conditioned = (:y,)), data)
    built = build_kernel(bound)
    u = [eta]
    sampler = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
    value, g = sampler_value_and_gradient!(sampler, similar(u), u)
    expected, slope = setprecision(BigFloat, 256) do
        function target(a)
            sum(y -> reference(a, y), obs; init = zero(a)) -
                a^2 / 20000 - log(big(100)) - log(2 * big(pi)) / 2
        end
        t = BigFloat(eta)
        h = big"1e-15"
        Float64(target(t)), Float64((target(t + h) - target(t - h)) / (2h))
    end
    @test value ≈ expected rtol = 1e-11 atol = 1e-11
    @test only(g) ≈ slope rtol = 2e-10 atol = 2e-10
end

@testset "linked positive scales and means keep their tails" begin
    gamma_rhs = :(Gamma.(2.0, exp.(a .+ x) ./ 2.0))
    gamma_ref(t, y) = 2 * (log(big(2)) - t) + log(BigFloat(y)) - 2 * BigFloat(y) * exp(-t)
    linked_check(gamma_rhs, [0.7, 1.2], 800.0, gamma_ref)
    # The rate overflows by itself, although rate * observation is finite.
    linked_check(gamma_rhs, [1e-313], -720.0, gamma_ref)
    linked_check(:(Weibull.(2.0, exp.(a .+ x))), [0.7, 1.2], 800.0,
        (t, y) -> log(big(2)) - t + log(BigFloat(y)) - t - (y / exp(t))^2)
    linked_check(:(Weibull.(exp.(a .+ x), 1.0)), [0.7], -800.0,
        (t, y) -> t + (exp(t) - 1) * log(BigFloat(y)) - exp(exp(t) * log(BigFloat(y))))
    linked_check(:(Weibull.(exp.(a .+ x), 1.0)), [1.0], 800.0, (t, y) -> t - 1)
    linked_check(:(Exponential.(exp.(a .+ x))), [0.0], -800.0,
        (t, y) -> -t - y / exp(t))
    linked_check(:(InverseGaussian.(exp.(a .+ x), 2.0)), [0.7], 800.0,
        (t, y) -> -(log(big(pi)) + 3 * log(BigFloat(y))) / 2 - (y / exp(t) - 1)^2 / y)
    # A concentrated observation exposes cancellation when x/mean is near one.
    linked_check(:(InverseGaussian.(exp.(a .+ x), 1e20)), [1.0], 1e-12,
        (t, y) -> (log(big"1e20") - log(2 * big(pi))) / 2 - big"1e20" * expm1(-t)^2 / 2)
    for eta in (-800.0, 0.0)
        linked_check(:(NegativeBinomial2.(exp.(a .+ x), 1.0)), [0, 2], eta,
            (t, y) -> y * t - (1 + y) * log1p(exp(t)))
    end
    for eta in (-800.0, 0.0)
        linked_check(:(NegativeBinomial.(exp.(a .+ x), 0.5)), [0, 1, 6], eta,
            (t, y) -> sum(j -> log(exp(t) + j), 0:(y - 1); init=zero(t)) -
                log(factorial(big(y))) - (exp(t) + y) * log(big(2)))
    end
    p = prevfloat(1.0)
    for eta in (708.0, 720.0)
        linked_check(:(NegativeBinomial.(exp.(a .+ x), $p)), [0, 1], eta,
            (t, y) -> exp(t) * log(BigFloat(p)) + y * (t + log1p(-BigFloat(p))))
    end
    linked_check(gamma_rhs, Float64[], -800.0, gamma_ref)
    # Both count endpoints sum a separate normalizer over the empty plate.
    for rhs in (:(NegativeBinomial2.(exp.(a .+ x), 1.0)), :(Binomial.(5, cexpexp.(a .+ x))))
        linked_check(rhs, Int[], 800.0, (t, y) -> error("unexpected count in an empty plate"))
    end
end

@testset "location-scale laws use the scale supplied by the predictor" begin
    for (head, ctor, reference) in (
            (:Laplace, D.Laplace, (t, y) -> -log(big(2)) - t - abs(y) * exp(-t)),
            (:Logistic, D.Logistic, (t, y) -> begin
                z = y * exp(-t)
                -t - log1p(exp(-z)) - log1p(exp(z))
            end))
        data = (; x = [-0.3, 0.7], y = [-0.2, 0.5])
        for named in (false, true)
            source = quote
                a ~ Normal(0.0, 1.0)
            end
            scale = :(exp.(a .+ x))
            if named
                push!(source.args, :(eta_s = a .+ x), :(s = exp.(eta_s)))
                scale = :s
            end
            push!(source.args, :(y .~ $head.(0.0, $scale)))
            bound = bind_data(lower_rkppl(source, data; conditioned = (:y,)), data)
            built = build_kernel(bound)
            code = string(kernel_expr(bound, built.layout))
            @test occursin(Regex(lowercase(String(head)) * "\\(;[^)]*log_scale"), code)
            u = [0.2]
            q = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
            v, g = sampler_value_and_gradient!(q, similar(u), u)
            scales = exp.(only(u) .+ data.x)
            @test v ≈ D.logpdf(D.Normal(), only(u)) + sum(D.logpdf.(ctor.(0.0, scales), data.y))
            h = big"1e-15"
            slope = -only(u) + sum(zip(data.x, data.y)) do (x, y)
                eta = BigFloat(only(u)) + x
                (reference(eta + h, y) - reference(eta - h, y)) / (2h)
            end
            @test only(g) ≈ slope
            observations = Base.invokelatest(prepare_query(built, bound, :observations), u)
            @test observations.y.scale ≈ scales
            laws = predictive_laws(prepare_predictive(built, bound), u).y
            @test D.scale.(laws) ≈ scales
        end
        linked_check(:($head.(0.0, exp.(a .+ x))), [0.0, 1.0], 800.0, reference)
        linked_check(:($head.(0.0, exp.(a .+ x))), [0.0], -800.0, reference)
    end
    # A finite log scale defines a finite density at the location even
    # when constructing the scale in Float64 would round it down to zero.
    linked_check(:(StudentT.(3.0, 0.0, exp.(a .+ x))), [0.0], -800.0,
        (t, y) -> log(big(2) / (sqrt(big(3)) * big(pi))) - t)
    linked_check(:(LogNormal.(0.0, exp.(a .+ x))), [1.0], -800.0,
        (t, y) -> -log(2 * big(pi)) / 2 - t)
end

# Calls of a function in a prepared program, as (loop depth, number of
# arguments), and the loop depths at which the program decides whether the
# reciprocal of a log scale is representable.
include(pkgdir(DK, "test", "prepared_program_calls.jl"))
using .PreparedProgramCalls: calls_of, decides_representable, exponential_calls

# One scale for every row, written through `exp`, reaches the law as its log
# scale. Whatever the spelling and the law, the rows share one reciprocal
# scale: the prepared program takes its exponential outside every loop and
# decides there whether it is representable, and no loop exponentiates or
# selects again. Values and gradients are those of the program without the
# simplifying passes (`simplify = false`); the laws' own tests compare a shared
# log scale with a plate whose log scale differs by row.
@testset "rows that share a scale written through exp share one exponential" begin
    x = [-0.4, 0.3, 1.1, -0.9, 0.2, 0.7, -1.3]
    z = [0.5, -1.2, 0.3, 0.8, -0.1, 1.4, 0.0]
    y = [-0.2, 0.7, 0.9, -1.5, 0.4, 0.1, -0.6]
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    function samplers(body, observed = y)
        model = ReactiveKernelsPPL.RKPPLModel(body, @__MODULE__)
        fit = model(; x, z) | (; y = observed)
        built = build_kernel(fit)
        u = [0.3 * sin(i) for i in 1:built.layout.total]
        prep() = prepare_sampler(built, fit, u; backend)
        prep(), ReactiveKernels._with_simplify(prep, false), u
    end
    regression(law, scale; before = ()) = Expr(:block,
        :(a ~ Normal(0, 5)), :(b ~ Normal(0, 2)), :(ls ~ Normal(0, 1)), before...,
        :(y .~ $law.(a .+ b .* x, $scale)))
    spellings = Pair{String,Expr}[
        "a named scale" => regression(:Normal, :s; before = (:(s = exp(ls)),)),
        "an inline scale" => regression(:Normal, :(exp(ls))),
        "a scaled exponent" => regression(:Normal, :(exp(-0.5 * ls))),
        "the exponential of a difference" => quote
            a ~ Normal(0, 1)
            k ~ Ordered(Normal(0, 2), 3)
            s = exp(k[3] - k[1])
            mu = a .+ k[2] .* x
            y .~ Normal.(mu, s)
        end,
        "a Student-t law" => quote
            a ~ Normal(0, 5)
            b ~ Normal(0, 2)
            ls ~ Normal(0, 1)
            s = exp(ls)
            y .~ StudentT.(4.0, a .+ b .* x, s)
        end]
    for law in (:Laplace, :Cauchy, :Logistic)
        push!(spellings, "a $law law" => regression(law, :s; before = (:(s = exp(ls)),)))
    end
    for (label, body) in spellings
        @testset "$label" begin
            sampler, literal, u = samplers(body)
            # The one exponential is the reciprocal scale's, taken before the
            # rows (the law's `_reciprocal_link`), and the plate decides once
            # whether that reciprocal is representable: no row takes an
            # exponential or selects.
            taken = exponential_calls(sampler.kernel)
            @test !isempty(taken) && all(==((0, 1)), taken)
            decided = decides_representable(sampler.kernel)
            @test !isempty(decided) && all(==(0), decided)
            @test isempty(calls_of(DK._scaled_residual, sampler.kernel))
            for point in (u, zero(u), -2 .* u)
                g, gl = similar(point), similar(point)
                v = first(sampler_value_and_gradient!(sampler, g, point))
                vl = first(sampler_value_and_gradient!(literal, gl, point))
                @test v ≈ vl rtol = 1e-13
                @test g ≈ gl rtol = 1e-11 atol = 1e-11
            end
        end
    end
    # A positive response reads the same reciprocal through its logarithm.
    sampler, literal, u = samplers(regression(:LogNormal, :(exp(ls))), exp.(y))
    taken = exponential_calls(sampler.kernel)
    @test !isempty(taken) && all(==((0, 1)), taken)
    decided = decides_representable(sampler.kernel)
    @test !isempty(decided) && all(==(0), decided)
    @test first(sampler_value_and_gradient!(sampler, similar(u), u)) ≈
        first(sampler_value_and_gradient!(literal, similar(u), u)) rtol = 1e-13
    # A scale that differs by row has no shared reciprocal: before the rows no
    # exponential is taken and nothing is decided. Each row's cell is the
    # law's own (its program is pinned in the laws' tests).
    sampler, literal, u = samplers(quote
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        c ~ Normal(0, 1)
        d ~ Normal(0, 1)
        y .~ Normal.(a .+ b .* x, exp.(c .+ d .* z))
    end)
    @test all(c -> first(c) > 0, exponential_calls(sampler.kernel))
    @test all(>(0), decides_representable(sampler.kernel))
    @test first(sampler_value_and_gradient!(sampler, similar(u), u)) ≈
        first(sampler_value_and_gradient!(literal, similar(u), u)) rtol = 1e-13
end

# A law's link-space input spares each row an inverse link and the logarithm
# that undoes it. A predictor that is one value for every row has no such
# round trip to spare, and a link-space density still exponentiates in every
# row. The generator converts such a predictor once: the cell binds the law's
# own parameter while the converted value is inside a window of normal
# numbers, and the link-space input otherwise. The rule reads the predictor's
# value, not its spelling and not the law. Three kinds of parameter keep
# their link-space input: one of the unit interval, whose converted value has
# lost the complement, and those of the count laws and of the laws that
# standardize by a scale, whose densities share the per-call work themselves.
@testset "one value for every row is converted once" begin
    n = 9
    x = [0.1 * (i - 5) for i in 1:n]
    zrow = zeros(n)
    positive = [0.4, 1.3, 0.7, 2.2, 0.9, 1.6, 0.3, 1.1, 0.8]
    counts = [0, 2, 1, 5, 3, 0, 1, 4, 2]
    reals = [0.4, -1.3, 0.7, 2.2, -0.9, 1.6, 0.3, -1.1, 0.0]
    unit = [0.2, 0.6, 0.05, 0.9, 0.5, 0.35, 0.99, 0.7, 0.15]
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    function sampled(body, y)
        model = ReactiveKernelsPPL.RKPPLModel(body, @__MODULE__)
        fit = model(; x, zrow) | (; y)
        built = build_kernel(fit)
        u = [0.3 * cos(i) for i in 1:built.layout.total]
        sampler = prepare_sampler(built, fit, u; backend)
        text = string(kernel_expr(fit, built.layout))
        # The value and the gradient at a point.
        function at(point)
            gradient = similar(u)
            value = first(sampler_value_and_gradient!(sampler, gradient, collect(Float64, point)))
            (value, gradient)
        end
        (; text, at, fit, built, names = coordinate_names(built.layout), u)
    end
    same(a, b; rtol) = isequal(a, b) || isapprox(a, b; rtol)
    # Whether the generated program binds `law` through `port` somewhere.
    binds(text, law, port) = occursin(Regex("\\b$law\\(;[^)]*\\b$port = "), text)
    one(response) = quote
        t ~ Normal(0, 1000)
        y .~ $response
    end
    # law, its own port, its link-space port, the response over an argument,
    # observations, and the Distributions.jl law at the converted value.
    laws = [
        (:exponential, :scale, :log_scale, a -> :(Exponential.($a)), positive, s -> D.Exponential(s)),
        (:gamma, :scale, :log_scale, a -> :(Gamma.(2.0, $a)), positive, s -> D.Gamma(2.0, s)),
        (:inverse_gaussian, :mu, :log_mu, a -> :(InverseGaussian.($a, 2.0)), positive,
            s -> D.InverseGaussian(s, 2.0)),
        (:weibull, :theta, :log_theta, a -> :(Weibull.(1.5, $a)), positive, s -> D.Weibull(1.5, s)),
        (:negative_binomial2, :mu, :log_mu, a -> :(NegativeBinomial2.($a, 3.0)), counts,
            s -> D.NegativeBinomial(3.0, 3.0 / (3.0 + s))),
    ]
    prior(t) = D.logpdf(D.Normal(0, 1000), t)
    # The window of converted values ends at 2^±256, a link-space value of
    # ±177.45 through the exponential.
    edge = 256 * log(2.0)
    @test 177 < edge < 178
    @testset "$law" for (law, own, linked, response, y, reference) in laws
        shared = sampled(one(response(:(exp(t)))), y)
        rows = sampled(one(response(:(exp.(t .+ zrow)))), y)
        # One value for every row: the law's own port in one arm, the
        # link-space port in the other. A predictor per row: link space only.
        @test binds(shared.text, law, own) && binds(shared.text, law, linked)
        @test binds(rows.text, law, linked) && !binds(rows.text, law, own)
        for t in (-3.0, 0.4, 2.5)
            @test first(shared.at([t])) ≈ prior(t) + sum(D.logpdf.(reference(exp(t)), y)) rtol = 1e-12
        end
        # The value and the derivative are those a predictor per row
        # defines: at ordinary values, on both sides of each end of the
        # window, where the law's own density is finite and its derivative
        # is not (-400), and where the exponential underflows or overflows.
        for t in (-800.0, -720.0, -400.0, -178.0, -177.0, -3.0, 0.4, 2.5, 177.0, 178.0, 400.0,
                720.0, 800.0)
            (value, gradient), (row_value, row_gradient) = shared.at([t]), rows.at([t])
            @test same(value, row_value; rtol = 1e-12)
            @test same(only(gradient), only(row_gradient); rtol = 1e-9)
        end
        # An exponential that overflows leaves a finite density with a finite
        # derivative wherever the link-space input has one.
        value, gradient = shared.at([720.0])
        @test !isfinite(value) || isfinite(only(gradient))
        # The cell states one law in two coordinates. Its observation
        # parameters and its predictive law are read off the link-space arm,
        # and are those of a predictor per row.
        observed = Base.invokelatest(prepare_query(shared.built, shared.fit, :observations), [0.4]).y
        row_observed = Base.invokelatest(prepare_query(rows.built, rows.fit, :observations), [0.4]).y
        @test keys(observed) == keys(row_observed)
        @test all(all(getfield(observed, k) .≈ getfield(row_observed, k)) for k in keys(observed))
        drawn = predictive_laws(prepare_predictive(shared.built, shared.fit), [0.4]).y
        @test length(drawn) == length(y)
        @test all(law -> all(D.params(law) .≈ D.params(reference(exp(0.4)))), drawn)
        # The compiled program runs the same statements: the conversion, its
        # window test and the zero derivative of a conversion nothing reads.
        if rk_jax_available()
            src = jax_source(shared.built, shared.fit)
            for t in (0.4, 720.0)
                value, gradient = shared.at([t])
                compiled = rk_jax_evaluate(src, "log_density",
                    ([t], jax_raw_data(shared.fit, src)...); grad = true, prepare = true)
                @test same(compiled.value, value; rtol = 1e-12)
                @test same(only(compiled.grad), only(gradient); rtol = 1e-9)
            end
        else
            @test_skip rk_jax_available()
        end
    end

    # What is one value for every row: a scalar expression, and a predictor
    # that is only an intercept, written as a named definition.
    difference = sampled(quote
        t1 ~ Normal(0, 1)
        t2 ~ Normal(0, 1)
        y .~ Gamma.(2.0, exp(t1 - t2))
    end, positive)
    @test binds(difference.text, :gamma, :scale) && binds(difference.text, :gamma, :log_scale)
    named = sampled(quote
        t ~ Normal(0, 1)
        eta = t
        y .~ Gamma.(2.0, exp.(eta))
    end, positive)
    @test binds(named.text, :gamma, :scale) && binds(named.text, :gamma, :log_scale)
    # A parameter beside the primary one follows the same rule.
    shape = sampled(one(:(Weibull.(exp(t), 1.5))), positive)
    shape_rows = sampled(one(:(Weibull.(exp.(t .+ zrow), 1.5))), positive)
    @test binds(shape.text, :weibull, :k) && binds(shape.text, :weibull, :log_k)
    for t in (-1.0, 0.4, 2.0)
        @test first(shape.at([t])) ≈
            prior(t) + sum(D.logpdf.(D.Weibull(exp(t), 1.5), positive)) rtol = 1e-12
    end
    for t in (-800.0, -178.0, -177.0, 0.4, 177.0, 178.0, 800.0)
        (value, gradient), (row_value, row_gradient) = shape.at([t]), shape_rows.at([t])
        @test same(value, row_value; rtol = 1e-12)
        @test same(only(gradient), only(row_gradient); rtol = 1e-9)
    end

    # A mean of the unit interval that is one value for every row, beside a
    # precision that is one too. A converted mean has lost its complement, so
    # the cell never binds `mu`. It binds the law's own two shapes in one arm,
    # derived once from the logit through the law's recipes, which keep the
    # complement, and the link-space inputs in the other. The value and the
    # derivative are those of a logit per row: near one, where a shape leaves
    # the window, and where the logistic has rounded to zero or one.
    logits = (-800.0, -720.0, -400.0, -178.0, -177.0, -36.0, -20.0, 0.4, 20.0, 36.0, 177.0,
        178.0, 400.0, 720.0, 800.0)
    for (law, shapes, response, y) in (
            (:beta, (:a, :b), a -> :(BetaLogit.($a, 3.0)), unit),
            (:beta_binomial, (:alpha, :beta), a -> :(BetaBinomial2.(5, logistic.($a), 3.0)), counts))
        shared = sampled(one(response(:t)), y)
        rows = sampled(one(response(:(t .+ zrow))), y)
        @test binds(shared.text, law, :logit_mu) && all(p -> binds(shared.text, law, p), shapes)
        @test !binds(shared.text, law, :mu)
        @test binds(rows.text, law, :logit_mu) && !any(p -> binds(rows.text, law, p), shapes)
        for t in logits
            (value, gradient), (row_value, row_gradient) = shared.at([t]), rows.at([t])
            @test same(value, row_value; rtol = 1e-12)
            @test same(only(gradient), only(row_gradient); rtol = 1e-9)
        end
        # The readers of the cell's law take the link-space arm.
        observed = Base.invokelatest(prepare_query(shared.built, shared.fit, :observations), [0.4]).y
        row_observed = Base.invokelatest(prepare_query(rows.built, rows.fit, :observations), [0.4]).y
        @test keys(observed) == keys(row_observed)
        @test all(all(getfield(observed, k) .≈ getfield(row_observed, k)) for k in keys(observed))
        drawn = predictive_laws(prepare_predictive(shared.built, shared.fit), [0.4]).y
        row_drawn = predictive_laws(prepare_predictive(rows.built, rows.fit), [0.4]).y
        @test length(drawn) == length(y)
        @test all(D.params(a) == D.params(b) for (a, b) in zip(drawn, row_drawn))
        if rk_jax_available()
            src = jax_source(shared.built, shared.fit)
            for t in (0.4, 36.0, 720.0)
                value, gradient = shared.at([t])
                compiled = rk_jax_evaluate(src, "log_density",
                    ([t], jax_raw_data(shared.fit, src)...); grad = true, prepare = true)
                @test same(compiled.value, value; rtol = 1e-12)
                @test same(only(compiled.grad), only(gradient); rtol = 1e-9)
            end
        else
            @test_skip rk_jax_available()
        end
    end
    # The precision decides the shapes with the mean. One value for every row
    # written through `exp` or sampled converts with a constant mean; where it
    # overflows or underflows the cell keeps the link-space inputs.
    precision = sampled(one(:(BetaLogit.(0.3, exp(t)))), unit)
    precision_rows = sampled(one(:(BetaLogit.(0.3 .+ zrow, exp.(t .+ zrow)))), unit)
    @test binds(precision.text, :beta, :a) && binds(precision.text, :beta, :logit_mu)
    @test !binds(precision_rows.text, :beta, :a)
    for t in (-800.0, -720.0, -400.0, -178.0, -177.0, -3.0, 0.4, 2.5, 177.0, 178.0, 400.0,
            720.0, 800.0)
        (value, gradient), (row_value, row_gradient) = precision.at([t]), precision_rows.at([t])
        @test same(value, row_value; rtol = 1e-12)
        @test same(only(gradient), only(row_gradient); rtol = 1e-9)
    end
    sampled_precision = sampled(quote
        t ~ Normal(0, 1)
        phi ~ Gamma(2.0, 1.0)
        y .~ BetaLogit.(t, phi)
    end, unit)
    @test binds(sampled_precision.text, :beta, :a) && binds(sampled_precision.text, :beta, :b)
    # Both one value, over the sizes of the precision. Where the mean is
    # within 1e-15 of zero or one and the precision is large, the derivative
    # with respect to the logit is that of a logit per row: the law derives
    # its shapes through recipes that subtract no rounded value. Through
    # `precision * logistic(logit_mu)` that derivative was 1e-2 off at a logit
    # of 36 and a precision of e^100, where the value was right. The
    # beta-binomial law is compared up to a precision of e^20: above e^25 its
    # mass loses digits in either coordinate, for a logit per row as well
    # (todo 2026-11-23T09-35-11-617-0fg5fju).
    for (law, shape, response, y, sizes) in (
            (:beta, :a, (m, p) -> :(BetaLogit.($m, $p)), unit, (1.1, 20.0, 60.0, 100.0, 170.0)),
            (:beta_binomial, :alpha, (m, p) -> :(BetaBinomial2.(5, logistic.($m), $p)), counts,
                (1.1, 10.0, 20.0)))
        both(mean, precision) = quote
            t ~ Normal(0, 1000)
            c ~ Normal(0, 1000)
            y .~ $(response(mean, precision))
        end
        shared = sampled(both(:t, :(exp(c))), y)
        rows = sampled(both(:(t .+ zrow), :(exp.(c .+ zrow))), y)
        @test binds(shared.text, law, shape) && !binds(rows.text, law, shape)
        for t in (-36.0, -20.0, -12.0, 0.4, 12.0, 20.0, 36.0), c in sizes
            (value, gradient), (row_value, row_gradient) = shared.at([t, c]), rows.at([t, c])
            @test same(value, row_value; rtol = 1e-12)
            @test all(same(g, h; rtol = 1e-9) for (g, h) in zip(gradient, row_gradient))
        end
    end

    # A mean that is one value for every row beside a precision per row. The
    # shapes differ by row, so none is derived once. What the logit alone
    # decides is: the mean and its complement, which the law names
    # (`mu_complement`), and each row derives its two shapes from them and its
    # precision, through the law's graph. The value and both derivatives are
    # those of a logit per row, also where the logit leaves its window, where
    # every row's precision does, and where only some rows' do (177.1).
    for (law, shapes, response, y) in (
            (:beta, (:a, :b), (m, p) -> :(BetaLogit.($m, $p)), unit),
            (:beta_binomial, (:alpha, :beta),
                (m, p) -> :(BetaBinomial2.(5, logistic.($m), $p)), counts))
        both(mean) = quote
            t ~ Normal(0, 1000)
            c ~ Normal(0, 1000)
            y .~ $(response(mean, :(exp.(c .+ x))))
        end
        shared = sampled(both(:t), y)
        rows = sampled(both(:(t .+ zrow)), y)
        @test binds(shared.text, law, :logit_mu) && all(p -> binds(shared.text, law, p), shapes)
        @test !binds(shared.text, law, :mu)
        @test occursin("_ppl_cv_y_resp_mu_complement", shared.text)
        @test binds(rows.text, law, :logit_mu) && !any(p -> binds(rows.text, law, p), shapes)
        @test string.(shared.names) == string.(rows.names) == ["t", "c"]
        for t in (-800.0, -400.0, -178.0, -36.0, 0.4, 36.0, 178.0, 400.0, 800.0),
                c in (-800.0, -400.0, -177.1, -3.0, 0.4, 2.5, 177.1, 400.0, 800.0)
            (value, gradient), (row_value, row_gradient) = shared.at([t, c]), rows.at([t, c])
            @test same(value, row_value; rtol = 1e-12)
            @test all(same(g, h; rtol = 1e-9) for (g, h) in zip(gradient, row_gradient))
        end
        point = [0.4, 0.2]
        observed = Base.invokelatest(prepare_query(shared.built, shared.fit, :observations), point).y
        row_observed = Base.invokelatest(prepare_query(rows.built, rows.fit, :observations), point).y
        @test keys(observed) == keys(row_observed)
        @test all(all(getfield(observed, k) .≈ getfield(row_observed, k)) for k in keys(observed))
        drawn = predictive_laws(prepare_predictive(shared.built, shared.fit), point).y
        row_drawn = predictive_laws(prepare_predictive(rows.built, rows.fit), point).y
        @test length(drawn) == length(y)
        @test all(D.params(a) == D.params(b) for (a, b) in zip(drawn, row_drawn))
        if rk_jax_available()
            src = jax_source(shared.built, shared.fit)
            for at in ([0.4, 0.2], [36.0, 0.2], [720.0, 0.2], [0.4, 177.1])
                value, gradient = shared.at(at)
                compiled = rk_jax_evaluate(src, "log_density",
                    (at, jax_raw_data(shared.fit, src)...); grad = true, prepare = true)
                @test same(compiled.value, value; rtol = 1e-12)
                @test all(same(g, h; rtol = 1e-9) for (g, h) in zip(compiled.grad, gradient))
            end
        else
            @test_skip rk_jax_available()
        end
    end
    # The law's graph is what derives them: from the logit alone the mean and
    # its complement and neither shape, and each shape from those and the
    # precision by one product. Near one the complement is the logistic of
    # the negated logit, where one minus the mean has rounded to zero.
    for (law, shapes) in ((DK.beta, (:a, :b)), (DK.beta_binomial, (:alpha, :beta)))
        derived(have, want) = prepare(extract(law; have, want))
        @test derived((:logit_mu,), :mu)(40.0) == 1.0
        @test derived((:logit_mu,), :mu_complement)(40.0) ≈ exp(-40.0) rtol = 1e-15
        @test_throws ReactiveKernels.PlanningError extract(law; have = (:logit_mu,), want = shapes[1]) |>
            ReactiveKernels.plan
        @test derived((:mu, :mu_complement, :precision), shapes[1])(0.25, 0.75, 4.0) == 1.0
        @test derived((:mu, :mu_complement, :precision), shapes[2])(1.0, 4.0e-18, 4.0) == 1.6e-17
        @test derived((:mu, :precision), shapes[2])(0.25, 4.0) == 3.0
        # The log odds, which the density reads, are the difference of the two
        # logarithms for a mean bound with its complement: 40 where the mean
        # has rounded to one. The mean alone has lost them there.
        @test derived((:mu, :mu_complement, :precision), :logit_mu)(1.0, exp(-40.0), 4.0) ≈ 40.0 rtol = 1e-15
        @test derived((:mu, :mu_complement, :precision), :logit_mu)(0.25, 0.75, 4.0) ≈ log(1 / 3) rtol = 1e-15
        @test derived((:mu, :precision), :logit_mu)(1.0, 4.0) == Inf
    end

    # The count laws had a link-space density before any other law, and the
    # laws that standardize by a scale share one reciprocal: both keep their
    # link-space input for one value as for a value per row.
    poisson = sampled(one(:(Poisson.(exp(t)))), counts)
    @test binds(poisson.text, :poisson, :log_rate) && !binds(poisson.text, :poisson, :rate)
    bernoulli = sampled(one(:(Bernoulli.(logistic(t)))), Int.(counts .> 1))
    @test binds(bernoulli.text, :bernoulli, :logit) && !binds(bernoulli.text, :bernoulli, :p)
    normal = sampled(one(:(Normal.(0.2, exp(t)))), reals)
    @test binds(normal.text, :normal, :log_scale) && !binds(normal.text, :normal, :scale)
end

# An argument written through an inverse link is an ordinary value, and the
# value route takes any expression Julia evaluates. The predictor lowering
# takes fewer: a composition admits the elementwise functions it knows, and
# `tanh.` is not one. Such a spelling keeps the value route it had before a
# link coordinate existed, with the density of the written model, and nothing
# of the refused attempt reaches its plan. Julia's own sum of two vectors is a
# value a composition reads whole, so it reaches the law in link space as its
# dotted twin does, with the same density.
@testset "an argument the predictor lowering refuses keeps its value route" begin
    x = [-0.4, 0.3, 1.1, -0.9, 0.2, 0.7, -1.3]
    z = [0.5, -1.2, 0.3, 0.8, -0.1, 1.4, 0.0]
    y = [-0.2, 0.7, 0.9, -1.5, 0.4, 0.1, -0.6]
    data = (; x, z, y)
    lowered(scale) = lower_rkppl(quote
        a ~ Normal(0, 1)
        c ~ Normal(0, 1)
        d ~ Normal(0, 1)
        y .~ Normal.(a .+ 0.5 .* x, $scale)
    end, data; conditioned = (:y,))
    refused = lowered(:(exp.(tanh.(c .* z))))
    undotted = lowered(:(exp.(c .* z + d .* x)))
    dotted = lowered(:(exp.(c .* z .+ d .* x)))
    @test only(refused.responses).scale isa Symbol
    @test Set(p.name for p in refused.predictors) == Set(p.name for p in lowered(1.0).predictors)
    for plan in (undotted, dotted)
        linked = only(plan.responses).scale
        @test linked isa ScalePredictorRef && linked.link == ReactiveKernelsPPL.LogLink
        @test Set(p.name for p in plan.predictors) ==
            union(Set(p.name for p in refused.predictors), [linked.predictor])
    end
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    a, c, d = 0.3, -0.2, 0.45
    priors(a, c, d) = sum(D.logpdf.(D.Normal(0, 1), (a, c, d)))
    density(scale) = (a, c, d) -> priors(a, c, d) +
        sum(D.logpdf.(D.Normal.(a .+ 0.5 .* x, scale(c, d)), y))
    results = map((refused, undotted, dotted)) do plan
        bound = bind_data(plan, data)
        built = build_kernel(bound)
        names = coordinate_names(built.layout)
        @test Set(names) == Set([:a, :c, :d])
        u = [a, c, d][indexin(names, [:a, :c, :d])]
        sampler = prepare_sampler(built, bound, u; backend)
        value, g = sampler_value_and_gradient!(sampler, similar(u), u)
        value, g[indexin([:a, :c, :d], names)]
    end
    h = 1e-6
    for ((value, g), expected) in zip(results, (density((c, d) -> exp.(tanh.(c .* z))),
            density((c, d) -> exp.(c .* z .+ d .* x)), density((c, d) -> exp.(c .* z .+ d .* x))))
        @test value ≈ expected(a, c, d) rtol = 1e-13
        @test g ≈ [(expected(a + h, c, d) - expected(a - h, c, d)) / 2h,
                   (expected(a, c + h, d) - expected(a, c - h, d)) / 2h,
                   (expected(a, c, d + h) - expected(a, c, d - h)) / 2h] rtol = 1e-6
    end
    @test results[2][2] ≈ results[3][2] rtol = 1e-11
end

# The predictor lowering can take an argument whose leaf the contract then
# refuses: a ranged read `(c .* z)[1:7]` is a leaf to the composition, and the
# assignment rule does not take its range. The trial cannot ask the contract,
# which reads the plan, so the plan's leaves are put to the contract's own
# rule: an argument with a leaf it refuses is the value it is written as, as on
# a tree without link coordinates (this model raised
# "[_rkppl_leaf_1] function : not in the slice-1 assignment allowlist"). A
# location, which no inverse link wraps, keeps that refusal.
@testset "an argument whose leaf the contract refuses keeps its value route" begin
    x = [-0.4, 0.3, 1.1, -0.9, 0.2, 0.7, -1.3]
    z = [0.5, -1.2, 0.3, 0.8, -0.1, 1.4, 0.0]
    y = [-0.2, 0.7, 0.9, -1.5, 0.4, 0.1, -0.6]
    data = (; x, z, y)
    lowered(location, scale) = lower_rkppl(quote
        a ~ Normal(0, 1)
        c ~ Normal(0, 1)
        d ~ Normal(0, 1)
        y .~ Normal.($location, $scale)
    end, data; conditioned = (:y,))
    plan = lowered(:(a .+ 0.5 .* x), :(exp.((c .* z)[1:7] .+ d .* x)))
    @test only(plan.responses).scale isa Symbol
    # Nothing of the refused attempt reaches the plan.
    @test Set(p.name for p in plan.predictors) ==
        Set(p.name for p in lowered(:(a .+ 0.5 .* x), 1.0).predictors)
    @test !any(a -> startswith(String(a.name), "_rkppl_leaf"), plan.assignments)
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    names = coordinate_names(built.layout)
    a, c, d = 0.3, -0.2, 0.45
    u = [a, c, d][indexin(names, [:a, :c, :d])]
    sampler = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
    expected(a, c, d) = sum(D.logpdf.(D.Normal(0, 1), (a, c, d))) +
        sum(D.logpdf.(D.Normal.(a .+ 0.5 .* x, exp.((c .* z)[1:7] .+ d .* x)), y))
    value, g = sampler_value_and_gradient!(sampler, similar(u), u)
    @test value ≈ expected(a, c, d) rtol = 1e-13
    h = 1e-6
    @test g[indexin([:a, :c, :d], names)] ≈
        [(expected(a + h, c, d) - expected(a - h, c, d)) / 2h,
         (expected(a, c + h, d) - expected(a, c - h, d)) / 2h,
         (expected(a, c, d + h) - expected(a, c, d - h)) / 2h] rtol = 1e-6
    # The same argument without the ranged read is the law's predictor.
    @test only(lowered(:(a .+ 0.5 .* x), :(exp.(c .* z .+ d .* x))).responses).scale isa ScalePredictorRef
    # The ranged read where no link wraps it.
    @test_throws ReactiveKernelsPPL.ContractValidationError lowered(:(a .+ (c .* z)[1:7]), 1.0)
end

# A definition the model names and a law consumes through its inverse link
# keeps its name, and the law still reads its argument in link space. The
# definition is split as its author could have written it: the argument is a
# definition of its own (`log_v`), computed once whoever reads it, and the
# definition its inverse link (`v = exp.(log_v)`). The observation record
# reads the definition by its name.
@testset "a named inverse link is split into its argument and the link" begin
    x = [-0.4, 0.3, 1.1, -0.9, 0.2]
    y = [-0.2, 0.7, 0.9, -1.5, 0.4]
    data = (; x, y)
    lowered(body) = lower_rkppl(quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        $(body.args...)
    end, data; conditioned = (:y,))
    exponentials(ex) = ex isa Expr ?
        sum(exponentials, ex.args; init = 0) + (ex.head in (:call, :.) && ex.args[1] === :exp) : 0
    definitions(plan) = Dict(d.name => d.expr
        for d in Iterators.flatten((plan.assignments, plan.derived)))
    density(location, a, b) = sum(D.logpdf.(D.Normal(0, 1), (a, b))) +
        sum(D.logpdf.(D.Normal.(location(a, b), exp.(a .+ b .* x)), y))
    # Read by the law alone, and read by the location as well: one value, so
    # one exponential in the program either way. The location that reads it
    # inside a sum failed while the law read the definition by its name
    # (`type Nothing has no field args`).
    for (location, expected) in ((:a, (a, b) -> a), (:(log.(v)), (a, b) -> a .+ b .* x),
            (:(a .+ 0.5 .* v), (a, b) -> a .+ 0.5 .* exp.(a .+ b .* x)))
        plan = lowered(quote
            v = exp.(a .+ b .* x)
            y .~ Normal.($location, v)
        end)
        use = only(plan.responses).scale
        @test use isa ScalePredictorRef && use.link == ReactiveKernelsPPL.LogLink
        defined = definitions(plan)
        @test defined[:log_v] == :(a .+ b .* x)
        @test defined[:v] == :(exp.(log_v))
        bound = bind_data(plan, data)
        built = build_kernel(bound)
        source = kernel_expr(bound, built.layout)
        @test exponentials(source) == 1
        @test occursin("scale = v", string(source))
        names = coordinate_names(built.layout)
        u = [0.3, -0.2][indexin(names, [:a, :b])]
        sampler = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
        value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ density(expected, 0.3, -0.2) rtol = 1e-13
        h = 1e-6
        @test gradient[indexin([:a, :b], names)] ≈
            [(density(expected, 0.3 + h, -0.2) - density(expected, 0.3 - h, -0.2)) / 2h,
             (density(expected, 0.3, -0.2 + h) - density(expected, 0.3, -0.2 - h)) / 2h] rtol = 1e-6
        observed = Base.invokelatest(prepare_query(built, bound, :observations), u).y
        @test observed.scale ≈ exp.(0.3 .- 0.2 .* x)
    end
    # A name the model already uses is not taken, and an argument that is a
    # name already needs no definition of its own.
    taken = lowered(quote
        log_v = 2.0
        v = exp.(a .+ b .* x)
        y .~ Normal.(log_v, v)
    end)
    @test definitions(taken)[:log_v] == 2.0
    @test definitions(taken)[:v] == :(exp.(log_v_2))
    named = lowered(quote
        v = exp(a)
        y .~ Normal.(b .* x, v)
    end)
    @test only(named.responses).scale isa ScalePredictorRef
    @test definitions(named)[:v] == :(exp(a))
    bound = bind_data(named, data)
    @test occursin("scale = v", string(kernel_expr(bound, build_kernel(bound).layout)))
end

# A predictor with a name that a law reads through its link (`eta`, with the
# law's mean `exp.(eta)`) reaches the law as its log mean, so the law computes
# its declared natural formal inside the cell and the plan checks that computed
# formal. The predictor's plate still composes into the response's loop: the
# program keeps no value per row (it takes no buffer), where it computed the
# predictor for every row in a loop of its own and stored it. The inline
# spelling is the same model and has the same program shape and values.
@testset "a named predictor a law reads through its link stays in the response's loop" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    stored(prepared) = calls_of(ReactiveKernels._lane_acquire, prepared)
    function sampler(body, data, y)
        model = ReactiveKernelsPPL.RKPPLModel(body, @__MODULE__)
        fit = model(; data...) | (; y)
        built = build_kernel(fit)
        u = [0.3 * sin(i) for i in 1:built.layout.total]
        prepare_sampler(built, fit, u; backend), u
    end
    counts = [0, 2, 1, 4, 0, 3, 1, 2, 0, 1]
    covariates = ("distinct rows" => [-0.4, 0.3, 1.1, -0.9, 0.2, 0.7, -1.3, 0.5, -0.1, 0.9],
                  "repeated rows" => [1.0, 2.0, 1.0, 3.0, 2.0, 1.0, 3.0, 2.0, 1.0, 3.0])
    laws = ("Poisson" => (:(Poisson.(exp.(eta))), ()),
            "HurdlePoisson" => (:(HurdlePoisson.(exp.(eta), p)), (:(p ~ Beta(2, 2)),)))
    @testset "$law, $rows" for (law, (response, priors)) in laws, (rows, x) in covariates
        written(e) = e === :eta ? :(a .+ b .* x) :
            e isa Expr ? Expr(e.head, map(written, e.args)...) : e
        spelled(statements...) = Expr(:block, :(a ~ Normal(0, 1)), :(b ~ Normal(0, 2)),
            priors..., statements...)
        named, u = sampler(spelled(:(eta = a .+ b .* x), :(y .~ $response)), (; x), counts)
        inline, _ = sampler(spelled(:(y .~ $(written(response)))), (; x), counts)
        @test isempty(stored(named.kernel))
        @test isempty(stored(inline.kernel))
        g, gi = similar(u), similar(u)
        @test first(sampler_value_and_gradient!(named, g, u)) ≈
            first(sampler_value_and_gradient!(inline, gi, u)) rtol = 1e-13
        @test g ≈ gi rtol = 1e-12
        @test named(u) ≈ inline(u) rtol = 1e-13
    end
end

# The same composition into a law that is entered at its natural mean and
# reads the mean's logarithm in its density. The inner call's recorded body
# then names a value the response's cell takes as an input (the mean), which
# the composed cell computes. Counted as body it was ordered after the call's
# own argument, the logarithm that reads it, and planning stopped with
# "authored call argument dependencies are cyclic".
@testset "a product mean composes into a two-parameter count law's loop" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    x = [0.5, 1.5, 2.0, 0.3, 1.1, 0.9, 2.5, 1.7]
    w = [0, 2, 1, 0, 3, 1, 4, 2]
    nb2(mu, phi) = D.NegativeBinomial(phi, phi / (phi + mu))
    prior(u) = sum(D.logpdf.(D.Normal(), u))
    for (dispersion, phi) in ((:(exp(s)), exp), (:(1.5 * exp(s)), t -> 1.5 * exp(t)))
        model = ReactiveKernelsPPL.RKPPLModel(quote
            d ~ Normal(0, 1)
            o ~ Normal(0, 1)
            s ~ Normal(0, 1)
            w .~ NegativeBinomial2.(exp.(d) .* .+(exp.(o) .* x, 0.5 .* x), $dispersion)
        end, @__MODULE__)
        fit = model(; x) | (; w)
        built = build_kernel(fit)
        oracle(u) = prior(u) + sum(D.logpdf.(
            nb2.(exp(u[1]) .* (exp(u[2]) .* x .+ 0.5 .* x), phi(u[3])), w))
        for u in ([0.3, -0.4, 0.2], [-1.1, 0.6, -0.5])
            sampler = prepare_sampler(built, fit, u; backend)
            # The mean is computed in the response's loop: no value per row is stored.
            @test isempty(calls_of(ReactiveKernels._lane_acquire, sampler.kernel))
            g = similar(u)
            value, _ = sampler_value_and_gradient!(sampler, g, u)
            @test value ≈ oracle(u) rtol = 1e-12
            h = cbrt(eps(Float64))
            @test g ≈ [(oracle(u .+ h .* (eachindex(u) .== i)) -
                        oracle(u .- h .* (eachindex(u) .== i))) / 2h for i in eachindex(u)] rtol = 2e-6
        end
    end
end

# A law entered at its log rate computes its declared rate in the cell, and the
# plan checks that computed formal. The check stands inside the law's call, so
# the cell keeps the loop that runs without checks when the types are proven.
# In the checked loop the hurdle's lazy branch was called through its table
# entry, with every number in a box: 24 allocations for each cell.
@testset "a law that computes its rate in the cell allocates nothing per cell" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    density(sampler, u) = sampler(u)
    bytes(sampler, u) = (density(sampler, u); @allocated density(sampler, u))
    function prepared(levels)
        x = Float64[mod1(7i, levels) for i in 1:200]
        y = [mod(3i, 4) for i in 1:200]
        model = ReactiveKernelsPPL.RKPPLModel(quote
            a ~ Normal(0, 1)
            b ~ Normal(0, 2)
            p ~ Beta(2, 2)
            eta = a .+ b .* x
            y .~ HurdlePoisson.(exp.(eta), p)
        end, @__MODULE__)
        fit = model(; x) | (; y)
        built = build_kernel(fit)
        u = [0.1, -0.05, 0.2]
        prepare_sampler(built, fit, u; backend), u, x, y
    end
    few, u, _, _ = prepared(5)
    many, _, x, y = prepared(50)
    @test bytes(few, u) == bytes(many, u)
    # The value against the density written out.
    a, b = u[1], u[2]
    p = 1 / (1 + exp(-u[3]))
    rate = exp.(a .+ b .* x)
    cells = [yi == 0 ? log(p) : log1p(-p) + D.logpdf(D.Poisson(r), yi) - log(-expm1(-r))
             for (yi, r) in zip(y, rate)]
    prior = D.logpdf(D.Normal(0, 1), a) + D.logpdf(D.Normal(0, 2), b) +
        D.logpdf(D.Beta(2, 2), p) + log(p) + log1p(-p)
    @test many(u) ≈ prior + sum(cells) rtol = 1e-12
end

@kernel authored_spread(scale::Float64, location::Float64) = begin
    width_coordinate::Float64 = log(scale)
    logpdf(y::Float64)::Float64 =
        -log(2) - width_coordinate - abs(y - location) * exp(-width_coordinate)
end

@testset "an authored law names its own linked scale" begin
    model = ReactiveKernelsPPL.RKPPLModel(quote
        a ~ Normal(0, 1)
        y .~ authored_spread.(exp.(a .+ x), 0.0)
    end, @__MODULE__)
    x, y = [-0.4, 0.3], [-0.2, 0.7]
    fit = model(; x) | (; y)
    built = build_kernel(fit)
    @test occursin("width_coordinate =", string(kernel_expr(fit, built.layout)))
    u = [0.1]
    sampler = prepare_sampler(built, fit, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
    value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
    scales = exp.(only(u) .+ x)
    @test value ≈ D.logpdf(D.Normal(), only(u)) + sum(D.logpdf.(D.Laplace.(0.0, scales), y))
    @test only(grad) ≈ -only(u) - length(y) + sum(abs.(y) ./ scales)
    @test Base.invokelatest(prepare_query(built, fit, :observations), u).y.scale ≈ scales
end

@testset "NB1 uses the supplied shape coordinate" begin
    for (given, other) in ((:log_r, :r), (:r, :log_r))
        spec = extract(DK.negative_binomial; have = (given, :p, :observed), want = :logpdf)
        selected = plan(spec)
        @test !haskey(selected.producer, canon_id(selected.graph, spec.ports[other].id))
    end
    lp = prepare(extract(DK.negative_binomial; have = (:log_r, :p, :observed), want = :logpdf))
    log_r, p = 40.0, prevfloat(1.0)
    # For one count the rising factorial is exactly r, even when r + 1 rounds to r.
    expected = log_r + exp(log_r) * log(p) + log1p(-p)
    @test lp(log_r, p, 1) ≈ expected
    # At this shape, subtracting log-gammas loses the entire count term.
    n = 71
    value, slope = setprecision(BigFloat, 256) do
        shape, prob = exp(BigFloat(log_r)), BigFloat(p)
        mass = sum(j -> log(shape + j) - log(j + 1 + zero(shape)), 0:n-1)
        derivative = sum(j -> shape / (shape + j), 0:n-1)
        Float64(mass + shape * log(prob) + n * log1p(-prob)), Float64(derivative + shape * log(prob))
    end
    @test lp(log_r, p, n) ≈ value
    @test only(only(Enzyme.autodiff(Enzyme.Reverse, t -> lp(t, p, n),
        Enzyme.Active, Enzyme.Active(log_r)))) ≈ slope
    @test lp(1e308, 0.5, 2) == -Inf
end

@testset "complementary log-log probabilities retain small event masses" begin
    for t in (-800.0, 800.0)
        linked_check(:(Bernoulli.(cexpexp.(a .+ x))), Bool[true], t,
            (a, y) -> log(-expm1(-exp(a))))
    end
    linked_check(:(Bernoulli.(cexpexp.(a .+ x))), Bool[false], 4.0, (a, y) -> -exp(a))
    eta = -45.0
    linked_check(:(Bernoulli.(cexpexp.(a .+ x))), Bool[true], eta,
        (t, y) -> log(-expm1(-exp(t))))
    for t in (eta, -800.0, 4.0)
        linked_check(:(Binomial.(5, cexpexp.(a .+ x))), [1], t,
            (t, y) -> log(big(5)) + log(-expm1(-exp(t))) - 4exp(t))
    end
    linked_check(:(Binomial.(5, cexpexp.(a .+ x))), [5], 800.0,
        (t, y) -> 5log(-expm1(-exp(t))))

    # The log probability can round to zero before its slope does.
    target = prepare(extract(DK.bernoulli; have = (:cloglog, :observed), want = :logpdf))
    t = log(746.0)
    slope = first(only(Enzyme.autodiff(Enzyme.Reverse, target, Enzyme.Active,
        Enzyme.Active(t), Enzyme.Const(true))))
    x = exp(BigFloat(t))
    expected = Float64(x / expm1(x))
    @test expected > 0
    @test abs(slope - expected) <= nextfloat(0.0)
end

@testset "the observation derivative at zero uses the supplied scale" begin
    for (graph, have, extra) in ((DK.exponential, (:x, :log_scale), ()),
            (DK.gamma, (:x, :log_mu, :shape), (1.0,)))
        density = prepare(extract(graph; have, want = :logpdf))
        for t in (0.7, -800.0)
            @test density(0.0, t, extra...) ≈ -t
            dx, dt = only(Enzyme.autodiff(Enzyme.Reverse, density, Enzyme.Active,
                Enzyme.Active(0.0), Enzyme.Active(t), map(Enzyme.Const, extra)...))[1:2]
            @test dx ≈ -exp(-t)
            @test dt ≈ -1.0
        end
    end
end

@testset "JAX retains the scale gradient at a zero observation" begin
    if rk_jax_available()
        for (graph, have, args) in ((DK.exponential, (:log_scale, :x), (-800.0, 0.0)),
                (DK.gamma, (:log_mu, :x, :shape), (-800.0, 0.0, 1.0)))
            src = jax_source(graph.logpdf; have, want = :logpdf)
            result = rk_jax_evaluate(src, :kernel, args; grad = true)
            @test result.value == 800.0
            @test result.grad == -1.0
        end
    else
        @test_skip rk_jax_available()
    end
end

@testset "logit mean and its complement both reach the shape graph" begin
    function shapes(t)
        p, q = inv(1 + exp(-t)), inv(1 + exp(t))
        3p, 3q
    end
    for eta in (-800.0, -45.0, 45.0, 800.0)
        linked_check(:(BetaLogit.(a .+ x, 3.0)), [0.3], eta,
            (t, y) -> D.logpdf(D.Beta(shapes(t)...), BigFloat(y)))
        for (n, counts) in ((0, [0]), (5, [0, 2, 5]))
            linked_check(:(BetaBinomial2.($n, logistic.(a .+ x), 3.0)), counts, eta,
                (t, y) -> begin
                    a, b = shapes(t)
                    log(big(binomial(n, y))) + logbeta(a + y, b + (n - y)) - logbeta(a, b)
                end)
        end
    end
end

@testset "a symmetric logit keeps its slope at subnormal concentration" begin
    precision = 2e-308
    beta_density = prepare(extract(DK.beta; have = (:logit_mu, :precision, :x), want = :logpdf))
    dbeta = first(only(Enzyme.autodiff(Enzyme.Reverse, beta_density, Enzyme.Active,
        Enzyme.Active(0.0), Enzyme.Const(precision), Enzyme.Const(0.5))))
    @test dbeta ≈ 0.0 atol = eps()

    count_mass = prepare(extract(DK.beta_binomial;
        have = (:logit_mu, :precision, :n, :observed), want = :logpdf))
    dlogit, dprecision = only(Enzyme.autodiff(Enzyme.Reverse, count_mass, Enzyme.Active,
        Enzyme.Active(0.0), Enzyme.Active(precision), Enzyme.Const(5), Enzyme.Const(5)))[1:2]
    @test count_mass(0.0, precision, 5, 5) ≈ -log(2.0)
    @test dlogit ≈ 0.5
    @test dprecision ≈ -sum(inv, 1:4) / 2
end

@testset "prediction reconstructs natural law parameters from a linked mean" begin
    source = quote
        a ~ Normal(0.0, 1.0)
        y .~ Gamma.(2.0, exp.(a .+ x) ./ 2.0)
    end
    data = (; x = [-0.5, 0.5], y = [0.3, 0.9])
    bound = bind_data(lower_rkppl(source, data; conditioned = (:y,)), data)
    built = build_kernel(bound)
    predicted = predictive_laws(prepare_predictive(built, bound), [0.25]).y
    for (law, x) in zip(predicted, data.x)
        @test D.shape(law) == 2.0
        @test D.scale(law) ≈ exp(0.25 + x) / 2
    end
end

end
