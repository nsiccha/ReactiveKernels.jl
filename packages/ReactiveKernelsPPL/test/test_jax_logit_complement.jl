using ReactiveKernels, ReactiveKernelsPPL, Random, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme
isdefined(@__MODULE__, :rk_jax_evaluate) ||
    include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
isdefined(@__MODULE__, :jax_raw_data) || include("jax_ppl_data.jl")

# A logit mean's complement in an emitted JAX module (snag
# `jax-export-leave-88e5501b`). The second shape of a mean-precision Beta or
# BetaBinomial2 is the dotted `(1 .- mu) .* kappa` after `mu = logistic.(eta)`.
# `jax_source` now reads a dotted call at the lazy broadcast node the stable
# rewrites match, as native preparation lowers it, so the module computes the
# complement from the predictor, as the native sampler does
# (`test_logistic_values.jl`). Before, only a scalar program's
# `1 - logistic(a)` was rewritten: the module's log density was -Inf from a
# logit of about 37, and its gradient wrong, where the native ones are finite.

const _JLC_X = [0.3, -1.2, 0.8, 1.5, -0.4]
const _JLC_N = [10, 60, 12, 57, 400]
const _JLC_Y = [3, 30, 0, 57, 1]
const _JLC_PROP = [0.2, 0.7, 0.4, 0.6, 0.3]
const _JLC_POS = [1, 2, 3, 1, 2]

# Each model's first-declared parameter `a` is the intercept of its logit.
const _JLC_CASES = (
    # BRM's emitted beta-binomial: a named predictor and a sampled precision.
    named_predictor = () -> (@rkppl(begin
        a ~ Normal(0, 100); b ~ Normal(0, 1); phi ~ LogNormal(0, 1)
        logit_p = a .+ b .* x
        y .~ BetaBinomial2.(n, logistic.(logit_p), phi)
    end))(; x = _JLC_X, n = _JLC_N) | (; y = _JLC_Y),
    inline_predictor = () -> (@rkppl(begin
        a ~ Normal(0, 100); phi ~ LogNormal(0, 1)
        y .~ BetaBinomial2.(n, logistic.(a .+ 0.3 .* x), phi)
    end))(; x = _JLC_X, n = _JLC_N) | (; y = _JLC_Y),
    # The mean as a value of its own, as BRM emits `p = logistic(eta)`.
    value_mean = () -> (@rkppl(begin
        a ~ Normal(0, 100); phi ~ LogNormal(0, 1)
        eta = a .+ 0.3 .* x
        p = logistic.(eta)
        y .~ BetaBinomial2.(n, p, phi)
    end))(; x = _JLC_X, n = _JLC_N) | (; y = _JLC_Y),
    # A group effect gathered per row in the predictor.
    gathered_effect = () -> (@rkppl(begin
        a ~ Normal(0, 100); phi ~ LogNormal(0, 1)
        z[1:3] .~ Normal.(0, 1)
        y .~ BetaBinomial2.(n, logistic.(a .+ z[pos]), phi)
    end))(; n = _JLC_N, pos = _JLC_POS) | (; y = _JLC_Y),
    # A user-written mean-precision Beta: its mean reaches the shapes under
    # another name.
    written_beta = () -> (@rkppl(begin
        a ~ Normal(0, 100); kappa ~ LogNormal(1, 1)
        mu = logistic.(a .+ x)
        prop .~ Beta.(mu .* kappa, (1 .- mu) .* kappa)
    end))(; x = _JLC_X) | (; prop = _JLC_PROP),
)

# The emitted statement of a complement computed from the mean: a second shape
# written `(1 - mu) * kappa`, or the complement bound beside the mean.
const _JLC_LITERAL = r"\(1 - ppl_mu_\w+\) \* |ppl_complement_\w+ = 1 - "
# Its stable form: the same statement computed from the predictor.
const _JLC_STABLE = r"ppl_(b|complement)_\w+ = [^\n]*(one_minus_of|softplus)"
const _JLC_MEAN = r"ppl_(mu|a|b|complement)_\w+ = "
# The beta-binomial programs take their predictor in link space, whether the
# mean is written in the slot, over a named predictor or as a value of its
# own: the law derives both shapes from the log odds, so no module of theirs
# holds a mean or a complement of one, with the stable rewrites or without.
# The Beta written through its two shapes binds its mean with the complement,
# which the module holds as written until the rewrite.
const _JLC_LINK_SPACE = (:named_predictor, :inline_predictor, :value_mean, :gathered_effect)

@testset "jax_source: a logit mean's complement reads the predictor ($name)" for
        name in keys(_JLC_CASES)
    plan = _JLC_CASES[name]()
    built = build_kernel(plan)
    src = jax_source(built, plan)
    literal = ReactiveKernels._with_simplify(false) do
        jax_source(built, plan)
    end
    # The stable form is the helper's own elementwise code, with no wrapper
    # vectorizing a scalar function; `simplify = false` keeps the written form.
    @test !occursin(_JLC_LITERAL, string(src))
    written = occursin(_JLC_LITERAL, string(literal))
    @test written == !(name in _JLC_LINK_SPACE)
    if written
        @test occursin(_JLC_STABLE, string(src))
    else
        @test !occursin(_JLC_MEAN, string(src))
        @test !occursin(_JLC_MEAN, string(literal))
    end
    @test !occursin("jnp.vectorize(", string(src))
    if !rk_jax_available()
        @info "RK_JAX_PYTHON is not set: JAX parity for $name skipped"
        @test_skip false
    else
        n = built.layout.total
        at(eta) = (u = 0.1 .* randn(Xoshiro(7), n); u[1] = eta; u)
        @test first(String.(coordinate_names(built.layout))) == "a"
        sampler = prepare_sampler(built, plan, at(0.0);
                                  backend = AutoEnzyme(; mode = Enzyme.Reverse))
        g = zeros(n)
        data = jax_raw_data(plan, src)
        # Large predictors of both signs: each written complement, and the
        # mean itself, cancels on one side.
        for eta in (-700.0, -45.0, 45.0, 700.0)
            u = at(eta)
            lp, _ = sampler_value_and_gradient!(sampler, g, u)
            @test isfinite(lp) && all(isfinite, g)
            r = rk_jax_evaluate(src, "log_density", (u, data...); grad = true, prepare = true)
            @test r.value ≈ lp rtol = 1e-11
            @test r.grad ≈ g rtol = 1e-8 atol = 1e-10
        end
        # The written form is the reported failure: no density at +45. A
        # program without one agrees with the native density there, also
        # without the stable rewrites.
        unrewritten = rk_jax_evaluate(literal, "log_density", (at(45.0), data...);
                                      prepare = true).value
        if written
            @test unrewritten == -Inf
        else
            lp, _ = sampler_value_and_gradient!(sampler, g, at(45.0))
            @test unrewritten ≈ lp rtol = 1e-11
        end
    end
end
