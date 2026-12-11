# Translation between Wren models and `@rkppl` programs (the package
# extension loaded with WrenCore and WrenDists). A translation states the same
# joint density at the same parameter values under the same parameter names,
# so every model here is evaluated in both languages at one point. The
# expected programs pin the spelling a translation produces. Nothing here
# samples.
#
# WrenCore and ReactiveKernelsPPL both export `condition`, so the Wren names
# stay inside this module.
module WrenTranslationTests

using ReactiveKernelsPPL
using ReactiveKernelsPPL: from_wren, to_wren, rkppl_source, wren_source, TranslationError
using LogExpFunctions: logistic
using Test
using WrenCore: WrenCore, @wren
using WrenDists: WrenDists
const WD = WrenDists

wren_logjoint(model, values::NamedTuple) =
    WrenCore.logjoint(model, WrenCore.VarNamedTuple(; values...))

# The joint density of a bound program at model-space values: the sampler's
# density on unconstrained coordinates without its log-Jacobian.
function rkppl_logjoint(plan, values::NamedTuple; discrete::NamedTuple = (;))
    built = build_kernel(plan)
    query = prepare_query(built, plan, :sampler)
    u = unconstrain(built.layout, values)
    # Integer values travel beside the real coordinates and have no Jacobian.
    isempty(discrete) && return Base.invokelatest(query, u) - logjac(built.layout, u)
    return Base.invokelatest(query, u, discrete) - logjac(built.layout, u, discrete)
end

# An expression without its source lines, those of macro calls included.
clean(ex) = unline!(Base.remove_linenums!(deepcopy(ex)))
unline!(x) = x
function unline!(ex::Expr)
    ex.head === :macrocall && (ex.args[2] = nothing)
    foreach(unline!, ex.args)
    return ex
end
agrees(a, b) = isapprox(a, b; rtol = 1e-10, atol = 1e-10)

# ── Distribution vocabulary ────────────────────────────────────────────────

# WrenDists prior => the `@rkppl` prior it translates to, and a value in its support.
const PRIORS = [
    :(WD.Normal(0.5, 2.0)) => (:(Normal(0.5, 2.0)), 0.3),
    :(WD.Normal(0.5)) => (:(Normal(0.5, 1.0)), 0.3),
    :(WD.Normal()) => (:(Normal(0.0, 1.0)), 0.3),
    :(WD.LogNormal(0.1, 0.7)) => (:(LogNormal(0.1, 0.7)), 1.3),
    :(WD.Cauchy(-1.0, 2.0)) => (:(Cauchy(-1.0, 2.0)), 0.3),
    :(WD.Laplace(0.3, 1.5)) => (:(Laplace(0.3, 1.5)), -0.4),
    :(WD.Logistic(0.2, 0.9)) => (:(Logistic(0.2, 0.9)), 0.7),
    :(WD.Exponential(2.5)) => (:(Exponential(2.5)), 0.8),
    :(WD.Gamma(2.0, 1.5)) => (:(Gamma(2.0, 1.5)), 2.2),
    :(WD.InverseGamma(3.0, 2.0)) => (:(InverseGamma(3.0, 2.0)), 0.9),
    :(WD.Weibull(1.5, 2.0)) => (:(Weibull(1.5, 2.0)), 1.1),
    :(WD.Beta(2.0, 3.0)) => (:(Beta(2.0, 3.0)), 0.35),
    :(WD.Uniform(-1.0, 3.0)) => (:(Uniform(-1.0, 3.0)), 0.6),
    :(WD.TDist(4.0, 1.0, 2.0)) => (:(StudentT(4.0, 1.0, 2.0)), 0.2),
    :(WD.TDist(4.0)) => (:(StudentT(4.0, 0.0, 1.0)), 0.2),
    :(WD.Flat()) => (:(Flat()), 0.2),
    :(WD.HalfNormal(0.0, 1.5)) => (:(HalfNormal(1.5)), 0.9),
    :(WD.HalfNormal(0.7, 1.5)) => (:(truncated(Normal(0.7, 1.5), 0, Inf)), 0.9),
    :(WD.HalfCauchy(0.0, 2.0)) => (:(HalfCauchy(2.0)), 0.9),
    :(WD.HalfCauchy(0.5, 2.0)) => (:(truncated(Cauchy(0.5, 2.0), 0, Inf)), 0.9),
    :(WD.HalfTDist(3.0, 0.0, 2.0)) => (:(truncated(StudentT(3.0, 0.0, 2.0), 0, Inf)), 0.9),
    :(WD.PositiveFlat()) => (:(restricted(Flat(), 0, Inf)), 0.9),
    :(WD.TruncatedFlat(-1.0, 2.0)) => (:(restricted(Flat(), -1.0, 2.0)), 0.9),
]

for (i, (wren, _)) in enumerate(PRIORS)
    @eval @wren function $(Symbol(:prior_, i))()
        x ~ $wren
        return nothing
    end
end

@testset "prior vocabulary" begin
    for (i, (wren, (rkppl, value))) in enumerate(PRIORS)
        @testset "$wren" begin
            model = getfield(@__MODULE__, Symbol(:prior_, i))()
            @test rkppl_source(model) == Expr(:block, :(x ~ $rkppl))
            reference = wren_logjoint(model, (; x = value))
            @test isfinite(reference)
            @test agrees(rkppl_logjoint(from_wren(model), (; x = value)), reference)
            # Back to Wren, from the translated program.
            @test agrees(wren_logjoint(to_wren(from_wren(model)), (; x = value)), reference)
        end
    end
end

# WrenDists observation law of `theta` => the `@rkppl` law, and observed counts.
const RESPONSES = [
    :(WD.Normal(theta, 1.5)) => (:(Normal(theta, 1.5)), [0.3, -1.2, 2.0]),
    :(WD.Bernoulli(logistic(theta))) => (:(Bernoulli(logistic(theta))), [1, 0, 1]),
    :(WD.BernoulliLogit(theta)) => (:(BernoulliLogit(theta)), [1, 0, 1]),
    :(WD.Binomial(10, logistic(theta))) => (:(Binomial(10, logistic(theta))), [3, 7, 10]),
    :(WD.BinomialLogit(10, theta)) => (:(BinomialLogit(10, theta)), [3, 7, 10]),
    :(WD.Poisson(exp(theta))) => (:(Poisson(exp(theta))), [0, 2, 5]),
    :(WD.PoissonLog(theta)) => (:(PoissonLog(theta)), [0, 2, 5]),
    :(WD.NegativeBinomial(2.5, logistic(theta))) =>
        (:(NegativeBinomial(2.5, logistic(theta))), [0, 2, 5]),
]

for (i, (wren, _)) in enumerate(RESPONSES)
    @eval @wren function $(Symbol(:response_, i))(y)
        theta ~ WD.Normal(0.0, 1.0)
        @observe @iid y ~ $wren
        return nothing
    end
end

@testset "response vocabulary" begin
    for (i, (wren, (rkppl, y))) in enumerate(RESPONSES)
        @testset "$wren" begin
            model = getfield(@__MODULE__, Symbol(:response_, i))(y)
            @test rkppl_source(model) ==
                Expr(:block, :(theta ~ Normal(0.0, 1.0)), :(y .~ $rkppl))
            reference = wren_logjoint(model, (; theta = 0.4))
            @test isfinite(reference)
            plan = from_wren(model)
            @test agrees(rkppl_logjoint(plan, (; theta = 0.4)), reference)
            @test agrees(wren_logjoint(to_wren(plan), (; theta = 0.4)), reference)
        end
    end
end

const X_DATA = [0.1, 0.5, -0.3, 1.2, 0.8]
const Y_DATA = [0.4, 1.1, -0.2, 1.5, 0.3]

# ── Wren models ────────────────────────────────────────────────────────────

# A varying-intercept regression as Wren's PosteriorDB models state one: a
# flat prior on the intercepts, their distribution as an observation, and the
# likelihood as a loop.
@wren function radon(J, county, floor_measure, log_radon)
    @iid alpha ~ WD.Flat() size=J
    beta ~ WD.Normal(0.0, 10.0)
    mu_alpha ~ WD.Normal(0.0, 10.0)
    sigma_alpha ~ WD.HalfNormal(0.0, 1.0)
    sigma_y ~ WD.PositiveFlat()
    @observe sigma_y ~ WD.Normal(0.0, 1.0)
    @observe @iid alpha ~ WD.Normal(mu_alpha, sigma_alpha) size=J
    mu = alpha[county] .+ beta .* floor_measure
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end

const COUNTY = [1, 2, 2, 3, 4, 4, 1]
const FLOOR = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
const LOG_RADON = [0.3, 1.2, -0.4, 0.8, 1.9, 0.1, 0.6]
const RADON_POINT = (; alpha = [0.1, -0.3, 0.5, 0.2], beta = 0.4, mu_alpha = 0.1,
    sigma_alpha = 0.8, sigma_y = 1.1)

@testset "flat priors, repeated draws and an observation loop" begin
    model = radon(4, COUNTY, FLOOR, LOG_RADON)
    @test clean(rkppl_source(model)) == clean(quote
        beta ~ Normal(0.0, 10.0)
        mu_alpha ~ Normal(0.0, 10.0)
        sigma_alpha ~ HalfNormal(1.0)
        sigma_y ~ restricted(Normal(0.0, 1.0), 0, Inf)
        alpha[1:J] .~ Normal(mu_alpha, sigma_alpha)
        mu = alpha[county] .+ beta .* floor_measure
        log_radon .~ Normal.(mu, sigma_y)
    end)
    reference = wren_logjoint(model, RADON_POINT)
    plan = from_wren(model)
    @test plan isa StructuralPlan
    @test agrees(rkppl_logjoint(plan, RADON_POINT), reference)
    @test agrees(rkppl_logjoint(from_wren(model; loops = :plate), RADON_POINT), reference)
    @test agrees(wren_logjoint(to_wren(plan), RADON_POINT), reference)
end

# A loop reads the index through an index array and through arithmetic.
@wren function varying_slopes(x, group, y, G)
    @iid a ~ WD.Normal(0.0, 1.0) size=G
    b ~ WD.Normal(0.0, 1.0)
    sigma ~ WD.Exponential(1.0)
    for i in eachindex(y)
        @observe y[i] ~ WD.Normal(a[group[i]] + b * x[i], sigma)
    end
end

const SLOPES_POINT = (; a = [0.2, -0.1, 0.4], b = 0.7, sigma = 0.9)

@testset "a loop over gathers and arithmetic" begin
    x, group, y = [0.1, 0.5, -0.3, 1.2, 0.8], [1, 3, 2, 3, 1], [0.4, 1.1, -0.2, 1.5, 0.3]
    model = varying_slopes(x, group, y, 3)
    @test clean(rkppl_source(model)) == clean(quote
        a[1:G] .~ Normal(0.0, 1.0)
        b ~ Normal(0.0, 1.0)
        sigma ~ Exponential(1.0)
        y .~ Normal.(a[group] .+ b .* x, sigma)
    end)
    @test clean(rkppl_source(model; loops = :plate)) == clean(quote
        a[1:G] .~ Normal(0.0, 1.0)
        b ~ Normal(0.0, 1.0)
        sigma ~ Exponential(1.0)
        @plate for i in eachindex(y)
            y[i] ~ Normal(a[group[i]] + b * x[i], sigma)
        end
    end)
    reference = wren_logjoint(model, SLOPES_POINT)
    @test agrees(rkppl_logjoint(from_wren(model), SLOPES_POINT), reference)
    @test agrees(rkppl_logjoint(from_wren(model; loops = :plate), SLOPES_POINT), reference)
    @test agrees(wren_logjoint(to_wren(from_wren(model)), SLOPES_POINT), reference)
end

# An array sized by a design matrix, and a tracked quantity.
@wren function design(X, y)
    @iid beta ~ WD.Normal(0.0, 2.0) size=size(X, 2)
    sigma ~ WD.HalfCauchy(0.0, 2.5)
    @track mu = X * beta
    for i in eachindex(y)
        @observe y[i] ~ WD.Normal(mu[i], sigma)
    end
end

@testset "design matrix and tracked value" begin
    X = [1.0 0.2; 1.0 -0.4; 1.0 1.3]
    model = design(X, [0.5, -0.1, 1.9])
    @test clean(rkppl_source(model)) == clean(quote
        beta[axes(X, 2)] .~ Normal(0.0, 2.0)
        sigma ~ HalfCauchy(2.5)
        mu = X * beta
        y .~ Normal.(mu, sigma)
    end)
    point = (; beta = [0.3, -0.6], sigma = 1.2)
    reference = wren_logjoint(model, point)
    @test agrees(rkppl_logjoint(from_wren(model), point), reference)
    @test agrees(wren_logjoint(to_wren(from_wren(model)), point), reference)
end

# A loop counted by an argument is not written as a dotted statement, even
# when the count equals the length of the observed array in these arguments:
# the dotted statement would observe all of `y` whatever `n` is, and the
# translated program has to mean the same for other arguments.
@wren function counted(n, y)
    m ~ WD.Normal()
    for i in 1:n
        @observe y[i] ~ WD.Normal(m, 1.0)
    end
end

@testset "a counted loop keeps its count" begin
    @test clean(rkppl_source(counted(3, [0.5, -0.1, 1.9]))) == clean(quote
        m ~ Normal(0.0, 1.0)
        @plate for i in 1:n
            y[i] ~ Normal(m, 1.0)
        end
    end)
end

# The function forms of a repeated and of an elementwise draw.
@wren function products(x, n)
    s ~ WD.Exponential(1.0)
    z ~ WrenCore.iid(WD.Normal(0.0, s), n)
    w ~ WrenCore.independent(WD.Normal.(x, s))
end

@testset "iid and independent as right-hand sides" begin
    model = products(X_DATA, 2)
    @test clean(rkppl_source(model)) == clean(quote
        s ~ Exponential(1.0)
        z[1:n] .~ Normal(0.0, s)
        w[axes(x, 1)] .~ Normal.(x, s)
    end)
    point = (; s = 0.7, z = [0.2, -0.5], w = [0.0, 0.4, -0.2, 1.0, 0.9])
    @test agrees(rkppl_logjoint(from_wren(model), point), wren_logjoint(model, point))
end

# Conditioning a Wren model observes the variable; without it the same
# statement declares a parameter.
@wren function draws(n)
    x ~ WD.Normal()
    @iid y ~ WD.Normal(x, 2.0) size=n
end

@testset "conditioned values are observations" begin
    @test clean(rkppl_source(draws(3))) == clean(quote
        x ~ Normal(0.0, 1.0)
        y[1:n] .~ Normal(x, 2.0)
    end)
    prior_point = (; x = 0.4, y = [0.3, -0.2, 1.1])
    @test from_wren(draws(3)) isa RKPPLBoundModel
    @test agrees(rkppl_logjoint(from_wren(draws(3)), prior_point),
        wren_logjoint(draws(3), prior_point))
    model = draws(3) | (; y = [0.3, -0.2, 1.1])
    @test clean(rkppl_source(model)) == clean(quote
        x ~ Normal(0.0, 1.0)
        y .~ Normal(x, 2.0)
    end)
    @test agrees(rkppl_logjoint(from_wren(model), (; x = 0.4)), wren_logjoint(model, (; x = 0.4)))
end

# Translating a model again builds on the preparation an earlier translation of
# its `@wren` definition made, as an `@rkppl` model's bindings do: one owner
# per loop spelling and set of conditioned names (`_shared_owner`, decision
# `1pt6ie5`). Each translation still evaluates its own data.
@testset "translations of one definition share their preparation" begin
    # A translation that observes nothing is the binding (`RKPPLBoundModel`).
    owner(x) = x isa ReactiveKernelsPPL.RKPPLBoundModel ? x.model.builds :
        ReactiveKernelsPPL._structural_cache(x).model_builds
    model = radon(4, COUNTY, FLOOR, LOG_RADON)
    first_plan, again = from_wren(model), from_wren(model)
    shared = owner(first_plan)
    @test shared isa ReactiveKernelsPPL._ModelBuilds
    @test owner(again) === shared
    reference = wren_logjoint(model, RADON_POINT)
    @test agrees(rkppl_logjoint(first_plan, RADON_POINT), reference)
    entry = shared.entry
    @test entry !== nothing
    @test agrees(rkppl_logjoint(again, RADON_POINT), reference)
    @test shared.entry === entry   # the second build replayed the first
    # Other data of the same definition: the same owner, its own density.
    other = radon(4, COUNTY, FLOOR, LOG_RADON .+ 0.5)
    @test owner(from_wren(other)) === shared
    @test agrees(rkppl_logjoint(from_wren(other), RADON_POINT),
        wren_logjoint(other, RADON_POINT))
    @test shared.entry === entry
    # Another loop spelling and another set of observations: other owners.
    @test owner(from_wren(model; loops = :plate)) !== shared
    prior, observed = draws(3), draws(3) | (; y = [0.3, -0.2, 1.1])
    @test owner(from_wren(prior)) !== owner(from_wren(observed))
    @test owner(from_wren(draws(5))) === owner(from_wren(prior))
    @test agrees(rkppl_logjoint(from_wren(observed), (; x = 0.4)),
        wren_logjoint(observed, (; x = 0.4)))
    five = (; x = 0.4, y = [0.3, -0.2, 1.1, 0.0, 2.0])
    @test agrees(rkppl_logjoint(from_wren(draws(3)), (; x = 0.4, y = five.y[1:3])),
        wren_logjoint(draws(3), (; x = 0.4, y = five.y[1:3])))
    @test agrees(rkppl_logjoint(from_wren(draws(5)), five), wren_logjoint(draws(5), five))
end

# A loop with a cell local stays a loop.
@wren function cell_local(x, y)
    a ~ WD.Normal(0.0, 1.0)
    sigma ~ WD.Exponential(1.0)
    for i in eachindex(y)
        m = a * x[i]^2
        @observe y[i] ~ WD.Normal(m, sigma)
    end
end

@testset "a loop with a cell local is a plate" begin
    x, y = [0.5, 1.0, 1.5], [0.2, 0.9, 2.5]
    model = cell_local(x, y)
    @test clean(rkppl_source(model)) == clean(quote
        a ~ Normal(0.0, 1.0)
        sigma ~ Exponential(1.0)
        @plate for i in eachindex(y)
            m = a * x[i] ^ 2
            y[i] ~ Normal(m, sigma)
        end
    end)
    point = (; a = 0.8, sigma = 0.7)
    @test agrees(rkppl_logjoint(from_wren(model), point), wren_logjoint(model, point))
end

@wren function refused_branch(y, flag)
    x ~ WD.Normal()
    if flag
        @observe y ~ WD.Normal(x)
    end
end
@wren function refused_return()
    x ~ WD.Normal()
    return x^2
end
@wren function refused_two_densities()
    x ~ WD.Normal()
    @observe x ~ WD.Normal(1.0, 2.0)
end
@wren function refused_own_size(x)
    @iid x ~ WD.Normal()
end
@wren function refused_multivariate()
    p ~ WD.Dirichlet([1.0, 2.0])
end
@wren function refused_missing(y)
    x ~ WD.Normal()
    @observe @iid y ~ WD.Normal(x, 1.0)
end

# The announcement post's model shape: a destructured size, repeated draws
# over two axes, definitions over matrices, and a class observed per column.
softmax_columns(logits) = exp.(logits .- log.(sum(exp, logits; dims = 1)))

@wren function multinomial(X, y, C)
    N, D = size(X)
    @iid W ~ WD.Normal() size=(C-1, D)
    @iid b ~ WD.Normal() size=(C-1)
    nonref_logits = W * X' .+ b
    ref_logits = zeros(eltype(nonref_logits), 1, N)
    logits = vcat(ref_logits, nonref_logits)
    probabilities = softmax_columns(logits)
    for i in eachindex(y)
        y[i] ~ WD.Categorical(probabilities[:, i])
    end
end

@testset "destructuring, two-axis draws and a class per column" begin
    X = [0.2 -0.4; 1.1 0.3; -0.7 0.9; 0.5 0.5]
    classes = [1, 3, 2, 3]
    model = multinomial(X, classes, 3) | (; y = classes)
    @test clean(rkppl_source(model)) == clean(quote
        (N, D) = size(X)
        W[1:C - 1, 1:D] .~ Normal(0.0, 1.0)
        b[1:C - 1] .~ Normal(0.0, 1.0)
        nonref_logits = W * X' .+ b
        ref_logits = zeros(eltype(nonref_logits), 1, N)
        logits = vcat(ref_logits, nonref_logits)
        probabilities = softmax_columns(logits)
        @plate for i in eachindex(y)
            y[i] ~ Categorical(probabilities[:, i])
        end
    end)
    point = (; W = [0.3 -0.2; 0.1 0.4], b = [0.2, -0.1])
    reference = wren_logjoint(model, point)
    @test isfinite(reference)
    @test agrees(rkppl_logjoint(from_wren(model), point), reference)
end

# One class probability vector shared by every observation.
@wren function shared_classes(y, p)
    a ~ WD.Normal()
    @observe @iid y ~ WD.Categorical(p)
end

# `Categorical(p)` is one distribution over a whole vector, so it is written
# undotted for both data probabilities and a sampled simplex.
@testset "a shared class probability vector stays undotted" begin
    model = shared_classes([1, 3, 2, 3], [0.2, 0.3, 0.5])
    @test clean(rkppl_source(model)) == clean(quote
        a ~ Normal(0.0, 1.0)
        y .~ Categorical(p)
    end)
    for y in ([1, 3, 2, 3], Int[])
        observed = shared_classes(y, [0.2, 0.3, 0.5])
        @test agrees(rkppl_logjoint(from_wren(observed), (; a = 0.4)),
            wren_logjoint(observed, (; a = 0.4)))
    end
end

# Latent integers of finite support are latent state in both languages.
@wren function counts(n, y)
    p ~ WD.Beta(2.0, 3.0)
    k ~ WD.Binomial(n, p)
    flag ~ WD.BernoulliLogit(0.4)
    @observe @iid y ~ WD.Normal(k + flag, 1.0)
end

@testset "latent integers of finite support" begin
    model = counts(5, [1.2, 2.1])
    @test clean(rkppl_source(model)) == clean(quote
        p ~ Beta(2.0, 3.0)
        k ~ Binomial(n, p)
        flag ~ Bernoulli(logistic(0.4))
        y .~ Normal(k + flag, 1.0)
    end)
    point = (; p = 0.4, k = 2, flag = 1)
    reference = wren_logjoint(model, point)
    @test isfinite(reference)
    plan = from_wren(model)
    @test agrees(rkppl_logjoint(plan, point; discrete = (; k = 2, flag = 1)), reference)
    @test agrees(wren_logjoint(to_wren(plan), point), reference)
end

@testset "statements without an @rkppl counterpart are refused" begin
    for model in (refused_branch(1.0, true), refused_return(),
            refused_two_densities(), refused_own_size(zeros(3)), refused_multivariate(),
            refused_missing([0.1, missing, 0.3]))
        @test_throws TranslationError rkppl_source(model)
        @test_throws TranslationError from_wren(model)
    end
    message = sprint(showerror, try rkppl_source(refused_two_densities()) catch e; e end)
    @test occursin("x", message) && occursin("one density per parameter", message)
    # Wren evaluates a density at a missing entry it observes, which is not defined.
    message = sprint(showerror, try rkppl_source(refused_missing([0.1, missing])) catch e; e end)
    @test occursin("if !ismissing(y[i])", message)
end

# Unobserved counts are latent integer state in both languages, whatever
# their support.
@wren function latent_counts(x, y)
    lam ~ WD.Gamma(2.0, 1.0)
    k ~ WD.Poisson(lam)
    j ~ WD.PoissonLog(0.3)
    m ~ WD.NegativeBinomial(2.5, 0.4)
    @iid c ~ WD.Poisson(lam) size=length(x)
    @observe @iid y ~ WD.Normal(k + j + m, 1.0)
    for i in eachindex(x)
        @observe x[i] ~ WD.Normal(c[i], 1.0)
    end
end

@testset "latent counts of unbounded support" begin
    model = latent_counts([0.8, 2.3, 1.1], [6.2, 7.0])
    @test clean(rkppl_source(model)) == clean(quote
        lam ~ Gamma(2.0, 1.0)
        k ~ Poisson(lam)
        j ~ Poisson(exp(0.3))
        m ~ NegativeBinomial(2.5, 0.4)
        c[axes(x, 1)] .~ Poisson(lam)
        y .~ Normal(k + j + m, 1.0)
        x .~ Normal.(c, 1.0)
    end)
    plan = from_wren(model)
    for counts in ((; k = 3, j = 1, m = 2, c = [1, 2, 1]), (; k = 0, j = 4, m = 9, c = [0, 0, 5]))
        point = (; lam = 1.7, counts...)
        reference = wren_logjoint(model, point)
        @test isfinite(reference)
        @test agrees(rkppl_logjoint(plan, point; discrete = counts), reference)
        @test agrees(wren_logjoint(to_wren(plan), point), reference)
    end
    @test clean(wren_source(plan; name = :latent_counts)) == clean(:(@wren function latent_counts(x, y)
        lam ~ WrenDists.Gamma(2.0, 1.0)
        k ~ WrenDists.Poisson(lam)
        j ~ WrenDists.PoissonLog(0.3)
        m ~ WrenDists.NegativeBinomial(2.5, 0.4)
        @iid c ~ WrenDists.Poisson(lam) size = size(x, 1)
        @observe @iid y ~ WrenDists.Normal(k + j + m, 1.0)
        @batch for i in eachindex(x)
            @observe x[i] ~ WrenDists.Normal(c[i], 1.0)
        end
        return nothing
    end))
end

# WrenDists' Geometric (0.1.5) counts the failures before the first success.
if isdefined(WD, :Geometric)
    @wren function geometric_counts(y)
        q ~ WD.Beta(2.0, 2.0)
        g ~ WD.Geometric(q)
        @observe @iid y ~ WD.Geometric(q)
    end
    @testset "a Geometric count is a NegativeBinomial with one success" begin
        model = geometric_counts([0, 2, 1])
        @test clean(rkppl_source(model)) == clean(quote
            q ~ Beta(2.0, 2.0)
            g ~ NegativeBinomial(1, q)
            y .~ NegativeBinomial(1, q)
        end)
        point = (; q = 0.35, g = 3)
        reference = wren_logjoint(model, point)
        @test isfinite(reference)
        @test agrees(rkppl_logjoint(from_wren(model), point; discrete = (; g = 3)), reference)
    end
end

# A Wren model observes the present entries of an array that holds `missing`
# under `if !ismissing(y[i])`; an `@rkppl` observation skips missing entries.
@wren function present_entries(x, y)
    a ~ WD.Normal()
    s ~ WD.HalfNormal(0.0, 1.0)
    for i in eachindex(y)
        if !ismissing(y[i])
            @observe y[i] ~ WD.Normal(a + x[i], s)
        end
    end
end

# Classes under a `Categorical` of given probabilities, shared and per column.
# WrenDists has no `Dirichlet`, so no sampled simplex translates.
@wren function present_classes(p, P, y, w)
    a ~ WD.Normal()
    for i in eachindex(y)
        if !ismissing(y[i])
            @observe y[i] ~ WD.Categorical(p)
        end
    end
    for i in eachindex(w)
        if !ismissing(w[i])
            @observe w[i] ~ WD.Categorical(P[:, i])
        end
    end
end

# A plan, a binding, or a model whose conditioned values bind it.
bound(plan::ReactiveKernelsPPL.StructuralPlan) = plan
bound(model::ReactiveKernelsPPL.RKPPLModel) = bound(model())
bound(binding) = bind_data(binding)
# The standard normal log density, an independent reference.
logpdf_normal(x) = -(x^2 + log(2pi)) / 2

@testset "observations with missing entries" begin
    x = [0.2, -0.4, 1.1, 0.5]
    point = (; a = 0.3, s = 0.8)
    for y in ([0.1, missing, 1.5, missing], [0.1, -0.2, 1.5, 0.4],
            Union{Missing,Float64}[0.1, -0.2, 1.5, 0.4], Union{Missing,Float64}[missing, missing, missing, missing])
        model = present_entries(x, y)
        @test clean(rkppl_source(model)) == clean(quote
            a ~ Normal(0.0, 1.0)
            s ~ HalfNormal(1.0)
            y .~ Normal.(a .+ x, s)
        end)
        reference = wren_logjoint(model, point)
        plan = from_wren(model)
        @test agrees(rkppl_logjoint(plan, point), reference)
        # Back to Wren: the same skipped entries.
        @test agrees(wren_logjoint(to_wren(plan), point), reference)
    end
    # Towards Wren, each observation of an array whose type admits `missing`
    # reads its entries in a loop over the present ones.
    shared = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal(a, 1.0)
    end
    per_entry = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .+ x, 1.0)
    end
    looped = @rkppl begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            m = a + x[i]
            y[i] ~ Normal(m, 1.0)
        end
    end
    y = [0.1, missing, 1.5, missing]
    @test clean(wren_source(shared() | (; y); name = :shared)) == clean(:(@wren function shared(y)
        a ~ WrenDists.Normal(0, 1)
        for i in eachindex(y)
            if !(ismissing(y[i]))
                @observe y[i] ~ WrenDists.Normal(a, 1.0)
            end
        end
        return nothing
    end))
    @test clean(wren_source(per_entry(; x) | (; y); name = :per_entry)) ==
        clean(:(@wren function per_entry(x, y)
            a ~ WrenDists.Normal(0, 1)
            y_μ = a .+ x
            for i in eachindex(y)
                if !(ismissing(y[i]))
                    @observe y[i] ~ WrenDists.Normal(y_μ[i], 1.0)
                end
            end
            return nothing
        end))
    @test clean(wren_source(looped(; x) | (; y); name = :looped)) ==
        clean(:(@wren function looped(y, x)
            a ~ WrenDists.Normal(0, 1)
            for i in eachindex(y)
                m = a + x[i]
                if !(ismissing(y[i]))
                    @observe y[i] ~ WrenDists.Normal(m, 1.0)
                end
            end
            return nothing
        end))
    for (plan, point) in ((shared() | (; y), (; a = 0.3)), (per_entry(; x) | (; y), (; a = 0.3)),
            (looped(; x) | (; y), (; a = 0.3)), (condition(shared; y), (; a = 0.3)))
        reference = rkppl_logjoint(bound(plan), point)
        @test isfinite(reference)
        @test agrees(wren_logjoint(to_wren(plan), point), reference)
    end
    # Classes under a `Categorical` of given probabilities skip their missing
    # entries in both languages.
    p = [0.2, 0.3, 0.5]
    P = [0.1 0.6 0.3 0.25; 0.7 0.2 0.3 0.25; 0.2 0.2 0.4 0.5]
    for (y, w) in ((Union{Missing,Int}[1, missing, 3, missing], Union{Missing,Int}[missing, 2, 3, missing]),
            ([1, 2, 3, 2], [3, 1, 2, 1]),
            (Union{Missing,Int}[1, 2, 3, 2], Union{Missing,Int}[3, 1, 2, 1]),
            (Union{Missing,Int}[missing, missing], fill(missing, 4)))
        model = present_classes(p, P, y, w)
        @test clean(rkppl_source(model)) == clean(quote
            a ~ Normal(0.0, 1.0)
            y .~ Categorical(p)
            @plate for i in eachindex(w)
                w[i] ~ Categorical(P[:, i])
            end
        end)
        reference = wren_logjoint(model, (; a = 0.3))
        @test agrees(reference, logpdf_normal(0.3) +
            sum((log(p[y[i]]) for i in eachindex(y) if !ismissing(y[i])); init = 0.0) +
            sum((log(P[w[i], i]) for i in eachindex(w) if !ismissing(w[i])); init = 0.0))
        plan = from_wren(model)
        @test agrees(rkppl_logjoint(plan, (; a = 0.3)), reference)
        @test agrees(wren_logjoint(to_wren(plan), (; a = 0.3)), reference)
    end
    classes = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Categorical(p)
    end
    looped_classes = @rkppl begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ Categorical(P[:, i])
        end
    end
    y = Union{Missing,Int}[1, missing, 3, missing]
    @test clean(wren_source(classes(; p) | (; y); name = :classes)) == clean(:(@wren function classes(y, p)
        a ~ WrenDists.Normal(0, 1)
        for i in eachindex(y)
            if !(ismissing(y[i]))
                @observe y[i] ~ WrenDists.Categorical(p)
            end
        end
        return nothing
    end))
    @test clean(wren_source(looped_classes(; P) | (; y); name = :looped_classes)) ==
        clean(:(@wren function looped_classes(y, P)
            a ~ WrenDists.Normal(0, 1)
            for i in eachindex(y)
                if !(ismissing(y[i]))
                    @observe y[i] ~ WrenDists.Categorical(P[:, i])
                end
            end
            return nothing
        end))
    for plan in (classes(; p) | (; y), looped_classes(; P) | (; y), condition(classes; p, y))
        reference = rkppl_logjoint(bound(plan), (; a = 0.3))
        @test isfinite(reference)
        @test agrees(wren_logjoint(to_wren(plan), (; a = 0.3)), reference)
    end
end

# ── `@rkppl` programs ──────────────────────────────────────────────────────

@testset "a regression program" begin
    program = @rkppl begin
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        sigma ~ Exponential(1.0)
        mu = a .+ b .* x
        y .~ Normal.(mu, sigma)
    end
    plan = program(; x = X_DATA) | (; y = Y_DATA)
    @test clean(wren_source(plan)) == clean(:(@wren function model(x, y)
        a ~ WrenDists.Normal(0, 5)
        b ~ WrenDists.Normal(0, 2)
        sigma ~ WrenDists.Exponential(1.0)
        mu = a .+ b .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ WrenDists.Normal(mu[i], sigma)
        end
        return nothing
    end))
    @test wren_source(plan; name = :regression, dists = nothing).args[3].args[1] ==
        :(regression(x, y))
    point = (; a = 0.3, b = 0.9, sigma = 0.8)
    reference = rkppl_logjoint(plan, point)
    model = to_wren(plan)
    @test model isa WrenCore.Model
    @test agrees(wren_logjoint(model, point), reference)
    # The Wren model translates back to a program with the same density.
    @test agrees(rkppl_logjoint(from_wren(model), point), reference)
end

@testset "declared arrays, links and restricted priors" begin
    program = @rkppl begin
        mu ~ Normal(0, 5)
        tau ~ restricted(Normal(0, 2), 0, Inf)
        scale ~ HalfNormal(1.5)
        theta[axes(y, 1)] .~ Normal.(mu, tau)
        shift[1:K] .~ Normal.(center, scale)
        eta = theta .+ shift[group]
        y .~ Poisson.(exp.(eta))
        k .~ Binomial.(trials, logistic.(theta))
    end
    y, k, trials = [0, 3, 1, 7], [1, 4, 0, 9], [5, 6, 3, 9]
    data = (; K = 2, center = [-0.5, 0.5], group = [1, 2, 2, 1], trials)
    plan = program(; data...) | (; y, k)
    @test clean(wren_source(plan; dists = :WD)) == clean(:(@wren function model(y, center, group, k, trials)
        mu ~ WD.Normal(0, 5)
        tau ~ WD.PositiveFlat()
        @observe tau ~ WD.Normal(0, 2)
        scale ~ WD.HalfNormal(0.0, 1.5)
        @iid theta ~ WD.Normal(mu, tau) size=size(y, 1)
        shift ~ WrenCore.independent(WD.Normal.(center, scale))
        eta = theta .+ shift[group]
        @batch for i in eachindex(y)
            @observe y[i] ~ WD.PoissonLog(eta[i])
        end
        @batch for i2 in eachindex(k)
            @observe k[i2] ~ WD.BinomialLogit(trials[i2], theta[i2])
        end
        return nothing
    end))
    point = (; mu = 0.2, tau = 0.7, scale = 1.1, theta = [0.1, 0.8, -0.2, 1.4], shift = [0.3, -0.4])
    reference = rkppl_logjoint(plan, point)
    model = to_wren(plan)
    @test agrees(wren_logjoint(model, point), reference)
    # Every statement `to_wren` writes translates back.
    @test clean(rkppl_source(model)) == clean(quote
        mu ~ Normal(0, 5)
        tau ~ restricted(Normal(0, 2), 0, Inf)
        scale ~ HalfNormal(1.5)
        theta[axes(y, 1)] .~ Normal(mu, tau)
        shift[axes(center, 1)] .~ Normal.(center, scale)
        eta = theta .+ shift[group]
        y .~ PoissonLog.(eta)
        k .~ BinomialLogit.(trials, theta)
    end)
    @test agrees(rkppl_logjoint(from_wren(model), point), reference)
end

@testset "an inline vector argument is named before its loop" begin
    program = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ b .* x, 2 * sigma)
        k .~ Poisson.(exp.(a .+ x))
    end
    plan = program(; x = X_DATA) | (; y = Y_DATA, k = [0, 2, 1, 4, 3])
    @test clean(wren_source(plan; dists = :WD)) == clean(:(@wren function model(x, y, k)
        a ~ WD.Normal(0, 1)
        b ~ WD.Normal(0, 1)
        sigma ~ WD.Exponential(1.0)
        y_μ = a .+ b .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ WD.Normal(y_μ[i], 2 * sigma)
        end
        k_logλ = a .+ x
        @batch for i2 in eachindex(k)
            @observe k[i2] ~ WD.PoissonLog(k_logλ[i2])
        end
        return nothing
    end))
    point = (; a = 0.3, b = 0.9, sigma = 0.8)
    @test agrees(wren_logjoint(to_wren(plan), point), rkppl_logjoint(plan, point))
end

# A program spells its link functions by name; its module need not bind them.
module Unlinked
using ReactiveKernelsPPL
const PROGRAM = @rkppl begin
    a ~ Normal(0, 1)
    p = logistic.(a .+ x)
    y .~ Bernoulli.(p)
end
end

@testset "link names without a binding in the program's module" begin
    @test !isdefined(Unlinked, :logistic)
    plan = Unlinked.PROGRAM(; x = X_DATA) | (; y = [1, 0, 0, 1, 1])
    @test agrees(wren_logjoint(to_wren(plan), (; a = 0.2)), rkppl_logjoint(plan, (; a = 0.2)))
end

@testset "a plate of observations, and each kind of input" begin
    program = @rkppl begin
        a ~ Normal(0, 1)
        sigma ~ HalfCauchy(2.0)
        @plate for n in eachindex(y)
            m = a * x[n]
            y[n] ~ Normal(m, sigma)
        end
    end
    point = (; a = 0.6, sigma = 1.3)
    plan = program(; x = X_DATA) | (; y = Y_DATA)
    reference = rkppl_logjoint(plan, point)
    @test agrees(wren_logjoint(to_wren(plan), point), reference)
    # A captured model that carries its own observations.
    captured = condition(@rkppl(begin
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1.3)
    end); y = Y_DATA)
    @test captured isa RKPPLModel
    @test agrees(wren_logjoint(to_wren(captured), (; a = 0.6)), rkppl_logjoint(captured(), (; a = 0.6)))
    # A binding with nothing observed states the prior of every declaration.
    prior_only = @rkppl begin
        a ~ Normal(0, 1)
        z[1:n] .~ Normal.(a, 2.0)
    end
    binding = prior_only(; n = 3)
    prior_point = (; a = 0.6, z = [0.1, -0.5, 1.0])
    @test agrees(wren_logjoint(to_wren(binding), prior_point), rkppl_logjoint(binding, prior_point))
end

@testset "statements without a Wren counterpart are refused" begin
    truncated_prior = @rkppl begin
        s ~ truncated(Normal(0, 1), -1, 2)
        y .~ Normal.(0.0, 1.0)
    end
    @test_throws TranslationError wren_source(truncated_prior | (; y = [0.1, 0.2, 0.3]))
    # WrenDists' distributions of vectors are `MvNormalScale`, `Dirichlet` and
    # `Multinomial`: a correlation factor has no Wren distribution to draw from.
    correlation = @rkppl begin
        L ~ LKJCholesky(3, 2.0)
    end
    message = sprint(showerror, try wren_source(correlation) catch e; e end)
    @test occursin("WrenDists has no `LKJCholesky`", message)
    # An undotted constructor is one distribution of numbers. With an array
    # argument it is not a distribution, whatever the program's lowering makes
    # of it, and the message names the dotted spelling.
    per_element = @rkppl begin
        x[1:3] .~ Normal(m, 1.0)
    end
    @test_throws TranslationError wren_source(per_element(; m = [0.0, 1.0, 2.0]))
    message = sprint(showerror, try wren_source(per_element(; m = [0.0, 1.0, 2.0])) catch e; e end)
    @test occursin("one distribution", message) && occursin("Normal.(", message)
    @test clean(wren_source(per_element(; m = 0.5); name = :shared_mean)) ==
        clean(:(@wren function shared_mean(m)
            @iid x ~ WrenDists.Normal(m, 1.0) size = 3
            return nothing
        end))
    # A matrix observed under matrix arguments is one statement in Wren, which
    # evaluates a density at every entry: its missing entries are refused.
    whole = @rkppl begin
        a ~ Normal(0, 1)
        Y .~ Normal.(M .+ a, 1.0)
    end
    M = [1.0 0.0; 0.0 1.0]
    @test occursin("independent", string(wren_source(whole(; M) | (; Y = [0.1 0.2; 0.3 0.4]))))
    message = sprint(showerror, try
        wren_source(whole(; M) | (; Y = [0.1 missing; 0.3 0.4]))
    catch e
        e
    end)
    @test occursin("missing entries", message) && occursin("entry by entry", message)
end

end # module WrenTranslationTests
