# The structure read-out of a JAX module (todo 0okub65, decision 103ymqi):
# `jax_source(built, plan; structure = true)`'s `STRUCTURE`,
# `observation_reads(prepared)` and `structure_values`. The reads are checked
# against the Jacobian of each role value in the packed coordinates (its
# nonzero pattern is what each observation reads, and its entries are the data
# weights), the values against the native program, and the module without
# `structure` is left unchanged. Every observed statement is listed, and its
# roles read every parameter its densities depend on (snag
# `structure-read-o-a4c97b5f`): the native pointwise densities are perturbed
# one parameter at a time. jax_structure.py evaluates the modules.
module JAXStructureTests

using Test, ReactiveKernels, ReactiveKernelsPPL
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
include("jax_ppl_data.jl")

# Two crossed groupings.
const CROSSED = @rkppl begin
    mu_a ~ Normal(0, 1)
    mu_b ~ Normal(0, 1)
    sigma_a ~ HalfNormal(1)
    sigma_b ~ HalfNormal(1)
    sigma_y ~ HalfNormal(1)
    a[1:A] .~ Normal.(10 * mu_a, sigma_a)
    b[1:B] .~ Normal.(10 * mu_b, sigma_b)
    y_hat = a[ga] .+ b[gb]
    y .~ Normal.(y_hat, sigma_y)
end
crossed(n = 20) = CROSSED(; A = 4, B = 3, ga = [mod1(3i, 4) for i in 1:n], gb = [mod1(i, 3) for i in 1:n]) |
    (; y = sin.(1:n))

# An effect written noncentered, and a covariate.
const NONCENTERED = @rkppl begin
    z[1:J] .~ Normal.(0, 1)
    beta ~ Normal(0, 10)
    mu_a ~ Normal(0, 10)
    sigma_a ~ HalfNormal(1)
    sigma_y ~ HalfNormal(1)
    a = mu_a .+ sigma_a .* z
    mu = a[g] .+ x .* beta
    y .~ Normal.(mu, sigma_y)
end
noncentered(n = 30) = NONCENTERED(; J = 5, g = [mod1(2i, 5) for i in 1:n], x = cos.(1:n)) |
    (; y = sin.(1:n))

# Elements of one coefficient array, each beside its covariate.
const ELEMENTS = @rkppl begin
    mu_a ~ Normal(0, 10)
    sigma_a ~ HalfNormal(1)
    sigma_y ~ HalfNormal(1)
    a[1:J] .~ Normal.(mu_a, sigma_a)
    beta[1:2] .~ Normal.(0, 10)
    mu = a[g] .+ beta[1] .* x1 .+ beta[2] .* x2
    y .~ Normal.(mu, sigma_y)
end
elements(n = 30) = ELEMENTS(; J = 5, g = [mod1(3i, 5) for i in 1:n], x1 = cos.(1:n), x2 = sin.(2:n+1)) |
    (; y = sin.(1:n))

# An effect of the observations' own length with a data scale.
const OWN_LENGTH = @rkppl begin
    mu ~ Normal(0, 5)
    tau ~ HalfCauchy(5)
    theta[axes(y, 1)] .~ Normal.(mu, tau)
    y .~ Normal.(theta, se)
end
own_length(n = 8) = OWN_LENGTH(; se = 0.5 .+ 0.1 .* (1:n)) | (; y = sin.(1:n))

# A binomial logit predictor with an effect centred about its mean.
const MEAN_CENTERED = @rkppl begin
    alpha0 ~ Normal(0, 1)
    alpha1 ~ Normal(0, 1)
    alpha12 ~ Normal(0, 1)
    alpha2 ~ Normal(0, 1)
    sigma ~ HalfCauchy(1)
    c[axes(k, 1)] .~ Normal.(0, sigma)
    b = c .- sum(c) ./ length(c)
    eta = alpha0 .+ alpha1 .* x1 .+ alpha2 .* x2 .+ alpha12 .* (x1 .* x2) .+ b
    k .~ BinomialLogit.(trials, eta)
end
mean_centered(n = 6) = MEAN_CENTERED(; trials = fill(10, n), x1 = cos.(1:n), x2 = sin.(1:n)) |
    (; k = [mod(3i, 11) for i in 1:n])

# An intercept and a slope per unit.
const SLOPES = @rkppl begin
    mu_alpha ~ Normal(0, 100)
    mu_beta ~ Normal(0, 100)
    sigma_y ~ HalfNormal(1)
    sigma_alpha ~ HalfNormal(1)
    sigma_beta ~ HalfNormal(1)
    alpha[1:U] .~ Normal.(mu_alpha, sigma_alpha)
    beta[1:U] .~ Normal.(mu_beta, sigma_beta)
    mu = alpha[unit] .+ beta[unit] .* (x .- xbar)
    y .~ Normal.(mu, sigma_y)
end
slopes(n = 12) = SLOPES(; U = 3, unit = [mod1(i, 3) for i in 1:n], x = cos.(1:n), xbar = 0.3) |
    (; y = sin.(1:n))

# Two observed statements: a count with a log rate, and a second statement
# observing the per-observation effects.
const TWO_STATEMENTS = @rkppl begin
    alpha ~ Uniform(-20, 20)
    beta1 ~ Uniform(-10, 10)
    sigma ~ Uniform(0, 5)
    eps[axes(counts, 1)] .~ Flat()
    log_lambda = alpha .+ beta1 .* t .+ eps
    counts .~ Poisson.(exp.(log_lambda))
    zeros_obs .~ Normal.(eps, sigma)
end
two_statements(n = 7) = TWO_STATEMENTS(; t = cos.(1:n)) | (; counts = [mod(i, 4) for i in 1:n], zeros_obs = zeros(n))

# A saturating curve of two parameters times a positive effect per group, and
# a noise scale computed from a parameter and a data column.
const CURVE = @rkppl begin
    shape ~ LogNormal(0, 0.5)
    rate ~ LogNormal(0, 0.5)
    mu_level ~ Normal(0, 0.5)
    sd_level ~ LogNormal(0, 0.5)
    level[1:G] .~ LogNormal.(mu_level, sd_level)
    noise ~ LogNormal(0, 0.7)
    t = times[t_index]
    curve = 1 .- exp.(-((t ./ rate) .^ shape))
    mean_y = level[g] .* exposure[g] .* curve
    y .~ Normal.(mean_y, noise .* exposure[g])
end
curve(n = 9) = CURVE(; G = 3, g = [mod1(i, 3) for i in 1:n], t_index = [mod1(cld(i, 3), 3) for i in 1:n],
    times = [0.5, 1.0, 1.5], exposure = [1.0, 2.0, 3.0]) | (; y = 0.1 .* (1:n))

# A level per subject gathered per visit, beside an effect per visit.
const TWO_LEVEL = @rkppl begin
    a0 ~ Normal(0, 100)
    alpha_base ~ Normal(0, 100)
    alpha_visit ~ Normal(0, 100)
    var_s ~ InverseGamma(2, 1)
    var_v ~ InverseGamma(2, 1)
    sd_s = sqrt(var_s)
    sd_v = sqrt(var_v)
    b_s[1:S] .~ Normal.(0, sd_s)
    b_v[1:V] .~ Normal.(0, sd_v)
    level = a0 .+ alpha_base .* base .+ b_s
    eta = level[subject] .+ alpha_visit .* indicator[visit] .+ b_v
    y .~ PoissonLog.(eta)
end
two_level(S = 3) = TWO_LEVEL(; S, V = 4S, base = cos.(1:S), indicator = [0.0, 0.0, 0.0, 1.0],
    subject = repeat(1:S; inner = 4), visit = repeat(1:4, S)) | (; y = [mod(i, 5) for i in 1:4S])

# A design matrix.
const DESIGN = @rkppl begin
    beta[1:K] .~ Normal.(0, 1)
    sigma ~ HalfNormal(1)
    mu = X * beta
    y .~ Normal.(mu, sigma)
end
design(n = 10) = DESIGN(; K = 3, X = [sin(i + 2j) for i in 1:n, j in 1:3]) | (; y = cos.(1:n))

# A caller-owned law: the density is the caller's function of the observation
# and the law's arguments.
owned_lpdf(y, mu, sigma) = -log(sigma) - (y - mu)^2 / (2 * sigma^2)
const OWNED_LAW = @rkppl begin
    mu_a ~ Normal(0, 1)
    beta ~ Normal(0, 1)
    sigma_y ~ HalfNormal(1)
    a[1:J] .~ Normal.(mu_a, 1)
    y .~ LogDensity.(owned_lpdf, a[g] .+ x .* beta, sigma_y)
end
owned_law(n = 12) = OWNED_LAW(; J = 3, g = [mod1(2i, 3) for i in 1:n], x = cos.(1:n)) |
    (; y = sin.(1:n))

# The same law, one observation per `@plate` cell.
const OWNED_PLATE = @rkppl begin
    mu_a ~ Normal(0, 1)
    sigma_y ~ HalfNormal(1)
    a[1:J] .~ Normal.(mu_a, 1)
    @plate for i in eachindex(y)
        y[i] ~ LogDensity(owned_lpdf, a[g[i]], sigma_y)
    end
end
owned_plate(n = 9) = OWNED_PLATE(; J = 3, g = [mod1(2i, 3) for i in 1:n]) | (; y = sin.(1:n))

# One law scoring the whole observed vector, beside a declaration given an
# observed value.
owned_whole_lpdf(y, mu) = -sum(abs2, y .- mu) / 2
const OWNED_WHOLE = @rkppl begin
    mu_a ~ Normal(0, 1)
    a[1:J] .~ Normal.(mu_a, 1)
    level ~ Normal(mu_a, 1)
    y ~ LogDensity(owned_whole_lpdf, a)
end
owned_whole() = OWNED_WHOLE(; J = 4) | (; y = sin.(1:4), level = 0.3)

# A built-in family reading a parameter that feeds none of its roles: the
# zero-inflation probability.
const ZERO_INFLATED = @rkppl begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 2)
    zi ~ Beta(2, 2)
    eta = a .+ b .* x
    y .~ ZeroInflatedPoisson.(exp.(eta), zi)
end
zero_inflated(n = 8) = ZERO_INFLATED(; x = cos.(1:n)) | (; y = [mod(3i, 4) for i in 1:n])

# Each case: its plan builder and, per (statement, role, array), the forms of
# its read terms, with each `index` term's weight kind.
const CASES = (
    crossed = (crossed, Dict(("y", "location", "a") => ["index data"],
                             ("y", "location", "b") => ["index data"],
                             ("y", "scale", "sigma_y") => ["shared"])),
    noncentered = (noncentered, Dict(("y", "location", "z") => ["index none"],
                                     ("y", "location", "mu_a") => ["shared"],
                                     ("y", "location", "sigma_a") => ["shared"],
                                     ("y", "location", "beta") => ["shared"])),
    elements = (elements, Dict(("y", "location", "a") => ["index data"],
                               ("y", "location", "beta") => ["index data", "index data"])),
    own_length = (own_length, Dict(("y", "location", "theta") => ["index data"])),
    mean_centered = (mean_centered, Dict(("k", "location", "c") => ["index data", "shared"],
                                         ("k", "location", "alpha0") => ["shared"])),
    slopes = (slopes, Dict(("y", "location", "alpha") => ["index data"],
                           ("y", "location", "beta") => ["index data"])),
    two_statements = (two_statements, Dict(("counts", "location", "eps") => ["index data"],
                                           ("zeros_obs", "location", "eps") => ["index data"],
                                           ("zeros_obs", "scale", "sigma") => ["shared"])),
    curve = (curve, Dict(("y", "location", "level") => ["index none"],
                         ("y", "location", "rate") => ["shared"],
                         ("y", "scale", "noise") => ["shared"])),
    two_level = (two_level, Dict(("y", "location", "b_s") => ["index data"],
                                 ("y", "location", "b_v") => ["index data"],
                                 ("y", "location", "alpha_visit") => ["shared"])),
    design = (design, Dict(("y", "location", "beta") => ["matrix"])),
    owned_law = (owned_law, Dict(("y", "argument_2", "a") => ["index data"],
                                 ("y", "argument_2", "beta") => ["shared"],
                                 ("y", "argument_3", "sigma_y") => ["shared"])),
    owned_plate = (owned_plate, Dict(("y", "argument_2", "a") => ["everything"],
                                     ("y", "argument_3", "sigma_y") => ["shared"])),
    owned_whole = (owned_whole, Dict(("y", "argument_2", "a") => ["everything"],
                                     ("level", "other", "mu_a") => ["shared"])),
    zero_inflated = (zero_inflated, Dict(("y", "location", "a") => ["shared"],
                                         ("y", "location", "b") => ["shared"],
                                         ("y", "other", "zi") => ["shared"])),
)

# Data the program computes: a data-only definition is the data value it
# binds, with that value's rank, whatever computes it.

# A design matrix built in the program, beside a gathered effect.
const BUILT_DESIGN = @rkppl begin
    sigma ~ HalfNormal(1)
    tau ~ LogNormal(0, 1)
    z[1:J] .~ Normal.(0, 1)
    beta[1:2] .~ Normal.(0, 1)
    X = hcat(ones(length(g)), x)
    mu = X * beta .+ tau .* z[g]
    y .~ Normal.(mu, sigma)
end
built_design(n = 12) = BUILT_DESIGN(; J = 3, g = [mod1(2i, 3) for i in 1:n], x = cos.(1:n)) |
    (; y = sin.(1:n))

# The same, the product returned by a submodel (as BayesianRegressionModels
# writes a population part).
@rkppl population_effects(X, K) = begin
    beta[1:K] .~ Normal.(0, 1)
    return X * beta
end
const BUILT_DESIGN_SUBMODEL = @rkppl begin
    sigma ~ HalfNormal(1)
    tau ~ LogNormal(0, 1)
    z[1:J] .~ Normal.(0, 1)
    X = hcat(ones(length(g)), x)
    p ~ population_effects(X, 2)
    mu = p .+ tau .* z[g]
    y .~ Normal.(mu, sigma)
end
built_design_submodel(n = 12) =
    BUILT_DESIGN_SUBMODEL(; J = 3, g = [mod1(2i, 3) for i in 1:n], x = cos.(1:n)) | (; y = sin.(1:n))

# The matrix written where it is multiplied.
const INLINE_DESIGN = @rkppl begin
    sigma ~ HalfNormal(1)
    beta[1:2] .~ Normal.(0, 1)
    mu = hcat(ones(length(x)), x) * beta
    y .~ Normal.(mu, sigma)
end
inline_design(n = 10) = INLINE_DESIGN(; x = cos.(1:n)) | (; y = sin.(1:n))

# A data weight per coefficient, one per observation, and a product of data
# (the vector `X * w`, not `X .* w`).
const WEIGHTED_DESIGN = @rkppl begin
    sigma ~ HalfNormal(1)
    alpha ~ Normal(0, 1)
    beta[1:2] .~ Normal.(0, 1)
    gamma[1:2] .~ Normal.(0, 1)
    X = hcat(ones(length(x)), x)
    mu = X * (w .* beta) .+ s .* (X * gamma) .+ alpha .* (X * w)
    y .~ Normal.(mu, sigma)
end
weighted_design(n = 10) = WEIGHTED_DESIGN(; x = cos.(1:n), w = [2.0, 3.0], s = 1.5 .+ sin.(1:n)) |
    (; y = sin.(1:n))

# A basis a kernel function computes with a plate, times scaled coefficients.
ReactiveKernels.@kernel power_basis(x) = begin
    columns = ReactiveKernels.plate(1:3) do j
        x .^ j
    end
    basis = stack(columns; dims = 2)
    return basis
end
const KERNEL_BASIS = @rkppl begin
    sigma ~ HalfNormal(1)
    tau ~ LogNormal(0, 1)
    z[1:3] .~ Normal.(0, 1)
    PHI = power_basis(x)
    mu = PHI * (tau .* z)
    y .~ Normal.(mu, sigma)
end
kernel_basis(n = 10) = KERNEL_BASIS(; x = cos.(1:n)) | (; y = sin.(1:n))

# A covariate and an index the program computes with functions.
halved(v) = (v .- sum(v) / length(v)) ./ 2
const COMPUTED_DATA = @rkppl begin
    sigma ~ HalfNormal(1)
    alpha ~ Normal(0, 1)
    beta ~ Normal(0, 1)
    z[1:J] .~ Normal.(0, 1)
    xs = halved(x)
    gi = min.(g, J)
    mu = alpha .+ beta .* xs .+ z[gi]
    y .~ Normal.(mu, sigma)
end
computed_data(n = 12) = COMPUTED_DATA(; J = 3, g = [mod1(2i, 5) for i in 1:n], x = cos.(1:n)) |
    (; y = sin.(1:n))

# An array of one element, read by every observation.
const ONE_ELEMENT = @rkppl begin
    sigma ~ HalfNormal(1)
    theta[1:1] .~ Normal.(0, 1)
    y .~ Normal.(theta, sigma)
end
one_element(n = 8) = ONE_ELEMENT(;) | (; y = sin.(1:n))

# The one-element parameter is broadcast with a gathered parameter before
# the observation law: tau still reads position 1 for every observation.
const SINGLETON_SCALE = @rkppl begin
    mu0 ~ Normal(0, 10)
    sigma ~ HalfNormal(1)
    tau[1:1] .~ LogNormal.(0, 1)
    z[1:J] .~ Normal.(0, 1)
    mu = mu0 .+ tau .* z[g]
    y .~ Normal.(mu, sigma)
end
singleton_scale(n = 12) = SINGLETON_SCALE(; J = 6, g = [mod1(i, 6) for i in 1:n]) |
    (; y = sin.(1:n))

# A matrix broadcast against an array is no product with it: its columns are
# not followed, and every element may be read.
const BROADCAST_MATRIX = @rkppl begin
    sigma ~ HalfNormal(1)
    z[1:N] .~ Normal.(0, 1)
    X = hcat(ones(length(x)), x)
    scaled = X .* z
    mu = scaled[:, 2]
    y .~ Normal.(mu, sigma)
end
broadcast_matrix(n = 10) = BROADCAST_MATRIX(; N = n, x = cos.(1:n)) | (; y = sin.(1:n))

# A product computed inside a nested kernel function.
ReactiveKernels.@kernel basis_product(x, z) = begin
    basis = power_basis(x)
    value = basis * z
    return value
end
const KERNEL_PRODUCT = @rkppl begin
    sigma ~ HalfNormal(1)
    z[1:3] .~ Normal.(0, 1)
    mu = basis_product(x, z)
    y .~ Normal.(mu, sigma)
end
kernel_product(n = 10) = KERNEL_PRODUCT(; x = cos.(1:n)) | (; y = sin.(1:n))

# The shape BRM uses for its HSGP term: a tuple-valued basis kernel with a
# plate, another kernel multiplying it by parameter-scaled coefficients,
# and a submodel returning that product. Both axes remain runtime data.
ReactiveKernels.@kernel basis_pair(x, powers) = begin
    columns = ReactiveKernels.plate(powers) do p
        x .^ p
    end
    PHI = stack(columns; dims = 2)
    omega = powers .+ 1
    return (PHI, omega)
end
ReactiveKernels.@kernel scaled_basis_product(x, powers, z, tau, rho) = begin
    (PHI, omega) = basis_pair(x, powers)
    scales = tau .* exp.(-rho .* omega)
    beta = scales .* z
    value = PHI * beta
    return value
end
@rkppl kernel_effect(x, powers) = begin
    tau ~ LogNormal(0, 1)
    rho ~ LogNormal(0, 1)
    z[axes(powers, 1)] .~ Normal.(0, 1)
    return scaled_basis_product(x, powers, z, tau, rho)
end
const KERNEL_EFFECT = @rkppl begin
    sigma ~ HalfNormal(1)
    h ~ kernel_effect(x, powers)
    y .~ Normal.(h, sigma)
end
kernel_effect_model(n = 10, k = 3) = KERNEL_EFFECT(; x = cos.(1:n), powers = collect(1:k)) |
    (; y = sin.(1:n))

# Two calls to the same kernel have different data arguments. Their table
# expressions must keep those arguments, even when they share a boundary.
const TWO_KERNEL_CALLS = @rkppl begin
    sigma ~ HalfNormal(1)
    z[1:3] .~ Normal.(0, 1)
    w[1:3] .~ Normal.(0, 1)
    mu = basis_product(x, z) .+ basis_product(x2, w)
    y .~ Normal.(mu, sigma)
end
two_kernel_calls(n = 10) = TWO_KERNEL_CALLS(; x = cos.(1:n), x2 = sin.(1:n)) |
    (; y = sin.(1:n))

# A nonlinear elementwise operation inside a kernel preserves the indices,
# but cannot state parameter-independent coefficients.
ReactiveKernels.@kernel nonlinear_gather(z, g) = begin
    transformed = sin.(z)
    value = transformed[g]
    return value
end
const KERNEL_GATHER = @rkppl begin
    sigma ~ HalfNormal(1)
    z[1:J] .~ Normal.(0, 1)
    mu = nonlinear_gather(z, g)
    y .~ Normal.(mu, sigma)
end
kernel_gather(n = 10) = KERNEL_GATHER(; J = 3, g = [mod1(i, 3) for i in 1:n]) |
    (; y = sin.(1:n))

const COMPUTED_CASES = (
    built_design = (built_design, Dict(("y", "location", "beta") => ["matrix"],
                                       ("y", "location", "z") => ["index none"])),
    built_design_submodel = (built_design_submodel, Dict(("y", "location", "p.beta") => ["matrix"],
                                                         ("y", "location", "z") => ["index none"])),
    inline_design = (inline_design, Dict(("y", "location", "beta") => ["matrix"])),
    weighted_design = (weighted_design, Dict(("y", "location", "alpha") => ["shared"],
                                             ("y", "location", "beta") => ["matrix"],
                                             ("y", "location", "gamma") => ["matrix"])),
    kernel_basis = (kernel_basis, Dict(("y", "location", "z") => ["matrix"],
                                       ("y", "location", "tau") => ["shared"])),
    computed_data = (computed_data, Dict(("y", "location", "beta") => ["shared"],
                                         ("y", "location", "z") => ["index data"])),
    one_element = (one_element, Dict(("y", "location", "theta") => ["index data"])),
    singleton_scale = (singleton_scale, Dict(("y", "location", "tau") => ["index none"],
                                             ("y", "location", "z") => ["index none"])),
    broadcast_matrix = (broadcast_matrix, Dict(("y", "location", "z") => ["everything"])),
    kernel_product = (kernel_product, Dict(("y", "location", "z") => ["matrix"])),
    kernel_effect = (kernel_effect_model, Dict(("y", "location", "h.z") => ["matrix"],
                                               ("y", "location", "h.tau") => ["shared"],
                                               ("y", "location", "h.rho") => ["shared"])),
    two_kernel_calls = (two_kernel_calls, Dict(("y", "location", "z") => ["matrix"],
                                               ("y", "location", "w") => ["matrix"])),
    kernel_gather = (kernel_gather, Dict(("y", "location", "z") => ["index none"])),
)

# Arrays of two axes: a read with one index per axis is a read by position in
# the array's column-major order.

# An intercept and a slope per level in the columns of one matrix.
const COLUMNS = @rkppl begin
    sigma ~ HalfNormal(1)
    b[1:J, 1:K] .~ Normal.(0, 1)
    mu = b[g, 1] .+ x .* b[g, 2]
    y .~ Normal.(mu, sigma)
end
columns(n = 30; J = 5, K = 2) = COLUMNS(; J, K, g = [mod1(2i, J) for i in 1:n], x = cos.(1:n)) |
    (; y = sin.(1:n))
columns_wide(n = 30) = columns(n; J = 7, K = 3)

# A block of effects per level that a submodel returns as a one-column matrix,
# scaled by an element of its scale vector, and read at the level of each
# observation, which a call on the data computes (as BayesianRegressionModels
# writes a group-level block).
@rkppl structure_block(J) = begin
    tau[1:1] .~ LogNormal.(0, 1)
    z[1:J, 1:1] .~ Normal.(0, 1)
    return z .* tau[1]
end
structure_levels(g, labels) = [findfirst(==(x), labels) for x in g]
const SCALED_BLOCK = @rkppl begin
    mu0 ~ Normal(0, 10)
    sigma ~ HalfNormal(1)
    b ~ structure_block(length(labels))
    level = structure_levels(g, labels)
    mu = mu0 .+ b[level, 1]
    y .~ Normal.(mu, sigma)
end
scaled_block(n = 30) = SCALED_BLOCK(; labels = collect(11:15), g = [10 + mod1(2i, 5) for i in 1:n]) |
    (; y = sin.(1:n))

# The same block with a mixing weight per level, a vector beside the one
# column.
const MIXING = @rkppl begin
    mu0 ~ Normal(0, 10)
    sigma ~ HalfNormal(1)
    tau[1:1] .~ LogNormal.(0, 1)
    z[1:J, 1:1] .~ Normal.(0, 1)
    w[1:J] .~ InverseGamma.(2, 2)
    b = sqrt.(w) .* (z .* tau[1])
    mu = mu0 .+ b[g, 1]
    y .~ Normal.(mu, sigma)
end
mixing(n = 30) = MIXING(; J = 5, g = [mod1(2i, 5) for i in 1:n]) | (; y = sin.(1:n))

# One row read at a column per observation, one element, a whole column
# gathered afterwards, and an element at a bound row.
const POSITIONS = @rkppl begin
    sigma ~ HalfNormal(1)
    b[1:J, 1:K] .~ Normal.(0, 1)
    third = b[:, 3]
    mu = b[2, h] .+ x .* b[1, 2] .+ third[g] .+ b[k, 1]
    y .~ Normal.(mu, sigma)
end
positions(n = 30) = POSITIONS(; J = 5, K = 3, k = 4, g = [mod1(2i, 5) for i in 1:n],
    h = [mod1(i, 3) for i in 1:n], x = cos.(1:n)) | (; y = sin.(1:n))

# A vector along the rows of several columns: entry `(i, k)` of the product
# reads `w[i]`, which no position of the product's own entries names.
const ROW_WEIGHTS = @rkppl begin
    sigma ~ HalfNormal(1)
    w[1:J] .~ LogNormal.(0, 1)
    z[1:J, 1:K] .~ Normal.(0, 1)
    b = w .* z
    mu = b[g, 2]
    y .~ Normal.(mu, sigma)
end
row_weights(n = 30) = ROW_WEIGHTS(; J = 5, K = 2, g = [mod1(2i, 5) for i in 1:n]) | (; y = sin.(1:n))

# A matrix of parameters times a data vector is no entry-by-entry product.
const LOADINGS = @rkppl begin
    sigma ~ HalfNormal(1)
    Z[axes(y, 1), 1:K] .~ Normal.(0, 1)
    mu = Z * v
    y .~ Normal.(mu, sigma)
end
loadings(n = 12) = LOADINGS(; K = 2, v = [0.5, -2.0]) | (; y = sin.(1:n))

# Rows that are simplexes: the array's axes are not followed.
const SIMPLEX_ROWS = @rkppl begin
    sigma ~ HalfNormal(1)
    eachrow(p[axes(y, 1), 1:K]) .~ Dirichlet(alpha)
    mu = p[:, 2]
    y .~ Normal.(mu, sigma)
end
simplex_rows(n = 12) = SIMPLEX_ROWS(; K = 3, alpha = ones(3)) | (; y = 0.3 .+ 0.1 .* sin.(1:n))

# A broadcast that is not followed, summed: every element is read, and the
# sum is linear in both arrays.
const ROW_SUM = @rkppl begin
    mu0 ~ Normal(0, 1)
    sigma ~ HalfNormal(1)
    w[1:J] .~ LogNormal.(0, 1)
    z[1:J, 1:K] .~ Normal.(0, 1)
    mu = mu0 .+ sum(w .* z)
    y .~ Normal.(mu, sigma)
end
row_sum(n = 12) = ROW_SUM(; J = 4, K = 2) | (; y = sin.(1:n))

const MATRIX_CASES = (
    columns = (columns, Dict(("y", "location", "b") => ["index data", "index data"])),
    columns_wide = (columns_wide,
        Dict(("y", "location", "b") => ["index data", "index data"])),
    scaled_block = (scaled_block, Dict(("y", "location", "b.z") => ["index none"],
                                       ("y", "location", "b.tau") => ["index none"],
                                       ("y", "location", "mu0") => ["shared"])),
    mixing = (mixing, Dict(("y", "location", "z") => ["index none"],
                           ("y", "location", "w") => ["index none"],
                           ("y", "location", "tau") => ["index none"])),
    positions = (positions, Dict(("y", "location", "b") =>
        ["index data", "index data", "index data", "index data"])),
    row_weights = (row_weights, Dict(("y", "location", "w") => ["everything"],
                                     ("y", "location", "z") => ["everything"])),
    loadings = (loadings, Dict(("y", "location", "Z") => ["everything"])),
    simplex_rows = (simplex_rows, Dict(("y", "location", "p") => ["everything"])),
    row_sum = (row_sum, Dict(("y", "location", "w") => ["shared"],
                             ("y", "location", "z") => ["shared"],
                             ("y", "location", "mu0") => ["shared"])),
)
const ALL_CASES = merge(CASES, COMPUTED_CASES, MATRIX_CASES)

term_kind(t) = t["form"] == "index" ? "index " * t["weight"] : t["form"]

# Each table of the read-out has the shape its form states (`docs/src/jax-structure.md`,
# "`observation_reads(prepared)`: data tables"): returns what does not.
function misshapen_tables(reads, parameters, n)
    bad = String[]
    for (array, terms) in reads, (k, t) in enumerate(terms)
        p = parameters[array]
        P = p["stop"] - p["start"]
        at = "$array term $k ($(t["form"])): "
        shape(x) = size(from_py(x))
        if t["form"] == "index"
            index = from_py(t["index"])
            shape(t["index"]) == (n,) || push!(bad, at * "index of shape $(shape(t["index"]))")
            all(i -> 1 <= i <= P, index) || push!(bad, at * "index outside 1:$P")
            t["weight"] === nothing || shape(t["weight"]) == (n,) ||
                push!(bad, at * "weight of shape $(shape(t["weight"]))")
        elseif t["form"] == "shared"
            haskey(t, "rows") && shape(t["rows"]) != (n,) &&
                push!(bad, at * "rows of shape $(shape(t["rows"]))")
            haskey(t, "columns") && shape(t["columns"]) != (P,) &&
                push!(bad, at * "columns of shape $(shape(t["columns"]))")
        elseif t["form"] == "matrix"
            shape(t["matrix"]) == (n, P) || push!(bad, at * "matrix of shape $(shape(t["matrix"]))")
        end
    end
    bad
end

# The packed positions each observation reads, as the read-out states them
# (`P`), and the weights it states for identity-transformed arrays (`W`, NaN
# where it states none).
function predicted_reads(reads, parameters, n, D, described = Dict())
    P = falses(n, D)
    W = fill(NaN, n, D)
    add!(i, j, w) = (W[i, j] = isnan(W[i, j]) ? w : W[i, j] + w)
    exact = true
    for (array, terms) in reads
        p = parameters[array]
        cols = (p["start"] + 1):p["stop"]
        identity = p["transform"] == "identity"
        for (k, t) in enumerate(terms)
            if t["form"] == "index"
                index = Int.(from_py(t["index"]))
                for (i, j) in enumerate(index)
                    P[i, cols[j]] = true
                    identity && t["weight"] !== nothing && add!(i, cols[j], from_py(t["weight"])[i])
                end
            elseif t["form"] == "shared"
                P[:, cols] .= true
                if identity && haskey(t, "rows") && haskey(t, "columns")
                    r, c = from_py(t["rows"]), from_py(t["columns"])
                    for i in 1:n, (jj, j) in enumerate(cols)
                        add!(i, j, r[i] * c[jj])
                    end
                end
            elseif t["form"] == "matrix"
                P[:, cols] .= true
                M = from_py(t["matrix"])
                # A matrix whose weight reads a parameter is not the coefficient.
                weighted = !haskey(described, array) || described[array][k]["weight"] == "data"
                identity && weighted && for i in 1:n, (jj, j) in enumerate(cols)
                    add!(i, j, M[i, jj])
                end
            else
                P[:, cols] .= true
                exact = false
            end
        end
    end
    P, W, exact
end

from_py(x::NamedTuple{(:shape, :values)}) = reshape(x.values, x.shape...)
from_py(x) = x

# The densities of one observed statement, as one vector.
flat(x::Number) = Float64[x]
flat(x) = reduce(vcat, map(flat, x); init = Float64[])

function rk_jax_structure(src, plain_src, plan, points; charts = nothing)
    dir = mktempdir()
    paths = Dict(name => joinpath(dir, name) for name in
        ("module.py", "args.py", "plain.py", "plain_args.py", "points.py", "stderr.txt"))
    write(paths["module.py"], src)
    write(paths["plain.py"], plain_src)
    write(paths["args.py"], _rk_jax_args(Any[jax_raw_data(plan, src)...], src))
    write(paths["plain_args.py"], _rk_jax_args(Any[jax_raw_data(plan, plain_src)...], plain_src))
    chart(c) = "{" * join((repr(String(k)) * ": " * _rk_py(Float64(v)) for (k, v) in pairs(c)), ", ") * "}"
    write(paths["points.py"], "POINTS = [" * join(map(_rk_py_input, points), ", ") * "]\n" *
        "CHARTS = " * (charts === nothing ? "None" : "[" * join(map(chart, charts), ", ") * "]") * "\n")
    driver = joinpath(@__DIR__, "jax_structure.py")
    cmd = `$RK_JAX_PYTHON $driver $(paths["module.py"]) $(paths["args.py"]) $(paths["plain.py"]) $(paths["plain_args.py"]) $(paths["points.py"])`
    output = try
        read(pipeline(cmd; stderr = paths["stderr.txt"]), String)
    catch e
        e isa ProcessFailedException || rethrow()
        error("jax_structure.py failed (modules in ", dir, "):\n",
              join(last(readlines(paths["stderr.txt"]), 15), "\n"))
    end
    Base.eval(Module(), Meta.parse(output))
end

points(layout) = [0.3 .* sin.(1:layout.total), 0.4 .* cos.(2:layout.total+1)]

@testset "jax_source with structure: $name" for name in keys(ALL_CASES)
    builder, expected = ALL_CASES[name]
    plan = builder()
    built = build_kernel(plan)
    plain = jax_source(built, plan)
    src = jax_source(built, plan; structure = true)
    # Without `structure` the module has none of it.
    @test !occursin("STRUCTURE", plain.text)
    @test !any(f -> f.name in ("observation_reads", "structure_values"), plain.functions)
    @test string(jax_source(built, plan; structure = false)) == string(plain)
    names = [f.name for f in src.functions]
    @test "observation_reads" in names && "structure_values" in names
    @test issubset([f.name for f in plain.functions], names)
    # The read tables are data: `prepare_data` takes the same inputs.
    prepare(s) = first.(only(f for f in s.functions if f.name == "prepare_data").inputs)
    @test prepare(src) == prepare(plain)
    # The read-out of a binding nothing ran on before is the same one.
    fresh = builder()
    @test jax_source(build_kernel(fresh), fresh; structure = true).text == src.text
    if !rk_jax_available()
        @info "RK_JAX_PYTHON is not set: JAX structure checks for $name skipped"
        @test_skip false
        continue
    end
    layout = built.layout
    qs = points(layout)
    r = rk_jax_structure(src, plain, plan, qs)
    statements = r.structure["statements"]
    if name === :kernel_effect
        term = only(statements["y"]["roles"]["location"]["arrays"]["h.z"])
        @test term["weight"] == "none"
        @test Set(term["weight_reads"]) == Set(["h.tau", "h.rho"])
    end
    # The forms of the read terms.
    for ((stmt, role, array), kinds) in expected
        info = statements[stmt]["roles"][role]
        @test map(term_kind, info["arrays"][array]) == kinds
    end
    # Every observed statement is listed, and its roles read every parameter
    # its densities depend on: perturbing a parameter no role of a statement
    # reads leaves that statement's densities as they are.
    pointwise = prepare_query(built, plan, :pointwise)
    densities(q) = map(flat, Base.invokelatest(pointwise, q))
    base = densities(qs[1])
    @test Set(keys(statements)) == Set(String.(keys(base)))
    for e in layout.entries, stmt in keys(base)
        e.kind === :integer && continue
        stated = union(Set{String}(), (get(role, "reads", String[]) for role in values(statements[String(stmt)]["roles"]))...)
        String(e.name) in stated && continue
        for j in e.offset:(e.offset + e.size - 1)
            q = copy(qs[1])
            q[j] += 1e-3
            @test densities(q)[stmt] == base[stmt]
        end
    end
    for (k, q) in enumerate(qs)
        row = r.results[k]
        # The read-out leaves the density as it is; sharing a data gather with
        # its tables may round the last place differently.
        @test row["log_density"] ≈ row["plain_log_density"] rtol = 1e-14
        for (stmt, roles) in row["jacobians"], (role, J) in roles
            J = from_py(J)
            obs = statements[stmt]["observations"]
            n = length(plan.columns[Symbol(obs)])
            size(J, 1) == 1 && n > 1 && (J = repeat(J, n, 1))
            stated = get(r.reads[stmt], role, Dict())
            @test isempty(misshapen_tables(stated, r.parameters, n))
            P, W, exact = predicted_reads(stated, r.parameters, n, layout.total,
                                          get(statements[stmt]["roles"][role], "arrays", Dict()))
            nonzero = J .!= 0
            # Every read the program makes is stated...
            @test !any(nonzero .& .!P)
            # ...and every stated read is one, unless its weight is a zero of the data.
            zero_weight = .!isnan.(W) .& (W .== 0)
            exact && @test !any(P .& .!nonzero .& .!zero_weight)
            known = .!isnan.(W)
            @test all(J[known] .== W[known])
        end
    end
    # The role values and linear values against the native program.
    for (k, q) in enumerate(qs)
        values = r.results[k]["values"]
        for (vname, v) in values["values"]
            native = Base.invokelatest(prepare_query(built, plan, (Symbol(vname),)), q)
            native = native isa Tuple ? only(native) : native
            @test from_py(v) ≈ native rtol = 1e-12
        end
    end
end

@testset "a singleton parameter broadcasts over empty and growing observations" begin
    reference = singleton_scale(3)
    reference_built = build_kernel(reference)
    plain = jax_source(reference_built, reference)
    source = jax_source(reference_built, reference; structure = true)
    for n in (0, 1, 3, 19)
        plan = singleton_scale(n)
        built = build_kernel(plan)
        @test jax_source(built, plan).text == plain.text
        @test jax_source(built, plan; structure = true).text == source.text
        if rk_jax_available()
            q = first(points(built.layout))
            result = rk_jax_structure(source, plain, plan, [q])
            tau = only(result.reads["y"]["location"]["tau"])
            @test from_py(tau["index"]) == ones(Int, n)
            native = prepare_query(built, plan, :sampler)
            @test only(result.results)["log_density"] ≈ native(q) atol = 1e-10
            actual = rk_jax_evaluate(plain, :log_density,
                (q, jax_raw_data(plan, plain)...); grad = true, prepare = :arguments)
            @test actual.value ≈ native(q) atol = 1e-10
            @test actual.grad ≈ rk_fd_gradient(native, q) rtol = 1e-6 atol = 1e-6
        else
            @test_skip false
        end
    end
end

# The module's own text lists the statements (it is checked where no Python
# runs): a caller-owned law by its name, with the read of each argument; a
# statement the read-out does not describe without a family.
@testset "every observed statement is listed" begin
    structure(p) = only(l for l in split(jax_source(build_kernel(p), p; structure = true).text, '\n')
                        if startswith(l, "STRUCTURE = "))
    law = structure(owned_law())
    @test occursin("\"y\": {\"family\": \"LogDensity\", \"link\": None, \"observations\": \"y\"", law)
    @test occursin("\"argument_2\": {\"feeds\": \"computed\", \"value\": \"a[g] .+ x .* beta\", " *
                   "\"reads\": [\"a\", \"beta\"], \"linear_in\": [\"a\", \"beta\"], " *
                   "\"arrays\": {\"a\": [{\"form\": \"index\", \"weight\": \"data\"}]", law)
    @test occursin("\"argument_3\": {\"feeds\": \"parameter\", \"value\": \"sigma_y\"", law)
    plate = structure(owned_plate())
    @test occursin("\"y\": {\"family\": \"LogDensity\"", plate)
    @test occursin("\"argument_2\": {\"feeds\": \"computed\", \"reads\": [\"a\"], \"linear_in\": [], " *
                   "\"arrays\": {\"a\": [{\"form\": \"everything\"}]}}", plate)
    # No name of the lowering's own reaches the module.
    @test !occursin("#", plate)
    whole = structure(owned_whole())
    @test occursin("\"y\": {\"family\": \"LogDensity\"", whole)
    @test occursin("\"level\": {\"family\": None, \"link\": None, \"observations\": \"level\", " *
                   "\"roles\": {\"other\": {\"feeds\": \"computed\", \"reads\": [\"mu_a\"]", whole)
    @test occursin("\"other\": {\"feeds\": \"computed\", \"reads\": [\"zi\"], \"linear_in\": []",
                   structure(zero_inflated()))
    # A statement whose roles read every parameter has no `other` role.
    @test !occursin("\"other\"", structure(crossed()))
    # Caller-owned and fallback-role models also share source across bindings.
    for builder in (owned_law, owned_plate, zero_inflated)
        small, large = builder(), builder(40)
        text(p) = jax_source(build_kernel(p), p; structure = true).text
        plaintext(p) = jax_source(build_kernel(p), p).text
        plaintext(small) == plaintext(large) && @test text(small) == text(large)
    end
end

# What is linear does not depend on how the entries of a broadcast line up.
@testset "a broadcast that is not followed keeps what is linear" begin
    plan = row_sum()
    text = jax_source(build_kernel(plan), plan; structure = true).text
    @test occursin("\"reads\": [\"mu0\", \"w\", \"z\"], \"linear_in\": [\"mu0\", \"w\", \"z\"]", text)
end

@testset "one module serves every data size" begin
    # Both the row stride and the number of columns come from runtime data.
    small_columns, large_columns = columns(), columns(40; J = 7, K = 3)
    @test jax_source(build_kernel(small_columns), small_columns; structure = true).text ==
        jax_source(build_kernel(large_columns), large_columns; structure = true).text
    for builder in (crossed, noncentered, elements, slopes, curve, two_level, design,
                    built_design, built_design_submodel, inline_design, weighted_design,
                    kernel_basis, computed_data, one_element, broadcast_matrix, kernel_product,
                    kernel_effect_model, two_kernel_calls, kernel_gather,
                    columns, scaled_block, mixing, positions)
        small, large = builder(), builder === two_level ? builder(5) : builder(40)
        text(p) = jax_source(build_kernel(p), p; structure = true).text
        plaintext(p) = jax_source(build_kernel(p), p).text
        # Where the module without the read-out serves both sizes, so does
        # the module with it.
        plaintext(small) == plaintext(large) && @test text(small) == text(large)
    end
    # Vary the coefficient axis too: neither axis of the extracted matrix
    # becomes a constant in the emitted source.
    small = kernel_effect_model()
    small_built = build_kernel(small)
    small_source = jax_source(small_built, small; structure = true)
    small_plain = jax_source(small_built, small)
    for (n, k) in ((40, 5), (1, 1), (0, 3))
        other = kernel_effect_model(n, k)
        other_built = build_kernel(other)
        @test small_source.text == jax_source(other_built, other; structure = true).text
        if rk_jax_available()
            # Execute the SAME source with the changed data, not only a new
            # module generated at that shape. Check its extracted inner basis
            # and the role values against ordinary Julia execution.
            qs = points(other_built.layout)
            r = rk_jax_structure(small_source, small_plain, other, qs)
            table = only(r.reads["y"]["location"]["h.z"])
            @test size(from_py(table["matrix"])) == (n, k)
            @test from_py(table["matrix"]) ≈
                  hcat((other.columns[:x] .^ p for p in other.columns[:powers])...)
            for (i, q) in enumerate(qs)
                native = Base.invokelatest(prepare_query(other_built, other, (:h,)), q)
                native = native isa Tuple ? only(native) : native
                @test from_py(r.results[i]["values"]["statements"]["y"]["location"]) ≈ native
                @test r.results[i]["log_density"] ≈ r.results[i]["plain_log_density"]
            end
        end
    end
end

# With `cells`, the values at chart coordinates are those at the model point.
@testset "structure with cells" begin
    model = Base.merge(NONCENTERED, quote
        log_sigma_a = log(sigma_a)
    end)
    plan = model(; J = 5, g = [mod1(2i, 5) for i in 1:30], x = cos.(1:30)) | (; y = sin.(1:30))
    built = build_kernel(plan)
    cells = (z = (location = :mu_a, log_scale = :log_sigma_a, target = 0.0),)
    charted = jax_source(built, plan; cells, structure = true)
    plain = jax_source(built, plan; structure = true)
    @test occursin("CELLS = ", charted.text) && occursin("STRUCTURE = ", charted.text)
    if rk_jax_available()
        qs = points(built.layout)
        charts = [(z = 0.4,), (z = 1.0,)]
        r = rk_jax_structure(charted, jax_source(built, plan), plan, qs; charts)
        model_points = [from_py(row["model_point"]) for row in r.results]
        p = rk_jax_structure(plain, jax_source(built, plan), plan, model_points)
        for k in eachindex(qs)
            @test model_points[k] != qs[k]
            for (stmt, roles) in r.results[k]["values"]["statements"], (role, v) in roles
                @test from_py(v) ≈ from_py(p.results[k]["values"]["statements"][stmt][role]) rtol = 1e-12
            end
        end
    else
        @test_skip false
    end
end

end
