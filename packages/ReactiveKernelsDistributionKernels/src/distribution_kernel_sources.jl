module DistributionKernelSources

using ReactiveKernels
using LinearAlgebra
import LogExpFunctions
using ReactiveKernels: rk_log1pexp, rk_log1pexp_nonpositive
import SpecialFunctions

# The two special functions whose derivatives this repository owns, each
# authored ONCE as a pure-math graph: the stable primal plus its named
# partials. `scalar_derivative_rule` turns a graph into an RK-owned callable
# whose value is the graph's primal cut and whose AD adapters (Enzyme today,
# through ReactiveKernels' own extension) are generated from the
# activity-selected cuts of the same graph — no backend-specific derivative
# code anywhere, and no rule on a function this package does not own
# (CONTRIBUTING.md, "Derivative rules come from one mathematical
# graph, never by hand"). Every distribution source calls THESE names,
# never SpecialFunctions' directly.
@kernel loggamma_graph(x::Float64) = begin
    y::Float64 = SpecialFunctions.loggamma(x)
    dy_dx::Float64 = SpecialFunctions.digamma(x)
    return y, dy_dx
end
const loggamma = scalar_derivative_rule(
    loggamma_graph; primal = :y, partials = (x = :dy_dx,), name = :loggamma)
ReactiveKernels._rw_loggamma(f::typeof(loggamma)) =
    f === loggamma ? GlobalRef(@__MODULE__, :loggamma) : nothing

@kernel logbeta_graph(a::Float64, b::Float64) = begin
    y::Float64 = SpecialFunctions.logbeta(a, b)
    dsum::Float64 = SpecialFunctions.digamma(a + b)
    dy_da::Float64 = SpecialFunctions.digamma(a) - dsum
    dy_db::Float64 = SpecialFunctions.digamma(b) - dsum
    return y, dy_da, dy_db
end
const logbeta = scalar_derivative_rule(
    logbeta_graph; primal = :y, partials = (a = :dy_da, b = :dy_db),
    name = :logbeta)

# General numerical machinery and its derivative graph live in RK proper.
using ReactiveKernels: _rk_logrising as logrising, _rk_logrising_graph as logrising_graph,
    _LOGRISING_PRODUCT_MAX, _LOGRISING_SHAPE_MAX, _LOGRISING_STIRLING_MIN,
    _logrising_stirling_min, _rk_gamma_log_lower, _rk_gamma_log_upper

include("gamma_logtails.jl")

# General symmetric-eigendecomposition primitives live in RK proper.
# Preserve qualified consumer names as imports of the same owned graphs.
using ReactiveKernels: rk_symmetric_eigvals_rule, rk_symmetric_eigvecs_rule

# Normalization and tail selection stay in the distribution graph. The
# general continued fraction and its named partials live in RK proper;
# native and JAX adapters are generated from that same mathematical graph.
using ReactiveKernels: _rk_beta_inc_cf

ReactiveKernels.@_record_source function _rk_beta_inc_core(a, b, x)
    front = exp(a * log(x) + b * log1p(-x) - logbeta(a, b))
    return front * _rk_beta_inc_cf(a, b, x) / a
end

ReactiveKernels.@_record_source function _rk_beta_inc_interior(a, b, x, upper::Bool)
    lower = x < (a + 1) / (a + b + 2)
    shape_a = ifelse(lower, a, b)
    shape_b = ifelse(lower, b, a)
    t = ifelse(lower, x, 1 - x)
    small = _rk_beta_inc_core(shape_a, shape_b, t)
    return ifelse(upper == lower, 1 - small, small)
end
ReactiveKernels.@_record_source function _rk_beta_inc_upper_guard(a, b, x, upper::Bool)
    result = zero(a + b)
    if x >= 1
        result = ifelse(upper, zero(a + b), one(a + b))
    else
        result = _rk_beta_inc_interior(a, b, x, upper)
    end
    return result
end
ReactiveKernels.@_record_source function rk_beta_inc_tail(a, b, x, upper::Bool)
    result = zero(a + b)
    if x <= 0
        result = ifelse(upper, one(a + b), zero(a + b))
    else
        result = _rk_beta_inc_upper_guard(a, b, x, upper)
    end
    return result
end
rk_beta_inc(a, b, x) = rk_beta_inc_tail(a, b, x, false)

include("beta_logtails.jl")

# Keep the standalone probability helper on the same arithmetic as the
# object endpoints; the object exposes log_beta separately for shared work.
ReactiveKernels.@_record_source function rk_student_tail(nu, z, upper::Bool)
    log_beta = nu == Inf ? 0.0 : logbeta(nu / 2, 0.5)
    return exp(_student_log_tail(nu, z, log_beta, upper))
end

export LOCATION_SCALE_SOURCE
export standard_normal, standard_cauchy, standard_laplace, standard_student_t
export standard_logistic
export location_scale
export normal, cauchy, laplace, student_t, logistic
export BERNOULLI_KERNEL_SOURCE, LOGNORMAL_KERNEL_SOURCE
export EXPONENTIAL_KERNEL_SOURCE, GEOMETRIC_KERNEL_SOURCE, UNIFORM_KERNEL_SOURCE
export MVNORMAL_KERNEL_SOURCE, AR1_KERNEL_SOURCE
export CATEGORICAL_LOGIT_KERNEL_SOURCE, CATEGORICAL_LOGIT_REF_KERNEL_SOURCE
export POISSON_KERNEL_SOURCE, GAMMA_KERNEL_SOURCE
export BETA_KERNEL_SOURCE, BINOMIAL_KERNEL_SOURCE
export NEGATIVE_BINOMIAL2_KERNEL_SOURCE
export BETA_BINOMIAL_KERNEL_SOURCE
export INVERSE_GAMMA_KERNEL_SOURCE, DIRICHLET_KERNEL_SOURCE
export LKJ_CORR_CHOLESKY_KERNEL_SOURCE
export ZERO_INFLATED_POISSON_KERNEL_SOURCE
export ZERO_INFLATED_BINOMIAL_KERNEL_SOURCE
export ZERO_INFLATED_BINOMIAL_LOGIT_ZI_KERNEL_SOURCE
export NEGATIVE_BINOMIAL_KERNEL_SOURCE
export WEIBULL_KERNEL_SOURCE
export bernoulli, lognormal, exponential, geometric, uniform, mvnormal, ar1
export product_mixture_logdensity, bernoulli_product_mixture_logdensity
export binomial_product_mixture_logdensity
export bernoulli_logit_product_mixture_logdensity
export binomial_logit_product_mixture_logdensity
export zero_inflated_binomial_logit_product_mixture_logdensity
export hmm_logdensity, normal_hmm_logdensity, exponential_hmm_logdensity
export hmm_log_weights_logdensity, normal_hmm_log_weights_logdensity,
    exponential_hmm_log_weights_logdensity
export hmm_state_posterior, normal_hmm_state_posterior, exponential_hmm_state_posterior
export hmm_log_weights_state_posterior, normal_hmm_log_weights_state_posterior,
    exponential_hmm_log_weights_state_posterior
export hmm_state_posterior_name, draw_hmm_states, draw_hmm_states!
export icar_logdensity, icar_rows_logdensity, icar_cols_logdensity
export categorical_logit, categorical_logit_ref
export poisson, gamma, beta, binomial, negative_binomial2
export beta_binomial
export inverse_gamma, dirichlet, lkj_corr_cholesky, zero_inflated_poisson
export negative_binomial
export weibull, zero_inflated_binomial, zero_inflated_binomial_logit_zi
export NORMAL_LOGDENSITY_SOURCE, CAUCHY_LOGDENSITY_SOURCE
export NORMAL_LOGDENSITY, CAUCHY_LOGDENSITY, LAPLACE_LOGDENSITY
export BERNOULLI_SOURCE, LOGNORMAL_SOURCE
export EXPONENTIAL_SOURCE, GEOMETRIC_SOURCE, UNIFORM_SOURCE
export MVNORMAL_SOURCE, AR1_SOURCE
export POISSON_SOURCE, GAMMA_SOURCE, BETA_SOURCE, BINOMIAL_SOURCE
export NEGATIVE_BINOMIAL2_SOURCE
export BETA_BINOMIAL_SOURCE
export INVERSE_GAMMA_SOURCE, DIRICHLET_SOURCE, LKJ_CORR_CHOLESKY_SOURCE
export ZERO_INFLATED_POISSON_SOURCE
export ZERO_INFLATED_BINOMIAL_SOURCE
export NEGATIVE_BINOMIAL_SOURCE
export WEIBULL_SOURCE

include("lognormal_moments.jl")

include("discrete_checks.jl")

# Constructor parameter validation for structural Distributions adapters. The
# numerical law itself remains in the objects below; this scalar operation is
# shared with the parameter it checks and never constructs a Distribution.
@traceable _valid_distribution_parameter(value::Real, nonnegative::Bool) =
    nonnegative ? value >= 0 : value > 0

@traceable function _checked_distribution_parameter(value::Real, nonnegative::Bool)
    _valid_distribution_parameter(value, nonnegative) || throw(DomainError(value, nonnegative ?
        "distribution parameter must be nonnegative" : "distribution parameter must be positive"))
    Float64(value)
end

# The model graph selects this entry only for an argument that depends on
# the trial point. A fixed sibling argument still uses the constructor check.
@traceable function _checked_trial_distribution_parameter(value::Real, nonnegative::Bool)
    if !_valid_distribution_parameter(value, nonnegative)
        if !isfinite(value) || value == 0
            throw(ReactiveKernels.DistributionParameterFailure(nonnegative ?
                "distribution parameter must be nonnegative" : "distribution parameter must be positive"))
        end
        return _checked_distribution_parameter(value, nonnegative)
    end
    Float64(value)
end

# The standard normal distribution function, the probit's inverse link. It has a
# name because `kernel_input_port` finds a law's link coordinate by the
# identity of the function in its recipe: `kernel_input_port(bernoulli, :p,
# _normal_cdf)` is `:probit`.
ReactiveKernels.@_record_source @inline _normal_cdf(z) =
    0.5 * SpecialFunctions.erfc(-z / sqrt(2.0))

ReactiveKernels.@_record_source function _normal_logcdf(z)
    result = zero(z)
    if z < 0
        result = SpecialFunctions.logerfc(-z / sqrt(2.0)) - log(2.0)
    else
        result = log1p(-0.5 * SpecialFunctions.erfc(z / sqrt(2.0)))
    end
    return result
end

# In the negative tail, logerfc(w) = log(erfcx(w)) - w². Its scaled
# complement also gives φ(z)/Φ(z) when Φ rounds to zero. Keep the lazy
# scalar operations in the rule's table as singleton functions. Released
# Enzyme on Julia 1.10 can differentiate the prepared log-CDF directly
# when its callable carries only these operations.
ReactiveKernels.@_record_source function _normal_scaled_tail(z, w)
    return z < 0 ? SpecialFunctions.erfcx(w) : 0.0
end
ReactiveKernels.@_record_source function _normal_logcdf_from_tail(z, w, scaled)
    return z < 0 ? log(scaled) - w^2 - log(2.0) : log1p(-0.5 * SpecialFunctions.erfc(-w))
end
ReactiveKernels.@_record_source function _normal_logcdf_slope(z, scaled, y)
    return z < 0 ? sqrt(2 / π) / scaled : exp(-0.5 * z^2 - 0.5 * log(2π) - y)
end
@kernel _normal_logcdf_graph(z::Float64) = begin
    w = -z / sqrt(2.0)
    scaled = _normal_scaled_tail(z, w)
    y::Float64 = _normal_logcdf_from_tail(z, w, scaled)
    slope::Float64 = _normal_logcdf_slope(z, scaled, y)
    return y, slope
end
const _standard_normal_logcdf = scalar_derivative_rule(_normal_logcdf_graph;
    primal = :y, partials = (z = :slope,), name = :standard_normal_logcdf)

# In the central region a width of at least an eighth of a standard
# deviation keeps the difference of the two smaller tails well conditioned.
# Narrower or more distant intervals use the caller's log-tail subtraction.
ReactiveKernels.@_record_source function _normal_direct_interval(a, b)
    return (a >= -8) & (b <= 8) & (b - a >= 0.125)
end

@kernel _normal_interval_graph(a::Float64, b::Float64) = begin
    crosses_zero = (a < 0) & (b > 0)
    # At a zero endpoint use the side selected by the mass subtraction so
    # differentiating the primal gives its signed boundary density there too.
    qa = 0.5 * SpecialFunctions.erfc((a >= 0 ? a : -a) / sqrt(2.0))
    qb = 0.5 * SpecialFunctions.erfc((b > 0 || a >= 0 ? b : -b) / sqrt(2.0))
    outside = qa + qb
    mass = crosses_zero ? 1 - outside : (a >= 0 ? qa - qb : qb - qa)
    value::Float64 = crosses_zero ? log1p(-outside) : log(mass)
    # The endpoint derivatives are -ϕ(a)/mass and ϕ(b)/mass.
    weight = inv(sqrt(2π) * mass)
    left::Float64 = -exp(-0.5 * a * a) * weight
    right::Float64 = exp(-0.5 * b * b) * weight
    return value, left, right
end
const _normal_central_logmass = scalar_derivative_rule(_normal_interval_graph;
    primal = :value, partials = (a = :left, b = :right), name = :normal_central_logmass)

# Record the type limit so source readers can derive it without reading a
# numerical global. Keep the native name for callers outside the graph.
ReactiveKernels.@_record_source @inline _log_max_float() = log(floatmax(Float64))
const _LOG_MAX_FLOAT = _log_max_float()

# `x`, held at `bound` from above. At the bound itself the slope stays that of
# `x`, where `min` takes the constant, whose slope is 0. A NaN stays.
ReactiveKernels.@_record_source @inline _at_most(x, bound) = ifelse(x > bound, bound, x)

# When the square root of the rate is representable, two multiplications
# avoid overflow from constructing the entire rate. At x == 0 this also
# preserves a zero value and its rate derivative for even larger rates.
ReactiveKernels.@_record_source @inline function _split_scale_product(x, log_rate)
    root_rate = exp(_at_most(log_rate / 2, _log_max_float()))
    return root_rate * (x * root_rate)
end

# A log scale whose reciprocal scale `exp(-log_scale)` is a finite, nonzero
# float. There the standardized displacement is a product with it.
ReactiveKernels.@_record_source @inline function _representable_log_scale(log_scale)
    return abs(log_scale) <= _log_max_float()
end

# Only convert the reciprocal scale when it is representable. At an exact
# location retain the derivative in the observation, even in a scale tail.
ReactiveKernels.@_record_source @inline function _standardized_logscale(delta, log_scale)
    if _representable_log_scale(log_scale)
        return delta * exp(-log_scale)
    elseif abs(log_scale) <= 2 * _log_max_float() || delta == 0
        return _split_scale_product(delta, -log_scale)
    end
    return sign(delta) * exp(log(abs(delta)) - log_scale)
end

# Where the reciprocal is representable, share the displacement and rate with
# their derivatives. Outside that range, multiplying a zero cotangent by an
# infinite reciprocal loses the location derivative at the center of a density.
@kernel _finite_scaled_residual_graph(delta::Float64, log_scale::Float64) = begin
    d_delta::Float64 = exp(-log_scale)
    value::Float64 = delta * d_delta
    d_log_scale::Float64 = -value
    return value, d_delta, d_log_scale
end
const _finite_scaled_residual = scalar_derivative_rule(_finite_scaled_residual_graph;
    primal = :value, partials = (delta = :d_delta, log_scale = :d_log_scale),
    name = :_finite_scaled_residual)

ReactiveKernels.@_record_source @inline function _scaled_residual(delta, log_scale)
    if _representable_log_scale(log_scale)
        return _finite_scaled_residual(delta, log_scale)
    end
    return _standardized_logscale(delta, log_scale)
end

# The part of `_scaled_residual` that reads only the scale: its reciprocal,
# `exp(-log_scale)`. Observations that share one scale share this value, so a
# plate over them evaluates one exponential per call
# (`ReactiveKernels._rk_shared_part`); with a scale per row the method above
# runs as written. The plate computes the value before its cells, whether or
# not they read it, and they read it only where it is representable.
# Elsewhere the exponential is therefore taken at zero: an exponential that
# overflowed there would turn the zero derivative of the unread value into
# NaN on the way back (a shared log scale of -800). No value or derivative
# that enters a density is changed: where the cells read the reciprocal the
# selected argument is `-log_scale` itself.
ReactiveKernels.@_record_source @inline function _reciprocal_scale(log_scale)
    return exp(ifelse(_representable_log_scale(log_scale), -log_scale, 0.0))
end

# `_scaled_residual(delta, log_scale)` given `_reciprocal_scale(log_scale)`.
ReactiveKernels.@_record_source @inline function _scaled_residual(delta, log_scale, reciprocal_scale)
    if _representable_log_scale(log_scale)
        return delta * reciprocal_scale
    end
    return _standardized_logscale(delta, log_scale)
end

ReactiveKernels._rk_shared_part(::typeof(_scaled_residual)) =
    (part = _reciprocal_scale, positions = (2,), arity = 2,
     product = (condition = _representable_log_scale, cell = 1))

# What a law's route for a parameter supplied in its log coordinate costs.
#
# A plan counts each bound argument of a cell as one recipe. The route of the
# log coordinate reads one bound value where the ordinary route reads two (the
# parameter and its logarithm), so at the cost of ordinary recipes it is chosen
# even in a cell bound with both, and the cell takes an exponential where it
# only has to divide. The helper kernels below state what the exponentials
# cost, the same in every law, and that settles all three bindings:
#
#   - a cell bound with both takes the ordinary route: the route of the log
#     coordinate costs more than the one bound value it saves;
#   - a cell bound with the log coordinate alone takes its own route:
#     converting the coordinate costs more than that route does, and would
#     lose its tails (a log scale of -800 converts to zero);
#   - a cell bound with the parameter alone is unchanged.
#
# The laws' own sources carry no recipe metadata.

# `parameter = exp(log coordinate)`. A law names this conversion before the
# logarithm of the parameter: the logarithm then finds its inverse present
# and adds none of its own at the cost of an ordinary recipe. The logarithm
# keeps that ordinary cost and still merges with any other logarithm of the
# same value.
@kernel _exp_link(log_value::Float64) = begin
    @recipe (cost = 3) value::Float64 = exp(log_value)
end

# The standardized displacement of an observation from a log scale, for the
# endpoints that read it as such (the distribution functions). Its value
# carries the name the laws' own `z` of `standardized` has, so a prepared
# program names it the same by either route.
@kernel _log_scale_residual(x::Float64, location::Float64, log_scale::Float64) = begin
    @recipe (cost = 3) standardized__z::Float64 = _scaled_residual(x - location, log_scale)
end

# The reciprocal scale of a log scale for a density: `exp(-log_scale)` where
# that is representable, taken at zero elsewhere, which is the value of
# `_reciprocal_scale`. A density from a log scale alone reads it as a value of
# its own, multiplies by it, and selects between that and the formula of its
# tails last. A plate over cells that share the log scale then takes one
# exponential per call, and its cell is the arithmetic of the ordinary density
# with a product for the quotient, in the value and in the reverse sweep
# alike. A selection inside the standardized value, with arithmetic after it,
# costs the reverse sweep more than twice that.
#
# The recipe states the exponential itself and does not call
# `_reciprocal_scale`: a cell whose log scale differs by cell then runs the
# kernel's own exponential in its loop, where a call of the function runs the
# library's (a Normal cell 2.3 against 3.1 ns, an Exponential cell 2.1 against
# 2.9; one value for every cell costs the same either way).
#
# Its cost is more than one bound value and less than two recipes: with the
# product it stands for the ordinary quotient at 2.5. A cell bound with a scale
# and its logarithm therefore takes the ordinary density, and a cell bound with
# the log scale alone takes this one before it would convert (3) and divide.
@kernel _representable_link(log_scale::Float64) = begin
    @recipe (cost = 0.5) value::Bool = _representable_log_scale(log_scale)
end
@kernel _reciprocal_link(log_scale::Float64, representable::Bool) = begin
    @recipe (cost = 1.0) value::Float64 = exp(ifelse(representable, -log_scale, 0.0))
end

const LOCATION_SCALE_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: _exp_link, _log_scale_residual, _reciprocal_link, _representable_link, _standardized_logscale
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma, logbeta, rk_beta_inc, rk_student_tail, _standard_normal_logcdf, _student_log_tail, _student_log1p
using SpecialFunctions: erfc, erfcinv, beta_inc_inv
using LogExpFunctions: log1pexp

@kernel standard_normal() = begin
    logpdf(z::Float64)::Float64 = -0.5 * log(2π) - 0.5 * z^2
    cdf(z::Float64)::Float64 = 0.5 * erfc(-z / sqrt(2))
    ccdf(z::Float64)::Float64 = 0.5 * erfc(z / sqrt(2))
    logcdf(z::Float64)::Float64 = _standard_normal_logcdf(z)
    logccdf(z::Float64)::Float64 = _standard_normal_logcdf(-z)
    quantile(p::Float64)::Float64 = -sqrt(2) * erfcinv(2p)
end

@kernel standard_cauchy() = begin
    # `log1p(z^2)` as written wherever `z^2` is finite. Where the square
    # overflows (from about `|z|` = 1.3e154) the density is still finite, and
    # `log1p(z^2)` is `2log|z|` to the last bit.
    logpdf(z::Float64)::Float64 = -log(π) - (z^2 < Inf ? log1p(z^2) : 2 * log(abs(z)))
    cdf(z::Float64)::Float64 = 0.5 + atan(z) / π
    ccdf(z::Float64)::Float64 = 0.5 - atan(z) / π
    logcdf(z::Float64)::Float64 =
        z < -1 ? log(atan(-1 / z) / π) :
            (z > 1 ? log1p(-atan(1 / z) / π) : log(0.5 + atan(z) / π))
    logccdf(z::Float64)::Float64 =
        z > 1 ? log(atan(1 / z) / π) :
            (z < -1 ? log1p(-atan(-1 / z) / π) : log(0.5 - atan(z) / π))
    quantile(p::Float64)::Float64 = tanpi(p - 0.5)
end

@kernel standard_laplace() = begin
    logpdf(z::Float64)::Float64 = -log(2) - abs(z)
    cdf(z::Float64)::Float64 =
        ifelse(z < 0, 0.5 * exp(z), 1 - 0.5 * exp(-z))
    ccdf(z::Float64)::Float64 =
        z >= 0 ? 0.5 * exp(-z) : 1 - 0.5 * exp(z)
    logcdf(z::Float64)::Float64 = z < 0 ? z - log(2) : log1p(-0.5 * exp(-z))
    logccdf(z::Float64)::Float64 = z > 0 ? -z - log(2) : log1p(-0.5 * exp(z))
    quantile(p::Float64)::Float64 =
        ifelse(p < 0.5, log(2p), -log(2 - 2p))
end

# Standardized Student-t with `nu` degrees of freedom (df=1 is standard Cauchy).
# `cdf`/`quantile` use the regularized incomplete beta with x = nu/(nu+z^2):
# for z<=0, F(z) = I_x(nu/2, 1/2)/2; symmetry gives the upper tail and the
# inverse. The density rejects invalid degrees of freedom before logbeta or
# the logarithm in the kernel. The tails retain their own normalization.
# The probability endpoints exponentiate owned log tails, retaining extreme
# tail information and ordinary differentiation through the same graph.
@kernel standard_student_t(nu::Float64) = begin
    log_normalizer::Float64 = nu > 0 ?
        (nu == Inf ? -0.5log(2pi) : -0.5log(nu) - logbeta(nu / 2, 0.5)) : -Inf
    # The kernel as a factor that reads only `nu`, times `_student_log1p`: a
    # summed plate whose cells share `nu` takes the factor out of its sum.
    logpdf(z::Float64)::Float64 = nu > 0 ?
        log_normalizer + ifelse(nu == Inf, -0.5, -(nu + 1) / 2) * _student_log1p(nu, z) :
        -Inf
    log_beta::Float64 = nu == Inf ? 0.0 : logbeta(nu / 2, 0.5)
    cdf(z::Float64)::Float64 = exp(logcdf(z))
    ccdf(z::Float64)::Float64 = exp(logccdf(z))
    logcdf(z::Float64)::Float64 = _student_log_tail(nu, z, log_beta, false)
    logccdf(z::Float64)::Float64 = _student_log_tail(nu, z, log_beta, true)
    quantile(p::Float64)::Float64 = begin
        lower::Bool = p < 0.5
        tail::Float64 = ifelse(lower, p, 1 - p)
        # The incomplete beta's inverse does not return at an infinite shape.
        beta_x::Float64 = first(beta_inc_inv(ifelse(nu == Inf, 1.0, nu) / 2, 0.5, 2 * tail, 1 - 2 * tail))
        z_magnitude::Float64 = sqrt(nu * (1 - beta_x) / beta_x)
        nu == Inf ? -sqrt(2) * erfcinv(2p) : ifelse(lower, -z_magnitude, z_magnitude)
    end
end

# Standardized logistic (location 0, scale 1), a member of the standard_*
# family. `logpdf(z) = -z - 2·log1pexp(-z)` is the stable symmetric form; `cdf`
# is the logistic sigmoid and `quantile` the logit. It carries no parameters, so
# unlike `standard_student_t` it binds directly through `location_scale`.
@kernel standard_logistic() = begin
    logpdf(z::Float64)::Float64 = -abs(z) - 2 * log1pexp(-abs(z))
    cdf(z::Float64)::Float64 = 1 / (1 + exp(-z))
    ccdf(z::Float64)::Float64 = 1 / (1 + exp(z))
    logcdf(z::Float64)::Float64 = -log1pexp(-z)
    logccdf(z::Float64)::Float64 = -log1pexp(z)
    quantile(p::Float64)::Float64 = log(p) - log1p(-p)
end

@kernel location_scale(standard, location::Float64, scale::Float64) = begin
    log_scale::Float64 = log(scale)
    @recipe scale::Float64 = _exp_link(log_scale)

    standardized(x::Float64)::Float64 = begin
        z::Float64 = (x - location) / (scale == 0 && x == location ? 1.0 : scale)
        @recipe z::Float64 = _log_scale_residual(x, location, log_scale)
        z
    end
    inv(standardized, z::Float64)::Float64 = location + scale * z

    logpdf(x::Float64)::Float64 = begin
        z::Float64 = standardized(x)
        # At zero scale only the point mass keeps the log Jacobian. Test the
        # supplied coordinate directly so a finite log scale that underflows
        # on exponentiation still represents a positive scale.
        log_density::Float64 = standard.logpdf(z) -
            (scale == 0 && x != location ? 0.0 : log_scale)
        # From a log scale alone: a product with the reciprocal scale where
        # that is representable, selected last, so that the cell of a plate
        # stays arithmetic there; the tails take the other arm.
        representable::Bool = _representable_link(log_scale)
        reciprocal::Float64 = _reciprocal_link(log_scale, representable)
        product::Float64 = (x - location) * reciprocal
        linked::Float64 = standard.logpdf(product)
        @recipe log_density::Float64 = representable ? linked - log_scale :
            standard.logpdf(_standardized_logscale(x - location, log_scale)) -
                (log_scale == -Inf && x != location ? 0.0 : log_scale)
        log_density
    end
    # At an infinite x every tail endpoint is the same constant for every
    # location and scale. Each returns it from a lazy arm and standardizes only
    # in the finite arm: an infinite z has an infinite slope in the scale, which
    # differentiating the standard endpoint multiplies by its zero density
    # (0 * Inf = NaN).
    cdf(x::Float64)::Float64 = x == -Inf ? 0.0 : (x == Inf ? 1.0 :
        standard.cdf(scale == 0 && x == location ? inv(scale) : standardized(x)))
    ccdf(x::Float64)::Float64 = x == Inf ? 0.0 : (x == -Inf ? 1.0 :
        standard.ccdf(scale == 0 && x == location ? inv(scale) : standardized(x)))
    logcdf(x::Float64)::Float64 = x == -Inf ? -Inf : (x == Inf ? 0.0 :
        standard.logcdf(scale == 0 && x == location ? inv(scale) : standardized(x)))
    logccdf(x::Float64)::Float64 = x == Inf ? -Inf : (x == -Inf ? 0.0 :
        standard.logccdf(scale == 0 && x == location ? inv(scale) : standardized(x)))
    quantile(p::Float64)::Float64 = begin
        z::Float64 = standard.quantile(p)
        inv(standardized, z)
    end
end

@kernel normal = location_scale(standard_normal)
@kernel cauchy = location_scale(standard_cauchy)
@kernel laplace = location_scale(standard_laplace)
@kernel logistic = location_scale(standard_logistic)

# `location_scale` binds a zero-parameter standard, so it cannot host the
# df-carrying `standard_student_t`. `student_t` is therefore the explicit
# location-scale wrapper: it reuses the shipped `standard_student_t` density via
# `standard_student_t(nu).<endpoint>` (a df=1 special case is Cauchy). The
# `scale`/`log_scale` dual HAVE route matches the `location_scale` families.
@kernel student_t(nu::Float64, location::Float64, scale::Float64) = begin
    log_scale::Float64 = scale > 0 ? log(scale) : -Inf
    @recipe scale::Float64 = _exp_link(log_scale)

    standardized(x::Float64)::Float64 = begin
        z::Float64 = (x - location) / scale
        @recipe z::Float64 = _log_scale_residual(x, location, log_scale)
        z
    end
    inv(standardized, z::Float64)::Float64 = location + scale * z

    logpdf(x::Float64)::Float64 = begin
        # Guard the division and keep the shared scale adjustment separate.
        # It must have zero slope when the standard density rejects nu.
        base::Float64 = scale > 0 ? standard_student_t(nu).logpdf((x - location) / scale) : -Inf
        adjustment::Float64 = (nu > 0) & (scale > 0) ? log_scale : 0.0
        log_density::Float64 = base - adjustment
        representable::Bool = _representable_link(log_scale)
        reciprocal::Float64 = _reciprocal_link(log_scale, representable)
        product::Float64 = (x - location) * reciprocal
        linked::Float64 = standard_student_t(nu).logpdf(product)
        @recipe log_density::Float64 = nu > 0 && log_scale > -Inf ?
            (representable ? linked :
                standard_student_t(nu).logpdf(_standardized_logscale(x - location, log_scale))) - log_scale :
            -Inf
        log_density
    end
    # An infinite x is the same infinite z for every location and scale; the
    # lazy arms return it as a constant, without the arithmetic whose slope in
    # the scale is infinite where the standard tail's is zero (0 * Inf = NaN).
    cdf(x::Float64)::Float64 = begin
        z::Float64 = x == Inf ? Inf : (x == -Inf ? -Inf : standardized(x))
        standard_student_t(nu).cdf(z)
    end
    ccdf(x::Float64)::Float64 = begin
        z::Float64 = x == Inf ? Inf : (x == -Inf ? -Inf : standardized(x))
        standard_student_t(nu).ccdf(z)
    end
    logcdf(x::Float64)::Float64 = begin
        z::Float64 = x == Inf ? Inf : (x == -Inf ? -Inf : standardized(x))
        standard_student_t(nu).logcdf(z)
    end
    logccdf(x::Float64)::Float64 = begin
        z::Float64 = x == Inf ? Inf : (x == -Inf ? -Inf : standardized(x))
        standard_student_t(nu).logccdf(z)
    end
    quantile(p::Float64)::Float64 = begin
        z::Float64 = standard_student_t(nu).quantile(p)
        inv(standardized, z)
    end
end
"""

function _evaluate_source_bindings(source::AbstractString, names::Tuple)
    parsed = Meta.parseall(source; filename = "distribution-kernel-source.jl")
    expressions = parsed.head === :toplevel ? parsed.args : Any[parsed]
    for expression in expressions
        expression isa LineNumberNode && continue
        Core.eval(@__MODULE__, expression)
    end
    # Julia 1.13 enforces the world age of bindings created by `Core.eval`.
    # Read the freshly authored KernelSpec in the latest world; the returned
    # immutable spec remains ordinary data for every subsequent caller.
    map(name -> Base.invokelatest(getfield, @__MODULE__, name), names)
end

const _LOCATION_SCALE_BINDINGS = _evaluate_source_bindings(
    LOCATION_SCALE_SOURCE,
    (:standard_normal, :standard_cauchy, :standard_laplace, :standard_student_t,
     :standard_logistic,
     :location_scale, :normal, :cauchy, :laplace, :student_t, :logistic),
)
# Each law's docstring opens with its call signature: the parameters in the
# order a positional construction such as `gamma(shape, rate).logpdf(x)` binds
# them. `test/test_law_docs.jl` checks every signature, named binding,
# endpoint list and stated Distributions.jl equivalent against the object.

"""
    standard_normal()

Standard normal law: the same law as `Distributions.Normal()`. It has no
parameters, so its endpoints are called directly, as in
`standard_normal.logpdf(z)`.

Endpoints: `logpdf(z)`, `cdf(z)`, `ccdf(z)`, `logcdf(z)`, `logccdf(z)`,
`quantile(p)`.
"""
const standard_normal = _LOCATION_SCALE_BINDINGS[1]

"""
    standard_cauchy()

Standard Cauchy law: the same law as `Distributions.Cauchy()`. It has no
parameters, so its endpoints are called directly, as in
`standard_cauchy.logpdf(z)`.

Endpoints: `logpdf(z)`, `cdf(z)`, `ccdf(z)`, `logcdf(z)`, `logccdf(z)`,
`quantile(p)`.
"""
const standard_cauchy = _LOCATION_SCALE_BINDINGS[2]

"""
    standard_laplace()

Standard Laplace law, with density `exp(-abs(z)) / 2`: the same law as
`Distributions.Laplace()`. It has no parameters, so its endpoints are called
directly, as in `standard_laplace.logpdf(z)`.

Endpoints: `logpdf(z)`, `cdf(z)`, `ccdf(z)`, `logcdf(z)`, `logccdf(z)`,
`quantile(p)`.
"""
const standard_laplace = _LOCATION_SCALE_BINDINGS[3]

"""
    standard_student_t(nu)

Student-t law with `nu > 0` degrees of freedom, location 0 and scale 1: the
same law as `Distributions.TDist(nu)`. `nu = Inf` gives the standard normal
law.

Endpoints: `logpdf(z)`, `cdf(z)`, `ccdf(z)`, `logcdf(z)`, `logccdf(z)`,
`quantile(p)`.
"""
const standard_student_t = _LOCATION_SCALE_BINDINGS[4]

"""
    standard_logistic()

Standard logistic law, whose CDF is the logistic sigmoid: the same law as
`Distributions.Logistic()`. It has no parameters, so its endpoints are called
directly, as in `standard_logistic.logpdf(z)`.

Endpoints: `logpdf(z)`, `cdf(z)`, `ccdf(z)`, `logcdf(z)`, `logccdf(z)`,
`quantile(p)`.
"""
const standard_logistic = _LOCATION_SCALE_BINDINGS[5]

"""
    location_scale(standard)

Location-scale family of a parameter-free standard law. Binding the standard
law, outside a kernel, gives the law of `location + scale * z` for `z` drawn
from `standard`, with parameters `(location, scale)` and `scale > 0`.
`normal`, `cauchy`, `laplace` and `logistic` are
`location_scale(standard_normal)` and its siblings, bound once at top level;
a model's own family is bound the same way, as in
`const my_law = location_scale(my_standard)`.

Named bindings: `log_scale`, the logarithm of `scale`, in place of `scale`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`, and `standardized(x)`, which is `(x - location) / scale`.
"""
const location_scale = _LOCATION_SCALE_BINDINGS[6]

"""
    normal(location, scale)

Normal law with mean `location` and standard deviation `scale > 0`: the same
law as `Distributions.Normal(location, scale)`.

Named bindings: `log_scale`, the logarithm of `scale`, in place of `scale`,
as in `normal(; location = μ, log_scale = log_σ).logpdf(x)`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`, and `standardized(x)`, which is `(x - location) / scale`.
"""
const normal = _LOCATION_SCALE_BINDINGS[7]

"""
    cauchy(location, scale)

Cauchy law with location `location` and scale `scale > 0`: the same law as
`Distributions.Cauchy(location, scale)`.

Named bindings: `log_scale`, the logarithm of `scale`, in place of `scale`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`, and `standardized(x)`, which is `(x - location) / scale`.
"""
const cauchy = _LOCATION_SCALE_BINDINGS[8]

"""
    laplace(location, scale)

Laplace law with location `location` and scale `scale > 0`, the mean absolute
deviation: the same law as `Distributions.Laplace(location, scale)`.

Named bindings: `log_scale`, the logarithm of `scale`, in place of `scale`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`, and `standardized(x)`, which is `(x - location) / scale`.
"""
const laplace = _LOCATION_SCALE_BINDINGS[9]

"""
    student_t(nu, location, scale)

Student-t law with `nu > 0` degrees of freedom, location `location` and scale
`scale > 0`: the law of `location + scale * t` for `t` drawn from
`Distributions.TDist(nu)`, which Distributions.jl writes
`Distributions.TDist(nu) * scale + location`. The degrees of freedom come
first. `scale` is not the standard deviation, which is
`scale * sqrt(nu / (nu - 2))` for `nu > 2`.

Named bindings: `log_scale`, the logarithm of `scale`, in place of `scale`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`, and `standardized(x)`, which is `(x - location) / scale`.
"""
const student_t = _LOCATION_SCALE_BINDINGS[10]

"""
    logistic(location, scale)

Logistic law with location `location` and scale `scale > 0`: the same law as
`Distributions.Logistic(location, scale)`.

Named bindings: `log_scale`, the logarithm of `scale`, in place of `scale`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`, and `standardized(x)`, which is `(x - location) / scale`.
"""
const logistic = _LOCATION_SCALE_BINDINGS[11]

# Compatibility names for existing consumers.  These are views of the shared
# object graphs, not separately authored formulas.
const NORMAL_LOGDENSITY_SOURCE = LOCATION_SCALE_SOURCE
const CAUCHY_LOGDENSITY_SOURCE = LOCATION_SCALE_SOURCE
const NORMAL_LOGDENSITY = extract(normal;
    have = (:x, :location, :scale), want = :logpdf)
const CAUCHY_LOGDENSITY = extract(cauchy;
    have = (:x, :location, :scale), want = :logpdf)
const LAPLACE_LOGDENSITY = extract(laplace;
    have = (:x, :location, :scale), want = :logpdf)

# Keep scalar half-family priors as one named call in generated PPL programs.
# The prepared endpoint is shared, so a density evaluation never prepares the
# distribution graph again. Support is checked by the PPL's existing guard or
# positive-coordinate transform before these on-support calls are reached.
const _HALF_NORMAL_BASE = ReactiveKernels._kernel_latest_prepared(prepare(NORMAL_LOGDENSITY))
const _HALF_CAUCHY_BASE = ReactiveKernels._kernel_latest_prepared(prepare(CAUCHY_LOGDENSITY))
ReactiveKernels.@_record_source @inline _half_normal_logpdf_on_support(x::Float64, scale::Float64) =
    _HALF_NORMAL_BASE(x, 0.0, scale) + log(2)
ReactiveKernels.@_record_source @inline _half_cauchy_logpdf_on_support(x::Float64, scale::Float64) =
    _HALF_CAUCHY_BASE(x, 0.0, scale) + log(2)

# `p` and `logit` are the two equivalent success-probability HAVE routes.
# `logpdf` carries a route per HAVE: the planner picks whichever is directly
# reachable (each is a self-contained fused recipe at cost 1.0, so the native
# route always beats the cross route, which must first derive the other
# parameter at cost 2.0 — verified with `explain(plan(...))`).
#
#   - logit HAVE (logistic models): `-log1pexp(ifelse(observed, -logit, logit))`
#     is the stable log-sum-exp form, exact for saturating logits. Selecting the
#     SIGN before the single `log1pexp` differentiates only the selected term.
#     `logp = -log1pexp(-logit)` / `log1mp = -log1pexp(logit)` remain as their
#     own extractable public object ports; the endpoint inlines the equivalent
#     sign-selected form so they stay off the `logpdf` recipe (keeping the p HAVE
#     route selectable) while a consumer can still WANT `logp`/`log1mp` directly.
#   - p HAVE (direct-probability models, e.g. dogs_hierarchical's
#     `a^prev_shock · b^prev_avoid`): compute the log-probability DIRECTLY from
#     `p`, never forming `logit`. `logit = log(p) - log1p(-p)` has an unbounded
#     derivative at `p ∈ {0, 1}`, so routing a p HAVE through it makes the
#     reverse gradient `0 · ±Inf = NaN` at an exact boundary even though the
#     primal is finite (e.g. p = 1, observed = true has logpdf log(1) = 0).
#     The branch is LAZY (`observed ? log(p) : log1p(-p)`): only the selected
#     side is evaluated and differentiated, so the complement's singular log
#     never runs (CONTRIBUTING.md). Exact impossible events (p = 1 &
#     observed = false, p = 0 & observed = true) still return -Inf.
ReactiveKernels.@_record_source @inline _log_half_eps() = log(eps(Float64) / 2)

# log(1 - exp(-exp(t))) is also the log survival of a reflected Gumbel
# variate. Below exp(t) = eps()/2, its value and slope round to t and 1.
ReactiveKernels.@_record_source @inline function _log1mexp_negexp_value(t)
    if t >= log(log(2.0))
        return log1p(-exp(-exp(t)))
    elseif t < _log_half_eps()
        return t
    end
    return log(-expm1(-exp(t)))
end

# The value with its slope, sharing exp(t) and the one further exponential of
# each regime. A recorded function, so the rule's graph below is a straight
# line: a cut with a lazy branch of its own is compiled as one region with its
# argument check inside, which a source backend cannot run at the call site
# of a rule called under a condition that depends on data (an observed
# Bernoulli's arm).
ReactiveKernels.@_record_source @inline function _log1mexp_negexp_joint(t)
    t < _log_half_eps() && return (t, 1.0)
    t > _log_max_float() && return (-0.0, 0.0)
    x = exp(t)
    if x < log(2.0)
        p = -expm1(-x)
        return (log(p), (x / p) * (1 - p))
    end
    q = exp(-x)
    # x*q can still be representable after q becomes subnormal.
    slope = q < floatmin(Float64) ? exp(t - x) : x * q
    return (log1p(-q), slope / (1 - q))
end

@kernel _log1mexp_negexp_graph(t::Float64) = begin
    value::Float64 = _log1mexp_negexp_value(t)
    @recipe (value, partial::Float64) = _log1mexp_negexp_joint(t)
    return value, partial
end
const _log1mexp_negexp = scalar_derivative_rule(_log1mexp_negexp_graph;
    primal = :value, partials = (t = :partial,), name = :_log1mexp_negexp)

# `probit` HAVE: P(observed) is the normal CDF at the predictor for a success
# and at its negative for a failure, so one log CDF at the signed predictor
# scores either outcome. Its rule's slope stays finite where `p` rounds to 0
# or 1.
const BERNOULLI_KERNEL_SOURCE = raw"""
using ReactiveKernels: rk_log1pexp
using ReactiveKernelsDistributionKernels.DistributionKernelSources: _log1mexp_negexp, _normal_cdf, _standard_normal_logcdf
using SpecialFunctions: erfcinv

import LogExpFunctions

@kernel bernoulli(p::Float64) = begin
    logit::Float64 = log(p) - log1p(-p)
    @recipe p::Float64 = LogExpFunctions.logistic(logit)
    cloglog::Float64 = log(-log1p(-p))
    @recipe p::Float64 = LogExpFunctions.cexpexp(cloglog)
    probit::Float64 = -sqrt(2) * erfcinv(2p)
    @recipe p::Float64 = _normal_cdf(probit)
    logp::Float64 = -rk_log1pexp(-logit)
    log1mp::Float64 = -rk_log1pexp(logit)

    logpdf(observed::Bool)::Float64 = begin
        lp::Float64 = -rk_log1pexp(ifelse(observed, -logit, logit))
        @recipe lp::Float64 = observed ? log(p) : log1p(-p)
        @recipe lp::Float64 = observed ? _log1mexp_negexp(cloglog) : -exp(cloglog)
        @recipe lp::Float64 = _standard_normal_logcdf(ifelse(observed, probit, -probit))
        lp
    end
    cdf(observed::Bool)::Float64 = ifelse(observed, 1.0, 1 - p)
    quantile(q::Float64)::Bool = q > 1 - p
end
"""

const LOGNORMAL_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: _normal_logccdf, _exp_link
using ReactiveKernels: @additive_endpoints

@additive_endpoints logpdf (logkernel, lognormalizer) (x,) @kernel lognormal(location::Float64, scale::Float64) = begin
    log_scale::Float64 = log(scale)
    @recipe scale::Float64 = _exp_link(log_scale)

    standardized_log(x::Float64)::Float64 = begin
        x > 0 ? (log(x) - location) / scale : NaN
    end
    inv(standardized_log, z::Float64)::Float64 = exp(location + scale * z)

    # Off the support (x <= 0) the density is the constant -Inf in every
    # parameter, so its slope there is zero. With log(x) = -Inf the normal law's
    # standardized value had an infinite slope in the location and scale, which
    # a mixture weighs by the component's zero weight (0 * Inf = NaN). The
    # density is computed at a finite placeholder log(x) = 0 there instead and
    # not selected. The selection, not arithmetic, supplies the -Inf: a
    # zero-scale normal law is +Inf at its location, so `density - Inf` would be
    # NaN at location 0.
    # The Normal law of the logarithm takes this law's scale and log scale as
    # they are. Called with the scale alone it would bring its own logarithm,
    # and with it a conversion of the log scale at the cost of an ordinary
    # recipe.
    logpdf(x::Float64)::Float64 = begin
        log_x::Float64 = x <= 0 ? 0.0 : log(x)
        density::Float64 = normal(; location, scale, log_scale).logpdf(log_x) - log_x
        x <= 0 ? -Inf : density
    end
    cdf(x::Float64)::Float64 = begin
        log_x::Float64 = x <= 0 ? -Inf : log(x)
        normal(; location, scale, log_scale).cdf(log_x)
    end
    ccdf(x::Float64)::Float64 = begin
        log_x::Float64 = x <= 0 ? -Inf : log(x)
        normal(; location, scale, log_scale).ccdf(log_x)
    end
    logcdf(x::Float64)::Float64 = begin
        log_x::Float64 = x <= 0 ? -Inf : log(x)
        normal(; location, scale, log_scale).logcdf(log_x)
    end
    logccdf(x::Float64)::Float64 = begin
        log_x::Float64 = x <= 0 ? -Inf : log(x)
        normal(; location, scale, log_scale).logccdf(log_x)
    end
    quantile(p::Float64)::Float64 = begin
        z::Float64 = standard_normal.quantile(p)
        inv(standardized_log, z)
    end
end
"""

const EXPONENTIAL_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: _exp_link, _reciprocal_link, _representable_link, _standardized_logscale
using LogExpFunctions: log1mexp

@kernel exponential(scale::Float64) = begin
    log_scale::Float64 = log(scale)
    @recipe scale::Float64 = _exp_link(log_scale)

    logpdf(x::Float64)::Float64 = begin
        log_density::Float64 = x < 0 ? -Inf : -log_scale - x / scale
        # From a log scale alone (see `_reciprocal_link`).
        representable::Bool = _representable_link(log_scale)
        reciprocal::Float64 = _reciprocal_link(log_scale, representable)
        @recipe log_density::Float64 = representable ?
            (x < 0 ? -Inf : -log_scale - x * reciprocal) :
            (x < 0 || x == Inf ? -Inf : -log_scale - _standardized_logscale(x, log_scale))
        log_density
    end
    # At x = Inf, x / scale has an infinite slope in the scale; the lazy arm
    # keeps it from meeting exp's zero slope (0 * Inf = NaN).
    cdf(x::Float64)::Float64 = x < 0 ? 0.0 : (x == Inf ? 1.0 : -expm1(-x / scale))
    ccdf(x::Float64)::Float64 = x < 0 ? 1.0 : (x == Inf ? 0.0 : exp(-x / scale))
    # log1mexp keeps the log CDF's relative accuracy once the CDF rounds to 1,
    # where log(-expm1(-u)) returns 0.
    logcdf(x::Float64)::Float64 =
        x <= 0 ? -Inf : (x == Inf ? 0.0 : log1mexp(-x / scale))
    logccdf(x::Float64)::Float64 = x < 0 ? 0.0 : (x == Inf ? -Inf : -x / scale)
    quantile(p::Float64)::Float64 = -scale * log1p(-p)
end
"""

const GEOMETRIC_KERNEL_SOURCE = raw"""
using LogExpFunctions: log1pexp

@kernel geometric(p::Float64) = begin
    logitp::Float64 = log(p) - log1p(-p)
    @recipe p::Float64 = 1 / (1 + exp(-logitp))
    logp::Float64 = -log1pexp(-logitp)
    log1mp::Float64 = -log1pexp(logitp)

    logpdf(observed::Int)::Float64 =
        ifelse(observed >= 0, logp + ifelse(observed == 0, 0.0, observed * log1mp), -Inf)
    cdf(observed::Int)::Float64 =
        ifelse(observed >= 0, -expm1((observed + 1) * log1mp), 0.0)
    quantile(q::Float64)::Int =
        max(0, ceil(Int, log1p(-q) / log1mp) - 1)
end
"""

const UNIFORM_KERNEL_SOURCE = raw"""
@kernel uniform(lower::Float64, upper::Float64) = begin
    width::Float64 = upper - lower
    valid_bounds::Bool = lower < upper

    logpdf(x::Float64)::Float64 = begin
        valid::Bool = valid_bounds & (x >= lower) & (x <= upper)
        valid ? -log(width) : -Inf
    end
    cdf(x::Float64)::Float64 = begin
        within::Float64 = (x - lower) / width
        ifelse(x < lower, 0.0, ifelse(x >= upper, 1.0, within))
    end
    ccdf(x::Float64)::Float64 =
        x < lower ? 1.0 : (x >= upper ? 0.0 : (upper - x) / width)
    quantile(p::Float64)::Float64 = lower + p * width
end
"""

const MVNORMAL_KERNEL_SOURCE = raw"""
using LinearAlgebra: LowerTriangular, Symmetric, cholesky, diag, dot

@kernel mvnormal(
        μ::Vector{Float64}, covariance::Matrix{Float64},
        chol::Matrix{Float64}, precision::Matrix{Float64},
        precision_chol::Matrix{Float64}) = begin
    cov_factorization = cholesky(Symmetric(covariance))
    half_logdet_cov::Float64 = sum(log, diag(cov_factorization.factors))
    @recipe half_logdet_cov::Float64 = sum(log, diag(chol))

    precision_factorization = cholesky(Symmetric(precision))
    @recipe half_logdet_cov::Float64 =
        -sum(log, diag(precision_factorization.factors))
    @recipe half_logdet_cov::Float64 = -sum(log, diag(precision_chol))

    logpdf(x::Vector{Float64})::Float64 = begin
        centered::Vector{Float64} = x .- μ

        covariance_solved::Vector{Float64} = cov_factorization \ centered
        quadratic::Float64 = dot(centered, covariance_solved)

        whitened::Vector{Float64} = LowerTriangular(chol) \ centered
        @recipe quadratic::Float64 = sum(abs2, whitened)

        precision_scaled::Vector{Float64} = precision * centered
        @recipe quadratic::Float64 = dot(centered, precision_scaled)

        precision_factor_scaled::Vector{Float64} =
            transpose(LowerTriangular(precision_chol)) * centered
        @recipe quadratic::Float64 = sum(abs2, precision_factor_scaled)

        -0.5 * length(x) * log(2π) - half_logdet_cov - 0.5 * quadratic
    end
end
"""

const AR1_KERNEL_SOURCE = raw"""
@kernel ar1(μ::Float64, ϕ::Float64, scale::Float64) = begin
    log_scale::Float64 = log(scale)

    logpdf(x::Vector{Float64})::Float64 = begin
        centered::Vector{Float64} = x .- μ
        previous::Vector{Float64} = centered[1:(length(centered) - 1)]
        current::Vector{Float64} = centered[2:length(centered)]
        innovations::Vector{Float64} = current .- ϕ .* previous
        transition_ss::Float64 = sum(abs2, innovations)
        valid::Bool = abs(ϕ) < 1
        one_minus_ϕ2::Float64 = 1 - ϕ^2
        initial_ss::Float64 = one_minus_ϕ2 * sum(abs2, centered[1:1])
        valid ?
            (-0.5 * length(x) * log(2π) - length(x) * log_scale +
             0.5 * log(one_minus_ϕ2) -
             0.5 * (initial_ss + transition_ss) / scale^2) :
            -Inf
    end
end
"""

const CATEGORICAL_LOGIT_KERNEL_SOURCE = raw"""
using LogExpFunctions: logsumexp

@kernel categorical_logit(logits::AbstractVector{Float64}) = begin
    log_normalizer::Float64 = logsumexp(logits)
    logpdf(observed::Int)::Float64 = logits[observed] - log_normalizer
end
"""

# Reference-coded softmax categorical: takes only the C-1 NONREFERENCE logits
# and treats class 1 as the implicit zero-logit reference, so a consumer never
# materializes the padded [0; logits] column. `ifelse`/`max` keep the observed
# lookup straight-line (class 1 reads a safe dummy index and selects 0.0), and
# `logaddexp(0, logsumexp(x))` is the stable normalizer over the implicit
# reference — the reference coding lives inside the object, not in the model.
const CATEGORICAL_LOGIT_REF_KERNEL_SOURCE = raw"""
using LogExpFunctions: logaddexp, logsumexp

@kernel categorical_logit_ref(nonreference_logits::AbstractVector{Float64}) = begin
    log_normalizer::Float64 = logaddexp(0.0, logsumexp(nonreference_logits))
    logpdf(observed::Int)::Float64 =
        (observed == 1 ? 0.0 : nonreference_logits[observed - 1]) - log_normalizer
end
"""

# The upper and lower Poisson tails are opposite projections of one
# incomplete gamma evaluation. Their rate partials are the boundary mass
# with opposite signs. The real-valued cutoff enters through floor.
ReactiveKernels.@_record_source function _poisson_tail_probability(observed, rate, upper)
    tails = SpecialFunctions.gamma_inc(floor(observed) + 1.0, rate)
    return Float64(upper ? first(tails) : last(tails))
end

# For large counts the three terms in k log(rate) - rate - log(k!) lose
# precision near the mean. Write them as the Poisson deviance plus the
# Stirling correction. The series for log(1+d) - d uses v = d/(2+d);
# the near-mean branch has |v| < 1/7.
ReactiveKernels.@_record_source function _poisson_boundary_mass(k, rate)
    mass = 0.0
    if k == 0
        mass = exp(-rate)
    elseif rate != Inf && isfinite(k)
        if k < 16
            mass = exp(k * log(rate) - rate - SpecialFunctions.loggamma(k + 1.0))
        else
            d = (rate - k) / k
            dev = 0.0
            if abs(d) < 0.25
                v = d / (2.0 + d)
                v2 = v * v
                dev = -d * v
                term = 2.0 * v * v2
                n = 3
                while abs(term) > eps(Float64) * abs(dev)
                    dev += term / n
                    term *= v2
                    n += 2
                end
            else
                dev = log(rate / k) - d
            end
            h = inv(k)
            q = h * h
            correction = h * (1/12 + q * (-1/360 + q * (1/1260 + q * (-1/1680 + q/1188))))
            mass = exp(k * dev - correction) / (sqrt(2π) * sqrt(k))
        end
    end
    return mass
end

@kernel _poisson_tail_graph(rate::Float64, observed::Real, upper::Bool) = begin
    probability::Float64 = _poisson_tail_probability(observed, rate, upper)
    mass::Float64 = _poisson_boundary_mass(Float64(floor(observed)), rate)
    slope::Float64 = upper ? mass : -mass
    d_observed::Float64 = 0.0
    d_upper::Float64 = 0.0
    return probability, slope, d_observed, d_upper
end
const _poisson_tail = scalar_derivative_rule(_poisson_tail_graph;
    primal = :probability, partials = (rate = :slope, observed = :d_observed, upper = :d_upper),
    name = :poisson_tail)

# Discrete count family. `log_rate` is the canonical GLM/log-link HAVE route;
# `rate` is the equivalent linear representation. Poisson has no closed-form
# quantile (discrete inversion needs an iterative search, which is not a pure
# straight-line endpoint), so only `logpdf` and `cdf` are exposed. `cdf` is the
# regularized upper incomplete gamma Q(k+1, λ).
const POISSON_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma, _integer_observation, _poisson_tail

using ReactiveKernels: @additive_endpoints

@additive_endpoints logpdf (logkernel, lognormalizer) (observed,) @kernel poisson(rate::Float64) = begin
    log_rate::Float64 = log(rate)
    @recipe rate::Float64 = exp(log_rate)

    logpdf(observed::Real)::Float64 = begin
        # At an infinite rate the linear term dominates the log term.
        # Keep the factorial outside this guard so it still splits off.
        lp::Float64 =
            _integer_observation(observed) && observed >= 0 ?
                (observed == 0 ? -rate :
                    (rate == Inf ? -rate : observed * log_rate - rate) -
                    loggamma(observed + 1.0)) : -Inf
        @recipe lp::Float64 =
            _integer_observation(observed) && observed >= 0 ?
                (observed == 0 ? -rate :
                    (rate == Inf ? -rate : observed * log(rate) - rate) -
                    loggamma(observed + 1.0)) : -Inf
        lp
    end
    # All endpoints share one observation port. At a real-valued CDF boundary
    # the last included count is floor(observed); the density still requires
    # an integer. Handle infinite bounds before forming the gamma argument.
    cdf(observed::Real)::Float64 =
        observed >= 0 ? (observed == Inf ? 1.0 :
            _poisson_tail(rate, observed, false)) :
            (isnan(observed) ? NaN : 0.0)
    ccdf(observed::Real)::Float64 =
        observed >= 0 ? (observed == Inf ? 0.0 :
            _poisson_tail(rate, observed, true)) :
            (isnan(observed) ? NaN : 1.0)

end
"""

# Continuous positive family with the conjugate shape/rate boundary. The rate is
# authoritative via `rate`/`log_rate`/`scale`: supplying any one selects that
# route while the others become derived views. `logpdf` uses `log_rate` directly
# for the normalization so no `log(exp(log_rate))` round trip enters the plan.
# Keep the rate and log-rate calculations as independent graph recipes. A
# supplied coordinate can then select its density before graph expansion,
# while both recipes share the observation logarithm and shape normalizer.
# The density of a supplied rate reads the law's `rate` and `log_rate`: a cell
# bound with both takes neither a logarithm nor an exponential.
# The two density kernels declare no argument types. Every argument is a
# declared formal or a typed local of the law that calls them, so a
# declaration here would only check those values again; and a call whose check
# reads several values a cell computes independently (the observation's
# logarithm, the log rate, the shape's log gamma) is evaluated whole in every
# cell, checks first (RK 0.1.448), where a log coordinate that every cell
# shares would be converted in every cell.
@kernel _gamma_rate_logpdf(x, shape, rate, log_rate, log_shape_gamma, log_x) = begin
    value::Float64 = (x >= 0 || isnan(x)) & (shape > 0) & (log_rate > -Inf) ?
        (x == Inf ? -Inf : shape * log_rate - log_shape_gamma +
         (x == 0 && shape == 1 ? 0.0 : (shape - 1) * log_x) - rate * x) : -Inf
end

# Subtracting a rate larger than half the spacing at floatmax can bring
# an overflowing shape quotient back into the finite range.
ReactiveKernels.@_record_source @inline _gamma_direct_log_rate_max() = log(eps(floatmax(Float64)) / 2)

# Positive observations in the log-rate tails. Keeping log(x) inside the
# rule lets the ordinary arm's reverse pass omit its value when unused.
# Use the natural logarithm here: converting from log2 can tip a finite
# rate-observation product over the Float64 overflow boundary.
# The rule's graph is a straight line over three recorded functions, which
# hold the choices between the two forms of the product, of the density and
# of the observation's slope. A cut with a lazy branch of its own is compiled
# as one region with its argument checks inside, which a source backend cannot
# run at the call site of a rule called under a condition that depends on
# data, as this rule is.
ReactiveKernels.@_record_source @inline function _gamma_beyond_product(x, log_rate, log_product)
    return _representable_log_scale(log_rate) ? exp(log_rate) * x : exp(log_product)
end
ReactiveKernels.@_record_source @inline function _gamma_beyond_value(shape, log_rate,
        log_shape_gamma, log_x, log_product, product)
    return _representable_log_scale(log_rate) ?
        shape * log_rate - log_shape_gamma + (shape - 1) * log_x - product :
        shape * log_product - log_x - log_shape_gamma - product
end
# At small rates the product can underflow even while the rate is
# representable. At large rates subtract in units of sqrt(rate). Even if
# both terms of (shape - 1)/x - rate overflow, their difference can fit.
ReactiveKernels.@_record_source @inline function _gamma_beyond_slope(x, shape, log_rate, product)
    log_rate < 0 && return (shape - 1) / x - exp(log_rate)
    log_rate <= 2 * _log_max_float() || return (shape - 1 - product) / x
    root_rate = exp(log_rate / 2)
    return ((shape - 1) / (x * root_rate) - root_rate) * root_rate
end

@kernel _gamma_beyond_logpdf_graph(x::Float64, shape::Float64, log_rate::Float64,
        log_shape_gamma::Float64) = begin
    log_x::Float64 = log(x)
    log_product::Float64 = log_rate + log_x
    product::Float64 = _gamma_beyond_product(x, log_rate, log_product)
    value::Float64 = _gamma_beyond_value(shape, log_rate, log_shape_gamma, log_x,
        log_product, product)
    d_x::Float64 = _gamma_beyond_slope(x, shape, log_rate, product)
    d_shape::Float64 = log_product
    d_log_rate::Float64 = shape - product
    d_log_shape_gamma::Float64 = -1.0
    return value, d_x, d_shape, d_log_rate, d_log_shape_gamma
end
const _gamma_beyond_logpdf = scalar_derivative_rule(_gamma_beyond_logpdf_graph;
    primal = :value,
    partials = (x = :d_x, shape = :d_shape, log_rate = :d_log_rate,
                log_shape_gamma = :d_log_shape_gamma),
    name = :_gamma_beyond_logpdf)

@kernel _gamma_linked_logpdf(x, shape, log_rate, log_shape_gamma, log_x) = begin
    # The rate where it is representable: the reciprocal scale of `-log_rate`,
    # stated, read and costed as a density's reciprocal is (see
    # `_reciprocal_link`). Select the ordinary density where its observation
    # slope can subtract the rate directly.
    @recipe (cost = 0.5) representable::Bool = _representable_log_scale(log_rate)
    @recipe (cost = 1.0) converted_rate::Float64 =
        exp(ifelse(representable, log_rate, 0.0))
    direct::Bool = representable && log_rate <= _gamma_direct_log_rate_max()
    value::Float64 = direct ?
        ((x >= 0 || isnan(x)) & (shape > 0) ?
            (x == Inf ? -Inf : shape * log_rate - log_shape_gamma +
                (x == 0 && shape == 1 ? 0.0 : (shape - 1) * log_x) - converted_rate * x) : -Inf) :
        ((x >= 0 || isnan(x)) & (shape > 0) & (log_rate > -Inf) ?
            (x == Inf ? -Inf : x == 0 ?
                # Preserve the observation derivative at a finite density boundary.
                shape * log_rate - log_shape_gamma + (shape == 1 ? 0.0 : (shape - 1) * log_x) -
                    _split_scale_product(x, log_rate) :
                _gamma_beyond_logpdf(x, shape, log_rate, log_shape_gamma)) : -Inf)
end

const GAMMA_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma, _gamma_log_tail, _gamma_linked_logpdf, _gamma_rate_logpdf, _exp_link
using SpecialFunctions: gamma_inc, gamma_inc_inv

@kernel gamma(shape::Float64, rate::Float64) = begin
    log_shape_gamma::Float64 = shape > 0 ? loggamma(shape) : Inf
    # The log-rate view is also a captured density input. Guard its
    # undefined arithmetic before it reaches the rejecting logpdf arm.
    log_rate::Float64 = rate > 0 ? log(rate) : -Inf
    @recipe rate::Float64 = _exp_link(log_rate)
    scale::Float64 = 1 / rate
    @recipe rate::Float64 = 1 / scale
    log_scale::Float64 = scale > 0 ? log(scale) : NaN
    @recipe scale::Float64 = _exp_link(log_scale)
    @recipe log_rate::Float64 = -log_scale
    mu::Float64 = shape / rate
    log_mu::Float64 = mu > 0 ? log(mu) : NaN
    @recipe mu::Float64 = _exp_link(log_mu)
    log_shape::Float64 = shape > 0 ? log(shape) : -Inf
    @recipe log_rate::Float64 = log_shape - log_mu
    @recipe rate::Float64 = shape / mu

    logpdf(x::Float64)::Float64 = begin
        # This input-only term can bind once even when shape selects the
        # zero-observation density branch. Guard zero as well: the finite
        # unit-shape density must not differentiate an unused singular log.
        log_x::Float64 = x <= 0 ? -Inf : log(x)
        lp::Float64 = _gamma_linked_logpdf(x, shape, log_rate, log_shape_gamma, log_x)
        @recipe lp::Float64 = _gamma_rate_logpdf(x, shape, rate, log_rate, log_shape_gamma, log_x)
        lp
    end
    # Off the support and at x = Inf the tails are constant; the lazy arms
    # return them before rate * x, whose slope in the rate is infinite there.
    cdf(x::Float64)::Float64 =
        x <= 0 ? 0.0 : (x == Inf ? 1.0 : first(gamma_inc(shape, rate * x)))
    ccdf(x::Float64)::Float64 =
        x <= 0 ? 1.0 : (x == Inf ? 0.0 : last(gamma_inc(shape, rate * x)))
    logcdf(x::Float64)::Float64 = x <= 0 ? -Inf : (x == Inf ? 0.0 :
        _gamma_log_tail(shape, rate * x, log_shape_gamma, false))
    logccdf(x::Float64)::Float64 = x <= 0 ? 0.0 : (x == Inf ? -Inf :
        _gamma_log_tail(shape, rate * x, log_shape_gamma, true))
    quantile(p::Float64)::Float64 = gamma_inc_inv(shape, p, 1 - p) / rate
end
"""

# One exponential supplies both sides of a mean logit. Differentiating the
# signed branch also gives the common slope at eta == 0.
ReactiveKernels.@_record_source @inline function _beta_logit_shapes(eta, precision)
    positive = eta > 0
    odds = exp(ifelse(positive, -eta, eta))
    denominator = 1 + odds
    alpha = precision * (ifelse(positive, 1.0, odds) / denominator)
    beta = precision * (ifelse(positive, odds, 1.0) / denominator)
    return alpha, beta, odds
end

# The mean a logit states and its complement, each from that exponential, so
# neither their values nor their derivatives subtract rounded numbers. The
# reverse derivative of `logistic(eta)` is `mu * (1 - mu)` formed from the
# rounded `1 - mu`: 4 % off at a logit of 36, and NaN where its exponential
# overflows. A law derives its own parameters from a logit through these.
ReactiveKernels.@_record_source @inline function _logit_mean(eta)
    positive = eta > 0
    odds = exp(ifelse(positive, -eta, eta))
    return ifelse(positive, 1.0, odds) / (1 + odds)
end
ReactiveKernels.@_record_source @inline function _logit_mean_complement(eta)
    positive = eta > 0
    odds = exp(ifelse(positive, -eta, eta))
    return ifelse(positive, odds, 1.0) / (1 + odds)
end

# Below the smallest normal shape, a reciprocal shape in the ordinary beta
# derivative can overflow. The shifted recurrence uses its supplied log odds.
ReactiveKernels.@_record_source @inline _min_normal_shape() = floatmin(Float64)

# A stand-in for `value - logbeta(a, b)` at an end of the interval, where both
# shapes are above `_large_shape()`. `logbeta` of SpecialFunctions 2.9.2 overflows
# for two finite shapes of about 2.6e305: `logbeta(1e306, 1e306)` is NaN, and the
# density at an end was -Inf - NaN. No repair of it is planned (KB row 13oe6fq).
# test_positive_families.jl fails once the two calls are right: then this goes.
# It is the leading part of Stirling's formula. The rest is below the rounding of
# shapes this large. Each part is added on its own, since their sum can overflow.
ReactiveKernels.@_record_source @inline _large_shape() = 1.0e290
ReactiveKernels.@_record_source @inline _subtract_large_logbeta(value, a, b) =
    value + a * log1p(b / a) + b * log1p(a / b)

# Whether the rows of a plate can share the normalization of these two shapes.
# Its slopes, summed over many rows and times a shape, are then still finite.
ReactiveKernels.@_record_source @inline _shares_logbeta(a, b) =
    1.0e-290 <= min(a, b) && max(a, b) <= _large_shape()

# The logarithm of `x^(a - 1) * (1 - x)^(b - 1)`. At an end one power is infinite or
# zero, and 1 where its shape is one: its slope by that shape is `log(0)`, which
# `xlogy` keeps. It takes the end as a number, since the slope by x is not 0 / 0.
ReactiveKernels.@_record_source @inline _beta_powers(x, a, b) =
    (x == 0 && a == 1 ? LogExpFunctions.xlogy(a - 1, 0.0) : (a - 1) * log(x)) +
    (x == 1 && b == 1 ? LogExpFunctions.xlogy(b - 1, 0.0) : (b - 1) * log1p(-x))

# Continuous unit-interval family with two positive shapes. `cdf` is the
# regularized incomplete beta I_x(a, b); `quantile` its inverse.
@kernel _beta_linked_logpdf(x::Float64, logit_mu::Float64, precision::Float64) = begin
    # An ordinary row reads `log_x`, `log1m_x`, the shapes and the normalization.
    # A plate binds the logarithms with the observations. With default bounds
    # checks the shapes and normalization precede the loop. With forced checks
    # the loop over the bound BitVector computes them inside it.
    # The steps without a cost are parts of this one way, for the planner too.
    ordinary::Bool = _min_normal_shape() <= x && x < 1
    log_x::Float64 = ordinary ? log(x) : 0.0
    log1m_x::Float64 = ordinary ? log1p(-x) : 0.0
    @recipe (cost = 0) given::Bool = 0 < precision && precision < Inf && -Inf < logit_mu && logit_mu < Inf
    @recipe (cost = 0) shapes = _beta_logit_shapes(given ? logit_mu : 0.0, given ? precision : 1.0)
    @recipe (cost = 0) shared_a::Float64 = shapes[1]
    @recipe (cost = 0) shared_b::Float64 = shapes[2]
    @recipe (cost = 0) shared_odds::Float64 = shapes[3]
    @recipe (cost = 0) a_minus_one::Float64 = shared_a - 1
    @recipe (cost = 0) b_minus_one::Float64 = shared_b - 1
    @recipe (cost = 0) usual::Bool = given && 1.0e-290 <= shared_odds && _shares_logbeta(shared_a, shared_b)
    @recipe (cost = 0) shared_normalization::Float64 = usual ? -logbeta(shared_a, shared_b) : 0.0
    # Infinite log odds leave a shape of zero, and NaN log odds no shape. Finite
    # ones leave two positive shapes, also where one is too small for a Float64.
    value::Float64 = if ordinary && usual
        a_minus_one * log_x + b_minus_one * log1m_x + shared_normalization
    elseif !(0 <= x && x <= 1 && precision > 0 && -Inf < logit_mu && logit_mu < Inf)
        -Inf
    elseif usual
        _beta_powers(x, shared_a, shared_b) + shared_normalization
    else
        own_shapes = _beta_logit_shapes(logit_mu, precision)
        linked_a = own_shapes[1]
        linked_b = own_shapes[2]
        # B(a+1,b+1) = B(a,b) a b / (precision (1+precision)). `exp(log_odds)` is
        # `own_shapes[3]` again: read from there, some slopes by `logit_mu` are 0 that
        # are right so, such as at x = 0.02, log odds of 0 and a precision of 1e-310.
        normalization = if min(linked_a, linked_b) < _min_normal_shape()
            log_odds = ifelse(logit_mu > 0, -logit_mu, logit_mu)
            log(precision) - log1p(precision) + log_odds - 2 * log1p(exp(log_odds)) -
                logbeta(1 + linked_a, 1 + linked_b)
        elseif (x == 0 || x == 1) && min(linked_a, linked_b) > _large_shape()
            _subtract_large_logbeta(0.0, linked_a, linked_b)
        else
            -logbeta(linked_a, linked_b)
        end
        _beta_powers(x, linked_a, linked_b) + normalization
    end
end

const BETA_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: _beta_linked_logpdf, _beta_powers, logbeta,
    _large_shape, _logit_mean, _logit_mean_complement, _min_normal_shape, _shares_logbeta, _subtract_large_logbeta
using SpecialFunctions: beta_inc, beta_inc_inv

import LogExpFunctions

@kernel beta(a::Float64, b::Float64) = begin
    precision::Float64 = a + b
    mu::Float64 = a / precision
    logit_mu::Float64 = log(a) - log(b)
    # The log odds state the mean and its complement (`_logit_mean`). The
    # `logistic` recipe names the link (`kernel_input_port`); a derivation
    # takes the one before it. Only the log odds supply the complement:
    # `1 - mu` has rounded where the mean is near one, so no recipe states it
    # that way. With the mean and its complement each shape is one product.
    @recipe mu::Float64 = _logit_mean(logit_mu)
    @recipe mu::Float64 = LogExpFunctions.logistic(logit_mu)
    mu_complement::Float64 = _logit_mean_complement(logit_mu)
    # A caller that holds the mean as a value holds its complement beside it
    # (`mu_complement`, formed where the mean was) and binds both: the log
    # odds are the difference of their logarithms. From the mean alone they
    # are `logit(mu)`, infinite once the mean has rounded to one.
    @recipe logit_mu::Float64 = log(mu) - log(mu_complement)
    @recipe a::Float64 = precision * mu
    @recipe b::Float64 = precision * mu_complement
    @recipe b::Float64 = precision * (1 - mu)
    @recipe a::Float64 = precision * _logit_mean(logit_mu)
    @recipe b::Float64 = precision * _logit_mean_complement(logit_mu)

    logpdf(x::Float64)::Float64 = begin
        # With natural shapes these two coefficients can bind independently
        # of a sampled observation, including in an ordinary Beta prior.
        a_minus_one::Float64 = a - 1
        b_minus_one::Float64 = b - 1
        value::Float64 = _beta_linked_logpdf(x, logit_mu, precision)
        # As in `_beta_linked_logpdf`, the normalization for ordinary rows
        # precedes the loop by default and is inside it with forced checks.
        # Zero costs let the planner use the shapes if given, else the log odds.
        @recipe (cost = 0) ordinary::Bool = _min_normal_shape() <= x && x < 1
        @recipe (cost = 0) log_x::Float64 = ordinary ? log(x) : 0.0
        @recipe (cost = 0) log1m_x::Float64 = ordinary ? log1p(-x) : 0.0
        @recipe (cost = 0) usual::Bool = _shares_logbeta(a, b)
        @recipe (cost = 0) log_beta::Float64 = usual ? logbeta(a, b) : 0.0
        # Both ends are in the support.
        @recipe value::Float64 = ordinary && usual ? a_minus_one * log_x + b_minus_one * log1m_x - log_beta :
            a > 0 && b > 0 && 0 <= x && x <= 1 ?
            ((x == 0 || x == 1) && min(a, b) > _large_shape() ? _subtract_large_logbeta(_beta_powers(x, a, b), a, b) :
             _beta_powers(x, a, b) - (usual ? log_beta : logbeta(a, b))) : -Inf
        value
    end
    cdf(x::Float64)::Float64 =
        x <= 0 ? 0.0 : (x >= 1 ? 1.0 : first(beta_inc(a, b, x)))
    ccdf(x::Float64)::Float64 =
        x <= 0 ? 1.0 : (x >= 1 ? 0.0 : last(beta_inc(a, b, x)))
    quantile(p::Float64)::Float64 = first(beta_inc_inv(a, b, p, 1 - p))
end
"""

# Discrete family over 0..n trials. `logit` is the canonical logit-link HAVE
# route (matching `bernoulli`); `p` is the equivalent probability. No
# closed-form quantile (discrete inversion), so only `logpdf` and `cdf` are
# exposed. `cdf` is the regularized incomplete beta I_{1-p}(n-k, k+1).
# The lazy zero-count arms omit zero log-probability terms, including
# the degenerate n=0 distribution and p=0/1 endpoint masses.
const BINOMIAL_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma, _log1mexp_negexp, _normal_cdf, _standard_normal_logcdf
using LogExpFunctions: log1pexp
using ReactiveKernels: @additive_endpoints, rk_log1pexp, rk_log1pexp_nonpositive
using SpecialFunctions: beta_inc, erfcinv

import LogExpFunctions

@additive_endpoints logpdf (logkernel, lognormalizer) (observed, n) @kernel binomial(n::Int, p::Float64) = begin
    logit::Float64 = log(p) - log1p(-p)
    @recipe p::Float64 = LogExpFunctions.logistic(logit)
    cloglog::Float64 = log(-log1p(-p))
    @recipe p::Float64 = LogExpFunctions.cexpexp(cloglog)
    probit::Float64 = -sqrt(2) * erfcinv(2p)
    @recipe p::Float64 = _normal_cdf(probit)
    logp::Float64 = -log1pexp(-logit)
    log1mp::Float64 = -log1pexp(logit)

    logpdf(observed::Int)::Float64 = begin
        # Keep both routes' coefficient under its own data-only
        # support guard. A mixture may contain invalid trial counts beside
        # valid ones; binding can then cache this whole guarded expression
        # without speculating loggamma at an invalid count.
        coefficient::Float64 = (observed > 0) & (observed < n) ?
            loggamma(n + 1.0) - loggamma(observed + 1.0) -
                loggamma(n - observed + 1.0) : 0.0
        # Read the supplied logit directly so HAVE planning preserves tails.
        # The coefficient is zero at a zero or full count and with no trials.
        # The softplus is read at -|logit|, so it is finite and a row without
        # trials needs no guard: `0 * softplus` is zero at any logit but NaN.
        # That argument is never positive, which its softplus states.
        lp::Float64 =
            (observed >= 0) & (observed <= n) ?
                (positive = logit > 0;
                 weight = ifelse(positive, float(observed - n), float(observed));
                 coefficient + ifelse(weight == 0, 0.0, weight * logit) -
                 float(n) * rk_log1pexp_nonpositive(ifelse(positive, -logit, logit))) :
                -Inf
        @recipe lp::Float64 =
            (observed >= 0) & (observed <= n) ?
                (coefficient +
                 (observed == 0 ? 0.0 : observed * log(p)) +
                 (observed == n ? 0.0 : (n - observed) * log1p(-p))) :
                -Inf
        @recipe lp::Float64 = (observed >= 0) & (observed <= n) ?
            coefficient + (observed == 0 ? 0.0 : observed * _log1mexp_negexp(cloglog)) -
            (observed == n ? 0.0 : (n - observed) * exp(cloglog)) : -Inf
        @recipe lp::Float64 = (observed >= 0) & (observed <= n) ?
            coefficient + (observed == 0 ? 0.0 : observed * _standard_normal_logcdf(probit)) +
            (observed == n ? 0.0 : (n - observed) * _standard_normal_logcdf(-probit)) : -Inf
        lp
    end
    cdf(observed::Int)::Float64 =
        observed < 0 ? 0.0 :
            (observed >= n ? 1.0 :
             last(beta_inc(observed + 1.0, float(n - observed), p)))
    ccdf(observed::Int)::Float64 =
        observed < 0 ? 1.0 :
            (observed >= n ? 0.0 :
             first(beta_inc(observed + 1.0, float(n - observed), p)))

end
"""

# Quadratic-variance count family: Stan's `neg_binomial_2(mu, phi)` with
# mean mu and var = mu + mu^2/phi (Bambi's alpha is the reciprocal,
# alpha = 1/phi — an authoring-level translation, never this kernel).
# `logpdf` is the FULL Stan lpmf including all loggamma constants (Stan
# `propto=false` keeps them; cross-backend absolute-value comparison is
# load-bearing on this). The log1p form is algebraically identical and
# NaN-free at the mu = 0 / mu = Inf edges; the support guard and the
# `observed == 0` tail are LAZY branches, so nothing is evaluated on an
# invalid side (CONTRIBUTING.md).
@kernel _nb2_logkernel(observed::Real, mu::Float64, phi::Float64) = begin
    log_mu::Float64 = mu >= 0 ? log(mu) : NaN
    @recipe mu::Float64 = exp(log_mu)
    # Guard the rising factorial and the probability terms in the supplied
    # mean coordinate. Each arm returns the scalar log density.
    value::Float64 = if _integer_observation(observed) && observed >= 0 && phi > 0 && !isnan(log_mu)
        t = log_mu - log(phi)
        linear = t > 0 ? -phi * t : (observed == 0 ? 0.0 : observed * t)
        logrising(phi, observed) + (linear - (phi + observed) * rk_log1pexp_nonpositive(ifelse(t > 0, -t, t)))
    else
        -Inf
    end
    @recipe value::Float64 = if _integer_observation(observed) && observed >= 0 && phi > 0 && mu >= 0
        logrising(phi, observed) + (-phi * log1p(mu / phi) -
            (observed == 0 ? 0.0 : observed * log1p(phi / mu)))
    else
        -Inf
    end
end
const _nb2_logkernel_log_mu = extract(_nb2_logkernel; have=(:observed, :log_mu, :phi), want=:value)

@kernel _count_lognormalizer(observed::Real) = begin
    value::Float64 = _integer_observation(observed) && observed > 0 ?
        -loggamma(observed + 1.0) : 0.0
end

const NEGATIVE_BINOMIAL2_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: _count_lognormalizer, _nb2_logkernel,
    _nb2_logkernel_log_mu
using SpecialFunctions: beta_inc

using ReactiveKernels: @additive_endpoints

@additive_endpoints logpdf (logkernel, lognormalizer) (observed,) @kernel negative_binomial2(mu::Float64, phi::Float64) = begin
    log_mu::Float64 = mu >= 0 ? log(mu) : NaN
    @recipe mu::Float64 = exp(log_mu)
    logpdf(observed::Real)::Float64 = begin
        lp::Float64 = _nb2_logkernel_log_mu(observed, log_mu, phi)
        @recipe lp::Float64 = _nb2_logkernel(observed, mu, phi)
        lp + _count_lognormalizer(observed)
    end
    # Endpoints share their observation port. Real CDF boundaries include
    # every whole count through floor(observed), unlike density support.
    cdf(observed::Real)::Float64 = observed >= 0 ?
        (observed == Inf ? 1.0 :
         first(beta_inc(phi, floor(observed) + 1.0, phi / (phi + mu)))) :
        (isnan(observed) ? NaN : 0.0)
    ccdf(observed::Real)::Float64 = observed >= 0 ?
        (observed == Inf ? 0.0 :
         last(beta_inc(phi, floor(observed) + 1.0, phi / (phi + mu)))) :
        (isnan(observed) ? NaN : 1.0)

end
"""

# Failures-before-successes count family: Stan's `neg_binomial(alpha,
# beta)` over Distributions.jl's `NegativeBinomial(r, p)` (r
# successes-shape, p success probability; alpha = r, beta = p/(1-p)).
# BRM's NB1 response role (`y ~ NegativeBinomial(r, p)` with a `log(r)`
# predictor and a data success probability). `logpdf` is the FULL Stan
# lpmf including all loggamma constants (Stan `propto=false` keeps them;
# cross-backend absolute-value comparison is load-bearing on this),
# spelled directly in the (r, p) HAVE — no (alpha, beta) round trip. The
# support guard is a LAZY branch, so nothing is evaluated on an invalid
# side (CONTRIBUTING.md). No cdf/quantile (discrete inversion);
# only `logpdf` is exposed (the NB2 precedent). The shape term
# loggamma(y + r) - loggamma(r) is the log rising factorial `logrising(r, y)`,
# as in NB2. Written as the difference it lost its increment at a large shape
# (absolute error about eps * r * log r, 4 nats at r = 1e15), and the reverse
# pass summed digamma(y + r) + log(p) - digamma(r), which rounds the shape's
# slope to 0 there.
# At this shape every representable Int count has a negligible correction
# to y*log(r). Recover r*log(p) from its log magnitude before r overflows.
ReactiveKernels.@_record_source @inline _nb_large_log_shape() = _log_max_float() - log(_log_max_float())

# Keeping the leading log factor permits a finite mass and derivative even
# when a positive shape rounds to zero in natural coordinates.
ReactiveKernels.@_record_source @inline function _nb1_log_shape_mass(log_r, log_p, observed)
    if log_r <= _nb_large_log_shape()
        # The bound is for a backend that evaluates both arms; a select is
        # cheaper per cell than `min`, which orders NaN and signed zeros.
        shape = exp(_at_most(log_r, _nb_large_log_shape()))
        # A shape that is a normal number carries its leading factor itself.
        # Below that the factor is taken out as `log_r`, which keeps the mass
        # and its derivative finite when the shape rounds to zero.
        normal = shape >= _min_normal_shape()
        rising = normal ? logrising(ifelse(normal, shape, 1.0), observed) :
            (observed == 0 ? 0.0 : log_r + logrising(1.0 + shape, observed - 1))
        return rising + shape * log_p
    end
    log_penalty = log_r + log(-log_p)
    return log_penalty > _log_max_float() ? -Inf :
        observed * log_r - exp(_at_most(log_penalty, _log_max_float()))
end

const NEGATIVE_BINOMIAL_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma, logrising,
    _nb1_log_shape_mass
using LogExpFunctions: log1p

using SpecialFunctions: beta_inc

@kernel negative_binomial(r::Float64, p::Float64) = begin
    log_r::Float64 = r > 0 ? log(r) : -Inf
    @recipe r::Float64 = exp(log_r)
    logpdf(observed::Int)::Float64 = begin
        valid_p::Bool = (p > 0) & (p < 1)
        supported::Bool = (observed >= 0) & valid_p
        log_p::Float64 = valid_p ? log(p) : 0.0
        offset::Float64 = supported ?
            observed * log1p(-p) - loggamma(float(observed) + 1.0) : -Inf
        mass::Float64 = supported & (r > 0) ?
            logrising(r, observed) + r * log_p : -Inf
        @recipe mass::Float64 = supported & isfinite(log_r) ?
            _nb1_log_shape_mass(log_r, log_p, observed) : -Inf
        mass + offset
    end
    cdf(observed::Int)::Float64 = observed < 0 ? 0.0 :
        first(beta_inc(r, observed + 1.0, p))
    ccdf(observed::Int)::Float64 = observed < 0 ? 1.0 :
        last(beta_inc(r, observed + 1.0, p))

end
"""

# The log-scale route keeps both the Jacobian and the power in log space.
# For a positive observation, (x/θ)^k = exp(k*(log(x)-log(θ))).
# The separate x == 0 arm preserves the shape-dependent boundary density.
# Each branch returns its value: a name assigned in one branch and read after
# the conditional has no translation in the JAX emitter.
ReactiveKernels.@_record_source @inline function _weibull_log_power(log_k, k, delta)
    if log_k <= _log_max_float()
        return k * delta
    elseif delta == 0
        return 0.0
    end
    # k * delta can be finite even when k overflows.
    magnitude = exp(log_k + log(abs(delta)))
    return delta > 0 ? magnitude : -magnitude
end

ReactiveKernels.@_record_source @inline function _weibull_positive_density(log_k, k, log_x, log_theta)
    log_power = _weibull_log_power(log_k, k, log_x - log_theta)
    return log_power == Inf ? -Inf : log_k - log_x + log_power - exp(log_power)
end

const WEIBULL_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: _at_most, _log_max_float, _weibull_positive_density
using LogExpFunctions: log1mexp

@kernel weibull(k::Float64, theta::Float64) = begin
    log_theta::Float64 = theta > 0 ? log(theta) : -Inf
    @recipe theta::Float64 = exp(log_theta)
    inv_theta::Float64 = 1 / theta
    log_k::Float64 = k > 0 ? log(k) : -Inf
    @recipe k::Float64 = exp(log_k)

    logpdf(x::Float64)::Float64 = begin
        density_k::Float64 = k > 0 ? k : 0.0
        @recipe density_k::Float64 = exp(_at_most(log_k, _log_max_float()))
        valid::Bool = (log_k > -Inf) & (log_theta > -Inf)
        log_x::Float64 = x > 0 && isfinite(x) ? log(x) : 0.0
        valid && x >= 0 ?
            (x == Inf ? -Inf : (x == 0 ?
                (log_k == 0 ? -log_theta : (log_k < 0 ? Inf : -Inf)) :
                _weibull_positive_density(log_k, density_k, log_x, log_theta))) :
            (valid && isnan(x) ? NaN : -Inf)
    end
    # At x = Inf, (x / theta)^k has an infinite slope in k; the lazy arm keeps
    # it from meeting exp's zero slope (0 * Inf = NaN).
    cdf(x::Float64)::Float64 =
        x <= 0 ? 0.0 : (x == Inf ? 1.0 : -expm1(-((x * inv_theta)^k)))
    ccdf(x::Float64)::Float64 =
        x <= 0 ? 1.0 : (x == Inf ? 0.0 : exp(-((x * inv_theta)^k)))
    # log1mexp keeps the log CDF's relative accuracy once the CDF rounds to 1,
    # where log(-expm1(-u)) returns 0.
    logcdf(x::Float64)::Float64 =
        x <= 0 ? -Inf : (x == Inf ? 0.0 : log1mexp(-((x * inv_theta)^k)))
    logccdf(x::Float64)::Float64 =
        x <= 0 ? 0.0 : (x == Inf ? -Inf : -((x * inv_theta)^k))
    quantile(p::Float64)::Float64 = theta * (-log1p(-p))^(1 / k)
end
"""

# Overdispersed count family over 0..n trials: Stan's
# `beta_binomial(n, alpha, beta)` with the FULL lpmf including the binomial
# coefficient and both lbeta terms (Stan `propto=false` keeps them;
# cross-backend absolute-value comparison is load-bearing on this).
# The graph also derives both shapes from a mean logit and precision.
# For positive shapes the two lbeta terms are
# written as log rising factorials,
# logbeta(k + α, n - k + β) - logbeta(α, β) =
# log(α)_k + log(β)_(n-k) - log(α + β)_n, at every trial count. Each
# `logrising` keeps its increment: products up to _LOGRISING_PRODUCT_MAX
# trials give the partials from the same pass with no digamma, a large shape
# takes the differenced Stirling expansion, and a small shape with many
# trials the two log-gammas. The difference of the two logbeta calls instead
# cancels once the precision α + β is large: both are about -(α + β) times
# the binary entropy of the mean, so at α + β = 1e20 it returns 0 and the
# law stops depending on its mean. Shapes derived from a mean logit use
# the same three factorials. Below the smallest normal shape the
# density shifts both by one first and keeps two logbeta calls: one of their
# arguments is then of order one, and the difference keeps its digits.
# With no trials every rising factorial is empty and the density is 0 on its
# valid parameters, whatever they are, so both routes skip the factorials and
# the logit route also skips deriving the shapes. An infinite shape, sum or
# precision, or a NaN mean logit, keeps the NaN the factorials gave.
const BETA_BINOMIAL_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma, logbeta, logrising,
    _beta_logit_shapes, _min_normal_shape, _logit_mean, _logit_mean_complement

using ReactiveKernelsDistributionKernels.DistributionKernelSources: rk_beta_binomial_cdf, rk_beta_binomial_ccdf

import LogExpFunctions

@kernel beta_binomial(n::Int, alpha::Float64, beta::Float64) = begin
    precision::Float64 = alpha + beta
    mu::Float64 = alpha / precision
    logit_mu::Float64 = log(alpha) - log(beta)
    # The mean and its complement from the log odds, as in `beta`.
    @recipe mu::Float64 = _logit_mean(logit_mu)
    @recipe mu::Float64 = LogExpFunctions.logistic(logit_mu)
    mu_complement::Float64 = _logit_mean_complement(logit_mu)
    # The log odds from a mean bound with its complement, as in `beta`.
    @recipe logit_mu::Float64 = log(mu) - log(mu_complement)
    @recipe alpha::Float64 = precision * mu
    @recipe beta::Float64 = precision * mu_complement
    @recipe beta::Float64 = precision * (1 - mu)
    @recipe alpha::Float64 = precision * _logit_mean(logit_mu)
    @recipe beta::Float64 = precision * _logit_mean_complement(logit_mu)

    logpdf(observed::Int)::Float64 = begin
        coefficient::Float64 = 0 <= observed <= n ?
            loggamma(n + 1.0) - loggamma(observed + 1.0) - loggamma(n - observed + 1.0) : 0.0
        probability::Float64 = if 0 <= observed <= n && alpha > 0 && beta > 0
            if n == 0
                ifelse(isfinite(alpha + beta), 0.0, NaN)
            else
                logrising(alpha, observed) + logrising(beta, n - observed) - logrising(alpha + beta, n)
            end
        else
            -Inf
        end
        @recipe probability::Float64 = if 0 <= observed <= n && precision > 0
            if n == 0
                ifelse(isfinite(precision) & !isnan(logit_mu), 0.0, NaN)
            else
                linked_a, linked_b, odds = _beta_logit_shapes(logit_mu, precision)
                if min(linked_a, linked_b) < _min_normal_shape()
                    # Shift both shapes up by one in the prior and posterior
                    # beta functions. Their recurrence cancels one factor of
                    # precision. A count of zero cancels that shape's factor.
                    log_den = log1p(odds)
                    positive = logit_mu > 0
                    remaining = n - observed
                    successes = observed == 0 ? 0.0 : ifelse(positive, 0.0, logit_mu) -
                        log_den - log(linked_a + observed)
                    failures = remaining == 0 ? 0.0 : ifelse(positive, -logit_mu, 0.0) -
                        log_den - log(linked_b + remaining)
                    correction = log(precision + n) + log1p(precision + n) - log1p(precision) +
                        (0 < observed && observed < n ? log(precision) : 0.0) + successes + failures
                    logbeta(1 + linked_a + observed, 1 + linked_b + remaining) -
                        logbeta(1 + linked_a, 1 + linked_b) + correction
                else
                    logrising(linked_a, observed) + logrising(linked_b, n - observed) -
                        logrising(precision, n)
                end
            end
        else
            -Inf
        end
        coefficient + probability
    end
    cdf(observed::Int)::Float64 = rk_beta_binomial_cdf(n, alpha, beta, observed)
    ccdf(observed::Int)::Float64 = rk_beta_binomial_ccdf(n, alpha, beta, observed)

end
"""

# Continuous positive family; the conjugate prior for a Normal variance
# (Inverse-Gamma-Normal). Shape α and scale θ; `log_scale` is the authoritative
# log-scale HAVE route (θ = exp(log_scale)), so the normalization uses
# `log_scale` directly without a log(exp) round trip. `cdf` is the upper
# regularized incomplete gamma Q(α, θ/x) — since 1/X ~ Gamma(α, rate = θ) — and
# `quantile` inverts it through `gamma_inc_inv`.
const INVERSE_GAMMA_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma, _gamma_log_tail
using SpecialFunctions: gamma_inc, gamma_inc_inv

@kernel inverse_gamma(shape::Float64, scale::Float64) = begin
    log_scale::Float64 = scale > 0 ? log(scale) : -Inf
    @recipe scale::Float64 = exp(log_scale)
    # Guarded as gamma's normalizer is: loggamma of a negative shape throws
    # or is finite, and the density below rejects such a shape before it.
    log_gamma_shape::Float64 = shape > 0 ? loggamma(shape) : Inf

    # A finite supplied log scale still denotes a positive scale when its
    # exponential underflows.
    logpdf(x::Float64)::Float64 =
        shape > 0 && log_scale > -Inf && x > 0 ?
            shape * log_scale - log_gamma_shape - (shape + 1) * log(x) - scale / x : -Inf
    cdf(x::Float64)::Float64 = exp(logcdf(x))
    ccdf(x::Float64)::Float64 = exp(logccdf(x))
    logcdf(x::Float64)::Float64 =
        x <= 0 ? -Inf : _gamma_log_tail(shape, scale / x, log_gamma_shape, true)
    logccdf(x::Float64)::Float64 =
        x <= 0 ? 0.0 : _gamma_log_tail(shape, scale / x, log_gamma_shape, false)
    quantile(p::Float64)::Float64 = scale / gamma_inc_inv(shape, 1 - p, p)
end
"""

# Simplex family; the conjugate prior for Categorical/Multinomial (Dirichlet).
# `alpha` is the concentration vector. One whole-vector graph (like `mvnormal`),
# not a scalar plate: the observation is a single point on the probability
# simplex, which may be a view: a plate over the columns of a matrix hands on
# views. `logpdf` normalizes with the log multivariate Beta,
# B(alpha) = Σ loggamma(αᵢ) − loggamma(Σ αᵢ). Only `logpdf` is exposed (a
# vector-valued family has no scalar cdf/quantile). Guard the normalizer
# separately so it can still be prepared once for a fixed concentration.
const DIRICHLET_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma
@kernel dirichlet(alpha::Vector{Float64}) = begin
    positive_shapes::Bool = minimum(alpha) > 0
    log_normalizer::Float64 = positive_shapes ? loggamma(sum(alpha)) - sum(loggamma, alpha) : -Inf

    logpdf(x::AbstractVector{Float64})::Float64 = begin
        valid::Bool = positive_shapes && minimum(x) > 0
        value::Float64 = valid ? log_normalizer + sum((alpha .- 1) .* log.(x)) : -Inf
        value
    end
end
"""

# Cholesky factor of a correlation matrix; the LKJ prior on that factor (the
# conjugate-style shrinkage prior for a correlation structure). `eta` is the LKJ
# shape (eta=1 uniform over correlation matrices; eta>1 concentrates toward the
# identity). One whole-matrix graph (like `mvnormal`/`dirichlet`), not a scalar
# plate: the observation is a single K×K lower-triangular Cholesky factor `L`.
# The density is the LKJ 2009 (JMA) form, matching Stan's `lkj_corr_cholesky` and
# `Distributions.LKJCholesky`:
#   log p(L|eta) = Σ_{i=2}^{K} (K + 2(eta-1) - i)·log(L[i,i]) - loginvconst(eta,K)
# with the onion normalizer (LKJ eq. 17). L[1,1]=1 ⇒ its i=1 term is 0, so the
# kernel sums the weighted log-diagonal over all i. Straight-line authoring note:
# the dimension is taken as `Kf::Float64 = size(L,1)` for the scalar arithmetic
# and inline `size(L,1)` inside the ranges — a single reused integer node across
# the many normalizer terms does not route through the planner. The index
# vectors are `collect`ed before any float scaling: a float broadcast over a
# range builds a TwicePrecision StepRangeLen, which native reverse Enzyme
# cannot differentiate (snag lkj-corr-cholesk-44503bef).
const LKJ_CORR_CHOLESKY_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma, logbeta
using LinearAlgebra: diag

@kernel lkj_corr_cholesky(eta::Float64) = begin
    logpdf(L::Matrix{Float64})::Float64 = begin
        Kf::Float64 = size(L, 1)
        kernel_term::Float64 = eta > 0 ?
            sum(((Kf + 2 * (eta - 1)) .- collect(1:size(L, 1))) .* log.(diag(L))) : 0.0
        # At a valid shape, keep `alpha` positive even for a 1x1 factor.
        alpha::Float64 = eta + 0.5 * (max(Kf, 2.0) - 2)
        loginvconst::Float64 = eta > 0 ?
            (2 * eta + Kf - 3) * log(2.0) +
            (log(π) / 4) * (Kf * (Kf - 1) - 2) +
            logbeta(alpha, alpha) -
            (Kf - 2) * loggamma(eta + 0.5 * (Kf - 1)) +
            sum(loggamma.(eta .+ 0.5 .* collect(0:(size(L, 1) - 3))); init = 0.0) : Inf
        # A 1x1 factor is the constant 1, with density 1.
        eta > 0 ? ifelse(Kf > 1, kernel_term - loginvconst, 0.0) : -Inf
    end
end
"""

# Zero-inflated count family: Stan's `zero_inflated_poisson(rate, zi)` —
# a structural-zero mass `zi` mixed with `Poisson(rate)` counts.
# `logpdf` is the FULL Stan lpmf including all loggamma constants (Stan
# `propto=false` keeps them; cross-backend absolute-value comparison is
# load-bearing on this). `log_rate` is the canonical GLM/log-link HAVE
# route; `rate` is the equivalent linear representation. The support
# guard and the `observed == 0` arm are LAZY branches, so nothing is
# evaluated on an invalid side (CONTRIBUTING.md): the zero arm
# never forms `y * log_rate` (which is NaN at rate == 0 via `0 * -Inf`).
# No cdf/quantile (discrete inversion); only `logpdf` is exposed.
const ZERO_INFLATED_POISSON_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma
using LogExpFunctions: logaddexp, log1p

using SpecialFunctions: gamma_inc

@kernel zero_inflated_poisson(rate::Float64, zi::Float64) = begin
    log_rate::Float64 = log(rate)
    @recipe rate::Float64 = exp(log_rate)

    logpdf(observed::Int)::Float64 = begin
        valid::Bool = (observed >= 0) & (rate >= 0) & (zi >= 0) & (zi <= 1)
        y::Float64 = float(observed)
        # The moderate-rate form retains finite zi=0 derivatives. Above
        # 700 the log-sum form avoids overflowing expm1(rate); tiny zi
        # values keep their mass without subtracting it from one. For zi>=0.5
        # the probability sum stays well conditioned, including at zi=1.
        lp::Float64 = valid ?
            (observed == 0 ?
                (rate <= 700 ? log1p(zi * expm1(rate)) - rate :
                    (zi >= 0.5 ? log(zi + (1 - zi) * exp(-rate)) :
                        logaddexp(log(zi), log1p(-zi) - rate))) :
                log1p(-zi) + y * log_rate - rate - loggamma(y + 1.0)) :
            -Inf
        @recipe lp::Float64 = valid ?
            (observed == 0 ?
                (rate <= 700 ? log1p(zi * expm1(rate)) - rate :
                    (zi >= 0.5 ? log(zi + (1 - zi) * exp(-rate)) :
                        logaddexp(log(zi), log1p(-zi) - rate))) :
                log1p(-zi) + y * log(rate) - rate - loggamma(y + 1.0)) :
            -Inf
        lp
    end
    cdf(observed::Int)::Float64 = observed < 0 ? 0.0 :
        zi + (1 - zi) * last(gamma_inc(observed + 1.0, rate))
    ccdf(observed::Int)::Float64 = observed < 0 ? 1.0 :
        (1 - zi) * first(gamma_inc(observed + 1.0, rate))

end
"""

# Zero-inflated binomial family: a structural-zero mass `zi` mixed with
# `Binomial(n, p)` counts (the m0 capture-recapture marginal shape:
# P(s) = zi*δ₀ + (1-zi)*Bin(s|n,p)). `logpdf` is the FULL lpmf including
# the binomial-coefficient constants (Stan `propto=false` parity;
# cross-backend absolute-value comparison is load-bearing on this). The
# `logit`/`p`/`logp`/`log1mp` nodes mirror `binomial` verbatim
# (including its boundary behavior); the mixture arms mirror
# `zero_inflated_poisson`. Branches are LAZY ternaries
# (CONTRIBUTING.md): the zero arm never forms `y * logp`, the
# positive arm never forms the zero mixture. No cdf/quantile (discrete
# inversion); only `logpdf` is exposed.
const ZERO_INFLATED_BINOMIAL_KERNEL_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma
using LogExpFunctions: logaddexp, log1pexp

using SpecialFunctions: beta_inc

import LogExpFunctions

@kernel zero_inflated_binomial(n::Int, p::Float64, zi::Float64) = begin
    logit::Float64 = log(p) - log1p(-p)
    @recipe p::Float64 = LogExpFunctions.logistic(logit)
    logp::Float64 = -log1pexp(-logit)
    log1mp::Float64 = -log1pexp(logit)

    # The data-only log binomial coefficient of the positive arm. The zero,
    # full and invalid counts never form it, so it is zero there and those
    # lanes stay free of `loggamma`.
    lognormalizer(observed::Int)::Float64 =
        (observed > 0) & (observed < n) ?
            loggamma(n + 1.0) - loggamma(observed + 1.0) -
                loggamma(n - observed + 1.0) : 0.0
    # `logpdf` without `lognormalizer`: the terms that read `p`, `logit` or `zi`.
    logkernel(observed::Int)::Float64 = begin
        # Read the supplied logit directly so HAVE planning preserves tails.
        # A zero count names `n * log1pexp(logit)` (or `n * log1p(-p)`) once:
        # Julia evaluates every repeated call, and the guard and the value read
        # it three times (most of a zero-heavy plate's time, snag
        # rkppl-zib-mh-slo-b7a55aaf). An interior count evaluates one
        # `log1pexp`, as in `binomial`.
        lp::Float64 =
            ((observed >= 0) & (observed <= n) & (zi >= 0) & (zi <= 1)) ?
                (n == 0 ? 0.0 : observed == 0 ?
                    (nl1pe = n * log1pexp(logit);
                     nl1pe <= 700 ? log1p(zi * expm1(nl1pe)) - nl1pe :
                        (zi >= 0.5 ? log(zi + (1 - zi) * exp(-nl1pe)) :
                            logaddexp(log(zi), log1p(-zi) - nl1pe))) :
                    log1p(-zi) + (observed == n ? -n * log1pexp(-logit) :
                        logit >= 0 ?
                            (l1pe = log1pexp(-logit);
                             -observed * l1pe - (n - observed) * (l1pe + logit)) :
                            (l1pe = log1pexp(logit);
                             -observed * (l1pe - logit) - (n - observed) * l1pe))) :
                -Inf
        @recipe lp::Float64 =
            ((observed >= 0) & (observed <= n) & (zi >= 0) & (zi <= 1) &
                (p >= 0) & (p <= 1)) ?
                (observed == 0 ?
                    (n <= 1 ? log(zi + (1 - zi) * (1 - p)^n) :
                        (p == 1 ? log(zi) :
                            (nl1mp = n * log1p(-p);
                             -nl1mp <= 700 ? nl1mp + log1p(zi * expm1(-nl1mp)) :
                                (zi >= 0.5 ? log(zi + (1 - zi) * exp(nl1mp)) :
                                    logaddexp(log(zi), log1p(-zi) + nl1mp))))) :
                    log1p(-zi) + observed * log(p) +
                    (observed == n ? 0.0 : (n - observed) * log1p(-p))) :
                -Inf
        lp
    end
    # `logpdf` equals `logkernel(observed) + lognormalizer(observed)`, written
    # out rather than summed: summing the two endpoints in one cell makes
    # released Enzyme fail reverse compilation ("Illegal cached pointer").
    # The DK test pins the identity.
    logpdf(observed::Int)::Float64 = begin
        # Read the supplied logit directly so HAVE planning preserves tails.
        lp::Float64 =
            ((observed >= 0) & (observed <= n) & (zi >= 0) & (zi <= 1)) ?
                (n == 0 ? 0.0 : observed == 0 ?
                    (nl1pe = n * log1pexp(logit);
                     nl1pe <= 700 ? log1p(zi * expm1(nl1pe)) - nl1pe :
                        (zi >= 0.5 ? log(zi + (1 - zi) * exp(-nl1pe)) :
                            logaddexp(log(zi), log1p(-zi) - nl1pe))) :
                    log1p(-zi) + (observed == n ? -n * log1pexp(-logit) :
                        loggamma(n + 1.0) - loggamma(observed + 1.0) -
                        loggamma(n - observed + 1.0) +
                        (logit >= 0 ?
                            (l1pe = log1pexp(-logit);
                             -observed * l1pe - (n - observed) * (l1pe + logit)) :
                            (l1pe = log1pexp(logit);
                             -observed * (l1pe - logit) - (n - observed) * l1pe)))) :
                -Inf
        @recipe lp::Float64 =
            ((observed >= 0) & (observed <= n) & (zi >= 0) & (zi <= 1) &
                (p >= 0) & (p <= 1)) ?
                (observed == 0 ?
                    (n <= 1 ? log(zi + (1 - zi) * (1 - p)^n) :
                        (p == 1 ? log(zi) :
                            (nl1mp = n * log1p(-p);
                             -nl1mp <= 700 ? nl1mp + log1p(zi * expm1(-nl1mp)) :
                                (zi >= 0.5 ? log(zi + (1 - zi) * exp(nl1mp)) :
                                    logaddexp(log(zi), log1p(-zi) + nl1mp))))) :
                    log1p(-zi) + loggamma(n + 1.0) - loggamma(observed + 1.0) -
                    loggamma(n - observed + 1.0) + observed * log(p) +
                    (observed == n ? 0.0 : (n - observed) * log1p(-p))) :
                -Inf
        lp
    end

    cdf(observed::Int)::Float64 = observed < 0 ? 0.0 :
        (observed >= n ? 1.0 :
         zi + (1 - zi) * last(beta_inc(observed + 1.0, float(n - observed), p)))
    ccdf(observed::Int)::Float64 = observed < 0 ? 1.0 :
        (observed >= n ? 0.0 :
         (1 - zi) * first(beta_inc(observed + 1.0, float(n - observed), p)))

end
"""

# A complementary zero-inflation representation for models that already own
# its source logit. The ordinary ZIB object keeps its probability endpoint,
# including its exact zi=0/1 derivatives; this object never forms a rounded
# zi probability. Its binomial component is the existing binomial graph.
const ZERO_INFLATED_BINOMIAL_LOGIT_ZI_KERNEL_SOURCE = raw"""
using LogExpFunctions: logaddexp, log1pexp

import LogExpFunctions

@kernel zero_inflated_binomial_logit_zi(n::Int, p::Float64, zi_logit::Float64) = begin
    logit::Float64 = ((p >= 0) & (p <= 1)) ? log(p) - log1p(-p) : NaN
    @recipe p::Float64 = LogExpFunctions.logistic(logit)
    logzi::Float64 = -log1pexp(-zi_logit)
    log1mzi::Float64 = -log1pexp(zi_logit)

    lognormalizer(observed::Int)::Float64 =
        binomial(; n = n).lognormalizer(observed)
    logkernel(observed::Int)::Float64 =
        ((observed >= 0) & (observed <= n) & (logit == logit) &
            (zi_logit == zi_logit)) ?
            (n == 0 ? 0.0 :
             observed == 0 ?
                logaddexp(logzi, log1mzi +
                    binomial(; n = n, logit = logit).logkernel(observed)) :
                log1mzi + binomial(; n = n, logit = logit).logkernel(observed)) :
            -Inf
    # Use the binomial object's full endpoint directly: released Enzyme
    # cannot reverse a sum of logkernel and lognormalizer in one cell.
    logpdf(observed::Int)::Float64 =
        ((observed >= 0) & (observed <= n) & (logit == logit) &
            (zi_logit == zi_logit)) ?
            (n == 0 ? 0.0 :
             observed == 0 ?
                logaddexp(logzi, log1mzi +
                    binomial(; n = n, logit = logit).logpdf(observed)) :
                log1mzi + binomial(; n = n, logit = logit).logpdf(observed)) :
            -Inf
end
"""

include("evidence_cdfs.jl")

const _OTHER_DISTRIBUTION_BINDINGS = _evaluate_source_bindings(
    join((BERNOULLI_KERNEL_SOURCE, LOGNORMAL_KERNEL_SOURCE,
          EXPONENTIAL_KERNEL_SOURCE, GEOMETRIC_KERNEL_SOURCE,
          UNIFORM_KERNEL_SOURCE, MVNORMAL_KERNEL_SOURCE,
          AR1_KERNEL_SOURCE, CATEGORICAL_LOGIT_KERNEL_SOURCE,
          CATEGORICAL_LOGIT_REF_KERNEL_SOURCE,
          POISSON_KERNEL_SOURCE, GAMMA_KERNEL_SOURCE,
          BETA_KERNEL_SOURCE, BINOMIAL_KERNEL_SOURCE,
          NEGATIVE_BINOMIAL2_KERNEL_SOURCE,
          BETA_BINOMIAL_KERNEL_SOURCE,
          INVERSE_GAMMA_KERNEL_SOURCE, DIRICHLET_KERNEL_SOURCE,
          LKJ_CORR_CHOLESKY_KERNEL_SOURCE,
          ZERO_INFLATED_POISSON_KERNEL_SOURCE,
          NEGATIVE_BINOMIAL_KERNEL_SOURCE,
          WEIBULL_KERNEL_SOURCE,
          ZERO_INFLATED_BINOMIAL_KERNEL_SOURCE,
          ZERO_INFLATED_BINOMIAL_LOGIT_ZI_KERNEL_SOURCE), "\n"),
    (:bernoulli, :lognormal, :exponential, :geometric, :uniform, :mvnormal, :ar1,
     :categorical_logit, :categorical_logit_ref,
     :poisson, :gamma, :beta, :binomial, :negative_binomial2,
     :beta_binomial,
     :inverse_gamma, :dirichlet, :lkj_corr_cholesky, :zero_inflated_poisson,
     :negative_binomial,
     :weibull, :zero_inflated_binomial, :zero_inflated_binomial_logit_zi),
)
"""
    bernoulli(p)

Bernoulli law of a `Bool` outcome with success probability `p`: the same law
as `Distributions.Bernoulli(p)`.

Named bindings: `logit`, the log-odds `log(p / (1 - p))`, in place of `p`, as
in `bernoulli(; logit = η).logpdf(y)`; it stays exact where `p` would round to
0 or 1. `cloglog`, the complementary log-log value `log(-log1p(-p))`, and
`probit`, the standard normal quantile of `p`, also replace `p` and evaluate
either observed outcome directly.

Endpoints: `logpdf(observed)`, `cdf(observed)`, `quantile(q)`.
"""
const bernoulli = _OTHER_DISTRIBUTION_BINDINGS[1]

"""
    lognormal(location, scale)

Log-normal law of `x > 0` whose logarithm has mean `location` and standard
deviation `scale > 0`: the same law as
`Distributions.LogNormal(location, scale)`. Both parameters are on the log
scale; the median is `exp(location)`.

Named bindings: `log_scale`, the logarithm of `scale`, in place of `scale`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`, and `standardized_log(x)`, which is
`(log(x) - location) / scale`. The density also exposes `logkernel(x)`
and `lognormalizer(x)` for separate reductions. The normalizer is
`-log(x)` on the positive support and zero for nonpositive observations.
"""
const lognormal = _OTHER_DISTRIBUTION_BINDINGS[2]

"""
    exponential(scale)

Exponential law of `x ≥ 0` with mean `scale > 0`: the same law as
`Distributions.Exponential(scale)`. The parameter is a scale, not a rate: a
law written with rate `λ` is `exponential(1 / λ)`.

Named bindings: `log_scale`, the logarithm of `scale`, in place of `scale`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`.
"""
const exponential = _OTHER_DISTRIBUTION_BINDINGS[3]

"""
    geometric(p)

Geometric law of the number of failures before the first success, with
success probability `p`: the same law as `Distributions.Geometric(p)`.

Named bindings: `logitp`, the log-odds `log(p / (1 - p))`, in place of `p`.

Endpoints: `logpdf(observed)`, `cdf(observed)`, `quantile(q)`.
"""
const geometric = _OTHER_DISTRIBUTION_BINDINGS[4]

"""
    uniform(lower, upper)

Continuous uniform law on `[lower, upper]`, with `lower < upper`: the same law
as `Distributions.Uniform(lower, upper)`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `quantile(p)`.
"""
const uniform = _OTHER_DISTRIBUTION_BINDINGS[5]

"""
    mvnormal(; μ, covariance)
    mvnormal(; μ, chol)
    mvnormal(; μ, precision)
    mvnormal(; μ, precision_chol)

Multivariate normal law of a vector `x` with mean `μ`. Name the mean and one
of four descriptions of the covariance: the covariance matrix `covariance`,
its lower Cholesky factor `chol` (`covariance = chol * chol'`), the precision
matrix `precision` (`inv(covariance)`), or the lower Cholesky factor
`precision_chol` of the precision (`precision = precision_chol * precision_chol'`).
`mvnormal(; μ, covariance)` is the same law as
`Distributions.MvNormal(μ, covariance)`. A positional construction would bind
all five, so name the two you supply.

Named bindings: `chol`, `precision` or `precision_chol` in place of
`covariance`.

Endpoints: `logpdf(x)`.
"""
const mvnormal = _OTHER_DISTRIBUTION_BINDINGS[6]

"""
    ar1(μ, ϕ, scale)

Stationary first-order autoregressive normal law of a series `x`:
`x[t] - μ = ϕ * (x[t - 1] - μ) + scale * ε[t]` with standard normal `ε`, and
`x[1]` drawn from the stationary law, of standard deviation
`scale / sqrt(1 - ϕ^2)`. `scale > 0` is the innovation standard deviation, and
`logpdf` is `-Inf` unless `abs(ϕ) < 1`. The same law as
`Distributions.MvNormal` with mean `μ` everywhere and covariance
`scale^2 * ϕ^abs(i - j) / (1 - ϕ^2)`.

Endpoints: `logpdf(x)`.
"""
const ar1 = _OTHER_DISTRIBUTION_BINDINGS[7]

"""
    categorical_logit(logits)

Categorical law over the classes `1:length(logits)` with probabilities
`softmax(logits)`: the same law as
`Distributions.Categorical(LogExpFunctions.softmax(logits))`.

Endpoints: `logpdf(observed)`.
"""
const categorical_logit = _OTHER_DISTRIBUTION_BINDINGS[8]

"""
    categorical_logit_ref(nonreference_logits)

Categorical law over the classes `1:(length(nonreference_logits) + 1)` in
which class 1 has logit 0 and class `k > 1` has logit
`nonreference_logits[k - 1]`: the law of
`categorical_logit([0.0; nonreference_logits])`, without forming the padded
vector.

Endpoints: `logpdf(observed)`.
"""
const categorical_logit_ref = _OTHER_DISTRIBUTION_BINDINGS[9]

"""
    poisson(rate)

Poisson law of a count with mean `rate > 0`: the same law as
`Distributions.Poisson(rate)`.

Named bindings: `log_rate`, the logarithm of `rate`, in place of `rate`, as in
`poisson(; log_rate = η).logpdf(y)` for a log link.

Endpoints: `logpdf(observed)`, `cdf(observed)`, `ccdf(observed)`, and the two
terms whose sum is `logpdf`: `logkernel(observed)`, which reads the rate, and
`lognormalizer(observed)`, the data-only `-log(observed!)`.
"""
const poisson = _OTHER_DISTRIBUTION_BINDINGS[10]

"""
    gamma(shape, rate)

Gamma law of `x ≥ 0` with shape `shape > 0` and rate `rate > 0`, so with mean
`shape / rate`. The second parameter is a rate, not a scale: this is the same
law as `Distributions.Gamma(shape, 1 / rate)`, whose second argument is the
scale.

Named bindings: `scale`, which is `1 / rate`, or `log_rate`, the logarithm of
`rate`, in place of `rate`, as in `gamma(; shape = α, scale = θ).logpdf(x)`.
The mean `mu`, its logarithm `log_mu`, or the log scale `log_scale` can also replace the rate.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`.
"""
const gamma = _OTHER_DISTRIBUTION_BINDINGS[11]

"""
    beta(a, b)

Beta law of `x` in `[0, 1]` with shapes `a > 0` and `b > 0`: the same law as
`Distributions.Beta(a, b)`. For nonpositive or NaN shapes, `logpdf` returns `-Inf`.

For finite shapes the slopes of `logpdf` by `x`, `a` and `b` at `x = 0` and `x = 1` are by
convention the limits of the slopes inside the interval, which can be infinite. Rounding
can turn a very small one into 0 or give it the wrong sign: by `b` at `x = 0`,
`gradient_kernel` returns 0 for the shapes (0.5, 1e16) and about -2e-16 for
`(eps(), prevfloat(2.0))`, where the limit is about 1e-16.
For the five pairs of shapes above 2.5e305 tested on Julia 1.10.12, Enzyme 0.13.235
returned `NaN` by `a` and `b` at both ends. At `x = 1` it also returned `Inf` by `x`
where the limit is `-Inf`.
The sign of an infinite slope at `x = -0.0` is not promised.

The form by log odds, `logit_mu` with `precision`, does not promise its slopes there yet.
At `x = 0`, `logit_mu = 0` and `precision = 2`, for example, the limit by `logit_mu` is
`-Inf`: `gradient_kernel`, `jax.grad` and Enzyme 0.13.235 return `NaN`.

Named bindings: supply `precision`, the sum of the shapes, with the mean `mu` or its log odds `logit_mu`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `quantile(p)`.
"""
const beta = _OTHER_DISTRIBUTION_BINDINGS[12]

"""
    binomial(n, p)

Binomial law of the number of successes in `n` trials with success
probability `p`: the same law as `Distributions.Binomial(n, p)`.

Named bindings: `logit`, the log-odds `log(p / (1 - p))`, `cloglog`, its complementary log-log coordinate, or `probit`, its standard normal quantile, in place of `p`.

Endpoints: `logpdf(observed)`, `cdf(observed)`, `ccdf(observed)`, and the two
terms whose sum is `logpdf`: `logkernel(observed)`, which reads `p`, and
`lognormalizer(observed)`, the data-only log binomial coefficient.
"""
const binomial = _OTHER_DISTRIBUTION_BINDINGS[13]

"""
    negative_binomial2(mu, phi)

Negative binomial law of a count with mean `mu` and variance
`mu + mu^2 / phi`, Stan's `neg_binomial_2(mu, phi)`: the same law as
`Distributions.NegativeBinomial(phi, phi / (mu + phi))`.

Named bindings: `log_mu`, the logarithm of the mean.

Observations may be real numbers. The density is finite only on nonnegative
whole counts; fractional, negative and nonfinite observations have log density
`-Inf`. CDF endpoints include counts through `floor(observed)`.

Endpoints: `logpdf(observed)`, `logkernel(observed)`, `lognormalizer(observed)`,
`cdf(observed)`, `ccdf(observed)`. The log density is the sum of the log
kernel and the data-only log normalizer, `-log(observed!)` on the support.
"""
const negative_binomial2 = _OTHER_DISTRIBUTION_BINDINGS[14]

"""
    beta_binomial(n, alpha, beta)

Beta-binomial law of a count in `0:n`: binomial over `n` trials with a success
probability drawn from a beta law with shapes `alpha` and `beta`. The same law
as `Distributions.BetaBinomial(n, alpha, beta)`. For nonpositive or NaN shapes,
`logpdf` returns `-Inf`.

Named bindings: use `precision`, the sum of the shapes, with the mean `mu` or its log odds `logit_mu` for the given trial count.

Endpoints: `logpdf(observed)`, `cdf(observed)`, `ccdf(observed)`.
"""
const beta_binomial = _OTHER_DISTRIBUTION_BINDINGS[15]

"""
    inverse_gamma(shape, scale)

Inverse-gamma law of `x > 0` with shape `shape > 0` and scale `scale > 0`:
`1 / x` has a gamma law with shape `shape` and rate `scale`. The same law as
`Distributions.InverseGamma(shape, scale)`.

Named bindings: `log_scale`, the logarithm of `scale`, in place of `scale`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`.
"""
const inverse_gamma = _OTHER_DISTRIBUTION_BINDINGS[16]

"""
    dirichlet(alpha)

Dirichlet law of a probability vector `x` with concentrations `alpha`: the
same law as `Distributions.Dirichlet(alpha)`. If any concentration is
nonpositive or NaN, `logpdf` returns `-Inf`.

`x` is any `AbstractVector{Float64}`, such as a column that a plate over
`eachcol` hands on.

Endpoints: `logpdf(x)`.
"""
const dirichlet = _OTHER_DISTRIBUTION_BINDINGS[17]

"""
    lkj_corr_cholesky(eta)

LKJ law with shape `eta > 0` of the lower Cholesky factor `L` of a correlation
matrix, Stan's `lkj_corr_cholesky(eta)`; `eta = 1` is uniform over
correlation matrices. For a `K × K` factor it is the same law as
`Distributions.LKJCholesky(K, eta, 'L')`. For nonpositive or NaN `eta`,
`logpdf` returns `-Inf`.

Endpoints: `logpdf(L)`.
"""
const lkj_corr_cholesky = _OTHER_DISTRIBUTION_BINDINGS[18]

"""
    zero_inflated_poisson(rate, zi)

Zero-inflated Poisson law of a count: a structural zero with probability `zi`,
otherwise a Poisson count with mean `rate`. The same law as
`Distributions.MixtureModel([Distributions.Dirac(0), Distributions.Poisson(rate)], [zi, 1 - zi])`.

Named bindings: `log_rate`, the logarithm of `rate`, in place of `rate`.

Endpoints: `logpdf(observed)`, `cdf(observed)`, `ccdf(observed)`.
"""
const zero_inflated_poisson = _OTHER_DISTRIBUTION_BINDINGS[19]

"""
    negative_binomial(r, p)

Negative binomial law of the number of failures before the `r`-th success,
with success probability `p`: the same law as
`Distributions.NegativeBinomial(r, p)`, and Stan's
`neg_binomial(r, p / (1 - p))`.

Named bindings: `log_r`, the logarithm of the shape.

Endpoints: `logpdf(observed)`, `cdf(observed)`, `ccdf(observed)`.
"""
const negative_binomial = _OTHER_DISTRIBUTION_BINDINGS[20]

"""
    weibull(k, theta)

Weibull law of `x ≥ 0` with shape `k > 0` and scale `theta > 0`: the same law
as `Distributions.Weibull(k, theta)`.

Named bindings: `log_k` and `log_theta`, the logarithms of the shape and scale, respectively.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`.
"""
const weibull = _OTHER_DISTRIBUTION_BINDINGS[21]

"""
    zero_inflated_binomial(n, p, zi)

Zero-inflated binomial law of a count: a structural zero with probability
`zi`, otherwise a binomial count over `n` trials with success probability `p`.
The same law as
`Distributions.MixtureModel([Distributions.Dirac(0), Distributions.Binomial(n, p)], [zi, 1 - zi])`.

Named bindings: `logit`, the log-odds `log(p / (1 - p))`, in place of `p`.

Endpoints: `logpdf(observed)`, `cdf(observed)`, `ccdf(observed)`,
`logkernel(observed)`, `lognormalizer(observed)`.
"""
const zero_inflated_binomial = _OTHER_DISTRIBUTION_BINDINGS[22]

"""
    zero_inflated_binomial_logit_zi(n, p, zi_logit)

The law of `zero_inflated_binomial(n, p, zi)` with the zero-inflation
probability given by its log-odds:
`zero_inflated_binomial(n, p, 1 / (1 + exp(-zi_logit)))`, without forming a
rounded `zi`.

Named bindings: `logit`, the log-odds `log(p / (1 - p))`, in place of `p`.

Endpoints: `logpdf(observed)`, `logkernel(observed)`,
`lognormalizer(observed)`.
"""
const zero_inflated_binomial_logit_zi = _OTHER_DISTRIBUTION_BINDINGS[23]

include("dirichlet_multinomial.jl")
include("multinomial.jl")
include("chinese_restaurant_process.jl")
include("positive_families.jl")
include("discrete_adapters.jl")

# One component is chosen for the entire observed vector. Columns of the
# parameter matrices are component laws; rows are positions within the one
# event. Each matrix may independently have one row, shared by every position,
# or one row per observation. Component columns never broadcast.
# Row selection chooses between valid integer values before indexing; it needs
# no lazy branch or branch cache in a position cell.
# The two nested plates retain both data-derived loops, while the
# shared mixture fold keeps any family-specific cell density in one place.
# Each law checks its parameter matrix's component count against the weights
# and passes the weights on as given. The fold's only reader of the component
# scores is then its weighting plate: RK composes the component plate into that
# plate, and `logsumexp` streams the weighted scores, without a buffer per
# event. The weights' logs are taken before that plate, from the weights alone:
# in a plate over events that share the weights, they are shared work of the
# event cell, which RK computes once per call rather than once per event.
# Weights that vary by event instead cost one K-entry vector per event; a log
# computed inside the weighting plate (or by a plate composed into it) would
# avoid that vector but run once per event even when the weights are shared.
@kernel _product_mixture_fold(component_scores::Vector{Float64},
        weights::Vector{Float64}) = begin
    log_weights = log.(weights)
    weighted = plate(component_scores, log_weights) do score, log_weight
        log_weight + score
    end
    return LogExpFunctions.logsumexp(weighted)
end

@kernel product_mixture_logdensity(component_scores::Vector{Float64},
        weights::Vector{Float64}) = begin
    # A singleton vector is broadcast by plate; that would assign one weight
    # to every component instead of representing one weight per component.
    # The check returns the scores, so the weights reach the fold as given.
    checked_scores = length(component_scores) == length(weights) ?
        component_scores : throw(DimensionMismatch("mixture weights must match components"))
    return _product_mixture_fold(checked_scores, weights)
end

@kernel bernoulli_product_mixture_logdensity(observed::Vector{Bool},
        probabilities::Matrix{Float64}, weights::Vector{Float64}) = begin
    rows_checked = (size(probabilities, 1) == 1 || size(probabilities, 1) == length(observed)) ?
        probabilities : throw(DimensionMismatch("probabilities need one row or one per observation"))
    checked_probabilities = size(rows_checked, 2) == length(weights) ?
        rows_checked : throw(DimensionMismatch("mixture weights must match components"))
    nrows = size(checked_probabilities, 1)
    components = plate(1:length(weights)) do k
        cells = plate(1:length(observed)) do i
            row = ifelse(nrows == 1, 1, i)
            bernoulli(checked_probabilities[row, k]).logpdf(observed[i])
        end
        sum(cells)
    end
    return _product_mixture_fold(components, weights)
end

@kernel binomial_product_mixture_logdensity(observed::Vector{Int},
        trials::Matrix{Int}, probabilities::Matrix{Float64},
        weights::Vector{Float64}) = begin
    matched_probabilities = ((size(trials, 1) == 1 || size(trials, 1) == length(observed)) &&
        size(trials, 2) == size(probabilities, 2)) ?
        probabilities : throw(DimensionMismatch("trials need one row or one per observation and matching components"))
    rows_checked = (size(matched_probabilities, 1) == 1 || size(matched_probabilities, 1) == length(observed)) ?
        matched_probabilities : throw(DimensionMismatch("probabilities need one row or one per observation"))
    checked_probabilities = size(rows_checked, 2) == length(weights) ?
        rows_checked : throw(DimensionMismatch("mixture weights must match components"))
    nrows = size(trials, 1)
    prows = size(checked_probabilities, 1)
    components = plate(1:size(trials, 2)) do k
        cells = plate(1:length(observed)) do i
            ni = ifelse(nrows == 1, 1, i)
            pi = ifelse(prows == 1, 1, i)
            binomial(trials[ni, k], checked_probabilities[pi, k]).logpdf(observed[i])
        end
        sum(cells)
    end
    return _product_mixture_fold(components, weights)
end

# Logit-scale versions: `logits[i, k]` is component k's log-odds at position i.
# Each cell reads the scalar law's logit HAVE route, so a saturated
# probability keeps its log-space tail. Passing `logistic(eta)` to the
# probability laws above instead rounds the probability first, and
# `log1p(-p)` then loses the tail (it is -Inf from about eta = 37). A
# structural-zero component uses logit -Inf (probability 0); +Inf is
# probability 1.
@kernel bernoulli_logit_product_mixture_logdensity(observed::Vector{Bool},
        logits::Matrix{Float64}, weights::Vector{Float64}) = begin
    rows_checked = (size(logits, 1) == 1 || size(logits, 1) == length(observed)) ?
        logits : throw(DimensionMismatch("logits need one row or one per observation"))
    checked_logits = size(rows_checked, 2) == length(weights) ?
        rows_checked : throw(DimensionMismatch("mixture weights must match components"))
    nrows = size(checked_logits, 1)
    successes = sum(observed)
    failures = length(observed) - successes
    components = plate(1:length(weights)) do k
        cells = plate(1:nrows) do i
            logit = checked_logits[i, k]
            value = if nrows == 1
                # Repeated logits share exact Boolean counts. Keep zero-count
                # masses lazy, including empty events with nonfinite logits.
                success_mass = successes == 0 ? 0.0 :
                    successes * bernoulli(; logit).logpdf(true)
                failure_mass = failures == 0 ? 0.0 :
                    failures * bernoulli(; logit).logpdf(false)
                success_mass + failure_mass
            else
                bernoulli(; logit).logpdf(observed[i])
            end
            value
        end
        sum(cells)
    end
    return _product_mixture_fold(components, weights)
end

@kernel binomial_logit_product_mixture_logdensity(observed::Vector{Int},
        trials::Matrix{Int}, logits::Matrix{Float64},
        weights::Vector{Float64}) = begin
    matched_logits = ((size(trials, 1) == 1 || size(trials, 1) == length(observed)) &&
        size(trials, 2) == size(logits, 2)) ?
        logits : throw(DimensionMismatch("trials need one row or one per observation and matching components"))
    rows_checked = (size(matched_logits, 1) == 1 || size(matched_logits, 1) == length(observed)) ?
        matched_logits : throw(DimensionMismatch("logits need one row or one per observation"))
    checked_logits = size(rows_checked, 2) == length(weights) ?
        rows_checked : throw(DimensionMismatch("mixture weights must match components"))
    nrows = size(trials, 1)
    lrows = size(checked_logits, 1)
    components = plate(1:size(trials, 2)) do k
        cells = plate(1:length(observed)) do i
            ni = ifelse(nrows == 1, 1, i)
            li = ifelse(lrows == 1, 1, i)
            binomial(; n = trials[ni, k],
                logit = checked_logits[li, k]).logpdf(observed[i])
        end
        sum(cells)
    end
    return _product_mixture_fold(components, weights)
end

# Zero-inflated Binomial cells, both probabilities on the log-odds scale:
# `logits[i, k]` is component k's success log-odds at position i and
# `zi_logits[i, k]` the log-odds of its structural zero. Each cell reads
# `zero_inflated_binomial_logit_zi` through the logit HAVE route, so neither
# probability is formed and both tails stay in log space. A component that
# never produces a nonzero count uses logit -Inf (any zero-inflation value).
@kernel zero_inflated_binomial_logit_product_mixture_logdensity(
        observed::Vector{Int}, trials::Matrix{Int}, logits::Matrix{Float64},
        zi_logits::Matrix{Float64}, weights::Vector{Float64}) = begin
    matched_logits = ((size(trials, 1) == 1 || size(trials, 1) == length(observed)) &&
        size(trials, 2) == size(logits, 2)) ?
        logits : throw(DimensionMismatch("trials need one row or one per observation and matching components"))
    checked_zi_logits = ((size(zi_logits, 1) == 1 || size(zi_logits, 1) == length(observed)) &&
        size(zi_logits, 2) == size(logits, 2)) ?
        zi_logits : throw(DimensionMismatch("zero-inflation logits need one row or one per observation and matching components"))
    rows_checked = (size(matched_logits, 1) == 1 || size(matched_logits, 1) == length(observed)) ?
        matched_logits : throw(DimensionMismatch("logits need one row or one per observation"))
    checked_logits = size(rows_checked, 2) == length(weights) ?
        rows_checked : throw(DimensionMismatch("mixture weights must match components"))
    nrows = size(trials, 1)
    lrows = size(checked_logits, 1)
    zrows = size(checked_zi_logits, 1)
    components = plate(1:size(trials, 2)) do k
        cells = plate(1:length(observed)) do i
            ni = ifelse(nrows == 1, 1, i)
            li = ifelse(lrows == 1, 1, i)
            zi = ifelse(zrows == 1, 1, i)
            zero_inflated_binomial_logit_zi(; n = trials[ni, k],
                logit = checked_logits[li, k],
                zi_logit = checked_zi_logits[zi, k]).logpdf(observed[i])
        end
        sum(cells)
    end
    return _product_mixture_fold(components, weights)
end

# Hidden Markov models. The forward algorithm marginalizes the discrete state
# path of one observed sequence. `log_emissions[t, k]` is the log density of
# step t's observation under state k. `transition[i, j]` weighs a move from
# state i to state j (a row-stochastic matrix); a third axis gives the move
# into step t at index t - 1. `initial[k]` weighs the first state. Weights are
# used as given, so all-ones initial weights reproduce a forward pass that
# starts from the bare first emission. Weight arrays broadcast singleton axes.
#
# Each law has a log-weights twin (`hmm_log_weights_logdensity`, ...) that takes
# `log_transition` and `log_initial` on the log scale, as a model whose weights
# are defined there (a per-step log-softmax, say) states them: no probability
# is formed, so it is neither rounded nor taken back to the log scale. The
# probability laws with two or more states weigh each step in probability
# space instead (below, `_hmm_forward` and `_hmm_pair_logdensity`) and agree
# with their twins at the logarithms of their weights to rounding; their state
# posteriors are the twins' at those logarithms.
#
# The pass is one history scan over the (step, state) cells: a cell reads the
# previous step's K cells from the scan's own output, so no step allocates a
# carried vector (docs/src/scan.md, "Reading earlier outputs"). A cell folds
# its K predecessor terms pairwise with ReactiveKernels' `_tie_exact_logaddexp`,
# whose finite ties keep exact derivatives. When one predecessor
# dominates by more than about 37 in log space, as between well-separated
# states, each fold step costs one `exp`; a max-shifted `log(sum(exp(...)))`
# costs K `exp`s and a `log` per cell, whatever the separation.
# `@_record_source` keeps these plain helpers' source for `jax_source`, which
# decides their shape tests while tracing; execution is the methods as written.
ReactiveKernels.@_record_source @inline _hmm_index(x, axis, i) = size(x, axis) == 1 ? 1 : i
ReactiveKernels.@_record_source @inline _hmm_at(x, a, b, c) =
    x[_hmm_index(x, 1, a), _hmm_index(x, 2, b), _hmm_index(x, 3, c)]
ReactiveKernels.@_record_source _hmm_broadcasts(x, a, b, c) = ndims(x) <= 3 &&
    size(x, 1) in (1, a) && size(x, 2) in (1, b) && size(x, 3) in (1, c)

# The log of the weighted sum over the K predecessors of state j at `step`,
# whose forward values start after `previous` in the history.
ReactiveKernels.@_record_source @inline function _hmm_incoming(earlier, previous,
        log_transition, j, step, K)
    total = earlier[previous + 1] + _hmm_at(log_transition, 1, j, step)
    for i in 2:K
        total = ReactiveKernels._tie_exact_logaddexp(total,
            earlier[previous + i] + _hmm_at(log_transition, i, j, step))
    end
    total
end
ReactiveKernels.@_record_source @inline function _hmm_total(forward, offset, K)
    total = forward[offset + 1]
    for k in 2:K
        total = ReactiveKernels._tie_exact_logaddexp(total, forward[offset + k])
    end
    total
end

ReactiveKernels.@_record_source _hmm_checked_emissions(log_emissions, K) =
    K >= 1 && ndims(log_emissions) == 2 &&
    size(log_emissions, 2) == K ? log_emissions :
    throw(DimensionMismatch("log emissions must be steps × states, one column per initial weight"))
ReactiveKernels.@_record_source _hmm_checked_transition(log_transition, K, T) =
    _hmm_broadcasts(log_transition, K, K, max(T - 1, 1)) ? log_transition :
    throw(DimensionMismatch("transition weights must broadcast over states × states × (steps - 1)"))

# The forward pass: entry `(t - 1) * K + k` of the history is the log weight
# of every path that is in state k at step t, with the first t emissions.
@kernel _hmm_log_weights_forward(log_emissions, log_transition,
        log_initial) = begin
    K = length(log_initial)
    T = size(log_emissions, 1)
    checked_emissions = _hmm_checked_emissions(log_emissions, K)
    checked_transition = _hmm_checked_transition(log_transition, K, T)
    # A singleton destination axis weighs a move by its origin only, so every
    # state of a step receives the same incoming term: the step's first cell
    # computes it and the carry hands it to the others.
    shared_incoming = size(checked_transition, 2) == 1
    forward = scan(1:(T * K); init = 0.0, history = 0.0) do carry, cell, earlier
        t = (cell - 1) ÷ K + 1
        j = (cell - 1) % K + 1
        incoming = t == 1 ? log_initial[j] : shared_incoming && j > 1 ? carry :
            _hmm_incoming(earlier, (t - 2) * K, checked_transition, j, t - 1, K)
        (incoming, incoming + checked_emissions[t, j])
    end
    return forward
end

# The same recursion with one scan step for each step of the series. The carry
# holds the log weight with which the paths so far enter each state. A step
# allocates that vector, so the scan's cost keeps it out of every plan that can
# use a history. FlatPPL has no history of a scan's own outputs, and its scan
# carries a vector as it is: `flatppl_source` plans this recipe.
ReactiveKernels.@_record_source _hmm_moves(log_transition, t) =
    ndims(log_transition) == 3 ?
    log_transition[:, :, min(t, size(log_transition, 3))] : log_transition
@kernel _hmm_log_weights_by_step(log_emissions, log_transition,
        log_initial) = begin
    K = length(log_initial)
    T = size(log_emissions, 1)
    checked_emissions = _hmm_checked_emissions(log_emissions, K)
    checked_transition = _hmm_checked_transition(log_transition, K, T)
    @recipe (cost = 100) totals = scan(1:T; init = log_initial) do entering, t
        weights = entering .+ checked_emissions[t, :]
        moved = logsumexp(weights .+ _hmm_moves(checked_transition, t); dims = 1)
        (vec(moved), logsumexp(weights))
    end
    return T == 0 ? 0.0 : totals[T]
end

@kernel hmm_log_weights_logdensity(log_emissions, log_transition,
        log_initial) = begin
    K = length(log_initial)
    T = size(log_emissions, 1)
    forward = _hmm_log_weights_forward(log_emissions, log_transition, log_initial)
    @recipe logpdf = T == 0 ? 0.0 : _hmm_total(forward, (T - 1) * K, K)
    @recipe logpdf = _hmm_log_weights_by_step(log_emissions, log_transition, log_initial)
    return logpdf
end

# The probability laws' forward pass weighs each step in probability space.
# Beside each log weight α, the history keeps its scaled weight exp(α - c_t),
# with c_t fixed at the step's first state, before its log weights: the
# previous step's largest log weight (the largest initial log weight at step 1)
# plus the step's largest log emission. A scaled weight is then at most the
# transition's column sum (K for a row-stochastic matrix). State j of the next
# step receives c_t + log(Σ_i transition[i, j] exp(α_i - c_t)), so a step
# costs K `exp` and K `log` where the log-space fold costs K(K - 1)
# `exp`/`log1p` pairs, and no transition weight is taken to the log scale.
# The shift's derivative cancels between c_t and the scaled sum: a finite tie
# keeps the softmax derivative (1/2, 1/2), to rounding. A sum below 2^-1000
# may have lost terms to underflow, and an infinite one is not a weight: that
# destination takes the exact fold of the log-space pass instead, over the
# logarithms of its K weights, as does every destination of a step whose
# shift is not finite (its scaled weights are zero).
ReactiveKernels.@_record_source @inline function _hmm_largest(x, offset, K)
    largest = x[offset + 1]
    for k in 2:K
        largest = max(largest, x[offset + k])
    end
    largest
end
ReactiveKernels.@_record_source @inline function _hmm_row_maximum(log_weights, t, K)
    largest = log_weights[t, 1]
    for k in 2:K
        largest = max(largest, log_weights[t, k])
    end
    largest
end
ReactiveKernels.@_record_source @inline _hmm_step_shift(alpha, log_initial,
        log_emissions, t, K) =
    (t == 1 ? _hmm_largest(log_initial, 0, K) : _hmm_largest(alpha, (t - 2) * K, K)) +
    _hmm_row_maximum(log_emissions, t, K)
ReactiveKernels.@_record_source @inline _hmm_scaled(log_weight, shift) =
    isfinite(shift) ? exp(log_weight - shift) : zero(shift)
# Σ_i transition[i, j, step] times the scaled weight of state i, whose scaled
# weights start after `offset`.
ReactiveKernels.@_record_source @inline function _hmm_weighted(scaled, offset,
        transition, j, step, K)
    total = scaled[offset + 1] * _hmm_at(transition, 1, j, step)
    for i in 2:K
        total += scaled[offset + i] * _hmm_at(transition, i, j, step)
    end
    total
end
# `_hmm_incoming` at the logarithms of the transition weights.
ReactiveKernels.@_record_source @inline function _hmm_exact_incoming(alpha,
        previous, transition, j, step, K)
    total = alpha[previous + 1] + log(_hmm_at(transition, 1, j, step))
    for i in 2:K
        total = ReactiveKernels._tie_exact_logaddexp(total,
            alpha[previous + i] + log(_hmm_at(transition, i, j, step)))
    end
    total
end
# State j's incoming term from the step whose log weights and scaled weights
# start after `previous`, with `shift` that step's c_t.
ReactiveKernels.@_record_source @inline function _hmm_scaled_incoming(alpha,
        scaled, previous, transition, j, step, K, shift)
    total = _hmm_weighted(scaled, previous, transition, j, step, K)
    0x1p-1000 <= total < Inf ? shift + log(total) :
        _hmm_exact_incoming(alpha, previous, transition, j, step, K)
end

# Entry `(t - 1) * K + k` of `alpha` is the log weight of every path that is
# in state k at step t, with the first t emissions, as in
# `_hmm_log_weights_forward`; the same entry of `scaled` is its scaled weight.
# The carry holds the previous step's shift and this step's, and with a
# singleton destination axis it hands the step's shared incoming term from its
# first state to the others.
@kernel _hmm_forward(log_emissions, transition, log_initial) = begin
    K = length(log_initial)
    T = size(log_emissions, 1)
    checked_emissions = _hmm_checked_emissions(log_emissions, K)
    shaped_transition = _hmm_checked_transition(transition, K, T)
    # The logarithm of a negative weight throws in the log-space pass; this
    # pass takes none, so it checks the weights first.
    checked_transition = isempty(shaped_transition) ||
        !(minimum(shaped_transition) < 0) ? shaped_transition :
        throw(DomainError(minimum(shaped_transition),
            "transition weights must be nonnegative"))
    shared_incoming = size(checked_transition, 2) == 1
    forward = scan(1:(T * K); init = (previous = 0.0, shift = 0.0, incoming = 0.0),
            history = (alpha = 0.0, scaled = 0.0)) do carry, cell, earlier
        t = (cell - 1) ÷ K + 1
        j = (cell - 1) % K + 1
        previous = j == 1 ? carry.shift : carry.previous
        shift = j == 1 ? _hmm_step_shift(earlier.alpha, log_initial,
            checked_emissions, t, K) : carry.shift
        incoming = t == 1 ? log_initial[j] :
            shared_incoming && j > 1 ? carry.incoming :
            _hmm_scaled_incoming(earlier.alpha, earlier.scaled, (t - 2) * K,
                checked_transition, j, t - 1, K, previous)
        alpha = incoming + checked_emissions[t, j]
        ((previous = previous, shift = shift, incoming = incoming),
         (alpha = alpha, scaled = _hmm_scaled(alpha, shift)))
    end
    return forward
end

# Two states need no history. The carry holds the weight with which the paths
# so far enter each state of the next step, in probability space, starting
# from the initial weights. A step multiplies in its emissions and moves on.
# It divides out its larger emission, whose logarithm joins the total, so it
# takes one `exp`, of minus the distance between the two log emissions. Both
# choices of the larger emission give the same function of the emissions, so a
# tie keeps the exact derivative. The weights are rescaled, with one `log`,
# only where their sum leaves [2^-300, 2^300], and at the last step.
#
# A weight too small for Float64 is dropped only where no later step can tell.
# If every transition weight is within 2^100 of the largest, each state's next
# weight comes from the larger one to far below rounding. Otherwise a small
# weight can still lead later on, and the pass returns NaN when it meets one
# below 2^-600 that is not a zero of the model. It also returns NaN at a sum
# outside [2^-500, 2^500], whose reciprocal's derivative may not fit in
# Float64, and restarts there from unit weights: reverse mode also runs
# through a pass whose value is not used, and a weight or reciprocal that is
# not finite would turn its zero sensitivities into NaN. `hmm_logdensity` then
# takes the log-space law, as it does wherever this pass is not finite (an
# observation impossible under both states, say).
ReactiveKernels.@_record_source @inline _hmm_pair_unscaled(total) =
    !(0x1p-300 <= total <= 0x1p300)
ReactiveKernels.@_record_source _hmm_pair_mixes(transition) = isempty(transition) ||
    0 < maximum(transition) * 0x1p-100 <= minimum(transition)
# A state's weight after its emission, and the weight with which the next step
# enters a state, `total` = a * from_a + b * from_b: lost if tiny although some
# path has it.
ReactiveKernels.@_record_source @inline _hmm_pair_lost(weight, entering, log_emission) =
    weight < 0x1p-600 && entering != 0 && log_emission > -Inf
ReactiveKernels.@_record_source @inline _hmm_pair_lost(total, a, from_a, b, from_b) =
    total < 0x1p-600 && !((a == 0 || from_a == 0) && (b == 0 || from_b == 0))

@kernel _hmm_pair_logdensity(log_emissions, transition, initial) = begin
    T = size(log_emissions, 1)
    checked_emissions = _hmm_checked_emissions(log_emissions, 2)
    shaped_transition = _hmm_checked_transition(transition, 2, T)
    checked_transition = isempty(shaped_transition) ||
        !(minimum(shaped_transition) < 0) ? shaped_transition :
        throw(DomainError(minimum(shaped_transition),
            "transition weights must be nonnegative"))
    mixes = _hmm_pair_mixes(checked_transition)
    steps = scan(1:T; init = (a = initial[1], b = initial[2])) do carry, t
        gap = checked_emissions[t, 2] - checked_emissions[t, 1]
        second = gap > 0
        smaller = exp(second ? -gap : gap)
        a = carry.a * (second ? smaller : 1.0)
        b = carry.b * (second ? 1.0 : smaller)
        total = a + b
        usable = 0x1p-500 <= total <= 0x1p500
        rescale = t == T || _hmm_pair_unscaled(total)
        # Chosen before dividing: an unusable sum reaches no reciprocal, whose
        # derivative divides by its square even where the quotient is unused.
        divisor = usable && rescale ? total : 1.0
        # Most steps keep their scale and hand their weights on as they are, so
        # reverse mode has no product or reciprocal to undo there. A sum that
        # keeps its scale is usable.
        now_a = !rescale ? a : usable ? a * inv(divisor) : 1.0
        now_b = !rescale ? b : usable ? b * inv(divisor) : 1.0
        # No step follows the last: its weights stay where they are.
        a_to_a = t == T ? 1.0 : _hmm_at(checked_transition, 1, 1, t)
        b_to_a = t == T ? 0.0 : _hmm_at(checked_transition, 2, 1, t)
        a_to_b = t == T ? 0.0 : _hmm_at(checked_transition, 1, 2, t)
        b_to_b = t == T ? 1.0 : _hmm_at(checked_transition, 2, 2, t)
        next_a = now_a * a_to_a + now_b * b_to_a
        next_b = now_a * a_to_b + now_b * b_to_b
        lost = !usable || !mixes && (
            _hmm_pair_lost(now_a, carry.a, checked_emissions[t, 1]) ||
            _hmm_pair_lost(now_b, carry.b, checked_emissions[t, 2]) ||
            _hmm_pair_lost(next_a, now_a, a_to_a, now_b, b_to_a) ||
            _hmm_pair_lost(next_b, now_a, a_to_b, now_b, b_to_b))
        larger = second ? checked_emissions[t, 2] : checked_emissions[t, 1]
        # The NaN is a term of its own: a constant, so the derivative never
        # depends on `lost` and reverse mode need not store it for every step.
        ((a = next_a, b = next_b),
         larger + (rescale ? log(divisor) : 0.0) + (lost ? NaN : 0.0))
    end
    return sum(steps)
end

# The probability law with one scan step per step of the series, the twin of
# `_hmm_log_weights_by_step`. For each state the carry holds the log weight with
# which the paths so far enter it.
#
# The logarithm of a weight that is zero has no derivative. The paths that use
# such a weight are therefore carried apart, as a weight that is zero but has
# their derivative. It is relative to exp(scale), with a scale for each state,
# the log weight of these paths with one in place of the zero.
ReactiveKernels.@_record_source @inline _hmm_log_weight(weight) =
    weight == 0 ? oftype(float(weight), -Inf) : log(weight)
ReactiveKernels.@_record_source @inline _hmm_shift(total) =
    isfinite(total) ? total : zero(total)
ReactiveKernels.@_record_source @inline _hmm_if_zero(weight, zero_weight, other) =
    weight == 0 ? zero_weight : other
ReactiveKernels.@_record_source @inline _hmm_apart_start(weight, count, other) =
    weight == 0 ? weight * count : other
# A share can underflow even when its product with the incoming derivative
# is near one. Apply its square root twice, in both directions.
ReactiveKernels.@_record_source @inline function _hmm_apart_route(apart, route, scale)
    # An absent route can have a finite destination scale. Its log weight
    # is -Inf, whose product with the zero tangent of 0.5 would give NaN.
    root = isfinite(route) && isfinite(scale) ? exp((route - scale) * 0.5) : 0.0
    return (apart * root) * root
end
# Even when the derivative overflows, the contribution to the value is zero.
# Two finite factors then give zero in the forward pass and Inf in reverse.
ReactiveKernels.@_record_source @inline function _hmm_apart_weight(apart, gap)
    overflow = gap > _log_max_float()
    factor = overflow ? floatmax(Float64) : exp(gap)
    return (apart * factor) * (overflow ? 2.0 : 1.0)
end
@kernel _hmm_by_step(log_emissions, transition, initial) = begin
    K = length(initial)
    T = size(log_emissions, 1)
    checked_emissions = _hmm_checked_emissions(log_emissions, K)
    checked_transition = _hmm_checked_transition(transition, K, T)
    log_transition = _hmm_log_weight.(checked_transition)
    weight = float.(initial)
    # Several zero weights can lead to the same state. Their derivatives can
    # sum to more than floatmax even if each fits. Carry their mean, counting
    # all input weights, and undo the division at each zero weight in reverse.
    count = float(K + K * K)
    log_count = log(count)
    @recipe (cost = 100) totals = scan(1:T; init = (; log_entering = _hmm_log_weight.(weight),
            apart = _hmm_apart_start.(weight, count, 0.0),
            scale = _hmm_if_zero.(weight, 0.0, -Inf))) do carry, t
        emissions = checked_emissions[t, :]
        weights = carry.log_entering .+ emissions
        scales = carry.scale .+ emissions
        total = logsumexp(weights)
        moves = _hmm_moves(checked_transition, t)
        log_moves = _hmm_moves(log_transition, t)
        routes = _hmm_if_zero.(moves, weights, scales .+ log_moves)
        scale = logsumexp(routes; dims = 1)
        apart = sum(_hmm_apart_route.(_hmm_apart_start.(moves, count, carry.apart),
                                      routes, scale); dims = 1)
        ((; log_entering = vec(logsumexp(weights .+ log_moves; dims = 1)),
            apart = vec(apart), scale = vec(scale)),
            total + sum(_hmm_apart_weight.(carry.apart, scales .- _hmm_shift(total) .- log_count)))
    end
    return T == 0 ? 0.0 : totals[T]
end

@kernel hmm_logdensity(log_emissions, transition, initial) = begin
    K = length(initial)
    T = size(log_emissions, 1)
    log_initial = log.(initial)
    # K remains a runtime input: the program is the same for every size of the
    # data, and only the selected scans run. The two-state pass is NaN where
    # the log-space law has to answer; one state always takes that law.
    weighed = K == 2 ? _hmm_pair_logdensity(log_emissions, transition, initial) : NaN
    @recipe logpdf = if K > 2
        forward = _hmm_forward(log_emissions, transition, log_initial)
        T == 0 ? 0.0 : _hmm_total(forward.alpha, (T - 1) * K, K)
    elseif isfinite(weighed)
        weighed
    else
        hmm_log_weights_logdensity(log_emissions, log.(transition), log_initial)
    end
    # One program for every number of states, at a higher cost.
    @recipe logpdf = _hmm_by_step(log_emissions, transition, initial)
    return logpdf
end

# The state path's posterior. Each law sums the weights of every state path;
# normalized, those weights are the distribution of the path given the
# observations and the parameters. Each law has a state-posterior twin with
# the same arguments (`hmm_state_posterior`, `normal_hmm_state_posterior`,
# ...), returning
#
# - `probabilities[t, k]`, the posterior probability of state k at step t
#   (forward-backward smoothing);
# - `log_filtered[t, k]`, the log probability of state k at step t given the
#   first t steps alone (the normalized forward pass);
# - `log_transition`, the log transition weights as the law reads them.
#
# The last two are the arguments of the path's law: `draw_hmm_states` draws a
# path from them exactly, last step first (forward filtering, backward
# sampling). The backward pass is a second history scan over the (step,
# state) cells, from the last step back.

# The log of the weighted sum over the K successors of a step, through step
# `s`'s emissions, when the transition does not depend on the destination.
ReactiveKernels.@_record_source @inline function _hmm_rest(later, following,
        log_emissions, s, K)
    total = log_emissions[s, 1] + later[following + 1]
    for j in 2:K
        total = ReactiveKernels._tie_exact_logaddexp(total,
            log_emissions[s, j] + later[following + j])
    end
    total
end
# The same sum out of state i at step t, through every destination's move.
ReactiveKernels.@_record_source @inline function _hmm_outgoing(later, following,
        log_emissions, log_transition, i, t, K)
    total = _hmm_at(log_transition, i, 1, t) + log_emissions[t + 1, 1] +
        later[following + 1]
    for j in 2:K
        total = ReactiveKernels._tie_exact_logaddexp(total,
            _hmm_at(log_transition, i, j, t) + log_emissions[t + 1, j] +
            later[following + j])
    end
    total
end

@kernel hmm_log_weights_state_posterior(log_emissions, log_transition,
        log_initial) = begin
    K = length(log_initial)
    T = size(log_emissions, 1)
    checked_emissions = _hmm_checked_emissions(log_emissions, K)
    checked_transition = _hmm_checked_transition(log_transition, K, T)
    forward = _hmm_log_weights_forward(log_emissions, log_transition, log_initial)
    # Cell `(T - t) * K + i` holds the log weight of every continuation of
    # state i at step t through the remaining emissions. A singleton
    # destination axis shares one sum over the successors, as forward.
    shared_outgoing = size(checked_transition, 2) == 1
    backward = scan(1:(T * K); init = 0.0, history = 0.0) do carry, cell, later
        t = T - (cell - 1) ÷ K
        i = (cell - 1) % K + 1
        rest = t == T ? 0.0 : shared_outgoing ? (i > 1 ? carry :
            _hmm_rest(later, (T - t - 1) * K, checked_emissions, t + 1, K)) :
            _hmm_outgoing(later, (T - t - 1) * K, checked_emissions,
                checked_transition, i, t, K)
        (rest, t == T || !shared_outgoing ? rest :
            _hmm_at(checked_transition, i, 1, t) + rest)
    end
    # Each step's joint weights sum to the same evidence in exact arithmetic,
    # but the two scans round differently at each split. Shift and normalize
    # within each row. If every path is impossible, -Inf - (-Inf) gives NaN.
    log_joint_cells = plate(1:(T * K)) do cell
        t = (cell - 1) % T + 1
        k = (cell - 1) ÷ T + 1
        forward[(t - 1) * K + k] + backward[(T - t) * K + k]
    end
    log_joint = reshape(log_joint_cells, T, K)
    shifts = plate(1:T) do t
        _hmm_row_maximum(log_joint, t, K)
    end
    weights = exp.(log_joint .- shifts)
    probabilities = weights ./ sum(weights; dims = 2)
    step_totals = plate(1:T) do t
        _hmm_total(forward, (t - 1) * K, K)
    end
    filtered_cells = plate(1:(T * K)) do cell
        t = (cell - 1) % T + 1
        k = (cell - 1) ÷ T + 1
        forward[(t - 1) * K + k] - step_totals[t]
    end
    log_filtered = reshape(filtered_cells, T, K)
    return (; probabilities, log_filtered, log_transition = checked_transition)
end

@kernel hmm_state_posterior(log_emissions, transition, initial) = begin
    log_transition = log.(transition)
    log_initial = log.(initial)
    return hmm_log_weights_state_posterior(log_emissions, log_transition, log_initial)
end

# Emission laws observe a vector (one stream) or a steps × streams matrix whose
# streams are independent given the state. Emission parameters broadcast over
# states × streams × steps: a per-state vector, a states × streams matrix, or
# a third axis for parameters that change with the step.
#
# A scale is read by every cell its broadcast reaches, often T cells per
# element, so its log is taken once per element, before the plate, and handed
# to each cell's family object through its `log_scale` port. With cells to
# visit, every element is read by some cell; an empty plate takes no log, as
# before.
ReactiveKernels.@_record_source @inline _hmm_log_scales(scales, cells) =
    cells == 0 ? float.(scales) : log.(scales)

# Each emission family's steps × states log emissions: the law and its
# state-posterior twin read the same matrix.
@kernel _normal_hmm_log_emissions(observed, locations, scales, K) = begin
    T = size(observed, 1)
    S = size(observed, 2)
    checked_observed = ndims(observed) <= 2 ? observed :
        throw(DimensionMismatch("observations must be a vector or a steps × streams matrix"))
    checked_locations = _hmm_broadcasts(locations, K, S, T) ? locations :
        throw(DimensionMismatch("locations must broadcast over states × streams × steps"))
    checked_scales = _hmm_broadcasts(scales, K, S, T) ? scales :
        throw(DimensionMismatch("scales must broadcast over states × streams × steps"))
    log_scales = _hmm_log_scales(checked_scales, T * K * S)
    nonzero_scales = T * K * S > 0 && all(!iszero, checked_scales)
    cells = plate(1:(T * K * S)) do cell
        t = (cell - 1) % T + 1
        k = ((cell - 1) ÷ T) % K + 1
        s = (cell - 1) ÷ (T * K) + 1
        location = _hmm_at(checked_locations, k, s, t)
        scale = _hmm_at(checked_scales, k, s, t)
        log_scale = _hmm_at(log_scales, k, s, t)
        x = checked_observed[t, s]
        if nonzero_scales
            standard_normal.logpdf((x - location) / scale) - log_scale
        else
            normal(; location, scale, log_scale).logpdf(x)
        end
    end
    log_emissions = dropdims(sum(reshape(cells, T, K, S); dims = 3); dims = 3)
    return log_emissions
end

@kernel _exponential_hmm_log_emissions(observed, scales, K) = begin
    T = size(observed, 1)
    S = size(observed, 2)
    checked_observed = ndims(observed) <= 2 ? observed :
        throw(DimensionMismatch("observations must be a vector or a steps × streams matrix"))
    checked_scales = _hmm_broadcasts(scales, K, S, T) ? scales :
        throw(DimensionMismatch("scales must broadcast over states × streams × steps"))
    log_scales = _hmm_log_scales(checked_scales, T * K * S)
    cells = plate(1:(T * K * S)) do cell
        t = (cell - 1) % T + 1
        k = ((cell - 1) ÷ T) % K + 1
        s = (cell - 1) ÷ (T * K) + 1
        exponential(; scale = _hmm_at(checked_scales, k, s, t),
            log_scale = _hmm_at(log_scales, k, s, t)).logpdf(checked_observed[t, s])
    end
    log_emissions = dropdims(sum(reshape(cells, T, K, S); dims = 3); dims = 3)
    return log_emissions
end

@kernel normal_hmm_log_weights_logdensity(observed, locations, scales,
        log_transition, log_initial) = begin
    log_emissions = _normal_hmm_log_emissions(observed, locations, scales,
        length(log_initial))
    return hmm_log_weights_logdensity(log_emissions, log_transition, log_initial)
end

@kernel normal_hmm_logdensity(observed, locations, scales, transition,
        initial) = begin
    log_emissions = _normal_hmm_log_emissions(observed, locations, scales,
        length(initial))
    return hmm_logdensity(log_emissions, transition, initial)
end

@kernel normal_hmm_log_weights_state_posterior(observed, locations, scales,
        log_transition, log_initial) = begin
    log_emissions = _normal_hmm_log_emissions(observed, locations, scales,
        length(log_initial))
    return hmm_log_weights_state_posterior(log_emissions, log_transition, log_initial)
end

@kernel normal_hmm_state_posterior(observed, locations, scales, transition,
        initial) = begin
    log_transition = log.(transition)
    log_initial = log.(initial)
    return normal_hmm_log_weights_state_posterior(observed, locations, scales,
        log_transition, log_initial)
end

@kernel exponential_hmm_log_weights_logdensity(observed, scales, log_transition,
        log_initial) = begin
    log_emissions = _exponential_hmm_log_emissions(observed, scales,
        length(log_initial))
    return hmm_log_weights_logdensity(log_emissions, log_transition, log_initial)
end

@kernel exponential_hmm_logdensity(observed, scales, transition,
        initial) = begin
    log_emissions = _exponential_hmm_log_emissions(observed, scales,
        length(initial))
    return hmm_logdensity(log_emissions, transition, initial)
end

@kernel exponential_hmm_log_weights_state_posterior(observed, scales,
        log_transition, log_initial) = begin
    log_emissions = _exponential_hmm_log_emissions(observed, scales,
        length(log_initial))
    return hmm_log_weights_state_posterior(log_emissions, log_transition, log_initial)
end

@kernel exponential_hmm_state_posterior(observed, scales, transition,
        initial) = begin
    log_transition = log.(transition)
    log_initial = log.(initial)
    return exponential_hmm_log_weights_state_posterior(observed, scales,
        log_transition, log_initial)
end

# The state-posterior twin of each hidden Markov law, by name: the kernel
# that takes the law's arguments and returns its path's posterior. `nothing`
# for any other value.
function hmm_state_posterior_name(law)
    law === hmm_logdensity && return :hmm_state_posterior
    law === hmm_log_weights_logdensity && return :hmm_log_weights_state_posterior
    law === normal_hmm_logdensity && return :normal_hmm_state_posterior
    law === normal_hmm_log_weights_logdensity &&
        return :normal_hmm_log_weights_state_posterior
    law === exponential_hmm_logdensity && return :exponential_hmm_state_posterior
    law === exponential_hmm_log_weights_logdensity &&
        return :exponential_hmm_log_weights_state_posterior
    return nothing
end

"""
    draw_hmm_states(rng, posterior) -> Vector{Int}
    draw_hmm_states!(rng, path, posterior) -> path

One exact draw of a hidden Markov law's state path from its posterior, the
value of the law's state-posterior twin (`normal_hmm_state_posterior` and so
on). The last state is drawn from its filtered probabilities, then each
earlier state given its successor, from the filtered probabilities weighed by
the move into that successor (forward filtering, backward sampling). Only
`rng` supplies randomness, so a seeded `rng` reproduces the path. Throws an
`ArgumentError` when the observations are impossible under every path.
"""
draw_hmm_states(rng, posterior) =
    draw_hmm_states!(rng, Vector{Int}(undef, size(posterior.log_filtered, 1)), posterior)

function draw_hmm_states!(rng, path::AbstractVector{<:Integer}, posterior)
    log_filtered = posterior.log_filtered
    log_transition = posterior.log_transition
    T, K = size(log_filtered)
    length(path) == T || throw(DimensionMismatch("the path has $(length(path)) " *
        "steps, the posterior $T"))
    T == 0 && return path
    weights = Vector{Float64}(undef, K)
    path[T] = _draw_log_weighted(rng, weights, k -> log_filtered[T, k])
    for t in (T - 1):-1:1
        j = path[t + 1]
        path[t] = _draw_log_weighted(rng, weights,
            i -> log_filtered[t, i] + _hmm_at(log_transition, i, j, t))
    end
    return path
end

# One index drawn with probability proportional to `exp(log_weight(k))`.
function _draw_log_weighted(rng, weights, log_weight)
    top = -Inf
    for k in eachindex(weights)
        weights[k] = log_weight(k)
        top = max(top, weights[k])
    end
    isfinite(top) || throw(ArgumentError("no hidden state has a positive, finite " *
        "posterior weight (largest log weight $top): the observations are " *
        "impossible under every state path"))
    total = 0.0
    last = 0
    for k in eachindex(weights)
        weights[k] = exp(weights[k] - top)
        total += weights[k]
        weights[k] > 0 && (last = k)
    end
    u = rand(rng) * total
    accumulated = 0.0
    for k in 1:(last - 1)
        accumulated += weights[k]
        u < accumulated && return k
    end
    return last
end

# Intrinsic conditional autoregression (ICAR). `phi[k]` is the value at node
# k of an undirected graph whose edges are the pairs (node1[e], node2[e]),
# each edge listed once. The unit-scale ICAR log density is the
# pairwise-difference penalty -1/2 Σ_e (phi[node1[e]] - phi[node2[e]])²: the
# Gaussian Markov random field whose precision is the graph Laplacian
# (degrees minus adjacency). It is improper, because adding a constant to
# every node of a connected component leaves it unchanged, so it carries no
# normalizer. A model identifies the field with a sum-to-zero constraint or
# through its likelihood, and scales it outside the law, as BYM2 does.
#
# One plate runs over the edges; each cell reads the node vector whole, so no
# per-edge gather vector is allocated. The named total is a total-only reader,
# so the sum fuses into the edge loop and no per-edge vector is filled.
@kernel icar_logdensity(phi, node1, node2) = begin
    checked_node2 = length(node2) == length(node1) ? node2 :
        throw(DimensionMismatch("node1 and node2 must list the same number of edges"))
    squares = plate(node1, checked_node2) do i, j
        difference = phi[i] - phi[j]
        difference * difference
    end
    total = sum(squares)
    return -0.5 * total
end

# K independent ICAR fields over one graph, the rows (`icar_rows_logdensity`,
# field k = `phi[k, :]`) or the columns (`icar_cols_logdensity`, field k =
# `phi[:, k]`) of one matrix: the sum of the K unit-scale ICAR densities, each
# over the same edge list. The edge plate is the outer one, as in
# `icar_logdensity`, and each edge cell sums its K squared differences over an
# inner plate of the fields; both sums are total-only readers, so neither a
# per-edge nor a per-field vector is filled. With no fields (K = 0) or no
# edges the density is zero.
@kernel icar_rows_logdensity(phi, node1, node2) = begin
    checked_node2 = length(node2) == length(node1) ? node2 :
        throw(DimensionMismatch("node1 and node2 must list the same number of edges"))
    squares = plate(node1, checked_node2) do i, j
        fields = plate(1:size(phi, 1)) do k
            difference = phi[k, i] - phi[k, j]
            difference * difference
        end
        sum(fields)
    end
    total = sum(squares)
    return -0.5 * total
end

@kernel icar_cols_logdensity(phi, node1, node2) = begin
    checked_node2 = length(node2) == length(node1) ? node2 :
        throw(DimensionMismatch("node1 and node2 must list the same number of edges"))
    squares = plate(node1, checked_node2) do i, j
        fields = plate(1:size(phi, 2)) do k
            difference = phi[i, k] - phi[j, k]
            difference * difference
        end
        sum(fields)
    end
    total = sum(squares)
    return -0.5 * total
end

const BERNOULLI_SOURCE = BERNOULLI_KERNEL_SOURCE * raw"""

bernoulli_kernel = prepare(bernoulli.logpdf;
    have = (:observed, :logit), want = :logpdf)

inputs = (; observed = true, logit = -0.7)
output = bernoulli_kernel(Tuple(inputs)...)

docs_example = (;
    name = :discrete_bernoulli_logit,
    origin = "Bernoulli distribution object with probability/logit HAVE routes (build executed)",
    inputs,
    spec = bernoulli.logpdf,
    kernel = bernoulli_kernel,
    output,
)
"""

const LOGNORMAL_SOURCE = "using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal, standard_normal\n\n" *
    LOGNORMAL_KERNEL_SOURCE * raw"""

lognormal_kernel = prepare(lognormal.logpdf;
    have = (:x, :location, :log_scale), want = :logpdf)

inputs = (; x = 1.4, location = 0.2, log_scale = log(0.9))
output = lognormal_kernel(Tuple(inputs)...)

docs_example = (;
    name = :lognormal_positive_support,
    origin = "LogNormal distribution object reusing the standard Normal family (build executed)",
    inputs,
    spec = lognormal.logpdf,
    kernel = lognormal_kernel,
    output,
)
"""

const EXPONENTIAL_SOURCE = EXPONENTIAL_KERNEL_SOURCE * raw"""

exponential_kernel = prepare(exponential.logpdf;
    have = (:x, :log_scale), want = :logpdf)
exponential_plated = plate(exponential.logpdf;
    have = (:x, :log_scale), want = :logpdf, batched = (:x,))

x = 0.7
log_scale = log(1.3)
inputs = (; x, log_scale)
output = exponential_kernel(Tuple(inputs)...)

plate_x = [0.1, 0.7, 1.4, 2.1]
plate_inputs = (; x = plate_x, log_scale)
plate_output = exponential_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :exponential_logscale,
    origin = "Exponential distribution object from scale or log scale (build executed)",
    inputs,
    spec = exponential.logpdf,
    kernel = exponential_kernel,
    output,
    plated = exponential_plated,
    plate_inputs,
    plate_output,
)
"""

const GEOMETRIC_SOURCE = GEOMETRIC_KERNEL_SOURCE * raw"""

geometric_kernel = prepare(geometric.logpdf;
    have = (:observed, :logitp), want = :logpdf)
geometric_plated = plate(geometric.logpdf;
    have = (:observed, :logitp), want = :logpdf, batched = (:observed,))

observed = 3
logitp = 0.4
inputs = (; observed, logitp)
output = geometric_kernel(Tuple(inputs)...)

plate_observed = [0, 1, 3, 2, 5]
plate_inputs = (; observed = plate_observed, logitp)
plate_output = geometric_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :geometric_logit,
    origin = "Geometric distribution object from probability or logit (build executed)",
    inputs,
    spec = geometric.logpdf,
    kernel = geometric_kernel,
    output,
    plated = geometric_plated,
    plate_inputs,
    plate_output,
)
"""

const UNIFORM_SOURCE = UNIFORM_KERNEL_SOURCE * raw"""

uniform_kernel = prepare(uniform.logpdf;
    have = (:x, :lower, :upper), want = :logpdf)
uniform_plated = plate(uniform.logpdf;
    have = (:x, :lower, :upper), want = :logpdf, batched = (:x,))

x = 0.4
lower = -1.0
upper = 2.0
inputs = (; x, lower, upper)
output = uniform_kernel(Tuple(inputs)...)

plate_x = [-0.8, -0.1, 0.4, 1.7]
plate_inputs = (; x = plate_x, lower, upper)
plate_output = uniform_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :uniform_bounded,
    origin = "Uniform distribution object with runtime bounds (build executed)",
    inputs,
    spec = uniform.logpdf,
    kernel = uniform_kernel,
    output,
    plated = uniform_plated,
    plate_inputs,
    plate_output,
)
"""

const MVNORMAL_SOURCE = MVNORMAL_KERNEL_SOURCE * raw"""

mvn_kernels = (;
    covariance = prepare(mvnormal.logpdf;
        have = (:x, :μ, :covariance), want = :logpdf),
    cholesky = prepare(mvnormal.logpdf;
        have = (:x, :μ, :chol), want = :logpdf),
    precision = prepare(mvnormal.logpdf;
        have = (:x, :μ, :precision), want = :logpdf),
    precision_cholesky = prepare(mvnormal.logpdf;
        have = (:x, :μ, :precision_chol), want = :logpdf),
)
mvn_replicated_kernels = (;
    covariance = replica(mvnormal.logpdf;
        have = (:x, :μ, :covariance), batched = :x),
    cholesky = replica(mvnormal.logpdf;
        have = (:x, :μ, :chol), batched = :x),
    precision = replica(mvnormal.logpdf;
        have = (:x, :μ, :precision), batched = :x),
    precision_cholesky = replica(mvnormal.logpdf;
        have = (:x, :μ, :precision_chol), batched = :x),
)

x = [0.4, -1.1, 0.7]
μ = [-0.2, 0.3, 0.5]
chol = [1.2 0.0 0.0; 0.25 0.8 0.0; -0.1 0.35 1.1]
covariance = chol * chol'
precision = inv(covariance)
precision_chol = Matrix(cholesky(Symmetric(precision)).L)

parametrization_inputs = (;
    covariance = (; x, μ, covariance),
    cholesky = (; x, μ, chol),
    precision = (; x, μ, precision),
    precision_cholesky = (; x, μ, precision_chol),
)
parametrization_outputs = (;
    covariance = mvn_kernels.covariance(Tuple(parametrization_inputs.covariance)...),
    cholesky = mvn_kernels.cholesky(Tuple(parametrization_inputs.cholesky)...),
    precision = mvn_kernels.precision(Tuple(parametrization_inputs.precision)...),
    precision_cholesky = mvn_kernels.precision_cholesky(
        Tuple(parametrization_inputs.precision_cholesky)...),
)

mvn_kernel = mvn_kernels.cholesky
mvn_replicated = mvn_replicated_kernels.cholesky
inputs = (; x, μ, chol)
output = parametrization_outputs.cholesky

replica_x = hcat(x, x .+ [0.2, -0.1, 0.3])
replica_inputs = (; x = replica_x, μ, chol)
replica_output = mvn_replicated(Tuple(replica_inputs)...)

docs_example = (;
    name = :multivariate_normal_have_want,
    origin = "one multivariate Normal graph planned from covariance, Cholesky, or precision HAVE boundaries (build executed)",
    inputs,
    kernel = mvn_kernel,
    output,
    spec = mvnormal.logpdf,
    kernels = mvn_kernels,
    parametrization_inputs,
    parametrization_outputs,
    replicated = mvn_replicated,
    replicated_kernels = mvn_replicated_kernels,
    replica_inputs,
    replica_output,
)
"""

const AR1_SOURCE = AR1_KERNEL_SOURCE * raw"""

ar1_kernel = prepare(ar1.logpdf;
    have = (:x, :μ, :ϕ, :log_scale), want = :logpdf)
ar1_replicated = replica(ar1.logpdf;
    have = (:x, :μ, :ϕ, :log_scale), batched = :x)

x = [0.1, 0.5, -0.2, 0.3, 0.7, 0.4]
μ = 0.2
ϕ = 0.65
log_scale = log(0.7)
inputs = (; x, μ, ϕ, log_scale)
output = ar1_kernel(Tuple(inputs)...)

replica_x = hcat(x, x .+ [0.1, -0.2, 0.0, 0.3, -0.1, 0.2])
replica_inputs = (; x = replica_x, μ, ϕ, log_scale)
replica_output = ar1_replicated(Tuple(replica_inputs)...)

docs_example = (;
    name = :stationary_ar1,
    origin = "stationary AR(1) distribution object (build executed)",
    inputs,
    spec = ar1.logpdf,
    kernel = ar1_kernel,
    output,
    replicated = ar1_replicated,
    replica_inputs,
    replica_output,
)
"""

const POISSON_SOURCE = POISSON_KERNEL_SOURCE * raw"""

poisson_kernel = prepare(poisson.logpdf;
    have = (:observed, :log_rate), want = :logpdf)
poisson_plated = plate(poisson.logpdf;
    have = (:observed, :log_rate), want = :logpdf, batched = (:observed,))

observed = 3
log_rate = log(2.5)
inputs = (; observed, log_rate)
output = poisson_kernel(Tuple(inputs)...)

plate_observed = [0, 1, 3, 2, 5]
plate_inputs = (; observed = plate_observed, log_rate)
plate_output = poisson_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :poisson_lograte,
    origin = "Poisson distribution object from rate or log rate (build executed)",
    inputs,
    spec = poisson.logpdf,
    kernel = poisson_kernel,
    output,
    plated = poisson_plated,
    plate_inputs,
    plate_output,
)
"""

const GAMMA_SOURCE = GAMMA_KERNEL_SOURCE * raw"""

gamma_kernel = prepare(gamma.logpdf;
    have = (:x, :shape, :log_rate), want = :logpdf)
gamma_plated = plate(gamma.logpdf;
    have = (:x, :shape, :log_rate), want = :logpdf, batched = (:x,))

x = 1.4
shape = 2.0
log_rate = log(1.5)
inputs = (; x, shape, log_rate)
output = gamma_kernel(Tuple(inputs)...)

plate_x = [0.3, 1.4, 2.2, 0.9]
plate_inputs = (; x = plate_x, shape, log_rate)
plate_output = gamma_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :gamma_shape_rate,
    origin = "Gamma distribution object from shape with rate, scale, or log rate (build executed)",
    inputs,
    spec = gamma.logpdf,
    kernel = gamma_kernel,
    output,
    plated = gamma_plated,
    plate_inputs,
    plate_output,
)
"""

const BETA_SOURCE = BETA_KERNEL_SOURCE * raw"""

beta_kernel = prepare(beta.logpdf;
    have = (:x, :a, :b), want = :logpdf)
beta_plated = plate(beta.logpdf;
    have = (:x, :a, :b), want = :logpdf, batched = (:x,))

x = 0.3
a = 2.0
b = 5.0
inputs = (; x, a, b)
output = beta_kernel(Tuple(inputs)...)

plate_x = [0.1, 0.3, 0.6, 0.85]
plate_inputs = (; x = plate_x, a, b)
plate_output = beta_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :beta_unit_interval,
    origin = "Beta distribution object on the unit interval (build executed)",
    inputs,
    spec = beta.logpdf,
    kernel = beta_kernel,
    output,
    plated = beta_plated,
    plate_inputs,
    plate_output,
)
"""

const BINOMIAL_SOURCE = BINOMIAL_KERNEL_SOURCE * raw"""

binomial_kernel = prepare(binomial.logpdf;
    have = (:observed, :n, :logit), want = :logpdf)
binomial_plated = plate(binomial.logpdf;
    have = (:observed, :n, :logit), want = :logpdf, batched = (:observed,))

observed = 3
n = 10
logit = 0.2
inputs = (; observed, n, logit)
output = binomial_kernel(Tuple(inputs)...)

plate_observed = [0, 3, 7, 10]
plate_inputs = (; observed = plate_observed, n, logit)
plate_output = binomial_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :binomial_logit,
    origin = "Binomial distribution object from probability or logit with fixed trials (build executed)",
    inputs,
    spec = binomial.logpdf,
    kernel = binomial_kernel,
    output,
    plated = binomial_plated,
    plate_inputs,
    plate_output,
)
"""

const NEGATIVE_BINOMIAL2_SOURCE = NEGATIVE_BINOMIAL2_KERNEL_SOURCE * raw"""

negative_binomial2_kernel = prepare(negative_binomial2.logpdf;
    have = (:observed, :mu, :phi), want = :logpdf)
negative_binomial2_plated = plate(negative_binomial2.logpdf;
    have = (:observed, :mu, :phi), want = :logpdf, batched = (:observed,))

observed = 3
mu = 2.5
phi = 1.5
inputs = (; observed, mu, phi)
output = negative_binomial2_kernel(Tuple(inputs)...)

plate_observed = [0, 1, 3, 7]
plate_inputs = (; observed = plate_observed, mu, phi)
plate_output = negative_binomial2_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :negative_binomial2_stan,
    origin = "NB2 count object with Stan neg_binomial_2(mu, phi) semantics (build executed)",
    inputs,
    spec = negative_binomial2.logpdf,
    kernel = negative_binomial2_kernel,
    output,
    plated = negative_binomial2_plated,
    plate_inputs,
    plate_output,
)
"""

const BETA_BINOMIAL_SOURCE = BETA_BINOMIAL_KERNEL_SOURCE * raw"""

beta_binomial_kernel = prepare(beta_binomial.logpdf;
    have = (:observed, :n, :alpha, :beta), want = :logpdf)
beta_binomial_plated = plate(beta_binomial.logpdf;
    have = (:observed, :n, :alpha, :beta), want = :logpdf, batched = (:observed,))

observed = 3
n = 10
alpha = 2.0
beta_shape = 5.0
inputs = (; observed, n, alpha, beta = beta_shape)
output = beta_binomial_kernel(Tuple(inputs)...)

plate_observed = [0, 3, 7, 10]
plate_inputs = (; observed = plate_observed, n, alpha, beta = beta_shape)
plate_output = beta_binomial_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :beta_binomial_stan,
    origin = "Beta-binomial count object with Stan beta_binomial(n, alpha, beta) semantics (build executed)",
    inputs,
    spec = beta_binomial.logpdf,
    kernel = beta_binomial_kernel,
    output,
    plated = beta_binomial_plated,
    plate_inputs,
    plate_output,
)
"""

const INVERSE_GAMMA_SOURCE = INVERSE_GAMMA_KERNEL_SOURCE * raw"""

inverse_gamma_kernel = prepare(inverse_gamma.logpdf;
    have = (:x, :shape, :log_scale), want = :logpdf)
inverse_gamma_plated = plate(inverse_gamma.logpdf;
    have = (:x, :shape, :log_scale), want = :logpdf, batched = (:x,))

x = 1.4
shape = 3.0
log_scale = log(2.0)
inputs = (; x, shape, log_scale)
output = inverse_gamma_kernel(Tuple(inputs)...)

plate_x = [0.6, 1.4, 2.2, 3.1]
plate_inputs = (; x = plate_x, shape, log_scale)
plate_output = inverse_gamma_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :inverse_gamma_scale,
    origin = "Inverse-Gamma distribution object from shape with scale or log scale (build executed)",
    inputs,
    spec = inverse_gamma.logpdf,
    kernel = inverse_gamma_kernel,
    output,
    plated = inverse_gamma_plated,
    plate_inputs,
    plate_output,
)
"""

const DIRICHLET_SOURCE = DIRICHLET_KERNEL_SOURCE * raw"""

dirichlet_kernel = prepare(dirichlet.logpdf;
    have = (:x, :alpha), want = :logpdf)

alpha = [2.0, 3.0, 1.5]
x = [0.2, 0.5, 0.3]
inputs = (; x, alpha)
output = dirichlet_kernel(Tuple(inputs)...)

docs_example = (;
    name = :dirichlet_simplex,
    origin = "Dirichlet distribution object on the probability simplex (build executed)",
    inputs,
    spec = dirichlet.logpdf,
    kernel = dirichlet_kernel,
    output,
)
"""

const LKJ_CORR_CHOLESKY_SOURCE = LKJ_CORR_CHOLESKY_KERNEL_SOURCE * raw"""

lkj_corr_cholesky_kernel = prepare(lkj_corr_cholesky.logpdf;
    have = (:L, :eta), want = :logpdf)

# A 2×2 correlation Cholesky factor (0.6² + 0.8² = 1) and LKJ shape η = 2.
L = [1.0 0.0; 0.6 0.8]
eta = 2.0
inputs = (; L, eta)
output = lkj_corr_cholesky_kernel(L, eta)

docs_example = (;
    name = :lkj_corr_cholesky_factor,
    origin = "LKJ prior on a correlation-matrix Cholesky factor (build executed)",
    inputs,
    spec = lkj_corr_cholesky.logpdf,
    kernel = lkj_corr_cholesky_kernel,
    output,
)
"""

const ZERO_INFLATED_POISSON_SOURCE = ZERO_INFLATED_POISSON_KERNEL_SOURCE * raw"""

zero_inflated_poisson_kernel = prepare(zero_inflated_poisson.logpdf;
    have = (:observed, :log_rate, :zi), want = :logpdf)
zero_inflated_poisson_plated = plate(zero_inflated_poisson.logpdf;
    have = (:observed, :log_rate, :zi), want = :logpdf, batched = (:observed,))

observed = 0
log_rate = log(2.5)
zi = 0.2
inputs = (; observed, log_rate, zi)
output = zero_inflated_poisson_kernel(Tuple(inputs)...)

plate_observed = [0, 1, 0, 3]
plate_inputs = (; observed = plate_observed, log_rate, zi)
plate_output = zero_inflated_poisson_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :zero_inflated_poisson_stan,
    origin = "ZIP count object with Stan zero_inflated_poisson(rate, zi) semantics (build executed)",
    inputs,
    spec = zero_inflated_poisson.logpdf,
    kernel = zero_inflated_poisson_kernel,
    output,
    plated = zero_inflated_poisson_plated,
    plate_inputs,
    plate_output,
)
"""

const NEGATIVE_BINOMIAL_SOURCE = NEGATIVE_BINOMIAL_KERNEL_SOURCE * raw"""

negative_binomial_kernel = prepare(negative_binomial.logpdf;
    have = (:observed, :r, :p), want = :logpdf)
negative_binomial_plated = plate(negative_binomial.logpdf;
    have = (:observed, :r, :p), want = :logpdf, batched = (:observed,))

observed = 3
r = 2.5
p = 0.4
inputs = (; observed, r, p)
output = negative_binomial_kernel(Tuple(inputs)...)

plate_observed = [0, 1, 3, 7]
plate_inputs = (; observed = plate_observed, r, p)
plate_output = negative_binomial_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :negative_binomial_stan,
    origin = "NB1 count object with Stan neg_binomial(alpha, beta) semantics (build executed)",
    inputs,
    spec = negative_binomial.logpdf,
    kernel = negative_binomial_kernel,
    output,
    plated = negative_binomial_plated,
    plate_inputs,
    plate_output,
)
"""

const WEIBULL_SOURCE = WEIBULL_KERNEL_SOURCE * raw"""

weibull_kernel = prepare(weibull.logpdf;
    have = (:x, :k, :theta), want = :logpdf)
weibull_plated = plate(weibull.logpdf;
    have = (:x, :k, :theta), want = :logpdf, batched = (:x,))

x = 1.5
k = 2.0
theta = 1.2
inputs = (; x, k, theta)
output = weibull_kernel(Tuple(inputs)...)

plate_x = [0.5, 1.5, 2.5, 4.0]
plate_inputs = (; x = plate_x, k, theta)
plate_output = weibull_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :weibull_stan,
    origin = "Weibull scale object with Stan weibull(alpha, sigma) semantics (build executed)",
    inputs,
    spec = weibull.logpdf,
    kernel = weibull_kernel,
    output,
    plated = weibull_plated,
    plate_inputs,
    plate_output,
)
"""
const ZERO_INFLATED_BINOMIAL_SOURCE = ZERO_INFLATED_BINOMIAL_KERNEL_SOURCE * raw"""

zero_inflated_binomial_kernel = prepare(zero_inflated_binomial.logpdf;
    have = (:observed, :n, :p, :zi), want = :logpdf)
zero_inflated_binomial_plated = plate(zero_inflated_binomial.logpdf;
    have = (:observed, :n, :p, :zi), want = :logpdf, batched = (:observed,))

observed = 0
n = 3
p = 0.5
zi = 0.2
inputs = (; observed, n, p, zi)
output = zero_inflated_binomial_kernel(Tuple(inputs)...)

plate_observed = [0, 1, 0, 3]
plate_inputs = (; observed = plate_observed, n, p, zi)
plate_output = zero_inflated_binomial_plated(Tuple(plate_inputs)...)

docs_example = (;
    name = :zero_inflated_binomial_stan,
    origin = "ZIB count object with zero_inflated_binomial(n, p, zi) semantics (build executed)",
    inputs,
    spec = zero_inflated_binomial.logpdf,
    kernel = zero_inflated_binomial_kernel,
    output,
    plated = zero_inflated_binomial_plated,
    plate_inputs,
    plate_output,
)
"""

end # module DistributionKernelSources
