export gumbel, rayleigh, chi, chi_squared, inverse_gaussian, beta_prime, f_dist

# Weibull(shape) constructs without validation in Distributions.jl. Keep its
# unchecked arithmetic separate from the positive-law object's support guard.
ReactiveKernels.@_record_source function _unchecked_weibull_logpdf(k, x)
    z = abs(x)
    value = log(k) + (k - 1) * log(z) - z^k
    return x < 0 || isinf(x) ? -Inf : value
end

@kernel _unchecked_unit_weibull(k::Float64) = begin
    logpdf(x::Float64)::Float64 = k > 0 ? weibull(k, 1.0).logpdf(x) :
        _unchecked_weibull_logpdf(k, x)
    logcdf(x::Float64)::Float64 = k > 0 ? weibull(k, 1.0).logcdf(x) :
        LogExpFunctions.log1mexp(-(max(x, 0.0)^k))
    logccdf(x::Float64)::Float64 = k > 0 ? weibull(k, 1.0).logccdf(x) :
        -(max(x, 0.0)^k)
    cdf(x::Float64)::Float64 = exp(logcdf(x))
    ccdf(x::Float64)::Float64 = exp(logccdf(x))
end

# Shared parameter arithmetic is deliberately in the object graph. Numerical
# tail helpers receive its normalization instead of recomputing it per value.
"""
    gumbel(location, scale)

Gumbel (maximum extreme value) law with location `location` and scale
`scale > 0`: the same law as `Distributions.Gumbel(location, scale)`.

Named bindings: `log_scale`, the logarithm of `scale`, in place of `scale`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`, and `standardized(x)`, which is `(x - location) / scale`.
"""
@kernel gumbel(location::Float64, scale::Float64) = begin
    log_scale::Float64 = scale > 0 ? log(scale) : -Inf
    @recipe scale::Float64 = exp(log_scale)
    standardized(x::Float64)::Float64 = (x - location) / scale
    logpdf(x::Float64)::Float64 = begin
        if scale > 0 && !isinf(x)
            z::Float64 = standardized(x)
            -log_scale - z - exp(-z)
        else
            -Inf
        end
    end
    # An infinite x is the same infinite z for every location and scale; the
    # lazy arms return it as a constant, without the arithmetic whose slope in
    # the scale is infinite (0 * Inf = NaN, or an infinite slope of a
    # constant tail).
    logcdf(x::Float64)::Float64 = begin
        z::Float64 = x == Inf ? Inf : (x == -Inf ? -Inf : standardized(x))
        -exp(-z)
    end
    logccdf(x::Float64)::Float64 = begin
        z::Float64 = x == Inf ? Inf : (x == -Inf ? -Inf : standardized(x))
        _log1mexp_negexp(-z)
    end
    cdf(x::Float64)::Float64 = exp(logcdf(x))
    ccdf(x::Float64)::Float64 = exp(logccdf(x))
    quantile(p::Float64)::Float64 = location - scale * log(-log(p))
end

"""
    rayleigh(scale)

Rayleigh law of `x ≥ 0` with scale `scale > 0`: the same law as
`Distributions.Rayleigh(scale)`.

Named bindings: `log_scale`, the logarithm of `scale`, in place of `scale`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`.
"""
@kernel rayleigh(scale::Float64) = begin
    log_scale::Float64 = scale > 0 ? log(scale) : -Inf
    @recipe scale::Float64 = exp(log_scale)
    logpdf(x::Float64)::Float64 =
        scale > 0 && x > 0 && isfinite(x) ? log(x) - 2log_scale - 0.5(x / scale)^2 : -Inf
    # x = Inf returns the constant tail before (x / scale)^2, whose slopes
    # there are infinite.
    logccdf(x::Float64)::Float64 = x <= 0 ? 0.0 : (x == Inf ? -Inf : -0.5(x / scale)^2)
    logcdf(x::Float64)::Float64 = LogExpFunctions.log1mexp(logccdf(x))
    cdf(x::Float64)::Float64 = -expm1(logccdf(x))
    ccdf(x::Float64)::Float64 = exp(logccdf(x))
    quantile(p::Float64)::Float64 = scale * sqrt(-2log1p(-p))
end

"""
    chi_squared(nu)

Chi-squared law with `nu > 0` degrees of freedom, the gamma law with shape
`nu / 2` and rate `1 / 2`: the same law as `Distributions.Chisq(nu)`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`.
"""
@kernel chi_squared(nu::Float64) = begin
    shape::Float64 = nu / 2
    rate::Float64 = 0.5
    logpdf(x::Float64)::Float64 = gamma(shape, rate).logpdf(x)
    logcdf(x::Float64)::Float64 = gamma(shape, rate).logcdf(x)
    logccdf(x::Float64)::Float64 = gamma(shape, rate).logccdf(x)
    cdf(x::Float64)::Float64 = exp(logcdf(x))
    ccdf(x::Float64)::Float64 = exp(logccdf(x))
    quantile(p::Float64)::Float64 = gamma(shape, rate).quantile(p)
end

"""
    chi(nu)

Chi law with `nu > 0` degrees of freedom, the law of the square root of a
chi-squared variable: the same law as `Distributions.Chi(nu)`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`,
`quantile(p)`.
"""
@kernel chi(nu::Float64) = begin
    shape::Float64 = nu / 2
    # Guarded as gamma's normalizer is: loggamma of a negative shape throws
    # or is finite, and the density below rejects such a shape before it.
    log_gamma_shape::Float64 = shape > 0 ? loggamma(shape) : Inf
    log_normalizer::Float64 = (1 - shape) * log(2.0) - log_gamma_shape
    # Outside nu > 0 (NaN included) the density is -Inf with a zero slope, as
    # chi_squared's and gamma's are.
    logpdf(x::Float64)::Float64 = nu > 0 ?
        (x < 0 ? -Inf : (x == Inf ? -Inf : (x == 0 ?
            (nu == 1 ? log_normalizer : (nu < 1 ? Inf : -Inf)) :
            log_normalizer + (nu - 1) * log(x) - 0.5x^2))) : -Inf
    # x = Inf returns the constant tail before 0.5x^2, whose slope in x is
    # infinite there.
    logcdf(x::Float64)::Float64 = x <= 0 ? -Inf : (x == Inf ? 0.0 :
        _gamma_log_tail(shape, 0.5x^2, log_gamma_shape, false))
    logccdf(x::Float64)::Float64 = x <= 0 ? 0.0 : (x == Inf ? -Inf :
        _gamma_log_tail(shape, 0.5x^2, log_gamma_shape, true))
    cdf(x::Float64)::Float64 = exp(logcdf(x))
    ccdf(x::Float64)::Float64 = exp(logccdf(x))
    quantile(p::Float64)::Float64 = sqrt(chi_squared(nu).quantile(p))
end

# The density given the logarithm of the mean. expm1 retains small deviations
# when the observation nearly equals the mean. Its reverse rule reuses the
# exponential of the log ratio. The kernel declares no argument types, as
# Gamma's density kernels do not: its arguments are the law's own declared
# values, and its call would otherwise be checked on a value the cell computes
# (the normalizer), which evaluates each cell whole.
@kernel _inverse_gaussian_linked_logpdf(x, log_mu, lambda, log_normalizer) = begin
    residual::Float64 = if lambda > 0 && x > 0 && isfinite(x)
        t = log(x) - log_mu
        rk_expm1(t) / sqrt(x)
    else
        0.0
    end
    value::Float64 = lambda > 0 && x > 0 && isfinite(x) ?
        log_normalizer - 1.5log(x) - 0.5lambda * residual^2 : -Inf
end

"""
    inverse_gaussian(mu, lambda)

Inverse Gaussian law of `x > 0` with mean `mu > 0` and shape `lambda > 0`:
the same law as `Distributions.InverseGaussian(mu, lambda)`.
An invalid mean or shape (nonpositive or NaN) gives `logpdf(x) = -Inf`
with zero gradient.

Named bindings: `log_mu`, the logarithm of the mean.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`.
"""
@kernel inverse_gaussian(mu::Float64, lambda::Float64) = begin
    log_mu::Float64 = log(mu)
    # The mean from its logarithm at the cost the other laws' exponential
    # links have (`_exp_link`): a supplied `log_mu` then selects the linked
    # density below by cost. With the logarithm's own inverse at the cost of
    # an ordinary recipe the two densities cost the same from `log_mu`, and
    # which one a program took depended on how many recipes each route counts.
    @recipe mu::Float64 = _exp_link(log_mu)
    log_normalizer::Float64 = lambda > 0 ? 0.5 * (log(lambda) - log(2pi)) : -Inf
    logpdf(x::Float64)::Float64 = begin
        # Each coordinate has its density, as the Gamma law's have. A supplied
        # `log_mu` selects the first; a supplied `mu` selects the second, one
        # expression in the observation, whose shared factor and logarithm
        # leave a plate's sum.
        lp::Float64 = _inverse_gaussian_linked_logpdf(x, log_mu, lambda, log_normalizer)
        @recipe lp::Float64 = mu > 0 && lambda > 0 && x > 0 && isfinite(x) ?
            log_normalizer - 1.5log(x) - 0.5lambda * ((x / mu - 1) / sqrt(x))^2 : -Inf
        lp
    end
    logcdf(x::Float64)::Float64 = rk_inverse_gaussian_logtail(mu, lambda, x, false)
    logccdf(x::Float64)::Float64 = rk_inverse_gaussian_logtail(mu, lambda, x, true)
    cdf(x::Float64)::Float64 = exp(logcdf(x))
    ccdf(x::Float64)::Float64 = exp(logccdf(x))
end

# Both BetaPrime and FDist are this law, with a different scale. Passing the
# log scale avoids forming nu2/nu1, or x*nu1/nu2, before taking a logarithm.
@kernel _scaled_beta_prime(alpha::Float64, beta::Float64, log_scale::Float64) = begin
    log_beta::Float64 = logbeta(alpha, beta)
    logpdf(x::Float64)::Float64 = begin
        if x < 0 || x == Inf
            -Inf
        elseif x == 0
            alpha == 1 ? -log_beta - log_scale : (alpha < 1 ? Inf : -Inf)
        else
            log_y::Float64 = log(x) - log_scale
            log_fraction::Float64 = -LogExpFunctions.log1pexp(-log_y)
            log_complement::Float64 = -LogExpFunctions.log1pexp(log_y)
            (alpha - 1) * log_fraction + (beta + 1) * log_complement - log_beta - log_scale
        end
    end
    logcdf(x::Float64)::Float64 = begin
        if x <= 0
            -Inf
        elseif x == Inf
            0.0
        else
            log_y::Float64 = log(x) - log_scale
            log_fraction::Float64 = -LogExpFunctions.log1pexp(-log_y)
            log_complement::Float64 = -LogExpFunctions.log1pexp(log_y)
            _beta_log_tail(alpha, beta, log_fraction, log_complement, log_beta, false)
        end
    end
    logccdf(x::Float64)::Float64 = begin
        if x <= 0
            0.0
        elseif x == Inf
            -Inf
        else
            log_y::Float64 = log(x) - log_scale
            log_fraction::Float64 = -LogExpFunctions.log1pexp(-log_y)
            log_complement::Float64 = -LogExpFunctions.log1pexp(log_y)
            _beta_log_tail(alpha, beta, log_fraction, log_complement, log_beta, true)
        end
    end
    cdf(x::Float64)::Float64 = exp(logcdf(x))
    ccdf(x::Float64)::Float64 = exp(logccdf(x))
end

"""
    beta_prime(alpha, beta)

Beta prime law of `x > 0` with shapes `alpha > 0` and `beta > 0`, the law of
`y / (1 - y)` for `y` beta-distributed with those shapes: the same law as
`Distributions.BetaPrime(alpha, beta)`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`.
"""
@kernel beta_prime(alpha::Float64, beta::Float64) = begin
    log_scale::Float64 = 0.0
    logpdf(x::Float64)::Float64 = alpha > 0 && beta > 0 ?
        _scaled_beta_prime(alpha, beta, log_scale).logpdf(x) : -Inf
    logcdf(x::Float64)::Float64 = _scaled_beta_prime(alpha, beta, log_scale).logcdf(x)
    logccdf(x::Float64)::Float64 = _scaled_beta_prime(alpha, beta, log_scale).logccdf(x)
    cdf(x::Float64)::Float64 = exp(logcdf(x))
    ccdf(x::Float64)::Float64 = exp(logccdf(x))
end

"""
    f_dist(nu1, nu2)

F law with numerator degrees of freedom `nu1 > 0` and denominator degrees of
freedom `nu2 > 0`: the same law as `Distributions.FDist(nu1, nu2)`.

Endpoints: `logpdf(x)`, `cdf(x)`, `ccdf(x)`, `logcdf(x)`, `logccdf(x)`.
"""
@kernel f_dist(nu1::Float64, nu2::Float64) = begin
    alpha::Float64 = nu1 / 2
    beta::Float64 = nu2 / 2
    # Keep both the logarithms and the beta normalizer inside the density
    # guard. The tails still use their original, unchecked scale.
    logpdf(x::Float64)::Float64 = nu1 > 0 && nu2 > 0 ?
        _scaled_beta_prime(alpha, beta, log(nu2) - log(nu1)).logpdf(x) : -Inf
    log_scale::Float64 = log(nu2) - log(nu1)
    logcdf(x::Float64)::Float64 = _scaled_beta_prime(alpha, beta, log_scale).logcdf(x)
    logccdf(x::Float64)::Float64 = _scaled_beta_prime(alpha, beta, log_scale).logccdf(x)
    cdf(x::Float64)::Float64 = exp(logcdf(x))
    ccdf(x::Float64)::Float64 = exp(logccdf(x))
end
