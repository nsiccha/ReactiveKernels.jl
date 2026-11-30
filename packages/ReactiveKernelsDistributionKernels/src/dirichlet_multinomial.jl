export dirichlet_multinomial, dirichlet_multinomial_logdensity

# These are the ordinary constructor's checks, including its acceptance of
# zero concentrations. The density below additionally enforces count support.
_dm_concentrations(alpha::AbstractVector{<:Real}) = alpha
_dm_concentrations(k::Integer) = ones(k)

@kernel _dm_count_coefficient(counts, n::Int) = begin
    normalizers = plate(counts) do y
        isinteger(y) && y >= 0 ? loggamma(Float64(y) + 1.0) : Inf
    end
    coefficient::Float64 = sum(counts) == n ?
        loggamma(Float64(n) + 1.0) - sum(normalizers) : -Inf
    return coefficient
end

# Each cell is the log rising factorial loggamma(y + a) - loggamma(a). While
# every concentration is below _LOGRISING_STIRLING_MIN, loggamma(a) is at most
# about 1164, so the difference loses at most about 3e-13 to cancellation,
# and it reuses the retained loggamma(a): one log-gamma per cell, which
# `logrising` cannot reuse. From there on the difference loses its increment
# (absolute error about eps * a * log a, all of it near a = 1e16), so every
# cell takes `logrising`, which keeps it at every concentration. The choice is
# made once per law, not per cell: a branch in each cell cost about 15 % of
# the density at small concentrations.
@kernel _dm_supported_density(counts, checked_alpha, alpha_loggamma,
        shared::Float64, coefficient::Float64) = begin
    cells = plate(counts, checked_alpha, alpha_loggamma) do y, a, lg
        loggamma(Float64(y) + a) - lg
    end
    return coefficient + shared + sum(cells)
end

@kernel _dm_supported_rising_density(counts, checked_alpha,
        shared::Float64, coefficient::Float64) = begin
    cells = plate(counts, checked_alpha) do y, a
        logrising(a, y)
    end
    return coefficient + shared + sum(cells)
end

"""
    dirichlet_multinomial(n, alpha)

Dirichlet-multinomial law of a vector of counts summing to `n > 0`, with
positive concentrations `alpha`: the same law as
`Distributions.DirichletMultinomial(n, alpha)`. Counts that do not sum to `n`
have log density `-Inf`.

Endpoints: `logpdf(observed)`.
"""
@kernel dirichlet_multinomial(n::Int, alpha) = begin
    concentrations = _dm_concentrations(alpha)
    alpha_sum::Float64 = sum(abs, concentrations)
    checked_alpha = sum(concentrations) == alpha_sum ? concentrations :
        throw(DomainError(concentrations, "DirichletMultinomial: alpha must be a positive vector."))
    checked_n::Int = n > 0 ? n :
        throw(DomainError(n, "DirichletMultinomial: n must be a positive integer."))
    # Retaining this vector separates shared concentration terms from the
    # count-dependent inner plate when many events use the same alpha.
    alpha_loggamma = loggamma.(checked_alpha)
    # loggamma(alpha_sum) - loggamma(n + alpha_sum), which cancels the same
    # way once alpha_sum is large; the law tends to the multinomial there.
    shared::Float64 = -logrising(alpha_sum, checked_n)
    literal::Bool = maximum(checked_alpha; init = 0.0) < _logrising_stirling_min()

    logpdf(observed)::Float64 = begin
        # Count-only work must not acquire a dependency on alpha through a
        # dimension-checking alias of observed. Keep the check as its own gate.
        coefficient::Float64 = _dm_count_coefficient(observed, checked_n)
        valid::Bool = length(observed) == length(checked_alpha) ? coefficient != -Inf :
            throw(DimensionMismatch("counts and concentrations must have equal lengths"))
        if valid
            literal ?
                _dm_supported_density(observed, checked_alpha, alpha_loggamma, shared, coefficient) :
                _dm_supported_rising_density(observed, checked_alpha, shared, coefficient)
        else
            -Inf
        end
    end
end

const dirichlet_multinomial_logdensity = extract(dirichlet_multinomial;
    have=(:observed, :n, :alpha), want=:logpdf)
