export multinomial, multinomial_logdensity

# y log(q) over the categories of one supported count vector. A zero count
# takes the constant arm: its logarithm and that logarithm's derivative are
# never evaluated, so a zero probability observed zero times contributes
# 0 log(0) = 0 with a finite derivative, as Distributions.Multinomial does.
@kernel _multinomial_supported_density(counts, probabilities,
        coefficient::Float64) = begin
    cells = plate(counts, probabilities) do y, q
        if y == 0
            0.0
        else
            Float64(y) * log(q)
        end
    end
    return coefficient + sum(cells)
end

"""
    multinomial(n, p)

Multinomial law of a vector of counts summing to `n >= 0` over the category
probabilities `p`, which must be nonnegative and sum to one (an integer `p`
is that many equally likely categories): the same law as
`Distributions.Multinomial(n, p)`, multinomial coefficient included. Counts
that are not nonnegative integers, or do not sum to `n`, have log density
`-Inf`; counts and probabilities of different lengths throw
`DimensionMismatch`, and invalid `n` or `p` throw `DomainError`.

Endpoints: `logpdf(observed)`.
"""
@kernel multinomial(n::Int, p) = begin
    checked_p = _checked_categorical_probabilities(p)
    checked_n::Int = _checked_trials(n)
    logpdf(observed)::Float64 = begin
        # The count-only coefficient (log n! - sum log y!, or -Inf outside the
        # support) reads no probability, so many events sharing `p` keep it
        # out of the probability-dependent cells.
        coefficient::Float64 = _dm_count_coefficient(observed, checked_n)
        valid::Bool = length(observed) == length(checked_p) ? coefficient != -Inf :
            throw(DimensionMismatch("counts and probabilities must have equal lengths"))
        if valid
            _multinomial_supported_density(observed, checked_p, coefficient)
        else
            -Inf
        end
    end
end

const multinomial_logdensity = extract(multinomial;
    have=(:observed, :n, :p), want=:logpdf)
