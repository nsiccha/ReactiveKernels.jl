export chinese_restaurant_process, chinese_restaurant_process_logdensity

@traceable function _checked_crp_concentration(alpha::Real)
    (alpha > 0 && isfinite(alpha)) || throw(DomainError(alpha,
        "ChineseRestaurantProcess: the concentration must be positive and finite"))
    return Float64(alpha)
end

@traceable function _checked_crp_length(n::Integer)
    n >= 0 || throw(DomainError(n,
        "ChineseRestaurantProcess: the number of labels must be nonnegative"))
    return Int(n)
end

# One pass over the labels: the size of every cluster, zero past the last one.
# The pass stops counting at the first label that does not number the clusters
# in order of first appearance: no later label is then in 1:(clusters + 1). So
# the sizes sum to the number of labels exactly where the labels are valid. A
# label admitted at position i is at most i, which keeps every write inside
# `sizes`. JAX, C++ and JavaScript translate this form: the vector has the
# labels' length, and it is the only result.
@traceable function _crp_sizes(labels)
    sizes = fill(0, length(labels))
    clusters = 0
    for label in labels
        if _integer_observation(label) && 1 <= label <= clusters + 1
            k = Int(label)
            sizes[k] += 1
            clusters = max(clusters, k)
        else
            clusters = -1
        end
    end
    return sizes
end

@kernel _crp_occupied(sizes) = begin
    cells = plate(sizes) do m
        m == 0 ? 0 : 1
    end
    return sum(cells)
end

# Seating m customers at one table after its first: log((m - 1)!).
@kernel _crp_arrangement(sizes) = begin
    cells = plate(sizes) do m
        m == 0 ? 0.0 : loggamma(Float64(m))
    end
    return sum(cells)
end

"""
    chinese_restaurant_process(alpha, n)

Chinese restaurant process: the law of a random partition of `1:n` with
concentration `alpha > 0`, also called the Ewens law. A partition is a vector
of `n` integer labels that number its clusters in order of first appearance:
the first label is 1, and every later one is at most one above the largest
before it. With `K` clusters of sizes `m[1], ..., m[K]`, the log density is
`K * log(alpha) + loggamma(alpha) - loggamma(alpha + n) + sum(loggamma.(m))`.

Labels numbered in any other way, or not integers, have log density `-Inf`. A
vector of another length than `n` throws `DimensionMismatch`; a concentration
that is not positive and finite, or a negative `n`, throws `DomainError`.

Endpoints: `logpdf(observed)`.
"""
@kernel chinese_restaurant_process(alpha, n::Int) = begin
    checked_alpha::Float64 = _checked_crp_concentration(alpha)
    checked_n::Int = _checked_crp_length(n)
    # The first customer opens a table with probability one. Leaving out that
    # factor alpha / alpha keeps the derivative at a small concentration,
    # where K / alpha and digamma(alpha) cancel. `logrising` keeps the
    # log-gamma difference at a large one.
    seating::Float64 = -logrising(checked_alpha + 1.0, max(checked_n - 1, 0))
    logpdf(observed)::Float64 = begin
        # The sizes and their log factorials read the labels alone, so bound
        # labels leave only the terms in alpha.
        sizes = length(observed) == checked_n ? _crp_sizes(observed) :
            throw(DimensionMismatch("the number of labels must equal n"))
        valid::Bool = sum(sizes) == checked_n
        clusters::Int = _crp_occupied(sizes)
        arrangement::Float64 = _crp_arrangement(sizes)
        if valid
            Float64(max(clusters - 1, 0)) * log(checked_alpha) + seating + arrangement
        else
            -Inf
        end
    end
end

const chinese_restaurant_process_logdensity = extract(chinese_restaurant_process;
    have=(:observed, :alpha, :n), want=:logpdf)
