# Statistics' `median` and `quantile` as recorded sources that every source
# generator translates (`ReactiveKernelsStatisticsExt`). Each target brings only
# its `sort`. Statistics selects the entries with a partial sort; the order of the
# whole copy holds the same ones.

# `median(x)` of a vector of floats, as `Statistics.median!` computes it: no
# entries is its ArgumentError, any NaN entry gives NaN (`sort` puts it last),
# and otherwise the entry in the middle of Julia's order (`isless`: -0.0 before
# 0.0), or for an even count the `middle` of the two there, `a / 2 + b / 2`.
@_record_source function _median_of_floats(x, T)
    n = length(x)
    n > 0 || throw(ArgumentError("median of an empty array is undefined"))
    s = sort(x)
    h = div(n + 1, 2)
    middle = isodd(n) ? s[h] : s[h] / 2 + s[h + 1] / 2
    return isnan(s[n]) ? T(NaN) : middle
end
# Of a vector of integers, a Float64.
@_record_source function _median_of_integers(x)
    n = length(x)
    n > 0 || throw(ArgumentError("median of an empty array is undefined"))
    s = sort(x)
    h = div(n + 1, 2)
    return isodd(n) ? Float64(s[h]) : s[h] / 2 + s[h + 1] / 2
end

# `quantile(x, p; alpha, beta)` for one probability, as `Statistics._quantile`
# reads it from the sorted entries `s`. With one entry both neighbours are it.
# `P` is the type of the probability, in which the place between two entries is
# worked out, and `near` the relative distance at which two entries are `≈`.
@_record_source function _sorted_quantile(s, p, alpha, beta, P, near)
    0 <= p <= 1 || throw(ArgumentError("input probability out of [0,1] range"))
    0 <= alpha <= 1 || throw(ArgumentError("alpha parameter out of [0,1] range"))
    0 <= beta <= 1 || throw(ArgumentError("beta parameter out of [0,1] range"))
    return _quantile_between(s, p, alpha, beta, P, near)
end
@_record_source function _quantile_between(s, p, alpha, beta, P, near)
    n = length(s)
    place = n * p + P(alpha + p * (1 - alpha - beta))
    j = max(min(trunc(Int64, place), n - 1), 1)
    part = clamp(place - j, P(0), P(1))
    a = s[j]
    b = s[min(j + 1, n)]
    # Where the two are close, `(1 - part) * a + part * b` may fall as `part`
    # grows; where they are not, `b - a` may overflow.
    close = isfinite(a) && isfinite(b) && abs(a - b) <= near * max(abs(a), abs(b))
    return close ? a + part * (b - a) : (1 - part) * a + part * b
end
@_record_source function _quantile_order(x)
    n = length(x)
    n > 0 || throw(ArgumentError("empty data vector"))
    s = sort(x)
    isnan(s[n]) && throw(ArgumentError("quantiles are undefined in presence of NaNs or missing values"))
    return s
end
@_record_source _quantile_of(x, p, alpha, beta, P, near) = _sorted_quantile(_quantile_order(x), p, alpha, beta, P, near)
@_record_source function _quantiles_of(x, p, alpha, beta, P, near)
    s = _quantile_order(x)
    return [_sorted_quantile(s, q, alpha, beta, P, near) for q in p]
end
# The last two arguments for entries of type `E` and probabilities of type `Q`.
_quantile_types(E, Q) = Q <: AbstractFloat ? Q : Float64, E <: AbstractFloat ? sqrt(eps(E)) : 0.0
