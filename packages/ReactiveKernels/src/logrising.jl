# The log rising factorial log((a)_m) = loggamma(a + m) - loggamma(a): the
# shape-plus-count difference of the overdispersed count laws (beta-binomial,
# negative binomial, Dirichlet-multinomial). For a whole count
# 0 <= m <= _LOGRISING_PRODUCT_MAX it is log Π_{j<m} (a + j), with partial
# Σ_{j<m} 1/(a + j). In the ordinary shape range each chunk carries four
# interleaved product/derivative recurrences and costs one log and one
# division. For large shapes, both values use the summed log1p correction
# below. Longer whole counts, fractional counts, and counts below zero down
# to half the shape use a differenced Stirling expansion. Where an argument
# is too small for it and the two are close, the recurrence of the gamma
# function moves both up first. Subtracting the two log-gammas or
# digammas there loses the increment. Other counts and shapes take the
# `loggamma`/`digamma` difference.
# The partial in `m` is digamma(a + m). A count is data, so ordinary AD
# selects only the `a` cut.
# These are algorithm-selection thresholds, justified by the product overflow
# and Stirling remainder bounds below, not model configuration or input sizes.
# Record their single source so every backend can read the same owned primal.
@_record_source @inline _logrising_product_max() = 32
@_record_source @inline _logrising_shape_max() = 1073741824.0
@_record_source @inline _logrising_float32_max() = floatmax(Float32)
@_record_source @inline _logrising_stirling_min() = 256
@_record_source @inline _logrising_stirling_limit(a, high) = _logrising_stirling_min()
@_record_source @inline _logrising_stirling_limit(a::Float64, high::Float64) = 11
@_record_source @inline _logrising_stirling_limit(a::Float32, high::Float32) = _logrising_stirling_min32()
@_record_source @inline _logrising_stirling_min32() = 8
# For all admitted counts, (m/a)^3 <= eps(T)/64 beyond these thresholds:
# 4 * _logrising_product_max() / cbrt(eps(T)) for Float64 and for Float32,
# written out as the literals every backend reads. Both are Float64 (the
# second is the Float32 threshold exactly), so the selection below has one
# type in both arms; a Float32 shape compares with it exactly.
@_record_source @inline _logrising_large64() = 2.113796759703306e7
@_record_source @inline _logrising_large32() = 26007.978515625

# Keep the existing native aliases for consumers of these internal names.
const _LOGRISING_PRODUCT_MAX = _logrising_product_max()
const _LOGRISING_SHAPE_MAX = _logrising_shape_max()
const _LOGRISING_FLOAT32_MAX = _logrising_float32_max()
const _LOGRISING_STIRLING_MIN = _logrising_stirling_min()
const _LOGRISING_LARGE64 = _logrising_large64()
const _LOGRISING_LARGE32 = Float32(_logrising_large32())

@_record_source @inline _logrising_product_limit(a) = _logrising_shape_max()
@_record_source @inline _logrising_product_limit(a::Union{Float32, Float64}) =
    floatmax(a) > _logrising_float32_max() ? _logrising_large64() : _logrising_large32()
@_record_source @inline _logrising_large_shape(a) = false
@_record_source @inline _logrising_large_shape(a::Union{Float32, Float64}) =
    a > _logrising_product_limit(a)

# Subtract the Stirling expansions (DLMF 5.11.1–2) at a and a+m. log1p(m/a)
# retains their separation even if a+m rounds to a. The correction uses
# d = 1/a - 1/(a+m) and the factored differences of their higher powers.
# For x = min(a, a+m), the first omitted terms after the two corrections are
# bounded by |m|/(252x^6) for the value and 6|log1p(m/a)|/(252x^6) for the
# shape partial, by integrating their derivatives. At x = 8 the latter
# factor 6/(252x^6) is below eps(Float32), while at 7 it is not.
# Float64 needs more terms below 256. The same bounds after them are
# |m|/(12x^14) and (3617/510)|log1p(m/a)|/x^16. At x = 11 the latter factor
# is below eps(Float64), while at 10 the value of 7e-16 is not.
@_record_source @inline function _logrising_expansion(a, q, more::Bool, partial::Bool)
    ratio = q / a
    growth = log1p(ratio)
    scale = one(a) + ratio
    lo = inv(a)
    hi = lo / scale
    d = lo * (ratio / scale)
    squares = lo * lo + hi * hi
    twelfth = one(a) / 12
    half = one(a) / 2
    third = squares + lo * hi
    inner = twelfth - third / 360
    outer = partial ? twelfth - squares / 120 : zero(a)
    if more
        values, slopes = _logrising_more_terms(squares, third, lo * hi, partial)
        inner = inner + values
        outer = outer + slopes
    end
    value = q * (log(a) - one(a) + growth) + (a - half) * growth - d * inner
    slope = partial ? growth + d * (half + (lo + hi) * outer) : zero(a)
    return value, slope
end

# The terms from B₆ on. With s = lo^2 + hi^2 and p = lo*hi, both
# (lo^n - hi^n)/(lo - hi) for odd n and (lo^n - hi^n)/(lo^2 - hi^2) for even n
# follow x_(n+2) = s*x_n - p^2*x_(n-2), without a subtraction of close numbers.
@_record_source @inline function _logrising_more_terms(s, third, p, partial::Bool)
    w = one(s)
    p2 = p * p
    h5 = muladd(s, third, -p2)
    h7 = muladd(s, h5, -(p2 * third))
    h9 = muladd(s, h7, -(p2 * h5))
    h11 = muladd(s, h9, -(p2 * h7))
    values = (h5 * (w / 1260) - h7 * (w / 1680)) + (h9 * (w / 1188) - h11 * (691 * w / 360360))
    partial || return values, zero(s)
    g6 = muladd(s, s, -p2)
    g8 = muladd(s, g6, -(p2 * s))
    g10 = muladd(s, g8, -(p2 * g6))
    g12 = muladd(s, g10, -(p2 * g8))
    g14 = muladd(s, g12, -(p2 * g10))
    slopes = (g6 * (w / 252) - g8 * (w / 240)) + (g10 * (w / 132) - g12 * (691 * w / 32760)) + g14 * (w / 12)
    return values, slopes
end

# log Π_{j<11} (a+m+j)/(a+j) and its partial in a without the sign,
# Σ_{j<11} m/((a+j)(a+m+j)). The factors j and 11-j pair up as
# x(x+11) + j(11-j), at a and at a+m. Their difference gap = m(2a+m+11) and
# 2a(a+m) + 11(2a+m) + 121 - 2j(11-j) in the partial hold m as a factor, and all
# terms of a sum have one sign, so the increment keeps its digits. Five steps
# do for every shape. The logarithm starts at the smaller argument, where its
# own argument is not below zero: log1p(x) loses digits for x close to -1.
@_record_source @inline function _logrising_pair(c, low, high, gap, wide, state, partial::Bool)
    Q, E, N, B = state
    below = low + c
    above = high + c
    if partial
        both = below * above
        N = muladd(N, both, (wide - 2 * c) * B)
        B = B * both
    end
    return (Q * below, muladd(E, above, gap * Q), N, B)
end
@_record_source @inline function _logrising_steps(a, q, partial::Bool)
    x = a + q
    low = a * (a + 11)
    high = x * (x + 11)
    gap = q * (a + x + 11)
    wide = 2 * a * x + 11 * (a + x) + 121
    state = (one(a), zero(a), zero(a), one(a))
    state = _logrising_pair(10, low, high, gap, wide, state, partial)
    state = _logrising_pair(18, low, high, gap, wide, state, partial)
    state = _logrising_pair(24, low, high, gap, wide, state, partial)
    state = _logrising_pair(28, low, high, gap, wide, state, partial)
    Q, E, N, B = _logrising_pair(30, low, high, gap, wide, state, partial)
    down = q < 0
    ratio = (down ? -q : q) / (down ? x : a)
    rest = (down ? -E : E) / (down ? Q + E : Q)
    total = log1p(ratio + (one(a) + ratio) * rest)
    slope = partial ? (down ? -ratio : ratio) / (down ? a : x) + q * (N / B) : zero(a)
    return down ? -total : total, slope
end

# From 256 on two corrections do in every precision, and this path comes first.
# An argument below the limit moves both up by 11, where the expansion holds in
# Float64 and Float32. Off that range the steps read a shape of one and a count of
# zero, so an evaluation of both arms meets no number out of range.
@_record_source @inline function _logrising_stirling(a, m, partial::Bool)
    q = zero(a) + m
    high = a + q
    (a >= _logrising_stirling_min()) & (high >= _logrising_stirling_min()) &&
        return _logrising_expansion(a, q, false, partial)
    limit = _logrising_stirling_limit(a, high)
    near = (a < limit) | (high < limit)
    value, slope = _logrising_expansion(near ? a + 11 : a, q, limit > _logrising_stirling_min32(), partial)
    near || return value, slope
    step, partial_step = _logrising_steps(near ? a : one(a), near ? q : zero(q), partial)
    return value - step, slope + partial_step
end

# For a bounded count, write log(a+j) as log(a) + log1p(j/a). Summing the
# first two correction terms gives q*u*(1/2-v/12), with u=(q-1)/a and v=(2q-1)/a.
# The omitted value is bounded by q*(q/a)^3/3. The reciprocal expansion
# for the shape partial has relative remainder at most (1+q/a)*(q/a)^3.
# Both are below floating-point rounding in the admitted large-shape range.
@_record_source @inline function _logrising_large(a, m, partial::Bool)
    m > _logrising_product_max() && return _logrising_stirling(a, m, partial)
    m == 0 && return (zero(a), zero(a))
    q = zero(a) + m
    u = (q - 1) / a
    v = (2 * q - 1) / a
    correction = (q * u) * (one(a) / 2 - v / 12)
    slope = partial ? (q / a) * (one(a) - u / 2 + (u * v) / 6) : zero(a)
    return q * log(a) + correction, slope
end

# The product runs over a fixed _LOGRISING_PRODUCT_MAX = 32 factors a + j:
# a factor at or past the count m is one and leaves its recurrence unchanged.
# Its state is four interleaved partial products, of the factors with
# j ≡ 0, 1, 2, 3 (mod 4), and their derivatives in `a`. A vectorized backend
# therefore runs every lane through the same straight-line arithmetic, where
# a loop to each lane's own count runs all of them to the largest count in
# the batch. Natively the lazy branches stop after the block of sixteen that
# holds the count.
@_record_source @inline _logrising_start(a) =
    (one(a), one(a), one(a), one(a), zero(a), zero(a), zero(a), zero(a))

# Factors a + j, ..., a + j + 3 of the first m into the four recurrences.
@_record_source @inline function _logrising_four(a, j, m, s, partial::Bool)
    P1, P2, P3, P4, d1, d2, d3, d4 = s
    x1 = a + j
    x2 = x1 + 1
    x3 = x1 + 2
    x4 = x1 + 3
    l1 = j < m
    l2 = j + 1 < m
    l3 = j + 2 < m
    l4 = j + 3 < m
    if partial
        d1 = ifelse(l1, d1 * x1 + P1, d1)
        d2 = ifelse(l2, d2 * x2 + P2, d2)
        d3 = ifelse(l3, d3 * x3 + P3, d3)
        d4 = ifelse(l4, d4 * x4 + P4, d4)
    end
    P1 = ifelse(l1, P1 * x1, P1)
    P2 = ifelse(l2, P2 * x2, P2)
    P3 = ifelse(l3, P3 * x3, P3)
    P4 = ifelse(l4, P4 * x4, P4)
    return (P1, P2, P3, P4, d1, d2, d3, d4)
end

# Add a group's log(P1 P2 P3 P4) and P'/P to `total`. A group without
# factors adds exact zeros.
@_record_source @inline function _logrising_close(total, s, partial::Bool)
    L, D = total
    P1, P2, P3, P4, d1, d2, d3, d4 = s
    P12 = P1 * P2
    P34 = P3 * P4
    L = L + log(P12 * P34)
    if partial
        d12 = d1 * P2 + d2 * P1
        d34 = d3 * P4 + d4 * P3
        D = D + (d12 * P34 + d34 * P12) / (P12 * P34)
    end
    return (L, D)
end

# Factors a + j, ..., a + j + 15, closing the group after every four when
# `each`.
@_record_source @inline function _logrising_sixteen(a, j, m, total, s, each::Bool, partial::Bool)
    s = _logrising_four(a, j, m, s, partial)
    total, s = each ? (_logrising_close(total, s, partial), _logrising_start(a)) : (total, s)
    s = _logrising_four(a, j + 4, m, s, partial)
    total, s = each ? (_logrising_close(total, s, partial), _logrising_start(a)) : (total, s)
    s = _logrising_four(a, j + 8, m, s, partial)
    total, s = each ? (_logrising_close(total, s, partial), _logrising_start(a)) : (total, s)
    s = _logrising_four(a, j + 12, m, s, partial)
    return total, s
end

# For a whole count 0 <= m <= _LOGRISING_PRODUCT_MAX.
@_record_source @inline function _logrising_product(a, m, partial::Bool)
    # One logarithm per group of factors: Float64 can hold 32 factors below
    # 2^30 + 64. For Float32, use at most 16 factors below 256, or four
    # across the full shape range.
    wide = floatmax(float(a)) > _logrising_float32_max()
    half = !wide
    each = wide ? false : a + m > 256
    none = (zero(a), zero(a))
    return m <= 0 ? none : begin
        total, s = _logrising_sixteen(a, 0, m, none, _logrising_start(a), each, partial)
        m <= 16 ? _logrising_close(total, s, partial) : begin
            total, s = half ? (_logrising_close(total, s, partial), _logrising_start(a)) : (total, s)
            total, s = _logrising_sixteen(a, 16, m, total, s, each, partial)
            _logrising_close(total, s, partial)
        end
    end
end

# SpecialFunctions supplies these methods through its optional extension.
function _logrising_gamma_value end
function _logrising_gamma_difference end
function _logrising_count_partial end

@_record_source @inline _logrising_count_domain(m) =
    (m >= 0) & (m <= _logrising_product_max()) & (m == floor(m))
@_record_source @inline _logrising_product_domain(a, m) =
    _logrising_count_domain(m) & (a > 0) & (a <= _logrising_product_limit(a))
@_record_source @inline _logrising_large_domain(a, m) =
    _logrising_large_shape(a) & isfinite(a) & _logrising_count_domain(m)
@_record_source @inline function _logrising_large_domain(
        a::T, m::Union{T,Base.BitInteger}) where {T<:Union{Float32,Float64}}
    return (a >= _logrising_stirling_min()) & isfinite(a) &
        (m >= 0) & (m == floor(m)) & isfinite(zero(a) + m)
end

# The lower cutoffs need both arguments in one precision, Float64 or Float32.
# For a count below zero, stop at half the shape. Further down, log1p(m/a)
# loses the slope while the two log-gammas are accurate.
@_record_source @inline function _logrising_stirling_domain(a, m)
    high = a + m
    limit = _logrising_stirling_limit(a, high)
    return (a >= limit) & (high >= limit) ?
        isfinite(a) & isfinite(zero(a) + m) & (high >= a / 2) :
        (limit < _logrising_stirling_min()) && _logrising_steps_domain(a, high, zero(a) + m)
end

# Below the cutoff the two log-gammas are faster for the value alone. They lose the
# increment only for a small count: from 1/4 on they keep all but the last two digits.
# A smaller count takes the steps where the arguments lo <= hi are close, and for
# small shapes also where both logarithms are large against their difference
# log(hi/lo). That is at least half of -log(lo) once hi^2 > lo. Up to there hi/lo is at
# most 1/sqrt(lo), which cannot overflow.
@_record_source @inline function _logrising_steps_domain(a, high, q)
    lo = ifelse(q < 0, high, a)
    hi = ifelse(q < 0, a, high)
    return (4 * abs(q) < 1) & (lo > 0) & ((hi <= 2 * lo) | (hi * hi <= lo))
end

# The product reads `count`, zero off its domain, so an evaluation of both
# arms (a vectorized backend's select) multiplies no factor out of range.
# The product costs one logarithm in Float64 and is no slower than two
# log-gammas whatever the counts. A longer count takes the series where it is
# accurate, which is faster than more factors, or else the two log-gammas.
# The value and the value with its slope use one range, so both return the
# same value.
# A shape that is a whole number becomes a float first: a product of its factors,
# or `a + m` in a narrow type, does not fit into the shape's own type.
@_record_source @inline function _logrising_value(shape, m)
    a = float(shape)
    product = _logrising_product_domain(a, m)
    count = product ? m : zero(m)
    rising = first(_logrising_product(a, count, false))
    return product ? rising : (_logrising_large_domain(a, m) ?
        first(_logrising_large(a, m, false)) : (_logrising_stirling_domain(a, m) ?
            first(_logrising_stirling(a, m, false)) : _logrising_gamma_value(a, m)))
end

# Keep the gamma partial outside the primal's reachable call graph. Backends
# that emit only values need not translate an unused digamma calculation.
@_record_source @inline function _logrising_joint(shape, m)
    a = float(shape)
    product = _logrising_product_domain(a, m)
    count = product ? m : zero(m)
    rising = _logrising_product(a, count, true)
    return product ? rising : (_logrising_large_domain(a, m) ?
        _logrising_large(a, m, true) : (_logrising_stirling_domain(a, m) ?
            _logrising_stirling(a, m, true) : _logrising_gamma_difference(a, m)))
end

# Shapes that are floats retain their arithmetic type (including Float32's shorter
# product chunks), while counts may be integral or real. Only the published values
# and partials convert to Float64; input declarations must not reject counts.
@kernel _rk_logrising_graph(a::Real, m::Real) = begin
    y::Float64 = _logrising_value(a, m)
    @recipe (y, dy_da::Float64) = _logrising_joint(a, m)
    dy_dm::Float64 = _logrising_count_partial(a, m)
    return y, dy_da, dy_dm
end
const _rk_logrising = scalar_derivative_rule(
    _rk_logrising_graph; primal = :y, partials = (a = :dy_da, m = :dy_dm),
    name = :logrising)

# The fallback preserves the authored additions and subtractions for types
# with their own arithmetic, and the evaluation order of any domain errors.
@_record_source @inline function _gamma_increment_literal(f::F, a, m, count_first, reverse) where {F}
    if reverse
        low = f(a)
        return low - f(count_first ? m + a : a + m)
    end
    return f(count_first ? m + a : a + m) - f(a)
end

@_record_source @inline _rk_gamma_increment(f::F, a, m, count_first, reverse) where {F} =
    _gamma_increment_literal(f, a, m, count_first, reverse)

# The cutoff includes the cost of chunking the product.
@_record_source @inline _gamma_increment_affordable(a::Float64, m) = m <= 32

# A literal difference can lose the increment on either side of the product
# cutoff. Go through the shared graph for these shapes, also on the reverse path.
# A fractional count is among them: the graph takes the differenced Stirling
# expansion for it, which holds for every count. `_logrising_stirling_domain`
# holds the whole counts of `_logrising_large_domain` too.
@_record_source function _gamma_increment_fallback(f::F, a, m, count_first, reverse) where {F}
    if _logrising_stirling_domain(a, m)
        step = _rk_logrising(a, m)
        return reverse ? zero(step) - step : step
    end
    return _gamma_increment_literal(f, a, m, count_first, reverse)
end

# Only a Float64 shape takes the shared graph: it publishes Float64 values and
# partials whatever the shape's type (0.1.444), so a shape of another number
# type keeps the authored difference, with its result type and its errors.
@_record_source @inline function _rk_gamma_increment(f::F, a::Float64,
        m::Union{Float64,Base.BitInteger}, count_first, reverse) where {F}
    # Off support the reverse spelling evaluates the unshifted gamma first.
    _gamma_increment_affordable(a, m) && (!reverse || a > 0) ||
        return _gamma_increment_fallback(f, a, m, count_first, reverse)
    step = _rk_logrising(a, m)
    return reverse ? zero(step) - step : step
end
