# The log rising factorial log((a)_m) = loggamma(a + m) - loggamma(a): the
# shape-plus-count difference of the overdispersed count laws (beta-binomial,
# negative binomial, Dirichlet-multinomial). For a whole count
# 0 <= m <= _LOGRISING_PRODUCT_MAX it is log Π_{j<m} (a + j), and its partial
# in `a`, Σ_{j<m} 1/(a + j) = P'/P, comes from the same pass. Each chunk
# carries four interleaved product/derivative recurrences and costs one
# `log` and one division. Outside that range a shape of at least
# _LOGRISING_STIRLING_MIN takes the differenced Stirling expansion below,
# where subtracting two log-gammas or digammas loses the increment; other
# counts and shapes take the `loggamma`/`digamma` difference. The partial in
# `m` is digamma(a + m); a count is data, so ordinary AD selects only the
# `a` cut.
# These are algorithm-selection thresholds, justified by the product overflow
# and Stirling remainder bounds below, not model configuration or input sizes.
# Record their single source so every backend can read the same owned primal.
@_record_source @inline _logrising_product_max() = 64
@_record_source @inline _logrising_shape_max() = 1073741824.0
@_record_source @inline _logrising_float32_max() = floatmax(Float32)
@_record_source @inline _logrising_stirling_min() = 256

# Keep the existing native aliases for consumers of these internal names.
const _LOGRISING_PRODUCT_MAX = _logrising_product_max()
const _LOGRISING_SHAPE_MAX = _logrising_shape_max()
const _LOGRISING_FLOAT32_MAX = _logrising_float32_max()
const _LOGRISING_STIRLING_MIN = _logrising_stirling_min()

# Subtract the Stirling expansions (DLMF 5.11.1–2) at a and a+m. log1p(m/a)
# retains their separation even if a+m rounds to a. The correction uses
# d = 1/a - 1/(a+m) and the factored differences of their higher powers.
# At a >= 256 the first omitted log-gamma correction is at most 1/(1260a^5).
# In the digamma difference the omitted inverse-sixth-power term is at most
# 6/(252a^6) times log1p(m/a), by integrating its derivative.
@_record_source @inline function _logrising_stirling(a, m, partial::Bool)
    q = zero(a) + m
    ratio = q / a
    growth = log1p(ratio)
    scale = one(a) + ratio
    lo = inv(a)
    hi = lo / scale
    d = lo * (ratio / scale)
    squares = lo * lo + hi * hi
    twelfth = one(a) / 12
    half = one(a) / 2
    correction = d * (twelfth - (squares + lo * hi) / 360)
    value = q * (log(a) - one(a) + growth) + (a - half) * growth - correction
    slope = partial ? growth + d * (half + (lo + hi) * (twelfth - squares / 120)) : zero(a)
    return value, slope
end

# The product runs over a fixed _LOGRISING_PRODUCT_MAX = 64 factors a + j:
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
            total = _logrising_close(total, s, partial)
            m <= 32 ? total : begin
                total, s = _logrising_sixteen(a, 32, m, total, _logrising_start(a), each, partial)
                m <= 48 ? _logrising_close(total, s, partial) : begin
                    total, s = half ? (_logrising_close(total, s, partial), _logrising_start(a)) : (total, s)
                    total, s = _logrising_sixteen(a, 48, m, total, s, each, partial)
                    _logrising_close(total, s, partial)
                end
            end
        end
    end
end

# SpecialFunctions supplies these methods through its optional extension.
function _logrising_gamma_value end
function _logrising_gamma_difference end
function _logrising_count_partial end

@_record_source @inline function _logrising_product_domain(a, m)
    return (m >= 0) & (m <= _logrising_product_max()) & (m == floor(m)) &
        (a > 0) & (a <= _logrising_shape_max())
end

# The expansion holds for any finite count m >= 0 once both a and a + m are
# at least _LOGRISING_STIRLING_MIN; whole counts are not required.
@_record_source @inline function _logrising_stirling_domain(a, m)
    return (a >= _logrising_stirling_min()) & isfinite(a) &
        (m >= 0) & isfinite(zero(a) + m)
end

# The product reads `count`, zero off its domain, so an evaluation of both
# arms (a vectorized backend's select) multiplies no factor out of range.
@_record_source @inline function _logrising_value(a, m)
    product = _logrising_product_domain(a, m)
    count = product ? m : zero(m)
    rising = first(_logrising_product(a, count, false))
    return product ? rising : (_logrising_stirling_domain(a, m) ?
        first(_logrising_stirling(a, m, false)) : _logrising_gamma_value(a, m))
end

# Keep the gamma partial outside the primal's reachable call graph. Backends
# that emit only values need not translate an unused digamma calculation.
@_record_source @inline function _logrising_joint(a, m)
    product = _logrising_product_domain(a, m)
    count = product ? m : zero(m)
    rising = _logrising_product(a, count, true)
    return product ? rising : (_logrising_stirling_domain(a, m) ?
        _logrising_stirling(a, m, true) : _logrising_gamma_difference(a, m))
end

# Shapes retain their arithmetic type (including Float32's shorter product
# chunks), while counts may be integral or real. Only the published values
# and partials convert to Float64; input declarations must not reject counts.
@kernel _rk_logrising_graph(a::Real, m::Real) = begin
    y::Float64 = _logrising_value(a, m)
    (y, dy_da::Float64) = _logrising_joint(a, m)
    dy_dm::Float64 = _logrising_count_partial(a, m)
    return y, dy_da, dy_dm
end
const _rk_logrising = scalar_derivative_rule(
    _rk_logrising_graph; primal = :y, partials = (a = :dy_da, m = :dy_dm),
    name = :logrising)
