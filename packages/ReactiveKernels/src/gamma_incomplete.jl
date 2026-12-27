# The regularized incomplete gamma functions P(a, z) and Q(a, z) = 1 - P(a, z)
# as arithmetic a source backend can emit and its AD compiler can differentiate
# in the shape as well as the argument. A library routine cannot serve there:
# the usual implementations switch to a finite sum at integer and half-integer
# shapes, which hides the shape from AD.
#
# The positive lower series is DLMF 8.7.1; the upper continued fraction is the
# contracted form of DLMF 8.9.2 (https://dlmf.nist.gov/8.7.E1,
# https://dlmf.nist.gov/8.9.E2). Shape normalization stays outside the two log
# helpers so a plate can share it. Both iterations remain ordinary runtime
# loops; near z = a their trip count grows like sqrt(a).
@_record_source function _gamma_log_lower_series(a, z, log_gamma_a)
    term = one(z)
    total = term
    k = 0
    while term > 2e-16 * total
        k += 1
        term *= z / (a + k)
        total += term
    end
    return a * log(z) - z - log_gamma_a - log(a) + log(total)
end

@_record_source function _gamma_log_upper_cf(a, z, log_gamma_a)
    b = z + 1 - a
    c = 1e300
    d = inv(b)
    h = d
    k = 0
    settled = 0
    # Continue past value convergence: at an integer shape a numerator vanishes,
    # but the remaining fraction still contributes to the shape derivative.
    while settled < 12
        k += 1
        numerator = k * (a - k)
        b += 2
        d = b + numerator * d
        d = abs(d) < 1e-300 ? 1e-300 : d
        c = b + numerator / c
        c = abs(c) < 1e-300 ? 1e-300 : c
        d = inv(d)
        delta = d * c
        h *= delta
        settled = abs(delta - 1) <= 4e-16 ? settled + 1 : 0
    end
    return a * log(z) - z - log_gamma_a + log(h)
end

# The same two iterations with their partials, for the derivative rules below.
# A backend's reverse pass over a loop of unknown length keeps a tape of every
# iteration; here the shape partial is carried forward through the loop
# instead, and the partial in the argument is the gamma density in closed form.
# The log-gamma normalization is an input of its own, so its partial is -1 and
# the caller's `loggamma` is differentiated where it is computed. Each value
# is computed by exactly the operations of the helper above, so a cut that
# needs partials returns the same bits as one that does not.
#
# log P(a, z) = a log z - z - log_gamma_a - log a + log S, S = sum_k t_k with
# t_0 = 1 and t_k = t_{k-1} z / (a + k). d t_k / d a = -t_k H_k with
# H_k = sum_{j <= k} 1 / (a + j).
@_record_source function _gamma_log_lower_joint(a, z, log_gamma_a)
    term = one(z)
    total = term
    harmonic = zero(z)
    total_a = zero(z)
    k = 0
    while term > 2e-16 * total
        k += 1
        term *= z / (a + k)
        total += term
        harmonic += inv(a + k)
        total_a -= term * harmonic
    end
    value = a * log(z) - z - log_gamma_a - log(a) + log(total)
    value_a = log(z) - inv(a) + total_a / total
    value_z = exp((a - 1) * log(z) - z - log_gamma_a - value)
    return value, value_a, value_z
end

# log Q(a, z) = a log z - z - log_gamma_a + log h, h the modified-Lentz value
# of the continued fraction. With b_a = -1 and numerator_a = k, the partials
# of its two ratios follow the same recurrences, and each iteration adds
# d_a / d + c_a / c to d(log h)/da. The value stops changing once it has
# settled, exactly as in the helper above; the partial keeps iterating until
# its own increments vanish, which at an integer shape takes longer because a
# numerator is zero there.
@_record_source function _gamma_log_upper_joint(a, z, log_gamma_a)
    b = z + 1 - a
    c = 1e300
    d = inv(b)
    h = d
    k = 0
    settled = 0
    c_a = zero(z)
    d_a = d * d
    log_h_a = d
    calm = 0
    while (settled < 12) | (calm < 3)
        k += 1
        numerator = k * (a - k)
        b += 2
        d_raw_a = k * d + numerator * d_a - 1
        c_a = k / c - numerator * c_a / (c * c) - 1
        d = b + numerator * d
        d = abs(d) < 1e-300 ? 1e-300 : d
        c = b + numerator / c
        c = abs(c) < 1e-300 ? 1e-300 : c
        d = inv(d)
        d_a = -d_raw_a * d * d
        step = d_a / d + c_a / c
        log_h_a += step
        # A NaN increment counts as calm: a partial that has overflowed cannot
        # keep the loop running once the value has settled.
        calm = abs(step) > 4e-16 * (1 + abs(log_h_a)) ? 0 : calm + 1
        # Selects, not a nested branch: the value is frozen once settled.
        delta = d * c
        active = settled < 12
        h = active ? h * delta : h
        settled = active ? (abs(delta - 1) <= 4e-16 ? settled + 1 : 0) : settled
    end
    value = a * log(z) - z - log_gamma_a + log(h)
    value_a = log(z) + log_h_a
    value_z = -exp((a - 1) * log(z) - z - log_gamma_a - value)
    return value, value_a, value_z
end

# One derivative graph per tail: a value-only recipe and a joint recipe of
# the value with its three partials. Valid where the helper is: the lower
# series for z < a + 1, the upper fraction for z >= a + 1.
@kernel _gamma_log_lower_graph(a::Float64, z::Float64, log_gamma_a::Float64) = begin
    value::Float64 = _gamma_log_lower_series(a, z, log_gamma_a)
    @recipe (value, value_a::Float64, value_z::Float64) = _gamma_log_lower_joint(a, z, log_gamma_a)
    value_n::Float64 = -1.0
    return value, value_a, value_z, value_n
end
@kernel _gamma_log_upper_graph(a::Float64, z::Float64, log_gamma_a::Float64) = begin
    value::Float64 = _gamma_log_upper_cf(a, z, log_gamma_a)
    @recipe (value, value_a::Float64, value_z::Float64) = _gamma_log_upper_joint(a, z, log_gamma_a)
    value_n::Float64 = -1.0
    return value, value_a, value_z, value_n
end

const _rk_gamma_log_lower = scalar_derivative_rule(_gamma_log_lower_graph; primal = :value,
    partials = (a = :value_a, z = :value_z, log_gamma_a = :value_n), name = :gamma_log_lower)
const _rk_gamma_log_upper = scalar_derivative_rule(_gamma_log_upper_graph; primal = :value,
    partials = (a = :value_a, z = :value_z, log_gamma_a = :value_n), name = :gamma_log_upper)

# (P, Q) for a >= 0 and z >= 0, not both zero, with SpecialFunctions.gamma_inc's
# values at the edges. The series gives P below z = a + 1 and the continued
# fraction gives Q from there on; the other of the pair is the complement.
# Both go through the derivative rules above. The log-gamma normalization
# needs SpecialFunctions, so the method and its recorded source are defined by
# that extension.
function _gamma_inc_pair end
