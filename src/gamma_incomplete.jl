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

# (P, Q) for a >= 0 and z >= 0, not both zero, with SpecialFunctions.gamma_inc's
# values at the edges. The series gives P below z = a + 1 and the continued
# fraction gives Q from there on; the other of the pair is the complement.
# The log-gamma normalization needs SpecialFunctions, so the method and its
# recorded source are defined by that extension.
function _gamma_inc_pair end
