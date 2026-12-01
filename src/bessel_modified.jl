# The exponentially scaled modified Bessel function of the first kind,
# exp(-x) I_nu(x) for nu >= 0 and x >= 0, as arithmetic a source backend can
# emit and its AD compiler can differentiate in x. The C++ standard library's
# `std::cyl_bessel_i` cannot serve there: it has no scaled form, so it
# overflows above x of about 713, libstdc++ alone provides it, and C generated
# from it needs the C++ runtime.
#
# The algorithm is the one the JAX helper `_rk_besselix` implements
# (`ext/ReactiveKernelsSpecialFunctionsExt.jl`), with the same three regimes:
# the power series for nu < 25 and x <= 30, Debye's uniform expansion in large
# order for nu >= 25, and for nu < 25 with x > 30 that expansion at orders of
# at least 25 followed by the downward recurrence. Every loop has a trip count
# that does not depend on x.

# Debye's polynomials U_k(p) of the uniform expansion of I in large order
# (DLMF 10.41.10, https://dlmf.nist.gov/10.41.E10), exact from their
# recurrence U_{k+1}(p) = p^2 (1 - p^2) U_k'(p) / 2 + (1/8) int_0^p
# (1 - 5 t^2) U_k(t) dt; coefficient j + 1 of U_k is that of p^j.
function _debye_polynomials(n::Int)
    U = [Rational{BigInt}[1]]
    for _ in 1:n
        u = U[end]
        next = zeros(Rational{BigInt}, length(u) + 3)
        for j in 1:length(u)-1      # the derivative's p^(j-1) term, times p^2 (1 - p^2) / 2
            next[j+2] += j * u[j+1] / 2
            next[j+4] -= j * u[j+1] / 2
        end
        for j in 0:length(u)-1      # (1 - 5 t^2) t^j integrated from 0 to p, over 8
            next[j+2] += u[j+1] / (8 * (j + 1))
            next[j+4] -= 5 * u[j+1] / (8 * (j + 3))
        end
        while iszero(next[end])
            pop!(next)
        end
        push!(U, next)
    end
    U
end

# exp(-x) I_nu(x) for 0 <= nu < 25 and 0 <= x <= 30, by the power series
# sum_k (x/2)^(nu + 2k) / (k! gamma(nu + k + 1)) (DLMF 10.25.2) through k = 63.
# `log_gamma` is loggamma(nu + 1). Orders 0 and 1 take their factor without a
# logarithm, so the value and its slope at x = 0 are exact there; any other
# order is 0 at x = 0, with slope 0 (the slope is infinite for 0 < nu < 1).
@_record_source function _besselix_series(nu, x, log_gamma)
    quarter = 0.25 * x * x
    term = one(x)
    total = term
    for k in 1:63
        term *= quarter / (k * (nu + k))
        total += term
    end
    scale = nu == 0 ? exp(-x) : (nu == 1 ? 0.5 * x * exp(-x) :
        (x == 0 ? zero(x) : exp(nu * log(0.5 * x) - x - log_gamma)))
    return scale * total
end

# exp(-x) I_nu(x) for nu >= 25 and finite x > 0, by the uniform expansion in
# large order through U_12 (DLMF 10.41.3), with p = nu / sqrt(nu^2 + x^2).
# U_k(p) = p^k V_k(p^2), so the sum over k is a polynomial in p / nu whose
# coefficients are the polynomials V_k in p^2; both are evaluated by Horner's
# rule from literal coefficients. With t = x / nu the exponent
# nu (eta - x / nu) is nu / (sqrt(1 + t^2) + t) - nu asinh(1 / t).
let polynomials = _debye_polynomials(12), statements = Any[]
    function horner(k)
        u = polynomials[k + 1]
        value = Float64(u[3k + 1])
        for i in (k - 1):-1:0
            value = :($value * p2 + $(Float64(u[k + 2i + 1])))
        end
        value
    end
    push!(statements, :(s = $(horner(12))))
    for k in 11:-1:0
        push!(statements, :(s = s * w + $(horner(k))))
    end
    @eval @_record_source function _besselix_debye(nu, x)
        r = sqrt(nu * nu + x * x)
        p = nu / r
        p2 = p * p
        w = p / nu
        t = x / nu
        root = sqrt(1 + t * t)
        $(statements...)
        return exp(nu / (root + t) - nu * log((1 + root) / t)) / sqrt(2 * pi * r) * s
    end
end

# exp(-x) I_nu(x) for 0 <= nu < 25 and finite x > 30: the expansion at the
# orders mu and mu + 1, mu the first of nu, nu + 1, ... that is at least 25,
# then the downward recurrence I_(v-1) = (2v / x) I_v + I_(v+1), which is
# stable for I, back to nu.
@_record_source function _besselix_shifted(nu, x)
    steps = 0
    while nu + steps < 25
        steps += 1
    end
    order = nu + steps
    upper = _besselix_debye(order + 1, x)
    lower = _besselix_debye(order, x)
    for step in 1:steps
        below = 2 * order / x * lower + upper
        upper = lower
        lower = below
        order -= 1
    end
    return lower
end

# exp(-x) I_nu(x) for a finite nu >= 0 and x >= 0, 0 at x = Inf (its limit)
# and NaN for a NaN operand. The series needs loggamma, so the method and its
# recorded source are defined by the SpecialFunctions extension.
function _besselix_nonnegative end
