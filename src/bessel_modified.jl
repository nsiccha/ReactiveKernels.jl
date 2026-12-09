# The exponentially scaled modified Bessel function of the first kind,
# exp(-x) I_nu(x) for nu >= 0 and x >= 0, and its logarithm
# (`rk_logbesselix`), as arithmetic a source backend can emit and its AD
# compiler can differentiate in x. The C++ standard library's
# `std::cyl_bessel_i` cannot serve there: it has no scaled form, so it
# overflows above x of about 713, libstdc++ alone provides it, and C generated
# from it needs the C++ runtime.
#
# The algorithm is the one the JAX helper `_rk_besselix` implements
# (`ext/ReactiveKernelsSpecialFunctionsExt.jl`), with the same three regimes:
# the power series for nu < 25 and x <= 30, Debye's uniform expansion in large
# order for nu >= 25, and for nu < 25 with x > 30 that expansion at orders of
# at least 25 followed by the downward recurrence. Every loop has a trip count
# that depends on neither nu nor x.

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

# The power series of I_nu(x) (DLMF 10.25.2) with its leading term
# (x/2)^nu / gamma(nu + 1) taken out, less its first term 1:
# sum_k (x^2/4)^k / (k! (nu + 1)_k) over k = 1 to 63. Every term is positive,
# so the sum is accurate to rounding, and through k = 63 it converges for
# nu >= 0 and x <= 30. Returning it without the 1 lets `_logbesselix_series`
# take its logarithm with `log1p`, accurate where the sum is small.
@_record_source function _besselix_series_tail(nu, x)
    quarter = 0.25 * x * x
    term = one(x)
    tail = zero(x)
    for k in 1:63
        term *= quarter / (k * (nu + k))
        tail += term
    end
    return tail
end

# exp(-x) I_nu(x) for 0 <= nu < 25 and 0 <= x <= 30, by the power series.
# `log_gamma` is loggamma(nu + 1). Orders 0 and 1 take their factor without a
# logarithm, so the value and its slope at x = 0 are exact there; any other
# order is 0 at x = 0, with slope 0 (the slope is infinite for 0 < nu < 1).
@_record_source function _besselix_series(nu, x, log_gamma)
    scale = nu == 0 ? exp(-x) : (nu == 1 ? 0.5 * x * exp(-x) :
        (x == 0 ? zero(x) : exp(nu * log(0.5 * x) - x - log_gamma)))
    return scale * (1 + _besselix_series_tail(nu, x))
end

# log(exp(-x) I_nu(x)) by the same series, its leading factor in log space:
# finite wherever x > 0, also where exp(-x) I_nu(x) underflows, which it does
# at an order large against x. At x = 0 every term of the tail is 0, so the
# series is exact there for every order: 0 at order 0, -Inf at any other,
# with the derivative -1 and +Inf that ordinary differentiation gives.
@_record_source function _logbesselix_series(nu, x, log_gamma)
    lead = nu == 0 ? -x : nu * log(0.5 * x) - x - log_gamma
    return lead + log1p(_besselix_series_tail(nu, x))
end

# The parts of the uniform expansion in large order through U_12 (DLMF
# 10.41.3) for nu >= 25 and finite x > 0, with p = nu / sqrt(nu^2 + x^2):
# exp(-x) I_nu(x) = exp(exponent) / sqrt(2 pi r) * s with r = sqrt(nu^2 + x^2)
# and s = sum_k U_k(p) / nu^k. U_k(p) = p^k V_k(p^2), so the sum over k is a
# polynomial in p / nu whose coefficients are the polynomials V_k in p^2;
# both are evaluated by Horner's rule from literal coefficients. With
# t = x / nu the exponent nu (eta - x / nu) is
# nu / (sqrt(1 + t^2) + t) - nu asinh(1 / t).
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
    @eval @_record_source function _besselix_debye_parts(nu, x)
        r = sqrt(nu * nu + x * x)
        p = nu / r
        p2 = p * p
        w = p / nu
        t = x / nu
        root = sqrt(1 + t * t)
        $(statements...)
        return nu / (root + t) - nu * log((1 + root) / t), r, s
    end
end

# exp(-x) I_nu(x) for nu >= 25 and finite x > 0, by the uniform expansion.
@_record_source function _besselix_debye(nu, x)
    (exponent, r, s) = _besselix_debye_parts(nu, x)
    return exp(exponent) / sqrt(2 * pi * r) * s
end

# Its logarithm, without the exponential, which underflows once the exponent
# falls below about -745 (an order large against x).
@_record_source function _logbesselix_debye(nu, x)
    (exponent, r, s) = _besselix_debye_parts(nu, x)
    return exponent - 0.5 * log(2 * pi * r) + log(s)
end

# exp(-x) I_nu(x) for 0 <= nu < 25 and finite x > 30: the expansion at the
# orders mu and mu + 1, mu = nu + ceil(25 - nu) the first of nu, nu + 1, ...
# that is at least 25, then the downward recurrence
# I_(v-1) = (2v / x) I_v + I_(v+1), which is stable for I, back to nu. The
# recurrence takes ceil(25 - nu) of the loop's 25 steps, at most 25 for
# nu >= 0, so the loop's trip count is fixed: a source backend differentiates
# it in reverse (JAX does not, through a loop whose trip count is a value).
# exp(-x) I_nu(x) is about 1 / sqrt(2 pi x) here, so it does not underflow.
@_record_source function _besselix_shifted(nu, x)
    steps = ceil(25 - nu)
    order = nu + steps
    upper = _besselix_debye(order + 1, x)
    lower = _besselix_debye(order, x)
    for step in 1:25
        if step <= steps
            below = 2 * order / x * lower + upper
            upper = lower
            lower = below
            order -= 1
        end
    end
    return lower
end

# exp(-x) I_nu(x) for a finite nu >= 0 and x >= 0, 0 at x = Inf (its limit)
# and NaN for a NaN operand. The series needs loggamma, so the method and its
# recorded source are defined by the SpecialFunctions extension.
function _besselix_nonnegative end

"""
    rk_logbesselix(nu, x)

The logarithm of the exponentially scaled modified Bessel function of the
first kind, `log(besselix(nu, x)) = log(I_nu(x)) - x`, for an order `nu >= 0`
and an argument `x >= 0`: Stan's `log_modified_bessel_first_kind(nu, x) - x`.
It is finite wherever `x > 0`, also where `besselix(nu, x)` underflows to 0,
which it does at an order large against `x` (from order 71 at `x = 1/400`).
There `log(besselix(nu, x))` is `-Inf` and its derivative in `x` the NaN
`0 / 0`; this one's derivative is finite, the ratio
`nu / x + I_(nu+1)(x) / I_nu(x) - 1`.

The function is RK's own recorded arithmetic, with no library Bessel
function: the power series for `nu < 25` and `x <= 30`, Debye's uniform
expansion in large order for `nu >= 25`, both in log space, and otherwise
that expansion followed by the downward recurrence, whose value cannot
underflow; every loop has a fixed trip count. Native Julia runs it, and `jax_source` and `cpp_source`
translate it, so every backend computes the same value and differentiates
it in `x` by its own ordinary reverse pass; there is no derivative rule.
Within about `1e-13` relative of a 512-bit series, the derivative within
about `1e-10` of that ratio. The order is data: no derivative in it is
provided.

At `x = 0` it is `0` for `nu = 0` and `-Inf` otherwise, at `x = Inf` it is
`-Inf`, and a NaN operand gives NaN. A negative or infinite order or a
negative argument throws a `DomainError`. The series needs `loggamma`, so
the method is defined when SpecialFunctions is loaded.

```
using ReactiveKernels, SpecialFunctions
rk_logbesselix(71, 1 / 400)        # -709.3116..., where besselix(71, 1 / 400) == 0
rk_logbesselix(3, 2.0) ≈ log(besselix(3, 2.0))
```
"""
function rk_logbesselix end
