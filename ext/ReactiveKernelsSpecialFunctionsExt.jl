# JAX translations of SpecialFunctions functions for `jax_source`
# (`src/jax.jl`). Each is the `jax.scipy.special` counterpart, or a stable
# helper the emitted module defines. JavaScript translations for `js_source`
# (`src/js.jl`) are at the end.
module ReactiveKernelsSpecialFunctionsExt

using ReactiveKernels
using ReactiveKernels: _JaxContext, _PyVal, _jax_result, _jax_args
import ReactiveKernels: _jax_elementwise, _jax_elementwise_call, _jax_function_call
import SpecialFunctions

ReactiveKernels._cpp_external_call(ctx, ::typeof(SpecialFunctions.loggamma), args) =
    ReactiveKernels._cpp_loggamma(ctx, args)
ReactiveKernels._cpp_external_call(ctx, ::typeof(SpecialFunctions.logabsgamma), args) =
    ReactiveKernels._cpp_logabsgamma(ctx, args)
ReactiveKernels._cpp_external_call(ctx, ::typeof(SpecialFunctions.logabsbeta), args) =
    ReactiveKernels._cpp_logabsbeta(ctx, args)
ReactiveKernels._cpp_external_call(ctx, ::typeof(SpecialFunctions.digamma), args) =
    ReactiveKernels._cpp_digamma(ctx, args)
ReactiveKernels._cpp_external_call(ctx, ::typeof(SpecialFunctions.erf), args) =
    ReactiveKernels._cpp_error_function(ctx, "erf", args)
ReactiveKernels._cpp_external_call(ctx, ::typeof(SpecialFunctions.erfc), args) =
    ReactiveKernels._cpp_error_function(ctx, "erfc", args)
ReactiveKernels._cpp_external_call(ctx, ::typeof(SpecialFunctions.erfcx), args) =
    ReactiveKernels._cpp_erfcx(ctx, args)
ReactiveKernels._cpp_external_call(ctx, ::typeof(SpecialFunctions.gamma_inc), args) =
    ReactiveKernels._cpp_gamma_inc(ctx, args)
ReactiveKernels._cpp_external_call(ctx, ::typeof(SpecialFunctions.besselix), args) =
    ReactiveKernels._cpp_besselix(ctx, args)
# The unscaled function overflows above an argument of about 713, where the
# scaled one stays finite, so only the scaled one is translated.
ReactiveKernels._cpp_external_call(ctx, ::typeof(SpecialFunctions.besseli), args) =
    ReactiveKernels._cpp_error(ctx, "`besseli` is not translated to C++; ",
        "`besselix(nu, x)`, its exponentially scaled form exp(-x) besseli(nu, x), is")

# FlatPPL has `loggamma` of a positive real. For a negative one its runtime
# returns log|gamma(x)|, where Julia throws if gamma(x) is negative. The helper
# answers NaN there, as FlatPPL's log does for a negative number.
function ReactiveKernels._flatppl_elementwise(ctx, ::typeof(SpecialFunctions.loggamma))
    F = ReactiveKernels._FlatPPL
    F.once!(ctx, :loggamma) do id
        "$id(x) = ifelse(0.0 <= x, loggamma(ifelse(0.0 <= x, x, 1.0)), $(F.NOT_A_NUMBER))"
    end
end
# FlatPPL's error functions are members of a standard module, which the text
# binds to one name.
for f in (:erf, :erfc, :erfcx)
    @eval function ReactiveKernels._flatppl_elementwise(ctx, ::typeof(SpecialFunctions.$f))
        F = ReactiveKernels._FlatPPL
        special = F.once!(id -> "$id = standard_module(\"special-functions\", \"0.1\")", ctx, :special)
        F.once!(id -> "$id(x) = $special.$($(string(f)))(x)", ctx, $(QuoteNode(f)))
    end
end
# As SpecialFunctions computes it. FlatPPL evaluates both forms, so each one
# reads an x of its own range.
function ReactiveKernels._flatppl_elementwise(ctx, ::typeof(SpecialFunctions.logerfc))
    F = ReactiveKernels._FlatPPL
    erfc = ReactiveKernels._flatppl_elementwise(ctx, SpecialFunctions.erfc)
    erfcx = ReactiveKernels._flatppl_elementwise(ctx, SpecialFunctions.erfcx)
    F.once!(ctx, :logerfc) do id
        "$id(x) = ifelse(x > 0.0, log($erfcx(ifelse(x > 0.0, x, 1.0))) - x * x, " *
        "log($erfc(ifelse(x > 0.0, 0.0, x))))"
    end
end
# FlatPPL has no `logbeta`. The helper is `_rk_logbeta` of the JAX translation
# below: with y the larger operand, a large y takes loggamma(y) -
# loggamma(x + y) in Stirling form, without cancellation. FlatPPL evaluates
# both forms, so each one reads a y of its own range. An ordered selection,
# unlike min and max, leaves equal operands their own derivatives.
function ReactiveKernels._flatppl_elementwise(ctx, ::typeof(SpecialFunctions.logbeta))
    F = ReactiveKernels._FlatPPL
    loggamma = ReactiveKernels._flatppl_elementwise(ctx, SpecialFunctions.loggamma)
    F.once!(ctx, :logbeta) do id
        coefficients = (1 / 12, -1 / 360, 1 / 1260, -1 / 1680, 1 / 1188, -691 / 360360, 1 / 156, -3617 / 122400)
        series = foldr((c, tail) -> tail == "" ? "$c" : "$c + z * ($tail)", coefficients; init = "")
        push!(ctx.definitions,
            "$(id)_series(r, z) = r * ($series)",
            "$(id)_correction(x) = $(id)_series(1.0 / x, (1.0 / x) * (1.0 / x))",
            "$(id)_small(x, y) = $loggamma(x) + $loggamma(y) - $loggamma(x + y)",
            "$(id)_large(x, y) = $loggamma(x) + $(id)_correction(y) - $(id)_correction(x + y) " *
            "- (x + y - 0.5) * log1p(x / y) - x * log(y) + x",
            "$(id)_ordered(x, y) = ifelse(y <= 10.0, $(id)_small(x, ifelse(y <= 10.0, y, 1.0)), " *
            "$(id)_large(x, ifelse(y <= 10.0, 10.0, y)))")
        "$id(a, b) = $(id)_ordered(ifelse(a <= b, a, b), ifelse(a <= b, b, a))"
    end
end

# `logabsbeta` of two floats of one type for `cpp_source`
# (`ReactiveKernels._cpp_logabsbeta`), as SpecialFunctions computes it: above
# b = 8 its `loggammadiv` takes `loggamma(b) - loggamma(a + b)` without the
# cancellation of two large values. The operands are ordered by a branch, not
# by `min` and `max`, whose derivatives at a == b could both go to one operand.
ReactiveKernels.@_record_source ReactiveKernels._logabsbeta(a, b) =
    a > b ? ReactiveKernels._logabsbeta_ordered(b, a) : ReactiveKernels._logabsbeta_ordered(a, b)

# For a <= b. A nonpositive integer `a` is a pole of `gamma(a)`, which that of
# `gamma(a + b)` cancels where `a + b` is one too and `b` a positive integer.
ReactiveKernels.@_record_source function ReactiveKernels._logabsbeta_ordered(a, b)
    value = oftype(a, Inf)
    sign = 1
    if a > 0
        value = ReactiveKernels._logabsbeta_positive(a, b)
    elseif isfinite(a) && floor(a) == a
        if a + b <= 0 && floor(b) == b
            if b > 0
                c = 1 - a - b
                value = c > b ? ReactiveKernels._logabsbeta_positive(b, c) :
                    ReactiveKernels._logabsbeta_positive(c, b)
            end
            sign = 2 * floor(b / 2) == b ? 1 : -1
        end
    else
        (la, sa) = SpecialFunctions.logabsgamma(a)
        (lb, sb) = SpecialFunctions.logabsgamma(b)
        (lab, sab) = SpecialFunctions.logabsgamma(a + b)
        value = la + lb - lab
        sign = sa * sb * sab
    end
    return value, sign
end

# For 0 < a <= b, where beta(a, b) is positive, or a positive `a` and a NaN `b`.
ReactiveKernels.@_record_source function ReactiveKernels._logabsbeta_positive(a, b)
    if b > 8
        value = SpecialFunctions.loggammadiv(a, b) + SpecialFunctions.loggamma(a)
    else
        value = SpecialFunctions.loggamma(a) + SpecialFunctions.loggamma(b) - SpecialFunctions.loggamma(a + b)
    end
    return value
end

# Each arm computes only what it returns: a log-gamma evaluated outside the
# taken arm would put its pole at a = 0 into the shape derivative.
ReactiveKernels.@_record_source function ReactiveKernels._gamma_inc_pair(a, z)
    lower = one(z)
    upper = zero(z)
    if isnan(a) | isnan(z)
        lower = a * z
        upper = a * z
    elseif (a == 0) | (z == Inf)
        lower = one(z)
        upper = zero(z)
    elseif (z == 0) | (a == Inf)
        lower = zero(z)
        upper = one(z)
    elseif z < a + 1
        lower = exp(ReactiveKernels._rk_gamma_log_lower(a, z, SpecialFunctions.loggamma(a)))
        upper = 1 - lower
    else
        upper = exp(ReactiveKernels._rk_gamma_log_upper(a, z, SpecialFunctions.loggamma(a)))
        lower = 1 - upper
    end
    return lower, upper
end

ReactiveKernels._rw_loggamma(::typeof(SpecialFunctions.loggamma)) = GlobalRef(SpecialFunctions, :loggamma)

# Each arm computes only what it returns. Infinity and, for an order of at
# least 25, zero are outside the expansion's domain; exp(-x) I_nu(x) is 0 at
# both.
ReactiveKernels.@_record_source function ReactiveKernels._besselix_nonnegative(nu, x)
    value = zero(x)
    if isnan(nu) | isnan(x)
        value = nu * x
    elseif (x == Inf) | ((x == 0) & (nu >= 25))
        value = zero(x)
    elseif nu >= 25
        value = ReactiveKernels._besselix_debye(nu, x)
    elseif x <= 30
        value = ReactiveKernels._besselix_series(nu, x, SpecialFunctions.loggamma(nu + 1))
    else
        value = ReactiveKernels._besselix_shifted(nu, x)
    end
    return value
end

# Each arm computes only what it returns, as above. The series is exact at
# x = 0 for every order; exp(-x) I_nu(x) does not underflow where the
# recurrence runs (x > 30, nu < 25), so the logarithm of its value is exact.
# An integer argument is converted once, so every arm computes in floating point.
ReactiveKernels.@_record_source function ReactiveKernels.rk_logbesselix(nu, x)
    y = float(x)
    value = zero(y)
    if isnan(nu) | isnan(y)
        value = nu * y
    elseif (nu < 0) | (y < 0) | (nu == Inf)
        throw(DomainError(nu, "rk_logbesselix(nu, x) needs a finite order nu >= 0 and x >= 0"))
    elseif y == Inf
        value = -y
    elseif (y == 0) | ((nu < 25) & (y <= 30))
        value = ReactiveKernels._logbesselix_series(nu, y, SpecialFunctions.loggamma(nu + 1))
    elseif nu >= 25
        value = ReactiveKernels._logbesselix_debye(nu, y)
    else
        value = log(ReactiveKernels._besselix_shifted(nu, y))
    end
    return value
end

ReactiveKernels.@_record_source ReactiveKernels._logrising_gamma_value(a, m) =
    SpecialFunctions.loggamma(a + m) - SpecialFunctions.loggamma(a)

ReactiveKernels.@_record_source function ReactiveKernels._logrising_gamma_difference(a, m)
    value = ReactiveKernels._logrising_gamma_value(a, m)
    slope = SpecialFunctions.digamma(a + m) - SpecialFunctions.digamma(a)
    return value, slope
end

ReactiveKernels.@_record_source ReactiveKernels._logrising_count_partial(a, m) = SpecialFunctions.digamma(a + m)

const _HELPERS = Dict{String,String}(
    "_rk_trigamma" => """
def _rk_trigamma(x):
    # SpecialFunctions.trigamma. The reciprocal expansion (DLMF 5.15.8)
    # retains the 1/x tail where JAX's polygamma underflows, including +Inf.
    # Above 1e8 the omitted -1/(30*x^5) is below Float64 rounding error.
    large = x > 1e8
    r = 1.0 / jnp.where(large, x, 1.0)
    tail = r * (1.0 + r * (0.5 + r / 6.0))
    regular = jsp.polygamma(1, jnp.where(large, 1.0, x))
    return jnp.where(large, tail, regular)
""",
    # `jax.scipy.special.betaln` (JAX 0.12) is accurate to about 1e-6 in float64
    # once an argument reaches 8: its Stirling correction is single-precision.
    "_rk_logbeta" => """
def _rk_lgamma_correction(x):
    # log(gamma(x)) - ((x - 0.5) * log(x) - x + 0.5 * log(2 pi)), for x >= 10:
    # the Stirling series through x^-15.
    z = 1.0 / (x * x)
    return (1.0 / x) * (1.0 / 12 + z * (-1.0 / 360 + z * (1.0 / 1260 + z * (-1.0 / 1680
        + z * (1.0 / 1188 + z * (-691.0 / 360360 + z * (1.0 / 156 + z * (-3617.0 / 122400))))))))


def _rk_logbeta(a, b):
    # SpecialFunctions.logbeta for positive arguments. With b the larger, a
    # large b subtracts log(gamma(b)) - log(gamma(a + b)) in Stirling form,
    # without cancellation.
    a, b = jnp.minimum(a, b), jnp.maximum(a, b)
    small = jsp.gammaln(a) + jsp.gammaln(b) - jsp.gammaln(a + b)
    big = jnp.maximum(b, 10.0)
    large = (jsp.gammaln(a) + _rk_lgamma_correction(big) - _rk_lgamma_correction(a + big)
             - (a + big - 0.5) * jnp.log1p(a / big) - a * jnp.log(big) + a)
    return jnp.where(b < 10, small, large)
""",
    "_rk_logerfc" => """
def _rk_logerfc(x):
    # log(erfc(x)) without overflow or cancellation (SpecialFunctions.logerfc):
    # log(erfcx(x)) - x^2 for x > 0.
    positive = x > 0
    xp = jnp.where(positive, x, 1.0)
    xn = jnp.where(positive, 0.0, x)
    return jnp.where(positive, jnp.log(jsp.erfcx(xp)) - xp * xp, jnp.log(jsp.erfc(xn)))
""",
    "_rk_logerfcx" => """
def _rk_logerfcx(x):
    # log(erfcx(x)) (SpecialFunctions.logerfcx): log(erfc(x)) + x^2 for x < 0.
    negative = x < 0
    xn = jnp.where(negative, x, -1.0)
    xp = jnp.where(negative, 0.0, x)
    return jnp.where(negative, jnp.log(jsp.erfc(xn)) + xn * xn, jnp.log(jsp.erfcx(xp)))
""",
)

_jax_elementwise(::typeof(SpecialFunctions.loggamma)) = "jsp.gammaln"
_jax_elementwise(::typeof(SpecialFunctions.gamma)) = "jsp.gamma"
_jax_elementwise(::typeof(SpecialFunctions.digamma)) = "jsp.digamma"
_jax_elementwise(::typeof(SpecialFunctions.trigamma)) = "_rk_trigamma" => _HELPERS["_rk_trigamma"]
_jax_elementwise(::typeof(SpecialFunctions.logbeta)) = "_rk_logbeta" => _HELPERS["_rk_logbeta"]
_jax_elementwise(::typeof(SpecialFunctions.erf)) = "jsp.erf"
_jax_elementwise(::typeof(SpecialFunctions.erfc)) = "jsp.erfc"
_jax_elementwise(::typeof(SpecialFunctions.erfcx)) = "jsp.erfcx"
_jax_elementwise(::typeof(SpecialFunctions.erfinv)) = "jsp.erfinv"
_jax_elementwise(::typeof(SpecialFunctions.logerfc)) = "_rk_logerfc" => _HELPERS["_rk_logerfc"]
_jax_elementwise(::typeof(SpecialFunctions.logerfcx)) = "_rk_logerfcx" => _HELPERS["_rk_logerfcx"]

# Modified Bessel functions of the first kind, `besseli(nu, x)`, and their
# exponentially scaled forms, `besselix(nu, x) = exp(-|x|) besseli(nu, x)`.
# A literal order 0 or 1 is `jax.scipy.special`'s own function. Any other
# order, a value of the data or the program included (the harmonic of a
# periodic Hilbert-space GP basis), is the module's `_rk_besselix`: JAX 0.12
# has no general-order function, and TensorFlow Probability's `bessel_ive`
# (0.25.0) does not import under it. Host code (`prepare_data`) and values
# known while emitting use SciPy's `ive` and `iv`.

# Debye's polynomials are `ReactiveKernels._debye_polynomials` (`src/bessel_modified.jl`).
_python_float_tuple(u) = "(" * join((repr(Float64(c)) for c in u), ", ") * (length(u) == 1 ? ",)" : ")")

# The expansion runs from order 25 through U_12, the series below that order
# up to x = 30 with 64 terms: relative error at most about 4e-13 against
# SciPy over orders 0 to 1000 and x from 1e-8 to 1e7.
_HELPERS["_rk_besselix"] = """
_RK_DEBYE_U = (
""" * join(("    " * _python_float_tuple(u) * "," for u in ReactiveKernels._debye_polynomials(12)), "\n") * """

)


def _rk_besselix_series(nu, x):
    # exp(-x) I_nu(x) for 0 <= x <= 30 and 0 <= nu < 25, by its power series
    # sum_k (x/2)^(nu + 2k) / (k! gamma(nu + k + 1)) through k = 63.
    k = jnp.arange(1, 64, dtype=jnp.float64)
    q = 0.25 * x[..., None] * x[..., None] / (k * (nu[..., None] + k))
    s = 1.0 + jnp.sum(jnp.cumprod(q, axis=-1), axis=-1)
    return jnp.power(0.5 * x, nu) * jnp.exp(-x - jsp.gammaln(nu + 1.0)) * s


def _rk_besselix_debye(nu, x):
    # exp(-x) I_nu(x) for nu >= 25 and x > 0, by the uniform expansion in large
    # order through U_12 (DLMF 10.41.3), with p = nu / sqrt(nu^2 + x^2).
    r = jnp.sqrt(nu * nu + x * x)
    p = nu / r
    t = x / nu
    s = jnp.zeros_like(p)
    for u in reversed(_RK_DEBYE_U):
        c = jnp.zeros_like(p)
        for a in reversed(u):
            c = c * p + a
        s = s / nu + c
    # nu (eta - x / nu) = nu / (sqrt(1 + t^2) + t) - nu asinh(1 / t), t = x / nu.
    return jnp.exp(nu / (jnp.sqrt(1.0 + t * t) + t) - nu * jnp.arcsinh(1.0 / t)) / jnp.sqrt(2.0 * jnp.pi * r) * s


def _rk_besselix_shifted(nu, x):
    # exp(-x) I_nu(x) for 0 <= nu < 25 and x > 30: the expansion at orders
    # mu = nu + m >= 25 and mu + 1, then m steps of the downward recurrence
    # I_(v-1) = (2v / x) I_v + I_(v+1), which is stable for I.
    m = jnp.ceil(25.0 - nu)
    mu = nu + m
    upper, lower = _rk_besselix_debye(mu + 1.0, x), _rk_besselix_debye(mu, x)

    def step(i, carry):
        upper, lower = carry
        taken = i < m
        below = 2.0 * (mu - i) / x * lower + upper
        return jnp.where(taken, lower, upper), jnp.where(taken, below, lower)

    return jax.lax.fori_loop(0, 25, step, (upper, lower))[1]


def _rk_besselix_nonnegative(nu, x):
    # exp(-x) I_nu(x) for nu >= 0 and x >= 0. Every branch is evaluated on
    # arguments valid for it and the value selected.
    series = (x <= 30.0) & (nu < 25.0)
    large = nu >= 25.0
    shifted = ~series & ~large
    return jnp.where(series, _rk_besselix_series(jnp.where(series, nu, 0.0), jnp.where(series, x, 1.0)),
                     jnp.where(large, _rk_besselix_debye(jnp.where(large, nu, 25.0), jnp.where(large, x, 1.0)),
                               _rk_besselix_shifted(jnp.where(shifted, nu, 0.0), jnp.where(shifted, x, 31.0))))


@jax.custom_jvp
def _rk_besselix(nu, x):
    # SpecialFunctions.besselix(nu, x) = exp(-|x|) I_nu(x), elementwise. An
    # integer order may be negative (I_-n = I_n) and so may x
    # (I_n(-x) = (-1)^n I_n(x)); a negative non-integer order is NaN here, and
    # so is a negative x with a non-integer order, where Julia throws.
    nu, x = jnp.broadcast_arrays(jnp.asarray(nu, dtype=jnp.float64), jnp.asarray(x, dtype=jnp.float64))
    integer = nu == jnp.round(nu)
    order = jnp.where(integer, jnp.abs(nu), nu)
    value = _rk_besselix_nonnegative(jnp.maximum(order, 0.0), jnp.abs(x))
    odd = integer & (jnp.mod(order, 2.0) == 1.0)
    sign = jnp.where(x < 0, jnp.where(integer, jnp.where(odd, -1.0, 1.0), jnp.nan), 1.0)
    return jnp.where(order < 0, jnp.nan, sign * value)


def _rk_besselix_jvp(primals, tangents):
    # d/dx exp(-|x|) I_nu(x) = exp(-|x|) (I_nu'(x) - sign(x) I_nu(x)), with
    # I_nu' = (I_(nu-1) + I_(nu+1)) / 2, or I_(nu+1) + (nu / x) I_nu for a
    # non-integer order below 1. The order has no derivative: one is NaN, as
    # Julia's derivative rule (DiffRules) gives.
    nu, x = primals
    dnu, dx = tangents
    nu, x = jnp.broadcast_arrays(jnp.asarray(nu, dtype=jnp.float64), jnp.asarray(x, dtype=jnp.float64))
    y = _rk_besselix(nu, x)
    out = jnp.zeros_like(y)
    if not isinstance(dx, jax.custom_derivatives.SymbolicZero):
        recurrence = (nu == jnp.round(nu)) | (jnp.abs(nu) >= 1.0)
        nr = jnp.where(recurrence, nu, 1.5)
        ns = jnp.where(recurrence, 0.5, nu)
        xs = jnp.where(recurrence | (x == 0), 1.0, x)
        derivative = jnp.where(recurrence, 0.5 * (_rk_besselix(nr - 1.0, x) + _rk_besselix(nr + 1.0, x)),
                               jnp.where(x == 0, jnp.inf, _rk_besselix(ns + 1.0, x) + ns / xs * _rk_besselix(ns, x)))
        out = out + (derivative - jnp.sign(x) * y) * dx
    if not isinstance(dnu, jax.custom_derivatives.SymbolicZero):
        out = out + jnp.nan * dnu
    return y, out


_rk_besselix.defjvp(_rk_besselix_jvp, symbolic_zeros=True)
"""
_HELPERS["_rk_besseli"] = """
def _rk_besseli(nu, x):
    # SpecialFunctions.besseli(nu, x) = exp(|x|) besselix(nu, x), elementwise.
    # sign(x)*x has the same value as abs(x), with slope zero at zero,
    # matching the scaled function's sign convention so the cusp cancels.
    return jnp.exp(jnp.sign(x) * x) * _rk_besselix(nu, x)
"""

for (f, literal, host, helper) in
        ((SpecialFunctions.besseli, ("jsp.i0", "jsp.i1"), "ssp.iv", "_rk_besseli"),
         (SpecialFunctions.besselix, ("jsp.i0e", "jsp.i1e"), "ssp.ive", "_rk_besselix"))
    @eval function _jax_elementwise_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal})
        length(args) == 2 || ReactiveKernels._jax_error("`", $f, "` with ", length(args),
                                                        " arguments")
        order, x = args
        order.code in ("0", "1") &&
            return _jax_result($f, args, $literal[parse(Int, order.code) + 1] * "(" * x.code * ")")
        # Host code, or values known while emitting: SciPy, whatever the order.
        if ctx.host !== nothing || all(a -> a.static, args)
            return _jax_result($f, args, $host * "(" * _jax_args(args) * ")")
        end
        ReactiveKernels._jax_helper!(ctx, "_rk_besselix", _HELPERS["_rk_besselix"])
        $helper == "_rk_besselix" || ReactiveKernels._jax_helper!(ctx, $helper, _HELPERS[$helper])
        _jax_result($f, args, $helper * "(" * _jax_args(args) * ")")
    end
end

# The regularized incomplete beta and gamma functions return their complement too.
function _jax_function_call(ctx::_JaxContext, ::typeof(SpecialFunctions.beta_inc),
                            args::Vector{_PyVal})
    length(args) == 3 || ReactiveKernels._jax_error("`beta_inc` with ", length(args), " arguments")
    a, b, x = args
    # The complement by symmetry, `1 - I_x(a, b) = I_{1-x}(b, a)`: `1 - p` of a
    # `p` that rounds to one is zero, where Julia's upper tail is not.
    complement = _PyVal(ReactiveKernels._py_infix("-", ["1.0", x.code]), x.T, x.static)
    _jax_result(SpecialFunctions.beta_inc, args, "(jsp.betainc(" * _jax_args(args) * "), jsp.betainc(" *
                                                 _jax_args(_PyVal[b, a, complement]) * "))")
end
function _jax_function_call(ctx::_JaxContext, ::typeof(SpecialFunctions.gamma_inc),
                            args::Vector{_PyVal})
    length(args) in (2, 3) || ReactiveKernels._jax_error("`gamma_inc` with ", length(args), " arguments")
    a = _jax_args(args[1:2])
    _jax_result(SpecialFunctions.gamma_inc, args,
                "(jsp.gammainc(" * a * "), jsp.gammaincc(" * a * "))")
end


# JavaScript translations for `js_source`. These functions call C libraries
# (`erfc`, `erfcx`, `gamma`) or read the bits of a `Float64` (`erf`,
# `logabsgamma`), so their Julia code has no translation. The emitted module
# computes them with the stdlib-js implementations RK carries in `src/js_vendor/`,
# through wrappers with Julia's special cases and errors where those differ. Every
# other SpecialFunctions function a module uses, such as `logbeta`, `logerfc` or
# `digamma`, translates from its own Julia code.
for (f, helper) in ((SpecialFunctions.erf, :_rk_stdlib_erf), (SpecialFunctions.erfc, :_rk_stdlib_erfc),
                    (SpecialFunctions.erfcx, :_rk_stdlib_erfcx), (SpecialFunctions.gamma, :_rk_gamma),
                    (SpecialFunctions.loggamma, :_rk_loggamma),
                    (SpecialFunctions.logabsgamma, :_rk_logabsgamma))
    @eval function ReactiveKernels._js_function_call(ir::ReactiveKernels._JsIR, ::typeof($f), args, T)
        length(args) == 1 && ReactiveKernels._js_isnumber(args[1]) || return nothing
        ReactiveKernels._js_fcall(ir, ReactiveKernels._js_use!(ir.fn.mod, $(QuoteNode(helper))), args, T)
    end
end

# The regularized incomplete beta function and its inverse: their Julia code is
# not concretely typed throughout (a range end that is `Union{Float64,Int64}`
# in `beta_inc_diff`), so stdlib-js's `betainc` and `betaincinv` compute them,
# each tail from its own evaluation. `gamma_inc` and `gamma_inc_inv` translate
# from their own Julia code (stdlib-js's `gammainc` is inaccurate for shapes
# above about 1000).
function _js_special_call(ir, helper::Symbol, args, T)
    all(ReactiveKernels._js_isnumber, args) || return nothing
    ReactiveKernels._js_fcall(ir, ReactiveKernels._js_use!(ir.fn.mod, helper), args, T)
end
_js_one_minus(ir, x) = ReactiveKernels._js_call!(ir, -, Any[ReactiveKernels._js_static(1.0), x], Float64)
function ReactiveKernels._js_function_call(ir::ReactiveKernels._JsIR, ::typeof(SpecialFunctions.beta_inc), args, T)
    length(args) == 3 && all(ReactiveKernels._js_isnumber, args) || length(args) == 4 || return nothing
    x = ReactiveKernels._js_simple!(ir, args[3], "x")
    _js_special_call(ir, :_rk_beta_inc, length(args) == 4 ? Any[args[1], args[2], x, args[4]] :
                     Any[args[1], args[2], x, _js_one_minus(ir, x)], T)
end
function ReactiveKernels._js_function_call(ir::ReactiveKernels._JsIR, ::typeof(SpecialFunctions.beta_inc_inv), args, T)
    length(args) == 3 && all(ReactiveKernels._js_isnumber, args) || length(args) == 4 || return nothing
    p = ReactiveKernels._js_simple!(ir, args[3], "p")
    _js_special_call(ir, :_rk_beta_inc_inv, length(args) == 4 ? Any[args[1], args[2], p, args[4]] :
                     Any[args[1], args[2], p, _js_one_minus(ir, p)], T)
end

end # module
