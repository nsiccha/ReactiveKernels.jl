# Log-domain regularized incomplete beta. The caller supplies both log(x)
# and log(1-x), so a transformed positive variate never loses its smaller
# tail by rounding x to one. The continued fraction is the same retained
# Lentz loop used by the Student-t kernel; normalization is a shared port.
ReactiveKernels.@_record_source function _beta_log_tail(a, b, log_x, log_one_minus_x,
        log_beta, upper::Bool)
    result = zero(a + b + log_x)
    if log_x == -Inf
        result = upper ? 0.0 : -Inf
    elseif log_one_minus_x == -Inf
        result = upper ? -Inf : 0.0
    else
        # Reflect the arguments before the one continued fraction. Both
        # sets of operands are valid interior values; endpoint guards remain
        # lazy above. Batched execution need not run a fraction in each arm.
        lower = log_x < log((a + 1) / (a + b + 2))
        shape_a = ifelse(lower, a, b)
        shape_b = ifelse(lower, b, a)
        log_t = ifelse(lower, log_x, log_one_minus_x)
        log_one_minus_t = ifelse(lower, log_one_minus_x, log_x)
        small = shape_a * log_t + shape_b * log_one_minus_t - log_beta - log(shape_a) +
            log(_rk_beta_inc_cf(shape_a, shape_b, exp(log_t)))
        result = (upper == lower) ? LogExpFunctions.log1mexp(small) : small
    end
    return result
end

ReactiveKernels.@_record_source function _student_log_tail(nu, z, log_beta, upper::Bool)
    result = zero(nu + z)
    if z == -Inf
        result = upper ? 0.0 : -Inf
    elseif z == Inf
        result = upper ? -Inf : 0.0
    elseif nu == Inf
        result = _normal_logcdf(upper ? -z : z)
    elseif abs(z) <= 1e-4 * sqrt(nu / (nu + 1))
        t = z^2 / nu
        c = exp(-0.5log(nu) - log_beta)
        delta = c*z*(1 - (nu+1)*t/6 + (nu+1)*(nu+3)*t^2/40 -
            (nu+1)*(nu+3)*(nu+5)*t^3/336)
        result = log(0.5) + log1p(upper ? -2delta : 2delta)
    else
        log_ratio = 2log(abs(z)) - log(nu)
        log_x = -LogExpFunctions.log1pexp(log_ratio)
        log_one_minus_x = -LogExpFunctions.log1pexp(-log_ratio)
        small = -log(2.0) + _beta_log_tail(nu / 2, 0.5, log_x,
            log_one_minus_x, log_beta, false)
        result = (upper ? z > 0 : z < 0) ? small : LogExpFunctions.log1mexp(small)
    end
    return result
end

# The Student-t kernel is a factor times this value: `-((nu + 1) / 2)` times
# `log1p(z^2 / nu)`, and in the limit of infinite `nu`, `-1/2` times `z^2`.
# The law multiplies by the factor outside this call. The factor reads only
# `nu`, so a summed plate whose cells share `nu` takes it out of its sum and
# differentiates it once per call instead of once per cell.
#
# `log1p(z^2 / nu)` is computed as written wherever `z^2 / nu` is finite. The
# tail form, which never squares `z`, runs only where that quotient overflows,
# so a cell does not branch on where `z` lies relative to `sqrt(nu)`. A
# negative `nu` takes the tail form too, whose `log(nu)` raises `DomainError`.
ReactiveKernels.@_record_source function _student_log1p(nu, z)
    result = zero(nu + z)
    if nu == Inf
        result = z^2
    else
        t = z^2 / nu
        if (t < Inf) & (nu >= 0)
            result = log1p(t)
        else
            result = 2log(abs(z)) - log(nu) + log1p((nu / z) / z)
        end
    end
    return result
end

# The same value at `l = log|z|` (`ReactiveKernels._rk_log_abs_form`):
# `log1p(z^2 / nu)` is `log1pexp(2l - log(nu))`. Where the rewrites meet this
# function called at `exp(u)`, or at `(exp(u) - c) / s` with `c == 0`, they read
# `u` with no exponential formed: finite where `exp(u)` overflows, and without
# the logarithms of `z`. Whether a law's own `logpdf(exp(u))` is such a call
# depends on its form. `standard_student_t(nu).logpdf(exp(u))` and a plate over
# `student_t(nu, location, scale).logpdf(exp(u))` are (the core's
# `test_stable_rewrites.jl`). `student_t(nu, 0.0, s).logpdf(exp(u))` alone is
# not: it is finite up to where `exp(u)` itself overflows (measured on
# ReactiveKernels 0.2.343). The Cauchy law does not call this function.
# A negative `nu` raises `DomainError` in `log`.
ReactiveKernels.@_record_source function _student_log1p_at_log_abs(l, nu)
    result = zero(nu + l)
    if nu == Inf
        result = exp(2l)
    else
        result = LogExpFunctions.log1pexp(2l - log(nu))
    end
    return result
end
ReactiveKernels._rk_log_abs_form(::typeof(_student_log1p)) = _student_log1p_at_log_abs

# Its parameter-only part at `l = x + shift`, once per plate: `offset` is
# `2shift - log(nu)`. It never raises: below zero `ok` is false and each cell
# runs `_student_log1p`, which raises its own `DomainError`.
function ReactiveKernels._rk_log_abs_prepare(::typeof(_student_log1p), ok::Bool,
                                             shift::Real, nu::Real)
    T = float(promote_type(typeof(shift), typeof(nu)))
    valid = !(nu < 0)
    infinite = nu == Inf
    lognu = valid && !infinite ? log(convert(T, nu)) : zero(T)
    (ok = ok & valid, infinite = infinite,
     offset = convert(T, 2shift - lognu), twice = convert(T, 2shift))
end
@inline ReactiveKernels._rk_log_abs_apply(::typeof(_student_log1p), p::NamedTuple,
                                          x::Real) =
    p.infinite ? exp(2x + p.twice) : LogExpFunctions.log1pexp(2x + p.offset)
