# Recorded sources for special functions shared by the back ends.
module ReactiveKernelsSpecialFunctionsExt

using ReactiveKernels
import SpecialFunctions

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

ReactiveKernels.@_record_source ReactiveKernels._logrising_count_partial(a, m) = SpecialFunctions.digamma(float(a) + m)

end
