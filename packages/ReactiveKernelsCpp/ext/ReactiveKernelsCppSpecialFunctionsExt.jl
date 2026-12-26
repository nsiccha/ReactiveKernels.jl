# SpecialFunctions' functions in C++.
module ReactiveKernelsCppSpecialFunctionsExt

using ReactiveKernels, ReactiveKernelsCpp
import SpecialFunctions

ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(SpecialFunctions.loggamma), args) =
    ReactiveKernelsCpp._cpp_loggamma(ctx, args)
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(SpecialFunctions.logabsgamma), args) =
    ReactiveKernelsCpp._cpp_logabsgamma(ctx, args)
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(SpecialFunctions.logabsbeta), args) =
    ReactiveKernelsCpp._cpp_logabsbeta(ctx, args)
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(SpecialFunctions.digamma), args) =
    ReactiveKernelsCpp._cpp_digamma(ctx, args)
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(SpecialFunctions.erf), args) =
    ReactiveKernelsCpp._cpp_error_function(ctx, "erf", args)
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(SpecialFunctions.erfc), args) =
    ReactiveKernelsCpp._cpp_error_function(ctx, "erfc", args)
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(SpecialFunctions.erfcx), args) =
    ReactiveKernelsCpp._cpp_erfcx(ctx, args)
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(SpecialFunctions.gamma_inc), args) =
    ReactiveKernelsCpp._cpp_gamma_inc(ctx, args)
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(SpecialFunctions.besselix), args) =
    ReactiveKernelsCpp._cpp_besselix(ctx, args)
# The unscaled function overflows above an argument of about 713, where the
# scaled one stays finite, so only the scaled one is translated.
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(SpecialFunctions.besseli), args) =
    ReactiveKernelsCpp._cpp_error(ctx, "`besseli` is not translated to C++; ",
        "`besselix(nu, x)`, its exponentially scaled form exp(-x) besseli(nu, x), is")

# `logabsbeta` of two floats of one type for `cpp_source`
# (`ReactiveKernelsCpp._cpp_logabsbeta`), as SpecialFunctions computes it: above
# b = 8 its `loggammadiv` takes `loggamma(b) - loggamma(a + b)` without the
# cancellation of two large values. The operands are ordered by a branch, not
# by `min` and `max`, whose derivatives at a == b could both go to one operand.
ReactiveKernels.@_record_source ReactiveKernelsCpp._logabsbeta(a, b) =
    a > b ? ReactiveKernelsCpp._logabsbeta_ordered(b, a) : ReactiveKernelsCpp._logabsbeta_ordered(a, b)

# For a <= b. A nonpositive integer `a` is a pole of `gamma(a)`, which that of
# `gamma(a + b)` cancels where `a + b` is one too and `b` a positive integer.
ReactiveKernels.@_record_source function ReactiveKernelsCpp._logabsbeta_ordered(a, b)
    value = oftype(a, Inf)
    sign = 1
    if a > 0
        value = ReactiveKernelsCpp._logabsbeta_positive(a, b)
    elseif isfinite(a) && floor(a) == a
        if a + b <= 0 && floor(b) == b
            if b > 0
                c = 1 - a - b
                value = c > b ? ReactiveKernelsCpp._logabsbeta_positive(b, c) :
                    ReactiveKernelsCpp._logabsbeta_positive(c, b)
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
ReactiveKernels.@_record_source function ReactiveKernelsCpp._logabsbeta_positive(a, b)
    if b > 8
        value = SpecialFunctions.loggammadiv(a, b) + SpecialFunctions.loggamma(a)
    else
        value = SpecialFunctions.loggamma(a) + SpecialFunctions.loggamma(b) - SpecialFunctions.loggamma(a + b)
    end
    return value
end

end
