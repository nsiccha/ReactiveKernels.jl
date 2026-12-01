# Log-space fallbacks for probabilities below the useful floating-point range.
# The lower series and the upper continued fraction are ReactiveKernels' own
# (`src/gamma_incomplete.jl`, imported by this module); shape normalization
# stays outside them so a plate can share it.
ReactiveKernels.@_record_source function _gamma_log_tail(a, z, log_gamma_a, upper::Bool)
    result = zero(a + z)
    if z <= 0
        result = upper ? 0.0 : -Inf
    elseif z == Inf
        result = upper ? -Inf : 0.0
    else
        probabilities = SpecialFunctions.gamma_inc(a, z)
        probability = upper ? last(probabilities) : first(probabilities)
        if probability < 1e-100 && (upper ? z >= a + 1 : z < a + 1)
            result = upper ? _gamma_log_upper_cf(a, z, log_gamma_a) :
                _gamma_log_lower_series(a, z, log_gamma_a)
        elseif probability > 0.5
            complement = upper ? first(probabilities) : last(probabilities)
            result = log1p(-complement)
        else
            result = log(probability)
        end
    end
    return result
end
