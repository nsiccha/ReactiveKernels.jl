module ReactiveKernelsWGSLSpecialFunctionsExt

import SpecialFunctions
using ReactiveKernelsWGSL: @in_singles, @in_pairs, METHODS, PAIR_METHODS

# SpecialFunctions reads the high word of a Float64. A shader has just one
# word here. Keep the sign so loggamma itself still checks its domain.
@in_singles function SpecialFunctions.logabsgamma(x::Float64)
    value, sign = SpecialFunctions.logabsgamma(Float32(x))
    return Float64(value), sign
end

# A pair needs the Float64 coefficients. SpecialFunctions._logabsgamma_pos
# uses the high word only to choose among four intervals. Give it a word
# in the right interval, comparing both parts of the pair at each boundary.
@in_pairs function SpecialFunctions.logabsgamma(x::Float64)
    isfinite(x) || return x * x, 1
    x == 0 && return Inf, 1
    # Reflection about 1/2 avoids forming x * sinpi(x) near zero.
    s = x < 0 ? sinpi(x) : 1.0
    s == 0 && return Inf, 1
    y = x < 0 ? 1 - x : x
    ix = y < 2 ? 0x3ff00000 : y < 8 ? 0x40000000 : y < 0x1p58 ? 0x40200000 : 0x43900000
    value = SpecialFunctions._logabsgamma_pos(y, ix)
    return (x < 0 ? log(pi) - log(abs(s)) - value : value), (s < 0 ? -1 : 1)
end

end
