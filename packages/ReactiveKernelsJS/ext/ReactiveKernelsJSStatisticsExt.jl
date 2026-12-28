module ReactiveKernelsJSStatisticsExt

import ReactiveKernels as RK
import ReactiveKernelsJS as JS
import Statistics

# Statistics converts the endpoints of its partial sort to Int before checking
# the sample for NaNs or the probabilities for domain errors. A full sort has
# no such indices, but the same conversions must still fail (e.g. for NaN).
function _check_positions(n, lo, hi)
    if n > 0
        # Only convert failing positions. An invalid probability can give an
        # index that fits Int64 but exceeds JavaScript's exact integer range.
        first = n * lo
        last = 1 + n * hi
        first >= -0x1p63 || floor(Int, first)
        last < 0x1p63 || ceil(Int, last)
    end
    nothing
end

function _sample_quantile(x, p::Float64, near)
    _check_positions(length(x), p, p)
    RK._quantile_of(x, p, 1.0, 1.0, Float64, near)
end
function _sample_quantile(x, p::Vector{Float64}, near)
    isempty(p) && return copy(p)
    lo, hi = extrema(p)
    _check_positions(length(x), lo, hi)
    # Keep Float64 visible in the loop. The generator in _quantiles_of
    # captures its probability type as DataType, losing the result type here.
    s = RK._quantile_order(x)
    [RK._sorted_quantile(s, q, 1.0, 1.0, Float64, near) for q in p]
end

function JS.translate_call(ir::JS.Context, ::typeof(Statistics.quantile), args, T)
    length(args) == 2 || return nothing
    x, p = args
    JS._js_type(x) === Vector{Float64} || return nothing
    JS._js_type(p) in (Float64, Vector{Float64}) || return nothing
    _, near = RK._quantile_types(Float64, Float64)
    JS._js_call!(ir, _sample_quantile, Any[x, p, JS._js_static(near)], T)
end

end
