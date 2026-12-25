# SpecialFunctions' functions in FlatPPL.
module ReactiveKernelsFlatPPLSpecialFunctionsExt

using ReactiveKernelsFlatPPL: _FlatPPL
import ReactiveKernelsFlatPPL._FlatPPL: _flatppl_elementwise
import SpecialFunctions

# FlatPPL has `loggamma` of a positive real. For a negative one its runtime
# returns log|gamma(x)|, where Julia throws if gamma(x) is negative. The helper
# answers NaN there, as FlatPPL's log does for a negative number.
function _flatppl_elementwise(ctx, ::typeof(SpecialFunctions.loggamma))
    F = _FlatPPL
    F.once!(ctx, :loggamma) do id
        "$id(x) = ifelse(0.0 <= x, loggamma(ifelse(0.0 <= x, x, 1.0)), $(F.NOT_A_NUMBER))"
    end
end
# FlatPPL's error functions are members of a standard module, which the text
# binds to one name.
for f in (:erf, :erfc, :erfcx)
    @eval function _flatppl_elementwise(ctx, ::typeof(SpecialFunctions.$f))
        F = _FlatPPL
        special = F.once!(id -> "$id = standard_module(\"special-functions\", \"0.1\")", ctx, :special)
        F.once!(id -> "$id(x) = $special.$($(string(f)))(x)", ctx, $(QuoteNode(f)))
    end
end
# As SpecialFunctions computes it. FlatPPL evaluates both forms, so each one
# reads an x of its own range.
function _flatppl_elementwise(ctx, ::typeof(SpecialFunctions.logerfc))
    F = _FlatPPL
    erfc = _flatppl_elementwise(ctx, SpecialFunctions.erfc)
    erfcx = _flatppl_elementwise(ctx, SpecialFunctions.erfcx)
    F.once!(ctx, :logerfc) do id
        "$id(x) = ifelse(x > 0.0, log($erfcx(ifelse(x > 0.0, x, 1.0))) - x * x, " *
        "log($erfc(ifelse(x > 0.0, 0.0, x))))"
    end
end
# FlatPPL has no `logbeta`. The helper is `_rk_logbeta` of the JAX translation:
# with y the larger operand, a large y takes loggamma(y) -
# loggamma(x + y) in Stirling form, without cancellation. FlatPPL evaluates
# both forms, so each one reads a y of its own range. An ordered selection,
# unlike min and max, leaves equal operands their own derivatives.
function _flatppl_elementwise(ctx, ::typeof(SpecialFunctions.logbeta))
    F = _FlatPPL
    loggamma = _flatppl_elementwise(ctx, SpecialFunctions.loggamma)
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

end
