module ReactiveKernelsJSSpecialFunctionsExt

import ReactiveKernelsJS as JS
import SpecialFunctions

# JavaScript translations for `js_source`. These functions call C libraries
# (`erfc`, `erfcx`, `gamma`) or read the bits of a `Float64` (`erf`,
# `logabsgamma`), so their Julia code has no translation. The emitted module
# computes them with the stdlib-js implementations the package carries in `src/js_vendor/`,
# through wrappers with Julia's special cases and errors where those differ. Every
# other SpecialFunctions function a module uses, such as `logbeta`, `logerfc` or
# `digamma`, translates from its own Julia code.
for (f, helper) in ((SpecialFunctions.erf, :_rk_stdlib_erf), (SpecialFunctions.erfc, :_rk_stdlib_erfc),
                    (SpecialFunctions.erfcx, :_rk_stdlib_erfcx), (SpecialFunctions.gamma, :_rk_gamma),
                    (SpecialFunctions.loggamma, :_rk_loggamma),
                    (SpecialFunctions.logabsgamma, :_rk_logabsgamma))
    @eval function JS._js_function_call(ir::JS._JsIR, ::typeof($f), args, T)
        length(args) == 1 && JS._js_isnumber(args[1]) || return nothing
        JS._js_fcall(ir, JS._js_use!(ir.fn.mod, $(QuoteNode(helper))), args, T)
    end
end

# The regularized incomplete beta function and its inverse: their Julia code is
# not concretely typed throughout (a range end that is `Union{Float64,Int64}`
# in `beta_inc_diff`), so stdlib-js's `betainc` and `betaincinv` compute them,
# each tail from its own evaluation. `gamma_inc` and `gamma_inc_inv` translate
# from their own Julia code (stdlib-js's `gammainc` is inaccurate for shapes
# above about 1000).
function _js_special_call(ir, helper::Symbol, args, T)
    all(JS._js_isnumber, args) || return nothing
    JS._js_fcall(ir, JS._js_use!(ir.fn.mod, helper), args, T)
end
_js_one_minus(ir, x) = JS._js_call!(ir, -, Any[JS._js_static(1.0), x], Float64)
function JS._js_function_call(ir::JS._JsIR, ::typeof(SpecialFunctions.beta_inc), args, T)
    length(args) == 3 && all(JS._js_isnumber, args) || length(args) == 4 || return nothing
    x = JS._js_simple!(ir, args[3], "x")
    _js_special_call(ir, :_rk_beta_inc, length(args) == 4 ? Any[args[1], args[2], x, args[4]] :
                     Any[args[1], args[2], x, _js_one_minus(ir, x)], T)
end
function JS._js_function_call(ir::JS._JsIR, ::typeof(SpecialFunctions.beta_inc_inv), args, T)
    length(args) == 3 && all(JS._js_isnumber, args) || length(args) == 4 || return nothing
    p = JS._js_simple!(ir, args[3], "p")
    _js_special_call(ir, :_rk_beta_inc_inv, length(args) == 4 ? Any[args[1], args[2], p, args[4]] :
                     Any[args[1], args[2], p, _js_one_minus(ir, p)], T)
end

end
