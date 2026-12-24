# FourierTools' chirp-z transform in `js_source`. Its Julia code translates; its
# source is recorded by ReactiveKernels' own extension.
module ReactiveKernelsJSFourierToolsExt

import ReactiveKernels as RK
import ReactiveKernelsJS as JS
import FourierTools as FT

function JS._js_function_call(ir::JS._JsIR, ::typeof(isapprox), args, T)
    length(args) == 2 && all(a -> JS._js_argtype(a) <: AbstractFloat, args) || return nothing
    R = promote_type((JS._js_argtype(a) for a in args)...)
    JS._js_call!(ir, RK._czt_isapprox, Any[args..., JS._js_static(sqrt(eps(R)))], Bool)
end
# The backend plans are `null`, each of the type Julia infers for it, so
# the plan record and its readers keep their inferred types.
function JS._js_function_call(ir::JS._JsIR, ::typeof(FT._czt_backend_plans), args, T)
    T <: Tuple{Any,Any} && isconcretetype(T) || return nothing
    JS._JsTuple(Any[JS._js_rt("null", P; ref = true) for P in fieldtypes(T)], T)
end
JS._js_bound_field(mod, x::FT.CZTVectorPlan, k::Symbol, hint) =
    k in (:fft_plan, :ifft_plan) ? JS._js_rt("null", fieldtype(typeof(x), k); ref = true) :
    JS._js_bound(mod, getfield(x, k), string(hint, "_", k))
JS._js_function_call(ir::JS._JsIR, ::typeof(FT._czt_fft), args, T) = JS._js_fft(ir, :fft, args[1:1], T)
JS._js_function_call(ir::JS._JsIR, ::typeof(FT._czt_ifft), args, T) = JS._js_fft(ir, :ifft, args[1:1], T)

end
