module ReactiveKernelsFourierToolsExt

using ReactiveKernels
import FourierTools
import AbstractFFTs
const RK = ReactiveKernels
const FT = FourierTools

# These are the expressions that defined FourierTools' native methods. Only
# source metadata is registered here; no numerical method is redefined and
# no transform mathematics or derivative is duplicated in this extension.
function _register_czt_sources!()
  for (name, definition) in FT._CZT_SOURCES
    signature, body = definition.args
    records = RK._traceable_source_method(GlobalRef(FT, name), signature.args[2:end], Any[],
        RK._traceable_tail_body(body, signature), FT)
    for i in 1:2:length(records)
        # Hold the signature type in the metadata expression itself. A source
        # registry added by an extension need not create global bindings in
        # the dependency or depend on a generated constant's module scope.
        signature_type = Core.eval(@__MODULE__, records[i].args[1].args[2])
        record = records[i + 1]
        record.args[2].args[4] = QuoteNode(signature_type)
        Core.eval(@__MODULE__, record)
    end
  end
end
_register_czt_sources!()

# Plan multiplication calls precisely the dependency's application body.
function RK._traceable_source(::Type{typeof(*)}, ::Type{P}, ::Type{X}) where
        {P<:FT.CZTVectorPlan,X<:AbstractVector}
    ((:p, :x), :(FourierTools._czt_vector_apply(p, x)), @__MODULE__)
end

# The exported plan keeps the type native Julia gives it, backend plans
# included, so a struct field, a method or a recorded source declared for that
# type matches; its two backend fields hold nothing in either target. It is an
# immutable struct like any other otherwise (`RK._record_struct`).
function RK._czt_plan_type(types)
    F, I = types[6], types[7]
    if F === Nothing && I === Nothing
        plans = Core.Compiler.return_type(FT._czt_backend_plans, Tuple{types[2],Nothing})
        isconcretetype(plans) && plans <: Tuple{Any,Any} && ((F, I) = fieldtypes(plans))
    end
    Core.Compiler.return_type(FT.CZTVectorPlan, Tuple{types[1:5]...,F,I})
end

# The same functions in `js_source`.
function RK._js_function_call(ir::RK._JsIR, ::typeof(isapprox), args, T)
    length(args) == 2 && all(a -> RK._js_argtype(a) <: AbstractFloat, args) || return nothing
    R = promote_type((RK._js_argtype(a) for a in args)...)
    RK._js_call!(ir, RK._czt_isapprox, Any[args..., RK._js_static(sqrt(eps(R)))], Bool)
end
# The backend plans are `null`, each of the type Julia infers for it, so
# the plan record and its readers keep their inferred types.
function RK._js_function_call(ir::RK._JsIR, ::typeof(FT._czt_backend_plans), args, T)
    T <: Tuple{Any,Any} && isconcretetype(T) || return nothing
    RK._JsTuple(Any[RK._js_rt("null", P; ref = true) for P in fieldtypes(T)], T)
end
RK._js_bound_field(mod, x::FT.CZTVectorPlan, k::Symbol, hint) =
    k in (:fft_plan, :ifft_plan) ? RK._js_rt("null", fieldtype(typeof(x), k); ref = true) :
    RK._js_bound(mod, getfield(x, k), string(hint, "_", k))
RK._js_function_call(ir::RK._JsIR, ::typeof(FT._czt_fft), args, T) = RK._js_fft(ir, :fft, args[1:1], T)
RK._js_function_call(ir::RK._JsIR, ::typeof(FT._czt_ifft), args, T) = RK._js_fft(ir, :ifft, args[1:1], T)

# The same functions in `jax_source`.
function RK._jax_function_call(ctx::RK._JaxContext, ::typeof(isapprox), args::Vector{RK._PyVal})
    length(args) == 2 && all(a -> a.T isa Type && a.T <: AbstractFloat, args) ||
        return RK._jax_traceable_or_lowered(ctx, isapprox, args)
    R = promote_type((a.T for a in args)...)
    RK._jax_call(ctx, RK._czt_isapprox, [args; RK._jax_literal(sqrt(eps(R)))])
end
RK._jax_function_call(ctx::RK._JaxContext, ::typeof(FT._czt_backend_plans), args::Vector{RK._PyVal}) =
    RK._jax_record_value([RK._jax_literal(nothing), RK._jax_literal(nothing)], Tuple{Nothing,Nothing})
RK._jax_function_call(ctx::RK._JaxContext, ::typeof(FT._czt_fft), args::Vector{RK._PyVal}) =
    RK._jax_function_call(ctx, AbstractFFTs.fft, args[1:1])
RK._jax_function_call(ctx::RK._JaxContext, ::typeof(FT._czt_ifft), args::Vector{RK._PyVal}) =
    RK._jax_function_call(ctx, AbstractFFTs.ifft, args[1:1])
RK._jax_call_positional(ctx::RK._JaxContext, ::Type{FT.CZTVectorPlan}, args::Vector{RK._PyVal}) =
    RK._jax_record_value(args, RK._czt_plan_type(Any[a.T for a in args]))

# The same functions in `cpp_source`. `isapprox` is the dependency's unit-circle
# check with Julia's default tolerance (`RK._czt_isapprox`, `src/fourier.jl`).
function RK._cpp_external_call(ctx, ::typeof(isapprox), args)
    length(args) == 2 && all(a -> a isa RK._CppValue && a.T <: AbstractFloat, args) || return nothing
    R = promote_type((a.T for a in args)...)
    RK._cpp_call(ctx, RK._czt_isapprox, [args; RK._cpp_literal(ctx, sqrt(eps(R)))])
end
# Backend FFT planning is an implementation detail of the ordinary transform.
# Its numerical operation is the same AbstractFFTs call already supported by
# RK. Native Julia continues to use FourierTools' selected provider.
RK._cpp_external_call(ctx, ::typeof(FT._czt_backend_plans), args) =
    RK._cpp_tuple([RK._cpp_literal(ctx, nothing), RK._cpp_literal(ctx, nothing)])
RK._cpp_external_call(ctx, ::typeof(FT._czt_fft), args) =
    RK._cpp_external_call(ctx, AbstractFFTs.fft, args[1:1])
RK._cpp_external_call(ctx, ::typeof(FT._czt_ifft), args) =
    RK._cpp_external_call(ctx, AbstractFFTs.ifft, args[1:1])
RK._cpp_factor_types(::Type{P}) where {P<:FT.CZTVectorPlan} =
    (fieldtypes(P)[1:5]..., Nothing, Nothing)
function RK._cpp_external_call(ctx, ::Type{FT.CZTVectorPlan}, args)
    value = RK._cpp_tuple(args)
    RK._CppValue(value.code, RK._czt_plan_type(Any[a.T for a in args]), value.owned)
end

end
