# FourierTools' chirp-z transform in `jax_source`.
module ReactiveKernelsJAXFourierToolsExt

using ReactiveKernels
import FourierTools
import AbstractFFTs
import ReactiveKernelsJAX as J

const RK = ReactiveKernels
const FT = FourierTools

# The same functions in `jax_source`.
function J._jax_function_call(ctx::J._JaxContext, ::typeof(isapprox), args::Vector{J._PyVal})
    length(args) == 2 && all(a -> a.T isa Type && a.T <: AbstractFloat, args) ||
        return J._jax_traceable_or_lowered(ctx, isapprox, args)
    R = promote_type((a.T for a in args)...)
    J._jax_call(ctx, RK._czt_isapprox, [args; J._jax_literal(sqrt(eps(R)))])
end
J._jax_function_call(ctx::J._JaxContext, ::typeof(FT._czt_backend_plans), args::Vector{J._PyVal}) =
    J._jax_record_value([J._jax_literal(nothing), J._jax_literal(nothing)], Tuple{Nothing,Nothing})
J._jax_function_call(ctx::J._JaxContext, ::typeof(FT._czt_fft), args::Vector{J._PyVal}) =
    J._jax_function_call(ctx, AbstractFFTs.fft, args[1:1])
J._jax_function_call(ctx::J._JaxContext, ::typeof(FT._czt_ifft), args::Vector{J._PyVal}) =
    J._jax_function_call(ctx, AbstractFFTs.ifft, args[1:1])
J._jax_call_positional(ctx::J._JaxContext, ::Type{FT.CZTVectorPlan}, args::Vector{J._PyVal}) =
    J._jax_record_value(args, RK._czt_plan_type(Any[a.T for a in args]))

end
