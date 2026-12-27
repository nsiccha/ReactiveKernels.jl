# FourierTools' chirp-z transform in C++.
module ReactiveKernelsCppFourierToolsExt

using ReactiveKernels, ReactiveKernelsCpp
import FourierTools
import AbstractFFTs
const RK = ReactiveKernels
const FT = FourierTools

# `isapprox` is the dependency's unit-circle
# check with Julia's default tolerance (`RK._czt_isapprox`, `../../ReactiveKernels/src/fourier.jl`).
function ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(isapprox), args)
    length(args) == 2 && all(a -> a isa ReactiveKernelsCpp._CppValue && a.T <: AbstractFloat, args) || return nothing
    R = promote_type((a.T for a in args)...)
    ReactiveKernelsCpp._cpp_call(ctx, RK._czt_isapprox, [args; ReactiveKernelsCpp._cpp_literal(ctx, sqrt(eps(R)))])
end
# Backend FFT planning is an implementation detail of the ordinary transform.
# Its numerical operation is the same AbstractFFTs call already supported by
# RK. Native Julia continues to use FourierTools' selected provider.
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(FT._czt_backend_plans), args) =
    ReactiveKernelsCpp._cpp_tuple([ReactiveKernelsCpp._cpp_literal(ctx, nothing), ReactiveKernelsCpp._cpp_literal(ctx, nothing)])
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(FT._czt_fft), args) =
    ReactiveKernelsCpp._cpp_external_call(ctx, AbstractFFTs.fft, args[1:1])
ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(FT._czt_ifft), args) =
    ReactiveKernelsCpp._cpp_external_call(ctx, AbstractFFTs.ifft, args[1:1])
ReactiveKernelsCpp._cpp_factor_types(::Type{P}) where {P<:FT.CZTVectorPlan} =
    (fieldtypes(P)[1:5]..., Nothing, Nothing)
function ReactiveKernelsCpp._cpp_external_call(ctx, ::Type{FT.CZTVectorPlan}, args)
    value = ReactiveKernelsCpp._cpp_tuple(args)
    ReactiveKernelsCpp._CppValue(value.code, RK._czt_plan_type(Any[a.T for a in args]), value.owned)
end

end
