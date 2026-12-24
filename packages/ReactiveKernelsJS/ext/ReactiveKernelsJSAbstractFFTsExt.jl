# AbstractFFTs' one-dimensional transforms in `js_source`.
module ReactiveKernelsJSAbstractFFTsExt

import ReactiveKernels
import ReactiveKernelsJS as JS
import AbstractFFTs

# Without a native FFT provider Julia infers Union{} for these calls and
# discards the rest of the caller, including a possible second transform.
# For JavaScript reflection only, give the supported signatures their result
# types. These methods are never installed in Julia's ordinary method table
# or executed as part of a kernel. The emitted calls still use _js_fft.
const CC = Core.Compiler
Base.Experimental.@MethodTable _JS_FFT_METHODS
struct _JsFFTInference <: CC.AbstractInterpreter
    native::CC.NativeInterpreter
    instances::IdDict{Core.MethodInstance,Core.CodeInstance}
    _JsFFTInference() = new(CC.NativeInterpreter(), IdDict{Core.MethodInstance,Core.CodeInstance}())
end
CC.InferenceParams(i::_JsFFTInference) = CC.InferenceParams(i.native)
CC.OptimizationParams(i::_JsFFTInference) = CC.OptimizationParams(i.native)
CC.get_inference_cache(i::_JsFFTInference) = CC.get_inference_cache(i.native)
@static if VERSION < v"1.11"
    # Julia 1.10 needs an explicit code cache. Never put overlay results in
    # the native cache. Newer Julia versions partition the cache by owner.
    CC.get_world_counter(i::_JsFFTInference) = i.native.world
    CC.code_cache(i::_JsFFTInference) = CC.WorldView(i, CC.WorldRange(i.native.world))
    CC.get(w::CC.WorldView{_JsFFTInference}, m::Core.MethodInstance, d) = get(w.cache.instances, m, d)
    CC.getindex(w::CC.WorldView{_JsFFTInference}, m::Core.MethodInstance) = w.cache.instances[m]
    CC.haskey(w::CC.WorldView{_JsFFTInference}, m::Core.MethodInstance) = haskey(w.cache.instances, m)
    CC.setindex!(w::CC.WorldView{_JsFFTInference}, c::Core.CodeInstance, m::Core.MethodInstance) = (w.cache.instances[m] = c)
else
    CC.get_inference_world(i::_JsFFTInference) = i.native.world
    CC.cache_owner(::_JsFFTInference) = _JS_FFT_METHODS
end
CC.method_table(i::_JsFFTInference) = CC.OverlayMethodTable(i.native.world, _JS_FFT_METHODS)

# Infer a bare recipe through a call site too. In Julia 1.10 code_typed on
# the callee itself looks up its top-level method in the native table.
_js_apply(f, args...) = f(args...)
function _js_fft_return_type(f, argtypes)
    tt = Tuple{typeof(_js_apply),Core.Typeof(f),argtypes...}
    last(only(Base.code_typed_by_type(tt; optimize = false, interp = _JsFFTInference())))
end

# `js_source` translates each transform, under any of its three names, with
# the bundled one-dimensional FFT (`src/js_complex.jl`); no derivative is taken
# there. Julia 1.14 rejects a function object in the overlay definition's
# name position, so interpolate the function's qualified name.
for kind in ReactiveKernels.Emission.FOURIER_KINDS,
        g in (:(AbstractFFTs.$kind), :(ReactiveKernels.$(Symbol(:_plain_, kind))),
              :(ReactiveKernels.$(Symbol(:_native_, kind))))
    if kind in (:irfft, :brfft)
        @eval Base.Experimental.@overlay _JS_FFT_METHODS $g(x::Vector{ComplexF64}, d::Int) =
            Vector{Float64}(undef, d)
    elseif kind === :rfft
        @eval Base.Experimental.@overlay _JS_FFT_METHODS $g(x::Vector{Float64}) =
            Vector{ComplexF64}(undef, length(x) ÷ 2 + 1)
    else
        @eval Base.Experimental.@overlay _JS_FFT_METHODS $g(x::Union{Vector{ComplexF64},Vector{Float64}}) =
            Vector{ComplexF64}(undef, length(x))
    end
    @eval JS._js_function_call(ir::JS._JsIR, ::typeof($g), args, T) =
        JS._js_fft(ir, $(QuoteNode(kind)), args, T)
end

end
