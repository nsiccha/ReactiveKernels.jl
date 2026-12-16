# AbstractFFTs' one-dimensional transforms in `cpp_source` (`src/cpp_fft.jl`,
# through the vendored pocketfft header), `jax_source` (`src/jax_fft.jl`,
# through `jnp.fft`) and `js_source` (`src/js_complex.jl`), and their
# generated native and C++ derivatives.
#
# Derivatives. Each transform is linear, so its tangent is the same transform
# of the direction and its cotangent another transform of the covector. Each
# is authored once below as a `derivative_rule` graph (CONTRIBUTING.md,
# "Derivative authority"), and `cpp_source` translates a transform as a call
# of its rule, whose C++ adapter static Enzyme calls instead of
# differentiating pocketfft's own code (`src/cpp_rules.jl`). The graphs call
# the transforms as `_plain_<kind>`, AbstractFFTs' own natively and
# `_cpp_fft` in C++, so the rule's cuts compute the transforms themselves.
#
# A complex covector is ∂L/∂re + i ∂L/∂im, Enzyme's convention:
#
# - `fft` and `bfft` are each other's adjoint; `ifft`'s is `fft` over n. A
#   real input's cotangent is the real part.
# - `rfft(x)` is the first n ÷ 2 + 1 rows of `fft`; its adjoint is `brfft` of
#   the covector with every frequency but the zero one and, for an even n, the
#   last halved (`_fourier_weight`): `brfft` counts those twice, as a
#   frequency and its conjugate.
# - `brfft(X, d)` reads the real part of those edge frequencies and counts
#   the others twice; its adjoint is `rfft` of the covector with the other
#   frequencies doubled. `irfft(X, d)` divides by d, and so does its adjoint.
#
# Native source lowering selects these owned callables for dense vectors of
# Float32/Float64 or their complex counterparts. The generic Enzyme adapter
# runs the same graph cuts as C++; no rule is attached to AbstractFFTs.
# JAX keeps `jnp.fft`'s derivatives.
module ReactiveKernelsAbstractFFTsExt

using ReactiveKernels
using ReactiveKernels: _JaxContext, _PyVal, _CppValue, _fourier_weight
import AbstractFFTs

const _KINDS = ((AbstractFFTs.rfft, :rfft), (AbstractFFTs.irfft, :irfft), (AbstractFFTs.brfft, :brfft),
                (AbstractFFTs.fft, :fft), (AbstractFFTs.ifft, :ifft), (AbstractFFTs.bfft, :bfft))

for (f, kind) in _KINDS
    plain = Symbol(:_plain_, kind)
    @eval begin
        $plain(args...) = $f(args...)
        ReactiveKernels._cpp_external_call(ctx, ::typeof($plain), args) =
            ReactiveKernels._cpp_fft(ctx, $(QuoteNode(kind)), args)
        ReactiveKernels._cpp_external_call(ctx, ::typeof($f), args) =
            _cpp_fourier_call(ctx, $(QuoteNode(kind)), args)
        ReactiveKernels._jax_function_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal}) =
            ReactiveKernels._jax_fft(ctx, $(QuoteNode(kind)), args)
    end
end

@kernel fourier_rfft_graph(x::Vector, x_dot::Vector, X_bar::Vector) = begin
    X = _plain_rfft(x)
    X_dot = _plain_rfft(x_dot)
    n = length(x)
    x_bar = _plain_brfft(_fourier_weight(X_bar, n, 1.0, 0.5), n)
end
@kernel fourier_brfft_graph(X::Vector, d::Integer, X_dot::Vector, x_bar::Vector) = begin
    x = _plain_brfft(X, d)
    x_dot = _plain_brfft(X_dot, d)
    X_bar = _fourier_weight(_plain_rfft(x_bar), d, 1.0, 2.0)
end
@kernel fourier_irfft_graph(X::Vector, d::Integer, X_dot::Vector, x_bar::Vector) = begin
    x = _plain_irfft(X, d)
    x_dot = _plain_irfft(X_dot, d)
    X_bar = _fourier_weight(_plain_rfft(x_bar), d, 1 / d, 2 / d)
end
const fourier_rfft = derivative_rule(fourier_rfft_graph; primal = :X,
    directions = (x = :x_dot,), tangent = :X_dot,
    covector = :X_bar, cotangents = (x = :x_bar,), name = :fourier_rfft)
const fourier_brfft = derivative_rule(fourier_brfft_graph; primal = :x,
    directions = (X = :X_dot, d = nothing), tangent = :x_dot,
    covector = :x_bar, cotangents = (X = :X_bar, d = nothing), name = :fourier_brfft)
const fourier_irfft = derivative_rule(fourier_irfft_graph; primal = :x,
    directions = (X = :X_dot, d = nothing), tangent = :x_dot,
    covector = :x_bar, cotangents = (X = :X_bar, d = nothing), name = :fourier_irfft)

# The complex transforms, of a complex and of a real input.
@kernel fourier_fft_graph(z::Vector, z_dot::Vector, Z_bar::Vector) = begin
    Z = _plain_fft(z)
    Z_dot = _plain_fft(z_dot)
    z_bar = _plain_bfft(Z_bar)
end
@kernel fourier_bfft_graph(z::Vector, z_dot::Vector, Z_bar::Vector) = begin
    Z = _plain_bfft(z)
    Z_dot = _plain_bfft(z_dot)
    z_bar = _plain_fft(Z_bar)
end
@kernel fourier_ifft_graph(z::Vector, z_dot::Vector, Z_bar::Vector) = begin
    Z = _plain_ifft(z)
    Z_dot = _plain_ifft(z_dot)
    z_bar = _plain_fft(Z_bar) ./ length(Z_bar)
end
@kernel fourier_fft_real_graph(x::Vector, x_dot::Vector, Z_bar::Vector) = begin
    Z = _plain_fft(x)
    Z_dot = _plain_fft(x_dot)
    x_bar = real.(_plain_bfft(Z_bar))
end
@kernel fourier_bfft_real_graph(x::Vector, x_dot::Vector, Z_bar::Vector) = begin
    Z = _plain_bfft(x)
    Z_dot = _plain_bfft(x_dot)
    x_bar = real.(_plain_fft(Z_bar))
end
@kernel fourier_ifft_real_graph(x::Vector, x_dot::Vector, Z_bar::Vector) = begin
    Z = _plain_ifft(x)
    Z_dot = _plain_ifft(x_dot)
    x_bar = real.(_plain_fft(Z_bar) ./ length(Z_bar))
end
for (name, graph, input) in ((:fourier_fft, fourier_fft_graph, :z), (:fourier_bfft, fourier_bfft_graph, :z),
                             (:fourier_ifft, fourier_ifft_graph, :z),
                             (:fourier_fft_real, fourier_fft_real_graph, :x),
                             (:fourier_bfft_real, fourier_bfft_real_graph, :x),
                             (:fourier_ifft_real, fourier_ifft_real_graph, :x))
    @eval const $name = derivative_rule($graph; primal = :Z,
        directions = ($input = $(QuoteNode(Symbol(input, :_dot))),), tangent = :Z_dot,
        covector = :Z_bar, cotangents = ($input = $(QuoteNode(Symbol(input, :_bar))),),
        name = $(QuoteNode(name)))
end

# The rule for a transform's operands, or `nothing` where `_cpp_fft` refuses
# them (a `dims` argument, an element type it does not take), so that it
# reports them as before.
function _fourier_rule(kind, args)
    x = first(args)
    x isa _CppValue && x.T <: Vector || return nothing
    E = eltype(x.T)
    real_input = E in (Float64, Float32)
    real_input || E in (ComplexF64, ComplexF32) || return nothing
    if kind === :rfft
        length(args) == 1 && real_input ? fourier_rfft : nothing
    elseif kind in (:irfft, :brfft)
        length(args) == 2 && !real_input || return nothing
        d = args[2]
        d isa _CppValue && d.T in (Int64, Int32) || return nothing
        kind === :irfft ? fourier_irfft : fourier_brfft
    else
        length(args) == 1 || return nothing
        kind === :fft ? (real_input ? fourier_fft_real : fourier_fft) :
        kind === :bfft ? (real_input ? fourier_bfft_real : fourier_bfft) :
        (real_input ? fourier_ifft_real : fourier_ifft)
    end
end

function _cpp_fourier_call(ctx, kind::Symbol, args)
    rule = _fourier_rule(kind, args)
    rule === nothing && return ReactiveKernels._cpp_fft(ctx, kind, args)
    ReactiveKernels._cpp_derivative_rule_call(ctx, rule, args)
end

# Like the owned matrix exponential, select the primitive only at resolved
# calls in kernel/traceable source. Other array types and explicit dimensions
# retain AbstractFFTs dispatch. The plain calls inside the graphs above are
# deliberately distinct, so their primal and adjoint never recurse.
for (f, kind) in _KINDS
    native = Symbol(:_native_, kind)
    rule = Symbol(:fourier_, kind)
    @eval begin
        @inline $native(args::Vararg{Any,N}) where {N} = $f(args...)
        ReactiveKernels._native_function_replacement(::typeof($f)) =
            GlobalRef(@__MODULE__, $(QuoteNode(native)))
        ReactiveKernels._cpp_external_call(ctx, ::typeof($native), args) =
            _cpp_fourier_call(ctx, $(QuoteNode(kind)), args)
        ReactiveKernels._jax_function_call(ctx::_JaxContext, ::typeof($native), args::Vector{_PyVal}) =
            ReactiveKernels._jax_fft(ctx, $(QuoteNode(kind)), args)
    end
    if kind === :rfft
        @eval @inline $native(x::Vector{T}) where {T<:Union{Float32,Float64}} = $rule(x)
    elseif kind in (:irfft, :brfft)
        @eval @inline $native(x::Vector{Complex{T}}, d::Integer) where {T<:Union{Float32,Float64}} = $rule(x, d)
    else
        real_rule = Symbol(rule, :_real)
        @eval begin
            @inline $native(x::Vector{Complex{T}}) where {T<:Union{Float32,Float64}} = $rule(x)
            @inline $native(x::Vector{T}) where {T<:Union{Float32,Float64}} = $real_rule(x)
        end
    end
end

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
# name position, so interpolate the qualified name for the public function.
for (_, kind) in _KINDS,
        g in (:(AbstractFFTs.$kind), Symbol(:_plain_, kind), Symbol(:_native_, kind))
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
    @eval ReactiveKernels._js_function_call(ir::ReactiveKernels._JsIR, ::typeof($g), args, T) =
        ReactiveKernels._js_fft(ir, $(QuoteNode(kind)), args, T)
end

end
