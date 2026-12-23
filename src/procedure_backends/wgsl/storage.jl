# What the code of one item sees in place of arrays: a region of a GPU buffer.
# The calls below stay calls in the typed code, and the printer knows them.

"""
    GPUArray{T,N,Region}

An array in one of the shader's buffers: the entries after the first `offset`
of the buffer that `Region` (`:inputs`, `:results` or `:storage`) has for `T`.
Its offset and its size are inputs of the shader.
"""
struct GPUArray{T,N,Region} <: AbstractArray{T,N}
    offset::Int
    dims::NTuple{N,Int}
end
Base.size(a::GPUArray) = a.dims
Base.IndexStyle(::Type{<:GPUArray}) = IndexLinear()
@noinline entry(a::GPUArray{T}, i::Int) where {T} = Base.compilerbarrier(:const, zero(T))::T
@noinline store_entry!(a::GPUArray{T}, value::T, i::Int) where {T} = (Base.donotdelete(a, value, i); nothing)
@inline ProceduresDevice._get(a::GPUArray, i::Int) = entry(a, i)
@inline ProceduresDevice._set!(a::GPUArray{T}, value, i::Int) where {T} = store_entry!(a, convert(T, value), i)
@inline ProceduresDevice._nothing_in(a::GPUArray{T,1,R}) where {T,R} = GPUArray{T,1,R}(0, (0,))

# The item's status and its storage in use, in memory of the invocation's own.
struct GPUCounters end
@noinline counter(k::Int) = Base.compilerbarrier(:const, 0)::Int
@noinline set_counter!(k::Int, n::Int) = (Base.donotdelete(k, n); nothing)
@inline ProceduresDevice._count(::Arena{B,GPUCounters}, k::Int) where {B<:Tuple} = counter(k)
@inline ProceduresDevice._count!(::Arena{B,GPUCounters}, k::Int, n::Int) where {B<:Tuple} = set_counter!(k, n)

# One item, as `ProceduresDevice.run_slot!` runs it.
item(f::F, callees, buffers, slot::Int, slots::Int, results, inputs) where {F} =
    @inline ProceduresDevice._run_slot!(f, callees, Arena(buffers, GPUCounters(), slot, slots), results, inputs)

# A function that WGSL has itself. The argument, of the result's type, stands for it.
struct Builtin{Name} end
@noinline (::Builtin)(x::T, rest::T...) where {T} = Base.compilerbarrier(:const, x)::T
# Where Julia throws. The item ends with this number.
const THREW = -5
@noinline threw() = throw(ArgumentError("the item ends"))

Base.Experimental.@MethodTable METHODS
macro on_gpu(definition)
    esc(:(Base.Experimental.@overlay METHODS $definition))
end
for f in (:exp, :exp2, :sin, :cos, :tan, :atan, :sinh, :cosh, :tanh, :asinh)
    @eval @on_gpu Base.$f(x::T) where {T<:Union{Float32,Float64}} = Builtin{$(QuoteNode(f))}()(x)
end
@on_gpu Base.atan(y::T, x::T) where {T<:Union{Float32,Float64}} = Builtin{:atan2}()(y, x)
@on_gpu Base.sqrt(x::T) where {T<:Union{Float32,Float64}} = x < 0 ? threw() : Builtin{:sqrt}()(x)
# WGSL bounds the error of `log` near 1 by 2^-21, not by the size of the result,
# and that of `exp(x) - 1` is as large. Series take over where that matters.
@on_gpu function Base.log(x::T) where {T<:Union{Float32,Float64}}
    x < 0 && threw()
    T(0.7) < x < T(1.4) ? _log_beside_one(x - 1) : Builtin{:log}()(x)
end
@inline function _log_beside_one(x::T) where {T}
    s = x / (2 + x)
    2s * evalpoly(s * s, (one(T), T(1 / 3), T(1 / 5), T(1 / 7), T(1 / 9), T(1 / 11)))
end
@on_gpu Base.log2(x::T) where {T<:Union{Float32,Float64}} = x < 0 ? threw() : Builtin{:log2}()(x)
@on_gpu Base.asin(x::T) where {T<:Union{Float32,Float64}} = abs(x) > 1 ? threw() : Builtin{:asin}()(x)
@on_gpu Base.acos(x::T) where {T<:Union{Float32,Float64}} = abs(x) > 1 ? threw() : Builtin{:acos}()(x)
@on_gpu function Base.expm1(x::T) where {T<:Union{Float32,Float64}}
    abs(x) < T(0.5) || return exp(x) - 1
    x * evalpoly(x, (one(T), T(1 / 2), T(1 / 6), T(1 / 24), T(1 / 120), T(1 / 720), T(1 / 5040), T(1 / 40320)))
end
@on_gpu function Base.log1p(x::T) where {T<:Union{Float32,Float64}}
    x < -1 && threw()
    T(-0.3) < x < T(0.4) ? _log_beside_one(x) : Builtin{:log}()(1 + x)
end
# A number that is not one wins, as in Julia; the two zeros are alike.
@on_gpu Base.max(x::T, y::T) where {T<:Union{Float32,Float64}} = ifelse((y > x) | (y != y), y, x)
@on_gpu Base.min(x::T, y::T) where {T<:Union{Float32,Float64}} = ifelse((y < x) | (y != y), y, x)
@noinline is_infinite(x::T) where {T} = Base.compilerbarrier(:const, false)::Bool
@on_gpu Base.isinf(x::T) where {T<:Union{Float32,Float64}} = is_infinite(x)
@on_gpu Base.isfinite(x::T) where {T<:Union{Float32,Float64}} = !is_infinite(x) & (x == x)
# Julia's own forms of these work on the 64 bits of a number.
@on_gpu Base.rem(x::T, y::T) where {T<:Union{Float32,Float64}} = x - y * trunc(x / y)
@on_gpu Base.hypot(x::T, y::T) where {T<:Union{Float32,Float64}} = sqrt(x * x + y * y)
@on_gpu Base.cbrt(x::T) where {T<:Union{Float32,Float64}} = x == 0 ? x : copysign(Builtin{:pow}()(abs(x), T(1 / 3)), x)
@on_gpu Base.exp10(x::T) where {T<:Union{Float32,Float64}} = Builtin{:pow}()(T(10), x)
@on_gpu Base.log10(x::T) where {T<:Union{Float32,Float64}} = log(x) * T(0.4342944819032518)
@on_gpu Base.sincos(x::T) where {T<:Union{Float32,Float64}} = (sin(x), cos(x))
@on_gpu Base.sinpi(x::T) where {T<:Union{Float32,Float64}} = sin(T(pi) * (x - 2 * round(x / 2)))
@on_gpu Base.cospi(x::T) where {T<:Union{Float32,Float64}} = cos(T(pi) * (x - 2 * round(x / 2)))
@on_gpu Base.acosh(x::T) where {T<:Union{Float32,Float64}} = x < 1 ? threw() : Builtin{:acosh}()(x)
@on_gpu Base.atanh(x::T) where {T<:Union{Float32,Float64}} = abs(x) > 1 ? threw() : Builtin{:atanh}()(x)
@on_gpu function Base.:^(x::T, y::T) where {T<:Union{Float32,Float64}}
    y == 0 && return one(T)
    x == 0 && return y > 0 ? zero(T) : one(T) / zero(T)
    x > 0 && return Builtin{:pow}()(x, y)
    whole = floor(y)
    whole == y || threw()
    size = Builtin{:pow}()(-x, y)
    2 * floor(whole / 2) == whole ? size : -size
end
@on_gpu function Base.:^(x::T, n::Int) where {T<:Union{Float32,Float64}}
    left, power, square = abs(n), one(T), x
    while left > 0
        isodd(left) && (power *= square)
        square *= square
        left = left ÷ 2
    end
    n < 0 ? one(T) / power : power
end

const CC = Core.Compiler
struct GPUInference <: CC.AbstractInterpreter
    native::CC.NativeInterpreter
    instances::IdDict{Core.MethodInstance,Core.CodeInstance}
    GPUInference() = new(CC.NativeInterpreter(), IdDict{Core.MethodInstance,Core.CodeInstance}())
end
CC.InferenceParams(i::GPUInference) = CC.InferenceParams(i.native)
# Every call is put in its place: a shader has no stack to hand a record over.
CC.OptimizationParams(::GPUInference) = CC.OptimizationParams(; inline_cost_threshold = 100_000)
CC.get_inference_cache(i::GPUInference) = CC.get_inference_cache(i.native)
@static if VERSION < v"1.11"
    CC.get_world_counter(i::GPUInference) = i.native.world
    CC.code_cache(i::GPUInference) = CC.WorldView(i, CC.WorldRange(i.native.world))
    CC.get(w::CC.WorldView{GPUInference}, m::Core.MethodInstance, d) = get(w.cache.instances, m, d)
    CC.getindex(w::CC.WorldView{GPUInference}, m::Core.MethodInstance) = w.cache.instances[m]
    CC.haskey(w::CC.WorldView{GPUInference}, m::Core.MethodInstance) = haskey(w.cache.instances, m)
    CC.setindex!(w::CC.WorldView{GPUInference}, c::Core.CodeInstance, m::Core.MethodInstance) = (w.cache.instances[m] = c)
else
    CC.get_inference_world(i::GPUInference) = i.native.world
    CC.cache_owner(::GPUInference) = METHODS
end
CC.method_table(i::GPUInference) = CC.OverlayMethodTable(i.native.world, METHODS)
