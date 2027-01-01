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

# An array of records of all items: an array of the buffers for each field.
struct GPURecords{T,N,P<:Tuple} <: AbstractArray{T,N}
    fields::P
    dims::NTuple{N,Int}
end
Base.size(a::GPURecords) = a.dims
Base.IndexStyle(::Type{<:GPURecords}) = IndexLinear()
@generated ProceduresDevice._get(a::GPURecords{T}, i::Int) where {T} = Expr(:block, Expr(:meta, :inline),
    Expr(:new, T, (:(ProceduresDevice._get(getfield(a.fields, $k), i)) for k in 1:fieldcount(T))...))
@generated ProceduresDevice._set!(a::GPURecords{T}, value, i::Int) where {T} = Expr(:block, Expr(:meta, :inline), :(record = convert(T, value)),
    (:(ProceduresDevice._set!(getfield(a.fields, $k), getfield(record, $k), i)) for k in 1:fieldcount(T))..., nothing)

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
# Where Julia throws. The item ends with the number `THREW`.
@noinline threw() = throw(ArgumentError("the item ends"))

Base.Experimental.@MethodTable METHODS
# The same for an item whose numbers are pairs of 32-bit ones, `pairs.jl`.
Base.Experimental.@MethodTable PAIR_METHODS
macro on_gpu(definition)
    esc(Expr(:block, :(Base.Experimental.@overlay METHODS $definition), :(Base.Experimental.@overlay PAIR_METHODS $definition)))
end
# One that has the digits of 32 bits only.
macro in_singles(definition)
    esc(:(Base.Experimental.@overlay METHODS $definition))
end
# The room for an array, where 3000 * 1000000 is negative and 65536 * 65536 is zero. No
# buffer has 10^9 entries, so a larger array counts as one of so many, and the entries
# before it still leave the sum in the range.
@on_gpu @inline ProceduresDevice._entries(dims::Tuple{Vararg{Int}}) =
    foldl((n, d) -> n * Float32(d), dims; init = 1.0f0) < 1.0f9 ? prod(dims; init = 1) : 1_000_000_000
@on_gpu @inline ProceduresDevice._holds(a::Arena{B,GPUCounters}, ::Type{T}, n::Int) where {B<:Tuple,T} =
    Float32(n) * Float32(a.slots) < 2.0f9 && n * a.slots <= length(ProceduresDevice._buffer(T, a.buffers))
# Division of whole numbers throws in Julia where WGSL gives some number.
@on_gpu Base.div(x::T, y::T) where {T<:Union{Int64,Int32}} =
    (y == 0) | ((y == -1) & (x == typemin(T))) ? threw() : Base.sdiv_int(x, y)
@on_gpu Base.rem(x::T, y::T) where {T<:Union{Int64,Int32}} =
    y == 0 ? threw() : y == -1 ? zero(T) : Base.srem_int(x, y)
@on_gpu Base.div(x::T, y::T) where {T<:Union{UInt64,UInt32}} = y == 0 ? threw() : Base.udiv_int(x, y)
@on_gpu Base.rem(x::T, y::T) where {T<:Union{UInt64,UInt32}} = y == 0 ? threw() : Base.urem_int(x, y)
# An entry of a tuple at a position that only the item knows.
@on_gpu @inline Base.getindex(t::Tuple, k::Int) = 1 <= k <= length(t) ? getfield(t, k, false) : threw()
@on_gpu @inline Base.getindex(t::NamedTuple, k::Int) = 1 <= k <= length(t) ? getfield(t, k, false) : threw()
# The names of a call's keywords that its method does not have. From Julia 1.11 on the call
# itself compares them, in an array. Julia does that while it compiles, but not where a
# method from here takes part (`getindex` of a tuple): as types, the names are known by then.
@on_gpu @inline Base.diff_names(given::Tuple{Vararg{Symbol}}, known::Tuple{Vararg{Symbol}}) = _unknown_names(Val(given), Val(known))
@generated _unknown_names(::Val{given}, ::Val{known}) where {given,known} = Base.diff_names(given, known)
# The type that the values of a tuple have in common. A function that hands on `kw...`, as
# Base's `reduce(op, a; dims, init)` does, asks for that of the keywords' values. Julia finds
# it while it compiles, but for values of several types not where a method from here takes part.
@on_gpu @inline Base.eltype(::Type{T}) where {T<:Tuple} = _common_type(T)
@generated _common_type(::Type{T}) where {T} = eltype(T)

# The last number of a range with a step, where Julia guards against an overflow.
@on_gpu function Base.steprange_last(start::T, step::T, stop::T) where {T<:Union{Int64,Int32}}
    step == 0 && threw()
    (step > 0 ? stop < start : stop > start) && return step > 0 ? start - one(T) : start + one(T)
    stop - rem(stop - start, step)
end

# WGSL allows its own functions large errors: 2^-11 for `sin`, 2^-21 for `log` near
# 1, thousands of times the last digit for `atan`, and all digits of `exp(x) - 1`
# near 0. Those here are right to a few units of the last of 32 bits' digits. The
# polynomials of the sine, cosine and arc tangent are Cephes' for this precision.
const _Real32 = Union{Float32,Float64}
@noinline is_infinite(x::T) where {T} = Base.compilerbarrier(:const, false)::Bool
@on_gpu Base.isinf(x::T) where {T<:_Real32} = is_infinite(x)
@on_gpu Base.isfinite(x::T) where {T<:_Real32} = !is_infinite(x) & (x == x)
# A `Float64` of the kernel is a number of 32 bits here, so its smallest normal
# number and its largest are those of 32 bits. A guard such as
# `abs(c) >= floatmin(c)`, which the lowering of a summed plate puts in front of
# a shared factor, then asks on the device what it asks in Julia; the 64-bit
# numbers themselves are ones that 32 bits cannot hold. A pair has the same largest
# number here, though it can be larger by half the last digit of 32 bits:
# `logrising.jl` asks `floatmax(a) > floatmax(Float32)` whether a number has a wider
# range than 32 bits, and a pair has not.
@on_gpu Base.floatmin(::Type{Float64}) = Float64(floatmin(Float32))
@on_gpu Base.floatmax(::Type{Float64}) = Float64(floatmax(Float32))
# Pairs have the same range as singles but more digits. Only singles use the
# Float32 cutoff and its fewer terms for the differenced Stirling expansion.
@in_singles @inline ReactiveKernels._logrising_stirling_limit(a::Float64, high::Float64) =
    ReactiveKernels._logrising_stirling_limit(Float32(a), Float32(high))
# Julia's `inv` of a complex number without its short way, which squares the larger
# part from `sqrt(floatmin / 2)` on: such a square can be below the smallest normal
# number, and a device takes it for 0. The rest is Julia's text (`complex.jl`), so the
# signs of zeros are Julia's. The division `one(w) / w` is no way out: it keeps a call
# (`scaling_cdiv`), which is refused, and gives other signs.
@on_gpu Base.inv(w::ComplexF64) = _device_inverse(w)
@inline function _device_inverse(w::ComplexF64)
    c, d = reim(w)
    # Julia has `flipsign(-0.0, d)` here, which takes the 64 bits of `d` apart. This is
    # the same number for every `d`.
    (isinf(c) | isinf(d)) && return complex(copysign(0.0, c), copysign(0.0, -d))
    absc, absd = abs(c), abs(d)
    cd = ifelse(absc > absd, absc, absd)
    ϵ = eps(Float64)
    bs = 2 / (ϵ * ϵ)
    s = 1.0
    if cd >= floatmax(Float64) / 2
        c *= 0.5; d *= 0.5; s = 0.5
    elseif cd <= 2floatmin(Float64) / ϵ
        c *= bs; d *= bs; s = bs
    end
    if absd <= absc
        p, q = Base.robust_cinv(c, d)
    else
        q, p = Base.robust_cinv(-d, -c)
    end
    ComplexF64(p * s, q * s)
end
# The native plate runs several Horner chains together in a non-inlined
# function. Keep the ordinary cell loop in a shader, so each cell runs
# Base.evalpoly's loop over the shared coefficients.
@on_gpu @inline _plate_evalpoly_ready(::Type, ::Type, ::Type, output_axes) = false

# A device takes a number below the smallest normal one for 0, where Julia keeps some
# of its digits. The check of a summed plate's sum of squares rests on those digits
# (`_plate_square_sum_usable` in `summed_plate_factors.jl`), so here it asks for more.
# Each square that became 0 was below 2^-126. From 2^-100 a cell on, all of them
# together are less than a quarter of the last digit of the sum.
@on_gpu @inline _plate_square_sum_usable(partial::Float32, count, term::Float32, factor::Float32) =
    isfinite(partial) && partial >= count * 7.888609f-31
@in_singles @inline _plate_square_sum_usable(partial::Float64, count, term::Float64, factor::Float64) =
    isfinite(partial) && partial >= count * 0x1p-100
# Beside a power, each row's own is checked (`_plate_power_range_key`): the bits of the smallest power of all rows,
# as a whole number, against those of the smallest normal number. Here both have 32 bits.
@on_gpu @inline _plate_key(x::Float64) = reinterpret(UInt32, Float32(x))
@on_gpu @inline _plate_full_key() = typemax(UInt32)
@on_gpu @inline _plate_power_below(x::Float64) = Float64(reinterpret(Float32, reinterpret(UInt32, Float32(x)) & 0x7f800000))
@in_singles Base.exp(x::T) where {T<:_Real32} = Builtin{:exp}()(x)
@in_singles Base.exp2(x::T) where {T<:_Real32} = Builtin{:exp2}()(x)
@in_singles Base.exp10(x::T) where {T<:_Real32} = Builtin{:pow}()(T(10), x)
@on_gpu Base.sqrt(x::T) where {T<:_Real32} = x < 0 ? threw() : Builtin{:sqrt}()(x)

@in_singles function Base.log(x::T) where {T<:_Real32}
    x < 0 && threw()
    x == 0 && return T(-Inf)
    isfinite(x) || return x
    T(0.7) < x < T(1.4) ? _log_beside_one(x - 1) : Builtin{:log}()(x)
end
@inline function _log_beside_one(x::T) where {T}
    s = x / (2 + x)
    2s * evalpoly(s * s, (one(T), T(1 / 3), T(1 / 5), T(1 / 7), T(1 / 9), T(1 / 11)))
end
@in_singles function Base.log1p(x::T) where {T<:_Real32}
    x < -1 && threw()
    x == -1 && return T(-Inf)
    isfinite(x) || return x
    T(-0.3) < x < T(0.4) ? _log_beside_one(x) : Builtin{:log}()(1 + x)
end
@on_gpu Base.log2(x::T) where {T<:_Real32} = log(x) * T(1.4426950408889634)
@on_gpu Base.log10(x::T) where {T<:_Real32} = log(x) * T(0.4342944819032518)
@in_singles function Base.expm1(x::T) where {T<:_Real32}
    abs(x) < T(0.5) || return exp(x) - 1
    x * evalpoly(x, (one(T), T(1 / 2), T(1 / 6), T(1 / 24), T(1 / 120), T(1 / 720), T(1 / 5040), T(1 / 40320)))
end

# `x` as it was rounded. A driver may work out `(x - n * a) - n * b` as `x - n * (a + b)`,
# which has more digits on paper and fewer here; of this it does not know what it is.
_kept(x::T) where {T} = Builtin{:kept}()(x)
# A number that is only a choice, as the whole turns that an angle loses or the start of an
# iteration: another one gives the same result. The 64 bits beside a run (`twin.jl`) take
# it over as they take the way at a branch. A shader has nothing of it.
@inline _taken(x::T) where {T} = Builtin{:taken}()(x)
# Quarter turns taken off, and the sine and cosine of what is left.
@inline function _sincos(x::T) where {T}
    turns = _taken(round(x * T(0.6366197723675814)))
    _sincos(turns, _kept(_kept(x - turns * T(1.5703125)) - turns * T(4.837512969970703125e-4)) - turns * T(7.54978995489188216e-8))
end
@inline function _sincos(turns::T, r::T) where {T}
    z = r * r
    s = r + r * z * evalpoly(z, (T(-1.6666654611e-1), T(8.3321608736e-3), T(-1.9515295891e-4)))
    c = 1 - z / 2 + z * z * evalpoly(z, (T(4.166664568298827e-2), T(-1.388731625493765e-3), T(2.443315711809948e-5)))
    (unsafe_trunc(Int, turns), s, c)
end
@inline _quarter(turns, s, c) = (v = isodd(turns) ? c : s; turns & 2 == 0 ? v : -v)
@in_singles Base.sin(x::T) where {T<:_Real32} = isinf(x) ? threw() : ((n, s, c) = _sincos(x); _quarter(n, s, c))
@in_singles Base.cos(x::T) where {T<:_Real32} = isinf(x) ? threw() : ((n, s, c) = _sincos(x); _quarter(n + 1, s, c))
@in_singles Base.tan(x::T) where {T<:_Real32} = isinf(x) ? threw() : ((n, s, c) = _sincos(x); isodd(n) ? -c / s : s / c)
@in_singles Base.sincos(x::T) where {T<:_Real32} = isinf(x) ? threw() : ((n, s, c) = _sincos(x); (_quarter(n, s, c), _quarter(n + 1, s, c)))
@inline _sincospi(x::T) where {T} = (y = x - 2 * _taken(round(x / 2)); turns = _taken(round(2y)); _sincos(turns, T(pi) * (y - turns / 2)))
@in_singles Base.sinpi(x::T) where {T<:_Real32} = isinf(x) ? threw() : ((n, s, c) = _sincospi(x); _quarter(n, s, c))
@in_singles Base.cospi(x::T) where {T<:_Real32} = isinf(x) ? threw() : ((n, s, c) = _sincospi(x); _quarter(n + 1, s, c))
@in_singles function Base.atan(x::T) where {T<:_Real32}
    a = abs(x)
    base, r = a > T(2.414213562373095) ? (T(pi / 2), -1 / a) : a > T(0.41421356237309503) ? (T(pi / 4), (a - 1) / (a + 1)) : (zero(T), a)
    z = r * r
    copysign(base + (r + r * z * evalpoly(z, (T(-3.33329491539e-1), T(1.99777106478e-1), T(-1.38776856032e-1), T(8.05374449538e-2)))), x)
end
@on_gpu function Base.atan(y::T, x::T) where {T<:_Real32}
    both = isinf(x) & isinf(y)
    up, along = both ? (one(T), one(T)) : (abs(y), abs(x))
    angle = up == 0 ? zero(T) : along == 0 ? T(pi / 2) : atan(up / along)
    (x != x) | (y != y) && return x + y
    copysign(signbit(x) ? T(pi) - angle : angle, y)
end
@on_gpu Base.asin(x::T) where {T<:_Real32} = abs(x) > 1 ? threw() : atan(x, sqrt((1 - x) * (1 + x)))
@on_gpu Base.acos(x::T) where {T<:_Real32} = abs(x) > 1 ? threw() : atan(sqrt((1 - x) * (1 + x)), x)

@on_gpu function Base.sinh(x::T) where {T<:_Real32}
    a = abs(x)
    a > 20 && return copysign(exp(a - T(0.6931471805599453)), x)
    e = expm1(a)
    copysign((e + e / (e + 1)) / 2, x)
end
@on_gpu function Base.cosh(x::T) where {T<:_Real32}
    a = abs(x)
    a > 20 && return exp(a - T(0.6931471805599453))
    e = exp(a)
    (e + 1 / e) / 2
end
@in_singles function Base.tanh(x::T) where {T<:_Real32}
    abs(x) > 10 && return copysign(one(T), x)
    e = expm1(2x)
    e / (e + 2)
end
@in_singles function Base.asinh(x::T) where {T<:_Real32}
    a = abs(x)
    copysign(a > 4096 ? log(a) + T(0.6931471805599453) : log1p(a + a * a / (1 + sqrt(a * a + 1))), x)
end
@in_singles function Base.acosh(x::T) where {T<:_Real32}
    x < 1 && threw()
    t = x - 1
    x > 4096 ? log(x) + T(0.6931471805599453) : log1p(t + sqrt(t * (t + 2)))
end
@on_gpu function Base.atanh(x::T) where {T<:_Real32}
    a = abs(x)
    a > 1 && threw()
    copysign(a == 1 ? T(Inf) : log1p(2a / (1 - a)) / 2, x)
end

# Julia's order of numbers, which it reads off their 64 bits: NaN last, -0.0 before 0.0.
@on_gpu Base.isless(x::T, y::T) where {T<:_Real32} =
    (x < y) | ((x == x) & (y != y)) | ((x == y) & signbit(x) & !signbit(y))
# A number that is not one wins, as in Julia; the two zeros are alike.
@on_gpu Base.max(x::T, y::T) where {T<:_Real32} = ifelse((y > x) | (y != y), y, x)
@on_gpu Base.min(x::T, y::T) where {T<:_Real32} = ifelse((y < x) | (y != y), y, x)
# Julia's own forms of these work on the 64 bits of a number. This one takes the
# divisor off in steps that are exact, however large the quotient is.
@on_gpu function Base.rem(x::T, y::T) where {T<:_Real32}
    left, size = abs(x), abs(y)
    isfinite(x) & (size > 0) || return T(NaN)
    left < size && return x
    step = size
    while step <= left / 2
        step *= 2
    end
    while true
        left >= step && (left -= step)
        step > size || break
        step /= 2
    end
    copysign(left, x)
end
@on_gpu function Base.hypot(x::T, y::T) where {T<:_Real32}
    a, b = max(abs(x), abs(y)), min(abs(x), abs(y))
    (a == 0) | isinf(a) && return a
    a * sqrt(1 + (b / a) * (b / a))
end
@in_singles function Base.cbrt(x::T) where {T<:_Real32}
    a = abs(x)
    (a == 0) | !isfinite(x) && return x
    root = _taken(Builtin{:pow}()(a, T(1 / 3)))
    copysign(root - (root * root * root - a) / (3 * root * root), x)
end
@in_singles function Base.:^(x::T, y::T) where {T<:_Real32}
    (y == 0) | (x == 1) && return one(T)
    (x != x) | (y != y) && return x + y
    x == 0 && return y > 0 ? zero(T) : T(Inf)
    # Beside 1 a large exponent shows the error of WGSL's logarithm.
    T(0.7) < x < T(1.4) && return exp(y * _log_beside_one(x - 1))
    x > 0 && return Builtin{:pow}()(x, y)
    whole = floor(y)
    whole == y || threw()
    size = Builtin{:pow}()(-x, y)
    2 * floor(whole / 2) == whole ? size : -size
end
@on_gpu function Base.:^(x::T, n::Int) where {T<:_Real32}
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
    methods::Core.MethodTable
    GPUInference(methods = METHODS) = new(CC.NativeInterpreter(), IdDict{Core.MethodInstance,Core.CodeInstance}(), methods)
end
CC.InferenceParams(i::GPUInference) = CC.InferenceParams(i.native)
# Every call is put in its place: a shader has no stack to hand a record over.
CC.OptimizationParams(::GPUInference) = CC.OptimizationParams(; inline_cost_threshold = 100_000)
CC.get_inference_cache(i::GPUInference) = CC.get_inference_cache(i.native)
# Julia 1.13 keeps what a call costs in 8 bits, and a function that costs more than 3968
# is never put in its place, whatever the parameters say. Here it is, unless it is
# declared `@noinline` or always throws.
@static if VERSION >= v"1.13"
    function CC.inline_cost_model(i::GPUInference, result::CC.InferenceResult, flag::UInt8, code::CC.IRCode)
        cost = @invoke CC.inline_cost_model(i::CC.AbstractInterpreter, result::CC.InferenceResult, flag::UInt8, code::CC.IRCode)
        large = cost == CC.MAX_INLINE_COST && flag != CC.SRC_FLAG_DECLARED_NOINLINE &&
            result.linfo.def isa Method && CC.widenconst(result.result) !== Union{}
        large ? CC.MIN_INLINE_COST : cost
    end
end
@static if VERSION < v"1.11"
    CC.get_world_counter(i::GPUInference) = i.native.world
    CC.code_cache(i::GPUInference) = CC.WorldView(i, CC.WorldRange(i.native.world))
    CC.get(w::CC.WorldView{GPUInference}, m::Core.MethodInstance, d) = get(w.cache.instances, m, d)
    CC.getindex(w::CC.WorldView{GPUInference}, m::Core.MethodInstance) = w.cache.instances[m]
    CC.haskey(w::CC.WorldView{GPUInference}, m::Core.MethodInstance) = haskey(w.cache.instances, m)
    CC.setindex!(w::CC.WorldView{GPUInference}, c::Core.CodeInstance, m::Core.MethodInstance) = (w.cache.instances[m] = c)
else
    CC.get_inference_world(i::GPUInference) = i.native.world
    CC.cache_owner(i::GPUInference) = i.methods
end
CC.method_table(i::GPUInference) = CC.OverlayMethodTable(i.native.world, i.methods)
