# The code of one item in 32 and in 64 bits at once: the statements the shader is
# printed from, as Julia code over numbers that hold both. The 32 bits are what a
# device computes, and choose the way at every branch. The 64 bits go along.

"""
    Twin

A number in 32 and in 64 bits. `step` is the step of the item at which most of its
digits were lost, 0 if it has nearly all of them, and `lost` the relative error after
that step over the one before it.
"""
struct Twin
    low::Float32
    high::Float64
    step::Int32
    lost::Float32
end
Twin(low::Float32, high::Float64) = Twin(low, high, Int32(0), 1.0f0)
Twin(x::Real) = Twin(_flushed(Float32(x)), Float64(x))

# What the steps of all items did so far: for each step its largest errors, the
# items where they arose, and the error of its operands there.
mutable struct Ledger
    relative::Vector{Float64}
    before::Vector{Float64}
    relative_item::Vector{Int}
    absolute::Vector{Float64}
    absolute_item::Vector{Int}
    # The item that runs, and the first step of it that 64 bits answer otherwise.
    item::Int
    parted::Int
end
Ledger(n::Int) = Ledger(zeros(n), zeros(n), zeros(Int, n), zeros(n), zeros(Int, n), 0, 0)

# Half of the last digit of 32 bits.
const ROUNDING = 2.0^-24
const SMALLEST = Float64(floatmin(Float32))
# Devices take a number below the smallest normal one for 0.
_flushed(x::Float32) = abs(x) < floatmin(Float32) ? copysign(0.0f0, x) : x
_difference(low::Real, high::Real) = low == high || isnan(low) && isnan(high) ? 0.0 : (d = abs(Float64(low) - Float64(high)); isnan(d) ? Inf : d)
_relative(low::Real, high::Real, smallest = SMALLEST) =
    (d = _difference(low, high); d == 0 ? 0.0 : isfinite(high) ? d / max(abs(Float64(high)), smallest) : Inf)
_relative(x::Twin) = _relative(x.low, x.high)

# One operation as a device does it. Its own `exp` and `x^y` are powers of 2, whose
# exponent is rounded: that loses more digits the larger it is.
_low(f::F, x::Vararg{Float32,N}) where {F,N} = f(x...)
_low(::typeof(exp), x::Float32) = exp2(x * 1.442695f0)
_low(::typeof(^), x::Float32, y::Float32) = x < 0 ? NaN32 : exp2(y * log2(x))
_low(::typeof(log), x::Float32) = x < 0 ? NaN32 : log(x)
_low(::typeof(log2), x::Float32) = x < 0 ? NaN32 : log2(x)
_low(::typeof(sqrt), x::Float32) = x < 0 ? NaN32 : sqrt(x)
_low(::typeof(muladd), x::Float32, y::Float32, z::Float32) = x * y + z
_high(f::F, x::Vararg{Float64,N}) where {F,N} = f(x...)
_high(::typeof(^), x::Float64, y::Float64) = x < 0 ? NaN : x^y
_high(::typeof(log), x::Float64) = x < 0 ? NaN : log(x)
_high(::typeof(log2), x::Float64) = x < 0 ? NaN : log2(x)
_high(::typeof(sqrt), x::Float64) = x < 0 ? NaN : sqrt(x)

@noinline function step!(l::Ledger, k::Int, f::F, a::Vararg{Twin,N}) where {F,N}
    lows, highs = map(x -> x.low, a), map(x -> x.high, a)
    low, high = _flushed(_low(f, lows...)), _high(f, highs...)
    relative, absolute = _relative(low, high), _difference(low, high)
    before = max(ROUNDING, map(_relative, a)...)
    if relative > l.relative[k]
        l.relative[k], l.before[k], l.relative_item[k] = relative, before, l.item
    end
    if absolute > l.absolute[k]
        l.absolute[k], l.absolute_item[k] = absolute, l.item
    end
    relative <= 4 * ROUNDING && return Twin(low, high)
    # The operand whose error does the most to this value.
    worst, most = 1, -1.0
    for i in 1:N
        d = _difference(_high(f, Base.setindex(highs, Float64(lows[i]), i)...), high)
        d > most && ((worst, most) = (i, d))
    end
    # An error as large as the number itself has left no digits to lose.
    lost = min(relative, 1.0) / min(before, 1.0)
    lost >= a[worst].lost ? Twin(low, high, Int32(k), Float32(lost)) : Twin(low, high, a[worst].step, a[worst].lost)
end

# A question about numbers is answered by those of 32 bits.
@inline function asked!(l::Ledger, k::Int, f::F, a::Vararg{Twin,N}) where {F,N}
    answer = f(map(x -> x.low, a)...)::Bool
    answer == f(map(x -> x.high, a)...) || _part!(l, k)
    answer
end
_part!(l::Ledger, k) = (l.parted == 0 && (l.parted = k); nothing)
# A whole number of one that is not, as WGSL makes it: cut off, and kept in range.
_whole(::Type{T}, x) where {T} = isnan(x) ? zero(T) : x <= typemin(T) ? typemin(T) : x >= typemax(T) ? typemax(T) : unsafe_trunc(T, x)
@inline function whole!(l::Ledger, k::Int, ::Type{T}, x::Twin) where {T}
    n = _whole(T, x.low)
    n == _whole(T, x.high) || _part!(l, k)
    n
end
_negative(x::Twin) = Twin(-x.low, -x.high, x.step, x.lost)
_negative(x) = -x
_size_of(x::Twin) = Twin(abs(x.low), abs(x.high), x.step, x.lost)
_size_of(x) = abs(x)
_bits(::Type{Twin}, x::Union{Int32,UInt32}) = Twin(reinterpret(Float32, x))
_bits(::Type{Twin}, x::Twin) = x
_bits(::Type{T}, x::Twin) where {T} = reinterpret(T, x.low)
_bits(::Type{T}, x) where {T} = x % T
_number_of(::Type{T}, x::Union{Bool,Int32,UInt32}) where {T} = x % T
_number_of(::Type{Twin}, x::Union{Bool,Int32,UInt32}) = Twin(x)
_number_of(::Type{Twin}, x::Twin) = x

const _TWINS = Dict{Symbol,Type}(:f32 => Twin, :i32 => Int32, :u32 => UInt32, :bool => Bool)
const _FUNCTIONS = Dict{Symbol,Any}(:+ => +, :- => -, :* => *, :/ => /, :exp => exp, :exp2 => exp2, :log => log, :log2 => log2, :pow => ^,
    :sqrt => sqrt, :floor => floor, :ceil => ceil, :trunc => trunc, :round => round, :fma => muladd)
const _WHOLE = Dict{Symbol,Any}(:+ => +, :- => -, :* => *, :/ => div, :% => rem, :& => &, :| => |, :^ => xor, :~ => ~,
    :shl_int => <<, :lshr_int => >>>, :ashr_int => >>, :countTrailingZeros => trailing_zeros,
    :countLeadingZeros => leading_zeros)
const _QUESTIONS = Dict{Symbol,Any}(:< => <, :<= => <=, :(==) => ==, :!= => !=, :is_nan => isnan, :is_inf => isinf)

# Writes Julia code where `Printer` writes that of WGSL. `steps` holds, for each
# step, the variable that it works on and the operation.
struct TwinPrinter
    types::Printer
    steps::Vector{Tuple{Symbol,Any}}
end
_step!(p::TwinPrinter, target, x) = (push!(p.steps, (target, x)); length(p.steps))
# A call by the names of the functions and types in it.
_called(parts...) = Expr(:call, map(x -> x isa Union{Function,Type} ? GlobalRef(parentmodule(x), nameof(x)) : x, parts)...)
function _twin(p::TwinPrinter, target, x::Number, type)
    type = something(type, _scalar(typeof(x)))
    type === :f32 && return Twin(x)
    type === :bool && return x != 0
    # The largest and smallest whole number stand for no bound at all.
    type === :i32 && return x === typemax(Int) ? typemax(Int32) : x === typemin(Int) ? typemin(Int32) : Int32(x)
    UInt32(x)
end
_twin(p::TwinPrinter, target, x::Symbol, type) = x
function _twin(p::TwinPrinter, target, x::Expr, type)
    op, a = x.args[1], x.args[2:end]
    code(y, t = nothing) = _twin(p, target, y, t)
    entry_of(region, class, at) = Expr(:ref, Symbol(region, "_", class), _called(+, code(at), 1))
    if op === :load
        (region, class, bool), at = a
        return bool ? _called(!=, entry_of(region, class, at), 0) : entry_of(region, class, at)
    elseif op === :store
        (region, class, bool), at, value = a
        return Expr(:(=), entry_of(region, class, at), code(value, bool ? :bool : class))
    elseif op === :counter
        return Expr(:ref, :counters, code(a[1]))
    elseif op === :set_counter
        return Expr(:(=), Expr(:ref, :counters, code(a[1])), code(a[2], :i32))
    elseif op === :to
        from = a[2] isa Number ? nothing : _type(p.types, a[2])
        from === nothing && return code(a[2], a[1])
        from === :f32 && a[1] !== :f32 && return _called(whole!, :ledger, _step!(p, target, x), _TWINS[a[1]], code(a[2]))
        a[1] === :bool && return _called(!=, _called(&, code(a[2]), 1), 0)
        return _called(_number_of, _TWINS[a[1]], code(a[2]))
    elseif op === :bits
        return _called(_bits, _TWINS[a[1]], code(a[2]))
    elseif op === :select
        t = something(type, _type(p.types, a[1] isa Number ? a[2] : a[1]))
        return _called(ifelse, code(a[3]), code(a[2], t), code(a[1], t))
    elseif op in (:&&, :||)
        return _called(op === :&& ? (&) : (|), code(a[1], :bool), code(a[2], :bool))
    elseif op === :!
        return _called(!, code(a[1], :bool))
    end
    k = findfirst(y -> !(y isa Number), a)
    # A question's answer says nothing of the type of what it is about.
    t = k !== nothing ? _type(p.types, a[k]) : haskey(_QUESTIONS, op) ? _scalar(typeof(a[1])) : something(type, _scalar(typeof(a[1])))
    values = Any[code(y, op in (:shl_int, :lshr_int, :ashr_int) && j == 2 ? nothing : t) for (j, y) in enumerate(a)]
    op === :neg && return _called(_negative, values...)
    op === :abs && return _called(_size_of, values...)
    op === :kept && return only(values)
    if haskey(_QUESTIONS, op)
        return t === :f32 ? _called(asked!, :ledger, _step!(p, target, x), _QUESTIONS[op], values...) : _called(_QUESTIONS[op], values...)
    elseif t === :f32 && haskey(_FUNCTIONS, op)
        return _called(step!, :ledger, _step!(p, target, x), _FUNCTIONS[op], values...)
    elseif haskey(_WHOLE, op)
        value = _called(_WHOLE[op], values...)
        return op in (:countTrailingZeros, :countLeadingZeros) ? _called(rem, value, _TWINS[t]) : value
    end
    _refuse("the operation `", op, "`, in the check of a kernel's 32 bits")
end
function _twins!(p::TwinPrinter, out, code)
    for s in code
        if s isa Assign
            value = _twin(p, s.target, s.value, s.target === nothing ? nothing : p.types.types[s.target])
            push!(out, s.target === nothing ? value : Expr(:(=), s.target, value))
        elseif s isa If
            push!(out, Expr(:if, _twin(p, nothing, s.condition, :bool), _twins!(p, Expr(:block), s.yes), _twins!(p, Expr(:block), s.no)))
        elseif s isa Loop
            push!(out, Expr(:while, true, _twins!(p, Expr(:block), s.body)))
        else
            push!(out, s isa Leave ? Expr(:break) : s isa Repeat ? Expr(:continue) : s isa Go ? Expr(:(=), :go, Int32(s.to)) :
                Expr(:return, _twin(p, nothing, s.value, :i32)))
        end
    end
    out
end
_twins!(p::TwinPrinter, out::Expr, code) = (_twins!(p, out.args, code); out)

# The item as a function of the ledger, the shader's single numbers by class, its
# buffers and its counters. A variable of WGSL begins as 0.
function twin_function(item::Item, uniforms)
    p = TwinPrinter(Printer(IOBuffer(), copy(item.types)), Tuple{Symbol,Any}[])
    p.types.types[:go] = :i32
    body = _twins!(p, Any[], structured(item))
    targets = Set{Symbol}((:go,))
    foreach(b -> foreach(s -> s.target === nothing || push!(targets, s.target), b.code), item.blocks)
    start = Any[Expr(:(=), n, p.types.types[n] === :f32 ? Twin(0) : zero(_TWINS[p.types.types[n]])) for n in sort!(collect(targets); by = string)]
    place = Dict(:f32 => 0, :i32 => 0, :u32 => 0)
    for n in uniforms
        class = item.types[n]
        push!(start, Expr(:(=), n, Expr(:ref, Symbol("uniforms_", class), place[class] += 1)))
    end
    push!(start, Expr(:(=), :slot, Int32(1)))
    arguments = Expr(:tuple, :ledger, :uniforms_f32, :uniforms_i32, :uniforms_u32, (Symbol(r, "_", c) for (r, c) in _REGIONS)..., :counters)
    ProceduresDevice.compiled(Expr(:function, arguments, Expr(:block, start..., body...))), p.steps
end
