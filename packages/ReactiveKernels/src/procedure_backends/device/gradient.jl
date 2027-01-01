# A derivative taken where it is called, inside the kernel.

using ..EnzymeCore: Active, Const, Duplicated, ReverseWithPrimal, autodiff, autodiff_deferred

"""
    DeviceGradient(density, data...)

An open call that gives the value of `density(q, data...)` and its gradient in
`q`, taken by Enzyme inside the device form. `density` is ordinary array code
with one number as its value, or a kernel (a `KernelSpec`, a `KernelCallee` or a
prepared one) with `q` as its first input and one number wanted; its bound data are shared by all slots. Load Enzyme to
run it.

A density with more arguments is called with them, `slope(q, step, control)`. `q`
is the first. The others are numbers, arrays, and tuples or named tuples of them,
one per slot or [`Shared`](@ref), and the derivative takes them as constants. They
stand before `data`, and the density cannot write them. A value that holds no array
of the slot, such as a kernel, can be one of them too.

`data` are arrays that all slots share, constants as well. Give every array the
density reads in one of these two ways. An array of an arena that the density
closed over would be wrong: its memory is that of the values that carry
derivatives, and Enzyme would be told that it carries none.

The method needs storage for derivatives, the `shadows` of a
[`DeviceMethod`](@ref), which [`prepare_device`](@ref) sets aside. Without it the
call is a failure of its slot.

A density that passes an array to a derivative rule runs on the CPU with ordinary
Julia arrays and allocates at every call. If the density could write to its inputs,
it gets copies. In that case, if a function also holds memory that reaches the
density through a captured variable or a global, the call fails before the
density runs. `launch!` refuses to compile a gradient for a device if the density
uses any derivative rule, including one that takes only numbers.

The method copies each ordinary `Array` input separately. If the density uses such a
rule, a call is refused before its first step where two inputs that can reach the
gradient share memory, or one of them and an array that the density holds or names.
Pass constants that share memory as `Shared`, or a separate `copy`. The array that the
derivative is taken in always needs its own memory. Without a rule, the same array given
as two inputs is two distinct arrays for the density.

In every other density the arguments and what elementwise expressions make of them
are computed where they are read, not stored, and the gradient allocates nothing.
Such an array cannot be written; `copy(2 .* q)` can. For arrays that are stored,
a matrix product among them, Enzyme saves numbers in memory it allocates, which is
slow on a GPU. `@allocated` does not count that memory.
"""
struct DeviceGradient{F,A<:Tuple}
    density::F
    data::A
end
DeviceGradient(density, data...) = DeviceGradient(density, data)
within(x::DeviceGradient) = (x.density,)
takes_derivative(x) = _first_within(y -> y isa DeviceGradient ? true : nothing, x) !== nothing

# The arena of the derivatives: the same places in the other buffers, with its
# own counters beside those of the values.
@inline function _shadow(a::Arena{B,<:OwnCounters}) where {B<:Tuple}
    n = a.counters.n
    counters = _beside(a.counters, a.counters.at + sizeof(Int) * n)
    for k in 1:n
        _number!(counters.at, k, _count(a, k))
    end
    Arena(a.shadows, counters, a.slot, a.slots, a.shadows)
end
# An array of the arena as a constant: where its entries are, without the arena.
# They are in the memory of the values that carry derivatives. That is right
# because nothing writes them while the density runs: the density gets an
# `Unstored` array, and what it makes is in the storage after them.
struct Constant{T,N,B<:AbstractVector{T},S} <: AbstractArray{T,N}
    buffer::B
    slot::Int
    slots::S
    before::Int
    dims::NTuple{N,Int}
end
Base.size(a::Constant) = a.dims
Base.IndexStyle(::Type{<:Constant}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(a::Constant, i::Int) = _get(a, i)
@inline _get(a::Constant, i::Int) = _get(a.buffer, _flat(a.before + i, a.slot, a.slots))

# The same of a list, in its two arrays.
struct _HeldList{E,P}
    entries::E
    ends::P
    before::Int
    count::Int
end

# Whether a value of the type `T` holds an arena or an array in one: `true`, `false`, or
# code that looks for it, where the type does not say so. Through a value that is neither
# an array nor a tuple a derivative would not see what the density stores in that arena.
const _OfASlot = Union{Arena,DeviceArray}
# What holds no value of a call. The graph of a kernel is large and has no types.
const _HoldsNone = Union{Type,Module,Method,Expr,Symbol,AbstractString,AbstractChar,_PlainNumber,Nothing,Missing,Procedures.Procedure,KernelSpec,Graph,Plan}
# The fields of a value that can hold one: of a function or a kernel, what it has read from
# around it and what it was given.
_fields_of_a_call(@nospecialize(T)) = T <: _KernelSource ? (:captures,) : T <: PreparedKernel ? (:constants, :callables) :
    T <: ADDerivativeKernel ? (:call, :external_values) : T <: Procedures.Callee ? _tuple(n for n in fieldnames(T) if _field_of_a_callee(n)) : fieldnames(T)
# By `===`: a package that defines `==` of a `Symbol` and its own type would discard this code (test_symbol_invalidation.jl).
_field_of_a_callee(name) = name === :f || name === :callee || name === :prepared || name === :bound
function _of_a_slot(@nospecialize(T), code, inside = ())
    # Also `Union{}`, the entries of an empty array, which is a type of everything.
    T <: _HoldsNone && return false
    T <: _OfASlot && return true
    # Of a small union, as `Union{Missing,Float32}`, each type can say so.
    T isa Union && all(U -> _of_a_slot(U, code, inside) === false, Base.uniontypes(T)) && return false
    later = :(_look_later!(open, $code))
    isconcretetype(T) && !(T in inside) && length(inside) < 8 || return later
    held = _parts_of_a_slot(T, code, (inside..., T))
    # A mutable value can hold itself, on whatever way. In `open` each is looked at once.
    held isa Bool || isempty(inside) || !ismutabletype(T) ? held : later
end
function _parts_of_a_slot(@nospecialize(T), code, inside)
    if _on_heap(T)
        held = _of_a_slot(eltype(T), code, inside)
        return held isa Bool ? held : :(_look_at_entries!(open, $code))
    end
    isstructtype(T) || return false
    looks = Any[]
    for name in _fields_of_a_call(T)
        field = name isa Symbol ? QuoteNode(name) : name
        held = _of_a_slot(fieldtype(T, name), :(getfield($code, $field)), inside)
        held === true && return true
        held === false || push!(looks, :(isdefined($code, $field) && $held))
    end
    isempty(looks) ? false : foldr((a, b) -> :($a || $b), looks)
end
# `open` keeps all values that were looked at or still are to be, so that no address in
# `seen` can be another value's later. A list, for a long chain would end the stack.
function _holds_one_of_a_slot(x)
    seen, open, k = Set{Ptr{Cvoid}}(), Any[x], 0
    while k < length(open)
        value = open[k += 1]
        address = _address(value)
        address in seen && continue
        push!(seen, address)
        _holds_one_here(value, open) && return true
    end
    false
end
_address(@nospecialize(x)) = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x)
@generated _holds_one_here(x, open) = _of_a_slot(x, :x)
# Numbers first: that test alone is quick, and a list without a type often has many.
@noinline _look_later!(open, @nospecialize(x)) = (x isa _PlainNumber || x isa _HoldsNone || push!(open, x); false)
_look_at_entries!(open, x) = (foreach(k -> isassigned(x, k) && _look_later!(open, x[k]), eachindex(x)); false)
@generated function _without_one_of_a_slot(x)
    held = _of_a_slot(x, :x)
    Expr(:block, Expr(:meta, :inline), held === false ? :x : held === true ? :(_held_in_another(x)) : :(_holds_one_of_a_slot(x) ? _held_in_another(x) : x))
end
# With arrays of Julia's own, which a processor then runs the method with, it does.
@noinline _held_in_another(x) = _needs_julias(string("an argument of a derivative, or of a kernel that asks for the type of an array, is a `", nameof(typeof(x)),
    "` that holds an array of the method, and not that array itself, or a tuple or named tuple of it"))
# A number can hold an array that its type does not name, as one of `struct Open <: Real; c::Any; end`
# does. In a result it would stay in the slot's storage, which the next item overwrites. The types of
# other numbers say that they hold none, and nothing is looked at. An entry can also be `missing`, or
# of any type that does not say it. Entries that are arrays by their type are delivered as such, and
# what decides is the entries of those.
# A generated function calls only what stands before it: it does not see later methods where Julia reads
# the package without a compiled image.
_is_array_by_type(@nospecialize(T)) = T <: AbstractArray && isconcretetype(T)
@inline _holds_no_array(value) = value
@generated function _holds_no_array(value::Union{Number,AbstractArray})
    T = value <: Number ? value : eltype(value)
    while _is_array_by_type(T); T = eltype(T); end
    held = _of_a_slot(T, :value)
    Expr(:block, Expr(:meta, :inline), held === false || held === true && !(T <: Number) ? :value : :(_look_into_result(value)))
end
@noinline _look_into_result(x::Number) = _look_at_result(x)
@noinline function _look_into_result(a::AbstractArray)
    look = _is_array_by_type(eltype(a)) ? _look_into_result : _look_at_result
    _reserved(a) || foreach(k -> look(_read(a, k)), 1:length(a))
    a
end
@noinline _look_at_result(x) = _holds_one_of_a_slot(x) ?
    _needs_julias(string("a result is a `", nameof(typeof(x)), "` that holds an array of an item's storage")) : x
@inline _constant(arena, x::_PlainNumber) = x
@inline _constant(arena, a::ArenaArray{T}) where {T} = Constant(_buffer(T, a.arena.buffers), a.arena.slot, a.arena.slots, a.before, a.dims)
@inline _constant(arena, a::SharedArray) = a.array
@inline _constant(arena, r::Row) = _constant(arena, copy(r))
@inline _constant(arena, l::ArrayList) = _HeldList(_constant(arena, l.entries), _constant(arena, l.ends), l.before, length(l))
@inline _constant(arena, x::Several) = _entries(_constant, arena, x)
# A wrapper of an array of the slot, a view of a transposed one among them, is stored.
@generated function _constant(arena, x)
    held = _of_a_slot(x, :x)
    code = held === false ? :x : held === true && x <: AbstractArray ? :(_stored_constant(arena, _stored_in(arena, x))) :
        :(_without_one_of_a_slot(x))
    Expr(:block, Expr(:meta, :inline), code)
end
@inline _stored_constant(arena, x::Union{ArenaArray,ArrayList}) = _constant(arena, x)
# An array of records.
@inline _stored_constant(arena, x) = _held_in_another(x)
# Inside the derivative the constants get the arena of `q`: what the density makes
# from them and the parameters carries derivatives.
@inline _given(arena, x) = x
@inline _given(arena, x::AbstractArray) = unstored(SharedArray(arena, x))
@inline _given(arena, x::AbstractRange) = x
@inline _given(arena, l::_HeldList) = ArrayList(_given(arena, l.entries), _given(arena, l.ends), l.before, l.count)
@inline _given(arena, x::Several) = _entries((a, y) -> _given(a, y), arena, x)
@inline function _with_data(density::F, q::ArenaArray{T}, constants, data...) where {F,T}
    arena = _keeping(q.arena)
    @inline called(arena, density, Unstored{T}(arena, q.dims, q), _given(arena, constants)..., _given(arena, data)...)
end
moved(to, c::DeviceGradient) = DeviceGradient(moved(to, c.density), moved(to, c.data))
# The derivative is written beside the values of `q`, so `q` is the slot's own.
@inline (c::DeviceGradient)(q::Union{SharedArray,Row}, constants::Vararg{Any,N}) where {N} = c(copy(q), constants...)
# In a kernel for another device the derivative is compiled with the kernel. On
# the CPU that form looks its code up at every call, which allocates.
@inline _autodiff(::Array) = autodiff
@inline _autodiff(::AbstractArray) = autodiff_deferred
@inline function (c::DeviceGradient)(q::ArenaArray{T}, constants::Vararg{Any,N}) where {T,N}
    arena = q.arena
    g = allocate(arena, T, q.dims)
    # Without storage for the derivatives this is a failure, not a wrong gradient.
    map(length, arena.shadows) == map(length, arena.buffers) || fail!(arena, OUT_OF_STORAGE)
    top = mark(arena)
    held = _constant(arena, constants)
    status(arena) == 0 || return (zero(T), g)
    dq = ArenaArray{T}(_shadow(arena), q.before, q.dims)
    _, value = _autodiff(first(arena.buffers))(ReverseWithPrimal, Const(_with_data), Active, Const(c.density), Duplicated(q, dq), Const(held), map(Const, c.data)...)
    # The density's own arrays are done with, and their derivatives are zero again.
    compact(arena, top, ())
    for i in 1:length(q)
        _write!(g, _read(dq, i), i)
        _write!(dq, zero(T), i)
    end
    (value, g)
end
