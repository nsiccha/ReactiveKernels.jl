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

The arguments of the density and what elementwise expressions make of them are
computed where they are read, not stored, and the gradient allocates nothing.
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
@inline function _shadow(a::Arena{B,C}) where {B<:Tuple,C<:OwnCounters}
    n = a.counters.n
    counters = C(a.counters.at + sizeof(Int) * n, n)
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

@inline _constant(x::Number) = x
@inline _constant(a::ArenaArray{T}) where {T} = Constant(_buffer(T, a.arena.buffers), a.arena.slot, a.arena.slots, a.before, a.dims)
@inline _constant(a::SharedArray) = a.array
@inline _constant(a::Wrapped) = _constant(_stored_in(_arena(a), a))
@inline _constant(x::Several) = _entries((_, y) -> _constant(y), nothing, x)
@inline _constant(x::AbstractArray) = x
@generated _constant(x) = isempty(_arrays(x, :x)) ? :x : :(throw(ProcedureError("a constant of a derivative inside a method is a ",
    $(string(nameof(x))), " that holds an array of the method; pass that array itself, or a tuple or named tuple of it")))
# Inside the derivative the constants get the arena of `q`: what the density makes
# from them and the parameters carries derivatives.
@inline _given(arena, x) = x
@inline _given(arena, x::AbstractArray) = unstored(SharedArray(arena, x))
@inline _given(arena, x::Several) = _entries((a, y) -> _given(a, y), arena, x)
@inline _with_data(density::F, q, constants, data...) where {F} =
    @inline called(q.arena, density, unstored(q), _given(q.arena, constants)..., _given(q.arena, data)...)
moved(to, c::DeviceGradient) = DeviceGradient(moved(to, c.density), moved(to, c.data))
# The derivative is written beside the values of `q`, so `q` is the slot's own.
@inline (c::DeviceGradient)(q::SharedArray, constants::Vararg{Any,N}) where {N} = c(copy(q), constants...)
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
    held = _constant(constants)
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
