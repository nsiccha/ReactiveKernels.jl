# A derivative taken where it is called, inside the kernel.

using ..EnzymeCore: Active, Const, Duplicated, ReverseWithPrimal, autodiff, autodiff_deferred

"""
    DeviceGradient(density, data...)

An open call that gives the value of `density(q, data...)` and its gradient in
`q`, taken by Enzyme inside the device form. `density` is ordinary array code
with one number as its value, or a kernel (a `KernelSpec`, a `KernelCallee` or a
prepared one) with `q` as its first input and one number wanted; its bound data are shared by all slots. Load Enzyme to
run it.

A kernel with more inputs is called with them, `slope(q, step, label)`. `q` is
the first, and the others are numbers, which the derivative takes as constants.

`data` are arrays that all slots share, and the derivative takes them as
constants. Give every array the density reads this way. An array of an arena
that the density closed over would be wrong: its memory is that of the values
that carry derivatives, and Enzyme would be told that it carries none.

The method needs storage for derivatives, the `shadows` of a
[`DeviceMethod`](@ref). Without it the call is a failure of its slot.

The arguments of the density and what elementwise expressions make of them are
computed where they are read, not stored, and the gradient allocates nothing.
Such an array cannot be written; `copy(2 .* q)` can. For arrays that are stored,
Enzyme saves numbers in memory it allocates, which is slow on a GPU.
"""
struct DeviceGradient{F,A<:Tuple}
    density::F
    data::A
end
DeviceGradient(density, data...) = DeviceGradient(density, data)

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
# The shared arrays get the arena of `q` inside the derivative: what the density
# makes from data and parameters carries derivatives.
@inline _with_data(density::F, q, numbers, data...) where {F} =
    @inline called(q.arena, density, unstored(q), numbers..., map(d -> unstored(SharedArray(q.arena, d)), data)...)
moved(to, c::DeviceGradient) = DeviceGradient(moved(to, c.density), moved(to, c.data))
# In a kernel for another device the derivative is compiled with the kernel. On
# the CPU that form looks its code up at every call, which allocates.
@inline _autodiff(::Array) = autodiff
@inline _autodiff(::AbstractArray) = autodiff_deferred
@inline function (c::DeviceGradient)(q::ArenaArray{T}, numbers::Vararg{Number}) where {T}
    arena = q.arena
    g = allocate(arena, T, q.dims)
    # Without storage for the derivatives this is a failure, not a wrong gradient.
    map(length, arena.shadows) == map(length, arena.buffers) || fail!(arena, OUT_OF_STORAGE)
    top = mark(arena)
    status(arena) == 0 || return (zero(T), g)
    dq = ArenaArray{T}(_shadow(arena), q.before, q.dims)
    _, value = _autodiff(first(arena.buffers))(ReverseWithPrimal, Const(_with_data), Active, Const(c.density), Duplicated(q, dq), Const(numbers), map(Const, c.data)...)
    # The density's own arrays are done with, and their derivatives are zero again.
    compact(arena, top, ())
    for i in 1:length(q)
        _write!(g, _read(dq, i), i)
        _write!(dq, zero(T), i)
    end
    (value, g)
end
