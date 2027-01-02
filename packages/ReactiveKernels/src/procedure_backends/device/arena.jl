# Arrays without a heap: the values of ordinary array code, in storage that was
# there before the code runs. The same generated function then allocates
# nothing, and it is the body of a GPU kernel.
#
# An `Arena` is one slot's share of a few flat vectors, one per element type,
# and the slot's own few counters. It is plain bits when those vectors are (as
# a GPU kernel sees them). A new array takes the next free entries; nothing is
# freed one by one, and a loop gives back at the end of each pass what the
# pass made and no name still holds (`compact`).
#
# Nothing throws. The first failure is recorded as the slot's status, a read
# out of range gives zero and a write out of range does nothing, so the code
# runs on to where the status is looked at.

import LinearAlgebra

"""
    OneSlot()

The number of slots of a method that runs for one item. It is known when the
code is compiled, so an array's entries are neighbours in memory and a loop over
them uses the processor's vector instructions.
"""
struct OneSlot end
# The slots of a method that a processor runs one after another. Each uses the storage that
# the one before had, laid out as for one item, and has the room that it has on a GPU.
struct InTurn
    slots::Int
end
@inline _times(n::Int, slots::Int) = n * slots
@inline _times(n::Int, ::OneSlot) = n
@inline _times(n::Int, s::InTurn) = n * s.slots

"""
    Arena

One slot's storage while it runs: its share of the flat vectors of a
[`DeviceMethod`](@ref), how much of it is in use, and the slot's
[`status`](@ref). [`run_slot!`](@ref) makes it.
"""
struct Arena{B<:Tuple,C,S<:Union{Int,OneSlot,InTurn}}
    buffers::B
    # Per slot: the status, then the entries in use of each buffer.
    counters::C
    slot::Int
    slots::S
    # The derivatives of the entries of `buffers`, all zero between two uses, or
    # vectors without entries when the method takes no derivative inside.
    shadows::B
end
Arena(buffers::Tuple, counters, slot::Int, slots) = Arena(buffers, counters, slot, slots, map(_nothing_in, buffers))
_nothing_in(b::AbstractVector) = similar(b, 0)

# Entry `i` of a slot. Neighbouring slots hold the same entry side by side:
# that is the order in which the threads of a GPU read together.
@inline _flat(a::Arena, i::Int) = _flat(i, a.slot, a.slots)
@inline _flat(i::Int, slot::Int, slots::Int) = (i - 1) * slots + slot
@inline _flat(i::Int, ::Int, ::Union{OneSlot,InTurn}) = i
const SingleArena = Arena{<:Tuple,<:Any,<:Union{OneSlot,InTurn}}

# -5 to -7 belong to `mapped.jl`.
const OUT_OF_STORAGE, OUT_OF_RANGE, WRONG_SHAPE, EMPTY, UNORDERED = -1, -2, -3, -4, -8
# An item that a thrown error ended, on a device and in a shader. No status has it.
const THREW = -9

"""
    status(arena::Arena) -> Int

0, or what went wrong first in an array operation of this slot: -1 when the
storage ran out, -2 for an index out of range, -3 for shapes that do not fit
together, -4 for a reduction of nothing that has no value, -8 for a quantile of
entries of which one is NaN.
"""
function status end

# A slot's own few counters, in memory only this slot sees. In memory shared by
# the slots, a GPU waits for each of them. `Watched` ones also keep the largest
# value each has had, for `storage_needed`: `n` counters, `n` more for a
# derivative, and the largest values after both.
# The pointer's type is a parameter for Enzyme, which looks through the arguments of a
# gradient at each call: Julia infers that walk only for types that it finds in the type of
# the argument, and looks up the others while it runs, which allocates.
# `Kept` are those of a density whose gradient is taken (`_keeping`).
# `failed` is where a failure is also written, for a function that catches an error after
# the counters are gone (`_run_apart!`), or `nothing`.
struct OwnCounters{Watched,P<:Ptr{Int},Kept,F<:Union{Nothing,Ptr{Int}}}
    at::P
    n::Int
    failed::F
end
OwnCounters{Watched}(at::P, n::Int, failed::F = nothing) where {Watched,P<:Ptr{Int},F} = OwnCounters{Watched,P,false,F}(at, n, failed)
# The same for a derivative, which needs one type for both: a failure there stays there.
@inline _beside(c::OwnCounters{W,P,K,Nothing}, at) where {W,P,K} = OwnCounters{W,P,K,Nothing}(at, c.n, nothing)
@inline _beside(c::OwnCounters{W,P,K,F}, at) where {W,P,K,F<:Ptr{Int}} = OwnCounters{W,P,K,F}(at, c.n, at)
@inline _tell!(counters, code::Int) = nothing
@inline _tell!(c::OwnCounters{<:Any,<:Any,<:Any,<:Ptr{Int}}, code::Int) = _number!(c.failed, 1, code)
_own_numbers(n::Int) = 4n
# With the alignment said: `unsafe_load` promises none, and a GPU then reads a
# number byte by byte.
@inline _number(at::Ptr{Int}, k::Int) = Core.Intrinsics.pointerref(at, k, 8)
@inline _number!(at::Ptr{Int}, k::Int, n::Int) = (Core.Intrinsics.pointerset(at, n, k, 8); nothing)
@inline _count(a::Arena, k::Int) = _number(a.counters.at, k)
@inline function _count!(a::Arena{B,<:OwnCounters{Watched}}, k::Int, n::Int) where {B<:Tuple,Watched}
    _number!(a.counters.at, k, n)
    if Watched
        most = 2 * a.counters.n + k
        # Not `max`: Enzyme cannot tell that its result is no pointer.
        _number(a.counters.at, most) < n && _number!(a.counters.at, most, n)
    end
    nothing
end

@inline status(a::Arena) = _count(a, 1)

# The slot's first counter holds a negative failure or, on a processor, the
# number of enclosing try bodies with a catch. All arrays of this slot see
# that counter, including those passed to another function. A failure wins:
# running out of storage can itself leave an array with no entries.
const _ProcessorArena = Arena{<:Tuple{Vararg{Array}},<:OwnCounters}
@inline status(a::_ProcessorArena) = min(0, _count(a, 1))
@inline _handlers!(::Arena, change) = nothing
@inline function _handlers!(a::_ProcessorArena, change)
    depth = _count(a, 1)
    depth >= 0 && _count!(a, 1, depth + change)
    nothing
end
@inline _catching(::Arena) = false
@inline _catching(a::_ProcessorArena) = _count(a, 1) > 0
@inline function _bad_index(a, index)
    arena = _arena(a)
    _catching(arena) && Base.throw_boundserror(a, index)
    fail!(arena, OUT_OF_RANGE)
end

@inline function fail!(a::Arena, code::Int)
    status(a) == 0 && (_count!(a, 1, code); _tell!(a.counters, code))
    nothing
end

# The place of the buffer that holds entries of type `T`.
@inline _place(::Type{T}, ::Tuple{AbstractVector{T},Vararg{Any}}, j::Int = 1) where {T} = j
@inline _place(::Type{T}, buffers::Tuple{Any,Vararg{Any}}, j::Int = 1) where {T} = _place(T, Base.tail(buffers), j + 1)
@inline _buffer(::Type{T}, buffers::Tuple{AbstractVector{T},Vararg{Any}}) where {T} = first(buffers)
@inline _buffer(::Type{T}, buffers::Tuple{Any,Vararg{Any}}) where {T} = _buffer(T, Base.tail(buffers))
# How many entries an array of a size has. ReactiveKernelsWGSL's `storage.jl` has its own two for 32 bits.
@inline _entries(dims::Tuple{Vararg{Int}}) = prod(dims; init = 1)
# Whether a slot has room for `n` entries. Multiplied out: a division can throw.
@inline _holds(a::Arena, ::Type{T}, n::Int) where {T} = _times(n, a.slots) <= length(_buffer(T, a.buffers))
@inline used(a::Arena, ::Type{T}) where {T} = _count(a, 1 + _place(T, a.buffers))
@inline _use!(a::Arena, ::Type{T}, n::Int) where {T} =
    _count!(a, 1 + _place(T, a.buffers), n)

"""
    ArenaArray{T,N}

An array in an [`Arena`](@ref): the entries after the first `before` of the
slot's buffer for `T`, in column order.
"""
struct ArenaArray{T,N,A<:Arena} <: AbstractArray{T,N}
    arena::A
    before::Int
    dims::NTuple{N,Int}
end
@inline ArenaArray{T}(arena::A, before::Int, dims::NTuple{N,Int}) where {T,N,A<:Arena} =
    ArenaArray{T,N,A}(arena, before, dims)

"""
    allocate(arena::Arena, T, dims) -> ArenaArray

A new array in the free storage of the slot, its entries not set. Without
enough storage it is an array without entries, and the slot's
[`status`](@ref) says so.
"""
@inline function allocate(arena::Arena, ::Type{T}, dims::NTuple{N,Int}) where {T,N}
    _in_fields(T) && return _allocate_fields(arena, T, dims)
    before, n = used(arena, T), _entries(dims)
    if !_holds(arena, T, before + n)
        fail!(arena, OUT_OF_STORAGE)
        return ArenaArray{T}(arena, 0, map(_ -> 0, dims))
    end
    _use!(arena, T, before + n)
    ArenaArray{T}(arena, before, dims)
end

include("records.jl")
# The arrays that code can write to.
const StoredArray{T,N} = Union{ArenaArray{T,N},RecordArray{T,N}}
const SingleArray{T,N} = ArenaArray{T,N,<:SingleArena}
Base.size(a::StoredArray) = a.dims
Base.IndexStyle(::Type{<:StoredArray}) = IndexLinear()
# An entry whose position is known to be in range. The loops below use these: they
# check sizes once, before the first entry. A check inside a loop can write the
# status, and then a derivative has to save every number the loop reads.
@inline _read(a::ArenaArray{T}, i::Int) where {T} = _get(_buffer(T, a.arena.buffers), _flat(a.arena, a.before + i))
@inline _read(a::AbstractArray, i::Int) = _get(a, i)
@inline _write!(a::ArenaArray{T}, value, i::Int) where {T} =
    _set!(_buffer(T, a.arena.buffers), convert(T, value), _flat(a.arena, a.before + i))

# An array of a GPU is read and written through its pointer. Outside a kernel its
# own `getindex` is an error by type, and Enzyme asks for types there. The
# alignment is said for the reason given at the counters.
@inline _get(a::AbstractArray, i::Int) = @inbounds a[i]
@inline _get(a::DenseArray, i::Int) = _get_at(pointer(a, i), a, i)
@inline _get(a::Array, i::Int) = @inbounds a[i]
@inline _get_at(p, a, i::Int) = @inbounds a[i]
@inline _get_at(p::Core.LLVMPtr{T}, a, i::Int) where {T} = unsafe_load(p, 1, Val(Base.datatype_alignment(T)))
@inline _set!(a::AbstractArray, value, i::Int) = (@inbounds a[i] = value; nothing)
@inline _set!(a::DenseArray, value, i::Int) = _set_at!(pointer(a, i), a, value, i)
@inline _set!(a::Array, value, i::Int) = (@inbounds a[i] = value; nothing)
@inline _set_at!(p, a, value, i::Int) = (@inbounds a[i] = value; nothing)
@inline _set_at!(p::Core.LLVMPtr{T}, a, value, i::Int) where {T} =
    (unsafe_store!(p, value, 1, Val(Base.datatype_alignment(T))); nothing)

Base.@propagate_inbounds function Base.getindex(a::StoredArray{T}, i::Int) where {T}
    @boundscheck 1 <= i <= length(a) || (_bad_index(a, (i,)); return _blank(a.arena, T))
    _read(a, i)
end
Base.@propagate_inbounds function Base.setindex!(a::StoredArray{T}, value, i::Int) where {T}
    @boundscheck 1 <= i <= length(a) || (_bad_index(a, (i,)); return a)
    _write!(a, value, i)
    a
end
# The same in a loop over the places of an array that was made for it. Without storage
# that array has no entries, which its status says, and nothing is written.
Base.@propagate_inbounds write_in!(a, value, at) = (a[at] = value)
@inline write_in!(a::StoredArray, value, at::Int) = (1 <= at <= length(a) && _write!(a, value, at); value)
@inline write_in!(a::StoredArray{T,N}, value, at::CartesianIndex{N}) where {T,N} = write_in!(a, value, _linear(a.dims, Tuple(at)))
# The position of a cartesian index, or 0 out of range in any direction.
@inline _linear(::Tuple{}, ::Tuple{}) = 1
@inline function _linear(dims::Tuple, index::Tuple)
    rest = _linear(Base.tail(dims), Base.tail(index))
    1 <= first(index) <= first(dims) && rest > 0 ? first(index) + first(dims) * (rest - 1) : 0
end
# An invalid cartesian index becomes 0 for the linear access. The handler
# needs the original indices.
Base.@propagate_inbounds function _linear_index(a, index)
    i = _linear(size(a), index)
    @boundscheck i == 0 && _catching(_arena(a)) && Base.throw_boundserror(a, index)
    i
end
Base.@propagate_inbounds Base.getindex(a::StoredArray{T,N}, index::Vararg{Int,N}) where {T,N} = a[_linear_index(a, index)]
Base.@propagate_inbounds Base.setindex!(a::StoredArray{T,N}, value, index::Vararg{Int,N}) where {T,N} =
    a[_linear_index(a, index)] = value
# One index into a vector is both of the above.
Base.@propagate_inbounds Base.getindex(a::StoredArray{T,1}, i::Int) where {T} = invoke(getindex, Tuple{StoredArray{T},Int}, a, i)
Base.@propagate_inbounds Base.setindex!(a::StoredArray{T,1}, value, i::Int) where {T} =
    invoke(setindex!, Tuple{StoredArray{T},Any,Int}, a, value, i)

"""
    SharedArray{T,N}

An array that all slots read and none writes, such as a model's data. It stays
where it is, outside every arena; new arrays made from it are in the slot's.
"""
struct SharedArray{T,N,D<:AbstractArray{T,N},A<:Arena} <: AbstractArray{T,N}
    arena::A
    array::D
end
Base.size(a::SharedArray) = size(a.array)
# So that `Base.mightalias` says what it says of the arrays themselves.
Base.dataids(a::SharedArray) = Base.dataids(a.array)
Base.IndexStyle(::Type{<:SharedArray}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(a::SharedArray{T}, i::Int) where {T}
    @boundscheck 1 <= i <= length(a) || (_bad_index(a, (i,)); return _blank(a.arena, T))
    _get(a.array, i)
end
Base.@propagate_inbounds Base.getindex(a::SharedArray{T,N}, index::Vararg{Int,N}) where {T,N} = a[_linear_index(a, index)]
Base.@propagate_inbounds Base.getindex(a::SharedArray{T,1}, i::Int) where {T} = invoke(getindex, Tuple{SharedArray{T},Int}, a, i)
@inline _read(a::SharedArray, i::Int) = _get(a.array, i)
@inline Base.copy(a::SharedArray{T}) where {T} = store_all!(allocate(a.arena, T, size(a)), a)
@inline Base.similar(a::SharedArray, ::Type{T}, dims::Dims{N}) where {T,N} = _like(a.arena, T, dims)
include("unstored.jl")

# Row belongs to DeviceArray, which the list generators need through DeviceVector.
"""
    Row{T}

One vector of an [`ArrayList`](@ref): `dims` entries of `whole` after the first
`before`. It is read where it stands. `copy` gives an array of its own.
"""
struct Row{T,N,X<:Union{ArenaArray{T,N},SharedArray{T,N}},A<:Arena} <: AbstractArray{T,N}
    arena::A
    whole::X
    before::Int
    dims::NTuple{N,Int}
end

"""
    Within{T,N}

A view, a reshaped array or `x'` that stands inside another one, as the view in
`reshape(view(x, 1:4), 2, 2)`. As a type of its own, it lets the outer one be of an array
in the arena at any depth: types that name each depth take Julia seconds to load.
"""
struct Within{T,N,X<:AbstractArray{T,N},A<:Arena} <: AbstractArray{T,N}
    arena::A
    array::X
end
const DeviceArray{T,N} = Union{ArenaArray{T,N},SharedArray{T,N},Unstored{T,N},Row{T,N},RecordArray{T,N},Within{T,N}}

# An index of another integer type, as an `Array` takes it.
const OtherInteger = Union{setdiff((Int8, Int16, Int32, Int64, Int128, UInt8, UInt16, UInt32, UInt64, UInt128), (Int,))...}
Base.@propagate_inbounds Base.getindex(a::DeviceArray, i::OtherInteger) = a[i % Int]
Base.@propagate_inbounds Base.setindex!(a::StoredArray, value, i::OtherInteger) = a[i % Int] = value

# What `similar` gives: one of Julia's own for entries that the arena has no buffer for.
@inline _like(arena::Arena, ::Type{T}, dims) where {T} = _holds(arena, T) ? allocate(arena, T, dims) : Array{T}(undef, dims)
@inline _like(::Arena, ::Type{Union{}}, dims) = _of_no_value()
@inline _of_no_value() = _needs_julias("a function that fills an array has no value for an array of an item's storage")
# Base's wrappers of these arrays: a view, `x'`, a reshaped array. What is made
# of them belongs in the same arena.
const _Viewed{T,N} = Union{SubArray{T,N,<:DeviceArray}, Base.ReshapedArray{T,N,<:DeviceArray}, PermutedDimsArray{T,N,<:Any,<:Any,<:DeviceArray}}
const _Flipped{T} = Union{LinearAlgebra.Adjoint{T,<:DeviceArray}, LinearAlgebra.Transpose{T,<:DeviceArray}}
const Wrapped = Union{_Viewed, _Flipped}
const DeviceVector{T} = Union{DeviceArray{T,1}, _Viewed{T,1}}
@inline _arena(x::DeviceArray) = x.arena
@inline _arena(x::Wrapped) = _arena(parent(x))
include("lists.jl")
include("within.jl")

@inline Base.similar(a::StoredArray, ::Type{T}, dims::Dims{N}) where {T,N} = _like(a.arena, T, dims)
@inline function Base.fill!(a::StoredArray, value)
    for i in 1:length(a)
        _write!(a, value, i)
    end
    a
end
# Entry by entry from any array of the same size.
@inline function store_all!(a::StoredArray, source::AbstractArray)
    size(a) == size(source) || (fail!(a.arena, WRONG_SHAPE); return a)
    _store_each!(a, source)
end
@inline function _store_each!(a::StoredArray, source)
    for i in 1:length(a)
        _write!(a, _read(source, i), i)
    end
    a
end
@inline function _store_each!(a::SingleArray, source)
    if _uses_storage(source)
        @simd for i in 1:length(a)
            _write!(a, _read(source, i), i)
        end
    else
        @simd ivdep for i in 1:length(a)
            _write!(a, _read(source, i), i)
        end
    end
    a
end
@inline Base.copy(a::StoredArray{T}) where {T} = store_all!(allocate(a.arena, T, a.dims), a)
# The same entries with other sides.
@inline _at_same_place(a::ArenaArray{T}, dims::Dims) where {T} = ArenaArray{T}(a.arena, a.before, dims)
@inline _at_same_place(a::RecordArray{T}, dims::Dims) where {T} = RecordArray{T}(a.arena, map(f -> _at_same_place(f, dims), a.fields), dims)
@inline _at_same_place(a::SameEntries, dims::Dims) = a
@inline Base.copyto!(a::StoredArray, source::StoredArray) = store_all!(a, source)
# A name that is only reserved has an array at no place, and so has its copy.
@inline _reserved(a) = false
@inline _reserved(a::ArenaArray) = a.before < 0
@inline own_copy(a) = copy(a)
@inline own_copy(a::StoredArray) = _reserved(a) ? a : copy(a)
# What `copy` runs for it. SparseArrays has a `copy` for a reshaped sparse matrix, and
# Julia cannot rule out that this is one, so it would drop the compiled code.
@inline own_copy(a::Base.ReshapedArray{<:Any,<:Any,<:DeviceArray}) = Base.copymutable(a)

# --- broadcasts -----------------------------------------------------------------

# The generator for _arena_of must see every leaf type when it is defined.
"""
    Positions{N}

The positions `argmin(a; dims)` gives, a `CartesianIndex{N}` each. Only the place
along the reduced axis is stored. The other numbers of a position follow from
where it stands.
"""
struct Positions{N,M,A<:DeviceArray{Int,M}} <: AbstractArray{CartesianIndex{N},M}
    places::A
    dims::NTuple{N,Int}
    axis::Int
end

struct ArenaStyle <: Broadcast.BroadcastStyle end
Broadcast.BroadcastStyle(::Type{<:Union{DeviceArray,Wrapped,ArrayList}}) = ArenaStyle()
Broadcast.BroadcastStyle(s::ArenaStyle, ::Broadcast.DefaultArrayStyle) = s
Broadcast.BroadcastStyle(s::ArenaStyle, ::Broadcast.Style{Tuple}) = s
const ArenaBroadcast = Broadcast.Broadcasted{ArenaStyle}

# The position itself, for an array as large as the result.
struct Direct
    i::Int
end

# The arena, the size and an entry of a nested expression are written out from its
# type. As functions that call themselves they stop being inferred at some
# depth, and a call that is not inferred allocates and does not compile for a GPU.
_leaves(@nospecialize(T), code) = T <: Broadcast.Broadcasted || T <: Applied ?
    reduce(vcat, (_leaves(A, :($code.args[$k])) for (k, A) in enumerate(fieldtypes(fieldtype(T, :args)))); init = Any[]) :
    Any[T => code]
function _entry_code(@nospecialize(T), code, index = :index)
    T <: Broadcast.Broadcasted || T <: Applied ?
        Expr(:call, :($code.f), (_entry_code(A, :($code.args[$k]), index) for (k, A) in enumerate(fieldtypes(fieldtype(T, :args))))...) :
    T <: Unstored && fieldtype(T, :source) <: Applied ?
        (own = Symbol(index, :_); Expr(:let, :($own = _clipped($code.dims, $index)), _entry_code(fieldtype(T, :source), :($code.source), own))) :
    T <: Held ? :($code.value) : :(_entry($code, $index))
end

@generated function _arena_of(bc::Broadcast.Broadcasted)
    leaves = _leaves(bc, :bc)
    k = findfirst(leaf -> first(leaf) <: Union{DeviceArray,Wrapped,Positions,ArrayList}, leaves)
    Expr(:block, Expr(:meta, :inline), k === nothing ? nothing : :(_arena($(last(leaves[k])))))
end
# Whether it reads ranges and numbers alone, so that nothing in it names an arena.
@generated _ranges_only(bc::Broadcast.Broadcasted) =
    all(leaf -> first(leaf) <: Union{Number,AbstractRange}, _leaves(bc, :bc))
@generated function _shape(arena, bc::Broadcast.Broadcasted)
    code = foldr((leaf, rest) -> :(_joint(arena, _shape(arena, $(last(leaf))), $rest)), _leaves(bc, :bc); init = :(()))
    Expr(:block, Expr(:meta, :inline), code)
end
@generated _entry(bc::Union{Broadcast.Broadcasted,Unstored{<:Any,1,<:Applied}}, index) =
    Expr(:block, Expr(:meta, :inline), _entry_code(bc, :bc))
@inline _clipped(dims::Tuple{Int}, index) = (first(dims) == 1 ? 1 : first(index),)
@inline _clipped(dims::Tuple{Int}, index::Direct) = index

@inline _shape(arena, x::AbstractArray) = size(x)
@inline _shape(arena, x::Tuple) = (length(x),)
@inline _shape(arena, x) = ()
@inline _joint(arena, a::Tuple, ::Tuple{}) = a
@inline _joint(arena, ::Tuple{}, b::Tuple) = b
@inline _joint(arena, ::Tuple{}, ::Tuple{}) = ()
@inline function _joint(arena, a::Tuple, b::Tuple)
    m, n = first(a), first(b)
    m == n || m == 1 || n == 1 || fail!(arena, WRONG_SHAPE)
    (m == 1 ? n : m, _joint(arena, Base.tail(a), Base.tail(b))...)
end

@generated _all_fit(bc, dims) = Expr(:block, Expr(:meta, :inline),
    foldr((leaf, rest) -> :(_fits($(last(leaf)), dims) && $rest), _leaves(bc, :bc); init = true))
@inline _fits(x, dims) = true
@inline _fits(x::AbstractArray, dims) = size(x) == dims
@inline _fits(x::Tuple, dims) = (length(x),) == dims
@inline _fits(x::Unstored{<:Any,1,<:Applied}, dims) = x.dims == dims && _all_fit(x.source, dims)
@inline _position(::Tuple{}, ::Direct) = 1
@inline _position(::Tuple, index::Direct) = index.i
@inline _entry(x::Tuple, index::Direct) = @inbounds x[index.i]

@inline _entry(x, index) = x
# Any reference, as in Base: a rewritten `x ./ exp(a)` passes its function in one
# that is not a `Base.RefValue`.
@inline _entry(x::Ref, index) = x[]
@inline _entry(x::Tuple, index) = length(x) == 1 ? first(x) : @inbounds x[first(index)]
@inline _entry(x::AbstractArray{T,N}, index) where {T,N} = _read(x, _position(size(x), index))
# Along an axis of one entry the entry repeats.
@inline _position(::Tuple{}, index) = 1
@inline _position(dims::Tuple, index) = (first(dims) == 1 ? 1 : first(index)) +
    first(dims) * (_position(Base.tail(dims), Base.tail(index)) - 1)

# Every array in a value, at any depth of tuples, views and other plain structures. `also`
# are other arrays to find.
function _arrays(@nospecialize(T), code, @nospecialize(also) = Union{})
    T <: Union{ArenaArray,also} && return Any[(T, code)]
    isconcretetype(T) && isstructtype(T) && !(T <: Union{Arena,SharedArray,Type}) || return Any[]
    found = reduce(vcat, (_arrays(F, :(getfield($code, $k)), also) for (k, F) in enumerate(_held_types(T))); init = Any[])
    ismutabletype(T) || return found
    any(((A, _),) -> A <: ArenaArray, found) && throw(ProcedureError("a ", nameof(T),
        " holds an array that the device form moves; hold it in a tuple or another immutable value"))
    Any[]
end
# Whether `T` is an array on Julia's heap. From Julia 1.11 on one holds a `Memory`.
_on_heap(@nospecialize(T)) = T <: Array || isdefined(Core, :GenericMemory) && T <: Core.GenericMemory
# The types of what a value of type `T` holds: of an array on the heap, its entries.
_held_types(@nospecialize(T)) = _on_heap(T) ? (eltype(T),) : fieldtypes(T)

@inline Broadcast.instantiate(bc::ArenaBroadcast) = bc
@inline _evaluate!(out::StoredArray, bc) = _evaluate_each!(out, bc)
# For one item, when every array has the size of the result, entry `i` comes from
# the entries `i`: a loop for the processor's vector instructions. Nothing it reads
# is written by another pass: `out` is new, or read at the same position, or in
# no wrapper that the expression reads (`_reads_through`).
@inline function _evaluate!(out::SingleArray, bc)
    _all_fit(bc, out.dims) || return _evaluate_each!(out, bc)
    _uses_storage(bc) && return _evaluate_in_order!(out, bc)
    @simd ivdep for i in 1:length(out)
        _write!(out, _entry(bc, Direct(i)), i)
    end
    out
end
# A function that holds an arena can use its storage, which all passes then share: they
# depend on each other.
_functions(@nospecialize(T)) = T <: Broadcast.Broadcasted || T <: Applied ?
    reduce(vcat, map(_functions, fieldtypes(fieldtype(T, :args))); init = Any[fieldtype(T, :f)]) :
    T <: Unstored ? _functions(fieldtype(T, :source)) :
    T <: Union{Part,Picked,Product,Held} ? reduce(vcat, map(_functions, fieldtypes(T)); init = Any[]) : Any[]
@generated _uses_storage(source) = any(_has_arena, _functions(source))
@inline function _evaluate_in_order!(out, bc)
    @simd for i in 1:length(out)
        _write!(out, _entry(bc, Direct(i)), i)
    end
    out
end
@inline function _evaluate_each!(out::StoredArray{T,N}, bc) where {T,N}
    i = 0
    for index in CartesianIndices(out.dims)
        _write!(out, _entry(bc, Tuple(index)), i += 1)
    end
    out
end
@inline Base.copy(bc::ArenaBroadcast) = _value(bc)
@inline _stored(bc) = _stored(_arena_of(bc), bc)
@inline function _stored(arena, bc)
    dims = _shape(arena, bc)
    # The type an entry has, from the function that computes it. Base's own
    # rule stops being inferred for nested expressions over these arrays. So does
    # `Base.promote_op`, or any other method in between (`_of_none`), where that
    # function stores such an expression itself.
    T = Core.Compiler.return_type(_entry, Tuple{typeof(bc),typeof(dims)})
    _holds(arena, T) || return _on_heap(T, status(arena) == 0 ? dims : map(_ -> 0, dims), bc)
    _evaluate!(allocate(arena, T, status(arena) == 0 ? dims : map(_ -> 0, dims)), bc)
end
@inline _on_heap(::Type{Union{}}, dims, bc) = _of_no_value()
# Entries that the arena has no room for go into an array of Julia's.
@noinline function _on_heap(::Type{T}, dims, bc) where {T}
    out = Array{T}(undef, dims)
    for (i, index) in enumerate(CartesianIndices(dims))
        out[i] = _entry(bc, Tuple(index))
    end
    out
end
@inline function Base.copyto!(out::StoredArray, bc::ArenaBroadcast)
    dims = _joint(out.arena, out.dims, _shape(out.arena, bc))
    dims == out.dims || fail!(out.arena, WRONG_SHAPE)
    status(out.arena) == 0 || return out
    _reads_through(bc, out) ? store_all!(out, _stored(bc)) : _evaluate!(out, bc)
end
# Whether an expression reads the array it is written to through a view or
# another wrapper: at other positions, some of them written by then.
@generated function _reads_through(bc, out::ArenaArray{T}) where {T}
    inside = Any[code for (L, leaf) in _leaves(bc, :bc) if !(L <: ArenaArray) for (A, code) in _arrays(L, leaf) if A <: ArenaArray{T}]
    Expr(:block, Expr(:meta, :inline), foldr((a, rest) -> :(_overlap($a, out) || $rest), inside; init = false))
end
# Records are stored first: any of their fields may be read.
@inline _reads_through(bc, out::RecordArray) = true
@inline _overlap(a::ArenaArray, b::ArenaArray) = a.before < b.before + length(b) && b.before < a.before + length(a)
@inline Base.copyto!(out::StoredArray, bc::Broadcast.Broadcasted{<:Broadcast.AbstractArrayStyle{0}}) = _evaluate!(out, bc)

# --- expressions that are not stored (`unstored.jl`) ------------------------------------

# As large as an expression gets before it is stored. One that is used twice in the
# next is there twice, so this also bounds how often anything is computed again.
const LARGEST_UNSTORED = 48
_size_of(@nospecialize(T)) = T <: Broadcast.Broadcasted || T <: Applied ?
        1 + sum(Any[_size_of(A) for A in fieldtypes(fieldtype(T, :args))]; init = 0) :
    T <: Unstored ? _size_of(fieldtype(T, :source)) :
    T <: Product ? 8 : T <: Picked ? 2 + _size_of(fieldtype(T, :array)) : T <: Part ? _size_of(fieldtype(T, :array)) : 0

_applied_code(@nospecialize(T), code) = T <: Broadcast.Broadcasted ?
    :(Applied($code.f, $(Expr(:tuple, (_applied_code(A, :($code.args[$k])) for (k, A) in enumerate(fieldtypes(fieldtype(T, :args))))...)))) :
    T <: Base.RefValue ? :(Held($code[])) : code
@generated _applied(bc::Broadcast.Broadcasted) = Expr(:block, Expr(:meta, :inline), _applied_code(bc, :bc))

# Whether a value of type `T` reaches storage that code may write: an array of
# the arena or of the heap, inside a wrapper, a tuple or a function as well.
_writable(@nospecialize(T)) = T <: ArenaArray ? true : T <: Union{Unstored,SharedArray,Arena,Type,Symbol} ? false :
    T <: Broadcast.Broadcasted ? _writable(fieldtype(T, :f)) || _writable(fieldtype(T, :args)) :
    T <: Base.RefValue ? _writable(eltype(T)) :
    !isconcretetype(T) || ismutabletype(T) || (isstructtype(T) && any(_writable, fieldtypes(T)))

# How an expression's value is made: `:stored` as anywhere, `:unstored`, or
# `:kept`, stored and never written.
function _way(@nospecialize(T))
    leaves = Any[first(leaf) for leaf in _leaves(T, :bc)]
    any(L -> L <: Unstored, leaves) && !_writable(T) || return :stored
    maximum(L -> L <: AbstractArray ? ndims(L) : L <: Tuple ? 1 : 0, leaves) == 1 && _size_of(T) <= LARGEST_UNSTORED ? :unstored : :kept
end
@generated _value(bc::ArenaBroadcast) = Expr(:block, Expr(:meta, :inline),
    Expr(:call, (; stored = :_stored, unstored = :_unstored, kept = :_kept)[_way(bc)], :bc))
@inline _kept(bc) = unstored(_stored(bc))
@inline function _unstored(bc)
    arena = _arena_of(bc)
    dims = _shape(arena, bc)
    T = Core.Compiler.return_type(_entry, Tuple{typeof(bc),typeof(dims)})
    Unstored{T}(arena, status(arena) == 0 ? dims : map(_ -> 0, dims), _applied(bc))
end

# --- the operations whose Base methods report errors by text ------------------------

@inline function _same_shape(a::DeviceArray, b)
    size(a) == size(b) || fail!(a.arena, WRONG_SHAPE)
    status(a.arena) == 0
end
@inline Base.:+(a::DeviceArray, b::DeviceArray) = (_same_shape(a, b); a .+ b)
@inline Base.:-(a::DeviceArray, b::DeviceArray) = (_same_shape(a, b); a .- b)
@inline Base.:+(a::DeviceArray) = copy(a)
@inline Base.:-(a::DeviceArray) = .-a
@inline Base.:*(a::DeviceArray, x::Number) = a .* x
@inline Base.:*(x::Number, a::DeviceArray) = x .* a
@inline Base.:/(a::DeviceArray, x::Number) = a ./ x
@inline Base.:\(x::Number, a::DeviceArray) = x .\ a
const _Adding = Union{typeof(+),typeof(Base.add_sum)}
const _Multiplying = Union{typeof(*),typeof(Base.mul_prod)}
# From Julia 1.13 on, `any` and `all` along an axis have operations of their own.
const _Either = isdefined(Base, :or_any) ? Union{typeof(|),typeof(Base.or_any)} : typeof(|)
const _Both = isdefined(Base, :and_all) ? Union{typeof(&),typeof(Base.and_all)} : typeof(&)
# In the order of the entries. Without `init`, a sum or product starts at its
# neutral element, and any other operation at the first entry. Some have a result
# for no entries (`_of_none`). With `dims`, along an axis (`along.jl`).
@inline Base.mapreduce(f, op, a::DeviceArray; dims = :, init = nothing) = _over(f, op, a, dims, init)
# A view, a reshaped array or `x'` as well. Base's own method takes many entries by a
# function that calls itself, and throws a text where there are none: no graphics card and
# no shader can hold that. A processor can, and there Base has faster loops for all but sums
# and products.
@inline Base.mapreduce(f, op, a::Wrapped; dims = :, init = nothing) = _reduce_wrapped(f, op, a, dims, init isa Base._InitialValue ? nothing : init)
@inline _reduce_wrapped(f, op, a, dims, init) = _arena(a) isa SingleArena ? _reduce_in_base(f, op, a, dims, init) : _reduce_in_slot(f, op, a, dims, init)
@inline _reduce_wrapped(f, op::Union{_Adding,_Multiplying}, a, ::Colon, init) =
    init === nothing && !_has_neutral(Core.Compiler.return_type(f, Tuple{eltype(a)})) ? _reduce_in_base(f, op, a, :, init) : _reduce(f, op, _in_memory(f, op, a), init)
# Whether a type alone tells a zero and a one. That of an array does not tell its size.
@inline _has_neutral(::Type{R}) where {R} = R === Union{} || isconcretetype(R) && !(R <: Union{Array,DeviceArray,Wrapped})
@inline _reduce_in_slot(f, op, a, ::Colon, init) = _reduce(f, op, _in_memory(f, op, a), init)
@inline _reduce_in_slot(f, op, a, axes::Union{Int,Tuple{Int},Tuple{Int,Int}}, init) = _over(f, op, _within(a), axes, init)
@inline _reduce_in_slot(f, op, a, axes, init) = _reduce_in_base(f, op, a, axes, init)
# What Base's `mapreduce` for arrays calls, without keywords, which would allocate here.
@inline _reduce_in_base(f, op, a, dims, init) = Base._mapreduce_dim(f, op, init, a, dims)
@inline _reduce_in_base(f, op, a, dims, ::Nothing) = @inline Base.mapreducedim!(f, op, @inline(Base.reducedim_init(f, op, a, dims)), a)
@inline _reduce_in_base(f, op, a, ::Colon, ::Nothing) =
    length(a) == 0 ? _reduce(f, op, a, nothing) : Base._mapreduce_dim(f, op, Base._InitialValue(), a, :)
# Base hands these on by calls that it does not inline, so that the arena goes through memory.
for (name, op, each) in ((:sum, :(Base.add_sum), :f), (:prod, :(Base.mul_prod), :f), (:maximum, :max, :f), (:minimum, :min, :f),
        (:extrema, :(Base._extrema_rf), :(Base.ExtremaMap(f))))
    @eval @inline Base.$name(f, a::Wrapped; dims = :, init = nothing) = mapreduce($each, $op, a; dims, init)
    @eval @inline Base.$name(a::Wrapped; dims = :, init = nothing) = $name(identity, a; dims, init)
end
# The array with the same entries as they stand in memory, where their order is the same or
# makes no difference. For a product it can make one, if `f` gives matrices.
@inline _in_memory(f, op, a) = a
@inline _in_memory(f, op, a::Base.ReshapedArray) = parent(a)
@inline _in_memory(f, ::Union{_Adding,typeof(max),typeof(min)}, a::_Flipped{<:Real}) = parent(a)
@inline _in_memory(::typeof(identity), ::_Multiplying, a::_Flipped{<:Real}) = parent(a)
@inline _reduce(f, op, a, init) = _fold(f, op, a, init, 1)
@inline _reduce(f, op::Union{_Adding,_Multiplying}, a::Union{DeviceArray,Wrapped}, ::Nothing) =
    _has_no_value(f, eltype(a)) ? _reduce_nothing(f, a) : _fold(f, op, a, _of_none(f, op, eltype(a)), 1)
# Asked with the type written out, for Julia to answer it when it compiles the call. Written as
# a plain call in the methods that reduce, the question of a sum within the function of another
# sum counts as a recursion for Julia, and stays a call that a run makes.
@inline @generated _has_no_value(f, ::Type{T}) where {T} = :(Core.Compiler.return_type(f, $(Tuple{T})) === Union{})
# With a function that never returns, as one with a question that only Julia's own arrays answer.
@inline _reduce_nothing(f, a) = (length(a) == 0 || f(_first(a)); _needs_julias("a reduction calls a function that has no value for an array of an item's storage"))
@inline function _reduce(f, op, a::Union{DeviceArray,Wrapped}, ::Nothing)
    if length(a) == 0
        none = _of_none(f, op, eltype(a))
        none === nothing || return none
        fail!(_arena(a), EMPTY)
    end
    _fold(f, op, a, f(_first(a)), 2)
end
@inline _first(a::DeviceArray) = length(a) == 0 ? _blank(a.arena, eltype(a)) : @inbounds a[1]
@inline _first(a::Wrapped) = length(a) == 0 ? _blank(_arena(a), eltype(a)) : @inbounds a[first(eachindex(a))]
# The sum of one item's entries in any order, as `sum` of an `Array` takes it.
@inline function _fold(f, op::Union{typeof(+),typeof(Base.add_sum)}, a::SingleArray, total, from)
    @simd for i in from:length(a)
        total = op(total, f(_read(a, i)))
    end
    total
end
@inline function _fold(f, op, a, total, from)
    for i in from:length(a)
        total = op(total, f(_read(a, i)))
    end
    total
end
# With the index that finds an entry of `a` fastest: one for each axis where it has gaps.
@inline function _fold(f, op, a::Wrapped, total, from)
    if op isa Union{typeof(+),typeof(Base.add_sum)} && from == 1 && _arena(a) isa SingleArena
        @simd for i in eachindex(a)
            total = op(total, f(@inbounds a[i]))
        end
        return total
    end
    k = 0
    for i in eachindex(a)
        k += 1
        k < from || (total = op(total, f(@inbounds a[i])))
    end
    total
end
@inline _neutral(op::_Adding, ::Type{R}) where {R} = zero(Base.promote_op(op, R, R))
@inline _neutral(op::_Multiplying, ::Type{R}) where {R} = one(Base.promote_op(op, R, R))
# What `mapreduce(f, op, T[])` is, or `nothing`. `Base.promote_op` would ask for the type in
# a method of its own, and Julia takes such a question within another one for a recursion.
@inline _of_none(f, op, ::Type) = nothing
@inline _of_none(f, op::Union{_Adding,_Multiplying}, ::Type{T}) where {T} = _neutral(op, Core.Compiler.return_type(f, Tuple{T}))
@inline _of_none(f::Union{typeof(abs),typeof(abs2)}, ::typeof(max), ::Type{T}) where {T} = f(zero(T))
@inline _of_none(::typeof(identity), ::_Both, ::Type{Bool}) = true
@inline _of_none(::typeof(identity), ::_Either, ::Type{Bool}) = false
include("along.jl")
@inline Base.sum(bc::ArenaBroadcast) = sum(copy(bc))
@inline function LinearAlgebra.dot(a::DeviceArray, b::DeviceArray)
    total = zero(Base.promote_op(*, eltype(a), eltype(b)))
    _same_shape(a, b) || return total
    for i in 1:length(a)
        total += _read(a, i) * _read(b, i)
    end
    total
end
@inline function Base.:*(m::DeviceArray{T,2}, x::DeviceArray{S,1}) where {T,S}
    R = Base.promote_op(+, Base.promote_op(*, T, S), Base.promote_op(*, T, S))
    rows, columns = size(m)
    columns == length(x) || (fail!(m.arena, WRONG_SHAPE); return allocate(m.arena, R, (0,)))
    out = fill!(allocate(m.arena, R, (rows,)), zero(R))
    for j in 1:columns, i in 1:length(out)
        _write!(out, _read(out, i) + _read(m, i + rows * (j - 1)) * _read(x, j), i)
    end
    out
end

# --- slices -------------------------------------------------------------------------

# The entries of an array from `before + 1` on.
struct Stretch{A<:AbstractArray}
    array::A
    before::Int
end
@inline _read(b::Stretch, i::Int) = _read(b.array, b.before + i)

@inline read_slice(a, position::OtherInteger, dimension::Val) = read_slice(a, position % Int, dimension)
@inline write_slice!(a, position::OtherInteger, value, dimension::Val) = write_slice!(a, position % Int, value, dimension)
@inline read_slice(a::DeviceArray{T,1}, position::Int, ::Val{1}) where {T} = a[position]
@inline function read_slice(a::DeviceArray{T,N}, position::Int, ::Val{D}) where {T,N,D}
    out = allocate(a.arena, T, _without(size(a), Val(D)))
    1 <= position <= size(a, D) || (fail!(a.arena, OUT_OF_RANGE); return fill!(out, _blank(a.arena, T)))
    if D == N
        # Along the last axis a slice is one block of neighbours.
        return _store_each!(out, Stretch(a, (position - 1) * length(out)))
    elseif D == 1
        # Along the first axis the stride is the first extent at every rank.
        # The checked position and the length of the fresh output bound every read.
        for i in 1:length(out)
            _write!(out, _read(a, position + (i - 1) * size(a, 1)), i)
        end
        return out
    end
    i = 0
    for index in CartesianIndices(out.dims)
        out[i += 1] = a[_with(Tuple(index), position, Val(D))...]
    end
    out
end
@inline write_slice!(a::StoredArray{T,1}, position::Int, value, ::Val{1}) where {T} = (a[position] = value; nothing)
@inline function write_slice!(a::ArenaArray{T,N}, position::Int, value, ::Val{D}) where {T,N,D}
    if D == N
        1 <= position <= a.dims[N] || return fail!(a.arena, OUT_OF_RANGE)
        block = ArenaArray{T}(a.arena, a.before + (position - 1) * length(value), size(value))
        _store_each!(block, value)
        return nothing
    elseif D == 1
        return _along_first!((_, new) -> new, a, position, value)
    end
    i = 0
    for index in CartesianIndices(_without(a.dims, Val(D)))
        a[_with(Tuple(index), position, Val(D))...] = value[i += 1]
    end
end
# A slice along the first axis: one entry in each step of the first extent, at every rank.
@inline function _along_first!(op::F, a::ArenaArray, position::Int, value) where {F}
    n = _entries(Base.tail(a.dims))
    1 <= position <= first(a.dims) && n <= length(value) || return fail!(a.arena, OUT_OF_RANGE)
    for i in 1:n
        at = position + (i - 1) * first(a.dims)
        _write!(a, op(_read(a, at), _read(value, i)), at)
    end
end
@inline add_slice!(a, position::OtherInteger, value, dimension::Val) = add_slice!(a, position % Int, value, dimension)
@inline add_slice!(a::ArenaArray{T,1}, position::Int, value, ::Val{1}) where {T} = (a[position] += value; nothing)
@inline function add_slice!(a::ArenaArray{T,N}, position::Int, value, ::Val{D}) where {T,N,D}
    1 <= position <= a.dims[D] || return fail!(a.arena, OUT_OF_RANGE)
    D == 1 && return _along_first!(+, a, position, value)
    i = 0
    for index in CartesianIndices(_without(a.dims, Val(D)))
        a[_with(Tuple(index), position, Val(D))...] += value[i += 1]
    end
end
@inline _without(dims::NTuple{N,Int}, ::Val{D}) where {N,D} = ntuple(d -> dims[d < D ? d : d + 1], Val(N - 1))
@inline _with(index::NTuple{M,Int}, position::Int, ::Val{D}) where {M,D} =
    ntuple(d -> d < D ? index[d] : d == D ? position : index[d-1], Val(M + 1))

# --- giving storage back --------------------------------------------------------------

@inline mark(a::Arena) = map(b -> used(a, eltype(b)), a.buffers)

# A value of type `T` with each array (`_arrays`) at its new place. An array names the arena
# of type `A` that it moved in, `arena`, and not its own copy of it: the compiler does not see
# that these are equal, and would carry one for each array from pass to pass of a loop.
function _placed(@nospecialize(T), code, place, @nospecialize(A))
    T <: ArenaArray && return :(ArenaArray{$(eltype(T))}($(fieldtype(T, :arena) === A ? :arena : :($code.arena)), $(place[code]), $code.dims))
    T === A && return :arena
    isempty(_arrays(T, code)) && return code
    parts = (_placed(F, :(getfield($code, $k)), place, A) for (k, F) in enumerate(fieldtypes(T)))
    T <: Tuple ? Expr(:tuple, parts...) : Expr(:new, T, parts...)
end

# Up to so many names, `compact` is written out name by name, without a loop. For
# more, that code would grow with the square of their number.
const WRITTEN_OUT = 8

"""
    compact(arena, mark, values) -> values

Give back every array made since `mark` that is not in `values`, a tuple. The
arrays of `values` made since then move down to the mark, in their order, and
the returned tuple names them where they are now; two names of one array stay
two names of one array.

To move what stays takes time. A method for one item keeps its storage and gets more
when it is short, so there nothing is given back while there is plenty (`_waits`).
"""
# A position stored in a record can still name an array that _placed cannot see.
@inline function compact(arena::Arena, marks::Tuple, values)
    can_move(values) || return values
    _waits(arena, marks) ? _in_arena(arena, values) : _compact(arena, marks, values, _move_down!)
end
# Whether a loop goes on without giving back: half of each buffer is free, so there is room
# for another pass like the last one, and the loop took no more than `WAITS_FOR` entries of
# it, which stay in the processor's nearest cache.
const WAITS_FOR = 1024
@inline _waits(::Arena, marks::Tuple) = false
@generated _waits(arena::Arena{B,<:Any,OneSlot}, marks::Tuple) where {B<:Tuple} = Expr(:block, Expr(:meta, :inline),
    foldr((x, y) -> :($x && $y), (:(n = used(arena, $(eltype(T))); n <= length(arena.buffers[$b]) >> 1 && n - marks[$b] <= WAITS_FOR) for (b, T) in enumerate(fieldtypes(B))); init = true))
@generated _in_arena(arena::Arena, values) = Expr(:block, Expr(:meta, :inline),
    _placed(values, :values, Dict{Any,Any}(code => :($code.before) for (_, code) in _arrays(values, :values)), arena))
@generated function _compact(arena::Arena{B}, marks::Tuple, values, move!) where {B}
    # The new positions are worked out as plain numbers, and only entries move.
    # Array values that move through a loop would go through the stack.
    arrays = _arrays(values, :values)
    body, place = Any[Expr(:meta, :inline)], Dict{Any,Symbol}()
    for (b, buffer) in enumerate(fieldtypes(B))
        T = eltype(buffer)
        mine = [code for (A, code) in arrays if A <: ArenaArray{T}]
        at, n, to = (map(k -> Symbol(name, b, :_, k), eachindex(mine)) for name in (:at, :n, :to))
        for (k, code) in enumerate(mine)
            place[code] = to[k]
            push!(body, :($(at[k]) = $code.before), :($(n[k]) = length($code)), :($(to[k]) = $(at[k])))
        end
        push!(body, :(top = marks[$b]), :(from = top))
        # The array that comes next in the storage, for all the names that hold it.
        # Two arguments at a time: `min` of more than 32 boxes them.
        next = foldl((x, a) -> :(min($x, ifelse($a >= from, $a, typemax(Int)))), at; init = :(typemax(Int)))
        count = foldl((x, k) -> :(max($x, ifelse($(at[k]) == next, $(n[k]), 0))), eachindex(mine); init = 0)
        move = quote
            count = $count
            next == top || move!(arena, $T, next, top, count)
            $((:($(to[k]) = ifelse($(at[k]) == next, top, $(to[k]))) for k in eachindex(mine))...)
            from = next + 1
            top += count
        end
        if length(mine) <= WRITTEN_OUT
            for _ in mine
                push!(body, :(next = $next), :(next == typemax(Int) || $move))
            end
        else
            push!(body, :(while true
                next = $next
                next == typemax(Int) && break
                $move
            end))
        end
        push!(body, :(_use!(arena, $T, top)))
    end
    push!(body, _placed(values, :values, place, arena))
    Expr(:block, body...)
end
@inline _move_down!(arena::SingleArena, ::Type{T}, at::Int, to::Int, n::Int) where {T} =
    (buffer = _buffer(T, arena.buffers); unsafe_copyto!(buffer, to + 1, buffer, at + 1, n); nothing)
@inline _move_down!(arena, ::Type{T}, at::Int, to::Int, n::Int) where {T} = _move_each!(arena, T, at, to, n)
# One entry after the other, also where the slot is alone: Enzyme has no derivative of
# `unsafe_copyto!` in every place, and the vectors of a list move inside a density.
@inline function _move_each!(arena, ::Type{T}, at::Int, to::Int, n::Int) where {T}
    buffer = _buffer(T, arena.buffers)
    for i in 1:n
        _set!(buffer, _get(buffer, _flat(arena, at + i)), _flat(arena, to + i))
    end
end
# An array without entries at no place, for a name that is written before it is read.
@inline no_entries(arena::Arena, ::Type{T}, rank::Val{N}) where {T,N} = _in_fields(T) ? _no_fields(arena, T, rank) :
    ArenaArray{T}(arena, -1, ntuple(_ -> 0, rank))

# Whether an array of type `A` has no array of an arena in it.
_keeps_no_array(@nospecialize(A)) = A <: StoredArray ? !_array_record(eltype(A)) :
    A <: AbstractArray && isbitstype(eltype(A)) && isempty(_arrays(eltype(A), :x))
# The numbers that surely hold no array. Any other type of number is asked for its fields, as
# every type is: that of `struct Open <: Real; c::Any; end` does not say what it holds.
const _PlainNumber = Union{Bool,Base.BitInteger,Base.IEEEFloat,BigInt,BigFloat}
# Whether a value of type `T` may hold an array that its type does not show, as a
# `Vector{Any}` can. `above` are the types it stands in: of one that holds itself, only the
# value says how many arrays there are.
function _may_hide(@nospecialize(T), above = ())
    T <: RecordArray && return _array_record(eltype(T))
    T <: Union{ArenaArray,Arena,SharedArray,Type,_PlainNumber,AbstractString,Symbol,Nothing} && return false
    T isa Union && return any(U -> _may_hide(U, above) || !isempty(_arrays(U, :x)), Base.uniontypes(T))
    isconcretetype(T) && !(T in above) || return true
    isstructtype(T) && any(F -> _may_hide(F, (above..., T)), _held_types(T))
end
# Whether `compact` can move all that a value of type `T` holds.
_moves(@nospecialize(T)) = try
    !_may_hide(T) && (_arrays(T, :x); true)
catch e
    e isa ProcedureError || rethrow()
    false
end

"""
    after_cell(arena, mark, takes, filled, at, values, left) -> (mark, left)

The end of a plate's cell: `compact(arena, mark, left)`, where `left` are the values that
a later cell may read. `values` are all that the cell has names for, `takes` says that it
took storage beside these, and `filled` are the arrays that got its results at the places
`at`. A cell without arrays does nothing. One whose arrays may still be reached in another
way, through an array on Julia's heap, gives nothing back.

A list among `filled` keeps the vector that the cell gave it, right after the one before.
The mark for the next cell then stands after that vector.
"""
@inline function after_cell(arena::Arena, marks::Tuple, takes::Val, filled::Tuple, at::Tuple, values::Tuple, left::Tuple)
    _gives_back(takes, filled, values, left) || return marks, left
    fills_a_list(filled...) || return marks, _compact(arena, marks, left, _move_each!)
    status(arena) == 0 || return marks, left
    vectors, left = _compact(arena, marks, (map(_vector_at, filled, at), left), _move_each!)
    map(_put_vector!, filled, at, vectors)
    _marks_after(arena, marks, vectors...), left
end
@generated _gives_back(::Val{takes}, filled::Tuple, values::Tuple, left::Tuple) where {takes} =
    all(A -> A <: ArrayList || _keeps_no_array(A), fieldtypes(filled)) && _moves(left) &&
        (takes || any(A -> A <: ArrayList, fieldtypes(filled)) || any(T -> !_moves(T) || !isempty(_arrays(T, :x)), fieldtypes(values)))
@inline fills_a_list() = false
@inline fills_a_list(x, others...) = x isa ArrayList || fills_a_list(others...)
@inline _marks_after(arena, marks) = marks
@inline _marks_after(arena, marks, ::Nothing, others...) = _marks_after(arena, marks, others...)
@inline function _marks_after(arena, marks, v::ArenaArray{T}, others...) where {T}
    mine = _place(T, arena.buffers)
    _marks_after(arena, ntuple(k -> k == mine ? max(marks[k], v.before + length(v)) : marks[k], Val(length(marks))), others...)
end

# --- after a pass of a loop -----------------------------------------------------------

# What a pass of a loop in a kernel's code took goes back as after a pass of a method's own
# loop, with `compact` (`_with_after_pass`). A name can hold an array that all slots share
# before the loop and one of the slot's own after a pass, or `nothing` at first. A tuple of
# such values has no type that is known when the code is compiled. So `compact_places` gets
# the places of each name's arrays as an argument, which are of one type for a shared array
# and one of the slot's own, and it gives the new ones as plain numbers.
_to_place(@nospecialize(T), B) = Any[(A, a) for (A, a) in _arrays(T, :x, SharedArray) if A <: ArenaArray || any(b -> eltype(b) === eltype(A), B.parameters)]
@generated function places(arena::Arena{B}, x) where {B}
    found = (A <: ArenaArray ? :(ArenaArray{$(eltype(A))}($a.arena, $a.before, (length($a),))) : :(no_entries(arena, $(eltype(A)), Val(1))) for (A, a) in _to_place(x, B))
    Expr(:block, Expr(:meta, :inline), Expr(:tuple, found...))
end
# As many numbers for few arrays as for none.
@generated function compact_places(arena::Arena, marks::Tuple, kept::Vararg{Tuple,N}) where {N}
    new = Any[:(kept[$i][$j].before) for i in 1:N for j in 1:fieldcount(kept[i])]
    Expr(:block, Expr(:meta, :inline), :(can_move(kept) && (kept = _compact(arena, marks, kept, _move_down!))), Expr(:tuple, new..., (0 for _ in length(new)+1:nextpow(2, max(length(new), 4)))...))
end
# The value of a name with its arrays at the places that stand in `new` after the first `k`.
@generated function at_places(arena::Arena{B}, x, new::Tuple, k::Int) where {B}
    place = Dict{Any,Any}(a => :(@inbounds new[k + $j]) for (j, (A, a)) in enumerate(_to_place(x, B)) if A <: ArenaArray)
    Expr(:block, Expr(:meta, :inline), _placed(x, :x, place, arena))
end
@inline places_after(k::Int, kept::Tuple) = k + length(kept)
# Whether a pass gives back now, `kept` being the places. To move what stays takes time, and
# the storage of a method for one item grows when it is short (`_grow!`). So there it waits
# until half of a buffer is full and the passes took many times what stays.
# That is asked after every pass, so `due_from` says before the loop how full that is.
@inline due_from(::Arena) = nothing
@inline due_from(arena::Arena{<:Tuple,<:Any,OneSlot}) = map(b -> length(b) ÷ 2, arena.buffers)
@inline is_due(::Arena, ::Nothing, marks::Tuple, kept::Vararg{Tuple,N}) where {N} = true
@inline function is_due(arena::Arena, half::Tuple, marks::Tuple, kept::Vararg{Tuple,N}) where {N}
    any(map((b, n) -> used(arena, eltype(b)) > n, arena.buffers, half)) || return false
    stay = sum(map(places -> sum(map(length, places); init = 0), kept); init = 0)
    took = sum(map((b, top) -> used(arena, eltype(b)) - top, arena.buffers, marks))
    took >= 8 * stay + min(24 * stay, 2^16)
end
# Whether `compact` can move all arrays that a value holds; whether a function that gets the
# value, or an entry of it, can take storage; and whether an index picks more than one entry.
@generated can_move(x) = _moves(x)
@generated reaches_arena(x) = _moves(x) && _has_arena(x)
@generated entries_reach_arena(x) = (T = x <: AbstractArray ? eltype(x) : x; _moves(T) && _has_arena(T))
@inline picks_several(index) = !(index isa Union{Number,CartesianIndex})
@inline hands_over(iter::AbstractRange) = true
@inline hands_over(iter) = !_keeps_arrays(iter) && can_move(iter)
# The reverse sweep of a gradient reads what each pass has made. A density whose gradient is
# taken gets an arena that says so, and its loops keep everything.
@inline gives_back(::Arena) = true
@inline gives_back(::Arena{<:Tuple,<:OwnCounters{<:Any,<:Any,true}}) = false
@inline _keeping(a::Arena) = a
@inline _keeping(a::Arena{<:Tuple,OwnCounters{W,P,false,F}}) where {W,P,F} =
    Arena(a.buffers, OwnCounters{W,P,true,F}(a.counters.at, a.counters.n, a.counters.failed), a.slot, a.slots, a.shadows)

# Whether a value of type `T` can be given an array of the arena to hold: a `Ref`, an array
# of arrays on Julia's heap, or a value with one of them in it.
function _takes_arrays(@nospecialize(T), above = ())
    T <: RecordArray && return _array_record(eltype(T))
    T <: Union{DeviceArray,ArrayList,Arena,_PlainNumber,AbstractString,Symbol,Type,Nothing} && return false
    T isa Union && return any(U -> _takes_arrays(U, above), Base.uniontypes(T))
    isconcretetype(T) && !(T in above) || return true
    isstructtype(T) || return false
    parts, above = _held_types(T), (above..., T)
    any(F -> _takes_arrays(F, above), parts) || (ismutabletype(T) || T <: Array) && any(F -> !isempty(_arrays(F, :x)), parts)
end
@generated _can_keep(::T) where {T<:Tuple} = _takes_arrays(T)
# What a call has taken since `marks` goes back, except for the arrays in its value. Nothing
# does if the call can have put an array into one of its arguments.
@inline returned(arena::Arena, marks::Tuple, arguments::Tuple, value) =
    _can_keep(arguments) ? value : only(last(after_cell(arena, marks, Val(true), (), (), (value,), (value,))))
