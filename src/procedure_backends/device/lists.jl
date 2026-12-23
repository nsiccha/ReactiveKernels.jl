# Lists of vectors of different lengths, a `Vector{Vector{T}}`, without a heap: the
# entries of all vectors one after the other, and where each vector ends. The arena
# has no array of arrays, and a GPU no pointer to one.

"""
    Row{T}

One vector of an [`ArrayList`](@ref): `dims` entries of `whole` after the first
`before`. It is read where it stands. `copy` gives an array of its own.
"""
struct Row{T,X<:Union{ArenaArray{T,1},SharedArray{T,1}},A<:Arena} <: AbstractVector{T}
    arena::A
    whole::X
    before::Int
    dims::Tuple{Int}
end
Base.size(r::Row) = r.dims
Base.IndexStyle(::Type{<:Row}) = IndexLinear()
@inline _read(r::Row, i::Int) = _read(r.whole, r.before + i)
Base.@propagate_inbounds function Base.getindex(r::Row{T}, i::Int) where {T}
    @boundscheck 1 <= i <= length(r) || (fail!(r.arena, OUT_OF_RANGE); return zero(T))
    _read(r, i)
end
# As in Julia, what is written to a vector of a list is in the list.
Base.@propagate_inbounds function Base.setindex!(r::Row{T,<:ArenaArray}, value, i::Int) where {T}
    @boundscheck 1 <= i <= length(r) || (fail!(r.arena, OUT_OF_RANGE); return r)
    _write!(r.whole, value, r.before + i)
    r
end
@inline Base.copy(r::Row{T}) where {T} = store_all!(allocate(r.arena, T, r.dims), r)
@inline Base.similar(r::Row, ::Type{T}, dims::Dims{N}) where {T,N} = allocate(r.arena, T, dims)
@inline unstored(r::Row) = _row(unstored(r.whole), r.before, length(r))

@inline _row(x::Union{ArenaArray,SharedArray}, before::Int, n::Int) = Row(x.arena, x, before, (n,))
@inline _row(x::Unstored{T}, before::Int, n::Int) where {T} = Unstored{T}(x.arena, (n,), Part(x, before))

"""
    ArrayList{V}

A list of vectors in an [`Arena`](@ref) or in arrays that all slots read.
`entries` has the entries of all vectors one after the other, and `ends[g]` says
how many the first `g` vectors have together. The list is the `dims` vectors after
the first `before` ones of these, so one pair of arrays can hold a list for every
slot. `list[k]` is a [`Row`](@ref), or an [`Unstored`](@ref) array of `Unstored` ones.
"""
struct ArrayList{V<:AbstractVector,E,P,A<:Arena} <: AbstractVector{V}
    arena::A
    entries::E
    ends::P
    before::Int
    dims::Tuple{Int}
end
@inline function ArrayList(entries::E, ends::P, before::Int = 0, n::Int = length(ends)) where {E,P}
    V = typeof(_row(entries, 0, 0))
    ArrayList{V,E,P,typeof(entries.arena)}(entries.arena, entries, ends, before, (n,))
end
Base.size(l::ArrayList) = l.dims
Base.IndexStyle(::Type{<:ArrayList}) = IndexLinear()
_entry_type(::Type{<:AbstractVector{T}}) where {T} = T
_entry_type(::ArrayList{V}) where {V} = eltype(V)
# How many entries the vectors before the `k`-th one have together, and up to it.
@inline _end_of(l::ArrayList, k::Int) = (g = l.before + k; g == 0 ? 0 : _read(l.ends, g))
@inline _read(l::ArrayList, k::Int) = (from = _end_of(l, k - 1); _row(l.entries, from, _end_of(l, k) - from))
Base.@propagate_inbounds function Base.getindex(l::ArrayList, k::Int)
    @boundscheck 1 <= k <= length(l) || (fail!(l.arena, OUT_OF_RANGE); return _row(l.entries, 0, 0))
    _read(l, k)
end
# The entries of all its vectors, as one vector.
@inline _all_entries(l::ArrayList) = (from = _end_of(l, 0); _row(l.entries, from, _end_of(l, length(l)) - from))

@inline unstored(l::ArrayList) = ArrayList(unstored(l.entries), unstored(l.ends), l.before, length(l))
@inline _reserved(l::ArrayList) = _reserved(l.entries)
@inline own_copy(l::ArrayList) = _reserved(l) ? l : copy(l)
# A list in the arena, its entries converted to `T`.
@inline function _stored_list(arena::Arena, ::Type{T}, l) where {T}
    n = length(l)
    ends = allocate(arena, Int, (n,))
    total = 0
    for k in 1:length(ends)
        total += length(_vector_of(l, k))
        _write!(ends, total, k)
    end
    entries = allocate(arena, T, (status(arena) == 0 ? total : 0,))
    status(arena) == 0 || return ArrayList(entries, ends, 0, 0)
    for k in 1:n
        vector, before = _vector_of(l, k), k == 1 ? 0 : _read(ends, k - 1)
        for i in 1:length(vector)
            _write!(entries, _read(vector, i), before + i)
        end
    end
    ArrayList(entries, ends)
end
@inline _vector_of(l::ArrayList, k::Int) = _read(l, k)
@inline _vector_of(l::AbstractVector, k::Int) = @inbounds l[k]
@inline Base.copy(l::ArrayList) = _stored_list(l.arena, _entry_type(l), l)

# What a list of vectors in ordinary memory is as an input.
const HeapLists{T} = AbstractVector{<:AbstractVector{T}}

# --- a list from a comprehension -------------------------------------------------------

# `[f(x) for x in xs]` whose values are vectors. Each vector goes right after the one
# before, and what else a value took is given back.
@inline function _collected_list(arena::Arena, ::Type{T}, g::Base.Generator) where {T}
    ends = allocate(arena, Int, (length(g.iter),))
    start, k = used(arena, T), 0
    status(arena) == 0 || return ArrayList(ArenaArray{T}(arena, 0, (0,)), ends, 0, 0)
    for x in g.iter
        top = mark(arena)
        # One that is not new stays where it is and is copied.
        value = compact(arena, top, _in_arena(g.f(x)))
        top[_place(T, arena.buffers)] <= value.before || (value = copy(value))
        status(arena) == 0 || break
        _write!(ends, used(arena, T) - start, k += 1)
    end
    ArrayList(ArenaArray{T}(arena, start, (status(arena) == 0 ? used(arena, T) - start : 0,)), ends, 0, status(arena) == 0 ? length(ends) : 0)
end
@inline _in_arena(x::ArenaArray) = x
@inline _in_arena(x::AbstractVector) = copy(x)
