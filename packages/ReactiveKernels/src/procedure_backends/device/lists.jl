# Lists of vectors of different lengths, a `Vector{Vector{T}}`, without a heap: the
# entries of all vectors one after the other, and where each vector ends. The arena
# has no array of arrays, and a GPU no pointer to one.

Base.size(r::Row) = r.dims
Base.IndexStyle(::Type{<:Row}) = IndexLinear()
@inline _read(r::Row, i::Int) = _read(r.whole, r.before + i)
Base.@propagate_inbounds function Base.getindex(r::Row{T}, i::Int) where {T}
    @boundscheck 1 <= i <= length(r) || (_bad_index(r, (i,)); return zero(T))
    _read(r, i)
end
# As in Julia, what is written to a vector of a list is in the list.
Base.@propagate_inbounds function Base.setindex!(r::Row{T,1,<:ArenaArray}, value, i::Int) where {T}
    @boundscheck 1 <= i <= length(r) || (_bad_index(r, (i,)); return r)
    _write!(r.whole, value, r.before + i)
    r
end
@inline Base.copy(r::Row{T}) where {T} = store_all!(allocate(r.arena, T, r.dims), r)
@inline Base.similar(r::Row, ::Type{T}, dims::Dims{N}) where {T,N} = _like(r.arena, T, dims)
@inline unstored(r::Row) = _row(unstored(r.whole), r.before, length(r))

@inline _row(x::X, before::Int, n::Int) where {T,X<:Union{ArenaArray{T,1},SharedArray{T,1}}} =
    Row{T,1,X,typeof(x.arena)}(x.arena, x, before, (n,))
@inline _row(x::Unstored{T}, before::Int, n::Int) where {T} = Unstored{T}(x.arena, (n,), Part(x, before))

"""
    ArrayList{V}

A list of vectors in an [`Arena`](@ref) or in arrays that all slots read.
`entries` has the entries of all vectors one after the other, and `ends[g]` says
how many the first `g` vectors have together. The list is the `dims` vectors after
the first `before` ones of these, so one pair of arrays can hold a list for every
slot. `list[k]` is a [`Row`](@ref), an [`Unstored`](@ref) array of `Unstored` ones,
or another `ArrayList` for a nested input. A literal can instead hold a tuple
of vectors, and a list of parts can hold their common source and intervals.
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
# A row of a nested list is a slice of the next list. Its ends are still
# positions in the complete buffer, including the rows of earlier slots.
@inline _row(l::ArrayList, before::Int, n::Int) = typeof(l)(l.arena, l.entries, l.ends, l.before + before, (n,))
Base.size(l::ArrayList) = l.dims
Base.IndexStyle(::Type{<:ArrayList}) = IndexLinear()
@inline Base.similar(l::ArrayList, ::Type{T}, dims::Dims{N}) where {T,N} = _like(l.arena, T, dims)
@inline _arena(l::ArrayList) = l.arena
@inline _entry_type(::ArrayList{V}) where {V} = eltype(V)
# How many entries the vectors before the `k`-th one have together, and up to it.
@inline _end_of(l::ArrayList, k::Int) = (g = l.before + k; g == 0 ? 0 : _read(l.ends, g))
@inline _read(l::ArrayList, k::Int) = (from = _end_of(l, k - 1); _row(l.entries, from, _end_of(l, k) - from))
Base.@propagate_inbounds function Base.getindex(l::ArrayList, k::Int)
    @boundscheck 1 <= k <= length(l) || (_bad_index(l, (k,)); return _row(l.entries, 0, 0))
    _read(l, k)
end
# The entries of all its vectors, as one vector.
@inline _all_entries(l::ArrayList) = (from = _end_of(l, 0); _row(l.entries, from, _end_of(l, length(l)) - from))

# A literal [x, y] has a fixed number of names. Keep the arrays themselves,
# including repeated names. Each is then visible to compact like any other local.
const LiteralList = ArrayList{<:AbstractVector,<:Tuple}
@inline function ArrayList(rows::NTuple{N,V}, tag, before::Int = 0, n::Int = N) where {N,V}
    arena = first(rows).arena
    ArrayList{V,typeof(rows),typeof(tag),typeof(arena)}(arena, rows, tag, before, (n,))
end
@inline _read(l::LiteralList, k::Int) = @inbounds l.entries[l.before + k]
Base.@propagate_inbounds function Base.getindex(l::LiteralList, k::Int)
    @boundscheck 1 <= k <= length(l) || (_bad_index(l, (k,)); return first(l.entries))
    _read(l, k)
end
@inline _all_entries(l::LiteralList) = _joined(l.arena, _entry_type(l), l.entries)
@inline unstored(l::LiteralList) = ArrayList(map(unstored, l.entries), unstored(l.ends), l.before, length(l))

# Rows and views of one vector can overlap or repeat. Keep that vector visible
# to compact, and record each interval in it, without copying its contents.
const PartsList = ArrayList{<:AbstractVector,<:NamedTuple}
@inline _part(source, ::Val{:row}, before, n) = _row(source, before, n)
@inline _part(source, ::Val{:view}, before, n) = @inbounds view(source, before+1:before+n)
@inline function ArrayList(parts::NamedTuple, ends, before::Int, n::Int)
    source = parts.source
    V = typeof(_part(source, parts.kind, 0, 0))
    ArrayList{V,typeof(parts),typeof(ends),typeof(source.arena)}(source.arena, parts, ends, before, (n,))
end
@inline function _read(l::PartsList, k::Int)
    at = 2 * (l.before + k)
    _part(l.entries.source, l.entries.kind, _read(l.ends, at - 1), _read(l.ends, at))
end
Base.@propagate_inbounds function Base.getindex(l::PartsList, k::Int)
    @boundscheck 1 <= k <= length(l) || (_bad_index(l, (k,)); return _part(l.entries.source, l.entries.kind, 0, 0))
    _read(l, k)
end
@inline _all_entries(l::PartsList) = _stored_list(l.arena, _entry_type(l), l).entries
@inline unstored(l::PartsList) = ArrayList((source = unstored(l.entries.source), kind = l.entries.kind), unstored(l.ends), l.before, length(l))

@inline unstored(l::ArrayList) = ArrayList(unstored(l.entries), unstored(l.ends), l.before, length(l))
@inline _reserved(l::ArrayList) = _reserved(l.entries)
@inline own_copy(l::ArrayList) = _reserved(l) ? l : _stored_list(l.arena, _entry_type(l), l)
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
# Julia's copy of the list has its own identity and still names the same vectors.
@inline Base.copy(l::ArrayList) = ArrayList(l.entries, copy(l.ends), l.before, length(l))
@inline Base.setindex!(l::ArrayList, value, k::Int) = _needs_julias("a kernel replaces a vector in a list")
# A list and a vector of one that are the slot's own, for a name that holds either.
@inline owned(r::Row) = copy(r)
@inline owned(l::ArrayList) = l.entries isa ArenaArray ? l : _stored_list(l.arena, _entry_type(l), l)
@inline read_slice(l::ArrayList, k::Int, ::Val{1}) = l[k]
# One that is written before it is read.
@inline no_entries(arena::Arena, ::Type{Vector{T}}, ::Val{1}) where {T<:Number} =
    ArrayList(no_entries(arena, T, Val(1)), no_entries(arena, Int, Val(1)), 0, 0)

# In the order of the list. `sum(sum, list)` calls `sum` for a vector within that for the
# list. Julia gives up on the types where a method comes back to itself like that, so
# those for a list share none with those for a vector.
@inline Base.mapreduce(f, op, l::ArrayList; init = nothing) = _over_vectors(f, op, l, init)
@inline Base.sum(f, l::ArrayList; init = nothing) = _over_vectors(f, Base.add_sum, l, init)
@inline Base.prod(f, l::ArrayList; init = nothing) = _over_vectors(f, Base.mul_prod, l, init)
@inline Base.maximum(f, l::ArrayList; init = nothing) = _over_vectors(f, max, l, init)
@inline Base.minimum(f, l::ArrayList; init = nothing) = _over_vectors(f, min, l, init)
@inline _over_vectors(f, op, l, init) = _next_vectors(f, op, l, init, 1)
@inline function _over_vectors(f, op, l, ::Nothing)
    # Julia has no sum of no vectors either.
    length(l) == 0 && fail!(l.arena, EMPTY)
    _next_vectors(f, op, l, Base.reduce_first(op, f(l[1])), 2)
end
@inline function _next_vectors(f, op, l, total, from)
    for k in from:length(l)
        total = op(total, f(_read(l, k)))
    end
    total
end

# `reduce(vcat, list)`: a new vector. Like Julia it has no answer for an empty list.
@inline function Base.reduce(::typeof(vcat), l::ArrayList; init = nothing)
    init === nothing || return _joined(l.arena, promote_type(eltype(init), _entry_type(l)), (init, _all_entries(l)))
    length(l) == 0 && fail!(l.arena, EMPTY)
    _new_entries(l)
end
@inline _new_entries(l::ArrayList) = copy(_all_entries(l))
@inline _new_entries(l::Union{PartsList,LiteralList}) = _all_entries(l)
# The same where nobody writes to the result: the entries stand in it already.
@inline joined(f, op, x) = f(op, x)
@inline joined(::typeof(reduce), ::typeof(vcat), l::ArrayList) = (length(l) == 0 && fail!(l.arena, EMPTY); _in_place(l.entries, l))
# A list in the arena has no other list beside it in its arrays.
@inline _in_place(entries::ArenaArray, l) = entries
@inline _in_place(entries, l) = _all_entries(l)

# --- lists as inputs --------------------------------------------------------------------

# Lists in ordinary memory.
const HeapLists{T} = AbstractVector{<:AbstractVector{T}}
const NestedLists = Vector{<:Vector{<:Vector}}

# The numbers that say where the vectors of a packed list stand, with the vectors as the caller gave them. Code
# that compares arrays could tell those from the packed ones (one_array.jl). A slot gets the numbers alone.
struct PackedCounts{G} <: AbstractVector{Int}
    numbers::Vector{Int}
    given::G
end
Base.size(c::PackedCounts) = size(c.numbers)
Base.IndexStyle(::Type{<:PackedCounts}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(c::PackedCounts, i::Int) = c.numbers[i]
@inline _numbers_alone(c::PackedCounts) = c.numbers
@inline _numbers_alone(c) = c
@inline _before_packing(x) = x
@inline _before_packing(x, counts) = x
@inline _before_packing(x, counts::PackedCounts) = counts.given

"""
    FlatLists(lists)

[`Shared`](@ref) packs vectors of different lengths into `entries` and `ends`,
which a device can hold. For nested vectors, `entries` is another `FlatLists`.
"""
struct FlatLists{T,E<:AbstractVector{T},P<:AbstractVector{Int}} <: AbstractVector{AbstractVector{T}}
    entries::E
    ends::P
end
# `reduce(vcat, lists)` with `init` copies what it has for every list.
_end_to_end(::Type{T}, lists) where {T} = isempty(lists) ? T[] : convert(Vector{T}, reduce(vcat, lists))
function FlatLists(lists::Union{HeapLists{<:Number},NestedLists})
    entries = _end_to_end(eltype(eltype(lists)), lists)
    FlatLists(lists isa NestedLists ? FlatLists(entries) : entries, PackedCounts(cumsum(Int[length(x) for x in lists]), lists))
end
@inline _before_packing(l::FlatLists) = _before_packing(l, l.ends)
Base.size(l::FlatLists) = size(l.ends)
Base.getindex(l::FlatLists, k::Int) = view(l.entries, (k == 1 ? 0 : l.ends[k-1])+1:l.ends[k])

"""
    SlotLists(lists)

As an input of [`launch!`](@ref): `lists[slot]` is the list of vectors of one slot.
The vectors of all slots stand one after the other. `before` says how many of them
stand before those of each slot, and `count` how many it has.
"""
struct SlotLists{T,L<:FlatLists{T},P<:AbstractVector{Int}} <: AbstractVector{AbstractVector{AbstractVector{T}}}
    lists::L
    before::P
    count::P
end
function SlotLists(lists::AbstractVector{<:HeapLists{T}}) where {T<:Number}
    count = Int[length(x) for x in lists]
    SlotLists(FlatLists(_end_to_end(Vector{T}, lists)), PackedCounts(cumsum(count) .- count, lists), PackedCounts(count, lists))
end
@inline _before_packing(l::SlotLists) = _before_packing(l, l.before)
Base.size(l::SlotLists) = size(l.count)
Base.getindex(l::SlotLists, slot::Int) = [l.lists[l.before[slot]+k] for k in 1:l.count[slot]]

# --- a list from a comprehension -------------------------------------------------------

# The type of the numbers where values of type `T`, which may be a union, are the arena's
# vectors of numbers of one type that the buffers `B` have room for, else `nothing`.
function _list_entry(@nospecialize(B), @nospecialize(T))
    T !== Union{} && all(V -> isconcretetype(V) && V <: DeviceVector{<:Number}, Base.uniontypes(T)) || return nothing
    entry = eltype(first(Base.uniontypes(T)))
    all(V -> eltype(V) === entry, Base.uniontypes(T)) && any(b -> eltype(b) === entry, B.parameters) ? entry : nothing
end
@generated _vectors_of(::Arena{B}, ::Type{T}) where {B,T} = _list_entry(B, T)

# Only the item knows whether packing its vectors would lose a shared reference.
# Throw the same error for the CPU retry. A shader ends this item with THREW,
# whereas a call to _needs_julias refuses the shader for all items.
@noinline _cannot_pack(why::String) = throw(NeedsJulias(why))

# `[f(x) for x in xs]` whose values are vectors. Each vector goes right after the one
# before, and what else a value took is given back.
@inline function _collected_list(arena::Arena, ::Type{T}, g::Base.Generator, ::Type{V}) where {T,V}
    ends = allocate(arena, Int, (length(g.iter),))
    start, k = used(arena, T), 0
    status(arena) == 0 || return ArrayList(ArenaArray{T}(arena, 0, (0,)), ends, 0, 0)
    # What the iterator takes for the next value is given back with the rest.
    top = mark(arena)
    next = iterate(g.iter)
    while next !== nothing
        x, state = next
        # A vector from before this iteration can still have another name.
        # Packing a copy would hide later writes through either name.
        value = _compact(arena, top, _in_arena(g.f(x)), _move_each!)
        status(arena) == 0 || break
        top[_place(T, arena.buffers)] <= value.before || _cannot_pack("a comprehension keeps an existing vector")
        _write!(ends, used(arena, T) - start, k += 1)
        top = mark(arena)
        next = iterate(g.iter, state)
    end
    ArrayList(ArenaArray{T}(arena, start, (status(arena) == 0 ? used(arena, T) - start : 0,)), ends, 0, status(arena) == 0 ? length(ends) : 0)
end
const _PartVector{T} = Union{Row{T,1,<:ArenaArray},SubArray{T,1,<:ArenaArray{T,1},Tuple{UnitRange{Int}}}}
@inline _interval(r::Row) = (r.whole, r.before)
@inline _interval(v::SubArray) = (parent(v), first(only(parentindices(v))) - 1)
@inline function _collected_list(arena::Arena, ::Type{T}, g::Base.Generator, ::Type{V}) where {T,V<:_PartVector{T}}
    isconcretetype(V) || _needs_julias("a comprehension mixes rows and views")
    n = length(g.iter)
    places = allocate(arena, Int, (2n,))
    source, k = ArenaArray{T}(arena, 0, (0,)), 0
    if status(arena) == 0
        top = mark(arena)
        for x in g.iter
            value = _compact(arena, top, g.f(x), _move_each!)
            status(arena) == 0 || break
            whole, before = _interval(value)
            k == 0 || whole === source || _cannot_pack("a comprehension keeps parts of different vectors")
            source = whole
            _write!(places, before, k += 1)
            _write!(places, length(value), k += 1)
            top = mark(arena)
        end
    end
    parts = (; source, kind = V <: Row ? Val(:row) : Val(:view))
    ArrayList(parts, places, 0, status(arena) == 0 ? n : 0)
end
# Whether an iterator keeps arrays of the arena between two values. They would be lost. What
# it keeps can be of another type after the second value than after the first. One that goes
# on to further types counts as keeping some.
@inline _keeps_arrays(iter) = _keeps_arrays(typeof(iter), _kept_by(Base.promote_op(iterate, typeof(iter))))
@inline function _keeps_arrays(::Type{I}, ::Type{S}) where {I,S}
    S === Union{} && return false
    next = _kept_by(Base.promote_op(iterate, I, S))
    last = _kept_by(Base.promote_op(iterate, I, next))
    _may_keep(S) || _may_keep(next) || !(last <: Union{S,next})
end
# The type of what stands behind a result of `iterate`, none after the last value.
@generated _kept_by(::Type{R}) where {R} =
    Union{(V <: Tuple{Any,Any} && isconcretetype(V) ? fieldtype(V, 2) : Any for V in Base.uniontypes(R) if !(V <: Nothing))...}
@generated _may_keep(::Type{S}) where {S} = S !== Union{} && any(V -> !isconcretetype(V) || _has_arena(V), Base.uniontypes(S))
@inline _in_arena(x::ArenaArray) = x
@inline _in_arena(x::Unstored) = copy(x)
@inline _in_arena(x::SharedArray) = _needs_julias("a comprehension keeps a shared vector")
@inline _in_arena(x::AbstractVector) = _needs_julias("a comprehension keeps a wrapper of an array")

# --- a list from a plate ---------------------------------------------------------------

# The type of the entries where a cell's value of type `T` is a vector that the arena
# has room for, else `nothing`.
@generated _cell_entry(::Arena{B}, ::Type{T}) where {B,T} =
    T <: Vector{<:Number} && isconcretetype(T) && any(b -> eltype(b) === eltype(T), B.parameters) ? eltype(T) : _list_entry(B, T)

# A plate stores its cells one by one into something that it makes before the first. For
# vectors that is a list whose entries are nowhere yet: `ends` has for each of them the
# place where it ends, and after these, where it begins. Two final places
# describe the source of rows handed through unchanged, if any.
@inline function cell_list(arena::Arena, ::Type{T}, n::Int) where {T}
    places = allocate(arena, Int, (2n + 2,))
    status(arena) == 0 && _write!(places, -1, 2n + 1)
    ArrayList(ArenaArray{T}(arena, used(arena, T), (0,)), places, 0, status(arena) == 0 ? n : 0)
end
@inline write_in!(l::ArrayList, value, at::CartesianIndex{1}) = write_in!(l, value, at[1])
@inline function write_in!(l::ArrayList{<:Any,<:ArenaArray{T}}, value, at::Int) where {T}
    1 <= at <= length(l) || return value
    # The list is new, but a vector held by more than one cell need not be.
    v = _cell_vector(l, value)
    status(l.arena) == 0 || return value
    _write!(l.ends, v.before + length(v), at)
    _write!(l.ends, v.before, length(l) + at)
    value
end
@inline function _cell_vector(l::ArrayList{<:Any,<:ArenaArray{T}}, value::ArenaArray{T,1}) where {T}
    status(l.arena) == 0 && value.before < l.entries.before && _cannot_pack("a plate keeps an existing vector")
    value
end
@inline _cell_vector(l::ArrayList{<:Any,<:ArenaArray{T}}, value::SharedArray{T,1}) where {T} =
    _needs_julias("a plate keeps a shared vector")
@inline function _cell_vector(l::ArrayList{<:Any,<:ArenaArray{T}}, r::Row{T,1,<:ArenaArray}) where {T}
    # A plate that hands through the rows of one list already has its
    # entries. Keep the whole vector so the rows still have their identity.
    whole, at = r.whole, 2 * length(l) + 1
    whole.before >= l.entries.before && return copy(r)
    if status(l.arena) == 0
        from = _read(l.ends, at)
        if from == -1
            _write!(l.ends, whole.before, at)
            _write!(l.ends, length(whole), at + 1)
        elseif from != whole.before || _read(l.ends, at + 1) != length(whole)
            _cannot_pack("a plate keeps rows of different lists")
        end
    end
    ArenaArray{T}(l.arena, whole.before + r.before, r.dims)
end
@inline _cell_vector(l::ArrayList{<:Any,<:ArenaArray{T}}, value::SubArray{T,1,<:ArenaArray}) where {T} =
    _needs_julias("a plate keeps a view of an array")
@inline _cell_vector(l::ArrayList{<:Any,<:ArenaArray{T}}, value::AbstractVector) where {T} =
    store_all!(allocate(l.arena, T, size(value)), value)
# The vector that stands at a place of such a list, and the same at its new place, for
# `after_cell`. Anything else that a plate fills has none.
@inline _vector_at(cells, at) = nothing
@inline function _vector_at(l::ArrayList{<:Any,<:ArenaArray{T}}, at) where {T}
    before = _read(l.ends, length(l) + at[1])
    ArenaArray{T}(l.arena, before, (_read(l.ends, at[1]) - before,))
end
@inline _put_vector!(cells, at, ::Nothing) = nothing
@inline function _put_vector!(l::ArrayList, at, v::ArenaArray)
    _write!(l.ends, v.before + length(v), at[1])
    _write!(l.ends, v.before, length(l) + at[1])
    nothing
end

# Where the vectors follow each other they are the list. Something that later cells read
# can stand between them: then they are copied.
@inline function packed(l::ArrayList{<:Any,<:ArenaArray{T}}) where {T}
    arena, n = l.arena, length(l)
    # Without storage for a cell, its places are not written.
    status(arena) == 0 || return ArrayList(ArenaArray{T}(arena, 0, (0,)), l.ends, 0, 0)
    from, total, together = n == 0 ? 0 : _read(l.ends, n + 1), 0, true
    for k in 1:n
        first_entry = _read(l.ends, n + k)
        together &= first_entry == from + total
        total += _read(l.ends, k) - first_entry
    end
    source = _read(l.ends, 2n + 1)
    source == -1 || together && source == from && total == _read(l.ends, 2n + 2) ||
        _cannot_pack("a plate repeats or rearranges rows of a list")
    entries = together ? ArenaArray{T}(arena, from, (total,)) : allocate(arena, T, (total,))
    together || status(arena) == 0 || return ArrayList(ArenaArray{T}(arena, 0, (0,)), l.ends, 0, 0)
    done = 0
    for k in 1:n
        before = _read(l.ends, n + k)
        len = _read(l.ends, k) - before
        together || _store_each!(ArenaArray{T}(arena, entries.before + done, (len,)), ArenaArray{T}(arena, before, (len,)))
        _write!(l.ends, done += len, k)
    end
    ArrayList(entries, ArenaArray{Int}(arena, l.ends.before, (n,)), 0, n)
end
