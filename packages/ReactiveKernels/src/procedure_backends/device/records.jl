# Arrays of tuples, named tuples and other plain records in an arena: one array per
# field, since the arena has a buffer only for each type of number.

# A plain value made of others: it is stored field by field. A number is stored whole,
# also a complex one.
_is_record(@nospecialize(T)) = isbitstype(T) && !(T <: Number) && !isprimitivetype(T) && fieldcount(T) > 0 && !_has_arena(T)
# An array in an arena is plain data where the buffers are, as in a shader. Its entries
# are elsewhere, so storing its fields would not keep them. A type can have itself as the
# type of a field, as `DataType` does.
_has_arena(@nospecialize(T), around = ()) = T <: Arena || isconcretetype(T) && isstructtype(T) && !(T <: Array) && !(T in around) &&
    any(F -> _has_arena(F, (around..., T)), fieldtypes(T))

# A tuple can hold an array of this slot. Store its position and shape, so
# two fields that name the same array still do after reading either record.
_array_record(@nospecialize(T)) = T <: Union{Tuple,NamedTuple} && isconcretetype(T) && _has_arena(T) &&
    all(F -> F <: ArenaArray || !_has_arena(F) || _array_record(F), fieldtypes(T))
_stored_record(@nospecialize(T)) = _is_record(T) || _array_record(T)
# Whether buffers of the entry types of `B` have room for entries of type `T`. A
# field without content, such as `nothing`, takes none.
_has_room(@nospecialize(B), @nospecialize(T)) = any(V -> eltype(V) === T, B.parameters) ||
    _stored_record(T) && all(F -> Base.issingletontype(F) || _has_room(B, F <: ArenaArray ? Int : F), fieldtypes(T))
@generated _holds(::Arena{B}, ::Type{T}) where {B,T} = _has_room(B, T)
@generated _in_fields(::Type{T}) where {T} = _stored_record(T)
# The types of the numbers in a value of type `T`.
_number_types(@nospecialize(T)) = !_is_record(T) ? Any[T] :
    reduce(vcat, (_number_types(F) for F in fieldtypes(T) if !Base.issingletontype(F)); init = Any[])

"""
    RecordArray{T,N}

An array of records of type `T` in an [`Arena`](@ref): an array of the same size for
each field of `T`. A record field has a `RecordArray` of its own. For an array
of the slot, the field holds its position and dimensions in the integer buffer.
"""
struct RecordArray{T,N,P<:Tuple,A<:Arena} <: AbstractArray{T,N}
    arena::A
    fields::P
    dims::NTuple{N,Int}
end
@inline RecordArray{T}(arena::A, fields::P, dims::NTuple{N,Int}) where {T,N,P<:Tuple,A<:Arena} =
    RecordArray{T,N,P,A}(arena, fields, dims)
# The array of a field without content.
struct SameEntries{T} end

# One position and N lengths per record. Reshaping the records preserves
# their linear order, so the positions themselves need no reshaping.
struct ArrayEntries{T,N,A<:Arena}
    places::ArenaArray{Int,1,A}
end
# A broadcast mask and a dense Bool array look alike in the slot. Julia
# may copy the former on conversion and choose different methods for them.
@inline function _check_record_array(arena, ::Type{T}) where {T}
    T === Bool && status(arena) == 0 && _needs_julias("a record holds a Bool array that may be a BitArray")
    nothing
end
@inline function _array_entries(arena::A, ::Type{<:ArenaArray{T,N}}, shape) where {T,N,A}
    # Even an empty outer array has an element type. A placeholder has no value yet.
    shape isa Val || _check_record_array(arena, T)
    places = shape isa Val ? no_entries(arena, Int, Val(1)) : allocate(arena, Int, ((N + 1) * _entries(shape),))
    ArrayEntries{T,N,A}(places)
end
@inline function _read(field::ArrayEntries{T,N}, i::Int) where {T,N}
    at = (i - 1) * (N + 1) + 1
    ArenaArray{T}(field.places.arena, _read(field.places, at), ntuple(d -> _read(field.places, at + d), Val(N)))
end
@inline function _write!(field::ArrayEntries{T,N}, x::ArenaArray{T,N}, i::Int) where {T,N}
    x.arena === field.places.arena || _needs_julias("a record holds an array from another slot")
    # Distinct empty arrays can have the same position. Their identity is
    # then known only in Julia. A failed allocation already has its status.
    isempty(x) && status(x.arena) == 0 && _needs_julias("a record keeps an empty array")
    at = (i - 1) * (N + 1) + 1
    _write!(field.places, x.before, at)
    for d in 1:N
        _write!(field.places, x.dims[d], at + d)
    end
    nothing
end
@inline _reserved(field::ArrayEntries) = _reserved(field.places)
@inline _at_same_place(field::ArrayEntries, dims::Dims) = field

@inline _no_dims(dims::Dims) = map(_ -> 0, dims)
_for_fields(@nospecialize(T), shape, f) = Expr(:tuple, (Base.issingletontype(F) ? SameEntries{F}() :
    F <: ArenaArray ? :(_array_entries(arena, $F, $shape)) : :($f(arena, $F, $shape)) for F in fieldtypes(T))...)
# When one field finds no storage, no entry is in reach.
@generated _allocate_fields(arena::Arena, ::Type{T}, dims::Dims) where {T} = Expr(:block, Expr(:meta, :inline),
    :(fields = $(_for_fields(T, :dims, :allocate))),
    :(RecordArray{T}(arena, fields, status(arena) == 0 ? dims : _no_dims(dims))))
@generated _no_fields(arena::Arena, ::Type{T}, rank::Val{N}) where {T,N} = Expr(:block, Expr(:meta, :inline),
    :(RecordArray{T}(arena, $(_for_fields(T, :rank, :no_entries)), $(ntuple(_ -> 0, N)))))

@inline _read(::SameEntries{T}, i::Int) where {T} = T.instance
@inline _write!(::SameEntries, value, i::Int) = nothing
# A buffer of records in a shader reads a field without content like its other fields.
@inline _get(::SameEntries{T}, i::Int) where {T} = T.instance
@inline _set!(::SameEntries, value, i::Int) = nothing
@generated _read(a::RecordArray{T}, i::Int) where {T} = Expr(:block, Expr(:meta, :inline),
    Expr(:new, T, (:(_read(getfield(a.fields, $k), i)) for k in 1:fieldcount(T))...))
@generated _write!(a::RecordArray{T}, value, i::Int) where {T} = Expr(:block, Expr(:meta, :inline), :(record = convert(T, value)),
    (:(_write!(getfield(a.fields, $k), getfield(record, $k), i)) for k in 1:fieldcount(T))..., nothing)
@inline _reserved(::SameEntries) = false
@generated _reserved(a::RecordArray{T}) where {T} =
    Expr(:block, Expr(:meta, :inline), foldr((k, rest) -> :(_reserved(getfield(a.fields, $k)) || $rest), 1:fieldcount(T); init = false))

# What an index out of range reads: zero in every number.
@generated _blank(arena, ::Type{T}) where {T} = Expr(:block, Expr(:meta, :inline), Base.issingletontype(T) ? QuoteNode(T.instance) :
    T <: ArenaArray ? :(ArenaArray{$(eltype(T))}(arena, 0, $(ntuple(_ -> 0, ndims(T))))) :
    _stored_record(T) ? Expr(:new, T, (:(_blank(arena, $F)) for F in fieldtypes(T))...) : :(zero(T)))
