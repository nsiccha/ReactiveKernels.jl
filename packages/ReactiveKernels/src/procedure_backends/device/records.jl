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
# Whether buffers of the entry types of `B` have room for entries of type `T`. A
# field without content, such as `nothing`, takes none.
_has_room(@nospecialize(B), @nospecialize(T)) = any(V -> eltype(V) === T, B.parameters) ||
    _is_record(T) && all(F -> Base.issingletontype(F) || _has_room(B, F), fieldtypes(T))
@generated _holds(::Arena{B}, ::Type{T}) where {B,T} = _has_room(B, T)
@generated _in_fields(::Type{T}) where {T} = _is_record(T)
# The types of the numbers in a value of type `T`.
_number_types(@nospecialize(T)) = !_is_record(T) ? Any[T] :
    reduce(vcat, (_number_types(F) for F in fieldtypes(T) if !Base.issingletontype(F)); init = Any[])

"""
    RecordArray{T,N}

An array of records of type `T` in an [`Arena`](@ref): an array of the same size for
each field of `T`, which for a field that is a record is such an array again.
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

@inline _no_dims(dims::Dims) = map(_ -> 0, dims)
_for_fields(f, @nospecialize(T)) = Expr(:tuple, (Base.issingletontype(F) ? SameEntries{F}() : f(F, k) for (k, F) in enumerate(fieldtypes(T)))...)
# When one field finds no storage, no entry is in reach.
@generated _allocate_fields(arena::Arena, ::Type{T}, dims::Dims) where {T} = Expr(:block, Expr(:meta, :inline),
    :(fields = $(_for_fields((F, k) -> :(allocate(arena, $F, dims)), T))),
    :(RecordArray{T}(arena, fields, status(arena) == 0 ? dims : _no_dims(dims))))
@generated _no_fields(arena::Arena, ::Type{T}, rank::Val{N}) where {T,N} = Expr(:block, Expr(:meta, :inline),
    :(RecordArray{T}(arena, $(_for_fields((F, k) -> :(no_entries(arena, $F, rank)), T)), $(ntuple(_ -> 0, N)))))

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
@generated _blank(::Type{T}) where {T} = Expr(:block, Expr(:meta, :inline), Base.issingletontype(T) ? QuoteNode(T.instance) :
    _is_record(T) ? Expr(:new, T, (:(_blank($F)) for F in fieldtypes(T))...) : :(zero(T)))
