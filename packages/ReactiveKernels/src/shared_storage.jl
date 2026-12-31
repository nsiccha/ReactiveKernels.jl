# Whether two arrays may share memory. RK asks before it fills an array of an earlier
# call, cell or pass again, because a value still in use may be stored there.
#
# `Base.mightalias` alone does not answer this. It compares what `Base.dataids`
# gives for each array, and an array type without a method of its own gives only
# itself. `Base.mightalias(x, Diagonal(x))` is false up to Julia 1.13,
# `Base.mightalias(x, Symmetric(x))` up to 1.11, and an array type of a user or of
# a package is rarely more careful. Of such a type, `_shares_storage` compares the
# arrays it stores (`_into_fields_alias`).

# Whether an array of type `T` may store an array that `Base.dataids` does not name.
function _hides_array(@nospecialize(T))
    T <: Union{Array,BitArray,AbstractRange} && return false
    T isa DataType && isconcretetype(T) || return true
    isbitstype(T) && return false
    T <: Union{SubArray,Base.ReshapedArray,Base.ReinterpretArray,Adjoint,Transpose} &&
        return _any_field(_field_hides_array, T)
    _any_field(F -> !isbitstype(F) && !(F <: Union{Symbol,AbstractString,Type,Module}), T)
end
# `any` of the types of its fields. Packages extend `any`, and a new method would
# discard the compiled code of its callers here.
function _any_field(f, @nospecialize(T))
    for i in 1:fieldcount(T)
        f(fieldtype(T, i))::Bool && return true
    end
    false
end
# `Base.dataids` of a view, a reshape or a transpose is that of the arrays in it.
_field_hides_array(@nospecialize(F)) =
    F isa DataType && F <: Tuple ? _any_field(_field_hides_array, F) :
    F <: AbstractArray && _hides_array(F)
# The answer depends on the type alone, so it is a constant where a caller compiles.
@generated _hides_storage(::Type{T}) where {T} = _hides_array(T)

@inline _shares_storage(a::A, b::B) where {A<:AbstractArray,B<:AbstractArray} =
    Base.mightalias(a, b) || _same_array(a, b) ||
    (_hides_storage(B) ? _into_fields_alias(_ComparedArray(a), b, nothing) :
     _hides_storage(A) && _into_fields_alias(_ComparedArray(b), a, nothing))

# From Julia 1.11 on, `Base.mightalias(x, x)` is false for an empty `x`, which can grow.
@inline _same_array(a::A, b::A) where {A<:Array} = a === b
@inline _same_array(a, b) = false

# The identities by which arrays inside containers are compared: `Base.dataids`. From
# Julia 1.11 on, that is the same for all empty arrays of a type which never had an
# entry, because they stand on one empty memory. Such an array counts by itself: it
# shares nothing with another one, but the same array in two places can grow. A view or
# a transpose counts as the array it reads, and a `BitArray` as the vector of its bits,
# which a reshape shares. An empty `Dict` holds such memories, not arrays, and takes new
# ones when it grows: two of them count as sharing, which costs a copy.
@inline _storage_identities(a) = Base.dataids(a)
@static if isdefined(Core, :Memory)
    @inline _storage_identities(a::Array) =
        isempty(a.ref.mem) ? (objectid(a),) : Base.dataids(a)
end
@inline _storage_identities(a::BitArray) = _storage_identities(a.chunks)
@inline _storage_identities(a::Union{Base.ReshapedArray,Base.ReinterpretArray,Adjoint,Transpose}) =
    _storage_identities(parent(a))
@inline _storage_identities(a::SubArray) =
    (_storage_identities(parent(a))..., _index_identities(a.indices...)...)
@inline _index_identities() = ()
@inline _index_identities(index, rest...) =
    (_storage_identities(index)..., _index_identities(rest...)...)

# Whether two values share memory in any array inside them. Two that both hold arrays
# in containers are compared by the identities of all their arrays
# (`_storage_identities`), so two disjoint views of one array count as sharing.
@inline function _any_storage_shared(a::A, b::B) where {A,B}
    (isbitstype(A) || isbitstype(B)) && return false
    # What can hold itself, as a vector of anything, is searched with a note of what was seen.
    _is_plain_array(A) && !_holds_itself(B) && return _replicated_alias(a, b)
    _is_plain_array(B) && !_holds_itself(A) && return _replicated_alias(b, a)
    held = _storage_ids!(Set{UInt}(), a, Base.IdSet{Any}())
    !isempty(held) && !isdisjoint(held, _storage_ids!(Set{UInt}(), b, Base.IdSet{Any}()))
end
_is_plain_array(::Type{T}) where {T} =
    T <: AbstractArray && isbitstype(eltype(T)) && !_hides_storage(T)
function _storage_ids!(ids::Set{UInt}, @nospecialize(value), seen)
    T = typeof(value)
    (isbitstype(T) || value isa _CodeObject || value isa _NoStorage && !(value isa Function)) && return ids
    value isa GlobalRef && return isdefined(value.mod, value.name) ?
        _storage_ids!(ids, getglobal(value.mod, value.name), seen) : ids
    if ismutable(value)
        value in seen && return ids
        push!(seen, value)
    end
    value isa AbstractArray && union!(ids, _storage_identities(value))
    if value isa _ElementStorage
        isbitstype(eltype(value)) && return ids
        for i in eachindex(value)
            isassigned(value, i) && _storage_ids!(ids, value[i], seen)
        end
    else
        for i in 1:nfields(value)
            isdefined(value, i) && _storage_ids!(ids, getfield(value, i), seen)
        end
    end
    ids
end

# The array that the walk over the fields of another one looks for. It is compared with
# each array there by this same question, so with a plain one by `Base.mightalias`.
# `prepare_into` asks more of its destination (`_into_storage_overlap`).
struct _ComparedArray{A<:AbstractArray}
    array::A
end

# Whether a step may keep `result`, which its operation just returned for `args`, as
# the array its later calls fill. It may not where that is an array of the caller:
# `A * x` is `x` itself for a matrix type whose product returns its argument.
# It stays a call of its own, which the proof for workers knows (`_worker_result_read`).
@noinline _keeps_result(op, result, args) = !_replicated_aliases(result, args)
@inline _keeps_result(op, result, args::Tuple{Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle}}) = true
