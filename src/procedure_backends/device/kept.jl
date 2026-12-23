# Values that stay in a slot's storage from one launch to the next. They are the
# first entries of its share of each buffer, at places that are the same in every
# slot, and a run takes its storage after them. An input that is kept is read
# where it is. A result that is kept moves to its place, unless it is there: an
# array the method did not touch, or updated in place, costs nothing.

"""
    Kept{T,N}

Where every slot keeps one array of entries `T`, or one number when `N` is 0.
[`prepare_device`](@ref) makes them; as an input or a result of [`launch!`](@ref)
one stands for the value itself.
"""
struct Kept{T,N}
    before::Int
    dims::NTuple{N,Int}
    # The entries of type `T` that a slot keeps in all.
    all::Int
end
const KeptNumber{T} = Kept{T,0}
@inline _kept_array(arena::Arena, k::Kept{T}) where {T} = ArenaArray{T}(arena, k.before, k.dims)
@inline load(arena::Arena, k::Kept) = _kept_array(arena, k)
@inline load(arena::Arena, k::KeptNumber) = _read(_kept_array(arena, k), 1)

# A result that is in the place of another one, which may be written first, is
# copied to the storage after all places. So is one that Base has wrapped.
@inline _there(k::Kept, value) = false
@inline _there(k::Kept{T}, value::ArenaArray{T}) where {T} = value.before == k.before
@inline _clear(k::Kept, value) = false
@inline _clear(k::Kept, value::SharedArray) = true
@inline _clear(k::Kept{T}, value::ArenaArray{T}) where {T} = _reserved(value) || _there(k, value) || value.before >= k.all
@inline ready_result!(arena::Arena, k::KeptNumber, value::Number) = value
@inline function ready_result!(arena::Arena, k::Kept, value::AbstractArray)
    _reserved(value) || size(value) == k.dims || fail!(arena, WRONG_SHAPE)
    _clear(k, value) ? value : _stored_in(arena, value)
end
@inline ready_result!(arena::Arena, s::Several, value::Several) = _ready_each!(arena, s, value)
@generated function _ready_each!(arena, s::Several, value::Several)
    fieldcount(s) == fieldcount(value) || return :(throw(DimensionMismatch("tuples of different lengths meet")))
    made = Expr(:tuple, (:(ready_result!(arena, getfield(s, $k), getfield(value, $k))) for k in 1:fieldcount(s))...)
    Expr(:block, Expr(:meta, :inline), value <: NamedTuple ? :(NamedTuple{$(fieldnames(value))}($made)) : made)
end

@inline deliver!(arena::Arena, ::Kept, value) = nothing
@inline deliver!(arena::Arena, ::Kept, ::Number) = nothing
@inline deliver!(arena::Arena, ::Kept, ::AbstractArray) = nothing
@inline settle!(arena::Arena, k::KeptNumber, value::Number) = _write!(_kept_array(arena, k), value, 1)
@inline function settle!(arena::Arena, k::Kept, value::AbstractArray)
    _reserved(value) || _there(k, value) || _store_each!(_kept_array(arena, k), value)
    nothing
end
@inline settle!(arena::Arena, s::Several, value::Several) = _each(settle!, arena, s, value)

# A result that is kept and also written to an array of all slots.
struct Both{K,A}
    kept::K
    array::A
end
@inline _on_slot(b::Both, slot) = Both(b.kept, _on_slot(b.array, slot))
@inline ready_result!(arena::Arena, b::Both, value) =
    (fits_result!(arena, b.array, value); ready_result!(arena, b.kept, value))
@inline deliver!(arena::Arena, b::Both, value) = deliver!(arena, b.array, value)
@inline settle!(arena::Arena, b::Both, value) = settle!(arena, b.kept, value)
_check_slots(slots::Int, b::Both) = _check_slots(slots, b.array)

# --- before a launch, and between two ----------------------------------------------

# The places of the values in `keep`, one example each, and the entries of each
# type they take in all.
function _places(p::Procedure, types::Tuple, keep::NamedTuple)
    counts = zeros(Int, length(types))
    of(T) = something(findfirst(==(T), types), 0)
    take(name, x::Union{Number,AbstractArray}) = (k = of(eltype(x)); k == 0 && _not_kept(p, name, x);
        before = counts[k]; counts[k] += length(x); (x, before))
    take(name, x::Several) = map(y -> take(name, y), x)
    take(name, x) = _not_kept(p, name, x)
    placed(t::Tuple{Union{Number,AbstractArray},Int}) = Kept{eltype(t[1]),ndims(t[1])}(t[2], size(t[1]), counts[of(eltype(t[1]))])
    placed(t) = map(placed, t)
    names = keys(keep)
    for n in names
        any(v -> v.name === n, p.variables) || throw(ProcedureError("procedure `", p.name, "` has no value `", n, "` to keep"))
    end
    taken = map(take, names, values(keep))
    NamedTuple{names}(map(placed, taken)), Tuple(counts)
end
_not_kept(p, name, x) = throw(ProcedureError("procedure `", p.name, "` cannot keep `", name, "`, a ", typeof(x),
    ": only numbers, arrays and tuples of them"))

# What all slots keep in one place: a matrix with one row per slot.
function _kept_block(buffers::Tuple, slots::Int, k::Kept{T}) where {T}
    n = prod(k.dims; init = 1)
    reshape(view(_buffer(T, buffers), k.before*slots+1:(k.before+n)*slots), slots, n)
end
_entries_of(k::Kept) = prod(k.dims; init = 1)
function _keep!(buffers::Tuple, slots::Int, k::Kept, x::AbstractArray)
    size(x) == (k.dims..., slots) || throw(DimensionMismatch(
        "an array of the size $(size(x)) for a value of the size $(k.dims) that each of $slots slots keeps"))
    _entries_of(k) == 0 || permutedims!(_kept_block(buffers, slots, k), reshape(x, _entries_of(k), slots), (2, 1))
    nothing
end
_keep!(buffers::Tuple, slots::Int, k::Kept, x::Shared) = _keep_everywhere!(buffers, slots, k, x.array)
_keep!(buffers::Tuple, slots::Int, k::KeptNumber, x::Number) = _keep_everywhere!(buffers, slots, k, x)
# One value for all slots.
_keep_everywhere!(buffers::Tuple, slots::Int, k::KeptNumber, x::Number) = (fill!(_kept_block(buffers, slots, k), x); nothing)
function _keep_everywhere!(buffers::Tuple, slots::Int, k::Kept, x::AbstractArray)
    size(x) == k.dims || throw(DimensionMismatch(
        "an array of the size $(size(x)) for a value of the size $(k.dims) that each slot keeps"))
    _entries_of(k) == 0 || (_kept_block(buffers, slots, k) .= reshape(x, 1, _entries_of(k)))
    nothing
end
_keep_everywhere!(buffers::Tuple, slots::Int, k::Several, x::Several) =
    foreach((j, y) -> _keep_everywhere!(buffers, slots, j, y), Tuple(k), Tuple(x))
_keep!(buffers::Tuple, slots::Int, k::Several, x::Several) = foreach((j, y) -> _keep!(buffers, slots, j, y), Tuple(k), Tuple(x))
function _read_kept!(to::AbstractArray, buffers::Tuple, slots::Int, k::Kept)
    _entries_of(k) == 0 || permutedims!(reshape(to, _entries_of(k), slots), _kept_block(buffers, slots, k), (2, 1))
    to
end
_read_kept!(to::Several, buffers::Tuple, slots::Int, k::Several) =
    (foreach((a, j) -> _read_kept!(a, buffers, slots, j), Tuple(to), Tuple(k)); to)
# Whether an array can take what the slots keep. One without a size to keep is an
# array that the method only reserved, and leaves its destination as it is.
_check_room(to, slots, k) = nothing
_check_room(to::AbstractArray, slots, k::Kept) = _entries_of(k) == 0 || size(to) == (k.dims..., slots) || throw(DimensionMismatch(
    "an array of the size $(size(to)) for a value of the size $(k.dims) that each of $slots slots keeps"))
_check_room(to::Several, slots, k::Several) = foreach((a, j) -> _check_room(a, slots, j), Tuple(to), Tuple(k))
_room_for(buffers, slots, k::Kept{T}) where {T} = similar(_buffer(T, buffers), T, (k.dims..., slots))
_room_for(buffers, slots, k::Several) = map(j -> _room_for(buffers, slots, j), k)

"""
    keep!(method::DeviceMethod, name, value)

Set what every slot keeps under `name`. `value` has the slots as its last axis;
a number, or an array as [`Shared`](@ref), is for all of them. See `keep` of
[`prepare_device`](@ref).
"""
keep!(m::DeviceMethod, name::Symbol, value) = (_keep!(m.buffers, m.slots, m.kept[name], value); nothing)

"""
    kept(method::DeviceMethod, name)

What the slots keep under `name`, as a new array with the slots as its last axis.
"""
kept(m::DeviceMethod, name::Symbol) = _read_kept!(_room_for(m.buffers, m.slots, m.kept[name]), m.buffers, m.slots, m.kept[name])

# One launch may name a kept value once among its inputs and once among its
# results: two inputs in one place would change with each other.
@generated function _kept_places(x)
    found = Any[]
    walk(T, code) = T <: Kept ? push!(found, code) : T <: Both ? walk(fieldtype(T, :kept), :($code.kept)) :
        T <: Several ? foreach(k -> walk(fieldtype(T, k), :(getfield($code, $k))), 1:fieldcount(T)) : nothing
    walk(x, :x)
    Expr(:tuple, (:(_place_number($code)) for code in found)...)
end
_place_number(k::Kept{T}) where {T} = _entries_of(k) == 0 ? (T, -1) : (T, k.before)
_once_each(x::Tuple) = _all_apart(_kept_places(x))
_all_apart(::Tuple{}) = nothing
function _all_apart(places::Tuple)
    for i in 2:length(places), j in 1:i-1
        places[i] === places[j] && last(places[i]) >= 0 &&
            throw(ArgumentError("one launch names a kept value twice among its inputs or among its results"))
    end
end
