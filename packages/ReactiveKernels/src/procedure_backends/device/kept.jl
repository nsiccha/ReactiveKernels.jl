# Values that stay in a slot's storage from one launch to the next. They are the
# first entries of its share of each buffer, at places that are the same in every
# slot, and a run takes its storage after them. An input that is kept is read
# where it is. A result that is kept moves to its place, unless it is there: an
# array the method did not touch costs nothing, nor does one that it updated in
# place, if the array's place is where a result goes.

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
# Updated in place where it is kept only if that is the place of a result as well.
# Otherwise the launch would change a value that it was only given to read.
@inline load_updated(arena::Arena, k::KeptNumber, results) = load(arena, k)
@inline load_updated(arena::Arena, k::Kept, results) = (a = load(arena, k); _is_written(k, results) ? a : own_copy(a))
@inline _is_written(k::Kept, result) = false
@inline _is_written(k::Kept{T}, result::Kept{T}) where {T} = result.before == k.before
@generated _is_written(k::Kept, results::Several) = Expr(:block, Expr(:meta, :inline),
    foldr((j, rest) -> :(_is_written(k, getfield(results, $j)) || $rest), 1:fieldcount(results); init = false))

# A result that is in the place of another one, which may be written first, is
# copied to the storage after all places. So is one that Base has wrapped.
@inline _there(k::Kept, value) = false
@inline _there(k::Kept{T}, value::ArenaArray{T}) where {T} = value.before == k.before
@inline _clear(k::Kept, value) = false
@inline _clear(k::Kept, value::SharedArray) = true
@inline _clear(k::Kept{T}, value::ArenaArray{T}) where {T} = _reserved(value) || _there(k, value) || value.before >= k.all
@inline ready_result!(arena::Arena, k::KeptNumber, value::Number) = _holds_no_array(value)
@inline function ready_result!(arena::Arena, k::Kept, value::AbstractArray)
    _reserved(value) || size(value) == k.dims || fail!(arena, WRONG_SHAPE)
    _holds_no_array(_clear(k, value) ? value : _stored_in(arena, value))
end
@inline ready_result!(arena::Arena, s::Several, value::Several) = _ready_each!(arena, s, value)
@generated function _ready_each!(arena, s::Several, value::Several)
    partners = _partners(s, value)
    partners === nothing && return _no_partners(s, value)
    made = Expr(:tuple, (:(ready_result!(arena, getfield(s, $j), getfield(value, $k))) for (k, j) in enumerate(partners))...)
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
@inline _is_written(k::Kept, b::Both) = _is_written(k, b.kept)
@inline ready_result!(arena::Arena, b::Both, value) =
    (fits_result!(arena, b.array, value); ready_result!(arena, b.kept, value))
@inline deliver!(arena::Arena, b::Both, value) = deliver!(arena, b.array, value)
@inline settle!(arena::Arena, b::Both, value) = settle!(arena, b.kept, value)
_check_slots(slots::Int, b::Both) = _check_slots(slots, b.array)

# --- before a launch, and between two ----------------------------------------------

# The places of the values in `keep` and the entries of each type they take in all.
# The types are the declared ones, so only the size of an example counts.
struct _Room
    type::DataType
    dims::Tuple
    before::Int
end
function _places(p::Procedure, types::Tuple, keep::NamedTuple)
    counts = zeros(Int, length(types))
    of(T) = findfirst(==(T), types)::Int
    function take(name, @nospecialize(T), x)
        if T <: Number && x isa Number || T <: Array{<:Number} && x isa AbstractArray && ndims(x) == ndims(T)
            k = of(eltype(T))
            counts[k] += length(x)
            return _Room(eltype(T), size(x), counts[k] - length(x))
        end
        T <: Several && x isa Several && isconcretetype(T) || _not_kept(p, name, T, x)
        partners = _partners(typeof(x), T)
        partners === nothing && _not_kept(p, name, T, x)
        rooms = Tuple(take(name, F, x[j]) for (F, j) in zip(fieldtypes(T), partners))
        T <: NamedTuple ? NamedTuple{fieldnames(T)}(rooms) : rooms
    end
    placed(r::_Room) = Kept{r.type,length(r.dims)}(r.before, r.dims, counts[of(r.type)])
    placed(rooms) = map(placed, rooms)
    names = keys(keep)
    for n in names
        any(v -> v.name === n, p.variables) || throw(ProcedureError("procedure `", p.name, "` has no value `", n, "` to keep"))
    end
    taken = map((n, x) -> take(n, Procedures.type_of(p, n), x), names, values(keep))
    NamedTuple{names}(map(placed, taken)), Tuple(counts)
end
_not_kept(p, name, @nospecialize(T), x) = throw(ProcedureError("procedure `", p.name, "` cannot keep `", name, "`, a ", T,
    ", with an example of the type ", typeof(x), ": it keeps numbers, arrays and tuples of them, and the example has the same form"))
_parts(x::NamedTuple) = string("the names ", keys(x))
_parts(x::Tuple) = string(length(x), " parts")
# The entries of `x` in the order of `k`: by name for two named tuples.
function _in_order(k::Several, x::Several)
    partners = _partners(typeof(x), typeof(k))
    partners === nothing && throw(DimensionMismatch(string("a value with ", _parts(x), " for one with ", _parts(k))))
    Tuple(x[j] for j in partners)
end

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
    foreach((j, y) -> _keep_everywhere!(buffers, slots, j, y), Tuple(k), _in_order(k, x))
_keep!(buffers::Tuple, slots::Int, k::Several, x::Several) = foreach((j, y) -> _keep!(buffers, slots, j, y), Tuple(k), _in_order(k, x))
function _read_kept!(to::AbstractArray, buffers::Tuple, slots::Int, k::Kept)
    _entries_of(k) == 0 || permutedims!(reshape(to, _entries_of(k), slots), _kept_block(buffers, slots, k), (2, 1))
    to
end
_read_kept!(to::Several, buffers::Tuple, slots::Int, k::Several) =
    (foreach((a, j) -> _read_kept!(a, buffers, slots, j), _in_order(k, to), Tuple(k)); to)
# Whether an array can take what the slots keep. One without a size to keep is an
# array that the method only reserved, and leaves its destination as it is.
_check_room(to, slots, k) = nothing
_check_room(to::AbstractArray, slots, k::Kept) = _entries_of(k) == 0 || size(to) == (k.dims..., slots) || throw(DimensionMismatch(
    "an array of the size $(size(to)) for a value of the size $(k.dims) that each of $slots slots keeps"))
_check_room(to::Several, slots, k::Several) = foreach((a, j) -> _check_room(a, slots, j), _in_order(k, to), Tuple(k))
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
