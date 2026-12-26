# A partition of bound rows, in first-occurrence order. Rows within a group
# keep their input order. An empty order denotes the original row layout.
struct _BoundRowGroups
    lanes::Vector{Int}
    counts::Vector{Int}
    starts::Vector{Int}
    order::Vector{Int}
end

function _group_rows(groups::_BoundRowGroups, g)
    start = groups.starts[g]
    span = start:start + groups.counts[g] - 1
    isempty(groups.order) ? span : view(groups.order, span)
end

# A pure cell can still distinguish two objects a user-defined isequal treats
# alike. Use Julia identity for arbitrary bound values. A consumer can
# supply another projection when it proves a weaker equality suffices.
struct _BoundRowKey{T}
    value::T
end
Base.isequal(a::_BoundRowKey, b::_BoundRowKey) = a.value === b.value
Base.hash(a::_BoundRowKey, h::UInt) = hash(objectid(a.value), h)
_bound_row_key(x) = _BoundRowKey(x)
function _bound_value_projection(c)
    T = eltype(c)
    isconcretetype(T) && T <: Union{Bool,Base.BitInteger} ? identity : _bound_row_key
end
_bound_group_key(columns, i, projections) = map((c, f) -> f(c[i]), columns, projections)

# Single integer columns need no tuple or hash table when the entire key
# range fits in the row budget. Compute the span without machine overflow;
# after that check, subtracting machine residues gives the exact offset even
# for keys outside the range of Int.
function _bound_group_slots(columns::Tuple{AbstractVector{T}}, ::Tuple{typeof(identity)}) where {T<:Integer}
    # Other integer implementations need only their hash and equality; the
    # dense table uses exact conversion of coordinates to machine residues.
    (isconcretetype(T) && T <: Union{Bool,Base.BitInteger,BigInt}) || return Dict{T,Int}()
    x = only(columns)
    # A loop, not `extrema`: device arrays have their own (`ProceduresDevice`),
    # which dropped the compiled code of every caller.
    lo = hi = x[1]
    for i in 2:length(x)
        v = x[i]
        lo, hi = min(lo, v), max(hi, v)
    end
    span = big(hi) - big(lo)
    span < length(x) && return (lo % Int, zeros(Int, Int(span) + 1))
    Dict{T,Int}()
end
function _bound_group_slots(columns, projections)
    keytype = Base.promote_op(_bound_group_key, typeof(columns), Int, typeof(projections))
    Dict{keytype,Int}()
end

@inline function _bound_group_id!(slots::Tuple, columns, projections, i, next)
    lo, ids = slots
    slot = (only(columns)[i] % Int) - lo + 1
    @inbounds g = ids[slot]
    iszero(g) || return g
    @inbounds ids[slot] = next
    next
end
@inline _bound_group_id!(slots::Dict, columns::Tuple{AbstractVector{T}},
                         ::Tuple{typeof(identity)}, i, next) where {T<:Integer} =
    get!(slots, only(columns)[i], next)
@inline _bound_group_id!(slots::Dict, columns, projections, i, next) =
    get!(slots, _bound_group_key(columns, i, projections), next)

function _compute_row_groups(columns::Tuple, projections::Tuple)
    Base.require_one_based_indexing(columns...)
    n = length(first(columns))
    all(c -> length(c) == n, columns) || throw(DimensionMismatch("group key columns differ in length"))
    n == 0 && return _BoundRowGroups(Int[], Int[], Int[], Int[])
    slots = _bound_group_slots(columns, projections)
    _partition_bound_rows!(slots, columns, projections, n)
end

# Specialize the row scan once for the selected dense table or dictionary.
function _partition_bound_rows!(slots, columns, projections, n)
    lanes, counts, ids = Int[], Int[], Int[]
    for i in 1:n
        next = length(lanes) + 1
        g = _bound_group_id!(slots, columns, projections, i, next)
        if g == next
            push!(lanes, i)
            push!(counts, 0)
        elseif isempty(ids) && g != length(lanes)
            # First revisit after a different group. All previous rows were
            # contiguous, so their group IDs follow from the counts.
            resize!(ids, n)
            for j in eachindex(lanes)
                fill!(view(ids, lanes[j]:lanes[j] + counts[j] - 1), j)
            end
        end
        counts[g] += 1
        isempty(ids) || (ids[i] = g)
    end
    starts = similar(lanes)
    start = 1
    for g in eachindex(counts)
        starts[g] = start
        start += counts[g]
    end
    if isempty(ids)
        return _BoundRowGroups(lanes, counts, starts, ids)
    end
    order = similar(ids)
    cursor = copy(starts)
    @inbounds for i in eachindex(ids)
        g = ids[i]
        order[cursor[g]] = i
        cursor[g] += 1
    end
    _BoundRowGroups(lanes, counts, starts, order)
end

# A binding may visit the same index in the data prefix, the residual plate,
# and several statistics. Identity keys last only for that preparation.
const _ROW_GROUP_CACHE = :ReactiveKernels_bound_row_groups
_with_row_groups(f) = task_local_storage(f, _ROW_GROUP_CACHE, IdDict{Any,_BoundRowGroups}())
function _bound_row_groups(columns::Tuple, projections = map(_ -> identity, columns))
    cache = get(task_local_storage(), _ROW_GROUP_CACHE, nothing)
    cache === nothing && return _compute_row_groups(columns, projections)
    get!(cache::IdDict{Any,_BoundRowGroups}, (columns, projections)) do
        _compute_row_groups(columns, projections)
    end
end
