# Sorting in the arena: `sort`, `sort!` and `sortperm` of a vector, and what is made
# of them. Runs of 1, 2, 4, … entries are merged in pairs, back and forth between the
# array and a second one of its size, so no call is one of itself, and entries that
# compare equal keep their order.

@inline function _merge_runs!(out, from, width::Int, less)
    n = length(out)
    start = 1
    while start <= n
        middle, stop = min(start + width, n + 1), min(start + 2 * width, n + 1)
        i, j = start, middle
        left = _read(from, i)
        right = j < stop ? _read(from, j) : left
        for k in start:stop-1
            if j < stop && (i >= middle || less(right, left))
                _write!(out, right, k)
                j += 1
                j < stop && (right = _read(from, j))
            else
                _write!(out, left, k)
                i += 1
                i < middle && (left = _read(from, i))
            end
        end
        start = stop
    end
end
# `source`'s entries in order, in `out`, which may be `source` itself. The second
# array is given back.
@inline function _sorted!(out::ArenaArray{T,1}, source, less) where {T}
    arena, n = out.arena, length(out)
    top = used(arena, T)
    other = allocate(arena, T, (n,))
    status(arena) == 0 || return out
    # So many times the entries change sides; the last time they come to `out`.
    odd, width = false, 1
    while width < n
        odd = !odd
        width *= 2
    end
    odd ? _store_each!(other, source) : _reads_itself(out, source) || _store_each!(out, source)
    width = 1
    while width < n
        odd ? _merge_runs!(out, other, width, less) : _merge_runs!(other, out, width, less)
        odd = !odd
        width *= 2
    end
    _use!(arena, T, top)
    out
end
@inline _reads_itself(out, source) = false
@inline _reads_itself(out::ArenaArray{T,1}, source::ArenaArray{T,1}) where {T} = out.before == source.before

struct Less{O<:Base.Order.Ordering}
    order::O
end
@inline (l::Less)(a, b) = Base.Order.lt(l.order, a, b)
# The positions of entries, by the entries.
struct LessAt{O<:Base.Order.Ordering,A}
    order::O
    entries::A
end
@inline (l::LessAt)(i, j) = Base.Order.lt(l.order, _read(l.entries, i), _read(l.entries, j))

# `alg` and `scratch` choose how Julia sorts, not what comes out.
@inline function Base.sort(a::DeviceVector{T}; lt = isless, by = identity, rev::Union{Bool,Nothing} = nothing,
                           order::Base.Order.Ordering = Base.Order.Forward, alg = nothing, scratch = nothing) where {T}
    out = allocate(_arena(a), T, size(a))
    status(out.arena) == 0 ? _sorted!(out, a, Less(Base.Order.ord(lt, by, rev, order))) : out
end
@inline Base.sort!(a::ArenaArray{T,1}; lt = isless, by = identity, rev::Union{Bool,Nothing} = nothing,
                   order::Base.Order.Ordering = Base.Order.Forward, alg = nothing, scratch = nothing) where {T} =
    _sorted!(a, a, Less(Base.Order.ord(lt, by, rev, order)))
@inline function Base.sortperm(a::DeviceVector; lt = isless, by = identity, rev::Union{Bool,Nothing} = nothing,
                               order::Base.Order.Ordering = Base.Order.Forward, alg = nothing, scratch = nothing)
    out = allocate(_arena(a), Int, size(a))
    status(out.arena) == 0 ? _sorted!(out, 1:length(a), LessAt(Base.Order.ord(lt, by, rev, order), a)) : out
end

# `median` and `quantile` of Statistics, whose extension gives them their names. What
# Julia throws for is the slot's status here.
@inline _median(a::DeviceArray{<:Real,2}) = _median(vec(a))
@inline function _median(a::DeviceVector{T}) where {T}
    s, n = sort(a), length(a)
    n == 0 && fail!(s.arena, EMPTY)
    # Without entries or storage there is nothing to read.
    length(s) == 0 && return zero(T) / 2
    h = div(n + 1, 2)
    middle = isodd(n) ? _read(s, h) / 1 : _read(s, h) / 2 + _read(s, h + 1) / 2
    isnan(_read(s, n)) ? oftype(middle, NaN) : middle
end
@inline function _quantile(a::DeviceVector, p, alpha, beta, sorted::Bool)
    s, n = sorted ? a : sort(a), length(a)
    # Sorted here, a NaN stands last. The author's order need not have it there.
    status(_arena(a)) == 0 && n > 0 && (sorted ? _has_nan(s) : isnan(_read(s, n))) && fail!(_arena(a), UNORDERED)
    _at_quantiles(s, p, alpha, beta)
end
@inline function _has_nan(s)
    for i in 1:length(s)
        isnan(_read(s, i)) && return true
    end
    false
end
@inline function _at_quantiles(s, p::Real, alpha, beta)
    arena, n = _arena(s), length(s)
    n == 0 && fail!(arena, EMPTY)
    (0 <= p <= 1) & (0 <= alpha <= 1) & (0 <= beta <= 1) || fail!(arena, OUT_OF_RANGE)
    P, near = _quantile_types(eltype(s), typeof(p))
    status(arena) == 0 || return zero(Base.promote_op(_quantile_between, typeof(s), typeof(p), typeof(alpha), typeof(beta), Type{P}, typeof(near)))
    _quantile_between(s, p, alpha, beta, P, near)
end
@inline _at_quantiles(s, p::Tuple, alpha, beta) = _entries((_, q) -> _at_quantiles(s, q, alpha, beta), nothing, p)
@inline function _at_quantiles(s, p::AbstractVector, alpha, beta)
    Q = eltype(p)
    P, near = _quantile_types(eltype(s), Q)
    T = Base.promote_op(_quantile_between, typeof(s), Q, typeof(alpha), typeof(beta), Type{P}, typeof(near))
    out = allocate(_arena(s), T, size(p))
    for i in 1:length(out)
        _write!(out, _at_quantiles(s, _read(p, i), alpha, beta), i)
    end
    out
end
