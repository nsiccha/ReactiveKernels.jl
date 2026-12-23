# A callee applied to every slice of its mapped arguments, in the arena: the
# results of one slice are given back before the next.

const NO_SLICE, SLICE_COUNTS, RESULT_SIZES = -5, -6, -7

@inline _slices(a, ::Val{false}) = -1
@inline _slices(a::AbstractArray{<:Any,N}, ::Val{true}) where {N} = size(a, N)
@inline _slice(a, ::Val{false}, j::Int) = a
@inline _slice(a::AbstractArray{<:Any,N}, ::Val{true}, j::Int) where {N} = read_slice(a, j, Val(N))

@inline _stack(arena::Arena, r::Number, n::Int) = allocate(arena, typeof(r), (n,))
@inline _stack(arena::Arena, r::AbstractArray{T}, n::Int) where {T} = allocate(arena, T, (size(r)..., n))
@inline _stack(arena::Arena, r::Tuple, n::Int) = map(x -> _stack(arena, x, n), r)
@inline _stack!(out::ArenaArray{<:Any,1}, r::Number, j::Int) = (out[j] = r; nothing)
@inline function _stack!(out::ArenaArray{T}, r::AbstractArray, j::Int) where {T}
    size(r) == Base.front(out.dims) || return fail!(out.arena, RESULT_SIZES)
    status(out.arena) == 0 && _store_each!(ArenaArray{T}(out.arena, out.before + (j - 1) * length(r), size(r)), r)
    nothing
end
@inline _stack!(out::Tuple, r::Tuple, j::Int) = (map((o, x) -> _stack!(o, x, j), out, r); nothing)

# What `_stack` gives for results of a type, without entries: the callee has no
# slice to run on.
@inline _no_stack(arena::Arena, ::Type{T}) where {T<:Number} = ArenaArray{T}(arena, 0, (0,))
@inline _no_stack(arena::Arena, ::Type{<:AbstractArray{T,N}}) where {T,N} = ArenaArray{T}(arena, 0, ntuple(_ -> 0, Val(N + 1)))
@generated _no_stack(arena::Arena, ::Type{T}) where {T<:Tuple} =
    Expr(:block, Expr(:meta, :inline), Expr(:tuple, (:(_no_stack(arena, $F)) for F in fieldtypes(T))...))

@inline function called(arena::Arena, m::MappedFunction, arguments::Vararg{Any,N}) where {N}
    counts = map(_slices, arguments, m.mapped)
    n = max(counts...)
    all(map(c -> c == -1 || c == n, counts)) || fail!(arena, SLICE_COUNTS)
    n >= 1 || fail!(arena, NO_SLICE)
    result(j) = @inline called(arena, m.f, map((a, flag) -> _slice(a, flag, j), arguments, m.mapped)...)
    status(arena) == 0 || return _no_stack(arena, Base.promote_op(result, Int))
    first_result = result(1)
    out = _stack(arena, first_result, status(arena) == 0 ? n : 0)
    status(arena) == 0 || return out
    _stack!(out, first_result, 1)
    for j in 2:n
        top = mark(arena)
        _stack!(out, result(j), j)
        compact(arena, top, ())
    end
    out
end
# The number of what failed: the call's own three, then what its callee reports.
@inline function mapped_number(arena::Arena, first::Int, plain::Bool)
    s = status(arena)
    s == NO_SLICE ? first : s == SLICE_COUNTS ? first + 1 : s == RESULT_SIZES ? first + 2 : plain ? s : first + 3
end

# A comprehension over values of known number, `[f(x) for x in xs]`, in the arena.
# What one entry takes is given back before the next. Others are Julia's own: those
# whose number only a run tells, and those of entries that the arena has no room for.
@inline collected(arena::Arena, g::Base.Generator) = collected(arena, Base.promote_op(g.f, eltype(g.iter)), g)
@inline function collected(arena::Arena, ::Type{T}, g::Base.Generator) where {T}
    _holds(arena, T) && Base.IteratorSize(g.iter) isa Union{Base.HasLength,Base.HasShape} || return collect(T, g)
    out = allocate(arena, T, _dims_of(Base.IteratorSize(g.iter), g.iter))
    status(arena) == 0 || return out
    i = 0
    for x in g.iter
        top = mark(arena)
        value = convert(T, g.f(x))
        compact(arena, top, ())
        _write!(out, value, i += 1)
    end
    out
end
@generated _holds(::Arena{B}, ::Type{T}) where {B,T} = any(V -> eltype(V) === T, B.parameters)
@inline _dims_of(::Base.HasShape, iter) = size(iter)
@inline _dims_of(::Base.IteratorSize, iter) = (length(iter),)
