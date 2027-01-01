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
# The positions are those of the callee within it (`_same_operands`).
@inline _with_repetitions(c::MappedFunction, positions::Val, pairs::Val = Val(())) = _mapped_like(c, _with_repetitions(c.f, positions, pairs))
@inline _mapped_like(c::MappedFunction{F}, ::F) where {F} = c
@inline _mapped_like(c::MappedFunction, f) = MappedFunction(f, c.mapped)
# The number of what failed: the call's own three, then what its callee reports.
@inline function mapped_number(arena::Arena, first::Int, plain::Bool)
    s = status(arena)
    s == NO_SLICE ? first : s == SLICE_COUNTS ? first + 1 : s == RESULT_SIZES ? first + 2 : plain ? s : first + 3
end

# The type of the entries of `iter`. Base makes that of a `zip` in a call with as many
# arguments as the `zip` has parts, which stays a call.
@inline _entries_type(iter) = eltype(iter)
@inline _entries_type(e::Iterators.Enumerate) = Tuple{Int,_entries_type(e.itr)}
@inline @generated _entries_type(z::Iterators.Zip{Is}) where {Is<:Tuple} =
    Expr(:curly, GlobalRef(Core, :Tuple), (:(_entries_type(getfield(z.is, $k))) for k in 1:fieldcount(Is))...)
# A comprehension over values of known number, `[f(x) for x in xs]`, in the arena.
# What one entry takes goes back unless the record keeps arrays. Others are Julia's own: those
# whose number only a run tells, and those of entries that the arena has no room for.
@inline collected(arena::Arena, g::Base.Generator) = collected(arena, Base.promote_op(g.f, _entries_type(g.iter)), g)
# The same where the code asks for types. A view would become an array of the arena, as if it
# were an `Array` in Julia.
@inline function collected_as_told(arena::Arena, g::Base.Generator)
    T = Base.promote_op(g.f, _entries_type(g.iter))
    _has_views(T) ? _needs_julias("the code asks for a type and makes a list of views") : collected(arena, T, g)
end
@inline collected_as_told(arena::Arena, ::Type{T}, g::Base.Generator) where {T} = collected(arena, T, g)
function made_as_told end
@generated _has_views(::Type{T}) where {T} = T !== Union{} && any(V -> V <: _Viewed, Base.uniontypes(T))
@inline collected(arena::Arena, ::Type{Union{}}, g::Base.Generator) = _of_no_value()
@inline function collected(arena::Arena, ::Type{T}, g::Base.Generator) where {T}
    entry = _vectors_of(arena, T)
    entry !== nothing && Base.IteratorSize(g.iter) isa Union{Base.HasLength,Base.HasShape{1}} &&
        !_keeps_arrays(g.iter) && return _collected_list(arena, entry, g, T)
    _holds(arena, T) && Base.IteratorSize(g.iter) isa Union{Base.HasLength,Base.HasShape} || return collect(T, g)
    out = allocate(arena, T, _dims_of(Base.IteratorSize(g.iter), g.iter))
    status(arena) == 0 || return out
    i = 0
    for x in g.iter
        top = mark(arena)
        value = convert(T, g.f(x))
        # A record may still name arrays made in this iteration.
        can_move(out) && compact(arena, top, ())
        _write!(out, value, i += 1)
    end
    out
end
# `stack(f(x) for x in xs)`: vectors, tuples or numbers of one size side by side. What
# an entry takes is given back in the same way, except for the first, which says the size.
@inline stacked(::Arena, f::F, g) where {F} = f(g)
@inline function stacked(arena::Arena, f::typeof(stack), g::Base.Generator)
    T = Base.promote_op(g.f, _entries_type(g.iter))
    _stacks(arena, T) && Base.IteratorSize(g.iter) isa Union{Base.HasLength,Base.HasShape{1}} || return f(g)
    n = length(g.iter)
    n >= 1 || fail!(arena, EMPTY)
    status(arena) == 0 || return _no_stack(arena, _column_type(T))
    one = _column(arena, g.f(first(g.iter)))
    out = _stack(arena, one, status(arena) == 0 ? n : 0)
    status(arena) == 0 || return out
    _stack!(out, one, 1)
    j = 0
    for x in g.iter
        (j += 1) == 1 && continue
        top = mark(arena)
        column = _column(arena, g.f(x))
        size(column) == size(one) ? _stack!(out, column, j) : fail!(arena, WRONG_SHAPE)
        compact(arena, top, ())
    end
    out
end
@inline _column(arena, r) = r
@inline _column(arena, r::NTuple{N,T}) where {N,T<:Number} = _made_of(arena, T, (N,), r)
_column_type(::Type{T}) where {T} = T
_column_type(::Type{<:NTuple{N,T}}) where {N,T<:Number} = Vector{T}
# A tuple of different types makes a matrix of abstract numbers in Julia, which has no place here.
@generated function _stacks(::Arena{B}, ::Type{T}) where {B,T}
    isconcretetype(T) || return false
    entry = T <: Union{Number,DeviceArray{<:Number}} ? eltype(T) :
        T <: Tuple{Number,Vararg{Number}} && allequal(fieldtypes(T)) ? fieldtype(T, 1) : return false
    any(V -> eltype(V) === entry, B.parameters)
end
@inline _dims_of(::Base.HasShape, iter) = size(iter)
@inline _dims_of(::Base.IteratorSize, iter) = (length(iter),)

# What makes an array out of numbers alone, such as `zeros(n)` and `[a, b]`, in the
# arena. None of its arguments says that it belongs there, so the code of a kernel
# calls `made`, with the function its name stands for. An array of entries that the
# arena has no room for is Julia's own.
@inline made(::Arena, f::F, arguments...) where {F} = f(arguments...)
@inline made(arena::Arena, ::typeof(Base.vect), a::Number, others::Vararg{Number,N}) where {N} =
    _made_of(arena, Base.promote_typeof(a, others...), (N + 1,), (a, others...))
@inline function made(arena::Arena, ::typeof(Base.vect), a::V, others::Vararg{V,N}) where {V<:ArenaArray{<:Number,1},N}
    # One place distinguishes two lists of the same vectors, also for ===.
    tag = allocate(arena, Int, (1,))
    status(arena) == 0 && _write!(tag, N + 1, 1)
    ArrayList((a, others...), tag)
end
@inline made(arena::Arena, ::typeof(getindex), ::Type{T}, entries::Vararg{Number,N}) where {T<:Number,N} =
    _made_of(arena, T, (N,), entries)
# `order` gives the position in `entries` of the entry stored at `k`.
@inline function _made_of(arena::Arena, ::Type{T}, dims::Dims, entries::NTuple{N,Number}, order = identity) where {T,N}
    out = _holds(arena, T) ? allocate(arena, T, dims) : Array{T}(undef, dims)
    values = _entries((_, x) -> convert(T, x), nothing, entries)
    status(arena) == 0 && ntuple(k -> (_put!(out, values[order(k)], k); nothing), Val(N))
    out
end
@inline _put!(out::StoredArray, value, k) = _write!(out, value, k)
@inline _put!(out::Array, value, k) = (out[k] = value; nothing)
@inline made(arena::Arena, ::typeof(fill), value::Number, dims::Integer...) = _filled(arena, value, dims)
@inline made(arena::Arena, ::typeof(fill), value::Number, dims::Dims) = _filled(arena, value, dims)
# Zeros in place of what stands in the storage.
@inline made(arena::Arena, ::Type{A}, ::UndefInitializer, dims::Integer...) where {T<:Number,A<:Array{T}} =
    _holds(arena, T) ? _filled(arena, zero(T), dims) : A(undef, dims...)
@inline made(arena::Arena, ::Type{A}, ::UndefInitializer, dims::Dims) where {T<:Number,A<:Array{T}} =
    _holds(arena, T) ? _filled(arena, zero(T), dims) : A(undef, dims)
for (f, entry) in ((:zeros, :zero), (:ones, :one))
    @eval @inline made(arena::Arena, ::typeof($f), dims::Integer...) = _filled(arena, $entry(Float64), dims)
    @eval @inline made(arena::Arena, ::typeof($f), dims::Dims) = _filled(arena, $entry(Float64), dims)
    @eval @inline made(arena::Arena, ::typeof($f), ::Type{T}, dims::Integer...) where {T<:Number} = _filled(arena, $entry(T), dims)
    @eval @inline made(arena::Arena, ::typeof($f), ::Type{T}, dims::Dims) where {T<:Number} = _filled(arena, $entry(T), dims)
end
@inline function _filled(arena::Arena, value::T, sizes::Tuple{Vararg{Integer}}) where {T}
    _holds(arena, T) || return fill(value, sizes...)
    dims = map(n -> n % Int, sizes)
    all(map(>=(0), dims)) || fail!(arena, WRONG_SHAPE)
    fill!(allocate(arena, T, status(arena) == 0 ? dims : map(_ -> 0, dims)), value)
end
# Numbers and vectors one after the other, `vcat(1.0, x)`.
@inline function _joined(arena::Arena, ::Type{T}, parts::Tuple) where {T}
    n = sum(_entries((_, x) -> length(x), nothing, parts))
    out = allocate(arena, T, (status(arena) == 0 ? n : 0,))
    status(arena) == 0 && _join!(out, 0, parts...)
    out
end
@inline _join!(out, before::Int) = nothing
@inline _join!(out, before::Int, x::Number, others...) = (_write!(out, convert(eltype(out), x), before + 1); _join!(out, before + 1, others...))
@inline function _join!(out, before::Int, x::AbstractArray, others...)
    for i in 1:length(x)
        _write!(out, convert(eltype(out), _read(x, i)), before + i)
    end
    _join!(out, before + length(x), others...)
end

# A function of several by its position, `fs[k](x)`: a branch for each, as the type
# of `fs[k]` does not say which it is. The code of a kernel calls this in its place.
@inline called_at(::Arena, fs, k, arguments...) = fs[k](arguments...)
@generated function called_at(arena::Arena, fs::F, k::Integer, arguments...) where
        {F<:Union{Tuple{Function,Function,Vararg{Function}},NamedTuple{<:Any,<:Tuple{Function,Function,Vararg{Function}}}}}
    calls = [:(@inline getfield(fs, $n)(arguments...)) for n in 1:fieldcount(F)]
    # Out of range the last one gives the value that nobody reads.
    Expr(:block, Expr(:meta, :inline), :(1 <= k <= $(length(calls)) || fail!(arena, OUT_OF_RANGE)),
        foldr((n, rest) -> :(k == $n ? $(calls[n]) : $rest), 1:length(calls)-1; init = calls[end]))
end
