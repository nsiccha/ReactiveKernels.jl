# Arrays without a heap: the values of ordinary array code, in storage that was
# there before the code runs. The same generated function then allocates
# nothing, and it is the body of a GPU kernel.
#
# An `Arena` is one slot's share of a few flat vectors, one per element type,
# and of a vector of counters. It is plain bits when those vectors are (as a
# GPU kernel sees them). A new array takes the next free entries; nothing is
# freed one by one, and a loop gives back at the end of each pass what the
# pass made and no name still holds (`compact`).
#
# Nothing throws. The first failure is recorded as the slot's status, a read
# out of range gives zero and a write out of range does nothing, so the code
# runs on to where the status is looked at.

import LinearAlgebra

struct Arena{B<:Tuple,C}
    buffers::B
    # Per slot: the status, then the entries in use of each buffer.
    counters::C
    slot::Int
    slots::Int
end

# Entry `i` of a slot. Neighbouring slots hold the same entry side by side:
# that is the order in which the threads of a GPU read together.
@inline _flat(a::Arena, i::Int) = (i - 1) * a.slots + a.slot

const OUT_OF_STORAGE, OUT_OF_RANGE, WRONG_SHAPE, EMPTY = -1, -2, -3, -4

# A slot's own few counters: in a vector shared by the slots, or in memory only
# this slot sees, which the compiler turns into registers.
struct OwnCounters
    at::Ptr{Int}
end
@inline _count(a::Arena{<:Tuple,<:AbstractVector{Int}}, k::Int) = @inbounds a.counters[_flat(a, k)]
@inline _count!(a::Arena{<:Tuple,<:AbstractVector{Int}}, k::Int, n::Int) = (@inbounds a.counters[_flat(a, k)] = n; nothing)
# With the alignment said: `unsafe_load` promises none, and a GPU then reads a
# number byte by byte.
@inline _count(a::Arena{<:Tuple,OwnCounters}, k::Int) = Core.Intrinsics.pointerref(a.counters.at, k, 8)
@inline _count!(a::Arena{<:Tuple,OwnCounters}, k::Int, n::Int) = (Core.Intrinsics.pointerset(a.counters.at, n, k, 8); nothing)

@inline status(a::Arena) = _count(a, 1)
@inline function fail!(a::Arena, code::Int)
    status(a) == 0 && _count!(a, 1, code)
    nothing
end

# The place of the buffer that holds entries of type `T`.
@inline _place(::Type{T}, ::Tuple{AbstractVector{T},Vararg{Any}}, j::Int = 1) where {T} = j
@inline _place(::Type{T}, buffers::Tuple{Any,Vararg{Any}}, j::Int = 1) where {T} = _place(T, Base.tail(buffers), j + 1)
@inline _buffer(::Type{T}, buffers::Tuple{AbstractVector{T},Vararg{Any}}) where {T} = first(buffers)
@inline _buffer(::Type{T}, buffers::Tuple{Any,Vararg{Any}}) where {T} = _buffer(T, Base.tail(buffers))
# Whether a slot has room for `n` entries. Multiplied out: a division can throw.
@inline _holds(a::Arena, ::Type{T}, n::Int) where {T} = n * a.slots <= length(_buffer(T, a.buffers))
@inline used(a::Arena, ::Type{T}) where {T} = _count(a, 1 + _place(T, a.buffers))
@inline _use!(a::Arena, ::Type{T}, n::Int) where {T} =
    _count!(a, 1 + _place(T, a.buffers), n)

"""
    ArenaArray{T,N}

An array in an [`Arena`](@ref): the entries after the first `before` of the
slot's buffer for `T`, in column order.
"""
struct ArenaArray{T,N,A<:Arena} <: AbstractArray{T,N}
    arena::A
    before::Int
    dims::NTuple{N,Int}
end
@inline ArenaArray{T}(arena::A, before::Int, dims::NTuple{N,Int}) where {T,N,A<:Arena} =
    ArenaArray{T,N,A}(arena, before, dims)

@inline function allocate(arena::Arena, ::Type{T}, dims::NTuple{N,Int}) where {T,N}
    before, n = used(arena, T), prod(dims; init = 1)
    if !_holds(arena, T, before + n)
        fail!(arena, OUT_OF_STORAGE)
        return ArenaArray{T}(arena, 0, map(_ -> 0, dims))
    end
    _use!(arena, T, before + n)
    ArenaArray{T}(arena, before, dims)
end

Base.size(a::ArenaArray) = a.dims
Base.IndexStyle(::Type{<:ArenaArray}) = IndexLinear()
@inline function Base.getindex(a::ArenaArray{T}, i::Int) where {T}
    1 <= i <= length(a) || (fail!(a.arena, OUT_OF_RANGE); return zero(T))
    @inbounds _buffer(T, a.arena.buffers)[_flat(a.arena, a.before + i)]
end
@inline function Base.setindex!(a::ArenaArray{T}, value, i::Int) where {T}
    1 <= i <= length(a) || (fail!(a.arena, OUT_OF_RANGE); return a)
    @inbounds _buffer(T, a.arena.buffers)[_flat(a.arena, a.before + i)] = value
    a
end
# The position of a cartesian index, or 0 out of range in any direction.
@inline _linear(::Tuple{}, ::Tuple{}) = 1
@inline function _linear(dims::Tuple, index::Tuple)
    rest = _linear(Base.tail(dims), Base.tail(index))
    1 <= first(index) <= first(dims) && rest > 0 ? first(index) + first(dims) * (rest - 1) : 0
end
@inline Base.getindex(a::ArenaArray{T,N}, index::Vararg{Int,N}) where {T,N} = a[_linear(a.dims, index)]
@inline Base.setindex!(a::ArenaArray{T,N}, value, index::Vararg{Int,N}) where {T,N} =
    a[_linear(a.dims, index)] = value
# One index into a vector is both of the above.
@inline Base.getindex(a::ArenaArray{T,1}, i::Int) where {T} = invoke(getindex, Tuple{ArenaArray{T},Int}, a, i)
@inline Base.setindex!(a::ArenaArray{T,1}, value, i::Int) where {T} =
    invoke(setindex!, Tuple{ArenaArray{T},Any,Int}, a, value, i)

@inline Base.similar(a::ArenaArray, ::Type{T}, dims::Dims{N}) where {T,N} = allocate(a.arena, T, dims)
@inline function Base.fill!(a::ArenaArray, value)
    for i in 1:length(a)
        a[i] = value
    end
    a
end
# Entry by entry from any array of the same size.
@inline function store_all!(a::ArenaArray, source::AbstractArray)
    size(a) == size(source) || (fail!(a.arena, WRONG_SHAPE); return a)
    for i in 1:length(a)
        a[i] = @inbounds source[i]
    end
    a
end
@inline Base.copy(a::ArenaArray{T}) where {T} = store_all!(allocate(a.arena, T, a.dims), a)
@inline Base.copyto!(a::ArenaArray, source::ArenaArray) = store_all!(a, source)

# --- broadcasts -----------------------------------------------------------------

struct ArenaStyle <: Broadcast.BroadcastStyle end
Broadcast.BroadcastStyle(::Type{<:ArenaArray}) = ArenaStyle()
Broadcast.BroadcastStyle(s::ArenaStyle, ::Broadcast.DefaultArrayStyle) = s
Broadcast.BroadcastStyle(s::ArenaStyle, ::Broadcast.Style{Tuple}) = s
const ArenaBroadcast = Broadcast.Broadcasted{ArenaStyle}

# The arena, the size and an entry of a nested expression are written out from its
# type. As functions that call themselves they stop being inferred at some
# depth, and a call that is not inferred allocates and does not compile for a GPU.
_leaves(@nospecialize(T), code) = T <: Broadcast.Broadcasted ?
    reduce(vcat, (_leaves(A, :($code.args[$k])) for (k, A) in enumerate(fieldtypes(fieldtype(T, :args)))); init = Any[]) :
    Any[T => code]
_entry_code(@nospecialize(T), code) = T <: Broadcast.Broadcasted ?
    Expr(:call, :($code.f), (_entry_code(A, :($code.args[$k])) for (k, A) in enumerate(fieldtypes(fieldtype(T, :args))))...) :
    :(_entry($code, index))

@generated function _arena_of(bc::Broadcast.Broadcasted)
    leaves = _leaves(bc, :bc)
    k = findfirst(leaf -> first(leaf) <: ArenaArray, leaves)
    Expr(:block, Expr(:meta, :inline), k === nothing ? nothing : :($(last(leaves[k])).arena))
end
@generated function _shape(arena, bc::Broadcast.Broadcasted)
    code = foldr((leaf, rest) -> :(_joint(arena, _shape(arena, $(last(leaf))), $rest)), _leaves(bc, :bc); init = :(()))
    Expr(:block, Expr(:meta, :inline), code)
end
@generated _entry(bc::Broadcast.Broadcasted, index) = Expr(:block, Expr(:meta, :inline), _entry_code(bc, :bc))

@inline _shape(arena, x::AbstractArray) = size(x)
@inline _shape(arena, x::Tuple) = (length(x),)
@inline _shape(arena, x) = ()
@inline _joint(arena, a::Tuple, ::Tuple{}) = a
@inline _joint(arena, ::Tuple{}, b::Tuple) = b
@inline _joint(arena, ::Tuple{}, ::Tuple{}) = ()
@inline function _joint(arena, a::Tuple, b::Tuple)
    m, n = first(a), first(b)
    m == n || m == 1 || n == 1 || fail!(arena, WRONG_SHAPE)
    (m == 1 ? n : m, _joint(arena, Base.tail(a), Base.tail(b))...)
end

@inline _entry(x, index) = x
@inline _entry(x::Base.RefValue, index) = x[]
@inline _entry(x::Tuple, index) = length(x) == 1 ? first(x) : @inbounds x[first(index)]
@inline _entry(x::AbstractArray{T,N}, index) where {T,N} =
    @inbounds x[ntuple(d -> size(x, d) == 1 ? 1 : index[d], Val(N))...]

@inline Broadcast.instantiate(bc::ArenaBroadcast) = bc
@inline function _evaluate!(out::ArenaArray{T,N}, bc) where {T,N}
    i = 0
    for index in CartesianIndices(out.dims)
        out[i += 1] = _entry(bc, Tuple(index))
    end
    out
end
@inline function Base.copy(bc::ArenaBroadcast)
    arena = _arena_of(bc)
    dims = _shape(arena, bc)
    # The type an entry has, from the function that computes it. Base's own
    # rule stops being inferred for nested expressions over these arrays.
    T = Base.promote_op(_entry, typeof(bc), typeof(dims))
    _evaluate!(allocate(arena, T, status(arena) == 0 ? dims : map(_ -> 0, dims)), bc)
end
@inline function Base.copyto!(out::ArenaArray, bc::ArenaBroadcast)
    dims = _joint(out.arena, out.dims, _shape(out.arena, bc))
    dims == out.dims || fail!(out.arena, WRONG_SHAPE)
    status(out.arena) == 0 ? _evaluate!(out, bc) : out
end
@inline Base.copyto!(out::ArenaArray, bc::Broadcast.Broadcasted{<:Broadcast.AbstractArrayStyle{0}}) = _evaluate!(out, bc)

# --- the operations whose Base methods report errors by text ------------------------

@inline function _same_shape(a::ArenaArray, b)
    size(a) == size(b) || fail!(a.arena, WRONG_SHAPE)
    status(a.arena) == 0
end
@inline Base.:+(a::ArenaArray, b::ArenaArray) = (_same_shape(a, b); a .+ b)
@inline Base.:-(a::ArenaArray, b::ArenaArray) = (_same_shape(a, b); a .- b)
@inline Base.:+(a::ArenaArray) = copy(a)
@inline Base.:-(a::ArenaArray) = .-a
@inline Base.:*(a::ArenaArray, x::Number) = a .* x
@inline Base.:*(x::Number, a::ArenaArray) = x .* a
@inline Base.:/(a::ArenaArray, x::Number) = a ./ x
@inline Base.:\(x::Number, a::ArenaArray) = x .\ a
# In the order of the entries. Without `init`, a sum or product starts at its
# neutral element, and any other operation at the first entry.
@inline Base.mapreduce(f, op, a::ArenaArray; init = nothing) = _reduce(f, op, a, init)
@inline _reduce(f, op, a, init) = _fold(f, op, a, init, 1)
@inline _reduce(f, op::Union{typeof(+),typeof(Base.add_sum),typeof(*),typeof(Base.mul_prod)}, a::ArenaArray{T}, ::Nothing) where {T} =
    _fold(f, op, a, _neutral(op, Base.promote_op(f, T)), 1)
@inline function _reduce(f, op, a::ArenaArray, ::Nothing)
    length(a) == 0 && fail!(a.arena, EMPTY)
    _fold(f, op, a, f(a[1]), 2)
end
@inline function _fold(f, op, a, total, from)
    for i in from:length(a)
        total = op(total, f(a[i]))
    end
    total
end
@inline _neutral(op::Union{typeof(+),typeof(Base.add_sum)}, ::Type{R}) where {R} = zero(Base.promote_op(op, R, R))
@inline _neutral(op::Union{typeof(*),typeof(Base.mul_prod)}, ::Type{R}) where {R} = one(Base.promote_op(op, R, R))
@inline Base.sum(a::ArenaArray) = mapreduce(identity, Base.add_sum, a)
@inline Base.sum(f, a::ArenaArray) = mapreduce(f, Base.add_sum, a)
@inline Base.sum(bc::ArenaBroadcast) = sum(copy(bc))
for (name, op) in ((:prod, :(Base.mul_prod)), (:maximum, :max), (:minimum, :min))
    @eval @inline Base.$name(a::ArenaArray) = mapreduce(identity, $op, a)
    @eval @inline Base.$name(f, a::ArenaArray) = mapreduce(f, $op, a)
end
@inline function LinearAlgebra.dot(a::ArenaArray, b::ArenaArray)
    total = zero(Base.promote_op(*, eltype(a), eltype(b)))
    _same_shape(a, b) || return total
    for i in 1:length(a)
        total += a[i] * b[i]
    end
    total
end
@inline function Base.:*(m::ArenaArray{T,2}, x::ArenaArray{S,1}) where {T,S}
    R = Base.promote_op(+, Base.promote_op(*, T, S), Base.promote_op(*, T, S))
    rows, columns = m.dims
    columns == length(x) || (fail!(m.arena, WRONG_SHAPE); return allocate(m.arena, R, (0,)))
    out = fill!(allocate(m.arena, R, (rows,)), zero(R))
    for j in 1:columns, i in 1:length(out)
        out[i] += m[i, j] * x[j]
    end
    out
end

# --- slices -------------------------------------------------------------------------

@inline read_slice(a::ArenaArray{T,1}, position::Int, ::Val{1}) where {T} = a[position]
@inline function read_slice(a::ArenaArray{T,N}, position::Int, ::Val{D}) where {T,N,D}
    out = allocate(a.arena, T, _without(a.dims, Val(D)))
    i = 0
    for index in CartesianIndices(out.dims)
        out[i += 1] = a[_with(Tuple(index), position, Val(D))...]
    end
    out
end
@inline write_slice!(a::ArenaArray{T,1}, position::Int, value, ::Val{1}) where {T} = (a[position] = value; nothing)
@inline function write_slice!(a::ArenaArray{T,N}, position::Int, value, ::Val{D}) where {T,N,D}
    i = 0
    for index in CartesianIndices(_without(a.dims, Val(D)))
        a[_with(Tuple(index), position, Val(D))...] = value[i += 1]
    end
end
@inline _without(dims::NTuple{N,Int}, ::Val{D}) where {N,D} = ntuple(d -> dims[d < D ? d : d + 1], Val(N - 1))
@inline _with(index::NTuple{M,Int}, position::Int, ::Val{D}) where {M,D} =
    ntuple(d -> d < D ? index[d] : d == D ? position : index[d-1], Val(M + 1))

# --- giving storage back --------------------------------------------------------------

@inline mark(a::Arena) = map(b -> used(a, eltype(b)), a.buffers)

# Every array in a value, at any depth of tuples, and the value with each array
# at its new place.
_arrays(@nospecialize(T), code) = T <: ArenaArray ? Any[(T, code)] :
    T <: Union{Tuple,NamedTuple} ? reduce(vcat, (_arrays(F, :(getfield($code, $k))) for (k, F) in enumerate(fieldtypes(T))); init = Any[]) : Any[]
_placed(@nospecialize(T), code, place) = T <: ArenaArray ? :(ArenaArray{$(eltype(T))}($code.arena, $(place[code]), $code.dims)) :
    T <: Union{Tuple,NamedTuple} && !isempty(_arrays(T, code)) ?
        (parts = Expr(:tuple, (_placed(F, :(getfield($code, $k)), place) for (k, F) in enumerate(fieldtypes(T)))...);
            T <: NamedTuple ? :(NamedTuple{$(fieldnames(T))}($parts)) : parts) : code

"""
    compact(arena, mark, values) -> values

Give back every array made since `mark` that is not in `values`, a tuple. The
arrays of `values` made since then move down to the mark, in their order, and
the returned tuple names them where they are now; two names of one array stay
two names of one array.
"""
@generated function compact(arena::Arena{B}, marks::Tuple, values) where {B}
    # The new positions are worked out as plain numbers, and only entries move.
    # Array values that move through a loop would go through the stack.
    arrays = _arrays(values, :values)
    body, place = Any[Expr(:meta, :inline)], Dict{Any,Symbol}()
    for (b, buffer) in enumerate(fieldtypes(B))
        T = eltype(buffer)
        mine = [code for (A, code) in arrays if A <: ArenaArray{T}]
        at, n, to = (map(k -> Symbol(name, b, :_, k), eachindex(mine)) for name in (:at, :n, :to))
        for (k, code) in enumerate(mine)
            place[code] = to[k]
            push!(body, :($(at[k]) = $code.before), :($(n[k]) = length($code)), :($(to[k]) = $(at[k])))
        end
        push!(body, :(top = marks[$b]), :(from = top))
        for _ in mine
            push!(body, :(next = min($((:(ifelse($a >= from, $a, typemax(Int))) for a in at)...), typemax(Int))),
                :(if next != typemax(Int)
                    count = max($((:(ifelse($(at[k]) == next, $(n[k]), 0)) for k in eachindex(mine))...), 0)
                    next == top || _move_down!(arena, $T, next, top, count)
                    $((:($(to[k]) = ifelse($(at[k]) == next, top, $(to[k]))) for k in eachindex(mine))...)
                    from = next + 1
                    top += count
                end))
        end
        push!(body, :(_use!(arena, $T, top)))
    end
    push!(body, _placed(values, :values, place))
    Expr(:block, body...)
end
@inline function _move_down!(arena, ::Type{T}, at::Int, to::Int, n::Int) where {T}
    buffer = _buffer(T, arena.buffers)
    for i in 1:n
        @inbounds buffer[_flat(arena, to + i)] = buffer[_flat(arena, at + i)]
    end
end
# An array without entries, for a name that is written before it is read.
@inline no_entries(arena::Arena, ::Type{T}, ::Val{N}) where {T,N} = ArenaArray{T}(arena, 0, ntuple(_ -> 0, Val(N)))
