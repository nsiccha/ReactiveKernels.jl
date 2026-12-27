# Reductions along one axis, `sum(a; dims = 2)`, and the positions of extreme
# entries, `argmin(a; dims = 2)`. The reduced axis keeps length one, as in Julia.
# A lane is the entries that one entry of the result is made of.

# Base reduces along an axis, as in `sum(view(a, 1:4, :); dims = 1)`, with a function that
# calls itself where it takes an array for fast to read in order. From Julia 1.12 on that
# is every array with one index for an entry. No shader can hold such a function.
Base.has_fast_linear_indexing(::Union{DeviceArray,Wrapped}) = false
Base.has_fast_linear_indexing(::Union{DeviceArray{<:Any,1},_Viewed{<:Any,1}}) = false

# How many entries lie side by side before the next one of a lane, the length
# of a lane, and how many such blocks there are.
@inline function _lanes(dims::NTuple{N,Int}, axis::Int) where {N}
    (prod(ntuple(k -> k < axis ? dims[k] : 1, Val(N))), prod(ntuple(k -> k == axis ? dims[k] : 1, Val(N))),
     prod(ntuple(k -> k > axis ? dims[k] : 1, Val(N))))
end
@inline _reduced(dims::NTuple{N,Int}, axis::Int) where {N} = ntuple(k -> k == axis ? 1 : dims[k], Val(N))
# The result's array, without entries once something has gone wrong. `needed`
# says that a lane without entries has no value.
@inline function _results(::Type{R}, a::DeviceArray, axis::Int, needed::Bool) where {R}
    axis >= 1 || fail!(a.arena, OUT_OF_RANGE)
    side, n, blocks = _lanes(size(a), axis)
    needed && n == 0 && side * blocks > 0 && fail!(a.arena, EMPTY)
    allocate(a.arena, R, status(a.arena) == 0 ? _reduced(size(a), axis) : map(_ -> 0, size(a)))
end

@inline function _along(f, op, a::DeviceArray, axis::Int, start)
    out = fill!(_results(typeof(start), a, axis, false), start)
    length(out) == 0 || _combine!(f, op, out, a, axis, 1)
    out
end
@inline function _along(f, op, a::DeviceArray{T}, axis::Int, ::Nothing) where {T}
    out = _results(Core.Compiler.return_type(f, Tuple{T}), a, axis, true)
    length(out) == 0 && return out
    side, n, blocks = _lanes(size(a), axis)
    for block in 1:blocks, i in 1:side
        _write!(out, f(_read(a, i + side * n * (block - 1))), i + side * (block - 1))
    end
    _combine!(f, op, out, a, axis, 2)
    out
end
# In the order of the entries in memory.
@inline function _combine!(f, op, out, a, axis, from)
    side, n, blocks = _lanes(size(a), axis)
    for block in 1:blocks, k in from:n, i in 1:side
        o = i + side * (block - 1)
        _write!(out, op(_read(out, o), f(_read(a, i + side * (k - 1 + n * (block - 1))))), o)
    end
end

@inline _over(f, op, a, ::Colon, init) = _reduce(f, op, a, init)
@inline _over(f, op, a::DeviceArray{T}, axis::Int, ::Nothing) where {T} =
    Core.Compiler.return_type(f, Tuple{T}) === Union{} ? _reduce_nothing(f, a) : _along(f, op, a, axis, _of_no_lane(f, op, T))
@inline _over(f, op, a::DeviceArray{T}, axis::Int, init::Number) where {T} =
    Core.Compiler.return_type(f, Tuple{T}) === Union{} ? _reduce_nothing(f, a) :
    _along(f, op, a, axis, convert(Base.promote_op(op, typeof(init), Core.Compiler.return_type(f, Tuple{T})), init))
# A running value that is no number has the type of `init`, as in Base. `logsumexp(a; dims = 1)`
# has a pair, the largest entry so far and a sum beside it.
@inline _over(f, op, a::DeviceArray, axis::Int, init) = _along(f, op, a, axis, init)
# Along two axes, one after the other in the order of the entries. `init` counts once.
@inline _over(f, op, a, axes::Tuple{Int}, init) = _over(f, op, a, axes[1], init)
@inline _over(f, op, a::DeviceArray, axes::Tuple{Int,Int}, init::Union{Nothing,Number}) =
    _over(identity, op, _over(f, op, a, min(axes...), nothing), max(axes...), init)
# `op` need not know how to join two running values that are no numbers, so here every entry
# goes into the one of its lane.
@inline function _over(f, op, a::DeviceArray{T,N}, axes::Tuple{Int,Int}, init) where {T,N}
    near = min(axes...)
    near >= 1 || fail!(a.arena, OUT_OF_RANGE)
    # The same axis twice is that axis, and the other one here is behind the last, of length one.
    far = ifelse(axes[1] == axes[2], N + 1, max(axes...))
    dims = size(a)
    out = fill!(allocate(a.arena, typeof(init), status(a.arena) == 0 ? _reduced(_reduced(dims, near), far) : map(_ -> 0, dims)), init)
    length(out) == 0 && return out
    side, n, _ = _lanes(dims, near)
    between = prod(ntuple(k -> near < k < far ? dims[k] : 1, Val(N)))
    _, m, blocks = _lanes(dims, far)
    i = 0
    for block in 1:blocks, _ in 1:m, middle in 1:between, _ in 1:n, k in 1:side
        i += 1
        o = k + side * (middle - 1 + between * (block - 1))
        _write!(out, op(_read(out, o), f(_read(a, i))), o)
    end
    out
end
# Along an axis, Julia has `any(f, x; dims)` of no entries for every function `f`.
@inline _of_no_lane(f, op, ::Type{T}) where {T} = _of_none(f, op, T)
@inline _of_no_lane(f, ::typeof(|), ::Type{T}) where {T} = Core.Compiler.return_type(f, Tuple{T}) === Bool ? false : nothing
@inline _of_no_lane(f, ::typeof(&), ::Type{T}) where {T} = Core.Compiler.return_type(f, Tuple{T}) === Bool ? true : nothing
for (name, op) in ((:sum, :(Base.add_sum)), (:prod, :(Base.mul_prod)), (:maximum, :max), (:minimum, :min))
    @eval @inline Base.$name(a::DeviceArray; dims = :, init = nothing) = _over(identity, $op, a, dims, init)
    @eval @inline Base.$name(f, a::DeviceArray; dims = :, init = nothing) = _over(f, $op, a, dims, init)
end
# Base hands the operation of these on by calls that it neither inlines nor compiles for it,
# which allocates. Arrays of arrays are left to Base's `reduce(vcat, list)`.
const _Plain = Union{Number,Tuple,NamedTuple}
@inline Base.reduce(op, a::Union{DeviceArray{<:_Plain},_Viewed{<:_Plain},_Flipped{<:_Plain}}; dims = :, init = nothing) =
    mapreduce(identity, op, a; dims, init)
@inline Base.extrema(f, a::DeviceArray; dims = :, init = nothing) = _over(Base.ExtremaMap(f), Base._extrema_rf, a, dims, init)
@inline Base.extrema(a::DeviceArray; dims = :, init = nothing) = extrema(identity, a; dims, init)
@inline Base.count(f, a::DeviceArray; dims = :, init = 0) =
    dims isa Colon ? Base._simple_count(f, a, init) : _over(v -> f(v)::Bool, Base.add_sum, a, dims, init)
@inline Base.count(a::DeviceArray{Bool}; dims = :, init = 0) = count(identity, a; dims, init)
@inline _some(a::Bool, b::Bool) = a | b
@inline _every(a::Bool, b::Bool) = a & b
for (name, op, start) in ((:any, :_some, false), (:all, :_every, true))
    @eval @inline Base.$name(f::Function, a::DeviceArray; dims = :) =
        dims isa Colon ? Base.$(Symbol(:_, name))(f, a, :) : _along(f, $op, a, dims, $start)
    @eval @inline Base.$name(a::DeviceArray{Bool}; dims = :) = $name(identity, a; dims)
end

# In `sum(v -> sum(x .* v), x)` these methods come back to themselves with a larger type of
# array. Julia takes that for a recursion without an end and gives up on the types, which no
# shader can hold. It has an end where the inner one goes through its array with another
# function than every outer one: a program has only so many of them.
const _REDUCTIONS = (sum, prod, maximum, minimum, mapreduce, _over, _along, _combine!, _reduce, _fold, _of_none, _over_vectors, _next_vectors)
# What a function consists of: its own code and that of the functions it is made of, as
# `abs2 ∘ f`, without the types of what it holds. All generated functions share one name.
function _codes_of(@nospecialize(F), codes = Set{Any}())
    F isa DataType || return codes
    push!(codes, F <: RuntimeGeneratedFunction ? F : F.name)
    F <: RuntimeGeneratedFunction || foreach(P -> P isa DataType && _has_code(P) && _codes_of(P, codes), F.parameters)
    codes
end
_has_code(@nospecialize(F)) = F <: Function
# That function stands behind the reduction itself, also where keyword arguments come first.
function _reduced_with(@nospecialize(signature))
    parts = collect(Any, Base.unwrap_unionall(signature).parameters)
    k = findfirst(P -> any(r -> P === typeof(r), _REDUCTIONS), parts)
    k === nothing || k == length(parts) ? Set{Any}() : _codes_of(parts[k+1])
end
function _has_an_end(@nospecialize(method), @nospecialize(callee), @nospecialize(inner), @nospecialize(outer))
    within, around = _reduced_with(inner), _reduced_with(outer)
    !isempty(within) && !isempty(around) && within != around
end
if hasfield(Method, :recursion_relation)
    for r in _REDUCTIONS, m in methods(r, @__MODULE__)
        # One with keyword arguments has two more methods: for a call that gives some, and for its code.
        keywords = isempty(Base.kwarg_decl(m)) ? [] : [methods(Core.kwcall, Tuple{NamedTuple,m.sig.parameters...}, @__MODULE__); methods(something(Base.bodyfunction(m)))]
        for each in [m; keywords]
            each.recursion_relation = _has_an_end
        end
    end
end

# Running results, `cumsum(a; dims = 2)` and `accumulate(max, x)`. Base finds the axis
# with types that Julia knows only while it runs, which allocates. Without `dims` the
# entries follow each other as in memory.
@inline function Base.accumulate(op, a::DeviceArray{T}; dims = nothing, init = nothing) where {T}
    R = Base.promote_op(op, init === nothing ? T : typeof(init), T)
    accumulate!(op, similar(a, R), a; dims, init)
end
@inline function Base.accumulate!(op, out::DeviceArray, a::AbstractArray; dims = nothing, init = nothing)
    size(out) == size(a) || (fail!(out.arena, WRONG_SHAPE); return out)
    dims === nothing || dims >= 1 || (fail!(out.arena, OUT_OF_RANGE); return out)
    side, n, blocks = dims === nothing ? (1, length(a), 1) : _lanes(size(a), dims)
    for block in 1:blocks, k in 1:n, i in 1:side
        at = i + side * (k - 1 + n * (block - 1))
        out[at] = k > 1 ? op(out[at-side], a[at]) : init === nothing ? Base.reduce_first(op, a[at]) : op(init, a[at])
    end
    out
end
# The sum of a vector adds in blocks, as Base does by a method that calls itself, so that
# an entry far down is not off by the rounding of every sum before it.
@inline function Base.cumsum!(out::DeviceArray{R}, v::AbstractVector; dims::Integer = 1) where {R}
    size(out) == size(v) || (fail!(out.arena, WRONG_SHAPE); return out)
    dims >= 1 || (fail!(out.arena, OUT_OF_RANGE); return out)
    dims == 1 || return copyto!(out, v)
    before = part = _neutral(Base.add_sum, R)
    for i in 1:length(out)
        part = Base.add_sum(part, convert(R, v[i]))
        value = Base.add_sum(before, part)
        out[i] = value
        i % 128 == 0 && ((before, part) = (value, _neutral(Base.add_sum, R)))
    end
    out
end

"""
    Positions{N}

The positions `argmin(a; dims)` gives, a `CartesianIndex{N}` each. Only the place
along the reduced axis is stored. The other numbers of a position follow from
where it stands.
"""
struct Positions{N,M,A<:DeviceArray{Int,M}} <: AbstractArray{CartesianIndex{N},M}
    places::A
    dims::NTuple{N,Int}
    axis::Int
end
Base.size(p::Positions) = size(p.places)
Base.IndexStyle(::Type{<:Positions}) = IndexLinear()
@inline _arena(p::Positions) = p.places.arena
@inline _read(p::Positions{N}, i::Int) where {N} =
    CartesianIndex(ntuple(k -> k == p.axis ? _read(p.places, i) : _coordinate(p.dims, k, i - 1), Val(N)))
# Coordinate `k` of the entry after `before` others. The checked division can throw.
@inline function _coordinate(dims::NTuple{N,Int}, k::Int, before::Int) where {N}
    side = prod(ntuple(j -> j < k ? dims[j] : 1, Val(N)))
    whole = _quotient(before, side)
    whole - dims[k] * _quotient(whole, dims[k]) + 1
end
@inline _quotient(a::Int, b::Int) = Core.Intrinsics.sdiv_int(a, max(b, 1))
Base.@propagate_inbounds function Base.getindex(p::Positions{N}, i::Int) where {N}
    @boundscheck 1 <= i <= length(p) || (fail!(_arena(p), OUT_OF_RANGE); return CartesianIndex(ntuple(_ -> 0, Val(N))))
    _read(p, i)
end
Base.@propagate_inbounds Base.getindex(p::Positions{N,M}, index::Vararg{Int,M}) where {N,M} = p[_linear(size(p), index)]
Base.@propagate_inbounds Base.getindex(p::Positions{N,1}, i::Int) where {N} = invoke(getindex, Tuple{Positions{N},Int}, p, i)
@inline function Base.reshape(p::Positions, dims::Dims)
    _entries(dims) == length(p) || fail!(_arena(p), WRONG_SHAPE)
    places = p.places
    status(_arena(p)) == 0 || (dims = map(_ -> 0, dims))
    Positions(_reshaped(places, dims), p.dims, p.axis)
end
@inline _reshaped(a::ArenaArray{T}, dims::Dims) where {T} = ArenaArray{T}(a.arena, a.before, dims)
Broadcast.BroadcastStyle(::Type{<:Positions}) = ArenaStyle()

# The entry at a position, and the entries at several.
Base.@propagate_inbounds Base.getindex(a::DeviceArray{T,N}, at::CartesianIndex{N}) where {T,N} = a[Tuple(at)...]
@inline function Base.getindex(a::DeviceArray{T,N}, at::Positions{N}) where {T,N}
    out = allocate(a.arena, T, status(a.arena) == 0 ? size(at) : map(_ -> 0, size(at)))
    for i in 1:length(out)
        _write!(out, a[Tuple(_read(at, i))...], i)
    end
    out
end

# Julia's order: the first extreme entry, -0.0 below 0.0, and a NaN before all.
@inline function _extremes(f, a::DeviceArray, axis::Int)
    places = _results(Int, a, axis, true)
    if length(places) > 0
        fill!(places, 1)
        side, n, blocks = _lanes(size(a), axis)
        for block in 1:blocks, k in 2:n, i in 1:side
            o, first = i + side * (block - 1), i + side * n * (block - 1)
            _displaces(f, _read(a, first + side * (_read(places, o) - 1)), _read(a, first + side * (k - 1))) &&
                _write!(places, k, o)
        end
    end
    _positions(places, axis)
end
@inline _positions(places::DeviceArray{Int,1}, axis::Int) = places
@inline _positions(places::DeviceArray, axis::Int) = Positions(places, size(places), axis)
# Of the whole array: an integer for a vector, as in Julia, else a `CartesianIndex`.
@inline function _extremes(f, a::DeviceArray, ::Colon)
    length(a) == 0 && fail!(a.arena, EMPTY)
    at = 1
    for i in 2:length(a)
        at = ifelse(_displaces(f, _read(a, at), _read(a, i)), i, at)
    end
    _position_of(a, at)
end
@inline _position_of(a::DeviceArray{T,1}, at::Int) where {T} = at
@inline _position_of(a::DeviceArray{T,N}, at::Int) where {T,N} =
    CartesianIndex(ntuple(k -> _coordinate(size(a), k, at - 1), Val(N)))
@inline Base.argmin(a::DeviceArray; dims = :) = _extremes(argmin, a, dims)
@inline Base.argmax(a::DeviceArray; dims = :) = _extremes(argmax, a, dims)
@inline Base.findmin(a::DeviceArray; dims = :) = (at = argmin(a; dims); (a[at], at))
@inline Base.findmax(a::DeviceArray; dims = :) = (at = argmax(a; dims); (a[at], at))
