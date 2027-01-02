# Arrays that are computed where they are read, for a density whose gradient is
# taken inside a kernel.
#
# The reverse pass needs the entries of a temporary array again. Enzyme cannot
# tell that nothing has overwritten them in the arena, so it saves each one, in
# memory it allocates. That is what takes the time on a GPU. An elementwise
# expression that is not stored needs none of it: its entries are computed again
# from arrays that nobody writes.
#
# Only such arrays may be left out. All that a density is given is an `Unstored`
# array, which cannot be written, and an expression over those is one too. An
# expression that reads an array the density made itself, which it may write
# later, is stored at once, as everywhere else.

"""
    Unstored{T,N}

An array inside a [`DeviceGradient`](@ref) that can be read and not written:
an argument of the density, a part of one, or an elementwise expression over
them, computed where it is read. `copy` stores it.
"""
struct Unstored{T,N,S,A<:Arena} <: AbstractArray{T,N}
    arena::A
    dims::NTuple{N,Int}
    source::S
end
@inline Unstored{T}(arena::A, dims::NTuple{N,Int}, source::S) where {T,N,S,A<:Arena} = Unstored{T,N,S,A}(arena, dims, source)
@inline unstored(x) = x
@inline unstored(x::Union{ArenaArray{T},SharedArray{T},RecordArray{T}}) where {T} = Unstored{T}(x.arena, size(x), x)
@inline unstored(x::Union{Tuple,NamedTuple}) = _entries((_, y) -> unstored(y), nothing, x)

# What the entries come from: an array, a part of one from `before + 1` on, the
# entries of one at given positions, a matrix product, or a function of entries.
struct Part{X<:AbstractVector,I}
    array::X
    before::Int
end
# With the type `I` of its positions where it is a view in Julia.
@inline Part(array::X, before::Int, ::Type{I} = Nothing) where {X,I} = Part{X,I}(array, before)
struct Picked{X<:AbstractVector,I<:AbstractVector{Int}}
    array::X
    at::I
end
struct Product{M<:AbstractMatrix,X<:AbstractVector}
    matrix::M
    vector::X
end
struct Applied{F,A<:Tuple}
    f::F
    args::A
end
# The content of a `Ref`, which as a mutable object would need an address.
struct Held{V}
    value::V
end

Base.size(a::Unstored) = a.dims
# As for a `SharedArray`, which this can read from.
Base.dataids(a::Unstored{<:Any,<:Any,<:AbstractArray}) = Base.dataids(a.source)
Base.dataids(a::Unstored{<:Any,<:Any,<:Part}) = Base.dataids(a.source.array)
Base.mightalias(a::Unstored{<:Any,<:Any,<:Part}, b::Unstored{<:Any,<:Any,<:Part}) = !Base._isdisjoint(Base.dataids(a), Base.dataids(b)) &&
    (a.source.array !== b.source.array || a.source.before < b.source.before + length(b) && b.source.before < a.source.before + length(a))
Base.IndexStyle(::Type{<:Unstored}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(a::Unstored{T}, i::Int) where {T}
    @boundscheck 1 <= i <= length(a) || (_bad_index(a, (i,)); return _blank(a.arena, T))
    _read(a, i)
end
Base.@propagate_inbounds Base.getindex(a::Unstored{T,N}, index::Vararg{Int,N}) where {T,N} = a[_linear_index(a, index)]
Base.@propagate_inbounds Base.getindex(a::Unstored{T,1}, i::Int) where {T} = invoke(getindex, Tuple{Unstored{T},Int}, a, i)
# `storage_needed` runs the method on the host first, so this is said there.
@noinline _not_written() = throw(ProcedureError("a density whose gradient is taken inside a method writes into an ",
    "argument or into the result of an elementwise expression, which is not stored there; write `copy(...)` around it"))
Base.setindex!(::Unstored, value, ::Vararg{Int}) = _not_written()
@inline function Base.getindex(a::Unstored{T,1}, part::AbstractUnitRange{Int}) where {T}
    n, before = length(part), first(part) - 1
    n == 0 || (before >= 0 && last(part) <= length(a)) || (_bad_index(a, (part,)); n = 0)
    Unstored{T}(a.arena, (n,), Part(a, before))
end
@inline function Base.view(a::Unstored{T,1}, part::I) where {T,I<:AbstractUnitRange{Int}}
    p = a[part]
    Unstored{T}(p.arena, p.dims, Part(a, p.source.before, I))
end
@inline function Base.getindex(a::Unstored{T,1}, at::Unstored{Int,1}) where {T}
    n = length(at)
    for i in 1:n
        1 <= _read(at, i) <= length(a) || (_bad_index(a, (at,)); n = 0; break)
    end
    Unstored{T}(a.arena, (n,), Picked(a, at))
end
@inline _read(a::Unstored, i::Int) = _read(a.source, i)
@inline _read(p::Part, i::Int) = _read(p.array, p.before + i)
@inline _read(p::Picked, i::Int) = _read(p.array, _read(p.at, i))
@inline _read(a::Unstored{T,1,<:Applied}, i::Int) where {T} = _entry(a, (i,))
@inline function _read(p::Product, i::Int)
    rows, columns = size(p.matrix)
    total = zero(Base.promote_op(*, eltype(p.matrix), eltype(p.vector)))
    for j in 1:columns
        total += _read(p.matrix, i + rows * (j - 1)) * _read(p.vector, j)
    end
    total
end
@inline Base.copy(a::Unstored{T}) where {T} = store_all!(allocate(a.arena, T, a.dims), a)
@inline Base.similar(a::Unstored, ::Type{T}, dims::Dims{N}) where {T,N} = _like(a.arena, T, dims)

# The vector of a product is read once per row, so an expression is stored first.
@inline _once(x) = x
@inline _once(x::Unstored{T,1,<:Applied}) where {T} = unstored(copy(x))
@inline function Base.:*(m::Unstored{T,2}, x::Unstored{S,1}) where {T,S}
    rows, columns = size(m)
    vector = _once(x)
    # Also when there was no storage for the vector: then nothing may read it.
    columns == length(vector) || (fail!(m.arena, WRONG_SHAPE); rows = 0)
    Unstored{Base.promote_op(*, T, S)}(m.arena, (rows,), Product(m, vector))
end
