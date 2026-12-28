# Views, reshaped arrays and `x'` around each other (`Within`).

@inline _within(a::Wrapped) = Within(_arena(a), a)
@inline _within(a::DeviceArray) = a
Base.size(a::Within) = size(a.array)
Base.IndexStyle(::Type{<:Within{T,N,X}}) where {T,N,X} = IndexStyle(X)
@inline _read(a::Within, i::Int) = _read(a.array, i)
Base.@propagate_inbounds Base.getindex(a::Within, i::Int) = a.array[i]
Base.@propagate_inbounds Base.getindex(a::Within{T,1}, i::Int) where {T} = a.array[i]
Base.@propagate_inbounds Base.getindex(a::Within{T,N}, index::Vararg{Int,N}) where {T,N} = a.array[index...]
Base.@propagate_inbounds Base.setindex!(a::Within, value, i::Int) = (a.array[i] = value; a)
Base.@propagate_inbounds Base.setindex!(a::Within{T,1}, value, i::Int) where {T} = (a.array[i] = value; a)
Base.@propagate_inbounds Base.setindex!(a::Within{T,N}, value, index::Vararg{Int,N}) where {T,N} = (a.array[index...] = value; a)
@inline Base.copy(a::Within{T}) where {T} = store_all!(allocate(a.arena, T, size(a)), a)
@inline Base.similar(a::Within, ::Type{T}, dims::Dims{N}) where {T,N} = _like(a.arena, T, dims)

# Where Julia would put one around another. A view of a view is one view already.
const _NoView = Union{Base.ReshapedArray{<:Any,<:Any,<:DeviceArray}, PermutedDimsArray{<:Any,<:Any,<:Any,<:Any,<:DeviceArray}, _Flipped}
@inline Base.view(a::_NoView, index::Vararg{Any,M}) where {M} = view(_within(a), index...)
@inline Base.adjoint(a::_Viewed{<:Any,1}) = LinearAlgebra.Adjoint(_within(a))
@inline Base.adjoint(a::_Viewed{<:Any,2}) = LinearAlgebra.Adjoint(_within(a))
@inline Base.transpose(a::_Viewed{<:Any,1}) = LinearAlgebra.Transpose(_within(a))
@inline Base.transpose(a::_Viewed{<:Any,2}) = LinearAlgebra.Transpose(_within(a))
@inline Base.PermutedDimsArray(a::Wrapped, order) = PermutedDimsArray(_within(a), order)
# Of a view with gaps, Base's `reshape` first works out how to divide by its sides, in a
# loop with whole numbers of 64 bits. Read by one position, the view finds the entry itself.
@inline Base.reshape(a::Union{SubArray{<:Any,<:Any,<:DeviceArray},PermutedDimsArray{<:Any,<:Any,<:Any,<:Any,<:DeviceArray},_Flipped}, dims::Dims) =
    reshape(_within(a), dims)
@inline Base.reshape(a::Base.ReshapedArray{<:Any,<:Any,<:DeviceArray}, dims::Dims) = reshape(parent(a), dims)
@inline function Base.reshape(a::DeviceArray{T,N}, dims::Dims{M}) where {T,N,M}
    _entries(dims) == length(a) || _other_length(length(a), dims)
    M == N == 1 ? (a isa Within ? a.array : a) : _reshaped(a, dims)
end
@inline _reshaped(a::DeviceArray, dims::Dims) = Base.ReshapedArray(a, dims, ())
# `reshape` of an `Array` is an `Array`. So is one of an array in the arena: two arms that
# give a vector, one of them by `vec`, give the same type.
@inline _reshaped(a::ArenaArray{T}, dims::Dims) where {T} = ArenaArray{T}(a.arena, a.before, dims)
# A device cannot put a message together. This one is put together where it is printed.
@noinline _other_length(n, dims) = throw(DimensionMismatch(LazyString("an array of ", n, " entries cannot have the size ", dims)))
# `a[indices]`. Base throws where the new array has another size, with a message a device
# cannot make. Here it has one only when the storage ran out, which the arena has noted.
@inline function Base._unsafe_getindex(::IndexStyle, a::Union{DeviceArray,Wrapped}, index::Vararg{Union{Real,AbstractArray},N}) where {N}
    shape = Base.index_shape(index...)
    out = similar(a, shape)
    map(length, axes(out)) == map(length, shape) && Base._unsafe_getindex!(out, a, index...)
    out
end
# One index into an array of more axes counts through all its entries: a view of the
# reshaped array.
for N in 2:4, A in (:(DeviceArray{<:Any,$N}), :(SubArray{<:Any,$N,<:DeviceArray}), :(Base.ReshapedArray{<:Any,$N,<:DeviceArray}),
        :(PermutedDimsArray{<:Any,$N,<:Any,<:Any,<:DeviceArray}), (N == 2 ? (:_Flipped,) : ())...)
    @eval @inline Base.view(a::$A, at::Union{AbstractVector{<:Integer},Colon}) = view(_within(reshape(a, (length(a),))), at)
end
