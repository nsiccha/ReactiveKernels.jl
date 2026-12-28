# Products of matrices, also of transposed, reshaped and triangular ones, and those
# with a vector. Base's own call BLAS, or keep blocks of a large product on the heap.

const _Turned = Union{LinearAlgebra.Adjoint{<:Number,<:DeviceArray{<:Number,2}}, LinearAlgebra.Transpose{<:Number,<:DeviceArray{<:Number,2}}}
const _OtherMatrix = Union{_Turned, _Viewed{<:Number,2}}
const _Square = Union{DeviceArray{<:Number,2}, _OtherMatrix}
const _Lower = Union{LinearAlgebra.LowerTriangular{<:Number,<:_Square}, LinearAlgebra.UnitLowerTriangular{<:Number,<:_Square}}
const _Upper = Union{LinearAlgebra.UpperTriangular{<:Number,<:_Square}, LinearAlgebra.UnitUpperTriangular{<:Number,<:_Square}}
const _Triangle = Union{_Lower, _Upper}
const DeviceVector{T} = Union{DeviceArray{T,1}, _Viewed{T,1}}
@inline _arena(t::_Triangle) = _arena(parent(t))

# The entry in row `i` and column `j` of a matrix, or `i` of a vector. All are in range.
@inline _at(x::AbstractVector, i::Int, j::Int) = _read(x, i)
@inline _at(m::DeviceArray{<:Any,2}, i::Int, j::Int) = _read(m, i + size(m, 1) * (j - 1))
@inline _at(m::Within{<:Any,2}, i::Int, j::Int) = _at(m.array, i, j)
@inline _at(m::Base.ReshapedArray{<:Any,2}, i::Int, j::Int) = _read(parent(m), i + size(m, 1) * (j - 1))
@inline _at(m::LinearAlgebra.Adjoint{<:Any,<:AbstractMatrix}, i::Int, j::Int) = adjoint(_at(parent(m), j, i))
@inline _at(m::LinearAlgebra.Transpose{<:Any,<:AbstractMatrix}, i::Int, j::Int) = _at(parent(m), j, i)
@inline _at(m::LinearAlgebra.AbstractTriangular, i::Int, j::Int) = _at(parent(m), i, j)
@inline _at(m::Union{LinearAlgebra.UnitLowerTriangular,LinearAlgebra.UnitUpperTriangular}, i::Int, j::Int) =
    i == j ? one(eltype(m)) : _at(parent(m), i, j)
@inline _at(m::AbstractMatrix, i::Int, j::Int) = @inbounds m[i, j]
# Where in row `i` the first and the last entry stand that need not be zero, and in column `j`.
@inline _in_row(m, i::Int) = (1, size(m, 2))
@inline _in_row(m::_Lower, i::Int) = (1, i)
@inline _in_row(m::_Upper, i::Int) = (i, size(m, 2))
@inline _in_column(m, j::Int) = (1, size(m, 1))
@inline _in_column(m::_Lower, j::Int) = (j, size(m, 1))
@inline _in_column(m::_Upper, j::Int) = (1, j)

@inline function _product(a, b, dims)
    # `promote_op` would leave its loop over the types in a shader.
    arena, product = _arena(a), zero(eltype(a)) * zero(eltype(b))
    size(a, 2) == size(b, 1) || (fail!(arena, WRONG_SHAPE); dims = map(_ -> 0, dims))
    out = allocate(arena, typeof(product + product), dims)
    length(out) == 0 && return out
    for j in 1:size(b, 2), i in 1:size(a, 1)
        (from, to), (top, bottom) = _in_row(a, i), _in_column(b, j)
        total = zero(eltype(out))
        for k in max(from, top):min(to, bottom)
            total += _at(a, i, k) * _at(b, k, j)
        end
        _write!(out, total, i + size(a, 1) * (j - 1))
    end
    out
end
# Written out for the pairs of types, so that none is as special as one of LinearAlgebra's.
for A in (:(DeviceArray{<:Number,2}), :_OtherMatrix, :_Triangle), B in (:(DeviceArray{<:Number,2}), :_OtherMatrix, :_Triangle)
    @eval @inline Base.:*(a::$A, b::$B) = _product(a, b, (size(a, 1), size(b, 2)))
end
for A in (:_OtherMatrix, :_Triangle)
    @eval @inline Base.:*(a::$A, x::DeviceVector{<:Number}) = _product(a, x, (size(a, 1),))
end
@inline Base.:*(a::DeviceArray{<:Number,2}, x::_Viewed{<:Number,1}) = _product(a, x, (size(a, 1),))

# sum(x .* table[index, :]; dims = D). Check the gather even when the
# broadcast is empty. The running total visits one row or column in the
# order of _combine!, but never stores the individual products.
@inline function _indexed_sum(::Val{D}, ::Val{First}, flatten, x, table, index) where {D,First}
    arena = _arena(table)
    checkbounds(table, index, :)
    m, n = _joint(arena, size(x), (length(index), size(table, 2)))
    dims = flatten === identity ? _reduced((m, n), D) : (D == 2 ? m : n,)
    a0, b0 = zero(eltype(x)), zero(eltype(table))
    start = _neutral(Base.add_sum, typeof(First ? b0 * a0 : a0 * b0))
    out = allocate(arena, typeof(start), status(arena) == 0 ? dims : map(_ -> 0, dims))
    for lane in 1:length(out)
        fixed = D == 2 ? _entry(index, (lane,)) : 0
        total = start
        for k in 1:(D == 2 ? n : m)
            i, j = D == 2 ? (lane, k) : (k, lane)
            row = D == 2 ? fixed : _entry(index, (i,))
            a = _entry(x, (i, j))
            b = _at(table, row % Int, size(table, 2) == 1 ? 1 : j)
            total = Base.add_sum(total, First ? b * a : a * b)
        end
        _write!(out, total, lane)
    end
    out
end
