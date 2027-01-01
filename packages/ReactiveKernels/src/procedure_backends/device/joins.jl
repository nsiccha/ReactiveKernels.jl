# Arrays below and beside each other: `vcat`, `hcat` and `[a b; c d]`. Base takes each by its
# position, in a loop. They can have types of their own, as an array that all slots share
# beside one of the slot's own, and then only the running code knows the type of the one at
# a position, which no device can ask. The copies here are written out, one for each array.

# Arrays of the arena that are dense in Julia, and what may stand after the first of them.
const _Column = DeviceVector{<:Number}
const _Block = Union{_Column, DeviceArray{<:Number,2}, _OtherMatrix, _Flipped{<:Number}, _Triangle}
const _MoreColumns = Union{_Column, AbstractRange{<:Number}}
const _AdjointColumn = LinearAlgebra.Adjoint{<:Number,<:_MoreColumns}
const _TransposeColumn = LinearAlgebra.Transpose{<:Number,<:_MoreColumns}
const _MoreBlocks = Union{_Block, AbstractRange{<:Number}, _AdjointColumn, _TransposeColumn}
# What a kernel's own code may join. Numbers stand among numbers and vectors, or among turned
# vectors: beside a matrix Base may repeat one, which stays Base's.
const _Part = Union{Number, _MoreBlocks}
const _Columns = Tuple{Vararg{Union{Number,_MoreColumns}}}
const _TurnedColumns = Union{Tuple{Vararg{Union{Number,_AdjointColumn}}}, Tuple{Vararg{Union{Number,_TransposeColumn}}}}
@inline _stand(join, parts::Tuple) = parts isa Tuple{Vararg{_MoreBlocks}} || parts isa (join === _below ? _Columns : _TurnedColumns)

@inline _native_cat_block!(out::StoredArray, stride, row, column, a::Number) = (_write!(out, a, column * stride + row + 1); out)
@inline function _native_cat_block!(out::StoredArray, stride, row, column, a::AbstractArray)
    for j in 1:size(a, 2), i in 1:size(a, 1)
        _write!(out, _block_entry(a, i, j), (column + j - 1) * stride + row + i)
    end
    out
end
@inline _block_entry(a, i::Int, j::Int) = _at(a, i, j)
# `_at` is for the entries of a triangular matrix that need not be zero.
@inline function _block_entry(a::_Triangle, i::Int, j::Int)
    from, to = _in_row(a, i)
    from <= j <= to ? _at(a, i, j) : zero(eltype(a))
end
@inline function _below(arena::Arena, ::Type{T}, parts::Tuple) where {T}
    height, width = _native_cat_height_sum(parts), size(parts[1], 2)
    out = _for_blocks(arena, T, height, width, _native_cat_widths_equal(width, parts))
    length(out) == 0 ? out : _native_vcat_copy!(out, height, 0, parts)
end
@inline function _below(arena::Arena, ::Type{T}, parts::_Columns) where {T}
    n = _native_cat_height_sum(parts)
    out = allocate(arena, T, (n,))
    length(out) == 0 ? out : _native_vcat_copy!(out, n, 0, parts)
end
@inline function _beside(arena::Arena, ::Type{T}, parts::Tuple) where {T}
    height, width = size(parts[1], 1), _native_cat_width_sum(parts)
    out = _for_blocks(arena, T, height, width, _native_cat_heights_equal(height, parts))
    length(out) == 0 ? out : _native_hcat_copy!(out, height, 0, parts)
end
# `hcat(x', y')` is a turned vector in Julia, whose product with a vector is a number.
@inline _in_a_row(arena::Arena, ::Type{T}, parts::Tuple) where {T} = _beside(arena, T, parts)
@inline _in_a_row(arena::Arena, ::Type{T}, parts::Tuple{Vararg{Number}}) where {T} = _beside(arena, T, parts)
@inline _in_a_row(arena::Arena, ::Type{T}, parts::Tuple{Vararg{Union{Number,_AdjointColumn}}}) where {T} =
    adjoint(_below(arena, T, _entries((_, x) -> adjoint(x), nothing, parts)))
@inline _in_a_row(arena::Arena, ::Type{T}, parts::Tuple{Vararg{Union{Number,_TransposeColumn}}}) where {T} =
    transpose(_below(arena, T, _entries((_, x) -> transpose(x), nothing, parts)))
@inline function _in_rows(arena::Arena, ::Type{T}, rows::Tuple{Vararg{Int}}, parts::Tuple) where {T}
    height, width, fits = _block_sides(rows, _native_cat_heights(parts), _native_cat_widths(parts))
    out = _for_blocks(arena, T, height, width, fits)
    length(out) == 0 ? out : _native_hvcat_copy!(out, height, rows, parts)
end
# The sides of `[a b; c d]`, and whether its arrays fit together.
@inline function _block_sides(rows::Tuple{Vararg{Int}}, heights::Tuple, widths::Tuple)
    all(>(0), rows) && sum(rows) == length(heights) || return 0, 0, false
    k = height = width = 0
    fits = true
    for i in 1:length(rows)
        tall, wide = heights[k+1], 0
        for _ in 1:rows[i]
            k += 1
            fits &= heights[k] == tall
            wide += widths[k]
        end
        i == 1 && (width = wide)
        fits &= wide == width
        height += tall
    end
    height, width, fits
end
# A matrix of these sides. It has no entries where they do not fit or the storage ran out.
@inline function _for_blocks(arena::Arena, ::Type{T}, height::Int, width::Int, fits::Bool) where {T}
    fits || _other_sides(arena)
    allocate(arena, T, fits ? (height, width) : (0, 0))
end
@inline function _other_sides(arena::Arena)
    _catching(arena) && throw(DimensionMismatch("arrays that stand below or beside each other have different sides"))
    fail!(arena, WRONG_SHAPE)
end

# Every call of Base's ends in these, also one in a function that a kernel calls and one
# with a type, `Float64[a; b]`. For entries that the arena has no room for they stay Base's.
for (f, join, Parts, Others) in ((:_typed_vcat, :_below, :(Tuple{_Column,Vararg{_MoreColumns}}), :AbstractVector),
        (:_typed_vcat, :_below, :(Tuple{_Block,Vararg{_MoreBlocks}}), :AbstractVecOrMat), (:_typed_hcat, :_beside, :(Tuple{_Block,Vararg{_MoreBlocks}}), :AbstractVecOrMat))
    @eval @inline function Base.$f(::Type{T}, parts::$Parts) where {T<:Number}
        arena = _arena(parts[1])
        _holds(arena, T) ? $join(arena, T, parts) : invoke(Base.$f, Tuple{Type{T},Tuple{Vararg{$Others}}}, T, parts)
    end
end
@inline function Base.typed_hvcat(::Type{T}, rows::Tuple{Vararg{Int}}, a::_Block, others::Vararg{_MoreBlocks,N}) where {T<:Number,N}
    arena = _arena(a)
    _holds(arena, T) ? _in_rows(arena, T, rows, (a, others...)) :
        invoke(Base.typed_hvcat, Tuple{Type{T},Tuple{Vararg{Int}},Vararg{AbstractVecOrMat}}, T, rows, a, others...)
end
