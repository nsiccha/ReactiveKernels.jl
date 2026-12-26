# eachrow / eachcol are vectors of views. Both the collection and a cell's
# view name the same matrix. Selecting a slice fixes one index, leaving the
# other for the cell's reads. Neither operation needs an array of its own.
struct _CppSlices
    matrix::Union{_CppValue,_CppCapture}
    axis::Int  # the axis of the rows or columns, in the stored matrix
    position::Union{Nothing,_CppValue,_CppCapture}
    T::Type
end

function _cpp_slices(ctx, f, x)
    axis = f === eachrow ? 1 : 2
    T = _cpp_operand_type(x)
    if x isa _CppTransposedMatrix
        x, axis = x.matrix, 3 - axis
    end
    _cpp_is_matrix(x) && eltype(x.T) in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "`", f, "` is translated for numerical matrices, got ", T)
    _cpp_end_expiry!(ctx, x)
    _cpp_is_local_name(ctx, x.code) || (x = _cpp_argument!(ctx, x, false))
    _CppSlices(x, axis, nothing, Core.Compiler.return_type(f, Tuple{T}))
end

_cpp_unstored(::_CppSlices) = true
_cpp_operand_type(x::_CppSlices) = x.T
_cpp_value(ctx, x::_CppSlices) = _cpp_error(ctx, "a ", x.T,
    " has no C++ storage of its own; read its entries or copy the selected row or column")
_cpp_matrix_operand!(ctx, x::_CppSlices) = x
_cpp_is_array(::_CppSlices) = true
_cpp_broadcast_rank(::_CppSlices) = 1
_cpp_broadcast_arrays!(ctx, arrays, x::_CppSlices) = push!(arrays, x)
_cpp_broadcast_extent(x::_CppSlices, d) = _cpp_array_extent(x, d)
_cpp_array_extent(x::_CppSlices, d) = d == 1 ? _cpp_array_length(x) : "int64_t(1)"
_cpp_array_length(x::_CppSlices) = _cpp_array_extent(x.matrix, x.position === nothing ? x.axis : 3 - x.axis)

# A called body takes the parent and, for one row or column, its index as
# runtime arguments. Only the choice of axis belongs to the helper's code.
_cpp_lift(x::_CppSlices, captured) = _CppSlices(_cpp_lift_operand(x.matrix, captured), x.axis,
    _cpp_lift_operand(x.position, captured), x.T)
_cpp_unlift(x::_CppSlices, bound) = _CppSlices(_cpp_unlift(x.matrix, bound), x.axis,
    _cpp_unlift(x.position, bound), x.T)
_cpp_current(ctx, x::_CppSlices, name = nothing) =
    _CppSlices(_cpp_current(ctx, x.matrix, name), x.axis, x.position, x.T)
_cpp_captured!(ctx, x::_CppSlices) = _CppSlices(_cpp_captured!(ctx, x.matrix), x.axis,
    _cpp_captured!(ctx, x.position), x.T)
function _cpp_bind_slices!(ctx, name, x::_CppSlices)
    parent = _cpp_bind_parent!(ctx, name, x.T, x.matrix)
    ctx.locals[name] = _CppSlices(parent, x.axis, x.position, x.T)
end

_cpp_selected(x::_CppSlices, i) = _CppSlices(x.matrix, x.axis, i, eltype(x.T))
_cpp_slice_entry(ctx, x::_CppSlices, j) = _cpp_matrix_at(ctx, x.matrix,
    x.axis == 1 ? Any[x.position, j] : Any[j, x.position])
function _cpp_broadcast_element(ctx, x::_CppSlices, indices)
    i = _CppValue(_cpp_broadcast_position(x, 1, first(indices)), Int64)
    x.position === nothing ? _cpp_selected(x, i) : _cpp_slice_entry(ctx, x, i)
end

function _cpp_matrix_at(ctx, x::_CppSlices, indices)
    length(indices) == 1 && _cpp_integer_index(only(indices)) ||
        _cpp_error(ctx, "a row or column of a matrix and its entries are selected by one integer")
    i = only(indices)
    x.position === nothing || return _cpp_slice_entry(ctx, x, i)
    # Check selection even if the row is empty or only its length is read.
    at = _cpp_name_value!(ctx, :slice_index, _cpp_index(ctx, i))
    _cpp_guard!(ctx, "$at < 1 || $at > $(_cpp_array_length(x))", 3, "std::out_of_range(\"RK slice index\")")
    _cpp_selected(x, _CppValue(at, Int64))
end

function _cpp_slices_call(ctx, f, args)
    x = first(args)
    f === getindex && return _cpp_matrix_at(ctx, x, args[2:end])
    if f in (length, firstindex, lastindex, isempty, eachindex, size, axes)
        # Reuse the one-based vector shape operations without reading any entry.
        axis = _CppValue("rk_cpp::range{1, $(_cpp_array_length(x))}", UnitRange{Int64})
        return _cpp_call(ctx, f, Any[axis; args[2:end]])
    end
    length(args) == 1 || return nothing
    f === typeof && return x.T
    f === eltype && return eltype(x.T)
    if x.position !== nothing
        f in (copy, collect) && return _cpp_slice_entry(ctx, x, Colon())
        f in (sum, prod) && return _cpp_call(ctx, f, Any[identity, x])
    end
    nothing
end
_cpp_reduced_collection(ctx, f, x::_CppSlices; text = false) = x.position !== nothing
