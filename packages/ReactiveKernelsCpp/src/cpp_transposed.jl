# A transposed vector or matrix as a value of its own: named by a kernel's
# statement or a local, passed to a kernel, a recorded helper or a function,
# measured and indexed (snag `cpp-named-transp-9d91c72e`). Julia's wrapper
# shares its parent's memory, and so does the translation: the value is known
# while translating, like a function's (`_CppClosure`), and stands for the
# parent's C++ storage read in transposed order. Nothing copies the parent, so
# a product keeps its type (`row * y` is a number) and `vec(row)` is the
# parent itself. Where a C++ value is needed, in an output, a tuple, a stored
# element or the arms of a conditional, `_cpp_value` refuses it.
const _CppTransposed = Union{_CppRowVector,_CppTransposedMatrix}

_cpp_transposed_parent(x::_CppRowVector) = x.vector
_cpp_transposed_parent(x::_CppTransposedMatrix) = x.matrix
_cpp_transposed_of(x::_CppRowVector, array) = _CppRowVector(array, x.wrapper)
_cpp_transposed_of(x::_CppTransposedMatrix, array) = _CppTransposedMatrix(array, x.wrapper)
# The type Julia's `transpose` or `adjoint` gives the parent.
_cpp_transposed_type(x::_CppTransposed) =
    Core.Compiler.return_type(x.wrapper, Tuple{_cpp_transposed_parent(x).T})

# A value no C++ local holds: the recipes, calls and bodies that receive it
# read it while translating.
_cpp_unstored(x) = _cpp_is_function(x) || x isa _CppTransposed || x isa _CppLazyArray

# `x` with its parent in a local, for a value that is read any number of
# times. None of those reads is the last of the parent's storage, so no later
# `copy` takes it (`_cpp_pass_storage!`).
function _cpp_held_transposed(ctx, x::_CppTransposed)
    array = _cpp_transposed_parent(x)
    _cpp_end_expiry!(ctx, array)
    _cpp_is_local_name(ctx, array.code) && return x
    name = _cpp_name!(ctx, :transposed)
    _cpp_line!(ctx, "auto&& $name [[maybe_unused]] = $(array.code);")
    !_cpp_is_portable(ctx) && array.owned === true && _cpp_computes_array(array.code) &&
        push!(ctx.ownership.temporaries, name)
    _cpp_transposed_of(x, _CppValue(name, array.T, array.owned))
end
_cpp_matrix_operand!(ctx, x::_CppTransposed) = _cpp_held_transposed(ctx, x)
function _cpp_current(ctx, x::_CppTransposed, name = nothing)
    parent = _cpp_transposed_parent(x)
    current = _cpp_current(ctx, parent, name)
    current === parent ? x : _cpp_transposed_of(x, current)
end
_cpp_argument!(ctx, x::_CppTransposed, takes, fields = nothing) = _cpp_held_transposed(ctx, x)
_cpp_captured!(ctx, x::_CppTransposed) =
    _cpp_transposed_of(x, _cpp_captured!(ctx, _cpp_transposed_parent(x)))

# Passed to a call that becomes a C++ function of its own, the parent is a
# parameter of that function, as a function's captures are (`_cpp_lift`).
function _cpp_lift(x::_CppTransposed, captured)
    push!(captured, :transposed => _cpp_transposed_parent(x))
    _cpp_transposed_of(x, _CppCapture(length(captured)))
end
_cpp_unlift(x::_CppTransposed, bound) =
    _cpp_transposed_of(x, _cpp_unlift(_cpp_transposed_parent(x), bound))

# `row = transpose(w)` in a source body. The local keeps the array `w` holds
# now, also where the body later assigns `w` another one, so the parent gets a
# local of its own. A portable array is a handle, which shares the elements.
# The exception runtime's owned vectors each hold their own storage: the local
# takes over a temporary's, and refuses one the source may still write, as
# `b = a` does. One name keeps one transposed array, as it keeps one function.
function _cpp_bind_transposed!(ctx, name, x::_CppTransposed)
    parent = _cpp_bind_parent!(ctx, name, _cpp_transposed_type(x), _cpp_transposed_parent(x))
    ctx.locals[name] = _cpp_transposed_of(x, parent)
end
function _cpp_bind_parent!(ctx, name, T, array)
    haskey(ctx.locals, name) && _cpp_error(ctx, "local `", name, "` is assigned a ", T,
        " after another value; C++ emission translates a local that keeps one array wrapper")
    S = get(ctx.declarations, name, Any)
    T <: S || _cpp_error(ctx, "local `", name, "` is declared ", S, " and assigned a ", T)
    _cpp_end_expiry!(ctx, array)
    _cpp_is_portable(ctx) || array.owned !== true || array.code in ctx.ownership.temporaries ||
        !_cpp_is_local_name(ctx, array.code) || _cpp_error(ctx, "`", name, "` names a ", T,
            " of an array that the source may still write, whose storage it shares in Julia, which the ",
            "exception runtime cannot; `runtime = :portable` translates it")
    delete!(ctx.pending, name)
    code = _cpp_name!(ctx, name)
    _cpp_line!(ctx, "auto $code [[maybe_unused]] = $(array.code);")
    _CppValue(code, array.T, array.owned)
end

# A fresh dense matrix of the entries: `permutedims` of the parent.
_cpp_transposed_copy(ctx, x::_CppRowVector) = _cpp_permutedims(ctx, Any[x.vector])
_cpp_transposed_copy(ctx, x::_CppTransposedMatrix) = _cpp_call(ctx, _cpp_linear_transposed_copy,
    Any[x.matrix, _cpp_literal(ctx, zero(eltype(x.matrix.T)))])
# The entries in Julia's order, for a reduction that may stop or fail at one.
_cpp_transposed_entries(ctx, x::_CppRowVector) = x.vector
_cpp_transposed_entries(ctx, x::_CppTransposedMatrix) = _cpp_transposed_copy(ctx, x)

_cpp_array_extent(x::_CppTransposed, d) = _cpp_broadcast_extent(x, d)
_cpp_array_length(x::_CppTransposed) = _cpp_array_length(_cpp_transposed_parent(x))

# The translation of a Base call that reads a transposed array, or `nothing`
# for any other call.
function _cpp_transposed_call(ctx, f, args)
    x = first(args)
    if !(x isa _CppTransposed)
        # Reductions of `f` over every entry. Julia reduces the parent too.
        f in (sum, prod, maximum, minimum, all, any) && length(args) == 2 && args[2] isa _CppTransposed ||
            return nothing
        entries = x in (identity, abs, abs2) ? _cpp_transposed_parent(args[2]) :
            _cpp_transposed_entries(ctx, args[2])
        return _cpp_call(ctx, f, Any[x, entries])
    end
    array = _cpp_transposed_parent(x)
    f === getindex && length(args) > 1 && return _cpp_matrix_at(ctx, _cpp_held_transposed(ctx, x), args[2:end])
    f === size && return _cpp_transposed_size(ctx, x, args[2:end])
    f === axes && return _cpp_transposed_axes(ctx, x, args[2:end])
    length(args) == 1 || return nothing
    f === eltype && return eltype(array.T)
    f === typeof && return _cpp_transposed_type(x)
    f in (length, lastindex, firstindex, isempty, sum, prod, maximum, minimum) &&
        return _cpp_call(ctx, f, Any[array])
    f in (all, any) && return _cpp_call(ctx, f, Any[_cpp_transposed_entries(ctx, x)])
    # A transposed matrix's `eachindex` is Cartesian.
    f === eachindex && x isa _CppRowVector && return _cpp_call(ctx, f, Any[array])
    # Julia copies a transposed vector as one, and a transposed matrix densely.
    f === copy && x isa _CppRowVector && return _cpp_held_transposed(ctx,
        _cpp_transposed_of(x, _cpp_value(ctx, _cpp_call(ctx, copy, Any[array]))))
    f in (copy, collect) && return _cpp_transposed_copy(ctx, x)
    nothing
end

# `size(x)` and `size(x, d)`: the parent's extents in the other order, a
# vector's as one row. A dimension below 1 is an error, status 3, as a dense
# matrix's is.
function _cpp_transposed_size(ctx, x, dims)
    length(dims) <= 1 || _cpp_error(ctx, "size takes an array and at most one dimension")
    x = _cpp_held_transposed(ctx, x)
    extents = [_cpp_array_extent(x, d) for d in 1:2]
    isempty(dims) && return _CppValue("std::make_tuple(" * join(extents, ", ") * ")", Tuple{Int64,Int64})
    d = _cpp_value(ctx, only(dims))
    d.literal isa Integer && d.literal >= 1 &&
        return _CppValue(d.literal <= 2 ? extents[d.literal] : "int64_t(1)", Int64)
    name = _cpp_name!(ctx, :size_dimension)
    _cpp_line!(ctx, "const int64_t $name = $(_cpp_index(ctx, d));")
    _cpp_guard!(ctx, "$name < 1", 3, "std::out_of_range(\"RK array dimension\")")
    _CppValue("($name == 1 ? $(extents[1]) : $name == 2 ? $(extents[2]) : int64_t(1))", Int64)
end
function _cpp_transposed_axes(ctx, x, dims)
    x = _cpp_held_transposed(ctx, x)
    range(d) = "rk_cpp::range{1, " * _cpp_transposed_size(ctx, x, Any[d]).code * "}"
    isempty(dims) || return _CppValue(range(only(dims)), UnitRange{Int64})
    ranges = [range(_cpp_literal(ctx, Int64(d))) for d in 1:2]
    _CppValue("std::make_tuple(" * join(ranges, ", ") * ")", NTuple{2,UnitRange{Int64}})
end

# `row[j]`, `row[i, j]` and the slices of a transposed vector, read from the
# vector. As in Julia `row[:, r]` is a transposed vector again and every other
# slice a vector. An index out of range is a bounds error, status 3.
function _cpp_matrix_at(ctx, x::_CppRowVector, indices)
    length(indices) == 1 && return _cpp_call(ctx, getindex, Any[x.vector; indices])
    i, j = indices[1], indices[2]
    _each(k -> _cpp_unit_index!(ctx, x, k), indices[3:end])
    if i === Colon()
        if _cpp_is_slice_index(j)
            slice = _cpp_slice(ctx, x.vector, Any[j])
            return _cpp_held_transposed(ctx, _cpp_transposed_of(x, slice))
        end
        _cpp_integer_index(j) || _cpp_transposed_index_error(ctx, x, indices)
        at = _cpp_name!(ctx, :array_index)
        _cpp_line!(ctx, "const int64_t $at = $(_cpp_index(ctx, j));")
        return _cpp_slice(ctx, x.vector, Any[_CppValue("rk_cpp::range{$at, $at}", UnitRange{Int64})])
    end
    _cpp_unit_index!(ctx, x, i)
    _cpp_integer_index(j) || _cpp_is_slice_index(j) || _cpp_transposed_index_error(ctx, x, indices)
    _cpp_call(ctx, getindex, Any[x.vector, j])
end
# The entries and slices of a transposed matrix, read from the matrix with the
# first two indices exchanged, and a result that keeps both axes exchanged
# back; a linear index counts down the transposed columns.
function _cpp_matrix_at(ctx, x::_CppTransposedMatrix, indices)
    if length(indices) == 1
        k = only(indices)
        _cpp_integer_index(k) || return _cpp_matrix_at(ctx,
            _cpp_matrix_operand!(ctx, _cpp_transposed_copy(ctx, x)), indices)
        at = _cpp_name!(ctx, :array_index)
        _cpp_line!(ctx, "const int64_t $at = $(_cpp_index(ctx, k));")
        _cpp_guard!(ctx, "$at < 1 || $at > $(_cpp_array_length(x))", 3, "std::out_of_range(\"RK matrix index\")")
        rows = _cpp_array_extent(x, 1)
        return _cpp_matrix_at(ctx, x.matrix, Any[_CppValue("(($at - 1) / $rows + 1)", Int64),
                                                 _CppValue("(($at - 1) % $rows + 1)", Int64)])
    end
    value = _cpp_matrix_at(ctx, x.matrix, Any[indices[2], indices[1], indices[3:end]...])
    all(_cpp_keeps_axis, indices[1:2]) || return value
    _cpp_transposed_copy(ctx, _cpp_held_transposed(ctx, _CppTransposedMatrix(value)))
end
_cpp_integer_index(index) = index isa _CppValue && index.T <: Integer && index.T !== Bool
# An index along an axis of extent 1.
function _cpp_unit_index!(ctx, x, index)
    _cpp_integer_index(index) || _cpp_transposed_index_error(ctx, x, Any[index])
    index.literal == 1 || _cpp_guard!(ctx, "($(index.code)) != 1", 3, "std::out_of_range(\"RK array index\")")
    nothing
end
_cpp_transposed_index_error(ctx, x, indices) = _cpp_error(ctx, "indexing a ", _cpp_transposed_type(x), " by ",
    Any[index === Colon() ? Colon : _cpp_operand_type(index) for index in indices],
    " is not translated yet; integers, and a colon or unit range along its columns, are")
