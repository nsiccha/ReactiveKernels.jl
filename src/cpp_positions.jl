# Positions in an array (`argmin`, `argmax`, `findmin`, `findmax`) and truth
# values along a dimension (`any`, `all`). A position in a matrix, Julia's
# `CartesianIndex`, is held as the `std::tuple` of its integers, a record as a
# tuple of numbers is, so an array of positions is an array of records.

_cpp_position(T) = T isa DataType && T <: CartesianIndex && isconcretetype(T)
_cpp_positions_array(x) = x isa _CppValue && x.T <: Union{AbstractVector,AbstractMatrix} && _cpp_position(eltype(x.T))

const _CPP_EMPTY_POSITION = "collection must be non-empty"
const _CPP_EMPTY_SLICES = "collection slices must be non-empty"

# Whether `entry` takes the place of the smallest entry so far: in Julia's
# order -0.0 is below 0.0, and here a NaN is below every number. The largest
# entry gives way by `isless(held, entry)`, where a NaN is above every number.
@_record_source _cpp_below(held, entry) = isnan(held) || isnan(entry) ? isless(held, entry) : isless(entry, held)

# The position of the first extreme entry of a vector, and in each column
# (`dims = 1`) or row (`dims = 2`) of a matrix.
@_record_source function _cpp_extreme_position(displaced, x)
    n = length(x)
    n > 0 || throw(ArgumentError(_CPP_EMPTY_POSITION))
    k = 1
    for i in 2:n
        if displaced(x[k], x[i])
            k = i
        end
    end
    return k
end
@_record_source function _cpp_extreme_in_columns(displaced, A)
    rows = size(A, 1)
    cols = size(A, 2)
    rows > 0 || cols == 0 || throw(ArgumentError(_CPP_EMPTY_SLICES))
    out = fill(CartesianIndex(1, 1), 1, cols)
    for j in 1:cols
        k = 1
        for i in 2:rows
            if displaced(A[k, j], A[i, j])
                k = i
            end
        end
        out[1, j] = CartesianIndex(k, j)
    end
    return out
end
@_record_source function _cpp_extreme_in_rows(displaced, A)
    rows = size(A, 1)
    cols = size(A, 2)
    cols > 0 || rows == 0 || throw(ArgumentError(_CPP_EMPTY_SLICES))
    out = fill(CartesianIndex(1, 1), rows, 1)
    for i in 1:rows
        out[i, 1] = CartesianIndex(i, 1)
    end
    for j in 2:cols
        for i in 1:rows
            if displaced(A[i, out[i, 1][2]], A[i, j])
                out[i, 1] = CartesianIndex(i, j)
            end
        end
    end
    return out
end
# The entries at positions: `A[at]`, of `at`'s shape.
@_record_source function _cpp_entries_at_vector(A, at, E)
    n = length(at)
    out = zeros(E, n)
    for k in 1:n
        out[k] = A[at[k][1], at[k][2]]
    end
    return out
end
@_record_source function _cpp_entries_at_matrix(A, at, E)
    rows = size(at, 1)
    cols = size(at, 2)
    out = zeros(E, rows, cols)
    for j in 1:cols
        for i in 1:rows
            out[i, j] = A[at[i, j][1], at[i, j][2]]
        end
    end
    return out
end
# `any(f, A; dims)` starts from `false` and `all`'s from `true`: an entry with
# the other value decides its column or row.
@_record_source function _cpp_truth_in_columns(f, A, start)
    rows = size(A, 1)
    cols = size(A, 2)
    out = fill(start, 1, cols)
    for j in 1:cols
        truth = start
        for i in 1:rows
            if f(A[i, j]) != start
                truth = !start
            end
        end
        out[1, j] = truth
    end
    return out
end
@_record_source function _cpp_truth_in_rows(f, A, start)
    rows = size(A, 1)
    cols = size(A, 2)
    out = fill(start, rows, 1)
    for j in 1:cols
        for i in 1:rows
            if f(A[i, j]) != start
                out[i, 1] = !start
            end
        end
    end
    return out
end

_cpp_displaced(f, E) = f in (argmax, findmax) ? isless : E <: AbstractFloat ? _cpp_below : (>)

# `CartesianIndex(i, j)` of integers.
function _cpp_position_of(ctx, args)
    all(v -> v isa _CppValue && v.T === Int64, args) || _cpp_error(ctx, "a `CartesianIndex` of ",
        _cpp_argtypes(args), " is not translated yet; of `Int` numbers it is")
    _CppValue("std::make_tuple(" * join((v.code for v in args), ", ") * ")", CartesianIndex{length(args)})
end
function _cpp_position_entry(ctx, at, index)
    k = index isa _CppValue ? index.literal : nothing
    k isa Integer && 1 <= k <= length(at.T) ||
        _cpp_error(ctx, "a `", at.T, "` needs one axis written as an integer as its index")
    _CppValue("std::get<$(k - 1)>($(at.code))", Int64)
end

# `A[at]` of a matrix at one position or an array of them; `nothing` for any other index.
function _cpp_read_at_position(ctx, A, index)
    index isa _CppValue || return nothing
    P = _cpp_positions_array(index) ? eltype(index.T) : index.T
    _cpp_position(P) || return nothing
    A isa _CppValue && length(P) == 2 && A.T <: AbstractMatrix && !_cpp_is_wrapper(A.T) && eltype(A.T) in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "a ", A.T, " read at a ", index.T, " is not translated yet; a matrix of numbers is")
    if P === index.T
        name = _cpp_name!(ctx, :position)
        _cpp_line!(ctx, "const auto $name = $(index.code);")
        at = _CppValue(name, P)
        return _cpp_call(ctx, getindex, Any[A, (_cpp_position_entry(ctx, at, _cpp_literal(ctx, k)) for k in 1:2)...])
    end
    _cpp_call(ctx, index.T <: AbstractVector ? _cpp_entries_at_vector : _cpp_entries_at_matrix, Any[A, index, eltype(A.T)])
end

# `argmin(x)`, `argmax(x)`, `findmin(x)` and `findmax(x)` of a vector of
# numbers; `nothing` for any other operand.
function _cpp_extreme(ctx, f, args)
    length(args) == 1 || return nothing
    x = _cpp_value(ctx, only(args))
    x.T <: AbstractVector && eltype(x.T) in _CPP_SCALAR_TYPES || return nothing
    x = _cpp_matrix_operand!(ctx, x)
    k = _cpp_call(ctx, _cpp_extreme_position, Any[_cpp_displaced(f, eltype(x.T)), x])
    f in (argmin, argmax) && return k
    name = _cpp_name!(ctx, :position)
    _cpp_line!(ctx, "const int64_t $name = $(k.code);")
    k = _CppValue(name, Int64)
    _cpp_tuple(Any[_cpp_call(ctx, getindex, Any[x, k]), k])
end
# The same of a matrix along `dims`, and `any` and `all` along it.
function _cpp_dims_extreme(ctx, f, args, kw)
    length(args) == 1 && first.(kw) == [:dims] || return nothing
    A = _cpp_dims_operand(ctx, _cpp_value(ctx, only(args)))
    A === nothing && return nothing
    d = _cpp_written_dimension(ctx, f, last(only(kw)))
    A = _cpp_matrix_operand!(ctx, A)
    at = _cpp_call(ctx, d == 1 ? _cpp_extreme_in_columns : _cpp_extreme_in_rows,
                   Any[_cpp_displaced(f, eltype(A.T)), A])
    f in (argmin, argmax) && return at
    at = _cpp_matrix_operand!(ctx, at)
    _cpp_tuple(Any[_cpp_read_at_position(ctx, A, at), at])
end
function _cpp_dims_truth(ctx, f, args, kw)
    length(args) in (1, 2) && first.(kw) == [:dims] || return nothing
    g, A = length(args) == 1 ? (identity, args[1]) : (args[1], args[2])
    g isa _CppValue && _cpp_error(ctx, "`", f, "` of a runtime callable is not translated yet")
    A = _cpp_dims_operand(ctx, _cpp_value(ctx, A))
    A === nothing && return nothing
    d = _cpp_written_dimension(ctx, f, last(only(kw)))
    Core.Compiler.return_type(g, Tuple{eltype(A.T)}) === Bool ||
        _cpp_error(ctx, "`", f, "(A; dims)` needs truth values")
    _cpp_call(ctx, d == 1 ? _cpp_truth_in_columns : _cpp_truth_in_rows, Any[g, A, _cpp_literal(ctx, f === all)])
end
