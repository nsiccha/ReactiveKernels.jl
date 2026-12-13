# A ragged vector reshaped inside a cell is already in Julia's storage
# order. Keep that vector and pass a two-integer shape as its extent. A
# rectangle of the maximum sizes would take n² entries for (1,n), (n,1).
# The layout has no local names: helpers pass the extent like any other
# length, and vmap stacks it into a table with one pair per matrix.
# `stacked` is the axis along which a plate cell stacked a group's vectors
# (`_jax_stacked_vectors`), 0 for other packed matrices.
struct _JaxPackedMatrix
    stacked::Int
end
_JaxPackedMatrix() = _JaxPackedMatrix(0)
_jax_packed_matrix(v::_PyVal) = v.origin isa _JaxPackedMatrix
_jax_packed_vector(x::_PyVal) = _PyVal(x.code, Vector{eltype(x.T)}, false,
    "(" * _py_atom(x.extent) * "[0] * " * _py_atom(x.extent) * "[1])")

# Keep a matrix cell's layout at the collection boundary. A rectangular
# padded array (e.g. a square factor) instead has one length and an axis
# bitmap, which must also survive projection from the collection.
struct _JaxMatrixCells
    axes::Int
    packed::Bool
end
_jax_cell_axes(v::_PyVal) = v.origin isa _JaxMatrixCells ? v.origin.axes : 1
_jax_matrix_cells(v::_PyVal) = _JaxMatrixCells(_jax_padded_axes(v), _jax_packed_matrix(v))

# Check divisibility and the quotient instead of multiplying two arbitrary
# input dimensions. A known zero with `:` cannot determine the missing axis.
# All checks are issued by the caller under the cell's active guard.
const _JAX_BLOCK_SHAPE = """
def _rk_block_shape(n, rows, cols):
    if rows is None or cols is None:
        known = cols if rows is None else rows
        divisor = jnp.maximum(known, 1)
        inferred = n // divisor
        valid = (known > 0) & (n % divisor == 0)
        rows, cols = (inferred, known) if rows is None else (known, inferred)
    else:
        divisor = jnp.maximum(rows, 1)
        valid = (rows >= 0) & (cols >= 0) & jnp.where(
            rows == 0, n == 0, (n % divisor == 0) & (n // divisor == cols))
    return jnp.stack((rows, cols)), valid
"""

function _jax_padded_reshape(ctx, x, dims, types)
    length(types) in (1, 2) && x.T isa Type && x.T <: AbstractArray{<:Number} ||
        _jax_error("`reshape` of a padded (ragged) value to ", length(types), " dimensions",
                   _jax_where(ctx))
    block = x.T <: AbstractVector ? x : _jax_function_call(ctx, vec, [x])
    if ctx.mod.layout === :chains
        _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
        block = _jax_bind!(ctx, :block, _PyVal("_rk_vcat_tail(" * block.code * ")", block.T,
                                              false, block.extent))
    end
    sizes = _jax_dimension_values(dims)
    if length(types) == 1
        if only(types) !== Colon
            _jax_masked_check(ctx, _PyVal(_py_infix("==", [block.extent, only(sizes).code]), Bool),
                              repr("DimensionMismatch: reshape length must match the block length"))
        end
        return _PyVal(block.code, Vector{eltype(x.T)}, false, block.extent)
    end
    shape = _jax_fresh(ctx, :block_shape)
    valid = _jax_fresh(ctx, :valid_shape)
    helper = _jax_helper!(ctx, "_rk_block_shape", _JAX_BLOCK_SHAPE)
    args = [T === Colon ? "None" : d.code for (T, d) in zip(types, sizes)]
    _jax_emit!(ctx, shape * ", " * valid * " = " * helper * "(" *
                    join([block.extent; args], ", ") * ")")
    _jax_masked_check(ctx, _PyVal(valid, Bool),
                      repr("DimensionMismatch: reshape dimensions must match the block length"))
    _PyVal(block.code, Matrix{eltype(x.T)}, false, shape, "", 3, _JaxPackedMatrix())
end

# The valid rectangle of a product can have a different length on each
# axis. Gather it in column-major order, repeating its last entry to fill
# the buffer. This needs one index per stored entry, without sorting.
const _JAX_PACK_MATRIX = """
def _rk_pack_matrix(x, rows, cols):
    shape = jnp.asarray((rows, cols), dtype=int)
    if x.size == 0:
        # As in pad_ragged, keep one slot for traced, inactive gathers.
        return jnp.zeros(1, dtype=x.dtype), shape
    n = shape[0] * shape[1]
    stride = jnp.maximum(shape[0], 1)
    pos = jnp.minimum(jnp.arange(x.size), jnp.maximum(n - 1, 0))
    return jnp.where(n > 0, x[pos % stride, pos // stride], 0), shape
"""

function _jax_pack_matrix(ctx, x::_PyVal, rows, cols)
    pack = _jax_helper!(ctx, "_rk_pack_matrix", _JAX_PACK_MATRIX)
    block = _jax_fresh(ctx, :block)
    shape = _jax_fresh(ctx, :block_shape)
    _jax_emit!(ctx, block * ", " * shape * " = " * pack * "(" *
                    join((x.code, rows, cols), ", ") * ")")
    _PyVal(block, x.T, false, shape, "", 3, _JaxPackedMatrix())
end

# A matrix stacked in a plate cell is packed because its vectors can be
# shorter than those of another cell, whose storage it shares. Its block
# keeps that storage's entries, so the storage is `limit` (its static row
# bound) rows by the block length divided by it. An operation without a
# packed lowering reads that storage instead, as before 0.2.2: the group's
# axis padded to its count and every vector filling the stored width.
_jax_stacked_packed(v::_PyVal) = _jax_packed_matrix(v) && v.origin.stacked != 0 &&
    !isempty(v.limit)

const _JAX_STACKED_STORAGE = """
def _rk_stacked_storage(block, shape, rows):
    cols = block.shape[0] // max(rows, 1)
    if not block.shape[0]:
        return jnp.zeros((rows, cols), dtype=block.dtype)
    i = jnp.arange(rows)[:, None]
    j = jnp.arange(cols)[None, :]
    valid = (i < shape[0]) & (j < shape[1])
    return jnp.where(valid, block[jnp.where(valid, i + shape[0] * j, 0)], 0)
"""

function _jax_stacked_storage(ctx, x::_PyVal, what)
    _jax_stacked_packed(x) || return x
    helper = _jax_helper!(ctx, "_rk_stacked_storage", _JAX_STACKED_STORAGE)
    matrix = _jax_bind!(ctx, :storage, _PyVal(helper * "(" * join((x.code, x.extent, x.limit), ", ") *
                                              ")", x.T))
    axis = x.origin.stacked
    rows, cols = _jax_length_pair(x.extent)
    count, width = axis == 1 ? (rows, cols) : (cols, rows)
    stored = _py_atom(matrix.code) * ".shape[" * string(2 - axis) * "]"
    full = "(" * count * " == 0) | (" * width * " == " * stored * ")"
    _jax_masked_check(ctx, _PyVal(full, Bool),
                      repr("stack: the vectors are shorter than those of another plate cell, and " *
                           what * " needs each to fill the padded width, the longest length"))
    _PyVal(matrix.code, x.T, false, count, "", axis)
end

# Every argument with a packed matrix read as its storage, or nothing when a
# packed matrix has none.
function _jax_stacked_storage_args(ctx, args, what)
    all(a -> !_jax_packed_matrix(a) || _jax_stacked_packed(a), args) || return nothing
    _PyVal[_jax_stacked_storage(ctx, a, what) for a in args]
end

# A full reduction visits precisely the vector's valid prefix. Route it
# through the row lowering, including its non-empty guard for mapped calls.
# Matrix-specific library operations cannot read the flat array directly.
function _jax_packed_call(ctx, f, args, kw)
    if f === (*) && isempty(kw) && length(args) == 2 && _jax_packed_matrix(args[1]) &&
       !isempty(args[1].limit) && args[2].T isa Type && args[2].T <: AbstractVector{<:Number}
        a, b = args
        n = _jax_function_call(ctx, length, [b])
        cols = _jax_padded_size(ctx, a, [_jax_literal(2)])
        _jax_call(ctx, _runtime_check, [_jax_call(ctx, ==, [cols, n]),
            _PyVal(repr("matrix multiplication: incompatible dimensions"), DimensionMismatch)])
        helper = _jax_helper!(ctx, "_rk_packed_matvec", _JAX_PACKED_MATVEC)
        code = helper * "(" * join((a.code, a.extent, a.limit, b.code), ", ") * ")"
        result = _jax_result(f, args, code)
        return _PyVal(code, result.T, false, _py_atom(a.extent) * "[0]")
    end
    if f in (sum, prod, maximum, minimum, all, any, LogExpFunctions.logsumexp)
        if any(p -> first(p) === :dims, kw)
            storage = _jax_stacked_storage_args(ctx, args, "`" * string(f) * "` with `dims`")
            storage === nothing || return _jax_call(ctx, f, storage, kw)
            _jax_error("a dimension reduction on a packed matrix", _jax_where(ctx))
        end
        return _jax_call(ctx, f, [_jax_packed_matrix(a) ? _jax_packed_vector(a) : a
                                  for a in args], kw)
    end
    if isempty(kw) && (f in (+, -) && all(_jax_packed_matrix, args) ||
       f in (*, /) && length(args) == 2 && (_jax_is_scalar(args[2].T) ||
                                             f === (*) && _jax_is_scalar(args[1].T)))
        return _jax_packed_elementwise(ctx, f, args; broadcast = false)
    end
    f === copy && return only(args)
    f === lastindex && return length(args) == 1 ? _jax_call(ctx, length, args) :
                                                  _jax_call(ctx, size, args)
    if f isa Function && parentmodule(typeof(f)) in (Base, Core, LinearAlgebra) &&
       !(f in (size, length, vec, reshape, getindex, view, Base.maybeview, tuple,
               getfield, getproperty, identity, eltype, typeof, isa, typeassert,
               Base.broadcasted, Base.materialize))
        storage = _jax_stacked_storage_args(ctx, args, "`" * string(f) * "`")
        storage === nothing || return _jax_call(ctx, f, storage, kw)
        _jax_error("`", f, "` on a packed matrix", _jax_where(ctx))
    end
    nothing
end

# Each packed entry contributes to one output row. Mask both operands
# before multiplying, including in an inactive arm with shorter storage.
const _JAX_PACKED_MATVEC = """
def _rk_packed_matvec(block, shape, row_bound, vector):
    if not vector.size or not block.size or not row_bound:
        return jnp.zeros((row_bound,), dtype=jnp.result_type(block, vector))
    rows = jnp.maximum(shape[0], 1)
    i = jnp.arange(block.size)
    valid = i < shape[0] * jnp.minimum(shape[1], vector.size)
    col = jnp.where(valid, i // rows, 0)
    terms = jnp.where(valid, block, 0) * jnp.where(valid, vector[col], 0)
    return jax.ops.segment_sum(terms, i % rows, row_bound)
"""

# Whole-array elementwise operations on equally shaped blocks are vector
# operations. Check both axes first: equal element counts are insufficient.
function _jax_packed_elementwise(ctx, f, args; broadcast)
    if any(a -> _jax_is_array(a.T) && !_jax_packed_matrix(a), args)
        storage = _jax_stacked_storage_args(ctx, args, "`" * string(f) * "` with an unpacked array")
        storage === nothing ||
            return broadcast ? _jax_broadcast(ctx, f, storage) : _jax_call(ctx, f, storage)
    end
    x = first(filter(_jax_packed_matrix, args))
    inputs = map(args) do a
        _jax_is_array(a.T) || return a
        _jax_packed_matrix(a) || _jax_error("mixing a packed matrix and an unpacked array in `",
                                            f, "`", _jax_where(ctx))
        if a.extent != x.extent
            equal = "jnp.all(" * a.extent * " == " * x.extent * ")"
            _jax_masked_check(ctx, _PyVal(equal, Bool),
                              repr("DimensionMismatch: packed matrix operands require equal sizes"))
        end
        _jax_packed_vector(a)
    end
    result = broadcast ? _jax_broadcast(ctx, f, inputs) : _jax_call(ctx, f, inputs)
    _jax_packed_result(result.code, Matrix{eltype(result.T)}, x, args)
end
# The result of an operation on equally shaped blocks has their shape, and
# the row bound and storage of operands that share them.
function _jax_packed_result(code, T, x, args)
    packed = filter(_jax_packed_matrix, args)
    same = all(a -> a.limit == x.limit && a.origin == x.origin, packed)
    _PyVal(code, T, false, x.extent, same ? x.limit : "", 3, same ? x.origin : _JaxPackedMatrix())
end

# A column is contiguous in the block. Its storage is bounded by the block
# width, with the last selected entry repeated as for other padded vectors.
# A traced, untaken arm may have no such column or even no storage.
const _JAX_PACKED_COLUMN = """
def _rk_packed_column(block, rows, column, valid):
    if block.shape[0] == 0:
        return block
    # Do offset arithmetic in the array index type, even for narrow or unsigned inputs.
    rows = jnp.asarray(rows, dtype=int)
    offset = rows * (jnp.asarray(column, dtype=int) - 1)
    row = jnp.minimum(jnp.arange(block.shape[0]), jnp.maximum(rows - 1, 0))
    return block[jnp.where(valid, offset + row, 0)]
"""

function _jax_packed_index(ctx, x, indices; target = false)
    target && _jax_error("writing a packed matrix", _jax_where(ctx))
    function storage_index(message)
        _jax_stacked_packed(x) || _jax_error(message, _jax_where(ctx))
        storage = _jax_stacked_storage(ctx, x, "indexing it this way")
        indices isa Vector{_PyVal} ? _jax_index_values(ctx, storage, indices) :
                                     _jax_index(ctx, storage, indices)
    end
    block = _jax_bind!(ctx, :block, _jax_packed_vector(x))
    function entry(at, valid)
        _jax_masked_check(ctx, _PyVal(valid, Bool), repr("BoundsError: index outside packed matrix"))
        # A batch of empty blocks can have zero storage width. JAX traces
        # both arms of a conditional even where this read is inactive.
        b = block.code
        _PyVal("(" * b * "[" * at * "] if " * b * ".shape[0] else jnp.zeros((), dtype=" *
               b * ".dtype))", eltype(x.T))
    end
    if length(indices) == 1
        index = only(indices)
        _jax_written_slice(index) && return _jax_index(ctx, block, indices)
        i = _jax_bind!(ctx, :index, _jax_bound_expr(ctx, block, 1, index))
        if i.T isa Type && i.T <: Integer && i.T !== Bool
            valid = "(1 <= " * i.code * ") & (" * i.code * " <= " * block.extent * ")"
            return entry(_jax_minus_one(i), valid)
        end
        return _jax_index(ctx, block, [i])
    end
    length(indices) == 2 && !any(k -> !_jax_written_colon(indices[k]) &&
                                        _jax_written_slice(indices[k]), 1:2) ||
        return storage_index("slicing a packed matrix")
    i, j = map(1:2) do k
        index = indices[k]
        _jax_written_colon(index) && return _jax_value(ctx, Colon(), :index)
        _jax_bind!(ctx, :index, _jax_bound_expr(ctx, x, k, index))
    end
    integer(a) = a.T isa Type && a.T <: Integer && a.T !== Bool
    # `M[rows, j]` for an integer vector `rows` reads column `j` at them.
    gather = _jax_is_array(i.T) && ndims(i.T) == 1 && eltype(i.T) <: Integer && !_jax_logical(i.T)
    integer(j) && (integer(i) || _jax_is_colon(i) || gather) ||
        return storage_index("non-integer index into a packed matrix")
    rows, cols = _jax_length_pair(x.extent)
    valid = "(1 <= " * j.code * ") & (" * j.code * " <= " * cols * ")"
    if _jax_is_colon(i) || gather
        # Julia checks the column even when it contains zero rows.
        ok = _jax_bind!(ctx, :valid_column, _PyVal(valid, Bool))
        _jax_masked_check(ctx, ok, repr("BoundsError: column outside packed matrix"))
        helper = _jax_helper!(ctx, "_rk_packed_column", _JAX_PACKED_COLUMN)
        args = join((block.code, rows, j.code, ok.code), ", ")
        # A reduction uses the column for both its mask and its values.
        column = _PyVal(helper * "(" * args * ")", block.T, false, rows)
        column = _jax_bind!(ctx, :column, column)
        # The column is a vector padded to the matrix's rows; its gather
        # checks each authored row and is padded as `rows` is.
        return gather ? _jax_index(ctx, column, [i]) : column
    end
    valid = "(1 <= " * i.code * ") & (" * i.code * " <= " * rows * ") & " * valid
    offset = _py_infix("*", [rows, _jax_minus_one(j)])
    entry(_py_infix("+", [_jax_minus_one(i), offset]), valid)
end
