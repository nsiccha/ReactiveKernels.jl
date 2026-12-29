# A ragged vector reshaped inside a cell is already in Julia's storage
# order. Keep that vector and pass a two-integer shape as its extent. A
# rectangle of the maximum sizes would take n² entries for (1,n), (n,1).
# The layout has no local names: helpers pass the extent like any other
# length, and vmap stacks it into a table with one pair per matrix.
# `stacked` is the axis along which a plate cell stacked a group's vectors
# (`_jax_stacked_vectors`), 0 for other packed matrices. `rows` and `cols`
# say where `prepare_data` finds a static bound on each size, if it can.
struct _JaxPackedMatrix
    stacked::Int
    rows::Any
    cols::Any
end
_JaxPackedMatrix(stacked::Int = 0) = _JaxPackedMatrix(stacked, nothing, nothing)
# `scale * b + offset`, with `b` the static bound `kind` of the prepared
# array `key` (`_jax_prepared_bound!`). No position: every cell shares it.
struct _JaxSizeBound
    kind::Symbol
    key::String
    scale::String
    offset::String
end
_jax_packed_matrix(v::_PyVal) = v.origin isa _JaxPackedMatrix
_jax_packed_vector(x::_PyVal) = _PyVal(x.code, Vector{eltype(x.T)}, false,
    "(" * _py_atom(x.extent) * "[0] * " * _py_atom(x.extent) * "[1])")

# Keep a matrix cell's layout at the collection boundary. A rectangular
# padded array (e.g. a square factor) instead has one length and an axis
# bitmap, which must also survive projection from the collection.
# `key` names the prepared array of sizes, one row per matrix, if any.
struct _JaxMatrixCells
    axes::Int
    packed::Bool
    key::String
end
_JaxMatrixCells(axes::Int, packed::Bool) = _JaxMatrixCells(axes, packed, "")
_jax_cell_matrix(o::_JaxMatrixCells) = isempty(o.key) ? _JaxPackedMatrix() :
    _JaxPackedMatrix(0, _JaxSizeBound(:max_rows, o.key, "1", "0"),
                     _JaxSizeBound(:max_columns, o.key, "1", "0"))
_jax_cell_axes(v::_PyVal) = v.origin isa _JaxMatrixCells ? v.origin.axes : 1
_jax_matrix_cells(v::_PyVal) = _JaxMatrixCells(_jax_padded_axes(v), _jax_packed_matrix(v))

# The bound on an authored size: the largest one the prepared array it is
# read from gives (`_jax_entry_bound`). Offsets that are not literals can
# name a local of this function, which another one cannot read.
function _jax_size_bound(size::_PyVal)
    o = size.origin
    literal(x) = occursin(r"^-?[0-9]+$", x)
    o isa _JaxOrigin && o.position !== nothing && literal(o.scale) && literal(o.offset) ||
        return nothing
    _JaxSizeBound(_jax_static_sign(o.scale) < 0 ? :min : :max, o.key, o.scale, o.offset)
end
# The larger of the bounds `parts`: each a `_JaxSizeBound` or the code of a
# static size in this function, as for the sizes of a broadcast.
struct _JaxMaxBound
    parts::Tuple
end
# Python code for a static bound on size `k` of the packed matrix `x`, or
# "None". A stacked matrix knows its storage's rows, and from them its columns.
# Prepared bounds are read only when code needs them.
_jax_packed_bound(ctx, x::_PyVal, k::Int) = _jax_bound_code(ctx, _jax_packed_bound_of(x, k))
function _jax_packed_bound_of(x::_PyVal, k::Int)
    if !isempty(x.limit)
        k == 1 && return x.limit
        _jax_stacked_packed(x) && return _jax_stacked_columns(x)
    end
    k == 1 ? x.origin.rows : x.origin.cols
end
_jax_bound_code(ctx, ::Nothing) = "None"
_jax_bound_code(ctx, b::String) = b
_jax_bound_code(ctx, b::_JaxSizeBound) =
    _jax_offset(_jax_scaled(b.scale, _jax_prepared_bound!(ctx, b.kind, b.key)), "+", b.offset)
function _jax_bound_code(ctx, b::_JaxMaxBound)
    parts = unique(String[_jax_bound_code(ctx, p) for p in b.parts])
    "None" in parts ? "None" : length(parts) == 1 ? only(parts) : "max(" * join(parts, ", ") * ")"
end
_jax_stacked_columns(x::_PyVal) =
    "(" * _py_atom(x.code) * ".shape[0] // max(" * x.limit * ", 1))"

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
        block = _jax_bind!(ctx, :block, _PyVal("_rk_repeated_row(" * block.code * ")", block.T,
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
    args = [T === Colon ? "None" : d.code for (T, d) in _zip(types, sizes)]
    _jax_emit!(ctx, shape * ", " * valid * " = " * helper * "(" *
                    join([block.extent; args], ", ") * ")")
    _jax_masked_check(ctx, _PyVal(valid, Bool),
                      repr("DimensionMismatch: reshape dimensions must match the block length"))
    # A shape written as a tuple `(m[i], n[i])` keeps its fields' origins.
    layout = first(dims).origin
    authored = layout isa _JaxRecordLayout ? layout.fields : sizes
    _PyVal(block.code, Matrix{eltype(x.T)}, false, shape, "", 3,
           _JaxPackedMatrix(0, map(_jax_size_bound, authored)...))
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
def _rk_stacked_storage(block, shape, rows, cols=None):
    # A packed matrix as a rectangle of static sizes, zero past its own.
    if cols is None:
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
    _all_of(a -> !_jax_packed_matrix(a) || _jax_stacked_packed(a), args) || return nothing
    _PyVal[_jax_stacked_storage(ctx, a, what) for a in args]
end

# The transpose's entries in its own column-major order: entry `(i, j)` is
# entry `(j, i)` of the matrix. Its bounds and storage swap axes too.
const _JAX_PACKED_TRANSPOSE = """
def _rk_packed_transpose(block, shape):
    if not block.shape[0]:
        return block, shape[::-1]
    rows, cols = shape[0], jnp.maximum(shape[1], 1)
    pos = jnp.minimum(jnp.arange(block.shape[0]), jnp.maximum(rows * shape[1] - 1, 0))
    return block[pos // cols + rows * (pos % cols)], shape[::-1]
"""

function _jax_packed_transpose(ctx, f, x::_PyVal)
    helper = _jax_helper!(ctx, "_rk_packed_transpose", _JAX_PACKED_TRANSPOSE)
    limit = _jax_stacked_packed(x) ? _jax_bind!(ctx, :rows, _PyVal(_jax_stacked_columns(x), Int, true)).code : ""
    block = _jax_fresh(ctx, :block)
    shape = _jax_fresh(ctx, :block_shape)
    entries = _jax_row_array(ctx, _jax_packed_vector(x)).code
    f === adjoint && !(eltype(x.T) <: Real) && (entries = "jnp.conj(" * entries * ")")
    _jax_emit!(ctx, block * ", " * shape * " = " * helper * "(" * entries * ", " * x.extent * ")")
    o = x.origin
    _PyVal(block, _jax_result(f, [x], "").T, false, shape, limit, 3,
           _JaxPackedMatrix(isempty(limit) ? 0 : 3 - o.stacked, o.cols, o.rows))
end

# In column-major order the quotient by the row count gives the column,
# the remainder the row. Accumulate directly into the surviving axis so
# (1,n) and (n,1) never need an n by n array. Keep a slot for inactive
# reads, and repeat the last valid sum like other padded rows.
const _JAX_PACKED_SUM = """
def _rk_packed_sum(block, shape, axis, bound):
    rows, cols = jnp.asarray(shape, dtype=int)
    stride = jnp.maximum(rows, 1)
    pos = jnp.arange(block.size)
    valid = pos < rows * cols
    group = pos // stride if axis == 0 else pos % stride
    width = max(1, block.size if bound is None else bound)
    sums = jax.ops.segment_sum(jnp.where(valid, block, 0), jnp.where(valid, group, 0), width)
    count = cols if axis == 0 else rows
    return jnp.expand_dims(sums[jnp.minimum(jnp.arange(width), jnp.maximum(count - 1, 0))], axis)
"""

function _jax_packed_sum(ctx, x::_PyVal, k::Int)
    kept = 3 - k
    count = _jax_length_pair(x.extent)[kept]
    bound = _jax_packed_bound(ctx, x, kept)
    entries = _jax_row_array(ctx, _jax_packed_vector(x)).code
    # segment_sum accumulates in its operand's dtype. Julia's sum widens
    # Boolean and narrow integer inputs before adding.
    E = eltype(x.T) <: Integer ? _jax_return_type(sum, Any[x.T]) : eltype(x.T)
    E === eltype(x.T) || (entries = "jnp.asarray(" * entries * ", dtype=" * _jax_dtype(E) * ")")
    helper = _jax_helper!(ctx, "_rk_packed_sum", _JAX_PACKED_SUM)
    code = helper * "(" * join((entries, x.extent, string(k - 1), bound), ", ") * ")"
    result = _jax_bind!(ctx, :sums, _PyVal(code, Matrix{E}, false, count, "", kept))
    # An empty reduced axis gives a zero for every entry of the other
    # axis, whose length need not fit the input block in that case.
    bound == "None" && _jax_masked_check(ctx, _PyVal(count * " <= " * result.code * ".size", Bool),
        repr("sum: the result of summing an empty axis exceeds the block and has no static bound"))
    result
end

# A full reduction visits precisely the vector's valid prefix. Route it
# through the row lowering, including its non-empty guard for mapped calls.
# Matrix-specific library operations cannot read the flat array directly.
function _jax_packed_call(ctx, f, args, kw)
    if f === (*) && isempty(kw) && length(args) > 2
        return _jax_long_product(ctx, args)
    end
    if f === (*) && isempty(kw) && length(args) == 2 &&
       _all_of(a -> a.T isa Type && a.T <: AbstractArray{<:Number}, args)
        a, b = args
        _jax_packed_matrix(a) || return _jax_matmul_packed(ctx, a, b)
        return _jax_packed_matrix(b) ? _jax_packed_product(ctx, a, b) : _jax_packed_matmul(ctx, a, b)
    end
    f in (transpose, adjoint) && isempty(kw) && return _jax_packed_transpose(ctx, f, only(args))
    if f in (sum, prod, maximum, minimum, all, any, LogExpFunctions.logsumexp)
        if _any_of(p -> first(p) === :dims, kw)
            if f === sum && length(args) == 1 && length(kw) == 1
                d = last(only(kw))
                _jax_known(ctx, d) && d.T isa Type && d.T <: Integer &&
                    _jax_padded_dims_reducible(ctx, only(args), d) &&
                    return _jax_packed_sum(ctx, only(args), parse(Int, d.code))
            end
            storage = _jax_stacked_storage_args(ctx, args, "`" * string(f) * "` with `dims`")
            storage === nothing || return _jax_any_call(ctx, f, storage, kw)
            _jax_error("a dimension reduction on a packed matrix", _jax_where(ctx))
        end
        return _jax_any_call(ctx, f, _PyVal[_jax_packed_matrix(a) ? _jax_packed_vector(a) : a
                                             for a in args], kw)
    end
    if isempty(kw) && (f in (+, -) && _all_of(_jax_packed_matrix, args) ||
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
        storage === nothing || return _jax_any_call(ctx, f, storage, kw)
        _jax_error("`", f, "` on a packed matrix", _jax_where(ctx))
    end
    nothing
end

# `block * factor` for a vector or a matrix `factor`, one stored row per
# product row. A factor whose row count is the same in every cell gives the
# block that many columns, so at most `block.size // n` rows: the rectangle
# of both sizes has no more entries than the block. A padded factor has no
# such count, and its rectangle could take the product of two independent
# maxima, so each packed entry is added to its output row instead, unless the
# static bound on the rows shows that the rectangle is at most a few times
# the block: one dense product is then several times faster. Both mask the
# block and the factor before multiplying, including in an inactive arm with
# shorter storage. `limit` is a static bound on the rows, if known. `table` is that
# rectangle where `prepare_data` has made it (`:matrix_table`).
const _JAX_PACKED_MATMUL = """
def _rk_packed_matmul(block, shape, factor, padded, limit=None, table=None,
                      product=jnp.matmul, times=jnp.multiply):
    factor = jnp.asarray(factor)
    n = factor.shape[0]
    if table is not None and table.shape[1] == n and factor.size:
        return product(table, factor)
    bound = block.size if limit is None else limit
    if n and not padded:
        bound = min(bound, block.size // n)
    if not factor.size or not block.size or not bound:
        return jnp.zeros((bound,) + factor.shape[1:], dtype=jnp.result_type(block, factor))
    if not padded or limit is not None and bound * n <= 4 * block.size:
        i = jnp.arange(bound)[:, None]
        j = jnp.arange(n)[None, :]
        valid = (i < shape[0]) & (j < shape[1])
        if padded:
            factor = jnp.where((j[0] < shape[1]).reshape((n,) + (1,) * (factor.ndim - 1)), factor, 0)
        return product(jnp.where(valid, block[jnp.where(valid, i + shape[0] * j, 0)], 0), factor)
    rows = jnp.maximum(shape[0], 1)
    i = jnp.arange(block.size)
    valid = i < shape[0] * jnp.minimum(shape[1], n)
    col = jnp.where(valid, i // rows, 0)
    block = jnp.where(valid, block, 0)
    if factor.ndim == 2:
        valid, block = valid[:, None], block[:, None]
    return jax.ops.segment_sum(times(block, jnp.where(valid, factor[col], 0)), i % rows, bound)
"""

function _jax_packed_matmul(ctx, a::_PyVal, b::_PyVal)
    T = _jax_result(*, [a, b], "").T
    b = _jax_row_array(ctx, b)
    b = _jax_bind!(ctx, :factor, _jax_adjoint_vector(b.T) ? _jax_row_matrix(b) : b)
    axes = _jax_padded_axes(b)
    isempty(b.extent) || axes != 0 ||
        _jax_error("matrix multiplication with unknown padded axes", _jax_where(ctx))
    rows, cols = _jax_length_pair(a.extent)
    padded = axes & 1 != 0
    n = padded ? b.extent : "jnp.shape(" * b.code * ")[0]"
    _jax_matmul_check(ctx, "(" * cols * " == " * n * ")", "incompatible dimensions")
    helper = _jax_helper!(ctx, "_rk_packed_matmul", _JAX_PACKED_MATMUL)
    args = [_jax_row_array(ctx, _jax_packed_vector(a)).code, a.extent, b.code,
            padded ? "True" : "False"]
    limit = padded ? _jax_packed_bound(ctx, a, 1) : isempty(a.limit) ? "None" : a.limit
    limit == "None" || push!(args, limit)
    table = padded || limit != "None" ? nothing : _jax_cell_table!(ctx, a)
    table === nothing || push!(args, "table=" * table)
    append!(args, _jax_selecting_arguments(ctx, a, b))
    code = helper * "(" * join(args, ", ") * ")"
    product = _jax_bind!(ctx, :product, _PyVal(code, T))
    # The entries bound the rows of a matrix with columns. Without any, the
    # product is zeros whose count only a recorded bound gives.
    limit == "None" && _jax_matmul_check(ctx, "(" * rows * " <= " * product.code * ".shape[0])",
        "the row count of a matrix without columns has no static bound")
    if axes & 2 != 0
        packed = _jax_pack_matrix(ctx, product, rows, b.extent)
        return _jax_with_origin(packed, _JaxPackedMatrix(0, a.origin.rows, nothing))
    end
    _PyVal(product.code, T, false, rows, "", T <: AbstractVector ? 0 : 1)
end
# A plate cell multiplies a matrix of a prepared list as the row of `:matrix_table` that the
# plate's call passes it. The cell takes it as an optional argument, so that other calls of the
# cell still read the packed entries.
function _jax_register_cell_table!(ctx, cell, param, key)
    table = (; name = _jax_identifier(cell.used, Symbol(param, :_table)), key, cell, read = Ref(false))
    ctx.mod.helper_names[(:cell_table, param)] = table
    push!(get!(() -> Any[], ctx.mod.helper_names, (:cell_tables, cell)), table)
end
_jax_cell_tables(ctx, cell) =
    Any[t for t in get(ctx.mod.helper_names, (:cell_tables, cell), ()) if t.read[]]
function _jax_cell_table!(ctx, a::_PyVal)
    table = get(ctx.mod.helper_names, (:cell_table, a.code), nothing)
    table !== nothing && _jax_scope_within(ctx.scope, table.cell) || return nothing
    table.read[] = true
    table.name
end
_jax_matmul_check(ctx, valid, message) = _jax_call(ctx, _runtime_check,
    [_PyVal(valid, Bool), _PyVal(repr("matrix multiplication: " * message), DimensionMismatch)])

# The product of two packed matrices, a rectangle of the static bounds
# `rows` and `cols`. `inner` bounds the contracted size. The number of a
# matrix's entries bounds a size that has no bound of its own. As above, a
# dense product reads rectangles that are at most a few times the blocks;
# otherwise each entry of `a` meets the row of `b` it multiplies.
const _JAX_PACKED_PRODUCT = """
def _rk_packed_product(a, a_shape, b, b_shape, rows, inner, cols,
                       product=jnp.matmul, times=jnp.multiply):
    rows = a.size if rows is None else max(rows, 0)
    cols = b.size if cols is None else max(cols, 0)
    inner = min(a.size, b.size) if inner is None else max(inner, 0)
    if not (a.size and b.size and rows and inner and cols):
        return jnp.zeros((rows, cols), dtype=jnp.result_type(a, b))
    if rows * inner <= 4 * a.size and inner * cols <= 4 * b.size:
        return product(_rk_stacked_storage(a, a_shape, rows, inner),
                       _rk_stacked_storage(b, b_shape, inner, cols))
    stride = jnp.maximum(a_shape[0], 1)
    p = jnp.arange(a.size)
    k = jnp.arange(cols)[None, :]
    valid = (p < a_shape[0] * jnp.minimum(a_shape[1], b_shape[0]))[:, None] & (k < b_shape[1])
    at = jnp.where(valid, (p // stride)[:, None] + b_shape[0] * k, 0)
    terms = times(jnp.where(valid, a[:, None], 0), jnp.where(valid, b[at], 0))
    return jax.ops.segment_sum(terms, p % stride, rows)
"""

function _jax_packed_product(ctx, a::_PyVal, b::_PyVal)
    (rows, inner), (n, cols) = _jax_length_pair(a.extent), _jax_length_pair(b.extent)
    _jax_matmul_check(ctx, "(" * inner * " == " * n * ")", "incompatible dimensions")
    _jax_helper!(ctx, "_rk_stacked_storage", _JAX_STACKED_STORAGE)
    helper = _jax_helper!(ctx, "_rk_packed_product", _JAX_PACKED_PRODUCT)
    bounds = [_jax_packed_bound(ctx, a, 1), _jax_packed_bound(ctx, b, 1), _jax_packed_bound(ctx, b, 2)]
    bounds[2] == "None" && (bounds[2] = _jax_packed_bound(ctx, a, 2))
    entries(x) = _jax_row_array(ctx, _jax_packed_vector(x)).code
    code = helper * "(" * join([entries(a), a.extent, entries(b), b.extent, bounds...,
                                _jax_selecting_arguments(ctx, a, b)...], ", ") * ")"
    product = _jax_bind!(ctx, :product, _PyVal(code, _jax_result(*, [a, b], "").T))
    # Zeros without an inner size: only a recorded bound gives their count.
    unknown = [size * " <= " * product.code * ".shape[" * string(k - 1) * "]"
               for (k, size) in ((1, rows), (2, cols)) if bounds[2k-1] == "None"]
    isempty(unknown) || _jax_matmul_check(ctx, "(" * join(unknown, ") & (") * ")",
        "a size of a product without inner entries has no static bound")
    _jax_with_origin(_jax_pack_matrix(ctx, product, rows, cols),
                     _JaxPackedMatrix(0, a.origin.rows, b.origin.cols))
end

# `a * z` with a packed `z` is the transpose of `z' * a'`.
function _jax_matmul_packed(ctx, a::_PyVal, z::_PyVal)
    flip(x) = _jax_call(ctx, transpose, [x])
    v = flip(_jax_packed_matmul(ctx, flip(z), flip(_jax_row_array(ctx, a))))
    _PyVal(v.code, _jax_result(*, [a, z], "").T, v.static, v.extent, v.limit, v.padded, v.origin)
end

# A padded row of a `:chains` cell can be lazy (`_RKChainRow`): read it into
# an array, whose last entry repeats past its end as in the other layouts. A
# function of the whole array then has a value and a slope there too.
function _jax_row_array(ctx, v::_PyVal)
    ctx.mod.layout === :chains && _jax_vector_like(v.T) && !isempty(v.extent) || return v
    _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
    _PyVal("_rk_repeated_row(" * v.code * ")", v.T, v.static, v.extent, v.limit, v.padded,
           v.origin, v.field_extents)
end

# An array of `rows` by `cols` read at each stored entry of a packed matrix,
# in its column-major order: a broadcast repeats an axis of length one. As
# in `_rk_pack_matrix`, slots past the last entry repeat it.
const _JAX_PACKED_OPERAND = """
def _rk_packed_operand(x, rows, cols, shape, width):
    x = jnp.asarray(x)
    if not x.size:
        return jnp.zeros((width,), dtype=x.dtype)
    n = shape[0] * shape[1]
    stride = jnp.maximum(shape[0], 1)
    pos = jnp.minimum(jnp.arange(width), jnp.maximum(n - 1, 0))
    i = jnp.where(rows == 1, 0, pos % stride)
    j = jnp.where(cols == 1, 0, pos // stride)
    return jnp.where(n > 0, x[i, j], 0)
"""

# A packed matrix's entries at those of a broadcast of shape `shape`, in its
# column-major order: an axis of length one repeats. As in
# `_rk_pack_matrix`, slots past the last entry repeat it.
const _JAX_PACKED_BROADCAST = """
def _rk_packed_broadcast(block, own, shape, width):
    if not block.shape[0]:
        return jnp.zeros((width,), dtype=block.dtype)
    own = jnp.asarray(own, dtype=int)
    n = shape[0] * shape[1]
    stride = jnp.maximum(shape[0], 1)
    pos = jnp.minimum(jnp.arange(width), jnp.maximum(n - 1, 0))
    i = jnp.where(own[0] == 1, 0, pos % stride)
    j = jnp.where(own[1] == 1, 0, pos // stride)
    return jnp.where(n > 0, block[i + own[0] * j], 0)
"""

# The shape of a broadcast of operands of the sizes `sizes`, one pair each:
# on each axis, the size that is not one. `valid` is Julia's condition that
# every size is one or that. `fits` says that an operand has the result's
# shape, so that the result has no more entries than that operand stores.
const _JAX_PACKED_BROADCAST_SHAPE = """
def _rk_packed_broadcast_shape(*sizes):
    rows = cols = 1
    for r, c in sizes:
        rows, cols = jnp.where(rows == 1, r, rows), jnp.where(cols == 1, c, cols)
    valid, fits = True, False
    for r, c in sizes:
        valid = valid & ((r == 1) | (r == rows)) & ((c == 1) | (c == cols))
        fits = fits | ((r == rows) & (c == cols))
    return jnp.asarray((rows, cols), dtype=int), valid, fits
"""

# An array broadcast with a packed matrix: its stored entries bound to a
# name, its two sizes, static bounds on them and the size of its storage. A
# vector is one column, an adjoint vector one row.
function _jax_packed_broadcast_operand(ctx, f, a::_PyVal)
    if _jax_packed_matrix(a)
        block = _jax_bind!(ctx, :block, _jax_row_array(ctx, _jax_packed_vector(a)))
        return (; code = block.code, packed = true, extent = a.extent,
                sizes = _jax_length_pair(a.extent),
                bounds = (_jax_packed_bound_of(a, 1), _jax_packed_bound_of(a, 2)),
                storage = block.code * ".shape[0]")
    end
    _jax_rank(a.T) <= 2 && a.T <: AbstractArray{<:Number} && !_jax_translation_only(a) ||
        _jax_error("mixing a packed matrix and a `", a.T, "` in `", f, "`", _jax_where(ctx))
    axes = _jax_padded_axes(a)
    isempty(a.extent) || axes != 0 || _jax_error("broadcasting a packed matrix with a padded `",
        a.T, "` whose padded axes are not known", _jax_where(ctx))
    vector, row = a.T <: AbstractVector, _jax_adjoint_vector(a.T)
    a = _jax_bind!(ctx, :operand, _jax_row_array(ctx, a))
    unit(k) = vector && k == 2 || row && k == 1
    stored(k) = unit(k) ? "1" : "jnp.shape(" * a.code * ")[" * (row ? "0" : string(k - 1)) * "]"
    length_of(k) = axes & (1 << (k - 1)) != 0 ? a.extent : stored(k)
    (; code = a.code * (vector ? "[:, None]" : row ? "[None, :]" : ""), packed = false,
     extent = "", sizes = (length_of(1), length_of(2)), bounds = (stored(1), stored(2)),
     storage = "jnp.size(" * a.code * ")")
end

# The larger of the bounds `parts` of the operands' sizes on one axis, or
# `nothing` without one for each. A size of one bounds nothing: the
# broadcast takes the other operands' size.
function _jax_max_bound(parts)
    parts = _unique(p for p in parts if !(p isa String && p == "1"))
    any(isnothing, parts) && return nothing
    isempty(parts) ? "1" : length(parts) == 1 ? only(parts) : _JaxMaxBound(_tuple(parts))
end

# A broadcast of a packed matrix with an array of another layout or another
# packed matrix's sizes. Its shape is the broadcast's: a one-row packed
# matrix against a matrix of more rows has the matrix's. Its storage is as
# wide as its widest operand's, and every array operand is read at its
# entries. Julia also broadcasts a row against a column of another length,
# into more entries than either has: the check refuses that.
function _jax_packed_broadcast(ctx, f, args)
    operands = Any[_jax_is_array(a.T) ? _jax_packed_broadcast_operand(ctx, f, a) : nothing
                   for a in args]
    arrays = filter(!isnothing, operands)
    shape, valid, fits = map(h -> _jax_fresh(ctx, h), (:broadcast_shape, :valid_shape, :fits_shape))
    helper = _jax_helper!(ctx, "_rk_packed_broadcast_shape", _JAX_PACKED_BROADCAST_SHAPE)
    _jax_emit!(ctx, join((shape, valid, fits), ", ") * " = " * helper * "(" *
                    join(("(" * join(o.sizes, ", ") * ")" for o in arrays), ", ") * ")")
    _jax_masked_check(ctx, _PyVal(valid, Bool), repr(_JAX_BROADCAST_MISMATCH))
    _jax_masked_check(ctx, _PyVal(fits, Bool), repr("broadcast: no operand has the result's " *
        "shape, and a broadcast with a packed matrix stores only as many entries as its " *
        "largest operand (a row against a column of another length gives more)"))
    storage = _unique(o.storage for o in arrays)
    width = _jax_bind!(ctx, :width, _PyVal(length(storage) == 1 ? only(storage) :
                                           "max(" * join(storage, ", ") * ")", Int, true))
    entries = "(" * shape * "[0] * " * shape * "[1])"
    inputs = _vector(_PyVal, _zip(args, operands)) do (a, o)
        o === nothing && return a
        code = if o.packed
            _jax_helper!(ctx, "_rk_packed_broadcast", _JAX_PACKED_BROADCAST) * "(" *
                join((o.code, o.extent, shape, width.code), ", ") * ")"
        else
            _jax_helper!(ctx, "_rk_packed_operand", _JAX_PACKED_OPERAND) * "(" *
                join((o.code, o.sizes..., shape, width.code), ", ") * ")"
        end
        _jax_bind!(ctx, :entries, _PyVal(code, Vector{eltype(a.T)}, false, entries))
    end
    result = _jax_broadcast(ctx, f, inputs)
    # A row bound given as code is the result's `limit`, as for other
    # packed matrices, so that a product can read it.
    rows, cols = map(k -> _jax_max_bound(o.bounds[k] for o in arrays), (1, 2))
    limit = rows isa String ? rows : ""
    _PyVal(result.code, Matrix{eltype(result.T)}, false, shape, limit, 3,
           _JaxPackedMatrix(0, isempty(limit) ? rows : nothing, cols))
end

# Whole-array elementwise operations on equally shaped blocks are vector
# operations. Check both axes first: equal element counts are insufficient.
# A broadcast with an unpacked array or with packed matrices whose sizes
# can differ has the broadcast's shape (`_jax_packed_broadcast`).
function _jax_packed_elementwise(ctx, f, args; broadcast)
    unpacked = _any_of(a -> _jax_is_array(a.T) && !_jax_packed_matrix(a), args)
    if unpacked
        storage = _jax_stacked_storage_args(ctx, args, "`" * string(f) * "` with an unpacked array")
        storage === nothing ||
            return broadcast ? _jax_broadcast(ctx, f, storage) : _jax_call(ctx, f, storage)
        broadcast || _jax_error("mixing a packed matrix and an unpacked array in `", f, "`",
                                _jax_where(ctx))
    end
    x = args[findfirst(_jax_packed_matrix, args)]
    broadcast && (unpacked || _any_of(a -> _jax_packed_matrix(a) && a.extent != x.extent, args)) &&
        return _jax_packed_broadcast(ctx, f, args)
    inputs = map(args) do a
        _jax_is_array(a.T) || return a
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
    same = _all_of(a -> a.limit == x.limit && a.origin == x.origin, packed)
    _PyVal(code, T, false, x.extent, same ? x.limit : "", 3, same ? x.origin : _JaxPackedMatrix())
end

# A column is contiguous in the block. Its storage is `limit`, a static bound on the
# rows, or else as wide as the block, with the last selected entry repeated as for other
# padded vectors.
# A traced, untaken arm may have no such column or even no storage.
const _JAX_PACKED_COLUMN = """
def _rk_packed_column(block, rows, column, valid, limit=None):
    if block.shape[0] == 0:
        return block
    # Do offset arithmetic in the array index type, even for narrow or unsigned inputs.
    rows = jnp.asarray(rows, dtype=int)
    offset = rows * (jnp.asarray(column, dtype=int) - 1)
    width = block.shape[0] if limit is None else min(limit, block.shape[0])
    row = jnp.minimum(jnp.arange(width), jnp.maximum(rows - 1, 0))
    return block[jnp.where(valid, offset + row, 0)]
"""

# Rows of a packed matrix with all its columns, `M[rows, :]` or `M[i, :]`:
# a packed matrix of `count` rows and the columns of `M`, entry `p` of its
# column-major block being row `index[p % count]` of column `p // count`.
# Its storage takes `index`'s storage times the static bound on the columns
# (`bound`), or the block's entries without one. As in `_rk_pack_matrix`,
# slots past the last entry repeat it, and a block or index without storage
# keeps one slot for traced, inactive gathers.
const _JAX_PACKED_ROWS = """
def _rk_packed_rows(block, shape, index, count, bound):
    index = jnp.reshape(jnp.asarray(index, dtype=int), (-1,))
    rows = jnp.asarray(count, dtype=int)
    out = jnp.stack((rows, jnp.asarray(shape[1], dtype=int)))
    width = index.shape[0] * (block.shape[0] if bound is None else max(bound, 0))
    if not block.shape[0] or not width:
        return jnp.zeros(max(width, 1), dtype=block.dtype), out
    n = rows * out[1]
    stride = jnp.maximum(rows, 1)
    pos = jnp.minimum(jnp.arange(width), jnp.maximum(n - 1, 0))
    at = index[pos % stride] - 1 + jnp.asarray(shape[0], dtype=int) * (pos // stride)
    return jnp.where(n > 0, block[jnp.where(n > 0, at, 0)], 0), out
"""

# `M[i, :]` (an integer `i`) or `M[rows, :]` (an integer vector `rows`) of
# the packed matrix `x`: the row as a vector padded to the columns, or the
# rows as a packed matrix whose row count is that of `rows`. Each authored
# row is checked against the matrix's rows; padding slots of `rows` are not.
function _jax_packed_rows(ctx, x::_PyVal, block::_PyVal, i::_PyVal)
    rows, cols = _jax_length_pair(x.extent)
    gather = _jax_is_array(i.T)
    i = gather ? _jax_bind!(ctx, :index, _jax_row_array(ctx, i)) : i
    index = _py_atom(i.code)
    at = _py_atom(_jax_tested_index(ctx, i).code)
    valid = "(" * at * " >= 1) & (" * at * " <= " * rows * ")"
    if gather
        mask = isempty(i.extent) ? nothing : _jax_padded_mask(i)
        mask === nothing || (valid = "jnp.where(" * mask * ", " * valid * ", True)")
        valid = "jnp.all(" * valid * ")"
    end
    _jax_masked_check(ctx, _PyVal(valid, Bool), repr("BoundsError: index outside packed matrix"))
    count = !gather ? "1" : isempty(i.extent) ? index * ".shape[0]" : i.extent
    helper = _jax_helper!(ctx, "_rk_packed_rows", _JAX_PACKED_ROWS)
    entries = _jax_fresh(ctx, :block)
    shape = _jax_fresh(ctx, :block_shape)
    bound = _jax_packed_bound(ctx, x, 2)
    _jax_emit!(ctx, entries * ", " * shape * " = " * helper * "(" *
                    join((block.code, x.extent, i.code, count, bound), ", ") * ")")
    E = eltype(x.T)
    gather || return _PyVal(entries, Vector{E}, false, cols)
    # The index's storage bounds the rows; the columns keep their bound.
    _PyVal(entries, Matrix{E}, false, shape, index * ".shape[0]", 3,
           _JaxPackedMatrix(0, nothing, x.origin.cols))
end

# Whether `M[rows, :]` of the packed matrix `x` keeps its refusal, because
# the module's fallback for that refusal stores what it reads instead, as
# before rows were translated: `prepare_data` computes a top-level plate's
# data-only cell recipe for every cell (`_jax_cell_failure`), and a list of
# data matrices (`_rk_matrix_rows`, whose bounds are `:max_rows`) is stored
# with a common column count, its rows padded (`common_matrix_columns`).
function _jax_packed_rows_fallback(ctx, x::_PyVal)
    _jax_host_first(ctx) && return true
    rows = x.origin.rows
    rows isa _JaxSizeBound && rows.kind === :max_rows &&
        !haskey(ctx.mod.helper_names, :common_matrix_columns)
end

# Whether what is emitted now is a data-only recipe of a top-level plate's cell
# that `prepare_data` can compute as far as is known: a refusal moves it there.
function _jax_host_first(ctx)
    path = ctx.mod.path
    length(path) >= 2 || return false
    key = (last(path[1]).id, last(path[2]).id)
    key in ctx.mod.cell_data && !haskey(ctx.mod.cell_reasons, key)
end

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
            at = _jax_tested_index(ctx, i).code
            valid = "(1 <= " * at * ") & (" * at * " <= " * block.extent * ")"
            return entry(_jax_minus_one(i), valid)
        end
        return _jax_index(ctx, block, [i])
    end
    length(indices) == 2 && !any(k -> !_jax_written_colon(indices[k]) &&
                                        _jax_written_slice(indices[k]), 1:2) ||
        return storage_index("slicing a packed matrix")
    i, j = _vector(_PyVal, 1:2) do k
        index = indices[k]
        _jax_written_colon(index) && return _jax_value(ctx, Colon(), :index)
        _jax_bind!(ctx, :index, _jax_bound_expr(ctx, x, k, index))
    end
    integer(a) = a.T isa Type && a.T <: Integer && a.T !== Bool
    # `M[rows, j]` for an integer vector `rows` reads column `j` at them.
    gather = _jax_is_array(i.T) && ndims(i.T) == 1 && eltype(i.T) <: Integer && !_jax_logical(i.T)
    # A stacked matrix keeps its storage read, as before rows were translated.
    _jax_is_colon(j) && (integer(i) || gather) && !_jax_stacked_packed(x) &&
        !_jax_packed_rows_fallback(ctx, x) && return _jax_packed_rows(ctx, x, block, i)
    integer(j) && (integer(i) || _jax_is_colon(i) || gather) ||
        return storage_index("non-integer index into a packed matrix")
    rows, cols = _jax_length_pair(x.extent)
    column_at = _jax_tested_index(ctx, j).code
    valid = "(1 <= " * column_at * ") & (" * column_at * " <= " * cols * ")"
    if _jax_is_colon(i) || gather
        # Julia checks the column even when it contains zero rows.
        ok = _jax_bind!(ctx, :valid_column, _PyVal(valid, Bool))
        _jax_masked_check(ctx, ok, repr("BoundsError: column outside packed matrix"))
        helper = _jax_helper!(ctx, "_rk_packed_column", _JAX_PACKED_COLUMN)
        limit = _jax_packed_bound(ctx, x, 1)
        args = join([block.code; rows; j.code; ok.code; limit == "None" ? String[] : limit], ", ")
        # A reduction uses the column for both its mask and its values.
        column = _PyVal(helper * "(" * args * ")", block.T, false, rows)
        column = _jax_bind!(ctx, :column, column)
        # The column is a vector padded to the matrix's rows; its gather
        # checks each authored row and is padded as `rows` is.
        return gather ? _jax_index(ctx, column, [i]) : column
    end
    row_at = _jax_tested_index(ctx, i).code
    valid = "(1 <= " * row_at * ") & (" * row_at * " <= " * rows * ") & " * valid
    offset = _py_infix("*", [rows, _jax_minus_one(j)])
    entry(_py_infix("+", [_jax_minus_one(i), offset]), valid)
end
