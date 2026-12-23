# A partition of a plate (`plate_partition`) in JAX: the plate's cell at every
# row that holds the label, summed. JAX needs the number of rows while it
# traces. With a key that is prepared data, `prepare_data` sorts the rows by key
# once, and the function runs as many cells as the largest label has rows. With
# a key that is an argument it runs every row and keeps those of the label.

# What a partition's own recipes give: a table is the key and, for prepared
# data, the name of the table `prepare_data` made; the lanes are the positions
# to run and which of them count.
struct _JaxPartitionKey
    key::_PyVal
    table::Union{Nothing,String}
end
struct _JaxPartitionRows
    positions::String
    live::String
    cells::String
    key::Symbol
    rows::Union{Nothing,String} # whether there is one, where another plate's key can hold the label alone
end
const _JAX_PARTITION_TABLE = """
def _rk_partition_table(key):
    # The rows of a key sorted by label, in order: the labels, where the rows of
    # each start and how many there are, the one-based rows, and one entry for
    # each row of the largest label.
    key = np.asarray(key)
    order = np.argsort(key, kind="stable")
    labels, starts, counts = np.unique(key[order], return_index=True, return_counts=True)
    return labels, starts, counts, order + 1, np.arange(counts.max(initial=0))
"""
# A slot past the label's last row repeats its first: it then has a finite
# gradient wherever the label's own rows have. For a label without rows, see
# `_jax_with_rows`.
const _JAX_PARTITION_ROWS = """
def _rk_partition_rows(table, label):
    # The rows that hold `label`, and which of the slots have one.
    labels, starts, counts, order, slots = table
    if not labels.shape[0]:
        return slots, slots < 0
    at = jnp.minimum(jnp.searchsorted(labels, label), labels.shape[0] - 1)
    live = slots < jnp.where(labels[at] == label, counts[at], 0)
    return order[starts[at] + jnp.where(live, slots, 0)], live
"""
const _JAX_PARTITION_MASK = """
def _rk_partition_mask(key, label):
    # Every row, and whether it holds `label`.
    live = key == label
    if not key.shape[0]:
        return jnp.arange(0), live
    return jnp.where(live, jnp.arange(1, key.shape[0] + 1), jnp.argmax(live) + 1), live
"""
const _JAX_PARTITION_SUM = """
def _rk_partition_sum(cell, positions, live, dtype):
    zero = jnp.zeros((), dtype)
    if not positions.shape[0]:
        return zero
    return jnp.sum(jnp.where(live, jax.vmap(cell)(positions, live), zero))
"""

function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_PartitionTable, inputs)
    key = only(inputs)
    key.T isa Type && key.T <: AbstractVector && eltype(key.T) <: Integer && isempty(key.extent) ||
        _jax_error("a partition needs a vector of integers as its key, not ", key.T, _jax_where(ctx))
    prepared = get(ctx.scope.prepared_keys, key.code, nothing)
    [_PyVal("", _JaxPartitionKey(key, prepared === nothing ? nothing : _jax_prepared_bound!(ctx, :partition_rows, prepared)))]
end
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_PartitionCells, inputs) =
    [_PyVal(_py_atom(only(inputs).code) * ".shape[0]", Int, true)]

function _jax_partition_rows(ctx, table::_JaxPartitionKey, label)
    call = if table.table === nothing
        _jax_helper!(ctx, "_rk_partition_mask", _JAX_PARTITION_MASK) * "(" * table.key.code
    else
        _jax_helper!(ctx, "_rk_partition_rows", _JAX_PARTITION_ROWS) * "(" * table.table
    end
    positions, live = _jax_fresh(ctx, :positions), _jax_fresh(ctx, :live)
    _jax_emit!(ctx, positions * ", " * live * " = " * call * ", " * label.code * ")")
    positions, live
end
function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_PartitionLabel, inputs)
    label = first(inputs)
    label.T isa Type && label.T <: Integer || _jax_error("a partition's label must be an integer, not ", label.T, _jax_where(ctx))
    known = [(t.T.table === nothing ? "jnp.any(" * t.T.key.code * " == " : "jnp.any(" * t.T.table * "[0] == ") * label.code * ")"
             for t in inputs[2:end]]
    _jax_masked_check(ctx, _PyVal(foldl((a, b) -> "jnp.logical_or(" * a * ", " * b * ")", known), Bool),
                      repr("ArgumentError: plate_partition: no cell has this key"))
    [label]
end
function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::Union{_PartitionLanes,_PartitionLane}, inputs)
    table, label, cells = inputs
    positions, live = _jax_partition_rows(ctx, table.T, label)
    if op isa _PartitionLane
        _jax_masked_check(ctx, _PyVal("jnp.sum(" * live * ") == 1", Bool),
                          repr("ArgumentError: plate_partition: the key :$(op.key) does not hold this label exactly once"))
        # The first slot has the label's first row, whichever slots are live.
        positions, live = positions * "[:1]", "jnp.any(" * live * ", keepdims=True)"
    end
    rows = nothing
    if op isa _PartitionLanes && count(r -> r.op isa _PartitionTable, p.recipes) > 1
        rows = _jax_fresh(ctx, :has_rows)
        _jax_emit!(ctx, rows * " = jnp.any(" * live * ")")
    end
    [_PyVal("", _JaxPartitionRows(positions, live, cells.code, op.key, rows))]
end

function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_CellSum, inputs)
    rows = first(inputs).T
    rows isa _JaxPartitionRows ||
        _jax_error("a partition whose rows are not those of a key", _jax_where(ctx))
    args, shapes = _jax_cell_arguments(ctx, op.plate, inputs[2:end])
    domain = _jax_cell_domain(ctx, shapes)
    length(domain) == 1 || _jax_error("plate_partition: a partition runs over a one-dimensional plate domain; ",
        "this plate's domain has ", length(domain), " dimensions", _jax_where(ctx))
    _jax_emit!(ctx, "if " * only(domain) * " != " * rows.cells * ":")
    _jax_emit!(ctx, "    raise ValueError(" * repr("ArgumentError: plate_partition: the key :$(rows.key) " *
        "needs one entry per cell of its plate, in the plate's linear order") * ")")
    used = ctx.scope.used
    position, live = _jax_identifier(used, :row), _jax_identifier(used, :counts)
    arm = _jax_arm_function(ctx, :cell, function ()
        _jax_with_guard(ctx.scope, live) do
            coords = [_jax_integer_interval(_PyVal(position, Int), "1", only(domain))]
            outer = _JAX_CELL_ROWS[]
            _JAX_CELL_ROWS[] = rows.rows
            entries = try
                [_jax_cell_entry(ctx, v, s, coords) for (v, s) in _zip(args, shapes)]
            finally
                _JAX_CELL_ROWS[] = outer
            end
            only(_jax_scalar_plate(ctx, op.plate, entries))
        end
    end)
    T = arm.value.T
    T isa Type && T <: Number || _jax_error("a partition of cells that are no numbers", _jax_where(ctx))
    dtype = _jax_dtype(T)
    name, indent = _jax_fresh(ctx, :cell), "    "^ctx.scope.indent
    push!(ctx.scope.lines, indent * "def " * name * "(" * position * ", " * live * "):")
    append!(ctx.scope.lines, arm.scope.lines)
    push!(ctx.scope.lines, "    "^arm.scope.indent * "return jnp.asarray(" * arm.value.code * ", dtype=" * dtype * ")")
    _jax_helper!(ctx, "_rk_partition_sum", _JAX_PARTITION_SUM)
    [_PyVal("_rk_partition_sum(" * join((name, rows.positions, rows.live, dtype), ", ") * ")", T)]
end
