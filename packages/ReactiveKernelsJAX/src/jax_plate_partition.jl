# A partition of a plate (`plate_partition`) in JAX: the plate's cell at every
# row that holds the label, summed. JAX needs the number of rows while it
# traces. With a key that is prepared data, `prepare_data` sorts the rows by key
# once, and the function runs as many cells as the largest label has rows. With
# a key that is an argument it runs every row and keeps those of the label. The
# sorted table (`_PartitionOrder`) can be an input too, as `cpp_data_split`
# prepares it: a tuple of its rows and the key at each of them.

# What a partition's own recipes give: a table is its keys, for a given table
# the rows they are the keys of, and, for prepared data, the name of the table
# `prepare_data` made; the lanes are the positions to run and which of them
# count.
struct _JaxPartitionKey
    key::_PyVal
    rows::Union{Nothing,_PyVal}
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
def _rk_partition_table(key, rows=None):
    # The rows of a key sorted by label, in order: the labels, where the rows of
    # each start and how many there are, the one-based rows, and one entry for
    # each row of the largest label. A table given as its rows and the key at
    # each of them has every row of its plate once.
    key = np.asarray(key)
    order = np.argsort(key, kind="stable")
    labels, starts, counts = np.unique(key[order], return_index=True, return_counts=True)
    every = np.arange(1, key.size + 1)
    if rows is None:
        rows = every
    elif not np.array_equal(np.sort(rows), every):
        raise ValueError("ArgumentError: plate_partition: a table holds each row of its plate once")
    return labels, starts, counts, np.asarray(rows)[order], np.arange(counts.max(initial=0))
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
def _rk_partition_mask(key, label, rows=None):
    # Every row, and whether it holds `label`. `key` is the key at each of `rows`.
    live = key == label
    if not key.shape[0]:
        return jnp.arange(0), live
    if rows is None:
        rows = jnp.arange(1, key.shape[0] + 1)
    return jnp.where(live, rows, rows[jnp.argmax(live)]), live
"""
const _JAX_PARTITION_SUM = """
def _rk_partition_sum(cell, positions, live, dtype):
    zero = jnp.zeros((), dtype)
    if not positions.shape[0]:
        return zero
    return jnp.sum(jnp.where(live, jax.vmap(cell)(positions, live), zero))
"""

# The name of `v` in the prepared data: an input's own, or a record's field.
function _jax_partition_source(ctx, v::_PyVal)
    o = v.origin
    o isa _JaxOrigin && o.position === nothing && o.offset == "0" && isempty(o.path) && o.scale == "1" &&
        return o.key
    get(ctx.scope.prepared_keys, v.code, nothing)
end
function _jax_partition_key(ctx, key::_PyVal, rows::Union{Nothing,_PyVal} = nothing)
    for v in (rows === nothing ? (key,) : (key, rows))
        v.T isa Type && v.T <: AbstractVector && eltype(v.T) <: Integer && isempty(v.extent) ||
            _jax_error("a partition needs a vector of integers as its key, not ", v.T, _jax_where(ctx))
    end
    sources = rows === nothing ? (_jax_partition_source(ctx, key),) :
        (_jax_partition_source(ctx, key), _jax_partition_source(ctx, rows))
    _JaxPartitionKey(key, rows, any(isnothing, sources) ? nothing :
        _jax_prepared_bound!(ctx, :partition_rows, sources...))
end
# A table as the recipes of a partition read it: one of this plan, or given.
function _jax_partition_table(ctx, v::_PyVal)
    v.T isa _JaxPartitionKey && return v.T
    v.T isa Type && v.T <: Tuple{AbstractVector,AbstractVector} ||
        _jax_error("a partition's table must be the tuple of its sorted rows and the key at each of them, not ",
                   v.T, _jax_where(ctx))
    _jax_partition_key(ctx, _jax_record_field(v, 2), _jax_record_field(v, 1))
end
# Whether nothing but a partition's own recipes read the table `recipe` makes.
function _partition_table_unread(p::Plan, recipe::Recipe)
    id = canon_id(p.graph, only(recipe.outputs).id)
    reads(values) = any(v -> canon_id(p.graph, v.id) == id, values)
    !reads(p.want) && all(r -> r.op isa _PartitionOps || !reads(r.inputs), p.recipes)
end
function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::Union{_PartitionTable,_PartitionOrder}, inputs)
    op isa _PartitionOrder && !_partition_table_unread(p, recipe) &&
        return _jax_split_outputs(ctx, recipe, _jax_call(ctx, _partition_order, inputs))
    [_PyVal("", _jax_partition_key(ctx, only(inputs)))]
end
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_PartitionCells, inputs) =
    [_PyVal(_py_atom(only(inputs).code) * ".shape[0]", Int, true)]

function _jax_partition_rows(ctx, table::_JaxPartitionKey, label, cells)
    if table.rows !== nothing
        _jax_emit!(ctx, "if not (" * _py_atom(table.rows.code) * ".shape[0] == " *
            _py_atom(table.key.code) * ".shape[0] == " * cells.code * "):")
        _jax_emit!(ctx, "    raise ValueError(" *
            repr("ArgumentError: plate_partition: a table's rows and keys have one entry per cell each") * ")")
    end
    call, last = if table.table === nothing
        _jax_helper!(ctx, "_rk_partition_mask", _JAX_PARTITION_MASK) * "(" * table.key.code,
            table.rows === nothing ? "" : ", " * table.rows.code
    else
        _jax_helper!(ctx, "_rk_partition_rows", _JAX_PARTITION_ROWS) * "(" * table.table, ""
    end
    positions, live = _jax_fresh(ctx, :positions), _jax_fresh(ctx, :live)
    _jax_emit!(ctx, positions * ", " * live * " = " * call * ", " * label.code * last * ")")
    # `prepare_data` has checked the rows of a prepared table.
    table.table === nothing && table.rows !== nothing && _jax_masked_check(ctx,
        _PyVal("jnp.all(~$live | (($positions >= 1) & ($positions <= $(cells.code))))", Bool),
        repr("BoundsError: position outside plate"))
    positions, live
end
function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_PartitionLabel, inputs)
    label = first(inputs)
    label.T isa Type && label.T <: Integer || _jax_error("a partition's label must be an integer, not ", label.T, _jax_where(ctx))
    known = map(inputs[2:end]) do v
        t = _jax_partition_table(ctx, v)
        "jnp.any(" * (t.table === nothing ? _py_atom(t.key.code) : t.table * "[0]") * " == " * label.code * ")"
    end
    _jax_masked_check(ctx, _PyVal(foldl((a, b) -> "jnp.logical_or(" * a * ", " * b * ")", known), Bool),
                      repr("ArgumentError: plate_partition: no cell has this key"))
    [label]
end
function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::Union{_PartitionLanes,_PartitionLane}, inputs)
    table, label, cells = inputs
    positions, live = _jax_partition_rows(ctx, _jax_partition_table(ctx, table), label, cells)
    if op isa _PartitionLane
        _jax_masked_check(ctx, _PyVal("jnp.sum(" * live * ") == 1", Bool),
                          repr("ArgumentError: plate_partition: the key :$(op.key) does not hold this label exactly once"))
        # The first slot has the label's first row, whichever slots are live.
        positions, live = positions * "[:1]", "jnp.any(" * live * ", keepdims=True)"
    end
    rows = nothing
    if op isa _PartitionLanes && _partition_table_count(p) > 1
        rows = _jax_fresh(ctx, :has_rows)
        _jax_emit!(ctx, rows * " = jnp.any(" * live * ")")
    end
    [_PyVal("", _JaxPartitionRows(positions, live, cells.code, op.key, rows))]
end

# How many tables the labels of `p` are looked up in, computed here or given.
_partition_table_count(p::Plan) = length(Set(canon_id(p.graph, v.id) for r in p.recipes
    for v in (r.op isa _PartitionLabel ? r.inputs[2:end] : _partition_lanes_op(r.op) ? r.inputs[1:1] : ())))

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
