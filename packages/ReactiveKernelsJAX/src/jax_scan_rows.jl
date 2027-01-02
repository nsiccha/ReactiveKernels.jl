Base.include_dependency(joinpath(@__DIR__, "jax_subject_scan.py"))
const _JAX_SUBJECT_SCAN = read(joinpath(@__DIR__, "jax_subject_scan.py"), String)
Base.include_dependency(joinpath(@__DIR__, "jax_requested_rows.py"))
const _JAX_REQUESTED_CELL_ROWS = read(joinpath(@__DIR__, "jax_requested_rows.py"), String)

# Direct record reads at cell scope can receive their entries from a caller
# that already knows both the subject and event indices. Keep the ordinary
# read as the default, so every other caller retains the same cell program.
function _jax_cell_record_inputs!(ctx, scope, p, mapped, names, active)
    tables, selectors = Dict{String,Int}(), Dict{String,Int}()
    for (port, maps) in _zip(p.have, mapped)
        v = scope.values[canon_id(p.graph, port.id)]
        at = findfirst(==(v.code), names)
        if maps && v.T isa Type && v.T <: Integer && v.T !== Bool
            selectors[v.code] = at - 1
        elseif !maps && v.T isa Type && v.T <: AbstractVector && _jax_uniform_record(eltype(v.T))
            tables[v.code] = at - 1
        end
    end
    ctx.mod.helper_names[(:cell_record_reads, scope)] =
        (; tables, selectors, active, reads = Tuple{String,Int,Int}[])
end

function _jax_cell_record_read!(ctx, table, index, row)
    records = get(ctx.mod.helper_names, (:cell_record_reads, ctx.scope), nothing)
    records === nothing && return row
    haskey(records.tables, table.code) && haskey(records.selectors, index.code) || return row
    # A nested branch can suppress the access. Only the cell's activity
    # guard may surround a read that the requested-cell caller supplies.
    guards = [g for (s, g) in _JAX_GUARDS if _jax_scope_within(s, ctx.scope)]
    (isempty(guards) || guards == [records.active]) || return row
    table_at, selector_at = records.tables[table.code], records.selectors[index.code]
    found = findfirst(r -> r[2:3] == (table_at, selector_at), records.reads)
    name = if found === nothing
        name = _jax_fresh(ctx, :requested_record)
        push!(records.reads, (name, table_at, selector_at))
        name
    else
        records.reads[found][1]
    end
    _PyVal(row.code * " if " * name * " is None else " * name, row.T)
end

function _jax_subject_scan_lengths(ctx, firstrow)
    o = firstrow.origin
    ctx.mod.layout === :padded && o isa _JaxOrigin && o.position === nothing &&
        !isempty(o.path) && o.offset == "0" && o.scale == "1" || return nothing
    # This exact input is mapped in order by the enclosing subject plate.
    haskey(ctx.mod.helper_names, (:record_axis, ctx.scope, firstrow.code, firstrow.extent)) ||
        return nothing
    o.key * "_lengths"
end

function _jax_subject_scan_schedule!(ctx, lengths)
    tags = _jax_prepared_bound!(ctx, :scan_rows, lengths)
    rounds = _jax_prepared_bound!(ctx, :event_rounds, tags)
    _jax_prepared_bound!(ctx, :subject_scan, lengths, tags, rounds)
end

function _jax_record_axes(ctx, body, inputs, mapped)
    _any_of(r -> r.op isa _AuthoredScanOp, body.recipes) || return nothing
    _vector(Any, _zip(inputs, mapped)) do (input, rows)
        rows && input.T isa Type && input.T <: AbstractVector{<:AbstractVector{<:Number}} || return nothing
        flat = get(ctx.scope.flat_positions, input.extent::String, nothing)
        (flat === nothing || flat == _JAX_FULL_ROWS || flat.prefix != 0) && return nothing
        (total = flat.total, subjects = _py_atom(input.extent) * ".shape[0]", key = _jax_ragged_port(ctx, input))
    end
end

# A nested plate producing records for a scan can batch its scalar cell
# over the prepared positions of its single iterated row. Its captures stay
# at the same point in the subject program, including preceding checks.
function _jax_record_plate_call(ctx, p, recipe, E, inputs, mapped, cell, args)
    ctx.mod.layout === :padded && _jax_numeric_tuple(E) && count(mapped) == 1 || return nothing
    (recipe.effectful || _any_of(r -> r.effectful, _jax_body(recipe.op).recipes)) && return nothing
    i = findfirst(mapped)
    v = inputs[i]
    plan = get(ctx.mod.helper_names, (:record_axis, ctx.scope, v.code, v.extent), nothing)
    plan === nothing && return nothing
    _all_of(x -> x.T isa Type && (x.T <: AbstractFloat || x.T <: AbstractArray{<:AbstractFloat}),
        inputs[.!mapped]) || return nothing
    length(args) == length(inputs) + 1 || return nothing
    output = canon_id(p.graph, only(recipe.outputs).id)
    _any_of(r -> r.op isa _AuthoredScanOp && _any_of(x -> canon_id(p.graph, x.id) == output, r.inputs),
        p.recipes) || return nothing
    _jax_helper!(ctx, "_rk_if_nonempty", _JAX_IF_NONEMPTY)
    f = _jax_helper!(ctx, "_rk_record_plate", _JAX_RECORD_PLATE)
    schedule = plan.key === nothing ? "None" :
        _jax_prepared_bound!(ctx, :record_rows, plan.key * "_lengths", plan.key * "_flat")
    f * "(" * join([cell, string(i - 1), v.extent, plan.total, plan.subjects, args...], ", ") *
        ", schedule=" * schedule * ")"
end

const _JAX_RECORD_PLATE = raw"""
def _rk_record_plate(cell, axis, length, total, subjects, *args, schedule=None):
    # The final argument is the activity flag of the original mapped cell.
    axes = tuple(0 if i == axis or i == len(args) - 1 else None for i in range(len(args)))
    def ordinary(length, schedule, *columns):
        return _rk_if_nonempty(length > 0, lambda: jax.vmap(cell, in_axes=axes)(*columns))
    run = jax.custom_batching.custom_vmap(ordinary)
    @run.def_vmap
    def batch(n, mapped, lengths, schedule, *columns):
        by_length, by_schedule, *by_row = mapped
        width = columns[axis].shape[-1]
        if (n != subjects or not by_length or any(jax.tree.leaves(by_schedule)) or not by_row[axis] or
                not isinstance(total, (int, np.integer)) or total in (0, n * width)):
            in_axes = jax.tree.map(lambda b: 0 if b else None, tuple(mapped))
            values = jax.vmap(ordinary, in_axes=in_axes)(lengths, schedule, *columns)
        else:
            if schedule is None:
                # A derived row may carry its total without a prepared schedule.
                positions = jnp.nonzero((jnp.arange(width) < lengths[:, None]).ravel(), size=total)[0]
                owners = positions // width
                offsets = jnp.cumsum(lengths) - lengths
                rows = offsets[:, None] + jnp.minimum(jnp.arange(width), jnp.maximum(lengths[:, None] - 1, 0))
            else:
                positions, owners, rows = schedule
            selected = []
            event_axes = []
            for x, row, col in zip(columns, by_row, axes):
                if col == 0:
                    selected.append(jnp.take(x.reshape(-1), positions, mode="clip", unique_indices=True,
                                             indices_are_sorted=True) if row else x[positions % width])
                    event_axes.append(0)
                else:
                    selected.append(x[owners] if row else x)
                    event_axes.append(0 if row else None)
            records = jax.vmap(cell, in_axes=tuple(event_axes))(*selected)
            # A short row repeats its final entry in the padded representation.
            def restore(field):
                return jnp.where(lengths[:, None] > 0, jnp.take(field, rows, mode="clip"),
                                 jnp.zeros_like(field, shape=()))
            values = jax.tree.map(restore, records)
        return values, jax.tree.map(lambda x: True, values)
    return run(length, schedule, *args)
"""

# A guarded read of an already materialized numeric table. The schedule
# supplies both the integer index and the predicate, independently of carry.
function _jax_scan_row_table(v)
    v.T isa Type && v.T <: AbstractVector || return false
    E = eltype(v.T)
    isconcretetype(E) && (E <: Number || _jax_numeric_tuple(E) || _jax_numeric_namedtuple(E)) &&
        !_jax_slots(v) && !(v.origin isa _JaxHistoryLayout) && !_jax_field_lengths(v)
end

function _jax_scan_row_guard(scope, table, index)
    rows = scope.scan_rows
    rows === nothing && return nothing
    (table.code::String) in rows.tables && haskey(rows.sequences, index.code::String) || return nothing
    step = scope.parent
    # The live-step conditional would capture a whole table even for a read
    # made at step scope. Supply that requested row alongside the guarded ones.
    if rows.padded && (step === nothing || step.scan_rows !== rows) &&
       !any(g -> _jax_scope_within(first(g), scope), _JAX_GUARDS)
        return "True"
    end
    step !== nothing && step.scan_rows === rows || return nothing
    step.parent !== nothing && step.parent.scan_rows === rows && return nothing
    # Only a direct branch in this step. A nested short circuit, helper, or
    # loop could suppress a read even where the outer predicate is true.
    guards = [g for (s, g) in _JAX_GUARDS if _jax_scope_within(s, step)]
    length(guards) == 1 || return nothing
    any(p -> first(p) === step, _JAX_GUARDS) || return nothing
    guard = only(guards)
    expr = startswith(guard, "jnp.logical_not(") ? _jax_not(guard) : guard
    m = match(r"^([A-Za-z_][A-Za-z_0-9]*)(?: (?:==|!=|<=|>=|<|>) -?\d+)?$", expr)
    m === nothing && return nothing
    seq = get(rows.sequences, m.captures[1], nothing)
    seq !== nothing && eltype(seq.T) <: Integer || return nothing
    expr == m.captures[1] && eltype(seq.T) !== Bool && return nothing
    guard
end

# The number of rows a step may read from a shared scan table, and whether a
# one-based `index` reads one of them, as `_rk_scan_rows` decides.
function _jax_scan_table_limit(table)
    axis = table.origin isa _JaxRecordLayout ? table.origin.axis_extent : table.extent
    isempty(axis) ? _py_atom(_jax_mapped_array(table)) * ".shape[0]" : axis
end
_jax_scan_index_valid(index, limit) =
    "((" * _py_atom(index) * " >= 1) & (" * _py_atom(index) * " <= " * _py_atom(limit) * "))"

const _JAX_SCAN_INDEX = raw"""
def _rk_scan_index(table, index, requested, length):
    size = jax.tree.leaves(table)[0].shape[0]
    index = jnp.asarray(index, dtype=int)
    valid = (index >= 1) & (index <= length) & (index <= size)
    return jnp.where(requested & valid, index - 1, size), jnp.all(~requested | valid)
"""

const _JAX_SCAN_ROWS = raw"""
def _rk_scan_rows(table, index, requested, length):
    # Indices are one-based. A masked gather fills inactive positions and
    # its transpose drops their cotangents. No table row serves as padding.
    leaf = jax.tree_util.tree_leaves(table)[0]
    size = leaf.shape[0]
    index = jnp.asarray(index, dtype=int)
    valid = (index >= 1) & (index <= length) & (index <= size)
    acceptable = jnp.all(~requested | valid)
    at = jnp.where(requested & valid, index - 1, size)
    def gather(column):
        if column.shape[0] == 0:
            return jnp.zeros(index.shape + column.shape[1:], dtype=column.dtype)
        return jnp.take(column, at, axis=0, mode="fill", fill_value=0)
    return jax.tree_util.tree_map(gather, table), acceptable
"""

const _JAX_SCAN_RECORD_ROWS = raw"""
def _rk_scan_record_rows(table, index, requested, length):
    return _rk_scan_rows(_rk_pack_record(table), index, requested, length)
"""

# Hoist a pure plate cell to the rows requested by a prepared scan guard.
# Index the producer's mapped arguments at the actual table index. The scan
# still receives its entries in visit order, including repeated table reads.
const _JAX_SCAN_CELL_ROWS = raw"""
def _rk_scan_cell_rows(cell, args, mapped, columns, index, requested, length, capacity):
    table = _rk_pack_record(columns)
    width = index.shape[0]
    if capacity >= width:
        return _rk_scan_rows(table, index, requested, length)
    size = columns[0].shape[0]
    index = jnp.asarray(index, dtype=int)
    valid = (index >= 1) & (index <= length) & (index <= size)
    acceptable = jnp.all(~requested | valid)
    empty = jax.tree.map(lambda x: jnp.zeros_like(x, shape=(width,) + x.shape[1:]), table)
    if capacity == 0 or size == 0:
        return empty, acceptable
    visits = jnp.nonzero(requested & valid, size=capacity, fill_value=width)[0]
    rows = jnp.clip(index[jnp.minimum(visits, width - 1)] - 1, 0, size - 1)
    count = jnp.sum(requested & valid, dtype=visits.dtype)
    zero = jax.tree.map(lambda x: jnp.zeros_like(x, shape=x.shape[1:]), table)
    def read(row):
        fields = cell(*(x[row] if selected else x for x, selected in zip(args, mapped)))
        return jax.tree.map(jnp.asarray, fields) if isinstance(table, tuple) else jnp.stack(fields)

    # One predicate per complete tile keeps AD from broadcasting a shared
    # lookup table over the visit axis. Only the final partial tile needs
    # scalar guards, including subjects with no requested cells.
    tile_size = min(8, capacity)
    num_tiles, padding = divmod(capacity, tile_size)
    zero_tile = jax.tree.map(lambda x: jnp.zeros_like(x, shape=(tile_size,) + x.shape), zero)
    def tile(block):
        start = block * tile_size
        selected = jax.lax.dynamic_slice_in_dim(rows, start, tile_size)
        return jax.lax.cond(start + tile_size <= count, lambda: jax.vmap(read)(selected), lambda: zero_tile)
    tiles = jax.lax.map(jax.checkpoint(tile), jnp.arange(num_tiles, dtype=visits.dtype))

    start = count // tile_size * tile_size
    positions = start + jnp.arange(tile_size, dtype=visits.dtype)
    def last_visit(pos):
        return jax.lax.cond(pos < count, lambda: read(rows[jnp.minimum(pos, capacity - 1)]), lambda: zero)
    edge = jax.lax.map(jax.checkpoint(last_visit), positions)
    def restore(output, full, last):
        values = full.reshape((-1,) + last.shape[1:])
        values = jnp.pad(values, ((0, padding),) + ((0, 0),) * (last.ndim - 1))
        values = values.at[positions].set(last, mode="drop")
        return output.at[visits].set(values, mode="drop")
    return jax.tree.map(restore, empty, tiles, edge), acceptable
"""

# Host-side selection for the same guarded producer. Each bound is used only
# by _rk_scan_cell_rows. Its guard sequence is at least as wide as the scan,
# including when the plate has been split into groups.
const _JAX_PREPARE_GUARDED_READS = raw"""
def prepare_guarded_reads(prepared: PreparedData, mode: str) -> PreparedData:
    \"\"\"Choose how eligible guarded scan reads obtain their producer rows.

    "compact" computes requested rows. "dense" gathers from the
    producer's full table. The choice applies to all eligible sites. Call
    the numerical functions with the result, for example kernel(x, **data).
    \"\"\"
    if mode not in ("compact", "dense"):
        raise ValueError("guarded read mode must be 'compact' or 'dense'")
    changed = {}
    for bound, tags, lengths, target in @read_bounds@:
        values = prepared[tags]
        capacity = (StaticInt(np.shape(values)[-1]) if mode == "dense" else
                    _rk_match_count(values, prepared[lengths] if lengths else None, target))
        if capacity != prepared[bound]:
            changed[bound] = capacity
    return PreparedData({**prepared, **changed}) if changed else prepared
"""

function _jax_direct_record_key(ctx, v)
    o = v.origin
    o isa _JaxOrigin && o.position === nothing && !isempty(o.path) &&
        o.scale == "1" && o.offset == "0" || return nothing
    plan = get(ctx.mod.helper_names, (:record_axis, ctx.scope, v.code, v.extent), nothing)
    plan !== nothing && plan.key == o.key ? o.key : nothing
end

# The schedule uses the scan length to check table indices. A singleton
# scan row can broadcast into a longer table. In that case the ordinary
# gather must check against the table itself.
function _jax_requested_schedule(ctx, key, index_key, lengths, target, extent, limit)
    if limit == extent
        return _jax_prepared_bound!(ctx, :requested_rows, key, index_key, lengths, target)
    end
    plate = get(ctx.mod.helper_names, (:plate_lengths, ctx.scope, limit), nothing)
    plate === nothing && return nothing
    axes, equal = plate
    extent in axes || return nothing
    schedule = _jax_prepared_bound!(ctx, :requested_rows, key, index_key, lengths, target)
    schedule * " if " * equal * " else None"
end

function _jax_compact_cell_rows(ctx, inner, rows, read, guards, extent, index, guard, limit)
    cell = get(inner.scan_reads, read.table.code, nothing)
    cell === nothing && return nothing
    length(guards) == 1 || return nothing
    m = match(r"^([A-Za-z_][A-Za-z_0-9]*) == (\d+)$", only(guards))
    m === nothing && return nothing
    seq = rows.sequences[m.captures[1]]
    o = seq.origin
    o isa _JaxOrigin && o.position === nothing && o.offset == "0" && o.scale == "1" || return nothing
    # Only exclude repeated tail padding if the scan masks that very sequence
    # at its logical row length. Otherwise count every physical match.
    lengths = !isempty(extent) && seq.extent == extent && !isempty(o.path) ? o.key * "_lengths" : ""
    target = String(m.captures[2])
    capacity = _jax_prepared_bound!(ctx, :match_count, o.key, lengths, target)
    helper = _jax_helper!(ctx, "_rk_scan_cell_rows", _JAX_SCAN_CELL_ROWS)
    mapped = _jax_chain_tuple(_jax_chain_bool.(cell.mapped))
    args = [cell.name, _jax_chain_tuple(cell.args), mapped, read.table.code, index, guard, limit, capacity]
    if ctx.mod.layout === :padded && !isempty(lengths) && _jax_direct_record_key(ctx, seq) == o.key
        index_key = _jax_direct_record_key(ctx, rows.sequences[read.index])
        schedule = index_key === nothing ? nothing :
            _jax_requested_schedule(ctx, o.key, index_key, lengths, target, extent, limit)
        if schedule !== nothing
            push!(args, schedule)
            push!(args, _jax_chain_tuple(["(" * string(t) * ", " * string(i) * ")" for (t, i) in cell.record_reads]))
            helper = _jax_helper!(ctx, "_rk_requested_cell_rows", _JAX_REQUESTED_CELL_ROWS)
        end
    end
    helper * "(" * join(args, ", ") * ")"
end

# The input of the enclosing subject plate, mapped in order over a prepared
# ragged array's rows, whose logical row length is `extent`: its local name
# and prepared key.
function _jax_extent_record_input(ctx, extent)
    isempty(extent) && return nothing
    for (k, plan) in ctx.mod.helper_names
        k isa Tuple && length(k) == 4 && k[1] === :record_axis && k[2] === ctx.scope &&
            k[4] == extent && plan.key !== nothing && return (k[3], plan.key)
    end
    nothing
end

# Whether a scan's guarded reads of table rows `r.table` at `r.index` can
# skip their run-time bounds check, as static code: `prepare_data`'s verdict
# that every requested index lies in its subject's table rows, and that the
# table holds at least the stored width of the input giving those rows. The
# index, the scan's live length, the table's rows and a `tag == n` guard
# must all be rows of the subject plate's prepared data; nothing otherwise.
# Another guard counts every live step as requested.
function _jax_scan_index_proof(ctx, rows, r, guards, extent, limit)
    index = _jax_direct_record_key(ctx, rows.sequences[r.index])
    live = _jax_extent_record_input(ctx, extent)
    table = _jax_extent_record_input(ctx, limit)
    (index === nothing || live === nothing || table === nothing) && return nothing
    tags, target = "", ""
    m = length(guards) == 1 ? match(r"^([A-Za-z_][A-Za-z_0-9]*) == (\d+)$", only(guards)) : nothing
    if m !== nothing && haskey(rows.sequences, m.captures[1])
        key = _jax_direct_record_key(ctx, rows.sequences[m.captures[1]])
        key === nothing || ((tags, target) = (key, String(m.captures[2])))
    end
    verdict = _jax_prepared_bound!(ctx, :scan_index_bound, index, index * "_lengths",
                                   last(live) * "_lengths", last(table), last(table) * "_lengths",
                                   tags, isempty(tags) ? "" : tags * "_lengths", target)
    "(" * verdict * " and " * first(table) * ".shape[0] <= jax.tree.leaves(" * r.table.code *
        ")[0].shape[0])"
end

# Return whether any row read needs a check and whether a check stays in
# the step. A check moved before the scan is outside its dynamic loop.
function _jax_scan_row_inputs!(ctx, inner, rows, unpack, seqs, width, extent, pure;
                               sequence = v -> _jax_scan_sequence(v, width), gather_rows = nothing,
                               subject_rows = nothing, position = "")
    isempty(rows.reads) && return false, false
    body = join(inner.lines, "\n")
    tokens = Set(m.match for m in eachmatch(_JAX_HISTORY_TOKENS, body))
    reads = filter(r -> r.token in tokens, rows.reads::Vector{_JaxScanRowRead})
    replacements = Dict(r.token => r.fallback for r in reads)
    checks = String[]
    # On a GPU the check copies its predicate to the host mid-program. Drop
    # it when prepare_data proves every gathered read (nothing once one lacks
    # a proof).
    proofs = ctx.host === nothing && ctx.mod.layout === :padded ? String[] : nothing
    guarded = any(r -> r.guard != "True", reads)
    in_step = 0
    for group in unique((r.table.code, r.index) for r in reads)
        sites = filter(r -> (r.table.code, r.index) == group, reads)
        r = first(sites)
        # In a step that checks something else, one check of every row before
        # the scan could fail ahead of an earlier step's check. Gather the
        # rows all the same (an invalid index is filled, not read), and check
        # each read's index where it is made, as Julia does.
        checked_step = !pure && gather_rows === nothing &&
            all(s -> s.step_held !== nothing && !s.checked_fallback, sites)
        (pure || checked_step) && guarded || continue
        index = sequence(rows.sequences[r.index])
        guards = unique(s.guard for s in sites)
        # A pure plate cell used by both arms already has a pointwise
        # lowering that avoids materializing its source table.
        length(guards) > 1 && !("True" in guards) && haskey(inner.scan_reads, r.table.code) && continue
        masks = map(guards) do g
            replace(g, _JAX_HISTORY_TOKENS => word -> haskey(rows.sequences, word) ?
                    _py_atom(sequence(rows.sequences[word])) : word)
        end
        guard = foldl((a, b) -> "jnp.logical_or(" * a * ", " * b * ")", masks)
        if !isempty(extent)
            guard = "jnp.logical_and(" * guard * ", jnp.arange(" * _py_atom(index) *
                    ".shape[0]) < " * extent * ")"
        end
        limit = _jax_scan_table_limit(r.table)
        gather = _jax_helper!(ctx, "_rk_scan_rows", _JAX_SCAN_ROWS)
        E = eltype(r.table.T)
        packed = _jax_uniform_record(E)
        if packed
            _jax_helper!(ctx, "_rk_pack_record", _JAX_PACK_RECORD)
            gather = _jax_helper!(ctx, "_rk_scan_record_rows", _JAX_SCAN_RECORD_ROWS)
        end
        values, valid = _jax_fresh(ctx, :scan_rows), _jax_fresh(ctx, :valid_rows)
        call = if gather_rows !== nothing
            gather_rows(gather, r.table, index, guard, limit)
        else
            compact = packed && !checked_step ?
                _jax_compact_cell_rows(ctx, inner, rows, r, guards, extent, index, guard, limit) :
                nothing
            args = "(" * join((r.table.code, index, guard, limit), ", ") * ")"
            if subject_rows !== nothing && compact === nothing && packed
                push!(subject_rows.reads, (length(seqs), r.table.code))
                check = _jax_helper!(ctx, "_rk_scan_index", _JAX_SCAN_INDEX)
                schedule = _jax_subject_scan_schedule!(ctx, subject_rows.lengths)
                check * args * " if " * schedule * " is not None else " * gather * args
            else
                something(compact, gather * args)
            end
        end
        _jax_emit!(ctx, values * ", " * valid * " = " * call)
        if checked_step
            in_step += 1
        else
            push!(checks, _field(String, valid))
            if proofs !== nothing
                proof = _jax_scan_index_proof(ctx, rows, r, guards, extent, limit)
                proofs = proof === nothing ? nothing : push!(proofs, _field(String, proof))
            end
        end
        push!(seqs, values)
        input = r.token
        push!(unpack, input)
        for site in sites
            # Keep one array through the gather and scan. Expose the original
            # tuple structure only once the step receives its single row.
            row = packed ? "tuple(" * input * ")" : input
            if checked_step
                # A padded round past the sequence's length reads nothing.
                held = isempty(position) ? site.step_held :
                    "jnp.logical_or(" * site.step_held * ", " * position * " >= " * extent * ")"
                check = _jax_helper!(ctx, "_rk_check", _JAX_CHECK) * "(" * held * ", " *
                        repr("BoundsError: active scan table index") * ")"
                row = "(" * check * ", " * row * ")[1]"
            end
            replacements[site.token] = row
        end
    end
    if !isempty(checks)
        valid = foldl((a, b) -> "jnp.logical_and(" * a * ", " * b * ")", checks)
        mark = length(ctx.scope.lines)
        _jax_masked_check(ctx, _PyVal(valid, Bool), repr("BoundsError: active scan table index"))
        proofs === nothing || _jax_unless_proven!(ctx, mark, "(" * join(proofs, " and ") * ")", nothing)
    end
    inner.lines .= [replace(line, _JAX_HISTORY_TOKENS => word -> get(replacements, word, word))
                    for line in inner.lines]
    # A retained checked read (`_jax_scan_plate_read`) can raise in its step.
    retained = count(r -> r.checked_fallback && replacements[r.token] == r.fallback, reads)
    _JAX_EFFECTS[] += retained + in_step
    checked_step = retained > 0 || in_step > 0
    (checked_step || !isempty(checks), checked_step)
end

# --- work that every step of a scan would repeat -------------------------------

# The recipes of a scan step that read shared operands and each other only, such as
# the gather of `mu[rows][t]`: every step computes the same values. Native code runs
# them once (`_authored_scan_invariant_locals`), and so does a generated module,
# before its `jax.lax.scan`. `ports` are the positions of the shared operands among
# the step's HAVE ports; `lines` receives the code.
struct _JaxFixedWork
    ports::Vector{Int}
    lines::Vector{String}
end
# Emit those recipes of `p`, their lines into `fixed.lines`, and give their ids.
function _jax_fixed_work!(ctx, p::Plan, fixed::_JaxFixedWork)
    id(v) = canon_id(p.graph, v.id)
    known = Set(id(p.have[i]) for i in fixed.ports)
    done = Set{Any}()
    scope, mark = ctx.scope, length(ctx.scope.lines)
    # They read a shared table as code before the scan does, not one row per step.
    rows, reads = scope.scan_rows, copy(scope.scan_reads)
    scope.scan_rows = nothing
    empty!(scope.scan_reads)
    try
        for r in p.recipes
            (r.effectful || isempty(r.inputs) || length(r.outputs) != 1) && continue
            all(v -> id(v) in known, r.inputs) || continue
            # The step checks a call that also takes a value of the step.
            _jax_plan_recipe!(ctx, p, r, known)
            push!(known, id(only(r.outputs)))
            push!(done, r.id)
        end
    finally
        scope.scan_rows = rows
        merge!(scope.scan_reads, reads)
    end
    append!(fixed.lines, splice!(scope.lines, mark+1:length(scope.lines)))
    done
end
# Put the lines, indented for the step `inner`, before the step in `outer`. A scan of
# no steps runs none of them, as in Julia: `nonempty` says whether there is a step,
# and is `nothing` where JAX traces the step in any case, which then keeps them.
function _jax_emit_fixed!(outer::_JaxScope, inner::_JaxScope, fixed::_JaxFixedWork, nonempty)
    isempty(fixed.lines) && return nothing
    nonempty === nothing && return prepend!(inner.lines, fixed.lines)
    # A later name of the function must not be one of theirs.
    union!(outer.used, inner.used)
    nonempty === true && return append!(outer.lines, (chopprefix(l, "    ") for l in fixed.lines))
    push!(outer.lines, "    "^outer.indent * "if " * string(nonempty === false ? "False" : nonempty) * ":")
    append!(outer.lines, fixed.lines)
end
