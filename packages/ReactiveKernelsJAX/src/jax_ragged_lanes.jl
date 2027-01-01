# A plate of row sums can schedule the inner scalar cells across row boundaries.
# The row must just pass its arguments to the inner
# plate and reduce that result. Other row computations keep ordinary lowering.
_jax_lane_row_type(T) = T isa Type && T <: AbstractVector &&
    eltype(T) <: AbstractVector && eltype(eltype(T)) <: Real

# A mapped scalar has one value per outer row, shared by that row's entries.
_jax_lane_scalar_row_type(T) = T isa Type && T <: AbstractVector{<:Real}
_jax_lane_entry_type(T) = _jax_lane_row_type(T) ? eltype(eltype(T)) : eltype(T)

Base.@nospecializeinfer function _jax_ragged_sum_ports(body::Plan, @nospecialize(op), port_of::Dict{ValueId,Int})
    length(body.recipes) == 2 && isempty(getfield(op, :axis_checks)) || return nothing
    inner, total = body.recipes
    inner.op isa _AuthoredPlateOp && isempty(getfield(inner.op, :axis_checks)) &&
        length(inner.outputs) == 1 && length(total.outputs) == 1 &&
        !inner.effectful && !total.effectful && length(total.inputs) == 1 || return nothing
    total.op === sum || (_plain_sum_recipe(total) && _kernel_operation_identity(total) === sum) ||
        return nothing
    id(v) = canon_id(body.graph, v.id)
    id(only(total.inputs)) == id(only(inner.outputs)) &&
        id(only(total.outputs)) == id(only(body.want)) || return nothing
    ports = Int[get(port_of, id(v), 0) for v in inner.inputs]
    # An operand that contributes a broadcast axis must appear at both levels.
    sort(unique(ports)) == collect(1:length(body.have)) || return nothing
    inner_body = _jax_body(inner.op)
    length(inner_body.have) == length(ports) && length(inner_body.want) == 1 || return nothing
    ports
end

# A scalar has no broadcast axis. A scalar column captured by the inner
# plate still maps over the outer rows; each row supplies its scalar value.
# Other inner captures remain shared and emission checks they are scalars.
Base.@nospecializeinfer function _jax_ragged_atomic(@nospecialize(op), ports, types)
    inner = first(_jax_body(op).recipes).op
    union(Int[typeof(op).parameters[2]...],
          Int[ports[i] for i in typeof(inner).parameters[2]
              if !_jax_lane_scalar_row_type(types[ports[i]])])
end

# A branch with separate arm plans binds their inputs by name. Inspect those
# plans too, keeping only original scalar inputs available to the host. An arm
# may use intermediate or live values; those never receive a data port.
function _jax_lane_sources!(points, sources, body, ports, data, descend)
    made = Dict{ValueId,Recipe}(canon_id(body.graph, only(r.outputs).id) => r
                                for r in body.recipes if length(r.outputs) == 1)
    for r in body.recipes
        r.effectful && return false
        r.op isa _KernelSourceOp && _has_source(r) || continue
        push!(sources, r.source)
        _jax_lane_points!(points, r, body.graph, ports, data, made)
        branch = getfield(r.op, :f)
        descend && branch isa _KernelBranch || continue
        names = _recipe_source_names(r)
        for arm in (branch.then_spec, branch.else_spec)
            arm isa Plan || continue
            bindings = Dict{ValueId,Int}()
            for v in arm.have
                idx = findall(==(v.name), names)
                length(idx) == 1 || continue
                bindings[canon_id(arm.graph, v.id)] =
                    get(ports, canon_id(body.graph, r.inputs[only(idx)].id), 0)
            end
            _jax_lane_sources!(points, sources, arm, bindings, data, true) || return false
        end
    end
    true
end

const _JAX_RAGGED_LANE_DOMAIN = """
def _rk_lane_domain(columns, condition, nconditions):
    nrow, = np.broadcast_shapes(*[(len(column),) for column in columns])
    lengths = np.empty(nrow, dtype=np.int64)
    decisions = []
    for i in range(nrow):
        try:
            values = np.broadcast_arrays(*(np.atleast_1d(col[0 if len(col) == 1 else i]) for col in columns))
        except ValueError:
            # An empty live outer axis can skip this singleton data row.
            lengths[i] = -1
            continue
        lengths[i] = len(values[0])
        decisions.extend(condition(*entries) for entries in zip(*values))
    counts = np.maximum(lengths, 0)
    rows = np.repeat(np.arange(nrow), counts)
    cols = np.arange(len(rows)) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.asarray(decisions, dtype=bool).reshape(-1, nconditions), rows, cols, lengths
"""

function _jax_ragged_lane_prefix(ctx, op, inputs, mapped, condition)
    domain = _jax_helper!(ctx, "_rk_lane_domain", _JAX_RAGGED_LANE_DOMAIN)
    columns = join((v.code for (v, m) in _zip(inputs, mapped) if m), ", ")
    entries = _jax_fresh(ctx, :entries)
    indices = cumsum(mapped) .- 1
    args = [mapped[i] ? "$entries[$(indices[i])]" : v.code for (i, v) in enumerate(inputs)]
    call = "lambda *$entries: $condition(" * join(args, ", ") * ")"
    decisions, rows, cols, lengths = [_jax_fresh(ctx, s) for s in (:decisions, :rows, :columns, :lengths)]
    _jax_emit!(ctx, "$decisions, $rows, $cols, $lengths = $domain(($columns,), $call, $(length(op.conditions)))")
    groups = _jax_lane_indices(ctx, _PyVal(decisions, Matrix{Bool}, true), op.patterns)
    [groups; [_PyVal(s, Vector{Int}, true) for s in (rows, cols, lengths)]]
end

const _JAX_RAGGED_GROUP = raw"""
def _rk_ragged_group(cell, operands):
    def serial():
        return jax.lax.map(lambda values: cell(*values), operands)

    try:
        from jax.extend.core import ClosedJaxpr, Literal, jaxpr_as_fun
    except ImportError:
        return serial()
    import itertools

    # Recognize arithmetic in the cell and in the programs it calls.
    elementwise = {
        "abs", "acos", "acosh", "add", "and", "asin", "asinh", "atan", "atan2",
        "atanh", "bitcast_convert_type", "broadcast_in_dim", "cbrt", "ceil",
        "clamp", "convert_element_type", "cos", "cosh", "digamma", "div", "eq",
        "erf", "erf_inv", "erfc", "exp", "expm1", "floor", "ge", "gt",
        "integer_pow", "is_finite", "le", "lgamma", "log", "log1p", "logistic",
        "lt", "max", "min", "mul", "ne", "neg", "not", "or", "polynomial", "pow",
        "rem", "round", "rsqrt", "select_n", "sign", "sin", "sinh", "sqrt",
        "square", "stop_gradient", "sub", "tan", "tanh", "xor",
    }
    def arithmetic_rule(eq, check_jvp):
        # The custom rule supplies the whole first derivative. Calls inside
        # that derivative execute their primals at this differentiation order.
        params = eq.params
        if not arithmetic(params["call_jaxpr"].eqns, branches=True, check_jvp=False):
            return False
        if not check_jvp:
            return True
        # A derivative can check an index or run a loop that its primal does
        # not. Check every active/inactive combination up to a bounded arity.
        thunk = params.get("jvp_jaxpr_fun")
        n_active = len(eq.invars) - params["num_consts"]
        if not (1 <= n_active <= 6) or not hasattr(thunk, "call_wrapped"):
            return False
        zero_cases = (itertools.product((False, True), repeat=n_active)
                      if params["symbolic_zeros"] else ((False,) * n_active,))
        for zeros in zero_cases:
            try:
                derivative, _, _ = thunk.call_wrapped(*zeros)
            except Exception:
                # A rule may only support its primal or one activity.
                return False
            if not arithmetic(derivative.eqns, branches=True, check_jvp=False):
                return False
        return True

    def arithmetic(equations, *, branches=False, check_jvp=True):
        for eq in equations:
            if eq.effects:
                return False
            name = eq.primitive.name
            if name in elementwise:
                continue
            if name == "jit":
                programs = (eq.params["jaxpr"],)
            elif branches and name == "cond" and "branches_platforms" not in eq.params:
                programs = eq.params["branches"]
            elif branches and name == "custom_jvp_call":
                if not arithmetic_rule(eq, check_jvp):
                    return False
                continue
            else:
                return False
            if not all(arithmetic(p.eqns, branches=branches, check_jvp=check_jvp) for p in programs):
                return False
        return True

    # Each group here is nonempty. Trace the element types, including JAX's
    # weak scalar types, with the same operands that the cell actually sees.
    # Index only array leaves: an operand without any (a `StaticInt`, such
    # as an integer-literal scale) is the same at every visit.
    closed = jax.make_jaxpr(cell)(*jax.tree.map(lambda x: x[0], operands))
    graph = closed.jaxpr
    equations = graph.eqns
    if closed.effects:
        return serial()
    # vmap batches cond itself: its transpose cuts the untaken arm's
    # input cotangents, including when its arithmetic is singular.
    if arithmetic(equations, branches=True):
        return jax.vmap(cell)(*operands)

    # A common support check can surround most of the work in a group.
    # Evaluate its original prefix on all visits. Specialize an arm only
    # when every visit and outer mapped chain takes it.
    branches = [k for k, eq in enumerate(equations) if eq.primitive.name == "cond"]
    if len(branches) != 1:
        return serial()
    k, = branches
    branch = equations[k]
    arms = branch.params["branches"]
    before, after = equations[:k], equations[k + 1:]
    if (len(arms) != 2 or "branches_platforms" in branch.params
            or not arithmetic(before) or not arithmetic(after)):
        return serial()
    parallel = [i for i, arm in enumerate(arms) if arithmetic(arm.eqns)]
    if not parallel:
        return serial()

    def evaluate(program):
        f = jaxpr_as_fun(ClosedJaxpr(program, closed.consts))
        return jax.vmap(f)(*operands)[0]

    which = branch.invars[0]
    decisions = evaluate(graph.replace(eqns=before, outvars=[which]))
    def choose(pos):
        if pos == len(parallel):
            return serial()
        i = parallel[pos]
        literal = Literal(np.asarray(i, dtype=which.aval.dtype), which.aval)
        fixed = branch.replace(invars=[literal, *branch.invars[1:]])
        program = graph.replace(eqns=[*before, fixed, *after])
        return jax.lax.cond(_rk_any_active(decisions != i),
                            lambda: choose(pos + 1), lambda: evaluate(program))
    return choose(0)
"""

# Prepared coordinates cover the broadcast domain of the DATA columns. A
# live row can broadcast from one entry or expand a singleton data row. In
# the latter case use the prepared decision of that row at every expanded
# coordinate, evaluating one scalar arm per valid entry in native row order.
#
# A cell takes whether it runs (`live`) last, which masks its runtime checks:
# a map over the data batches the layout and branch choices below, and then
# JAX evaluates the paths not taken too. Cells with runtime checks
# (`checked`) are mapped with `jax.vmap`, where `_rk_check` tests a group at
# once, as the plate's ordinary padded map does.
const _JAX_RAGGED_LANE_SUM = """
def _rk_ragged_lane_sum(cells, entries, groups, rows, cols, data_lengths, lengths, widths, dtype, checked):
    nrow = lengths.shape[0]
    empty = jnp.zeros((nrow,), dtype=dtype)
    if not nrow or not all(widths) or not rows.size:
        return empty

    width = max(widths)
    def at_position(cell, live):
        return lambda pos: jnp.asarray(cell(*entries(pos), live), dtype=dtype)
    # A zero-occupancy pattern has no reachable cell, including under switch.
    active = [(cell, group) for cell, group in zip(cells, groups) if group.size]
    def grouped(live):
        values = jnp.zeros((nrow, width), dtype=dtype)
        for cell, group in active:
            r, c = rows[group], cols[group]
            visit = lambda *operands, cell=cell: cell(*operands, live)
            operands = jax.vmap(entries)((r, c))
            part = (jax.vmap(visit)(*operands) if checked
                    else _rk_ragged_group(visit, operands)).astype(dtype)
            values = values.at[r, c].set(part)
        return jnp.sum(values, axis=1)

    def expanded(live):
        patterns = jnp.zeros((data_lengths.size, width), dtype=jnp.int32)
        for i, (_, group) in enumerate(active):
            patterns = patterns.at[rows[group], cols[group]].set(i)
        def position(k):
            r, c = k // width, k % width
            source = 0 if data_lengths.size == 1 else r
            pattern = patterns[source, jnp.where(data_lengths[source] == 1, 0, c)]
            valid = c < lengths[r]
            arms = [at_position(cell, live & valid & (pattern == i)) for i, (cell, _) in enumerate(active)]
            return jax.lax.cond(valid, lambda: jax.lax.switch(pattern, arms, (r, c)),
                                lambda: jnp.zeros((), dtype=dtype))
        positions = jnp.arange(nrow * width)
        terms = jax.vmap(position)(positions) if checked else jax.lax.map(position, positions)
        return jnp.sum(terms.reshape(nrow, width), axis=1)

    if nrow != data_lengths.size:
        return expanded(True)
    if lengths is data_lengths:
        return grouped(True)
    same = jnp.all(lengths == data_lengths)
    return jax.lax.cond(same, lambda: grouped(same), lambda: expanded(~same))
"""

# The prepared proof (`:ragged_counts`, a `StaticInt`) that a ragged plate's
# row lengths `sizes` (codes; the data domain's prepared lengths first) need
# no checks, or `nothing` when `prepare_data` cannot read one of them. Each
# must be a prepared lengths vector, the rows of a plate's output whose
# lengths are the broadcast of prepared rows, or either of those selected by
# a prepared one-based row index. Chain and round layouts hold their lengths
# differently.
function _jax_ragged_counts_proof(ctx, sizes)
    ctx.host === nothing && _jax_plate_layout() in (:padded, :groups) || return nothing
    keys = String[]
    # A proof of prepared rows holds for rows that no plate repeats.
    once = [repeats * " == 1" for repeats in (_jax_row_repeats(ctx, size) for size in sizes) if !isempty(repeats)]
    for (i, size) in enumerate(sizes)
        key = _jax_rows_key(ctx, size)
        if key !== nothing
            i == 1 ? push!(keys, key) : push!(keys, key, "")
            continue
        end
        i == 1 && return nothing
        operands = _jax_ragged_counts_operands(ctx, size)
        operands === nothing && return nothing
        append!(keys, operands)
    end
    proof = _jax_prepared_bound!(ctx, :ragged_counts, keys...)
    isempty(once) ? proof : "(" * join([proof; once], " and ") * ")"
end

# `_rk_ragged_counts`'s operands for the row lengths `size` that are not a
# prepared vector themselves: prepared `(lengths, selector)` pairs.
function _jax_ragged_counts_operands(ctx, size)
    selected = _jax_selected_row_operands(ctx, size)
    selected === nothing || return selected
    # A plate's output rows, read whole: each prepared row they broadcast.
    _jax_row_sources(ctx, size)
end

# Run the statements emitted since line `mark` of the current scope only when
# the prepared `StaticInt` `proof` is 0, decided while tracing. `default`
# (`name => code`), when given, first binds a name those statements assign.
function _jax_unless_proven!(ctx, mark, proof, default)
    body = ctx.scope.lines[mark+1:end]
    isempty(body) && return nothing
    resize!(ctx.scope.lines, mark)
    default === nothing || _jax_emit!(ctx, first(default) * " = " * last(default))
    _jax_emit!(ctx, "if not " * proof * ":")
    append!(ctx.scope.lines, [replace("    " * line, "\n" => "\n    ") for line in body])
    nothing
end

function _jax_ragged_lane_sum(ctx, p, op, inputs)
    n = length(op.recipe.inputs)
    base = inputs[1:n]
    whole() = _jax_recipe(ctx, p, op.recipe, op.plate, base)
    atomic = _jax_ragged_atomic(op.plate, op.nested.ports, getproperty.(base, :T))
    mapped = [!(i in atomic) && _jax_is_array(v.T) for (i, v) in enumerate(base)]
    any(mapped) || return whole()
    scalar_rows = [mapped[i] && _jax_lane_scalar_row_type(v.T) && isempty(v.extent)
                   for (i, v) in enumerate(base)]
    for (i, (v, per_row)) in enumerate(_zip(base, mapped))
        supported = per_row ? (scalar_rows[i] || _jax_lane_row_type(v.T) && !_jax_outer_rows(v)) :
                              v.T isa Type && v.T <: Real && isempty(v.extent)
        supported || return whole()
    end
    inner = first(_jax_body(op.plate).recipes)
    ports = op.nested.ports
    types = [mapped[i] ? _jax_lane_entry_type(base[i].T) : base[i].T for i in ports]
    links = [mapped[i] ? nothing : (p, op.recipe.inputs[i]) for i in ports]
    row, col = _jax_fresh(ctx, :row), _jax_fresh(ctx, :col)
    rows, cols, bound = getproperty.(inputs[end-2:end], :code)
    bound_extents = Set(base[i].extent for i in op.nested.bound if !isempty(base[i].extent))
    sizes = [bound]
    args = map(eachindex(base)) do i
        v = base[i]
        mapped[i] || return v.code
        a = _py_atom(v.code)
        r = "(0 if $a.shape[0] == 1 else $row)"
        scalar_rows[i] && return "$a[$r]"
        size = isempty(v.extent) ? "jnp.full(($a.shape[0],), $a.shape[1])" : _py_atom(v.extent)
        if !(i in op.nested.bound || v.extent in bound_extents || size in sizes)
            push!(sizes, size)
        end
        c = isempty(v.extent) ? "(0 if $a.shape[1] == 1 else $col)" :
                                "jnp.where($size[$r] == 1, 0, $col)"
        "$a[$r, $c]"
    end
    mark = length(ctx.scope.lines)
    effects_mark = _jax_effects_mark()
    cells = String[]
    E = Union{}
    for pattern in op.patterns
        decisions = IdDict{Any,Bool}(op.nodes[c] => b for (c, b) in pattern)
        cell, wants = _jax_with_lane_decisions(decisions) do
            _jax_plan_function!(ctx, :lane_cell, _jax_body(inner.op), types; links, active_cells = true)
        end
        v = only(wants)
        if !(v.T isa Type && v.T <: Union{Float32,Float64}) || !isempty(v.extent)
            resize!(ctx.scope.lines, mark)
            _jax_restore_effects!(effects_mark)
            return whole()
        end
        E = E === Union{} ? v.T : promote_type(E, v.T)
        push!(cells, cell)
    end
    # A static check, decided while JAX traces, needs no `jax.vmap`.
    cell_checks = _jax_ordered_effects_since(effects_mark) != 0
    entries = _jax_fresh(ctx, :lane_inputs)
    _jax_emit!(ctx, "def $entries(position):")
    _jax_emit!(ctx, "    $row, $col = position")
    _jax_emit!(ctx, "    return (" * join(args[ports], ", ") * ",)")
    groups = join((v.code for v in inputs[n+1:end-3]), ", ")
    widths = "(" * join((scalar_rows[i] ? "1" : _py_atom(v.code) * ".shape[1]"
                          for (i, v) in enumerate(base) if mapped[i]), ", ") * ",)"
    # Lengths that `prepare_data` can read prove the grouped sum valid before
    # it runs (`_rk_ragged_counts`). Proven data then skip its checks and
    # layout branch, whose device-to-host round trips stall the GPU on every
    # call; other data keep both, so their errors still come in program order.
    checked = length(sizes) > 1 || length(op.nested.bound) > 1
    proof = checked ? _jax_ragged_counts_proof(ctx, sizes) : nothing
    if any(scalar_rows)
        # Scalar columns contribute an outer axis, not an inner length.
        # Broadcast before checking inner lengths: an empty outer axis
        # never visits an otherwise incompatible singleton data row.
        shapes = [_py_atom(s) * ".shape" for s in sizes]
        append!(shapes, [_py_atom(base[i].code) * ".shape"
                        for i in eachindex(base) if scalar_rows[i]])
        shape = _jax_fresh(ctx, :row_shape)
        _jax_emit!(ctx, "$shape = np.broadcast_shapes(" * join(shapes, ", ") * ")")
        # The helper preserves identity when the axis already matches,
        # retaining the prepared grouped path's lengths identity check.
        widen = _jax_helper!(ctx, "_rk_broadcast_cell_axis", _JAX_BROADCAST_CELL_AXIS)
        sizes = [_jax_bind!(ctx, :row_lengths,
                           _PyVal("$widen($s, $shape)", Vector{Int})).code for s in sizes]
    end
    prepared_counts = first(sizes)
    first_check = length(ctx.scope.lines)
    counts = prepared_counts
    if length(sizes) > 1
        ls = _jax_fresh(ctx, :row_lengths)
        _jax_emit!(ctx, "$ls = jnp.broadcast_arrays(" * join(sizes, ", ") * ")")
        counts = _jax_fresh(ctx, :counts)
        _jax_emit!(ctx, "$counts = $ls[0]")
        for j in 2:length(sizes)
            next = "$ls[$(j-1)]"
            valid = _PyVal("jnp.all(($counts == $next) | ($counts == 1) | ($next == 1))", Bool)
            _jax_call(ctx, _runtime_check, [valid, _PyVal(repr("incompatible ragged plate axes"), DimensionMismatch)])
            _jax_emit!(ctx, "$counts = jnp.where($counts == 1, $next, $counts)")
        end
    end
    if length(op.nested.bound) > 1
        valid = _PyVal("jnp.all($counts >= 0)", Bool)
        _jax_call(ctx, _runtime_check, [valid, _PyVal(repr("incompatible ragged plate axes"), DimensionMismatch)])
    end
    # The proven path passes the prepared lengths themselves, which
    # `_rk_ragged_lane_sum` recognizes (`lengths is data_lengths`).
    proof === nothing || _jax_unless_proven!(ctx, first_check, proof,
                                           counts == prepared_counts ? nothing : counts => prepared_counts)
    _jax_helper!(ctx, "_rk_any_active", _JAX_ANY_ACTIVE)
    _jax_helper!(ctx, "_rk_ragged_group", _JAX_RAGGED_GROUP)
    run = _jax_helper!(ctx, "_rk_ragged_lane_sum", _JAX_RAGGED_LANE_SUM)
    [_PyVal("$run((" * join(cells, ", ") * ",), $entries, ($groups,), $rows, $cols, " *
            "$bound, $counts, $widths, " * _jax_dtype(E) * ", " * _jax_chain_bool(cell_checks) * ")",
            Vector{E})]
end
