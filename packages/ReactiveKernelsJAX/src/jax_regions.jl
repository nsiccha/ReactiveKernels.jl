# Source regions are outlined from selected recipes, not from printed Python.
# All cuts retain the original graph and producer assignments. Only the JAX
# execution boundary changes; native planning continues to see every recipe.

# Distribution expansion introduces values after the PPL ports were named.
# Derive their lexical spelling from the same provenance as the authored
# locals, before emitting bindings, so equal instances share executable code.
function _jax_region_names(g, region)
    substitutions = sort!(Pair{String,String}[_jax_identifier(Set{String}(), from) =>
                            _jax_identifier(Set{String}(), to) for (from, to) in region.names];
                          by = p -> (-length(first(p)), first(p)))
    names = copy(region.names)
    for v in values(g.values)
        haskey(names, v.name) && continue
        label = _jax_identifier(Set{String}(), v.name)
        for (from, to) in substitutions::Vector{Pair{String,String}}
            label = replace(label, Regex("(?<![A-Za-z0-9])" * from * "(?![A-Za-z0-9])") => to)
        end
        names[v.name] = Symbol(label)
    end
    names
end

function _jax_region_members(p, region)
    g = p.graph
    boundary = Set{ValueId}(canon_id(g, v.id) for v in p.have)
    union!(boundary, (canon_id(g, v.id) for v in values(g.values) if _symbol_in(v.name, region.inputs)))
    selected = Set(r.id for r in p.recipes)
    members = Set{Int}()
    function visit(v)
        id = canon_id(g, v.id)
        id in boundary && return
        r = get(p.producer, id, nothing)
        r === nothing && return
        r.id in selected && !(r.id in members) || return
        push!(members, r.id)
        _each(visit, r.inputs)
    end
    _each(visit, (v for v in values(g.values) if _symbol_in(v.name, region.outputs)))
    members
end

function _jax_region_boundary(p, members)
    g = p.graph
    produced = Set(id for (id, r) in p.producer if r.id in members)
    have = Value[]
    for r in p.recipes
        r.id in members || continue
        for v in r.inputs
            canon_id(g, v.id) in produced || push!(have, v)
        end
    end
    # A stable rewrite across the boundary (log(exp(x)), for example) reads
    # the boundary producer's operands. Pass those captures explicitly too.
    for v in copy(have)
        r = get(p.producer, canon_id(g, v.id), nothing)
        r === nothing && continue
        length(r.outputs) == 1 && _stable_view(r) !== nothing || continue
        append!(have, (a for a in r.inputs if !(canon_id(g, a.id) in produced)))
    end
    _unique!(v -> canon_id(g, v.id), have)
    wanted = Set{ValueId}(canon_id(g, v.id) for v in p.want)
    for r in p.recipes
        r.id in members && continue
        union!(wanted, (canon_id(g, v.id) for v in r.inputs))
        for v in r.inputs
            parent = get(p.producer, canon_id(g, v.id), nothing)
            parent === nothing && continue
            parent.id in members && length(parent.outputs) == 1 &&
                _stable_view(parent) !== nothing || continue
            union!(wanted, (canon_id(g, a.id) for a in parent.inputs))
        end
    end
    for c in p.checks, a in c.args
        a isa Value && push!(wanted, canon_id(g, a.id))
    end
    want = Value[v for r in p.recipes if r.id in members for v in r.outputs
                  if canon_id(g, v.id) in wanted && canon_id(g, v.id) in produced]
    _unique!(v -> canon_id(g, v.id), want)
    have, want
end

# Contract each lexical region to a scheduling unit. Contraction may expose a
# cycle when a caller consumes an early local and feeds a later local back
# through an argument. Split only that region into executable portions; each
# portion remains a named function and the original dependency order survives.
function _jax_region_schedule(p, regions)
    ordinary() = [(region = nothing, members = Set([r.id]), have = collect(Value, r.inputs),
                   want = collect(Value, r.outputs)) for r in p.recipes]
    isempty(regions) && return ordinary()
    claimed = Set{Int}()
    units = Any[]
    for region in regions
        members = _jax_region_members(p, region)
        isempty(members) && continue
        isempty(intersect(members, claimed)) || continue
        have, want = _jax_region_boundary(p, members)
        isempty(want) && continue
        union!(claimed, members)
        push!(units, (region = region, members = members, have = have, want = want))
    end
    isempty(claimed) && return ordinary()
    for r in p.recipes
        r.id in claimed || push!(units,
            (region = nothing, members = Set([r.id]), have = collect(Value, r.inputs),
             want = collect(Value, r.outputs)))
    end
    available = Set{ValueId}(canon_id(p.graph, v.id) for v in p.have)
    ordered = Any[]
    while !isempty(units)
        index = findfirst(u -> all(canon_id(p.graph, v.id) in available for v in u.have), units)
        if index === nothing
            # The underlying recipe graph is acyclic even when its region
            # contraction is not. Expose a ready prefix of one blocked unit.
            for (i, unit) in enumerate(units)
                ready = copy(available::Set{ValueId})
                prefix = Set{Int}()
                for r in p.recipes
                    r.id in unit.members || continue
                    all(canon_id(p.graph, v.id) in ready for v in r.inputs) || continue
                    push!(prefix, r.id)
                    union!(ready, (canon_id(p.graph, v.id) for v in r.outputs))
                end
                isempty(prefix) && continue
                prefix == unit.members && error("a JAX region boundary has unavailable captures")
                have, want = _jax_region_boundary(p, prefix)
                tail = setdiff(unit.members, prefix)
                rest_have, rest_want = _jax_region_boundary(p, tail)
                units[i] = (region = unit.region, members = prefix, have = have, want = want)
                push!(units, (region = unit.region, members = tail, have = rest_have, want = rest_want))
                index = i
                break
            end
            index === nothing && error("selected JAX recipes have no executable region prefix")
        end
        unit = splice!(units, index)
        push!(ordered, unit)
        union!(available, (canon_id(p.graph, v.id) for v in unit.want))
    end
    ordered
end

_jax_entry_condition(selector, needed, ::Val{false}) =
    selector * " in " * _jax_py_literal(Tuple(String.(needed)))
_jax_entry_condition(selector, needed, ::Val{true}) =
    "any(name in " * selector * " for name in " * _jax_py_literal(Tuple(String.(needed))) * ")"

# Each scheduled unit runs only for the outputs (`labels`) that demand it.
# Consecutive units demanded by the same outputs share one selection block,
# so the guard reads once per run of statements rather than once per
# statement; the units keep their schedule order. The plan's input checks run
# for the outputs `check_demand` names, all of them without it, each as soon as
# its arguments are known, as in `_jax_plan!`.
function _jax_demanded_recipes!(ctx, p, demand, labels, selector, available;
                                 outputs = Val(false), regions = ctx.mod.regions,
                                 check_demand = Dict(c => labels for c in p.checks))
    recipes = Dict(r.id => r for r in p.recipes)
    open = nothing      # the outputs of the selection block being emitted
    opened = 0          # the line count just after its `if`
    checked = ctx.scope.checked     # the checks made before it
    function close!()
        open === nothing && return
        ctx.scope.indent -= 1
        # A block whose statements emitted nothing is no block.
        length(ctx.scope.lines) == opened && pop!(ctx.scope.lines)
        # A check in the block ran for its outputs alone.
        ctx.scope.checked = checked
        open = nothing
    end
    # Emit what follows for the outputs `needed`.
    function select!(needed)
        guarded = needed != labels || outputs === Val(true)
        open !== nothing && (!guarded || open != needed) && close!()
        guarded && open === nothing || return
        _jax_emit!(ctx, "if " * _jax_entry_condition(selector, needed, outputs) * ":")
        ctx.scope.indent += 1
        open, opened = needed, length(ctx.scope.lines)
        checked = ctx.scope.checked
        ctx.scope.checked = copy(checked)
    end
    pending = copy(p.checks)
    # A value of an enclosing scope has no entry in `available`.
    known(c) = _jax_check_ready(ctx, p.graph, c) && _all_of(c.args) do a
        a isa Value || return true
        having = get(available, canon_id(p.graph, a.id), nothing)
        having === nothing || _runtime_call(issubset, check_demand[c], having)::Bool
    end
    function run_check!(c)
        select!(check_demand[c])
        _jax_input_check!(ctx, p.graph, c)
    end
    _emit_ready_checks!(run_check!, pending, known)
    for unit in _jax_region_schedule(p, regions)
        needed = filter(label -> _any_of(id -> label in demand[id], unit.members), labels)
        select!(needed)
        if unit.region === nothing
            r = recipes[only(unit.members)]
            saved = ctx.scope.values
            ctx.scope.values = Dict(id => value for (id, value) in saved
                if _runtime_call(issubset, needed, available[id])::Bool)
            try
                _jax_plan_recipe!(ctx, p, r)
                for v in r.outputs
                    id = canon_id(p.graph, v.id)
                    haskey(saved, id) && continue
                    saved[id] = ctx.scope.values[id]
                    available[id] = needed
                end
            finally
                ctx.scope.values = saved
            end
        else
            _jax_region_call!(ctx, p, unit, demand, labels, selector, available, outputs)
        end
        _emit_ready_checks!(run_check!, pending, known)
    end
    # A check whose argument no recipe computes is an emission error.
    _each(run_check!, pending)
    close!()
end

function _jax_region_call!(ctx, p, unit, demand, labels, selector, available, mode)
    g, region = p.graph, unit.region
    names = _jax_region_names(g, region)
    # Graph aliases can span several call sites (a shared log(scale), for
    # example). Prefer this region's lexical alias over another instance's
    # name; a global last-alias choice would duplicate identical functions.
    rank(v) = (haskey(region.names, v.name) ? 0 :
               names[v.name] != Symbol(_jax_identifier(Set{String}(), v.name)) ? 1 : 2,
               length(String(names[v.name])), String(names[v.name]), String(v.name))
    hints = Dict{ValueId,Symbol}()
    for v in sort!(collect(values(g.values)); by = rank)
        get!(hints, canon_id(g, v.id), names[v.name])
    end
    hint(v) = get(hints, canon_id(g, v.id), v.name)
    have = sort(unit.have; by = v -> String(hint(v)))
    want = sort(unit.want; by = v -> String(hint(v)))
    recipes = [r for r in p.recipes if r.id in unit.members]
    q = Plan(g, have, want, recipes, p.producer, 0.0, Recipe[], InputCheck[])
    inputs = _vector(v -> _jax_lookup(ctx, g, v), _PyVal, have)
    scope = _JaxScope()
    scope.named_hints = names
    push!(scope.used, "outputs", "results")
    params, passed = String[], String[]
    argument_slots = UnitRange{Int}[]
    for (v, a) in _zip(have, inputs)
        start = length(passed) + 1
        value = _jax_function_input!(ctx, scope, params, passed, hint(v), a)
        scope.values[canon_id(g, v.id)] = value
        push!(argument_slots, start:length(passed))
    end
    for (param, arg) in _zip(params, passed)
        key = get(ctx.scope.prepared_keys, arg, nothing)
        key === nothing || (scope.prepared_keys[param] = key)
    end
    guard = _jax_function_guard!(ctx, scope, params, passed)
    for v in values(g.values)
        scope.hints[canon_id(g, v.id)] = hint(v)
    end
    keys = String[]
    used = Set{String}()
    for v in want
        push!(keys, _jax_identifier(used, hint(v)))
    end
    # Each requested output induces its own backward cut of this region.
    # Its dependencies guard the body and the caller's optional arguments.
    local_demand = Dict(r.id => String[] for r in recipes)
    input_demand = Dict(canon_id(g, v.id) => String[] for v in have)
    for (v, key) in _zip(want, keys)
        seen = Set{Int}()
        function visit(value)
            id = canon_id(g, value.id)
            if haskey(input_demand, id)
                key in input_demand[id] || push!(input_demand[id], key)
                r = get(p.producer, id, nothing)
                if r !== nothing && length(r.outputs) == 1 && _stable_view(r) !== nothing
                    for a in r.inputs
                        aid = canon_id(g, a.id)
                        haskey(input_demand, aid) && !(key in input_demand[aid]) &&
                            push!(input_demand[aid], key)
                    end
                end
                return
            end
            r = get(p.producer, id, nothing)
            (r === nothing || !(r.id in unit.members) || r.id in seen) && return
            push!(seen, r.id)
            push!(local_demand[r.id], key)
            _each(visit, r.inputs)
        end
        visit(v)
    end
    inner = _JaxContext(ctx.mod, scope, ctx.recipe, ctx.source_module, Dict{Symbol,_PyVal}(), nothing;
                        caller = ctx)
    inner.traced_branches = ctx.traced_branches
    _jax_emit!(inner, "results = {}")
    inner_available = copy(input_demand)
    nested = [r for r in ctx.mod.regions if r !== region &&
              !isempty(_jax_region_members(q, r)) &&
              _jax_region_members(q, r) != unit.members]
    _jax_with_function_guard(scope, guard) do
        _jax_demanded_recipes!(inner, q, local_demand, keys, "outputs", inner_available;
                                outputs = Val(true), regions = nested)
    end
    results = _PyVal[]
    flat_results = Union{Nothing,Vector{Pair{String,_JaxFlatRows}}}[]
    for (v, key) in _zip(want, keys)
        _jax_emit!(inner, "if " * repr(key) * " in outputs:")
        scope.indent += 1
        result = _jax_returned(inner, _jax_lookup(inner, g, v))
        returned, template, flat = _jax_function_result(inner, result)
        push!(results, template)
        push!(flat_results, flat)
        _jax_emit!(inner, "results[" * repr(key) * "] = " * returned)
        scope.indent -= 1
    end
    _jax_emit!(inner, "return results")
    text = join(scope.lines, "\n")
    executable = replace(text, _PY_STRING => "\"\"")
    used_params = findall(n -> occursin(Regex("\\b" * n * "\\b"), executable), params)
    required = [(bn, kind) for (bn, kind, _) in _jax_prepared_bounds(ctx.mod)
                if occursin(Regex("\\b" * bn * "\\b"), text)]
    bounds = first.(required)
    signature = [n * ": ArrayLike" for n in params[used_params]]
    append!(signature, [n * (_jax_prepared_aux_type(kind) === Int ? ": int" : _jax_prepared_aux_type(kind) === Tuple ? ": tuple" : ": ArrayLike") for (n, kind) in required])
    append!(signature, ["*", "outputs: tuple[str, ...]"])
    cache_key = (:source_region, region.name, Tuple(signature), text, region.doc)
    name = get(ctx.mod.helper_names, cache_key, nothing)
    if name === nothing
        has_value = _any_of(v -> get(names, v.name, v.name) === :value, want)
        hint = has_value ? region.name : Symbol(region.name, :_density)
        name = _jax_named_function(ctx, hint)
        ctx.mod.helper_names[cache_key] = name
        declaration = "def " * name * "(" * join(signature, ", ") * ") -> dict:"
        if length(declaration) > 100
            declaration = "def " * name * "(\n    " * join(signature, ",\n    ") * ",\n) -> dict:"
        end
        push!(ctx.mod.helpers, join([String[declaration,
            _jax_docstring(region.doc, "    ")]; _jax_closed_lines(scope, scope.lines)], "\n"))
    end
    output_demand = Dict(key => demand[p.producer[canon_id(g, v.id)].id]
                        for (v, key) in _zip(want, keys))
    for (v, slots) in _zip(have, argument_slots)
        needed = filter(label -> _any_of(key -> label in output_demand[key],
                                         input_demand[canon_id(g, v.id)]), labels)
        if needed != labels || mode === Val(true)
            condition = _jax_entry_condition(selector, needed, mode)
            for slot in slots
                passed[slot] = "(" * passed[slot] * " if " * condition * " else None)"
            end
        end
    end
    result = _PyVal(_jax_fresh(ctx, first(region.outputs)), Any)
    _jax_emit!(ctx, result.code * " = " * name * "(")
    for (parameter, argument) in _zip([params[used_params]; bounds], [passed[used_params]; bounds])
        _jax_emit!(ctx, "    " * parameter * "=" * argument * ",")
    end
    _jax_emit!(ctx, "    outputs=tuple(")
    _jax_emit!(ctx, "        name for name, needed in (")
    for key in keys
        _jax_emit!(ctx, "            " * _jax_py_literal((key, Tuple(String.(output_demand[key])))) * ",")
    end
    _jax_emit!(ctx, "        )")
    condition = mode === Val(true) ? "any(n in " * selector * " for n in needed)" : selector * " in needed"
    _jax_emit!(ctx, "        if " * condition)
    _jax_emit!(ctx, "    ),")
    _jax_emit!(ctx, ")")
    for (v, key, value, flat) in _zip(want, keys, results, flat_results)
        id = canon_id(g, v.id)
        code = result.code * "[" * repr(key) * "]"
        # The same test `_jax_function_result` applied to the returned value:
        # a plain result is the dictionary entry itself, and keeps the shape
        # or symbol metadata a fixed-shape allocation or static tuple carries.
        ctx.scope.values[id] = if _jax_plain_function_result(value)
            _jax_record_from_dict(ctx,
                _PyVal(code, value.T, value.static, "", "", value.padded, value.origin))
        else
            _jax_function_return!(ctx, value, flat, code)
        end
        available[id] = output_demand[key]
    end
end

# A region returns a named tuple as a `dict` keyed by its field names, the
# public form (`_jax_returned`). Inside the module a named tuple is the tuple
# of its fields, read by position (`_jax_record_field`), so the caller reads
# the returned `dict` back into that tuple. The reads stay where the value is
# used: an entry that does not demand the output has no such key.
function _jax_record_from_dict(ctx, v::_PyVal)
    v.T isa Type && v.T <: NamedTuple && fieldcount(v.T) > 0 || return v
    _PyVal("(" * join((_py_atom(v.code) * "[" * repr(string(n)) * "]" for n in fieldnames(v.T)),
                      ", ") * (fieldcount(v.T) == 1 ? ",)" : ")"),
           v.T, v.static, "", "", v.padded, v.origin)
end
