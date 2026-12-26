# Factor a composed scalar cell at its sums. All pieces remain ordinary graph
# recipes, so preparation, row pushdown and AD have one implementation.

# Typed aliases can separate an earlier reduction plate from the scalar cell
# that consumes it. Julia's typed local skips conversion when the value already
# satisfies the declaration. Only remove aliases proved to meet that condition;
# a declaration that can convert the value must remain part of the graph.
function _cell_factor_aliases(p::Plan, argument_types)
    candidates = filter(p.recipes) do r
        length(r.outputs) == 1 && !r.effectful && _cell_identity_form(r) !== nothing
    end
    isempty(candidates) && return p
    types = _cell_value_types(p; argument_types)
    redundant = Set(r.id for r in candidates if
        get(types, canon_id(p.graph, only(r.inputs).id), Any) <: valtype(only(r.outputs)))
    isempty(redundant) && return p
    old = p.graph
    g = Graph(copy(old.values), Recipe[], Dict{ValueId,Vector{Int}}(),
              copy(old.aliases), old.version, nothing, copy(old.checks))
    for r in p.recipes
        if r.id in redundant
            g.aliases[canon_id(g, only(r.outputs).id)] = canon_id(g, only(r.inputs).id)
        else
            _add_recipe!(g, r.inputs, r.outputs, r.op, r.cost, r.cse_key, r.effectful, r.source)
        end
    end
    plan(g; have = p.have, want = p.want)
end

function _cell_factor_graph(spec::KernelSpec, want; have = spec.have_names,
                            bound = NamedTuple(), on_error = nothing, locality = nothing,
                            _data_cache = nothing, flatten::Bool = true)
    p = plan(spec; have, want)
    _cell_factor_graph(p, spec.ports, spec.port_order; bound, on_error, locality,
                       _data_cache, flatten)
end

# A shared-prefix cut types its frontier inputs from the producers it removed
# (`_partition_shared_parts`), on the cut plan's HAVE values only. Planning
# from a graph reads each HAVE value from the graph's table, and adding a
# recipe registers the input values it holds, which keep the original, often
# untyped, declaration. Without these facts the factor graph cannot prove a
# flattened cell's per-index read `a[i]` scalar: the read stays a whole-array
# `getindex` and its position `i` looks like a gather's rows. Give the cut's
# readers the typed values in an owned copy, so every later copy keeps them.
function _cell_factor_typed_inputs(p::Plan)
    g = p.graph
    cid(v) = canon_id(g, v.id)
    typed = Dict{ValueId,Value}(cid(v) => v for v in p.have
                                if valtype(v) !== valtype(g.values[cid(v)]))
    isempty(typed) && return p
    h = Graph(copy(g.values), Recipe[], Dict{ValueId,Vector{Int}}(), copy(g.aliases),
              g.version, nothing, copy(g.checks))
    for r in p.recipes
        inputs = Tuple(_input_list(v -> get(typed, cid(v), v), r.inputs))
        _add_recipe!(h, inputs, r.outputs, r.op, r.cost, r.cse_key, r.effectful, r.source)
    end
    for (id, v) in typed
        h.values[id] = v.id == id ? v : Value{valtype(v)}(id, v.name, v.declaration)
    end
    plan(h; have = p.have, want = p.want)
end

# A shared-prefix cut is an authoritative selected plan. Do not replan from
# its original graph: that would bring the removed shared producers back.
#
# `flatten = false` keeps each cell as its cell operation, so the graph has no
# sums to factor and computes the cell as a cell query does. Flattening a cell
# into ordinary recipes loses the row demand of its vector gathers (`m =
# mu[rows[g]]` reads all of `mu`; the result's `lost_rows`), so a factor family
# whose sums all stay in the outer and whose flattening lost such a gather
# builds its outer this way: it then reads what the cell query reads.
function _cell_factor_graph(p::Plan, original_ports, original_order;
                            bound = NamedTuple(), on_error = nothing, locality = nothing,
                            _data_cache = nothing, flatten::Bool = true)
    p = _cell_factor_typed_inputs(p)
    # Prove aliases with the declared live input types, not dense stand-ins:
    # factor value queries also accept other arrays with those declarations.
    p = _cell_factor_aliases(p, Any[haskey(bound, v.name) ? typeof(bound[v.name]) :
                                  valtype(v) for v in p.have])
    argument_types = Any[haskey(bound, v.name) ? typeof(bound[v.name]) :
                         _cell_standin_type(valtype(v)) for v in p.have]
    # These inputs are supplied by this binding, rather than representative
    # live values. Their types prove axes without fixing any data lengths.
    bound_types = Dict{ValueId,Any}(canon_id(p.graph, v.id) => typeof(bound[v.name])
                                   for v in p.have if haskey(bound, v.name))
    p = _fuse_authored_plate_chains(p; have_types = bound_types)
    types = _uninferred_values!(_UninferredValue[], p, argument_types, Symbol[], true)
    known = Dict{ValueId,Any}(canon_id(p.graph, v.id) => bound[v.name]
                             for v in p.have if haskey(bound, v.name))
    prefix, residual, owned = _partial_split(p, Set(keys(known)))
    frontier = _partial_constants(p, owned, residual)
    if !isempty(frontier)
        data_have = Value[v for v in p.have if haskey(known, canon_id(p.graph, v.id))]
        data_plan = _partial_subplan(p, data_have, frontier, prefix)
        data = Tuple(known[canon_id(p.graph, v.id)] for v in data_have)
        values = if _data_cache === nothing
            data_kernel = prepare(data_plan; on_error)
            _partial_prefix_values(frontier, Base.invokelatest(data_kernel, data...))
        else
            effective = _kernel_error_policy(_owned_inputs(data_plan; once = false), on_error)
            boundary = _partial_boundary(effective, data_have)
            # This one-off plan keeps no prefix programs. `_partial_split`
            # lifts no speculative nodes, so none is excluded from sharing.
            Base.invokelatest(_data_prefix!, _data_cache, effective, boundary, data,
                              nothing, Dict{Int,Any}())
        end
        for (v, x) in zip(frontier, values)
            known[canon_id(p.graph, v.id)] = x
        end
    end
    shapes = Dict{ValueId,Any}()
    function data_shape(v)
        id = canon_id(p.graph, v.id)
        get!(shapes, id) do
            haskey(known, id) && return axes(Base.broadcastable(known[id]))
            T = get(types, id, Any)
            T isa Type && T <: Number && return ()
            r = get(p.producer, id, nothing)
            r === nothing && return nothing
            form = _cell_form(r)
            form === nothing && return nothing
            # A form whose axes come from more than its leaves (a transposed
            # vector, a gather keeping axes of its source) is not shaped here.
            if form.kind in (:pointwise, :identity, :checked) && isempty(_cell_extra_parts(form))
                leaves = [data_shape(r.inputs[j]) for j in form.leaves]
                any(isnothing, leaves) && return nothing
                return _plate_broadcast_shape(Tuple(leaves))
            elseif form.kind === :range_view
                # Endpoints are literals or bound data (packed positions).
                parts = map(form.literal) do part
                    part isa Int && return part
                    x = get(known, canon_id(p.graph, r.inputs[part.input].id), nothing)
                    x isa Integer ? Int(x) : nothing
                end
                any(isnothing, parts) && return nothing
                return _cell_range_shape(Tuple(parts))
            end
            nothing
        end
    end
    original = p.graph
    g = Graph(copy(original.values), Recipe[], Dict{ValueId,Vector{Int}}(),
              copy(original.aliases), original.version, nothing, copy(original.checks))
    ports, order = copy(original_ports), copy(original_order)
    for v in p.have
        ports[v.name] = v
        v.name in order || push!(order, v.name)
    end
    serial = Ref(0)
    function fresh(label, type = Any)
        name = Symbol(:_rk_factor_, label, :_, (serial[] += 1))
        while haskey(ports, name)
            name = Symbol(:_rk_factor_, label, :_, (serial[] += 1))
        end
        v = value!(g, name, type)
        ports[name] = v
        push!(order, name)
        v
    end
    sums = NamedTuple[]
    cell_outputs = Set{ValueId}()
    tuple_fields = Dict{ValueId,Tuple}()
    function emit(r, mapping = nothing, readable = r)
        mapvalue(v) = mapping === nothing ? v : mapping[canon_id(mapping_graph[], v.id)]
        ins = Tuple(_input_list(mapvalue, r.inputs))
        outs = Tuple(_input_list(mapvalue, r.outputs))
        # Composition can leave a cell's tuple constructor beside its field
        # reads. Preserve each field's own dependencies: a tuple of arrays is
        # not an elementwise array operation, but reading its known field is
        # an alias. A declared tuple may convert its fields, so leave it alone.
        entry = _constant_tuple_entry(readable)
        fields = entry === nothing ? nothing : get(tuple_fields, canon_id(g, only(ins).id), nothing)
        if fields !== nothing && 1 <= entry <= length(fields) &&
                (valtype(only(outs)) === Any || valtype(only(outs)) == valtype(fields[entry]))
            _kernel_alias!(g, only(outs), fields[entry], identity, 0.0)
            return
        end
        if r.op isa _KernelSourceOp && length(outs) == 1 && !r.effectful &&
                valtype(only(outs)) === Any && Meta.isexpr(r.source, :tuple, length(ins)) &&
                r.source.args == _recipe_source_names(readable)
            tuple_fields[canon_id(g, only(outs).id)] = ins
        end
        parts = _partial_split_parts(r; factors = true)
        if parts !== nothing
            # Asking the shared splitter for every leaf exposes every
            # boundary, retaining the same functions and error-policy twins.
            mapped = Recipe(r.id, ins, outs, r.op, r.cost, r.cse_key, r.effectful, r.source)
            expanded = Recipe[]
            leaves = Bool[isempty(n.kids) for n in parts.split.nodes]
            _partial_emit_split!(expanded, Dict{Int,Any}(), g, mapped, parts, leaves,
                                 () -> (serial[] += 1))
            for part in expanded
                q = _add_recipe!(g, part.inputs, part.outputs, part.op, part.cost,
                                 nothing, false, part.source)
                mapping === nothing || union!(cell_outputs, (v.id for v in q.outputs))
                record(q, first(part === last(expanded) ? r.outputs : part.outputs).name)
            end
        else
            q = _add_recipe!(g, ins, outs, r.op, r.cost, r.cse_key, r.effectful, r.source)
            mapping === nothing || union!(cell_outputs, (v.id for v in q.outputs))
            record(q, first(r.outputs).name)
        end
    end
    function record(r, name)
        length(r.outputs) == 1 || return
        argument = if r.op === Base.sum && length(r.inputs) == 1
            only(r.inputs)
        else
            analyzed = _cell_native(r; outlined = true)
            analyzed === nothing && return
            native, params, mod = analyzed
            _cell_sum_source(native) || return
            _native_callee_shadowed(native.args[1], params) && return
            _cell_binding(native.args[1], mod) === Base.sum || return
            input = findfirst(==(native.args[2]), params)
            input === nothing && return
            r.inputs[input]
        end
        push!(sums, (; name, value = only(r.outputs), argument))
    end
    mapping_graph = Ref{Graph}(g)
    for r in p.recipes
        if !flatten || !(r.op isa _AuthoredPlateCellOp)
            emit(r)
            continue
        end
        r.op.rows && throw(ArgumentError("cell factors require a single cell"))
        body = r.op.plate.kernel.plan
        atomic = _plate_atomic(r.op.plate)
        batched = [i for i in eachindex(body.have) if !(i in atomic)]
        domain_inputs = [known[canon_id(p.graph, r.inputs[j + 1].id)]
                         for j in batched if haskey(known, canon_id(p.graph, r.inputs[j + 1].id))]
        # No bound operand contributes no known axes. Live operands still
        # establish and validate the projection's broadcast domain below.
        data_axes = isempty(domain_inputs) ? () : Base.Broadcast.combine_axes(domain_inputs...)
        mapping = Dict{ValueId,Value}()
        for (i, v) in enumerate(body.have)
            mapping[canon_id(body.graph, v.id)] = if i in atomic
                r.inputs[i + 1]
            else
                # Project a scalar input through a cell with the complete
                # original broadcast domain, including absorbed axis checks.
                projected = filter(batched) do j
                    id = canon_id(p.graph, r.inputs[j + 1].id)
                    T = get(types, id, Any)
                    # Infer axes through row forms without evaluating a live
                    # value. An operand whose axes add nothing is not needed
                    # to project another operand; its own factor still checks
                    # it. This keeps row metadata independent of elementwise
                    # scale arrays, including on singleton data domains.
                    shape = data_shape(r.inputs[j + 1])
                    j == i || haskey(known, id) || !(T isa Type &&
                        (T <: Number || shape !== nothing &&
                         _plate_broadcast_shape((data_axes, shape)) == data_axes))
                end
                # An absorbed check may have acquired its only array axis
                # from an operand omitted above. Its axes are then already
                # checked against the retained data domain; restricting that
                # check to the remaining scalar would invent an axis-less
                # plate. Scalar-only omissions cannot discharge that check.
                retained_checks = Tuple[]
                for check in r.op.plate.axis_checks
                    implied = any(check) do j
                        shape = data_shape(r.inputs[j + 1])
                        !(j in projected) && shape !== nothing && !isempty(shape)
                    end
                    implied && continue
                    if !isempty(check) && !any(j -> j in projected, check)
                        push!(projected, first(check))
                    end
                    push!(retained_checks, check)
                end
                sort!(projected)
                small = Graph()
                roots = [value!(small, Symbol(:arg_, j), valtype(body.have[j])) for j in projected]
                scalar = prepare(small; have = roots, want = roots[findfirst(==(i), projected)])
                checks = Tuple(Tuple(findfirst(==(j), projected) for j in check if j in projected)
                               for check in retained_checks)
                plate = _authored_plate_op(scalar, (), checks)
                output = fresh(:input, valtype(v))
                _add_recipe!(g, (first(r.inputs), Tuple(r.inputs[j + 1] for j in projected)...),
                    (output,), _AuthoredPlateCellOp(plate, r.op.locality), r.cost,
                    nothing, false, nothing)
                output
            end
        end
        for q in body.recipes, v in q.outputs
            mapping[canon_id(body.graph, v.id)] = fresh(v.name, valtype(v))
        end
        mapping_graph[] = body.graph
        originals = r.op.plate.kernel.lowered_recipes
        aligned = length(originals) == length(body.recipes)
        for (j, q) in enumerate(body.recipes)
            # Composed recipes retain their original source argument names.
            # Use that metadata only when it still describes this operation;
            # a differently lowered body must never drop recipes or alias a
            # field based on another operation's argument ordering.
            original = aligned ? originals[j] : q
            readable = original.op === q.op && isequal(original.source, q.source) &&
                length(original.inputs) == length(q.inputs) &&
                length(original.outputs) == length(q.outputs) ? original : q
            emit(q, mapping, readable)
        end
        output = mapping[canon_id(body.graph, only(body.want).id)]
        _add_recipe!(g, (output,), r.outputs, identity, 0.0, nothing, false, output.name)
    end
    result = KernelSpec(g, ports, order, Symbol[v.name for v in p.have],
                        Symbol[v.name for v in p.want], nothing)
    result = _cell_factor_scalar_reads(result, cell_outputs; bound, locality)
    result = _cell_factor_shape_reads(result; bound)
    lost_rows = !isempty(cell_outputs) && _cell_factor_lost_rows(result, cell_outputs; bound)
    (; spec = result, sums, lost_rows)
end

# Whether flattening dropped the row demand of a cell's vector gather: a recipe
# of a cell (`cell_outputs`) reads a value computed outside it from live inputs
# at a concrete integer vector, `m = mu[rows[g]]` (also through a declared
# gather call). A cell query computes `mu` at the cell's rows; the flattened
# recipe reads all of it. Scalar reads are restored as identity cells
# (`_cell_factor_scalar_reads`), a gather of bound data reads no coordinate, and
# a Boolean mask selects by value, which a cell query reads whole as well.
function _cell_factor_lost_rows(spec::KernelSpec, cell_outputs; bound)
    p = plan(spec)
    g = p.graph
    argument_types = Any[haskey(bound, v.name) ? typeof(bound[v.name]) :
                         _cell_standin_type(valtype(v)) for v in p.have]
    types = _plan_value_types(p, argument_types) do r, inputs
        T = _checked_recipe_type!(_UninferredValue[], r.op, inputs, Symbol[])
        T === nothing ? map(valtype, r.outputs) : _recipe_output_types(r, T)
    end
    type_of(v) = get(types, canon_id(g, v.id), Any)
    cid(v) = canon_id(g, v.id)
    # Values of the cells themselves: their recipes' outputs and the cells'
    # projected inputs and restored reads (identity cells).
    local_ids = Set{ValueId}(canon_id(g, id) for id in cell_outputs)
    # Values computed from bound data alone.
    data = Set{ValueId}(cid(v) for v in p.have if haskey(bound, v.name))
    for r in p.recipes
        r.op isa _AuthoredPlateCellOp && !r.op.rows && union!(local_ids, (cid(v) for v in r.outputs))
        all(v -> cid(v) in data, r.inputs) && !r.effectful && union!(data, (cid(v) for v in r.outputs))
    end
    for r in p.recipes
        any(v -> v.id in cell_outputs, r.outputs) || continue
        source = _cell_vector_gather_source(r, type_of)
        source === nothing && continue
        id = cid(source)
        id in local_ids || id in data || return true
    end
    false
end

# The source `x` of a single-index gather `x[I]` or declared gather call `f(x, I)`
# (`_cell_readonly_gather_callee`) by a concrete array of integers, or `nothing`.
function _cell_vector_gather_source(r::Recipe, type_of)
    parts = _cell_gather_parts(r, type_of)
    parts === nothing || return first(parts)
    length(r.outputs) == 1 && !r.effectful || return nothing
    analyzed = _cell_native(r; outlined = true)
    analyzed === nothing && return nothing
    native, params, mod = analyzed
    Meta.isexpr(native, :call, 3) && !_native_callee_shadowed(native.args[1], params) &&
        _cell_readonly_gather_callee(_cell_binding(native.args[1], mod)) || return nothing
    a = findfirst(==(native.args[2]), params)
    i = findfirst(==(native.args[3]), params)
    (a === nothing || i === nothing) && return nothing
    J = type_of(r.inputs[i])
    J isa Type && isconcretetype(J) && J <: AbstractArray{<:Integer} &&
        !(J <: AbstractArray{Bool}) || return nothing
    r.inputs[a]
end

# The public inspection kernel has the full dependency graph, while execution
# uses the cut residual. Reconnect only the selected prefix recipes. Locality
# here is descriptive; strict locality is checked on the executable residual.
function _cell_factor_full_spec(spec::KernelSpec, prefix::Plan)
    old = spec.graph
    g = Graph(copy(old.values), Recipe[], Dict{ValueId,Vector{Int}}(),
              copy(old.aliases), old.version, nothing, copy(old.checks))
    assigned = Set{ValueId}()
    for r in Iterators.flatten((prefix.recipes, old.recipes))
        all(v -> canon_id(g, v.id) in assigned, r.outputs) && continue
        op = r.op
        if op isa _AuthoredPlateCellOp
            op = _AuthoredPlateCellOp(op.plate, :ignore, op.rows,
                op.partitioned, op.plan, op.plan_constant)
        end
        _add_recipe!(g, r.inputs, r.outputs, op, r.cost, r.cse_key, r.effectful, r.source)
        union!(assigned, _operand_ids(g, r.outputs))
    end
    ports, order = copy(spec.ports), copy(spec.port_order)
    for v in prefix.have
        ports[v.name] = v
        v.name in order || push!(order, v.name)
    end
    frontier = Set(v.name for v in prefix.want)
    have = Symbol[n for n in spec.have_names if n ∉ frontier]
    for v in prefix.have
        v.name in have || push!(have, v.name)
    end
    KernelSpec(g, ports, order, have, copy(spec.want_names), nothing)
end

# Flattening a plate leaves scalar reads of shared arrays as ordinary recipes.
# Recover their row demand after splitting: otherwise a direct `eta[index]`
# next to a sum materializes all of eta, even when the sum is an independent
# input to the outer factor. Use the same identity cell as a summand, so value
# lowering, footprints and AD all follow the selected row. Type inference
# distinguishes a scalar vector read from a gathered vector or matrix slice.
function _cell_factor_scalar_reads(spec::KernelSpec, cell_outputs; bound, locality)
    p = plan(spec)
    argument_types = Any[haskey(bound, v.name) ? typeof(bound[v.name]) :
                         _cell_standin_type(valtype(v)) for v in p.have]
    # A cell's index port may be untyped (linear or Cartesian). Its result
    # type comes from the scalar body, independently of that index type.
    types = _plan_value_types(p, argument_types) do r, inputs
        T = _checked_recipe_type!(_UninferredValue[], r.op, inputs, Symbol[])
        T === nothing ? map(valtype, r.outputs) : _recipe_output_types(r, T)
    end
    old = spec.graph
    g = Graph(copy(old.values), Recipe[], Dict{ValueId,Vector{Int}}(),
              copy(old.aliases), old.version, nothing, copy(old.checks))
    cellvalues = Set{ValueId}()
    for r in p.recipes
        inputs, op = r.inputs, r.op
        # Top-level recipes retain their original context. Only reads
        # exposed by flattening a cell need their lost row demand restored.
        analyzed = any(v -> v.id in cell_outputs, r.outputs) ?
            _cell_native(r; outlined = true) : nothing
        if length(r.outputs) == 1 && !r.effectful && analyzed !== nothing
            read = _cell_scalar_index(analyzed..., r.inputs,
                v -> get(types, canon_id(old, v.id), Any))
            # One cell's value (`row = air[traj]`, itself such a read) has no
            # rows to demand: an index into it (`row[hour]`) reads that value.
            read !== nothing && canon_id(old, read.array.id) in cellvalues && (read = nothing)
            if read !== nothing
                i = read.index
                if !(i isa Value)
                    i = value!(g, Symbol(only(r.outputs).name, :_index), read.type)
                    _add_recipe!(g, (), (i,), _BoundConstant(read.index), 0.0, nothing,
                                 false, read.index)
                end
                array = read.array
                if !isempty(read.tail)
                    array = value!(g, Symbol(only(r.outputs).name, :_column), Any)
                    _add_recipe!(g, (read.array,), (array,), _CellColumnRead(read.tail),
                                 r.cost, nothing, false, nothing)
                end
                inputs, op = (i, array), _cell_index_op(locality)
            end
        end
        _add_recipe!(g, inputs, r.outputs, op, r.cost, r.cse_key, r.effectful, r.source)
        op isa _AuthoredPlateCellOp && !op.rows &&
            union!(cellvalues, _operand_ids(old, r.outputs))
    end
    KernelSpec(g, copy(spec.ports), copy(spec.port_order), copy(spec.have_names),
               copy(spec.want_names), nothing)
end

# A shape read of a gather, `length(x[I])` or `size(x[I])`, needs only the index:
# indexing an array by an array of integers gives one entry per index, in the
# index's shape. Such a read reads `I` instead. A factor term reads its rows of a
# cell, but a shape read of a gather is a whole read, so every term computed the
# cell's whole gather: an observed scan bounded by `length(time)` with
# `time = t[rows[g]]` gathered the series' times in every term, O(n) per term
# and O(n²) per cell (snag per-entry-scan-t-6139072c). For a gather of a
# parameter-dependent array (`length(mu[rows[g]])`) the read no longer reads
# parameters either, so the row labels it bounds are data and the sum keeps its
# terms (todo `0cyznoy`). Values are unchanged. A read made this way checks no
# index: as wherever a factor reads a gather at its rows, the readers of its
# entries check the indices they read.
const _CELL_GATHER_SHAPE_CALLS = (Base.length, Base.size)

# The index `I` of a single-index gather `x[I]` of an array by a concrete array of
# integers (not Booleans, which select by mask), or `nothing`.
function _cell_gather_index(r::Recipe, type_of)
    parts = _cell_gather_parts(r, type_of)
    parts === nothing ? nothing : last(parts)
end

# `(x, I)` of such a gather `x[I]`, or `nothing`.
function _cell_gather_parts(r::Recipe, type_of)
    length(r.outputs) == 1 && !r.effectful || return nothing
    if r.op === Base.getindex && length(r.inputs) == 2
        x, I = r.inputs
    else
        analyzed = _cell_native(r; outlined = true)
        analyzed === nothing && return nothing
        native, params, mod = analyzed
        if Meta.isexpr(native, :call, 3) && !_native_callee_shadowed(native.args[1], params) &&
                _cell_binding(native.args[1], mod) === Base.getindex
            native = Expr(:ref, native.args[2:end]...)
        end
        Meta.isexpr(native, :ref, 2) || return nothing
        a = findfirst(==(native.args[1]), params)
        i = findfirst(==(native.args[2]), params)
        (a === nothing || i === nothing) && return nothing
        x, I = r.inputs[a], r.inputs[i]
    end
    X, J = type_of(x), type_of(I)
    X isa Type && X <: AbstractArray && J isa Type && isconcretetype(J) &&
        J <: AbstractArray{<:Integer} && !(J <: AbstractArray{Bool}) || return nothing
    (x, I)
end

# Whether recipe `r` computes `length` or `size` of its one input.
function _cell_shape_call(r::Recipe)
    length(r.inputs) == 1 && length(r.outputs) == 1 && !r.effectful || return false
    any(f -> r.op === f, _CELL_GATHER_SHAPE_CALLS) && return true
    analyzed = _cell_native(r; outlined = true)
    analyzed === nothing && return false
    native, params, mod = analyzed
    Meta.isexpr(native, :call, 2) && native.args[2] == only(params) &&
        !_native_callee_shadowed(native.args[1], params) || return false
    callee = _cell_binding(native.args[1], mod)
    any(f -> callee === f, _CELL_GATHER_SHAPE_CALLS)
end

function _cell_factor_shape_reads(spec::KernelSpec; bound)
    p = plan(spec)
    argument_types = Any[haskey(bound, v.name) ? typeof(bound[v.name]) :
                         _cell_standin_type(valtype(v)) for v in p.have]
    types = _plan_value_types(p, argument_types) do r, inputs
        T = _checked_recipe_type!(_UninferredValue[], r.op, inputs, Symbol[])
        T === nothing ? map(valtype, r.outputs) : _recipe_output_types(r, T)
    end
    old = spec.graph
    type_of(v) = get(types, canon_id(old, v.id), Any)
    indices = Dict{ValueId,Value}()
    for r in p.recipes
        I = _cell_gather_index(r, type_of)
        I === nothing || (indices[canon_id(old, only(r.outputs).id)] = I)
    end
    isempty(indices) && return spec
    reads = Set(r.id for r in p.recipes if _cell_shape_call(r) &&
                haskey(indices, canon_id(old, only(r.inputs).id)))
    isempty(reads) && return spec
    g = Graph(copy(old.values), Recipe[], Dict{ValueId,Vector{Int}}(),
              copy(old.aliases), old.version, nothing, copy(old.checks))
    for r in p.recipes
        inputs = r.id in reads ? (indices[canon_id(old, only(r.inputs).id)],) : r.inputs
        _add_recipe!(g, inputs, r.outputs, r.op, r.cost, r.cse_key, r.effectful, r.source)
    end
    KernelSpec(g, copy(spec.ports), copy(spec.port_order), copy(spec.have_names),
               copy(spec.want_names), nothing)
end

function _copy_cell_factor_spec(spec::KernelSpec; omit = Set{ValueId}())
    old = spec.graph
    g = Graph(copy(old.values), Recipe[], Dict{ValueId,Vector{Int}}(),
              copy(old.aliases), old.version, nothing, copy(old.checks))
    for r in old.recipes
        any(v -> v.id in omit, r.outputs) && continue
        _add_recipe!(g, r.inputs, r.outputs, r.op, r.cost, r.cse_key, r.effectful, r.source)
    end
    KernelSpec(g, copy(spec.ports), copy(spec.port_order), copy(spec.have_names),
               copy(spec.want_names), nothing)
end

# The first gather reached from the term supplies its row labels. Several
# operands may gather different arrays: their positions correspond by the
# authored broadcast, and the term query retains every operand. A row of
# `vcat(a, b, ...)` is a row of exactly one operand, so its labels are each
# operand's labels in operand order (an observed `@scan`'s seeds and steps,
# say); they are computed by a recipe added to the graph.
function _cell_factor_rows(spec::KernelSpec, argument::Value; bound = NamedTuple())
    g = spec.graph
    # Split recipes can introduce internal values that are not named ports.
    p = plan(g; have = [spec[n] for n in spec.have_names], want = [argument])
    known = IdDict{Recipe,Any}()
    argument_types = Any[haskey(bound, v.name) ? typeof(bound[v.name]) : valtype(v)
                         for v in p.have]
    types = _cell_value_types(p; argument_types, known)
    function walk(v, seen)
        id = canon_id(g, v.id)
        id in seen && return nothing
        push!(seen, id)
        ids = producers_of(g, id)
        length(ids) == 1 || return nothing
        r = g.recipes[only(ids)]
        form = get(known, r, nothing)
        form === nothing && return nothing
        index = findfirst(==(:index), form.roles)
        if index !== nothing
            # A position known not to be an array selects one element (a
            # cell's own array, say), not rows. That element's entries are
            # labelled by no gather here, so the sum stays in the outer.
            I = get(types, canon_id(g, r.inputs[index].id), Any)
            I isa Type && I !== Any && !(I <: AbstractArray) && return nothing
            # A Boolean mask selects entries, it does not label them: its
            # length is the source's, not the sum's, so its entries are no
            # term positions. The sum stays in the outer.
            I isa Type && I <: AbstractArray{Bool} && return nothing
            return r.inputs[index]
        end
        if form.kind === :vcat
            # A number operand has no labels: the sum stays in the outer.
            labels = Value[]
            for part in form.parts
                part isa _CellInputLiteral || return nothing
                rows = walk(r.inputs[part.input], Set{ValueId}(seen))
                rows === nothing && return nothing
                push!(labels, rows)
            end
            rows = value!(g, Symbol(:_rk_factor_rows_, id), Any)
            add!(g, Tuple(labels) => rows, _cell_factor_vcat_rows)
            return rows
        end
        for (i, input) in enumerate(r.inputs)
            _cell_row_role(form.roles[i]) || continue
            rows = walk(input, seen)
            rows === nothing || return rows
        end
        nothing
    end
    walk(argument, Set{ValueId}())
end

_cell_factor_vcat_rows(labels...) = vcat(labels...)

# Whether `value` or anything its producers read, transitively, is in `others`.
function _cell_factor_reads(spec::KernelSpec, value::Value, others)
    g = spec.graph
    seen = Set{ValueId}()
    stack = ValueId[canon_id(g, value.id)]
    while !isempty(stack)
        id = pop!(stack)
        id in seen && continue
        push!(seen, id)
        id in others && return true
        for k in producers_of(g, id), v in g.recipes[k].inputs
            push!(stack, canon_id(g, v.id))
        end
    end
    false
end

# A sum whose summands read another sum (`dose = sum(...)`, then a density total
# over `dose .* f.(t)`) is not a separate factor. As one, each of its terms would
# recompute the inner sum, so a cell's terms would cost the product of the two
# lengths and each would read all of the inner sum's coordinates. It stays in the
# outer factor instead, where the inner sum is one input: `(innermost, enclosing)`.
function _cell_factor_nesting(spec::KernelSpec, sums)
    g = spec.graph
    values = Set(canon_id(g, s.value.id) for s in sums)
    enclosing(s) = _cell_factor_reads(spec, s.argument,
                                      setdiff(values, (canon_id(g, s.value.id),)))
    filter(!enclosing, sums), filter(enclosing, sums)
end

# One sum read from the outer factor's sum vector. The port holds `Float64`s, so
# the read is a number to the row analysis (`0.01 * dose .* f.(t)` has no rows to
# ask `dose` for), which inference cannot see through an abstract vector's `getindex`.
struct _CellFactorSumRead
    position::Int
end
(r::_CellFactorSumRead)(sums::AbstractVector{Float64}) = sums[r.position]::Float64

_cell_factor_positions(rows) = collect(eachindex(rows))

# Compute a sum left in the outer factor over its own rows, as a partition of the
# identity cell over its operand, so the locality rule covers its reads and a
# gather in it computes its source at those rows, as a summand does. A partition
# holds the sum of its cells, so the value is the authored sum.
function _cell_factor_sum_cell!(spec::KernelSpec, s, locality)
    g = spec.graph
    # An internal value: authored sums can share a name, and no port reads it.
    positions = value!(g, Symbol(:_rk_factor_positions_, canon_id(g, s.value.id)), Vector{Int})
    add!(g, (s.positions,) => positions, _cell_factor_positions)
    index = _cell_index_op(locality)
    _add_recipe!(g, (positions, s.argument), (s.value,),
        _AuthoredPlateCellOp(index.plate, locality, true), 1.0, nothing, false,
        Expr(:call, :sum, s.argument.name))
    nothing
end

# Make one term an ordinary identity cell over the reduction's operand. Row
# demand then propagates through its elementwise recipes and gathers.
function _cell_factor_term!(spec::KernelSpec, argument::Value, index::Value, locality)
    output = value!(spec.graph, Symbol(argument.name, :_term), Any)
    spec.ports[output.name] = output
    push!(spec.port_order, output.name)
    _add_recipe!(spec.graph, (index, argument), (output,),
        _cell_index_op(locality), 1.0, nothing, false, nothing)
    output
end
