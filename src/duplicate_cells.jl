# Duplicate cells of a summed plate over bound data (snag
# `summed-plates-ov-67f319ae`).
#
# Rows of a pure plate can share the work of its summed cell when every
# row-dependent operand has the same value and derivatives. At binding,
# partition rows by the bound columns the cell reads, its gather indices,
# and the source columns of its pointwise producers. Untyped live scalars
# are shared when the preparation exemplars prove their type. Include
# every gather index even when the cell ignores its value: the original
# gather still checks bounds. Unread bound columns only set the row count.
#
# A weighted plate uses the first row of each group and multiplies the cell
# by its multiplicity. If the complete rows differ but gather keys repeat,
# arrange the plate's private columns in stable group order and share each
# selected gather read across that run. Already contiguous rows keep their
# order. Both reductions preserve the original values up to summation
# roundoff. Pointwise readers elsewhere retain their original binding.
#
# Row counts, representative rows and run boundaries are bound constants.
# Bindings can share compiled code across lengths, multiplicities and row
# orders when they choose the same operations and operand types.
#
# Weighting adds a multiply and a count load per retained cell. In the
# family-C row loops the weighted squared residual won at two rows per group;
# log/exp cells already cost several times the weighting overhead. Charge one
# unit per retained cell and credit each eliminated cell's planned recipe cost.
_cell_weight_pays(n, groups, cell::Plan) =
    groups > 0 && (n - groups) * max(1.0, cell.cost) >= groups

# The exemplar types `prepare` received for the plan's remaining HAVE ports,
# while it applies the bound pre-pass (`_prepare_plan_body`). The lowering
# types plate operands from the same exemplars (`_plate_inferred_input_types`);
# here they prove a live operand a number before the plate is grouped. A nested
# preparation without exemplars clears them.
const _PARTIAL_EXEMPLARS = :ReactiveKernels_partial_exemplar_types
_partial_exemplar_types() = get(task_local_storage(), _PARTIAL_EXEMPLARS, nothing)
_with_partial_exemplars(f, exemplars) = task_local_storage(f, _PARTIAL_EXEMPLARS,
    exemplars isa Tuple ? map(typeof, exemplars) : nothing)

_cell_group_column(@nospecialize(data)) = data isa AbstractVector && !Base.has_offset_axes(data)
# A cell may distinguish two separately allocated equal vectors. Numeric
# row arrays can use content keys when every use reads only dimensions or
# indexed numeric elements. Compare elements with === to retain signed zero
# and NaN payloads, which a downstream scalar operation can observe.
struct _BoundArrayContents{A}
    data::A
end
function Base.isequal(a::_BoundArrayContents, b::_BoundArrayContents)
    x, y = a.data, b.data
    typeof(x) === typeof(y) && size(x) == size(y) && all(i -> x[i] === y[i], eachindex(x))
end
Base.hash(k::_BoundArrayContents, h::UInt) = hash((typeof(k.data), k.data), h)

function _cell_contents_expression(x, name, params, names, mod, ctx)
    x isa Symbol && return !(x in name)
    x isa Expr || return true
    x.head in (:inert, :quote) && return true
    if x.head === :ref && first(x.args) in name
        return all(x.args[2:end]) do index
            T = _bound_shape_expr_type(index, names, mod, ctx)
            T !== Union{} && T <: Base.BitInteger &&
                _cell_contents_expression(index, name, params, names, mod, ctx)
        end
    end
    if Meta.isexpr(x, :call, 2) && x.args[2] in name && !_native_callee_shadowed(x.args[1], params)
        f = _cell_binding(x.args[1], mod)
        any(op -> f === op, (Base.length, Base.size, Base.axes)) && return true
    end
    all(a -> _cell_contents_expression(a, name, params, names, mod, ctx), x.args)
end

function _cell_contents_only(p::Plan, port, types)
    id = canon_id(p.graph, p.have[port].id)
    any(v -> canon_id(p.graph, v.id) == id, p.want) && return false
    ctx = _bound_shape_context(p, types)
    for r in p.recipes, j in eachindex(r.inputs)
        canon_id(p.graph, r.inputs[j].id) == id || continue
        if r.op isa _AuthoredPlateOp
            atomic = _plate_atomic(r.op)
            j in atomic || continue # the inner cell sees individual numbers
            child = _plate_cell_kernel(r.op).plan
            below = Dict{ValueId,Any}()
            for (k, v) in enumerate(r.inputs)
                T = _bound_shape_type(ctx, v)
                below[canon_id(child.graph, child.have[k].id)] =
                    k in atomic || !(T <: AbstractArray) ? T : eltype(T)
            end
            _cell_contents_only(child, j, below) || return false
        else
            length(r.inputs) == 1 && any(op -> r.op === op, (Base.length, Base.size, Base.axes)) && continue
            body = _cell_native(r; outlined = true, branches = true)
            body === nothing && return false
            native, params, mod = body
            name = params[j]
            aliases = (name, Symbol("##", name))
            _cell_contents_expression(native, aliases, params, Dict(zip(params, r.inputs)),
                                      mod, ctx) || return false
        end
    end
    true
end
function _cell_content_key(column, p, port)
    T = eltype(column)
    isconcretetype(T) && T <: Array{<:_PartialPlateScalar} &&
        _cell_contents_only(p, port, Dict(canon_id(p.graph, p.have[port].id) => T))
end
_bound_array_contents(x) = _BoundArrayContents(x)
function _cell_group_lanes(values::Tuple, indices::Tuple = (), contents::Tuple = ())
    # Gather coordinates compare numerically, and only proven content reads
    # may compare arrays by their elements. Column roles are structural.
    columns = (indices..., values..., contents...)
    projections = (map(_ -> identity, indices)..., map(_bound_value_projection, values)...,
                   map(_ -> _bound_array_contents, contents)...)
    groups = _bound_row_groups(columns, projections)
    groups.lanes, groups.counts
end

# The weighted cell's last step: the row count times the cell's value.
@inline _cell_multiplicity_weighted(count, value) = count * value

# The plate's cell with one more operand, the row count, returning the count
# times the cell's value. Its other operands and their positions are unchanged.
Base.@nospecializeinfer function _cell_group_kernel(@nospecialize(op::_AuthoredPlateOp))
    cell = _plate_cell_kernel(op)
    inner = cell.plan::Plan
    readable = _dict_from(Dict{Int,Any}, (r.id => source for (r, source) in
                          zip(inner.recipes, cell.lowered_recipes)))
    ig = inner.graph
    ig = Graph(copy(ig.values), copy(ig.recipes), copy(ig.producers),
               copy(ig.aliases), ig.version, nothing, copy(ig.checks))
    value = only(inner.want)
    count = value!(ig, :cell_multiplicity, Int)
    weighted = value!(ig, Symbol(value.name, :_weighted), valtype(value))
    id = minimum((r.id for r in inner.recipes); init = 0) - 1
    step = Recipe(id, (count, value), (weighted,), _cell_multiplicity_weighted,
                  0.0, nothing, false, Expr(:call, :*, count.name, value.name))
    readable[id] = step
    recipes = Recipe[inner.recipes..., step]
    template = Plan(ig, inner.have, inner.want, inner.recipes, inner.producer,
                    inner.cost, inner.candidates)
    cell_plan = _partial_subplan(template, Value[inner.have..., count],
                                 Value[weighted], recipes)
    kernel = _prepare(cell_plan, _lower_with_ops(cell_plan; inline_embedded = false)...)
    kernel = _prepared_kernel(kernel.f, kernel.constants, kernel.callables,
        kernel.inputs, kernel.outputs, kernel.plan, kernel.ast,
        Tuple(readable[r.id] for r in recipes))
    _AuthoredPlateOp{typeof(kernel),typeof(op).parameters[2]}(kernel, op.axis_checks)
end

# Whether recipe `r` gathers a live array through its second input: the plain
# read-only gather or its index-run form (`index_runs.jl`).
_cell_group_gather(r::Recipe) = length(r.outputs) == 1 &&
    (r.op === _readonly_gather_runs ? length(r.inputs) == 3 :
     _index_run_gather(r.op) && length(r.inputs) == 2)

# Reuse a private gather and its existing metadata slot if all its row
# operands belong to this reduction. Changing only the binding keeps exactly
# the original loop on already arranged data. Shared operands use the general
# rewrite below, which arranges a separate copy for this reduction.
function _cell_private_layout!(g, recipe, columns, gathers, sources, known, recipes, pending, want, schedule)
    isempty(sources.steps) && length(schedule.positions) == length(gathers) || return nothing
    first_gather = last(first(gathers))
    first_gather.op === _readonly_gather_runs || return nothing
    metadata = canon_id(g, first_gather.inputs[3].id)
    all(q.op === _readonly_gather_runs && canon_id(g, q.inputs[3].id) == metadata
        for (_, q) in gathers) || return nothing
    cid(v) = canon_id(g, v.id)
    bound = Set(cid(recipe.inputs[i]) for (i, _) in columns)
    union!(bound, (cid(q.inputs[2]) for (_, q) in gathers))
    push!(bound, metadata)
    private = union(bound, (cid(only(q.outputs)) for (_, q) in gathers))
    any(v -> cid(v) in private, want) && return nothing
    any(cid(q.inputs[1]) in private for (_, q) in gathers) && return nothing
    admissible = [first.(columns); first.(gathers)]
    any(i -> !(i in admissible) && cid(recipe.inputs[i]) in private,
        eachindex(recipe.inputs)) && return nothing
    readers = Set(q.id for (_, q) in gathers)
    for rs in (recipes, pending), r in rs
        r.id in readers || !any(v -> cid(v) in private, r.inputs) || return nothing
    end
    slots = [j for (j, r) in enumerate(recipes) if r.op isa _BoundConstant &&
             length(r.outputs) == 1 && cid(only(r.outputs)) in bound]
    length(slots) == length(bound) || return nothing
    groups = schedule.groups
    values = map(slots) do j
        r = recipes[j]
        cid(only(r.outputs)) == metadata && return _index_run_data(
            groups.starts, groups.starts .+ groups.counts .- 1, sum(groups.counts))
        data = r.op.value
        isempty(groups.order) ? data : data[groups.order]
    end
    all(typeof(value) === typeof(recipes[j].op.value) for (j,value) in zip(slots,values)) ||
        return nothing
    for (j, value) in zip(slots, values)
        r = recipes[j]
        recipes[j] = Recipe(r.id, r.inputs, r.outputs, _BoundConstant(value), r.cost,
                            r.cse_key, r.effectful, r.source)
        known[cid(only(r.outputs))] = value
    end
    (; expansion = (recipe,), key = (:private_gather_order, recipe.id, metadata), weighted = false)
end

# Compare the savings from hoisting each gather, including gathers that
# share a map. A refinement (crossed keys) earns another shared read but
# also splits groups. All other gathers keep reading one index per row.
function _cell_gather_schedule(gathers, index_data, n, shared = 0)
    isempty(gathers) && return nothing
    by_map = Dict{ValueId,Vector{Int}}()
    maps = unique(q.inputs[2].id for (_, q) in gathers)
    columns = Dict(q.inputs[2].id => index_data(q) for (_, q) in gathers)
    for (index, q) in gathers
        push!(get!(Vector{Int}, by_map, q.inputs[2].id), index)
    end
    chosen = ValueId[]
    positions = Int[]
    best = nothing
    gain = typemin(Int)
    while length(chosen) < length(maps)
        candidate = nothing
        next_gain = gain
        for id in maps
            id in chosen && continue
            keys = (map(i -> columns[i], chosen)..., columns[id])
            groups = _bound_row_groups(keys)
            score = _index_run_gain(n, length(groups.lanes), length(positions) + length(by_map[id]), shared)
            score > next_gain || continue
            next_gain, candidate = score, (id, groups)
        end
        candidate === nothing && break
        id, best = candidate
        push!(chosen, id)
        append!(positions, by_map[id])
        gain = next_gain
    end
    gain >= 0 ? (; groups = best, positions = Tuple(sort!(positions))) : nothing
end

# Infer shared scalar operands from the preparation's exemplar types.
function _cell_group_types(g::Graph, have::Vector{Value}, recipes::Vector{Recipe}, recipe::Recipe)
    exemplars = _partial_exemplar_types()
    exemplars !== nothing && length(exemplars) == length(have) || return Dict{ValueId,Any}()
    selected = Recipe[recipes..., recipe]
    p = Plan(g, have, Value[], selected, Dict{ValueId,Recipe}(), 0.0, selected)
    _plate_inferred_input_types(p; exemplar_types = exemplars)
end

# A dotted call may dispatch to an overload that acts on an entire array.
# Base's ordinary lazy constructor (including its style dispatch) keeps
# each row dependent only on the corresponding input rows.
function _cell_lazy_broadcast(f, types)
    BC = Base.Broadcast
    all(T -> isconcretetype(T) && T <: Union{_PartialPlateScalar,Vector,BC.Broadcasted}, types) ||
        return Any
    fn = BC.broadcasted
    refs = map(_ -> Vector{Float64}, types)
    hasmethod(fn, Tuple{typeof(f), types...}) || return Any
    which(fn, (typeof(f), types...)) === which(fn, (typeof(identity), refs...)) || return Any
    T = Base.promote_op(fn, typeof(f), types...)
    isconcretetype(T) && T <: BC.Broadcasted{<:BC.DefaultArrayStyle} || return Any
    style = T.parameters[1]
    hasmethod(fn, Tuple{style, typeof(f), types...}) || return Any
    which(fn, (style, typeof(f), types...)) ===
        which(fn, (style, typeof(identity), refs...)) ? T : Any
end

# Some ordinary array calls are themselves broadcasts (for example, Base's
# negation of an array). Recognize the selected method's single broadcast,
# using the actual dense operand type. A specialized whole-array overload
# with different semantics keeps its original rows.
function _cell_broadcast_wrapper(f, T)
    f isa Function && !(f isa Core.Builtin) && T <: Vector && hasmethod(f, Tuple{T}) || return false
    method = which(f, (T,))
    !isdefined(method, :generator) && isdefined(method, :source) && method.source !== nothing || return false
    code = Base.uncompressed_ast(method).code
    length(code) == 2 || return false
    call, ret = code
    Meta.isexpr(call, :call, 3) && call.args[1] === GlobalRef(Base, :broadcast_preserving_zero_d) &&
        call.args[2] isa GlobalRef && call.args[3] === Core.SlotNumber(2) &&
        ret isa Core.ReturnNode && ret.val === Core.SSAValue(1) || return false
    op = call.args[2]
    isconst(op.mod, op.name) && _cell_lazy_broadcast(getglobal(op.mod, op.name), (T,)) !== Any
end

# A typed broadcast tree can contain such an array call inside a dotted
# operand. Only the row inputs are replaced; execution keeps the original
# recipe, with the same method dispatch. A constant scalar expression (such
# as sqrt(2)) contributes no row coordinate.
function _cell_group_broadcast_inputs(r, ctx)
    source = _cell_native(r)
    source === nothing && return nothing
    native, params, mod = source
    leaves = Int[]
    function infer(ex)
        if ex isa Symbol
            i = findfirst(==(ex), params)
            if i !== nothing
                push!(leaves, i)
                v = r.inputs[i]
                T = get(ctx.types, canon_id(ctx.g, v.id), Any)
                return isconcretetype(T) ? T : _bound_shape_type(ctx, v)
            end
        end
        if _cell_materialize(ex)
            T = infer(ex.args[2])
            return T === Any ? Any : Base.promote_op(Base.materialize, T)
        end
        if _cell_broadcasted(ex)
            f = _cell_binding(ex.args[2], mod)
            f isa Function && !_native_callee_shadowed(ex.args[2], params) || return Any
            return _cell_lazy_broadcast(f, map(infer, ex.args[3:end]))
        end
        t = _cell_constant_number(ex, params, mod)
        t === nothing || return t
        Meta.isexpr(ex, :call, 2) && !_native_callee_shadowed(ex.args[1], params) || return Any
        f = _cell_binding(ex.args[1], mod)
        T = infer(ex.args[2])
        isconcretetype(T) && _cell_broadcast_wrapper(f, T) ? Base.promote_op(f, T) : Any
    end
    T = infer(native)
    isconcretetype(T) && T <: Vector && !isempty(leaves) ? unique!(leaves) : nothing
end

# A row computed pointwise from bound columns and shared values has the same
# value and partials whenever its source rows agree. Keep the producer as a
# separate recipe, evaluated over the compact columns. Whole-array readers
# elsewhere still consume the original recipe and binding.
function _cell_group_sources(g, have, recipes, recipe, positions, known)
    leaves = Value[]
    steps = Pair{Recipe,Vector{Int}}[]
    roots = Int[]
    isempty(positions) && return (; leaves, steps, roots)
    types = _cell_group_types(g, have, recipes, recipe)
    producer = Dict(canon_id(g, v.id) => r for r in recipes for v in r.outputs)
    ctx = (; g, types, producers = producer)
    memo = Dict{ValueId,Bool}()
    # true: compact this row source; false: pass the shared scalar unchanged;
    # nothing: the row's dependence on the model position is unproven.
    function trace(v)
        id = canon_id(g, v.id)
        haskey(memo, id) && return memo[id]
        T = get(types, id, valtype(v))
        T isa Type && T !== Union{} && T <: Number && return false
        if haskey(known, id)
            data = known[id]
            data isa Number && return false
            # Rebinding a broadcast must preserve its operands' dispatch.
            data isa Vector || return nothing
            length(data) == 1 && return false
            push!(leaves, v)
        else
            r = get(producer, id, nothing)
            (r === nothing || r.effectful || length(r.outputs) != 1) && return nothing
            batched = if r.op isa _AuthoredPlateOp
                any(q -> q.effectful, _plate_cell_kernel(r.op).plan.recipes) && return nothing
                [j for j in eachindex(r.inputs) if !(j in _plate_atomic(r.op))]
            else
                if r.source isa Symbol && _cell_identity_form(r) !== nothing
                    [1]
                else
                    used = _cell_group_broadcast_inputs(r, ctx)
                    used === nothing && return nothing
                    used
                end
            end
            changed = Int[]
            for j in batched
                result = trace(r.inputs[j])
                result === nothing && return nothing
                result && push!(changed, j)
            end
            isempty(changed) && return nothing
            push!(steps, r => changed)
        end
        memo[id] = true
    end
    for i in positions
        result = trace(recipe.inputs[i])
        result === nothing && return nothing
        result && push!(roots, i)
    end
    (; leaves, steps, roots)
end

# Drop the recipes of `recipes` that produce one of `stale` and that nothing
# reads any longer (no recipe, `readers` or WANT), and then what only they
# read: the gathers and bound vectors a grouped plate replaced, and their
# index-run metadata.
function _cell_group_drop_unread!(g::Graph, recipes::Vector{Recipe}, readers,
                                  want, stale::Set{ValueId})
    while true
        read = Set{ValueId}(canon_id(g, w.id) for w in want)
        for rs in (recipes, readers), r in rs, v in r.inputs
            push!(read, canon_id(g, v.id))
        end
        at = findfirst(recipes) do r
            !r.effectful && all(r.outputs) do v
                cid = canon_id(g, v.id)
                cid in stale && !(cid in read)
            end
        end
        at === nothing && return recipes
        foreach(v -> push!(stale, canon_id(g, v.id)), recipes[at].inputs)
        deleteat!(recipes, at)
    end
end

_cell_group_recipe(g, have, recipe, known, op, recipes, pending, want, fresh, rewrites) =
    nothing
# Like the passes beside it, this consumes the operation metadata dynamically.
Base.@nospecializeinfer function _cell_group_recipe(
        g, have::Vector{Value}, recipe::Recipe, known, @nospecialize(op::_AuthoredPlateOp),
        recipes::Vector{Recipe}, pending::Vector{Recipe}, want, fresh, rewrites)
    _simplify() || return nothing
    length(recipe.outputs) == 1 || return nothing
    recipe.effectful && return nothing
    atomic_inputs = typeof(op).parameters[2]
    inner = _plate_cell_kernel(op).plan::Plan
    length(inner.have) == length(recipe.inputs) || return nothing
    length(inner.want) == 1 || return nothing
    _plate_cell_ops_length(op) == length(inner.recipes) || return nothing
    any(r -> r.effectful, inner.recipes) && return nothing

    # Only the plate's total reads its cells.
    pointwise = only(recipe.outputs)
    pid = canon_id(g, pointwise.id)
    any(w -> canon_id(g, w.id) == pid, want) && return nothing
    consumers = [r for r in pending if any(v -> canon_id(g, v.id) == pid, r.inputs)]
    _partition_sum_consumer(consumers) === nothing && return nothing

    # Collect bound columns and gather indices. Trace remaining live operands
    # to shared scalars or row-wise producers over bound columns.
    columns = Pair{Int,Any}[]      # operand position => bound vector
    gathers = Pair{Int,Recipe}[]   # operand position => its gather recipe
    shared = Int[]                 # live operands to prove numbers
    for index in eachindex(recipe.inputs)
        index in atomic_inputs && continue
        outer = recipe.inputs[index]
        cid = canon_id(g, outer.id)
        if haskey(known, cid)
            data = known[cid]
            data isa Number && continue
            _cell_group_column(data) || return nothing
            push!(columns, index => data)
            continue
        end
        valtype(outer) <: Number && continue
        at = findlast(q -> any(v -> canon_id(g, v.id) == cid, q.outputs), recipes)
        if at !== nothing && _cell_group_gather(recipes[at])
            q = recipes[at]
            indices = get(known, canon_id(g, q.inputs[2].id), nothing)
            if indices isa AbstractVector{<:Integer} && !(eltype(indices) <: Bool) && _cell_group_column(indices)
                push!(gathers, index => q)
                continue
            end
        end
        push!(shared, index)
    end
    sources = _cell_group_sources(g, have, recipes, recipe, shared, known)
    sources === nothing && return nothing
    isempty(gathers) && isempty(columns) && isempty(sources.leaves) && return nothing
    index_data(q) = known[canon_id(g, q.inputs[2].id)]
    bound_data(v) = known[canon_id(g, v.id)]
    n = max(maximum((length(last(c)) for c in columns); init = 0),
            maximum((length(index_data(last(q))) for q in gathers); init = 0),
            maximum((length(bound_data(v)) for v in sources.leaves); init = 0))
    n == 0 && return nothing
    # A bound singleton broadcasts to every cell: it is shared, not a column.
    filter!(c -> !(length(last(c)) == 1 && n != 1), columns)
    all(c -> length(last(c)) == n, columns) || return nothing
    all(q -> length(index_data(last(q))) == n, gathers) || return nothing
    all(v -> length(bound_data(v)) == n, sources.leaves) || return nothing

    # Rows differ in their gather indices and in the bound vectors the cell
    # reads; a bound vector it does not read only sets the domain.
    read = Set{ValueId}(canon_id(inner.graph, v.id) for v in inner.want)
    for r in Iterators.reverse(inner.recipes)
        any(v -> canon_id(inner.graph, v.id) in read, r.outputs) &&
            union!(read, (canon_id(inner.graph, v.id) for v in r.inputs))
    end
    reads(index) = canon_id(inner.graph, inner.have[index].id) in read
    indices_key = Tuple(index_data(q) for (_, q) in gathers)
    keys, contents = AbstractVector[], AbstractVector[]
    for (i, data) in columns
        reads(i) || continue
        push!(_cell_content_key(data, inner, i) ? contents : keys, data)
    end
    append!(keys, bound_data(v) for v in sources.leaves)
    lanes, counts = isempty(indices_key) && isempty(keys) && isempty(contents) ?
        ([1], [n]) : _cell_group_lanes(Tuple(keys), indices_key, Tuple(contents))
    weighted = _cell_weight_pays(n, length(lanes), inner)
    # Weighting removes duplicate rows; gather runs can still share loads
    # and reverse accumulations among the representatives of different rows.
    # On 12,573 Radon rows the original runs won with 8,579 distinct rows,
    # while weighting plus runs won at 8,311. With existing runs, require
    # about one extra copy per two retained rows to pay for weighting.
    original_runs = any(gathers) do (_, q)
        q.op === _readonly_gather_runs && known[canon_id(g, q.inputs[3].id)][4]
    end
    if weighted && original_runs && 2 * (n - length(lanes)) < length(lanes)
        weighted = false
    end
    retained = weighted ? length(lanes) : n
    indices(q) = weighted ? view(index_data(q), lanes) : index_data(q)
    gathered_inputs = Set(canon_id(g, recipe.inputs[i].id) for (i, _) in gathers)
    # Extra live row-invariant operands each accumulate a partial in reverse.
    # The paired four-law sweep penalized short runs with shared derivatives.
    # Charge half a read per shared operand per row. Weighting has shortened
    # those reductions, so compare gather runs on the representatives alone.
    shared_live = Set(canon_id(g, v.id) for v in recipe.inputs if
                      !haskey(known, canon_id(g, v.id)) && !(canon_id(g, v.id) in gathered_inputs))
    schedule = _cell_gather_schedule(gathers, indices, retained, weighted ? 0 : length(shared_live))
    weighted || schedule !== nothing || return nothing
    if !weighted
        private = _cell_private_layout!(g, recipe, columns, gathers, sources, known,
                                        recipes, pending, want, schedule)
        private === nothing || return private
    end
    selected = schedule === nothing ? () : schedule.positions
    order = schedule === nothing ? Int[] : schedule.groups.order
    rows = weighted ? (isempty(order) ? lanes : lanes[order]) : order

    # The rewrite follows from the plate's operation and which operands are
    # vectors and gathers, never from the data, so later bindings that group
    # this plate alike share it (and their compiled template).
    key = (:cell_groups, recipe.id, objectid(op), Tuple(first.(columns)),
           Tuple(first.(gathers)), weighted, selected,
           Tuple(eltype(last(c)) for c in columns), Tuple(eltype(index_data(q)) for (_, q) in gathers),
           Tuple((v.id, eltype(bound_data(v))) for v in sources.leaves),
           Tuple((r.id, Tuple(used)) for (r, used) in sources.steps))
    rewrite = rewrites === nothing ? nothing : _plate_rewrite(rewrites, key)
    if rewrite === nothing
        replacement = weighted ? _cell_group_kernel(op) : op
        compact = Dict{ValueId,Value}()
        for (index, data) in columns
            outer = recipe.inputs[index]
            get!(compact, canon_id(g, outer.id)) do
                value!(g, Symbol(:grouped_, outer.name), Vector{eltype(data)})
            end
        end
        gathered = Dict{ValueId,Value}()
        for (index, q) in gathers
            outer = recipe.inputs[index]
            source = q.inputs[2]
            get!(compact, canon_id(g, source.id)) do
                value!(g, Symbol(:grouped_, source.name), Vector{eltype(index_data(q))})
            end
            get!(gathered, canon_id(g, outer.id)) do
                value!(g, Symbol(:grouped_, outer.name), valtype(outer))
            end
        end
        for v in sources.leaves
            get!(compact, canon_id(g, v.id)) do
                value!(g, Symbol(:grouped_, v.name), Vector{eltype(bound_data(v))})
            end
        end
        for (r, _) in sources.steps
            v = only(r.outputs)
            compact[canon_id(g, v.id)] = value!(g, Symbol(:grouped_, v.name), valtype(v))
        end
        multiplicity = weighted ? value!(g, Symbol(pointwise.name, :_multiplicity), Vector{Int}) : nothing
        runs = isempty(selected) ? nothing : value!(g, Symbol(pointwise.name, :_index_runs), _IndexRunData)
        rewrite = (; replacement, compact, gathered, multiplicity, runs)
        rewrites === nothing || (rewrite = _plate_rewrite!(rewrites, key, rewrite))
    end
    (; replacement, compact, gathered, multiplicity, runs) = rewrite
    for value in (values(compact)..., values(gathered)..., multiplicity, runs)
        value === nothing && continue
        haskey(g.values, value.id) || (_register!(g, value); g.version += 1)
    end

    expansion = Recipe[]
    function add_constant!(v, data)
        push!(expansion, Recipe(fresh(), (), (v,), _BoundConstant(data), 0.0, nothing, false))
        known[canon_id(g, v.id)] = data
    end
    if weighted
        add_constant!(multiplicity, isempty(order) ? counts : counts[order])
    end
    if runs !== nothing
        groups = schedule.groups
        add_constant!(runs, _index_run_data(groups.starts, groups.starts .+ groups.counts .- 1, retained))
    end
    emitted = Set{ValueId}()
    stale = Set{ValueId}()
    function constant!(source::Value, data)
        v = compact[canon_id(g, source.id)]
        push!(stale, canon_id(g, source.id))
        canon_id(g, v.id) in emitted && return v
        push!(emitted, canon_id(g, v.id))
        lane_data = isempty(rows) ? convert(Vector{eltype(data)}, data) : eltype(data)[data[i] for i in rows]
        add_constant!(v, lane_data)
        v
    end
    arguments = Value[recipe.inputs...]
    for (index, data) in columns
        arguments[index] = constant!(recipe.inputs[index], data)
    end
    for (index, q) in gathers
        outer = recipe.inputs[index]
        v = gathered[canon_id(g, outer.id)]
        push!(stale, canon_id(g, outer.id))
        if !(canon_id(g, v.id) in emitted)
            push!(emitted, canon_id(g, v.id))
            source = q.inputs[2]
            lane_indices = constant!(source, index_data(q))
            run = index in selected
            args = run ? (q.inputs[1], lane_indices, runs) : (q.inputs[1], lane_indices)
            gather = run ? _readonly_gather_runs :
                q.op === _readonly_gather_runs ? _readonly_gather : q.op
            source_expr = gather === q.op ? q.source : _NO_KERNEL_SOURCE
            push!(expansion, Recipe(fresh(), args, (v,), gather, q.cost, nothing, false, source_expr))
        end
        arguments[index] = v
    end
    for v in sources.leaves
        constant!(v, bound_data(v))
    end
    for (r, used) in sources.steps
        args = Tuple(j in used ? compact[canon_id(g, v.id)] : v for (j, v) in enumerate(r.inputs))
        id = canon_id(g, only(r.outputs).id)
        push!(expansion, Recipe(fresh(), args, (compact[id],), r.op, r.cost, nothing, false, r.source))
        push!(stale, id)
    end
    for i in sources.roots
        arguments[i] = compact[canon_id(g, recipe.inputs[i].id)]
    end
    weighted && push!(arguments, multiplicity)
    push!(expansion, Recipe(recipe.id, Tuple(arguments), recipe.outputs,
        replacement, recipe.cost, nothing, false, recipe.source))
    # The replaced gathers and bound vectors, and what only they read.
    _cell_group_drop_unread!(g, recipes, vcat(expansion, pending), want, stale)
    (; expansion, key, weighted)
end

# An optional sum producer of a port that also has a direct formula. The
# planner uses its ordinary preferences without bound data. Binding may use
# this producer if the plate actually acquired multiplicity weights.
_grouped_sum(xs) = sum(xs)
_grouped_sum(xs, offset) = sum(xs) + offset

# These dependencies keep both ordinary producers available during binding.
# The third value is the sum before an optional offset.
_grouped_sum_default(direct, grouped, subtotal) = direct
_grouped_sum_choice(r) = r.op === _grouped_sum_default

function _grouped_sum_candidates(p::Plan, bound::Vector{Value})
    (_simplify() && !isempty(bound)) || return p
    p.candidates === p.recipes && return p
    # Dominance pruning can omit the alternative sum when the direct formula
    # reads only HAVE. Its cell is still present among its reachable inputs.
    g = p.graph
    optional(r) = _kernel_operation_identity(r) === _grouped_sum && length(r.inputs) in (1, 2)
    first_option = findfirst(optional, g.recipes)
    first_option === nothing && return p
    cid(v) = canon_id(g, v.id)
    # A candidate must be a single authored plate over inputs already
    # available to the direct formula. Never speculate another upstream cut.
    have = Set(cid(v) for v in p.have)
    by_result = Dict{ValueId,Tuple{Recipe,Recipe}}()
    claimed = Set{ValueId}()
    for i in first_option:length(g.recipes)
        alt = g.recipes[i]
        optional(alt) && length(alt.outputs) == 1 || continue
        result, rows = cid(only(alt.outputs)), cid(first(alt.inputs))
        selected = get(p.producer, result, nothing)
        selected === nothing && continue
        !selected.effectful && length(selected.outputs) == 1 && selected.id != alt.id || continue
        (rows in have || rows in claimed || haskey(p.producer, rows) || haskey(by_result, result)) && continue
        plates = filter(r -> r.op isa _AuthoredPlateOp && !r.effectful &&
            length(r.outputs) == 1 && cid(only(r.outputs)) == rows, p.candidates)
        length(plates) == 1 || continue
        by_result[result] = (only(plates), alt)
        push!(claimed, rows)
    end
    isempty(by_result) && return p
    copied = Graph(copy(g.values), copy(g.recipes), copy(g.producers),
                   copy(g.aliases), g.version, nothing, copy(g.checks))
    available = copy(have)
    dataonly = Set(cid(v) for v in bound)
    recipes = Recipe[]
    next_id = minimum((r.id for r in p.recipes); init = 0) - 1
    for r in p.recipes
        choice = length(r.outputs) == 1 ? get(by_result, cid(only(r.outputs)), nothing) : nothing
        if choice !== nothing
            plate, alt = choice
            if all(v -> cid(v) in available, plate.inputs) &&
                    all(v -> cid(v) in dataonly, Base.tail(alt.inputs)) &&
                    any(v -> !(cid(v) in dataonly), plate.inputs)
                result = only(r.outputs)
                direct = value!(copied, Symbol(result.name, :_direct), valtype(result))
                total = value!(copied, Symbol(result.name, :_grouped_sum), valtype(result))
                rows = only(plate.outputs)
                # Keep the direct producer first so its bound constants have the
                # original slots if binding selects it.
                push!(recipes, Recipe(r.id, r.inputs, (direct,), r.op, r.cost, r.cse_key,
                                      r.effectful, r.source))
                push!(recipes, plate, Recipe(alt.id, (rows,), (total,), sum, alt.cost,
                    nothing, false, Expr(:call, :sum, rows.name)))
                subtotal = total
                if length(alt.inputs) == 2
                    offset = last(alt.inputs)
                    total = value!(copied, Symbol(result.name, :_offset_sum), valtype(result))
                    push!(recipes, Recipe(next_id, (subtotal, offset), (total,), +, 0.0,
                        nothing, false, Expr(:call, :+, subtotal.name, offset.name)))
                    next_id -= 1
                end
                r = Recipe(next_id, (direct, total, subtotal), r.outputs, _grouped_sum_default, 0.0, nothing, false)
                next_id -= 1
            end
        end
        push!(recipes, r)
        union!(available, cid(v) for v in r.outputs)
        all(v -> cid(v) in dataonly, r.inputs) && union!(dataonly, cid(v) for v in r.outputs)
    end
    length(recipes) == length(p.recipes) && return p
    template = Plan(copied, p.have, p.want, p.recipes, p.producer, p.cost, p.candidates)
    _partial_subplan(template, p.have, p.want, recipes)
end

# Restore the chosen producer on the original port. A shared predictor or a
# requested pointwise value remains reachable from its other readers.
function _select_grouped_sum!(p, g, recipes, pending, r, weighted)
    direct, alt, subtotal = r.inputs
    sum_recipe = p.producer[canon_id(g, subtotal.id)]
    chosen = _plain_sum_recipe(sum_recipe) && canon_id(g, only(sum_recipe.inputs).id) in weighted
    use, discard = chosen ? (alt, direct) : (direct, alt)
    at = findlast(q -> use in q.outputs, recipes)::Int
    producer = recipes[at]
    recipes[at] = Recipe(producer.id, producer.inputs, r.outputs, producer.op, producer.cost,
                         producer.cse_key, producer.effectful, producer.source)
    stale = Set((canon_id(g, discard.id),))
    kept = Value[p.want...]
    append!(kept, (a for c in p.checks for a in c.args if a isa Value))
    _cell_group_drop_unread!(g, recipes, pending, kept, stale)
    chosen
end
