# Factor a data-only row calculation *before* evaluating it. The data kernel
# runs the original calculation on representatives. Its inverse map is read
# after the product, so neither half needs an observation-by-column matrix.
# Nothing here inspects a sample binding when deciding the graph or its ports.

struct _DistinctRows{Kind} end

# Reuse the binding partition's exact keys (including signed zeros and NaN
# payloads) and first-appearance order. The inverse is the only index the
# other half needs.
function _row_inverse(groups::_BoundRowGroups, n)
    index = Vector{Int}(undef, n)
    for k in eachindex(groups.lanes), i in _group_rows(groups, k)
        index[i] = k
    end
    index
end

function (::_DistinctRows{:values})(x)
    groups = _compute_row_groups((x,), (_bound_value_projection(x),))
    x[groups.lanes], _row_inverse(groups, length(x))
end

_row_keys(x::AbstractVector, domain) = view(x, domain)
_row_keys(x::AbstractMatrix, domain) = view(eachrow(x), domain)
_row_projection(x::AbstractVector) = _bound_value_projection(x)
_row_projection(x::AbstractMatrix) = _bound_array_contents

function (::_DistinctRows{:indices})(domain, columns...)
    # An out-of-range position might not actually be read (a guard, or an
    # empty inner plate). Leave the check to the original cell, in order.
    if !all(x -> checkbounds(Bool, axes(x, 1), domain), columns)
        return collect(domain), collect(1:length(domain))
    end
    keys = map(x -> _row_keys(x, domain), columns)
    groups = _compute_row_groups(keys, map(_row_projection, columns))
    collect(domain[groups.lanes]), _row_inverse(groups, length(domain))
end

# Repeated (row, group) pairs need just one dot product too. Unequal lengths
# leave broadcasting and its errors to the product, after the gather check.
function (::_DistinctRows{:pairs})(rows, groups)
    if length(rows) != length(groups)
        n = length(rows) == 1 ? length(groups) : length(rows)
        return copy(rows), copy(groups), collect(1:n)
    end
    pairs = _compute_row_groups((rows, groups), (identity, identity))
    rows[pairs.lanes], groups[pairs.lanes], _row_inverse(pairs, length(rows))
end

# A complete grid admits a dense product. The quotient test also bounds
# storage by the number of requested pairs without multiplying two extents.
# This helper is translated from the same source by the C++ backend.
@_record_source function _row_dots(a, w, rows, groups, initial)
    n = length(rows)
    m = length(groups)
    k = size(a, 2)
    width = size(w, 2)
    if (n != m && n != 1 && m != 1) || (k != width && k != 1 && width != 1)
        throw(DimensionMismatch("incompatible row product dimensions"))
    end
    count = n == 1 ? m : n
    cols = k == 1 ? width : k
    if n == m && k == width && size(a, 1) > 1 && size(w, 1) > 1 &&
            div(n, size(a, 1)) == size(w, 1) && rem(n, size(a, 1)) == 0
        grid = a * transpose(w)
        return [grid[rows[i], groups[i]] for i in 1:n]
    end
    result = fill(initial, count)
    for i in 1:count
        r = rows[n == 1 ? 1 : i]
        g = groups[m == 1 ? 1 : i]
        total = initial
        for j in 1:cols
            total += a[r, k == 1 ? 1 : j] * w[g, width == 1 ? 1 : j]
        end
        result[i] = total
    end
    return result
end

struct _RowDots end
function (::_RowDots)(a, w, rows, groups)
    checkbounds(w, groups, :)
    checkbounds(a, rows, :)
    _row_dots(a, w, rows, groups, zero(promote_type(eltype(a), eltype(w))))
end

# Equal input rows can give different results if a call writes through
# an argument. Check the entire body, even statements that do not mention
# the row position. Both data splitting and binding use this test.
function _row_may_write(r, memo)
    r.effectful && return true
    if r.op isa Union{_AuthoredPlateOp,_AuthoredScanOp}
        body = r.op.kernel.plan
        return !(body isa Plan) || any(cell -> _row_may_write(cell, memo), body.recipes)
    end
    _operation_may_store(r, memo)
end

# Collect all external columns that a plate's position selects. A nested
# plate may capture the position, but cannot iterate over it or use its
# numerical value. At a leaf every use must select a row of an input. An
# unknown use, including a column computed inside the cell, keeps the plate.
function _row_reads!(keys, p::Plan, pos, outer, types)
    cid(v) = canon_id(p.graph, v.id)
    any(v -> cid(v) == pos, p.want) && return false
    any(c -> any(v -> v isa Value && cid(v) == pos, c.args), p.checks) && return false
    for r in p.recipes
        slots = findall(v -> cid(v) == pos, r.inputs)
        isempty(slots) && continue
        length(slots) == 1 && !r.effectful || return false
        slot = only(slots)
        if r.op isa _AuthoredPlateOp
            inner = plate_body(r)
            atomic = _plate_atomic(r.op)::Tuple{Vararg{Int}}
            slot in atomic && length(inner.have) == length(r.inputs) || return false
            inside = Dict{ValueId,Value}()
            for i in atomic
                v = get(outer, cid(r.inputs[i]), nothing)
                v === nothing || (inside[canon_id(inner.graph, inner.have[i].id)] = v)
            end
            _row_reads!(keys, inner, canon_id(inner.graph, inner.have[slot].id), inside, types) || return false
            continue
        end
        source = _cell_source(r; branches = true)
        source === nothing && return false
        ex, params, _ = source
        args = _lane_source_arguments(params, r.inputs)
        function valid(x)
            ispos(a) = a isa Symbol && haskey(args, a) && cid(args[a]) == pos
            ispos(x) && return false
            x isa Expr || return true
            if x.head === :ref && length(x.args) in (2, 3) && ispos(x.args[2])
                key = get(args, x.args[1], nothing)
                key === nothing && return false
                v = get(outer, cid(key), nothing)
                v === nothing && return false
                T = _bound_shape_type(types, v)
                _row_array(T) && (T <: Vector || length(x.args) == 3) || return false
                # Once each. Julia's `unique!` for these would tie the preparation to every
                # package with an `iterate` of its own (`test_preparation_invalidation`).
                _any_of(k -> k === v, keys) || push!(keys, v)
                return length(x.args) == 2 || valid(x.args[3])
            end
            x.head in _CELL_PLAIN_HEADS || x.head === :block || return false
            all(valid, x.args)
        end
        valid(ex) || return false
    end
    true
end

_row_array(T) = T isa DataType && isconcretetype(T) && T <: Array &&
    ndims(T) in (1, 2) && isconcretetype(eltype(T)) && eltype(T) <: Union{Float32,Float64,Base.BitInteger,Bool}

# The data input of the first generator can be shortened only if the
# remaining expression never reads that input (including as a second axis).
function _row_generator(r, ex, params, types)
    Meta.isexpr(ex, :comprehension, 1) || return nothing
    gen = only(ex.args)
    Meta.isexpr(gen, :generator, 3) || return nothing
    body, row, col = gen.args
    Meta.isexpr(row, :(=), 2) && Meta.isexpr(col, :(=), 2) || return nothing
    args = _lane_source_arguments(params, eachindex(params))
    slot = get(args, row.args[2], nothing)
    slot === nothing && return nothing
    names = Set{Symbol}(s for (s, i) in args if i == slot)
    any(x -> _kernel_mentions_any(x, names), (body, row.args[1], col)) && return nothing
    x = r.inputs[slot]
    T = _bound_shape_type(types, x)
    _row_array(T) && T <: Vector || return nothing
    (; op = _DistinctRows{:values}(), args = (x,), slot, producer = r, stack = nothing)
end

function _row_producer(p::Plan, r::Recipe, types)
    length(r.outputs) == 1 && !r.effectful || return nothing
    source = _cell_source(r; branches = true)
    source === nothing && return nothing
    ex, params, mod = source
    ex.head === :comprehension && return _row_generator(r, ex, params, types)
    args = _lane_source_arguments(params, r.inputs)
    ctx = _LaneSourceContext(mod, args)
    # The same guard still runs on the representative rows. In particular
    # the zero-row width and the expression producing it remain authored.
    guard = nothing
    if Meta.isexpr(ex, :if, 3)
        guard, empty, ex = ex.args
        Meta.isexpr(guard, :call, 2) && _lane_binding(ctx, guard.args[1]) === isempty || return nothing
        guard.args[2] isa Symbol || return nothing
        empty = _bound_shape_unblock(empty)
        Meta.isexpr(empty, :call, 3) && _lane_binding(ctx, empty.args[1]) === zeros &&
            empty.args[2] === 0 || return nothing
        _kernel_mentions_any(empty, Set{Symbol}([guard.args[2]])) && return nothing
        ex = _bound_shape_unblock(ex)
    end
    _lane_stack_dim(ctx, ex) == 1 || return nothing
    name = ex.args[3]
    guard === nothing || guard.args[2] === name || return nothing
    rows = get(args, name, nothing)
    rows === nothing && return nothing
    plate = get(p.producer, canon_id(p.graph, rows.id), nothing)
    plate === nothing && return nothing
    plate.op isa _AuthoredPlateOp && !plate.effectful && length(plate.outputs) == 1 || return nothing
    inner = plate_body(plate)::Plan
    atomic = _plate_atomic(plate.op)::Tuple{Vararg{Int}}
    slots = [i for i in eachindex(plate.inputs) if !(i in atomic)]
    length(slots) == 1 && length(inner.have) == length(plate.inputs) || return nothing
    slot = only(slots)
    domain = plate.inputs[slot]
    _bound_shape_type(types, domain) <: Union{UnitRange{Int},Base.OneTo{Int},Vector{Int}} || return nothing
    outer = Dict{ValueId,Value}()
    for i in atomic
        outer[canon_id(inner.graph, inner.have[i].id)] = plate.inputs[i]
    end
    keys = Value[]
    _row_reads!(keys, inner, canon_id(inner.graph, inner.have[slot].id), outer, types) || return nothing
    isempty(keys) && return nothing
    (; op = _DistinctRows{:indices}(), args = (domain, keys...), slot, producer = plate,
       stack = (r, findfirst(==(rows), r.inputs)))
end

# A plain product can carry a computed right operand, e.g. A * (v .* w).
# Keep the entire authored operation, replacing only its left argument.
function _row_reader(r, types)
    length(r.outputs) == 1 && !r.effectful || return nothing
    function vector(i)
        i === nothing && return false
        T = _bound_shape_type(types, r.inputs[i])
        _row_array(T) && T <: Vector
    end
    if r.op === (*) && length(r.inputs) == 2
        vector(2) || return nothing
        return (1, nothing)
    elseif r.op isa _GatheredRowSum{false,vec}
        return (1, (r.inputs[2], r.inputs[3]))
    end
    native = _cell_native(r)
    native === nothing && return nothing
    ex, params, mod = native
    slots = _lane_source_arguments(params, eachindex(params))
    ctx = _LaneSourceContext(mod, slots)
    resolve(name) = _lane_binding(ctx, name)
    if Meta.isexpr(ex, :call, 3) && _cell_base_product(ex.args[1], mod, params)
        i = get(slots, ex.args[2], nothing)
        i === nothing && return nothing
        # A custom right operand may overload * and read all rows together.
        rhs = ex.args[3]
        if !vector(get(slots, rhs, nothing))
            factors = _lane_product(resolve, rhs)
            factors !== nothing && all(a -> vector(get(slots, a, nothing)), factors) || return nothing
        end
        return (i, nothing)
    end
    # The gather may be written directly in the sum. A named gather has
    # already been recognized by _gathered_sum_plan above.
    read = _lane_sum(resolve, ex)
    read !== nothing && read.axis == 2 && read.flatten === vec || return nothing
    sides = _lane_product(resolve, read.operand)
    sides === nothing && return nothing
    left, right = sides
    Meta.isexpr(right, :ref, 3) && _cell_colon(right.args[3], mod) || return nothing
    i, j, k = (get(slots, x, nothing) for x in (left, right.args[1], right.args[2]))
    any(isnothing, (i, j, k)) && return nothing
    (i, (r.inputs[j], r.inputs[k]))
end

# An inlined typed call can pass its result through two identity recipes.
# Its argument checks belong to that invocation, even after the caller
# stops reading the full matrix. Retain them on the new table with the
# original arguments. Do not look through conversions or move live checks.
function _row_definition(p::Plan, id::ValueId, fixed::Set{ValueId}, held::Set{ValueId}, data::Set{ValueId}, ctx)
    checks = InputCheck[]
    while !(id in fixed || id in held)
        r = get(p.producer, id, nothing)
        r === nothing && return nothing
        if r.op !== identity
            form = _row_producer(p, r, ctx)
            return form === nothing ? nothing : (; form, checks)
        end
        length(r.inputs) == length(r.outputs) == 1 || return nothing
        valtype(only(r.outputs)) === Any || return nothing
        for c in p.checks
            canon_id(p.graph, c.input) == id || continue
            c.f isa _AuthoredCallCheck && all(v -> canon_id(p.graph, v.id) in data, c.args) ||
                return nothing
            push!(checks, c)
        end
        id = canon_id(p.graph, only(r.inputs).id)
    end
    nothing
end

# Clone the row producer under a fresh id. Other readers (notably projections
# fitted on the original observations) and explicit requests keep their rows.
function _make_row_table!(g, form, name)
    fresh(suffix) = value!(g, Symbol(name, suffix), Any)
    lanes, index = fresh(:_representatives), fresh(:_index)
    _push_recipe!(g, form.args, (lanes, index), form.op, 1.0, nothing, false, _NO_KERNEL_SOURCE)
    function clone(r, slot, arg, suffix)
        # A typed local converts the result of the recipe. Keep the
        # conversion at the original step, before stacking or multiplying.
        original = only(r.outputs)
        out = value!(g, Symbol(name, suffix), valtype(original); declaration = original.declaration)
        inputs = Base.setindex(r.inputs, arg, slot)
        _push_recipe!(g, inputs, (out,), r.op, r.cost, nothing, false, r.source)
        out
    end
    table = if form.stack === nothing
        clone(form.producer, form.slot, lanes, :_compact)
    else
        rows = clone(form.producer, form.slot, lanes, :_rows)
        stack, slot = form.stack
        clone(stack, slot, rows, :_compact)
    end
    table, index
end

function _compact_product!(g, r, slot, grouped, table, index)
    name = only(r.outputs).name
    fresh(suffix) = value!(g, Symbol(name, suffix), Any)
    values = fresh(:_products)
    if grouped === nothing
        inputs = Base.setindex(r.inputs, table, slot)
        _push_recipe!(g, inputs, (values,), r.op, r.cost, nothing, false, r.source)
    else
        weights, groups = grouped
        rows, labels, inverse = fresh(:_rows), fresh(:_groups), fresh(:_index)
        _push_recipe!(g, (index, groups), (rows, labels, inverse), _DistinctRows{:pairs}(),
                      1.0, nothing, false, _NO_KERNEL_SOURCE)
        _push_recipe!(g, (table, weights, rows, labels), (values,), _RowDots(),
                      r.cost, nothing, false, _NO_KERNEL_SOURCE)
        index = inverse
    end
    Recipe(r.id, (values, index), r.outputs, getindex, 1.0, nothing, false)
end

# The shape walk follows single-output recipes. Seed it with the fields of
# destructured tuples too: a row's settings or a product's weights can come
# from a single record, even inside a composed kernel. Match the data split's
# positional destructuring and the plan's first producer for each value.
function _row_shape_context(p, types)
    cid(v) = canon_id(p.graph, v.id)
    ctx = _bound_shape_context(p, Dict(cid(v) => get(types, v.name, valtype(v)) for v in p.have))
    for r in p.recipes
        length(r.outputs) > 1 || continue
        args = Any[_bound_shape_type(ctx, v) for v in r.inputs]
        all(_concrete_value_type, args) || continue
        for (v, T) in zip(r.outputs, _split_native_types(r, args))
            get(p.producer, cid(v), nothing) === r || continue
            get!(ctx.types, cid(v), _bound_shape_narrow(valtype(v), T))
        end
    end
    ctx
end

function _compact_row_plan(p::Plan, bound, types = NamedTuple(); keep = Value[], split = false)
    (isempty(bound) || any(r -> r.effectful, p.recipes)) && return p
    any(r -> r.op isa _AuthoredPlateOp || Meta.isexpr(r.source, :comprehension), p.recipes) || return p
    cid(v) = canon_id(p.graph, v.id)
    fixed = Set{ValueId}(cid(v) for v in bound)
    _, residual, data = _partial_split(p, fixed)
    isempty(residual) && return p
    cells = _cell_read_values(p)
    held = union(Set(cid(v) for v in p.want), Set(cid(v) for v in keep), cells)
    ctx = _row_shape_context(p, types)
    sums = _gathered_sum_plan(p)
    memo = _StoreMemo(; include_extensions = true)
    g = nothing
    tables = Dict{ValueId,Tuple{Value,Value}}()
    replacements = Dict{Int,Vector{Recipe}}()
    for reader in residual
        length(reader.outputs) == 1 || continue
        out = only(reader.outputs)
        cid(out) in cells && continue
        r = get(sums.producer, cid(out), reader)
        r.id == reader.id && any(v -> cid(v) in data, r.inputs) || continue
        read = _row_reader(r, ctx)
        read === nothing && continue
        slot, grouped = read
        a = r.inputs[slot]
        id = cid(a)
        id in data || continue
        definition = _row_definition(p, id, fixed, held, data, ctx)
        definition === nothing && continue
        producer = definition.form.producer
        _row_may_write(producer, memo) && continue
        any(v -> _type_may_store(_bound_shape_type(ctx, v), memo), producer.inputs) && continue
        T = _bound_shape_type(ctx, a)
        _row_array(T) && T <: Matrix{<:AbstractFloat} || continue
        if grouped === nothing
            S = _bound_shape_type(ctx, out)
            _row_array(S) && S <: Vector{<:AbstractFloat} || continue
        else
            w, groups = grouped
            cid(groups) in data || continue
            G, W = _bound_shape_type(ctx, groups), _bound_shape_type(ctx, w)
            _row_array(G) && G <: Vector{<:Base.BitInteger} &&
                _row_array(W) && W <: Matrix{<:AbstractFloat} || continue
        end
        if g === nothing
            g = _emission_graph_copy(p.graph)
        end
        before = length(g.recipes)
        table, index = get!(tables, id) do
            pair = _make_row_table!(g, definition.form, a.name)
            for c in definition.checks
                push!(g.checks, InputCheck(first(pair).id, c.f, c.args))
            end
            pair
        end
        replacement = _compact_product!(g, r, slot, grouped, table, index)
        if split
            g.recipes[r.id] = replacement
        else
            replacements[r.id] = [g.recipes[before + 1:end]; replacement]
        end
    end
    g === nothing && return p
    # The split search replans against the private graph. Binding, in
    # contrast, must keep the selection and order of a possibly derived plan.
    split && return plan(g; have = p.have, want = p.want)
    needed = Set(cid(v) for v in p.want)
    for check in p.checks, v in check.args
        v isa Value && push!(needed, cid(v))
    end
    selected = Recipe[]
    for r in Iterators.reverse(p.recipes)
        any(v -> cid(v) in needed, r.outputs) || continue
        for q in Iterators.reverse(get(replacements, r.id, (r,)))
            push!(selected, q)
            union!(needed, _operand_ids(g, q.inputs))
        end
    end
    _partial_subplan(g, p.have, p.want, reverse!(selected))
end
