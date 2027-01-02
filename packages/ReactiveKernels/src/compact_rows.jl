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

# Compiled for each column's type: a plate can read a vector and a matrix.
function (::_DistinctRows{:indices})(domain, columns::Vararg{Any,N}) where {N}
    # An out-of-range position might not actually be read (a guard, or an
    # empty inner plate). Leave the check to the original cell, in order.
    if !all(x -> checkbounds(Bool, axes(x, 1), domain), columns)
        return collect(domain), collect(1:length(domain))
    end
    keys = map(x -> _row_keys(x, domain), columns)
    groups = _compute_row_groups(keys, map(_row_projection, columns))
    collect(domain[groups.lanes]), _row_inverse(groups, length(domain))
end

# A step after the table can read data of its own at each row, such as a mask.
# Two rows are then equal only if those entries are equal too. Returns the
# representatives' lanes, the index and each operand at the representatives; an
# operand with one row applies to every row and stays as it is.
#
# The steps run as authored, on every row, where the operands' rows do not
# match: broadcasting then reports the error, or a table with one row grows.
# An empty index says so, since only the result has the number of rows
# (`_table_index`).
struct _JoinedRows end
function (::_JoinedRows)(lanes, index, operands::Vararg{Any,N}) where {N}
    n = length(index)
    n > 1 && all(x -> size(x, 1) == 1 || size(x, 1) == n, operands) ||
        return lanes[index], Int[], map(copy, operands)...
    keys = map(x -> _row_keys(x, size(x, 1) == 1 ? fill(1, n) : collect(1:n)), operands)
    groups = _compute_row_groups((index, keys...), (identity, map(_row_projection, operands)...))
    lanes[index[groups.lanes]], _row_inverse(groups, n), map(x -> _rows_at(x, groups.lanes), operands)...
end
_rows_at(x::AbstractVector, rows) = length(x) == 1 ? copy(x) : x[rows]
_rows_at(x::AbstractMatrix, rows) = size(x, 1) == 1 ? copy(x) : x[rows, :]

@_record_source function _table_index(index, table)
    every = isempty(index)
    n = every ? size(table, 1) : length(index)
    return [every ? i : index[i] for i in 1:n]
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
        return !(body isa Plan) || _any_of(cell -> _row_may_write(cell, memo), body.recipes)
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
                push!(keys, v)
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

# The row-wise steps after a table, in the order they run (`_row_definition`).
const _RowSteps = Vector{@NamedTuple{r::Recipe, roles::Vector{Symbol}, table::ValueId}}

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
    _unique!(identity, keys)
    (; op = _DistinctRows{:indices}(), args = (domain, keys...), slot, producer = plate,
       stack = (r, findfirst(==(rows), r.inputs)))
end

# A row-wise step after a table: a broadcast such as `table .- a` or
# `mask .* table`, `hcat` of such values, or a branch between them. It computes
# row `i` from row `i` of the inputs marked `:rows` and from inputs marked
# `:whole`, which every row reads alike. `tables` holds the inputs that each
# part of the result reads by row, so the result has as many rows as they have.
# Sizes are known only when the data half runs (`_JoinedRows`).
function _row_step(r, types)
    length(r.outputs) == 1 && !r.effectful || return nothing
    roles = fill(:unread, length(r.inputs))
    if r.op === hcat
        params, mod = [Symbol(:_, i) for i in eachindex(r.inputs)], @__MODULE__
        ex = Expr(:call, GlobalRef(@__MODULE__, :_native_hcat), params...)
    else
        native = _cell_native(r; branches = true)
        native === nothing && return nothing
        ex, params, mod = native
    end
    slots = _lane_source_arguments(params, eachindex(params))
    T = Any[_bound_shape_type(types, v) for v in r.inputs]
    tables = _row_step_part!(roles, ex, (; slots, T, mod, params, ctx = _LaneSourceContext(mod, slots))
                             )::Union{Nothing,Vector{Int}}
    tables === nothing ? nothing : (; r, roles, tables)
end

# A slot's one role: an input that is read both by row and as a whole (say,
# `table .- sum(table)`) cannot be shortened.
_row_role!(roles::Vector{Symbol}, slot::Int, role::Symbol) = (roles[slot] in (:unread, role) || return false; roles[slot] = role; true)

# The slots that a part with an array result reads by row, or `nothing`.
function _row_step_part!(roles, ex, s)
    ex = _bound_shape_unblock(ex)
    ex isa Symbol && return _row_operand!(roles, ex, s)
    ex isa Expr || return nothing
    if Meta.isexpr(ex, (:if, :elseif), 3)
        condition = _row_whole!(roles, ex.args[1], s)
        parts = ex.args[2:3]
    elseif Meta.isexpr(ex, :call) && length(ex.args) > 1 &&
            _identical_in(_cell_binding(ex.args[1], s.mod), (hcat, _native_hcat)) &&
            !_native_callee_shadowed(ex.args[1], s.params)
        condition = true
        parts = ex.args[2:end]
    else
        return _cell_materialize(ex) ? _row_operand!(roles, ex, s) : nothing
    end
    condition || return nothing
    # Every arm and every block has the table's rows only if it reads the table.
    found = nothing
    for part in parts
        slots = _row_step_part!(roles, part, s)::Union{Nothing,Vector{Int}}
        slots === nothing && return nothing
        found = found === nothing ? slots : intersect(found::Vector{Int}, slots::Vector{Int})
    end
    found
end

# The slots that an operand of a broadcast reads by row, or `nothing` where
# it is not known to have one row or the rows of its inputs.
function _row_operand!(roles, ex, s)
    ex isa Number && return Int[]
    slot = ex isa Symbol ? get(s.slots, ex, nothing)::Union{Nothing,Int} : nothing
    if slot !== nothing
        T = s.T[slot]
        rows = _row_values(T)
        rows || T isa Type && (T <: Number || _one_row(T)) || return nothing
        return _row_role!(roles, slot, rows ? :rows : :whole) ? (rows ? [slot] : Int[]) : nothing
    end
    ex isa Expr || return _cell_binding(ex, s.mod) isa Number ? Int[] : nothing
    _cell_materialize(ex) && return _row_operand!(roles, ex.args[2], s)
    if _cell_broadcasted(ex)
        args = _cell_literal_power(ex, s.params, s.mod) ? ex.args[4:4] : ex.args[3:end]
        _cell_free_of(ex.args[2], keys(s.slots)) || return nothing
        found = Int[]
        for a in args
            slots = _row_operand!(roles, a, s)::Union{Nothing,Vector{Int}}
            slots === nothing && return nothing
            union!(found, slots)
        end
        return found
    end
    turned = Meta.isexpr(ex, Symbol("'"), 1) ? ex.args[1] :
        Meta.isexpr(ex, :call, 2) && _identical_in(_lane_binding(s.ctx, ex.args[1]), (transpose, adjoint)) ? ex.args[2] : nothing
    turned === nothing ? _row_entry!(roles, ex, s) : _row_turned!(roles, turned, s)
end

# `transpose(v)` is one row, and so is `transpose(m[k, :])`. Row `i` of
# `transpose(m[:, groups])` is column `groups[i]` of `m`.
function _row_turned!(roles, ex, s)
    slot(x) = x isa Symbol ? get(s.slots, x, nothing)::Union{Nothing,Int} : nothing
    i = slot(ex)
    if i !== nothing
        return _row_values(s.T[i]) && s.T[i] <: AbstractVector && _row_role!(roles, i, :whole) ? Int[] : nothing
    end
    Meta.isexpr(ex, :ref, 3) || return nothing
    m = slot(ex.args[1])
    m !== nothing && _row_values(s.T[m]) && s.T[m] <: AbstractMatrix && _row_role!(roles, m, :whole) || return nothing
    if _cell_colon(ex.args[2], s.mod)
        g = slot(ex.args[3])
        g !== nothing && _row_array(s.T[g]) && s.T[g] <: Vector{<:Base.BitInteger} || return nothing
        return _row_role!(roles, g, :rows) ? [g] : nothing
    end
    _cell_colon(ex.args[3], s.mod) && _row_position!(roles, ex.args[2], s) ? Int[] : nothing
end

# One entry of an array, such as `c[1]`.
function _row_entry!(roles, ex, s)
    Meta.isexpr(ex, :ref) && length(ex.args) in (2, 3) || return nothing
    i = ex.args[1] isa Symbol ? get(s.slots, ex.args[1], nothing)::Union{Nothing,Int} : nothing
    i !== nothing && _row_values(s.T[i]) && _row_role!(roles, i, :whole) || return nothing
    _all_of(x -> _row_position!(roles, x, s), ex.args[2:end]) ? Int[] : nothing
end
function _row_position!(roles, x, s)
    x isa Int && return true
    i = x isa Symbol ? get(s.slots, x, nothing)::Union{Nothing,Int} : nothing
    i !== nothing && s.T[i] isa Type && s.T[i] <: Base.BitInteger && _row_role!(roles, i, :whole)
end

# A branch's condition may read anything but the rows.
function _row_whole!(roles, ex, s)
    ex isa Symbol && return !haskey(s.slots, ex) || _row_role!(roles, s.slots[ex], :whole)
    ex isa Expr || return true
    ex.head in _CELL_PLAIN_HEADS && _all_of(x -> _row_whole!(roles, x, s), ex.args)
end

_row_values(T) = _row_array(T) || T isa Type && T <: Union{BitVector,BitMatrix}
_one_row(T) = T <: Union{Transpose{<:Number,<:Vector},Adjoint{<:Number,<:Vector}}

# `x .* transpose(v)` with a data vector `x` is a table by itself, like the
# comprehension `[a * b for a in x, b in v]`.
function _row_product(step, types)
    # Julia does not know the type of `step` here. Without these, another package's
    # `findall` or `any` for its own arrays would drop the compiled code.
    r, roles, tables = step.r::Recipe, step.roles::Vector{Symbol}, step.tables::Vector{Int}
    slots = findall(==(:rows), roles)
    length(slots) == 1 && slots == tables && any(==(:whole), roles) || return nothing
    x = r.inputs[only(slots)]
    T = _bound_shape_type(types, x)
    _row_array(T) && T <: Vector || return nothing
    S = _bound_shape_type(types, only(r.outputs))
    _row_array(S) && S <: Matrix || return nothing
    (; op = _DistinctRows{:values}(), args = (x,), slot = only(slots), producer = r, stack = nothing)
end

# Whether a recipe could compute a table's rows, before any type is known.
function _row_table_source(r, split)
    (r.op isa _AuthoredPlateOp || Meta.isexpr(r.source, :comprehension)) && return true
    split || return false
    native = _cell_native(r; branches = true)
    native !== nothing && _row_mentions_turn(native[1])
end
_row_mentions_turn(x) = _symbol_in(x, (:transpose, :adjoint)) ||
    x isa GlobalRef && x.name in (:transpose, :adjoint) ||
    x isa Expr && (x.head === Symbol("'") || _any_of(_row_mentions_turn, x.args))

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

# The table behind a product's matrix, and the row-wise steps from that table
# to the matrix, in the order they run.
#
# An inlined typed call can pass its result through two identity recipes.
# Its argument checks belong to that invocation, even after the caller
# stops reading the full matrix. Retain them on the new table with the
# original arguments. Do not look through conversions or move live checks.
#
# `held` values keep their rows, so a product reads them as they are. A step
# reads the value before it from a clone, which changes no other reader.
#
# Without `split` only a table that the product reads itself counts. A binding
# can store the least-squares fit of `y .- X * b` and then reads no row at all,
# but it does not see `X` through an index.
function _row_definition(p::Plan, id::ValueId, fixed::Set{ValueId}, held::Set{ValueId}, data::Set{ValueId}, ctx,
                         split::Bool, seen = Set{ValueId}())
    (id in fixed || id in held || id in seen) && return nothing
    push!(seen, id)
    r = get(p.producer, id, nothing)
    r === nothing && return nothing
    # The check of a called kernel reads the shape of the whole table.
    any(c -> c.called && !(c.f isa _AuthoredCallCheck) && canon_id(p.graph, c.input) == id, p.checks) &&
        return nothing
    before(v, held) = _row_definition(p, canon_id(p.graph, v.id), fixed, held, data, ctx, split, seen)
    if r.op === identity
        length(r.inputs) == length(r.outputs) == 1 || return nothing
        valtype(only(r.outputs)) === Any || return nothing
        checks = InputCheck[]
        for c in p.checks
            canon_id(p.graph, c.input) == id || continue
            c.f isa _AuthoredCallCheck && all(v -> canon_id(p.graph, v.id) in data, c.args) ||
                return nothing
            push!(checks, c)
        end
        found = before(only(r.inputs), held)
        return found === nothing ? nothing :
            (; found.form, found.steps, checks = append!(checks, found.checks::Vector{InputCheck}))
    end
    form = _row_producer(p, r, ctx)
    form === nothing || return (; form, steps = _RowSteps(), checks = InputCheck[])
    split || return nothing
    step = _row_step(r, ctx)
    step === nothing && return nothing
    for slot in step.tables
        T = _bound_shape_type(ctx, r.inputs[slot])
        _row_array(T) && T <: Matrix || continue
        found = before(r.inputs[slot], Set{ValueId}())
        found === nothing && continue
        table = canon_id(p.graph, r.inputs[slot].id)
        steps = push!(copy(found.steps::_RowSteps), (; step.r, step.roles, table))
        return (; found.form, steps, found.checks)
    end
    form = _row_product(step, ctx)
    form === nothing ? nothing : (; form, steps = _RowSteps(), checks = InputCheck[])
end

# Clone the row producer under a fresh id. Other readers (notably projections
# fitted on the original observations) and explicit requests keep their rows.
# `clones` maps each value a step read as the table to its short form.
function _make_row_table!(g, form, steps::_RowSteps, name)
    cid(v) = canon_id(g, v.id)
    fresh(suffix) = value!(g, Symbol(name, suffix), Any)
    make!(inputs, outputs, op) = _push_recipe!(g, inputs, outputs, op, 1.0, nothing, false, _NO_KERNEL_SOURCE)
    # The data that the steps read by row, besides the table.
    operands = Dict{ValueId,Value}()
    order = Value[]
    for s in steps, (v, role) in _zip(s.r.inputs, s.roles)
        role === :rows && cid(v) != s.table && !haskey(operands, cid(v)) || continue
        operands[cid(v)] = fresh(Symbol(:_, v.name))
        push!(order, v)
    end
    lanes, index = fresh(:_representatives), fresh(isempty(order) ? :_index : :_table_index)
    make!(form.args, (lanes, index), form.op)
    joined = index
    if !isempty(order)
        inputs = (lanes, index, order...)
        lanes, joined = fresh(:_joined_representatives), fresh(:_joined_index)
        make!(inputs, (lanes, joined, (operands[cid(v)] for v in order)...), _JoinedRows())
    end
    function clone(r, inputs, suffix)
        # A typed local converts the result of the recipe. Keep the
        # conversion at the original step, before stacking or multiplying.
        original = only(r.outputs)
        out = value!(g, Symbol(name, suffix), valtype(original); declaration = original.declaration)
        _push_recipe!(g, inputs, (out,), r.op, r.cost, nothing, false, r.source)
        out
    end
    last = isempty(steps) ? :_compact : :_table
    table = if form.stack === nothing
        clone(form.producer, Base.setindex(form.producer.inputs, lanes, form.slot), last)
    else
        rows = clone(form.producer, Base.setindex(form.producer.inputs, lanes, form.slot), :_rows)
        stack, slot = form.stack
        clone(stack, Base.setindex(stack.inputs, rows, slot), last)
    end
    clones = Dict{ValueId,Value}()
    for (k, s) in enumerate(steps)
        r, replaced = s.r, s.table
        clones[replaced] = table
        inputs = Value[]
        for (v, role) in _zip(r.inputs, s.roles)
            push!(inputs, role !== :rows ? v : cid(v) == replaced ? table : operands[cid(v)])
        end
        table = clone(r, (inputs...,), k == length(steps) ? :_compact : Symbol(:_step_, k))
    end
    if !isempty(order)
        index = fresh(:_index)
        make!((joined, table), (index,), _table_index)
    end
    table, index, clones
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

# The stored fits that leave the short product of their location in place, since
# another sum or a result reads it too: the location each fit gives its plate, and
# the authored one. Every call has the rows then. With ten columns, adding them up
# costs less than the fit up to some thousand rows, and at most 6 % more at 20,000.
function _fits_beside_rows(p::Plan, replacements)
    g = p.graph
    beside = Dict{ValueId,Value}()
    for r in p.recipes
        r.op isa _LSLocationCall || continue
        location, left_out = last(r.inputs), _ls_drop(r.op)
        seen = Set{ValueId}()
        pending = [canon_id(g, location.id)]
        while !isempty(pending)
            id = pop!(pending)
            id in seen && continue
            push!(seen, id)
            q = get(p.producer, id, nothing)
            q === nothing && continue
            if !haskey(replacements, q.id)
                union!(pending, _operand_ids(g, q.inputs))
            elseif !(q.id in left_out)
                beside[canon_id(g, only(r.outputs).id)] = location
                break
            end
        end
    end
    beside
end
function _read_authored_locations(r::Recipe, beside, cid)
    any(v -> haskey(beside, cid(v)), r.inputs) || return r
    Recipe(r.id, map(v -> get(beside, cid(v), v), r.inputs), r.outputs, r.op, r.cost,
           r.cse_key, r.effectful, r.source)
end

# The arm of a stored least-squares fit leaves out what only the rows of its
# location need (`_ls_drop`). Where that was a product with a table whose rows
# are now joined, it leaves out the short product too, not only its gather.
_drop_joined_products(r::Recipe, replacements) = r.op isa _LSLocationCall ?
    _drop_joined_products(r, _ls_drop(r.op), replacements) : r
function _drop_joined_products(r::Recipe, @nospecialize(left_out::Tuple), replacements)
    drop = sort!(unique!(Int[id for old in left_out
                             for id in (old, (q.id for q in get(replacements, old, ()))...)]))
    length(drop) == length(left_out) && return r
    S, data, live = typeof(r.op).parameters
    Recipe(r.id, r.inputs, r.outputs, _LSLocationCall(S, data, live, Tuple(drop)),
           r.cost, r.cse_key, r.effectful, r.source)
end

# A binding closes an open statistics marker (`_LSPendingStatistics`) and hands
# the fit's arm the data it reads. The rows no longer read a joined table, so the
# marker reads it, in front of its live input: the binding then still has it.
function _keep_fitted_tables(g::Graph, r::Recipe, tables)
    r.op isa _LSPendingStatistics || return r
    read = _input_ids(g, r.op.fast)
    kept = Value[g.values[id] for id in sort!(collect(keys(tables))) if id in read]
    isempty(kept) && return r
    Recipe(r.id, (Base.front(r.inputs)..., kept..., last(r.inputs)), r.outputs, r.op, r.cost, r.cse_key, r.effectful, r.source)
end

function _compact_row_plan(p::Plan, bound, types = NamedTuple(); keep = Value[], split = false)
    (isempty(bound) || any(r -> r.effectful, p.recipes)) && return p
    any(r -> _row_table_source(r, split), p.recipes) || return p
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
        definition = _row_definition(p, id, fixed, held, data, ctx, split)
        definition === nothing && continue
        computed = _push_each!(Recipe[definition.form.producer::Recipe], s.r for s in definition.steps::_RowSteps)
        any(q -> _row_may_write(q, memo) ||
                 any(v -> _type_may_store(_bound_shape_type(ctx, v), memo), q.inputs), computed) && continue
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
            g = _graph_copy(p.graph)
        end
        before = length(g.recipes)
        table, index = get!(tables, id) do
            table, index, clones = _make_row_table!(g, definition.form, definition.steps, a.name)
            for c in definition.checks::Vector{InputCheck}
                # A call's check reads types alone, which the short form shares.
                args = map(v -> get(clones, cid(v), v), c.args)
                push!(g.checks, _moved_check(c, table.id, c.f, args))
            end
            (table, index)
        end
        replacement = _compact_product!(g, r, slot, grouped, table, index)
        if split
            g.recipes[r.id] = replacement
        else
            replacements[r.id] = push!(g.recipes[before + 1:end], replacement)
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
    beside = _fits_beside_rows(p, replacements)
    selected = Recipe[]
    for r in Iterators.reverse(p.recipes)
        # Nothing reads an open statistics marker before a binding closes it.
        r.op isa _LSPendingStatistics || any(v -> cid(v) in needed, r.outputs) || continue
        for q in Iterators.reverse(get(replacements, r.id, (r,)))
            q = _read_authored_locations(q, beside, cid)
            q = _keep_fitted_tables(g, _drop_joined_products(q, replacements), tables)
            push!(selected, q)
            union!(needed, _operand_ids(g, q.inputs))
        end
    end
    _partial_subplan(g, p.have, p.want, reverse!(selected))
end
