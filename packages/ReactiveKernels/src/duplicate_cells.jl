# Duplicate cells of a summed plate over bound data (snag
# `summed-plates-ov-67f319ae`).
#
# Rows of a pure plate whose only reader is its additive or log-sum-exp total
# (`_plate_fold_description`) can share the work of its cell when every
# row-dependent operand has the same value and derivatives. At binding,
# partition rows by the bound columns the cell reads, its gather indices,
# and the source columns of its pointwise producers. Untyped live scalars
# are shared when the preparation exemplars prove their type. Include
# every gather index even when the cell ignores its value: the original
# gather still checks bounds. Unread bound columns only set the row count.
# Dense bound operands of several axes are read as columns when they all
# have the same axes and the plate has no gather and no row-wise producer.
#
# A weighted plate uses the first row of each group. Under an additive total
# a concrete cell is multiplied by its multiplicity. For cells of unknown
# type the total also receives the original row order (see _plate_repeated_sum).
# A log-sum-exp takes the multiplicity as exponential mass
# (`_plate_repeated_logsumexp`) and leaves the cell unchanged.
# Its representatives keep their order, and a
# gather shares its read across each stretch of consecutive representatives
# with one key. Rows are never moved to create runs (measurements at
# `_cell_gather_schedule`).
# The reduction preserves the original values up to summation roundoff.
# Pointwise readers elsewhere retain their original binding.
#
# Row counts, representative rows and run boundaries are bound constants.
# Bindings can share compiled code across lengths, multiplicities and row
# orders when they choose the same operations and operand types.
#
# Weighting adds a multiply and a count load per retained cell. In the
# family-C row loops the weighted squared residual won at two rows per group;
# log/exp cells already cost several times the weighting overhead. Charge one
# unit per retained cell and credit each eliminated cell's planned recipe cost.
# A log-sum-exp total has its own account (`_logsum_weight_pays`).
_cell_weight_pays(n, groups, cell::Plan, log_mass::Bool = false) =
    log_mass ? _logsum_weight_pays(n, groups) :
    groups > 0 && (n - groups) * max(1.0, cell.cost) >= groups
# Under a log-sum-exp each removed cell removes an exponential of the total,
# and the weighted form (`_plate_repeated_logsumexp` over the stored cells)
# costs a fixed amount per call. Forced on and off for the same rows (native
# kernels, 21 pinned pairs, ordinary Reverse), weighted time over unweighted
# for the density and for the value with gradient, squared-residual cell:
#
#   rows per distinct row   10 rows       40 rows       200 rows      2,000 rows
#   1.25                    1.50, 1.17    1.13, 0.92    0.97, 0.84    0.74, 0.68
#   1.5                     1.39, 1.07    0.99, 0.78    0.83, 0.70    0.61, 0.57
#   2                       1.24, 0.80    0.79, 0.62    0.63, 0.53    0.46, 0.44
#
# The same cell with a gathered operand loses and wins at the same sizes
# (1.36, 1.16 at 10 rows and 1.25; 0.96, 0.89 at 200), and 12,000 rows read
# as 2,000. In the density an unweighted cell costs 3.2 ns and the weighted
# form 3.1 to 3.9 ns per retained cell plus 23 ns per call. So, in units of
# that difference per retained cell, a removed cell is worth five and the
# call costs 35: a plate is weighted from 1.25 rows per distinct row at 175
# rows and from 1.5 at 36. From two rows per distinct row it is
# weighted at any size, as the fold lowering had it: there the gradient wins
# from 10 rows, although the density still loses below about 20. A cell that
# takes a logarithm or an exponential itself won everywhere (0.87 and 0.89 at
# 10 rows and 1.25), which the planned cell cost does not show (1.0 for both
# cells).
_logsum_weight_pays(n, groups) =
    groups > 0 && (n >= 2 * groups || 5 * (n - groups) >= groups + 35)
# A plate whose gathers already have runs in the authored order is weighted
# only when its rows repeat twice on average. Forced both ways on the same
# 12,000 sorted rows through RKPPL samplers, weighted time over unweighted
# for the density and for the value with ordinary Reverse: a Normal cell with
# intercept and slope through one map, 15 rows per group, 1.24 and 1.08 at
# 1.5 rows per distinct row, 1.07 and 0.95 at 1.75, 0.93 and 0.86 at 2; with
# a shared intercept, 150 rows per group, 1.24 and 0.98 at 1.25 and 1.02 and
# 0.79 at 1.75. Nothing measured loses from 2 up. A cell that takes a
# logarithm or an exponential per row gains at every ratio (Bernoulli-logit
# 0.81 at 1.25, 0.68 at 1.5), which the planned cell cost does not show.
_cell_weight_over_runs_pays(n, groups) = n >= 2 * groups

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
# The key of a row that is an array of numbers: its type, shape and elements
# (`_cell_content_key` says when). Elements compare with === to retain signed
# zero and NaN payloads, which a downstream scalar operation can observe.
struct _BoundArrayContents{A}
    data::A
end
function Base.isequal(a::_BoundArrayContents, b::_BoundArrayContents)
    x, y = a.data, b.data
    typeof(x) === typeof(y) && size(x) == size(y) && all(i -> x[i] === y[i], eachindex(x))
end
Base.hash(k::_BoundArrayContents, h::UInt) = hash((typeof(k.data), k.data), h)

# Rows that are arrays of numbers compare by their contents, so equal rows in
# separately allocated arrays are one row. The exception is a cell that can be
# seen to ask which object a row is: it applies one of the operations below to
# the row, or to a value that may be the row or hold it. Such a cell keeps
# each array as its own row. A function the cell hands the row to is taken to
# read its contents, whatever its module.
const _CELL_ROW_OBSERVERS = Any[===, !==, objectid, pointer, pointer_from_objref,
    Base.dataids, Base.mightalias, Base.unsafe_convert, Base.cconvert, unsafe_wrap]
const _CELL_ROW_DIMENSIONS = (length, size, axes, eachindex, firstindex, lastindex,
    keys, isempty, ndims)
# The values a call passes: a keyword's value, the entries of a parameter list.
_cell_call_values(a) = Meta.isexpr(a, :kw, 2) ? (a.args[2],) :
    Meta.isexpr(a, :parameters) ?
        _tuple(Iterators.flatten(_cell_call_values(b) for b in a.args)) : (a,)

# How expression `x` of a cell uses the row known under the names `name`:
# `nothing` when it applies an identity-observing operation to a value that
# may be the row, `:carries` when its own value may be the row or hold it,
# and `:none` otherwise. A local the row is assigned to joins `name`.
function _cell_row_use(x, name::Set{Symbol}, params, names, mod, ctx)
    x isa Symbol && return x in name ? :carries : :none
    x isa Expr || return :none
    x.head in (:inert, :quote) && return :none
    use(a) = _cell_row_use(a, name, params, names, mod, ctx)
    # The parts in order, so a later one sees an earlier assignment.
    function parts(arguments)
        carried = false
        for a in arguments
            a isa LineNumberNode && continue
            u = use(a)
            u === nothing && return nothing
            carried |= u === :carries
        end
        carried
    end
    if x.head === :call
        callee = x.args[1]
        carried = parts(Iterators.flatten(_cell_call_values(a) for a in x.args[2:end]))
        carried === nothing && return nothing
        use(callee) === nothing && return nothing
        carried || return :none
        if !_native_callee_shadowed(callee, params)
            f = _cell_binding(callee, mod)
            any(g -> f === g, _CELL_ROW_OBSERVERS) && return nothing
        end
        # A number, a range or a tuple of them cannot be the row.
        T = _bound_shape_expr_type(x, names, mod, ctx)
        return T isa Type && isbitstype(T) ? :none : :carries
    elseif x.head === :ref
        carried = parts(x.args)
        carried === nothing && return nothing
        # An index read of an array of numbers yields a number or a copy.
        T = _bound_shape_expr_type(first(x.args), names, mod, ctx)
        return carried && !(T isa Type && T <: AbstractArray && eltype(T) <: Number) ?
            :carries : :none
    elseif x.head === :comparison
        carried = parts(x.args[1:2:end])
        carried === nothing && return nothing
        carried && any(op -> _symbol_in(op, (:(===), :(!==), :≡, :≢)), x.args[2:2:end]) &&
            return nothing
        return :none
    elseif x.head === :(=) && first(x.args) isa Symbol
        u = use(last(x.args))
        u === :carries && push!(name, first(x.args))
        return u
    elseif x.head === :block
        last_use = :none
        for a in x.args
            a isa LineNumberNode && continue
            last_use = use(a)
            last_use === nothing && return nothing
        end
        return last_use
    end
    carried = parts(x.args)
    carried === nothing ? nothing : carried ? :carries : :none
end

# Whether cell plan `p` can be seen to observe which object the value `id` is
# (`nothing`), and otherwise whether a WANT of `p` may be that value or hold
# it (`:carries` or `:none`). A recipe whose value may be the row is followed
# to its readers; one without readable source is taken to read contents.
function _cell_row_fate(p::Plan, id::ValueId, ctx, seen::Set{ValueId})
    id in seen && return :none
    push!(seen, id)
    fate = any(v -> canon_id(p.graph, v.id) == id, p.want) ? :carries : :none
    for r in p.recipes, j in eachindex(r.inputs)
        canon_id(p.graph, r.inputs[j].id) == id || continue
        use = if r.op isa _AuthoredPlateOp
            atomic = _plate_atomic(r.op)
            j in atomic || continue # the inner cell sees individual numbers
            child = _plate_cell_kernel(r.op).plan
            below = Dict{ValueId,Any}()
            for (k, v) in enumerate(r.inputs)
                T = _bound_shape_type(ctx, v)
                below[canon_id(child.graph, child.have[k].id)] =
                    k in atomic || !(T <: AbstractArray) ? T : eltype(T)
            end
            _cell_row_fate(child, canon_id(child.graph, child.have[j].id),
                           _bound_shape_context(child, below), Set{ValueId}())
        else
            length(r.inputs) == 1 && any(op -> r.op === op, _CELL_ROW_DIMENSIONS) && continue
            body = _cell_native(r; outlined = true, branches = true)
            if body === nothing
                :carries
            else
                native, params, mod = body
                name = params[j]
                names = Dict{Symbol,Value}(zip(params, r.inputs))
                names[Symbol("##", name)] = r.inputs[j]
                _cell_row_use(native, Set((name, Symbol("##", name))), params, names, mod, ctx)
            end
        end
        use === nothing && return nothing
        use === :carries || continue
        for out in r.outputs
            T = _bound_shape_type(ctx, out)
            T isa Type && isbitstype(T) && continue
            sub = _cell_row_fate(p, canon_id(p.graph, out.id), ctx, seen)
            sub === nothing && return nothing
            sub === :carries && (fate = :carries)
        end
    end
    fate
end
function _cell_content_key(column, p, port)
    T = eltype(column)
    isconcretetype(T) && T <: Array{<:_PartialPlateScalar} || return false
    id = canon_id(p.graph, p.have[port].id)
    _cell_row_fate(p, id, _bound_shape_context(p, Dict{ValueId,Any}(id => T)), Set{ValueId}()) !== nothing
end
_bound_array_contents(x) = _BoundArrayContents(x)
function _cell_groups(values::Tuple, indices::Tuple, contents::Tuple, n = 0)
    # Gather coordinates compare numerically, and only proven content reads
    # may compare arrays by their elements. Column roles are structural.
    columns = (indices..., values..., contents...)
    if isempty(columns)
        # Unread columns set only the domain. The sole group is contiguous.
        return iszero(n) ? _BoundRowGroups(Int[], Int[], Int[], Int[]) :
                           _BoundRowGroups([1], [n], [1], Int[])
    end
    projections = (map(_ -> identity, indices)..., map(_bound_value_projection, values)...,
                   map(_ -> _bound_array_contents, contents)...)
    _bound_row_groups(columns, projections)
end
function _cell_group_lanes(values::Tuple, indices::Tuple = (), contents::Tuple = ())
    groups = _cell_groups(values, indices, contents)
    groups.lanes, groups.counts
end

# A grouped column has a Vector port even when indexing its source would
# preserve a different container (for example a BitVector of branch flags).
_cell_representatives(data, lanes) =
    _runtime_call(collect, eltype(data), (data[i] for i in lanes))::Vector

# A helper can be redefined after preparation. Inference on today's method
# cannot justify discarding the row order permanently. Besides an explicit
# result contract, trust only scalar arithmetic on built-in numeric inputs.
_cell_arithmetic(f) = _any_of(op -> f === op, _KERNEL_FOLD_ARITHMETIC) ||
    f === (^) || f === LogExpFunctions.log1pexp || f === rk_log1pexp

function _cell_arithmetic_expr(x, op, names)
    x isa _NativeBroadcastReal && return true
    x isa Symbol && return x in names
    Meta.isexpr(x, :call) || return false
    _cell_arithmetic(_plate_fold_binding(op, first(x.args), names)) &&
        _all_of(arg -> _cell_arithmetic_expr(arg, op, names), @view x.args[2:end])
end

function _cell_weight_proven(type_of, plate)
    cell = plate.op.kernel.plan
    isconcretetype(valtype(only(cell.want))) && return true
    atomic = _plate_atomic(plate.op)
    for (i, v) in pairs(plate.inputs)
        T = type_of(v)
        if !(i in atomic) && T <: Union{Array,BitArray}
            T = eltype(T)
        end
        isconcretetype(T) && T <: _NativeBroadcastReal || return false
    end
    for r in cell.recipes
        if r.op isa _KernelSourceOp
            _cell_arithmetic_expr(r.source, r.op, _recipe_source_names(r)) || return false
        else
            _cell_arithmetic(r.op) || return false
        end
    end
    # Even built-in arithmetic (e.g. ifelse) can return a union.
    isconcretetype(_fold_cell_type(type_of, plate))
end

# The weighted cell's last step: the row count times the cell's value.
@inline _cell_multiplicity_weighted(count, value) = count * value
# sum widens unsigned entries narrower than a machine word to UInt.
# UInt32 is already UInt on a 32-bit host; the same product covers both.
@inline _cell_multiplicity_weighted(count, value::Union{UInt8,UInt16,UInt32}) = UInt(count) * value
function _cell_multiplicity_type(T)
    isconcretetype(T) ? Base.promote_op(_cell_multiplicity_weighted, Int, T) : T
end

# The inverse belongs to the whole reduction. Keep it distinct from the
# compacted columns whose lengths measure grouped work (_ls_plate_rows).
struct _CellRowOrder
    inverse::Vector{Int}
end
_cell_row_order(groups, n) = _CellRowOrder(_row_inverse(groups, n))

# If the cell type is still unknown at binding, keep the cell and its
# multiplicity together. The prepared loop often knows more (for example
# from an undeclared live argument). In that case it still streams products.
const _CountedCell{T} = NamedTuple{(:count, :value, :rows),Tuple{Int,T,Vector{Int}}}
@inline _cell_multiplicity_weighted(count, value, rows::_CellRowOrder) =
    (; count, value, rows = rows.inverse)
@inline _weighted_value(x::_CountedCell) = _cell_multiplicity_weighted(x.count, x.value)

# A backend that materializes a homogeneous plate can map its numeric
# products directly over these records, without inspecting runtime types.
_plate_repeated_sum(cells::AbstractVector{_CountedCell{T}}) where {T} =
    sum(_weighted_value, cells)

# Multiplying even by one widens a small integer before Julia can add it
# to a different type. Sum the original values over a linear index vector:
# an indexed view has Cartesian indexing and can change the reduction order.
function _plate_repeated_sum(cells)
    isempty(cells) && return _plate_total_value(
        _plate_total_seed(_plate_repeated_sum, eltype(cells), cells))
    T = typeof(first(cells).value)
    if all(x -> typeof(x.value) === T, cells)
        return sum(_weighted_value, cells)
    end
    sum(i -> cells[i].value, first(cells).rows)
end
_ordered_sum_recipe(total, output) =
    Recipe(total.id, (output,), total.outputs, _plate_repeated_sum, total.cost, nothing, false)

_plate_fold_ref(::typeof(_plate_repeated_sum)) = GlobalRef(@__MODULE__, :_plate_repeated_sum)
@inline _plate_total_seed(::typeof(_plate_repeated_sum), ::Type{_CountedCell{T}}, marker) where {T} =
    _plate_total_seed(_cell_multiplicity_type(T), marker)
@inline _plate_total_add(::typeof(_plate_repeated_sum), total, x) =
    _plate_total_add(total, _weighted_value(x))
@inline _plate_total_seed(::typeof(_plate_repeated_sum), ::Type, marker) =
    _PlateCells{_CountedCell,_plate_fallback_eltype(marker)}(_CountedCell[])
@inline _plate_total_add(::typeof(_plate_repeated_sum), total::_PlateCells{_CountedCell}, x) =
    _plate_total_add(total, x)
@inline _plate_total_value(total::_PlateCells{_CountedCell,F}) where {F} =
    isempty(total.cells) ? _plate_empty_total(F) : _plate_repeated_sum(total.cells)

# Append the row count and, when weighting is deferred, one atomic inverse
# shared by all cells. Nested grouping selects and reorders the original ports.
_cell_group_kernel(op::_AuthoredPlateOp, ordered; kwargs...) =
    _weighted_cell_kernel(op, :cell_multiplicity, Int, _cell_multiplicity_weighted,
                          _cell_multiplicity_type(valtype(only(op.kernel.plan.want))); ordered, kwargs...)

Base.@nospecializeinfer function _weighted_cell_kernel(@nospecialize(op::_AuthoredPlateOp),
        name, @nospecialize(weight_type), @nospecialize(weight_cell), @nospecialize(result_type);
        ordered = false, ports = nothing, atomic = _plate_atomic(op), axis_checks = op.axis_checks)
    cell = _plate_cell_kernel(op)
    inner = cell.plan::Plan
    readable = _dict_from(Dict{Int,Any}, (r.id => source for (r, source) in
                          zip(inner.recipes, cell.lowered_recipes)))
    ig = inner.graph
    ig = _graph_copy(ig)
    value = only(inner.want)
    weight = value!(ig, name, weight_type)
    weighted = value!(ig, Symbol(value.name, :_weighted), ordered ? _CountedCell : result_type)
    id = _first_fresh_id(inner.recipes)
    inputs = ports === nothing ? copy(inner.have) : inner.have[ports]
    push!(inputs, weight)
    if ordered
        rows = value!(ig, :cell_rows, _CellRowOrder)
        push!(inputs, rows)
        atomic = (atomic..., length(inputs))
        step = Recipe(id, (weight, value, rows), (weighted,), weight_cell, 0.0, nothing, false)
    else
        step = Recipe(id, (weight, value), (weighted,), weight_cell,
                      0.0, nothing, false, Expr(:call, :*, weight.name, value.name))
    end
    readable[id] = step
    recipes = copy(inner.recipes)
    if ports !== nothing
        read = _nested_group_read(inner)
        filter!(r -> any(v -> canon_id(ig, v.id) in read, r.outputs), recipes)
    end
    push!(recipes, step)
    template = Plan(ig, inner.have, inner.want, inner.recipes, inner.producer,
                    inner.cost, inner.candidates)
    cell_plan = _partial_subplan(template, inputs, Value[weighted], recipes)
    kernel = _prepare(cell_plan, _lower_with_ops(cell_plan; inline_embedded = false)...)
    kernel = _prepared_kernel(kernel.f, kernel.constants, kernel.callables,
        kernel.inputs, kernel.outputs, kernel.plan, kernel.ast,
        _tuple(readable[r.id] for r in recipes))
    _authored_plate_op(kernel, atomic, axis_checks)
end

# Whether recipe `r` gathers a live array through its second input: the plain
# read-only gather or its index-run form (`index_runs.jl`).
_cell_group_gather(r::Recipe) = length(r.outputs) == 1 &&
    (r.op === _readonly_gather_runs ? length(r.inputs) == 3 :
     _index_run_gather(r.op) && length(r.inputs) == 2)

# Maximal stretches of consecutive rows that agree in every key.
function _consecutive_run_starts(keys::Tuple, n)
    starts = [1]
    for i in 2:n
        all(k -> @inbounds(k[i] == k[i-1]), keys) || push!(starts, i)
    end
    starts
end

# Which gathers of a weighted plate share a run over its representatives,
# compared by the reads they save. A refinement (crossed keys) earns another
# shared read but also splits runs. All other gathers keep reading one index
# per row.
#
# Runs are the stretches of consecutive representatives with one key, as
# `_index_run_metadata` takes them from the authored rows: a key that returns
# later starts another run. Rows are never moved into runs. That was measured
# through RKPPL samplers under ordinary Reverse (4,000 rows, value and
# gradient of the forced run schedule divided by the flat loop over the same
# shuffled rows): Bernoulli-logit 1.06 and Student-t 1.07 to 1.09 at 40 and
# 400 rows per group; Normal and Laplace with an intercept and a slope
# gathered through one map 1.26 to 1.63 at 8 to 32 rows; Laplace with one
# gather 1.09 to 1.11 below 32 rows and 0.34 at 32. The flat loop over
# scattered rows has no repeated scatter target for a run to remove, so only
# that last form gains, where the run loop vectorizes. Neither the planned
# cell cost (2.0 for Laplace, Bernoulli and Student-t) nor the operand counts
# tell it apart at binding.
function _cell_gather_schedule(gathers, index_data, n)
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
            keys = (_runtime_map(i -> columns[i], chosen)..., columns[id])
            starts = _consecutive_run_starts(keys, n)
            score = _index_run_gain(n, length(starts), length(positions) + length(by_map[id]))
            score > next_gain || continue
            next_gain, candidate = score, (id, starts)
        end
        candidate === nothing && break
        id, best = candidate
        push!(chosen, id)
        append!(positions, by_map[id])
        gain = next_gain
    end
    gain >= 0 ? (; starts = best, positions = Tuple(sort!(positions))) : nothing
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
    refs = _runtime_map(_ -> Vector{Float64}, types)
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
#
# Julia 1.10 writes the globals into the call
# (`Base.broadcast_preserving_zero_d(Base.:-, _2)`); 1.12 and later load each
# into a statement of its own (`%1 = Base.broadcast_preserving_zero_d`,
# `%2 = Base.:-`, `(%1)(%2, _2)`). Such a load is resolved into its use, so
# both lowerings must still consist of the one call and its return.
function _cell_broadcast_wrapper(f, T)
    f isa Function && !(f isa Core.Builtin) && T <: Vector && hasmethod(f, Tuple{T}) || return false
    method = which(f, (T,))
    !isdefined(method, :generator) && isdefined(method, :source) && method.source !== nothing || return false
    code = Base.uncompressed_ast(method).code
    resolve(x) = x isa Core.SSAValue && code[x.id] isa GlobalRef ? code[x.id] : x
    body = filter(i -> !(code[i] isa GlobalRef), eachindex(code))
    length(body) == 2 || return false
    call, ret = code[body[1]], code[body[2]]
    Meta.isexpr(call, :call, 3) || return false
    callee, op, operand = _runtime_map(resolve, call.args)
    callee === GlobalRef(Base, :broadcast_preserving_zero_d) &&
        op isa GlobalRef && operand === Core.SlotNumber(2) &&
        ret isa Core.ReturnNode && ret.val === Core.SSAValue(body[1]) || return false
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
            return _cell_lazy_broadcast(f, _runtime_map(infer, ex.args[3:end]))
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
# value and partials whenever its source rows agree. Trace all the way to
# the bound inputs even when the plate will read an existing full vector:
# those inputs decide which rows can share a cell.
function _cell_group_sources(g, have, recipes, recipe, positions, known)
    leaves = Value[]
    steps = Pair{Recipe,Vector{Int}}[]
    roots = Int[]
    isempty(positions) && return (; leaves, steps, roots)
    types = _cell_group_types(g, have, recipes, recipe)
    producer = _producers(g, recipes)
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

# Whether an entry of the step is only sums and products of its operands' entries.
# The compact columns lie side by side: for the value, to compute such an entry again
# from them takes less time than to read it from the full vector at the group's first row.
function _cell_group_arithmetic(r::Recipe)
    r.op isa _AuthoredPlateOp && return false
    r.source isa Symbol && return true
    source = _cell_native(r)
    source === nothing && return false
    native, params, mod = source
    function cheap(ex)
        _cell_materialize(ex) && return cheap(ex.args[2])
        if _cell_broadcasted(ex)
            f = _cell_binding(ex.args[2], mod)
            return _any_of(g -> g === f, (Base.:+, Base.:-, Base.:*, _native_mul, Base.muladd)) &&
                all(cheap, @view ex.args[3:end])
        end
        # A name, or a number that all rows share, such as `sqrt(2)`.
        ex isa Expr && _cell_constant_number(ex, params, mod) === nothing || return true
        # `-(a .+ b .* x)`, the minus of a whole array (`_cell_broadcast_wrapper`).
        Meta.isexpr(ex, :call, 2) && _cell_binding(ex.args[1], mod) === Base.:- && cheap(ex.args[2])
    end
    cheap(native)
end

# A requested broadcast is computed over every row anyway. Where its entries cost more
# than a read, the plate reads its representatives instead of repeating it on compact
# columns. Only replace a direct plate input: a view in another broadcast could
# change dispatch. Keep any producer that another compact step still needs.
function _cell_group_program(g, recipe, sources, want)
    retained = Value[]
    if !_any_of(i -> _any_of(w -> canon_id(g, w.id) == canon_id(g, recipe.inputs[i].id), want),
                sources.roots)
        return (; sources.leaves, sources.steps, retained)
    end
    # The steps whose entries cost more than a read, themselves or by what they read.
    costly = Set{ValueId}()
    for (r, changed) in sources.steps
        _cell_group_arithmetic(r) && !_any_of(i -> canon_id(g, r.inputs[i].id) in costly, changed) ||
            push!(costly, canon_id(g, only(r.outputs).id))
    end
    roots = Set{ValueId}(canon_id(g, recipe.inputs[i].id) for i in sources.roots)
    needed = Set{ValueId}()
    steps = empty(sources.steps)
    for (r, changed) in Iterators.reverse(sources.steps)
        v = only(r.outputs)
        id = canon_id(g, v.id)
        id in roots || id in needed || continue
        if !(id in needed) && id in costly && !(r.op isa _AuthoredPlateOp) && !(r.source isa Symbol) &&
                _any_of(w -> canon_id(g, w.id) == id, want)
            D = _assigned_type(r, v)
            if D === Any || D <: Vector
                push!(retained, v)
                continue
            end
        end
        push!(steps, r => changed)
        for i in changed
            push!(needed, canon_id(g, r.inputs[i].id))
        end
    end
    leaves = Value[v for v in sources.leaves if canon_id(g, v.id) in needed]
    (; leaves, steps = reverse!(steps), retained)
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

_cell_group_recipe(g, have, recipe, known, op, recipes, pending, want, fresh, rewrites,
                   marker = nothing) = nothing
# Like the passes beside it, this consumes the operation metadata dynamically.
# `marker` is the open statistics marker the plate stands behind, if any
# (`_LSPendingStatistics`, weighted_least_squares.jl).
Base.@nospecializeinfer function _cell_group_recipe(
        g, have::Vector{Value}, recipe::Recipe, known, @nospecialize(op::_AuthoredPlateOp),
        recipes::Vector{Recipe}, pending::Vector{Recipe}, want, fresh, rewrites,
        marker::Union{Nothing,Recipe} = nothing)
    _simplify() || return nothing
    length(recipe.outputs) == 1 || return nothing
    recipe.effectful && return nothing
    atomic_inputs = typeof(op).parameters[2]
    inner = _plate_cell_kernel(op).plan::Plan
    length(inner.have) == length(recipe.inputs) || return nothing
    length(inner.want) == 1 || return nothing
    _plate_cell_ops_length(op) == length(inner.recipes) || return nothing
    _any_of(r -> r.effectful, inner.recipes) && return nothing

    _plate_output_holds_counts(valtype, recipe) || return nothing

    # Only the plate's total reads its cells.
    pointwise = only(recipe.outputs)
    pid = canon_id(g, pointwise.id)
    _any_of(w -> canon_id(g, w.id) == pid, want) && return nothing
    consumers = [r for r in pending if pid in _operand_ids(g, r.inputs)]
    length(consumers) == 1 || return nothing
    total = only(consumers)
    fold = _plate_fold_description(total)
    reducer = _plate_raw_reducer(fold)
    reducer === nothing && return nothing
    # A joint total needs one count action for each of its accumulators.
    fold.multiplicity === :separate && return nothing
    log_mass = fold.multiplicity === :mass
    function port_type(v)
        id = canon_id(g, v.id)
        haskey(known, id) ? typeof(known[id]) : valtype(v)
    end
    if log_mass
        # The grouped reducer uses the real floating-point peak and mass
        # accumulator. Use the cell's return contract, or its inferred type
        # for these actual bound operands and declared live arguments.
        _fold_cell_type(port_type, recipe) in (Float32, Float64) || return nothing
    end

    # Collect bound columns and gather indices. Trace remaining live operands
    # to shared scalars or row-wise producers over bound columns.
    columns = Pair{Int,Any}[]      # operand position => bound vector
    gathers = Pair{Int,Recipe}[]   # operand position => its gather recipe
    shared = Int[]                 # live operands to prove numbers
    linear_axes = nothing
    for index in eachindex(recipe.inputs)
        index in atomic_inputs && continue
        outer = recipe.inputs[index]
        cid = canon_id(g, outer.id)
        if haskey(known, cid)
            data = known[cid]
            data isa Number && continue
            if data isa Array && ndims(data) > 1
                # A complete scalar fold visits all coordinates. Dense
                # operands with the same axes can expose that traversal
                # as columns to the existing row grouping.
                linear_axes = axes(data)
                data = vec(data)
            end
            _cell_group_column(data) || return nothing
            push!(columns, index => data)
            continue
        end
        valtype(outer) <: Number && continue
        at = findlast(q -> _any_of(v -> canon_id(g, v.id) == cid, q.outputs), recipes)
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
    if linear_axes !== nothing
        # Different broadcast shapes can have the same length. Flattening
        # them separately would pair different cells or suppress a shape
        # error. An indexed gather has its own vector traversal, and so has
        # a row-wise producer over bound vectors.
        isempty(gathers) && isempty(sources.leaves) && isempty(op.axis_checks) || return nothing
        _all_of(columns) do column
            id = canon_id(g, recipe.inputs[first(column)].id)
            axes(known[id]) == linear_axes
        end || return nothing
    end
    index_data(q) = known[canon_id(g, q.inputs[2].id)]
    bound_data(v) = known[canon_id(g, v.id)]
    n = _runtime_call(max, maximum((length(last(c)) for c in columns); init = 0),
                      maximum((length(index_data(last(q))) for q in gathers); init = 0),
                      maximum((length(bound_data(v)) for v in sources.leaves); init = 0))
    n == 0 && return nothing
    # A bound singleton broadcasts to every cell: it is shared, not a column.
    filter!(c -> !(length(last(c)) == 1 && n != 1), columns)
    _all_of(c -> length(last(c)) == n, columns) || return nothing
    _all_of(q -> length(index_data(last(q))) == n, gathers) || return nothing
    _all_of(v -> length(bound_data(v)) == n, sources.leaves) || return nothing

    # Rows differ in their gather indices and in the bound vectors the cell
    # reads; a bound vector it does not read only sets the domain.
    read = Set{ValueId}(canon_id(inner.graph, v.id) for v in inner.want)
    for r in Iterators.reverse(inner.recipes)
        _any_of(v -> canon_id(inner.graph, v.id) in read, r.outputs) &&
            union!(read, _operand_ids(inner.graph, r.inputs))
    end
    reads(index) = canon_id(inner.graph, inner.have[index].id) in read
    indices_key = _tuple(index_data(q) for (_, q) in gathers)
    keys, contents = AbstractVector[], AbstractVector[]
    for (i, data) in columns
        reads(i) || continue
        push!(_cell_content_key(data, inner, i) ? contents : keys, data)
    end
    append!(keys, bound_data(v) for v in sources.leaves)
    groups = _cell_groups(_tuple(keys), indices_key, _tuple(contents), n)
    (; lanes, counts) = groups
    weighted = _cell_weight_pays(n, length(lanes), inner, log_mass)
    # Weighting removes duplicate rows; gather runs can still share loads
    # and reverse accumulations among the representatives of different rows.
    # A plate whose gathers already have runs needs more copies to pay
    # (`_cell_weight_over_runs_pays`): on 12,573 Radon rows with 8,311
    # distinct ones, weighting plus runs cost 9 to 14% in the density.
    original_runs = _any_of(gathers) do (_, q)
        q.op === _readonly_gather_runs && known[canon_id(g, q.inputs[3].id)][4]
    end
    if weighted && original_runs && !_cell_weight_over_runs_pays(n, length(lanes))
        weighted = false
    end
    # Rows that differ keep the plate as it is, with the runs its gathers
    # already have in the authored order.
    weighted || return nothing
    # So does a plate that bound statistics replace at this binding, grouped
    # or not: its rows run only where the fit is refused.
    marker !== nothing && _ls_pending_replaces(g, have, recipes, pending, known, marker,
        recipe, total, length(lanes)) && return nothing
    # At run time: the column's type is unknown here, and SparseArrays adds a
    # method to the `axes` that a `view` of it asks for.
    indices(q) = _runtime_call(view, index_data(q), lanes)
    # A run partial adds cells before the total sees them. Neither a
    # log-sum-exp nor a sum that needs the original row order can use it.
    ordered = !log_mass && !_cell_weight_proven(recipe) do v
        # A plain dense gather reads one element of its parent. A view or
        # custom array can have its own indexing and broadcast behavior.
        for (i, q) in gathers
            recipe.inputs[i].id == v.id || continue
            parent = port_type(first(q.inputs))
            return parent <: Vector && index_data(q) isa Vector{<:Base.BitInteger} ?
                parent : Any
        end
        port_type(v)
    end
    schedule = log_mass || ordered ? nothing : _cell_gather_schedule(gathers, indices, length(lanes))
    selected = schedule === nothing ? () : schedule.positions
    program = _cell_group_program(g, recipe, sources, want)

    # The rewrite follows from the plate's operation and which operands are
    # vectors and gathers, never from the data, so later bindings that group
    # this plate alike share it (and their compiled template).
    key = (:cell_groups, recipe.id, objectid(op), reducer, ordered, linear_axes !== nothing,
           _tuple(first.(columns)), _tuple(first.(gathers)), selected,
           _tuple(eltype(last(c)) for c in columns), _tuple(eltype(index_data(q)) for (_, q) in gathers),
           _tuple((v.id, eltype(bound_data(v))) for v in program.leaves),
           _tuple((r.id, _tuple(used)) for (r, used) in program.steps),
           _tuple(v.id for v in program.retained))
    rewrite = rewrites === nothing ? nothing : _plate_rewrite(rewrites, key)
    if rewrite === nothing
        replacement = log_mass ? op : _cell_group_kernel(op, ordered)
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
        for v in program.leaves
            get!(compact, canon_id(g, v.id)) do
                value!(g, Symbol(:grouped_, v.name), Vector{eltype(bound_data(v))})
            end
        end
        for (r, _) in program.steps
            v = only(r.outputs)
            compact[canon_id(g, v.id)] = value!(g, Symbol(:grouped_, v.name), valtype(v))
        end
        for v in program.retained
            compact[canon_id(g, v.id)] = value!(g, Symbol(:grouped_, v.name), Any)
        end
        representatives = isempty(program.retained) ? nothing :
            value!(g, Symbol(pointwise.name, :_representatives), Vector{Int})
        multiplicity = value!(g, Symbol(pointwise.name, :_multiplicity), Vector{Int})
        rows = ordered ? value!(g, Symbol(pointwise.name, :_rows), _CellRowOrder) : nothing
        runs = isempty(selected) ? nothing : value!(g, Symbol(pointwise.name, :_index_runs), _IndexRunData)
        output = linear_axes === nothing ? pointwise : value!(g, Symbol(pointwise.name, :_linear), Any)
        rewrite = (; replacement, compact, gathered, representatives, multiplicity, rows, runs, output)
        rewrites === nothing || (rewrite = _plate_rewrite!(rewrites, key, rewrite))
    end
    (; replacement, compact, gathered, representatives, multiplicity, rows, runs, output) = rewrite
    for value in (values(compact)..., values(gathered)..., representatives, multiplicity, rows, runs, output)
        value === nothing && continue
        haskey(g.values, value.id) || (_register!(g, value); g.version += 1)
    end

    expansion = Recipe[]
    function add_constant!(v, data)
        push!(expansion, Recipe(fresh(), (), (v,), _BoundConstant(data), 0.0, nothing, false))
        known[canon_id(g, v.id)] = data
    end
    if runs !== nothing
        starts = schedule.starts
        add_constant!(runs, _index_run_data(starts, push!(starts[2:end] .- 1, length(lanes)), length(lanes)))
    end
    emitted = Set{ValueId}()
    stale = Set{ValueId}()
    function constant!(source::Value, data)
        v = compact[canon_id(g, source.id)]
        push!(stale, canon_id(g, source.id))
        canon_id(g, v.id) in emitted && return v
        push!(emitted, canon_id(g, v.id))
        add_constant!(v, _cell_representatives(data, lanes))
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
    if representatives !== nothing
        add_constant!(representatives, lanes)
        for v in program.retained
            grouped = compact[canon_id(g, v.id)]
            push!(expansion, Recipe(fresh(), (v, representatives), (grouped,),
                                    _readonly_gather, 0.0, nothing, false))
        end
    end
    for v in program.leaves
        constant!(v, bound_data(v))
    end
    for (r, used) in program.steps
        args = _tuple(j in used ? compact[canon_id(g, v.id)] : v for (j, v) in enumerate(r.inputs))
        id = canon_id(g, only(r.outputs).id)
        push!(expansion, Recipe(fresh(), args, (compact[id],), r.op, r.cost, nothing, false, r.source))
        push!(stale, id)
    end
    for i in sources.roots
        arguments[i] = compact[canon_id(g, recipe.inputs[i].id)]
    end
    # Put the count in the same slot as before. Only the deferred sum
    # also binds the inverse, which can differ even for identical counts.
    add_constant!(multiplicity, counts)
    if ordered
        add_constant!(rows, _cell_row_order(groups, n))
        at = findfirst(q -> q === total, pending)
        pending[at] = _ordered_sum_recipe(total, output)
        push!(arguments, multiplicity, rows)
    elseif log_mass
        # Keep the pointwise values numeric. The consumer folds their counts
        # as mass, so all calls in the rewritten plan are executable directly.
        at = findfirst(q -> q === total, pending)
        pending[at] = Recipe(total.id, (output, multiplicity), total.outputs,
            _plate_repeated_logsumexp, total.cost, nothing, false)
    else
        push!(arguments, multiplicity)
        if output !== pointwise
            at = findfirst(q -> q === total, pending)
            pending[at] = Recipe(total.id, (output,), total.outputs, sum,
                total.cost, nothing, false, Expr(:call, :sum, output.name))
        end
    end
    push!(expansion, Recipe(recipe.id, _tuple(arguments), (output,),
        replacement, recipe.cost, nothing, false, recipe.source))
    # The replaced gathers and bound vectors, and what only they read.
    _cell_group_drop_unread!(g, recipes, _runtime_call(vcat, expansion, pending)::Vector, want, stale)
    (; expansion, key)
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
    copied = _graph_copy(g)
    available = copy(have)
    dataonly = Set(cid(v) for v in bound)
    recipes = Recipe[]
    fresh = _FreshIds(p.recipes)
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
                    push!(recipes, Recipe(fresh(), (subtotal, offset), (total,), +, 0.0,
                        nothing, false, Expr(:call, :+, subtotal.name, offset.name)))
                end
                r = Recipe(fresh(), (direct, total, subtotal), r.outputs, _grouped_sum_default, 0.0, nothing, false)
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
