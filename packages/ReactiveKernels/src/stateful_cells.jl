# Element-level invalidation of a compiled reactive state (decision `0opsm1w`).
#
# `touch!(state, x, index)` and `mutate!(f, state, x, index)` say that only
# the elements `index` of the HAVE array `x` changed. An authored plate that
# reads `x` only at its own cell (an iterated argument, never `Ref`-shared)
# then reruns just those cells, at once, through a native kernel of one cell
# (the lowering `plate_cell` uses, prepared on the first such change), and a
# `sum` over the plate can reuse unchanged blocks of cells. Every other
# dependent of `x` is invalidated as usual. Where locality cannot be proved
# the whole value is recomputed on demand.

# One plate whose cells read the HAVE slots `LOCAL` only at their own
# position. `SLOT` is the plate's slot, `INPUTS` the slots of its arguments in
# order, `SUMS` the slots of `sum` over it, and `FREE` whether those sums are
# all it feeds (so its buffer reaches no other value and may be patched in
# place). `kernel[]` is the native kernel of one cell,
# `kernel(position, inputs...)` at a linear position of the plate's domain,
# prepared on the first change that names elements (`_cell_kernel`), so a
# state whose changes never do pays nothing for it. `simplify` and
# `bound_statistics` are the settings the state was prepared with.
struct _CellPlate{SLOT,INPUTS,LOCAL,SUMS,FREE}
    plan::Plan
    recipe::Recipe
    simplify::Bool
    bound_statistics::Bool
    kernel::Base.RefValue{Any}
end

const _CELL_KERNEL_LOCK = ReentrantLock()

# The kernel, or `false` when it could not be prepared: that plate then
# recomputes whole on every change, after one warning naming the error.
@inline function _cell_kernel(plate::_CellPlate)
    kernel = plate.kernel[]
    kernel === nothing ? _prepare_cell_kernel(plate) : kernel
end

@noinline function _prepare_cell_kernel(plate::_CellPlate)
    lock(_CELL_KERNEL_LOCK) do
        prepared = plate.kernel[]
        prepared === nothing || return prepared
        kernel = try
            _with_simplify(plate.simplify) do
                _with_bound_statistics(plate.bound_statistics) do
                    _reactive_cell_kernel(plate.plan, plate.recipe)
                end
            end
        catch err
            err isa InterruptException && rethrow()
            @warn("compiled reactive state: the one-cell kernel of the plate producing " *
                  "$(join((v.name for v in plate.recipe.outputs), ", ")) could not be " *
                  "prepared, so a change to some of its elements recomputes it whole",
                  exception = (err, catch_backtrace()))
            false
        end
        plate.kernel[] = kernel
        kernel
    end
end

# The native kernel of one cell of plate `r`: a one-recipe plan over a copy of
# the graph, as `plate_cell` builds it (the program's own graph keeps its
# version), prepared as `prepare` prepares a cell, so each cell is bitwise the
# plate's. A cell outside the plate's domain throws `BoundsError`.
function _reactive_cell_kernel(plan::Plan, r::Recipe)
    graph = plan.graph
    copied = Graph(copy(graph.values), copy(graph.recipes),
        Dict{ValueId,Vector{Int}}(id => copy(ids) for (id, ids) in graph.producers),
        copy(graph.aliases), graph.version, nothing, copy(graph.checks))
    position = value!(copied, Symbol("#reactive_cell_position"), Int)
    cell = value!(copied, Symbol("#reactive_cell"), valtype(only(r.op.kernel.plan.want)))
    recipe = _add_recipe!(copied, (position, r.inputs...), (cell,),
                          _AuthoredPlateCellOp(r.op, :ignore), r.cost, nothing, false,
                          r.source)
    one = Plan(copied, Value[position, r.inputs...], Value[cell], Recipe[recipe],
               Dict{ValueId,Recipe}(canon_id(copied, cell.id) => recipe), r.cost,
               Recipe[recipe], InputCheck[])
    kernel = _prepare_plan(one)
    # An indexed update stores the cell directly, bypassing the whole
    # plate's getter. Keep the entry before any later call can overwrite it.
    i = findfirst(q -> q.id == r.id, plan.recipes)
    haskey(_reused_recipes(plan), i) ? _KeptOperation(kernel) : kernel
end

_is_reactive_sum(op) = op === sum

# The cell plates of a selected plan: authored plates with one owned output,
# distinct arguments and at least one HAVE argument read only per cell (an
# argument declared as a non-array type cannot be one).
function _reactive_cells(plan::Plan, index, sources::BitVector, dependents)
    graph = plan.graph
    cells = Any[]
    for r in plan.recipes
        r.op isa _AuthoredPlateOp || continue
        length(r.outputs) == 1 || continue
        output = canon_id(graph, only(r.outputs).id)
        _owned_output(plan, r, output) || continue
        inputs = Int[index[canon_id(graph, v.id)] for v in r.inputs]
        allunique(inputs) || continue
        atomic = _plate_atomic(r.op)
        local_slots = Int[]
        for (position, (slot, value)) in enumerate(zip(inputs, r.inputs))
            sources[slot] || continue
            position in atomic && continue
            T = valtype(value)
            (T === Any || T <: AbstractArray) || continue
            push!(local_slots, slot)
        end
        isempty(local_slots) && continue
        slot = index[output]
        sums = Int[]
        for s in plan.recipes
            _is_reactive_sum(s.op) || continue
            length(s.inputs) == 1 && length(s.outputs) == 1 || continue
            index[canon_id(graph, only(s.inputs).id)] == slot || continue
            sum_id = canon_id(graph, only(s.outputs).id)
            _owned_output(plan, s, sum_id) || continue
            push!(sums, index[sum_id])
        end
        free = all(in(sums), dependents[slot])
        push!(cells, _CellPlate{slot,Tuple(inputs),Tuple(local_slots),Tuple(sums),free}(
            plan, r, _simplify(), _bound_statistics(), Ref{Any}(nothing)))
    end
    Tuple(cells)
end

# --- positions ---------------------------------------------------------------

# The elements `index` of the array `source` as positions 1, 2, … of its
# linear order (the plate's cell positions when its axes are the source's),
# in the instance's scratch vector. Bounds are checked here, before anything
# changes.
function _cell_positions!(state::CompiledReactiveState, source, index)
    source isa AbstractArray || throw(ArgumentError(
        "touch! and mutate! at an index need an array HAVE value; got a $(typeof(source))"))
    positions = state.cellstate.positions
    empty!(positions)
    if index isa Union{Integer,CartesianIndex}
        _push_cell_position!(positions, source, index)
    elseif index isa AbstractArray{Bool}
        # A mask names the elements it holds `true` for, as in `source[index]`.
        checkbounds(source, index)
        for (k, chosen) in enumerate(index)
            chosen && push!(positions, k)
        end
    else
        for i in index
            _push_cell_position!(positions, source, i)
        end
    end
    positions
end

_push_cell_position!(positions, source, i::Bool) = throw(ArgumentError(
    "an index of touch! or mutate! is an integer or a CartesianIndex; got $i"))
function _push_cell_position!(positions, source, i::Integer)
    checkbounds(source, i)
    push!(positions, i - first(LinearIndices(source)) + 1)
end
function _push_cell_position!(positions, source, i::CartesianIndex)
    checkbounds(source, i)
    linear = LinearIndices(source)
    push!(positions, linear[i] - first(linear) + 1)
end
_push_cell_position!(positions, source, i) = throw(ArgumentError(
    "an index of touch! or mutate! is an integer or a CartesianIndex; got $(repr(i))"))

# --- touch! at positions ------------------------------------------------------

function _touch_cells!(state::CompiledReactiveState, ::ReactiveValue{I}, positions) where {I}
    state.valid[I] = true
    cells = state.program.cells
    if isempty(cells)
        _invalidate_dependents!(state, I)
        return state
    end
    keep = state.cellstate.keep
    _mark_cells!(state, cells, Val(I))
    _invalidate_dependents!(state, I, keep)
    # From here `keep` holds only the sums a patched plate updates: a plate
    # patched first may feed a later one, whose edge from it must not be
    # skipped.
    _unkeep_cells!(state, cells, Val(I))
    _patch_cells!(state, cells, Val(I), positions)
    state
end

@inline _unkeep_cells!(state, ::Tuple{}, ::Val) = nothing
@inline function _unkeep_cells!(state, cells::Tuple, source::Val)
    _unkeep_cell!(state, first(cells), source)
    _unkeep_cells!(state, Base.tail(cells), source)
end
@inline function _unkeep_cell!(state, ::_CellPlate{C,INPUTS,LOCAL}, ::Val{I}) where {C,INPUTS,LOCAL,I}
    I in LOCAL && (state.cellstate.keep[C] = false)
    nothing
end

@inline _mark_cells!(state, ::Tuple{}, ::Val) = nothing
@inline function _mark_cells!(state, cells::Tuple, source::Val)
    _mark_cell!(state, first(cells), source)
    _mark_cells!(state, Base.tail(cells), source)
end

# A cell plate of `I` is patched when it is valid, not frozen, and its buffer
# has the source's axes (an argument extruded along an axis is read by every
# cell along it).
@inline function _mark_cell!(state, ::_CellPlate{C,INPUTS,LOCAL}, ::Val{I}) where {C,INPUTS,LOCAL,I}
    I in LOCAL || return nothing
    state.valid[C] && !state.frozen[C] || return nothing
    # A value installed by `assign!` recomputes from its recipe on a change.
    _take_override!(state, C) && return nothing
    _cell_axes_match(_tuple_slot(state.slots, Val(C))[], _tuple_slot(state.slots, Val(I))[]) ||
        return nothing
    state.cellstate.keep[C] = true
    state.cellstate.marked[C] = true
    nothing
end

_cell_axes_match(buffer::AbstractArray, source::AbstractArray) = axes(buffer) == axes(source)
_cell_axes_match(buffer, source) = false

@inline _patch_cells!(state, ::Tuple{}, ::Val, positions) = nothing
@inline function _patch_cells!(state, cells::Tuple, source::Val, positions)
    _patch_cell!(state, first(cells), source, positions)
    _patch_cells!(state, Base.tail(cells), source, positions)
end

function _patch_cell!(state, plate::_CellPlate{C,INPUTS,LOCAL,SUMS,FREE},
                      ::Val{I}, positions) where {C,INPUTS,LOCAL,SUMS,FREE,I}
    I in LOCAL || return nothing
    cellstate = state.cellstate
    keep = cellstate.keep
    cellstate.marked[C] || return nothing
    cellstate.marked[C] = false
    # Invalidated on another path from the source: it recomputes whole.
    state.valid[C] || return nothing
    kernel = _cell_kernel(plate)
    if kernel === false
        _invalidate_slot!(state, C)
        _invalidate_dependents!(state, C)
        return nothing
    end
    slot = _tuple_slot(state.slots, Val(C))
    buffer = slot[]
    if cellstate.owned[C] !== buffer
        buffer = copy(buffer)
        slot[] = buffer
        cellstate.owned[C] = FREE ? buffer : nothing
    end
    # A cell that throws leaves the plate to recompute whole on the next read,
    # where the error is raised, exactly as without an index.
    try
        _run_cells!(state, kernel, Val(C), Val(INPUTS), positions)
    catch err
        _invalidate_slot!(state, C)
        _invalidate_dependents!(state, C)
        err isa InterruptException && rethrow()
        return nothing
    end
    if buffer isa Array{Float64} && _cell_sums_live(state, Val(SUMS))
        total = _cell_sum!(cellstate.partials, C, buffer, positions)
        _update_cell_sums!(state, Val(SUMS), total)
    else
        cellstate.partials[C] = nothing
    end
    _invalidate_dependents!(state, C, keep)
    _finish_cell_sums!(state, SUMS)
    nothing
end

@generated function _cell_inputs(slots::Tuple, ::Val{INPUTS}) where {INPUTS}
    Expr(:tuple, (:(getfield(slots, $i)[]) for i in INPUTS)...)
end

_cell_sums_live(state, ::Val{SUMS}) where {SUMS} =
    any(d -> state.valid[d] && !state.frozen[d], SUMS)

# A function barrier on the kernel's type. Its arguments are all references
# or singletons, so the call allocates nothing.
function _run_cells!(state, kernel, ::Val{C}, ::Val{INPUTS}, positions) where {C,INPUTS}
    buffer = _tuple_slot(state.slots, Val(C))[]
    inputs = _cell_inputs(state.slots, Val(INPUTS))
    places = CartesianIndices(buffer)
    for position in positions
        buffer[places[position]] = kernel(position, inputs...)
    end
    nothing
end

# Subtracting a cell from a rounded total cannot recover smaller terms that
# rounded away. Cache the subtrees of Julia's pairwise sum instead. Match the
# split in Base.mapreduce_impl and call it on the original array at each leaf
# so even the SIMD reduction within a block follows an ordinary sum.
const _CELL_SUM_BLOCK = @static if isdefined(Base, :pairwise_blocksize) &&
                                  isdefined(Base, :mapreduce_impl) && isdefined(Base, :add_sum)
    Base.pairwise_blocksize(identity, Base.add_sum)
else
    typemax(Int)  # Use ordinary sum when the pairwise implementation is unavailable.
end

function _cell_sum!(partials, slot, buffer::Array{Float64}, positions)
    n = length(buffer)
    n <= _CELL_SUM_BLOCK && return sum(buffer)
    tree = partials[slot]
    blocks = cld(n, _CELL_SUM_BLOCK)
    if tree === nothing
        # The deepest level has room for the next power of two leaves. An
        # uneven split can leave holes at that level, which are never read.
        tree = Vector{Float64}(undef, 2 * nextpow(2, blocks) - 1)
        partials[slot] = tree
        return _refresh_cell_sum!(tree, buffer, 1, 1, n, 0)
    end
    # All cells have already been patched. Bound a large batch by the cost
    # of one traversal, including when positions are repeated.
    if length(positions) >= blocks
        return _refresh_cell_sum!(tree, buffer, 1, 1, n, 0)
    end
    for position in positions
        _refresh_cell_sum!(tree, buffer, 1, 1, n, position)
    end
    tree[1]
end

# Position zero visits both children to build the entire tree. A single
# edit visits only its own child and reads the cached sum of its sibling.
function _refresh_cell_sum!(tree, buffer, node, lo, hi, position)
    if hi - lo < _CELL_SUM_BLOCK
        return tree[node] = Base.mapreduce_impl(identity, Base.add_sum, buffer, lo, hi)
    end
    mid = lo + ((hi - lo) >> 1)
    if position <= mid
        _refresh_cell_sum!(tree, buffer, 2node, lo, mid, position)
    end
    if position == 0 || position > mid
        _refresh_cell_sum!(tree, buffer, 2node + 1, mid + 1, hi, position)
    end
    tree[node] = tree[2node] + tree[2node + 1]
end

@generated function _update_cell_sums!(state, ::Val{SUMS}, total) where {SUMS}
    Expr(:block, (:(_update_cell_sum!(state, Val($d), total)) for d in SUMS)..., nothing)
end

function _update_cell_sum!(state, ::Val{D}, total) where {D}
    state.valid[D] && !state.frozen[D] || return nothing
    _take_override!(state, D) && return nothing
    slot = _tuple_slot(state.slots, Val(D))
    slot[] isa Float64 || return nothing
    slot[] = total
    state.cellstate.keep[D] = true
    nothing
end

function _finish_cell_sums!(state, sums::Tuple)
    keep = state.cellstate.keep
    for d in sums
        keep[d] || continue
        keep[d] = false
        _invalidate_dependents!(state, d)
    end
end

# --- escapes, overrides and copies ------------------------------------------

# `assign!` and `freeze!` with a value install a value that is not the
# recipe's: a later change must recompute the slot, not patch that value.
@inline function _note_override!(state::CompiledReactiveState, slot::Int)
    cells = state.cellstate
    isempty(cells.override) && return nothing
    cells.override[slot] = true
    cells.partials[slot] = nothing
    nothing
end

@inline function _take_override!(state, slot::Int)
    override = state.cellstate.override
    override[slot] || return false
    override[slot] = false
    true
end

@inline _escape_cells!(state, ::Tuple{}, ::Val) = nothing
@inline function _escape_cells!(state, cells::Tuple, slot::Val)
    _escape_cell!(state, first(cells), slot)
    _escape_cells!(state, Base.tail(cells), slot)
end
@inline function _escape_cell!(state, ::_CellPlate{C}, ::Val{I}) where {C,I}
    C == I && (state.cellstate.owned[C] = nothing)
    nothing
end

# Copies acquire their own plate buffers and build their own partial sums
# on the first indexed edit.
function _copy_cellstate(cells::_CellState)
    destination = _CellState(length(cells.keep), !isempty(cells.keep))
    copyto!(destination.override, cells.override)
    destination
end

function _copyto_cellstate!(destination::_CellState, source::_CellState)
    copyto!(destination.override, source.override)
    fill!(destination.owned, nothing)
    fill!(destination.partials, nothing)
    destination
end
