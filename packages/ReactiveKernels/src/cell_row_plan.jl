# `plate_cell` and `plate_partition` for the source targets: a plan in which
# every value a cell reads only at its own rows is a recipe that says so. Which
# values those are is the native plan's decision (`_lowering_cell_rewrites`).
# A target gives each producer a deferred read, and runs the plate's body at
# one position (`_CellSelection`) or at the rows of a label (`_CellSum`).
struct _CellProducer
    recipe::Recipe
    form::_CellForm
end
struct _CellSelection
    plate::_AuthoredPlateOp
end
struct _CellSum
    plate::_AuthoredPlateOp
end
_readable_callee(::_CellSelection) = :plate_cell
_readable_callee(::_CellSum) = :partition_sum
_readable_callee(op::_CellProducer) = _readable_callee(op.recipe.op)
const _PartitionOps = Union{_PartitionTable,_PartitionOrder,_PartitionCells,_PartitionLabel,_PartitionLanes,_PartitionLane}

_has_plate_cells(p) = _any_of(r -> r.op isa _AuthoredPlateCellOp, p.recipes)

# An index the cell passes write into a plan (the 3 of `x[3]`, the one-row axis
# `1:1`) is part of the program: the targets read it as that literal. `given`
# are the constants of the plan before those passes, which are bound data.
function _cell_index_literal(r::Recipe, given)
    r.op isa _BoundConstant && r.op.value isa Union{Integer,AbstractUnitRange{<:Integer}} || return nothing
    any(q -> q.id == r.id && q.op === r.op, given) && return nothing
    value = r.op.value
    literal = value isa Integer ? value : :($(first(value)):$(last(value)))
    op = _partial_source_op(:cell_index, :literal, Symbol[], literal, @__MODULE__)
    Recipe(r.id, (), r.outputs, op, r.cost, nothing, false, literal)
end

# An entry requesting the whole plate may share the same graph, so rewrite each
# entry before looking for shareable recipes. `refuse(parts...)` raises the
# target's emission error.
function _cell_row_plan(refuse, p::Plan, types)
    rewrites() = _lowering_cell_rewrites(p, Tuple(types); folds = false, pushdowns = true,
                                         outline = true)
    q, cells = rewrites()
    # A target runs no index program: a value whose body has one is planned again
    # without, and reads the array whole. The first plan has judged `locality`, so
    # `:error` refuses an array without a row form (`cumsum(x)`) as natively.
    cells !== nothing && _any_of(id -> :program_gather in cells.forms[id].roles, cells.recipes) &&
        ((q, cells) = task_local_storage(rewrites, _CELL_INDEX_PROGRAMS, :none))
    given = filter(r -> r.op isa _BoundConstant, p.recipes)
    recipes = map(q.recipes) do r
        literal = _cell_index_literal(r, given)
        literal === nothing || return literal
        op = if r.op isa _AuthoredPlateCellOp
            r.op.plan === nothing || refuse("a partition with a plan (`plan = $(repr(r.op.plan))`) has no ",
                "translation: leave `plan` out, the rows of each label are found once per data set without it")
            r.op.rows ? _CellSum(r.op.plate) : _CellSelection(r.op.plate)
        elseif r.id in cells.recipes
            _CellProducer(r, cells.forms[r.id])
        else
            return r
        end
        Recipe(r.id, r.inputs, r.outputs, op, r.cost, nothing, r.effectful, r.source)
    end
    by_id = Dict(r.id => r for r in recipes)
    producer = Dict(id => by_id[r.id] for (id, r) in q.producer)
    Plan(q.graph, q.have, q.want, recipes, producer, q.cost, q.candidates, p.checks)
end

# Whether a target can read a producer of this form at one row by applying its
# own operation to the entries of its operands there.
_pointwise_cell_form(form) = form.kind in (:pointwise, :identity) && form.rowmap === nothing &&
    isempty(_cell_extra_parts(form)) &&
    all(role -> role in (:leaf, :index, :whole, :scalar, :gather, :linear_gather), form.roles)
"""
    _row_recipe(r, form, held; one = GlobalRef(Base, :Ref)) -> Recipe

The pointwise producer `r` as its operation applies to the entries at one row. A
dotted call takes each of them as one element. An entry that is an array it would
run over instead: `sum.(cells)` would sum each number of the cell. So each operand
in `held`, by position, is written as one element, `sum.(Ref(cells))`, and so are
a gather from it, `sum.(Ref(A[I]))`, and a dotted call of it inside another,
`sum.(Ref(x .* Ref(cells)))`. That is `r` itself where `held` is empty or where
`r` has no dotted call (a plate, or a gather `A[I]` alone).
"""
function _row_recipe(r::Recipe, form::_CellForm, held; one = GlobalRef(Base, :Ref))
    dotted = form.kind === :pointwise && form.literal !== :gather && r.op isa _KernelSourceOp
    dotted && !isempty(held) || return r
    source, params, mod = _cell_source(r; outlined = true)
    # A form gives an input one role: a gather's source is no operand itself.
    gathered(j) = form.roles[j] in (:gather, :linear_gather)
    sources = Set{Symbol}(params[j] for j in held if gathered(j))
    operands = Set{Symbol}(params[j] for j in held if !gathered(j))
    body = _held_as_one(source, operands, sources, one)
    op = _partial_source_op(kernel_sourceop_token(r.op), :_row, params, body, mod;
                            form = kernel_sourceop_form(r.op))::_KernelSourceOp
    Recipe(r.id, r.inputs, r.outputs, op, r.cost, nothing, r.effectful, body)
end
# `inside`: whether `ex` is an operand of a dotted call.
function _held_as_one(ex, operands, sources, one, inside = false)
    ex isa Symbol && return ex in operands ? Expr(:call, one, ex) : ex
    ex isa Expr || return ex
    # A gather names its source first: `A[I]`, `view(A, I)`.
    from = ex.head === :ref ? 1 : ex.head === :call ? 2 : 0
    0 < from < length(ex.args) && ex.args[from] in sources && return Expr(:call, one, ex)
    dotted = _cell_dotted_call(ex) || ex.head in (Symbol(".&&"), Symbol(".||")) ||
        ex.head === :call && _broadcast_operator_callee(ex.args[1]) !== nothing
    within = dotted || inside && ex.head === :tuple
    args = Any[_held_as_one(arg, operands, sources, one, within) for arg in ex.args]
    made = Expr(ex.head, args...)
    inside && dotted && args != ex.args ? Expr(:call, one, made) : made
end
# The operands of a producer that `_row_recipe` holds: those whose entry, of type
# `entry_type(j)`, may be something else than what a dotted call takes as one.
_held_operands(entry_type, form::_CellForm) =
    Int[j for (j, role) in enumerate(form.roles)
        if role in (:leaf, :gather, :linear_gather) && !(entry_type(j) <: _CELL_ONE_ELEMENT)]
# `vcat(a)` of one operand: its rows are those of `a`, and a number is one row.
# The index of a scalar read `x[i]` in the cells of a partition is one.
_one_part_cell_form(form) = form.kind === :vcat && length(form.parts) == 1 && length(form.leaves) == 1
# Whether a recipe is a gather `x[i]` and nothing else.
_cell_gather_alone(r::Recipe) = _has_source(r) && Meta.isexpr(r.source, :ref, 2)
