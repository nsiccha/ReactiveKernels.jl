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

_has_plate_cells(p) = any(r -> r.op isa _AuthoredPlateCellOp, p.recipes)

# An entry requesting the whole plate may share the same graph, so rewrite each
# entry before looking for shareable recipes. `refuse(parts...)` raises the
# target's emission error.
function _cell_row_plan(refuse, p::Plan, types)
    q, cells = _lowering_cell_rewrites(p, Tuple(types); folds = false, pushdowns = true,
                                       outline = true)
    recipes = map(q.recipes) do r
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
    Plan(q.graph, q.have, q.want, recipes, producer, q.cost, q.candidates, q.checks)
end

# Whether a target can read a producer of this form at one row by applying its
# own operation to the entries of its operands there.
_pointwise_cell_form(form) = form.kind in (:pointwise, :identity) && form.rowmap === nothing &&
    isempty(_cell_extra_parts(form)) &&
    all(role -> role in (:leaf, :index, :whole, :scalar, :gather, :linear_gather), form.roles)
# Whether a recipe is a gather `x[i]` and nothing else.
_cell_gather_alone(r::Recipe) = _has_source(r) && Meta.isexpr(r.source, :ref, 2)
