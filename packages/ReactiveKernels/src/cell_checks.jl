# The input checks (`InputCheck`) of a kernel that a plate cell or a scan step calls.
#
# A check belongs to the call, so it runs in every cell. Where all its arguments
# are values that the cells share, each cell would ask the same, so it runs once
# ahead of the plate instead (`_check_nonempty_cells`), and the cell is the one it is
# without the check.
#
# Any other check stays in the cell, as a statement that returns the checked value
# (`_checked_value!`). Its readers follow it, and the passes that move, split or store
# the statements of a cell treat it as one that can throw.

# `check(values...)` where the plate or scan runs a cell. `Val(:cells)` precedes the
# `values` and follows the arguments the cells run over: one without entries leaves the
# plate without cells.
@inline _check_nonempty_cells(check::F, ::Val{:cells}, values::Vararg{Any,N}) where {F,N} =
    (check(values...); nothing)
@inline function _check_nonempty_cells(check::F, over, values::Vararg{Any,N}) where {F,N}
    _without_cells(over) || _check_nonempty_cells(check, values...)
    nothing
end
@inline _without_cells(x::Union{AbstractArray,Tuple}) = isempty(x)
@inline _without_cells(::Number) = false
@inline _without_cells(x) = any(isempty, axes(Base.broadcastable(x)))

# A plate or scan, and the checks of its cells that run ahead of it. Their arguments
# are literals or positions among the operation's arguments. `over` are the positions
# that the cells run over.
struct _CellArgument
    position::Int
end
struct _CellCheck
    input::_CellArgument
    f::Any
    args::Vector{Any}
end
struct _CheckedCells
    op::Any
    over::Vector{Int}
    checks::Vector{_CellCheck}
end
_checked_cells(@nospecialize(op), over, checks) =
    isempty(checks) ? op : _CheckedCells(op, over, checks)

# `spec`, the cell of a plate or the step of a scan, without the checks that read only
# arguments at the positions `shared`, and those checks. The remaining cell is planned
# again: a cut computes what its checks read, also where nothing else reads it.
function _shared_cell_checks(spec::KernelSpec, shared)
    lifted = _CellCheck[]
    _any_of(c -> !_authored_check(c.f), spec.graph.checks) || return spec, lifted
    p = plan(spec)
    g = p.graph
    positions = Dict{ValueId,Int}(canon_id(g, p.have[k].id) => k for k in shared)
    # The argument itself, also where the call hands it on under a name of its own.
    argument(a) = a
    argument(v::Value) = argument(canon_id(g, v.id))
    function argument(id::ValueId)
        while !haskey(positions, id)
            r = get(p.producer, id, nothing)
            r !== nothing && r.op === identity && length(r.inputs) == 1 &&
                _assigned_type(only(r.outputs)) === Any || return missing
            id = canon_id(g, only(r.inputs).id)
        end
        _CellArgument(positions[id])
    end
    left = filter(g.checks) do c
        !_authored_check(c.f) && c in p.checks || return true
        input, args = argument(canon_id(g, c.input)), Any[argument(a) for a in c.args]
        (ismissing(input) || _any_of(ismissing, args)) && return true
        push!(lifted, _CellCheck(input, c.f, args))
        false
    end
    isempty(lifted) && return spec, lifted
    KernelSpec(_graph_copy(g; checks = left), spec.ports, spec.port_order, spec.have_names,
               spec.want_names, spec.call_signature), lifted
end

# The checks of `cells` in the graph of its plate or scan, whose arguments are `ins`.
function _add_cell_checks!(graph::Graph, ins, cells::_CheckedCells)
    over = Value[]
    foreach(k -> _cell_domain!(over, graph, ins[k]), cells.over)
    for c in cells.checks
        input = ins[c.input.position].id
        values = Any[a isa _CellArgument ? ins[a.position] : a for a in c.args]
        push!(graph.checks, isempty(over) ? InputCheck(input, c.f, Tuple(values), false, true) :
            InputCheck(input, _check_nonempty_cells,
                       (c.f, over..., Val(:cells), values...), false, true))
    end
    graph
end
# The values that decide whether a plate over `v` has cells. A plate has a cell for each
# of its own, so its result is not among them: reading it would keep it from being
# computed in the cells that read it.
function _cell_domain!(over::Vector{Value}, graph::Graph, v::Value)
    made = producers_of(graph, v.id)
    r = length(made) == 1 ? graph.recipes[only(made)] : nothing
    if r !== nothing && r.op isa _AuthoredPlateOp
        atomic = typeof(r.op).parameters[2]
        for (k, x) in enumerate(r.inputs)
            k in atomic || _cell_domain!(over, graph, x)
        end
    elseif !(valtype(v) <: Number)
        _any_of(x -> canon_id(graph, x.id) == canon_id(graph, v.id), over) || push!(over, v)
    end
    over
end

# The statement that returns `value` once the check `c` has accepted its arguments. It is
# source like the author's own, so every lowering and target reads it as it reads theirs.
function _checked_value!(g::Graph, checked::Value, value::Value, c::InputCheck)
    id(v) = canon_id(g, v.id)
    operands = unique(id, pushfirst!(Value[a for a in c.args if a isa Value], value))
    # Fixed names: the compiled code of a source is shared by its text.
    name = Dict{ValueId,Symbol}(id(v) => Symbol(:operand_, k) for (k, v) in enumerate(operands))
    source = Expr(:block, _input_check_call(c, (a isa Value ? name[id(a)] : a for a in c.args)...),
                  name[id(value)])
    op = _partial_source_op(:input_check, Symbol(), Symbol[name[id(v)] for v in operands], source,
                            parentmodule(c.f))
    _add_recipe!(g, Tuple(operands), (checked,), op, 0.0, nothing, false, source)
end

# The plan `p` of a cell, a step or a branch arm, whose readers of a checked value read it
# from its check (`_checked_value!`). `shared` are the canonical ids of its inputs that every
# cell shares, where the caller knows them.
function _checked_cell_values(p::Plan, shared = ())
    checks = filter(c -> !_authored_check(c.f), p.checks)
    isempty(checks) && return p
    g = _graph_copy(p.graph; checks = filter(c -> !(c in checks), p.graph.checks),
                    own_producers = true)
    recipes, want = copy(p.recipes), copy(p.want)
    foreach(c -> recipes = _read_checked!(g, recipes, want, c, shared), checks)
    _partial_subplan(g, p.have, want, recipes)
end

function _read_checked!(g::Graph, recipes::Vector{Recipe}, want::Vector{Value}, c::InputCheck, shared)
    id(v) = canon_id(g, v.id)
    producer = _producers(g, recipes)
    args = Value[a for a in c.args if a isa Value]
    # What the check's arguments are computed from reads the value unchecked.
    asked = _all_before((producer[id(a)].id for a in args if haskey(producer, id(a))),
                        _recipe_predecessors(g, recipes, producer))
    checked = Set{ValueId}((canon_id(g, c.input),))
    reads(r) = true
    # Where the cells share the value but not every argument, a check of the value itself
    # would make each cell repeat the shared work on it. There, the check holds back what
    # the cell's own statements read of that work.
    common = Set{ValueId}(shared)
    for r in recipes
        _all_of(in(common), _operand_ids(g, r.inputs)) && union!(common, _operand_ids(g, r.outputs))
    end
    if only(checked) in common && !_all_of(a -> id(a) in common, args)
        for r in recipes
            _all_of(in(common), _operand_ids(g, r.inputs)) && _any_of(in(checked), _operand_ids(g, r.inputs)) &&
                union!(checked, _operand_ids(g, r.outputs))
        end
        reads = r -> !_all_of(in(common), _operand_ids(g, r.inputs))
    end
    readers = Set{Int}(r.id for r in recipes if !(r.id in asked) && reads(r))
    # As loops: `unique` over ids whose type inference loses would walk the keys of a
    # set of unknown type, which DataStructures extends (construction_iteration.jl).
    held, seen = ValueId[], Set{ValueId}()
    hold!(cid) = cid in checked && !(cid in seen) && (push!(seen, cid); push!(held, cid))
    for r in recipes
        r.id in readers && _each(hold!, _operand_ids(g, r.inputs))
    end
    _each(v -> hold!(id(v)), want)
    # Nothing but the arguments reads the value: the cell's result waits for the check.
    isempty(held) && (push!(held, id(first(want))); empty!(readers))
    replaced = Dict{ValueId,Value}()
    recipes = copy(recipes)
    for cid in held
        value = g.values[cid]
        replaced[cid] = value!(g, value.name, valtype(value))
        read = Set{ValueId}((cid, (id(a) for a in args)...))
        after = something(findlast(r -> _any_of(o -> id(o) in read, r.outputs), recipes), 0)
        insert!(recipes, after + 1, _checked_value!(g, replaced[cid], value, c))
    end
    substitute(v) = get(replaced, id(v), v)
    for (k, r) in enumerate(recipes)
        r.id in readers && _any_of(v -> haskey(replaced, id(v)), r.inputs) || continue
        recipes[k] = Recipe(r.id, Tuple(_input_list(substitute, r.inputs)), r.outputs, r.op, r.cost,
                            r.cse_key, r.effectful, r.source)
        r.id in eachindex(g.recipes) && (g.recipes[r.id] = recipes[k])
    end
    map!(substitute, want, want)
    # A reader ahead of the arguments moves behind the check.
    needs = _recipe_predecessors(g, recipes, _producers(g, recipes))
    order = first(_availability_order(eachindex(recipes), Set{Int}(), i -> needs[recipes[i].id],
                                      i -> (recipes[i].id,)))
    recipes[order]
end

# The step of a scan, whose inputs at the positions `shared` are the same in every step.
function _prepare_step(spec::KernelSpec, shared)
    _any_of(c -> !_authored_check(c.f), spec.graph.checks) || return _prepare_inner(spec)
    p = plan(spec)
    p = _checked_cell_values(p, (canon_id(p.graph, p.have[k].id) for k in shared))
    _as_inner_program(_deferring_unbound_names, () -> prepare(p))
end
