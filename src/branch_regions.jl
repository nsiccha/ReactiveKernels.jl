# Lazy top-level branches whose arms hold their own regions.
#
# A recipe whose right-hand side is a top-level lazy branch keeps its
# structure as a `_KernelBranch` (core.jl). The native lowering calls it as one
# operation: its arms are closures, and a child kernel an arm calls is prepared
# on its own (`_KernelPreparedChild`, authoring.jl) when it holds a plate or a
# scan. That child then fills fresh storage at every call: its scan history
# and its dotted calls take no lane buffer or cache of the enclosing kernel,
# so a kernel that only selects between two such passes allocates on every
# evaluation, primal and gradient alike, where either pass alone does not.
#
# An ordinary branch keeps each leaf arm's graph (`then_spec`/`else_spec`,
# `_kernel_expand`'s `ordinary_branch_arms`), authored as a kernel whose body
# is that arm: a child it calls is spliced there as recipes. Before native
# lowering (`_branch_regions`), a branch with an arm graph holding a plate,
# a scan or an embedded kernel becomes a `_BranchRegion`: one plan per arm,
# whose recipes are the arm graph's, cloned into the enclosing graph over the
# branch's inputs, as a statistics region keeps its two plans
# (`_LSRegion`, bound_statistics.jl). The lowering emits
#
#     if condition(args...)
#         <the then arm's program>
#     else
#         <the else arm's program>
#     end
#
# so only the taken arm runs, and each arm's values take the storage the same
# recipes would take outside a branch: lane buffers, step caches, typed
# locals (`_nonallocating_program`). An arm without such a graph stays its
# closure, as one recipe of its arm plan; a nested branch is the arm plan's
# one recipe, converted again. Every other branch, and every consumer that
# reads the operation rather than lowering it natively (JAX, C++, partial
# evaluation, plate cells), keeps the branch operation as it is: the region
# is made only by the two native entry points, `prepare` and
# `_nonallocating_program`, from the plan they lower.

"""
    _BranchRegion

A lazy top-level branch lowered from its arms' plans (`_branch_regions`).
`branch` is the authored `_KernelBranch`, whose `condition` the program
calls; `op` is the recipe's original operation, which plan and type
consumers call as before.
"""
struct _BranchRegion{B,O}
    branch::B
    op::O
    then_plan::Plan
    else_plan::Plan
end
(r::_BranchRegion)(args...) = r.op(args...)

# Whether an arm graph holds work the closure call takes its own storage for:
# an authored plate or scan, or a prepared kernel spliced in whole.
_branch_arm_has_region(::Nothing) = false
function _branch_arm_has_region(@nospecialize(arm))
    arm isa _KernelBranch && return _branch_has_region(arm)
    false
end
function _branch_spec_has_region(@nospecialize(spec))
    spec === nothing && return false
    _any_of(q -> q.op isa Union{_AuthoredPlateOp,_AuthoredScanOp} ||
             _embedded_kernel(q.op) !== nothing, _plate_arm_plan(spec).recipes)
end
function _branch_has_region(@nospecialize(branch::_KernelBranch))
    _branch_spec_has_region(getfield(branch, :then_spec)) ||
        _branch_spec_has_region(getfield(branch, :else_spec)) ||
        _branch_arm_has_region(getfield(branch, :then_arm)) ||
        _branch_arm_has_region(getfield(branch, :else_arm))
end

"""
    _branch_regions(p::Plan) -> Plan

`p` with each top-level lazy branch whose arm graphs hold a plate, a scan or an
embedded kernel replaced by a `_BranchRegion` (see the file header). The arm
plans live in a copy of `p`'s graph, which the result carries; `p` and its
graph are unchanged. Returns `p` itself when no branch qualifies.
"""
function _branch_regions(p::Plan)
    any(_branch_region_candidate, p.recipes) || return p
    g = p.graph
    copied = Graph(copy(g.values), copy(g.recipes), copy(g.producers),
                   copy(g.aliases), g.version, nothing, copy(g.checks))
    next_id = Ref(minimum((q.id for q in p.recipes); init = 0) - 1)
    fresh() = (id = next_id[]; next_id[] -= 1; id)
    changed = false
    recipes = Recipe[]
    for r in p.recipes
        region = _branch_region_candidate(r) ?
            _branch_region_recipe(copied, r, p.checks, fresh) : nothing
        region === nothing ? push!(recipes, r) : (push!(recipes, region); changed = true)
    end
    changed || return p
    producer = Dict(canon_id(copied, v.id) => r for r in recipes for v in r.outputs)
    Plan(copied, p.have, p.want, recipes, producer, p.cost, p.candidates, p.checks)
end

Base.@nospecializeinfer function _branch_region_candidate(r::Recipe)
    op = r.op
    op isa _KernelSourceOp || return false
    branch = getfield(op, :f)
    branch isa _KernelBranch || return false
    length(r.outputs) == 1 && !r.effectful && _branch_has_region(branch)
end

# The region of branch recipe `r` over `copied`, or `nothing` when an arm
# cannot be cloned (its graph reads a value the recipe does not pass, or an
# input check of its own could not keep its boundary): that branch keeps its
# operation.
function _branch_region_recipe(copied::Graph, r::Recipe, outer_checks, fresh)
    branch = getfield(r.op, :f)
    names = _recipe_source_names(r)
    parts = _kernel_branch_parts(r.source)
    arm(side) = _branch_arm_plan(copied, r, branch, side, names,
        parts === nothing ? nothing : parts[side === :then ? 2 : 3], outer_checks, fresh)
    then_plan = arm(:then)
    then_plan === nothing && return nothing
    else_plan = arm(:else)
    else_plan === nothing && return nothing
    Recipe(r.id, r.inputs, r.outputs, _BranchRegion(branch, r.op, then_plan, else_plan),
           r.cost, r.cse_key, r.effectful, r.source)
end

# One arm's plan over the branch recipe's inputs, producing its output.
Base.@nospecializeinfer function _branch_arm_plan(copied::Graph, r::Recipe,
        @nospecialize(branch), side::Symbol, names, source, outer_checks, fresh)
    then = side === :then
    positions = (typeof(branch)::DataType).parameters[then ? 2 : 3]
    arm = getfield(branch, then ? :then_arm : :else_arm)
    spec = getfield(branch, then ? :then_spec : :else_spec)
    recipes = if spec !== nothing
        _plate_branch_arm_recipes!(copied, spec, r, names, fresh; regions = true)
    else
        # The closure itself, over the inputs it reads (every input for a
        # nested branch, whose own arms select theirs).
        token, form = kernel_sourceop_token(r.op), kernel_sourceop_form(r.op)
        arm_op = _KernelSourceOp(Val(Symbol(token, :_, side)), Val(form), arm,
            nothing, nothing, _kernel_endpoint_source_module(r.op))
        Recipe[Recipe(fresh(), Tuple(r.inputs[i] for i in positions), r.outputs,
                      arm_op, r.cost, nothing, false,
                      source === nothing ? _NO_KERNEL_SOURCE : source)]
    end
    recipes === nothing && return nothing
    have = unique(v -> canon_id(copied, v.id), Value[r.inputs[i] for i in positions])
    template = Plan(copied, have, collect(Value, r.outputs), recipes,
                    Dict{ValueId,Recipe}(), 0.0, recipes, InputCheck[])
    armplan = _partial_subplan(template, have, collect(Value, r.outputs), recipes)
    # The enclosing plan checks its own inputs before the branch; the arm runs
    # only the checks of its own graph, and only when it is taken.
    checks = InputCheck[c for c in armplan.checks if !(c in outer_checks)]
    armplan = Plan(armplan.graph, armplan.have, armplan.want, armplan.recipes,
                   armplan.producer, armplan.cost, armplan.candidates, checks)
    # A nested branch in this arm becomes a region of its own.
    _branch_regions(armplan, copied, fresh)
end

# `_branch_regions` within an arm: the arm's plan already lives in the copied
# graph, so its nested regions are cloned there with the same recipe ids.
function _branch_regions(p::Plan, copied::Graph, fresh)
    any(_branch_region_candidate, p.recipes) || return p
    recipes = Recipe[]
    for r in p.recipes
        region = _branch_region_candidate(r) ?
            _branch_region_recipe(copied, r, p.checks, fresh) : nothing
        push!(recipes, region === nothing ? r : region)
    end
    producer = Dict(canon_id(copied, v.id) => r for r in recipes for v in r.outputs)
    Plan(copied, p.have, p.want, recipes, producer, p.cost, p.candidates, p.checks)
end

# The program of a region: its arms' programs, each embedded in one arm of an
# `if` on the branch's condition, over the region's inputs and the lane slots
# of `recycle`. Table slot 1 is the branch's own entry, then each arm's slots in
# turn. `input_types`, the types the enclosing lowering's exemplars prove for
# its values (or `nothing` without exemplars), types each arm's inputs, as a
# statistics region's arms are typed (`_ls_region_exemplar_types`).
function _branch_region_program(region::_BranchRegion, r::Recipe, g::Graph,
                                input_types; recycle = Pair{ValueId,Symbol}[],
                                value_ids = nothing, kwargs...)
    CI = (typeof(region.branch)::DataType).parameters[1]
    params = Symbol[Symbol(:branch_input_, i) for i in eachindex(r.inputs)]
    by_id = Dict{ValueId,Symbol}()
    for (name, v) in zip(params, r.inputs)
        get!(by_id, canon_id(g, v.id), name)
    end
    lanes = last.(recycle)
    result = gensym(:branch_result)
    # A non-allocating program's plate lanes (`_PLATE_LANES`): the plates in an
    # arm's cells and spliced kernels keep them as the same recipes would
    # outside the branch. The arms live in the enclosing graph, whose value
    # types (`_nonalloc_value_types`) include theirs.
    plate_lanes = get(task_local_storage(), _PLATE_LANES, nothing)
    statements(armplan, offset) = begin
        ids = value_ids === nothing ? nothing : Dict{Symbol,ValueId}()
        types = input_types === nothing ? nothing :
            _tuple(get(input_types, canon_id(g, v.id), valtype(v)) for v in armplan.have)
        ast, constants, ops, recipes = _lower_with_ops(armplan; recycle,
            value_ids = ids, exemplar_types = types, plate_lanes, kwargs...)
        args = Any[by_id[canon_id(g, v.id)] for v in armplan.have]
        body = _embedded_statements(ast, [args; lanes], result, offset;
                                    source_ids = ids, value_ids)
        (; body, constants, ops, recipes)
    end
    first_arm = statements(region.then_plan, 1)
    second_arm = statements(region.else_plan, 1 + length(first_arm.ops))
    condition = Expr(:call,
        Expr(:call, GlobalRef(Core, :getfield), Expr(:ref, _CALLABLES_ARG, 1),
             QuoteNode(:condition)),
        (params[i] for i in CI)...)
    ast = Expr(:function, Expr(:tuple, _CONSTANTS_ARG, _CALLABLES_ARG, params..., lanes...),
        Expr(:block,
             Expr(:if, condition, Expr(:block, first_arm.body...),
                  Expr(:block, second_arm.body...)),
             Expr(:return, result)))
    # Slot 1 holds what the table holds for the branch's own operation: the
    # `_KernelBranch` (`_lowering_tables`), whose `condition` the body calls.
    branch_recipe = Recipe(r.id, r.inputs, r.outputs, region.op, r.cost,
                           r.cse_key, r.effectful, r.source)
    ast, (_source_constant(region.branch), first_arm.constants..., second_arm.constants...),
        (region.branch, first_arm.ops..., second_arm.ops...),
        (branch_recipe, first_arm.recipes..., second_arm.recipes...)
end

# The two plans a region recipe is lowered from, or `nothing` for any other
# operation; the non-allocating program types, stores and checks their values
# as its own (`_nonalloc_value_types`, `_nonalloc_lanes`).
_region_arms(@nospecialize(op)) = nothing
_region_arms(op::_LSRegion) = (op.fast, op.literal)
_region_arms(op::_BranchRegion) = (op.then_plan, op.else_plan)
_region_with_arms(op::_LSRegion, first::Plan, second::Plan) =
    _LSRegion(first, second, op.statistics, op.guarded, op.kernel)
_region_with_arms(op::_BranchRegion, first::Plan, second::Plan) =
    _BranchRegion(op.branch, op.op, first, second)
