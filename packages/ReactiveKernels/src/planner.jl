# have/want planning: select the minimum-cost executable set of recipes turning
# `have` into `want`, accounting for shared work and multi-output producers.
#
# The search is an exact branch-and-bound over the backward-reachable recipe
# frontier, including external producers needed to ground cyclic alternatives.
# Costs are additive and non-negative (gist §7); shared alternatives can still
# require exponential search.

"""
    PlanningError

Thrown when a `want` cannot be produced from `have`, or when the required
computation contains a cycle. Carries a human-readable message.
"""
struct PlanningError <: Exception
    msg::String
end
Base.showerror(io::IO, e::PlanningError) = print(io, "PlanningError: ", e.msg)

"""
    Plan

The inspectable result of `plan(g; have, want)`: the selected recipes in
execution (topological) order, the total graph cost, the ordered have/want
value lists, and the per-value producer assignment used for lowering.
"""
struct Plan
    graph::Graph
    have::Vector{Value}
    want::Vector{Value}
    recipes::Vector{Recipe}          # selected, in execution order
    producer::Dict{ValueId,Recipe}   # value id => the recipe that produces it
    cost::Float64
    # The recipes the search chose from. Those it could rule out before are not
    # here (`_candidate_recipes`); a display finds them (`_plan_alternatives`).
    candidates::Vector{Recipe}
    # The graph's input checks this plan runs at entry (`_plan_checks`).
    checks::Vector{InputCheck}
    Plan(graph, have, want, recipes, producer, cost, candidates, checks) =
        new(_field(Graph, graph), _field(Vector{Value}, have),
            _field(Vector{Value}, want), _field(Vector{Recipe}, recipes),
            _field(Dict{ValueId,Recipe}, producer), _field(Float64, cost),
            _field(Vector{Recipe}, candidates), _field(Vector{InputCheck}, checks))
end
# Every plan, a derived one included, runs the input checks that apply to it.
function Plan(g::Graph, have, want, recipes, producer, cost, candidates)
    checks = _plan_checks(g, have, recipes, producer, want)
    ordered = _authored_call_order(g, recipes, checks, producer)
    Plan(g, have, want, ordered, producer, cost, candidates, checks)
end

# The graph's input checks a plan runs: those of a HAVE input that one of its
# recipes reads, and those another part of a divided plan left to it
# (`InputCheck.owed`), each of whose arguments is a HAVE value, a value the plan
# produces or a literal. A check whose arguments the plan does not compute is
# left out; `plan` selects them when it can (`_check_arguments`).
function _plan_checks(g::Graph, have, recipes, producer, want = ())
    have_ids = Set(canon_id(g, v.id) for v in have)
    available(a) = !(a isa Value) || (cid = canon_id(g, a.id); cid in have_ids || haskey(producer, cid))
    alternatives = _authored_call_alternatives(g)
    reads = _SelectionReads(g, recipes, want)
    selected = InputCheck[c for c in g.checks
                          if _check_reads(g, c, have_ids, reads, alternatives) &&
                             all(available, c.args)]
    checks = _running_checks(g, selected)
    declarations = isempty(have) ? _NO_AUTHORED_DECLARATION_INDEX : _authored_declarations(g)
    for v in have, declaration in _authored_boundary_declarations(declarations, g, v)
        push!(checks, InputCheck(v.id, _AuthoredInputCheck{declaration.type,v.name}(), (v,)))
    end
    for v in values(g.values)
        declaration = v.declaration
        declaration === nothing && continue
        declaration.role === :input || continue
        cid = canon_id(g, v.id)
        cid in have_ids && continue
        haskey(producer, cid) || continue
        # A recipe with that type converts its value itself (`_kernel_typed_output!`).
        _any_of(o -> canon_id(g, o.id) == cid && _assigned_type(o) !== Any && _assigned_type(o) <: declaration.type,
                producer[cid].outputs) && continue
        # Composition can produce another fragment's formal at an internal
        # boundary. It checks the produced value; it does not convert it.
        push!(checks, InputCheck(v.id, _AuthoredInputCheck{declaration.type,v.name}(), (v,)))
    end
    unique(checks)
end
# Whether a call's argument check is proven in `g`: each argument it reads
# carries a declaration of a subtype of its formal's type, as a call is left
# unguarded when it is spliced (`_kernel_add!`). A declared input is checked
# where a plan takes or produces it (above), and a typed local converts where
# it is assigned. A call spliced where its actuals had no declaration yet (an
# endpoint's own graph, whose owner names and locals the owner declares) keeps
# its check only in a graph where that proof is still missing. `runs` says which
# of the `selected` checks run; this is the one at `at`.
function _call_check_proven(g::Graph, selected, at::Int, bodies, runs)
    c = selected[at]
    types = _call_check_types(c)
    types === nothing && return false
    anchor = canon_id(g, c.input)
    # A selected check that runs, of a call whose body holds this call's
    # boundary, checks its own arguments before that body does.
    asserted(a::Value, T) = _any_of(get(bodies, anchor, ())) do k
        k != at && runs[k] || return false
        o = selected[k]
        otypes = _call_check_types(o)
        _any_of(zip(o.args, otypes)) do (b, U)
            b isa Value && canon_id(g, b.id) == canon_id(g, a.id) && U <: T
        end
    end
    _all_of(zip(c.args, types)) do (a, T)
        a isa Value && (_kernel_source_proves(g, a, T) || asserted(a, T))
    end
end
# The `selected` checks without the call checks proven in `g`. They are decided
# one after another, and a check already left out proves no further check: a call
# with several results has a check for each, which all have the same body, so each
# would be proven by another one and none would run. The first of them runs.
function _running_checks(g::Graph, selected)
    bodies = _call_check_bodies(g, selected)
    runs = fill(true, length(selected))
    for k in reverse(eachindex(selected))
        runs[k] = !_call_check_proven(g, selected, k, bodies, runs)
    end
    selected[runs]
end
# The positions of the selected call checks whose body holds each value, by
# canonical id: a check asks for those of its own boundary, once for each argument.
function _call_check_bodies(g::Graph, selected)
    bodies = Dict{ValueId,Vector{Int}}()
    for (k, o) in enumerate(selected)
        _call_check_types(o) === nothing && continue
        for v in o.f.body
            holders = get!(Vector{Int}, bodies, canon_id(g, v.id))
            isempty(holders) || last(holders) != k || continue
            push!(holders, k)
        end
    end
    bodies
end
function _call_check_types(c::InputCheck)
    c.f isa _AuthoredCallCheck || return nothing
    types = (typeof(c.f).parameters[1]::DataType).parameters
    length(types) == length(c.args) && !any(T -> T isa Core.TypeofVararg, types) ||
        return nothing
    types
end

function _authored_boundary_declarations(g::Graph, value::Value)
    id = canon_id(g, value.id)
    unique(_AuthoredDeclaration[v.declaration for v in values(g.values)
        if v.declaration !== nothing && canon_id(g, v.id) == id])
end
# The same declarations for every value class of `g` at once, by canonical id:
# one read of the graph's values instead of one per value asked for. A class
# keeps its distinct declarations in the order the single lookup above returns
# them, and a class without declarations has no entry. A caller that asks for
# several values of one graph builds this once (`_plan_checks`), and a
# preparation cache keeps it per graph version (`_bound_declarations!`).
const _AuthoredDeclarationIndex = Dict{ValueId,Vector{_AuthoredDeclaration}}
function _authored_declarations(g::Graph)
    index = _AuthoredDeclarationIndex()
    for v in values(g.values)
        declaration = v.declaration
        declaration === nothing && continue
        declarations = get!(() -> _AuthoredDeclaration[], index, canon_id(g, v.id))
        declaration in declarations || push!(declarations, declaration)
    end
    index
end
const _NO_AUTHORED_DECLARATION_INDEX = _AuthoredDeclarationIndex()
const _NO_AUTHORED_DECLARATIONS = _AuthoredDeclaration[]
_authored_boundary_declarations(index::_AuthoredDeclarationIndex, g::Graph, value::Value) =
    get(index, canon_id(g, value.id), _NO_AUTHORED_DECLARATIONS)
# Check each bound value against its port's authored declarations.
# `declarations` is the graph's index when the caller holds one (a cached
# bound preparation); without it the check reads the graph's values once.
# Not specialized on the tuple of bound values, whose type differs for every
# set of ports and of value types: one compiled body serves every binding. A
# value of the declared type passes without a call of the check, which would
# be compiled for every port name and value type; any other value is handed
# to the check, which refuses it as at a kernel's entry.
Base.@nospecializeinfer function _check_authored_bound(g::Graph, ports::Vector{Value},
        @nospecialize(data::Tuple), declarations::_AuthoredDeclarationIndex)
    for position in 1:min(length(ports), nfields(data))
        v = ports[position]
        declared = _authored_boundary_declarations(declarations, g, v)
        isempty(declared) && continue
        x = getfield(data, position)
        for declaration in declared
            x isa declaration.type || _AuthoredInputCheck{declaration.type,v.name}()(x)
        end
    end
    nothing
end
Base.@nospecializeinfer _check_authored_bound(g::Graph, ports::Vector{Value},
                                              @nospecialize(data::Tuple)) =
    _check_authored_bound(g, ports, data, _authored_declarations(g))
# The values a selection wants, reads and writes, by canonical id. Each of a
# graph's checks asks whether a selection reads or computes its value, so the
# selection is indexed once rather than scanned for every check.
struct _SelectionReads
    wanted::Set{ValueId}
    read::Set{ValueId}
    written::Set{ValueId}
    bound::Set{ValueId}   # the written values that a binding holds (`_BoundConstant`)
end
function _SelectionReads(g::Graph, recipes, want = ())
    wanted = Set{ValueId}(canon_id(g, v.id) for v in want)
    read = Set{ValueId}()
    written = Set{ValueId}()
    bound = Set{ValueId}()
    # Plain loops: `foreach` over a recipe's port tuple compiles once for
    # every port count (`test_wide_prepared_call.jl`).
    for r in recipes
        for v in r.inputs
            push!(read, canon_id(g, v.id))
        end
        for v in r.outputs
            push!(written, canon_id(g, v.id))
            r.op isa _BoundConstant && push!(bound, canon_id(g, v.id))
        end
    end
    _SelectionReads(wanted, read, written, bound)
end
_check_reads(g::Graph, c::InputCheck, have_ids, recipes, want = (), alternatives = nothing) =
    _check_reads(g, c, have_ids, _SelectionReads(g, recipes, want), alternatives)
function _check_reads(g::Graph, c::InputCheck, have_ids, reads::_SelectionReads,
                      alternatives = nothing)
    input = canon_id(g, c.input)
    c.f isa _AuthoredInputCheck && return input in have_ids
    # Once the whole plate is cached, only the check reads this live
    # argument. It runs where both the argument and the cache are available.
    c.f === _check_nonempty_plate && return input in have_ids || input in reads.written
    if c.f isa _AuthoredCallCheck
        input in have_ids && return false # a supplied result bypasses the call
        (input in reads.wanted || input in reads.read || input in reads.written) ||
            return false
        group = alternatives === nothing ? nothing : get(alternatives, input, nothing)
        return group === nothing || _authored_call_selected(g, c, group, reads)
    end
    c.owed && return true
    # The binding ran the check of a value that it holds.
    (input in have_ids || c.called && input in reads.written && !(input in reads.bound)) &&
        input in reads.read
end

# Inlined calls that produce the same result: alternative recipes of one value,
# each written as a call (`lp = f(a, b)` beside `lp = h(a, c)`). By the
# result's value, and only where there is more than one such call; one read of
# the graph's checks.
function _authored_call_alternatives(g::Graph)
    groups = Dict{ValueId,Vector{InputCheck}}()
    for c in g.checks
        c.f isa _AuthoredCallCheck || continue
        push!(get!(Vector{InputCheck}, groups, canon_id(g, c.input)), c)
    end
    filter!(entry -> length(last(entry)) > 1, groups)
end

# Whether a selection makes this one of several alternative calls. The calls
# share their result, so the result being computed says nothing: the call that
# is made is the one a selected recipe computes a body value of that no
# alternative's body holds. An alternative the selection passed over is not
# called, and none of its arguments is evaluated for it, like the call a
# supplied result bypasses. A call recorded twice has no value of its own and
# stays live with its result.
function _authored_call_selected(g::Graph, c::InputCheck, group, reads::_SelectionReads)
    others = Set{ValueId}()
    for d in group
        d === c && continue
        union!(others, (canon_id(g, v.id) for v in d.f.body))
    end
    own = Set{ValueId}(id for id in (canon_id(g, v.id) for v in c.f.body) if !(id in others))
    isempty(own) && return true
    any(in(reads.written), own)
end
# The arguments of the checks a selection would run that it does not compute.
# A call check proven in `g` (`_call_check_proven`) does not run, so it
# requires none of its arguments: the call is then the unguarded call a splice
# makes when its actuals are proven, which evaluates an argument only where
# the body reads it.
function _check_arguments(g::Graph, have_ids::Set{ValueId}, recipes, producer, want = ();
                          authored = false)
    checks = _selection_checks(g, have_ids, recipes, want, authored)
    _missing_arguments(g, have_ids, producer, checks)
end

function _selection_checks(g, have_ids, recipes, want, authored)
    alternatives = authored ? _authored_call_alternatives(g) : nothing
    reads = _SelectionReads(g, recipes, want)
    live = InputCheck[c for c in g.checks if (c.f isa _AuthoredCallCheck) == authored &&
                      _check_reads(g, c, have_ids, reads, alternatives)]
    authored ? _running_checks(g, live) : live
end

function _missing_arguments(g, have_ids, producer, checks)
    missing_ids = ValueId[]
    for c in checks, a in c.args
        a isa Value || continue
        cid = canon_id(g, a.id)
        cid in have_ids || haskey(producer, cid) || push!(missing_ids, cid)
    end
    unique!(missing_ids)
end

# The recipes that each recipe reads a value of, by recipe id.
function _recipe_predecessors(g::Graph, recipes, producer)
    # Typed: a call on entries of unknown type loses its compiled code when another package adds a method.
    predecessors = Dict{Int,Set{Int}}(r.id => Set{Int}() for r in recipes)
    for r in recipes, input in r.inputs
        p = get(producer, canon_id(g, input.id), nothing)
        p === nothing || p.id == r.id || push!(predecessors[r.id], p.id)
    end
    predecessors
end
# `ids` and every recipe that one of them follows.
function _all_before(ids, predecessors)
    before, open = Set{Int}(), collect(Int, ids)
    while !isempty(open)
        id = pop!(open)
        id in before && continue
        push!(before, id)
        append!(open, get(predecessors, id, ()))
    end
    before
end

# Extra edges order each inlined call's full argument evaluation before its
# body, including a formal the child does not read. Ordinary InputChecks keep
# their existing schedule and selection rules.
function _authored_call_order(g::Graph, recipes, checks, producer)
    calls = [c for c in checks if c.f isa _AuthoredCallCheck]
    isempty(calls) && return recipes
    predecessors = _recipe_predecessors(g, recipes, producer)
    writers = Dict{ValueId,Vector{Int}}()
    for r in recipes
        for output in r.outputs
            push!(get!(Vector{Int}, writers, canon_id(g, output.id)), r.id)
        end
    end
    edges = Tuple{Set{Int},Set{Int}}[]
    for c in calls
        argument_producers = Set{Int}()
        for a in c.args
            a isa Value || continue
            p = get(producer, canon_id(g, a.id), nothing)
            p === nothing || push!(argument_producers, p.id)
        end
        body_recipes = Set{Int}()
        for value in c.f.body
            union!(body_recipes, get(writers, canon_id(g, value.id), ()))
        end
        push!(edges, (argument_producers, body_recipes))
        for rid in body_recipes, argument in argument_producers
            rid == argument || push!(predecessors[rid], argument)
        end
    end
    # Priority is the existing plan position, not the recipe id: argument
    # edges refine this order without rearranging otherwise-ready recipes.
    ordered(needs) = first(_availability_order(eachindex(recipes), Set{Int}(),
        i -> needs[recipes[i].id], i -> (recipes[i].id,)))
    order = ordered(predecessors)
    if length(order) < length(recipes)
        # Two calls can each compute again what the other is given, and share it
        # with the code that makes the arguments. Such a value precedes the call.
        needs = _recipe_predecessors(g, recipes, producer)
        for (call, (arguments, body)) in zip(calls, edges)
            before = _all_before(arguments, needs)
            # A shared expression can precede its call. The private checked
            # result of that very call cannot supply one of its arguments.
            boundary = get(producer, canon_id(g, call.input), nothing)
            if boundary !== nothing && _kernel_call_boundary(boundary) &&
                    boundary.cse_key[2] === :entry && boundary.id in before
                throw(PlanningError("an authored call depends on its own checked result"))
            end
            for rid in body
                rid in before || union!(needs[rid], arguments)
            end
        end
        order = ordered(needs)
    end
    length(order) == length(recipes) ||
        throw(PlanningError("authored call argument dependencies are cyclic"))
    Recipe[recipes[i] for i in order]
end

# --- backward reachability -------------------------------------------------

# Candidate recipes: those reachable backward from `want`, stopping at `have`.
# Effectful recipes are excluded (never selected); if that makes a want
# unreachable the ordinary impossible-query diagnostic fires (gist §12).
function _backward_recipes(g::Graph, have::Set{ValueId}, want::Vector{ValueId})
    cand = Int[]
    seen_recipe = Set{Int}()
    seen_value = Set{ValueId}()
    stack = ValueId[]
    for w in want
        (w in have) || push!(stack, w)
    end
    while !isempty(stack)
        v = pop!(stack)
        (v in seen_value) && continue
        push!(seen_value, v)
        (v in have) && continue
        for rid in producers_of(g, v)
            r = g.recipes[rid]
            r.effectful && continue
            if !(rid in seen_recipe)
                push!(seen_recipe, rid)
                push!(cand, rid)
            end
            for inp in r.inputs
                cid = canon_id(g, inp.id)
                (cid in have) || push!(stack, cid)
            end
        end
    end
    sort!(cand)
end

function _candidate_recipes(g::Graph, have::Set{ValueId}, want::Vector{ValueId},
                            cand = _backward_recipes(g, have, want))
    _prune_dominated_candidates!(g, have, cand)
    _prune_ungroundable_candidates!(g, have, cand)
    cand
end

# The recipes a display of `p` names beside the selected ones, and the ids of
# those the search did not consider: `p.candidates`, which also make the arguments
# of input checks, and every other recipe that is reachable backwards from WANT. A
# plan whose recipes were rewritten holds others than its graph does, so it has
# `p.candidates` alone.
function _plan_alternatives(p::Plan)
    g = p.graph
    selected = Set{Int}(r.id for r in p.recipes)
    searched = Set{Int}(r.id for r in p.candidates)
    of_graph(r) = r.id in eachindex(g.recipes) && g.recipes[r.id] === r
    reachable = p.candidates
    if _all_of(of_graph, p.recipes) && _all_of(of_graph, p.candidates)
        ids = _backward_recipes(g, Set{ValueId}(canon_id(g, v.id) for v in p.have),
                                ValueId[canon_id(g, v.id) for v in p.want])
        reachable = Recipe[g.recipes[rid] for rid in sort!(collect(union(searched, ids)))]
    end
    alternatives = Recipe[r for r in reachable if !(r.id in selected)]
    alternatives, Set{Int}(r.id for r in alternatives if !(r.id in searched))
end

# An input is available before a recipe if the recipe reads it, or reads
# a derived value whose sole producer requires it. This local proof covers
# coordinate conversions without traversing the inputs' upstream graphs.
function _available_before(g, wanted::ValueId, recipe, have)
    for input in recipe.inputs
        cid = canon_id(g, input.id)
        cid == wanted && return true
        cid in have && continue
        ids = get(g.producers, cid, nothing)
        (ids === nothing || length(ids) != 1) && continue
        for previous in g.recipes[only(ids)].inputs
            canon_id(g, previous.id) == wanted && return true
        end
    end
    false
end

# A recipe whose only output outside HAVE is v and that needs v before it can
# run never makes v first, and after another producer of v it adds nothing.
# This is the local case of `_prune_ungroundable_candidates!`: it needs no
# reachability pass, only the recipe's inputs and their sole producers.
function _needs_own_output(g, v::ValueId, recipe, have)
    for output in recipe.outputs
        cid = canon_id(g, output.id)
        (cid == v || cid in have) || return false
    end
    _available_before(g, v, recipe, have)
end

# If P adds only v and a lower-ranked producer of v can run whenever P
# can, replace P there in any executable selection. This preserves all
# later obligations at no greater cost or recipe count. The strict
# (cost, id) order keeps at least one producer even for equivalent routes.
function _prune_dominated_candidates!(g::Graph, have::Set{ValueId}, cand::Vector{Int})
    by_value = Dict{ValueId,Vector{Int}}()
    for rid in cand, o in g.recipes[rid].outputs
        cid = canon_id(g, o.id)
        cid in have && continue
        # Only contested values need a list of their eligible producers.
        length(get(g.producers, cid, ())) > 1 || continue
        ids = get!(Vector{Int}, by_value, cid)
        (isempty(ids) || last(ids) != rid) && push!(ids, rid)
    end
    dominated = Set{Int}()
    rank(rid) = (g.recipes[rid].cost, rid)
    for (vid, producers) in by_value
        length(producers) > 1 || continue
        best = first(producers)
        direct = 0
        for rid in producers
            rank(rid) < rank(best) && (best = rid)
            if (direct == 0 || rank(rid) < rank(direct)) &&
                    all(v -> canon_id(g, v.id) in have, g.recipes[rid].inputs)
                direct = rid
            end
        end
        # The best HAVE-direct producer can always run. For other dominance
        # checks use the best overall producer as a single witness per value.
        # Any unproved comparisons remain the exact search's responsibility.
        missing = direct == best ? () :
            filter!(!in(have), ValueId[canon_id(g, v.id) for v in g.recipes[best].inputs])
        for rid in producers
            rid == best && continue
            r = g.recipes[rid]
            (direct != 0 && rank(direct) < rank(rid)) ||
                all(id -> _available_before(g, id, r, have), missing) || continue
            all(o -> (cid = canon_id(g, o.id); cid == vid || cid in have),
                r.outputs) || continue
            push!(dominated, rid)
        end
    end
    isempty(dominated) && return cand
    filter!(rid -> !(rid in dominated), cand)
end

# A recipe whose only non-HAVE output is v cannot help an optimal plan if
# its inputs cannot be reached without v. It can never be the first producer
# of v; after another recipe produces v, it adds no value and only increases
# cost or recipe count. Test this with forward reachability while withholding
# v. Multi-output recipes remain candidates whenever they can add other values.
# Reachability deliberately ignores costs and may overestimate what is possible;
# failure to reach an input is therefore a proof, not a greedy route choice.
function _prune_ungroundable_candidates!(g::Graph, have::Set{ValueId}, cand::Vector{Int})
    by_value = Dict{ValueId,Vector{Int}}()
    for rid in cand, output in g.recipes[rid].outputs
        cid = canon_id(g, output.id)
        cid in have && continue
        ids = get!(by_value, cid, Int[])
        rid in ids || push!(ids, rid)
    end
    rejected = Set{Int}()
    for vid in sort!(collect(keys(by_value)))
        ids = by_value[vid]
        length(ids) > 1 || continue
        _, available = _executable_prefix(g, cand, have; withheld = vid)
        for rid in ids
            r = g.recipes[rid]
            all(output -> (cid = canon_id(g, output.id); cid == vid || cid in have),
                r.outputs) || continue
            all(input -> canon_id(g, input.id) in available, r.inputs) ||
                push!(rejected, rid)
        end
    end
    filter!(rid -> !(rid in rejected), cand)
end

# --- branch-and-bound selection -------------------------------------------

mutable struct _Search
    g::Graph
    have::Set{ValueId}
    want::Vector{ValueId}
    candidates::Vector{Int}
    best_sel::Union{Nothing,Vector{Int}}
    best_cost::Float64
    best_len::Int
    saw_cyclic_complete::Bool
    # The candidates producing each value, ascending (`candidates` is), and
    # the recipes the search has selected: a step finds a value's producers
    # without scanning every candidate, and tests selection without scanning
    # the selection.
    producers::Dict{ValueId,Vector{Int}}
    chosen::Set{Int}
    # The selection's obligations in order, every want and then each selected
    # recipe's inputs, and how many selected recipes produce each value: a
    # step finds its first uncovered obligation without recomputing what the
    # selection produces and the whole frontier (`_produced`, `_frontier`).
    obligations::Vector{ValueId}
    made::Dict{ValueId,Int}
end
function _Search(g::Graph, have::Set{ValueId}, want::Vector{ValueId}, candidates::Vector{Int})
    producers = Dict{ValueId,Vector{Int}}()
    for rid in candidates, o in g.recipes[rid].outputs
        ids = get!(Vector{Int}, producers, canon_id(g, o.id))
        isempty(ids) || last(ids) != rid || continue
        push!(ids, rid)
    end
    _Search(g, have, want, candidates, nothing, Inf, typemax(Int), false, producers, Set{Int}(),
            copy(want), Dict{ValueId,Int}())
end
_made(s::_Search, v::ValueId) = v in s.have || get(s.made, v, 0) > 0
function _select!(s::_Search, selected::Vector{Int}, rid::Int)
    push!(selected, rid)
    push!(s.chosen, rid)
    r = s.g.recipes[rid]
    for o in r.outputs
        cid = canon_id(s.g, o.id)
        s.made[cid] = get(s.made, cid, 0) + 1
    end
    for input in r.inputs
        push!(s.obligations, canon_id(s.g, input.id))
    end
end
function _unselect!(s::_Search, selected::Vector{Int}, rid::Int)
    r = s.g.recipes[rid]
    resize!(s.obligations, length(s.obligations) - length(r.inputs))
    for o in r.outputs
        s.made[canon_id(s.g, o.id)] -= 1
    end
    delete!(s.chosen, rid)
    pop!(selected)
end

# The candidates producing any value of `frontier` and not yet selected or
# `excluded`, in candidate order.
function _frontier_producers(s::_Search, frontier, excluded)
    found = Int[]
    for v in frontier
        append!(found, get(s.producers, v, ()))
    end
    filter!(rid -> !(rid in s.chosen) && !(rid in excluded), unique!(sort!(found)))
end

function _frontier(s::_Search, selected::Vector{Int}, produced::Set{ValueId})
    f = ValueId[]
    seen = Set{ValueId}()
    for w in s.want
        (w in produced) || (w in seen) || (push!(seen, w); push!(f, w))
    end
    for rid in selected, inp in s.g.recipes[rid].inputs
        cid = canon_id(s.g, inp.id)
        (cid in produced) || (cid in seen) || (push!(seen, cid); push!(f, cid))
    end
    f
end

# `open`: every obligation before it is covered. The selection only grows below
# a step, so a child resumes the scan for an uncovered obligation where its
# parent's ended.
function _search!(s::_Search, selected::Vector{Int}, cost::Float64,
                  excluded::Set{Int} = Set{Int}(), open::Int = 1)
    # Prune: costs are non-negative, so a branch cannot beat the incumbent.
    (cost > s.best_cost) && return
    (cost == s.best_cost && length(selected) >= s.best_len) && return
    while open <= length(s.obligations) && _made(s, s.obligations[open])
        open += 1
    end
    if open > length(s.obligations)
        # Output coverage alone can hide a cycle. Execute the selected prefix
        # from HAVE; only a fully executable selection may become the incumbent.
        order, available = _executable_prefix(s.g, selected, s.have)
        if length(order) == length(selected)
            better = cost < s.best_cost ||
                     (cost == s.best_cost && length(selected) < s.best_len)
            if better
                s.best_cost = cost
                s.best_len = length(selected)
                s.best_sel = copy(selected)
            end
            return
        end
        s.saw_cyclic_complete = true
        frontier = _frontier(s, selected, available)

        # Any executable completion must add a producer of at least one value
        # on this stalled frontier. It need not produce its FIRST value: a
        # cycle may be grounded at any of its inputs. First rule out branches
        # whose excluded recipes make completion impossible even with every
        # remaining candidate. This also cuts independent deadlocks as soon as
        # their last grounding route is excluded.
        allowed = [rid for rid in s.candidates if !(rid in excluded)]
        _, reachable = _executable_prefix(s.g, allowed, s.have)
        all(v -> v in reachable, frontier) || return
    else
        # Ordinary backward expansion only needs one uncovered obligation:
        # the first of the frontier (`_frontier`).
        frontier = ValueId[s.obligations[open]]
    end
    alternatives = _frontier_producers(s, frontier, excluded)
    for rid in alternatives
        _select!(s, selected, rid)
        _search!(s, selected, cost + s.g.recipes[rid].cost, excluded, open)
        _unselect!(s, selected, rid)
        # Partition completions by their first included alternative. Later
        # branches exclude earlier alternatives, avoiding factorial revisits
        # of the same subset through different grounding orders.
        push!(excluded, rid)
    end
    for rid in alternatives
        delete!(excluded, rid)
    end
    return
end

# --- topological ordering / cycle detection --------------------------------

function _is_acyclic(g::Graph, selected::Vector{Int}, have::Set{ValueId})
    _topo(g, selected, have) !== nothing
end

# Availability-based Kahn ordering. A logical value may be emitted by more than
# one selected multi-output recipe, so binding each input to an arbitrary
# "first producer" can manufacture a cycle even when another producer makes a
# valid order possible. Instead, execute any recipe whose inputs are currently
# available, adding all of its outputs to the availability frontier.
# Returns the executable prefix and its available values, including on a stall.
# The order always executes the smallest ready recipe id. Each recipe counts the
# inputs it still waits for and the ready ones wait in a min-heap, rather than
# every step rescanning every remaining recipe, which made ordering quadratic.
# A `withheld` value is never made available (`_prune_ungroundable_candidates!`).
function _executable_prefix(g::Graph, selected::Vector{Int}, have::Set{ValueId};
                            withheld::Union{Nothing,ValueId} = nothing, recipes = g.recipes)
    _availability_order(selected, have,
        rid -> recipes[rid].inputs, rid -> recipes[rid].outputs,
        value -> canon_id(g, value.id); withheld)
end

# Shared readiness traversal. `token` maps input/output elements to dependencies;
# recipe availability uses ValueIds, authored-call ordering uses recipe ids.
# By default the lowest id goes first. With costs, add each input's cost
# once and take the cheapest ready recipe, breaking ties by id. A token is released
# once even when several selected recipes produce it.
# Map inside the traversal: a Generator over a recipe's heterogeneous tuple
# specializes its constructor on the entire port tuple, recompiling per width.
function _availability_order(selected, have::Set{T}, inputs::F, outputs::G,
                             token::H = identity; withheld = nothing, costs = nothing) where {T,F,G,H}
    available = copy(have)
    missing = Dict{Int,Int}()
    waiting = Dict{T,Vector{Int}}()
    ready = costs === nothing ? Int[] : Tuple{Float64,Int}[]
    priority(id) = costs === nothing ? id : (costs[id], id)
    for rid in selected
        haskey(missing, rid) && continue
        count = 0
        for input in inputs(rid)
            cid = token(input)
            cid in available && continue
            readers = get!(Vector{Int}, waiting, cid)
            isempty(readers) || last(readers) != rid || continue
            push!(readers, rid)
            count += 1
        end
        missing[rid] = count
        count == 0 && _heap_push!(ready, priority(rid))
    end
    order = Int[]
    while !isempty(ready)
        item = _heap_pop!(ready)
        rid = costs === nothing ? item : last(item)
        push!(order, rid)
        for output in outputs(rid)
            cid = token(output)
            cid == withheld && continue
            cid in available && continue
            push!(available, cid)
            for reader in get(waiting, cid, ())
                costs === nothing || (costs[reader] += costs[rid])
                (missing[reader] -= 1) == 0 && _heap_push!(ready, priority(reader))
            end
        end
    end
    order, available
end

# A binary min-heap of ids or (cost, id) pairs.
function _heap_push!(heap::Vector{T}, x::T) where {T}
    push!(heap, x)
    i = length(heap)
    while i > 1
        parent = i >> 1
        heap[parent] <= x && break
        heap[i] = heap[parent]
        i = parent
    end
    heap[i] = x
    heap
end
function _heap_pop!(heap::Vector)
    top = heap[1]
    x = pop!(heap)
    n = length(heap)
    n == 0 && return top
    i = 1
    while true
        child = 2i
        child > n && break
        child < n && heap[child + 1] < heap[child] && (child += 1)
        heap[child] >= x && break
        heap[i] = heap[child]
        i = child
    end
    heap[i] = x
    top
end

# Full-plan validation still requires every selected recipe to execute.
function _topo(g::Graph, selected::Vector{Int}, have::Set{ValueId}; recipes = g.recipes)
    order, _ = _executable_prefix(g, selected, have; recipes)
    length(order) == length(selected) ? order : nothing
end

# --- greedy incumbent ------------------------------------------------------

# Polynomial cheapest-producer fixpoint used ONLY to seed the exact
# branch-and-bound incumbent. Branches that cannot beat it are pruned from the
# start instead of only after the first complete leaf is found (exponential in
# the number of alternative producers when every recipe shares one cost).
# Returns `nothing` when no complete acyclic selection is reachable this way,
# in which case planning proceeds exactly as before.
# Each round covers every obligation open when it starts, so the next round's
# frontier is the uncovered inputs of the recipes the round selected, in order:
# the same frontier `_frontier` recomputes from the whole selection.
function _seed_greedy_incumbent!(s::_Search)
    selected = Int[]
    selected_set = Set{Int}()
    produced = copy(s.have)
    obligations = copy(s.want)
    start = 1
    while true
        frontier = ValueId[]
        seen = Set{ValueId}()
        for v in view(obligations, start:length(obligations))
            (v in produced) || (v in seen) || (push!(seen, v); push!(frontier, v))
        end
        start = length(obligations) + 1
        isempty(frontier) && break
        progressed = false
        for v in frontier
            v in produced && continue
            best_rid = nothing
            best_key = nothing
            for rid in get(s.producers, v, ())
                rid in selected_set && continue
                key = (s.g.recipes[rid].cost, rid)
                (best_key === nothing || key < best_key) || continue
                best_key = key
                best_rid = rid
            end
            best_rid === nothing && return nothing
            push!(selected, best_rid)
            push!(selected_set, best_rid)
            for o in s.g.recipes[best_rid].outputs
                push!(produced, canon_id(s.g, o.id))
            end
            for input in s.g.recipes[best_rid].inputs
                push!(obligations, canon_id(s.g, input.id))
            end
            progressed = true
        end
        progressed || return nothing
    end
    _is_acyclic(s.g, selected, s.have) || return nothing
    s.best_sel = copy(selected)
    s.best_cost = sum(r -> s.g.recipes[r].cost, selected; init = 0.0)
    s.best_len = length(selected)
    return nothing
end

# A HAVE value is already available to every recipe. Two sets of wants that
# share only HAVE inputs cannot share work or ground one another's cycles.
# Connect candidate recipes through every other input and output, including
# collateral outputs. Cost and recipe count are additive across the components.
function _independent_queries(g, have_ids, want_ids, candidates)
    whole = (; have = have_ids, want = want_ids, candidates)
    length(want_ids) > 1 || return (whole,)
    contested(v) = length(get(g.producers, canon_id(g, v.id), ())) > 1
    any(rid -> any(contested, g.recipes[rid].outputs), candidates) || return (whole,)
    incident = Dict{ValueId,Vector{Int}}()
    for rid in candidates
        r = g.recipes[rid]
        for ports in (r.inputs, r.outputs), v in ports
            id = canon_id(g, v.id)
            id in have_ids || push!(get!(Vector{Int}, incident, id), rid)
        end
    end

    queries = typeof(whole)[]
    owner = Dict{ValueId,Int}()
    visited = Set{Int}()
    for want in want_ids
        want in have_ids && continue
        if haskey(owner, want)
            push!(queries[owner[want]].want, want)
            continue
        end
        group = length(queries) + 1
        have = Set{ValueId}()
        ids = Int[]
        pending = [want]
        owner[want] = group
        while !isempty(pending)
            for rid in get(incident, pop!(pending), ())
                rid in visited && continue
                push!(visited, rid)
                push!(ids, rid)
                r = g.recipes[rid]
                for ports in (r.inputs, r.outputs), v in ports
                    id = canon_id(g, v.id)
                    if id in have_ids
                        push!(have, id)
                    elseif !haskey(owner, id)
                        owner[id] = group
                        push!(pending, id)
                    end
                end
            end
        end
        push!(queries, (; have, want = [want], candidates = sort!(ids)))
    end
    length(queries) <= 1 ? (whole,) : queries
end

# A needed value that one reachable recipe alone produces makes that recipe
# part of every selection, and its inputs needed in turn. One want often
# reads many independent parts through such recipes (a sum of priors' log
# densities), and the exact search bounds a branch by its cost so far alone:
# it would try every combination of the parts' near-equal routes. So select
# the forced recipes first and split what they need with
# `_independent_queries`, their outputs counted as available. Each part then
# is searched alone, and costs and counts add up, so the parts' best
# selections with the forced recipes are a best selection of the whole once
# they run in some order from HAVE alone. Returns `nothing` when nothing
# splits or a part fails, and the caller searches the whole query as before.
#
# A value's producers are counted as the search would keep them: without a
# dominated producer (`_prune_dominated_candidates!`) and without one that
# needs the value it makes (`_needs_own_output`). Some best selection uses
# neither, and both proofs are linear in the graph. Counting such a spare
# route made a value a choice that has none: a model's likelihood term, which
# can also be read back from its own pointwise record, then stopped the walk,
# and every prior the term reads joined one search that grew exponentially in
# their routes (snag planner-search-e-ebb6f112).
function _forced_split_selection(g::Graph, have_ids::Set{ValueId},
                                 want_ids::Vector{ValueId}, reachable::Vector{Int})
    producers = Dict{ValueId,Vector{Int}}()
    for rid in _prune_dominated_candidates!(g, have_ids, copy(reachable))
        r = g.recipes[rid]
        for o in r.outputs
            cid = canon_id(g, o.id)
            ids = get!(Vector{Int}, producers, cid)
            (rid in ids || _needs_own_output(g, cid, r, have_ids)) || push!(ids, rid)
        end
    end
    forced = Int[]
    chosen = Set{Int}()
    made = Set{ValueId}()
    needs = ValueId[]
    seen = Set{ValueId}()
    pending = copy(want_ids)
    next = 1
    while next <= length(pending)
        v = pending[next]
        next += 1
        (v in have_ids || v in seen) && continue
        push!(seen, v)
        ids = get(producers, v, ())
        isempty(ids) && return nothing
        if length(ids) > 1
            push!(needs, v)
            continue
        end
        rid = only(ids)
        rid in chosen && continue
        push!(chosen, rid)
        push!(forced, rid)
        r = g.recipes[rid]
        for o in r.outputs
            push!(made, canon_id(g, o.id))
        end
        for i in r.inputs
            push!(pending, canon_id(g, i.id))
        end
    end
    isempty(forced) && return nothing
    filter!(v -> !(v in made), needs)
    available = union(have_ids, made)
    rest = [rid for rid in reachable if !(rid in chosen)]
    queries = _independent_queries(g, available, needs, rest)
    length(queries) > 1 || return nothing
    selected = copy(forced)
    cost = sum(rid -> g.recipes[rid].cost, forced)
    for (have, want, ids) in queries
        _candidate_recipes(g, have, want, ids)
        part = _Search(g, have, want, ids)
        _seed_greedy_incumbent!(part)
        _search!(part, Int[], 0.0)
        part.best_sel === nothing && return nothing
        append!(selected, part.best_sel)
        cost += part.best_cost
    end
    order = _topo(g, selected, have_ids)
    order === nothing && return nothing
    candidates = sort!(vcat(forced, (q.candidates for q in queries)...))
    order, cost, candidates
end

# --- public entry point ----------------------------------------------------

# Distinct boundary names may denote one computed value. Keep their runtime
# arguments and join them with an ordinary graph operation, so partial
# evaluation, batching and differentiation see the same program and reads.
struct _AliasInputs{Names}
    ports::Tuple
end
@inline function (::_AliasInputs{Names})(args::Vararg{Any,N}) where {Names,N}
    value = args[1]
    for i in 2:N
        _check_alias_input(value, args[i], Names[1], Names[i])
    end
    value
end
@inline function _check_alias_input(value, other, left, right)
    (value === other || (typeof(value) === typeof(other) && isequal(value, other))) ||
        throw(ArgumentError("HAVE ports $left and $right have conflicting values for one graph value"))
    nothing
end

function _have_alias_groups(g::Graph, have)
    groups = Dict{ValueId,Vector{Value}}()
    seen = Set{ValueId}()
    for v in _value_iter(have)
        v.id in seen && continue
        push!(seen, v.id)
        push!(get!(() -> Value[], groups, canon_id(g, v.id)), v)
    end
    groups
end

function _plan_alias_boundary(p::Plan, requested::Vector{Value}, groups)
    any(vs -> length(vs) > 1, values(groups)) || return p
    old = p.graph
    g = _graph_without_recipes(old; checks = InputCheck[])
    boundary = Dict{ValueId,Value}()
    representatives = Dict{ValueId,Value}()
    joined = Set{ValueId}()
    # Follow the requested order; dictionary traversal must not choose which
    # supplied value becomes the representative of an alias class.
    for v in requested
        cid = canon_id(old, v.id)
        ports = groups[cid]
        if length(ports) == 1
            boundary[v.id] = old.values[cid]
        elseif !(cid in joined)
            push!(joined, cid)
            args = _runtime_map(ports) do port
                input = Value{valtype(port)}(_next_value_id(), port.name, port.declaration)
                boundary[port.id] = input
                input
            end
            op = _AliasInputs{Tuple(port.name for port in ports)}(Tuple(ports))
            representatives[cid] = first(args)
            _push_recipe!(g, Tuple(args), (old.values[cid],), op, 0.0, nothing, false, nothing)
        end
    end
    # Keep exactly the checks of the selected cut. Supplied computed values
    # bypass their original calls, while shape checks follow their new slots.
    replace(v::Value) = get(representatives, canon_id(old, v.id), v)
    for check in p.checks
        input = get(representatives, canon_id(old, check.input), nothing)
        args = _runtime_map(a -> a isa Value ? replace(a) : a, check.args)
        push!(g.checks, _moved_check(check, input === nothing ? check.input : input.id, check.f, args))
    end
    for r in p.recipes
        # A selected multi-output producer may also produce a supplied value.
        # Discard that collateral result just as ordinary HAVE lowering does.
        outs = map(r.outputs) do v
            canon_id(old, v.id) in joined ?
                Value{valtype(v)}(_next_value_id(), v.name, v.declaration) : v
        end
        _push_recipe!(g, r.inputs, outs, r.op, r.cost, r.cse_key, r.effectful, r.source)
    end
    have = Value[boundary[v.id] for v in requested]
    producer = Dict{ValueId,Recipe}()
    have_ids = Set(canon_id(g, v.id) for v in have)
    for r in g.recipes, v in r.outputs
        cid = canon_id(g, v.id)
        cid in have_ids || get!(producer, cid, r)
    end
    Plan(g, have, p.want, g.recipes, producer, p.cost, g.recipes)
end

# Binding still accepts the caller's original Value objects, including names
# not explicitly selected that alias a selected representative.
function _alias_bound_ports(p::Plan, ports::Vector{Value})
    replacements = Dict{ValueId,Value}()
    representatives = Dict{ValueId,Value}()
    for r in p.graph.recipes
        r.op isa _AliasInputs || continue
        for (port, input) in zip(r.op.ports, r.inputs)
            replacements[port.id] = input
        end
        representatives[canon_id(p.graph, only(r.outputs).id)] = first(r.inputs)
    end
    isempty(replacements) && return ports
    Value[get(replacements, v.id,
              get(representatives, canon_id(p.graph, v.id), v)) for v in ports]
end

# Named aliases select one mathematical input for AD, even though the call
# accepts a separate argument for every requested spelling. Keep this map
# separate from the positional map used by binding and batching.
function _alias_representatives(g::Graph)
    representatives = Dict{ValueId,ValueId}()
    for r in g.recipes
        r.op isa _AliasInputs || continue
        representative = canon_id(g, first(r.inputs).id)
        representatives[canon_id(g, only(r.outputs).id)] = representative
        for v in r.inputs
            representatives[canon_id(g, v.id)] = representative
        end
    end
    representatives
end

# Bound input validation precedes prefix caching: an unused join or a cached
# canonical result must not hide contradictory supplies at the boundary.
function _check_alias_bound(g::Graph, ports, data)
    supplied = Dict{ValueId,Int}()
    for (i, v) in enumerate(ports)
        supplied[canon_id(g, v.id)] = i
    end
    for r in g.recipes
        r.op isa _AliasInputs || continue
        prior = 0
        name = nothing
        for v in r.inputs
            i = get(supplied, canon_id(g, v.id), 0)
            i == 0 && continue
            if prior == 0
                prior, name = i, v.name
            else
                _check_alias_input(data[prior], data[i], name, v.name)
            end
        end
    end
    nothing
end

"""
    plan(g; have, want) -> Plan

Select recipes producing `want` from the boundary `have`. The search minimizes
recipe cost for ordinary dependencies. When a child call needs extra work
solely to check its arguments, the planner also compares an alternative
selection with those costs included. It need not find the global minimum
over combinations of shared check arguments. Values in `have` are authoritative
and are never recomputed. Cyclic alternatives may use external grounding
producers. Throws `PlanningError` if no executable selection is found.
"""
plan(g::Graph; have = (), want = ()) =
    first(_plan_with_inputs(g, _value_vector(have), _value_vector(want)))

# Keep the caller's slots alongside the plan for queries that need the original
# names. A lone alias is already canonical by the time it reaches p.have.
function _plan_with_inputs(g::Graph, have::Vector{Value}, wants::Vector{Value})
    # Repeating one Value is set-like. Distinct names in an alias class keep
    # their positional slots; selection itself still uses canonical values.
    requested = unique(v -> v.id, have)
    groups = _have_alias_groups(g, requested)
    haves = Value[]
    seen_have = Set{ValueId}()
    for v in requested
        cid = canon_id(g, v.id)
        cid in seen_have && continue
        push!(seen_have, cid)
        push!(haves, g.values[cid])
    end
    have_ids = Set(canon_id(g, v.id) for v in haves)
    want_ids = [canon_id(g, v.id) for v in wants]
    # A boundary join is also an executable input contract. Retain it when a
    # subsequent cut selects its input slots but does not read its result.
    for r in g.recipes
        r.op isa _AliasInputs || continue
        all(v -> canon_id(g, v.id) in have_ids, r.inputs) || continue
        push!(want_ids, canon_id(g, only(r.outputs).id))
    end
    p = _checked_plan(g, have_ids, want_ids, haves, wants)
    _plan_alias_boundary(p, requested, groups), requested
end

# Price check-only work after the ordinary search. Feeding these arguments
# into the search itself would connect independent results through a shared
# argument, making it try every combination of their alternative calls.
function _checked_plan(g, have_ids, want_ids, haves, wants, routes = g)
    required = want_ids
    selection = _plan_selection(routes, have_ids, required)
    calls = _selection_checks(g, have_ids, selection[1], wants, true)
    ordinary = try
        # A check may itself be the only reader of another call. Keep the
        # selection and its proofs at each step, including the last step
        # before a required argument turns out to be unavailable.
        while true
            extra = _missing_arguments(g, have_ids, selection[2], calls)
            isempty(extra) && break
            required = unique!([required; extra])
            selection = _plan_selection(routes, have_ids, required)
            calls = _selection_checks(g, have_ids, selection[1], wants, true)
        end
        _complete_plan(g, routes, have_ids, required, haves, wants, selection)
    catch err
        err isa PlanningError && routes === g || rethrow()
        # Even with no missing value an argument can depend on the result
        # of its own call. Reconsider the selected calls in that case too.
        other = _alternative_calls(g, have_ids, selection, calls)
        other === g && rethrow()
        return _checked_plan(g, have_ids, want_ids, haves, wants, other)
    end
    # Compare at most one alternative. Restart from the original wants:
    # arguments that only an abandoned call needed must not be evaluated.
    (routes !== g || required === want_ids) && return ordinary
    other = _alternative_calls(g, have_ids, selection, calls)
    other === g && return ordinary

    # A local preference can lose sharing elsewhere or change which enclosing
    # checks run. Compare complete plans with their actual checks and costs.
    trial = try
        _checked_plan(g, have_ids, want_ids, haves, wants, other)
    catch err
        err isa PlanningError || rethrow()
        return ordinary
    end
    rank(p) = (p.cost, length(p.recipes))
    rank(trial) < rank(ordinary) ? trial : ordinary
end

function _complete_plan(g, routes, have_ids, required, haves, wants, selection)
    recipes, producer, cost, cand_ids = selection
    # Prefer the producers for optional checks only if the resulting calls
    # still have all their arguments.
    extra = _check_arguments(g, have_ids, recipes, producer, wants)
    if !isempty(extra)
        try
            other = _plan_selection(routes, have_ids, [required; extra])
            if isempty(_check_arguments(g, have_ids, other[1], other[2], wants; authored = true))
                recipes, producer, cost, cand_ids = other
            end
        catch err
            err isa PlanningError || rethrow()
        end
    end
    Plan(g, haves, wants, recipes, producer, cost, [g.recipes[rid] for rid in cand_ids])
end

_call_exit(r::Recipe) = _kernel_call_boundary(r) && r.cse_key[2] === :exit

# Only compare a call with the other producers of the same result. Each
# checked call has a private entry and an exit to the caller's result.
function _alternative_calls(g, have, selection, calls)
    recipes, producer, _, _ = selection
    choices = Dict{ValueId,Int}()
    for r in recipes
        _call_exit(r) || continue
        result = canon_id(g, only(r.outputs).id)
        length(get(g.producers, result, ())) > 1 || continue
        canon_id(g, only(r.inputs).id) in have && continue
        choices[result] = r.id
    end
    isempty(choices) && return g
    # Include the arguments of active calls and prospective alternatives
    # in the forward pass. Leave out checks proven by the selected calls.
    # An argument that depends on a checked result cannot make the call
    # ready until some other producer supplies the result.
    live = Set{ValueId}(canon_id(g, c.input) for c in calls)
    needs = Dict{Int,Vector{Value}}()
    for c in g.checks
        c.f isa _AuthoredCallCheck || continue
        anchor = canon_id(g, c.input)
        anchor in have && continue
        haskey(producer, anchor) && !(anchor in live) && continue
        for id in get(g.producers, anchor, ())
            entry = g.recipes[id]
            _kernel_call_boundary(entry) && entry.cse_key[2] === :entry || continue
            args = get!(needs, id) do
                collect(Value, entry.inputs)
            end
            for a in c.args
                a isa Value && push!(args, a)
            end
        end
    end
    # Like Dijkstra's algorithm, the cheapest ready producer settles a
    # value. Each edge is visited once. These sums can count a shared
    # ancestor twice, so use them to propose a single alternative plan,
    # never as the cost of the plan itself.
    costs = [r.cost for r in g.recipes]
    candidates = (r.id for r in g.recipes if !r.effectful)
    order, _ = _availability_order(candidates, have,
        id -> get(needs, id, g.recipes[id].inputs),
        id -> g.recipes[id].outputs, v -> canon_id(g, v.id); costs)
    producers = nothing
    for rid in order
        r = g.recipes[rid]
        length(r.outputs) == 1 || continue
        result = canon_id(g, only(r.outputs).id)
        chosen = pop!(choices, result, 0)
        (chosen == 0 || chosen == rid) && continue
        producers === nothing && (producers = copy(g.producers))
        producers[result] = [rid]
    end
    producers === nothing && return g
    Graph(g.values, g.recipes, producers, g.aliases, g.version, nothing, g.checks, g.definitions)
end

# A split must preserve the checks of its existing interface. When choosing a
# new interface, an input's own declaration alone need not give it a slot.
function _boundary_reads(p::Plan; include_input_types::Bool)
    g = p.graph
    reads = Set{ValueId}()
    for r in p.recipes, v in r.inputs
        push!(reads, canon_id(g, v.id))
    end
    for v in p.want
        push!(reads, canon_id(g, v.id))
    end
    for c in p.checks
        !include_input_types && c.f isa _AuthoredInputCheck && continue
        for a in c.args
            a isa Value && push!(reads, canon_id(g, a.id))
        end
    end
    reads
end

function _required_input_names(p::Plan, requested)
    reads = _boundary_reads(p; include_input_types = false)
    Tuple(original.name for (original, slot) in zip(requested, p.have)
          if canon_id(p.graph, slot.id) in reads)
end

"""
    required_input_names(spec::KernelSpec; have=inputs(spec), want=outputs(spec))
    required_input_names(p::Plan)

Return a tuple of input names for a new cut, in HAVE order. Include inputs
read by the selected recipes, returned directly or needed for checks such as
shape, alias agreement and nested calls. An input's own type declaration
alone does not require passing it to the new cut. The original plan and its
checks are unchanged.

The specification form preserves the requested names, counting a repeated
port once. The plan form uses the planned names, which can resolve a single
alias to its representative. Query before binding data, then pass the result
as `have` to [`prepare`](@ref) or [`cpp_entry`](@ref) with the same `want`.
"""
required_input_names(p::Plan) = _required_input_names(p, p.have)

# The position in a planned HAVE boundary of the port a caller names by an
# alias, or `nothing`. `plan` keeps one canonical value per HAVE identity, so
# a port selected through an alias (`b = a` in a kernel, a submodel whose
# return is a local) is held under its class root's name, and a later call
# naming the port as `prepare` accepted it misses that name. A name is
# resolved only to a value of the boundary; one naming two is ambiguous.
_have_alias_index(::Nothing, have, name::Symbol) = nothing
function _have_alias_index(g::Graph, have, name::Symbol)
    ids = _vector(v -> canon_id(g, v.id), ValueId, have)
    representatives = _alias_representatives(g)
    found = nothing
    for v in values(g.values)
        v.name === name || continue
        cid = canon_id(g, v.id)
        index = findfirst(==(get(representatives, cid, cid)), ids)
        index === nothing && continue
        found === nothing || found == index || throw(ArgumentError(
            "port name :$name names more than one HAVE port of this boundary: " *
            ":$(have[found].name) and :$(have[index].name)"))
        found = index
    end
    found
end

# The position of the HAVE port `name` names: the first port of that name,
# else the port it names by an alias; `nothing` when it names none.
function _have_port_index(g::Union{Graph,Nothing}, have, name::Symbol)
    index = findfirst(v -> v.name === name, have)
    index === nothing ? _have_alias_index(g, have, name) : index
end

function _plan_selection(g::Graph, have_ids::Set{ValueId}, want_ids::Vector{ValueId})
    reachable = _backward_recipes(g, have_ids, want_ids)
    split = _forced_split_selection(g, have_ids, want_ids, reachable)
    order, cost, candidates = split === nothing ?
        _whole_selection(g, have_ids, want_ids, reachable) : split
    recipes = [g.recipes[rid] for rid in order]
    producer = Dict{ValueId,Recipe}()
    for r in recipes, o in r.outputs
        cid = canon_id(g, o.id)
        cid in have_ids && continue
        haskey(producer, cid) || (producer[cid] = r)
    end
    recipes, producer, cost, candidates
end

function _whole_selection(g::Graph, have_ids::Set{ValueId}, want_ids::Vector{ValueId},
                          reachable::Vector{Int})
    queries = _independent_queries(g, have_ids, want_ids, reachable)
    selected = Int[]
    cost = 0.0
    for (have, want, ids) in queries
        _candidate_recipes(g, have, want, ids)
        component = _Search(g, have, want, ids)
        _seed_greedy_incumbent!(component)
        _search!(component, Int[], 0.0)
        if component.best_sel === nothing
            if component.saw_cyclic_complete
                names = join((string(g.values[w].name) for w in component.want), ", ")
                throw(PlanningError("Cannot produce $names: every complete recipe selection contains a cycle"))
            end
            throw(PlanningError(_impossible_message(g, have_ids, want_ids, reachable)))
        end
        append!(selected, component.best_sel)
        cost += component.best_cost
    end

    order = _topo(g, selected, have_ids)
    order === nothing && throw(PlanningError("selected computation contains a cycle"))
    candidates = length(queries) == 1 ? reachable : sort!(reduce(vcat, [q.candidates for q in queries]))
    order, cost, candidates
end

# Diagnose why `want` cannot be produced: report the values on the missing
# frontier that have no available producer (gist §16). Reachability is over
# value classes, as the planner's selection is: a recipe reads the value it was
# built with, which can be an alias of a HAVE value (a spliced call's formal is
# one of its actual), and that value is available too.
function _impossible_message(g::Graph, have::Set{ValueId}, want::Vector{ValueId}, cand::Vector{Int})
    # A value is reachable if in `have` or produced by a candidate whose inputs
    # are (transitively) reachable.
    reachable = Set{ValueId}(canon_id(g, id) for id in have)
    changed = true
    while changed
        changed = false
        for rid in cand
            r = g.recipes[rid]
            if all(inp -> canon_id(g, inp.id) in reachable, r.inputs)
                for o in r.outputs
                    cid = canon_id(g, o.id)
                    if !(cid in reachable)
                        push!(reachable, cid)
                        changed = true
                    end
                end
            end
        end
    end
    missing_wants = [w for w in want if !(canon_id(g, w) in reachable)]
    io = IOBuffer()
    havestr = join(sort([string(g.values[i].name) for i in have]), ", ")
    println(io, "Cannot produce ",
            join([string(g.values[w].name) for w in missing_wants], ", "),
            " from available values {", havestr, "}.")
    println(io, "Missing frontier:")
    # Report unreachable values that block progress.
    blocked = Set{ValueId}()
    for w in missing_wants
        _collect_blocked!(blocked, g, w, reachable, have)
    end
    for vid in sort(collect(blocked))
        name = g.values[vid].name
        if isempty(producers_of(g, vid))
            println(io, "  ", name, " has no producer and is not in HAVE")
        else
            println(io, "  ", name, " can only be produced from unavailable inputs")
        end
    end
    String(take!(io))
end

function _collect_blocked!(blocked, g, vid, reachable, have)
    vid = canon_id(g, vid)
    (vid in reachable) && return
    (vid in blocked) && return
    push!(blocked, vid)
    for rid in producers_of(g, vid)
        for inp in g.recipes[rid].inputs
            _collect_blocked!(blocked, g, inp.id, reachable, have)
        end
    end
end
