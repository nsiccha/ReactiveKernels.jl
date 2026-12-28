# Single backend-independent plate-invariant hoisting chokepoint.
#
# Every plate backend — native scalar, native nested, C++, JavaScript, and
# JAX host — shares `_split_plate_invariants` to determine which recipes of an
# authored plate cell depend only on plate-invariant inputs and may execute
# once after broadcast-axis validation when the plate is nonempty.
#
# Source backends run `_hoist_plan_plates` as a pre-backend `Plan` pass that
# attaches the split via `_HoistedPlateOp`. `_HoistedPlateOp` is deliberately
# not a subtype of `_AuthoredPlateOp`, so a backend lowering a hoisted plan
# must handle its setup explicitly rather than silently recomputing invariants
# inside the per-cell loop.

struct _PlateInvariantSplit
    shared::Plan
    row::Plan
    outputs::Vector{Value}
    moved::Vector{Int}
    late_shared::Set{Int}
    # Every recipe of the cell ahead of the last `late_shared` one, but for
    # plates and scans over shared values alone (`_plate_shared_region`), is free
    # of observable effects and terminating, though it may throw
    # (`_plate_recipe_pure`). The first cell's recipes up to the late ones can
    # then run once ahead of the cell loop, the late ones after them, and the
    # loop afterwards: the first cell raises what it raises as written, and
    # what it computes again in the loop is unobservable.
    late_prologue::Bool
end

struct _HoistedPlateOp{P<:_AuthoredPlateOp}
    plate::P
    split::_PlateInvariantSplit
end

_is_authored_plate_op(op) = op isa Union{_AuthoredPlateOp,_HoistedPlateOp}
_unwrap_plate_op(op::_AuthoredPlateOp) = op
_unwrap_plate_op(op::_HoistedPlateOp) = op.plate

# Proven pure and nonthrowing for the given concrete argument types: safe to
# reorder across earlier or later per-row computations without altering
# observable effects or first-cell exception order. With `nothrow = false`,
# proven free of effects though it may throw: evaluating it once more is
# unobservable but for the exception it raises. Its value is not read then, so
# it need not be proven consistent, which reading an array (`alpha[g]`) never is.
# The termination proof leaves out loops, whose work would not be small.
# Compiled once: the operation and its argument types are only handed to Julia's
# inference, and every plate body is an operation type of its own.
Base.@nospecializeinfer function _plate_pure_nothrow(@nospecialize(f), @nospecialize(Ts);
                                                     nothrow::Bool = true)
    try
        eff = Base.infer_effects(f, Ts)
        Core.Compiler.is_effect_free(eff) && Core.Compiler.is_terminates(eff) &&
            (!nothrow || (Core.Compiler.is_nothrow(eff) && Core.Compiler.is_consistent(eff)))
    catch
        false
    end
end

function _plate_recipe_output_type(r::Recipe, input_types)
    if r.op isa _BoundConstant
        T = typeof(r.op.value)
        return T isa DataType && isconcretetype(T) ? T : Any
    end
    _assigned_value_type(_assigned_type(only(r.outputs)),
                         _plate_movable_return_type(r.op, input_types))
end

function _plate_recipe_pure_nothrow(r::Recipe, input_types; nothrow::Bool = true)
    r.effectful && return false
    r.op isa _BoundConstant && return true
    r.op isa _LoweredOnlyOp && return false
    D = _assigned_type(only(r.outputs))
    typed_local = D !== Any
    # `identity` and written numeric literals are pure and nonthrowing for any
    # value type unless a typed local declaration inserts a conversion.
    if !typed_local && ((r.op === identity && length(r.inputs) == 1) || _partial_written_literal(r))
        return true
    end
    input_types !== nothing && all(T -> T isa Type && isconcretetype(T), input_types) ||
        return false
    _plate_pure_nothrow(r.op, input_types; nothrow) || return false
    if typed_local
        T = _plate_movable_return_type(r.op, input_types)
        (isconcretetype(D) && isconcretetype(T) &&
         _plate_pure_nothrow(Base.convert, (Type{D}, T); nothrow)) || return false
    end
    true
end
# A plate or scan whose cells declare no effect: over shared values alone it is
# shared work, as the statements of those cells would be.
_plate_shared_region(r::Recipe) = r.op isa _LoweredOnlyOp && !r.effectful &&
    !isempty(r.inputs) && length(r.outputs) == 1 && !_plate_region_effectful(r.op)
_plate_region_effectful(op::Union{_AuthoredPlateOp,_AuthoredScanOp}) =
    _any_of(q -> q.effectful || _plate_region_effectful(q.op), op.kernel.plan.recipes)
_plate_region_effectful(op::_AuthoredPlateCellOp) = _plate_region_effectful(op.plate)
_plate_region_effectful(op) = false
_plate_recipe_pure(r::Recipe, input_types) = _plate_recipe_pure_nothrow(r, input_types; nothrow = false)

# Split a plate cell's `Plan` into hoisted `shared` recipes and a residual `row`
# plan.
#
# - `shared_types`: tuple aligned with `p.have`; non-`nothing` entries mark
#   plate-invariant ports (carrying the port's cell type, or `Any` when untyped).
# - `all_types`: optional tuple aligned with `p.have` giving the cell type of
#   every port (including mapped element types), so preceding pure nonthrowing
#   per-row recipes such as `z = (y - mu) / sigma` do not block hoisting a later
#   shared recipe such as `log(sigma)`.
# - `proven`: optional Bool tuple aligned with `p.have` (`_cell_inputs_proven`);
#   unproven checked inputs are not seeded into `shared`. When omitted, non-
#   authored checks (`input_check!`) disable hoisting altogether.
# - `output_allowed`: predicate on inferred output type (e.g. `_CPP_SCALAR_TYPES`
#   for C++ so array workspace lifetimes stay cell-scoped).
# - `allow_result`: whether a recipe producing a `p.want` output may move.
# - `require_concrete`: whether moved outputs must infer to concrete types.
#
# A recipe reading only shared inputs moves to `shared` iff either no earlier
# per-row recipe can throw or produce observable effects (`!prefix_has_effect`),
# or this recipe is itself proven pure and nonthrowing. A shared recipe blocked
# only by `prefix_has_effect` (and its downstream shared-only dependents) is
# recorded in `late_shared` and kept in `row` in plan order so first-cell error
# and effect order is preserved. `late_prologue` records whether every per-row
# recipe ahead of the last late one is pure though it may throw.
function _split_plate_invariants(p::Plan, shared_types;
                                 all_types = nothing,
                                 proven = nothing,
                                 output_allowed = Returns(true),
                                 allow_result::Bool = true,
                                 require_concrete::Bool = true)
    proven === nothing && !all(c -> _authored_check(c.f), p.checks) && return nothing
    g = p.graph
    cid(v) = canon_id(g, v.id)
    shared_have_ids = Set{ValueId}()
    value_types = Dict{ValueId,Any}()
    have = Value[]
    for (pos, (v, ST)) in enumerate(zip(p.have, shared_types))
        id = cid(v)
        if all_types !== nothing && pos <= length(all_types)
            AT = all_types[pos]
            AT !== nothing && AT isa Type && isconcretetype(AT) && (value_types[id] = AT)
        end
        if ST !== nothing && (proven === nothing || proven[pos])
            push!(shared_have_ids, id)
            push!(have, v)
            ST isa Type && isconcretetype(ST) && (value_types[id] = ST)
        end
    end
    isempty(shared_have_ids) && return nothing
    want_ids = Set(cid(v) for v in p.want)
    prefix_has_effect = false
    # An earlier per-row recipe may have an observable effect, not only throw.
    prefix_impure = false
    late_prologue = true
    regions = false
    moved = Int[]
    late_shared = Set{Int}()
    # The cell's own types for `r`'s inputs, or `nothing`.
    blocking!(r, types) = prefix_impure || _plate_recipe_pure(r, types) || (prefix_impure = true)
    late!(index) = (push!(late_shared, index); prefix_impure && (late_prologue = false))
    shared_only_ids = copy(shared_have_ids)
    recipe_index = 0
    prefix, residual, _ = _partial_split(p, shared_have_ids, Set{Int}()) do r, prefix_owned
        recipe_index += 1
        has_types = all(v -> haskey(value_types, cid(v)), r.inputs)
        in_types = has_types ? Tuple(_input_list(v -> value_types[cid(v)], r.inputs)) : nothing
        concrete_inputs = in_types !== nothing &&
            all(T -> T isa Type && isconcretetype(T), in_types)
        pure_single = !r.effectful && length(r.outputs) == 1 && !(r.op isa _LoweredOnlyOp) &&
            (!isempty(r.inputs) || _partial_written_literal(r))
        if pure_single && all(v -> cid(v) in prefix_owned, r.inputs)
            out = only(r.outputs)
            out_id = cid(out)
            T = concrete_inputs ? _plate_recipe_output_type(r, in_types) : valtype(out)
            T isa Type && isconcretetype(T) && (value_types[out_id] = T)
            type_ok = (!require_concrete || (T isa Type && isconcretetype(T))) && output_allowed(T)
            result_ok = allow_result || !(out_id in want_ids)
            r_pure_nothrow = _plate_recipe_pure_nothrow(r, concrete_inputs ? in_types : nothing)
            if type_ok && result_ok && (!prefix_has_effect || r_pure_nothrow)
                push!(moved, recipe_index)
                push!(shared_only_ids, out_id)
                return true
            elseif type_ok && result_ok
                late!(recipe_index)
                push!(shared_only_ids, out_id)
                return false
            else
                r_pure_nothrow || (prefix_has_effect = true;
                                   blocking!(r, concrete_inputs ? in_types : nothing))
                return false
            end
        elseif pure_single && all(v -> cid(v) in shared_only_ids, r.inputs)
            out = only(r.outputs)
            out_id = cid(out)
            T = concrete_inputs ? _plate_recipe_output_type(r, in_types) : valtype(out)
            T isa Type && isconcretetype(T) && (value_types[out_id] = T)
            type_ok = (!require_concrete || (T isa Type && isconcretetype(T))) && output_allowed(T)
            result_ok = allow_result || !(out_id in want_ids)
            if type_ok && result_ok
                late!(recipe_index)
                push!(shared_only_ids, out_id)
            else
                _plate_recipe_pure_nothrow(r, concrete_inputs ? in_types : nothing) ||
                    (prefix_has_effect = true;
                     blocking!(r, concrete_inputs ? in_types : nothing))
            end
            return false
        elseif !r.effectful && !(r.op isa _BoundConstant) &&
                !_partial_written_literal(r) &&
                all(v -> cid(v) in shared_only_ids, r.inputs)
            if prefix_has_effect
                late!(recipe_index)
            end
            foreach(v -> push!(shared_only_ids, cid(v)), r.outputs)
            row_pure_nothrow = length(r.outputs) == 1 && !(r.op isa _LoweredOnlyOp) &&
                _plate_recipe_pure_nothrow(r, concrete_inputs ? in_types : nothing)
            region = _plate_shared_region(r)
            regions |= region
            row_pure_nothrow || (prefix_has_effect = true;
                                 region || (prefix_impure = true))
            if length(r.outputs) == 1 && concrete_inputs && !(r.op isa _LoweredOnlyOp)
                T = _plate_recipe_output_type(r, in_types)
                T isa Type && isconcretetype(T) && (value_types[cid(only(r.outputs))] = T)
            elseif region && require_concrete
                # What reads this plate or scan can only move with its type.
                out_id = cid(only(r.outputs))
                T = get(_plate_contract_value_types(p; have_types = copy(value_types),
                                                    checked = true), out_id, Any)
                T isa Type && isconcretetype(T) && (value_types[out_id] = T)
            end
            return false
        else
            row_pure_nothrow = !r.effectful && !(r.op isa _LoweredOnlyOp) &&
                length(r.outputs) == 1 &&
                _plate_recipe_pure_nothrow(r, concrete_inputs ? in_types : nothing)
            row_pure_nothrow || (prefix_has_effect = true;
                                 !r.effectful && !(r.op isa _LoweredOnlyOp) &&
                                     length(r.outputs) == 1 ?
                                     blocking!(r, concrete_inputs ? in_types : nothing) :
                                     (prefix_impure = true))
            if length(r.outputs) == 1 && concrete_inputs && !(r.op isa _LoweredOnlyOp)
                T = _plate_recipe_output_type(r, in_types)
                T isa Type && isconcretetype(T) && (value_types[cid(only(r.outputs))] = T)
            end
            return false
        end
    end
    isempty(moved) && isempty(late_shared) && !regions && return nothing
    outputs = Value[only(r.outputs) for r in prefix]
    # Preserve `p.producer` on both plans so stable rewrites in `row` (such as
    # `log(exp(t))`) can inspect a shared producer's operands directly. Keep
    # `shared.want` empty so backends mark locally-bound hoisted values as
    # possibly unused when a rewrite bypasses them.
    shared = Plan(g, have, Value[], prefix, p.producer, p.cost, p.candidates, InputCheck[])
    row = Plan(g, [p.have; outputs], p.want, residual, p.producer, p.cost, p.candidates, p.checks)
    _PlateInvariantSplit(shared, row, outputs, moved, late_shared,
                         late_prologue && !isempty(late_shared))
end

# The `late_shared` recipes of `split` that can leave a cell that holds a plate
# (`_nested_plate_invariants`), in plan order: each reads shared inputs, moved
# work or another of these alone. With `regions`, a plate or scan over shared
# values (`_plate_shared_region`) leaves the cell as well, unless it computes the
# cell's result; otherwise it stays in the cell, with what reads it.
function _nested_late_invariants(inner::Plan, split::_PlateInvariantSplit;
                                 movable = Returns(true), regions::Bool = false)
    g = inner.graph
    available = Set{ValueId}(canon_id(g, v.id) for v in Iterators.flatten((split.shared.have, split.outputs)))
    wanted = Set{ValueId}(canon_id(g, v.id) for v in inner.want)
    late = Int[]
    for (i, r) in enumerate(inner.recipes)
        region = regions && _plate_shared_region(r) &&
            !(canon_id(g, only(r.outputs).id) in wanted)
        region || i in split.late_shared && !(r.op isa _LoweredOnlyOp) || continue
        length(r.outputs) == 1 && movable(r) &&
            all(v -> canon_id(g, v.id) in available, r.inputs) || continue
        push!(late, i)
        push!(available, canon_id(g, only(r.outputs).id))
    end
    late
end

# The split a source backend (C++, JavaScript, JAX host) emits. It runs
# `shared` once above the cells of a nonempty plate, so the shared work behind
# a statement that may throw (`late_shared`) goes there too, as native codegen
# runs it ahead of its cell loop (`_nested_plate_invariants`):
# - where the statements ahead of it are proven pure (`late_prologue`),
#   `shared` runs those of the first cell in their place, so that the first
#   cell raises what it raises as written;
# - in a cell that holds a plate, the shared work runs ahead of statements
#   without that proof;
# - in any other cell it stays behind them, and the first cell alone computes
#   it (`_source_first_cell_values`).
#
# `shared.have` then lists the plate's per-cell arguments that the first cell
# reads there, for which a backend passes the first cell's elements, and
# `shared.checks` the cell's input checks that come ahead of that work.
function _source_plate_split(p::Plan, shared_types; kwargs...)
    split = _split_plate_invariants(p, shared_types; kwargs...)
    split === nothing && return nothing
    # A recipe without inputs has no type that `output_allowed` accepted.
    late = _nested_late_invariants(p, split; regions = true,
        movable = r -> !isempty(r.inputs) || _partial_written_literal(r))
    isempty(late) && return split
    left = sort!([split.moved; late])
    # A plate or scan that is not late has nothing ahead of it that can raise.
    own = Int[i for i in 1:something(findlast(in(split.late_shared), 1:last(late)), 0)
              if !(i in left)]
    if !isempty(own) && (!split.late_prologue ||
            any(i -> p.recipes[i].op isa Union{_LoweredOnlyOp,_SharedCall}, own))
        any(r -> r.op isa _AuthoredPlateOp, p.recipes) || return split
        empty!(own)
    end
    g = p.graph
    function ids(values)
        found = Set{ValueId}()
        for v in values
            v isa Value && push!(found, canon_id(g, v.id))
        end
        found
    end
    recipes = Recipe[p.recipes[i] for i in sort!([left; own])]
    known = union(ids(p.have), ids(Iterators.flatten(r.outputs for r in recipes)))
    checks = InputCheck[c for c in p.checks if issubset(ids(c.args), known)]
    read = union(ids(split.shared.have), ids(Iterators.flatten(r.inputs for r in recipes)),
                 ids(Iterators.flatten(c.args for c in checks)))
    outputs = Value[only(p.recipes[i].outputs) for i in left]
    shared = Plan(g, Value[v for v in p.have if canon_id(g, v.id) in read], Value[], recipes,
                  p.producer, p.cost, p.candidates, checks)
    row = Plan(g, [p.have; outputs], p.want,
               Recipe[r for (i, r) in enumerate(p.recipes) if !(i in left)],
               p.producer, p.cost, p.candidates, p.checks)
    _PlateInvariantSplit(shared, row, outputs, left, setdiff(split.late_shared, late), false)
end

# The same split of a scan's step, for a scan without `history` whose arguments
# have `types`: the carry and the sequences' elements are per step, the other
# arguments shared. A backend runs `shared` once, ahead of the loop of a scan
# with at least one step, where the carry is still the scan's seed. Native code
# does the same with the parts of `_scan_split_shared`.
function _source_scan_split(op::_AuthoredScanOp{K,A}, types) where {K,A}
    all_types = Any[T isa Type && T <: Base.RefValue ? eltype(T) : T for T in _scan_step_argument_types(op, types)]
    steps = length(all_types) - count(i -> i in A, 2:length(types))
    _source_plate_split(op.kernel.plan, Any[k > steps ? T : nothing for (k, T) in enumerate(all_types)]; all_types)
end

# The values a source backend computes in a plate's first cell alone, and holds
# for the others: the shared work `split` leaves in the cell of plan `body`.
# One with several results, a nested plate or scan, or a recipe without inputs
# has no type that `output_allowed` accepted, and stays in every cell.
function _source_first_cell_values(body::Plan, split)
    held = Set{ValueId}()
    split === nothing && return held
    for i in split.late_shared
        r = body.recipes[i]
        length(r.outputs) == 1 && !(r.op isa _LoweredOnlyOp) &&
            (!isempty(r.inputs) || _partial_written_literal(r)) &&
            push!(held, canon_id(body.graph, only(r.outputs).id))
    end
    held
end

# Two guards of first-cell work without a line between them are one: `lines`
# ends with a guarded block whose `if` is line `at`, and the previous block
# ended at line `closed[]`, with a line of its own where `brace`.
function _join_first_cell_guards!(lines, at::Int, closed::Base.RefValue{Int}; brace::Bool)
    closed[] == at - 1 && deleteat!(lines, brace ? (at-1:at) : (at:at))
    closed[] = length(lines)
    nothing
end

_plate_default_shared_input(j::Int, atomic, T) =
    j in atomic || (T isa Type && T <: Number)

# Structural pre-backend `Plan` chokepoint: walk `p` with propagated value
# types and rewrite every hoistable `_AuthoredPlateOp` (including nested plates
# and plates inside `_LSRegion`s) into `_HoistedPlateOp(plate, split)`.
# Returns `p` unchanged when no plate in `p` requires hoisting.
function _hoist_plan_plates(p::Plan, input_types;
                            output_allowed = Returns(true),
                            shared_input = _plate_default_shared_input)
    g = p.graph
    have_types = Dict{ValueId,Any}()
    for (v, T) in zip(p.have, input_types)
        T !== nothing && (have_types[canon_id(g, v.id)] = T)
    end
    value_types = _plate_contract_value_types(p; have_types, checked = true)
    changed = false
    recipes = Vector{Recipe}(undef, length(p.recipes))
    replaced = IdDict{Recipe,Recipe}()
    for (idx, r) in enumerate(p.recipes)
        op = r.op
        new_op = op
        if op isa _AuthoredPlateOp
            atomic = _plate_atomic(op)
            inner = op.kernel.plan
            arg_types = Any[get(value_types, canon_id(g, v.id), valtype(v)) for v in r.inputs]
            all_types = Tuple(_plate_contract_argument_type(T, j in atomic)
                              for (j, T) in enumerate(arg_types))
            shared_types = Tuple(shared_input(j, atomic, T) ? all_types[j] : nothing
                                 for (j, T) in enumerate(arg_types))
            split = _source_plate_split(inner, shared_types; all_types, output_allowed)
            has_moved = split !== nothing && !isempty(split.moved)
            row_plan = has_moved ? split.row : inner
            shared_plan = has_moved ? split.shared : nothing
            # Propagate types into `row_plan` so nested plates hoist too, and
            # into the shared work, which can hold plates of its own.
            row_have_types = if has_moved
                inner_vt = _plate_contract_value_types(inner;
                    have_types = Dict{ValueId,Any}(canon_id(inner.graph, v.id) => T
                        for (v, T) in zip(inner.have, all_types) if T !== nothing),
                    checked = true)
                any(q -> q.op isa _AuthoredPlateOp, shared_plan.recipes) &&
                    (shared_plan = _hoist_plan_plates(shared_plan,
                        Any[get(inner_vt, canon_id(inner.graph, v.id), valtype(v))
                            for v in shared_plan.have]; output_allowed, shared_input))
                Any[all_types...; Any[get(inner_vt, canon_id(inner.graph, v.id), valtype(v))
                                      for v in split.outputs]]
            else
                Any[all_types...]
            end
            hoisted_row = _hoist_plan_plates(row_plan, row_have_types; output_allowed, shared_input)
            if has_moved || hoisted_row !== row_plan
                final_split = has_moved ?
                    _PlateInvariantSplit(shared_plan, hoisted_row, split.outputs,
                                         split.moved, split.late_shared,
                                         split.late_prologue) :
                    _PlateInvariantSplit(Plan(inner.graph, Value[], Value[], Recipe[],
                                              inner.producer, 0.0, Recipe[], InputCheck[]),
                                         hoisted_row, Value[], Int[],
                                         split === nothing ? Set{Int}() : split.late_shared,
                                         split !== nothing && split.late_prologue)
                new_op = _HoistedPlateOp(op, final_split)
            end
        elseif op isa _LSRegion
            lit_types = Any[get(value_types, canon_id(g, v.id), valtype(v)) for v in r.inputs]
            hoisted_lit = _hoist_plan_plates(op.literal, lit_types; output_allowed, shared_input)
            if hoisted_lit !== op.literal
                new_op = _LSRegion{typeof(op.kernel)}(op.fast, hoisted_lit, op.statistics,
                                                      op.guarded, op.kernel)
            end
        end
        if new_op !== op
            changed = true
            nr = Recipe(r.id, r.inputs, r.outputs, new_op, r.cost, r.cse_key, r.effectful, r.source)
            recipes[idx] = nr
            replaced[r] = nr
        else
            recipes[idx] = r
        end
    end
    changed || return p
    producer = Dict{ValueId,Recipe}(k => get(replaced, v, v) for (k, v) in p.producer)
    Plan(g, p.have, p.want, recipes, producer, p.cost, p.candidates, p.checks)
end
