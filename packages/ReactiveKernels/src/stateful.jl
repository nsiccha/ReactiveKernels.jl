# A closed-world compiled reactive state. Unlike `ReactiveState`, which plans
# arbitrary demands dynamically, a `ReactiveProgram` fixes its HAVE/WANT
# boundary once and emits one lazy getter kernel per reachable state value.
# Runtime mutation therefore performs only validity propagation; runtime reads
# perform only generated validity checks and the selected recipe calls.

"""
    reactive_program(object)

Return the [`ReactiveProgram`](@ref) backing a public wrapper around compiled
reactive state. Concrete wrapper types define the corresponding method; a bare
[`CompiledReactiveState`](@ref) exposes its program directly as `state.program`.
"""
function reactive_program end

"""
    ReactiveValue

A state-local typed handle returned by [`statevalue`](@ref). Keep these handles in
hot code: their slot index is a type parameter, so `get!`, `set!`, and `touch!`
use literal tuple indices without dictionary lookup.
"""
struct ReactiveValue{I,T}
    token::Base.RefValue{Nothing}
    graph::Graph
    value::Value{T}
end

valtype(::ReactiveValue{I,T}) where {I,T} = T
_slot_index(::ReactiveValue{I}) where {I} = I
Base.show(io::IO, value::ReactiveValue) = print(io, "state(", value.value, ")")

struct _ReactiveGetter{F,O}
    f::F
    callables::O
    ast::Expr
end

# Enter the generated body with positional operands. The generic RGF call
# packs them into a temporary tuple, which can escape across nested getters.
@inline @generated function (getter::_ReactiveGetter{F})(getters, slots, valid) where {F}
    _native_body_call_expr(F, :(getfield(getter, :f)),
        Any[:(getfield(getter, :callables)), :getters, :slots, :valid])
end

# In-place variant produced by `prepare_reactive_nonallocating`. It carries an
# extra injected `cache_apply` callable, passed positionally to the generated
# getter alongside the pure callables tuple. The generated body routes selected
# single-output recipes through `cache_apply` so a stale slot buffer is reused
# in place instead of allocating a fresh recipe return. `get!` calls both getter
# variants through the same `(getters, slots, valid)` interface.
struct _ReactiveGetterInPlace{F,O,A}
    f::F
    callables::O
    cache_apply::A
    ast::Expr
end

@inline @generated function (getter::_ReactiveGetterInPlace{F})(getters, slots, valid) where {F}
    _native_body_call_expr(F, :(getfield(getter, :f)),
        Any[:(getfield(getter, :callables)), :(getfield(getter, :cache_apply)),
            :getters, :slots, :valid])
end

"""
    ReactiveProgram

A prepared, inspectable state program produced by [`prepare_reactive`](@ref).
It contains a single selected `Plan`, an initialization kernel, compiled lazy
getter kernels, and a precomputed dependency graph for invalidation.
"""
struct ReactiveProgram{H,G,V,IN,OUT,C}
    token::Base.RefValue{Nothing}
    graph::Graph
    graph_version::Int
    handles::H
    getters::G
    values::V
    inputs::IN
    outputs::OUT
    index::Dict{ValueId,Int}
    dependents::Vector{Vector{Int}}
    sources::BitVector
    # The slots whose array the next evaluation of their recipe fills again. Such a
    # slot only ever holds an array that its state made (`_own_result`).
    inplace::BitVector
    plan::Plan
    # The plates whose cells a change to some elements of a HAVE array reruns
    # one by one (`_CellPlate`, stateful_cells.jl); `()` for none.
    cells::C
end

# The per-instance state of element-level invalidation (stateful_cells.jl).
# All but the scratch list of positions are indexed by slot and empty when
# the program has no cell plates. `keep` and `marked` last one touch.
# `override` marks a value installed by `assign!` or `freeze!`. `owned` holds
# the private plate buffer that may be overwritten in place. `partials` holds
# a tree of block sums for a plate, built on demand and valid with the plate.
struct _CellState
    keep::BitVector
    marked::BitVector
    override::BitVector
    owned::Vector{Any}
    partials::Vector{Union{Nothing,Vector{Float64}}}
    positions::Vector{Int}
end

function _CellState(count::Int, cells::Bool)
    n = cells ? count : 0
    _CellState(falses(n), falses(n), falses(n), Vector{Any}(nothing, n),
               Vector{Union{Nothing,Vector{Float64}}}(nothing, n), Int[])
end

"""
    CompiledReactiveState

An instance of a [`ReactiveProgram`](@ref). Values live in typed `Ref` slots;
`valid` and `frozen` are runtime state, while all recipe selection and lowering
belong to the shared program. Instances are mutable and not thread-safe.
"""
mutable struct CompiledReactiveState{P,S}
    program::P
    slots::S
    valid::BitVector
    frozen::BitVector
    stack::Vector{Int}
    # The array the state made for each slot when it was copied, or `nothing`.
    # `copyto!` writes only into those. Any other array a slot holds can be the
    # caller's, a recipe's own or the array of another slot.
    own::Vector{Any}
    cellstate::_CellState
end

function _owned_output(plan::Plan, recipe::Recipe, id::ValueId)
    any(value -> canon_id(plan.graph, value.id) == id, plan.have) && return false
    owner = get(plan.producer, id, nothing)
    owner !== nothing && owner.id == recipe.id
end

function _state_values(plan::Plan)
    graph = plan.graph
    result = Value[]
    seen = Set{ValueId}()
    for value in plan.have
        id = canon_id(graph, value.id)
        id in seen && continue
        push!(seen, id)
        push!(result, graph.values[id])
    end
    for recipe in plan.recipes, output in recipe.outputs
        id = canon_id(graph, output.id)
        _owned_output(plan, recipe, id) || continue
        id in seen && continue
        push!(seen, id)
        push!(result, graph.values[id])
    end
    result
end

function _state_handles(token, graph::Graph, values)
    Tuple(begin
        T = valtype(value)
        ReactiveValue{i,T}(token, graph, value)
    end for (i, value) in enumerate(values))
end

function _state_dependencies(plan::Plan, index)
    graph = plan.graph
    dependents = [Int[] for _ in 1:length(index)]
    for recipe in plan.recipes, output in recipe.outputs
        output_id = canon_id(graph, output.id)
        _owned_output(plan, recipe, output_id) || continue
        output_index = index[output_id]
        for input in recipe.inputs
            input_index = index[canon_id(graph, input.id)]
            output_index in dependents[input_index] ||
                push!(dependents[input_index], output_index)
        end
    end
    dependents
end

# `mutating_slots` holds the slot indices whose (single-output, owned) producer
# recipe was selected for in-place evaluation. It is always empty for the pure
# `prepare_reactive` program. For a slot in the set, the store site is routed through the
# injected `__cache_apply__` helper (see `_ReactiveGetterInPlace`).
function _ensure_expr(plan::Plan, index, recipe_index, id::ValueId,
                      mutating_slots::Set{Int} = Set{Int}(), ops = nothing)
    graph = plan.graph
    slot_index = index[id]
    recipe = get(plan.producer, id, nothing)
    if recipe === nothing
        return quote
            __valid__[$slot_index] || error(
                "compiled reactive source slot $slot_index is invalid",
            )
        end
    end

    body = Expr(:block)
    for input in recipe.inputs
        input_id = canon_id(graph, input.id)
        # Each slot already has a getter. Refer to it instead of copying its
        # ancestor body at every input occurrence: a shared DAG otherwise grows
        # into an exponentially large expression tree. Keep these calls inside
        # this slot's validity guard and in input order, so valid/frozen cut
        # points and collateral outputs still suppress upstream evaluation.
        input_index = index[input_id]
        push!(body.args, :(__getters__[$input_index](__getters__, __slots__, __valid__)))
    end
    args = [:(__slots__[$(index[canon_id(graph, input.id)])][]) for input in recipe.inputs]
    k = recipe_index[recipe.id]

    if length(recipe.outputs) == 1 && slot_index in mutating_slots
        # In-place single-output store (`slot_index == output_index` here). The
        # slot IS the per-instance cache: on the first touch the slot Ref is
        # undefined (`_state_slots` seeds derived slots with `Ref{T}()`), so seed
        # it with the ordinary allocating op; on every later (post-invalidation)
        # evaluation reuse the surviving buffer through `__cache_apply__`.
        # `_invalidate_dependents!` only flips validity and never clears a slot,
        # so an assigned slot stays assigned across invalidate→recompute cycles.
        # The helper's RETURN is stored unconditionally: `apply!!`-style helpers
        # mutate-and-return the cache, or return a fresh object on resize / an
        # immutable / a shape change, and either must land back in the slot.
        # `_own_result` copies a fresh object that is an operand's own array: the next
        # evaluation would otherwise fill that operand.
        own_result = GlobalRef(@__MODULE__, :_own_result)
        # A caller can hand a result back as a HAVE, even one this recipe
        # does not read. In that case run the first-call path again instead
        # of filling a buffer that is now an input.
        shares = GlobalRef(@__MODULE__, :_any_storage_shared)
        reusable = :(isassigned(__slots__[$slot_index]))
        for source in plan.have
            i = index[canon_id(graph, source.id)]
            reusable = :($reusable && !$shares(__slots__[$slot_index][], __slots__[$i][]))
        end
        push!(body.args, quote
            if !__valid__[$slot_index]
                __slots__[$slot_index][] = $own_result(__slots__[$slot_index],
                    $reusable ?
                        __cache_apply__(__slots__[$slot_index][], __callables__[$k], $(args...)) :
                        __callables__[$k]($(args...)),
                    $(args...))
                __valid__[$slot_index] = true
            end
        end)
    else
        # Pure path: straight-line allocate-and-store in recipe output order.
        # Multi-output recipes always take this branch (single-output-only hook).
        # Result locals are named DETERMINISTICALLY from the stable recipe index `k`
        # (and the output position), NOT a fresh gensym: a gensym differs on every
        # getter build, so two structurally identical programs (e.g. two
        # `specialize=true` constructions of the same signature) produced distinct
        # RuntimeGeneratedFunction ASTs -> distinct getter/program TYPES -> a full
        # recompile per construction. A stable name makes the ASTs identical, so the
        # RGF/type is reused. `k` is unique per recipe (recipe_index is a bijection),
        # and each getter has its own function scope, including the getters for
        # different outputs of one recipe.
        # With untyped slots Julia otherwise boxes the operation together
        # with its source at every call. Ask about the operands separately
        # after running the original operation.
        call = if ops !== nothing && ops[k] isa _AskedOperation
            keep = GlobalRef(@__MODULE__, :_owned_copy_beside)
            :($keep(getfield(__callables__[$k], :f)($(args...)), $(args...)))
        else
            :(__callables__[$k]($(args...)))
        end
        multiple = length(recipe.outputs) != 1
        results = if multiple
            names = [Symbol("__recipe_result_", k, "_", position)
                     for position in 1:length(recipe.outputs)]
            push!(body.args, Expr(:(=), Expr(:tuple, names...), call))
            names
        else
            name = Symbol("__recipe_result_", k)
            push!(body.args, :($name = $call))
            (name,)
        end
        for (position, output) in enumerate(recipe.outputs)
            output_id = canon_id(graph, output.id)
            _owned_output(plan, recipe, output_id) || continue
            output_index = index[output_id]
            value_expr = results[position]
            push!(body.args, quote
                if !__valid__[$output_index]
                    __slots__[$output_index][] = $value_expr
                    __valid__[$output_index] = true
                end
            end)
        end
    end

    quote
        if !__valid__[$slot_index]
            $body
        end
    end
end

function _getter_ast(plan::Plan, index, recipe_index, id::ValueId;
                     in_place::Bool = false, ops = nothing,
                     mutating_slots::Set{Int} = Set{Int}())
    slot_index = index[id]
    body = Expr(:block)
    push!(body.args, _ensure_expr(plan, index, recipe_index, id, mutating_slots, ops))
    push!(body.args, :(return __slots__[$slot_index][]))
    signature = in_place ?
        Expr(:tuple, :__callables__, :__cache_apply__, :__getters__, :__slots__, :__valid__) :
        Expr(:tuple, :__callables__, :__getters__, :__slots__, :__valid__)
    Expr(:function, signature, body)
end

function _prepare_getter(plan::Plan, index, recipe_index, id::ValueId;
                         cache_apply = nothing,
                         mutating_slots::Set{Int} = Set{Int}(),
                         ops::Tuple = Tuple(recipe.op for recipe in plan.recipes))
    in_place = cache_apply !== nothing
    ast = _getter_ast(plan, index, recipe_index, id;
                      in_place = in_place, mutating_slots = mutating_slots, ops = ops)
    in_place ?
        _ReactiveGetterInPlace(compile(ast), ops, cache_apply, ast) :
        _ReactiveGetter(compile(ast), ops, ast)
end

# The stable rewrites (`stable_rewrites.jl`) in a compiled reactive state. Each
# state value has its own slot, which `freeze!` and `assign!` can set, so a
# getter reads every recipe input from its slot and a rewrite never reads past
# one recipe: `w = log(v)` keeps reading `v`'s slot even where `v = exp(u)`.
# A composition inside one recipe's source is rewritten as `prepare` rewrites
# it: the source inlined over its parameters (`inline_sources.jl`), the pass
# run over it, and the result compiled once for every getter that calls the
# recipe. The getters keep calling the recipe through the callables table, so
# their code is the same with and without the rewrites.

# A recipe's source rewritten and compiled with the tables it reads.
struct _StableRecipeOp{F,K,O}
    f::F
    constants::K
    callables::O
end
@inline (op::_StableRecipeOp)(args...) = op.f(op.constants, op.callables, args...)

# The original operation, or a callable for the recipe's rewritten body.
# `producers` pairs an input's position with the recipe that defines it, for an
# evaluator whose values cannot be replaced after they are computed: the
# rewritten body may then read a producer's operand in place of its value, and
# takes every producer's inputs, in order, after the recipe's own. A reactive
# getter names none.
function _stable_recipe_op(r::Recipe, producers = ())
    params = Any[Symbol("#reactive_input#", i) for i in eachindex(r.inputs)]
    form = _stable_statement(r, params, 1)
    form === nothing && return r.op
    recipes, definitions = Recipe[r], Dict{Symbol,Any}()
    types = Dict{Symbol,Any}(name => valtype(v) for (name, v) in zip(params, r.inputs))
    for (position, producer) in producers
        operands = Any[Symbol("#reactive_input#", length(params) + i) for i in eachindex(producer.inputs)]
        append!(params, operands)
        foreach((name, v) -> types[name] = valtype(v), operands, producer.inputs)
        push!(recipes, producer)
        definition = _stable_statement(producer, operands, length(recipes))
        definition === nothing || (definitions[params[position]] = definition)
    end
    ast = Expr(:function, Expr(:tuple, _CONSTANTS_ARG, _CALLABLES_ARG, params...), Expr(:block, form))
    # `js_source` reads this program, with broadcasts of its own, so its calls
    # stay as they are written.
    rewritten = _stable_rewrites(ast, Tuple(recipes), definitions; asks = types)
    rewritten === ast && return r.op
    constants, callables = _lowering_tables(Any[q.op for q in recipes])
    _StableRecipeOp(_compile_as_written(rewritten), constants, _native_table(rewritten, callables))
end
# Recipe `r` at table position `slot` as the statement over `args` that the
# rewrites read, or `nothing` where it keeps its call. A function's call is
# rewritten only through its operands' definitions.
function _stable_statement(r::Recipe, args, slot::Int)
    r.op isa Function && return Expr(:call, r.op, args...)
    form = _inline_source_form(r, args, slot)
    form === nothing ? nothing : form[1]
end

# A plate, a plate cell or a scan run as `prepare` runs it: a one-recipe plan
# over the recipe's own inputs and output, prepared. Their call methods are
# semantic fallbacks (`_LoweredOnlyOp`) that run each cell through the scalar
# kernel's own call and type the buffer at run time: a plate cost about 130 ns
# and 7 allocations per cell, one `plate_cell` read 3.6 µs and 74 allocations,
# where `prepare`'s loop runs the cell in nanoseconds without allocating (snag
# `compiledreactive-566bf27c`). The prepared recipe still reads and writes only
# its own slots, so `freeze!`, `assign!` and invalidation are unchanged. The
# reactive program runs no input checks, so neither does this plan; a recipe
# with several outputs keeps its call. A plate reads one value twice when its
# cells also read a whole operand (`plate(x) do xi; xi / sum(x) end`): the plan
# takes each value once. `in_place`: the plate writes the slot it is given
# (`_PlateSlotOp`).
function _reactive_native_op(plan::Plan, r::Recipe; in_place::Bool = false)
    graph = plan.graph
    length(r.outputs) == 1 || return r.op
    output = only(r.outputs)
    ids = [canon_id(graph, v.id) for v in r.inputs]
    distinct = [i for i in eachindex(ids) if findfirst(==(ids[i]), ids) == i]
    one = Plan(graph, Value[r.inputs[i] for i in distinct], Value[output], Recipe[r],
               Dict{ValueId,Recipe}(canon_id(graph, output.id) => r), r.cost,
               Recipe[r], InputCheck[])
    kernel = _prepare_plan(one)
    if in_place
        kernel = _plate_slot_op(kernel)
        kernel === nothing && return r.op
    end
    length(distinct) == length(ids) ? kernel :
        _DistinctInputs{Tuple(distinct),typeof(kernel)}(kernel)
end

# An operation over its distinct inputs, called with every input.
struct _DistinctInputs{I,K}
    op::K
end
@generated function (f::_DistinctInputs{I})(args::Vararg{Any,N}) where {I,N}
    :($(Expr(:meta, :inline)); f.op($((:(args[$i]) for i in I)...)))
end

# A prepared plate and the same program writing its cells into a given array.
struct _PlateSlotOp{K,F}
    kernel::K
    fill::F
end
@inline (op::_PlateSlotOp)(args::Vararg{Any,N}) where {N} = op.kernel(args...)
@inline _plate_slot_fill(op::_PlateSlotOp, slot, args::Vararg{Any,N}) where {N} =
    op.fill(getfield(op.kernel, :constants), getfield(op.kernel, :callables), slot, args...)
@generated function _plate_slot_fill(f::_DistinctInputs{I}, slot, args::Vararg{Any,N}) where {I,N}
    :($(Expr(:meta, :inline)); _plate_slot_fill(f.op, slot, $((:(args[$i]) for i in I)...)))
end
# The array the plate writes: the slot's own, or a new one where the slot has
# another type or size or an input lies in its memory.
@inline _plate_slot_output(slot, inputs::Tuple, marker, ::Type{T}, output_axes::Tuple{Vararg{Any,N}}) where {T,N} =
    slot isa Array{T,N} && axes(slot) == output_axes && !_replicated_aliases(slot, inputs) ?
        slot : _plate_similar_output(marker, T, output_axes)
# `nothing` where the program does not make its result with one allocation.
function _plate_slot_op(k)
    k isa PreparedKernel && Meta.isexpr(k.ast, :function, 2) || return nothing
    signature, body = k.ast.args
    Meta.isexpr(signature, :tuple) && length(signature.args) >= 2 || return nothing
    slot = gensym(:slot)
    names = Any[Meta.isexpr(a, :(::), 2) ? a.args[1] : a for a in signature.args[3:end]]
    _all_of(a -> a isa Symbol, names) || return nothing
    allocated = 0
    similar_output = GlobalRef(@__MODULE__, :_plate_similar_output)
    written(x) = x
    function written(x::Expr)
        x.head in (:quote, :inert) && return x
        if x.head === :call && length(x.args) == 4 && x.args[1] == similar_output
            allocated += 1
            return Expr(:call, GlobalRef(@__MODULE__, :_plate_slot_output), slot,
                        Expr(:tuple, names...), x.args[2:end]...)
        end
        Expr(x.head, Any[written(a) for a in x.args]...)
    end
    program = Expr(:function, Expr(:tuple, signature.args[1:2]..., slot, signature.args[3:end]...),
                   written(body))
    allocated == 1 || return nothing
    _PlateSlotOp(k, compile(program))
end

# The callables table of the getters: one operation per recipe. A plate, a
# plate cell or a scan runs as `prepare` lowers it (`_reactive_native_op`);
# any other operation is rewritten unless `simplify = false`. A plate whose
# slot is reused in place writes its cells there; another such recipe keeps its
# operation, which selects the in-place method (`_mutating_slots`).
function _reactive_ops(plan::Plan, index, mutating_slots::Set{Int}, reused)
    graph = plan.graph
    Tuple(begin
        in_place = length(recipe.outputs) == 1 &&
            get(index, canon_id(graph, only(recipe.outputs).id), 0) in mutating_slots
        op = in_place ? (recipe.op isa _AuthoredPlateOp ?
                    _reactive_native_op(plan, recipe; in_place) : recipe.op) :
            recipe.op isa _LoweredOnlyOp ? _reactive_native_op(plan, recipe) :
            _simplify() ? _stable_recipe_op(recipe) : recipe.op
        # A valid slot outlives calls in other getters. Keep the result of the
        # lowered operation, including the first value of an in-place slot.
        _kept_operation(op, get(reused, i, false))
    end for (i, recipe) in enumerate(plan.recipes))
end

# Give the destination method the original operation. A replacement buffer
# can be the function's again. Even a refilled plate can hold borrowed entries.
@inline _reactive_refill(apply, cache, op, args...) = apply(cache, op, args...)
@inline function _reactive_refill(apply, cache, op::Union{_KeptOperation,_AskedOperation,_KeptEntries}, args...)
    result = apply(cache, op.f, args...)
    op isa _AskedOperation && !_brings_functions(args...) && return result
    (result === cache || op isa _KeptEntries) && return _owned_entries(result)
    _owned_into(cache, result)
end

# A type is a candidate for in-place reuse when it is a mutable, non-isbits
# object (arrays, `MutableDiffResult`-style containers, any mutable struct):
# those own heap storage a mutating op can fill in place. Scalars/isbits and
# immutable types can only be replaced, so they take the pure branch and never
# rely on the garbage contents of an `isassigned`-but-uninitialized `Ref`.
_mutable_like(::Type{T}) where {T} = ismutabletype(T) && !isbitstype(T)

"""
    _default_is_mutating(recipe) -> Bool

Default per-recipe in-place selector used by [`prepare_reactive_nonallocating`](@ref):
route a single-output recipe through the in-place hook when its output type is
mutable/array-like. A consumer may pass a narrower `is_mutating` to opt only
specific recipes in-place while sharing the same getter codegen.
"""
_default_is_mutating(recipe::Recipe) = _mutable_like(valtype(only(recipe.outputs)))

# Whether the injected `cache_apply` may be handed this recipe's slot value as
# a destination. A hand-written hook owns that decision under its documented
# contract. The MutatingFunctions extension narrows it to recipes whose seeded
# value is fresh storage a destination-passing method fills: the slot is seeded
# with the recipe's first result, which may alias caller data (a field read),
# and `apply!!`'s generic fallback copies later results into it
# (`_nonalloc_destination`).
_reactive_inplace_destination(cache_apply, recipe::Recipe) = true

# The slot indices whose single-output, owned producer recipe is selected for
# in-place evaluation. Empty (so the AST is byte-identical to the pure program)
# whenever no `cache_apply` was injected.
function _mutating_slots(plan::Plan, graph::Graph, index, cache_apply, is_mutating, reused)
    slots, copies = Set{Int}(), Set{Int}()
    cache_apply === nothing && return slots, copies
    for (i, recipe) in enumerate(plan.recipes)
        length(recipe.outputs) == 1 || continue
        output_id = canon_id(graph, only(recipe.outputs).id)
        _owned_output(plan, recipe, output_id) || continue
        is_mutating(recipe) || continue
        T = valtype(only(recipe.outputs))
        if _reactive_inplace_destination(cache_apply, recipe)
            push!(slots, index[output_id])
        elseif get(reused, i, false) === true && isconcretetype(T) && T <: Array{<:Number}
            # A private copy can be refilled even without a registered
            # method. Keep the ordinary native lowering and stable rewrites.
            push!(copies, index[output_id])
        end
    end
    slots, copies
end

"""
    prepare_reactive(graph; have, want, simplify = nothing) -> ReactiveProgram

Prepare a closed-world stateful program. `have` declares the mutable,
authoritative state boundary; `want` declares all downstream values the state
may demand. Planning happens once. Each reachable value receives a compiled
lazy getter that reuses valid slots and recomputes only invalid dependencies.

Instantiate with `state = program(have_values...)`, then obtain typed handles
once with `x = statevalue(program, graph_value)`. Mutate a source with `set!`,
or mutate its stored object in a [`mutate!`](@ref) transaction. Both invalidate
downstream state; `get!` performs the generated minimal recomputation.

The selected graph and runtime slot types are fixed. This is the efficient
state-machine counterpart to the open-ended, dictionary-backed
[`ReactiveState`](@ref).

Invalidation is per value, and per element where the change names its
elements: after `mutate!(f, state, x, index)` or `touch!(state, x, index)`, an
authored plate that reads the HAVE array `x` only at its own cell reruns just
the cells at `index` immediately. A `sum` of a dense `Float64` plate uses
the updated cells. On large plates the first indexed update of a live sum
builds a tree of block sums. Subsequent single edits refresh one block and
its path to the total. Other readers of `x` are invalidated as usual.

Unless `simplify = false` (or the project preference `[ReactiveKernels]
simplify = false`), each recipe computes the numerically fragile compositions
in its own source in the stable form [`prepare`](@ref) computes
(`log(exp(u))` as `u`). A composition across two state values is computed as
written: `w = log(v)` reads `v`'s slot, which [`freeze!`](@ref) can set, even
where `v = exp(u)`.
"""
function prepare_reactive(graph::Graph; have = (), want = (), simplify = nothing)
    _prepare_reactive(graph; have = have, want = want, simplify = simplify)
end

"""
    prepare_reactive_nonallocating(graph; have, want, is_mutating=_default_is_mutating,
                                   simplify=nothing)
    prepare_reactive_nonallocating(spec::KernelSpec; ...)

Optional MutatingFunctions-backed reactive preparation. Install and load
`MutatingFunctions` alongside `ReactiveKernels` to activate the package
extension that supplies these methods. It prepares the same closed-world state
program as [`prepare_reactive`](@ref), but selected single-output recipes reuse
their per-instance slot buffer in place through `MutatingFunctions.apply!!`
instead of allocating a fresh recipe return on every recomputation.
`simplify` is as for [`prepare_reactive`](@ref); a recipe reused in place
runs its own operation, which selects its in-place method.

Selection is per recipe via `is_mutating(recipe)::Bool` (default: mutable/
array-like outputs). With the MutatingFunctions hook a selected recipe is
reused in place when a registered `apply!!` method fills its slot for its
declared port types, or the slot keeps a private copy of a dense numeric array.
Other recipes recompute on the pure path because their first result may alias caller data.
The injected core hook is a single MF-agnostic callable
`cache_apply(cache, op, args...) -> newcache`; `MutatingFunctions.apply!!`
supplies it, and any conforming hand-written mutating op (including a
non-MutatingFunctions one) fits the same codegen. **Contract on `cache_apply`:**
it must return the (possibly new) result object, and it must treat an
immutable/isbits `cache` as passthrough-recompute (ignore the cache bits and
return `op(args...)` fresh) — `apply!!` already does both.

Slots are per [`CompiledReactiveState`](@ref) instance, so caches are owned
per instance; `copy`/`copyto!` deep-copy buffers, so distinct instances never
alias mutable storage. Reused results are borrowed values that may be
overwritten by the next recomputation; a state is mutable and not thread-safe.
"""
function prepare_reactive_nonallocating(args...; kwargs...)
    throw(ArgumentError(
        "prepare_reactive_nonallocating requires the optional MutatingFunctions extension; install MutatingFunctions and load it with `using MutatingFunctions`"))
end

function _prepare_reactive(graph::Graph; have = (), want = (),
                           cache_apply = nothing,
                           is_mutating = _default_is_mutating,
                           simplify = nothing)
    _with_simplify(simplify) do
        _prepare_reactive_program(graph, have, want, cache_apply, is_mutating)
    end
end

function _prepare_reactive_program(graph::Graph, have, want, cache_apply, is_mutating)
    # The state keeps every value, so none is an operation's own to write into.
    selected = _owned_inputs(plan(graph; have = have, want = want); once = false)
    values = _state_values(selected)
    index = Dict(canon_id(graph, value.id) => i for (i, value) in enumerate(values))
    token = Ref{Nothing}(nothing)
    handles = _state_handles(token, graph, values)
    recipe_index = Dict(recipe.id => i for (i, recipe) in enumerate(selected.recipes))
    reused = _reused_recipes(selected)
    mutating_slots, copies = _mutating_slots(selected, graph, index, cache_apply, is_mutating, reused)
    ops = _reactive_ops(selected, index, mutating_slots, reused)
    union!(mutating_slots, copies)
    refill = isempty(mutating_slots) || isempty(reused) ? cache_apply :
        (cache, op, args...) -> _reactive_refill(cache_apply, cache, op, args...)
    getters = Tuple(
        _prepare_getter(selected, index, recipe_index, canon_id(graph, value.id);
                        cache_apply = refill, mutating_slots = mutating_slots,
                        ops = ops)
        for value in values
    )

    inplace = BitVector(i in mutating_slots for i in eachindex(values))
    dependents = _state_dependencies(selected, index)
    source_ids = Set(canon_id(graph, value.id) for value in selected.have)
    sources = BitVector(canon_id(graph, value.id) in source_ids for value in values)
    cells = _reactive_cells(selected, index, sources, dependents)
    ReactiveProgram(
        token,
        graph,
        graph.version,
        handles,
        getters,
        Tuple(values),
        Tuple(selected.have),
        Tuple(selected.want),
        index,
        dependents,
        sources,
        inplace,
        selected,
        cells,
    )
end

"""
    prepare_reactive(spec::KernelSpec; have, want) -> ReactiveProgram

Prepare an authoring [`KernelSpec`] through the same compiled reactive state
engine as a hand-built graph. Symbol and `Value` boundary overrides are
resolved against the spec before delegating, so the authoring surface does not
introduce a second runtime or a sampler-specific refresh path.
"""
function prepare_reactive(spec::KernelSpec;
                          have = _KERNEL_DEFAULT_BOUNDARY,
                          want = _KERNEL_DEFAULT_BOUNDARY,
                          kwargs...)
    resolved_have = _kernel_selection(spec, have, spec.have_names, :have)
    resolved_want = _kernel_selection(spec, want, spec.want_names, :want)
    prepare_reactive(spec.graph;
                     have = resolved_have,
                     want = resolved_want,
                     kwargs...)
end

# Resolve a KernelSpec's boundary the same way `prepare_reactive` does, then
# delegate to the in-place-capable builder. The MutatingFunctions extension
# calls this for `prepare_reactive_nonallocating(spec::KernelSpec; ...)`, so the
# authoring surface shares one runtime with the hand-built-graph path.
function _prepare_reactive(spec::KernelSpec;
                           have = _KERNEL_DEFAULT_BOUNDARY,
                           want = _KERNEL_DEFAULT_BOUNDARY,
                           kwargs...)
    resolved_have = _kernel_selection(spec, have, spec.have_names, :have)
    resolved_want = _kernel_selection(spec, want, spec.want_names, :want)
    _prepare_reactive(spec.graph;
                      have = resolved_have,
                      want = resolved_want,
                      kwargs...)
end

@generated function _state_slots(handles::H, args::A) where {H<:Tuple,A<:Tuple}
    handle_types = H.parameters
    arg_count = length(A.parameters)
    body = Expr(:tuple)
    for (index, handle_type) in enumerate(handle_types)
        value_type = handle_type.parameters[2]
        if index <= arg_count
            push!(body.args, :(Ref{$value_type}(args[$index])))
        else
            push!(body.args, :(Ref{$value_type}()))
        end
    end
    body
end

function (program::ReactiveProgram)(args...; frozen = nothing)
    program.graph.version == program.graph_version || throw(ArgumentError(
        "graph changed after prepare_reactive; prepare a new ReactiveProgram",
    ))
    length(args) == length(program.inputs) || throw(MethodError(program, args))
    slots = _state_slots(program.handles, args)
    count = length(slots)
    source_count = length(program.inputs)
    state = CompiledReactiveState(
        program,
        slots,
        BitVector(index <= source_count for index in 1:count),
        falses(count),
        Vector{Int}(undef, count),
        Vector{Any}(nothing, count),
        _CellState(count, !isempty(program.cells)),
    )
    if frozen !== nothing
        for (id, value) in frozen
            handle = statevalue(program, program.graph.values[canon_id(program.graph, id)])
            freeze!(state, handle, value)
        end
    end
    state
end

"Return the typed, literal-index state handle for a graph `Value`."
function statevalue(program::ReactiveProgram, value::Value)
    program.graph.version == program.graph_version || throw(ArgumentError(
        "graph changed after prepare_reactive; prepare a new ReactiveProgram",
    ))
    id = canon_id(program.graph, value.id)
    index = get(program.index, id, 0)
    index == 0 && throw(ArgumentError(
        "value $(value.name) is outside this ReactiveProgram",
    ))
    program.handles[index]
end

statevalue(state::CompiledReactiveState, value::Value) =
    statevalue(state.program, value)

@inline _tuple_slot(tuple, ::Val{I}) where {I} = getfield(tuple, I)

@inline function _check_state_version(state::CompiledReactiveState)
    state.program.graph.version == state.program.graph_version || throw(ArgumentError(
        "graph changed after prepare_reactive; prepare a new ReactiveProgram",
    ))
    nothing
end

function _check_program_handle(program::ReactiveProgram,
                               handle::ReactiveValue{I}) where {I}
    program.graph.version == program.graph_version || throw(ArgumentError(
        "graph changed after prepare_reactive; prepare a new ReactiveProgram",
    ))
    handle.token === program.token || throw(ArgumentError(
        "ReactiveValue belongs to a different program",
    ))
    handle.graph === program.graph || throw(ArgumentError(
        "ReactiveValue belongs to a different graph",
    ))
    1 <= I <= length(program.handles) || throw(ArgumentError(
        "ReactiveValue slot is outside this program",
    ))
    expected = _tuple_slot(program.handles, Val(I))
    handle.value.id == expected.value.id || throw(ArgumentError(
        "ReactiveValue belongs to a different program",
    ))
    nothing
end

function _check_handle(state::CompiledReactiveState, handle::ReactiveValue)
    _check_program_handle(state.program, handle)
end

@inline function Base.get!(state::CompiledReactiveState,
                           handle::ReactiveValue{I,T}) where {I,T}
    _check_handle(state, handle)
    # A plate's buffer handed to the caller is no longer the instance's alone:
    # the next change of one of its cells copies it first (`_patch_cell!`).
    _escape_cells!(state, state.program.cells, Val(I))
    getter = _tuple_slot(state.program.getters, Val(I))
    getter(state.program.getters, state.slots, state.valid)::T
end

Base.get!(state::CompiledReactiveState, value::Value) =
    get!(state, statevalue(state, value))

_invalidate_dependents!(state::CompiledReactiveState, root::Int) =
    _invalidate_dependents!(state, root, nothing)

# A whole refresh can change a block while leaving the rounded total equal.
# Discard the plate's partial sums as soon as its cells become invalid.
@inline function _invalidate_slot!(state::CompiledReactiveState, slot::Int)
    state.valid[slot] = false
    partials = state.cellstate.partials
    isempty(partials) || (partials[slot] = nothing)
    nothing
end

# `keep` (`touch!` at an index, stateful_cells.jl) names direct dependents of
# `root` that the caller updates itself; only the edge from `root` is skipped,
# so a kept value reached on another path is invalidated as usual.
@inline _kept(::Nothing, child) = false
@inline _kept(keep::BitVector, child) = keep[child]

function _invalidate_dependents!(state::CompiledReactiveState, root::Int,
                                 keep::Union{Nothing,BitVector})
    top = 0
    for child in state.program.dependents[root]
        _kept(keep, child) && continue
        state.frozen[child] && continue
        state.valid[child] || continue
        _invalidate_slot!(state, child)
        top += 1
        state.stack[top] = child
    end
    while top > 0
        current = state.stack[top]
        top -= 1
        for child in state.program.dependents[current]
            state.frozen[child] && continue
            state.valid[child] || continue
            _invalidate_slot!(state, child)
            top += 1
            state.stack[top] = child
        end
    end
    state
end

"""
    touch!(state, source)
    touch!(state, source, index)

Mark an in-place mutation of a declared HAVE value and invalidate downstream
slots.

With `index` (an integer or `CartesianIndex` of the array `source`, or a
collection of them) only those elements changed. A plate that reads `source`
only at its own cell (an iterated, not `Ref`-shared, argument with the plate's
axes) then reruns just those cells at once. A dense `Float64` plate can
reuse unchanged blocks of its `sum`. Every other dependent is invalidated
as usual. The index is a promise: an element changed but not named
leaves its cells stale. An index outside `source` throws `BoundsError` before
anything is invalidated.
"""
function touch!(state::CompiledReactiveState, handle::ReactiveValue{I}) where {I}
    _check_handle(state, handle)
    state.program.sources[I] || throw(ArgumentError(
        "touch! is restricted to the ReactiveProgram HAVE boundary; use freeze! for a derived cut point",
    ))
    state.valid[I] = true
    _invalidate_dependents!(state, I)
end

touch!(state::CompiledReactiveState, value::Value) =
    touch!(state, statevalue(state, value))

function touch!(state::CompiledReactiveState, handle::ReactiveValue{I}, index) where {I}
    _check_handle(state, handle)
    state.program.sources[I] || throw(ArgumentError(
        "touch! is restricted to the ReactiveProgram HAVE boundary; use freeze! for a derived cut point",
    ))
    positions = _cell_positions!(state, _tuple_slot(state.slots, Val(I))[], index)
    _touch_cells!(state, handle, positions)
end

touch!(state::CompiledReactiveState, value::Value, index) =
    touch!(state, statevalue(state, value), index)

"""
    mutate!(state, source) do value
        ...
    end
    mutate!(f, state, source, index)

Mutate the stored object for a declared HAVE `source`, then automatically mark
it changed and invalidate its downstream slots. Invalidation also runs if the
mutation throws, because the object may already have been modified.

With `index`, `f` changes only those elements of the array `source`, and the
state reruns only the plate cells that read them (see [`touch!`](@ref)):
`mutate!(x -> (x[j] = v), state, theta, j)`. The index is checked before `f`
runs.
"""
function mutate!(f, state::CompiledReactiveState, handle::ReactiveValue)
    _check_handle(state, handle)
    state.program.sources[_slot_index(handle)] || throw(ArgumentError(
        "mutate! is restricted to the ReactiveProgram HAVE boundary; use freeze! for a derived cut point",
    ))
    value = get!(state, handle)
    try
        f(value)
    finally
        touch!(state, handle)
    end
end

mutate!(f, state::CompiledReactiveState, value::Value) =
    mutate!(f, state, statevalue(state, value))

function mutate!(f, state::CompiledReactiveState, handle::ReactiveValue{I}, index) where {I}
    _check_handle(state, handle)
    state.program.sources[I] || throw(ArgumentError(
        "mutate! is restricted to the ReactiveProgram HAVE boundary; use freeze! for a derived cut point",
    ))
    value = get!(state, handle)
    positions = _cell_positions!(state, value, index)
    try
        f(value)
    finally
        _touch_cells!(state, handle, positions)
    end
end

mutate!(f, state::CompiledReactiveState, value::Value, index) =
    mutate!(f, state, statevalue(state, value), index)

"Set a declared HAVE value and invalidate its downstream slots."
function set!(state::CompiledReactiveState, handle::ReactiveValue{I}, value) where {I}
    _check_handle(state, handle)
    state.program.sources[I] || throw(ArgumentError(
        "set! is restricted to the ReactiveProgram HAVE boundary; use freeze! for a derived cut point",
    ))
    _tuple_slot(state.slots, Val(I))[] = value
    state.valid[I] = true
    _invalidate_dependents!(state, I)
end

set!(state::CompiledReactiveState, graph_value::Value, value) =
    set!(state, statevalue(state, graph_value), value)

# `assign!` is the internal direct-slot writer for explicit advanced state
# overrides (both HAVE and derived). It writes the slot, marks it valid, and runs the
# existing dependent-invalidation worklist — it never changes the frozen bit and
# rejects a frozen slot. On a HAVE source it equals `set!`; on an unfrozen
# derived slot it is a TEMPORARY OVERRIDE: `get!` short-circuits on the valid bit
# and returns the assigned value without recomputing, and a later change to a
# true upstream dependency invalidates this slot again so `get!` recomputes from
# the recipe. `set!` stays HAVE-only and exported; `assign!` is not exported —
# arbitrary slot pokes are not part of the public surface (approved by
# ReactiveKernels:poc against the compiled-state invariants).
function assign!(state::CompiledReactiveState, handle::ReactiveValue{I,T}, value) where {I,T}
    _check_handle(state, handle)
    state.frozen[I] && throw(ArgumentError(
        "assign! cannot override frozen slot $I; unfreeze! first"))
    _install!(state, handle, value)
    state.valid[I] = true
    _note_override!(state, I)
    _invalidate_dependents!(state, I)
    state
end

"""
In-place `assign!`: materialize the slot, mutate it via `f`, then mark valid and
invalidate dependents (even if `f` throws). Returns `f`'s result so a rooted
in-place assignment lowered onto this preserves Julia's assignment value (the new
scalar for an indexed compound, the destination for a dotted/broadcast assign);
`try return f(value) finally …` keeps the finally invalidation on both paths.
"""
function assign!(f, state::CompiledReactiveState, handle::ReactiveValue{I,T}) where {I,T}
    _check_handle(state, handle)
    state.frozen[I] && throw(ArgumentError(
        "assign! cannot override frozen slot $I; unfreeze! first"))
    value = get!(state, handle)
    try
        return f(value)
    finally
        state.valid[I] = true
        _note_override!(state, I)
        _invalidate_dependents!(state, I)
    end
end

# Put a value of the caller into a slot. After `unfreeze!`, an in-place slot is
# filled again, so it takes a copy.
@inline function _install!(state::CompiledReactiveState, handle::ReactiveValue{I,T}, value) where {I,T}
    _tuple_slot(state.slots, Val(I))[] =
        state.program.inplace[I] ? _own_slot_value(T, convert(T, value)) : value
    nothing
end

# Whether `value`, in slot `I`, shares memory with another slot that is written in
# place: by its recipe, or by `mutate!` of a HAVE value.
@generated function _shares_written_slot(state::CompiledReactiveState{P,S}, ::ReactiveValue{I},
                                         value::V) where {P,S,I,V}
    isbitstype(V) && return false
    foldr((i, rest) -> i == I ? rest : quote
              (state.program.inplace[$i] || state.program.sources[$i]) &&
                  isassigned(state.slots[$i]) &&
                  _any_storage_shared(state.slots[$i][], value) || $rest
          end, 1:fieldcount(S); init = false)
end

"""
Freeze the current value of a derived slot as an authoritative cut point. It stays as it
is while the state goes on, also where it is a view of another value.
"""
function freeze!(state::CompiledReactiveState, handle::ReactiveValue{I}) where {I}
    _check_handle(state, handle)
    state.program.sources[I] && throw(ArgumentError(
        "ReactiveProgram HAVE values are already authoritative; use set!",
    ))
    value = get!(state, handle)
    # A view of another slot's array would change with that slot, and so would the views
    # that were computed from it.
    if _shares_written_slot(state, handle, value)
        _tuple_slot(state.slots, Val(I))[] = _own_slot_value(valtype(handle), value)
        _invalidate_dependents!(state, I)
    end
    state.frozen[I] = true
    state
end

"""
Install and freeze a derived slot, invalidating only its downstream consumers. The state
may keep `value` itself, so do not change it later: give a copy of an array that you or
another state will fill again.
"""
function freeze!(state::CompiledReactiveState, handle::ReactiveValue{I}, value) where {I}
    _check_handle(state, handle)
    state.program.sources[I] && throw(ArgumentError(
        "ReactiveProgram HAVE values are already authoritative; use set!",
    ))
    _invalidate_dependents!(state, I)
    # An array of this state would go on changing with it.
    _install!(state, handle, _shares_written_slot(state, handle, value) ?
                             _own_slot_value(valtype(handle), convert(valtype(handle), value)) : value)
    state.valid[I] = true
    state.frozen[I] = true
    _note_override!(state, I)
    state
end

freeze!(state::CompiledReactiveState, value::Value) =
    freeze!(state, statevalue(state, value))
freeze!(state::CompiledReactiveState, graph_value::Value, value) =
    freeze!(state, statevalue(state, graph_value), value)

"Remove a compiled-state frozen cut point and recompute it lazily on demand."
function unfreeze!(state::CompiledReactiveState, handle::ReactiveValue{I}) where {I}
    _check_handle(state, handle)
    state.program.sources[I] && throw(ArgumentError(
        "cannot unfreeze the fixed ReactiveProgram HAVE boundary",
    ))
    state.frozen[I] = false
    _invalidate_slot!(state, I)
    _invalidate_dependents!(state, I)
end

unfreeze!(state::CompiledReactiveState, value::Value) =
    unfreeze!(state, statevalue(state, value))

function _handle_tuple(value::ReactiveValue)
    (value,)
end
_handle_tuple(values::Tuple) = values
_handle_tuple(values::AbstractVector) = Tuple(values)

"""
Checkpoint valid derived values for a later `program(...; frozen=cp)` instance. The
checkpoint holds copies, so it stays as it is while the state goes on.
"""
function checkpoint(state::CompiledReactiveState, values)
    result = Dict{ValueId,Any}()
    for value in _handle_tuple(values)
        handle = value isa ReactiveValue ? value : statevalue(state, value)
        _check_handle(state, handle)
        state.program.sources[_slot_index(handle)] && throw(ArgumentError(
            "checkpoint stores derived cut points; pass HAVE values to the new program instance",
        ))
        result[canon_id(state.program.graph, handle.value.id)] =
            _own_slot_value(valtype(handle), get!(state, handle))
    end
    result
end

# Programs and names are not state.
const _NoStorage = Union{Function,Type,Module,Symbol,AbstractString,
                         KernelSpec,PreparedKernel,Plan,Graph}
# A copy of a slot's value that shares no array with it, at any depth.
_copy_value(x::_NoStorage) = x
_copy_value(x::Array) = _entries_copied(eltype(x)) ? copy(x) : _copy_entry(x, IdDict())
_copy_value(x::SubArray) = _copy_value(copy(x))
_copy_value(x::Union{Tuple,NamedTuple}) = map(_copy_value, x)
_copy_value(x) = _holds_program(typeof(x)) ? x : deepcopy(x)
# The entries of an array, each array among them copied once: `held` has the copies.
_copy_entry(x::_NoStorage, held) = x
_copy_entry(x::Union{Tuple,NamedTuple}, held) = map(v -> _copy_entry(v, held), x)
_copy_entry(x, held) = _holds_program(typeof(x)) ? x : Base.deepcopy_internal(x, held)
function _copy_entry(x::Array, held)
    haskey(held, x) && return held[x]::typeof(x)
    held[x] = y = copy(x)
    _entries_copied(eltype(x)) && return y
    for i in eachindex(x)
        isassigned(x, i) && (y[i] = _copy_entry(x[i], held))
    end
    y
end
# Whether an object is a program with its data: a field of it, at any depth, is a kernel.
# It is shared, as the kernel is, so a model with its data is not copied in every step.
function _program_in_fields(@nospecialize(T), seen)
    T !== Union{} && T <: Union{KernelSpec,PreparedKernel,Plan,Graph,_KernelObjectSkeleton} && return true
    T isa DataType && isconcretetype(T) && !isbitstype(T) && !(T in seen) &&
        !(T <: Union{AbstractArray,AbstractDict,AbstractSet,_NoStorage}) || return false
    push!(seen, T)
    any(F -> _program_in_fields(F, seen), fieldtypes(T))
end
@generated _holds_program(::Type{T}) where {T} = _program_in_fields(T, Base.IdSet{Any}())
# Whether a copy of an array of `T`s shares nothing with it: numbers, names, `missing`.
_entry_copied(@nospecialize(T)) = T isa Union ? _entry_copied(T.a) && _entry_copied(T.b) :
    isbitstype(T) || T === String || T === Symbol
@generated _entries_copied(::Type{T}) where {T} = _entry_copied(T)
function _own_slot_value(::Type{T}, x) where {T}
    isbitstype(typeof(x)) && return x
    y = _copy_value(x)
    y isa T ? y : deepcopy(x)::T
end

# What an in-place slot stores: the recipe's result, or a copy where that is an array
# of the operands, as `A * x` is for a matrix type whose product returns `x`.
@inline function _own_result(slot::Base.RefValue{T}, result, args...) where {T}
    isassigned(slot) && slot[] === result && return result
    _replicated_aliases(result, args) ? _own_slot_value(T, convert(T, result)) : result
end

# `source` in the arrays that the state made for this slot, or in new ones of its own.
@inline function _copy_into_slot(::Type{T}, destination, source) where {T}
    _slot_arrays_apart(_slot_arrays(destination), _slot_arrays(source)) || return _own_slot_value(T, source)
    y = _refill(destination, source)
    y isa T ? y : _own_slot_value(T, source)
end
@inline _refill(destination, source) = _copy_value(source)
@inline _refill(destination::T, source::T) where {T<:Tuple} = map(_refill, destination, source)
@inline _refill(destination::T, source::T) where {T<:NamedTuple} =
    NamedTuple{fieldnames(T)}(map(_refill, Tuple(destination), Tuple(source)))
@inline _refill(destination::A, source::A) where {A<:AbstractArray} =
    _entries_copied(eltype(A)) && _takes_entries(destination) && axes(destination) == axes(source) ?
        copyto!(destination, source) : _copy_value(source)
# A range or an array type of a package may have no way to write an entry.
_takes_entries(x) = false
_takes_entries(::Union{DenseArray,BitArray}) = true
_takes_entries(x::Union{SubArray,Base.ReshapedArray,LinearAlgebra.Adjoint,LinearAlgebra.Transpose,
                        LinearAlgebra.Diagonal,LinearAlgebra.Symmetric,LinearAlgebra.Hermitian,
                        LinearAlgebra.AbstractTriangular}) = _takes_entries(parent(x))
# The arrays of a value, those in tuples and named tuples as well, and whether each can be
# filled without writing to another one of either value.
@inline _slot_arrays(x) = ()
@inline _slot_arrays(x::AbstractArray) = isbitstype(typeof(x)) ? () : (x,)
@inline _slot_arrays(x::NamedTuple) = _slot_arrays(Tuple(x))
@inline _slot_arrays(::Tuple{}) = ()
@inline _slot_arrays(x::Tuple) = (_slot_arrays(first(x))..., _slot_arrays(Base.tail(x))...)
@inline _slot_arrays_apart(::Tuple{}, ::Tuple{}) = true
@inline _slot_arrays_apart(a::Tuple, b::Tuple) = length(a) == length(b) &&
    _slot_array_apart(first(a), first(b), Base.tail(a), Base.tail(b)) &&
    _slot_arrays_apart(Base.tail(a), Base.tail(b))
@inline _slot_array_apart(x, y, ::Tuple{}, ::Tuple{}) = !_shares_storage(x, y)
@inline _slot_array_apart(x, y, a::Tuple, b::Tuple) =
    !(_shares_storage(x, first(a)) || _shares_storage(x, first(b)) || _shares_storage(first(a), y)) &&
    _slot_array_apart(x, y, Base.tail(a), Base.tail(b))
# Whether a value that `source` was given, by `set!` or `freeze!`, has an array in it that
# `destination` made, as after `set!(source, a, get!(destination, b))`. To fill that array for
# one slot would change what another slot is filled from.
@generated function _given_own_array(destination::D, own::Vector{Any}, inplace::BitVector,
                                     source::S, valid::BitVector, given::BitVector, frozen::BitVector) where {D<:Tuple,S<:Tuple}
    foldr((i, rest) -> isbitstype(S.parameters[i].parameters[1]) ? rest :
              :(valid[$i] && (given[$i] || frozen[$i]) && _any_own_array(destination, own, inplace, source[$i][]) || $rest),
          1:length(S.parameters); init = false)
end
# Whether a value of type `T` may hold one of type `S`, at any depth, but for what a mutable
# object holds: that is searched as a whole. `open`: a field of an abstract type may hold anything.
function _may_hold(@nospecialize(S), @nospecialize(T), open, seen)
    T isa Union && return _may_hold(S, T.a, open, seen) || _may_hold(S, T.b, open, seen)
    T isa DataType && isconcretetype(T) || return open
    (isbitstype(T) || T <: _NoStorage && !(T <: Function) || T in seen) && return false
    # A type whose parameters grow with each field has no end.
    length(seen) > 200 && return true
    T <: AbstractArray || !ismutabletype(T) || return false
    push!(seen, T)
    any(F -> F === S || _may_hold(S, F, open, seen), T <: AbstractArray ? Any[eltype(T)] : fieldtypes(T))
end
# In an object, at any depth. The states share a function and an object that holds a kernel, and a
# copy asks each time, so this looks at the fields without a new array. What can hold itself, as a
# node with a vector of nodes, is searched as a whole, with a note of what was seen.
@inline _any_own_array(slots, own, inplace, x::T) where {T} =
    isbitstype(T) || x isa _NoStorage && !(x isa Function) ? false :
    _searched_by_field(T) ? _any_own_field(slots, own, inplace, x) :
    _any_own_shared(slots, own, inplace, x)
@generated _searched_by_field(::Type{T}) where {T} =
    !ismutabletype(T) && !_may_hold(T, T, !(T <: Function || _program_in_fields(T, Base.IdSet{Any}())), Base.IdSet{Any}())
@generated function _any_own_field(slots, own, inplace, x::T) where {T}
    foldr((i, rest) -> isbitstype(fieldtype(T, i)) ? rest :
              :(isdefined(x, $i) && _any_own_array(slots, own, inplace, getfield(x, $i)) || $rest),
          1:fieldcount(T); init = false)
end
@inline _any_own_array(slots, own, inplace, ::Tuple{}) = false
@inline _any_own_array(slots, own, inplace, x::NamedTuple) = _any_own_array(slots, own, inplace, Tuple(x))
@inline _any_own_array(slots, own, inplace, x::Tuple) =
    _any_own_array(slots, own, inplace, first(x)) || _any_own_array(slots, own, inplace, Base.tail(x))
function _any_own_array(slots, own, inplace, x::AbstractArray)
    isbitstype(typeof(x)) && return false
    _is_own_array(slots, own, inplace, x) && return true
    _entries_copied(eltype(x)) && return false
    _holds_itself(typeof(x)) && return _any_own_shared(slots, own, inplace, x)
    for i in eachindex(x)
        isassigned(x, i) && _any_own_array(slots, own, inplace, x[i]) && return true
    end
    false
end
# A vector of anything can hold itself, and so can a tuple with one.
@generated _holds_itself(::Type{T}) where {T<:Union{AbstractArray,Tuple,NamedTuple}} = _may_hold(T, T, true, Base.IdSet{Any}())
_holds_itself(::Type) = false
@generated function _is_own_array(slots::S, own::Vector{Any}, inplace::BitVector, x::AbstractArray) where {S<:Tuple}
    foldr((i, rest) -> isbitstype(S.parameters[i].parameters[1]) ? rest :
              :(_holds_own(slots[$i], own[$i], inplace[$i]) && _shares_any(x, _slot_arrays(slots[$i][])) || $rest),
          1:length(S.parameters); init = false)
end
@generated function _any_own_shared(slots::S, own::Vector{Any}, inplace::BitVector, x) where {S<:Tuple}
    foldr((i, rest) -> isbitstype(S.parameters[i].parameters[1]) ? rest :
              :(_holds_own(slots[$i], own[$i], inplace[$i]) && _any_storage_shared(slots[$i][], x) || $rest),
          1:length(S.parameters); init = false)
end
# Whether a slot has a value that the state made: a buffer, or what `own` keeps. `set!` puts
# another value there and leaves `own` as it is.
@inline _holds_own(slot, mark, buffer) =
    isassigned(slot) && (buffer || mark !== nothing && _is_mark(mark, _own_mark(slot[])))
@inline _shares_any(x, ::Tuple{}) = false
@inline _shares_any(x, arrays::Tuple) = _shares_storage(x, first(arrays)) || _shares_any(x, Base.tail(arrays))
# What `own` keeps of a value that the state made: its arrays, not the numbers beside them,
# so that a slot with other numbers in the same arrays needs no new entry.
@inline _own_mark(x) = nothing
@inline _own_mark(x::AbstractArray) = x
@inline _own_mark(x::Union{Tuple,NamedTuple}) = _slot_arrays(x)
# Compared one by one: a tuple would be allocated to be compared whole.
@inline _is_mark(kept, mark) = kept === mark
@inline _is_mark(kept, mark::M) where {M<:Tuple} = kept isa M && _same_arrays(kept, mark)
@inline _same_arrays(::Tuple{}, ::Tuple{}) = true
@inline _same_arrays(a::Tuple, b::Tuple) = first(a) === first(b) && _same_arrays(Base.tail(a), Base.tail(b))
@inline function _note_own!(own, index, value)
    isbitstype(typeof(value)) && return nothing
    mark = _own_mark(value)
    _is_mark(own[index], mark) || (own[index] = mark)
    nothing
end

@generated function _copy_slots(slots::S, valid::BitVector, own::Vector{Any}) where {S<:Tuple}
    body = Expr(:tuple)
    for (index, slot_type) in enumerate(S.parameters)
        value_type = slot_type.parameters[1]
        push!(body.args, quote
            if valid[$index]
                value = _own_slot_value($value_type, slots[$index][])
                _note_own!(own, $index, value)
                Ref{$value_type}(value)
            else
                Ref{$value_type}()
            end
        end)
    end
    body
end

@generated function _copy_slots!(destination::D, source::S, source_valid::BitVector,
                                 own::Vector{Any}, inplace::BitVector, fill::Bool = true) where {D<:Tuple,S<:Tuple}
    length(D.parameters) == length(S.parameters) ||
        return :(throw(DimensionMismatch("compiled state slot counts differ")))
    body = Expr(:block)
    for index in 1:length(D.parameters)
        value_type = D.parameters[index].parameters[1]
        # A tuple from an in-place recipe may hold an array of the caller beside its buffers.
        buffer = value_type <: AbstractArray ? :(inplace[$index]) : false
        copied = isbitstype(value_type) ? :(source[$index][]) : quote
            fill && isassigned(destination[$index]) &&
                ($buffer || _is_mark(own[$index], _own_mark(destination[$index][]))) ?
                _copy_into_slot($value_type, destination[$index][], source[$index][]) :
                _own_slot_value($value_type, source[$index][])
        end
        push!(body.args, quote
            if source_valid[$index]
                value = $copied
                _note_own!(own, $index, value)
                destination[$index][] = value
            elseif $(!isbitstype(value_type)) && !fill && isassigned(destination[$index])
                # The recipe fills the array here again, which may be the one that `source` was given.
                value = _own_slot_value($value_type, destination[$index][])
                _note_own!(own, $index, value)
                destination[$index][] = value
            end
        end)
    end
    push!(body.args, :(destination))
    body
end

"""
    copy(state::CompiledReactiveState)

An independent state with the same values. The two share no array, except those in an object
that holds a kernel, such as a model with its data.
"""
function Base.copy(state::CompiledReactiveState)
    _check_state_version(state)
    own = Vector{Any}(nothing, length(state.own))
    slots = _copy_slots(state.slots, state.valid, own)
    CompiledReactiveState(
        state.program,
        slots,
        copy(state.valid),
        copy(state.frozen),
        similar(state.stack),
        own,
        _copy_cellstate(state.cellstate),
    )
end

"""
    copyto!(destination::CompiledReactiveState, source::CompiledReactiveState)

Give `destination` the values of `source`, another state of the same program. It
fills the arrays that `destination` made itself, in an earlier `copy` or `copyto!`
or as the buffer of a non-allocating recipe, also those in tuples and named tuples.
Vectors of arrays, other objects and array types of packages are copied anew each time.
An object that holds a kernel is shared, as in `copy`.
An array that the caller gave to `destination` stays as it is, and `destination` goes on
with one of its own.
"""
function Base.copyto!(destination::CompiledReactiveState,
                      source::CompiledReactiveState)
    _check_state_version(destination)
    _check_state_version(source)
    destination.program === source.program || throw(ArgumentError(
        "compiled states belong to different ReactivePrograms",
    ))
    destination === source && return destination
    program, own = destination.program, destination.own
    _copy_slots!(destination.slots, source.slots, source.valid, own, program.inplace,
                 !_given_own_array(destination.slots, own, program.inplace,
                                   source.slots, source.valid, program.sources, source.frozen))
    copyto!(destination.valid, source.valid)
    copyto!(destination.frozen, source.frozen)
    _copyto_cellstate!(destination.cellstate, source.cellstate)
    destination
end

# --- grouped HAVE-boundary copy ---------------------------------------------
#
# `copy_group!` copies a *selected group* of source (HAVE) slots — e.g. a phase
# point's `(pos, mom)` — from one set of handles into another within the SAME
# compiled state, reusing array buffers so an array group is 0-alloc, then
# invalidating each destination's downstream through the ordinary HAVE-boundary
# API. It is the one additive primitive the sampler needs for proposal-accept,
# endpoint copy, and swap-via-temp: unlike whole-state `copyto!` it touches only
# the named slots, and unlike a nested-subscription scheme it adds no
# per-instance state — it is pure composition over `get!`/`set!`/`mutate!`, so
# it cannot clone stale subscriptions and preserves every slot-index/validity
# invariant of the engine.

# Array destinations reuse their existing buffer (in-place copyto!); scalar
# destinations are set. Dispatch is on the handle value-type parameter, so the
# branch is resolved at compile time and stays type-stable.
@inline _group_assign!(state::CompiledReactiveState,
                       dest::ReactiveValue{I,T}, value) where {I,T<:AbstractArray} =
    mutate!(buffer -> copyto!(buffer, value), state, dest)
@inline _group_assign!(state::CompiledReactiveState,
                       dest::ReactiveValue{I,T}, value) where {I,T} =
    set!(state, dest, value)

@inline function _copy_group!(state::CompiledReactiveState,
                              dest::Tuple, src::Tuple)
    d = first(dest)
    _check_handle(state, d)
    state.program.sources[_slot_index(d)] || throw(ArgumentError(
        "copy_group! destinations must be ReactiveProgram HAVE sources",
    ))
    _group_assign!(state, d, get!(state, first(src)))
    _copy_group!(state, Base.tail(dest), Base.tail(src))
end
@inline _copy_group!(::CompiledReactiveState, ::Tuple{}, ::Tuple{}) = nothing

"""
    copy_group!(state, dest_handles, src_handles)

Copy each source slot in `src_handles` into the paired destination slot in
`dest_handles`, in place where the value is an array (buffer reused, 0-alloc),
then invalidate each destination's downstream. Every destination handle must be
a declared HAVE source; sources may be any readable slot. This is an additive
composition over the HAVE-boundary API — it changes no invalidation or copy
internals — and is the group-copy building block for phase-point
proposal/endpoint bookkeeping. `dest_handles` and `src_handles` are equal-length
tuples of [`ReactiveValue`](@ref) handles; the pairing is walked by type-stable
tuple recursion so a homogeneous array group copies with zero allocation.

Pairs are applied **sequentially, left to right**, and an array destination is
mutated in place. Overlapping destination/source groups are therefore
order-dependent and generally NOT a swap: `copy_group!(state, (a, b), (b, a))`
copies `b` into `a` first, so both end holding the original `b`. To exchange two
groups, route through a temporary group (`t ← a`, `a ← b`, `b ← t`) — the
allocation-free idiom the sampler uses for endpoint/proposal swaps. Sources are
read (`get!`) before their paired destination is written, but later pairs see
earlier destinations' new values.
"""
function copy_group!(state::CompiledReactiveState,
                     dest_handles::Tuple, src_handles::Tuple)
    length(dest_handles) == length(src_handles) || throw(DimensionMismatch(
        "copy_group! needs equal-length destination and source handle tuples",
    ))
    _copy_group!(state, dest_handles, src_handles)
    state
end

inputs(program::ReactiveProgram) = program.inputs
outputs(program::ReactiveProgram) = program.outputs
function code_expr(program::ReactiveProgram, handle::ReactiveValue{I}) where {I}
    _check_program_handle(program, handle)
    _vector_tails(_tuple_slot(program.getters, Val(I)).ast)
end
code_expr(program::ReactiveProgram, value::Value) =
    code_expr(program, statevalue(program, value))

function Base.show(io::IO, program::ReactiveProgram)
    print(
        io,
        "ReactiveProgram(",
        join((string(value.name) for value in program.inputs), ", "),
        " -> ",
        join((string(value.name) for value in program.outputs), ", "),
        ")",
    )
end
