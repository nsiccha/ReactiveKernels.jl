# Partial evaluation of planned kernels.
#
# One general, reusable Plan-level pre-pass (user-resolved shape, decisions
# 2026-09-01T09-38-08-191-028fb60 + follow-up comment): given the subset of
# HAVE ports whose runtime values are fixed per binding ("bound" data ports)
# and those values, transform the Plan itself —
#
#   1. partition the selected recipes into a data-only prefix (every input
#      reachable exclusively from bound ports) and the residual body;
#   2. prepare and run the prefix exactly once, here;
#   3. return an ordinary residual Plan over the remaining HAVE ports, in
#      which each hoisted value re-enters as a zero-input constant recipe.
#
# The output is a plain `Plan`, so every downstream surface — `prepare`,
# `prepare_nonallocating`, AD preparation, plates, embedded composition,
# compile backends — consumes it unchanged: the pass only transforms the
# graph/AST layer and adds no new runtime object or calling convention. The
# constants' values ride the generated function's constants tuple
# (`__constants__[k]`, codegen.jl), which a rebinding replaces alone.
#
# Purity of the prefix is the ordinary recipe contract: effectful recipes
# never enter a plan (planner.jl), so running the prefix at bind time cannot
# observe or produce side effects beyond what every prepared call already did.
# The shared `Graph` is never mutated: synthetic constant recipes exist only
# in the returned residual Plan, under negative ids that cannot collide with
# graph recipe ids, so later plans over the same graph are unaffected.

"""
    _BoundConstant(value)

A nullary recipe operation carrying one bind-time-evaluated value into a
residual plan. Calling it returns the stored value; it allocates nothing.
"""
struct _BoundConstant{T}
    value::T
end

# A constant introduced by lowering, after the plan's binding boundary was
# chosen. The recipe records how to repeat the computation. Only the input's
# position and the data-independent function go into a shared template.
struct _ConstantDerivation
    input::Recipe
    make::Function
end
function _derived_constant(id, output, input::Recipe, make, value)
    Recipe(id, (), (output,), _BoundConstant(value), 0.0, nothing, false,
           _ConstantDerivation(input, make))
end

# Values belong to one data binding, never to a graph's shared preparation
# cache. Frontends may retain this store across preparations of that binding.
mutable struct _DataValues
    graph::Graph
    version::UInt
    inputs::Vector{Pair{Value,Any}}
    values::Dict{Any,Any}
    supplied::Dict{ValueId,Any}
end
_DataValues(g::Graph) = _DataValues(g, UInt(g.version), Pair{Value,Any}[],
    Dict{Any,Any}(), Dict{ValueId,Any}())

# A frontend can also supply its graph-local store. Keep that store's
# supplied ports, demand walk and invalidation independent of cross-graph
# sharing. Only the context travels into the prefix and plate evaluation.
struct _BindingPreparation
    data::Union{Nothing,_DataValues}
    context::_BindingContext
end
_binding_preparation(::Nothing, data, on_error) = data
function _binding_preparation(cache::BindingCache, data, on_error)
    settings = (on_error === :ignore, _simplify(), _bound_statistics(), _branch_arms(),
                _plan_mode(), _plate_reverse_lowering(), _plate_batching_enabled(),
                _readonly_slices_enabled())
    _BindingPreparation(data, _BindingContext(cache, settings))
end
_binding_context(::Union{Nothing,_DataValues}) = nothing
_binding_context(binding::_BindingPreparation) = binding.context

# Prefix splitting creates private values with selection-dependent ids. Key
# those by their producer and inputs; original graph values keep their ids.
function _data_value_keys(p::Plan, original::Graph)
    keys = Dict{ValueId,Any}()
    function key(v)
        cid = canon_id(p.graph, v.id)
        get!(keys, cid) do
            haskey(original.values, cid) && return cid
            r = p.producer[cid]
            (:part, r.op, Tuple(key(i) for i in r.inputs),
                findfirst(o -> canon_id(p.graph, o.id) == cid, r.outputs))
        end
    end
    return key
end

# The programs of a bound entry's data prefix that `_data_prefix!` runs, one
# per part of the prefix a binding still computes. A bound entry's plan and
# boundary are fixed, so, like the entry's whole-prefix kernel
# (`_bound_hoisted`), each serves every binding of the entry. Which values a
# binding's data store already holds selects the part. Preparing the part
# again for every binding took a third of a warm `@rkppl` sampler preparation
# (todo `1p0mbg6`).
struct _PrefixPrograms
    lock::ReentrantLock
    kernels::Dict{Any,Any}
end
_PrefixPrograms() = _PrefixPrograms(ReentrantLock(), Dict{Any,Any}())

# Retain the prefix's operations and checks in their normal order. A cache
# hit replaces just the call, never the input checks or the declared result
# conversion. The extra HAVE port lives in a private graph, so even a cached
# program receives a fresh binding at each invocation.
function _prefix_plan(p, have, outputs, recipes, speculative)
    speculative === nothing &&
        return _kept_subplan(p, have, outputs, recipes)
    g = p.graph
    private = _with_private_values(g)
    context = value!(private, :binding_cache, _BindingContext)
    wrapped = _vector(Recipe, recipes) do r
        _binding_candidate(r, speculative) || return r
        Recipe(r.id, (context, r.inputs...), r.outputs, _BindingCall(_kept_operation(r)),
               r.cost, nothing, false)
    end
    _kept_subplan(private, Value[context; have], outputs, wrapped)
end

# The program of the part of `p`'s data prefix that computes `outputs` by
# `recipes` from the known values `ids` (`have`), kept in `programs`, or prepared
# afresh without it.
function _prefix_program(programs, p::Plan, have::Vector{Value}, outputs::Vector{Value},
                         recipes::Vector{Recipe}, ids, speculative)
    build() = _prepare_plan(_prefix_plan(p, have, outputs, recipes, speculative))
    programs === nothing && return build()
    # A full prefix is fixed for this entry. A frontend's partial prefixes
    # vary with the subset already computed, and with the extra context port.
    # The full prefix's key is `nothing`, not a Symbol: a Symbol key would
    # compile `isequal(::Symbol, ::Any)` against the untyped keys, which a
    # package's own Symbol comparison invalidates on Julia 1.10.
    key = ids === nothing ? nothing :
        (speculative !== nothing, UInt(p.graph.version), copy(ids), Int[r.id for r in recipes],
         ValueId[canon_id(p.graph, v.id) for v in outputs])
    kernel = @lock programs.lock get(programs.kernels, key, nothing)
    kernel === nothing || return kernel
    kernel = build()
    # Keep get! from compiling for every generated prefix kernel.
    @lock programs.lock get!(Returns{Any}(kernel), programs.kernels, key)
end

# Run only missing producers of the demanded prefix frontier. Returning all
# their owned outputs also retains intermediate results used by another query.
# No unselected recipe or lazy arm is inspected or evaluated here. `programs`
# keeps the programs it prepares when `p` and `b` are a bound entry's
# (`_PrefixPrograms`).
function _data_prefix!(store, p::Plan, b, data::Tuple, programs, speculative)
    context = _binding_context(store)
    cache = store isa _BindingPreparation ? store.data : store
    if cache === nothing
        # With no graph-local store the ordinary prefix returns just the
        # values crossing into the residual, without exposing intermediates.
        isempty(b.constants) && return ()
        prefix = _prefix_program(programs, p, b.bound, b.constants, b.prefix, nothing,
                                 speculative)
        return _partial_prefix_values(b.constants, prefix(context, data...))
    end
    # `_zip` (core.jl), not `zip`: `b` and `cache` are untyped here, and
    # `zip` of an untyped value reaches `zip(a...)`, which DataStructures
    # extends (construction_iteration.jl).
    binding = Pair{Value,Any}[v => x for (v, x) in _zip(b.bound, data)]
    same = length(binding) == length(cache.inputs) &&
        all(_zip(binding, cache.inputs)) do (a, z)
            first(a) == first(z) && last(a) === last(z)
        end
    if !isempty(cache.inputs) && (!same || cache.version != UInt(cache.graph.version))
        empty!(cache.values)
    end
    cache.inputs = binding
    cache.version = UInt(cache.graph.version)
    merge!(cache.values, cache.supplied)
    graph_key = _data_value_keys(p, cache.graph)
    # A graph-local hit must not bypass the binding's execution settings
    # either (in particular a successful :ignore must not hide a throw).
    # Supplied values are inputs, independent of how this query runs.
    function key(v)
        k = graph_key(v)
        context === nothing || haskey(cache.supplied, k) ? k : (context.settings, k)
    end
    known = Dict{ValueId,Any}(canon_id(p.graph, v.id) => x for (v, x) in binding)
    producer = Dict{ValueId,Recipe}()
    for r in b.prefix, v in r.outputs
        cid = canon_id(p.graph, v.id)
        haskey(known, cid) || get!(producer, cid, r)
    end
    selected = Set{Int}()
    function need(v)
        cid = canon_id(p.graph, v.id)
        haskey(known, cid) && return
        k = key(v)
        if haskey(cache.values, k)
            known[cid] = cache.values[k]
            return
        end
        r = producer[cid]
        r.id in selected && return
        push!(selected, r.id)
        foreach(need, r.inputs)
    end
    foreach(need, b.constants)
    # The checks of this data. The program below runs those whose input it reads.
    # The others' readers are stored, or are not in the prefix (`b.checks`).
    computed = keys(producer)
    checks = InputCheck[c for c in p.checks if !_authored_check(c.f) &&
        _check_input_in(p.graph, c, keys(known), computed) && !(c in b.checks) &&
        _check_given(p.graph, c, union(Set(keys(known)), computed))]
    for c in checks, a in c.args
        a isa Value && need(a)
    end
    recipes = Recipe[r for r in b.prefix if r.id in selected]
    outputs = Value[]
    seen = Set(keys(known))
    for r in recipes, v in r.outputs
        cid = canon_id(p.graph, v.id)
        cid in seen && continue
        push!(seen, cid)
        push!(outputs, p.graph.values[cid])
    end
    if !isempty(outputs)
        ids = sort!(collect(keys(known)))
        have = Value[p.graph.values[id] for id in ids]
        kernel = _prefix_program(programs, p, have, outputs, recipes, ids,
                                 context === nothing ? nothing : speculative)
        args = (known[id] for id in ids)
        values = _partial_prefix_values(outputs,
            context === nothing ? kernel(args...) : kernel(context, args...))
        for (v, x) in _zip(outputs, values)
            cache.values[key(v)] = x
            known[canon_id(p.graph, v.id)] = x
        end
    end
    if !isempty(checks)
        read = _SelectionReads(p.graph, recipes).read
        _run_checks(p.graph, InputCheck[c for c in checks if !(canon_id(p.graph, c.input) in read)], known)
    end
    _tuple(known[canon_id(p.graph, v.id)] for v in b.constants)
end
@inline (c::_BoundConstant)() = c.value
Base.show(io::IO, c::_BoundConstant) = print(io, "bound_constant(",
                                             summary(c.value), ")")
_opname(::_BoundConstant) = "bound_constant"

"""
    _partial_split(p::Plan, bound::Set{ValueId}, excluded = Set{Int}()) -> (prefix, residual, prefix_owned)

Partition `p.recipes` (kept in execution order) into the data-only `prefix` —
recipes whose every input is a bound HAVE port or a value owned by an earlier
prefix recipe — and the `residual` rest. Ownership follows the lowering's
first-producer-wins rule: a value emitted collaterally by a later recipe is a
discarded duplicate, so it neither makes that recipe's consumers hoistable nor
un-hoists the authoritative producer. `prefix_owned` is the canonical id set
available at bind time: the bound ports plus every prefix-owned output.

Zero-input recipes are data-only by definition and hoist under any bound set,
including an empty one. Recipes whose ids are in `excluded` stay in the
residual whatever their inputs, and so do their data-only consumers.
"""
function _partial_split(p::Plan, bound::Set{ValueId}, excluded::Set{Int} = Set{Int}())
    _partial_split(p, bound, excluded) do r, owned
        _all_of(in(owned), _operand_ids(p.graph, r.inputs))
    end
end

# The same ownership walk with a structural read predicate. A mixed input
# can be available to a recipe at selected positions without the whole input
# being bound (the shared coordinates of a partitioned packed vector).
function _partial_split(reads_bound, p::Plan, bound::Set{ValueId}, excluded::Set{Int})
    g = p.graph
    prefix_owned = copy(bound)
    assigned = Set(canon_id(g, v.id) for v in p.have)
    prefix = Recipe[]
    residual = Recipe[]
    for r in p.recipes
        if !(r.id in excluded) && reads_bound(r, prefix_owned)
            push!(prefix, r)
            for o in r.outputs
                cid = canon_id(g, o.id)
                cid in assigned && continue
                push!(assigned, cid)
                push!(prefix_owned, cid)
            end
        else
            push!(residual, r)
            for o in r.outputs
                cid = canon_id(g, o.id)
                cid in assigned || push!(assigned, cid)
            end
        end
    end
    prefix, residual, prefix_owned
end

# The hoisted-constant boundary: every value the residual body (or the WANT
# list) consumes whose authoritative binding is bind-time — a bound HAVE port
# or a prefix-owned output. Order by first use in recipes, WANTs, then checks.
# A split that adds values outside the graph supplies its own lookup by id.
_partial_constants(p::Plan, prefix_owned::Set{ValueId}, residual::Vector{Recipe}) =
    _partial_constants(getindex, p, prefix_owned, residual)
function _partial_constants(resolve, p::Plan, prefix_owned::Set{ValueId},
                            residual::Vector{Recipe})
    g = p.graph
    constants = Value[]
    seen = Set{ValueId}()
    consider(v::Value) = begin
        cid = canon_id(g, v.id)
        cid in prefix_owned || return
        cid in seen && return
        push!(seen, cid)
        push!(constants, resolve(g.values, cid))
    end
    for r in residual, inp in r.inputs
        consider(inp)
    end
    for w in p.want
        consider(w)
    end
    # A check of an input the residual reads runs there (`InputCheck`): its
    # arguments cross the boundary as the residual's own reads do.
    have_ids = Set(canon_id(g, v.id) for v in p.have)
    reads = _SelectionReads(g, residual, p.want)
    # The plan of the residual selects the checks of its calls among the graph's
    # (`_plan_checks`). The one check that runs for a call with several results
    # may stand at a result that the prefix computes, while the residual computes
    # another one and checks the call there. So every call check that the residual
    # may select gets its arguments, but one that the declarations prove.
    calls = InputCheck[c for c in g.checks if c.f isa _AuthoredCallCheck &&
        _check_reads(g, c, have_ids, reads) && !_call_check_proven(g, InputCheck[c], 1, Dict(), (true,))]
    for c in Iterators.flatten((Iterators.filter(c -> !(c.f isa _AuthoredCallCheck), p.checks), calls))
        # Explicit boundary types are checked by the prefix (or by the
        # binding API), and remaining HAVE values are checked by the residual
        # itself. Rechecking a frozen input must not retain it solely for its
        # type, especially on a staged reverse tape. Invocation guards and
        # shape checks may still need values across this boundary.
        c.f isa _AuthoredInputCheck && continue
        c.f isa _AuthoredCallCheck || _check_reads(g, c, have_ids, reads) || continue
        for a in c.args
            a isa Value && consider(a)
        end
    end
    constants
end

# Whether a part of a plan has the value that check `c` checks: one of its `inputs`, or
# for the check of a called kernel also a value that it `computes`.
_check_input_in(g::Graph, c::InputCheck, inputs, computes) =
    (id = canon_id(g, c.input); id in inputs || c.called && id in computes)
# Whether every argument of check `c` is in `known`.
_check_given(g::Graph, c::InputCheck, known) =
    _all_of(a -> !(a isa Value) || canon_id(g, a.id) in known, c.args)

# The plan `p`, divided at its inputs `first` (canonical ids), with each check
# marked as owed (`InputCheck.owed`) whose value is in the part with `first` alone, and
# that also reads a value outside `known`, those that this part has. That part cannot run
# such a check, and the other part may not read the input. The marks are in a copy of
# the graph, from which every later pass builds its plans.
function _owe_checks(p::Plan, first::Set{ValueId}, known = nothing)
    g = p.graph
    checks = InputCheck[c for c in p.checks if !_authored_check(c.f) && !c.owed &&
                                               (c.called || canon_id(g, c.input) in first)]
    isempty(checks) && return p
    known === nothing && (known = last(_partial_split(p, first)))
    filter!(c -> _check_input_in(g, c, first, known) && !_check_given(g, c, known), checks)
    _mark_checks(p, checks, true)
end
# `p` with the mark of `checks` set to `owed`, in a copy of its graph.
function _mark_checks(p::Plan, checks::Vector{InputCheck}, owed::Bool)
    isempty(checks) && return p
    marked = InputCheck[c in checks ? InputCheck(c.input, c.f, c.args, owed, c.called) : c for c in p.graph.checks]
    Plan(_graph_copy(p.graph; checks = marked), p.have, p.want, p.recipes, p.producer, p.cost, p.candidates)
end
# `p`, about to be bound at its inputs `bound`, and the checks an earlier binding owes
# whose last argument this one knows: it runs them, so the calls do not.
function _binding_checks(p::Plan, bound::Vector{Value})
    any(c -> !_authored_check(c.f), p.checks) || return p, InputCheck[]
    ids = Set{ValueId}(canon_id(p.graph, v.id) for v in bound)
    known = last(_partial_split(p, ids))
    due = InputCheck[c for c in p.checks if c.owed && _check_given(p.graph, c, known)]
    _owe_checks(_mark_checks(p, due, false), ids, known), due
end

# The values a plan's callers and its checks read, for a pass that replaces values
# nothing else reads. The declared argument types of calls are not among them.
function _wanted_and_checked(p::Plan)
    any(c -> !_authored_check(c.f), p.checks) || return p.want
    Value[p.want; Value[a for c in p.checks if !_authored_check(c.f) for a in c.args if a isa Value]]
end

# Keep the selected producers needed by a cache frontier, in their original
# order. Replanning could select different producers from the public graph.
function _partial_frontier_prefix(p::Plan, prefix, frontier)
    needed = Set(canon_id(p.graph, v.id) for v in frontier)
    selected = Recipe[]
    for r in Iterators.reverse(prefix)
        canon_id(p.graph, only(r.outputs).id) in needed || continue
        push!(selected, r)
        union!(needed, _operand_ids(p.graph, r.inputs))
    end
    reverse!(selected)
end

# Build a Plan over a subset (or synthetic extension) of an existing plan's
# recipes. The relative execution order of `recipes` must already be a valid
# topological order for the `have` boundary; both callers inherit it from
# `p.recipes`, prepending only zero-input constant recipes.
function _partial_subplan(p::Union{Plan,Graph}, have::Vector{Value}, want::Vector{Value},
                          recipes::Vector{Recipe})
    g = p isa Plan ? p.graph : p
    have_ids = Set(canon_id(g, v.id) for v in have)
    producer = Dict{ValueId,Recipe}()
    for r in recipes, o in r.outputs
        cid = canon_id(g, o.id)
        cid in have_ids && continue
        haskey(producer, cid) || (producer[cid] = r)
    end
    cost = sum(r.cost for r in recipes; init = 0.0)
    Plan(g, have, want, recipes, producer, cost, recipes)
end

# `p` running `checks` instead of those that its graph selects: a pass that rewrites a
# plan's recipes keeps the plan's own checks, which a split may have divided.
_with_checks(p::Plan, checks::Vector{InputCheck}) =
    Plan(p.graph, p.have, p.want, p.recipes, p.producer, p.cost, p.candidates, checks)

_partial_prefix_values(want::Vector{Value}, result) =
    length(want) == 1 ? (result,) : result

# Inner plates retain their original arguments, even when the scalar residual
# no longer reads them: unused arguments still constrain the broadcast domain.
# Cached frontier values are additional ordinary plate inputs. This keeps shape
# validation, marker discovery, and subsequent plate-chain composition on their
# existing paths, at the cost of retaining the original bound storage.
_partial_plate_input(value) = false
_partial_plate_input(::Number) = true
_partial_plate_input(::AbstractArray) = true

# Keep the cache boundary on ordinary primitive numeric values and dense arrays
# of them. A per-cell array (a ragged index list, say) is cached as an array of
# arrays, the same operand representation as bound ragged data the cell could
# already receive. Records are cached through these leaves (below).
const _PartialPlateScalar = Union{Bool,Int8,Int16,Int32,Int64,
    UInt8,UInt16,UInt32,UInt64,Float16,Float32,Float64}
_partial_plate_cacheable(::Type) = false
_partial_plate_cacheable(::Type{<:_PartialPlateScalar}) = true
_partial_plate_cacheable(::Type{<:Array{<:_PartialPlateScalar}}) = true

# Deeper arrays are private storage introduced by nested bound maps, not a
# new cache representation for authored array values or record fields.
_partial_nested_cacheable(T) = _partial_plate_cacheable(T)
_partial_nested_cacheable(::Type{Array{T,N}}) where {T,N} = _partial_nested_cacheable(T)

# A tuple, named tuple or immutable record (a per-subject design of index and
# time vectors, say) whose fields the cache holds, directly or as such records
# in turn, is cached field by field: one cache value per leaf, in the
# representation above, and the cell rebuilds the record from its leaves
# (`_PartialRebuild`). An array of records would be a new operand
# representation at the backend and AD boundaries (todo `0r1g1v3`); its leaves
# are the existing one. A field of any other type (a range, a view, an
# abstract type) keeps the whole record in the residual.
_partial_plate_record(::Type) = false
function _partial_plate_record(T::DataType)
    isconcretetype(T) && fieldcount(T) > 0 &&
        (T <: Union{Tuple,NamedTuple} || _bound_record_type(T)) &&
        all(1:fieldcount(T)) do i
            F = fieldtype(T, i)
            _partial_plate_cacheable(F) || _partial_plate_record(F)
        end
end

"""
    _PartialRebuild{T}()

The cell operation rebuilding a cached record of type `T` from its fields,
each one a cached per-cell value or a rebuilt record. It constructs exactly
`T` from the field values a constructed `T` held, so it does not call `T`'s
constructors again (as `_bound_rebuild_expr` rebuilds a bound record).
"""
struct _PartialRebuild{T} end
@inline (::_PartialRebuild{T})(fields...) where {T<:NamedTuple} = T(fields)
@inline (::_PartialRebuild{T})(fields...) where {T<:Tuple} = fields::T
@generated function (::_PartialRebuild{T})(fields...) where {T}
    Expr(:new, T, (:(fields[$i]) for i in 1:fieldcount(T))...)
end
_opname(::_PartialRebuild{T}) where {T} = "rebuild($T)"

# The leaf columns of `data`, an array of records of type `T` named `name`, in
# field order, depth first: `(leaf name, array of that field's values)`.
function _partial_plate_leaves!(leaves, name::Symbol, @nospecialize(T::DataType),
                                @nospecialize(data::AbstractArray))
    for i in 1:fieldcount(T)
        F = fieldtype(T, i)
        field = Symbol(name, :_, fieldname(T, i))
        column = similar(data, F)
        for index in eachindex(data, column)
            column[index] = getfield(data[index], i)
        end
        _partial_plate_cacheable(F) ? push!(leaves, (field, column)) :
            _partial_plate_leaves!(leaves, field, F, column)
    end
    leaves
end

# The cell values for the leaves of record value `v` (of type `T`), registered
# in `g` in the order of `_partial_plate_leaves!`, and the recipes rebuilding
# `v` from them, children first.
function _partial_plate_rebuild!(recipes::Vector{Recipe}, leaves::Vector{Value},
                                 g::Graph, v::Value, @nospecialize(T::DataType), fresh)
    fields = Value[]
    for i in 1:fieldcount(T)
        F = fieldtype(T, i)
        field = value!(g, Symbol(v.name, :_, fieldname(T, i)), F)
        _partial_plate_cacheable(F) ? push!(leaves, field) :
            _partial_plate_rebuild!(recipes, leaves, g, field, F, fresh)
        push!(fields, field)
    end
    push!(recipes, Recipe(fresh(), Tuple(fields), (v,), _PartialRebuild{T}(),
                          0.0, nothing, false))
    v
end

# A live array can make a singleton or previously absent dimension empty, so
# the plate may visit fewer cells than its bound inputs span, or none: eager
# prefix evaluation over the bound domain could throw for a cell that is never
# visited. A known rank rules that out only when bound non-singleton axes
# already fix each dimension it can contribute. Atomic arguments never
# contribute axes. Only the rank matters, so a declaration with an abstract
# element type (`AbstractVector`, `AbstractVector{<:Real}`) qualifies like
# `Vector{Float64}` (snag rk-declared-rank-317aa725: an element type bound
# outside the `<:` matched only declarations with one element type). Without
# such a declaration the prefix still runs over the bound domain, and an
# exception there keeps the original plate (`_partial_plate_recipe`).
_partial_plate_live_domain(::Type, bound_axes) = false
_partial_plate_live_domain(::Type{<:Number}, bound_axes) = true
function _partial_plate_live_domain(::Type{<:AbstractArray{<:Any,N}},
                                    bound_axes) where {N}
    N isa Int && N <= length(bound_axes) &&
        _all_of(d -> length(bound_axes[d]) > 1, 1:N)
end

# ---------------------------------------------------------------------------
# Data-only parts of mixed cell recipes.
#
# A cell recipe that reads both bound data and a live value runs whole in every
# cell. When its operation keeps split nodes (`_KernelSplit`, authoring.jl),
# each maximal node whose arguments are all bound data becomes a recipe of its
# own here, so the cache below evaluates it once per lane at preparation, like
# any data-only recipe (todo `14jgmez`). The rest of the expression becomes
# recipes only along the way to those nodes: a part that reads a live value and
# holds no data-only node stays one recipe for its whole subexpression. Values
# are unchanged: the parts apply the authored operations to the same operands
# in the same order, and a node runs on exactly the lanes that evaluate its
# expression.

# The split metadata of recipe `r` and its decomposition recomputed from the
# retained source, or `nothing`. The source supplies the parts' readable
# recipes; a decomposition that does not match the metadata's shape is not
# split.
function _partial_split_parts(r::Recipe; factors::Bool = false)
    r.op isa _KernelSourceOp || return nothing
    native = getfield(r.op, :f)
    native isa _KernelSplit || return nothing
    factors && native.factors !== nothing && (native = native.factors)
    shape = _kernel_split_spec(native)
    ports = collect(Symbol, first(shape))
    length(ports) == length(r.inputs) || return nothing
    split = _kernel_split_nodes(r.source, ports; factors)
    # Compare by `===`, the identity `shape` has as a type parameter: `==`
    # would compile a Tuple comparison of untyped elements with Symbols, which
    # a package's own Symbol comparison invalidates on Julia 1.10.
    split === nothing || _kernel_split_shape(ports, split) === shape || return nothing
    split === nothing ? nothing : (; native, split)
end

# Splitting out cached operands must not materialize a live dotted child of
# another broadcast. In a scan step, keep the other live operands in the
# expression too. Pulling `sum(g(v))` out of `log(a) + v[1] + sum(g(v))`
# would call `g` before reading `v[1]`. Only `log(a)` is shared.
# As for gather-map interchange, closure-owned source keeps its original path.
#
# One method instance for every split: `op` and the split metadata `native`
# (whose type holds every source of the split expression) are new types for
# each split recipe of each model, and a closure is typed by its captures, so
# `native` is read through a `Ref{Any}` cell (todo 181xtys).
Base.@nospecializeinfer function _partial_fuse_live(@nospecialize(part), @nospecialize(op),
                                                  @nospecialize(native), nodes, dataonly,
                                                  holds, ports, nested)
    record = getfield(op, :f)
    record isa _KernelSource && _source_native(record) === nothing &&
        isempty(_source_captures(record)) || return part, op
    indices = Dict(_kernel_split_placeholder(k) => k for k in eachindex(nodes))
    changed = Ref(false)
    source = Ref{Any}(native)
    function fuse(ex, operand = false)
        if (nested || operand) && ex isa Symbol && haskey(indices, ex)
            k = indices[ex]
            if !dataonly[k] && (nested || _cell_dotted(nodes[k].expr))
                child = getfield(source[], holds[k] ? :splits : :wholes)[k]
                child isa _KernelSource && _source_native(child) === nothing &&
                    isempty(_source_captures(child)) || return ex
                changed[] = true
                return fuse(holds[k] ? nodes[k].body : nodes[k].expr)
            end
        end
        ex isa Expr || return ex
        ex.head in (:quote, :inert) && return ex
        if _cell_dotted_call(ex)
            return Expr(:., ex.args[1], Expr(:tuple,
                (fuse(arg, true) for arg in ex.args[2].args)...))
        elseif _cell_dotted(ex)
            return Expr(:call, ex.args[1],
                (fuse(arg, true) for arg in ex.args[2:end])...)
        end
        Expr(ex.head, (fuse(arg) for arg in ex.args)...)
    end
    body = fuse(part.body)
    changed[] || return part, op
    reads = _symbol_set(_kernel_free_ports(body, _symbol_set(ports)))
    direct = Int[i for i in eachindex(ports) if _symbol_in(ports[i], reads)]
    spelled = _kernel_collect_symbols!(Set{Symbol}(), body)
    kids = Int[k for k in eachindex(nodes) if _kernel_split_placeholder(k) in spelled]
    params = vcat(ports[direct], Symbol[_kernel_split_placeholder(k) for k in kids])
    fused = _partial_source_op(kernel_sourceop_token(op), nested ? :_step : :_broadcast, params, body,
                               _kernel_endpoint_source_module(op);
                               form = kernel_sourceop_form(op))
    fused === nothing && return part, op
    (; direct, kids, body), fused
end

# Node `i` as an operation that can be split again around its own nested nodes, as the
# expression around it can: `a * sum(exp.(S))` around `sum(exp.(S))`. Its parts are those
# of `native`. The whole node alone where it holds none.
Base.@nospecializeinfer function _nested_split(@nospecialize(native), nodes, ports, i::Int)
    whole = getfield(native, :wholes)[i]
    node = nodes[i]
    isempty(node.kids) && return whole
    inside = Int[]
    collect!(k) = (foreach(collect!, nodes[k].kids); push!(inside, k))
    foreach(collect!, node.kids)
    names = ports[node.own]
    # Preparation recomputes the nodes from the source, so they have to be these.
    split = _kernel_split_nodes(node.expr, names)
    split !== nothing && length(split.nodes) == length(inside) &&
        all(k -> split.nodes[k].expr === nodes[inside[k]].expr, eachindex(inside)) &&
        inside[split.root.kids] == node.kids || return whole
    parts(@nospecialize(x)) = (; wholes = _tuple(Any[getfield(x, :wholes)[k] for k in inside]),
                                 splits = _tuple(Any[getfield(x, :splits)[k] for k in inside]),
                                 root = getfield(x, :splits)[i])
    own, twins = parts(native), getfield(native, :ignored)
    _KernelSplit(Val(_kernel_split_shape(names, split)), whole, own.wholes, own.splits, own.root,
                 twins === nothing ? nothing : parts(twins))
end

# Replace recipe `r` by the recipes of its parts, appended to `recipes`, with
# their readable recipes in `readable`. `dataonly[i]` is whether node `i`
# reads bound data only. With `nested`, a part keeps its own nested nodes.
#
# Like `_partial_fuse_live`, this compiles once for every split: the
# closures below read the split metadata through a `Ref{Any}` cell.
Base.@nospecializeinfer function _partial_emit_split!(recipes::Vector{Recipe}, readable, g::Graph,
                              r::Recipe, @nospecialize(parts), dataonly::Vector{Bool}, fresh;
                              gather_maps::Bool = false, nested::Bool = false)
    native, split = parts.native, parts.split
    source = Ref{Any}(native)
    nodes = split.nodes
    ports = collect(Symbol, first(_kernel_split_spec(native)))
    # A live part reading cached data-only nodes may apply an elementwise
    # call before an expanding gather by one of them (`src/gather_maps.jl`).
    function maps!(part, direct, kids, stem)
        gather_maps || return part
        cached = Set{Symbol}(_kernel_split_placeholder(k) for k in kids if dataonly[k])
        params = vcat(ports[direct], Symbol[_kernel_split_placeholder(k) for k in kids])
        _partial_gather_maps!(recipes, readable, g, part, params, cached, fresh, stem)
    end
    holds = copy(dataonly)
    for (i, node) in enumerate(nodes)          # post-order: kids come first
        holds[i] |= _any_of(k -> holds[k], node.kids)
    end
    # An authored destructuring has several outputs. Its parts have one value
    # each, and its root keeps every output: the statement still binds its names
    # from one call. The first output only names the parts.
    label = first(r.outputs).name
    token = kernel_sourceop_token(r.op)
    mod = _kernel_endpoint_source_module(r.op)
    # The throw-stripped twins of the parts, as `wholes` and `splits` are read.
    ignored = Ref{Any}(getfield(native, :ignored))
    function operation(suffix, form, f, twin)
        name = Val(Symbol(token, suffix))
        ig = twin === nothing ? nothing : _KernelSourceOp(name, Val(form), twin,
                                                         nothing, nothing, mod)
        _KernelSourceOp(name, Val(form), f, ig, nothing, mod)
    end
    function emit!(i)
        node = nodes[i]
        value = value!(g, Symbol(label, :_part, i), Any)
        twins = ignored[]
        part = if dataonly[i] || !holds[i]
            Recipe(fresh(), Tuple(r.inputs[p] for p in node.own), (value,),
                   operation(Symbol(:_part, i), :fused, nested ? _nested_split(source[], nodes, ports, i) :
                                                        getfield(source[], :wholes)[i],
                             twins === nothing ? nothing : getfield(twins, :wholes)[i]),
                   r.cost, nothing, false, node.expr)
        else
            op = operation(Symbol(:_split, i), :fused, getfield(source[], :splits)[i],
                           twins === nothing ? nothing : getfield(twins, :splits)[i])
            node, op = _partial_fuse_live(node, op, source[], nodes, dataonly, holds, ports, nested)
            kids = Value[emit!(k) for k in node.kids]
            maps!(Recipe(fresh(), (Tuple(r.inputs[p] for p in node.direct)..., kids...),
                         (value,),
                         op,
                         r.cost, nothing, false, node.body),
                  node.direct, node.kids, Symbol(label, :_part, i))
        end
        push!(recipes, part)
        readable[part.id] = part
        value
    end
    root_twin = getfield(native, :ignored)
    rootop = operation(:_root, kernel_sourceop_form(r.op), getfield(native, :root),
                       root_twin === nothing ? nothing : getfield(root_twin, :root))
    top, rootop = _partial_fuse_live(split.root, rootop, native, nodes, dataonly, holds, ports, nested)
    if nested && _any_of(k -> !dataonly[k], top.kids)
        # A closure whose scope Julia owns cannot be rebuilt as source.
        # Leave this statement whole instead of moving a live call.
        push!(recipes, r)
        return recipes
    end
    kids = Value[emit!(k) for k in top.kids]
    root = Recipe(r.id, (Tuple(r.inputs[p] for p in top.direct)..., kids...),
                  r.outputs,
                  rootop, r.cost, nothing, false, top.body)
    root = maps!(root, top.direct, top.kids, Symbol(label, :_root))
    push!(recipes, root)
    readable[r.id] = root
    recipes
end

"""
    _partial_split_recipes(inner::Plan, bound, excluded, readable) -> Plan

`inner` with each recipe that reads a live value but holds a split node whose
arguments are all bound data (`bound`, or values computed from bound data
alone) replaced by the recipes of its parts (`_partial_emit_split!`, which
reads `nested`). Their
readable recipes are added to `readable`, keyed by recipe id. New values live
in a copy of the inner graph. Returns `inner` itself when nothing splits.
"""
function _partial_split_recipes(inner::Plan, bound::Set{ValueId}, excluded::Set{Int},
                                readable; nested::Bool = false)
    g = inner.graph
    dataonly = copy(bound)
    recipes = Recipe[]
    copied = nothing
    fresh = _FreshIds(inner.recipes)
    for r in inner.recipes
        reads = Bool[canon_id(g, v.id) in dataonly for v in r.inputs]
        if !(r.id in excluded) && all(reads)
            foreach(v -> push!(dataonly, canon_id(g, v.id)), r.outputs)
            push!(recipes, r)
            continue
        end
        parts = r.id in excluded ? nothing : _partial_split_parts(r)
        if parts === nothing
            push!(recipes, r)
            continue
        end
        nodedata = Bool[_all_of(p -> reads[p], node.own) for node in parts.split.nodes]
        if !any(nodedata)
            push!(recipes, r)
            continue
        end
        copied === nothing && (copied = _graph_copy(g))
        _partial_emit_split!(recipes, readable, copied, r, parts, nodedata, fresh;
                             gather_maps = true, nested)
    end
    copied === nothing && return inner
    template = Plan(copied, inner.have, inner.want, inner.recipes, inner.producer,
                    inner.cost, inner.candidates)
    # A cut arm has checks that its graph does not name (`_partial_speculate_graph_arm!`).
    _with_checks(_partial_subplan(template, inner.have, inner.want, recipes), inner.checks)
end

# ---------------------------------------------------------------------------
# Speculative data-only parts of lazy branch arms.
#
# A cell recipe whose top-level branch condition reads a live value runs one
# arm per cell, chosen at run time, so the split above leaves its arms whole.
# A data-only node of an arm (a count likelihood's log normalizer behind a
# validity check that also reads the parameters) can still be computed at
# preparation for every lane, speculatively: it is pure, its value is read
# only where the arm is taken, and a node whose computation throws on a lane
# that can read it stays in its arm (`_partial_plate_recipe` retries without
# it), so preparation never raises an error the original plate would not. The arm
# itself stays lazy: the branch is rebuilt (`_KernelBranchCall`) with each
# such arm reading its cached nodes (`_KernelSplitApply`) and computing
# everything else exactly where the authored arm does. A branch whose
# condition reads bound data only is left to the lane partition, after which
# each arm is split without speculation.

# The bound conditions above such a node are its guards. In a cell where one of
# them excludes the node's arm, the authored cell never reads the node, whatever
# its live conditions decide, so a node that fails there (a lookup `c[y]` behind
# `y < 1 ? … : …`) needs no value: binding caches a placeholder in that cell
# (`_speculative_placeholder`). Which nodes are cached, and with them the
# prepared program, then follows from the cell's source and not from which rows
# are bound (snag `refused-lookup-t-72c039eb`). A node that fails in a cell its
# guards do not exclude stays in its arm, which raises the error if the live
# conditions take it.

# `f` over its first `N` arguments, and the guards of the arm `f` comes from,
# outermost first. With `Ahead` they run before `f`, and `f` only where they
# admit the arm. Binding only: no residual program holds one.
struct _GuardedOp{N,Ahead,F,G<:Tuple}
    f::F
    guards::G
end
# One guard: `condition` over the arguments at `I` is `T` where the arm is taken.
struct _ArmGuard{I,T,C}
    condition::C
end
# Built once per node, so without a constructor per type (as `_KernelSourceOp`).
Base.@nospecializeinfer _guarded_op(count::Int, ahead::Bool, @nospecialize(f), @nospecialize(guards::Tuple)) =
    _kernel_new_instance(_GuardedOp{count,ahead,typeof(f),typeof(guards)}, (f, guards))::_GuardedOp
Base.@nospecializeinfer _arm_guard(@nospecialize(I::Tuple), taken::Bool, @nospecialize(condition)) =
    _kernel_new_instance(_ArmGuard{I,taken,typeof(condition)}, (condition,))::_ArmGuard

# Whether every guard admits the arm. They run in source order and stop at the
# first that excludes it, as the authored conditions do. A condition that throws
# decides nothing and admits it, so a node that fails there stays in its arm,
# below the condition that throws first.
_guards_hold(::Tuple{}, args) = true
_guards_hold(guards::Tuple, args) =
    _guard_holds(first(guards), args) && _guards_hold(Base.tail(guards), args)
@generated function _guard_holds(guard::_ArmGuard{I,T}, args) where {I,T}
    operands = [:(getfield(args, $i)) for i in I]
    quote
        try
            guard.condition($(operands...)) === $T
        catch err
            err isa InterruptException && rethrow()
            true
        end
    end
end

# The value of a node where its guards exclude its arm, wrapped in `Some`, or
# `nothing` for a type without one. No cell reads it there except another
# excluded node, for which one is the harmless number: an index or a divisor.
_speculative_placeholder(::Type{T}) where {T} = _empty_domain_shared(T)
_speculative_placeholder(::Type{T}) where {T<:_PartialPlateScalar} =
    isconcretetype(T) ? Some(one(T)) : nothing

# Outside a plate's cells (a scalar statement, the map of a nested plate) the
# operation decides for itself. The node runs first and its guards only where it
# fails, so a binding without a failure compiles and runs nothing for them.
@inline function (op::_GuardedOp{N,false})(args::Vararg{Any,M}) where {N,M}
    values = ntuple(i -> args[i], Val(N))
    value = try
        op.f(values...)
    catch err
        err isa InterruptException && rethrow()
        excluded = _guarded_failure(op, args, _promote_op(op.f, map(typeof, values)...))
        excluded === nothing && rethrow()
        return something(excluded)::_promote_op(op.f, map(typeof, values)...)
    end
    # A nested plate's cached number must be finite as well (below).
    value isa AbstractFloat && !isfinite(value) || return value
    excluded = _guarded_failure(op, args, typeof(value))
    excluded === nothing ? value : something(excluded)::typeof(value)
end
# Below an outermost condition on bound data, binding knows whether a call can reach
# the arm at all. The guards run first, and a node of an arm that is not taken never
# runs. A type without a placeholder throws here, so that node stays in its arm.
@inline function (op::_GuardedOp{N,true})(args::Vararg{Any,M}) where {N,M}
    values = ntuple(i -> args[i], Val(N))
    _guards_hold(op.guards, args) ? op.f(values...) :
        _excluded_value(_promote_op(op.f, map(typeof, values)...))
end
function _excluded_value(::Type{T}) where {T}
    placeholder = isconcretetype(T) ? _speculative_placeholder(T) : nothing
    placeholder === nothing &&
        throw(ArgumentError("no value of type $T stands for a computation in an arm that is not taken"))
    something(placeholder)::T
end
# The placeholder where the guards exclude the arm, else `nothing`.
Base.@nospecializeinfer @noinline function _guarded_failure(
        @nospecialize(op::_GuardedOp), @nospecialize(args::Tuple), @nospecialize(T))
    isconcretetype(T) || return nothing
    _guards_hold(getfield(op, :guards), args) ? nothing : _speculative_placeholder(T)
end

# The recipe of a node itself, without its guards.
_unguarded_inputs(r::Recipe) = r.op isa _GuardedOp ?
    r.inputs[1:typeof(r.op).parameters[1]] : r.inputs
_unguarded_recipe(r::Recipe) = r.op isa _GuardedOp ?
    Recipe(r.id, _unguarded_inputs(r), r.outputs, getfield(r.op, :f), r.cost,
           nothing, r.effectful, r.source) : r
_guards_first(r::Recipe) = r.op isa _GuardedOp && typeof(r.op).parameters[2]::Bool
# The guards of `r` as `(; inputs, condition, taken)` over its own input values.
_recipe_guards(r::Recipe) = r.op isa _GuardedOp ?
    Any[(; inputs = Value[r.inputs[i] for i in typeof(g).parameters[1]],
           condition = getfield(g, :condition), taken = typeof(g).parameters[2])
        for g in getfield(r.op, :guards)] : Any[]
# `op` over `inputs`, and the inputs, under `guards` in that form. A node that
# reads nothing gives one result for every binding and needs none, unless they
# run first and decide whether it runs (`ahead`).
Base.@nospecializeinfer function _guard_recipe_op(@nospecialize(op), @nospecialize(inputs::Tuple),
                                                  guards, ahead::Bool = false)
    isempty(guards) || isempty(inputs) && !ahead ? (op, inputs) : begin
        all_inputs = Value[inputs...]
        position(v) = (i = findfirst(w -> w.id == v.id, all_inputs);
                       i === nothing ? (push!(all_inputs, v); length(all_inputs)) : i)
        built = Any[_arm_guard(Tuple(Int[position(v) for v in g.inputs]), g.taken, g.condition)
                    for g in guards]
        (_guarded_op(length(inputs), ahead, op, Tuple(built)), Tuple(all_inputs))
    end
end

# `r` with the guards that read only values for which `keep` holds.
function _filter_guards(r::Recipe, keep)
    r.op isa _GuardedOp || return r
    node = _unguarded_recipe(r)
    op, inputs = _guard_recipe_op(node.op, node.inputs,
        filter(guard -> _all_of(keep, guard.inputs), _recipe_guards(r)), _guards_first(r))
    Recipe(r.id, inputs, r.outputs, op, r.cost, nothing, r.effectful, r.source)
end

# What a condition's outcome `holds` says of its parts: every operand of a taken
# `a && b` held, and none of an untaken `a || b`.
function _condition_facts!(facts, ex, holds::Bool)
    ex = _kernel_branch_unwrap(ex)
    if ex isa Expr && ex.head === (holds ? :&& : :||)
        foreach(arg -> _condition_facts!(facts, arg, holds), ex.args)
    else
        push!(facts, ex => holds)
    end
    facts
end

# A condition whose parts mean the same on their own: calls, reads and
# comparisons, with no name of its own that another part could read.
_condition_separable(ex) = !(ex isa Expr) ||
    _symbol_in(ex.head, (:call, :comparison, :&&, :||, :ref, :.)) &&
    all(_condition_separable, ex.args) ||
    ex.head === :block && _kernel_branch_unwrap(ex) !== ex &&
    _condition_separable(_kernel_branch_unwrap(ex))

# The guards of the arm at `path` of the branch recipe `r`: each condition above
# it, or part of one, that reads bound inputs alone (`reads`), over positions of
# `r`'s inputs.
function _partial_arm_guards(r::Recipe, path, reads, names)
    guards = Any[]
    native, source = getfield(r.op, :f), r.source
    for side in path
        parts = _kernel_branch_parts(source)
        CI = typeof(native).parameters[1]
        condition, taken = getfield(native, :condition), side === :then_arm
        if !isempty(CI) && _all_of(i -> reads[i], CI)
            push!(guards, (; inputs = collect(Int, CI), condition, taken))
        elseif _any_of(i -> reads[i], CI) && _condition_separable(parts[1])
            facts = _condition_facts!(Pair{Any,Bool}[], parts[1], taken)
            record = length(facts) > 1 ? _source_record(condition) : nothing
            for (part, holds) in (record === nothing ? () : facts)
                # A vector, not `Set(...)` of it: within this recursion inference
                # can lose that set's element type, and looking a name up then
                # compares a Symbol with `Any` (`_symbol_in`).
                free = _kernel_free_ports(part, Set{Symbol}(names))
                inputs = Int[i for i in eachindex(names) if names[i] in free]
                (isempty(inputs) || !_all_of(i -> reads[i], inputs)) && continue
                op = _partial_source_op(Symbol(kernel_sourceop_token(r.op)), :_guard,
                                        names[inputs], part, _kernel_endpoint_source_module(r.op);
                                        captures = _source_captures(record))
                op === nothing || push!(guards, (; inputs, condition = op, taken = holds))
            end
        end
        native = getfield(native, side)
        source = side === :then_arm ? parts[2] : parts[3]
    end
    guards
end

# Every cell's value of the guarded node `op`, which failed in some cell, over
# the node's own broadcast `batch`: a placeholder in each cell no lane's guards
# admit. A value the lanes share is computed when any of them admits it. `args`
# are all of the operation's arguments. `nothing` for a type without a
# placeholder.
function _guarded_cell_values(op::_GuardedOp, batch, args::Tuple, ::Type{T}) where {T}
    placeholder = _speculative_placeholder(T)
    placeholder === nothing && return nothing
    admitted = _guarded_cells(op.guards, axes(batch), args)
    isempty(axes(batch)) &&
        return Ref(admitted[] ? batch[CartesianIndex()] : something(placeholder))
    result = similar(batch, T)
    for index in CartesianIndices(axes(batch))
        result[index] = admitted[index] ? batch[index] : something(placeholder)
    end
    result
end
function _guarded_cells(guards::Tuple, shape, args::Tuple)
    admitted = fill!(similar(Array{Bool}, shape), false)
    lanes = Base.Broadcast.instantiate(
        Base.broadcasted((values...) -> _guards_hold(guards, values), args...))
    for index in CartesianIndices(axes(lanes))
        lanes[index] && (admitted[Base.Broadcast.newindex(admitted, index)] = true)
    end
    admitted
end

# The leaves of `branch`, whose positions index the recipe's inputs, each
# `(; path, positions, native, source, spec)`, or `nothing` when a nested
# branch does not take every argument in order.
function _partial_branch_leaves!(leaves, native::_KernelBranch, source, path, count)
    CI, TI, EI = typeof(native).parameters[1:3]
    parts = source isa Expr ? _kernel_branch_parts(source) : nothing
    parts === nothing && return nothing
    for (side, positions, arm_source) in ((:then_arm, TI, parts[2]), (:else_arm, EI, parts[3]))
        n = getfield(native, side)
        if n isa _KernelBranch
            positions == Tuple(1:count) || return nothing
            _partial_branch_leaves!(leaves, n, arm_source, (path..., side), count) ===
                nothing && return nothing
        else
            push!(leaves, (; path = (path..., side), positions = collect(Int, positions),
                             native = n, source = arm_source,
                             spec = getfield(native, side === :then_arm ? :then_spec : :else_spec)))
        end
    end
    leaves
end

# The names of a rebuilt branch's arguments in its recipe's readable source.
Base.@nospecializeinfer _branch_call_names(@nospecialize(f)) = nothing
Base.@nospecializeinfer _branch_call_names(@nospecialize(branch::_KernelBranch)) =
    _branch_call_names(getfield(branch, :call))
Base.@nospecializeinfer _branch_call_names(@nospecialize(call::_KernelBranchCall)) =
    collect(Symbol, (typeof(call)::DataType).parameters[4])

# The branch `native` with each leaf in `plans` reading its cached nodes, appended as arguments `count + 1:count + added`. A leaf arm that is
# not rebuilt keeps its graph (`then_spec`/`else_spec`), which the shared
# branch lowering may splice. Rebuilt graph arms keep their residual plan;
# expression-only split arms have no graph metadata.
# A condition in `held` is read from its slot.
function _partial_rebuild_branch(native::_KernelBranch, path, plans, count, added, names, held)
    CI, TI, EI = typeof(native).parameters[1:3]
    slot = get(held, _untyped(path), nothing)
    condition = slot === nothing ? native.condition : identity
    slot === nothing || (CI = (slot,))
    all_positions = Tuple(1:(count + added))
    spec_field(side) = side === :then_arm ? :then_spec : :else_spec
    arm(side, positions) = begin
        n = getfield(native, side)
        key = (path..., side)
        if n isa _KernelBranch
            (_partial_rebuild_branch(n, key, plans, count, added, names, held),
             all_positions, nothing)
        elseif haskey(plans, _untyped(key))
            plan = plans[_untyped(key)]
            # Base's `hasproperty(x, s)` spelled out: `plan` is untyped, and a
            # `hasproperty` call on it is invalidated by any package adding a
            # `hasproperty` method (StructUtils; snag downstream-workl-75f8cba4).
            if :native in propertynames(plan)
                (plan.native, plan.positions, plan.spec)
            else
                (_KernelSplitApply(Val(plan.plan), n),
                 (positions..., (count .+ plan.slots)...), nothing)
            end
        else
            (n, positions, getfield(native, spec_field(side)))
        end
    end
    tn, TI2, tns = arm(:then_arm, TI)
    en, EI2, ens = arm(:else_arm, EI)
    _KernelBranch(Val(CI), Val(TI2), Val(EI2),
        _KernelBranchCall(Val(CI), Val(TI2), Val(EI2), Val(names), condition,
                          tn, en),
        condition, tn, en, tns, ens)
end

"""
    _partial_speculate_recipes(inner::Plan, bound, excluded, readable, refused)
        -> (Plan, speculative)

`inner` with each recipe whose top-level branch condition reads a live value,
and one of whose arms holds a data-only split node, rebuilt to read those
nodes from recipes of their own (see above). With `blocks`, the same for a recipe
that is a block and computes something from bound data alone (`_partial_block_recipe`). `speculative` maps each such
node recipe's id to its key `(recipe id, arm path, node)`; nodes whose key is
in `refused` are not split out. Returns `inner` itself when nothing changes.
"""
function _partial_speculate_recipes(inner::Plan, bound::Set{ValueId}, excluded::Set{Int},
                                    readable, refused; bound_guards::Bool = false,
                                    selected_arms::Bool = false, blocks::Bool = false,
                                    bound_arms::Bool = false, hold::Bool = false)
    speculative = Dict{Int,Any}()
    if selected_arms && !any(inner.recipes) do r
            r.op isa _KernelSourceOp && r.op.f isa _KernelSplit && r.op.f.literals !== nothing
        end
        return inner, speculative
    end
    g = inner.graph
    dataonly = copy(bound)
    recipes = Recipe[]
    copied = nothing
    fresh = _FreshIds(inner.recipes)
    for r in inner.recipes
        reads = Bool[canon_id(g, v.id) in dataonly for v in r.inputs]
        if !(r.id in excluded) && all(reads)
            foreach(v -> push!(dataonly, canon_id(g, v.id)), r.outputs)
            push!(recipes, r)
            continue
        end
        rebuilt = if r.id in excluded
            nothing
        elseif selected_arms
            _partial_selected_literals(r, reads, refused)
        else
            branch = _partial_speculate_recipe(r, reads, refused; bound_guards, bound_arms, hold)
            branch === nothing && blocks ? _partial_block_recipe(r, reads, refused; bound_arms) : branch
        end
        if rebuilt === nothing
            push!(recipes, r)
            continue
        end
        copied === nothing && (copied = _graph_copy(g))
        values = Value[]
        for node in rebuilt.nodes
            # A destructured branch has several outputs; the first names its parts.
            value = value!(copied, Symbol(first(r.outputs).name, :_arm_part, length(values) + 1),
                           Any)
            available = (r.inputs..., values...)
            part_op = _KernelSourceOp(Val(Symbol(kernel_sourceop_token(r.op), :_arm,
                                                 length(values) + 1)),
                                      Val(:fused), node.native, nothing, nothing,
                                      _kernel_endpoint_source_module(r.op))
            part_op, inputs = _guard_recipe_op(part_op,
                Tuple(available[p] for p in node.inputs),
                Any[(; inputs = Value[available[p] for p in guard.inputs], guard.condition,
                       guard.taken) for guard in node.guards], get(rebuilt, :guards_first, false))
            part = Recipe(fresh(), inputs, (value,), part_op,
                          r.cost, nothing, false, node.source)
            push!(recipes, part)
            readable[part.id] = part
            node.key === nothing || (speculative[part.id] = node.key)
            push!(values, value)
        end
        available = (r.inputs..., values...)
        inputs = hasproperty(rebuilt, :positions) ? Tuple(available[i] for i in rebuilt.positions) : available
        root = Recipe(r.id, inputs, r.outputs, rebuilt.op, r.cost,
                      nothing, false, rebuilt.source)
        push!(recipes, root)
        readable[r.id] = root
    end
    copied === nothing && return inner, speculative
    template = Plan(copied, inner.have, inner.want, inner.recipes, inner.producer,
                    inner.cost, inner.candidates)
    _with_checks(_partial_subplan(template, inner.have, inner.want, recipes), inner.checks), speculative
end

# An already selected arm may have a fixed operand inside another data-only
# operand. Prepare the fixed scalar once, then prepare the enclosing operation
# on its bound rows. If evaluating the scalar fails, retry this recipe with
# its ordinary split so the original expression decides which exception wins.
function _partial_selected_literals(r::Recipe, reads, refused)
    r.op isa _KernelSourceOp || return nothing
    native = r.op.f
    native isa _KernelSplit && native.literals !== nothing || return nothing
    key = (r.id, :literal_arm)
    _untyped(key) in refused && return nothing
    count = length(reads)
    parts = _partial_split_leaf(native.literals, r.source, count,
                                _kernel_endpoint_source_module(r.op))
    parts === nothing && return nothing
    split = parts.split
    if Meta.isexpr(_kernel_branch_unwrap(r.source), :let, 2)
        # The let split exposes only closed right-hand sides. The existing
        # root callable executes all remaining bindings in their original
        # lexical scope and order.
        nodes = _runtime_collect(
            (; inputs=(), native=parts.native.wholes[i], source=n.expr, key, guards=())
            for (i,n) in enumerate(split.nodes))
        root_positions = (split.root.direct..., (count+i for i in split.root.kids)...)
        op = _KernelSourceOp(Val(Symbol(kernel_sourceop_token(r.op), :_speculative)),
                             Val(kernel_sourceop_form(r.op)), parts.native.root,
                             nothing, nothing, _kernel_endpoint_source_module(r.op))
        return (; nodes, op, positions=root_positions, source=split.root.body)
    end
    names = _recipe_source_names(r)
    length(names) == count || return nothing
    # A global read in the original source is as vulnerable to capture as a
    # formal argument when we introduce a local for a prepared value.
    taken = _kernel_collect_symbols!(Set(names), r.source)
    nodes = Any[]
    mapping = IdDict{Any,Any}()

    # Return the new input positions still needed by the enclosing source.
    # Inside a maximal data-only operation, leave its row operations together
    # in source order and extract only its closed operands.
    function visit(i, enclosing_bound)
        node = split.nodes[i]
        closed = isempty(node.own)
        bound = all(p -> reads[p], node.own)
        nested = Int[]
        for child in node.kids
            positions = visit(child, enclosing_bound || bound)
            positions === nothing && return nothing
            append!(nested, positions)
        end
        (closed || (bound && !enclosing_bound)) || return nested
        positions = (node.own..., nested...)
        operation = parts.native.wholes[i]
        if !isempty(nested)
            operation = _partial_stable_leaf((; native=operation, source=node.expr),
                mapping, names, positions, r.op; ordered=true)
            operation === nothing && return nothing
        end
        source = _kernel_split_replace(node.expr, mapping)
        push!(nodes, (; inputs=positions, native=operation, source,
                        key=closed ? key : nothing, guards=()))
        slot = count + length(nodes)
        name = _kernel_fresh_local!(taken, _kernel_split_placeholder(slot))
        mapping[node.expr] = name
        push!(names, name)
        return (slot,)
    end

    root_inputs = collect(1:count)
    for child in split.root.kids
        extra = visit(child, false)
        extra === nothing && return nothing
        append!(root_inputs, extra)
    end
    root_positions = Tuple(root_inputs)
    operation = _partial_stable_leaf((; native, source=r.source), mapping, names, root_positions,
                                     r.op; ordered=true)
    operation === nothing && return nothing
    op = _KernelSourceOp(Val(Symbol(kernel_sourceop_token(r.op), :_speculative)),
                         Val(kernel_sourceop_form(r.op)), operation, nothing, nothing,
                         _kernel_endpoint_source_module(r.op))
    (; nodes, op, positions=root_positions, source=_kernel_split_replace(r.source, mapping))
end

# The conditions of the branch recipe `r` that read bound data alone, each as a node
# of its own, which binding runs once: the slot of each by its path, and by the path of
# each arm the guards above it, over those slots. The call reads the slots as well and
# does not ask again. So it only takes an arm that binding admitted, also where a
# condition would answer differently by then. One that threw at binding (`refused`) is
# left to the call and guards nothing, as one that reads a live value.
function _partial_hold_conditions!(nodes, names, mapping, r::Recipe, reads, refused)
    held, guards, count = Dict{Any,Int}(), Dict{Any,Vector{Any}}(), length(r.inputs)
    function visit(native, source, path, above)
        guards[path] = above
        native isa _KernelBranch || return
        condition, then_arm, else_arm = _kernel_branch_parts(source)
        CI, key = typeof(native).parameters[1], (r.id, path, :condition)
        position = nothing
        if !isempty(CI) && _all_of(i -> reads[i], CI) && !(_untyped(key) in refused)
            if condition isa Symbol
                position = only(CI)          # the bound value itself
            else
                position = held[path] = count + length(nodes) + 1
                mapping[condition] = _kernel_split_placeholder(position)
                push!(names, mapping[condition])
                push!(nodes, (; inputs = collect(Int, CI), native = getfield(native, :condition),
                                source = condition, key, guards = above))
            end
        end
        for (side, arm, taken) in ((:then_arm, then_arm, true), (:else_arm, else_arm, false))
            visit(getfield(native, side), arm, (path..., side), position === nothing ? above :
                Any[above..., (; inputs = [position], condition = identity, taken)])
        end
    end
    visit(getfield(r.op, :f), r.source, (), Any[])
    held, guards
end

# Recipe `r` rebuilt around the speculative nodes of its branch arms, given
# which of its inputs read bound data only (`reads`), or `nothing`.
function _partial_speculate_recipe(r::Recipe, reads::Vector{Bool}, refused;
                                   bound_guards::Bool = false, bound_arms::Bool = false,
                                   hold::Bool = false, condition_only::Bool = false)
    r.op isa _KernelSourceOp || return nothing
    native = getfield(r.op, :f)
    native isa _KernelBranch || return nothing
    count = length(r.inputs)
    # The outer cell's bound branch belongs to the lane partition. Inside
    # an unpartitioned arm graph it can use the same protected speculation.
    # A branch outside a plate has no lanes (`bound_arms`): binding decides it, and
    # every condition on bound data below it (`hold`).
    CI = typeof(native).parameters[1]
    bound = _all_of(i -> reads[i], CI)
    hold |= bound_arms && bound && !isempty(CI) && !(_untyped((r.id, (), :condition)) in refused)
    bound && !bound_guards && !hold && return nothing
    # A call runs the rewritten source then, where each part is found by its identity. One
    # expression object in two places (`kernel_from_expr`) would read one slot in both.
    hold && !_kernel_split_unique!(Base.IdSet{Any}(), r.source) && return nothing
    leaves = _partial_branch_leaves!(Any[], native, r.source, (), count)
    leaves === nothing && return nothing
    names = _recipe_source_names(r)
    length(names) == count || return nothing
    original_names = copy(names)
    nodes = Any[]
    plans = Dict{Any,Any}()
    mapping = IdDict{Any,Any}()
    held, held_guards = hold ? _partial_hold_conditions!(nodes, names, mapping, r, reads, refused) :
        (Dict{Any,Int}(), nothing)
    for leaf in leaves
        parts = _partial_split_leaf(leaf.native, leaf.source, length(leaf.positions), nothing)
        guards = held_guards === nothing ? _partial_arm_guards(r, leaf.path, reads, original_names) :
            held_guards[leaf.path]
        # A compound arm can have strict split nodes AND an inline endpoint.
        # Prefer its expanded graph when it exposes more than one recipe, so
        # splitting the surrounding arithmetic does not hide the endpoint.
        if parts === nothing ||
           (leaf.spec !== nothing && length(_plate_arm_plan(leaf.spec).recipes) > 1)
            _partial_speculate_graph_arm!(nodes, plans, names, mapping,
                                          r, leaf, reads, refused, guards, hold)
            haskey(plans, leaf.path) && continue
            parts === nothing && continue
        end
        split = parts.split
        arm_reads(own) = _all_of(p -> reads[leaf.positions[p]], own)
        # The arm reads bound data only: no live value to split it from.
        arm_reads(split.root.direct) && _all_of(k -> arm_reads(split.nodes[k].own), split.root.kids) &&
            continue
        dataonly = Bool[arm_reads(node.own) for node in split.nodes]
        parent = zeros(Int, length(split.nodes))
        for (i, node) in enumerate(split.nodes), k in node.kids
            parent[k] = i
        end
        chosen = Int[]
        for i in eachindex(split.nodes)
            dataonly[i] && (parent[i] == 0 || !dataonly[parent[i]]) &&
                !(_untyped((r.id, leaf.path, i)) in refused) && push!(chosen, i)
        end
        isempty(chosen) && continue
        holds = Bool[i in chosen for i in eachindex(split.nodes)]
        for (i, node) in enumerate(split.nodes)          # post-order
            holds[i] |= _any_of(k -> holds[k], node.kids)
        end
        slots = Int[]
        slot = Dict{Int,Int}()
        for i in chosen
            node = split.nodes[i]
            name = _kernel_split_placeholder(count + length(nodes) + 1)
            mapping[node.expr] = name
            push!(names, name)
            push!(nodes, (; inputs = leaf.positions[node.own], native = parts.native.wholes[i],
                            source = node.expr, key = (r.id, leaf.path, i), guards))
            push!(slots, length(nodes))
            slot[i] = length(slots)
        end
        plan(k) = k in chosen ? (:value, slot[k]) :
            holds[k] ? (:split, k, Tuple(plan(c) for c in split.nodes[k].kids)) :
            (:whole, k)
        positions = Tuple(vcat(leaf.positions, count .+ slots))
        residual = _partial_stable_leaf(leaf, mapping, names, positions, r.op)
        plans[leaf.path] = residual === nothing ?
            (; plan = Tuple(plan(k) for k in split.root.kids), slots) :
            (; native = residual, positions, spec = nothing)
    end
    # A pointwise plate already has its choices and can reuse them even
    # when neither arm has work to prepare.
    isempty(nodes) && return nothing
    !condition_only && length(nodes) == length(held) && return nothing
    native2 = _partial_rebuild_branch(native, (), plans, count, length(nodes), Tuple(names), held)
    source = _kernel_split_replace(r.source, mapping)
    if hold
        native2 = _partial_recorded_branch(native2, r.op, names, source)
        native2 === nothing && return nothing
    end
    op = _KernelSourceOp(Val(Symbol(kernel_sourceop_token(r.op), :_speculative)),
                         Val(kernel_sourceop_form(r.op)), native2, nothing, nothing,
                         _kernel_endpoint_source_module(r.op))
    (; nodes, op, source, guards_first = hold)
end

# The rebuilt `branch` of `op` with a record of its whole `source` over `names`, as an
# authored branch has one. Without bound arms this branch would have stayed as written, and
# many read its record: the exporters, `gradient_kernel`, the check for undefined names and
# the search for stores. So they find the source and what it captured there, as before.
# `nothing` where the operation is not its source, or where only Julia can compile that (a
# generator, a local function, a macro, a captured variable that is assigned again): the
# branch then stays as written.
function _partial_recorded_branch(branch::_KernelBranch, op::_KernelSourceOp, names::Vector{Symbol}, source)
    _is_source(op) && allunique(names) || return nothing
    captures = _operation_captures(op)
    any(value -> value isa Core.Box, values(captures)) && return nothing
    mod = _kernel_endpoint_source_module(op)
    whole = _partial_source_op(kernel_sourceop_token(op), :_speculative, names, source, mod; captures)
    whole === nothing && return nothing
    CI, TI, EI = typeof(branch).parameters[1:3]
    _KernelBranch(Val(CI), Val(TI), Val(EI), getfield(whole, :f), branch.condition,
                  branch.then_arm, branch.else_arm, branch.then_spec, branch.else_spec)
end

# The plan `p` of an arm as source: a `let` that calls its operations in order, each with its
# own source, as an arm that calls another kernel is written (`_kernel_inline_endpoint_call`).
# The inputs go by their names, and a value by its own unless that is taken or generated.
function _partial_arm_source(p::Plan)
    g = p.graph
    read = Dict{ValueId,Any}(canon_id(g, v.id) => v.name for v in p.have)
    taken = Set{Symbol}(v.name for v in p.have)
    statements, checks = Any[], copy(p.checks)
    known(a) = haskey(read, canon_id(g, a.id))
    check!() = _emit_ready_checks!(checks, c -> _check_arguments_known(known, c)) do c
        push!(statements, Expr(:call, GlobalRef(@__MODULE__, :_input_check), QuoteNode(_program_check(c.f)),
                               (a isa Value ? read[canon_id(g, a.id)] : a for a in c.args)...))
    end
    for (k, q) in enumerate(p.recipes)
        check!()
        output = only(q.outputs)
        op = q.op isa _KernelSourceOp ? _KernelSourceOp(Val(q.op.token), Val(q.op.form), q.op.f,
            q.op.ignored_throws, q.op.call_identity, q.op.mod, q.source) : q.op
        name, T = output.name, _assigned_type(q, output)
        (_generated_value_name(name) || name in taken) && (name = Symbol("##arm#", k))
        push!(taken, name)
        push!(statements, Expr(:local, T === Any ? name : Expr(:(::), name, T)),
              Expr(:(=), name, Expr(:call, QuoteNode(op), (read[canon_id(g, v.id)] for v in q.inputs)...)))
        read[canon_id(g, output.id)] = name
    end
    check!()
    Expr(:let, Expr(:block), Expr(:block, statements..., read[canon_id(g, only(p.want).id)]))
end

# A split arm normally calls its remaining operators through the split
# callable. Once that callable is installed in the branch, the native
# simplifier cannot see compositions inside it. Simplify the actual residual
# with cached values as independent inputs, before installing the arm.
function _partial_stable_leaf(leaf, mapping, names, positions, op; ordered=false)
    simplify = _simplify() && _inline_sources_enabled()
    ordered || simplify || return nothing
    record = _source_record(leaf.native)
    record isa _KernelSource && _source_native(record) === nothing &&
        isempty(_source_captures(record)) || return nothing
    root = _kernel_branch_unwrap(_kernel_split_replace(leaf.source, mapping))
    _kernel_call_tree(root) || return nothing
    args = Symbol[names[i] for i in positions]
    allunique(args) || return nothing
    mod = _kernel_endpoint_source_module(op)
    native = _kernel_native_body(root, mod, Set(args))
    # Every name must be an argument or a constant from the authored module.
    qualified = _inline_qualify(native, mod, Dict(n => n for n in args))
    qualified === nothing && return nothing
    ast = Expr(:->, Expr(:tuple, args...), Expr(:block, Expr(:return, qualified)))
    rewritten = simplify ? _stable_rewrites(ast, ()) : ast
    !ordered && rewritten === ast ? nothing : compile(rewritten)
end

# A number written in the kernel's source: a recipe of no inputs whose source
# is the number itself.
_partial_written_literal(r::Recipe) =
    isempty(r.inputs) && r.op isa _KernelSourceOp && r.source isa Number

# A law's support check inside a branch arm (`x <= 0 ? -Inf : density`, its
# `x` an observation) reads and compares that observation in every cell of
# every call, though binding knows its outcome in every cell. The arm reads
# instead `if flag && x <= 0`, over one more argument: binding computes the
# condition in every cell as one more speculative node of the arm, keyed
# `(:arm_held, …)`, and keeps of it only whether any cell takes it
# (`_partial_held_value`), one `Bool` every cell shares. In every cell
# `flag && condition` is the condition: either it holds there, and so does
# `flag`, or it does not. The summed plate factor pass decides a shared first
# operand of `&&` once per call (`_spf_term`), so when no cell is off the
# support its factored loop reads nothing for the check. Which branches read a
# flag follows from the arm's graph and which of its inputs are bound, never
# from the data; the flag's value is a run-time input, and the code reading it
# does not change with it. A condition that throws in some cell counts as taken
# there (`_HeldCondition`): the flag then lets every cell compute the condition
# itself, which throws exactly where the authored one does.
struct _HeldCondition{C}
    condition::C
end
@inline function (held::_HeldCondition)(args::Vararg{Any,N}) where {N}
    try
        held.condition(args...)
    catch err
        err isa InterruptException && rethrow()
        true
    end
end
_partial_held_key(key) = key isa Tuple && !isempty(key) &&
    (first(key) === :arm_held || _partial_held_key(last(key)))

_partial_held_value(speculative, inner::Plan, v::Value, data) =
    data isa AbstractArray{Bool} && begin
        producer = get(inner.producer, canon_id(inner.graph, v.id), nothing)
        producer !== nothing && _partial_held_key(get(speculative, producer.id, nothing))
    end

# The residual arm recipe `q`, a lazy branch whose condition reads only the
# values `known` (bound, or cached by binding): the ids its condition reads,
# its condition, and an operation over `q`'s inputs and one more, the flag,
# that branches on `flag && condition`; `nothing` for any other recipe.
function _partial_held_branch(q::Recipe, g, known::Set{ValueId})
    q.op isa _KernelSourceOp && length(q.outputs) == 1 || return nothing
    native = getfield(q.op, :f)
    native isa _KernelBranch || return nothing
    CI = typeof(native).parameters[1]
    isempty(CI) && return nothing
    ids = ValueId[canon_id(g, q.inputs[i].id) for i in CI]
    _all_of(id -> id in known, ids) || return nothing
    record = _source_record(native)
    record === nothing && return nothing
    _source_native(record) === nothing || return nothing
    parts = _kernel_branch_parts(q.source)
    parts === nothing && return nothing
    names = _recipe_source_names(q)
    length(names) == length(q.inputs) && allunique(names) || return nothing
    spelled = Set{Symbol}(names)
    _source_symbols!(spelled, q.source)
    flag = :held
    while flag in spelled
        flag = Symbol(flag, :_)
    end
    condition, then_arm, else_arm = parts
    body = Expr(:if, Expr(:&&, flag, condition), then_arm, else_arm)
    op = _partial_source_op(Symbol(kernel_sourceop_token(q.op)), :_held,
                            Symbol[names..., flag], body,
                            _kernel_endpoint_source_module(q.op); captures = _source_captures(record))
    op === nothing && return nothing
    (; ids, condition = getfield(native, :condition), source = condition, op, body)
end

# Inline endpoints and sequential arm bindings already have an authored graph.
# Its dependency edges distinguish bound expressions from live locals without
# speculating across lexical scope. Lift its pure data-only prefix into the
# enclosing cell and keep a cut of the selected plan as the lazy residual arm.
# Nested speculative nodes retain their refusal keys, so a throwing operation
# is restored beneath every guard it originally had on the next attempt.
# One instance for every arm (`@nospecialize(leaf)`): the leaf names its
# arm's source function, a type of its own per arm (55 instances, 3.3 s of
# the atlas `problem` stage).
Base.@nospecializeinfer function _partial_speculate_graph_arm!(nodes, plans, names, mapping,
                                       r::Recipe, @nospecialize(leaf), reads, refused,
                                       guards, hold::Bool)
    getfield(leaf, :spec) === nothing && return
    arm = _plate_arm_plan(getfield(leaf, :spec))
    length(arm.want) == 1 || return
    _any_of(q -> q.effectful || length(q.outputs) != 1 ||
             q.op isa Union{_AuthoredPlateOp,_AuthoredScanOp} ||
             _embedded_kernel(q.op) !== nothing, arm.recipes) && return
    original_names = _recipe_source_names(r)
    positions = Dict(name => i for (i, name) in enumerate(original_names))
    _all_of(v -> _symbol_haskey(positions, v.name), arm.have) || return
    g = arm.graph
    # Typed sets: an empty filtered generator over an arm the caller holds
    # untyped would otherwise build a `Set{Union{}}`, which the typed
    # helpers below do not accept.
    bound = Set{ValueId}(canon_id(g, v.id) for v in arm.have if reads[positions[v.name::Symbol]])
    isempty(bound) && return
    # As for expression arms, split mixed computations only. Returning a
    # cached array as the whole arm would publish shared bind-time storage.
    _all_of(v -> canon_id(g, v.id) in bound, arm.have) && return
    prefix_key = (:arm_recipe, r.id, getfield(leaf, :path))
    node_key = (:arm_node, r.id, getfield(leaf, :path))
    excluded = Set{Int}(q.id for q in arm.recipes if _untyped((prefix_key..., q.id)) in refused)
    # A nested refusal key is the inner arm's own key, not a recipe id.
    nested_refused = _runtime_call(Set{Any}, (key[4] for key in refused
                              if length(key) == 4 && key[1:3] == node_key))::Set{Any}
    readable = Dict{Int,Any}()
    arm = _partial_split_recipes(arm, bound, excluded, readable)
    # Split-created ids are deterministic too and may have been refused.
    union!(excluded, (q.id for q in arm.recipes if _untyped((prefix_key..., q.id)) in refused))
    arm, speculative = _partial_speculate_recipes(arm, bound, excluded, readable,
                                                  nested_refused; bound_guards = true, hold)
    prefix, residual, owned = _partial_split(arm, bound, excluded)
    canon_id(arm.graph, only(arm.want).id) in owned && return
    frontier = filter(v -> !(canon_id(g, v.id) in bound),
                      _partial_constants(arm, owned, residual))
    if !isempty(frontier)
        # A call runs the checks that the written arm runs, as of the arguments of a kernel
        # it calls (see `cut`). So it reads every value they check, also one from binding.
        kept = Set{ValueId}(canon_id(arm.graph, v.id) for v in frontier)
        for c in arm.checks, a in c.args
            a isa Value || continue
            id = canon_id(arm.graph, a.id)
            id in owned && !(id in bound) && !(id in kept) || continue
            push!(kept, id)
            push!(frontier, arm.graph.values[id])
        end
    end
    # A written literal the arm reads stays a literal in the arm, as it does
    # in a cell: read from a slot it would be a run-time value, and the arm's
    # code would no longer be specialized on it. Its producer stays in the
    # prefix as well, where it can feed a prepared computation.
    literals = Dict{ValueId,Recipe}(canon_id(arm.graph, only(q.outputs).id) => q
        for q in prefix if _partial_written_literal(q) && !haskey(speculative, q.id))
    written = Recipe[literals[canon_id(arm.graph, v.id)] for v in frontier
                     if haskey(literals, canon_id(arm.graph, v.id))]
    filter!(v -> !haskey(literals, canon_id(arm.graph, v.id)), frontier)
    isempty(frontier) && return
    selected = _partial_frontier_prefix(arm, prefix, frontier)
    available = Dict(canon_id(arm.graph, v.id) => positions[v.name::Symbol] for v in arm.have)
    count = length(r.inputs)
    for q in selected
        slot = count + length(nodes) + 1
        push!(names, _kernel_split_placeholder(slot))
        key = haskey(speculative, q.id) ? (node_key..., speculative[q.id]) :
                                         (prefix_key..., q.id)
        # The guards within the arm's graph follow those above the arm.
        inner = Any[(; inputs = Int[available[canon_id(arm.graph, v.id)] for v in guard.inputs],
                       guard.condition, guard.taken) for guard in _recipe_guards(q)]
        node = _unguarded_recipe(q)
        push!(nodes, (; inputs = _runtime_collect(available[canon_id(arm.graph, v.id)] for v in node.inputs),
                        native = node.op, source = q.source, key, guards = Any[guards..., inner...]))
        available[canon_id(arm.graph, only(q.outputs).id)] = slot
    end
    ag = arm.graph
    # Support checks on bound or cached values read a flag (see above).
    known = Set{ValueId}(canon_id(ag, v.id) for v in arm.have if reads[positions[v.name::Symbol]])
    union!(known, (canon_id(ag, v.id) for v in frontier))
    held = Dict{Int,Any}()
    for q in residual
        key = (:arm_held, r.id, getfield(leaf, :path), q.id)
        _untyped(key) in refused && continue
        branch = _partial_held_branch(q, ag, known)
        branch === nothing && continue
        slot = count + length(nodes) + 1
        push!(names, _kernel_split_placeholder(slot))
        push!(nodes, (; inputs = Int[available[id] for id in branch.ids],
                        native = _HeldCondition(branch.condition), source = branch.source, key,
                        guards = hold ? guards : ()))
        held[q.id] = (; branch, slot)
    end
    copied = _graph_copy(ag)
    renamed = Dict(canon_id(ag, v.id) => value!(copied,
        names[available[canon_id(ag, v.id)]], valtype(v)) for v in frontier)
    flags = Dict(id => value!(copied, names[h.slot], Bool) for (id, h) in held)
    mapped(v) = get(renamed, canon_id(ag, v.id), v)
    recipes = Recipe[haskey(held, q.id) ?
        Recipe(q.id, (Tuple(_input_list(mapped, q.inputs))..., flags[q.id]), q.outputs,
               held[q.id].branch.op, q.cost, nothing, false, held[q.id].branch.body) :
        Recipe(q.id, Tuple(_input_list(mapped, q.inputs)), q.outputs,
               q.op, q.cost, nothing, false, q.source) for q in residual]
    prepend!(recipes, written)
    template = Plan(copied, arm.have, arm.want, arm.recipes, arm.producer,
                    arm.cost, arm.candidates)
    flag_values = Value[flags[q.id] for q in residual if haskey(held, q.id)]
    cut = _partial_subplan(template, Value[arm.have..., mapped.(frontier)..., flag_values...],
                          Value[mapped(v) for v in arm.want], recipes)
    # The graph's checks name the values of `arm`, so `cut` leaves out one that reads a value
    # from binding, with its live arguments too.
    cut = _with_checks(cut, InputCheck[_moved_check(c, c.input, c.f,
        Tuple(a isa Value ? mapped(a) : a for a in c.args)) for c in arm.checks])
    native = _partial_arm_function(cut)
    slots = _vector(v -> positions[v.name::Symbol], Int, arm.have)
    for v in frontier
        push!(slots, available[canon_id(ag, v.id)]::Int)
    end
    for q in residual
        haskey(held, q.id) && push!(slots, held[q.id].slot::Int)
    end
    indices = Tuple(slots)
    plans[getfield(leaf, :path)] = (; native, positions = indices, spec = cut)
    mapping[getfield(leaf, :source)] = hold ? _partial_arm_source(cut) :
        Expr(:call, QuoteNode(native), (names[i] for i in indices)...)
    nothing
end

# The arm is a generated function over explicit data inputs, with code-only
# operations bound as literals and its Plan retained for shared-arm lowering.
# Like the containing native plate, its body honors authored output
# declarations. This keeps nested calls concrete under Julia's recursive
# inference heuristic.
#
# A branch the arm holds that was rebuilt in turn (`_partial_rebuild_branch`:
# a law's own lazy branch inside the arm's graph) is expanded where the arm
# calls it (`_partial_expand_rebuilt_branches`). Called as an object it enters
# the generated call method of `_KernelBranchCall` beneath the call of the
# branch this arm belongs to, with another signature. Julia's inference widens
# such a recursive call, the outer branch then infers `Any` wherever it is
# called as one object (a plate's checked loop, a type query), and each number
# that crosses it is boxed.
function _partial_arm_function(p::Plan)
    ast, constants, callables, _ = _lower_with_ops(p; inline_embedded = false, declare = true)
    popfirst!(ast.args[1].args) # the two tables become literals
    popfirst!(ast.args[1].args)
    bind(ex) = ex === _CONSTANTS_ARG ? QuoteNode(constants) :
        ex === _CALLABLES_ARG ? QuoteNode(callables) :
        ex isa Expr && !(ex.head in (:quote, :inert)) ?
            Expr(ex.head, _runtime_map(bind, ex.args)...) : ex
    ast.args[2] = bind(_partial_expand_rebuilt_branches(ast.args[2], callables))
    compile(ast)
end

# `ex` with each call of a rebuilt branch of `callables` replaced by the body
# of that call (`_branch_call_body`, the body of the generated method itself)
# over the call's arguments, evaluated once and in order as the call evaluates
# them: the same condition, the same arm and the same fallback for a condition
# that is no `Bool`, without the method.
function _partial_expand_rebuilt_branches(ex, callables::Tuple)
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    args = Any[_partial_expand_rebuilt_branches(a, callables) for a in ex.args]
    if ex.head === :call && !isempty(args)
        callee = args[1]
        if callee isa Expr && callee.head === :ref && length(callee.args) == 2 &&
                callee.args[1] === _CALLABLES_ARG && callee.args[2] isa Int
            branch = callables[callee.args[2]]
            if branch isa _KernelBranch && getfield(branch, :call) isa _KernelBranchCall &&
                    !any(a -> a isa Expr && a.head in (:parameters, :kw, :...), args)
                count = length(args) - 1
                return Expr(:let, Expr(:(=), :args, Expr(:tuple, args[2:end]...)),
                    _branch_call_body(:(getfield($callee, :call)),
                        typeof(getfield(branch, :call)), Tuple(1:count), ""))
            end
        end
    end
    Expr(ex.head, args...)
end

# The split metadata of one arm and its decomposition from the arm's source,
# or `nothing` (as `_partial_split_parts` for a whole recipe).
function _partial_split_leaf(native, source, count, mod)
    native isa _KernelSplit || return nothing
    shape = _kernel_split_spec(native)
    ports = collect(Symbol, first(shape))
    length(ports) == count || return nothing
    split = _kernel_split_nodes(source, ports; mod)
    split === nothing && return nothing
    # `===`, not `==`, as in `_partial_split_parts`.
    _kernel_split_shape(ports, split) === shape || return nothing
    (; native, split)
end

_partial_plate_recipe(g, recipe, known, op, rewrites, one_object, context = nothing) = nothing

# The cell recipes that stay in the cell whatever is bound, or `nothing` when
# the plate is left alone. Native scalar plate lowering expects one output per
# recipe. Do not turn overlapping producer bindings or effects into a new
# specialization boundary; the ordinary lowering remains authoritative.
# Pure nested plates, scans and embedded kernels follow the same dependency
# split as other recipes: an entirely bound call runs once during binding,
# retaining its runtime loops, while a call with live inputs stays in the cell.
function _partial_plate_excluded(inner::Plan)
    assigned = Set(canon_id(inner.graph, v.id) for v in inner.have)
    excluded = Set{Int}()
    for r in inner.recipes
        r.effectful && return nothing
        length(r.outputs) == 1 || return nothing
        cid = canon_id(inner.graph, only(r.outputs).id)
        cid in assigned && return nothing
        push!(assigned, cid)
    end
    excluded
end

# Structured operations' fallback calls can infer only an abstract array,
# even when their authored graphs prove the element and allocation types.
# Use the same graph walk as native lowering's type check for these prefix
# nodes.
Base.@nospecializeinfer _partial_prefix_type(@nospecialize(op), types) = something(_inferred_recipe_type(op, types), Union{})
_partial_prefix_type(op::_GuardedOp{N}, types) where {N} =
    _partial_prefix_type(getfield(op, :f), types[1:N])
Base.@nospecializeinfer function _partial_prefix_type(
        @nospecialize(op::Union{_AuthoredPlateOp,_AuthoredScanOp,PreparedKernel}), types)
    T = _checked_recipe_type!(_UninferredValue[], op, types, Symbol[])
    T === nothing ? Any : T
end

# What a plate's analysis follows from besides the plate itself: the plate
# recipe, the positions of its bound inputs and their cell types (in the same
# order), and the speculative nodes refused so far. Its callers never change
# these vectors and this set afterwards. A concrete type, so a lookup that
# finds an entry compares keys with code kept in the package image: a tuple
# key's comparison was compiled at the first rebinding in every process, once
# per count of bound inputs.
struct _PlateAnalysisKey
    recipe::Int
    inputs::Vector{Int}
    types::Vector{Any}
    refused::Set{Any}
    _PlateAnalysisKey(recipe, inputs, types, refused) =
        new(_field(Int, recipe), _field(Vector{Int}, inputs), _field(Vector{Any}, types),
            _field(Set{Any}, refused))
end
Base.hash(k::_PlateAnalysisKey, h::UInt) =
    hash(k.refused, hash(k.types, hash(k.inputs, hash(k.recipe, h))))
Base.isequal(a::_PlateAnalysisKey, b::_PlateAnalysisKey) =
    a.recipe == b.recipe && a.inputs == b.inputs && isequal(a.types, b.types) &&
    isequal(a.refused, b.refused)

# A cache key whose type follows a model's structure: a plate rewrite's key
# (its residual's recipe ids, its cache columns and their types, `_plate_rewrite`),
# a residual's plate classes, a compiled residual's signature of rewrite keys
# (`_prepare_bound_entry!`). A table compares the key it finds with `isequal`,
# and a tuple's `isequal` is compiled once per concrete tuple type: unwrapped,
# the first rebinding of each plate structure in every process compiled two
# (with `_register!`, 40 to 71 ms of a first rebinding that otherwise compiles
# nothing). Wrapped, every structure is compared by one method kept in the
# package image: tuples field by field, a field identical to the stored one
# (`===`: integers, symbols, types, value identities, shared objects) at once,
# and any other by its own `isequal`. Only the containers the keys copy reach
# that call, and their few types (`_SHAPE_KEY_LEAVES`) are kept in the image
# too. Equal exactly when the wrapped keys are `isequal`; the hash is computed
# once, when the key is made. The tables these keys index hold nothing else, so
# a key stored unwrapped fails to convert instead of compiling its comparison.
struct _ShapeKey
    key::Any
    hash::UInt
    _ShapeKey(@nospecialize(key)) = new(key, _shape_hash(key, zero(UInt)))
end
# The hash of a key, by the walk `_shape_isequal` compares with: `hash` of a
# tuple is compiled once per concrete tuple type, as its `isequal` is, and a
# key's type follows a model's structure (one per plate). Keys that
# `_shape_isequal` have equal hashes: tuples and named tuples field by field,
# any other value by its own `hash`.
Base.@nospecializeinfer function _shape_hash(@nospecialize(a), h::UInt)
    if a isa Tuple
        h = hash(nfields(a), h)
    elseif a isa NamedTuple
        h = hash(objectid(fieldnames(typeof(a))), h)
    else
        return hash(a, h)::UInt
    end
    for i in 1:nfields(a)
        h = _shape_hash(getfield(a, i), h)
    end
    h
end
Base.hash(k::_ShapeKey, h::UInt) = hash(k.hash, h)
Base.isequal(a::_ShapeKey, b::_ShapeKey) = a.hash === b.hash && _shape_isequal(a.key, b.key)
Base.@nospecializeinfer function _shape_isequal(@nospecialize(a), @nospecialize(b))
    a === b && return true
    if a isa Tuple
        b isa Tuple && nfields(a) == nfields(b) || return false
    elseif a isa NamedTuple
        b isa NamedTuple && fieldnames(typeof(a)) === fieldnames(typeof(b)) || return false
    else
        return isequal(a, b)::Bool
    end
    for i in 1:nfields(a)
        _shape_isequal(getfield(a, i), getfield(b, i)) || return false
    end
    true
end
# The containers the shape keys copy: a plate rewrite's bound values, exclusions
# and refusals, and a partition's lane classes (`_partition_plate_recipe`).
const _SHAPE_KEY_LEAVES = (Set{ValueId}, Set{Int}, Set{Any}, Vector{Tuple{Bool,Bool}})

# Expose a nested cell's data-only work to the enclosing plate's binding pass.
# Shared work remains scalar; indexed work becomes a map over the bound axes.
# The nested loop itself stays in the residual. Every
# lifted recipe is speculative: even a strict inner recipe may belong to an
# empty inner domain, and a branch-arm recipe may never be reached. A failed
# bind-time evaluation therefore restores it beneath its original guards.
function _partial_nested_shared_recipes(inner::Plan, bound, bound_types,
                                        excluded, readable, refused)
    speculative = Dict{Int,Any}()
    any(r -> r.op isa _AuthoredPlateOp, inner.recipes) || return inner, speculative
    g = inner.graph
    dataonly, types = copy(bound), copy(bound_types)
    recipes = Recipe[]
    copied = nothing
    fresh = _FreshIds(inner.recipes)
    for r in inner.recipes
        if !(r.id in excluded) && all(v -> canon_id(g, v.id) in dataonly, r.inputs)
            cid = canon_id(g, only(r.outputs).id)
            push!(dataonly, cid)
            types[cid] = _partial_prefix_type(r.op,
                Any[get(types, canon_id(g, v.id), Any) for v in r.inputs])
        end
        nested = r.op isa _AuthoredPlateOp ?
            _partial_nested_shared_recipe(g, r, dataonly, types, refused) : nothing
        if nested === nothing
            push!(recipes, r)
            continue
        end
        copied === nothing && (copied = _graph_copy(g))
        ng = nested.inner.graph
        available = _dict_from(Dict{ValueId,Value}, (canon_id(ng, v.id) => input
            for (v, input) in zip(nested.inner.have, r.inputs)))
        for q in nested.selected
            output = only(q.outputs)
            shared = canon_id(ng, output.id) in nested.shared
            # One value for every inner cell keeps the guards that are as well.
            shared && (q = _filter_guards(q, v -> canon_id(ng, v.id) in nested.shared))
            part_op = q.op
            part_inputs = Value[q.inputs...]
            if !shared
                # Each bound lane keeps the same scalar recipe. Lift it as a
                # runtime map, rather than expanding the inner domain into
                # source or treating its indexed input as a shared scalar.
                part_inputs = unique(part_inputs)
                scalar = _partial_subplan(nested.inner, part_inputs, Value[output], [q])
                kernel = _prepare(scalar, _lower_with_ops(scalar; inline_embedded=false)...)
                atomic = Tuple(i for (i, v) in enumerate(part_inputs)
                    if canon_id(ng, v.id) in nested.shared)
                part_op = _authored_plate_op(kernel, atomic, ())
            end
            inputs = Tuple(available[canon_id(ng, v.id)] for v in part_inputs)
            T = _partial_prefix_type(part_op,
                Any[types[canon_id(copied, v.id)] for v in inputs])
            value = value!(copied, Symbol(only(r.outputs).name, :_shared_, output.name),
                           T)
            part = Recipe(fresh(), inputs,
                (value,), part_op, q.cost, nothing, false, q.source)
            push!(recipes, part)
            readable[part.id] = part
            speculative[part.id] = nested.keys[q.id]
            available[canon_id(ng, output.id)] = value
            push!(dataonly, value.id)
            types[value.id] = T
        end
        scalar = _partial_subplan(nested.inner,
            vcat(nested.inner.have, nested.frontier), nested.inner.want, nested.residual)
        kernel = _prepare(scalar, _lower_with_ops(scalar; inline_embedded=false)...)
        kernel = _prepared_kernel(kernel.f, kernel.constants, kernel.callables,
            kernel.inputs, kernel.outputs, kernel.plan, kernel.ast,
            Tuple(get(nested.readable, q.id, q) for q in nested.residual))
        atomic = Tuple([typeof(r.op).parameters[2]...;
            [length(r.inputs) + i for (i, v) in enumerate(nested.frontier)
                if canon_id(ng, v.id) in nested.shared]])
        op = _authored_plate_op(kernel, atomic, r.op.axis_checks)
        inputs = (r.inputs..., (available[canon_id(ng, v.id)] for v in nested.frontier)...)
        push!(recipes, Recipe(r.id, inputs, r.outputs, op, r.cost, nothing,
            r.effectful, r.source))
    end
    copied === nothing && return inner, speculative
    template = Plan(copied, inner.have, inner.want, inner.recipes, inner.producer,
        inner.cost, inner.candidates)
    _partial_subplan(template, inner.have, inner.want, recipes), speculative
end

function _partial_nested_shared_recipe(g, r, dataonly, outer_types, refused)
    op = r.op
    original = op.kernel.plan::Plan
    length(original.have) == length(r.inputs) || return nothing
    excluded = _partial_plate_excluded(original)
    excluded === nothing && return nothing
    atomic = typeof(op).parameters[2]
    bound = Set{ValueId}()
    shared = Set{ValueId}()
    types = Dict{ValueId,Any}()
    for (i, (input, v)) in enumerate(zip(r.inputs, original.have))
        cid = canon_id(g, input.id)
        cid in dataonly || continue
        T = get(outer_types, cid, valtype(input))
        isshared = i in atomic || T <: Number
        (isshared || T <: AbstractArray) || continue
        nid = canon_id(original.graph, v.id)
        push!(bound, nid)
        isshared && push!(shared, nid)
        types[nid] = isshared ? T : eltype(T)
    end
    isempty(bound) && return nothing
    prefix_key = (:nested_recipe, r.id)
    node_key = (:nested_node, r.id)
    union!(excluded, (q.id for q in original.recipes if _untyped((prefix_key..., q.id)) in refused))
    readable = _dict_from(Dict{Int,Any}, (q.id => source for (q, source) in
        zip(original.recipes, op.kernel.lowered_recipes)))
    inner = _partial_split_recipes(original, bound, excluded, readable)
    inner = _partial_shape_recipes(inner, bound, excluded, readable,
        _partial_shape_types(inner, r, op, types, outer_types, g))
    union!(excluded, (q.id for q in inner.recipes if _untyped((prefix_key..., q.id)) in refused))
    nested_refused = _runtime_call(Set, (key[3] for key in refused
        if length(key) == 3 && key[1:2] == node_key))::Set
    inner, nested_speculative = _partial_nested_shared_recipes(inner, bound,
        types, excluded, readable, nested_refused)
    inner, speculative = _partial_speculate_recipes(inner, bound, excluded, readable,
        nested_refused; bound_guards=true)
    merge!(speculative, nested_speculative)
    # A lifted recipe runs as a map over just its operands. It cannot
    # check the other arguments of a call or tell whether the inner
    # domain is empty. Leave the call marker in that domain, even when
    # its result can be cached.
    for c in inner.checks
        c.f isa _AuthoredCallCheck || continue
        mark = get(inner.producer, canon_id(inner.graph, c.input), nothing)
        mark === nothing || push!(excluded, mark.id)
    end
    prefix, residual, owned = _partial_split(inner, bound, excluded)
    canon_id(inner.graph, only(inner.want).id) in owned && return nothing
    frontier = filter(v -> !(canon_id(inner.graph, v.id) in bound),
        _partial_constants(inner, owned, residual))
    isempty(frontier) && return nothing
    selected = _partial_frontier_prefix(inner, prefix, frontier)
    for q in selected
        cid = canon_id(inner.graph, only(q.outputs).id)
        types[cid] = _partial_prefix_type(q.op,
            Any[get(types, canon_id(inner.graph, v.id), Any) for v in q.inputs])
        _all_of(v -> canon_id(inner.graph, v.id) in shared, _unguarded_inputs(q)) &&
            push!(shared, cid)
    end
    # Only the arrays introduced by the recursive lift cross this boundary.
    # An authored array can escape through a live branch and must retain its
    # per-evaluation ownership. A lifted map's array is instead private cache
    # storage: the residual reads its elements as the original scalar values.
    mapped = Set(canon_id(inner.graph, only(q.outputs).id) for q in selected
        if haskey(nested_speculative, q.id))
    residual_ids = Set(q.id for q in residual)
    while true
        uncached = Set(canon_id(inner.graph, v.id) for v in frontier if begin
            cid = canon_id(inner.graph, v.id)
            T = types[cid]
            !(T <: _PartialPlateScalar || cid in mapped && _partial_nested_cacheable(T))
        end)
        isempty(uncached) && break
        repeated = filter(q -> canon_id(inner.graph, only(q.outputs).id) in uncached,
                          selected)
        # A speculative arm's value cannot be reconstructed eagerly in its
        # residual cell. Leave this lift under the authored guards instead.
        _any_of(q -> haskey(speculative, q.id), repeated) && return nothing
        union!(residual_ids, (q.id for q in repeated))
        setdiff!(owned, uncached)
        residual = filter(q -> q.id in residual_ids, inner.recipes)
        frontier = filter(v -> !(canon_id(inner.graph, v.id) in bound),
            _partial_constants(inner, owned, residual))
        isempty(frontier) && return nothing
        selected = _partial_frontier_prefix(inner, prefix, frontier)
    end
    keys = Dict(q.id => haskey(speculative, q.id) ?
        (node_key..., speculative[q.id]) : (prefix_key..., q.id) for q in selected)
    (; inner, selected, residual, frontier, types, readable, keys, shared)
end

# When the residual checks a child call, it already reads the child's
# cached result through the entry marker. Rebuild both identities there
# instead of storing a second column for the exit. A typed assignment
# can convert its input, so it must keep its own result.
function _partial_cached_call_entry(inner, exit, owned, frontier_ids)
    _call_exit(exit) && exit.op === identity || return nothing
    _assigned_type(only(exit.outputs)) === Any || return nothing
    g = inner.graph
    marker = canon_id(g, only(exit.inputs).id)
    marker in owned && return nothing
    entry = get(inner.producer, marker, nothing)
    entry === nothing && return nothing
    _kernel_call_boundary(entry) && entry.cse_key[2] === :entry &&
        entry.op === identity && _assigned_type(only(entry.outputs)) === Any || return nothing
    canon_id(g, only(entry.inputs).id) in frontier_ids ? entry : nothing
end

# Everything `_partial_plate_recipe` decides before it evaluates a cell
# recipe: the split and speculated cell (`inner`, `speculative`, `readable`),
# the cell recipes run at bind time (`selected`) and their cell types, the
# values crossing the cache boundary (`frontier`), the residual cell and
# whether the whole plate result is a bind-time value. All of it follows from
# the plate and `key`, never from the bound values, so a cached bound
# preparation keeps it per key (`_plate_analysis`) and a later binding only
# evaluates `selected` on its own data. `nothing` leaves the plate alone. The
# result's `refused` extends the key's by the nodes refused here.
Base.@nospecializeinfer function _partial_plate_analysis(
        key::_PlateAnalysisKey, recipe, @nospecialize(op::_AuthoredPlateOp),
        original_excluded::Set{Int}, bound::Set{ValueId},
        bound_types::Dict{ValueId,Any})
    atomic_inputs = typeof(op).parameters[2]
    original = op.kernel.plan::Plan
    original_readable = _dict_from(Dict{Int,Any}, (r.id => source for (r, source) in
                                   zip(original.recipes, op.kernel.lowered_recipes)))
    refused = copy(key.refused)
    while true
    readable, excluded = copy(original_readable), copy(original_excluded)
    inner, literal_nodes = _partial_speculate_recipes(original, bound, excluded, readable,
        refused; selected_arms=true)
    inner = _partial_split_recipes(inner, bound, excluded, readable)
    inner = _partial_shape_recipes(inner, bound, excluded, readable,
        _partial_shape_types(inner, recipe, op, bound_types))
    inner, nested_speculative = _partial_nested_shared_recipes(inner, bound,
        bound_types, excluded, readable, refused)
    inner, speculative = _partial_speculate_recipes(inner, bound, excluded, readable,
                                                    refused)
    merge!(speculative, nested_speculative, literal_nodes)
    # What the step of a scan in the cell computes from bound data.
    inner = _partial_scan_recipes(inner, bound, refused, speculative, readable)
    have_ids = Set(canon_id(inner.graph, v.id) for v in inner.have)
    fixed = length(recipe.outputs) == 1 && _all_of(!isempty, op.axis_checks) &&
        _all_of(index -> index in atomic_inputs || index in key.inputs,
                eachindex(recipe.inputs))
    retry_speculation = false
    recomputed = Set{Int}()
    local residual, frontier, selected, cell_types, want_id
    while true
        prefix, residual, owned = _partial_split(inner, bound, excluded)
        isempty(prefix) && return nothing
        if !isempty(recomputed)
            residual_ids = union(recomputed, Set(r.id for r in residual))
            residual = filter(r -> r.id in residual_ids, inner.recipes)
            setdiff!(owned, (canon_id(inner.graph, only(r.outputs).id)
                            for r in residual))
        end
        # In a split cell keep the marker of a call with a live argument,
        # just as at the top level. A whole cached plate checks its live
        # atomic arguments once, outside the cell, instead.
        if !(fixed && isempty(residual)) && !isempty(inner.checks)
            _partial_call_marks!(inner, prefix, residual, owned)
        end
        frontier = filter(_partial_constants(inner, owned, residual)) do v
            !(canon_id(inner.graph, v.id) in have_ids)
        end
        isempty(frontier) && return nothing

        selected = _partial_frontier_prefix(inner, prefix, frontier)

        # Establish the complete eligible prefix before executing any of it.
        # Intermediates only need a concrete type: they are bind-time
        # temporaries, as they were per-evaluation ones. Only frontier values
        # cross the cache boundary. A cached array is a bind-time constant
        # shared by every later evaluation, read-only to the pure residual like
        # any top-level hoisted value or bound array.
        cell_types = copy(bound_types)
        for r in selected
            T = _partial_prefix_type(r.op,
                Any[cell_types[canon_id(inner.graph, v.id)] for v in r.inputs])
            if !isconcretetype(T)
                haskey(literal_nodes, r.id) || return nothing
                push!(refused, literal_nodes[r.id])
                retry_speculation = true
                break
            end
            cell_types[canon_id(inner.graph, only(r.outputs).id)] = T
        end
        retry_speculation && break
        # A frontier value the cache cannot hold (a view or range, or a record
        # holding one, such as a static-vector scan seed) keeps its producer in
        # the residual cell, evaluated per cell as before; the values that
        # producer reads become the frontier instead. A record is cached by
        # its leaves when it reads bound data and is not the cell's result. A
        # record built from no bound value (a named-tuple scan seed) is the
        # same in every cell and stays in the cell; a cell result keeps the
        # result rules below.
        want_id = canon_id(inner.graph, only(inner.want).id)
        derived = copy(bound)
        for r in selected
            _any_of(v -> canon_id(inner.graph, v.id) in derived, _unguarded_inputs(r)) &&
                push!(derived, canon_id(inner.graph, only(r.outputs).id))
        end
        frontier_ids = Set(canon_id(inner.graph, v.id) for v in frontier)
        uncached = Int[]
        for r in selected
            cid = canon_id(inner.graph, only(r.outputs).id)
            T = cell_types[cid]
            if cid in frontier_ids && cid != want_id
                entry = _partial_cached_call_entry(inner, r, owned, frontier_ids)
                if entry !== nothing
                    push!(uncached, entry.id, r.id)
                    continue
                end
            end
            # A written literal can feed a cached computation and still be
            # inlined in the live cell without reading a cache slot.
            if cid in frontier_ids && cid != want_id && _partial_written_literal(r) &&
                    !haskey(speculative, r.id)
                push!(uncached, r.id)
                continue
            end
            cid in frontier_ids && !_partial_plate_cacheable(T) &&
                !(haskey(nested_speculative, r.id) && _partial_nested_cacheable(T)) &&
                !(cid != want_id && cid in derived && _partial_plate_record(T)) &&
                push!(uncached, r.id)
        end
        isempty(uncached) && break
        # A speculative value that cannot cross the cache boundary must go
        # back inside its arm, not become an eager per-cell residual recipe.
        for id in uncached
            haskey(speculative, id) || continue
            push!(refused, speculative[id])
            retry_speculation = true
        end
        retry_speculation && break
        # A range or view that must stay in the cell can also be an input to
        # worthwhile bind-time work farther down the prefix. Reconstruct it
        # in the residual while retaining its bind-time use; excluding its
        # producer would make every dependent cache live again. The recipes
        # here are strict, pure cell recipes; speculative ones retried above.
        union!(recomputed, uncached)
    end
    retry_speculation && continue

    # A cell result that reads only bound data is itself a cache frontier, and
    # a residual cell would merely copy the shared cached values into the
    # plate's output. When every other input is atomic, so that bound inputs
    # alone fix the domain and its checks, the whole plate result is a
    # bind-time value and replaces the plate. Otherwise a cached array result
    # would be stored, shared, into every evaluation's output: it would alias
    # bind-time storage, and native reverse mode cannot treat constant memory
    # stored into a differentiable container statically (snag
    # native-reverse-r-79fb001d). A live non-atomic input therefore keeps the
    # authored cell, its runtime domain check and a result allocated per
    # evaluation.
    want_cached = _any_of(v -> canon_id(inner.graph, v.id) == want_id, frontier)
    whole = want_cached && isempty(residual) && fixed
    want_cached && !whole && cell_types[want_id] <: AbstractArray && return nothing
    field_reads = Set{Int}(r.id for r in selected if _shared_field_read(_unguarded_recipe(r)))
    package_calls = Set{Int}(r.id for r in selected if _shared_package_call(_unguarded_recipe(r)))
    return (; inner, speculative, readable, excluded, residual, frontier, selected,
            cell_types, want_id, whole, refused, field_reads, package_calls)
    end
end

# The value an empty bound domain caches for a cell value that every cell would
# share (a recipe over atomic bound inputs alone, such as `log(s)` of a bound
# scale), wrapped in `Some`. The original plate visits no cell and skips its
# shared work, so this recipe is never evaluated, which keeps `log` of an
# invalid scale from throwing for an arm that no lane takes. The value only
# gives the rewritten plate the operand a nonempty domain gives it, and no cell
# reads it. A bound array read whole by every cell, such as a data column that
# each cell indexes, gets an empty array of its type, and a tuple or named
# tuple gets one placeholder per field. `nothing` when `T` has no such value
# without evaluating anything; the plate is then left as it is.
_empty_domain_shared(::Type{T}) where {T} =
    T <: Number && hasmethod(zero, Tuple{Type{T}}) ? Some(zero(T)) :
    isbitstype(T) ? Some(_zeroed_bits(T)) : _empty_domain_container(T)

# A range or a tuple of zeros, the same in every process: an exported program holds the
# value as a constant, though nothing reads it.
function _zeroed_bits(::Type{T}) where {T}
    bits = Ref{T}()
    GC.@preserve bits ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t),
                            Base.unsafe_convert(Ptr{T}, bits), 0, sizeof(T))
    x = bits[]
    # No range has a step of zero: its length divides by it.
    T <: StepRange ? T(x.start, oneunit(x.step), x.start) : x
end

_empty_domain_container(::Type) = nothing
_empty_domain_container(::Type{Array{E,N}}) where {E,N} =
    Some(Array{E,N}(undef, ntuple(_ -> 0, Val(N))))
function _empty_domain_container(::Type{T}) where {T<:Tuple}
    isconcretetype(T) || return nothing
    fields = map(_empty_domain_shared, fieldtypes(T))
    any(isnothing, fields) && return nothing
    value = map(something, fields)
    value isa T ? Some(value) : nothing
end
function _empty_domain_container(::Type{NamedTuple{names,T}}) where {names,T}
    fields = _empty_domain_container(T)
    fields === nothing ? nothing : Some(NamedTuple{names}(something(fields)))
end

# A cached cell value of every cell of a plate's bound domain, in cell order.
# The loop is its own method, compiled for the batch's type: in the untyped
# pass below each cell was a dynamic `getindex` and `setindex!` with a boxed
# result, about a sixth of a simulator graph's rebinding and growing with its
# design's rows (snag per-binding-resi-990b18ab).
function _partial_cell_values!(result, batch)
    for index in CartesianIndices(axes(batch))
        result[index] = batch[index]
    end
    result
end

_partial_nested_finite(value) = true
_partial_nested_finite(value::Number) = isfinite(value)
_partial_nested_finite(value::AbstractArray) = _all_of(_partial_nested_finite, value)

# A plate's cell kernel, and the length of its callables table from its
# type. Each read of a field of an unspecialized plate operation boxes a copy
# of what it holds inline, so reading `op.kernel.callables` twice per plate
# copied the cell kernel twice and its table once on every binding.
_plate_cell_kernel(@nospecialize(op::_AuthoredPlateOp)) = getfield(op, :kernel)
_plate_cell_ops_length(@nospecialize(op::_AuthoredPlateOp)) =
    fieldcount(fieldtype(fieldtype(typeof(op), :kernel), :callables))

# The axes a plate's bound arguments broadcast to. One at a time, in input order:
# splatting them compiles `combine_axes` once per sequence of argument types, and
# a dictionary keyed by value ids gives one program another sequence per build.
function _partial_bound_axes(arguments::Vector{Any})
    shape = ()
    for argument in arguments
        shape = Base.Broadcast.broadcast_shape(axes(argument), shape)
    end
    shape
end

# Where the speculative cell node `id` goes when it fails: first to `guarded`,
# to run only in the cells its guards admit, and when it fails there too, or has
# no guards or no placeholder, to `refused`.
function _decline(analysis, id::Int, guarded::Set{Any}, refused::Set{Any})
    r = analysis.selected[findfirst(q -> q.id == id, analysis.selected)::Int]
    r.op isa _GuardedOp && !(_untyped(analysis.speculative[id]) in guarded) &&
        _speculative_placeholder(analysis.cell_types[
            canon_id(analysis.inner.graph, only(r.outputs).id)]) !== nothing ?
        guarded : refused
end

# The inner recipes of a cell's plate that read a live captured argument, added
# to those the pass leaves alone. The cell reads such a capture at its own rows
# only where the recipe's authored source shows the read (`log_k[i]`), which the
# remainder of a split expression no longer does. A number has no rows.
function _cell_capture_exclusions(g, recipe, known, inner::Plan, atomic_inputs, excluded)
    live = Set{ValueId}()
    for index in atomic_inputs
        input = recipe.inputs[index]
        haskey(known, canon_id(g, input.id)) || valtype(input) <: Number ||
            push!(live, canon_id(inner.graph, inner.have[index].id))
    end
    isempty(live) && return excluded
    excluded = copy(excluded)
    for r in inner.recipes
        _any_of(in(live), _operand_ids(inner.graph, r.inputs)) && push!(excluded, r.id)
    end
    excluded
end

# One cell of a plate (`plate_cell`), or a partition's sum of its cells
# (`plate_partition`), with the plate's data-only cell values computed at every
# position once per binding, as `_partial_plate_recipe` computes a whole
# plate's. The cell reads its own position's.
function _partial_cell_recipe(g, recipe, known, rewrites, one_object::Set{ValueId}, context)
    cell = recipe.op::_AuthoredPlateCellOp
    inputs = _tuple(recipe.inputs[k] for k in 2:length(recipe.inputs))
    plate = Recipe(recipe.id, inputs, recipe.outputs, cell.plate, recipe.cost, nothing,
                   recipe.effectful, recipe.source)
    specialized = _partial_plate_recipe(g, plate, known, cell.plate, rewrites, one_object,
                                        context; one_cell = true)
    specialized === nothing && return nothing
    r = specialized.recipe::Recipe
    op = _AuthoredPlateCellOp(r.op, cell.locality, cell.rows, cell.partitioned, cell.plan,
                              cell.plan_constant)
    (; specialized..., recipe = Recipe(r.id, (first(recipe.inputs), r.inputs...), r.outputs,
                                       op, r.cost, nothing, r.effectful, r.source))
end

# A cached plate has no cell loop left in which to check a live argument.
# Its only live inputs are atomic. The result gives the domain, including
# on a later binding of the same program with a different number of rows.
function _check_nonempty_plate(arg, result, check)
    isempty(result) || check(arg)
    nothing
end

# The broadcast of a data-only recipe does not run the cell's checks.
# Prove the bound arguments of any call it enters before evaluating even
# the first recipe of the body. An uncertain read keeps the checked cell
# (including its argument order and its empty-domain behavior).
function _partial_plate_checks(analysis, arguments, recipe, atomic)
    inner = analysis.inner
    outside = InputCheck[]
    isempty(inner.checks) && return (; outside, pending = false)
    g = inner.graph
    positions = Dict(canon_id(g, v.id) => i for (i, v) in enumerate(inner.have))
    selected = Set(canon_id(g, only(r.outputs).id) for r in analysis.selected)
    pending = false
    for c in inner.checks
        c.f isa _AuthoredCallCheck || continue
        any(v -> canon_id(g, v.id) in selected, c.f.body) || continue
        types = _call_check_types(c)
        types === nothing && return nothing
        for (i, arg) in enumerate(c.args)
            T = types[i]
            T === Any && continue
            arg isa Value || return nothing
            cid = canon_id(g, arg.id)
            if haskey(arguments, cid)
                data = arguments[cid]
                actual = positions[cid] in atomic ? typeof(data[]) :
                    _plate_contract_argument_type(typeof(data), false)
                _check_type_proven(actual, T) || return nothing
            elseif cid in selected
                _check_type_proven(analysis.cell_types[cid], T) || return nothing
            else
                pending = true
                analysis.whole || continue
                pos = get(positions, cid, nothing)
                pos in atomic || return nothing
                input = recipe.inputs[pos]
                check = _authored_argument_checks(c.f)[i]
                push!(outside, InputCheck(input.id, _check_nonempty_plate,
                                          (input, only(recipe.outputs), check)))
            end
        end
    end
    (; outside, pending)
end

# Generated inner-kernel types are data to this structural pass. Specializing
# on them recompiles the entire partial evaluator once per authored plate.
Base.@nospecializeinfer function _partial_plate_recipe(
        g, recipe, known, @nospecialize(op::_AuthoredPlateOp), rewrites,
        one_object::Set{ValueId}, context = nothing; one_cell::Bool = false)
    atomic_inputs = typeof(op).parameters[2]
    inner = _plate_cell_kernel(op).plan::Plan
    length(inner.have) == length(recipe.inputs) || return nothing
    length(inner.want) == 1 || return nothing
    _plate_cell_ops_length(op) == length(inner.recipes) || return nothing
    original_excluded = _plate_exclusions(rewrites, recipe.id, inner)
    original_excluded === nothing && return nothing
    one_cell && (original_excluded = _cell_capture_exclusions(g, recipe, known, inner,
                                                              atomic_inputs, original_excluded))

    bound = Set{ValueId}()
    arguments = Dict{ValueId,Any}()
    bound_types = Dict{ValueId,Any}()
    known_indices = Int[]
    known_types = Any[]
    bound_arguments = Any[]
    # An index loop: iterating `zip` over the plate's heterogeneous input
    # tuple allocated at every step of this untyped pass.
    for index in eachindex(inner.have)
        outer, input = recipe.inputs[index]::Value, inner.have[index]
        cid = canon_id(g, outer.id)
        haskey(known, cid) || continue
        data = known[cid]
        index in atomic_inputs || _partial_plate_input(data) || return nothing
        cid = canon_id(inner.graph, input.id)
        push!(bound, cid)
        push!(known_indices, index)
        arguments[cid] = index in atomic_inputs ? Ref(data) : data
        push!(bound_arguments, arguments[cid])
        bound_types[cid] = index in atomic_inputs || data isa Number ?
            typeof(data) : eltype(data)
        push!(known_types, bound_types[cid])
    end
    # Nullary inner recipes can form a prefix even when this plate has no
    # bound inputs. Without a bound domain, retain its per-cell execution.
    isempty(arguments) && return nothing

    # A known empty domain is rewritten as a nonempty one is, whatever
    # `branch_arms` says, so that one program's prepared type does not depend
    # on whether its data has cells (a plate over no rows, a data-bound branch
    # arm no lane takes, or an empty likelihood; user rule `0ikeidi`). It
    # evaluates nothing: its per-cell values are empty and a value shared by
    # every cell is a typed placeholder (`_empty_domain_shared`) that no cell
    # reads, as the original plate visits no cell and skips its shared work.
    # A shared value without a placeholder keeps the original plate.
    bound_axes = _partial_bound_axes(bound_arguments)
    empty_domain = _any_of(isempty, bound_axes)
    # By position: `_all_of` over the operands is compiled per operand tuple.
    # One cell of the plate (`_partial_cell_recipe`) visits one position, so an
    # exception at another one keeps the original cell.
    fixed_domain = !one_cell
    operands = recipe.inputs::Tuple
    for index in 1:length(operands)
        input = operands[index]
        if !(index in atomic_inputs || haskey(known, canon_id(g, getfield(input, :id))) ||
             _partial_plate_live_domain(valtype(input), bound_axes))
            fixed_domain = false
            break
        end
    end
    # No possible batched axis: preserve the ordinary rejection. Bound
    # scalars beside a live array (a law's shared degrees of freedom) have no
    # axis of their own: the live array gives the domain, and the cell's work
    # over the bound scalars alone is one value every cell shares. As for any
    # domain the bound axes do not fix, an exception computing it keeps the
    # original plate, which an empty live domain would leave unevaluated.
    isempty(bound_axes) && _all_of(eachindex(recipe.inputs)) do index
        index in atomic_inputs || haskey(known, canon_id(g, recipe.inputs[index].id))
    end && return nothing

    original_arguments = arguments
    # Speculative arm nodes whose evaluation threw in a cell that can reach
    # them; each attempt splits without them. The nodes in `guarded` failed
    # only so far: their guards decide in which cells they run at all.
    refused, guarded = Set{Any}(), Set{Any}()
    local analysis, live_checks
    while true
    analysis_key = _PlateAnalysisKey(recipe.id, known_indices, known_types, _field(Set{Any}, refused))
    analysis = _plate_analysis(rewrites, analysis_key, recipe, op, original_excluded,
                               bound, bound_types)
    analysis === nothing && return nothing
    # A cell whose result is data-only reads its own position of the cached
    # column. An array result would be bind-time storage in the evaluation's
    # output, so such a cell stays as it is.
    one_cell && analysis.whole && analysis.cell_types[analysis.want_id] <: AbstractArray &&
        return nothing
    live_checks = _partial_plate_checks(analysis, original_arguments, recipe, atomic_inputs)
    live_checks === nothing && return nothing
    one_cell && !isempty(live_checks.outside) && return nothing
    refused = copy(analysis.refused)
    arguments = copy(original_arguments)
    inner = analysis.inner
    current = 0
    retry_nonfinite = false
    # The cell values of shared calls (`_partial_shared_by_value`): equal
    # cells usually hold one object, so a later expression of Base's functions
    # reading them compares it by identity alone. So do the cells of a data-only
    # plate that shared its result.
    shared_ids = Set{ValueId}()
    for index in eachindex(recipe.inputs)
        index in atomic_inputs && continue
        canon_id(g, recipe.inputs[index].id) in one_object &&
            push!(shared_ids, canon_id(inner.graph, inner.have[index].id))
    end
    try
        for selected in analysis.selected
            current = selected.id
            r = _unguarded_recipe(selected)
            operation = _kept_operation(r)
            args = Tuple(_input_list(v -> arguments[canon_id(inner.graph, v.id)], r.inputs))
            share = context !== nothing && _binding_candidate(r, analysis.speculative)
            batch = Base.Broadcast.instantiate(share ?
                Base.broadcasted(_BindingCall(operation), Ref(context), args...) :
                Base.broadcasted(operation, args...))
            cid = canon_id(inner.graph, only(r.outputs).id)
            if !empty_domain && !isempty(guarded) &&
                    _untyped(get(analysis.speculative, current, nothing)) in guarded
                arguments[cid] = _guarded_cell_values(selected.op, batch,
                    Tuple(_input_list(v -> arguments[canon_id(inner.graph, v.id)], selected.inputs)),
                    analysis.cell_types[cid])
            elseif isempty(axes(batch))
                arguments[cid] = if empty_domain
                    placeholder = _empty_domain_shared(analysis.cell_types[cid])
                    placeholder === nothing && return nothing
                    Ref(something(placeholder))
                else
                    Ref(batch[CartesianIndex()])
                end
            else
                # Preserve the broadcast container and concrete element type.
                # Bool results may use packed BitArrays; bound-array
                # externalization also supports these.
                result = similar(batch, analysis.cell_types[cid])
                field_read = r.id in analysis.field_reads
                field_read && canon_id(inner.graph, only(r.inputs).id) in shared_ids &&
                    push!(shared_ids, cid)
                by_value = field_read ? nothing :
                    _partial_shared_by_value(r, args, inner.graph, shared_ids,
                                             r.id in analysis.package_calls)
                arguments[cid] = if share || by_value === nothing
                    share && push!(shared_ids, cid)
                    _partial_cell_values!(result, batch)
                else
                    push!(shared_ids, cid)
                    _shared_cell_values!(result, batch, Val(by_value))
                end
            end
            # Retain nonfinite floating-point work beneath its original
            # nested guards: lifting these values can change a finite
            # inactive-arm derivative to NaN under ordinary reverse. As for
            # a speculative evaluation that throws, this only declines the
            # new lift; it does not reject or change the authored arithmetic.
            key = empty_domain ? nothing : get(analysis.speculative, current, nothing)
            if key !== nothing && _symbol_in(first(key), (:nested_recipe, :nested_node))
                data = arguments[cid]
                if !_partial_nested_finite(data isa Ref ? data[] : data)
                    push!(_decline(analysis, current, guarded, refused), key)
                    retry_nonfinite = true
                    break
                end
            end
        end
    catch err
        err isa InterruptException && rethrow()
        # A speculative arm node runs on lanes whose arm may never be taken:
        # it stays in its arm.
        if haskey(analysis.speculative, current)
            push!(_decline(analysis, current, guarded, refused), analysis.speculative[current])
            continue
        end
        # A live input whose declaration does not fix its rank can leave the
        # plate fewer cells than the bound domain, or none (see
        # `_partial_plate_live_domain`), so this exception need not occur in
        # any evaluation of the original plate: keep that plate. Its cached
        # values would otherwise serve every cell it does visit, since they
        # vary only along bound axes. A rank-fixed domain visits exactly
        # these cells, and the exception surfaces here as before.
        # A live argument check can fail before the cached body does.
        live_checks.pending && return nothing
        fixed_domain && rethrow()
        return nothing
    end
    retry_nonfinite && continue
    break
    end
    (; excluded, residual, frontier) = analysis
    whole = analysis.whole && !one_cell

    # A whole-plate value is computed by the same plate over its bound inputs
    # alone; its unread live atomic inputs are dropped.
    keep = whole ?
        [index for (index, input) in enumerate(recipe.inputs)
         if haskey(known, canon_id(g, input.id))] :
        collect(eachindex(recipe.inputs))
    position = _dict_from(Dict{Int,Int}, (index => p for (p, index) in enumerate(keep)))
    atomic = Int[position[index] for index in atomic_inputs
                 if haskey(position, index)]
    # A record that varies across cells is cached by its leaves; one shared by
    # every cell (computed from atomic inputs alone) is an atomic value whole.
    cache_names = Symbol[]
    cache_data = Any[]
    records = Pair{Value,DataType}[]
    for v in frontier
        data = arguments[canon_id(inner.graph, v.id)]
        if data isa Ref
            push!(cache_names, v.name)
            push!(cache_data, data[])
            push!(atomic, length(keep) + length(cache_data))
        elseif _partial_held_value(analysis.speculative, inner, v, data)
            # Whether any cell takes a support check (`_partial_held_branch`).
            push!(cache_names, v.name)
            push!(cache_data, _any_of(identity, data))
            push!(atomic, length(keep) + length(cache_data))
        elseif _partial_nested_cacheable(eltype(data))
            push!(cache_names, v.name)
            push!(cache_data, data)
        else
            push!(records, v => eltype(data))
            for (name, column) in _partial_plate_leaves!(Any[], v.name, eltype(data), data)
                push!(cache_names, name)
                push!(cache_data, column)
            end
        end
    end
    # The rewritten plate and its cache values follow from the decisions
    # above, not from the cached data, so a later binding of a cached bound
    # preparation that decides alike reuses them (`_PlateRewrites`): its
    # residual then differs only in its `_BoundConstant` values.
    key = (recipe.id, copy(bound), copy(excluded), copy(refused),
           Tuple(r.id for r in residual), Tuple(cache_names),
           Tuple(keep), Tuple(atomic), whole,
           Tuple(Any[typeof(data) for data in cache_data]), Tuple(records))
    rewrite = rewrites === nothing ? nothing : _plate_rewrite(rewrites, key)
    if rewrite === nothing
        # The analysis may be kept for later bindings: extend a copy.
        readable = copy(analysis.readable)
        # The cell reads each cached record through recipes rebuilding it from
        # its leaf values, which live in a copy of the inner graph.
        cell_inputs = Value[v for v in frontier if !_any_of(r -> first(r) == v, records)]
        cell_recipes = residual
        if !isempty(records)
            leaves = Value[]
            rebuilds = Recipe[]
            fresh = _FreshIds(inner.recipes)
            ig = inner.graph
            ig = _graph_copy(ig)
            for v in frontier
                index = findfirst(r -> first(r) == v, records)
                if index === nothing
                    push!(leaves, v)
                else
                    _partial_plate_rebuild!(rebuilds, leaves, ig, v,
                                            last(records[index]), fresh)
                end
            end
            foreach(r -> readable[r.id] = r, rebuilds)
            cell_inputs, cell_recipes = leaves, vcat(rebuilds, residual)
            inner = Plan(ig, inner.have, inner.want, inner.recipes, inner.producer,
                         inner.cost, inner.candidates)
        end
        scalar_plan = _partial_subplan(inner, vcat(inner.have[keep], cell_inputs),
                                      inner.want, cell_recipes)
        kernel = _prepare(scalar_plan,
            _lower_with_ops(scalar_plan; inline_embedded = false)...)
        kernel = _prepared_kernel(kernel.f, kernel.constants, kernel.callables,
            kernel.inputs, kernel.outputs, kernel.plan, kernel.ast,
            Tuple(readable[r.id] for r in cell_recipes))
        axis_checks = Tuple(_input_list(group -> Tuple(_input_list(index -> position[index], group)),
                                        op.axis_checks))
        replacement = _authored_plate_op(kernel, Tuple(atomic), axis_checks)
        cache_values = whole ? Value[] :
            Value[value!(g, Symbol(:bound_plate_, name), typeof(data))
                  for (name, data) in zip(cache_names, cache_data)]
        rewrite = (; replacement, cache_values)
        rewrites === nothing || (rewrite = _plate_rewrite!(rewrites, key, rewrite))
    end
    (; replacement, cache_values) = rewrite
    for value in cache_values
        haskey(g.values, value.id) || (_register!(g, value); g.version += 1)
    end
    if whole
        args = (Any[known[canon_id(g, recipe.inputs[index].id)]
                    for index in keep]..., cache_data...)
        for group in replacement.axis_checks
            _plate_require_axes(Base.Broadcast.combine_axes(
                (args[p] for p in group)...))
        end
        append!(g.checks, live_checks.outside)
        return (; recipe = nothing, cache_values = Value[only(recipe.outputs)],
                cache_data = Any[replacement(args...)], key)
    end
    updated = Recipe(recipe.id, (recipe.inputs..., cache_values...),
        recipe.outputs, replacement, recipe.cost, nothing,
        recipe.effectful, recipe.source)
    (; recipe = updated, cache_values, cache_data, key)
end

# ---------------------------------------------------------------------------
# Data-bound branch partitioning of authored plates.
#
# A plate cell recipe whose right-hand side is a top-level lazy branch keeps
# its parts (`_KernelBranch`). When every port of the condition is bound data
# (a bound plate argument, or a bound-only cell value the cache pass above
# turned into one), the condition is evaluated per lane here. A pointwise
# result with two simple arithmetic arms can read the choices in lane order
# in one loop. Otherwise each arm gets its own plate over just its lanes.
# Both forms evaluate only the chosen arm (CONTRIBUTING.md).

"""
    _LaneGather()

Selects a live plate argument onto one arm's lanes: a lane-length vector is
indexed by the arm's (bound) lane indices, a singleton array is repeated over
them, and a scalar broadcasts unchanged. One bound row (`count[] == 1`) may
instead broadcast over a live array of any shape, an empty one included: every
cell then reads that row and takes its arm, so the arm that holds the row gets
the whole array and the other arm none of its rows. Native execution reads the
selected lanes through a view instead of copying the live array; tracing
backends may materialize the indexed result. Every native array branch returns
a view, so native Enzyme does not face a copy-versus-alias return split. Any
other shape cannot belong to the partitioned one-dimensional domain and is
rejected.

The plate's lane count is a bound operand `count[]`, like the lanes: the
operation holds no binding's extent, so one partitioned program serves every
binding whose lanes take the same arms (`_PartitionArms`). It is held in a
`Ref` because a rebinding finds a binding's constants by identity
(`_bound_tables`, `_rebind_table`), which a bare `Int` equal to
another table entry does not have.
"""
struct _LaneGather end
@inline (::_LaneGather)(x::Number, lanes, count::Base.RefValue{Int}) = x
@inline function (gather::_LaneGather)(x::AbstractArray, lanes,
                                       count::Base.RefValue{Int})
    n = count[]
    ndims(x) == 1 && length(x) == n && return _lane_view(x, lanes)
    if n <= 1 && ndims(x) > 0
        n == 1 || size(x, 1) <= 1 || _lane_gather_mismatch(x, n)
        return _lane_rows(x, isempty(lanes) ? lanes : collect(axes(x, 1)))
    end
    length(x) == 1 || _lane_gather_mismatch(x, n)
    _lane_view(x, ones(Int, length(lanes)))
end
# A tuple broadcasts as the vector of its entries, and a `Ref` as a scalar.
@inline (gather::_LaneGather)(x::Tuple, lanes, count::Base.RefValue{Int}) =
    gather(collect(x), lanes, count)
@inline (::_LaneGather)(x::Ref, lanes, count::Base.RefValue{Int}) = x
# Base's `view` unaliases its index vector against the parent, and native
# Enzyme compiles the `copy` of that never-taken branch through its untyped
# `memmove` override; on Julia 1.12 type analysis rejects it
# (`IllegalTypeAnalysisException`; a one-entry scan trajectory broadcast over
# guarded observations in `test_scan_capabilities.jl`).  Lane indices are
# fresh or bound `Int` vectors that nothing writes, so a native lane view needs
# no unaliasing; its bounds are still checked.  Other operands keep `view`.
@inline _lane_view(x::AbstractArray, lanes) = view(x, lanes)
@inline function _lane_view(x::Vector, lanes::Vector{Int})
    checkbounds(x, lanes)
    Base.unsafe_view(x, lanes)
end
# Base.view flattens an indexed view by materializing its old indices at the
# selected lanes. Keep the read-only parent instead: a partition of a gathered
# argument then needs no new index vector on each evaluation. The bound lane
# indices and every parent remain borrowed, just as for the dense case above.
@inline function _lane_view(x::SubArray{T,1}, lanes::Vector{Int}) where {T}
    checkbounds(x, lanes)
    Base.SubArray(x, (lanes,))
end
# The first-axis rows of an array of any rank, built as above.
@inline _lane_rows(x::AbstractVector, rows) = _lane_view(x, rows)
@inline _lane_rows(x::AbstractArray, rows) =
    Base.SubArray(x, (rows, map(Base.Slice, Base.tail(axes(x)))...))
@noinline _lane_gather_mismatch(x, n) = throw(DimensionMismatch(
    "a partitioned plate argument of size $(size(x)) does not match its $n lanes"))
# The gathered value is typed by the gather's own result (a view of an array
# argument), not by the argument's authored type: a native typed local
# (`_declare_typed_output!`) of the authored `Vector{Float64}` would convert
# the view into a copy through Base's `unalias`, whose alias-or-copy result
# native Enzyme reverse rejects for an inactive argument
# (`EnzymeRuntimeActivityError`).
function _lane_gather_type(::Type{T}) where {T}
    R = Base.promote_op(_LaneGather(), T, Vector{Int}, Base.RefValue{Int})
    R === Union{} ? Any : R
end
(::_LaneGather)(x, lanes, count) = throw(ArgumentError("a partitioned plate " *
    "argument must be a number or a lane vector, got $(typeof(x))"))
# Callable structs have no `nameof`, so without these the readable
# Generated-kernel pane would render the partition's sourceless lane recipes
# as an opaque `operation(...)` rather than the actual lane operation.
_readable_callee(::_LaneGather) = :lane_gather
_opname(::_LaneGather) = "lane_gather"

"""
    _LaneAssemble()

Reassembles arm pointwise vectors into lane order: `vcat(parts...)[order]`
(one gather, `order = invperm(vcat(arm_lanes...))`). Like `_LaneGather`'s
lanes, `order` is a bound operand rather than a field: a native gradient
receives bound arrays as inactive operands, whereas an array stored in an
operation belongs to the differentiated callable, which native Enzyme reverse
must prove read-only. It could not once a later split plate gathered the
reassembled vector (`EnzymeMutabilityException`).

The concatenation is the native kernel body's (`_native_vcat`): an arm that
reads no live value (a constant fallback such as `0.0`) yields a constant
vector, and Base's `vcat` of it beside a live arm of the same element type
can fail native Enzyme reverse (`EnzymeRuntimeActivityError`,
CONTRIBUTING.md).
"""
struct _LaneAssemble{W} end
_LaneAssemble() = _LaneAssemble{false}()
# `Vararg{Any,N}` specializes on the arm count; an unspecialized `parts...`
# left `vcat(parts...)` a run-time `Core._apply_iterate` call in every
# evaluation of a partitioned plate.
# With `branch_arms = :all` (`_LaneAssemble{true}`), one arm can hold every
# lane: its lanes are then `1:n` in order (arm lanes are sorted), so `order` is
# the identity and the concatenation is the result, and a binding whose lanes
# all take one arm pays no gather. So it is with one bound row, whose arm holds
# every cell of the live array the row broadcasts over (`_LaneGather`).
# Otherwise an arm no lane takes has no plate, so no part holds every lane.
(::_LaneAssemble{false})(order, parts::Vararg{Any,N}) where {N} =
    _native_vcat(parts...)[order]
function (::_LaneAssemble{true})(order, parts::Vararg{Any,N}) where {N}
    joined = _native_vcat(parts...)
    n = length(order)
    n <= 1 || _lane_whole_part(n, parts...) ? joined : joined[order]
end
# Emitted code too, so Julia's `any`, which every target translates.
_lane_whole_part(n, parts::Vararg{Any,N}) where {N} =
    any(part -> length(part) == n, parts)
_readable_callee(::_LaneAssemble) = :lane_assemble
_opname(::_LaneAssemble) = "lane_assemble"

# A computation on written literals that arm preparation can cache. Apply the
# same test when choosing a branch representation and when preparing its arms.
_partition_literal_work(op, source) = _shared_call_op(op) && _kernel_split_worthwhile(source)

# Whether retaining this branch would hide work on fixed values from the
# existing arm preparation. Analyze the split only; evaluate neither arm.
# Without `arithmetic`, a part of a mixed arm that is cheap to evaluate
# (`_kernel_split_worthwhile`) does not count.
function _partition_branch_has_bound_work(r::Recipe, inner::Plan, bound;
                                          arithmetic::Bool = true)
    reads = Bool[haskey(bound, canon_id(inner.graph, v.id)) for v in r.inputs]
    leaves = _partial_branch_leaves!(Any[], getfield(r.op, :f), r.source, (), length(reads))
    leaves === nothing && return true
    _any_of(leaf -> leaf.native isa _KernelSplit && leaf.native.literals !== nothing, leaves) && return true
    # The speculative split below handles mixed arms only. An entirely
    # bound arm (even a direct return of its input) also needs the existing
    # preparation path, which can cache its plate and downstream reduction.
    _any_of(leaf -> !isempty(leaf.positions) && _all_of(i -> reads[i], leaf.positions), leaves) &&
        return true
    split = _partial_speculate_recipe(r, reads, Set{Any}(); bound_guards = true)
    split === nothing && return false
    # Positions beyond the original inputs name earlier split nodes. Any
    # node that reads a bound input settles the question immediately.
    literals = falses(length(reads))
    for node in split.nodes
        _any_of(i -> get(reads, i, false), node.inputs) &&
            (arithmetic || _kernel_split_worthwhile(node.source)) && return true
        literal = _all_of(i -> literals[i], node.inputs)
        literal && _partition_literal_work(node.native, node.source) && return true
        push!(literals, literal)
    end
    false
end

# A single selected arm has the original plate's inputs and domain. Its
# operation contains only the cell program. Its own rewrite cache keeps its
# cell analyses separate from those of other arms and their parent.
function _single_partition(recipe, arm, fresh)
    plate = Recipe(fresh(), recipe.inputs, recipe.outputs, arm.op, recipe.cost,
                   nothing, false, recipe.source)
    (; expansion = Recipe[plate], rewrite = nothing, arm_rewrites = arm.rewrites,
     key = nothing, plate_rewrites = nothing)
end

# A choice saved at binding cannot follow later definitions of a user
# predicate. Check the actual callable bindings as well as Julia's effects.
function _partition_native_test(ex, mod, names::Vector{Symbol})
    ex isa Symbol && return ex in names
    ex isa Number && return _plate_guard_primitive(typeof(ex))
    Meta.isexpr(ex, :call) || return false
    callee = first(ex.args)
    _kernel_constant_callable(mod, callee) || return false
    f = _runtime_call(_metadata_callable, callee, mod, names)
    f isa Function && parentmodule(typeof(f)) in (Base, Core) || return false
    all(arg -> _partition_native_test(arg, mod, names), ex.args[2:end])
end

# Numbers written in the cell stay in its graph, without bound input slots.
# Read them here only for the predicate. They do not make arm work constant.
function _partition_literal_inputs(inner, r, ports, bound)
    args = Any[]
    for id in ports
        if haskey(bound, id)
            push!(args, bound[id])
        else
            q = get(inner.producer, id, nothing)
            q !== nothing && _partial_written_literal(q) || return nothing
            # A declared assignment may convert its literal before use.
            only(q.outputs).declaration === nothing || return nothing
            push!(args, q.source)
        end
    end
    # Prove native reads and a total, effect-free Bool before moving the
    # predicate ahead of any live inputs or earlier statements in a cell.
    all(x -> x isa Union{Vector,Number}, args) || return nothing
    types = _runtime_map(x -> _plate_guard_argument_type(typeof(x)), args)
    all(_plate_guard_primitive, types) || return nothing
    op = r.op
    cond = op.f.condition
    cond isa _KernelSource && isempty(_source_capture_names(cond)) || return nothing
    parts = _kernel_branch_parts(r.source)
    parts !== nothing && op.mod isa Module &&
        _partition_native_test(first(parts), op.mod, _recipe_source_names(r)) || return nothing
    proof = _plate_condition_effects(Tuple{typeof(cond),types...}, Base.get_world_counter())
    proof !== nothing && proof.return_type === Bool && proof.nothrow &&
        Core.Compiler.is_foldable(proof.effects) || return nothing
    args
end

# The first branch of a cell whose condition reads numbers written in the cell
# alone and that hides work on fixed values, with the arm it takes, or
# `nothing`. Such a branch takes the same arm in every cell of every binding,
# so the choice needs neither bound data nor the plate's domain.
# `_partition_literal_inputs` proves that the test reads the numbers as Julia
# does, cannot throw and has no effect. A written number is as fixed as bound
# data here: a law's normalizer over written parameters is work to prepare.
# Arithmetic is not: without more to gain the cell keeps its branch, which
# Julia folds, and with it the conditions inside the arm, each of which would
# otherwise become a loop of its own where it reads shared values.
function _partition_written_branch(inner::Plan, bound)
    for r in inner.recipes
        r.op isa _KernelSourceOp && getfield(r.op, :f) isa _KernelBranch || continue
        condition = getfield(r.op, :f).condition
        CI = (typeof(getfield(r.op, :f))::DataType).parameters[1]
        ports = ValueId[canon_id(inner.graph, r.inputs[i].id) for i in CI]
        args = _partition_literal_inputs(inner, r, ports, Dict{ValueId,Any}())
        args === nothing && continue
        fixed = copy(bound)
        for v in r.inputs
            id = canon_id(inner.graph, v.id)
            q = get(inner.producer, id, nothing)
            q !== nothing && _partial_written_literal(q) && (fixed[id] = q.source)
        end
        _partition_branch_has_bound_work(r, inner, fixed; arithmetic = false) || continue
        return r, condition(args...)::Bool ? :then : :else
    end
    nothing
end

# For a returned vector, gathering the inputs, making both arm vectors and
# restoring lane order can cost more than the cell. Keep a single lazy branch
# over the choices already made at binding. Limit this to one arithmetic
# branch over dense numeric columns with one concrete result type. Other
# arms can expose shared work, change the result type on concatenation or
# benefit from running an expensive call in a branch-free loop.
function _partition_pointwise_mask(g, recipe, inner, r, bound)
    length(inner.recipes) == 1 && isempty(inner.checks) || return nothing
    isempty(typeof(recipe.op).parameters[2]) || return nothing
    types = Dict{ValueId,Any}()
    for (input, outer) in zip(inner.have, recipe.inputs)
        id = canon_id(inner.graph, input.id)
        T = haskey(bound, id) ? typeof(bound[id]) : valtype(outer)
        T <: Vector && isconcretetype(T) && _plate_guard_primitive(eltype(T)) || return nothing
        types[id] = eltype(T)
    end
    parts = _kernel_branch_parts(r.source)
    parts === nothing && return nothing
    names = _recipe_source_names(r)
    for arm in Base.tail(parts)
        _kernel_split_worthwhile(arm) && return nothing
        _partition_native_test(_kernel_branch_unwrap(arm), r.op.mod, names) || return nothing
    end
    ids = _operand_ids(inner.graph, r.inputs)
    reads = Bool[haskey(bound, id) for id in ids]
    for positions in typeof(r.op.f).parameters[2:3]
        all(i -> reads[i], positions) && return nothing
    end
    _plate_guard_primitive(_partial_prefix_type(r.op, Any[types[id] for id in ids])) ||
        return nothing
    # The usual held-condition rewrite keeps the arms and their source
    # together. If it also finds work in an arm, let partitioning cache it.
    if first(parts) isa Symbol
        _partition_branch_has_bound_work(r, inner, bound) && return nothing
        return (; plate = recipe.op, mask = nothing)
    end
    split = _partial_speculate_recipe(r, reads, Set{Any}(); hold = true, condition_only = true)
    split === nothing && return nothing
    length(split.nodes) == 1 && only(split.nodes).key == (r.id, (), :condition) || return nothing
    graph = _graph_copy(inner.graph)
    flag = value!(graph, :plate_choice, Bool)
    cell = Recipe(r.id, (r.inputs..., flag), r.outputs, split.op, r.cost, nothing, false, split.source)
    plan = _partial_subplan(graph, Value[inner.have; flag], inner.want, Recipe[cell])
    kernel = _prepare(plan, _lower_with_ops(plan; inline_embedded = false)...)
    plate = _authored_plate_op(kernel, (), recipe.op.axis_checks)
    (; plate, mask = value!(g, :plate_choices, Vector{Bool}))
end

_partition_plate_recipe(g, recipe, known, op, pending, want, fresh, lane_lengths, rewrites) = nothing
# Branch partitioning likewise consumes the operation metadata dynamically;
# its residual operation still retains the precise generated kernel type.
Base.@nospecializeinfer function _partition_plate_recipe(
        g, recipe, known, @nospecialize(op::_AuthoredPlateOp),
        pending::Vector{Recipe}, want, fresh, lane_lengths::Dict{ValueId,Int}, rewrites)
    atomic_inputs = typeof(op).parameters[2]
    inner = _plate_cell_kernel(op).plan::Plan
    length(inner.have) == length(recipe.inputs) || return nothing
    all_arms = _all_branch_arms()
    length(inner.want) == 1 || return nothing
    _plate_cell_ops_length(op) == length(inner.recipes) || return nothing
    length(recipe.outputs) == 1 || return nothing
    for r in inner.recipes
        r.effectful && return nothing
        length(r.outputs) == 1 || return nothing
        r.op isa Union{_AuthoredPlateOp,_AuthoredScanOp} && return nothing
        _embedded_kernel(r.op) === nothing || return nothing
    end

    # Bound plate arguments by inner port, and the one-dimensional lane count
    # they fix. Live arguments are gathered at run time (`_LaneGather`).
    bound = Dict{ValueId,Any}()
    n = nothing
    singleton_axis = false
    unknown_axis = false
    # The lane count of live arguments an enclosing partition gathered onto
    # this arm plate's lanes (`lane_lengths`).
    gathered = nothing
    for (index, (outer, input)) in enumerate(zip(recipe.inputs, inner.have))
        cid = canon_id(g, outer.id)
        if !haskey(known, cid)
            k = index in atomic_inputs || !all_arms ? nothing :
                get(lane_lengths, cid, nothing)
            if k === nothing
                index in atomic_inputs || valtype(outer) <: Number ||
                    (unknown_axis = true)
            else
                gathered === nothing || gathered == k || return nothing
                gathered = k
            end
            continue
        end
        data = known[cid]
        if !(index in atomic_inputs) && data isa AbstractArray
            ndims(data) == 1 || return nothing
            singleton_axis |= length(data) == 1
            if length(data) != 1
                n === nothing && (n = length(data))
                length(data) == n || return nothing
            end
        elseif !(index in atomic_inputs) && !(data isa Number)
            return nothing
        end
        bound[canon_id(inner.graph, input.id)] =
            index in atomic_inputs ? Ref(data) : data
    end
    # An arm plate's live lane arguments have its lane count, so they fix its
    # domain whatever that count is: a nested branch in an arm of one lane is
    # split as in an arm of several or of none.
    if gathered !== nothing && !unknown_axis
        n === nothing && (n = gathered)
        n == gathered || return nothing
    end
    # A bound singleton is the complete domain when every other live
    # operand is shared/scalar. Beside a live array it may broadcast to any
    # number of cells, but they all read the one bound row, so they take one
    # arm. With `branch_arms = :all` such a plate is split as for more rows, and
    # the row's arm gets the whole live array (`_LaneGather`), so one row
    # prepares the program of any other row count (snag
    # `one-row-all-arms-01d1cf17`). With `:taken` the plate stays whole.
    n === nothing && singleton_axis && (all_arms || !unknown_axis) && (n = 1)
    # A live array beside one bound row can be empty, so no cell may ever
    # evaluate the condition.
    maybe_empty = n == 1 && (unknown_axis || gathered !== nothing)
    # A branch on written numbers goes first: its arm follows from the cell
    # alone, for a domain the bound data do not fix too.
    written = _partition_written_branch(inner, bound)
    written === nothing && n === nothing && return nothing

    # The branch recipes whose condition reads bound data only, in cell order;
    # the first is partitioned.
    targets = Tuple{Recipe,Vector{ValueId}}[]
    candidate = nothing
    for r in (written === nothing ? inner.recipes : ())
        r.op isa _KernelSourceOp && getfield(r.op, :f) isa _KernelBranch || continue
        CI = (typeof(getfield(r.op, :f))::DataType).parameters[1]
        ports = _vector(i -> canon_id(inner.graph, r.inputs[i].id), ValueId, CI)
        if _all_of(cid -> haskey(bound, cid), ports)
            push!(targets, (r, ports))
        elseif !all_arms && n > 0 && candidate === nothing &&
                _any_of(cid -> get(bound, cid, nothing) isa AbstractArray, ports)
            candidate = (r, ports)
        end
    end
    # Existing partitions take priority. In :all mode the program must
    # stay independent of whether the current binding takes both arms.
    literal = written === nothing && isempty(targets)
    literal && candidate === nothing && return nothing
    branch_recipe, cond_ports = written !== nothing ? (first(written), ValueId[]) :
        literal ? candidate : first(targets)
    native = getfield(branch_recipe.op, :f)
    # Every arm becomes a plate, also one that no lane takes, and a domain of
    # no lanes splits into two such plates without evaluating its condition:
    # the prepared program follows the cell, not which arms this binding's
    # lanes take, so another binding of the same program keeps its type. An
    # arm with no lanes runs no cell; its plate skips its shared work, and its
    # work over bound values evaluates nothing (`_partial_plate_recipe`).
    #
    # With `branch_arms = :taken`, a domain of no lanes keeps a branch its lanes
    # would decide. Eligible shared conditions stay above the loop in either mode.
    lane_condition = literal || _any_of(cid -> bound[cid] isa AbstractArray, cond_ports)
    # A shared predicate needs no lane partition when its bound-only work
    # is already outside the arms. Keep that predicate as runtime data: the
    # shared-branch lowering chooses one loop before visiting any cells.
    # Preserve the existing arm preparation where it exposes a bound prefix;
    # otherwise retaining the branch would move that work into every call.
    written === nothing && !lane_condition &&
        !_partition_branch_has_bound_work(branch_recipe, inner, bound) && return nothing
    n == 0 && lane_condition && !all_arms && return nothing
    # An arm plate keeps every other recipe of the cell, so a second branch
    # the lanes decide splits each arm plate again. With `branch_arms = :all`
    # an arm no lane takes is kept too, so k such sibling branches gave 2^k
    # plates whatever the data (snag `one-compiled-nat-bd7c7031`: a law with a
    # few dozen flag branches never finished preparing). One plate keeps them
    # all as conditionals its loop decides per lane, which grows with the
    # branches, not their combinations; a lone branch with its nested arms is
    # still partitioned, one plate per leaf arm.
    all_arms && lane_condition &&
        count(t -> any(cid -> bound[cid] isa AbstractArray, last(t)), targets) > 1 &&
        return nothing
    pred = nothing
    arms = if written !== nothing
        # The single arm keeps the plate's arguments; it needs no lane indices.
        [(last(written), Base.OneTo(0))]
    elseif literal
        args = _partition_literal_inputs(inner, branch_recipe, cond_ports, bound)
        args === nothing && return nothing
        pred = broadcast(native.condition, args...)
        pred isa AbstractVector{Bool} && length(pred) == n || return nothing
        # Splitting mixed lanes could change which live arm throws first.
        # A uniform branch keeps the original lane order and needs no gather.
        side = first(pred)
        _all_of(==(side), pred) || return nothing
        [(side ? :then : :else, Base.OneTo(n))]
    elseif n == 0 && lane_condition
        [(:then, Int[]), (:else, Int[])]
    else
        pred = try
            broadcast(native.condition, (bound[cid] for cid in cond_ports)...)
        catch err
            (n == 0 || maybe_empty) && !(err isa InterruptException) || rethrow()
            return nothing
        end
        if pred isa Bool
            # A lane-invariant condition selects its arm statically.
            pred ? [(:then, collect(1:n))] : [(:else, collect(1:n))]
        else
            pred isa AbstractVector{Bool} && length(pred) == n || return nothing
            # With `branch_arms = :taken`, only an arm some lane takes is a plate.
            taken = [(:then, _positions_of(identity, pred)), (:else, _positions_of(!, pred))]
            all_arms ? taken : filter(arm -> !isempty(last(arm)), taken)
        end
    end

    # Known lane values: bound lane-length vectors and live arguments declared
    # as arrays, plus every cell value computed from one. The arm's recipes
    # keep their actual dependencies: the plate's arguments retain its domain
    # even when the arm reads only shared values. Its loop repeats that shared
    # result per lane and skips all cell work when the domain is empty.
    lane_values = Set{ValueId}()
    for (index, (outer, input)) in enumerate(zip(recipe.inputs, inner.have))
        index in atomic_inputs && continue
        cid = canon_id(inner.graph, input.id)
        if haskey(bound, cid)
            bound[cid] isa AbstractArray && length(bound[cid]) == n || continue
        else
            valtype(outer) <: AbstractArray || continue
        end
        push!(lane_values, cid)
    end
    # Arm construction below depends on the selected branch, which roots are
    # bound, and which roots vary by lane. Decide the condition anew, then
    # reuse the arm programs only when those structural decisions match.
    single = length(arms) == 1
    sides = Tuple(first(arm) for arm in arms)
    pointwise = only(recipe.outputs)
    # How the arms of several combine: a sole `sum(pointwise)` consumer becomes
    # a sum of per-arm sums (each fuses into its arm's loop); otherwise the
    # pointwise vector is reassembled in lane order.
    total, summed = if single
        nothing, false
    else
        pid = canon_id(g, pointwise.id)
        consumers = [r for r in pending
                     if _any_of(inp -> canon_id(g, inp.id) == pid, r.inputs)]
        sole = _partition_sum_consumer(consumers, recipe)
        sole, sole !== nothing && length(consumers) == 1 &&
            !_any_of(w -> canon_id(g, w.id) == pid, want)
    end
    # A consumer can gain from keeping the arms separate (in particular
    # sums, whose order we preserve). Only consider an output on its own.
    direct = !single && lane_condition && isempty(consumers)
    # A single-arm partition embeds no gathered data, lane indices or length.
    # A multi-arm partition embeds them only as bound constants (each arm's
    # lanes, the bound arguments gathered onto them, the lane order and the
    # plate's lane count), so another binding whose lanes take the same arms,
    # and whose bound arguments have the same types, has the same plan up to
    # those constants: it reuses the arm programs and the values they read
    # (`_PartitionArms`), and the template key records them (snag
    # rkppl-prepare-sa-d2494734: a bounded parameter vector with finite and
    # infinite bounds prepared its whole sampler again on every binding).
    key = if rewrites === nothing
        nothing
    else
        classes = map(inner.have) do v
            id = canon_id(inner.graph, v.id)
            (haskey(bound, id), id in lane_values)
        end
        single ?
            (:partition_arm, recipe.id, _SameObject{Any}(op), recipe.inputs,
             branch_recipe.id, only(sides), classes) :
            (:partition_arms, recipe.id, _SameObject{Any}(op), recipe.inputs,
             branch_recipe.id, sides, classes,
             Tuple(Any[_partition_bound_type(known, g, v) for v in recipe.inputs]),
             summed ? total.id : nothing, all_arms, direct)
    end
    memo = key === nothing ? nothing : _plate_rewrite(rewrites, key)
    if direct
        if memo === nothing
            masked = _partition_pointwise_mask(g, recipe, inner, branch_recipe, bound)
            if masked !== nothing
                memo = key === nothing ? masked : _plate_rewrite!(rewrites, key, masked)
            end
        end
        if memo isa NamedTuple
            mask = memo.mask
            mask === nothing && return nothing
            haskey(g.values, mask.id) || (_register!(g, mask); g.version += 1)
            choices = n == 0 ? Bool[] : Vector{Bool}(pred)
            known[canon_id(g, mask.id)] = choices
            constant = Recipe(fresh(), (), (mask,), _BoundConstant(choices), 0.0, nothing, false)
            plate = Recipe(recipe.id, (recipe.inputs..., mask), recipe.outputs, memo.plate,
                           recipe.cost, nothing, false, recipe.source)
            return (; pointwise = (constant, plate), key)
        end
    end
    if memo === nothing
        plates = _partition_arm_plates(inner, op, atomic_inputs, recipe, branch_recipe,
                                       bound, lane_values, sides)
        memo = if single
            arm = (; op = only(plates), rewrites = key === nothing ? nothing : _PlateRewrites())
            key === nothing ? arm : _plate_rewrite!(rewrites, key, arm)
        else
            arms_memo = _PartitionArms(Dict{Symbol,Any}(side => (; op = plate,
                                           rewrites = key === nothing ? nothing : _PlateRewrites())
                                       for (side, plate) in zip(sides, plates)),
                                       Dict{Any,Value}(), ReentrantLock())
            key === nothing ? arms_memo : _plate_rewrite!(rewrites, key, arms_memo)
        end
    end
    single && return _single_partition(recipe, memo, fresh)
    memo = memo::_PartitionArms
    # A memo built without a key is this binding's alone.
    kept = key === nothing ? nothing : memo

    expansion = Recipe[]
    arm_outputs = Value[]
    lanes_value = Dict{Symbol,Value}()
    count_value = Ref{Union{Nothing,Value}}(nothing)
    for (side, lanes) in arms
        arm = memo.arms[side]
        # The arm's plate arguments: shared/scalar arguments pass unchanged,
        # bound lane vectors are gathered now, live ones at run time.
        arguments = Value[]
        for (index, outer) in enumerate(recipe.inputs)
            cid = canon_id(g, outer.id)
            if index in atomic_inputs
                push!(arguments, outer)
            elseif haskey(known, cid)
                data = known[cid]
                if data isa AbstractArray && length(data) == n
                    gathered = data[lanes]
                    v = _partition_value!(g, kept, (:bound, side, index),
                                          Symbol(:lane_, side, :_, outer.name),
                                          typeof(gathered))
                    push!(expansion, Recipe(fresh(), (), (v,),
                        _BoundConstant(gathered), 0.0, nothing, false))
                    known[canon_id(g, v.id)] = gathered
                    push!(arguments, v)
                else
                    push!(arguments, outer)
                end
            else
                idx = get!(lanes_value, side::Symbol) do
                    v = _partition_value!(g, kept, (:lanes, side),
                                          Symbol(:plate_lanes_, side), Vector{Int})
                    push!(expansion, Recipe(fresh(), (), (v,),
                        _BoundConstant(lanes), 0.0, nothing, false))
                    known[canon_id(g, v.id)] = lanes
                    v
                end
                if count_value[] === nothing
                    c = _partition_value!(g, kept, :count, :plate_lane_count,
                                          Base.RefValue{Int})
                    count = Ref(n)
                    push!(expansion, Recipe(fresh(), (), (c,),
                        _BoundConstant(count), 0.0, nothing, false))
                    known[canon_id(g, c.id)] = count
                    count_value[] = c
                end
                v = _partition_value!(g, kept, (:live, side, index),
                                      Symbol(:lane_, side, :_, outer.name),
                                      _lane_gather_type(valtype(outer)))
                lane_lengths[canon_id(g, v.id)] = length(lanes)
                push!(expansion, Recipe(fresh(), (outer, idx, count_value[]::Value), (v,),
                    _LaneGather(), 0.0, nothing, false))
                push!(arguments, v)
            end
        end
        output = _partition_value!(g, kept, (:output, side),
                                   Symbol(pointwise.name, :_, side), valtype(pointwise))
        push!(expansion, Recipe(fresh(), Tuple(arguments), (output,), arm.op,
            recipe.cost, nothing, false, recipe.source))
        push!(arm_outputs, output)
    end

    # Each arm plate is examined again with its own cell cache.
    plate_rewrites = kept === nothing ? nothing :
        IdDict{Any,Any}(arm.op => arm.rewrites for arm in values(memo.arms))
    if summed
        totals = Value[]
        for (side, output) in zip(sides, arm_outputs)
            t = _partition_value!(g, kept, (:total, side), Symbol(output.name, :_total),
                                  valtype(only(total.outputs)))
            push!(expansion, Recipe(fresh(), (output,), (t,), sum, 0.0, nothing,
                false, Expr(:call, :sum, output.name)))
            push!(totals, t)
        end
        combined = Recipe(total.id, Tuple(totals), total.outputs, +, 0.0,
            nothing, false, Expr(:call, :+, (t.name for t in totals)...))
        return (; expansion, rewrite = total.id => combined, arm_rewrites = nothing,
                key = kept, plate_rewrites)
    end
    order = invperm(reduce(vcat, (last(arm) for arm in arms)))
    order_value = _partition_value!(g, kept, :order, :plate_lane_order, Vector{Int})
    push!(expansion, Recipe(fresh(), (), (order_value,), _BoundConstant(order),
        0.0, nothing, false))
    known[canon_id(g, order_value.id)] = order
    push!(expansion, Recipe(fresh(), (order_value, arm_outputs...), (pointwise,),
        _LaneAssemble{all_arms}(), 0.0, nothing, false))
    (; expansion, rewrite = nothing, arm_rewrites = nothing, key = kept, plate_rewrites)
end

# A multi-arm partition's arm plates (`op`, with the cell cache `rewrites` each
# is examined with next) and the values its expansion introduces, kept per
# partition key in the cached entry's plate rewrites. They hold no binding's
# lanes or data: those enter as bound constants.
struct _PartitionArms
    arms::Dict{Symbol,Any}
    values::Dict{Any,Value}
    lock::ReentrantLock
end

# A value of a partition's expansion: the kept one of `key` when the partition
# is kept, registered in this binding's graph copy, else a fresh one.
function _partition_value!(g::Graph, ::Nothing, @nospecialize(key), name::Symbol,
                           ::Type{T}) where {T}
    value!(g, name, T)
end
function _partition_value!(g::Graph, memo::_PartitionArms, @nospecialize(key),
                           name::Symbol, ::Type{T}) where {T}
    v = @lock memo.lock get!(() -> Value{T}(_next_value_id(), name, nothing),
                            memo.values, _untyped(key))
    haskey(g.values, v.id) || (_register!(g, v); g.version += 1)
    v
end

# A plate argument's bound type, or `nothing` for a live one: the gathered
# constants' types follow from it.
function _partition_bound_type(known, g::Graph, v::Value)
    cid = canon_id(g, v.id)
    haskey(known, cid) ? typeof(known[cid]) : nothing
end

# The plate of each arm in `sides`: the cell with its branch recipe running
# that arm alone (a nested branch arm stays a `_KernelBranch` and partitions
# again). They follow from the cell, the branch and which roots are bound or
# vary by lane, never from a binding's lanes or values.
Base.@nospecializeinfer function _partition_arm_plates(
        inner::Plan, @nospecialize(op::_AuthoredPlateOp), atomic_inputs,
        recipe::Recipe, branch_recipe::Recipe, bound::Dict{ValueId,Any},
        lane_values::Set{ValueId}, sides)
    lane_values = copy(lane_values)
    for r in inner.recipes
        any(v -> canon_id(inner.graph, v.id) in lane_values, r.inputs) &&
            push!(lane_values, canon_id(inner.graph, only(r.outputs).id))
    end
    native = getfield(branch_recipe.op, :f)
    token = kernel_sourceop_token(branch_recipe.op)
    form = kernel_sourceop_form(branch_recipe.op)
    # An arm with its own graph that holds work over shared plate arguments or
    # bound values runs as that graph's recipes, as the native shared-condition
    # lowering runs it (`_plate_shared_branch`), so that work runs once, above
    # the lane loop or at preparation, instead of inside an opaque per-lane arm
    # call. A value that reads bound data alone is as good as shared to the
    # arm's graph: it does not change between calls.
    branch_index = findfirst(r -> r === branch_recipe, inner.recipes)
    names = _recipe_source_names(branch_recipe)
    root_positions = Dict(canon_id(inner.graph, v.id) => position
                          for (position, v) in enumerate(inner.have))
    dependencies = _plate_dependencies(inner, Set(keys(root_positions))).values
    _, shared = _plate_branch_source_inputs(inner, branch_recipe, atomic_inputs,
        recipe.inputs, dependencies, root_positions)
    bound_roots = intersect(Set(keys(root_positions)), keys(bound))
    for (name, v) in zip(names, branch_recipe.inputs)
        issubset(get(dependencies, canon_id(inner.graph, v.id), Set{ValueId}()),
                 bound_roots) && push!(shared, name)
    end
    graphs = _plate_branch_source_graphs(branch_recipe, names, shared)
    lane_roots = intersect(lane_values, keys(root_positions))
    shared_roots = setdiff(Set(keys(root_positions)), lane_roots)
    cell_ids = Set(r.id for r in inner.recipes)
    readable = _dict_from(Dict{Int,Any}, (r.id => source for (r, source) in
                          zip(inner.recipes, op.kernel.lowered_recipes)))
    map(sides) do side
        # The arm's scalar body: the branch recipe runs only this arm.
        positions = typeof(native).parameters[side === :then ? 2 : 3]
        arm_f = getfield(native, side === :then ? :then_arm : :else_arm)
        arm_inputs = Value[branch_recipe.inputs[i] for i in positions]
        spliced = getfield(graphs, side === :then ? :then_spec : :else_spec) === nothing ?
            nothing : _plate_branch_arm_kernel(inner, branch_index, side, graphs, names)
        spliced === nothing ||
            _partition_arm_hoists(spliced.plan, cell_ids, lane_roots, shared_roots,
                                  bound_roots) ||
            (spliced = nothing)
        kernel = if spliced === nothing
            arm_op = _KernelSourceOp(Val(Symbol(token, :_, side)), Val(form), arm_f,
                                     nothing, nothing,
                                     _kernel_endpoint_source_module(branch_recipe.op))
            # The arm recipe's source is its own arm, which a nested branch arm
            # partitions again and a split arm decomposes.
            branch_parts = branch_recipe.source isa Expr ?
                _kernel_branch_parts(branch_recipe.source) : nothing
            arm_source = branch_parts === nothing ? branch_recipe.source :
                branch_parts[side === :then ? 2 : 3]
            replaced = Recipe(branch_recipe.id, _tuple(arm_inputs),
                branch_recipe.outputs, arm_op, branch_recipe.cost, nothing,
                branch_recipe.effectful, arm_source)
            arm_recipes = Recipe[r === branch_recipe ? replaced : r
                                 for r in inner.recipes]
            arm_plan = _partial_subplan(inner, inner.have, inner.want, arm_recipes)
            prepared = _prepare(arm_plan,
                _lower_with_ops(arm_plan; inline_embedded = false)...)
            _prepared_kernel(prepared.f, prepared.constants, prepared.callables,
                prepared.inputs, prepared.outputs, prepared.plan, prepared.ast,
                _tuple(r === replaced ? replaced : readable[r.id] for r in arm_recipes))
        else
            prepared = _prepare(spliced.plan,
                _lower_with_ops(spliced.plan; inline_embedded = false)...)
            _prepared_kernel(prepared.f, prepared.constants, prepared.callables,
                prepared.inputs, prepared.outputs, prepared.plan, prepared.ast,
                _tuple(get(readable, r.id, source) for (r, source) in
                      zip(prepared.plan.recipes, prepared.lowered_recipes)))
        end
        _authored_plate_op(kernel, atomic_inputs, op.axis_checks)
    end
end

# Whether a spliced arm runs less per lane than its closure: one of its recipes
# reads a shared value and no lane value, so it runs once (above the lane loop,
# or at preparation when the value is bound); reads bound values alone, so
# preparation caches it per lane; or computes from literals what the compiler
# does not fold, such as a log normalizer's `logbeta`. Base's functions over the
# closure's literals, such as `log(0.2)`, do fold, so an arm with no other such
# work keeps its closure, whose constants stay compile-time literals inside each
# lane's call; splicing those slowed a two-component mixture cell by 8%.
function _partition_arm_hoists(variant::Plan, cell_ids, lane_roots, shared_roots,
                               bound_roots)
    roots = _plate_dependencies(variant, union(lane_roots, shared_roots)).recipes
    any(eachindex(variant.recipes)) do i
        q = variant.recipes[i]
        q.id in cell_ids && return false
        isempty(roots[i]) ? _partition_literal_work(q.op, q.source) :
            isdisjoint(roots[i], lane_roots) || issubset(roots[i], bound_roots)
    end
end

# These consumers merge arm partials by + or multiply a repeated cell by
# its count. A log-sum-exp needs a different operation for both steps, and
# cells that their typed local converts are read from its array.
function _partition_sum_consumer(consumers, plate)
    length(consumers) == 1 && !_plate_output_converts(valtype, plate) || return nothing
    r = only(consumers)
    length(r.outputs) == 1 && _plain_sum_recipe(r) ? r : nothing
end

# The specialized plan and its signature: `()` when the pass left `p` alone,
# the keys of its plate rewrites when it only rewrote plates through
# `rewrites` (every later binding with the same signature then has the same
# plan up to its `_BoundConstant` values), and `nothing` otherwise.
function _partial_inner_plates(p::Plan, known, rewrites, one_object::Set{ValueId},
                               context = nothing)
    any(r -> r.op isa Union{_AuthoredPlateOp,_AuthoredPlateCellOp,_LSPendingStatistics,_LSRegion} ||
            _grouped_sum_choice(r), p.recipes) || return p, ()
    # A shallow structural copy preserves public Value identities and recipe
    # operations. Only its value registry is extended; no shared graph changes.
    g = p.graph
    copied = _graph_copy(g)
    known = Dict{ValueId,Any}(known)
    recipes = Recipe[]
    fresh = _FreshIds(p.recipes)
    changed = false
    whole = false
    signature = Any[]
    keyed = rewrites !== nothing
    # The lane count of each live argument a partition gathers onto an arm.
    lane_lengths = Dict{ValueId,Int}()
    # A worklist: an arm plate emitted by the branch partition is examined
    # again (a nested arm or a further branch in its cell), and a rewritten
    # `sum` consumer replaces the original later in the queue.
    weighted = any(_grouped_sum_choice, p.recipes) ? Set{ValueId}() : nothing
    wanted = _wanted_and_checked(p)
    pending = copy(p.recipes)
    next_rewrites = rewrites
    # The cell cache of each arm plate a kept multi-arm partition emitted, by
    # its operation (`_PartitionArms`).
    arm_rewrites = IdDict{Any,Any}()
    # The open statistics marker (`_LSPendingStatistics`,
    # weighted_least_squares.jl), if any, and the signature's length when it
    # opened. The marker is found again by identity: grouping a plate deletes
    # recipes in front of it.
    marker::Union{Nothing,Recipe} = nothing
    marker_signature = 0
    while !isempty(pending)
        r = popfirst!(pending)
        if _grouped_sum_choice(r)
            chosen = _select_grouped_sum!(p, copied, recipes, pending, r, weighted)
            push!(signature, (:grouped_sum, r.id, chosen))
            changed = true
            continue
        end
        # A statistics region keeps its authored plates in an arm of its own,
        # where the worklist does not reach them. They are prepared here as
        # the same plates are outside a region, for every binding alike: the
        # region is one program whether its statistics are usable or not.
        if r.op isa _LSRegion
            prepared = _ls_region_prepared(copied, r, known, keyed ? rewrites : nothing,
                                           one_object)
            if prepared !== nothing
                changed = true
                push!(signature, prepared.key)
                for (value, data) in _zip(prepared.cache_values, prepared.cache_data)
                    push!(recipes, Recipe(fresh(), (), (value,), _BoundConstant(data),
                                          0.0, nothing, false))
                    known[canon_id(copied, value.id)] = data
                end
                r = prepared.recipe
            end
        end
        # Both passes below leave every other recipe as it is. Testing here
        # spares a dynamic call per recipe of the residual and binding.
        if !(r.op isa _AuthoredPlateOp)
            if r.op isa _LSPendingStatistics
                marker === nothing || _ls_pending_settle!(copied, p, recipes, pending, known,
                    signature, marker, marker_signature, nothing, fresh, false)
                push!(recipes, r)
                marker, marker_signature = r, length(signature)
                changed = true
                continue
            end
            if r.op isa _AuthoredPlateCellOp
                specialized = _partial_cell_recipe(copied, r, known, keyed ? rewrites : nothing,
                                                   one_object, context)
                if specialized !== nothing
                    changed = true
                    push!(signature, specialized.key)
                    for (value, data) in _zip(specialized.cache_values, specialized.cache_data)
                        push!(recipes, Recipe(fresh(), (), (value,), _BoundConstant(data),
                                              0.0, nothing, false))
                        known[canon_id(copied, value.id)] = data
                    end
                    r = specialized.recipe
                end
            end
            push!(recipes, r)
            marker === nothing && continue
            if _ls_pending_closes(copied, marker, r)
                _ls_pending_settle!(copied, p, recipes, pending, known, signature,
                    marker, marker_signature, keyed ? rewrites : nothing, fresh, true)
                marker = nothing
            end
            continue
        end
        # A single arm is next in the worklist and has its own cell cache, as
        # has each plate of a kept multi-arm partition.
        cell_rewrites = get(arm_rewrites, r.op, next_rewrites)
        next_rewrites = keyed ? rewrites : nothing
        specialized = _partial_plate_recipe(copied, r, known, r.op, cell_rewrites, one_object,
                                             context)
        specialized === nothing && (specialized = _nested_group_bound_only(copied, r, known, cell_rewrites))
        if specialized !== nothing
            changed = true
            push!(signature, specialized.key)
            # A summed plate nested in the cell runs once per distinct row of
            # its caches (`nested_duplicate_cells.jl`).
            if specialized.recipe !== nothing && !haskey(specialized, :directly_grouped)
                nested = _nested_cell_group_recipe(copied, specialized.recipe, known,
                    specialized.cache_values, specialized.cache_data,
                    cell_rewrites)
                if nested !== nothing
                    push!(signature, nested.key)
                    specialized = (; specialized..., recipe = nested.recipe,
                                   cache_values = nested.cache_values,
                                   cache_data = nested.cache_data)
                end
            end
            for (value, data) in _zip(specialized.cache_values, specialized.cache_data)
                push!(recipes, Recipe(fresh(), (), (value,), _BoundConstant(data),
                                      0.0, nothing, false))
                known[canon_id(copied, value.id)] = data
            end
            # A whole-plate value replaces its plate.
            specialized.recipe === nothing && (whole = true; continue)
            r = specialized.recipe
        end
        partitioned = _partition_plate_recipe(copied, r, known, r.op, pending,
                                              wanted, fresh, lane_lengths, cell_rewrites)
        if partitioned === nothing
            # A summed plate whose rows repeat runs once per distinct row,
            # weighted by its row count (`duplicate_cells.jl`).
            grouped = _cell_group_recipe(copied, p.have, r, known, r.op, recipes,
                pending, wanted, fresh, cell_rewrites, marker)
            if grouped === nothing
                push!(recipes, r)
            else
                changed = true
                push!(signature, grouped.key)
                weighted === nothing || push!(weighted, canon_id(copied, only(r.outputs).id))
                append!(recipes, grouped.expansion)
            end
            continue
        end
        changed = true
        if :pointwise in propertynames(partitioned)
            append!(recipes, partitioned.pointwise)
            partitioned.key === nothing ? (keyed = false) : push!(signature, partitioned.key)
            continue
        end
        next_rewrites = partitioned.arm_rewrites
        if next_rewrites !== nothing
            push!(signature, next_rewrites)
        elseif partitioned.key !== nothing
            # A kept multi-arm partition: its key's arm programs and values.
            push!(signature, partitioned.key)
            merge!(arm_rewrites, partitioned.plate_rewrites::IdDict{Any,Any})
        else
            keyed = false
        end
        if partitioned.rewrite !== nothing
            id, combined = partitioned.rewrite
            pending[findfirst(q -> q.id == id, pending)] = combined
        end
        prepend!(pending, partitioned.expansion)
    end
    # A marker whose total never reached the top level keeps its rows.
    marker === nothing || _ls_pending_settle!(copied, p, recipes, pending, known, signature,
        marker, marker_signature, nothing, fresh, false)
    changed || return p, ()
    whole || _bind_indexed_reads!(copied, recipes, known, signature, fresh)
    template = Plan(copied, p.have, p.want, p.recipes, p.producer,
                    p.cost, p.candidates)
    specialized = _partial_subplan(template, p.have, p.want, recipes)
    whole && return _partial_fold_bound(specialized), nothing
    specialized, keyed ? Tuple(signature) : nothing
end

# A plate whose whole result became a bind-time value can leave consumers that
# read only bind-time values, such as `reduce(vcat, cells; init = Float64[])`
# over its cells. Top-level partial evaluation ran before the plate was
# hoisted, so they would still run on every evaluation over the shared hoisted
# storage, where native Enzyme Reverse rejects Base's concatenation of that
# constant data (snag native-reverse-a-8009a109). They form a data-only prefix
# of the specialized plan, which is run once here as the top-level prefix is.
function _partial_fold_bound(p::Plan)
    boundary = _partial_boundary(p, Value[])
    all(r -> isempty(r.inputs), boundary.prefix) && return p
    hoisted = _partial_hoisted(p, boundary, ())
    # Fresh ids below every id in the plan, as the inner-plate pass assigns.
    base = _first_fresh_id(p.recipes)
    # A loop, not a comprehension: `hoisted` is untyped
    # (`construction_iteration.jl`).
    recipes = Recipe[]
    for (index, (value, data)) in enumerate(zip(boundary.constants, hoisted))
        push!(recipes, Recipe(base - index + 1, (), (value,), _BoundConstant(data),
                              0.0, nothing, false))
    end
    _partial_subplan(p, boundary.remaining, p.want, vcat(recipes, boundary.residual))
end

"""
    partial_evaluation(p::Plan, bound, values) -> Plan

The general partial-evaluation pre-pass. `bound` names the HAVE ports (as
`Value`s) whose runtime `values` are fixed for this binding; they must form a
subset of `p.have`. The data-only prefix — every recipe whose transitive
inputs reach only bound ports — is prepared and executed exactly once, inside
this call. The result is an ordinary residual `Plan` whose HAVE boundary is
the remaining ports, with each hoisted value re-entering as a zero-input
`_BoundConstant` recipe, so every preparation surface consumes it
unchanged and per-call work contains no data-only recomputation.

For a residual authored `plate(...) do` with a transparent scalar plan, named
bound-only inner recipes are also evaluated at preparation. Each recipe uses
only its bound inputs' broadcast coordinates, so a prefix with singleton axes
is not expanded to a larger live domain. Boolean, standard 8–64-bit integer,
and Float16/32/64 results needed by the residual, and dense `Array`s of those
element types (a per-cell index list, for example), enter as additional
ordinary plate inputs; per-cell arrays are cached as an array of arrays and,
like every bound or hoisted value, are shared read-only by later calls.
Intermediate prefix values need only a concrete type. The original arguments
remain available for shape and marker validation: their storage is retained
even if the scalar residual no longer reads their elements. This trades setup
and cache storage for repeated computation; inexpensive recipes need not run
faster. Rebinding rebuilds these caches.

When the cell result itself reads only bound data and every other plate input
is atomic (`Ref`), the plate's whole result is computed at preparation and
replaces the plate. Its consumers that then read only bind-time values, such as
`reduce(vcat, cells; init = Float64[])`, are computed at preparation as well,
so no evaluation reads the shared hoisted storage. A cell result
that is such an array but sits beside a live non-atomic input keeps its
original per-cell execution: caching it would store the same shared arrays in
every evaluation's output.

The inner pass retains the original plate for known empty domains. A live
array whose declared type fixes its rank (whatever its element type), each of
whose dimensions a bound axis of length greater than one fixes, cannot change
which cells the plate visits; live numeric scalars and explicit atomic inputs
do not contribute dimensions. Any other live input could make the domain
smaller than the bound one, or empty, so the eligible computations run over
the bound domain and the original plate is retained if any of them throws:
preparation never raises an error that no evaluation of the original plate
would. Their cached values serve every cell the plate visits, as they vary
only along bound axes.
Other exclusions are non-array/non-numeric batched bound inputs, non-concrete
prefix results and overlapping inner producers. A nested plate, scan or
embedded prepared kernel is never evaluated here: it stays in the residual
cell, as does the producer of any data-only value that is neither such a
number nor a dense `Array` of them (a tuple, struct, view or range); the
cell's other eligible values are still cached.
Ordinary recipe purity remains required. Like top-level partial evaluation,
eligible computations execute eagerly at preparation over their bound domain.

A recipe, at top level or in such a cell, that reads bound and live values
alike is split where its authored expression allows (`_KernelSplit`): each
maximal strict subexpression that reads only bound data and calls more than
cheap arithmetic (`loggamma(n + 1.0) - loggamma(y + 1.0)` beside a live logit,
`log(y)` beside a live location) becomes a recipe of its own, computed once
per binding (per lane in a cell), and the remainder reads its value. Branch
arms, short-circuit operands, generators and closures are not entered, so no
part runs where its expression would not; a data-bound branch arm is split
after the plate partitions its lanes. The parts apply the authored operations
to the same operands in the same order, so values are unchanged; nothing is
algebraically simplified or reassociated.

A statement that is a block, as `let … end` with a loop or the one that a method
becomes (`KernelSpec(procedure)`), is split in the same way at top level:
`cholesky(S)` with a bound `S` is computed once per binding and not in every pass
of the loop. An expression that throws stays in the block, which may not get
there, and so does one whose value the block could write into.

The cell of a `plate_cell` or `plate_partition` is specialized as its plate is:
its data-only values are computed at every position once per binding, and the
cell reads its own. It visits only its own positions, so an exception at any
position keeps the original cell. A statement that reads a live captured array
is not split, since the cell reads that array at its own rows only where the
authored expression shows the read. A cell whose result is a data-only array
also stays as authored.

The pass only transforms the plan: it adds no runtime wrapper and never
mutates the original graph. New cached value identities use a private graph
copy. Rebinding new data means running the pass
again from the same original plan.
"""
function partial_evaluation(p::Plan, bound, values; _data_cache = nothing)
    bound_values = _alias_bound_ports(p, _value_vector(bound))
    value_tuple = Tuple(_astuple(values))
    length(bound_values) == length(value_tuple) || throw(ArgumentError(
        "partial evaluation received $(length(bound_values)) bound ports " *
        "but $(length(value_tuple)) bound values"))
    _check_authored_bound(p.graph, bound_values, value_tuple)
    bound_values, value_tuple, _ = _partial_unique_bound(p.graph, bound_values, value_tuple)
    _check_alias_bound(p.graph, bound_values, value_tuple)
    p = _owned_inputs(p; bound = bound_values)
    p = _fuse_authored_plate_chains(_grouped_sum_candidates(p, bound_values); cells_only = true)
    split = _partial_split_bound(_normalize_plate_folds(p), bound_values)
    # Speculative arm nodes whose evaluation threw on these values;
    # each attempt splits without them.
    refused = Set{Any}()
    _with_row_groups() do
        while true
            q, loop_terms = _partial_split_loops(split, bound_values, refused)
            q, speculative = _partial_speculate_bound(q, bound_values, refused)
            merge!(speculative, loop_terms)
            q = _partial_bound_statistics(q, bound_values)
            # A stored fit reads no row, so it is found before rows are joined.
            q = _compact_row_plan(q, bound_values)
            q = _partial_index_runs(q, bound_values)
            q = _partial_indexed_reads(q, bound_values)
            q, due = _binding_checks(q, bound_values)
            boundary = _partial_boundary(q, bound_values, due)
            hoisted = try
                _data_cache === nothing ? _partial_hoisted(q, boundary, value_tuple) :
                    _data_prefix!(_data_cache, q, boundary, value_tuple, nothing, speculative)
            catch err
                err isa InterruptException && rethrow()
                failed = _partial_speculative_failures(q, boundary, value_tuple, speculative)
                failed === nothing && rethrow()
                union!(refused::Set{Any}, failed::Set{Any})
                continue
            end
            _check_bound_inputs(q, boundary, hoisted)
            residual = last(_partial_residual(q, boundary, hoisted, _binding_context(_data_cache)))
            return _bound_result_plan(residual, value_tuple, q)
        end
    end
end

"""
    _PartialBoundary

The value-independent half of a partial evaluation: the bound HAVE ports (in
the caller's order), the remaining HAVE ports (in plan order), the data-only
`prefix` and the `residual` recipe partition, and the hoisted `constants`
boundary between them (in constant-slot order). `plate_slots` are the indices
of the constants an authored residual plate reads as a batched (non-`Ref`)
argument. Everything here is a function of the plan and the bound PORT set
alone, so a cached bound preparation (`prepare!(cache, …; bound = …)`)
computes it once per boundary.
"""
struct _PartialBoundary
    bound::Vector{Value}
    remaining::Vector{Value}
    prefix::Vector{Recipe}
    residual::Vector{Recipe}
    constants::Vector{Value}
    plate_slots::Vector{Int}
    # The prefix plates' outputs whose equal cells are one object
    # (`_shared_data_plate`).
    one_object::Set{ValueId}
    # The checks of bound inputs that the binding runs on the hoisted values
    # (`_check_bound_inputs`): every argument is known, and no prefix recipe reads
    # the input, so the prefix plan does not run them.
    checks::Vector{InputCheck}
end

# `p` with each top-level recipe that reads a live value split around its
# maximal subexpressions that read only `bound_values` (`_partial_split_recipes`),
# so the prefix computes them once per binding. A function of the bound port
# set alone, like the boundary computed from its result.
function _partial_split_bound(p::Plan, bound_values::Vector{Value})
    isempty(bound_values) && return p
    bound = Set{ValueId}(canon_id(p.graph, v.id) for v in bound_values)
    p = _partial_alias_representatives(p, bound)
    _partial_split_recipes(p, bound, Set{Int}(), Dict{Int,Any}())
end

# `p` (as `_partial_split_bound` returns it) with each top-level recipe whose
# branch condition reads a live value rebuilt around the data-only nodes of its
# arms (`_partial_speculate_recipes`), and the refusal key of each node recipe
# by its id. A scalar `~` statement's density behind a validity check that
# reads the parameter is such a branch: a Binomial count's log coefficient
# reads the bound count and trials alone, a Beta prior's `logbeta(a, b)` its
# bound shapes alone. A branch whose condition reads bound data alone is split
# as well (`bound_arms`), as a Poisson count's check that it is a whole number:
# there the condition is a node too and runs first, and nothing of an arm that it
# excludes. The call reads its answer, so a program serves every binding. The
# prefix then computes each such node once per
# binding, speculatively, and the arm reads its value where it is taken and
# computes everything else exactly where the authored arm does. A node whose
# evaluation throws on a binding's values, though its guards admit them
# (`_GuardedOp`), stays in its arm: its key joins
# `refused` (`_partial_speculative_failures`) and the split is made again
# without it. A function of the bound port set and `refused`, like the
# boundary computed from its result.
function _partial_speculate_bound(p::Plan, bound_values::Vector{Value}, refused)
    isempty(bound_values) && return p, Dict{Int,Any}()
    bound = Set{ValueId}(canon_id(p.graph, v.id) for v in bound_values)
    p, speculative = _partial_speculate_recipes(p, bound, Set{Int}(), Dict{Int,Any}(), refused;
                                                blocks = true, bound_arms = true)
    _partial_scan_recipes(p, bound, refused, speculative), speculative
end

# The refusal keys of the speculative nodes (`_partial_speculate_bound`) whose
# evaluation throws on the bound `data`, after the prefix of boundary `b`
# threw; `nothing` when none does, and the prefix's own exception stands. The
# rest of the prefix computes the nodes' operands first, compiled as it is
# without them, and an exception there is the binding's own. Each node then
# runs alone, in prefix order, as the plate pass runs a cell's
# (`_partial_plate_recipe`). A node reading a failed node's value is not run:
# it returns to its arm with that node. Nothing here is on a kernel's call
# path, so it is compiled once for every plan and binding.
Base.@nospecializeinfer function _partial_speculative_failures(p::Plan, b::_PartialBoundary,
                                                               @nospecialize(data::Tuple),
                                                               speculative)
    isempty(speculative) && return nothing
    g = p.graph
    nodes = Recipe[r for r in b.prefix if haskey(speculative, r.id)]
    isempty(nodes) && return nothing
    produced = _output_ids(g, nodes)
    known = Dict{ValueId,Any}()
    for (v, x) in zip(b.bound, data)
        known[canon_id(g, v.id)] = x
    end
    operands = Value[]
    for r in nodes, v in r.inputs
        cid = canon_id(g, v.id)
        cid in produced || haskey(known, cid) || any(w -> canon_id(g, w.id) == cid, operands) ||
            push!(operands, g.values[cid])
    end
    if !isempty(operands)
        needed = Set{ValueId}(canon_id(g, v.id) for v in operands)
        strict = Recipe[]
        for r in Iterators.reverse(b.prefix)
            haskey(speculative, r.id) && continue
            any(v -> canon_id(g, v.id) in needed, r.outputs) || continue
            push!(strict, r)
            union!(needed, _operand_ids(g, r.inputs))
        end
        reverse!(strict)
        values = try
            _partial_prefix_values(operands,
                _prepare_plan(_partial_bound_plan(p, b, operands, strict))(data...))
        catch err
            err isa InterruptException && rethrow()
            return nothing
        end
        for (v, x) in zip(operands, values)
            known[canon_id(g, v.id)] = x
        end
    end
    failed = Set{Any}()
    skipped = Set{ValueId}()
    for r in nodes
        if any(v -> canon_id(g, v.id) in skipped, r.inputs)
            foreach(v -> push!(skipped, canon_id(g, v.id)), r.outputs)
            continue
        end
        args = Tuple(_input_list(v -> known[canon_id(g, v.id)], r.inputs))
        try
            known[canon_id(g, only(r.outputs).id)] = Base.invokelatest(_kept_operation(r), args...)
        catch err
            err isa InterruptException && rethrow()
            push!(failed, speculative[r.id])
            foreach(v -> push!(skipped, canon_id(g, v.id)), r.outputs)
        end
    end
    isempty(failed) ? nothing : failed
end

# Binding any alias fixes the shared value. Remaining slots still check their
# consistency, but must not turn a bound value back into an active AD input.
function _partial_alias_representatives(p::Plan, bound::Set{ValueId})
    updates = Dict{Int,Recipe}()
    for r in p.recipes
        r.op isa _AliasInputs || continue
        index = findfirst(v -> canon_id(p.graph,v.id) in bound, r.inputs)
        (index === nothing || index == 1) && continue
        order = (index, (i for i in eachindex(r.inputs) if i != index)...)
        inputs = map(i -> r.inputs[i], order)
        ports = map(i -> r.op.ports[i], order)
        op = _AliasInputs{Tuple(v.name for v in inputs)}(ports)
        updates[r.id] = Recipe(r.id, inputs, r.outputs, op, r.cost,
            r.cse_key, r.effectful, r.source)
    end
    isempty(updates) && return p
    replace(r) = get(updates,r.id,r)
    old = p.graph
    g = _graph_copy(old; recipes = map(replace, old.recipes))
    producer = Dict(id => replace(r) for (id,r) in p.producer)
    Plan(g,p.have,p.want,map(replace,p.recipes),producer,p.cost,map(replace,p.candidates),p.checks)
end

# A call whose results are all computed from bound inputs, while one of its
# arguments is given later, is checked with that argument: neither half of the
# plan alone holds every argument of its check. Its results stay in the prefix.
# The `identity` that marks the call (`checked_call`, `_kernel_add!`) stands in
# the residual as well, whose plan then selects the check.
function _partial_call_marks!(p::Plan, prefix::Vector{Recipe}, residual::Vector{Recipe},
                              prefix_owned::Set{ValueId})
    g = p.graph
    have_ids = Set(canon_id(g, v.id) for v in p.have)
    alternatives = _authored_call_alternatives(g)
    for c in p.checks
        c.f isa _AuthoredCallCheck || continue
        mark = canon_id(g, c.input)
        mark in prefix_owned || continue
        all(a -> !(a isa Value) || canon_id(g, a.id) in prefix_owned, c.args) && continue
        reads = _SelectionReads(g, residual, p.want)
        running = InputCheck[d for d in g.checks
            if d.f isa _AuthoredCallCheck && _check_reads(g, d, have_ids, reads, alternatives)]
        c in running && continue
        push!(running, c)
        _call_check_proven(g, running, length(running), _call_check_bodies(g, running),
                           fill(true, length(running))) && continue
        at = findfirst(r -> r.op === identity && canon_id(g, only(r.outputs).id) == mark, prefix)
        at === nothing && continue
        pushfirst!(residual, prefix[at])
        delete!(prefix_owned, mark)
    end
end

# `due` are checks the binding runs whether it reads their inputs or not (`_binding_checks`).
function _partial_boundary(p::Plan, bound_values::Vector{Value}, due = InputCheck[])
    g = p.graph
    have_ids = Set(canon_id(g, v.id) for v in p.have)
    bound_ids = Set{ValueId}()
    for v in bound_values
        cid = canon_id(g, v.id)
        cid in have_ids || throw(ArgumentError(
            "bound port $(v.name) is not in the plan's HAVE boundary"))
        cid in bound_ids && throw(ArgumentError(
            "bound port $(v.name) is designated twice"))
        push!(bound_ids, cid)
    end
    remaining = Value[v for v in p.have if !(canon_id(g, v.id) in bound_ids)]
    prefix, residual, prefix_owned = _partial_split(p, bound_ids)
    _partial_call_marks!(p, prefix, residual, prefix_owned)
    constants = _partial_constants(p, prefix_owned, residual)
    # Only the lowering reads a row total (`_partial_indexed_reads`).
    append!(constants, (only(r.outputs) for r in prefix if r.op isa _IndexedRowTotal))
    kept = _shared_kept_values(p)
    one_object = Set{ValueId}()
    prefix = Recipe[_shared_data_plate(g, r, r.op, kept, one_object) for r in prefix]
    reads = _SelectionReads(g, prefix).read
    checks = InputCheck[c for c in p.checks if !_authored_check(c.f) &&
        _check_input_in(g, c, bound_ids, prefix_owned) && !(canon_id(g, c.input) in reads) &&
        _check_given(g, c, prefix_owned)]
    append!(checks, due)
    # They run on the hoisted values.
    for c in checks, a in c.args
        a isa Value || continue
        id = canon_id(g, a.id)
        any(v -> canon_id(g, v.id) == id, constants) || push!(constants, g.values[id])
    end
    _PartialBoundary(bound_values, remaining, prefix, residual, constants,
                     _partial_plate_slots(g, residual, constants), one_object, checks)
end

# The checks a binding owes its bound inputs beside those of its prefix plan.
_check_bound_inputs(p::Plan, b::_PartialBoundary, @nospecialize(hoisted)) =
    isempty(b.checks) ? nothing :
        _run_checks(p.graph, b.checks, _partial_known_values(p, b, hoisted))
_run_checks(g::Graph, checks::Vector{InputCheck}, known::Dict{ValueId,Any}) = for c in checks
    Base.invokelatest(c.f, (a isa Value ? known[canon_id(g, a.id)] : a for a in c.args)...)
end

function _partial_plate_slots(g::Graph, residual::Vector{Recipe},
                              constants::Vector{Value})
    slot = Dict(canon_id(g, v.id) => index for (index, v) in enumerate(constants))
    slots = Set{Int}()
    for r in residual
        r.op isa _AuthoredPlateOp || continue
        atomic = typeof(r.op).parameters[2]
        for (position, input) in enumerate(r.inputs)
            position in atomic && continue
            index = get(slot, canon_id(g, input.id), 0)
            index == 0 || push!(slots, index)
        end
    end
    sort!(collect(slots))
end

# The prefix plan: bound ports in, hoisted constants out.
_partial_prefix_plan(p::Plan, b::_PartialBoundary) =
    _partial_bound_plan(p, b, b.constants, b.prefix)

# The plan of `recipes`, some of the prefix's. The check of a call that is also
# given a live argument runs in the residual. What the call computes from bound
# arguments alone is computed here, so these are checked here, before it.
function _partial_bound_plan(p::Plan, b::_PartialBoundary, want::Vector{Value}, recipes::Vector{Recipe})
    plan = _kept_subplan(p, b.bound, want, recipes)
    # A separate copy recipe can read an intermediate value private to this subplan.
    g = plan.graph
    bound_ids = Set(canon_id(g, v.id) for v in b.bound)
    made(v) = haskey(plan.producer, canon_id(g, v.id))
    checks = copy(plan.checks)
    for c in p.checks
        types = _call_check_types(c)
        (types === nothing || c in plan.checks || !any(made, c.f.body)) && continue
        given = Int[k for (k, a) in enumerate(c.args) if a isa Value &&
            (canon_id(g, a.id) in bound_ids || made(a)) && !_kernel_source_proves(g, a, types[k])]
        isempty(given) && continue
        names = typeof(c.f).parameters[2]
        # `_tuple`: `Tuple` of values of unknown type calls the `similar` that CategoricalArrays extends.
        f = _AuthoredCallCheck{Core.apply_type(Tuple, types[given]...), _tuple(names[k] for k in given)}(c.f.body)
        push!(checks, InputCheck(c.input, f, _tuple(c.args[k] for k in given)))
    end
    length(checks) == length(plan.checks) && return plan
    Plan(g, plan.have, plan.want, _authored_call_order(g, plan.recipes, checks, plan.producer),
         plan.producer, plan.cost, plan.candidates, checks)
end

# Prepare and run the prefix once for one binding's values; `()` when nothing
# the residual reads is bind-time.
_partial_hoisted(p::Plan, b::_PartialBoundary, values::Tuple) =
    isempty(b.constants) ? () :
    _partial_prefix_values(b.constants, _prepare_plan(_partial_prefix_plan(p, b))(values...))

# The zero-input constant recipes carrying one binding's hoisted values into
# the residual plan. Splitting and fusion can leave synthetic negative ids in
# the residual, so allocate below those too, not just below graph recipe ids.
function _partial_constant_recipes(p::Plan, constants::Vector{Value}, @nospecialize(hoisted),
                                   residual::Vector{Recipe})
    base = _first_fresh_id(residual) + 1
    # A loop, not a comprehension: its closure would be typed by `hoisted` and
    # compiled again for every binding's value types.
    recipes = Recipe[]
    for (index, value) in enumerate(constants)
        # Its type keys the template. The plan is then as if none was tried.
        hoisted[index] isa _LiveRowTotal && continue
        made = get(p.producer, canon_id(p.graph, value.id), nothing)
        source = made !== nothing && made.op isa _IndexedRowTotal ? made.op : _NO_KERNEL_SOURCE
        push!(recipes, Recipe(base - index, (), (value,), _BoundConstant(hoisted[index]),
                              0.0, nothing, false, source))
    end
    recipes
end

# A bound plate argument is a constant, so its value's class is known at
# preparation even when its port declares no type. The native plate lowering
# decides from an argument's TYPE whether it is a scalar, a one-dimensional or
# rank-N axis, or a tuple (`_static_plate_axis_class`, `<: Number`,
# `<: AbstractVector`); an undeclared port leaves those decisions to runtime
# guards. `_bound_plate_class` names the class as the abstract type that makes
# the same decisions a declared port of that class makes, so a bound `1:n`
# domain lowers like a declared `UnitRange`. It is the class and not the
# concrete type, so bindings of one class share one compiled residual
# whatever their element types or extents (snag inline-plate-reb-7387f072:
# keying on extents re-lowered at every new length). `nothing` keeps the
# declared type: a rank-0 array, a `Broadcasted` or a struct keeps its runtime
# guard. Unspecialized, like the rest of the rebinding path, so one compilation
# serves every bound type.
_bound_plate_class(@nospecialize(x)) = nothing
_bound_plate_class(@nospecialize(x::Number)) = Number
_bound_plate_class(@nospecialize(x::Tuple)) = Tuple
function _bound_plate_class(@nospecialize(x::AbstractArray))
    rank = ndims(x)
    rank == 0 ? nothing : AbstractArray{<:Any,rank}
end

# One binding's class per plate slot: the compiled residual's key. Numerical
# statistics eligibility remains a runtime value in that residual.
function _partial_plate_classes(b::_PartialBoundary, @nospecialize(hoisted))
    classes = Vector{Any}(undef, length(b.plate_slots))
    for (index, slot) in enumerate(b.plate_slots)
        classes[index] = _bound_plate_class(hoisted[slot])
    end
    Tuple(classes)
end

# The residual recipes with each authored plate's batched bound arguments
# narrowed to their binding's class. Only the argument's Value TYPE changes;
# its identity, and every other recipe, are the boundary's own.
#
# A plate may read its argument through an undeclared alias label (`t = s`,
# BRM's `z_prior_scale = scale`): the label has type `Any` and its class's
# root carries the declaration. The narrowed type is taken within the root's
# type too, so the label never claims a type its class does not have. Narrowing
# the label alone gave `t::Number` beside `s::Float64`: a second declaration in
# one alias class, which a graph rebuilt from these recipes keeps and
# `merge` refuses (snag selective-fresh-96f7fe96).
function _partial_narrow_plate_inputs(p::Plan, b::_PartialBoundary,
                                      @nospecialize(classes::Tuple))
    # Statistics regions retain both eligible and authored plans under a
    # runtime guard (`_ls_class_residual`, bound_statistics.jl).
    _ls_class_residual(p, _partial_narrow_plate_classes(p.graph, b, classes))
end
function _partial_narrow_plate_classes(g::Graph, b::_PartialBoundary,
                                       @nospecialize(classes::Tuple))
    narrowed = Dict{ValueId,Any}()
    for (slot, class) in zip(b.plate_slots, classes)
        class === nothing || (narrowed[canon_id(g, b.constants[slot].id)] = class)
    end
    isempty(narrowed) && return b.residual
    map(b.residual) do r
        r.op isa _AuthoredPlateOp || return r
        atomic = typeof(r.op).parameters[2]
        inputs = collect(Value, r.inputs)
        changed = false
        for (position, input) in enumerate(inputs)
            position in atomic && continue
            root = canon_id(g, input.id)
            class = get(narrowed, root, nothing)
            class === nothing && continue
            T = typeintersect(typeintersect(valtype(input), valtype(g.values[root])), class)
            (T === valtype(input) || T === Union{}) && continue
            inputs[position] = Value{T}(input.id, input.name, input.declaration)
            changed = true
        end
        changed || return r
        Recipe(r.id, Tuple(inputs), r.outputs, r.op, r.cost, r.cse_key,
               r.effectful, r.source)
    end
end

# The residual plan for one binding: constant slots first, then the residual
# recipes, their plates' bound arguments narrowed to this binding's classes.
function _partial_residual_plan(p::Plan, b::_PartialBoundary, @nospecialize(hoisted),
                                residual::Vector{Recipe})
    recipes = isempty(b.constants) ? residual :
        vcat(_partial_constant_recipes(p, b.constants, hoisted, residual), residual)
    # Least-squares statistics this binding's residual does not read
    # (`_ls_class_residual`) leave it as if never computed.
    _partial_subplan(p, b.remaining, p.want, _ls_unread_statistics(p.graph, recipes))
end

function _partial_residual_plan(p::Plan, b::_PartialBoundary, @nospecialize(hoisted))
    residual = _partial_narrow_plate_inputs(p, b,
                                            _partial_plate_classes(b, hoisted))
    _partial_residual_plan(p, b, hoisted, residual)
end

# Known bind-time values for the inner-plate pass; built afresh for every
# binding because branch partitions and cached cell values depend on them.
function _partial_known_values(p::Plan, b::_PartialBoundary, @nospecialize(hoisted))
    g = p.graph
    known = Dict{ValueId,Any}()
    for (value, data) in zip(b.constants, hoisted)
        known[canon_id(g, value.id)] = data
    end
    known
end

# That plan and its inner-plate specialization over the hoisted values. The
# second is the plan `prepare` compiles; it is the first object exactly when
# the inner-plate pass had nothing to do.
function _partial_residual(p::Plan, b::_PartialBoundary, @nospecialize(hoisted),
                           context = nothing)
    residual = _partial_residual_plan(p, b, hoisted)
    # The data-only prefix is already separate. Compose remaining plate
    # producers before branch partitioning replaces their consumer edges with
    # lane selections; a later pass cannot see those edges again.
    residual = _fuse_authored_plate_chains(residual)
    residual, first(_partial_inner_plates(residual, _partial_known_values(p, b, hoisted),
                                          nothing, b.one_object, context))
end

# ---------------------------------------------------------------------------
# Cached bound preparation (`prepare!(cache, …; bound = …)`).
#
# `prepare(…; bound = …)` repeats, per binding, work that does not depend on
# the bound VALUES at all: exact planning, the prefix plan's lowering and
# compilation, the residual plan's lowering(s) and compilation(s), and the
# embedded-marker analysis. For a graph prepared over and over with fresh data
# — a request-time `bound=` per user interaction — that fixed cost dominates
# once the compiled bodies themselves are content-cached (snag
# prepare-with-bou-c237dc00: ~1.3 ms of the ~2.6 ms `prepare` of the ShinyRK
# simulation graph on a Linux fleet host, against ~1.25 ms of genuine bound-data
# mathematics in its prefix). A `_BoundEntry` keeps the planned boundary and
# the compiled prefix kernel per (graph, boundary, bound-port set, passes),
# and a `_BoundTemplate` keeps the compiled residual, so rebinding runs the
# prefix on the new values and rebuilds the residual `PreparedKernel` around
# the same compiled callable with a fresh constant table.
#
# The inner-plate pass (`_partial_inner_plates`) is the only authority on
# whether it changes a residual plan, so a residual containing authored
# plates runs it on every binding. A plate it rewrites to read cached cell
# values follows from its caching decisions alone, so the pass keeps that
# rewrite per entry (`_PlateRewrites`) and a later binding that decides alike
# gets the same plan up to its `_BoundConstant` values: the template key
# includes those decisions (the pass's signature), and the template records
# where every constant sits in the operation table. A single selected branch
# arm keeps its own cell rewrites; a partition into several arms keeps its arm
# plates and the values they read per arms taken (`_PartitionArms`), its
# lanes, gathered bound arguments, lane order and lane count being bound
# constants. Whole-plate folds still specialize per binding on the cached plan
# and prefix. Every other
# binding shares the template of its plate classes
# (`_partial_plate_classes`), its constants' types and rewrites, whatever its
# array extents. Preparation decides many things from the type of a constant:
# whether a call's argument check can fail, which arm a branch takes, whether a
# plate's declared output converts its cells, how a weighted sum adds. A program
# for data of one type may be wrong for another, so each has its own. A plate
# lowers differently for a scalar, vector, rank-N or tuple bound argument, so
# each class has its own template; a residual whose
# plates read no bound argument has the one template of the empty class
# tuple. The pass declines cheaply, before any evaluation, when a plate has
# nothing bound to specialize. A residual without authored plates skips the
# pass and shares the template of its types. Nothing is kept per binding value or
# extent of an array (snag inline-plate-reb-7387f072: keying templates on bound
# array sizes re-lowered the ShinyRK simulation graph at every new schedule
# length and kept one template per length). An extent that is part of a type, as
# a tuple's, counts with the type.
#
# Nothing here is on a kernel's call path, and the kernel types involved are
# as varied as the graphs prepared, so an entry and a template are untyped
# containers and every function over them takes its arguments unspecialized:
# each is compiled once, for every graph and every bound type, instead of once
# per prefix and residual kernel type at the first rebinding in a process
# (snag plain-prepare-wi-4cd01ccf: 290 ms for the ShinyRK simulation graph).
# A template also keeps no binding's values: only the compiled callable and
# the operation table and readable recipes without their constants.

# The rewrites of a residual's authored plates by the inner-plate pass
# (`_partial_plate_recipe`) for one plate class tuple of a cached entry, keyed
# by everything they follow from. A rewrite holds a prepared cell kernel and
# the cache values' identities, never a binding's cached data. `exclusions`
# (per plate recipe id) and `analyses` keep the decisions a rewrite follows
# from (`_plate_exclusions`, `_plate_analysis`).
struct _PlateRewrites
    rewrites::Dict{_ShapeKey,Any}
    exclusions::Dict{Int,Any}
    analyses::Dict{_PlateAnalysisKey,Any}
    lock::ReentrantLock
end
_PlateRewrites() = _PlateRewrites(Dict{_ShapeKey,Any}(), Dict{Int,Any}(),
                                  Dict{_PlateAnalysisKey,Any}(), ReentrantLock())
_plate_rewrite(r::_PlateRewrites, @nospecialize(key)) =
    lock(() -> get(r.rewrites, _ShapeKey(key), nothing), r.lock)
_plate_rewrite!(r::_PlateRewrites, @nospecialize(key), @nospecialize(rewrite)) =
    lock(() -> get!(r.rewrites, _ShapeKey(key), rewrite), r.lock)

# A plate's value-independent decisions, its cell's exclusions and its
# `_partial_plate_analysis`, are computed once per key of a cached entry: the
# inner-plate pass otherwise repeated them for every binding, ~1 ms of each
# rebinding of a simulator graph whose two rewritten plates cache one
# subject's design (snag rebinding-a-prep-661c4370). They hold plans, recipes
# and types, never a binding's values. Without a cache (an uncached `prepare`)
# they are computed every time.
# `nothing` is a decision too, so an absent one is `_NotKept`.
struct _NotKept end
_plate_kept(r::_PlateRewrites, table::Dict, key) =
    lock(() -> get(table, key, _NotKept()), r.lock)
_plate_keep!(r::_PlateRewrites, table::Dict, key, @nospecialize(decision)) =
    lock(() -> get!(table, key, decision), r.lock)

_plate_exclusions(::Nothing, ::Int, inner::Plan) = _partial_plate_excluded(inner)
function _plate_exclusions(r::_PlateRewrites, id::Int, inner::Plan)
    kept = _plate_kept(r, r.exclusions, id)
    kept isa _NotKept || return kept
    _plate_keep!(r, r.exclusions, id, _partial_plate_excluded(inner))
end

_plate_analysis(::Nothing, key::_PlateAnalysisKey, recipe::Recipe,
                @nospecialize(op::_AuthoredPlateOp), excluded::Set{Int},
                bound::Set{ValueId}, bound_types::Dict{ValueId,Any}) =
    _partial_plate_analysis(key, recipe, op, excluded, bound, bound_types)
function _plate_analysis(r::_PlateRewrites, key::_PlateAnalysisKey, recipe::Recipe,
                         @nospecialize(op::_AuthoredPlateOp), excluded::Set{Int},
                         bound::Set{ValueId}, bound_types::Dict{ValueId,Any})
    kept = _plate_kept(r, r.analyses, key)
    kept isa _NotKept || return kept
    _plate_keep!(r, r.analyses, key,
                 _partial_plate_analysis(key, recipe, op, excluded, bound, bound_types))
end

# A table (a constants table, a recipe list) without one binding's
# constants: `fixed` holds every other entry and `slots[j]` the position of
# constant `j`. Each constant must occur exactly once, in order, and no other
# entry may be one of them, so the table holds nothing of that binding.
struct _RebindTable
    fixed::Vector{Any}
    slots::Vector{Int}
end

# A prepared kernel's constants table without its binding's values: the
# constant recipes' positions are `slots` (those of the recipes in the lowered
# recipes, `_lowering_tables`), each holding that recipe's value. `nothing`
# where a position holds another value.
function _constants_rebind_table(@nospecialize(table::Tuple), slots::Vector{Int},
                                 constants::Vector{Recipe})
    fixed = Any[table...]
    for (j, k) in enumerate(slots)
        fixed[k] === constants[j].op.value || return nothing
        fixed[k] = nothing
    end
    _RebindTable(fixed, slots)
end

function _rebind_table(@nospecialize(table), constants::Vector)
    fixed = Any[table...]
    slots = Int[]
    for (k, x) in enumerate(fixed)
        any(c -> x === c, constants) || continue
        j = length(slots) + 1
        j <= length(constants) && x === constants[j] || return nothing
        push!(slots, k)
        fixed[k] = nothing
    end
    length(slots) == length(constants) ? _RebindTable(fixed, slots) : nothing
end

# The table with another binding's constants in their slots.
_rebound_table(t::_RebindTable, constants::Vector) = _rebound_table(t.fixed, t.slots, constants)
function _rebound_table(fixed::Vector{Any}, slots::Vector{Int}, constants::Vector)
    table = copy(fixed)
    for (j, k) in enumerate(slots)
        table[k] = constants[j]
    end
    table
end

# The kept callables as a kernel's table. A source record (`_KernelSource`)
# is its own execution in every process, so a rebinding reuses the kept
# callables as they are.
_executable_callables(callables::Vector{Any}) = Tuple(callables)

# A plan's per-binding constant recipes, in plan order: the hoisted constants
# and the values the inner-plate pass cached.
_bound_constants(p::Plan) = Recipe[r for r in p.recipes if r.op isa _BoundConstant]

# The vectorized lowerings every binding of one template shares. `vectorize`
# of a template's kernel keeps, per vectorize key, the position-batched
# programs of the first binding it lowered, without that binding's constants
# (`_RebindReplicated` and friends, bound_vectorize.jl); a later binding's
# `vectorize` places its own constants in their positions of the products'
# constants tables instead of lowering and compiling them again. Each binding's
# constants come from its kernel's plan (`_RebindConstants`).
struct _BoundVectorizations
    products::Dict{Any,Any}
    lock::ReentrantLock
end
_BoundVectorizations() = _BoundVectorizations(Dict{Any,Any}(), ReentrantLock())

struct _DerivedSlot
    slot::Int
    input::Int
    make::Function
    id::Int
    output::Value
end

struct _BoundTemplate
    f::Any                # the compiled residual callable, shared by every binding
    constants::_RebindTable # the constants table without the binding's values
    callables::Vector{Any}  # the callables table, the same for every binding
    inputs::Tuple
    outputs::Tuple
    ast::Expr
    lowered::_RebindTable # the readable recipes without the constants
    vectorizations::_BoundVectorizations
    read::Vector{Int}     # the positions, among the plan's constants, of those it reads
    derived::Vector{_DerivedSlot}
    count::Int            # the plan's number of constants
    exact_signature::Type # the exemplar call signature (`Nothing` without exemplars)
    simplify::Bool
end

# A class's template before its first binding the inner-plate pass left alone.
struct _UnbuiltTemplate end

# The non-allocating program every binding of one bound template shares,
# without that binding's constants (snag `rkppl-smc-with-d-80655b87`). A
# rebound kernel's `prepare_nonallocating` places its own constants in their
# slots of the first binding's step program instead of lowering and compiling
# it again; each kernel owns a fresh copy of the unfilled step caches, which
# its first call fills.
struct _NonallocTemplate
    f::Any
    constants::_RebindTable # the constants table without the binding's values
    callables::Tuple        # the step operations, the same for every binding
    caches::Tuple           # the unfilled step caches; every kernel copies them
    cache_apply::Any
    inputs::Tuple
    outputs::Tuple
    ast::Expr
    read::Vector{Int}       # the positions, among the plan's constants, of those it reads
    derived::Vector{_DerivedSlot}
    count::Int              # the plan's number of constants
    signature::Type         # the exemplar call signature (`Nothing` without exemplars)
end

# The types of the values that the inner-plate pass put into a binding's plan, such as
# its cached columns (`_bound_residual`). With the types of the hoisted values they are
# those of every constant the program reads.
Base.@nospecializeinfer _added_types(@nospecialize(plan)) = plan === nothing ? () :
    Tuple(Any[typeof(r.op.value) for r in (plan::Plan).recipes if r.op isa _BoundConstant])

struct _BoundEntry
    plan::Plan
    boundary::_PartialBoundary
    prefix::Any          # prepared prefix kernel, or `nothing` without constants
    plates::Bool         # residual authored plates: the inner-plate pass runs per binding
    index_run_slots::Vector{Int} # finite flat/grouped policy constants
    # Per (plate classes, constants' types), the residual recipe tail after
    # value-independent plate-chain fusion. No binding's constant recipes or
    # values are retained.
    fused::Dict{_ShapeKey,Vector{Recipe}}
    # Per (plate classes, constants' types, index-run schedule classes, plate-rewrite
    # signature): a `_BoundTemplate`; the kernel itself when it has no
    # constant slots; or `nothing` (a residual whose read constants do not
    # fill exactly their own operation-table slots: the per-binding path). An
    # absent key is unbuilt.
    templates::Dict{_ShapeKey,Any}
    # Per plate-class tuple and types of the hoisted values, the inner-plate pass's
    # plate rewrites.
    rewrites::Dict{_ShapeKey,_PlateRewrites}
    # The refusal key of each speculative arm node (`_partial_speculate_bound`)
    # and each term of a loop (`_partial_split_loops`) in the prefix, by recipe id.
    speculative::Dict{Int,Any}
    # Per template key, the non-allocating programs its bindings share, those
    # prepared from its ordinary kernels and those a selecting caller prepared
    # in their place.
    vectorizations::Dict{_ShapeKey,_BoundVectorizations}
    # The `(select, template key)` pairs whose bindings take the non-allocating
    # program: a caller selecting with `select` (`_NonallocatingSelection`)
    # chose it before any ordinary template of the key was built.
    selected::Set{Any}
    # The data-prefix programs of bindings whose frontend keeps a data store
    # (`_data_prefix!`).
    prefixes::_PrefixPrograms
end

# The entry of a bound port set whose speculative arm nodes in `refused` stay
# in their arms (`_partial_speculate_bound`), and whose terms of loops in
# their loops (`_partial_split_loops`).
function _bound_entry(p::Plan, @nospecialize(ports), refused = Set{Any}())
    # Keep a cell's single-use argument producer inside the cell before bound
    # specialization can split a guarded producer into materialized arms.
    bound_values = _alias_bound_ports(p, _value_vector(ports))
    p = _fuse_authored_plate_chains(_grouped_sum_candidates(p, bound_values); cells_only = true)
    p = _partial_split_bound(_normalize_plate_folds(p), bound_values)
    p, loop_terms = _partial_split_loops(p, bound_values, refused)
    p, speculative = _partial_speculate_bound(p, bound_values, refused)
    merge!(speculative, loop_terms)
    p = _partial_bound_statistics(p, bound_values)
    # A stored fit reads no row, so it is found before rows are joined.
    p = _compact_row_plan(p, bound_values)
    p = _partial_index_runs(p, bound_values)
    p = _partial_indexed_reads(p, bound_values)
    p, due = _binding_checks(p, bound_values)
    boundary = _partial_boundary(p, bound_values, due)
    prefix = isempty(boundary.constants) ? nothing :
             _prepare_plan(_partial_prefix_plan(p, boundary))
    plates = any(r -> r.op isa Union{_AuthoredPlateOp,_AuthoredPlateCellOp} ||
                      _grouped_sum_choice(r), boundary.residual)
    _BoundEntry(p, boundary, prefix, plates, _partial_index_run_slots(p.graph,boundary),
                Dict{_ShapeKey,Vector{Recipe}}(), Dict{_ShapeKey,Any}(),
                Dict{_ShapeKey,_PlateRewrites}(), speculative,
                Dict{_ShapeKey,_BoundVectorizations}(), Set{Any}(), _PrefixPrograms())
end

_bound_hoisted(entry::_BoundEntry, @nospecialize(data::Tuple)) =
    entry.prefix === nothing ? () :
    _partial_prefix_values(entry.boundary.constants, entry.prefix(data...))

# Fuse the value-independent residual once per plate class and types of the
# hoisted constants. Treat the constants as HAVE while fusing: they are inputs
# to the residual, and the cached recipe tail must never contain a binding's
# `_BoundConstant` values. Their types are evidence, though: a plate composes
# into its reader only if it is known to have an axis
# (`_compose_authored_plates`), and a location whose only vector is an untyped
# bound column has no other proof. It stayed a plate of its own, and a law that
# branches on the counts was split by row around the stored location, which both
# arms read back through lists of rows.
function _bound_fused_residual(entry::_BoundEntry, cache,
                               @nospecialize(classes::Tuple), @nospecialize(hoisted::Tuple))
    b = entry.boundary
    # A loop before a locked block: a closure over `hoisted` would compile once
    # per program.
    have_types = Dict{ValueId,Any}()
    for (i, v) in enumerate(b.constants)
        have_types[canon_id(entry.plan.graph, v.id)] = typeof(getfield(hoisted, i))
    end
    key = _ShapeKey((classes, typeof(hoisted)))
    @lock cache.lock begin
        found = get(entry.fused, key, nothing)
        found === nothing || return found
        narrowed = _partial_narrow_plate_inputs(entry.plan, b, classes)
        skeleton = _partial_subplan(entry.plan, vcat(b.remaining, b.constants),
                                    entry.plan.want, narrowed)
        entry.fused[key] = _fuse_authored_plate_chains(skeleton; have_types).recipes
    end
end

# One binding's residual plan, and the plan the inner-plate pass specialized
# from it (the same object when the pass left it alone, or did not run).
function _bound_residual(entry::_BoundEntry, cache,
                         @nospecialize(hoisted), @nospecialize(classes::Tuple), context = nothing)
    entry.plates || return nothing, nothing, ()
    b = entry.boundary
    residual = _partial_residual_plan(entry.plan, b, hoisted,
                                      _bound_fused_residual(entry, cache, classes, hoisted))
    # Made outside the lock: a closure over `hoisted` would compile once per width.
    rewrite_key = _ShapeKey((classes, typeof(hoisted)))
    rewrites = @lock cache.lock get!(_PlateRewrites, entry.rewrites, rewrite_key)
    specialized, signature = _partial_inner_plates(residual,
        _partial_known_values(entry.plan, b, hoisted), rewrites, b.one_object, context)
    residual, specialized, signature
end

# The residual plan `_bound_residual` built, or, where the inner-plate pass did
# not run, the plain one. Its callers take `residual` unspecialized, and this
# dispatch keeps the plan a concrete `Plan` after the call: reassigning the
# `Any` argument instead made every later call in `_bound_rebind` a dynamic
# dispatch (snag first-rebinding-64d82bfc).
_bound_residual_plan(::_BoundEntry, residual::Plan, @nospecialize(hoisted)) = residual
_bound_residual_plan(entry::_BoundEntry, ::Nothing, @nospecialize(hoisted)) =
    _partial_residual_plan(entry.plan, entry.boundary, hoisted)

# The positions, among a plan's constants, of those its kernel reads. The
# lowering drops a constant no operation reads: a plate operand its cell does
# not read leaves the plan with the work only it needed
# (`_drop_unread_plate_operands!`), such as a bound vector whose entries the
# inner-plate pass cached per cell. Such a constant has no slot to rebind, and
# the template key, which fixes the plan up to its constants, drops it for
# every binding. Refuse reuse if the table still holds an unread value.
function _bound_tables(@nospecialize(recipes::Tuple), @nospecialize(table::Tuple),
                       constants::Vector{Recipe})
    read = Int[]
    for (j, c) in enumerate(constants)
        if _any_of(x -> x === c, recipes)
            push!(read, j)
        else
            value = c.op.value
            _any_of(x -> x === value, table) && return nothing
        end
    end
    used = constants[read]
    lowered = _rebind_table(recipes, used)
    lowered === nothing && return nothing
    values = _constants_rebind_table(table, lowered.slots, used)
    values === nothing && return nothing

    # Direct slots have been cleared. The only other fixed constants are
    # written indices and dimensions, and the one-row axis of a cell. Any
    # other constant needs a way to rebuild it from this plan's own data.
    derived = _DerivedSlot[]
    for (slot, r) in enumerate(lowered.fixed)
        r isa Recipe && r.op isa _BoundConstant || continue
        value = r.op.value
        value isa Int && value === r.source && continue
        value === 1:1 && r.source === nothing && continue
        d = r.source
        d isa _ConstantDerivation && Base.issingletontype(typeof(d.make)) || return nothing
        input = findfirst(c -> c === d.input, constants)
        input === nothing && return nothing
        values.fixed[slot] === value || return nothing
        push!(derived, _DerivedSlot(slot, input, d.make, r.id, only(r.outputs)))
        lowered.fixed[slot] = values.fixed[slot] = nothing
    end
    (; read, derived, lowered, values)
end

# Rebuild the table entry and its readable recipe from the same result.
# Non-allocating kernels have no readable recipe table.
function _refill_derived!(table, lowered, derived, constants)
    for d in derived
        input = constants[d.input]
        value = _runtime_call(d.make, input.op.value)
        table[d.slot] = value
        lowered === nothing ||
            (lowered[d.slot] = _derived_constant(d.id, d.output, input, d.make, value))
    end
end

# A template key whose bindings take the non-allocating program, chosen by a
# selecting caller (`_NonallocatingSelection`) before its ordinary program was
# built (`_BoundEntry.selected`): later bindings place their constants in the
# non-allocating template `vectorizations` keeps, and the ordinary program is
# never lowered again.
struct _NonallocatingChoice
    vectorizations::_BoundVectorizations
end

# The first binding of a template key: the ordinary preparation, capturing
# the template when each of the constants its kernel reads fills exactly its
# own operation-table slot. Returns the template (or `nothing`) and this
# binding's kernel. `vectorizations` are the key's, shared with any
# non-allocating program its bindings prepare. Where `selection` takes the
# non-allocating program (`prepare`'s `_nonallocating`), it returns that
# choice and the non-allocating kernel.
function _bound_build(entry::_BoundEntry, @nospecialize(residual),
                      @nospecialize(hoisted), @nospecialize(passes),
                      @nospecialize(exemplars), vectorizations::_BoundVectorizations,
                      @nospecialize(selection))
    plan = _bound_residual_plan(entry, residual, hoisted)
    kernel = prepare(plan; passes = passes, exemplars, _nonallocating = selection === nothing ?
        nothing : _NonallocatingSelection(selection.select, vectorizations))
    kernel isa NonAllocatingKernel && return _NonallocatingChoice(vectorizations), kernel
    constants = _bound_constants(plan)
    slots = _bound_tables(kernel.lowered_recipes, kernel.constants, constants)
    slots === nothing && return nothing, kernel
    kernel = _rebinding_kernel(kernel, vectorizations)
    isempty(constants) && return kernel, kernel
    callables = Any[kernel.callables...]
    _BoundTemplate(kernel.f, slots.values, callables, kernel.inputs, kernel.outputs, kernel.ast,
                   slots.lowered, vectorizations, slots.read, slots.derived, length(constants),
                   _exact_signature(kernel), kernel.simplify), kernel
end

# `kernel`, linked to the vectorizations its template's bindings share.
function _rebinding_kernel(@nospecialize(kernel::PreparedKernel),
                           vectorizations::_BoundVectorizations)
    _prepared_kernel(kernel.f, kernel.constants, kernel.callables, kernel.inputs,
                     kernel.outputs, kernel.plan, kernel.ast, kernel.lowered_recipes;
                     exact_signature = _exact_signature(kernel),
                     rebinding = vectorizations, simplify = kernel.simplify)
end

# A later binding of a residual whose constants do not fill their own slots:
# compilation on the cached plan and prefix.
function _bound_rebind(entry::_BoundEntry, ::Nothing, @nospecialize(residual),
                       @nospecialize(hoisted), @nospecialize(passes),
                       @nospecialize(exemplars))
    prepare(_bound_residual_plan(entry, residual, hoisted); passes = passes, exemplars)
end

# A later binding of a key whose bindings take the non-allocating program.
_bound_rebind(entry::_BoundEntry, choice::_NonallocatingChoice, @nospecialize(residual),
              @nospecialize(hoisted), @nospecialize(passes), @nospecialize(exemplars)) =
    _prepare_selected_nonallocating(_NonallocatingSelection(nothing, choice.vectorizations),
        _bound_residual_plan(entry, residual, hoisted), exemplars, passes)

# A residual that reads no hoisted value is one kernel for every binding.
_bound_rebind(::_BoundEntry, @nospecialize(kernel::PreparedKernel), @nospecialize(residual),
              @nospecialize(hoisted), @nospecialize(passes), @nospecialize(exemplars)) = kernel

# A later binding of the same key: the same compiled callable over its own
# constants.
function _bound_rebind(entry::_BoundEntry, template::_BoundTemplate,
                       @nospecialize(residual), @nospecialize(hoisted),
                       @nospecialize(passes), @nospecialize(exemplars))
    plan = _bound_residual_plan(entry, residual, hoisted)
    constants = _bound_constants(plan)
    # The key fixes the plan up to its constants; a different count would mean
    # it does not, and the ordinary preparation is the safe answer.
    length(constants) == template.count || return prepare(plan; passes = passes, exemplars)
    used = constants[template.read]
    table = _rebound_table(template.constants, Any[c.op.value for c in used])
    callables = _executable_callables(template.callables)
    lowered = _rebound_table(template.lowered, used)
    _refill_derived!(table, lowered, template.derived, constants)
    _executed_prepared_kernel(template.f, Tuple(table), callables, template.inputs,
                              template.outputs, plan, template.ast, Tuple(lowered),
                              template.exact_signature, template.vectorizations, template.simplify)
end

# `prepare_nonallocating` of a prepared kernel. A kernel a bound template
# produced (`k.rebinding`) shares its non-allocating program with the other
# bindings of that template, per exemplar signature, passes and settings: the
# first binding lowers and compiles it, and keeps it without its constants
# when each constant its program reads fills exactly its own slot; later
# bindings place their constants there. Any other kernel prepares afresh.
_prepare_nonallocating_rebinding(@nospecialize(k::PreparedKernel), p::Plan, cache_apply;
                                 have_types = nothing, exact_signature::Bool = false,
                                 passes = ()) =
    _with_branch_arms(_has_all_arm_plates(getfield(k, :ast)) ? :all : nothing) do
        _prepare_nonallocating_shared(getfield(k, :rebinding), p, cache_apply; have_types,
                                      exact_signature, passes)
    end

# The non-allocating program of `p`, shared through `vectorizations` (a bound
# template's `_BoundVectorizations`) with the template's other bindings, or
# prepared afresh without them.
function _prepare_nonallocating_shared(@nospecialize(vectorizations), p::Plan, cache_apply;
                                       have_types = nothing, exact_signature::Bool = false,
                                       passes = ())
    vectorizations isa _BoundVectorizations &&
        all(pass -> Base.issingletontype(typeof(pass)), passes) ||
        return _prepare_nonallocating(p, cache_apply; have_types, exact_signature, passes)
    key = (:nonallocating, have_types, exact_signature, Tuple(_pass_key(q) for q in passes),
           cache_apply, _simplify(), _bound_statistics(), _branch_arms(), _plan_mode(), _plate_reverse_lowering(),
           _type_stability(), _type_stability_level(), _readonly_slices_enabled())
    constants = _bound_constants(p)
    template = @lock vectorizations.lock get(vectorizations.products, key, _UnbuiltTemplate())
    template isa _NonallocTemplate && length(constants) == template.count &&
        return _nonalloc_rebind(template, p, constants)
    recipes = Ref{Any}(nothing)
    kernel = _prepare_nonallocating(p, cache_apply; have_types, exact_signature, passes,
                                    lowered_recipes = recipes)
    if template isa _UnbuiltTemplate
        built = _nonalloc_template(kernel, recipes[], constants)
        @lock vectorizations.lock get!(vectorizations.products, key, built)
    end
    kernel
end

# The template of a binding's non-allocating kernel, or `nothing` when one of
# the constants its program reads does not fill exactly its own slot of the
# lowered recipes and constants table, or an unread constant's value is still
# in the table: then every binding prepares afresh.
function _nonalloc_template(@nospecialize(kernel::NonAllocatingKernel),
                            @nospecialize(recipes::Tuple), constants::Vector{Recipe})
    table = getfield(kernel, :constants)
    slots = _bound_tables(recipes, table, constants)
    slots === nothing && return nothing
    S = (typeof(kernel)::DataType).parameters[8]
    _NonallocTemplate(getfield(kernel, :f), slots.values,
                      getfield(kernel, :callables), deepcopy(getfield(kernel, :caches)),
                      getfield(kernel, :cache_apply), getfield(kernel, :inputs),
                      getfield(kernel, :outputs), getfield(kernel, :ast), slots.read, slots.derived,
                      length(constants), S)
end

function _nonalloc_rebind(t::_NonallocTemplate, p::Plan, constants::Vector{Recipe})
    values = Any[c.op.value for c in constants[t.read]]
    table = _rebound_table(t.constants, values)
    _refill_derived!(table, nothing, t.derived, constants)
    _nonallocating_kernel(t.signature, t.f, Tuple(table), t.callables, _runtime_call(deepcopy, t.caches)::Tuple,
                          t.cache_apply, t.inputs, t.outputs, p, t.ast)
end

# Normalize the public `bound` kwarg — one `Value => data` pair or an
# iterable of them — into the ports, as one vector whatever their number
# (`_value_list`), and a tuple of their values.
_partial_bound_pairs(bound::Pair{<:Value}) = (Value[first(bound)], (last(bound),))
Base.@nospecializeinfer function _partial_bound_pairs(@nospecialize(bound))
    ports = Value[]
    data = Any[]
    for entry in bound
        entry isa Pair{<:Value} || throw(ArgumentError(
            "bound entries must be `Value => data` pairs, got $(repr(entry))"))
        push!(ports, first(entry))
        push!(data, last(entry))
    end
    ports, Tuple(data)
end

# Check agreement in caller order, even for distinct slots of one alias
# class. A plan already has its own slots. Before planning, _have_sig gives
# the identities of the requested slots, also used in the cache key.
Base.@nospecializeinfer function _partial_unique_bound(g::Graph, ports::Vector{Value},
                                                      @nospecialize(data::Tuple); slots = nothing)
    length(ports) < 2 && return ports, data, slots
    positions = Dict{ValueId,Int}()
    kept = Set{ValueId}()
    keep = Int[]
    for (i, port) in enumerate(ports)
        cid = canon_id(g, port.id)
        prior = get(positions, cid, 0)
        if prior == 0
            positions[cid] = i
        else
            a, b = data[prior], data[i]
            (a === b || (typeof(a) === typeof(b) && isequal(a, b))) ||
                throw(ArgumentError("bound port $(port.name) has conflicting values " *
                    "for the same canonical port"))
        end
        key = slots === nothing ? cid : slots[i]
        if !(key in kept)
            push!(kept, key)
            push!(keep, i)
        end
    end
    # A cached prefix takes positional arguments. Use a stable slot order
    # for both the key and its arguments, independent of pair iteration order.
    if slots !== nothing && !issorted(slots)
        sort!(keep; by = i -> slots[i])
    elseif length(keep) == length(ports)
        return ports, data, slots
    end
    ordered = Any[]
    for i in keep
        push!(ordered, getfield(data, i))
    end
    ports[keep], Tuple(ordered), slots === nothing ? nothing : slots[keep]
end

"""
    _partial_apply(p::Plan, bound) -> Plan

Apply the partial-evaluation pre-pass when `bound` is non-empty; otherwise
return `p` unchanged (the no-flag path stays byte-identical). `bound` is one
`Value => data` pair or an iterable of them.
"""
function _partial_apply(p::Plan, bound; _data_cache = nothing)
    bound === () && return p
    ports, data = _partial_bound_pairs(bound)
    isempty(ports) && return p
    partial_evaluation(p, ports, data; _data_cache)
end
