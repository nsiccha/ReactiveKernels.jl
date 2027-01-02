# Graph composition and preparation caching (gist §13, §17).

# The name under which released versions of the exporter packages call it.
_emission_graph_copy(g::Graph) = _graph_copy(g)

# Composition joins equivalence classes, not directed alias dictionaries:
# two valid fragments can choose opposite representatives of the same class.
# Compress paths iteratively while joining so those choices cannot create a
# cycle or make a long chain consume the call stack.
function _compose_alias_root!(aliases::Dict{ValueId,ValueId}, id::ValueId)
    root = id
    while haskey(aliases, root)
        root = aliases[root]
    end
    while id != root
        parent = aliases[id]
        aliases[id] = root
        id = parent
    end
    root
end

"""
    compose(graphs...) -> Graph

Merge several graphs into one. Because `Value` identities are process-global,
a value shared between fragments is automatically the same node in the result —
composition preserves stable value identity with no explicit port mapping
(gist §13). Structural-CSE aliases are carried over and duplicate recipes across
fragments coalesce.
"""
function compose(gs::Graph...)
    out = Graph()
    for g in gs
        for value in values(g.values)
            _register!(out, value)
        end
        for (source, target) in g.aliases
            source_root = _compose_alias_root!(out.aliases, source)
            target_root = _compose_alias_root!(out.aliases, target)
            source_root == target_root || (out.aliases[source_root] = target_root)
        end
        append!(out.checks, g.checks)
    end
    for id in keys(out.aliases)
        _compose_alias_root!(out.aliases, id)
    end
    for g in gs
        for r in g.recipes
            add!(out; inputs = r.inputs, outputs = r.outputs, op = r.op,
                 cost = r.cost, cse_key = r.cse_key, effectful = r.effectful,
                 source = r.source)
        end
    end
    out
end

"""
    PreparationCache()

A cache of prepared kernels keyed by graph identity+version and the ordered,
canonicalized have/want signature plus pass identities (gist §17). Cache lookup
happens only in `prepare!` and, in the graph's own cache, in a positional call
of a `KernelSpec` and in `prepare(…; bound = …)`, never inside a prepared
kernel; a graph mutation bumps its version and so cannot return a stale kernel.

A bound preparation (`prepare!(cache, …; bound = …)`) is cached one level
deeper: the planned boundary, the compiled data-only prefix and the compiled
residual body are kept per graph version, have/want/pass signature and bound
PORT set, so every later binding of new values of the same types to the same
ports pays only the prefix's execution (the bound-data mathematics) and a
fresh constant table. The boundary and the prefix are keyed on the PORTS, not
on the bound values or their types, so data of any type reuses them. The
residual is kept per type of the values it reads. Those are what the prefix
hands on and what lowering adds, not always the data as given: two plan structs
share a residual if the prefix makes values of the same types from both. The
first binding that gives it other types, such as an `Int` vector for a
`Float64` one, lowers the residual once more, since preparation decides from
those types, for example, whether a called kernel's argument check can fail,
which arm of a branch a cell takes and whether a declared output converts its
cells. A later binding of types seen before reuses its residual. The length
of a `Vector` is no part of its type and does not matter; the length of a
tuple and the size of a static array are. A lazy branch on a hoisted constant
stays a per-call branch and follows each binding's value. Two kinds of residual
are lowered at every binding: one whose plates are split by the bound values
themselves, and one that holds something that lowering made from the bound
data, as the stored rows of a sparse matrix that a cell reads. The caller owns
the cache, which grows with the distinct boundaries and the distinct types
bound through it; nothing is evicted. It retains no bound values. Rebinding is
not specialized on the graph's kernel types, so a graph's first rebinding in a
process compiles nothing once any graph has rebound. Lookups and first-time
preparations hold the cache's lock, so one cache may serve concurrent tasks.

Plain `prepare(g; …, bound)` and `prepare(spec; …, bound)` reuse the same
bound entries through a cache the graph itself holds (see
[`prepare`](@ref)); a caller-owned cache gives those entries an explicit
lifetime instead, independent of the graph's.
"""
struct PreparationCache
    kernels::Dict{Any,PreparedKernel}
    bound::Dict{Any,_BoundEntry}
    lock::ReentrantLock
    # Per graph and version, its authored declarations by value class
    # (`_bound_declarations!`). Not an entry: `length` does not count it.
    declarations::Dict{Any,_AuthoredDeclarationIndex}
end
PreparationCache() = PreparationCache(Dict{Any,PreparedKernel}(),
                                      Dict{Any,_BoundEntry}(), ReentrantLock(),
                                      Dict{Any,_AuthoredDeclarationIndex}())

Base.length(c::PreparationCache) = length(c.kernels) + length(c.bound)

# A loop, not a generator over the (heterogeneous) value tuple, which
# allocated at every element of a rebinding's three signatures; and over
# `_value_iter`, which compiles once for every selection width. A vector, not a
# tuple: a cache key holding an `NTuple{N,ValueId}` compiled the cache's `get`
# and `setindex!` again for every width (8 s at 655 ports).
Base.@nospecializeinfer function _sig(g::Graph, @nospecialize(vs))
    ids = ValueId[]
    for v in _value_iter(vs)
        push!(ids, canon_id(g, (v::Value).id))
    end
    ids
end
_pass_key(pass) = Base.issingletontype(typeof(pass)) ? typeof(pass) : objectid(pass)

function _have_sig(g::Graph, have, ports = have)
    isempty(g.aliases) && return _sig(g, ports)
    groups = _have_alias_groups(g, have)
    requested = Set(v.id for group in values(groups) for v in group)
    ids = ValueId[]
    for v in _value_iter(ports)
        cid = canon_id(g, v.id)
        group = get(groups, cid, nothing)
        id = if group === nothing || length(group) == 1
            cid
        else
            v.id in requested ? v.id : first(group).id
        end
        push!(ids, id)
    end
    ids
end

# Set while `partition_plan_kernel(spec; …)` prepares: the lowering emits the
# plan's body instead of the kernel's.
const _PLAN_MODE = :ReactiveKernels_partition_plan_mode
_plan_mode() = get(task_local_storage(), _PLAN_MODE, false)
# The exemplars `prepare` received, one value per HAVE port in order, while it
# lowers: the plan typing evaluates the plan on them (`_partition_plan_type`).
const _PLAN_EXEMPLARS = :ReactiveKernels_partition_plan_exemplars
# The record: the exemplars, and the plan port's position and type once the
# lowering has typed it (`typed`), which replaces the port's exemplar type
# (`Nothing`) in the kernel's exact signature.
struct _PlanExemplars
    exemplars::Tuple
    typed::Base.RefValue{Any}
end
_plan_exemplar_record(::Nothing) = nothing
_plan_exemplar_record(exemplars::Tuple) = _PlanExemplars(exemplars, Ref{Any}(nothing))
_plan_exemplars() = get(task_local_storage(), _PLAN_EXEMPLARS, nothing)
_with_plan_exemplars(f, ::Nothing) = f()
_with_plan_exemplars(f, record::_PlanExemplars) =
    task_local_storage(f, _PLAN_EXEMPLARS, record)
_plan_typed_exemplars(types, ::Nothing) = types
function _plan_typed_exemplars(types, record::_PlanExemplars)
    typed = record.typed[]
    typed === nothing && return types
    position, T = typed
    Tuple(i == position ? T : t for (i, t) in enumerate(types))
end

"""
    prepare!(cache, g; have, want, passes=(), bound=(), type_stability=nothing, type_stability_level=nothing, unbound_names=nothing) -> PreparedKernel

Like `prepare`, but reuses a cached kernel when the same graph version and
effective have/want/pass signature has been prepared before under the same
`type_stability`, `type_stability_level` and `unbound_names` (see [`prepare`](@ref)).

With a non-empty `bound` (one `Value => data` pair or an iterable of them, as
for `prepare`), the returned kernel is the same residual kernel `prepare(g;
have, want, passes, bound)` builds, over the remaining HAVE ports. The cache
keeps the plan and the prepared prefix for the same ports, and the compiled
residual per type of the values it reads, so repeating the call with new data
of the same types runs only the prefix on that data, but for the two kinds of
kernels that [`PreparationCache`](@ref) names. A residual whose
inner authored plates cache bound-only cell values shares its compiled body
across bindings with the same caching decisions. A plate split by a
data-bound branch shares it across bindings whose rows take the same arms,
whatever rows take them and however many there are. A plate folded to a
bind-time value still specializes the residual per binding.
"""
function prepare!(cache::PreparationCache, g::Graph; have = (), want = (),
                  passes = (), bound = (), on_error = nothing, type_stability = nothing,
                  type_stability_level = nothing, unbound_names = nothing,
                  branch_arms = nothing, simplify = nothing, bound_statistics = nothing)
    # One type for every selection's width before the closures capture them.
    haves, wants, binding = _value_list(have), _value_list(want), _bound_list(bound)
    _with_unbound_names(unbound_names) do
    _with_branch_arms(branch_arms) do
    _with_settings(simplify, bound_statistics) do
        _with_type_stability(type_stability, type_stability_level) do
            binding === () || return _prepare_bound!(cache, g, haves, wants, passes, binding,
                                                     objectid(g); on_error)
            _prepare_unbound!(cache, g, haves, wants, passes, objectid(g); on_error)
        end
    end
    end
    end
end

# The key of `g`'s unbound kernel for one boundary, given its have and want
# signatures (`_sig`). `graph_key` as for `_prepare_bound!`: `nothing` in the
# graph's own cache, where a positional `KernelSpec` call keeps its kernel
# (authoring.jl). The settings it reads are the effective ones of the
# enclosing preparation, so a call under another setting prepares its own
# kernel.
# A positional KernelSpec call (graph_key === nothing) executes its stored
# program. Keep a slot for the project default and one for each explicit
# override. Lowering reads the preference when building the default program;
# a direct cache hit need not scan the environment's preference files.
# Explicit preparations continue to key on the effective preference.
_unbound_plate_mode(graph_key) = _plate_reverse_lowering()
# An override is keyed by what lowering reads of it: `:vector` lowers as `false`.
function _unbound_plate_mode(::Nothing)
    setting = get(task_local_storage(), _PLATE_REVERSE_SCOPE, nothing)
    setting === nothing ? nothing : setting === true
end
# The type of every key `_unbound_key` builds, written once. The key asserts
# it and the `isequal` directives below are built from it, so a field added
# to the key without its type here fails every preparation instead of leaving
# the directives a field short: the bound key's directive missed two fields
# that way, and a process's first rebinding compiled the key comparison.
# `G` is the graph key, `P` the pass keys, `O` the error policy and `M` the
# plate mode.
const _UnboundKey{G,P,O,M} = Tuple{G,Int,Vector{ValueId},Vector{ValueId},P,O,
                                   Symbol,Symbol,Symbol,Bool,Bool,Symbol,M}
Base.@nospecializeinfer _unbound_key(g::Graph, graph_key, have_sig::Vector{ValueId},
                                     want_sig::Vector{ValueId}, @nospecialize(passes),
                                     on_error) =
    (graph_key, g.version, have_sig, want_sig, Tuple(_pass_key(p) for p in passes),
     on_error, _type_stability(), _type_stability_level(), _unbound_names(), _plan_mode(),
     _simplify(), _branch_arms(), _unbound_plate_mode(graph_key))::_UnboundKey

# The unbound kernel of `g` for one boundary, prepared at the first lookup of
# its key.
function _prepare_unbound!(cache::PreparationCache, g::Graph, @nospecialize(haves),
                           @nospecialize(wants), @nospecialize(passes), graph_key;
                           on_error = nothing)
    key = _unbound_key(g, graph_key, _have_sig(g, haves), _sig(g, wants), passes, on_error)
    @lock cache.lock begin
        kernel = get(cache.kernels, _untyped(key), nothing)
        if kernel === nothing
            kernel = prepare(g; have = haves, want = wants, passes = passes,
                             on_error = on_error)
            cache.kernels[_untyped(key)] = kernel
        end
        kernel
    end
end

# WeakKeyDict's key finalizers retain the table itself. A table whose values
# refer back to this graph would therefore root the graph for the binding's
# lifetime. One cleanup token per binding instead holds weak references to
# its payload slots. Registering a callback per graph would itself accumulate
# finalizers on a long-lived binding, even after those graphs were collected.
mutable struct _GraphBindingCaches
    entries::Dict{UInt,Vector{Tuple{WeakRef,Base.RefValue{Any}}}}
    cleanup_at::Int
    identity::UInt
end
function _GraphBindingCaches()
    table = _GraphBindingCaches(Dict{UInt,Vector{Tuple{WeakRef,Base.RefValue{Any}}}}(), 16, 0)
    table.identity = objectid(table)
    table
end

mutable struct _GraphBindingOwner
    entries::Vector{WeakRef}
    identity::UInt
    cleanup_at::Int
end

function _release_graph_bindings!(owner::_GraphBindingOwner)
    # Finalizers must not acquire locks or mutate the graph's dictionary.
    for value_ref in owner.entries
        value = value_ref.value
        value === nothing || (value[] = nothing)
    end
    nothing
end

function _initialize_graph_binding_owner!(owner::_GraphBindingOwner)
    empty!(owner.entries)
    owner.identity = objectid(owner)
    owner.cleanup_at = 16
    finalizer(_release_graph_bindings!, owner)
    owner
end

_GraphBindingOwner() =
    _initialize_graph_binding_owner!(_GraphBindingOwner(WeakRef[], 0, 0))

# Julia's `deepcopy` makes a `WeakRef` that the collector neither registers nor
# clears (JuliaLang/julia#62597): once what it names is collected, the copy
# points into freed memory. A per-worker copy that shared its binding (BRM's
# `copy_laplace`) copied the binding's owner into an object only such a
# reference reached, and a copy of the copy segfaulted (snag
# `deep-copy-the-pr-be6c686e`). Make each copied reference with the
# constructor, which registers it, naming the copy of its target.
_deepcopy_weakref(ref::WeakRef, stackdict::IdDict) =
    WeakRef(Base.deepcopy_internal(ref.value, stackdict))

# The copied graph holds its copied binding values, as the original holds its
# own: a binding copied with it may refer to them only weakly. The table keeps
# the original's identity, so its first lookup retakes it as after
# serialization.
function Base.deepcopy_internal(x::_GraphBindingCaches, stackdict::IdDict)
    haskey(stackdict, x) && return stackdict[x]::_GraphBindingCaches
    y = _GraphBindingCaches(empty(x.entries), x.cleanup_at, x.identity)
    stackdict[x] = y
    for (id, bucket) in x.entries
        y.entries[id] = Tuple{WeakRef,Base.RefValue{Any}}[
            (_deepcopy_weakref(ref, stackdict),
             Base.deepcopy_internal(value, stackdict)::Base.RefValue{Any})
            for (ref, value) in bucket]
    end
    y
end

# A copied owner is a new owner, with its own identity and finalizer. The
# entries it would copy are values of the original's tables, which the copy
# does not use.
function Base.deepcopy_internal(x::_GraphBindingOwner, stackdict::IdDict)
    haskey(stackdict, x) && return stackdict[x]::_GraphBindingOwner
    stackdict[x] = _GraphBindingOwner()
end

# The bound preparations plain `prepare(g; bound)` reuses, and the unbound
# kernel a positional `KernelSpec` call runs. The graph holds them,
# so they live exactly as long as it does, and a mutation (a new version)
# starts afresh rather than keeping entries no lookup can reach. Program keys
# leave out the graph's identity, which is implicit, and name each (singleton)
# pass by its type, preserving those entries across package images.
struct _GraphPreparations
    version::Int
    cache::PreparationCache
    # Binding-owned values are separate from the value-independent program
    # cache. The graph owns them; a dead binding must not keep its values here.
    bindings::_GraphBindingCaches
end

const _GRAPH_PREPARATIONS_LOCK = ReentrantLock()

function _graph_preparations_entry(g::Graph)
    memo = g.preparations
    memo isa _GraphPreparations && memo.version == g.version && return memo
    g.preparations = _GraphPreparations(g.version, PreparationCache(), _GraphBindingCaches())
end

function _graph_preparations(g::Graph)
    lock(_GRAPH_PREPARATIONS_LOCK) do
        _graph_preparations_entry(g).cache
    end
end

# The owner must not be referenced by the stored value. Graph references in
# that value are safe: the graph/cache cycle has no external root once the
# graph's consumer is discarded.
function _graph_binding_cache(make, g::Graph, owner::_GraphBindingOwner)
    lock(_GRAPH_PREPARATIONS_LOCK) do
        owner.identity == objectid(owner) || _initialize_graph_binding_owner!(owner)
        table = _graph_preparations_entry(g).bindings
        # Identity keys and finalizers do not survive copying or serialization.
        # Retake only these binding caches; the graph's program cache is intact.
        if table.identity != objectid(table)
            empty!(table.entries)
            table.cleanup_at = 16
            table.identity = objectid(table)
        end
        entries = get!(Vector{Tuple{WeakRef,Base.RefValue{Any}}}, table.entries, objectid(owner))
        for (ref, value) in entries
            ref.value === owner && return value[]
        end
        # A graph can also outlive many bindings. Amortize its weak-key sweep
        # over registrations, not over every finalizer or cache hit.
        if length(table.entries) >= table.cleanup_at
            for (id, bucket) in table.entries
                filter!(entry -> first(entry).value !== nothing, bucket)
                isempty(bucket) && delete!(table.entries, id)
            end
            table.cleanup_at = max(16, 2length(table.entries))
            entries = get!(Vector{Tuple{WeakRef,Base.RefValue{Any}}}, table.entries, objectid(owner))
        else
            # Recycled identities must not accumulate dead entries in a bucket.
            filter!(entry -> first(entry).value !== nothing, entries)
        end
        value = Ref{Any}(make())
        # Sweep only after enough registrations to pay for the traversal.
        # Scanning on every miss would be quadratic for retained catalogues;
        # doubling the live length gives amortized constant cleanup work.
        if length(owner.entries) >= owner.cleanup_at
            filter!(entry -> entry.value !== nothing, owner.entries)
            owner.cleanup_at = max(16, 2length(owner.entries))
        end
        push!(owner.entries, WeakRef(value))
        push!(entries, (WeakRef(owner), value))
        value[]
    end
end

# Whether plain `prepare(g; bound, passes)` goes through the graph's cache: a
# non-empty binding whose passes keep one identity across calls. A pass built
# afresh per call (a closure over request data) would key a new entry on every
# call, so such a preparation is not retained.
function _reuses_bound_preparation(@nospecialize(bound), @nospecialize(passes))
    bound === () && return false
    _all_of(pass -> Base.issingletontype(typeof(pass)), passes) || return false
    # Whether there is any pair, without building the pairs `_prepare_bound!`
    # builds (and checks) again.
    bound isa Pair || !isempty(bound)
end

_graph_bound_preparation(g::Graph, @nospecialize(have), @nospecialize(want),
                         @nospecialize(passes), @nospecialize(bound), on_error = nothing;
                         _data_cache = nothing, exemplars = nothing,
                         _nonallocating = nothing) =
    _prepare_bound!(_graph_preparations(g), g, have, want, passes, bound, nothing;
        on_error, _data_cache, exemplars, nonallocating = _nonallocating)

# The exemplars' part of a bound key: their call signature, or `nothing`.
# Exemplars type the residual's remaining HAVE ports, so a binding prepared on
# them never serves another signature; their values do not enter the key.
_bound_exemplar_key(::Nothing) = nothing
_bound_exemplar_key(@nospecialize(exemplars::Tuple)) = Tuple{map(typeof, exemplars)...}
_bound_exemplar_key(@nospecialize(exemplars)) = throw(ArgumentError(
    "prepare exemplars must be a tuple in positional HAVE order"))

# The authored declarations every binding of `g` is checked against
# (`_check_authored_bound`), read from the graph's values at the first bound
# preparation of this graph version through `cache` and kept beside its plans:
# a rebinding then checks each bound port in one lookup. Reading every value
# of the graph once per bound port instead took 1.6 of the 2.2 ms of a
# rebinding of 40 declared ports on a graph of 881 values, and 7.8 of 8.9 ms
# with 160 ports and 1121 values (snag rk-prepare-rebin-ce03e635). `graph_key`
# as for `_prepare_bound!`.
# Its key's type, as `_UnboundKey` is the unbound key's.
const _DeclarationKey{G} = Tuple{G,Int}
function _bound_declarations!(cache::PreparationCache, g::Graph, graph_key)
    key = (graph_key, g.version)::_DeclarationKey
    @lock cache.lock begin
        declarations = get(cache.declarations, key, nothing)
        if declarations === nothing
            declarations = _authored_declarations(g)
            cache.declarations[key] = declarations
        end
        declarations
    end
end

# The type of every key `_prepare_bound!` builds, as `_UnboundKey` is the
# unbound key's: `G` is the graph key, `P` the pass keys, `O` the error policy
# and `E` the exemplars' signature (`_bound_exemplar_key`).
const _BoundKey{G,P,O,E} = Tuple{Symbol,G,Int,Vector{ValueId},Vector{ValueId},
                                 Vector{ValueId},P,O,Symbol,Symbol,Symbol,Bool,Bool,Symbol,
                                 Bool,Bool,E,Bool,Bool}

# `graph_key` names the graph in a caller-owned cache (its `objectid`), and is
# `nothing` in the graph's own cache. `exemplars`, one value per remaining
# HAVE port, type the residual as an uncached `prepare(…; exemplars)` types it.
function _prepare_bound!(cache::PreparationCache, g::Graph, @nospecialize(have),
                         @nospecialize(want), @nospecialize(passes), @nospecialize(bound),
                         graph_key; on_error = nothing, _data_cache = nothing,
                         exemplars = nothing, nonallocating = nothing)
    ports, data = _partial_bound_pairs(bound)
    isempty(ports) && return prepare!(cache, g; have = have, want = want,
                                     passes = passes, on_error = on_error)
    _check_authored_bound(g, ports, data, _bound_declarations!(cache, g, graph_key))
    ports, data, bound_sig = _partial_unique_bound(g, ports, data;
        slots = _have_sig(g, have, ports))
    # A binding checked under one set of type-stability settings never serves
    # another: its rebindings are not checked again. A partition's plan kernel
    # (`partition_plan_kernel`, lowered in plan mode) is another program of
    # the same graph and binding.
    # With exemplars, lowering also uses the read-only slice and plate
    # batching settings. A program prepared under one setting must not
    # serve a caller that requested the other.
    key = (:bound, graph_key, g.version, _have_sig(g, have), _sig(g, want),
           bound_sig, Tuple(_pass_key(p) for p in passes), on_error,
           _type_stability(), _type_stability_level(), _unbound_names(), _plan_mode(),
           _simplify(), _branch_arms(), _bound_statistics(), _plate_reverse_lowering(),
           _bound_exemplar_key(exemplars),
           exemplars !== nothing && _plate_batching_enabled(),
           exemplars !== nothing && _readonly_slices_enabled())::_BoundKey
    # Isolate both exemplar inference and bound row partitions per preparation.
    # The bound pre-pass reads the exemplars' types as the uncached
    # preparation's does (`_cell_group_numbers`); without exemplars it reads
    # none, not an enclosing preparation's.
    _with_partial_exemplars(exemplars) do
        _with_row_groups() do
            on_error === nothing && return _prepare_bound_entry!(cache, g, have, want, passes,
                ports, data, key, on_error, _data_cache, exemplars, nonallocating)
            # The operations are the twins without throws, and their sources still have them.
            # The rest of the plan is prepared without the policy, so this says it there too,
            # as `_prepare_plan` does.
            task_local_storage(_INLINE_SOURCES_OFF, true) do
                _prepare_bound_entry!(cache, g, have, want, passes, ports, data, key, on_error,
                                      _data_cache, exemplars, nonallocating)
            end
        end
    end
end

function _prepare_bound_entry!(cache::PreparationCache, g::Graph, @nospecialize(have),
                               @nospecialize(want), @nospecialize(passes),
                               @nospecialize(ports), @nospecialize(data::Tuple),
                               @nospecialize(key), on_error, @nospecialize(_data_cache),
                               @nospecialize(exemplars), @nospecialize(nonallocating))
    # Locked blocks, not `lock(...) do` closures: a closure's type holds the
    # types it captures (here the signatures in `key`, and below the hoisted
    # values), so it compiled once per program and width.
    # Speculative arm nodes whose evaluation threw on these values
    # (`_partial_speculative_failures`): such a binding uses the entry that
    # leaves them in their arms, kept beside the others under its own key.
    refused = Set{Any}()
    local entry, hoisted
    while true
        entry_key = isempty(refused) ? key : (key, copy(refused))
        entry = @lock cache.lock begin
            existing = get(cache.bound, _untyped(entry_key), nothing)
            if existing === nothing
                existing = _bound_entry(
                    _kernel_error_policy(_owned_inputs(plan(g; have = have, want = want);
                                                       bound = ports), on_error), ports,
                    copy(refused))
                cache.bound[_untyped(entry_key)] = existing
            end
            existing
        end
        # The per-binding mathematics runs outside the lock.
        hoisted = try
            _data_cache === nothing ? _bound_hoisted(entry, data) :
                _data_prefix!(_data_cache, entry.plan, entry.boundary, data, entry.prefixes,
                              entry.speculative)
        catch err
            err isa InterruptException && rethrow()
            failed = _partial_speculative_failures(entry.plan, entry.boundary, data,
                                                   entry.speculative)
            failed === nothing && rethrow()
            union!(refused::Set{Any}, failed::Set{Any})
            continue
        end
        break
    end
    _check_bound_inputs(entry.plan, entry.boundary, hoisted)
    classes = _partial_plate_classes(entry.boundary, hoisted)
    _, specialized, signature = _bound_residual(entry, cache, hoisted, classes,
                                                _binding_context(_data_cache))
    # A data-only call may return a supplied array for one binding and a
    # new one of the same type for another. Key only the storage distinction.
    if _any_of(v -> !_holds_no_array(valtype(v)), entry.plan.want)
        specialized = _bound_result_plan(_bound_residual_plan(entry, specialized, hoisted), data, entry.plan)
    end
    # Multi-arm partitions and whole-plate folds still prepare their own
    # residual. A single selected arm contributes its rewrite to the signature.
    signature === nothing &&
        return prepare(specialized; passes = passes, exemplars, _nonallocating = nonallocating)
    # Bindings with the same plate classes, types, finite loop schedules and plate
    # rewrites share a compiled residual. Extents, index patterns and cached
    # cell values stay runtime constants.
    run_classes = _bound_index_run_classes(entry.index_run_slots, entry.boundary.constants,
                                          specialized, hoisted)
    template_key = _ShapeKey((classes, typeof(hoisted), _added_types(specialized), run_classes,
                              signature))
    # A caller selecting the non-allocating program (`_NonallocatingSelection`)
    # takes it where an earlier caller with its selector chose it for this key
    # (`_NonallocatingChoice`), and the ordinary template wherever one is built.
    choice = nonallocating === nothing ? nothing : (nonallocating.select, template_key)
    fresh = nothing
    template = @lock cache.lock begin
        current = get(entry.templates, template_key, _UnbuiltTemplate())
        if current isa _UnbuiltTemplate && choice !== nothing && choice in entry.selected
            current = _NonallocatingChoice(entry.vectorizations[template_key])
        elseif current isa _UnbuiltTemplate
            vectorizations = get!(_BoundVectorizations, entry.vectorizations, template_key)
            current, fresh = _bound_build(entry, specialized, hoisted, passes, exemplars,
                                          vectorizations, nonallocating)
            current isa _NonallocatingChoice ? push!(entry.selected, choice) :
                (entry.templates[template_key] = current)
        end
        current
    end
    fresh === nothing ?
        _bound_rebind(entry, template, specialized, hoisted, passes, exemplars) : fresh
end

# The bound-preparation path is untyped (partial_evaluation.jl), so one
# compilation serves every graph and bound type; these directives put it in
# this package's image. Nothing else guarantees it is compiled before the first
# rebinding in a process: the first binding compiled `_bound_rebind` only
# while the inliner split its call above into static calls, and the
# `Union{Nothing,Plan}` residual argument ended that split (snag
# first-rebinding-64d82bfc: 41 ms and 0.55 MB at the first rebinding of the
# ShinyRK simulation graph in every process).
for graph_key in (Nothing, UInt64)
    precompile(_prepare_bound!, (PreparationCache, Graph, Any, Any, Any, Any, graph_key)) ||
        error("no _prepare_bound! method for a $graph_key graph key")
end
for on_error in (Nothing, Symbol)
    precompile(_prepare_bound_entry!, (PreparationCache, Graph, Any, Any, Any, Any, Tuple,
                                       Any, on_error, Any, Any, Any)) ||
        error("no _prepare_bound_entry! method for a $on_error error policy")
end
# A cache hit compares its key with the stored one. Signatures are vectors, so
# one key type serves every port count (here without passes). The key types
# are the ones each key asserts (`_BoundKey`, `_UnboundKey`), so they follow
# every setting a key gains. The unbound key with no graph identity is a
# positional `KernelSpec` call's: without it here, a process's first repeated
# call compiled the comparison.
function _precompile_key_isequal(K::Type, what)
    # An abstract field would leave the comparison of the concrete key the
    # cache holds uncompiled.
    isconcretetype(K) || error("the $what key type $K is not concrete")
    precompile(isequal, (K, K)) || error("no isequal method for $what key $K")
end
for on_error in (Nothing, Symbol)
    for graph_key in (Nothing, UInt64), exemplars in (Nothing, DataType)
        _precompile_key_isequal(_BoundKey{graph_key,Tuple{},on_error,exemplars}, "bound")
    end
    for (graph_key, mode) in ((Nothing, Nothing), (Nothing, Bool), (UInt64, Bool))
        _precompile_key_isequal(_UnboundKey{graph_key,Tuple{},on_error,mode}, "cache")
    end
end
# The declaration index of a graph version is looked up under its own key, and
# the check against it is one body for every tuple of bound values.
for graph_key in (Nothing, UInt64)
    precompile(_bound_declarations!, (PreparationCache, Graph, graph_key)) ||
        error("no _bound_declarations! method for a $graph_key graph key")
    _precompile_key_isequal(_DeclarationKey{graph_key}, "declaration")
end
precompile(_check_authored_bound, (Graph, Vector{Value}, Tuple, _AuthoredDeclarationIndex)) ||
    error("no _check_authored_bound method for an indexed binding")
for template in (_BoundTemplate, PreparedKernel, Nothing, _NonallocatingChoice)
    precompile(_bound_rebind, (_BoundEntry, template, Any, Any, Any, Any)) ||
        error("no _bound_rebind method for a $template template")
end
for residual in (Plan, Nothing)
    precompile(_bound_residual_plan, (_BoundEntry, residual, Any)) ||
        error("no _bound_residual_plan method for a $residual residual")
end
for (f, types) in ((_bound_entry, (Plan, Any)), (_bound_entry, (Plan, Any, Set{Any})),
                   (_bound_hoisted, (_BoundEntry, Tuple)),
                   (_partial_speculative_failures, (Plan, _PartialBoundary, Tuple, Dict{Int,Any})),
                   (_bound_residual, (_BoundEntry, PreparationCache, Any, Tuple)),
                   (_bound_fused_residual, (_BoundEntry, PreparationCache, Tuple, Tuple)),
                   (_bound_build, (_BoundEntry, Any, Any, Any, Any, _BoundVectorizations, Any)),
                   (_partial_residual, (Plan, _PartialBoundary, Any)),
                   (_partial_plate_classes, (_PartialBoundary, Any)),
                   (_added_types, (Any,)),
                   (_partial_narrow_plate_inputs, (Plan, _PartialBoundary, Tuple)),
                   (_partial_inner_plates, (Plan, Dict{ValueId,Any}, _PlateRewrites, Set{ValueId})),
                   (_plate_exclusions, (_PlateRewrites, Int, Plan)),
                   (_plate_analysis, (_PlateRewrites, _PlateAnalysisKey, Recipe,
                                      _AuthoredPlateOp, Set{Int}, Set{ValueId},
                                      Dict{ValueId,Any})),
                   (hash, (_PlateAnalysisKey, UInt)),
                   (isequal, (_PlateAnalysisKey, _PlateAnalysisKey)),
                   (_ShapeKey, (Any,)),
                   (hash, (_ShapeKey, UInt)),
                   (isequal, (_ShapeKey, _ShapeKey)),
                   (_shape_isequal, (Any, Any)),
                   # a cached rewrite's cache values, of every value type
                   (_register!, (Graph, Value)),
                   # what comparing two analysis keys' cell types dispatches to
                   (isequal, (Type, Type)),
                   (_bound_constants, (Plan,)),
                   (_rebind_table, (Any, Vector{Any})),
                   (_rebind_table, (Any, Vector{Recipe})),
                   (_rebound_table, (_RebindTable, Vector{Any})),
                   (_rebound_table, (_RebindTable, Vector{Recipe})),
                   (_rebound_table, (Vector{Any}, Vector{Int}, Vector{Any})),
                   (_rebound_table, (Vector{Any}, Vector{Int}, Vector{Recipe})),
                   (_executable_callables, (Vector{Any},)),
                   (_executed_prepared_kernel,
                    (Any, Tuple, Tuple, Tuple, Tuple, Plan, Expr, Tuple, Type, Any, Bool)))
    precompile(f, types) || error("no $f method for $types")
end
for leaf in _SHAPE_KEY_LEAVES
    precompile(isequal, (leaf, leaf)) || error("no isequal method for a $leaf shape key field")
end
for value in (Any, Number, Tuple, AbstractArray)
    precompile(_bound_plate_class, (value,)) ||
        error("no _bound_plate_class method for $value")
end
