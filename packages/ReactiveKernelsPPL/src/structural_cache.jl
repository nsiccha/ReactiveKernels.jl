# ── Structural analyses, computed once per plan structure ────────────
#
# Binding repeats analyses that a plan's structure decides alone: which
# definitions are module data, which inputs are model-level, the axes of
# array-valued definitions, the structure checks. `_structural` computes
# each once per structure, so rebinding a lowered plan to new data costs the
# data's work (snag `rkppl-bind-data-deb7f5e5`).
#
# Plans are immutable by contract: `bind_data` and `_with` return new plans
# and never mutate the containers they share. An analysis is then a function
# of the containers it reads, keyed here by their identity. Binding rebuilds
# some fields on every call (roles, conditioned names, sized responses, level
# maps) and interns them, so equal ones are identical. The column table is
# keyed by its names, or by identity for an analysis that reads its values;
# the observation count only where an analysis reads it.
#
# Every plan derived from one lowering shares its `assignments` table, so
# the cache hangs off that table, weakly: it lives while some plan of that
# lowering does. A key or value never holds that table, which would keep
# its own entry alive.

struct _ModelBuildEntry
    definition::Expr
    globals::Dict{GlobalRef,Any}
    packed_total::Union{Int,Symbol}
    spec::KernelSpec
    version::Int
    # Weak keys let each public build disappear as soon as its caller is done.
    public_graphs::WeakKeyDict{Graph,Tuple{Int,Dict{Symbol,Value}}}
end

# A captured model owns its most recent reusable build. The structural cache of
# each lowering of the model holds the owner too (`lower_rkppl`), so a plan
# rebuilds from it while the plan lives, also once the caller has dropped the
# model (`model(; x) | (; y)`). The owner holds no model, and it outlives the
# model's last plan by one table lookup at most, unless models made afresh
# share it (`_shared_owner`): then it lives while their anchor does.
mutable struct _ModelBuilds
    const lock::ReentrantLock
    entry::Union{Nothing,_ModelBuildEntry}
end
_ModelBuilds() = _ModelBuilds(ReentrantLock(), nothing)
# A copied model is an independent owner, including after the original built.
Base.deepcopy_internal(::_ModelBuilds, ::IdDict) = _ModelBuilds()

mutable struct _StructuralCache
    const lock::ReentrantLock
    entries::IdDict{Any,Any}
    # Name sets and column tables this lowering keyed, each with its id
    # (`_signature_id`): `(kind, hash, length) => [signature => id]`.
    signatures::Dict{Tuple{Symbol,UInt,Int},Vector{Pair{Any,Int}}}
    nsignatures::Int
    # The owner of the model this lowering was last made for (`lower_rkppl`).
    model_builds::Union{Nothing,_ModelBuilds}
end
_StructuralCache() = _StructuralCache(ReentrantLock(), IdDict{Any,Any}(),
    Dict{Tuple{Symbol,UInt,Int},Vector{Pair{Any,Int}}}(), 0, nothing)

# Entries per lowering. A lowering rebound to designs whose sized fields
# differ (other level counts) adds entries per design; past this many the
# cache starts over, so it never grows without bound.
const _STRUCTURAL_CACHE_LIMIT = 4096

# An identity-keyed weak table: `objectid(anchor) => [(weak anchor, value)]`.
# (`WeakKeyDict` compares keys with `isequal`, which would share one value
# between equal anchors of unrelated owners.) As in `WeakKeyDict`, an anchor's
# finalizer marks the table dirty, and the next lookup drops the values of
# every collected anchor. Call `_weak_lookup` and `_weak_insert!` under the
# table's lock.
struct _WeakIdentityTable{V}
    entries::Dict{UInt,Vector{Tuple{WeakRef,V}}}
    lock::ReentrantLock
    dirty::Threads.Atomic{Bool}
end
_WeakIdentityTable{V}() where {V} = _WeakIdentityTable{V}(
    Dict{UInt,Vector{Tuple{WeakRef,V}}}(), ReentrantLock(), Threads.Atomic{Bool}(false))

function _weak_lookup(table::_WeakIdentityTable, anchor)
    if Threads.atomic_xchg!(table.dirty, false)
        filter!(table.entries) do (_, bucket)
            filter!(e -> e[1].value !== nothing, bucket)
            !isempty(bucket)
        end
    end
    for (ref, value) in get(table.entries, objectid(anchor), ())
        ref.value === anchor && return value
    end
    return nothing
end

function _weak_insert!(table::_WeakIdentityTable{V}, anchor, value::V) where {V}
    push!(get!(Vector{Tuple{WeakRef,V}}, table.entries, objectid(anchor)),
        (WeakRef(anchor), value))
    finalizer(_WeakAnchorCollected(table.dirty), anchor)
    return value
end

struct _WeakAnchorCollected
    dirty::Threads.Atomic{Bool}
end
(c::_WeakAnchorCollected)(_) = (c.dirty[] = true; nothing)

# Each lowering's structural cache, while its `assignments` table lives.
const _STRUCTURAL_CACHES = _WeakIdentityTable{_StructuralCache}()

function _structural_cache(plan::StructuralPlan)
    anchor = plan.assignments
    lock(_STRUCTURAL_CACHES.lock) do
        cache = _weak_lookup(_STRUCTURAL_CACHES, anchor)
        cache === nothing || return cache
        # A build of a plan no binding registered (a copy, a plan made directly)
        # keeps its analyses for that build only (`_with_build_structural_cache`).
        scratch = get(task_local_storage(), _BUILD_STRUCTURAL_CACHES, nothing)
        scratch === nothing ||
            return get!(_StructuralCache, scratch::IdDict{Any,_StructuralCache}, anchor)
        return _weak_insert!(_STRUCTURAL_CACHES, anchor, _StructuralCache())
    end
end

# Models made afresh for one object of the caller's can share one owner, so a
# model made again reuses the preparation an earlier one made, for as long as
# that object lives. `from_wren` shares one owner among the translations of a
# `@wren` definition (decision `1pt6ie5`), one per `key`. The owner's own check
# (`_model_build_spec`) still builds afresh for a model that generates another
# program.
const _SHARED_OWNERS = _WeakIdentityTable{Dict{Any,_ModelBuilds}}()

function _shared_owner(anchor, key)
    lock(_SHARED_OWNERS.lock) do
        owners = _weak_lookup(_SHARED_OWNERS, anchor)
        owners === nothing &&
            (owners = _weak_insert!(_SHARED_OWNERS, anchor, Dict{Any,_ModelBuilds}()))
        get!(_ModelBuilds, owners, key)
    end
end

# Names in a canonical order, for keys. A Symbol is interned for the life of
# the process, so its identity orders it stably and compares as an integer.
_sorted_names(names) = Tuple(sort!(collect(Symbol, names); by = objectid))

# Every field but the anchor and the per-call facets, by identity. Binding
# interns the fields it rebuilds (`_interned`), so equal ones are identical.
@generated function _structure_fields(plan::StructuralPlan)
    Expr(:tuple, (:(getfield(plan, $(QuoteNode(f)))) for f in fieldnames(StructuralPlan)
        if f ∉ (:assignments, :columns, :n_obs, :data_values, :draw_source, :documentation))...)
end

# A set of names, or a column table's names with each value's type, as an
# integer: one lowering gives equal signatures one id, so a key holding it
# compares and hashes as an integer. Building a sorted tuple for every key
# cost more than many of the analyses it keyed (snag
# `bind-data-per-de-d92f13be`). One pass hashes the signature; a hit is
# compared with the stored signature, so two signatures never share an id.
# Ids are never reused, so emptying the table (past the entry limit) keeps
# every live key exact.
function _signature_id(same, stored, cache::_StructuralCache, key::Tuple{Symbol,UInt,Int})
    lock(cache.lock) do
        bucket = get!(Vector{Pair{Any,Int}}, cache.signatures, key)
        for (signature, id) in bucket
            same(signature) && return id
        end
        length(cache.signatures) >= _STRUCTURAL_CACHE_LIMIT && empty!(cache.signatures)
        id = cache.nsignatures += 1
        push!(get!(Vector{Pair{Any,Int}}, cache.signatures, key), stored() => id)
        return id
    end
end

# Names of a set (each once).
function _names_id(cache::_StructuralCache, names::AbstractSet{Symbol})
    h = UInt(0)
    for n in names
        h ⊻= hash(n)
    end
    return _signature_id(s -> length(s) == length(names) && all(in(s), names),
        () -> Set{Symbol}(names), cache, (:names, h, length(names)))
end
# Outside binding nothing is cached, and a key is never read.
_names_id(plan::StructuralPlan, names) =
    _structural_enabled() ? _names_id(_structural_cache(plan), names) : nothing

# An ordered sequence compared element by element with the same identity
# semantics as a tuple in the structural IdDict, independent of its length.
function _sequence_id(plan::StructuralPlan, kind::Symbol, items::Vector)
    _structural_enabled() || return nothing
    h = UInt(0)
    for item in items
        h = hash(objectid(item), h)
    end
    same(stored) = all(i -> stored[i] === items[i], eachindex(items))
    return _signature_id(same, () -> copy(items), _structural_cache(plan),
        (kind, h, length(items)))
end

# A table's names with `signature(value)` per name, compared by identity:
# a column table's value types (`:types`), the roles binding assigns
# (`:roles`). Hashed by its names alone: hashing a type (`objectid` of a
# parametric array type) costs more than comparing the few signatures that
# share the names.
function _table_id(cache::_StructuralCache, table::AbstractDict{Symbol}, kind::Symbol,
        signature)
    names = _names_id(cache, keys(table))
    same(s::Dict{Symbol,Any}) =
        all(k -> get(s, k, _UNCACHED) === signature(table[k]), keys(table))
    return _signature_id(same, () -> Dict{Symbol,Any}(k => signature(table[k]) for k in keys(table)),
        cache, (kind, UInt(names), length(table)))
end
_types_id(cache::_StructuralCache, columns::AbstractDict{Symbol}) =
    _table_id(cache, columns, :types, typeof)
_roles_id(plan::StructuralPlan, roles::AbstractDict{Symbol,Symbol}) =
    _structural_enabled() ? _table_id(_structural_cache(plan), roles, :roles, identity) : nothing

# The structure `plan`'s analyses read. `columns` chooses what of the column
# table: `:none` (an analysis that reads none of it), `:names` (the column
# names, no value), `:types` (the names and each value's type) or
# `:identity` (the table itself).
function _structural_key(cache::_StructuralCache, plan::StructuralPlan;
        columns::Symbol = :names, n_obs::Bool = false)
    cols = columns === :names ? _names_id(cache, keys(plan.columns)) :
        columns === :types ? _types_id(cache, plan.columns) :
        columns === :identity ? plan.columns :
        columns === :none ? nothing : throw(ArgumentError("columns = $columns"))
    return (_structure_fields(plan), cols, n_obs ? plan.n_obs : nothing)
end

# The cache serves `bind_data`, whose input is a finished lowering, and
# `build_kernel`, whose input is a finished binding
# (`_with_build_structural_cache`). Lowering itself fills its tables as it
# goes, so everywhere else every analysis computes afresh.
_structural_enabled() = get(task_local_storage(), :rkppl_structural_cache, false)::Bool
_with_structural_cache(f) = _structural_enabled() ? f() :
    task_local_storage(f, :rkppl_structural_cache, true)

# `build_kernel` takes a bound plan, a finished binding like `bind_data`'s
# input, so it reads the analyses its plan's binding computed and computes
# each further one once. The table of process-wide caches holds a cache until
# its periodic sweep, and a cache's keys hold plan fields (a frozen record
# among them). A build therefore registers no cache: it uses the one a binding
# registered for its plan, or else one that lives for this build only, so a
# build keeps nothing of a fit alive that its binding did not.
const _BUILD_STRUCTURAL_CACHES = :rkppl_build_structural_caches
_with_build_structural_cache(f) = _structural_enabled() ? f() :
    task_local_storage(_BUILD_STRUCTURAL_CACHES, IdDict{Any,_StructuralCache}()) do
        task_local_storage(f, :rkppl_structural_cache, true)
    end

const _UNCACHED = gensym(:uncached)

# Tests set this to recompute every hit and fail on a stale one: a check of
# the key each analysis declares (`test_structural_cache.jl`).
const _STRUCTURAL_CACHE_CHECK = Ref(false)

"""
    _structural(f, plan, tag; columns = :names, n_obs = false, fresh = true,
        same = isequal)

`f()`, an analysis of `plan` that `tag` (a tuple naming the analysis and its
other arguments, by value) identifies, computed once per structure while
`bind_data` runs. `f` must read only what `_structural_key` keys: no column
unless `columns = :names` (names), `:types` (names and value types) or
`:identity` (values; for a plan whose columns no step mutates), and `n_obs`
only when `n_obs = true`. Callers receive a fresh copy, so they may mutate
the result; `fresh = false` shares the cached value with callers that only
read it. `same(recomputed, cached)` is the hit check's comparison.

`f` is not specialized on, in inference either. Analyses call one another, so
inference that follows `f` puts this method under itself once per analysis on
the way, each time with another closure type. Julia's recursion limit ends
such frames as limited, and a limited frame is not cached, so each later
call of an analysis infers it again with every analysis it calls. A process
that had to infer this code itself, because another package's methods had
failed the edges of the image's copy, did not return from its first
`lower_rkppl` on Julia 1.12.7: 421,669 of its first 425,547 inference frames
repeated one of 160 method instances whose earlier frame had ended limited
(snag `first-rkbrmi-low-59c952cd`). The value was untyped before, since a
cache hit returns it from an `IdDict{Any,Any}`; an analysis is now inferred
when it first runs, on its own. `test_structural_cache.jl` pins that no
helper holds a specialization on `f`.
"""
Base.@nospecializeinfer function _structural(@nospecialize(f), plan::StructuralPlan, tag::Tuple;
        columns::Symbol = :names, n_obs::Bool = false, fresh::Bool = true,
        same = isequal)
    _structural_enabled() || return f()
    cache = _structural_cache(plan)
    key = (tag, _structural_key(cache, plan; columns, n_obs))
    hit = lock(() -> get(cache.entries, key, _UNCACHED), cache.lock)
    if hit !== _UNCACHED
        _STRUCTURAL_CACHE_CHECK[] && !same(_untyped(_analysis(f, columns)), hit) && error(
            "structural cache: $(first(tag)) of this plan differs from the " *
            "value cached for its key")
        return fresh ? _fresh(hit) : hit
    end
    # Compute outside the lock: an analysis may consult the cache itself.
    value = _analysis(f, columns)
    lock(cache.lock) do
        length(cache.entries) >= _STRUCTURAL_CACHE_LIMIT && empty!(cache.entries)
        cache.entries[key] = value
    end
    return fresh ? _fresh(value) : value
end

# A cached analysis of a set of names, as a `Set{Symbol}`. A declared return
# or variable type would convert the cached value with
# `convert(Set{Symbol}, x)`, which sizes the new set through `IteratorSize` of
# an abstract type: a package defining `IteratorSize` for a collection of its
# own (DataStructures' sorted containers, loaded with Distributions) then
# invalidates every caller, and a fresh process recompiles binding and
# `build_kernel` (decision `1as3h7s`). Dispatching on the value asks no
# `IteratorSize`; a value of another set type is copied element by element.
Base.@nospecializeinfer _structural_set(@nospecialize(f), plan::StructuralPlan, tag::Tuple;
        kwargs...) =
    _symbol_set(_structural(f, plan, tag; kwargs...))
_symbol_set(x::Set{Symbol}) = x
_symbol_set(x) = ReactiveKernels._push_each!(Set{Symbol}(), x)

# ── Data checks inside structural walks ──────────────────────────────
#
# Some validations walk a plan's expressions (which names a definition
# reads, whether a column sits where a scalar belongs) and test bound values
# only at a few leaves: a gather index's element type and range, a matrix's
# column count. `_data_checks` walks once per structure and records those
# leaves as checks that every binding runs on its own values, so rebinding
# costs the data checks alone (snag `rkppl-bind-data-96ae5ee3`).

const _DATA_CHECKS = :rkppl_data_checks
const _NO_DATA_CHECKS = gensym(:no_data_checks)

# A cached analysis returns a value: a data check it ran would be skipped on
# every hit, unless the analysis is keyed by the column table itself (which
# no step mutates), so it may run checks only then. `f` stays unspecialized,
# as in `_structural`.
Base.@nospecializeinfer _analysis(@nospecialize(f), columns::Symbol) =
    task_local_storage(f, _DATA_CHECKS,
        columns === :identity ? nothing : _NO_DATA_CHECKS)

"""
    _data_check(check, plan)

`check(plan)`, a test of `plan`'s bound values at a leaf of a structural
walk: run now, or recorded while [`_data_checks`](@ref) walks. `check` reads
columns and `n_obs` from its argument only; naming that argument `plan`
keeps it from capturing the walk's plan. It may capture what the walk
derived from the plan's other fields and column names.
"""
function _data_check(check, plan::StructuralPlan)
    sink = get(task_local_storage(), _DATA_CHECKS, nothing)
    sink === _NO_DATA_CHECKS && error("internal: a data check inside a " *
        "cached structural analysis")
    sink === nothing ? check(plan) : push!(sink, check)
    return nothing
end

"""
    _data_checks(walk, plan, tag)

`walk()`, a structural walk of `plan` that reads column names and value
types but no column value or `n_obs` (its data tests are
[`_data_check`](@ref) leaves), once per structure while `bind_data` runs;
then the recorded checks, against `plan`. `tag` names the walk, as for
[`_structural`](@ref).
"""
function _data_checks(walk, plan::StructuralPlan, tag::Tuple)
    checks = _structural(plan, tag; columns = :types, fresh = false,
            same = (a, b) -> map(typeof, a) == map(typeof, b)) do
        sink = Any[]
        task_local_storage(walk, _DATA_CHECKS, sink)
        sink
    end
    for check in checks
        check(plan)
    end
    return nothing
end

# ── Analyses a structure and a few data facts decide ─────────────────
#
# The axes of a value on a bound plan (`_value_axes(…; data_axes = true)`)
# follow from the plan's expressions by OutputSignatures' rules and, at the
# leaves, from facts of the bound data: a column's type and axes, a declared
# axis's level count, a plate's extent. Validation and the build ask for
# them on every binding, and walking a location's expression costs far more
# than reading its leaves (snag `rkppl-bind-data-c8dac791`: three walks of
# the location were most of a binding of a 13-term BRM program).
#
# `_data_facts` runs such an analysis once per structure and per value of
# the facts it read. The analysis reads every bound value, `n_obs` and
# evaluated definition through `_data_fact`, which records the reader with
# what it returned. A later binding reads the recorded facts again, in the
# order the analysis read them, and takes the recorded result when each is
# equal. Equal facts so far mean the analysis took the same path to its next
# read, so the readers that run are the ones the analysis would run, and a
# reader that fails (a validation error) fails as it would there.

const _DATA_FACTS = :rkppl_data_facts

# Results kept per key: bindings of one structure that differ in a fact (a
# row count) each keep theirs, the most recent first. A result that does not
# apply is passed over at its first differing fact, so keeping more costs a
# lookup little.
const _DATA_FACT_RESULTS = 16

# A fact an analysis read: its reader and what it returned. `key`, when not
# `nothing`, names the fact (a column, a parameter's sizes): an analysis
# that reads it again takes the value it read first, and records it once.
struct _DataFact
    key::Any
    read::Any
    value::Any
end

# The facts an analysis has read so far, in order, and a table for what the
# analysis computes on its way and may meet again (`_data_facts_scratch`).
struct _DataFactSink
    facts::Vector{_DataFact}
    keyed::Dict{Any,Any}
    scratch::Dict{Any,Any}
end
_DataFactSink() = _DataFactSink(_DataFact[], Dict{Any,Any}(), Dict{Any,Any}())

"""
    _data_facts_scratch()

A table that lives for one run of an analysis [`_data_facts`](@ref) records,
for values the analysis computes on its way and may meet again (the axes of
a definition that a location reads through each of its terms); `nothing`
when no analysis is being recorded, a fact reader's run included.
"""
function _data_facts_scratch()
    sink = get(task_local_storage(), _DATA_FACTS, nothing)
    return sink === nothing ? nothing : (sink::_DataFactSink).scratch
end

function _record_data_fact!(sink::_DataFactSink, fact::_DataFact)
    if fact.key !== nothing
        haskey(sink.keyed, fact.key) && return nothing
        sink.keyed[fact.key] = fact.value
    end
    push!(sink.facts, fact)
    return nothing
end

mutable struct _DataFactMemo
    const lock::ReentrantLock
    # `(facts, result)`, most recent first. The vector is replaced, never
    # mutated, so a reader's snapshot stays whole.
    results::Vector{Tuple{Vector{_DataFact},Any}}
end
_DataFactMemo() = _DataFactMemo(ReentrantLock(), Tuple{Vector{_DataFact},Any}[])

"""
    _data_fact(read, plan, key = nothing)

`read(plan)`, a fact of `plan`'s bound data inside an analysis that
[`_data_facts`](@ref) runs: read now, and recorded with its reader while
that analysis runs. `read` takes columns, `n_obs` and data values from its
argument only; naming that argument `plan` keeps it from capturing the
analysis's plan, which a recorded reader must never hold (it would keep the
lowering's cache alive). Facts are compared with `isequal`, and the value is
shared: callers only read it.

`key` names the fact by value (`(:column, name)`): an analysis reads a keyed
fact once, however often it asks, so two readers under one key must read the
same thing.

`read` is not specialized on: readers call analyses that read facts of
their own, so inference following `read` would nest this method under
itself (see [`_structural`](@ref)).
"""
Base.@nospecializeinfer function _data_fact(@nospecialize(read), plan::StructuralPlan,
        @nospecialize(key = nothing))
    sink = get(task_local_storage(), _DATA_FACTS, nothing)
    sink === nothing && return read(plan)
    if key !== nothing
        known = get((sink::_DataFactSink).keyed, key, _UNCACHED)
        known === _UNCACHED || return known
    end
    # What a reader reads is part of its own fact.
    value = task_local_storage(() -> read(plan), _DATA_FACTS, nothing)
    _record_data_fact!(sink::_DataFactSink, _DataFact(key, read, value))
    return value
end

# The first recorded result whose facts `plan` has, or `nothing`.
function _data_fact_result(memo::_DataFactMemo, plan::StructuralPlan)
    results = lock(() -> memo.results, memo.lock)
    isempty(results) && return nothing
    return task_local_storage(_DATA_FACTS, nothing) do
        for entry in results
            all(fact -> isequal(fact.read(plan), fact.value), first(entry)) && return entry
        end
        nothing
    end
end

# Binding checks a response that holds one array per index on a plan narrowed
# to each index in turn. Such a plan shares its structure with no other plan,
# so a result recorded for it is never read again and only fills the cache:
# `f(args...)` runs with no analysis recorded.
const _NO_DATA_FACTS = :rkppl_no_data_facts
_without_data_facts(f, args...) = task_local_storage(() -> f(args...), _NO_DATA_FACTS, true)

"""
    _data_facts(f, plan, tag)

`f()`, an analysis of `plan` that `tag` identifies (as for
[`_structural`](@ref)), once per structure and per value of the data facts
it reads, while `bind_data` or a build runs. `f` reads column names freely
and every bound value, `n_obs` and evaluated definition through
[`_data_fact`](@ref); everything else it reads is the structure. Callers
share the result and only read it. `f` is not specialized on, as in
`_structural`.
"""
Base.@nospecializeinfer function _data_facts(@nospecialize(f), plan::StructuralPlan, tag::Tuple)
    (_structural_enabled() && !get(task_local_storage(), _NO_DATA_FACTS, false)::Bool) ||
        return f()
    memo = _structural(() -> _DataFactMemo(), plan, tag; fresh = false,
        same = (a, b) -> true)::_DataFactMemo
    recorded = _data_fact_result(memo, plan)
    facts, result = recorded === nothing ? _record_data_facts!(memo, f) : recorded
    # The check computes the analysis again, with nothing recorded or kept on
    # its way, for a result just recorded as for one read from a record.
    _STRUCTURAL_CACHE_CHECK[] &&
        !isequal(task_local_storage(f, _DATA_FACTS, nothing), result) && error(
            "structural cache: $(first(tag)) of this plan differs from the " *
            "result recorded for its data facts")
    # An analysis that reads this one reads its facts.
    outer = get(task_local_storage(), _DATA_FACTS, nothing)
    outer === nothing || foreach(fact -> _record_data_fact!(outer::_DataFactSink, fact), facts)
    return result
end

# Run the analysis `f`, recording the facts it reads, and keep its result.
Base.@nospecializeinfer function _record_data_facts!(memo::_DataFactMemo, @nospecialize(f))
    sink = _DataFactSink()
    entry = (sink.facts, task_local_storage(f, _DATA_FACTS, sink))
    lock(memo.lock) do
        memo.results = pushfirst!(memo.results[1:min(end, _DATA_FACT_RESULTS - 1)], entry)
    end
    return entry
end

"""`value`, or the equal object an earlier binding of this lowering produced
(`id` is `value`'s content): binding rebuilds these fields on every call,
and reusing the earlier object keeps the analyses keyed by it valid across
bindings. The result is a plan field, never mutated."""
function _interned(plan::StructuralPlan, id::Tuple, value)
    _structural_enabled() || return value
    cache = _structural_cache(plan)
    return lock(() -> get!(cache.entries, (:interned, id), value), cache.lock)
end
_interned(plan::StructuralPlan, kind::Symbol, items::Vector, value = items) =
    _interned(plan, (kind, _sequence_id(plan, kind, items)), value)
_interned_names(plan::StructuralPlan, kind::Symbol, names::AbstractSet{Symbol}) =
    _interned(plan, (kind, _names_id(plan, names)), names)

# ── Values of one binding ───────────────────────────────────────────
#
# Checks of one binding read some values of a bound column more than once:
# every gather along a `levels(g)` axis looks its labels up in the levels of
# `g`. `_bind_memo` computes each once per `bind_data` call. No step mutates
# a column while binding, so the column's identity keys its value.

const _BIND_MEMO = :rkppl_bind_memo

_with_bind_memo(f) = task_local_storage(f, _BIND_MEMO, IdDict{Any,Any}())

"""`f()`, a value of the bound column `col` that `tag` names: once per
binding while `bind_data` runs, computed afresh elsewhere. The value is
shared within the binding, so callers only read it."""
function _bind_memo(f, tag::Symbol, col)
    memo = get(task_local_storage(), _BIND_MEMO, nothing)
    memo === nothing && return f()
    return get!(f, memo::IdDict{Any,Any}, (tag, col))
end

# A cached value is shared; each caller gets its own mutable containers.
_fresh(x) = deepcopy(x)
_fresh(x::Union{Bool,Nothing,Symbol,Number}) = x
_fresh(x::Union{AbstractSet{Symbol},AbstractVector{Symbol}}) = copy(x)
_fresh(x::Tuple) = map(_fresh, x)

"""The callable a data-only definition's call of `spec` runs: `prepare(spec)`,
prepared once per lowering (`spec(args...)` prepares on every call)."""
function _prepared_kernel(plan::StructuralPlan, spec::ReactiveKernels.KernelSpec)
    _structural_enabled() || return Base.invokelatest(ReactiveKernels.prepare, spec)
    cache = _structural_cache(plan)
    key = (:prepared_kernel, spec)
    hit = lock(() -> get(cache.entries, key, _UNCACHED), cache.lock)
    hit === _UNCACHED || return hit
    prepared = Base.invokelatest(ReactiveKernels.prepare, spec)
    lock(() -> (cache.entries[key] = prepared), cache.lock)
    return prepared
end
