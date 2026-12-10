# Sampler-query surface: canonical node registry + prepared queries over
# `build_kernel` output for the BRM-side LDP shim.
#
# Mirrors the `PPLWorkflow` pattern (registry + validated presets + thin
# `prepare` wrappers) but is self-contained: the thin layer must not depend on
# the examples package. The node set is the slice-1 subset of the PPLWorkflow
# vocabulary — the generator grows nodes as scope grows.

"""
    PPL_NODES

Canonical node names a generated `@kernel` program exposes, as a NamedTuple
mapping role → node `Symbol`. Slice-1 subset of the `PPLWorkflow.PPL_NODES`
vocabulary: every program built by [`build_kernel`](@ref) defines these nodes.
"""
const PPL_NODES = (
    likelihood = :likelihood,
    prior = :prior,
    log_jacobian = :log_jacobian,
    posterior = :posterior,
    pointwise = :pointwise,
    observations = :_ppl_observations,
)

"""
    WORKFLOW_WANTS

Preset `want` selections over generated programs, as a NamedTuple mapping
preset name → the `want` argument. Prefer [`workflow_wants`](@ref), which
validates the preset name.

`:pointwise` returns a `NamedTuple` keyed by observation name.
Elementwise observations retain their array shape; scalar and
joint-vector draws return scalars, and broadcast joint draws return one
density per slice. In-cell observations use their caller's data-column
name and flat data shape. Conditioned declarations contribute here as
observations. Summing every field gives `:likelihood`; prior-only models
return an empty `NamedTuple`.

`:observations` returns numeric distribution parameters under the same keys.
Normal, Student t and LogNormal keep `(location = …, scale = …)`.
Bernoulli returns `(probability = …, logit = …)` for every link, including
BernoulliLogit; Exponential returns `(scale = …,)`. These values come from
the observation's distribution graph, so the same query supports native
evaluation, ordinary AD and `js_source`.

Other owned distribution objects expose these fields:

| Distribution | Fields |
|:--|:--|
| Poisson | `rate` |
| Binomial | `trials`, `probability`, `logit` |
| NegativeBinomial | `shape`, `probability` |
| NegativeBinomial2 | `mean`, `dispersion` |
| Gamma, Weibull | `shape`, `scale` |
| InverseGaussian | `mean`, `shape` |
| Beta (mean/precision form) | `alpha`, `beta` |
| BetaBinomial | `trials`, `alpha`, `beta` |
| ZeroInflatedPoisson | `rate`, `zero_probability` |
| ZeroInflatedBinomial | `trials`, `probability`, `zero_probability` |

Each parameter follows its own broadcast shape, in `:pointwise` order:
a shared scalar stays scalar, a per-index scalar holds one number per index,
and a per-entry value in a ragged cell holds one array per index. A new
design binding can omit responses when the parameters' inputs supply their
axes. Prior-only models return an empty `NamedTuple`.

The query exposes the underlying distribution's parameters, including for
censored or truncated responses; it does not return a draw or a conditional
moment of the censored/truncated law. A response without a recognized
distribution object (for example a mixture, a sampling-RHS observation, or a
conditioned declaration) currently causes `ContractValidationError` naming
the uncovered responses. The direct two-shape Beta form and the specialized
logit zero-inflation form of ZeroInflatedBinomial are also uncovered.
Other presets remain available.
"""
const WORKFLOW_WANTS = (
    sampler = :posterior,
    likelihood = :likelihood,
    prior = :prior,
    log_jacobian = :log_jacobian,
    pointwise = :pointwise,
    observations = :_ppl_observations,
)

"""
    workflow_wants(preset::Symbol)

Return the `want` selection for a named workflow `preset` (see
[`WORKFLOW_WANTS`](@ref)). Throws `ArgumentError` naming the valid presets
when `preset` is unknown, so a typo fails loudly rather than planning the
wrong cut.
"""
function workflow_wants(preset::Symbol)
    haskey(WORKFLOW_WANTS, preset) || throw(ArgumentError(
        "unknown PPL query preset $(repr(preset)); choose one of $(keys(WORKFLOW_WANTS))"))
    WORKFLOW_WANTS[preset]
end

# The sampler boundary: packed unconstrained parameters plus the raw data
# columns, sorted by name (same order the generator uses for data args).
# Values the binding leaves absent are not inputs: a query reading one has
# nothing to read (`_absent_refusal`). Frozen definitions the graph computes
# are inputs too, at their own nodes: RK computes neither them nor what only
# they read (`_frozen_graph_names`).
function _query_columns(plan::StructuralPlan)
    # Binding materializes derived observations for validation. An alias
    # still denotes its source node in the graph, so binding both names
    # would designate the same port twice. Keep the supplied source once.
    aliases = Set{Symbol}(d.name for d in plan.derived if d.expr isa Symbol &&
        haskey(plan.columns, d.expr) && _supplied(plan.columns[d.expr]))
    return sort!([k for (k, v) in plan.columns if _supplied(v) && k ∉ aliases])
end

_query_have(plan::StructuralPlan) =
    Tuple(unique((:unconstrained, (_has_integer_parameters(plan) ? (:_ppl_discrete,) : ())...,
        _query_columns(plan)..., _frozen_graph_names(plan)...)))

# What the sampler boundary `base` takes, by every name a caller knows it by:
# its ports, and the datum each bound copy (`_rkppl_value_s`) or conditioned
# value (`_rkppl_conditioned_y`) holds. A cut's given values (`have`) are none
# of these.
function _boundary_names(base)
    names = Set{Symbol}(base)
    for nm in base
        str = String(nm)
        for prefix in ("_rkppl_value_", "_rkppl_conditioned_")
            startswith(str, prefix) && push!(names, Symbol(chopprefix(str, prefix)))
        end
    end
    names
end

function _query_bound(plan::StructuralPlan)
    names = _query_columns(plan)
    return merge(NamedTuple{Tuple(names)}(Tuple(plan.columns[k] for k in names)),
        _frozen_graph_values(plan))
end

# One binding owns the interpreter's named values. Each graph owns its prefix
# results, weakly keyed by the binding, so discarded catalogues release their
# graphs and caches. Graph copies share authored data definitions through their
# port names; anonymous values stay graph-local.
function _with_query_data(f, plan::StructuralPlan, spec, on_error)
    data = plan.data_values
    data === nothing && return f(nothing)
    lock(data.lock) do
        policies = ReactiveKernels._graph_binding_cache(Dict{Any,Any}, spec.graph, data.cache_owner)
        data.graphs[spec.graph] = WeakRef(policies)
        cache = get!(policies, (on_error, ReactiveKernels._plan_mode())) do
            ReactiveKernels._DataValues(spec.graph)
        end
        exprs, _ = _definition_exprs(plan)
        empty!(cache.supplied)
        if on_error === nothing
            for (nm, value) in data.values
                haskey(exprs, nm) && _symbol_haskey(spec.ports, nm) && _supplied(value) || continue
                cache.supplied[ReactiveKernels.canon_id(spec.graph, spec[nm].id)] = value
            end
        end
        result = f(cache)
        if on_error === nothing
            for nm in keys(exprs)
                _symbol_haskey(spec.ports, nm) || continue
                key = ReactiveKernels.canon_id(spec.graph, spec[nm].id)
                haskey(cache.values, key) && (data.values[nm] = cache.values[key])
            end
        end
        result
    end
end

function _prepare_cached(plan::StructuralPlan, spec; on_error = nothing, kwargs...)
    _with_query_data(plan, spec, on_error) do cache
        prepare(spec; kwargs..., on_error, _data_cache = cache)
    end
end

_prepare_cached_partition(plan, spec; kwargs...) =
    task_local_storage(() -> _prepare_cached(plan, spec; kwargs...),
        ReactiveKernels._PLAN_MODE, true)

# Run a preparation of `want` from `have` over `plan`'s inputs. When it
# needs a value the binding leaves absent, RK's planner finds no producer for
# that input; planning again with the absent inputs available shows which
# ones the query reads, and the query is refused naming their observations.
function _absent_refusal(f, plan::StructuralPlan, spec, have, want)
    absent = _absent_inputs(plan)
    isempty(absent) && return f()
    try
        return f()
    catch e
        e isa ReactiveKernels.PlanningError || rethrow()
        selected = try
            # Typed: `Set(… for r in selected.recipes for v in r.inputs)` below
            # over an untyped plan asks `IteratorSize`, which a package
            # defining it for its own iterator invalidates (snag
            # downstream-workl-75f8cba4).
            Base.invokelatest(ReactiveKernels.plan, spec;
                have = (have..., absent...), want)::ReactiveKernels.Plan
        catch
            rethrow(e)
        end
        # The planner collapses aliases (`k = <conditioned k>`): compare the
        # inputs' canonical values, not their port names.
        g = spec.graph
        canon(v) = ReactiveKernels.canon_id(g, v.id)
        reads = Set(canon(v) for r in selected.recipes for v in r.inputs)
        union!(reads, (canon(v) for v in selected.want))
        needed = filter(k -> haskey(spec.ports, k) && canon(spec.ports[k]) in reads, absent)
        isempty(needed) && rethrow(e)
        _refuse_absent(plan, unique!([_absent_source(plan.columns[k]) for k in needed]))
    end
end

# A cell query evaluates its observations' densities, which read them.
function _refuse_absent_cells(plan::StructuralPlan, names)
    # A selected observation can be frozen while its original raw input is
    # absent. Resolve public aliases from the actual observation column;
    # absence of an unrelated raw input with that public name is insufficient.
    aliased = Set{Symbol}(values(plan.observation_names))
    absent_values = Symbol[name for name in _absent_observations(plan) if name ∉ aliased]
    for (internal, _) in plan.observation_names
        get(plan.columns, internal, nothing) isa _Absent && push!(absent_values, internal)
    end
    absent = intersect(names, [_observation_name(plan, name) for name in absent_values])
    isempty(absent) || _refuse_absent(plan, absent)
    return nothing
end

function _refuse_absent(plan::StructuralPlan, names)
    quoted(ns) = join(("`$n`" for n in ns), ", ", " and ")
    them = quoted(names)
    it = length(names) == 1 ? "it" : "them"
    supply = unique!(Symbol[s for n in names for s in _absent_supply_names(plan, n)])
    what = supply == names ? "no value was supplied" :
        "no value was supplied for $(quoted(supply)), which " *
        (length(names) == 1 ? "it is" : "they are") * " computed from"
    throw(ContractValidationError("[query] this binding leaves $them absent " *
        "($what), and this query reads $it. Supply $(quoted(supply)), " *
        "or query values that do not read $it, such as a location by its " *
        "authored name or the `:observations` preset."))
end

# What a caller supplies to observe the absent `name`: its value, or, for a
# derived response (`_absent_derived_responses!`), the omitted data it reads.
function _absent_supply_names(plan::StructuralPlan, name::Symbol)
    name in _derived_response_names(plan) || return Symbol[name]
    order = _definition_read_orders(plan, _sorted_names(keys(plan.frozen.values)))[name]
    raw = Symbol[s for s in order if _is_absent_raw_source(plan, s, get(plan.columns, s, nothing))]
    return isempty(raw) ? Symbol[name] : raw
end

"""
    prepare_query(built, plan, preset::Symbol; on_error = nothing, exemplars = nothing,
                  inputs = (), have = ())

Prepare the `build_kernel` output `built` for a named workflow `preset`
over the sampler boundary (`:unconstrained` + data columns, data hoisted
via `bound=`). Thin wrapper over `ReactiveKernels.prepare` with
`want = workflow_wants(preset)` and the supplied `on_error` policy. The
optional `exemplars` tuple is forwarded to RK's native type-evidence path.
The returned kernel maps an unconstrained float vector to the preset node's
value. `plan` may be any binding that generates the same program as `built`
(other row counts, including zero, parameter extents and data values, or the
same source lowered in another gensym-created isolation module); one that
generates another program (other levels, data element types, missing entries,
another broadcast shape) is refused with a
`ContractValidationError` naming the first difference, since the graph would
evaluate the wrong program for it. The preparation itself is
world-age safe (callable from compiled functions), but the RAW returned
kernel closes over build-time eval'd code: call it from top level, wrap
the call in `Base.invokelatest`, or use [`SamplerQuery`](@ref), whose
calls cross that barrier only for a caller older than the query.

# Runtime inputs

`inputs` names data values of `plan` that each call supplies instead of the
binding: `q = prepare_query(built, plan, want; inputs = (:x,))` prepares once,
and `q(u, xx)` evaluates at `u` with `xx` in place of the bound `x`, giving
what preparing again on a binding with `x = xx` gives. Values follow `u` in
the order `inputs` names them. A number the model reads as a value (`s`) is
named as authored. With `exemplars`, the preparation adds the bound values of
the inputs to them.

Each call checks that every input has the type and size of its bound value
(`ArgumentError` otherwise). What binding computes from the inputs (data
definitions such as `w = f(x)` and value matrices) is evaluated again on every
call from the call's values, exactly as binding evaluates it, so it never
keeps the bound value. Only floating-point values may change: when such a
value changes an integer, a Boolean, a label, a range or the size of an
array (something that may index, count or size the program), the call throws
an `ArgumentError` and the value must be bound. Values reach the program as
given: a call checks their type and size, not the ranges binding checks for
observations.

Preparation refuses, with a `ContractValidationError` naming the reason, an
input that is not a data value the binding was given, one that binding checks
as an observation or against one (a value observed with `|` or `condition`, a
statistical response, weights, trials, scales, censoring bounds or cutpoints,
or data an observed definition is computed from), a factor's labels, and data
other than floating-point numbers and dense `Array`s of them (integer and
Boolean data index, count, size or select, and binding checks them value by
value). Bind such values with `bind_data`. A value pinned in the model call
(`model(; x, y)`) is data, not an observation, and may be an input.

# Given values

`have` cuts the program: it names values of the program each call gives
instead of the program computing them, such as a parameter, a definition or a
submodel's value by its path (`Symbol("delays.delay_params")`), as
`ReactiveKernels.prepare(built.spec; have, want)` cuts a kernel. The data stay
the binding's. `q = prepare_query(built, plan, (:traj,); have = (:k,))` is
called `q(u, k)`: the given values follow `u` (and a model's integer state) in
the order `have` names them, then come the runtime `inputs`. The query
computes what it reads of the program from them, the data and `u`; a cut that
reads none of `u` leaves it unread, and its length is then not checked.
`exemplars` then gives one value per argument before the runtime inputs: `u`,
the integer state and the given values. `have` may not name `unconstrained`, a
datum or a value binding computes from the data. `cpp_source(built, plan;
have, want)` emits the same cut.
"""
function prepare_query(built, plan::StructuralPlan, preset::Symbol;
        on_error = nothing, exemplars = nothing, inputs = (), have = ())
    return _prepare_wants(_query_build(built, plan, inputs), plan, workflow_wants(preset);
        on_error, exemplars, inputs, given = have)
end

"""
    prepare_query(built, plan, values::Tuple{Vararg{Symbol}}; on_error = nothing,
                  exemplars = nothing, inputs = (), have = ())

Prepare the authored `values` of the model by name, over the same sampler
boundary as a preset: a definition (`h_out = h[T]`), a recurrence's carried
array, a per-index output of a `@plate` (`h_out[g] = …`). The kernel maps an
unconstrained vector to their values, a tuple in that order; one name gives its
value itself, as one WANT of `ReactiveKernels.prepare` does. A workflow preset
name is refused (query it with the `Symbol` method). The same tuple is a
`prepare_query_ad` preset for pullbacks and pushforwards:
`prepare_query_ad(prepare_ad_pullback, built, plan, (:h_out,), backend, 1.0, u0)`.
`inputs` leaves data values as call arguments, `q(u, xx)`, and `have` takes
values of the program as given, `q(u, k)`, exactly as for a preset (see
"Runtime inputs" and "Given values" there).
"""
function prepare_query(built, plan::StructuralPlan, values::Tuple{Vararg{Symbol}};
        on_error = nothing, exemplars = nothing, inputs = (), have = ())
    isempty(values) && throw(ContractValidationError(
        "[query] name at least one authored value"))
    for name in values
        haskey(WORKFLOW_WANTS, name) && throw(ContractValidationError(
            "[query] $name is a workflow preset, not an authored value; query it as " *
            "`prepare_query(built, plan, :$name)`"))
    end
    return _prepare_wants(_query_build(built, plan, inputs), plan, values;
        on_error, exemplars, inputs, given = have)
end

# Prepare the built graph over the sampler boundary for one WANT node or a
# tuple of them (a tuple-WANT kernel returns a tuple in that order). `given`
# are the values each call gives (`have`), after `u` and the integer state.
function _prepare_wants(built, plan::StructuralPlan, want;
        on_error = nothing, exemplars = nothing, inputs = (), nonallocating = nothing,
        given = ())
    isbound(plan) || throw(ContractValidationError(
        "[query] prepare_query requires a bound plan (bind_data first)"))
    _check_built_program(built, plan)
    _refuse_integer_conditional_values(plan, built.spec, want)
    given = _given_values("[query]", built.spec, _boundary_names(_query_have(plan)), given)
    inputs isa Symbol && (inputs = (inputs,))
    isempty(inputs) || return _prepare_wants_inputs(built, plan, want, inputs;
        on_error, exemplars, given)
    # World-age barrier: `built.spec` holds closures eval'd at build time
    # (newer than any already-compiled caller), so partial evaluation must
    # run at the latest world. Same barrier guards every call below.
    have = (_query_have(plan)..., given...)
    return _absent_refusal(plan, built.spec, have, want) do
        Base.invokelatest(_prepare_cached, plan, built.spec; have,
            want, bound = _query_bound(plan), on_error, exemplars,
            _nonallocating = nonallocating)
    end
end

# Elimination moves dependent definitions into the state loop. These no
# longer have one value at the remaining coordinates. Diagnose only known
# values absent from the resulting graph; independent values stay queryable.
function _refuse_integer_conditional_values(plan, spec, want)
    isempty(plan.marginalized_integers) && return nothing
    names = want isa Tuple ? want : (want,)
    known = _all_name_set(plan)
    missing = filter(n -> !haskey(spec.ports, n) &&
        (n in known || n === :_ppl_observations), names)
    isempty(missing) && return nothing
    throw(ContractValidationError("[query] " * _quoted_names(missing) *
        " depends on an eliminated integer and has no single value at `u`. " *
        "Query it on the conditional model with explicit integer state; " *
        "use `prepare_discrete_latents` for the eliminated states' joint posterior " *
        "or `prepare_predictive` for joint predictive draws."))
end

# A build serves every binding of its program, and each binding packs and names
# its own coordinates: a query reads this binding's layout, never the one the
# build was made with. The same positions and labels keep the build itself.
function _binding_build(built, plan::StructuralPlan)
    (built isa NamedTuple && hasproperty(built, :layout) && isbound(plan)) || return built
    layout = assign_layout(plan)
    _same_layout(layout, built.layout) && return built
    return merge(built, (; layout))
end
_same_layout(a::LayoutTable, b::LayoutTable) = a.total == b.total &&
    length(a.entries) == length(b.entries) &&
    all(x.name === y.name && x.offset == y.offset && x.size == y.size && x.dims == y.dims &&
        _same_labels(_held_labels(x), _held_labels(y)) for (x, y) in zip(a.entries, b.entries)) &&
    isequal(a.axis_labels, b.axis_labels)
# Labels held as a name and a shape are the same when those are: comparing
# two bindings' layouts builds none.
_same_labels(x::_IndexedLabels, y::_IndexedLabels) = x.name === y.name && x.dims == y.dims
_same_labels(x, y) = isequal(_entry_labels(x), _entry_labels(y))

# A built graph evaluates the program its build generated. A binding that
# generates the same program (other row counts, parameter extents, level labels
# and data values, or another gensym-created lowering namespace) evaluates on it
# exactly as on its own build. A binding that generates another program
# (data element types, missing entries, another broadcast shape) needs its own
# build;
# evaluating the old graph on it can be silently wrong, so it is refused.
# Values made outside `build_kernel` carry no `program` and are not checked.
# A value the binding leaves absent has the type its input has in the built
# program: the binding supplies no value to say otherwise.
function _check_built_program(built, plan::StructuralPlan)
    # Base's `hasproperty` spelled out, so a package adding a `hasproperty`
    # method does not invalidate this untyped call (snag downstream-workl-75f8cba4).
    :program in propertynames(built) || return nothing
    _checked_program(plan, built.program) && return nothing
    # Generating reads the model's own bindings (its helper functions and
    # laws), which can be newer than the caller: a caller that evaluates a
    # model and prepares it in one function. `build_kernel` generates behind
    # the same barrier (`_build_kernel_latest`).
    program = Base.invokelatest(_binding_program, plan, built.program)::Expr
    _same_program(program, built.program) || throw(ContractValidationError(
        "[query] this binding generates a " *
        "different program than the one this graph was built from, so it " *
        "needs its own `build_kernel(plan)`. First difference, " *
        _program_difference(built.program, program)))
    _record_checked_program!(plan, built.program)
    return nothing
end

# The program the binding `plan` generates, in the form a build records it:
# its absent inputs typed as in `program`, the build's.
function _binding_program(plan::StructuralPlan, program::Expr)
    typed = _absent_typed_as(plan, program)
    return _program_identity(kernel_expr(typed, assign_layout(typed)))
end

# A binding generates its program from its own fields and bound values, which
# no step mutates (plans are immutable by contract), so a binding that
# generated a build's program once does again. Generating it costs the whole
# program, however small the query: about 45 s on a 224k-coordinate BRM
# program, paid by every preparation of one cell (snag
# `brm-s-nlme-cell-d70abd20`). So each binding is checked against each build
# once. The record sits in the binding's lowering cache (`_structural_cache`)
# and holds the binding's column table and the build's program weakly.
mutable struct _CheckedPrograms
    const columns::WeakRef
    programs::Vector{WeakRef}
end

_checked_program_key(plan::StructuralPlan) =
    (:checked_program, _structure_fields(plan), objectid(plan.columns), plan.n_obs)

function _checked_program(plan::StructuralPlan, program::Expr)
    cache = _structural_cache(plan)
    lock(cache.lock) do
        checked = get(cache.entries, _checked_program_key(plan), nothing)
        checked isa _CheckedPrograms && checked.columns.value === plan.columns &&
            any(ref -> ref.value === program, checked.programs)
    end
end

function _record_checked_program!(plan::StructuralPlan, program::Expr)
    cache = _structural_cache(plan)
    key = _checked_program_key(plan)
    lock(cache.lock) do
        checked = get(cache.entries, key, nothing)
        if !(checked isa _CheckedPrograms && checked.columns.value === plan.columns)
            length(cache.entries) >= _STRUCTURAL_CACHE_LIMIT && empty!(cache.entries)
            checked = cache.entries[key] = _CheckedPrograms(WeakRef(plan.columns), WeakRef[])
        end
        filter!(ref -> ref.value !== nothing, checked.programs)
        push!(checked.programs, WeakRef(program))
    end
    return nothing
end

function _absent_typed_as(plan::StructuralPlan, program::Expr)
    absent = _absent_inputs(plan)
    isempty(absent) && return plan
    types = Dict{Symbol,Any}()
    for a in program.args[1].args[2:end]
        Meta.isexpr(a, :(::), 2) && a.args[1] isa Symbol && (types[a.args[1]] = a.args[2])
    end
    columns = copy(plan.columns)
    for k in absent
        v, T = columns[k], get(types, k, nothing)
        T isa Type || continue
        rank = get(_binding_cell_ranks(plan), k, nothing)
        if rank !== nothing && typeintersect(T, AbstractVector{<:AbstractArray{<:Any,rank}}) === Union{}
            _fail(k, "the built program's input $T disagrees with the declared cell rank $rank")
        end
        if v isa _AbsentArray && T <: AbstractVector{<:AbstractArray} && ndims(v) == 1
            # The graph observes one array per index: one cell per index,
            # each of one entry (shapes are not part of the program).
            columns[k] = _absent_cells(v.name, eltype(T),
                fill(ntuple(_ -> 1, ndims(eltype(T))), length(v)))
        elseif v isa _AbsentCells && T <: AbstractVector{<:AbstractArray}
            columns[k] = _AbsentCells{eltype(T)}(v.name, v.cells)
        elseif v isa _AbsentArray && T <: AbstractArray && ndims(T) == ndims(v)
            columns[k] = _AbsentArray{eltype(T),ndims(v)}(v.name, v.dims)
        elseif v isa _AbsentNumber && T <: Real
            # A generated scalar signature admits its represented value or
            # that value's absence marker; retain the marker's concrete type.
            marker = typeintersect(T, _AbsentNumber)
            columns[k] = marker !== Union{} && isconcretetype(marker) ?
                marker(v.name) : _AbsentNumber{T}(v.name)
        end
    end
    return _with(plan; columns)
end

function _program_difference(built::Expr, other::Expr)
    # Fresh `Expr` nodes for `remove_linenums!` to edit; the values they hold
    # are only printed. A long quoted array (a presence mask) prints as its
    # summary and ends.
    text(x) = x === nothing ? "(absent)" :
        sprint(print, x isa Expr ? Base.remove_linenums!(_elide_long_arrays(x)) :
            _elide_long_arrays(x))
    sig(def) = def.args[1]
    _same_program(sig(built), sig(other)) || return "in the data arguments:\n  built: " *
        text(sig(built)) * "\n  this:  " * text(sig(other))
    body(def) = Any[x for x in def.args[2].args if !(x isa LineNumberNode)]
    a, b = body(built), body(other)
    for i in 1:max(length(a), length(b))
        x, y = get(a, i, nothing), get(b, i, nothing)
        _same_program(x, y) && continue
        return "statement $i:\n  built: " * text(x) * "\n  this:  " * text(y)
    end
    return "in the program's layout"
end

# A copy of `x` whose quoted arrays of more than `limit` elements are
# replaced by a one-line summary with their first and last elements.
function _elide_long_arrays(x; limit = 20)
    x isa Expr && return Expr(x.head, Any[_elide_long_arrays(a; limit) for a in x.args]...)
    x isa QuoteNode && x.value isa AbstractArray && length(x.value) > limit || return x
    v = vec(x.value)
    shown(r) = join((string(e) for e in v[r]), ", ")
    return "<" * summary(x.value) * ": " * shown(1:6) * ", … (" *
        string(length(v) - 8) * " more), " * shown(length(v) - 1:length(v)) * ">"
end

# The state a query's calls change: the integer state Gibbs reassigns, and the
# value a gradient call stores on the barrier path (`_latest_value`). It also
# holds the kernel and gradient, so the barrier path crosses with this one
# reference: `Base.invokelatest` would copy an immutable query to the heap on
# every call.
mutable struct _SamplerCell{K,P,D}
    const kernel::K
    const ad::P
    discrete::D
    value::Float64
end

"""
    SamplerQuery

Reusable sampler-space density + gradient over a built program: the prepared
`:posterior` value kernel plus its `prepare_ad` gradient preparation.
Construct with [`prepare_sampler`](@ref); not thread-safe (one per caller).

The density and gradient calls enter the prepared kernel and gradient
directly, so they allocate only what the kernel or gradient itself allocates
and take no world-age barrier. That holds for a caller in the latest world.
A caller still running in an older world,
such as a function that built and prepared the query after the build (or the
caller itself) had defined new methods, calls through `Base.invokelatest`
instead: its compiled code cannot see those methods. This also preserves
redefinitions made after preparation. That path boxes the
density value (16 bytes per call) and is otherwise the same.

With `LogDensityProblems` loaded, a query is a first-order LogDensityProblems
target over all `layout.total` packed coordinates, for WarmupHMC, Pathfinder
or an optimizer: it implements `dimension`, `capabilities`
(`LogDensityOrder{1}`), `logdensity` (`q(u)`) and `logdensity_and_gradient`,
which returns a fresh gradient vector on every call. Give each concurrent
chain its own query; a `deepcopy` is an independent query.

A point where a numerical method cannot evaluate the model, such as an ODE
its solver cannot integrate there (`ReactiveKernels.NumericalFailure`, for
example `ReactiveKernels.ODESolveFailure`), is outside the target's support:
the value is `-Inf` and the gradient is filled with `NaN`, as Stan rejects a
proposal whose ODE solve fails. Every other exception propagates. The query
evaluates the next point as usual afterwards. A query whose program cannot
reach such a failure (no ODE solve, and nothing but the packages' own code and
the caller's data: no helper function or law of the caller's) skips the
exception handler on every call; [`prepare_sampler`](@ref) decides that.

A query is an immutable value: its kernel, gradient and layout travel with it,
so a caller holding the query in a local variable or an immutable field passes
them to the call as they are. A caller that keeps it in a field of a mutable
struct makes every call gather them from the heap again (about 1 to 7 ns on
small models): keep the query in an immutable holder where that matters. What
a query changes, its integer state `q.discrete` (which Gibbs reassigns,
`q.discrete = values`), lives in a mutable cell the query shares with its
copies; `deepcopy` gives an independent query.
"""
struct SamplerQuery{K,P,L,D,F}
    kernel::K
    ad::P
    layout::L
    cell::_SamplerCell{K,P,D}
    # `F` is whether the program may throw a `ReactiveKernels.NumericalFailure`
    # (`_numerical_failure_possible`): only then do the calls enter a handler.
    function SamplerQuery{K,P,L,D,F}(kernel::K, ad::P, layout::L,
                                     cell::_SamplerCell{K,P,D}) where {K,P,L,D,F}
        F isa Bool || throw(ArgumentError("SamplerQuery: `F` must be a Bool; got $(repr(F))"))
        new{K,P,L,D,F}(kernel, ad, layout, cell)
    end
end

# A query built from its parts may fail numerically unless the caller knows
# its program cannot (`prepare_sampler`, `_numerical_failure_possible`).
SamplerQuery(kernel, ad, layout, discrete = nothing) =
    _sampler_query(kernel, ad, layout, discrete, true)
_sampler_query(kernel::K, ad::P, layout::L, discrete::D, may_fail::Bool) where {K,P,L,D} =
    SamplerQuery{K,P,L,D,may_fail}(kernel, ad, layout,
                                   _SamplerCell{K,P,D}(kernel, ad, discrete, NaN))

const _FallibleSampler = SamplerQuery{<:Any,<:Any,<:Any,<:Any,true}
const _InfallibleSampler = SamplerQuery{<:Any,<:Any,<:Any,<:Any,false}

# `q.discrete` and `q.discrete = values` read and write the shared cell.
@inline function Base.getproperty(q::SamplerQuery, name::Symbol)
    name === :discrete && return getfield(getfield(q, :cell), :discrete)
    return getfield(q, name)
end
function Base.setproperty!(q::SamplerQuery, name::Symbol, x)
    name === :discrete && return setproperty!(getfield(q, :cell), :discrete, x)
    return setfield!(q, name, x)
end
Base.propertynames(::SamplerQuery, private::Bool = false) =
    private ? (:kernel, :ad, :layout, :discrete, :cell) : (:kernel, :ad, :layout, :discrete)

# Per-evaluation calls cross the world-age barrier with references only.
# `Base.invokelatest` passes each argument as a boxed reference, so a prepared
# kernel or AD operator stored inline in an immutable query was copied to the
# heap on every call (1.1-2.5 KB per sampler gradient of a small model). The
# other query types are mutable, so the query itself crosses uncopied;
# `SamplerQuery` crosses with its mutable cell instead. A value call
# returns its value through the barrier, which keeps it differentiable through
# the query (callers differentiate `q(u, i)`). A gradient call instead stores
# its value in the query's (or cell's) `value` field rather than returning a boxed
# `(value, gradient)` tuple; queries are one per caller, so the field is never
# shared. The helpers specialize on their function and argument count; an
# unspecialized vararg method called dynamically would allocate and dispatch
# again inside.
_store_value!(f::F, query, args::Vararg{Any,N}) where {F,N} =
    (query.value = f(query, args...); nothing)
function _latest_value(f::F, query, args::Vararg{Any,N}) where {F,N}
    Base.invokelatest(_store_value!, f, query, args...)
    return query.value
end

# The world the running task executes in: its compiled code sees the methods
# defined up to this world and no later ones.
@static if isdefined(Base, :tls_world_age)
    _caller_world() = Base.tls_world_age()
else
    _caller_world() = ccall(:jl_get_tls_world_age, UInt, ())
end

# Whether a `SamplerQuery` call from the running task may enter the prepared
# kernel and gradient directly. Only the latest world sees everything that
# `Base.invokelatest` would. Comparing with the preparation world is not
# enough: a still-running caller can redefine a helper after preparation and
# must see that redefinition too. Read the counter at each call; no query-local
# world survives a later definition or a package-image restore.
@inline _sampler_direct(::SamplerQuery) = _caller_world() == Base.get_world_counter()

"""
    prepare_sampler(built, plan, u0::AbstractVector{<:Real}; backend, on_error = nothing, retain = (), warm = false, native_forward_batch = false, nonallocating = :auto) -> SamplerQuery

Prepare a reusable [`SamplerQuery`](@ref): the `:sampler`-cut value kernel
plus a `prepare_ad` gradient with `active = :unconstrained`. `u0` is a
length-consistent type/shape exemplar (checked against `layout.total`
before any preparation work). The non-allocating sampler (the default, below)
also evaluates the density once at `u0` to give its operations their buffers:
operations that evaluation does not reach, including those after a throw (an
ODE that does not integrate at `u0`, say), allocate on every gradient call,
with unchanged values and gradients. A density that throws at `u0` is prepared
anyway, with a warning naming the error; prepare at a point where the model
evaluates, such as a start point, for every buffer to be reused. `backend` is any
`DifferentiationInterface.AbstractADType` (e.g. `AutoEnzyme` reverse mode).
`on_error` is forwarded to [`prepare_query`](@ref). The backend's package
must be loaded in the calling session (`using Enzyme` for `AutoEnzyme`);
the backend value alone does not load
DifferentiationInterface's backend extension, and preparation without it
fails loudly naming the missing `using`.

The sampler passes its converted `Vector{Float64}` exemplar to native
preparation by default. Its public calls convert other real vectors to that
type; the prepared native kernel uses the concrete type to infer plate inputs
without fixing the vector's length.

`retain` names further query presets (`:pointwise`, `:likelihood`, `:prior`,
`:log_jacobian`) whose values the gradient's own primal sweep returns through
[`sampler_value_gradient_and_retained!`](@ref), with no second primal pass.
It needs a backend that keeps that sweep's values (reverse-mode
`AutoEnzyme`; see `ReactiveKernels.ad_retains_primal_sweep`).

`warm = true` compiles the gradient during preparation (`prepare_ad`'s `warm`),
so [`sampler_value_and_gradient!`](@ref) with a `Vector{Float64}` point runs
compiled code from its first call.

The sampler preserves an explicitly requested AD mode. Native forward batching
is disabled by default. With `AutoEnzyme()` (no explicit mode), the opt-in
`native_forward_batch = true` may select one batched forward sweep for a pure
independent summed plate with one to four active coordinates. It differentiates
the unchanged generated kernel, including priors and transforms. Explicit
reverse mode, wider, effectful, scan, and retained-output programs keep the
ordinary reverse preparation. The opt-in forward preparation keeps a reverse
operator for a later input with a different active shape.

The sampler is non-allocating by default. `nonallocating = :auto` prepares
the density and its gradient over `ReactiveKernels.prepare_nonallocating`
unless the request needs the ordinary sampler:
- `retain`: ReactiveKernels does not build retained outputs over a
  non-allocating kernel yet;
- `native_forward_batch = true`: forward batching does not apply;
- a backend other than reverse-mode `AutoEnzyme`: a dual-number backend cannot
  run the non-allocating gradient;
- a program with a multi-output recipe (a destructuring assignment), which a
  non-allocating kernel does not take;
- a program whose plates run as matrix products (ReactiveKernels' batched
  plates), which a non-allocating program runs cell by cell.

`nonallocating = true` requires it, and those requests then fail;
`nonallocating = false` prepares the ordinary sampler.

The opt-in generated plate reverse (`ReactiveKernels.with_plate_reverse`)
also applies to non-allocating gradients. Eligible summed plates use their
generated reverse after cache activity and ownership have been determined;
other regions keep the backend's ordinary reverse.

A non-allocating sampler writes every operation with a destination-passing form
into a buffer the query owns: an evaluation reuses the same memory instead of
allocating fresh observation-length intermediates (matrix-vector products,
plate outputs) on every call. Values and gradients equal the ordinary
sampler's. The density is usually faster, and loses less when another
allocating process shares the CPU core; the reverse gradient is faster on most
programs and slower on some, so measure both on the model you fit
(`nonallocating = false`). The query keeps the buffers, which is why a query
serves one caller at a time. Its type, like the ordinary sampler's, does not
depend on the values of bound numbers: another binding of the same build
reuses the compiled density and gradient, and each query still owns its
buffers.

A program that factors a sampled covariance (`MvNormal` with a computed
covariance, such as a Gaussian process) keeps a non-allocating density but
differentiates the ordinary program, and its gradient allocates what the
ordinary gradient does. With every array of that density reused, reverse mode
must tape them, because it cannot prove one buffer disjoint from another:
the gradient took 1.4 to 3 times the ordinary one.
"""
function prepare_sampler(built, plan::StructuralPlan, u0::AbstractVector{<:Real};
        backend, on_error = nothing, retain::Tuple = (), warm::Bool = false,
        native_forward_batch::Bool = false, nonallocating::Union{Bool,Symbol} = :auto,
        discrete = nothing)
    choice = nonallocating
    nonallocating = _sampler_nonallocating(choice, backend, retain,
                                           native_forward_batch)
    built = _sampler_build(_binding_build(built, plan), plan)
    layout = built.layout::LayoutTable
    length(u0) == layout.total || throw(ContractValidationError(
        "[query] exemplar length $(length(u0)) ≠ layout total $(layout.total)"))
    u = Vector{Float64}(u0)
    discrete = _query_integer_state(plan, layout, discrete)
    exemplar = (u, _discrete_args(discrete)...)
    # `:auto` takes the non-allocating program wherever the checks below would
    # (`_sampler_selects_nonallocating`), and ReactiveKernels then prepares no
    # more of the ordinary program than that decision needs: nothing runs it.
    selection = choice === :auto && nonallocating ?
        ReactiveKernels._NonallocatingSelection(_sampler_selects_nonallocating) : nothing
    kern = _prepare_wants(built, plan, workflow_wants(:sampler); on_error,
        exemplars = exemplar, nonallocating = selection)
    if kern isa ReactiveKernels.NonAllocatingKernel
        prep = Base.invokelatest(prepare_ad, kern, backend, exemplar...;
            active = :unconstrained, retain = (), warm)
        # Read from the program as prepared, which the gradient also runs.
        return _sampler_query(kern, prep, layout, discrete, _numerical_failure_possible(kern))
    end
    kern = ReactiveKernels._kernel_latest_prepared(kern)
    gradient_kernel, wants = if isempty(retain)
        kern, ()
    else
        wants = _retained_wants(retain)
        ReactiveKernels._kernel_latest_prepared(_prepare_wants(built, plan,
            (workflow_wants(:sampler), wants...); on_error,
            exemplars = exemplar)), wants
    end
    # `:auto` also keeps the ordinary sampler for a program a non-allocating
    # kernel cannot take, and for a program whose plates run as
    # matrix products, which a non-allocating program runs cell by cell.
    choice === :auto && nonallocating && (nonallocating =
        ReactiveKernels._nonallocating_plan_supported(kern.plan) &&
        !ReactiveKernels._runs_batched_plates(kern))
    # A factored sampled covariance differentiates the ordinary program.
    ordinary_gradient = nonallocating && isempty(wants) && _factors_covariance(kern)
    # Read from the programs as prepared: a non-allocating kernel and the
    # gradient run the same operations.
    may_fail = _numerical_failure_possible(kern, gradient_kernel)
    if nonallocating
        density_kernel = Base.invokelatest(ReactiveKernels.prepare_nonallocating, kern, exemplar...)
        ordinary_gradient || (gradient_kernel = isempty(wants) ? density_kernel :
            Base.invokelatest(ReactiveKernels.prepare_nonallocating, gradient_kernel, exemplar...))
        kern = density_kernel
    end
    # The non-allocating `prepare_ad` method takes no forward-batching keyword.
    forward = nonallocating && !ordinary_gradient ? (;) :
        (; native_forward_batch = native_forward_batch && discrete === nothing &&
        isempty(wants) && ReactiveKernels._native_forward_batch_eligible(
            backend, gradient_kernel, u))
    prep = Base.invokelatest(prepare_ad, gradient_kernel, backend,
        exemplar...; active = :unconstrained, retain = wants, warm, forward...)
    return _sampler_query(kern, prep, layout, discrete, may_fail)
end

# The residual plans whose sampler `:auto` prepares non-allocating, given that
# their ordinary program runs no plate as matrix products: a plan a
# non-allocating kernel takes, which factors no sampled covariance (whose
# gradient differentiates the ordinary program).
_sampler_selects_nonallocating(p::ReactiveKernels.Plan) =
    ReactiveKernels._nonallocating_plan_supported(p) && !_factors_covariance(p)

# `nonallocating = :auto` (decision `0nxki1e`): the non-allocating sampler
# wherever it applies, the ordinary one where the request needs it.
_sampler_nonallocating(choice::Bool, backend, retain::Tuple, forward_batch::Bool) = choice
function _sampler_nonallocating(choice::Symbol, backend, retain::Tuple,
                                forward_batch::Bool)
    choice === :auto || throw(ArgumentError(
        "`nonallocating` must be `true`, `false` or `:auto`; got $(repr(choice))"))
    isempty(retain) && !forward_batch &&
        ReactiveKernels._nonallocating_ad_default(backend)
end

# Whether a program factors a covariance: a recipe, in any plate or scan body,
# calls the `MvNormal` or `MvTDist` slices density, whose `@traceable` body
# calls `_covariance_cholesky`. `prepare_sampler` keeps its gradient on the ordinary
# program under `nonallocating = true` (decision `0tqz3lo`): the covariance, its
# factor and its solved margins would otherwise all sit in reused buffers that
# reverse mode tapes, as `Enzyme.API.printperf!` reports.
_source_mentions(ex, name::Symbol) = ex === name ||
    (ex isa Expr && any(a -> _source_mentions(a, name), ex.args))
_factors_covariance(kernel) = any(entry ->
        _source_mentions(entry.recipe.source, :_mvnormal_slices_logpdf) ||
        _source_mentions(entry.recipe.source, :_mvt_slices_logpdf),
    ReactiveKernels.recipe_inventory(kernel))

# The WANT nodes for retained presets. The sampler density is the gradient's
# own value, so it is not a retained output.
function _retained_wants(retain::Tuple)
    allunique(retain) || throw(ArgumentError(
        "[query] retain names the same preset more than once: $retain"))
    map(retain) do preset
        preset isa Symbol || throw(ArgumentError(
            "[query] retain entries are query preset names; got $(repr(preset))"))
        preset === :sampler && throw(ArgumentError(
            "[query] the sampler density is the gradient's value; retain " *
            "only other presets $(filter(!=(:sampler), keys(WORKFLOW_WANTS)))"))
        workflow_wants(preset)
    end
end

# `invokelatest` infers `Any`, so assert the public density contract after it.
# Each path returns on its own: joined first, the direct value would be boxed
# into the barrier's `Any`.
# A numerical failure (`ReactiveKernels.NumericalFailure`) is a point outside
# the support: `-Inf`. Anything else is not, so it propagates. A program that
# cannot fail numerically enters no handler: Julia sets one up on every call.
"""
    (q::SamplerQuery)(u) -> Float64

Posterior value at unconstrained `u`. Zero-copy for `Vector{Float64}` (the
HMC-loop case); any other real vector is converted. `u` must have
`q.layout.total` entries.
"""
function (q::_FallibleSampler)(u::Vector{Float64})
    try
        _sampler_direct(q) && return _sampler_density(q, u)::Float64
        return Base.invokelatest(_sampler_density, getfield(q, :cell), u)::Float64
    catch err
        err isa ReactiveKernels.NumericalFailure || rethrow()
        return -Inf
    end
end
function (q::_InfallibleSampler)(u::Vector{Float64})
    _sampler_direct(q) && return _sampler_density(q, u)::Float64
    return Base.invokelatest(_sampler_density, getfield(q, :cell), u)::Float64
end
(q::SamplerQuery)(u::AbstractVector{<:Real}) = q(Vector{Float64}(u))
_sampler_density(q::Union{SamplerQuery,_SamplerCell}, u) =
    q.kernel(u, _discrete_args(q.discrete)...)

# The value is a `Float64` on both paths, as the query's `value` field makes it
# on the barrier path, so the result type does not follow a gradient whose value
# type inference cannot see.
"""
    sampler_value_and_gradient!(q::SamplerQuery, g::AbstractVector, u)

Posterior value and gradient at unconstrained `u`, writing the gradient
into `g` in place. Returns the `(value, g)` pair. `g` must be a
valid gradient destination for `u`; `u` is converted to `Vector{Float64}`
unless it already is one. Where a numerical method cannot evaluate the model
(`ReactiveKernels.NumericalFailure`) the value is `-Inf` and `g` is filled
with `NaN`; every other exception propagates.
"""
function sampler_value_and_gradient!(q::_FallibleSampler, g::AbstractVector, u::Vector{Float64})
    value = try
        _sampler_value_and_gradient!(q, g, u)
    catch err
        err isa ReactiveKernels.NumericalFailure || rethrow()
        fill!(g, NaN)
        -Inf
    end
    return (value, g)
end
sampler_value_and_gradient!(q::_InfallibleSampler, g::AbstractVector, u::Vector{Float64}) =
    (_sampler_value_and_gradient!(q, g, u), g)
sampler_value_and_gradient!(q::SamplerQuery, g::AbstractVector, u::AbstractVector) =
    sampler_value_and_gradient!(q, g, Vector{Float64}(u))
@inline _sampler_value_and_gradient!(q::SamplerQuery, g, u) =
    _sampler_direct(q) ? _sampler_gradient!(q, g, u) :
        _latest_value(_sampler_gradient!, getfield(q, :cell), g, u)
# A declared return type avoids dynamically dispatching `convert` when an
# uninferred AD value is already Float64, while preserving conversion of other
# real values just as assignment to `query.value` does on the latest path.
function _sampler_gradient!(q::Union{SamplerQuery,_SamplerCell}, g, u)::Float64
    args = _discrete_args(q.discrete)
    result = ad_value_and_gradient!(q.ad, g, u, args...)
    # Read the value without boxing it. A pair inferred as a tuple gives its
    # value field directly; testing the whole pair's type would put the pair on
    # the heap when inference cannot see its value (48 bytes per call). An
    # uninferred pair is the opposite: a field of a pair of unknown layout comes
    # out boxed, and so would a dynamic `first`, so narrow it to the ordinary
    # pair first. Both reads give the same value; inference only picks the one
    # that allocates nothing. Other result and value types keep the conversion
    # above.
    if Base.promote_op(ad_value_and_gradient!, typeof(q.ad), typeof(g), typeof(u),
                       map(typeof, args)...) <: Tuple
        value = getfield(result, 1)
        value isa Float64 && return value
    else
        result isa Tuple{Float64,typeof(g)} && return getfield(result, 1)
    end
    return first(result)
end

"""
    ReactiveKernels.ad_cost_profile(q::SamplerQuery, u; kwargs...)

Where the posterior value `q(u)` and its gradient
`sampler_value_and_gradient!(q, g, u)` spend their time at `u`, split by the
statements of the prepared program: the authored names (`mu`), the
likelihood and prior terms (`_ppl_lik_y`, `_ppl_prior_z`), `log_jacobian`, and
a plate cell's statements as `plate_<name>`. `ReactiveKernels.ad_cost_profile`
documents the measurement, `threshold`, sampling budgets and the result.
"""
function ReactiveKernels.ad_cost_profile(q::SamplerQuery, u::AbstractVector{<:Real};
                                         kwargs...)
    position = Vector{Float64}(u)
    length(position) == q.layout.total || throw(ArgumentError(
        "ad_cost_profile: the position has $(length(position)) entries; the " *
        "sampler's layout has $(q.layout.total)"))
    gradient = similar(position)
    ReactiveKernels.ad_cost_profile(() -> q(position),
        () -> sampler_value_and_gradient!(q, gradient, position); kwargs...)
end

"""
    sampler_value_gradient_and_retained!(q::SamplerQuery, g::AbstractVector, u)

Posterior value and gradient at unconstrained `u` as
[`sampler_value_and_gradient!`](@ref) computes them, plus the presets named
by `prepare_sampler(...; retain)` evaluated by the same primal sweep. Returns
`(value, g, retained)`, where `retained` is a `NamedTuple` keyed by those
preset names (`retained.pointwise` has the shape `prepare_query(…, :pointwise)`
returns). Each call returns freshly computed retained values. The retained
presets have no value where a numerical method cannot evaluate the model, so
this call throws that `ReactiveKernels.NumericalFailure` instead of answering
`-Inf`.
"""
function sampler_value_gradient_and_retained!(q::SamplerQuery, g::AbstractVector,
        u::AbstractVector)
    v = u isa Vector{Float64} ? u : Vector{Float64}(u)
    return Base.invokelatest(_sampler_retained!, getfield(q, :cell), g, v)
end
_sampler_retained!(q::_SamplerCell, g, u) = ad_value_gradient_and_retained!(q.ad, g, u, _discrete_args(q.discrete)...)

"""
    QueryAD

A prepared ReactiveKernels derivative operator over one query of a built
program, plus the program's [`LayoutTable`](@ref). Construct one with
[`prepare_query_ad`](@ref). The ReactiveKernels derivative calls accept it in
place of the prepared operator, with the unconstrained vector as the one
argument: `ad_gradient(q, u)`, `ad_value_and_gradient!(q, g, u)`,
`ad_pullback(q, seed, u)`, `ad_pushforward(q, tangents, u)`,
`ad_hvp(q, tangents, u)`, `ad_gradient_and_hvp(q, tangents, u)`,
`ad_third(q, tangents, u)`, `ad_gradient_hvp_and_third(q, tangents, u)` and
their other value/in-place forms. Each call carries the `Base.invokelatest` barrier
the query's build-time code needs, so they are safe from compiled callers.
Not thread-safe (one per caller).
"""
mutable struct QueryAD{P,L,D}
    const prepared::P
    const layout::L
    discrete::D
end
QueryAD(prepared, layout) = QueryAD(prepared, layout, nothing)

struct _IndexedValue
    name::Symbol
end

"""
    indexed_value(name::Symbol)

Select one row of the authored plate that produces `name`. Use this selector
with [`prepare_query`](@ref) or [`prepare_query_ad`](@ref). The row index is a
call argument, so one preparation can serve rows of different lengths.
"""
indexed_value(name::Symbol) = _IndexedValue(name)

mutable struct _IndexedValueQuery{K}
    const kernel::K
    const ncoordinates::Int
end

mutable struct _IndexedValueAD{P}
    const prepared::P
    const ncoordinates::Int
end

function _indexed_active(x::AbstractVector{<:Real}, n::Int)
    length(x) == n || throw(ContractValidationError(
        "[query] active length $(length(x)) ≠ selection length $n"))
    return x isa Vector{Float64} ? x : Vector{Float64}(x)
end

_indexed_value(q, x, row) = q.kernel(x, row)
(q::_IndexedValueQuery)(x, row) =
    Base.invokelatest(_indexed_value, q, _indexed_active(x, q.ncoordinates), row)

"""
    prepare_query(built, plan, indexed_value(name); base, coordinates, locality=nothing)

Prepare `q(x, row)` for one value of the named plate. Preparation snapshots
the full packed `base` and the sorted, unique packed positions in `coordinates`.
Each call overlays `x` at those positions. An empty selection takes an empty
vector and evaluates at the base. Row indices and `locality` follow
[`ReactiveKernels.plate_cell`](@ref). As for a cell query, `discrete` supplies
fixed integer parameters when the model has them.
"""
function prepare_query(built, plan::StructuralPlan, target::_IndexedValue;
        base::AbstractVector{<:Real}, coordinates, locality=nothing, on_error=nothing,
        discrete=nothing)
    isbound(plan) || throw(ContractValidationError(
        "[query] indexed_value requires a bound plan (bind_data first)"))
    built = _binding_build(built, plan)
    plan = _fixed_integer_query(plan, built.layout, discrete)
    _check_built_program(built, plan)
    _refuse_integer_conditional_values(plan, built.spec, target.name)
    selected = collect(Int, coordinates)
    _check_compact_cell_indices(base, selected, selected, built.layout.total)
    slots = _fixed_cell_slots(length(base), selected)
    fresh(name) = haskey(built.spec.ports, name) ? gensym(name) : name
    index, want = fresh(:_ppl_indexed_row), fresh(:_ppl_indexed_value)
    spec = plate_cell(built.spec, target.name; index, name=want, locality)
    # A row can mix selected and frozen coordinates of the same parameter.
    have = Tuple(unique(_compact_overlay!(spec, plan, _local_cell_point)))
    bound = merge(_query_bound(plan),
        (; _ppl_cell_base=Vector{Float64}(base), _ppl_cell_slots=slots))
    kernel = _absent_refusal(plan, spec, have, want) do
        Base.invokelatest(prepare, spec; have, want, bound, on_error)
    end
    return _IndexedValueQuery(kernel, length(selected))
end

"""
    prepare_query_ad(prepare_operator, built, plan, indexed_value(name), backend,
                     exemplars..., x0, row0; base, coordinates, kwargs...)

Prepare an ordinary RK derivative operator over the compact input of an
indexed value query. For a pullback, pass `seed0, x0, row0` after the
backend. Call `ad_pullback(pb, seed, x, row)` with a seed shaped like the
current row. The result has one entry per selected coordinate, in order.
"""
function prepare_query_ad(prepare_operator, built, plan::StructuralPlan,
        target::_IndexedValue, backend, exemplars...; kwargs...)
    length(exemplars) >= 2 || throw(ArgumentError(
        "indexed_value derivative preparation requires an active vector and row index"))
    q = prepare_query(built, plan, target; kwargs...)
    x = _indexed_active(exemplars[end-1], q.ncoordinates)
    prepared = Base.invokelatest(prepare_operator, q.kernel, backend,
        Base.front(Base.front(exemplars))..., x, last(exemplars); active=:_ppl_cell_active)
    return _IndexedValueAD(prepared, q.ncoordinates)
end

"""
    prepare_query_ad(prepare_operator, built, plan, preset, backend, exemplars...;
                     on_error = nothing) -> QueryAD

Prepare a ReactiveKernels derivative operator over the query
[`prepare_query`](@ref)`(built, plan, preset)`, differentiating with respect
to the whole unconstrained vector. `prepare_operator` is the ReactiveKernels
preparation to apply — `prepare_ad`, `prepare_ad_pullback`,
`prepare_ad_pushforward`, `prepare_ad_hvp` or `prepare_ad_third` — and
`exemplars` are that
function's arguments after its backend, ending with an unconstrained exemplar
`u0` of length `layout.total`.

Choose `prepare_ad_hvp` with a second-order backend, such as
`SecondOrder(AutoEnzyme(; mode = Enzyme.Reverse), AutoEnzyme(; mode = Enzyme.Forward))`,
and evaluate `ad_gradient_and_hvp(q, (v,), u)` for Hessian-vector products;
`prepare_ad_pushforward` with a forward backend and `ad_value_and_pushforward`
for directional outputs; or `prepare_ad_third` with a nested backend and
`ad_gradient_hvp_and_third`, whose third output is the gradient of `vᵀ H v`.

Gradients, Hessian-vector products and third-order derivatives need a scalar
preset (`:sampler`, `:likelihood`, `:prior`, `:log_jacobian`); pullbacks and
pushforwards also accept `:pointwise`, `:observations` and a tuple of authored
value names (`(:h_out,)`, see `prepare_query`), whose seed has the shape of
their values. Directions with
disjoint supports over `coordinate_names(built.layout)` compress
block-structured Jacobians, Hessians and third-order contractions (see
`ReactiveKernels.prepare_ad_hvp` and `ReactiveKernels.prepare_ad_third`). The
backend's packages must be loaded in the calling session.
"""
function prepare_query_ad(prepare_operator, built, plan::StructuralPlan,
        preset::Union{Symbol,Tuple{Vararg{Symbol}}}, backend, exemplars...;
        on_error = nothing, discrete = nothing)
    built = _binding_build(built, plan)
    layout = built.layout::LayoutTable
    isempty(exemplars) && throw(ContractValidationError(
        "[query] prepare_query_ad needs an unconstrained exemplar u0 as its last argument"))
    u0 = last(exemplars)
    u0 isa AbstractVector{<:Real} && length(u0) == layout.total ||
        throw(ContractValidationError(
            "[query] the last exemplar must be an unconstrained vector of length " *
            "$(layout.total); got $(summary(u0))"))
    discrete = _query_integer_state(plan, layout, discrete)
    kernel = prepare_query(built, plan, preset; on_error)
    prepared = Base.invokelatest(prepare_operator, kernel, backend,
        Base.front(exemplars)..., Vector{Float64}(u0), _discrete_args(discrete)...;
        active = :unconstrained)
    return QueryAD(prepared, layout, discrete)
end

for verb in (:ad_gradient, :ad_value_and_gradient, :ad_value_and_gradient!,
        :ad_pullback, :ad_value_and_pullback, :ad_value_and_pullback!,
        :ad_pushforward, :ad_value_and_pushforward,
        :ad_hvp, :ad_hvp!, :ad_gradient_and_hvp, :ad_gradient_and_hvp!,
        :ad_third, :ad_third!, :ad_gradient_hvp_and_third,
        :ad_gradient_hvp_and_third!)
    @eval ReactiveKernels.$verb(q::Union{QueryAD,_IndexedValueAD}, args...) =
        Base.invokelatest(_query_ad_call, ReactiveKernels.$verb, q, args...)
end
_query_ad_call(verb::F, q::QueryAD, args::Vararg{Any,N}) where {F,N} =
    verb(q.prepared, args..., _discrete_args(q.discrete)...)
function _query_ad_call(verb::F, q::_IndexedValueAD, args::Vararg{Any,N}) where {F,N}
    N >= 2 || throw(ArgumentError("an indexed value derivative takes x, row last"))
    x = _indexed_active(args[end-1], q.ncoordinates)
    return verb(q.prepared, Base.front(Base.front(args))..., x, last(args))
end

"""
    CellQuery

The log density of one cell of the plates that observe the selected
observations: for an `@plate for i in …` loop, the densities its iteration `i`
observes; for an elementwise observation (`y .~ …`), the density of entry `i`.
Construct with [`prepare_cell_query`](@ref) and call `q(u, i)`. The call paths
carry the `Base.invokelatest` barrier. Not thread-safe:
prepare one per thread.
"""
mutable struct CellQuery{K,L,C,I,S}
    const kernel::K
    const layout::L
    const observations::Tuple{Vararg{Symbol}}
    const prefix::C
    const specializations::I
    const shared::S
end
CellQuery(kernel, layout, observations, prefix, specializations) =
    CellQuery(kernel, layout, observations, prefix, specializations, nothing)
CellQuery(kernel, layout, observations, prefix) =
    CellQuery(kernel, layout, observations, prefix, nothing)
CellQuery(kernel, layout, observations) = CellQuery(kernel, layout, observations, nothing)

(q::CellQuery)(u::AbstractVector{Float64}, cell) =
    Base.invokelatest(_cell_density, q, u, cell)::Float64
(q::CellQuery)(u::AbstractVector{<:Real}, cell) = q(Vector{Float64}(u), cell)
function _cell_density(q::CellQuery, u, cell)
    if q.prefix === nothing
        _refresh_cell_shared!(q.shared, u)
        return _cell_density_uncached(q, u, cell)
    end
    length(u) == q.layout.total || throw(ContractValidationError(
        "[query] packed length $(length(u)) ≠ layout total $(q.layout.total)"))
    prefix = _query_prefix_kernel(q.prefix, u)
    cached = q.shared === nothing ? _refresh_partition_prefix!(q.prefix.cache, u, prefix) :
        _refresh_cell_shared!(q.shared, u, prefix)
    residual = _query_residual(q.prefix, (u, cell, cached...))
    residual(u, cell, cached...)
end
function _cell_density_uncached(q::CellQuery, u, cell)
    u isa Vector{Float64} && cell isa Int && return q.kernel(u, cell)
    q.specializations === nothing && return q.kernel(u, cell)
    # Preserve local reads through views and custom packed vectors.
    args = (u, cell)
    kernel = get!(q.specializations.kernels, typeof(args)) do
        Base.invokelatest(prepare, q.kernel.plan;
            exemplars = args, on_error = q.specializations.on_error)
    end
    kernel(u, cell)
end
ReactiveKernels.partition_locality(q::CellQuery) =
    ReactiveKernels.partition_locality(q.prefix === nothing ? q.kernel : q.prefix.residual)

"""
    prepare_cell_query(built, plan, observations; on_error = nothing, locality = nothing,
                       partitioned = (), u0 = nothing) -> CellQuery

Prepare the summed log density of ONE cell of the observations named in
`observations` (a name or a collection of names), evaluated at an
unconstrained point `u` and a position `i`: `q(u, i)`. Each observation's
pointwise values come from a plate (`:pointwise`'s array for that name); cell
`i` is that plate's entry `i`, so

    sum(q(u, i) for i in eachindex(pointwise.y)) == pointwise likelihood of y

`locality` says what preparation does with a model value the cell reads at its
rows but would compute whole (RK `plate_cell`): `:error` refuses the query
with a `ReactiveKernels.PartitionLocalityError` naming each such value and its
statement, `:warn` names each once per process, `:ignore` says nothing;
`nothing` reads the ReactiveKernels preference `cell_locality` (`"warn"`
unless set). `ReactiveKernels.partition_locality(q)` lists the executed
residual's values.

Optional `partitioned` identifies parameters that can change between local
evaluations, using the names, `parameter => level_labels` or `:none` accepted by
[`prepare_partition_sampler`](@ref). Other coordinates are shared. The query
caches their intermediate values across cells and local changes, compares
the shared coordinates those values read by value (including in-place edits),
and refreshes when one changes. A shared coordinate they do not read needs no
refresh. Row-capable calculations remain in the residual. This cell
declaration identifies cache dependencies; it adds no per-key separability
claim because a cell query has no partition key. A partition query checks
separability when the same declaration is supplied.

Native preparation initially uses a packed `Vector{Float64}` and an `Int`
cell position. Query calls preserve other `AbstractVector{Float64}`
inputs and cache specializations for their argument types, including Cartesian
indices. Other element types are converted to `Float64`. Direct calls to `q.kernel` require
the initial exact types.
`u0` supplies a valid packed preparation point for the shared
prefix; it defaults to zeros. It is copied. Each query owns its cache and is not
thread-safe. `q.kernel` remains the original packed-coordinate kernel for
the footprint recipe below; through-prefix dependencies are not lost.
For cached evaluation call `q(u, i)`, and use `partition_locality(q)` to
inspect its residual.

For an `@plate for i in eachindex(y)` loop holding one array per index
(`y[i] .~ …`), entry `i` is the sum of iteration `i`'s densities. Several
observations of one loop share the position: `q(u, i)` adds their cells.

Only cell `i` of each plate runs, through the plate's own body (RK
`plate_cell`): an `@plate for` loop's location plate is composed into it, so
the cell's own observations cost what one iteration costs. Values the cell
reads whole, such as a predictor vector `log_k` indexed by `log_k[i]`, are
computed whole. Observations without a pointwise plate (a scalar `~`
observation, a joint multivariate response) are refused naming the
observation. `plan` must generate the program `built` was built from, as for
[`prepare_query`](@ref).

For the packed coordinates a cell reads, use RK's structural footprint API:
prepare `ReactiveKernels.partition_footprint_kernel(q.kernel)` and evaluate
it at the packed point and cell position. Its `unconstrained` field is either
a vector of read positions or `:whole`.

Prepare `q` and `footprint` once per selected observation (or observations
sharing a cell position), then vary `i`. This needs no AD preparation, cell
key column, or plan per cell. For a single call,
`ReactiveKernels.partition_footprint(q.kernel, u, i).unconstrained` prepares
and caches the footprint kernel. Positions are sorted, unique linear indices
into `u`; `:whole` means the whole packed vector. This is a structural read
set, including both arms of a retained lazy branch and reads multiplied by
zero, not a numerical nonzero-gradient test. To form a sparse Hessian pattern,
union the cliques of the individual cell supports (restricted to the desired
coordinates); a clique of their union introduces cross-cell pairs.

The set can be conservative: array captures read inside a retained conditional
can contribute their entire packed block, even with `locality = :error`.
That setting checks values requested at rows; it does not guarantee a minimal
footprint for every capture. Inspect the supports of the actual model before
assuming a fixed per-cell width.
"""
function prepare_cell_query(built, plan::StructuralPlan, observations;
        on_error = nothing, locality = nothing, partitioned = (), u0 = nothing,
        discrete = nothing)
    built = _binding_build(built, plan)
    plan = _fixed_integer_query(plan, built.layout, discrete)
    isbound(plan) || throw(ContractValidationError(
        "[query] prepare_cell_query requires a bound plan (bind_data first)"))
    _check_built_program(built, plan)
    names = _query_observations(built, plan, observations)
    isempty(names) && throw(ContractValidationError(
        "[query] prepare_cell_query needs at least one observation name"))
    _refuse_absent_cells(plan, names)
    spec, want = _cell_query_spec(built, plan, names; locality)
    have = (_query_have(plan)..., _CELL_PORT)
    rule = _query_partition_rule(plan, built.layout, partitioned, nothing)
    parts = _query_shared_parts(spec, plan, have, want, rule, (_CELL_PORT,), on_error)
    exemplar = _query_exemplar(built.layout, u0)
    prefix = if parts === nothing
        nothing
    else
        cache = _prepare_value_prefix(parts, built.layout, last(only(rule)), exemplar, on_error)
        residual = Base.invokelatest(prepare, parts.residual;
            exemplars = (exemplar, 1, cache.values...), on_error)
        _value_query_prefix(cache, residual, parts.residual,
            (exemplar, 1, cache.values...), on_error)
    end
    parts === nothing || ((spec, want) = _cell_query_spec(built, plan, names; locality = :ignore))
    kernel = _absent_refusal(plan, spec, have, want) do
        Base.invokelatest(_prepare_cached, plan, spec; have, want, bound = _query_bound(plan), on_error,
            exemplars = (exemplar, 1))
    end
    specializations = prefix === nothing ?
        (; kernels = Dict{DataType,Any}(), on_error) : nothing
    shared = isempty(rule) ? nothing : _cell_shared(parts, last(only(rule)), exemplar,
        prefix === nothing ? nothing : prefix.cache)
    return CellQuery(kernel, built.layout, names, prefix, specializations, shared)
end

const _CELL_PORT = :_ppl_cell

# The program's body and its observations in the program's order: the fields
# of its `pointwise` statement, each with the node that computes it. The
# program is the one the build recorded, which `_check_built_program` proved
# `plan` generates; only a graph made outside `build_kernel` has it generated
# again.
function _program_pointwise(built, plan::StructuralPlan)
    def = hasproperty(built, :program) ? built.program : kernel_expr(plan, built.layout)
    body = def.args[2].args
    statement = findfirst(st -> Meta.isexpr(st, :(=), 2) && st.args[1] === :pointwise, body)
    fields = Pair{Symbol,Any}[]
    if statement !== nothing && Meta.isexpr(body[statement].args[2], :tuple)
        for field in body[statement].args[2].args
            push!(fields, field.args[1] => field.args[2])
        end
    end
    body, fields
end

# The observations a cell or partition query names, in the program's order.
# The query sums their cells or partitions in that order, so naming the same
# observations in another order prepares the same program and type. A caller
# whose order follows its data still reuses one compiled program: BRM's NLME
# partition named one program's observations in two orders for two bindings
# that differ only in which plates have rows (snag `derived-kernels-b8900b11`).
# A name the program does not observe keeps its place after them, for the
# refusal that names it.
function _query_observations(built, plan::StructuralPlan, observations)
    names = observations isa Symbol ? (observations,) : Tuple(Symbol.(observations))
    length(names) < 2 && return names
    _, fields = _program_pointwise(built, plan)
    rank = Dict(first(field) => i for (i, field) in enumerate(fields))
    Tuple(sort!(collect(names); by = name -> get(rank, name, length(fields) + 1),
        alg = Base.Sort.MergeSort))
end

function _observation_plates(built, plan, names)
    body, fields = _program_pointwise(built, plan)
    pointwise = Dict{Symbol,Any}(fields)
    assigned = Set{Symbol}()
    for st in body
        Meta.isexpr(st, :(=), 2) || continue
        lhs = st.args[1]
        Meta.isexpr(lhs, :(::), 2) && (lhs = lhs.args[1])
        lhs isa Symbol && push!(assigned, lhs)
    end
    nodes = Dict{Symbol,Symbol}()
    for name in names
        haskey(pointwise, name) || throw(ContractValidationError(
            "[query] `$name` is not an observation of this model; its " *
            "observations are $(join(sort!(collect(keys(pointwise))), ", "))"))
        node = pointwise[name]
        node isa Symbol || throw(ContractValidationError(
            "[query] observation `$name` has no pointwise plate, so it has no cells"))
        totals = Symbol(node, :_totals)
        node = totals in assigned ? totals : node
        nodes[name] = node
    end
    nodes
end

# Each observation's cell plate (its per-index totals when the loop observes
# one array per index), one `plate_cell` value per plate at the shared position
# port, and their sum when there are several, in the order of `names`.
function _cell_query_spec(built, plan::StructuralPlan, names; locality = nothing)
    locality in (nothing, :error, :warn, :ignore) || throw(ContractValidationError(
        "[query] locality must be :error, :warn, :ignore or nothing; got $(repr(locality))"))
    plates = _observation_plates(built, plan, names)
    spec = built.spec
    cells = Symbol[]
    for name in names
        node = plates[name]
        cell = Symbol(:_ppl_cell_, node)
        spec = try
            plate_cell(spec, node; index = _CELL_PORT, name = cell, locality)
        catch err
            err isa ArgumentError || rethrow()
            throw(ContractValidationError("[query] observation `$name` has no " *
                "pointwise plate, so it has no cells ($(err.msg))"))
        end
        push!(cells, cell)
    end
    length(cells) == 1 && return spec, only(cells)
    graph = kernel_graph(spec)
    total = value!(graph, :_ppl_cell_total, Float64)
    add!(graph, Tuple(spec[c] for c in cells) => total, +)
    return spec, total
end

"""
    CellSampler

A [`CellQuery`](@ref) with its `prepare_ad` gradient over the packed
unconstrained vector. Construct with [`prepare_cell_sampler`](@ref); use
[`cell_value_and_gradient!`](@ref). Not thread-safe: prepare one per thread.
"""
mutable struct CellSampler{K,P,L}
    const kernel::K
    const ad::P
    const layout::L
    const observations::Tuple{Vararg{Symbol}}
    value::Float64
end
CellSampler(kernel, ad, layout, observations) =
    CellSampler(kernel, ad, layout, observations, NaN)

"""
    prepare_cell_sampler(built, plan, observations, u0; backend, on_error = nothing, locality = nothing) -> CellSampler

[`prepare_cell_query`](@ref) plus a `prepare_ad` gradient with
`active = :unconstrained`; the position stays a constant (an `Int`). `u0` is a
length-consistent exemplar and `backend` a DifferentiationInterface backend,
as for [`prepare_sampler`](@ref). `locality` is passed to
[`prepare_cell_query`](@ref).
"""
function prepare_cell_sampler(built, plan::StructuralPlan, observations,
        u0::AbstractVector{<:Real}; backend, on_error = nothing, locality = nothing,
        discrete = nothing)
    built = _binding_build(built, plan)
    layout = built.layout::LayoutTable
    length(u0) == layout.total || throw(ContractValidationError(
        "[query] exemplar length $(length(u0)) ≠ layout total $(layout.total)"))
    q = prepare_cell_query(built, plan, observations; on_error, locality, discrete)
    ad = Base.invokelatest(prepare_ad, q.kernel, backend, Vector{Float64}(u0), 1;
        active = :unconstrained)
    return CellSampler(q.kernel, ad, layout, q.observations)
end

"""
    cell_value_and_gradient!(s::CellSampler, g, u, i)

Cell `i`'s log density and its gradient with respect to the packed
unconstrained vector, written into `g`. Returns `(value, gradient)`.
"""
cell_value_and_gradient!(s::CellSampler, g::AbstractVector, u::Vector{Float64}, cell::Int) =
    (_latest_value(_cell_gradient!, s, g, u, cell), g)
cell_value_and_gradient!(s::CellSampler, g::AbstractVector, u::AbstractVector, cell::Int) =
    cell_value_and_gradient!(s, g, Vector{Float64}(u), cell)
_cell_gradient!(s, g, args::Vararg{Any,N}) where {N} =
    first(ad_value_and_gradient!(s.ad, g, args...))

# A packed point whose selected coordinates come from a compact active vector.
# `slots[j]` is packed coordinate `j`'s position in `active`, or 0 when `j`
# reads `base`. The packed base and the slot map cross the AD boundary as
# constants; the graph still contains every model calculation after this
# selection. Mutable cell samplers use dense maps: one slot load and a branch,
# where a binary search over the selection cost O(log selection) per read (snag
# `compact-cell-cal-58569833`). Native Reverse multiplied that search's cost
# inside gathers far beyond its primal cost; that is Enzyme snag
# `reverse-over-a-g-a9ee15bb`). Fixed factor queries instead use support-sized
# sparse maps; their native Reverse cost is covered by the preparation probe.
struct _CompactCellPoint{B<:AbstractVector{Float64},A<:AbstractVector{Float64},S<:AbstractVector{Int32}} <: AbstractVector{Float64}
    base::B
    active::A
    slots::S
end

Base.size(point::_CompactCellPoint) = size(point.base)
Base.IndexStyle(::Type{<:_CompactCellPoint}) = IndexLinear()
@inline function Base.getindex(point::_CompactCellPoint, index::Int)
    @boundscheck checkbounds(point.base, index)
    slot = @inbounds point.slots[index]
    iszero(slot) ? @inbounds(point.base[index]) : @inbounds(point.active[slot])
end

@inline _compact_cell_point(base, active, slots) =
    _CompactCellPoint(base, active, slots)
# The overlay is a lazy view of its base and active vectors: a cell or
# partition reads it at rows as it reads a packed HAVE vector (RK's locality
# analysis, `reactivekernels-use` §4i).
ReactiveKernels._cell_lazy_view(::typeof(_compact_cell_point)) = true

# A conditional partition may read shared base coordinates beside its local
# active coordinates. Its row form reads only the requested rows: the constant
# base gathered at them, overlaid by the active vector where a row's slot maps
# there (`_local_cell_rows`, a `_CompactCellPoint` over those rows). Nothing is
# allocated for the active entries or their Enzyme shadow, and downstream
# reshapes and row reads do not retain the full packed base.
@inline _local_cell_point(base, active, slots) = _CompactCellPoint(base, active, slots)
ReactiveKernels._cell_lazy_view(::typeof(_local_cell_point)) = true
function ReactiveKernels._cell_lazy_rows(::typeof(_local_cell_point), inputs, rows, bind,
                                         constant)
    constant(inputs[3]) || return nothing
    slots = bind(:cell_positions, Expr(:ref, inputs[3], rows))
    # Gather the constant base separately before mixing it with active values.
    # Otherwise the outlined mixed read carries the whole packed vector and
    # ordinary reverse can allocate a shadow for that entire inactive base.
    # The gather is a counted loop (`_gather_copy`): Base's vector-index read
    # left its reverse caches to libc allocations on every call.
    base_rows = bind(:cell_base_rows, Expr(:call,
        GlobalRef(ReactiveKernels, :_gather_copy), inputs[1], rows))
    Expr(:call, GlobalRef(@__MODULE__, :_local_cell_rows), base_rows, inputs[2], slots)
end
@inline _local_cell_rows(base_rows::AbstractVector, active, slots::AbstractVector) =
    _CompactCellPoint(base_rows, active, slots)
@inline _local_cell_rows(base_row::Float64, active, slot::Integer) =
    [iszero(slot) ? base_row : active[slot]]

# The slot map of a selection over `total` packed coordinates.
function _compact_cell_slots(total::Int, indices)
    slots = zeros(Int32, total)
    for (slot, index) in enumerate(indices)
        slots[index] = slot
    end
    slots
end

# Fixed factor queries own only their structural support. Mutable cell samplers
# keep the dense map above, which they update in place when the selection moves.
_fixed_cell_slots(total::Int, indices) =
    sparsevec(indices, Int32.(eachindex(indices)), total)

# A parameter block read from the overlay is not strided, so a product of it
# would take LinearAlgebra's generic `mul!`; RK's native product computes it
# with a typed loop instead (`_native_mul`).
ReactiveKernels._native_mul_operand(::_CompactCellPoint) = true

# The overlay's rows are its active vector at the rows' slots: a partition
# reads only its footprint, so every row it reads has a slot, and a plan with
# the label's slot map computes those slots once per label (RK
# `_cell_lazy_rows`); the body then reads a plain view of the active vector,
# no slot load and branch per element.
function ReactiveKernels._cell_lazy_rows(::typeof(_compact_cell_point), inputs, rows, bind,
                                         constant)
    # Only where the slot map is constant per label (a partition, which reads
    # its footprint only, or a factor query whose coordinates cover its
    # support); a cell sampler's selection varies per call and may leave rows
    # to the base.
    constant(inputs[3]) || return nothing
    slots = bind(:cell_positions,
                 Expr(:call, GlobalRef(@__MODULE__, :_overlay_slots), inputs[3], rows))
    Expr(:call, GlobalRef(ReactiveKernels, :_cell_source_rows), inputs[2], slots)
end
function _overlay_slots(slots::AbstractVector{Int32}, rows::AbstractVector{<:Integer})
    out = Vector{Int}(undef, length(rows))
    for (k, row) in enumerate(rows)
        slot = slots[row]
        iszero(slot) && _overlay_outside(rows, slots)
        out[k] = Int(slot)
    end
    out
end
function _overlay_slots(slots::AbstractVector{Int32}, row::Integer)
    slot = slots[row]
    iszero(slot) && _overlay_outside(row:row, slots)
    Int(slot)
end
@noinline function _overlay_outside(rows, slots)
    outside = Int[row for row in rows if iszero(slots[row])]
    throw(ContractValidationError("[query] a partition reads $(length(outside)) packed " *
        "coordinate(s) outside its footprint: a block's rows $(length(rows)) long over " *
        "$(extrema(rows)), outside from $(first(outside)) to $(last(outside))"))
end

function _check_compact_cell_lengths(base, active, indices, total)
    length(base) == total || throw(ContractValidationError(
        "[query] packed base length $(length(base)) ≠ layout total $total"))
    length(active) == length(indices) || throw(ContractValidationError(
        "[query] active length $(length(active)) ≠ selection length $(length(indices))"))
    nothing
end

function _check_compact_cell_indices(base, active, indices, total)
    _check_compact_cell_lengths(base, active, indices, total)
    previous = 0
    for index in indices
        previous < index <= total || throw(ContractValidationError(
            "[query] compact cell indices must be unique, sorted, and within 1:$total"))
        previous = index
    end
    nothing
end

"""
    CompactCellSampler

A prepared cell gradient over selected packed coordinates. The packed base point
is read-only, and the derivative is returned only in the order of `indices`.
The sampler keeps the current selection as a map over every packed coordinate,
rewritten when a call selects different positions. Prepare one sampler per
concurrent caller.
"""
mutable struct CompactCellSampler{P,L,O}
    const ad::P
    const layout::L
    const observations::O
    # The selection `slots` maps (`_compact_cell_slots`), compared with each
    # call's `indices`.
    const selected::Vector{Int}
    const slots::Vector{Int32}
    value::Float64
end
CompactCellSampler(ad, layout, observations, selected, slots) =
    CompactCellSampler(ad, layout, observations, selected, slots, NaN)

# Point the slot map of a `CompactCellSampler` or `CompactCellAD` at `indices`.
# Validating and rewriting cost O(selection), so they run only when the
# selection differs from the previous call's; a run of calls over one selection
# pays one comparison each.
function _select_compact_cells!(sampler, base, active, indices)
    _check_compact_cell_lengths(base, active, indices, sampler.layout.total)
    selected = sampler.selected
    _same_selection(selected, indices) && return nothing
    _check_compact_cell_indices(base, active, indices, sampler.layout.total)
    slots = sampler.slots
    for index in selected
        slots[index] = 0
    end
    copyto!(resize!(selected, length(indices)), indices)
    for (slot, index) in enumerate(selected)
        slots[index] = slot
    end
    nothing
end

function _same_selection(selected::Vector{Int}, indices::Vector{Int})
    length(selected) == length(indices) || return false
    different = false
    @inbounds @simd for k in eachindex(selected, indices)
        different |= selected[k] != indices[k]
    end
    !different
end
_same_selection(selected::Vector{Int}, indices) = selected == indices

"""
    prepare_compact_cell_sampler(built, plan, observations, base0, indices0; backend, on_error = nothing, locality = nothing)

Prepare a cell value and gradient over the sorted, unique packed positions
`indices0`. `locality` is as for [`prepare_cell_query`](@ref). At evaluation, the selected positions may change, provided the
active vector and selection retain the exemplar's type and length. The packed
base is passed read-only; selected coordinates are supplied separately. This
keeps the active AD point and gradient proportional to the selected cell's
coordinates rather than the full layout. A packed read selects either an active
coordinate or a constant base coordinate. Ordinary native
`AutoEnzyme(; mode = Enzyme.Reverse)` differentiates that read on the Enzyme
`dogfood` line; registered Enzyme (0.13.218 measured) refuses it under static activity
(`EnzymeRuntimeActivityError`), an Enzyme limitation tracked by Enzyme snag
`static-reverse-s-f9483e9c`. The sampler holds one `Int32` per packed
coordinate, mapping each to its position in the selection.
"""
function prepare_compact_cell_sampler(built, plan::StructuralPlan, observations,
        base0::AbstractVector{Float64}, indices0::AbstractVector{Int};
        backend, on_error = nothing, locality = nothing, discrete = nothing)
    built = _binding_build(built, plan)
    plan = _fixed_integer_query(plan, built.layout, discrete)
    c = _prepare_compact_cell(:prepare_compact_cell_sampler, built, plan, observations,
        base0, indices0; on_error, locality)
    ad = Base.invokelatest(prepare_ad, c.kernel, backend, base0, c.active0, c.slots, 1;
        active = :_ppl_cell_active)
    CompactCellSampler(ad, built.layout, c.names, c.selected, c.slots)
end

# The cell kernel over the compact overlay that the compact cell sampler and
# the compact cell derivative operators differentiate: its HAVE boundary is
# `(base, active, slots, cell)`, with `active` the selected coordinates.
function _prepare_compact_cell(caller::Symbol, built, plan::StructuralPlan, observations,
        base0::AbstractVector{Float64}, indices0::AbstractVector{Int};
        on_error = nothing, locality = nothing)
    built = _binding_build(built, plan)
    layout = built.layout::LayoutTable
    _check_compact_cell_indices(base0, indices0, indices0, layout.total)
    active0 = base0[indices0]
    selected = Vector{Int}(indices0)
    slots = _compact_cell_slots(layout.total, selected)
    isbound(plan) || throw(ContractValidationError(
        "[query] $caller requires a bound plan (bind_data first)"))
    _check_built_program(built, plan)
    names = _query_observations(built, plan, observations)
    isempty(names) && throw(ContractValidationError(
        "[query] $caller needs at least one observation name"))
    _refuse_absent_cells(plan, names)
    spec, want = _cell_query_spec(built, plan, names; locality)
    have = _compact_overlay!(spec, plan)
    kernel = _absent_refusal(plan, spec, have, want) do
        Base.invokelatest(_prepare_cached, plan, spec; have, want, bound = _query_bound(plan), on_error,
                          exemplars = (base0, active0, slots, 1))
    end
    (; kernel, names, active0, selected, slots)
end

# Overlay a compact active vector on a read-only packed base in `spec`: the
# packed point becomes `_compact_cell_point(base, active, slots)`, and the
# HAVE boundary starts with the three overlay ports. Returns that boundary.
function _compact_overlay!(spec, plan::StructuralPlan, point=_compact_cell_point)
    for (name, type) in ((:_ppl_cell_base, AbstractVector{Float64}),
            (:_ppl_cell_active, AbstractVector{Float64}),
            (:_ppl_cell_slots, AbstractVector{Int32}))
        haskey(spec.ports, name) && throw(ContractValidationError(
            "[query] compact cell port `$name` collides with a model port"))
        spec.ports[name] = value!(spec.graph, name, type)
        push!(spec.port_order, name)
    end
    add!(spec.graph, (spec[:_ppl_cell_base], spec[:_ppl_cell_active],
        spec[:_ppl_cell_slots]) => spec[:unconstrained], point)
    _check_overlay_base!(spec.graph, spec[:unconstrained], spec[:_ppl_cell_base])
    filter!(!=(:unconstrained), spec.have_names)
    prepend!(spec.have_names, [:_ppl_cell_base, :_ppl_cell_active, :_ppl_cell_slots])
    filter!(n -> n ∉ _absent_inputs(plan), spec.have_names)
    (spec.have_names..., _frozen_graph_names(plan)...)
end

"""
    cell_value_and_gradient!(sampler::CompactCellSampler, gradient, base, active, indices, cell)

Return one cell's density and write only the selected-coordinate gradient.
`base` and `indices` are not mutated. The active values overlay `base` at the
sorted positions in `indices`. Consecutive calls with equal `indices` check the
selection once.
"""
function cell_value_and_gradient!(sampler::CompactCellSampler, gradient::AbstractVector,
        base::AbstractVector{Float64}, active::AbstractVector{Float64},
        indices::AbstractVector{Int}, cell::Int)
    length(gradient) == length(active) || throw(ContractValidationError(
        "[query] compact gradient length $(length(gradient)) ≠ active length $(length(active))"))
    _select_compact_cells!(sampler, base, active, indices)
    return _latest_value(_cell_gradient!, sampler, gradient, base, active,
        sampler.slots, cell), gradient
end

"""
    CompactCellAD

A prepared ReactiveKernels derivative operator over one cell's log density,
active over selected packed coordinates: the boundary of
[`prepare_compact_cell_sampler`](@ref). Construct one with
[`prepare_compact_cell_ad`](@ref). The ReactiveKernels derivative calls accept
it in place of the prepared operator, with `base, active, indices, cell` (as
[`cell_value_and_gradient!`](@ref) takes them) in place of the operator's
point: `ad_gradient_and_hvp(q, tangents, base, active, indices, cell)`,
`ad_gradient_hvp_and_third(q, tangents, base, active, indices, cell)` and the
other verbs [`QueryAD`](@ref) takes. Directions, gradients and results are over
the selection, in `indices` order. `base` and `indices` are read only. Each
call carries the `Base.invokelatest` barrier. Not thread-safe (one per caller).
"""
mutable struct CompactCellAD{P,L,O,S}
    const prepared::P
    const layout::L
    const observations::O
    # The selection `slots` maps, as for `CompactCellSampler`.
    const selected::Vector{Int}
    const slots::Vector{Int32}
    const shared::S
end

"""
    prepare_compact_cell_ad(prepare_operator, built, plan, observations, base0, indices0,
                            backend, exemplars...; on_error = nothing, locality = nothing)
        -> CompactCellAD

Prepare a ReactiveKernels derivative operator over one cell of the
observations named in `observations`, differentiating with respect to the
packed coordinates at the sorted, unique positions `indices0` over the
read-only packed base `base0`, as [`prepare_compact_cell_sampler`](@ref) does
for the gradient. `prepare_operator` is the ReactiveKernels preparation to
apply (`prepare_ad`, `prepare_ad_pullback`, `prepare_ad_pushforward`,
`prepare_ad_hvp` or `prepare_ad_third`), and `exemplars` are its arguments
between the backend and the point: the directions for an HVP or a third-order
derivative, each of the selection's length.

For a Hessian block, supply one unit direction per selected coordinate to
`prepare_ad_hvp`. For a third-order contraction, supply the requested
direction to `prepare_ad_third`.

With one unit direction per selected coordinate, the HVP columns form the cell's Hessian
block over its selection, from one call. The returned vector `∇(vᵀ H v)` is the third-order
contraction `D³ℓ[v, v, ·]` over the selection. At evaluation the selection may
change, as for the compact sampler: the active vector and the selection keep
the exemplar's type and length, and so do the directions. `locality` is as for
[`prepare_cell_query`](@ref).

With `partitioned = :z` (or the partition declaration accepted by cell
queries), cache opaque whole-array computations that depend only on the
remaining, shared coordinates. The compact selection must then contain only
partitioned coordinates: these derivatives condition on the shared point.
The cache refreshes when shared coordinates change. For exact mixed shared
derivatives, prepare a [`prepare_cell_accumulator`](@ref) and accumulate a
pass with [`cell_pullback!`](@ref), which applies the shared prefix's pullback
once after collecting all cell contributions.
Inside that callback, pass its active `CellPullback` in place of `base` to
reuse the fixed point without checking all shared coordinates per cell.
"""
function prepare_compact_cell_ad(prepare_operator, built, plan::StructuralPlan, observations,
        base0::AbstractVector{Float64}, indices0::AbstractVector{Int}, backend, exemplars...;
        on_error = nothing, locality = nothing, partitioned = (), discrete = nothing)
    built = _binding_build(built, plan)
    plan = _fixed_integer_query(plan, built.layout, discrete)
    isempty(_query_partition_rule(plan, built.layout, partitioned, nothing)) ||
        return _prepare_shared_compact_ad(prepare_operator, built, plan, observations,
            base0, indices0, backend, exemplars...; on_error, locality, partitioned)
    c = _prepare_compact_cell(:prepare_compact_cell_ad, built, plan, observations,
        base0, indices0; on_error, locality)
    prepared = Base.invokelatest(prepare_operator, c.kernel, backend, exemplars...,
        base0, c.active0, c.slots, 1; active = :_ppl_cell_active)
    CompactCellAD(prepared, built.layout, c.names, c.selected, c.slots, nothing)
end

for verb in (:ad_gradient, :ad_value_and_gradient, :ad_value_and_gradient!,
        :ad_pullback, :ad_value_and_pullback, :ad_value_and_pullback!,
        :ad_pushforward, :ad_value_and_pushforward,
        :ad_hvp, :ad_hvp!, :ad_gradient_and_hvp, :ad_gradient_and_hvp!,
        :ad_third, :ad_third!, :ad_gradient_hvp_and_third,
        :ad_gradient_hvp_and_third!)
    @eval ReactiveKernels.$verb(q::CompactCellAD, args...) =
        Base.invokelatest(_compact_cell_ad_call, ReactiveKernels.$verb, q, args...)
end
# The verb's trailing `base, active, indices, cell` become the operator's
# point `base, active, slots, cell`; its leading arguments (outputs, tangents,
# seeds) pass through.
function _compact_cell_ad_call(verb::F, q::CompactCellAD, args::Vararg{Any,N}) where {F,N}
    N >= 4 || throw(ContractValidationError(
        "[query] a compact cell derivative takes `base, active, indices, cell` last"))
    base_arg, active, indices, cell = args[N - 3], args[N - 2], args[N - 1], args[N]
    base = _cell_ad_base(q.shared, base_arg)
    base isa AbstractVector{Float64} && active isa AbstractVector{Float64} &&
        indices isa AbstractVector{Int} && cell isa Int || throw(ContractValidationError(
        "[query] a compact cell derivative takes `base::AbstractVector{Float64}, " *
        "active::AbstractVector{Float64}, indices::AbstractVector{Int}, cell::Int` last; got " *
        join(summary.((base, active, indices, cell)), ", ")))
    _select_compact_cells!(q, base, active, indices)
    _check_cell_local_selection(q.shared, indices)
    shared_values = _cell_ad_values(q.shared, base_arg)
    leading = ntuple(k -> args[k], Val(N - 4))
    return verb(q.prepared, leading..., base, active, q.slots, cell, shared_values...)
end

function _stack_restored_draws(values)
    value = first(values)
    if value isa NamedTuple
        names = Tuple(keys(value))
        columns = map(names) do name
            _stack_restored_draws([draw[name] for draw in values])
        end
        return NamedTuple{names}(Tuple(columns))
    elseif value isa AbstractVector && !(eltype(value) <: Number)
        # One array per index (a dotted cell latent): stacked per index.
        return [_stack_restored_draws([draw[k] for draw in values]) for k in eachindex(value)]
    elseif value isa AbstractVector
        T = eltype(value) <: Integer ? eltype(value) : Float64
        return hcat([Vector{T}(draw) for draw in values]...)
    elseif value isa AbstractArray
        T = eltype(value) <: Integer ? eltype(value) : Float64
        return [Array{T,ndims(value)}(draw) for draw in values]
    end
    value isa Integer && return [draw for draw in values]
    return Float64[draw for draw in values]
end

function _empty_restored_draws(value::NamedTuple)
    return map(_empty_restored_draws, value)
end
_empty_restored_draws(value::AbstractVector) = eltype(value) <: Number ?
    zeros(Float64, length(value), 0) : map(_empty_restored_draws, value)
_empty_restored_draws(value::AbstractArray) = Array{Float64,ndims(value)}[]
_empty_restored_draws(::Real) = Float64[]
_empty_restored_draws(::T) where {T<:Integer} = T[]
_empty_restored_draws(value::AbstractVector{T}) where {T<:Integer} =
    zeros(T, length(value), 0)
_empty_restored_draws(value::AbstractArray{T}) where {T<:Integer} =
    Array{T,ndims(value)}[]

"""
    restore_draws(layout::LayoutTable, U::AbstractMatrix{<:Real}) -> NamedTuple

Restore constrained parameters from `U` (`layout.total` rows × draws
columns), with the same nested author paths as [`constrain`](@ref).
Scalar leaves become length-`draws` vectors, vector leaves become
`size × draws` matrices, and higher-rank array leaves become vectors of arrays.
Empty draws retain those keys and leaf shapes. Each column is constrained
independently through `constrain`, so transforms stay single-sourced.
"""
function restore_draws(layout::LayoutTable, U::AbstractMatrix{<:Real}; discrete = nothing)
    size(U, 1) == layout.total || throw(ContractValidationError(
        "[query] draws rows $(size(U, 1)) ≠ layout total $(layout.total)"))
    n = size(U, 2)
    discrete isa AbstractVector && length(discrete) != n &&
        throw(DimensionMismatch("one integer state is required per draw"))
    if n == 0
        # The host transform supplies keys/shapes without evaluating a
        # density. It also handles split coefficient blocks and derived
        # matrix draws exactly as the nonempty path does.
        integers = discrete isa NamedTuple ? discrete :
            _scoped_draw_values(layout, [e.name => (isempty(e.dims) ? 0 : zeros(Int, e.dims...))
                for e in layout.entries if e.kind === :integer])
        return _empty_restored_draws(constrain(layout, zeros(layout.total), integers))
    end
    nts = map(1:n) do j
        integers = discrete === nothing ? (;) : discrete isa NamedTuple ? discrete : discrete[j]
        constrain(layout, view(U, :, j), integers)
    end
    return _stack_restored_draws(nts)
end

# ------------------------------------------------------------- partitions

# Each label's plan, by label: a dictionary of the labels' positions and a
# vector of the plans. A plan is a named tuple of a few hundred bytes, and a
# `Dict{Any,T}` keeps about two slots of it per label (snag
# per-unit-partiti-9d46c6de); here each plan has one. Reads are a dictionary's.
# Each plan is held in the reference a differentiated call takes it behind
# (RK's `_PartitionPlanRef`, a compile-time measure for wide plans), so a
# gradient passes that reference (`_label_plan_ref`, RK `_ad_plan_argument`)
# instead of RK boxing the plan anew on every call: 672 of 3,168 bytes of a
# one-subject gradient on a 10-row cell (snag partition-gradie-38d830a4).
# Reading a plan returns the named tuple.
struct _LabelPlans{T} <: AbstractDict{Any,T}
    positions::Dict{Any,Int}
    plans::Vector{ReactiveKernels._PartitionPlanRef{T}}
end
@inline _label_plan(d::_LabelPlans, i::Int) = getfield(@inbounds(d.plans[i]), :plan)
Base.length(d::_LabelPlans) = length(d.plans)
Base.haskey(d::_LabelPlans, label) = haskey(d.positions, label)
function Base.getindex(d::_LabelPlans, label)
    i = get(d.positions, label, 0)
    i == 0 && throw(KeyError(label))
    _label_plan(d, i)
end
Base.get(d::_LabelPlans, label, default) =
    (i = get(d.positions, label, 0); i == 0 ? default : _label_plan(d, i))
Base.get(f::Union{Function,Type}, d::_LabelPlans, label) =
    (i = get(d.positions, label, 0); i == 0 ? f() : _label_plan(d, i))
function Base.iterate(d::_LabelPlans, state...)
    next = iterate(d.positions, state...)
    next === nothing && return nothing
    (label, i), state = next
    (label => _label_plan(d, i)), state
end
# The reference holding `label`'s plan.
function _label_plan_ref(d::_LabelPlans, label)
    i = get(d.positions, label, 0)
    i == 0 && throw(KeyError(label))
    @inbounds d.plans[i]
end
# The plan argument `label`'s differentiated call takes from `plans`.
_partition_plan_argument(ad, plans::_LabelPlans, label) =
    ReactiveKernels._ad_plan_argument(_partition_ad(ad, label), _label_plan_ref(plans, label))

"""
    PartitionQuery

The summed log density of one partition of the observations named at
preparation: all cells whose key equals a label, as one compiled pass
(RK `plate_partition`). Construct with [`prepare_partition`](@ref); call as
`q(u, label)`. Not thread-safe: prepare one per thread.
"""
mutable struct PartitionQuery{K,L,T,C,S}
    const kernel::K
    const layout::L
    const observations::Tuple{Vararg{Symbol}}
    const by::Dict{Symbol,Symbol}
    const labels::Vector{Any}
    # Each label's plan (`ReactiveKernels.partition_plan`), computed at
    # preparation; a label without one is planned on the spot, which refuses
    # a label no observation has.
    const plans::_LabelPlans{T}
    const prefix::C
    # `kernel` and its kernels for other argument types (`_PartitionKernels`).
    const kernels::S
end
PartitionQuery(kernel, layout, observations, by, labels, plans, prefix = nothing) =
    PartitionQuery(kernel, layout, observations, by, labels, plans, prefix, nothing)

(q::PartitionQuery)(u::AbstractVector{Float64}, label) =
    Base.invokelatest(_partition_density, q, u, label)::Float64
(q::PartitionQuery)(u::AbstractVector{<:Real}, label) = q(Vector{Float64}(u), label)
function _partition_density(q::PartitionQuery, u, label)
    if q.prefix === nothing
        plan = _partition_plan_of(q, u, label)
        _partition_kernel_fits(q.kernels, (u, label)) && return q.kernel(u, label, plan)
        return _partition_kernel(q.kernels, (u, label))(u, label, plan)::Float64
    end
    length(u) == q.layout.total || throw(ContractValidationError(
        "[query] packed length $(length(u)) ≠ layout total $(q.layout.total)"))
    prefix = _query_prefix_kernel(q.prefix, u)
    cached = _refresh_partition_prefix!(q.prefix.cache, u, prefix)
    residual = _query_residual(q.prefix, (u, label, nothing, cached...))
    _partition_residual_density(residual, q, u, label, cached)
end
# The residual of another argument type comes from a dictionary, so this call
# can be dynamic. The plan is looked up on its far side and never crosses it:
# boxing the plan would copy every field of it on each call.
_partition_residual_density(residual, q, u, label, cached) =
    residual(u, label, _partition_plan_of(q, u, label), cached...)
# The plan of `label` for the kernel `q` evaluates. Preparation computed one per
# label, all of the type `T`, so this is a typed lookup. A label without one is
# planned on the spot, which refuses a label no observation has. The closure
# captures no kernel: a prepared kernel is held inline, so it would be copied.
_partition_plan_of(q::PartitionQuery{<:Any,<:Any,T}, u, label) where {T} =
    get(() -> _partition_plan_on_the_spot(q, u, label)::T, q.plans, label)
function _partition_plan_on_the_spot(q::PartitionQuery, u, label)
    q.prefix === nothing && return ReactiveKernels.partition_plan(
        q.kernels === nothing ? q.kernel : _partition_kernel(q.kernels, (u, label)),
        u, label, nothing)
    cached = q.prefix.cache.values
    residual = _query_residual(q.prefix, (u, label, nothing, cached...))
    ReactiveKernels.partition_plan(residual, u, label, nothing, cached...)
end
ReactiveKernels.partition_locality(q::PartitionQuery) =
    ReactiveKernels.partition_locality(q.prefix === nothing ? q.kernel : q.prefix.residual)

"""
    partition_labels(q) -> Vector

The distinct keys of the partitioned observations, in first-seen order over
the observations named at preparation: every label the query accepts.
"""
partition_labels(q::PartitionQuery) = copy(q.labels)

# A partition kernel is lowered from exemplars, as a cell query's kernel is:
# the point, the label and any other leading arguments, with `nothing` at the
# plan port (RK `prepare`'s `exemplars`; snag `whole-vector-res-64373f39`).
# Their types decide row demand: a value whose producer branches on a type
# (`eltype(cells) <: Number ? cells : reduce(vcat, cells)`) is computed at the
# partition's rows only once the branch is known, and otherwise whole, with
# every value it reads, so the partition reads coordinates its cells do not.
# The kernel is typed for exactly its exemplars' types; arguments of other
# types get a kernel lowered from their own (`_partition_kernel`).
struct _PartitionKernels{K}
    kernel::K
    # The types of the leading arguments `kernel` was lowered from.
    types::DataType
    others::Dict{DataType,Any}
    on_error::Any
end
function _prepare_partition_kernels(plan::StructuralPlan, spec, have, want, args::Tuple,
        on_error)
    kernel = _absent_refusal(plan, spec, have, want) do
        Base.invokelatest(_prepare_cached, plan, spec; have, want,
            bound = _query_bound(plan), on_error, exemplars = (args..., nothing))
    end
    _PartitionKernels(kernel, typeof(args), Dict{DataType,Any}(), on_error)
end
_partition_kernel_fits(::Nothing, args::Tuple) = true
_partition_kernel_fits(k::_PartitionKernels, args::Tuple) = typeof(args) === k.types
# The kernel for these leading arguments (every argument before the plan port).
function _partition_kernel(k::_PartitionKernels, args::Tuple)
    _partition_kernel_fits(k, args) && return k.kernel
    get!(k.others, typeof(args)) do
        Base.invokelatest(prepare, k.kernel.plan; exemplars = (args..., nothing),
            on_error = k.on_error)
    end
end
# The plan of `label` for the kernel of these leading arguments.
_partition_plan_for(k::_PartitionKernels, args::Tuple) = Base.invokelatest(
    ReactiveKernels.partition_plan, _partition_kernel(k, args), args..., nothing)

const _PARTITION_PORT = :_ppl_partition
# The plan port: the integer bookkeeping of a label (its rows, every pushed
# value's rows and positions), computed once per label by RK's
# `partition_plan` and read by the body instead of recomputed per call.
const _PLAN_PORT = :_ppl_partition_plan
# Every label's plan (`plan_of(label)`, from RK's `partition_plan` of the
# kernel that evaluates it), and the one type of those plans, which the kernel
# typed its plan port with when its exemplars were lowered. Equal arrays of the
# plans share one object (`pool`; pass one pool to every plan set of a
# preparation): a label's plans hold its rows many times over.
function _partition_plans_each(plan_of, labels;
        pool = ReactiveKernels._PartitionPlanPool())
    each = Any[ReactiveKernels._intern_partition_plan(pool, plan_of(label)) for label in labels]
    types = unique!(Any[typeof(plan) for plan in each])
    length(types) == 1 || throw(ContractValidationError(
        "[query] the partition plans have several types: $(join(types, ", "))"))
    # Preparation already requires one plan type across all labels. Preserve
    # it at lookup rather than boxing the plan again on every evaluation.
    plan_type = only(types)
    positions = Dict{Any,Int}()
    plans = ReactiveKernels._PartitionPlanRef{plan_type}[]
    for (label, plan) in zip(labels, each)
        haskey(positions, label) && continue
        push!(plans, ReactiveKernels._PartitionPlanRef(plan))
        positions[label] = length(plans)
    end
    _LabelPlans{plan_type}(positions, plans), plan_type
end
const _PARTITION_TOTAL = :_ppl_partition_total

# The key column of each observation, spelled as RK's `plate_partition` reads
# `by`. Every column must be a supplied data column of the binding.
function _partition_keys(plan::StructuralPlan, names, by)
    keys_by_name = ReactiveKernels._partition_by_map(by, names; what = "observation",
        refuse = message -> ContractValidationError("[query] " * message *
            ". A key is a column name or, per observation, a vector of labels"))
    columns = _query_columns(plan)
    for name in names
        key = keys_by_name[name]
        key in columns || throw(ContractValidationError(
            "[query] the partition key `$key` of `$name` is not a supplied data column; " *
            "the columns are $(join(columns, ", "))"))
    end
    keys_by_name
end

# Keys `by` gives as their labels (`observation => labels`), one label per cell.
# A label need not be a model input, and no statement need read it, so it stays
# out of the program: each is a fresh input of this query alone, a port on a copy
# of the graph and a column of a copy of the binding, read from here on like any
# data column. Returns the copies and `by` with each such key named by its port;
# `built`, `plan` and `by` themselves when `by` gives no labels.
function _partition_label_keys(built, plan::StructuralPlan, by)
    gives_labels(entry) = entry isa Pair && first(entry) isa Union{Symbol,AbstractString} &&
        last(entry) isa AbstractVector
    entries = ReactiveKernels._partition_by_entries(by)
    any(gives_labels, entries) || return built, plan, by
    spec = ReactiveKernels._copy_cell_factor_spec(built.spec)
    columns = copy(plan.columns)
    labels_by_name = Dict{Symbol,Any}()
    named = Any[]
    for entry in entries
        if gives_labels(entry)
            name = Symbol(first(entry))
            port = Symbol(:_ppl_partition_labels_, name)
            if !haskey(labels_by_name, name)
                labels = collect(last(entry))
                labels_by_name[name] = labels
                spec.ports[port] = value!(spec.graph, port, typeof(labels))
                push!(spec.port_order, port)
                push!(spec.have_names, port)
                columns[port] = labels
            elseif !isequal(labels_by_name[name], last(entry))
                throw(ContractValidationError(
                    "[query] `by` gives observation :$name two different vectors of labels"))
            end
            push!(named, name => port)
        else
            push!(named, entry isa Pair ? Pair(first(entry), last(entry)) : entry)
        end
    end
    merge(built, (; spec)), _with(plan; columns), named
end

# Each observation's cell plate partitioned by its key, and their sum: the
# plates of `_cell_query_spec`, through RK's `plate_partition`.
function _partition_query_spec(built, plan::StructuralPlan, names, keys_by_name;
                               locality, partitioned = (), plan_type = Any,
                               plan_constant = ())
    locality in (nothing, :error, :warn, :ignore) || throw(ContractValidationError(
        "[query] locality must be :error, :warn, :ignore or nothing; got $(repr(locality))"))
    nodes = _observation_plates(built, plan, names)
    plates = Symbol[nodes[name] for name in names]
    keys_by_plate = Dict(nodes[name] => keys_by_name[name] for name in names)
    # When every key holds each label once, a partition is one cell of each
    # plate (one subject's cell of a plate over subjects): RK then runs it at
    # one row, so the values it reads there need no one-element arrays.
    # A key that is no data column of the plan (a port its caller binds, as
    # SMC's row windows do) keeps the rows form.
    key_columns = [get(plan.columns, keys_by_name[name], nothing) for name in names]
    single = !any(isnothing, key_columns) && all(k -> allunique(vec(k)), key_columns) &&
        all(k -> issetequal(vec(k), vec(first(key_columns))), key_columns)
    spec = try
        plate_partition(built.spec, plates; by = keys_by_plate, index = _PARTITION_PORT,
                        name = _PARTITION_TOTAL, locality, partitioned,
                        plan = plan_type === Any ? _PLAN_PORT : _PLAN_PORT => plan_type,
                        plan_constant, single)
    catch err
        err isa ArgumentError || rethrow()
        throw(ContractValidationError("[query] the observations have no partitionable " *
            "pointwise plate ($(err.msg))"))
    end
    return spec, _PARTITION_TOTAL
end

# The distinct labels of the named observations' key columns, in first-seen
# order; each key column must hold one entry per cell of its plate, which the
# prepared kernel checks at evaluation.
function _partition_labels(plan::StructuralPlan, names, keys_by_name)
    labels = Any[]
    seen = Set{Any}()
    for name in names
        for label in vec(plan.columns[keys_by_name[name]])
            label in seen || (push!(seen, label); push!(labels, label))
        end
    end
    labels
end

"""
    prepare_partition(built, plan, observations; by, locality = :error, on_error = nothing,
                      partitioned = (), u0 = nothing) -> PartitionQuery

Prepare the summed log density of ONE partition of the observations named in
`observations` (a name or a collection of names): all cells whose key equals
a label, such as one subject's observations, evaluated at an unconstrained
point `u`: `q(u, label)`. `by` names the key: a supplied data column with one
entry per cell of each observation's plate (one row per entry of an
elementwise observation, one per iteration of an `@plate for` loop), either
one column name for every observation or, per observation, a named tuple, a
dictionary, one `observation => column` pair or a collection of such pairs.
Per observation, `by` may instead give the labels themselves,
`observation => labels`: a vector with one label per cell, which need not be
data of the model and which no statement need read. A key of another length is
refused. [`partition_labels`](@ref) lists the labels.

A partition runs as one compiled pass over its cells (RK `plate_partition`):
each plate loops once over the positions holding the label, and every value
the partition's cells read at their rows is computed once per partition at
the union of those rows, so

    sum(q(u, label) for label in partition_labels(q)) == likelihood of the observations

and one partition costs its share of the whole likelihood. `locality` is as
for [`prepare_cell_query`](@ref), with the default `:error`: the query is
prepared only when every value its cells read at rows is computed at those
rows; otherwise preparation throws a `ReactiveKernels.PartitionLocalityError`
naming each such value and its statement.

With `partitioned`, use the same local/shared coordinate declaration and
separability check as [`prepare_partition_sampler`](@ref), including
`partitioned = :none` when partitions own no parameter. Shared intermediates
are cached across labels and local changes, and the strict check applies to
the remaining per-partition program. Row-capable calculations stay in that
program. `u0` is an optional packed exemplar (zeros by default), as for
[`prepare_cell_query`](@ref). `partition_locality(q)` reports the executed
residual. The original `q.kernel` continues to supply packed-coordinate
footprints including all dependencies through the prefix; call `q(u, label)`
for cached evaluation. Comparing shared coordinates costs O(shared dimension)
per call; refreshing the prefix adds its graph's work once per changed shared
point. Cache storage is query-owned; prepare one query per concurrent caller.
Cached calls preserve `AbstractVector{Float64}` storage and prepare each
argument-type specialization once, without copying the packed point.

The partition's kernels are lowered from `u0` and the first label, as a cell
query's are from `u0`: those types decide what is computed at a partition's
rows, such as the arm a branch on an element type takes. `q.kernel` is
therefore typed for a `Vector{Float64}` point and a label of the first label's
type; `q(u, label)` prepares a kernel for any other point or label type once.

For a value-only query's packed-coordinate footprint, call
`ReactiveKernels.partition_footprint(q.kernel, u, label, nothing).unconstrained`,
which takes any point and label type.
The final `nothing` supplies the plan port; the footprint kernel computes its
own row bookkeeping. A result of `:whole` means all positions of `u`.
For repeated calls, prepare `ReactiveKernels.partition_footprint_kernel(q.kernel)`
once and call it with `(u, label, nothing)` through `Base.invokelatest`; it is
typed like `q.kernel`.
This does not prepare AD. For individual cell supports, use the
[`prepare_cell_query`](@ref) footprint recipe: preparing a partition with one
label per cell would retain a partition plan for every cell.
"""
function prepare_partition(built, plan::StructuralPlan, observations; by,
        locality = :error, on_error = nothing, partitioned = (), u0 = nothing,
        discrete = nothing)
    built = _binding_build(built, plan)
    plan = _fixed_integer_query(plan, built.layout, discrete)
    isbound(plan) || throw(ContractValidationError(
        "[query] prepare_partition requires a bound plan (bind_data first)"))
    _check_built_program(built, plan)
    names = _query_observations(built, plan, observations)
    isempty(names) && throw(ContractValidationError(
        "[query] prepare_partition needs at least one observation name"))
    _refuse_absent_cells(plan, names)
    _prepare_partition(_partition_label_keys(built, plan, by)..., names;
        locality, on_error, partitioned, u0)
end

function _prepare_partition(built, plan::StructuralPlan, by, names;
        locality, on_error, partitioned, u0)
    keys_by_name = _partition_keys(plan, names, by)
    labels = _partition_labels(plan, names, keys_by_name)
    isempty(labels) && throw(ContractValidationError(
        "[query] the partition key columns of $(join(names, ", ")) hold no label"))
    have = (_query_have(plan)..., _PARTITION_PORT, _PLAN_PORT)
    exemplar = _query_exemplar(built.layout, u0)
    rule = _query_partition_rule(plan, built.layout, partitioned, keys_by_name)
    spec, want = _partition_query_spec(built, plan, names, keys_by_name; locality, partitioned = rule)
    parts = _query_shared_parts(spec, plan, have, want, rule,
        (_PARTITION_PORT, _PLAN_PORT), on_error)
    dense_locality = parts === nothing ? locality : :ignore
    if parts !== nothing
        spec, want = _partition_query_spec(built, plan, names, keys_by_name;
            locality = dense_locality, partitioned = rule)
    end
    # Lowered from the exemplar and the first label, as the shared-prefix
    # residual below and a cell query are, so it computes at rows what they do.
    kernels = _prepare_partition_kernels(plan, spec, have, want, (exemplar, first(labels)),
        on_error)
    kernel = kernels.kernel
    if !isempty(rule)
        for label in labels
            Base.invokelatest(ReactiveKernels.partition_separability,
                _partition_kernel(kernels, (exemplar, label)), exemplar, label, nothing)
        end
    end
    plans = nothing
    prefix = if parts === nothing
        plans, _ = _partition_plans_each(label -> _partition_plan_for(kernels, (exemplar, label)),
            labels)
        nothing
    else
        cache = _prepare_value_prefix(parts, built.layout, last(only(rule)), exemplar, on_error)
        residual = Base.invokelatest(prepare, parts.residual;
            exemplars = (exemplar, first(labels), nothing, cache.values...), on_error)
        result = _value_query_prefix(cache, residual, parts.residual,
            (exemplar, first(labels), nothing, cache.values...), on_error)
        plans, _ = _partition_plans_each(labels) do label
            label_kernel = _query_residual(result, (exemplar, label, nothing, cache.values...))
            Base.invokelatest(ReactiveKernels.partition_plan, label_kernel,
                exemplar, label, nothing, cache.values...)
        end
        result
    end
    return PartitionQuery(kernel, built.layout, names, keys_by_name, labels, plans, prefix,
        kernels)
end

"""
    PartitionSampler

A `PartitionQuery` with its `prepare_ad` gradient: compact, over each
partition's footprint (the packed coordinates it reads), or dense over the
whole packed vector. Construct with [`prepare_partition_sampler`](@ref); use
[`partition_value_and_gradient!`](@ref), [`partition_batch_value_and_gradient!`](@ref)
and [`partition_footprint`](@ref). Not thread-safe: prepare one per thread.
"""
mutable struct PartitionSampler{K,P,L,C,T,B}
    const kernel::K
    const ad::P
    const layout::L
    const observations::Tuple{Vararg{Symbol}}
    const by::Dict{Symbol,Symbol}
    const labels::Vector{Any}
    const exemplar::Vector{Float64}
    # Each label's exact footprint (sorted packed positions). Compact only:
    # its padded selection of one width, the selection in force, its slot
    # map, and the active and gradient buffers of that width.
    const footprints::Dict{Any,Vector{Int}}
    const local_footprints::Union{Nothing,Dict{Any,Vector{Int}}}
    const selections::Dict{Any,Vector{Int}}
    const selected::Vector{Int}
    const slots::Vector{Int32}
    const active::Vector{Float64}
    const gradient::Vector{Float64}
    # Each label's plan of the differentiated kernel (`partition_plan`).
    const plans::_LabelPlans{T}
    const prefix::C
    # The backend and active ports a batch's additive operators are prepared
    # from, on the first batch: a sampler that never runs one pays nothing.
    const backend::B
    const selector::Tuple{Vararg{Symbol}}
    batch::Any
    value::Float64
end
_compact(s::PartitionSampler) = !isempty(s.slots)
partition_labels(s::PartitionSampler) = copy(s.labels)

# A label is constant to AD, but its concrete type is part of a backend's
# preparation signature. Mixed key columns need one operator per label type.
# The common homogeneous case keeps its concrete operator and direct call.
struct _PartitionADByType
    operators::Dict{DataType,Any}
end
function _partition_prepare_ad(prepare_label, labels)
    first_type = typeof(first(labels))
    all(label -> typeof(label) === first_type, labels) && return prepare_label(first(labels))
    operators = Dict{DataType,Any}()
    for label in labels
        get!(() -> prepare_label(label), operators, typeof(label))
    end
    _PartitionADByType(operators)
end
_partition_ad(ad, label) = ad
_partition_ad(ad::_PartitionADByType, label) = ad.operators[typeof(label)]
_partition_gradient!(s, g, label, args::Vararg{Any,N}) where {N} =
    first(ad_value_and_gradient!(_partition_ad(s.ad, label), g, args...))

function _partition_gradient_footprint(s::PartitionSampler, label, shared::Bool)
    footprints = shared ? s.footprints : s.local_footprints
    footprints === nothing && throw(ContractValidationError(
        "[query] `shared = false` requires `partitioned` at sampler preparation"))
    get(footprints, label) do
        throw(ContractValidationError("[query] no partition has the label $(repr(label)); " *
            "the labels are $(join(repr.(s.labels), ", "))"))
    end
end

"""
    partition_footprint(s::PartitionSampler, label; shared = true) -> Vector{Int}

The packed positions partition `label` reads (sorted, unique): the support of
its gradient, computed at preparation from the bound index data by the row
analysis that evaluates the partition (a method of ReactiveKernels'
`partition_footprint`). A compact sampler's gradient is over exactly these,
in this order. With `shared = false`, return only the coordinates declared
per-partition by `partitioned`; this requires that declaration at preparation.
"""
ReactiveKernels.partition_footprint(s::PartitionSampler, label; shared::Bool = true) =
    copy(_partition_gradient_footprint(s, label, shared))

# The separability rule as RK takes it: the label of each packed coordinate
# of the named parameters, `missing` for every other coordinate. A parameter
# named bare is indexed by the key column itself (`z[levels(subject)]`), so
# its row `r` carries the `r`-th level; `parameter => labels` gives each
# level's label when the parameter's axis is finer than the key (a group
# within a subject).
function _partition_coordinate_labels(plan::StructuralPlan, layout::LayoutTable,
                                      partitioned, keys_by_name)
    labels = Vector{Any}(missing, layout.total)
    entries = partitioned isa Union{Symbol,Pair} ? (partitioned,) : partitioned
    for entry in entries
        name, level_labels = entry isa Pair ? (Symbol(first(entry)), last(entry)) :
            (Symbol(entry), nothing)
        position = findfirst(e -> e.name === name, layout.entries)
        position === nothing && throw(ContractValidationError(
            "[query] `partitioned` names `$name`, which is not a sampled parameter; the " *
            "parameters are $(join((e.name for e in layout.entries), ", "))"))
        e = layout.entries[position]
        if level_labels === nothing
            axis = _partition_parameter_axis(plan, name)
            axis === nothing && throw(ContractValidationError(
                "[query] `partitioned` names `$name`, whose first axis is not " *
                "`levels(<column>)`; give its levels' labels as `$name => labels`"))
            (keys_by_name === nothing || axis in values(keys_by_name)) || throw(ContractValidationError(
                "[query] `$name` is indexed by `levels($axis)`, not by the partition key " *
                "$(join(unique(values(keys_by_name)), ", ")); give its levels' labels as " *
                "`$name => labels`"))
            level_labels = _ppl_levels(plan.columns[axis])
        end
        n = isempty(e.dims) ? e.size : first(e.dims)
        length(level_labels) == n || throw(ContractValidationError(
            "[query] `$name` has $n levels, but `partitioned` gives $(length(level_labels)) " *
            "labels"))
        for c in 1:e.size
            labels[e.offset + c - 1] = level_labels[mod1(c, n)]
        end
    end
    labels
end

function _query_partition_rule(plan, layout, partitioned, keys_by_name)
    partitioned === :none && return _query_no_owner_rule(layout)
    declarations = partitioned isa Union{Symbol,Pair} ? (partitioned,) : partitioned
    isempty(declarations) ? () :
        (:unconstrained => _partition_coordinate_labels(plan, layout, declarations, keys_by_name),)
end

# `partitioned = :none`: no partition owns a coordinate, so every one is shared.
function _query_no_owner_rule(layout)
    any(e -> e.name === :none, layout.entries) && throw(ContractValidationError(
        "[query] `partitioned = :none` is ambiguous: this model has a parameter named " *
        "`none`. Write `partitioned = (:none,)` or `(:none => labels,)` to name it, or " *
        "`(:none => fill(missing, n),)` to declare that partitions own nothing"))
    (:unconstrained => Vector{Any}(missing, layout.total),)
end

function _query_exemplar(layout, u0)
    u0 === nothing && return zeros(layout.total)
    length(u0) == layout.total || throw(ContractValidationError(
        "[query] exemplar length $(length(u0)) ≠ layout total $(layout.total)"))
    Vector{Float64}(u0)
end

_value_query_prefix(cache, residual, residual_plan, args, on_error) =
    (; cache, residual, residual_plan, args, on_error,
       residuals = Dict{DataType,Any}(typeof(args) => residual),
       prefixes = Dict{DataType,Any}(Vector{Float64} => cache.kernel))

# Ordinary cell indices include CartesianIndex and multiple integer types;
# partition keys can also have mixed types. Preserve custom packed storage
# at each concrete prepared boundary instead of reading it all to copy it.
# Comparing the two types folds at compile time, so the exemplar's own argument
# types infer the concrete residual and call it directly. Otherwise this returns
# `Any`, which boxes the residual `prefix` holds inline: a copy on every call.
function _query_residual(prefix, args)
    typeof(args) === typeof(prefix.args) && return prefix.residual
    get!(prefix.residuals, typeof(args)) do
        Base.invokelatest(prepare, prefix.residual_plan;
            exemplars = args, on_error = prefix.on_error)
    end
end

function _query_prefix_kernel(prefix, u)
    u isa Vector{Float64} && return prefix.cache.kernel
    get!(prefix.prefixes, typeof(u)) do
        Base.invokelatest(prepare, prefix.cache.kernel.plan;
            exemplars = (u, prefix.cache.point, prefix.cache.slots),
            on_error = prefix.on_error)
    end
end

function _query_shared_parts(spec, plan, have, want, rule, varying, on_error)
    isempty(rule) && return nothing
    # Binding the selected plan executes data-only helpers before the shared
    # split. They may have been defined in the caller's fresh model module.
    Base.invokelatest(_query_shared_parts_latest, spec, plan, have, want,
        rule, varying, on_error)
end

function _query_shared_parts_latest(spec, plan, have, want, rule, varying, on_error)
    selected = ReactiveKernels.plan(spec; have, want)
    selected = ReactiveKernels._kernel_error_policy(selected, on_error)
    selected = ReactiveKernels._fuse_authored_plate_chains(selected; cells_only = true)
    bound_selected = _with_query_data(plan, spec, on_error) do cache
        ReactiveKernels._partial_apply(selected,
            ReactiveKernels._kernel_bound_pairs(spec, _query_bound(plan));
            _data_cache = cache)
    end
    ReactiveKernels._partition_shared_parts(bound_selected, rule;
        varying, preserve_rows = true)
end

# The column a parameter's first axis takes its levels from, `nothing` when
# that axis is not `levels(<column>)`.
function _partition_parameter_axis(plan::StructuralPlan, name::Symbol)
    axis(ex) = Meta.isexpr(ex, :call, 2) && ex.args[1] === :levels && ex.args[2] isa Symbol ?
        ex.args[2] : nothing
    for p in plan.plate_parameters
        p.name === name && return axis(p.range)
    end
    for p in plan.array_parameters
        p.name === name && return axis(first(p.dims))
    end
    nothing
end

"""
    prepare_partition_sampler(built, plan, observations, u0; by, backend, compact = true,
                              partitioned = (), locality = :error, on_error = nothing) -> PartitionSampler

[`prepare_partition`](@ref), with the same `by`, plus a `prepare_ad` gradient;
the label stays a constant. `u0` is a length-consistent exemplar and `backend` a
DifferentiationInterface backend, as for [`prepare_sampler`](@ref).

With `compact = true` (the default) the gradient is over each partition's
footprint, the packed coordinates it reads, computed at preparation for every
label from the bound index data ([`partition_footprint`](@ref)); the active
coordinates overlay a read-only packed base as in
[`prepare_compact_cell_sampler`](@ref), so with native `AutoEnzyme` Reverse
use ordinary `Enzyme.Reverse`. With `compact = false` the
gradient is over the whole packed vector, nonzero only on the footprint, at
the cost of zeroing the whole vector per call.

`partitioned` is the separability rule: the parameters whose rows belong to
one partition each (an NLME unit's effects), named bare when indexed by the
key column itself (`z[levels(subject)]`) or as `parameter => labels` giving
each level's label. Preparation then checks every label: a partition that
reads another label's coordinates of those parameters, even genuinely, is
refused with a `ReactiveKernels.PartitionSeparabilityError` naming them.

`partitioned = :none` declares that partitions own no parameter: every coordinate
is shared, so a value with no row form that reads only parameters is computed
once and read at each partition's rows. This differs from the default `()`, which
declares nothing and leaves such a value to the `locality` check. `shared = false`
then has no coordinate to differentiate. A parameter literally named `none` makes
the bare symbol ambiguous, and is refused; `(:none,)` still names that parameter.

For `parameter => labels`, the label count is the first constrained dimension
(`first(parameter_metadata(built)[i].shape)`), or the packed count for a scalar.
Labels cycle in order over that parameter's packed coordinates. The packed
count need not equal or be divisible by the label count. For a whole local
coupled transform, repeat its unit's label across that constrained axis:
`L ~ LKJCholesky(2, eta)` takes `partitioned = (:L => fill(unit, 2),)`, even
though `L` has only one packed coordinate. More generally an LKJ factor of
width `K` takes `fill(unit, K)` to assign all `K*(K-1)/2` coordinates to `unit`.
This declaration assigns coordinate ownership; it does not split the transform
or its atomic prior/Jacobian factors. A partition query still selects only
the requested observations, not those prior/Jacobian terms.

The compiler also cuts out intermediates that structurally read only shared
coordinates and bound data. The sampler keeps their values across labels and
local-coordinate changes, and recomputes them when a shared coordinate changes.
The cache belongs to this sampler; changes are compared by value, including
in-place edits to `u`. Full gradients propagate cotangents through the prefix
with the chosen backend. That pullback may recompute its forward work; no
backend tape reuse is assumed. `shared = false` on the gradient call requests
only local derivatives. It differentiates a separate compact conditional
program, avoiding cotangents for the cached shared frontier and its pullback.
Each full gradient call runs that pullback once, so sweeping units one call at a
time costs one whole pullback per unit;
[`partition_batch_value_and_gradient!`](@ref) runs it once per batch.
"""
function prepare_partition_sampler(built, plan::StructuralPlan, observations,
        u0::AbstractVector{<:Real}; by, backend, compact::Bool = true, partitioned = (),
        locality = :error, on_error = nothing, discrete = nothing)
    built = _binding_build(built, plan)
    plan = _fixed_integer_query(plan, built.layout, discrete)
    layout = built.layout::LayoutTable
    length(u0) == layout.total || throw(ContractValidationError(
        "[query] exemplar length $(length(u0)) ≠ layout total $(layout.total)"))
    exemplar = Vector{Float64}(u0)
    isbound(plan) || throw(ContractValidationError(
        "[query] prepare_partition_sampler requires a bound plan (bind_data first)"))
    _check_built_program(built, plan)
    names = _query_observations(built, plan, observations)
    isempty(names) && throw(ContractValidationError(
        "[query] prepare_partition_sampler needs at least one observation name"))
    _refuse_absent_cells(plan, names)
    _prepare_partition_sampler(_partition_label_keys(built, plan, by)..., names,
        layout, exemplar; backend, compact, partitioned, locality, on_error)
end

function _prepare_partition_sampler(built, plan::StructuralPlan, by, names, layout, exemplar;
        backend, compact, partitioned, locality, on_error)
    keys_by_name = _partition_keys(plan, names, by)
    labels = _partition_labels(plan, names, keys_by_name)
    isempty(labels) && throw(ContractValidationError(
        "[query] the partition key columns of $(join(names, ", ")) hold no label"))
    rule = _query_partition_rule(plan, layout, partitioned, keys_by_name)
    # Split before lowering enforces locality. A shared opaque producer may
    # have no row form even though its cached frontier is a valid row input
    # to every partition. The residual keeps the requested locality policy.
    spec, want = _partition_query_spec(built, plan, names, keys_by_name; locality,
                                       partitioned = rule)
    have = (_query_have(plan)..., _PARTITION_PORT, _PLAN_PORT)
    parts = _query_shared_parts(spec, plan, have, want, rule,
        (_PARTITION_PORT, _PLAN_PORT), on_error)
    # This dense kernel supplies the original packed-coordinate footprints
    # and separability check, including dependencies through the prefix. It
    # is not the cached sampler's executable residual. Only that residual is
    # subject to the requested locality check when a prefix exists.
    dense_locality = parts === nothing ? locality : :ignore
    if parts !== nothing
        spec, want = _partition_query_spec(built, plan, names, keys_by_name;
            locality = dense_locality, partitioned = rule)
    end
    # Lowered from the exemplar and the first label (`_PartitionKernels`), as
    # the shared-prefix residual and the compact kernel below are.
    kernels = _prepare_partition_kernels(plan, spec, have, want, (exemplar, first(labels)),
        on_error)
    kernel = kernels.kernel
    footprints = Dict{Any,Vector{Int}}()
    for label in labels
        label_kernel = _partition_kernel(kernels, (exemplar, label))
        read = Base.invokelatest(ReactiveKernels.partition_footprint, label_kernel,
                                 exemplar, label, nothing)
        isempty(rule) || Base.invokelatest(ReactiveKernels.partition_separability,
            label_kernel, exemplar, label, nothing; footprint = read)
        positions = read.unconstrained
        footprints[label] = positions === :whole ? collect(1:layout.total) : positions
    end
    local_footprints = isempty(rule) ? nothing :
        Dict{Any,Vector{Int}}(label => filter(p -> !ismissing(last(only(rule))[p]), footprint)
                             for (label, footprint) in footprints)
    if parts !== nothing
        return _prepare_shared_partition_sampler(kernel, parts, layout, names,
            keys_by_name, labels, exemplar, footprints, local_footprints,
            last(only(rule)), backend, compact, on_error)
    end
    if !compact
        plans, _ = _partition_plans_each(label -> _partition_plan_for(kernels, (exemplar, label)),
            labels)
        ad = _partition_prepare_ad(labels) do label
            Base.invokelatest(prepare_ad, _partition_kernel(kernels, (exemplar, label)),
                backend, exemplar, label, plans[label]; active = :unconstrained)
        end
        return PartitionSampler(kernel, ad, layout, names, keys_by_name, labels, exemplar,
            footprints, local_footprints, Dict{Any,Vector{Int}}(), Int[], Int32[],
            Float64[], Float64[], plans, nothing, backend, (:unconstrained,), nothing, NaN)
    end
    # One selection width for every label: each footprint padded with the
    # smallest positions outside it (their derivative is zero).
    selections = _partition_selections(footprints)
    selected = copy(selections[first(labels)])
    width = length(selected)
    slots = _compact_cell_slots(layout.total, selected)
    active = exemplar[selected]
    # The slot map is constant per label, so the plan reads the active
    # vector's slots of every row once per label (`_cell_lazy_rows`): each
    # label's plan is computed with its own slot map.
    spec, want = _partition_query_spec(built, plan, names, keys_by_name; locality,
                                       partitioned = rule, plan_constant = (:_ppl_cell_slots,))
    have = (_compact_overlay!(spec, plan)..., _PARTITION_PORT, _PLAN_PORT)
    compact_args(label) = let selection = selections[label]
        (exemplar, exemplar[selection], _compact_cell_slots(layout.total, selection), label)
    end
    compact_kernels = _prepare_partition_kernels(plan, spec, have, want,
        compact_args(first(labels)), on_error)
    plans, _ = _partition_plans_each(label -> _partition_plan_for(compact_kernels,
        compact_args(label)), labels)
    ad = _partition_prepare_ad(labels) do label
        args = compact_args(label)
        Base.invokelatest(prepare_ad, _partition_kernel(compact_kernels, args), backend,
            args..., plans[label]; active = :_ppl_cell_active)
    end
    PartitionSampler(kernel, ad, layout, names, keys_by_name, labels, exemplar, footprints,
        local_footprints, selections, selected, slots, active, zeros(width), plans, nothing,
        backend, (:_ppl_cell_active,), nothing, NaN)
end

"""
    partition_value_and_gradient!(s::PartitionSampler, g, u, label; shared = true)

The partition `label`'s log density and its gradient, written into `g`:
over [`partition_footprint`](@ref)`(s, label)`, in that order, for a compact
sampler (`length(g)` must be the footprint's length), or over the whole
packed vector otherwise. Returns `(value, g)`. `u` is read only.

With `shared = false`, return only the derivatives of the coordinates named
by `partitioned` at preparation. A compact destination follows
`partition_footprint(s, label; shared = false)`; a dense destination retains
the full packed length, with every shared-coordinate entry zero. The value
is unchanged. This reuses the shared prefix's value and differentiates only
local coordinates, without allocating derivatives for its cached frontier.
"""
function partition_value_and_gradient!(s::PartitionSampler, g::AbstractVector,
                                       u::Vector{Float64}, label; shared::Bool = true)
    length(u) == s.layout.total || throw(ContractValidationError(
        "[query] packed length $(length(u)) ≠ layout total $(s.layout.total)"))
    footprint = _partition_gradient_footprint(s, label, shared)
    expected = _compact(s) ? length(footprint) : s.layout.total
    length(g) == expected || throw(ContractValidationError(
        "[query] gradient length $(length(g)) ≠ expected length $expected " *
        "of partition $(repr(label))"))
    s.prefix === nothing || return (
        _latest_value(_shared_partition_gradient!, s, g, u, label, shared), g)
    if !_compact(s)
        value = _latest_value(_partition_gradient!, s, g, label, u, label,
                              _partition_plan_argument_of(s, label))
        if !shared
            local_index = 1
            for position in eachindex(g)
                if local_index <= length(footprint) && position == footprint[local_index]
                    local_index += 1
                else
                    g[position] = 0
                end
            end
        end
        return value, g
    end
    selection = s.selections[label]
    _select_partition!(s, selection)
    for (k, position) in enumerate(selection)
        s.active[k] = u[position]
    end
    value = _latest_value(_partition_gradient!, s, s.gradient, label, u, s.active, s.slots, label,
                          _partition_plan_argument_of(s, label))
    for (k, position) in enumerate(footprint)
        g[k] = s.gradient[s.slots[position]]
    end
    return value, g
end
partition_value_and_gradient!(s::PartitionSampler, g::AbstractVector, u::AbstractVector,
                              label; shared::Bool = true) =
    partition_value_and_gradient!(s, g, Vector{Float64}(u), label; shared)

"""
    partition_batch_value_and_gradient!(s::PartitionSampler, g, u, labels; weights = nothing)

The summed log density of the partitions in the collection `labels`, and its
gradient over the whole packed vector, written into `g` for a compact sampler
too. Returns `(value, g)`. `u` is read only. A label may repeat, which counts its
partition again, and an empty collection gives zero. `weights`, one number per
label, multiplies each partition's term, as a minibatch's scale does.

Every label adds to one cotangent of the shared values, and one pullback through
them runs at the end, so a batch costs its partitions' footprints plus one
pullback. Sweeping the same labels through
[`partition_value_and_gradient!`](@ref) runs that pullback once per label. A
batch does not make the shared values local, so it costs at least that one
pullback: for most of a model's partitions an ordinary whole-model gradient can
be cheaper. A sampler prepared without `partitioned` or without shared values
has no pullback to share, and its batch is the plain sum.

The first call prepares the batch's operators, and native `AutoEnzyme` reverse
is required, as for [`prepare_cell_accumulator`](@ref). A unit's own coordinates
are at `partition_footprint(s, label; shared = false)` in `g`.
"""
function partition_batch_value_and_gradient!(s::PartitionSampler, g::AbstractVector,
        u::Vector{Float64}, labels; weights = nothing)
    length(u) == s.layout.total || throw(ContractValidationError(
        "[query] packed length $(length(u)) ≠ layout total $(s.layout.total)"))
    length(g) == s.layout.total || throw(ContractValidationError(
        "[query] a batch's gradient is over the whole packed vector: gradient length " *
        "$(length(g)) ≠ layout total $(s.layout.total)"))
    weights === nothing || length(weights) == length(labels) || throw(ContractValidationError(
        "[query] $(length(weights)) weights for $(length(labels)) labels"))
    foreach(label -> _partition_plan_of(s, label), labels)
    if isempty(labels)
        fill!(g, 0.0)
        return 0.0, g
    end
    s.batch === nothing && (s.batch = Base.invokelatest(_prepare_partition_batch, s))
    (_latest_value(_partition_batch!, s, s.batch, g, u, labels, weights), g)
end
partition_batch_value_and_gradient!(s::PartitionSampler, g::AbstractVector, u::AbstractVector,
                                    labels; weights = nothing) =
    partition_batch_value_and_gradient!(s, g, Vector{Float64}(u), labels; weights)

# A batch's storage: one additive operator per label type, the pass's packed
# gradient, one partition's compact derivative, and the one cotangent of the
# shared values that every label adds to.
mutable struct _PartitionBatch{A,V}
    const accumulators::A
    const gradient::Vector{Float64}
    const compact_gradient::Vector{Float64}
    shadows::V
end

function _prepare_partition_batch(s::PartitionSampler)
    cached = s.prefix === nothing ? () : s.prefix.values
    accumulators = _partition_prepare_ad(s.labels) do label
        args = if _compact(s)
            selection = s.selections[label]
            (s.exemplar, s.exemplar[selection], _compact_cell_slots(s.layout.total, selection),
             label, s.plans[label], cached...)
        else
            (s.exemplar, label, s.plans[label], cached...)
        end
        ReactiveKernels.prepare_ad_accumulator(_partition_ad(s.ad, label).kernel, s.backend,
            args...; active = s.selector, directional = first(s.selector), order = 0)
    end
    shadows = map(v -> ReactiveKernels._ad_zero_cotangent(
        ReactiveKernels._ad_active_point_component(v)), cached)
    _PartitionBatch(accumulators, zeros(s.layout.total), zeros(length(s.active)), shadows)
end

function _partition_batch!(s::PartitionSampler, batch::_PartitionBatch, g, u, labels, weights)
    cached = s.prefix === nothing ? () : _refresh_partition_prefix!(s.prefix, u)
    point = map(ReactiveKernels._ad_active_point_component, cached)
    if !ReactiveKernels._ad_tangent_matches(point, batch.shadows)
        batch.shadows = map(ReactiveKernels._ad_zero_cotangent, point)
    end
    _zero_cell_shadow!(batch.shadows)
    fill!(batch.gradient, 0.0)
    total = 0.0
    for (label, weight) in zip(labels, weights === nothing ? Iterators.repeated(1.0) : weights)
        total += _partition_accumulate!(s, _partition_ad(batch.accumulators, label), batch,
            u, label, Float64(weight), cached)
    end
    if s.prefix !== nothing
        seed = _partition_frontier_seed(map(ReactiveKernels._ad_active_value, batch.shadows))
        propagated = ad_pullback(s.prefix.ad, seed, u, s.prefix.point, s.prefix.slots)
        for (i, position) in enumerate(s.prefix.positions)
            batch.gradient[position] += propagated[i]
        end
    end
    # Only here, so a failed pass leaves the caller's `g` as it was.
    copyto!(g, batch.gradient)
    total
end

function _partition_accumulate!(s, accumulator, batch, u, label, weight, cached)
    plan = s.plans[label]
    _compact(s) || return ReactiveKernels.ad_accumulate!(accumulator,
        (batch.gradient, batch.shadows...), nothing, weight, u, label, plan, cached...)
    selection = s.selections[label]
    _select_partition!(s, selection)
    for (i, position) in enumerate(selection)
        s.active[i] = u[position]
    end
    fill!(batch.compact_gradient, 0.0)
    value = ReactiveKernels.ad_accumulate!(accumulator,
        (batch.compact_gradient, batch.shadows...), nothing, weight,
        u, s.active, s.slots, label, plan, cached...)
    for position in s.footprints[label]
        batch.gradient[position] += batch.compact_gradient[s.slots[position]]
    end
    value
end

# Pad each exact footprint to one AD input width across all labels.
function _partition_selections(footprints; padding=Iterators.countfrom(1))
    width = maximum(length, values(footprints))
    selections = Dict{Any,Vector{Int}}()
    for (label, footprint) in footprints
        selection = copy(footprint)
        inside = Set(footprint)
        for position in padding
            length(selection) == width && break
            position in inside || push!(selection, position)
        end
        selections[label] = sort!(selection)
    end
    selections
end

# The existing compact overlay, applied to an exact selected Plan. Replanning
# from its original graph could recover the shared producers just cut out.
function _compact_partition_plan(p::ReactiveKernels.Plan; whole_footprint::Bool=true)
    old = p.graph
    graph = Graph(copy(old.values), copy(old.recipes),
        Dict(id => copy(ids) for (id, ids) in old.producers), copy(old.aliases), old.version, nothing,
        copy(old.checks))
    overlay = map((:_ppl_cell_base, :_ppl_cell_active, :_ppl_cell_slots),
                  (AbstractVector{Float64}, AbstractVector{Float64}, AbstractVector{Int32})) do name, type
        any(v -> v.name === name, values(graph.values)) && throw(ContractValidationError(
            "[query] compact cell port `$name` collides with a model port"))
        value!(graph, name, type)
    end
    packed = only(v for v in p.have if v.name === :unconstrained)
    _check_overlay_base!(graph, packed, first(overlay))
    point = whole_footprint ? _compact_cell_point : _local_cell_point
    recipe = ReactiveKernels._add_recipe!(graph, overlay, (packed,), point,
        1.0, nothing, false, ReactiveKernels._NO_KERNEL_SOURCE)
    recipes = ReactiveKernels.Recipe[recipe]
    for r in p.recipes
        op = r.op
        if op isa ReactiveKernels._AuthoredPlateCellOp
            # Every cell in this compact program uses the same fixed slot
            # map, including scalar predictor cells without their own plan
            # port. Their row reads must also use the active slots directly
            # instead of carrying the whole packed overlay into a call.
            op = ReactiveKernels._AuthoredPlateCellOp(op.plate, op.locality, op.rows,
                op.partitioned, op.plan, (op.plan_constant..., :_ppl_cell_slots))
            r = ReactiveKernels.Recipe(r.id, r.inputs, r.outputs, op, r.cost,
                r.cse_key, r.effectful, r.source)
        end
        push!(recipes, r)
    end
    template = ReactiveKernels.Plan(graph, p.have, p.want, p.recipes, p.producer,
        p.cost, p.recipes)
    ReactiveKernels._partial_subplan(template,
        ReactiveKernels.Value[overlay..., filter(!=(packed), p.have)...], p.want, recipes)
end

struct _PartitionLocal{A,T}
    ad::A
    selections::Dict{Any,Vector{Int}}
    selected::Vector{Int}
    slots::Vector{Int32}
    active::Vector{Float64}
    gradient::Vector{Float64}
    plans::_LabelPlans{T}
end

mutable struct _PartitionPrefix{K,A,V,L}
    const kernel::K
    const ad::A
    const positions::Vector{Int}
    const point::Vector{Float64}
    const slots::Vector{Int32}
    values::V
    const local_state::L
    valid::Bool
end

# Views must not keep mutable caller storage as the cached shared value.
_partition_cache_value(x::AbstractArray) = copy(x)
_partition_cache_value(x::Tuple) = map(_partition_cache_value, x)
_partition_cache_value(x::NamedTuple) = map(_partition_cache_value, x)
_partition_cache_value(x) = x
_partition_seed(x::Number) = zero(x)
_partition_seed(x::AbstractArray) = zero(x)
_partition_seed(x::Tuple) = map(_partition_seed, x)
_partition_seed(x::NamedTuple) = map(_partition_seed, x)
_partition_frontier_values(kernel, value) = length(outputs(kernel)) == 1 ? (value,) : value
_partition_frontier_seed(values::Tuple) = length(values) == 1 ? only(values) : values

function _prepare_value_prefix(parts, layout, coordinate_labels, exemplar, on_error)
    shared_positions = findall(ismissing, coordinate_labels)
    # The prefix may use only a few shared coordinates. Its active vector
    # and invalidation key follow those structural reads, not every shared
    # parameter in the model (some remain row-local in the residual).
    reads = ReactiveKernels._partition_prefix_positions(parts.prefix, :unconstrained)
    if reads !== :whole
        intersect!(shared_positions, reads)
    end
    shared_point = exemplar[shared_positions]
    shared_slots = _compact_cell_slots(layout.total, shared_positions)
    prefix = Base.invokelatest(prepare, _compact_partition_plan(parts.prefix);
        exemplars = (exemplar, shared_point, shared_slots), on_error)
    cached = map(_partition_cache_value, _partition_frontier_values(prefix,
        Base.invokelatest(prefix, exemplar, shared_point, shared_slots)))
    _PartitionPrefix(prefix, nothing, shared_positions, shared_point, shared_slots, cached, nothing, true)
end

function _prepare_partition_local(parts, layout, labels, exemplar, footprints,
        coordinate_labels, cached, backend, on_error;
        pool = ReactiveKernels._PartitionPlanPool())
    # Padding must remain local too: the prefix is constant only with respect
    # to local coordinates, including unused slots in a shorter partition.
    selections = _partition_selections(footprints;
        padding=findall(label -> !ismissing(label), coordinate_labels))
    selected = copy(selections[first(labels)])
    slots = _compact_cell_slots(layout.total, selected)
    active = exemplar[selected]
    args = (exemplar, active, slots, first(labels), nothing, cached...)
    # Use the same conditional graph as compact cell AD. The shared splitter
    # proved independence from every local coordinate, and the selection
    # above contains only those coordinates. Full derivatives retain the
    # original residual graph and propagate all frontier cotangents.
    # The conditional overlay's planned rows retain the base/active choice
    # for a mixed parameter block, in compact storage owned by this call.
    plan = _conditional_cell_plan(_compact_partition_plan(parts.residual; whole_footprint=false))
    kernel = Base.invokelatest(prepare, plan; exemplars=args, on_error)
    planner = Base.invokelatest(ReactiveKernels.partition_plan_kernel, kernel)
    plans, _ = _partition_plans_each(labels; pool) do label
        selection = selections[label]
        Base.invokelatest(planner, exemplar, exemplar[selection],
            _compact_cell_slots(layout.total, selection), label, nothing, cached...)
    end
    ad = _partition_prepare_ad(labels) do label
        selection = selections[label]
        label_args = (exemplar, exemplar[selection],
            _compact_cell_slots(layout.total, selection), label, plans[label], cached...)
        label_kernel = typeof(label) === typeof(first(labels)) ? kernel :
            Base.invokelatest(prepare, plan; exemplars=label_args, on_error)
        Base.invokelatest(prepare_ad, label_kernel, backend, label_args...; active=:_ppl_cell_active)
    end
    _PartitionLocal(ad, selections, selected, slots, active, zeros(length(active)), plans)
end

function _prepare_shared_partition_sampler(kernel, parts, layout, names, by, labels,
        exemplar, footprints, local_footprints, coordinate_labels, backend, compact, on_error)
    initial = _prepare_value_prefix(parts, layout, coordinate_labels, exemplar, on_error)
    cached = initial.values
    seed = _partition_frontier_seed(map(_partition_seed, cached))
    prefix_ad = Base.invokelatest(prepare_ad_pullback, initial.kernel, backend, seed,
        exemplar, initial.point, initial.slots; active = :_ppl_cell_active)

    selections = compact ? _partition_selections(footprints) : Dict{Any,Vector{Int}}()
    selected = compact ? copy(selections[first(labels)]) : Int[]
    slots = compact ? _compact_cell_slots(layout.total, selected) : Int32[]
    active = exemplar[selected]
    args = compact ? (exemplar, active, slots, first(labels), nothing, cached...) :
                     (exemplar, first(labels), nothing, cached...)
    residual_plan = compact ? _compact_partition_plan(parts.residual) : parts.residual
    residual = Base.invokelatest(prepare, residual_plan; exemplars = args, on_error)
    planner = Base.invokelatest(ReactiveKernels.partition_plan_kernel, residual)
    pool = ReactiveKernels._PartitionPlanPool()
    plans, _ = _partition_plans_each(labels; pool) do label
        label_args = compact ? (exemplar, exemplar[selections[label]],
            _compact_cell_slots(layout.total, selections[label]), label, nothing, cached...) :
            (exemplar, label, nothing, cached...)
        Base.invokelatest(planner, label_args...)
    end
    selector = (compact ? :_ppl_cell_active : :unconstrained,
                (v.name for v in parts.frontier)...)
    ad = _partition_prepare_ad(labels) do label
        label_args = compact ? (exemplar, exemplar[selections[label]],
            _compact_cell_slots(layout.total, selections[label]), label, plans[label], cached...) :
            (exemplar, label, plans[label], cached...)
        # Exemplar preparation also specializes the kernel's call boundary.
        # Keep that boundary consistent with each AD context signature.
        label_kernel = typeof(label) === typeof(first(labels)) ? residual :
            Base.invokelatest(prepare, residual_plan; exemplars = label_args, on_error)
        Base.invokelatest(prepare_ad, label_kernel, backend, label_args...; active = selector)
    end
    local_state = _prepare_partition_local(parts, layout, labels, exemplar,
        local_footprints, coordinate_labels, cached, backend, on_error; pool)
    cache = _PartitionPrefix(initial.kernel, prefix_ad, initial.positions, initial.point,
        initial.slots, cached, local_state, true)
    PartitionSampler(kernel, ad, layout, names, by, labels, exemplar, footprints,
        local_footprints, selections, selected, slots, active, zeros(length(active)), plans, cache,
        backend, selector, nothing, NaN)
end

function _refresh_partition_prefix!(cache::_PartitionPrefix, u, kernel = cache.kernel)
    changed = !cache.valid || any(eachindex(cache.positions)) do i
        !isequal(cache.point[i], u[cache.positions[i]])
    end
    changed || return cache.values
    # A failed evaluation must not leave an old value marked valid for a new
    # point. A later retry at that point recomputes the prefix.
    cache.valid = false
    for (i, position) in enumerate(cache.positions)
        cache.point[i] = u[position]
    end
    cache.values = map(_partition_cache_value, _partition_frontier_values(kernel,
        kernel(u, cache.point, cache.slots)))
    cache.valid = true
    cache.values
end

function _shared_partition_gradient!(s::PartitionSampler, g, u, label, shared)
    cache = s.prefix
    cached = _refresh_partition_prefix!(cache, u)
    shared || return _local_partition_gradient!(s, g, u, label, cache.local_state, cached)
    plan = _partition_plan_argument_of(s, label)
    ad = _partition_ad(s.ad, label)
    if _compact(s)
        selection = s.selections[label]
        _select_partition!(s, selection)
        for (i, position) in enumerate(selection)
            s.active[i] = u[position]
        end
        return _shared_partition_evaluate!(s, g, u, label, shared,
            ad, u, s.active, s.slots, label, plan, cached...)
    end
    _shared_partition_evaluate!(s, g, u, label, shared, ad, u, label, plan, cached...)
end

function _local_partition_gradient!(s, g, u, label, state::_PartitionLocal, cached::Tuple)
    selection = state.selections[label]
    _select_partition!(state, selection)
    for (i, position) in enumerate(selection)
        state.active[i] = u[position]
    end
    value, _ = ad_value_and_gradient!(_partition_ad(state.ad, label), state.gradient,
        u, state.active, state.slots, label,
        _partition_plan_argument(state.ad, state.plans, label), cached...)
    footprint = _partition_gradient_footprint(s, label, false)
    _compact(s) || fill!(g, 0)
    for (i, position) in enumerate(footprint)
        g[_compact(s) ? i : position] = state.gradient[state.slots[position]]
    end
    value
end

# Keep each call's argument tuple length concrete, and specialize together on
# its plan, frontier and AD operator even when label types differ.
function _shared_partition_evaluate!(s, g, u, label, shared,
        ad, args::Vararg{Any,N}) where {N}
    value, derivatives = ad_value_and_gradient(ad, args...)
    direct = first(derivatives)
    if shared
        cache = s.prefix
        seed = _partition_frontier_seed(Base.tail(derivatives))
        propagated = ad_pullback(cache.ad, seed, u, cache.point, cache.slots)
        for (i, position) in enumerate(cache.positions)
            slot = _compact(s) ? s.slots[position] : position
            iszero(slot) || (direct[slot] += propagated[i])
        end
    end
    footprint = _partition_gradient_footprint(s, label, shared)
    if _compact(s)
        for (i, position) in enumerate(footprint)
            g[i] = direct[s.slots[position]]
        end
    elseif shared
        copyto!(g, direct)
    else
        fill!(g, 0)
        for position in footprint
            g[position] = direct[position]
        end
    end
    value
end

# The plan of `label` for the sampler's differentiated kernel.
_partition_plan_of(s::PartitionSampler, label) =
    get(() -> _partition_no_label(s, label), s.plans, label)
# The plan argument of `label`'s differentiated call (`_partition_plan_argument`).
_partition_plan_argument_of(s::PartitionSampler, label) =
    (haskey(s.plans, label) || _partition_no_label(s, label);
     _partition_plan_argument(s.ad, s.plans, label))
@noinline _partition_no_label(s::PartitionSampler, label) =
    throw(ContractValidationError("[query] no partition has the label $(repr(label)); " *
        "the labels are $(join(repr.(s.labels), ", "))"))

# Point the slot map at `selection` when it differs from the one in force.
function _select_partition!(s::Union{PartitionSampler,_PartitionLocal}, selection::Vector{Int})
    _same_selection(s.selected, selection) && return nothing
    for position in s.selected
        s.slots[position] = 0
    end
    copyto!(resize!(s.selected, length(selection)), selection)
    for (slot, position) in enumerate(s.selected)
        s.slots[position] = slot
    end
    nothing
end
