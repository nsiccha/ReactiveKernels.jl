include("evidence.jl")

# Program generator: StructuralPlan → self-contained `@kernel` program.
#
# Emission order per program: layout transforms (unconstrained →
# constrained) → scalar + derived assignments in topo order → preprocessing
# recipes (data-only, folded by `bound=`) → linear predictors →
# per-response plate likelihoods over distribution-kernel endpoints → prior
# terms → canonical `prior`/`likelihood`/`log_jacobian`/`posterior` nodes.
# Recipes sit after assignments because design/offset blocks may reference
# derived-column locals; folding is input-driven, so position changes
# nothing for data-only recipes. Plates compile to allocation-free loops
# with shared work hoisted; constraining stays hand-rolled (no bijectors).
# The `@kernel` def is evaluated in the dedicated `PPLGeneratedModels` scope
# without binding a name there.


"""
    KernelBuildCache()

Own the reusable instructions for `build_kernel(bound; cache)`. A package can
keep this handle in its workload image and use it again after loading. Each
call assigns the current layout and returns an independently editable graph.
Assembly can include the package's distribution and parameter-transform endpoints.
Direct positional calls over distinct named ports splice the supplied child
or bind the named Julia function on each build. A Julia function's call may
also pass numbers, such as `c = f(45.9)`: the number is part of the program,
so a build over another number gets instructions of its own. A child kernel with computed
arguments, including one inside a plate, is described by its ports alone, so
each build splices the current child without expanding the program again.
Each plate's cell is prepared once and reused by later builds while the
child kernels it calls are unchanged; each build still edits its own copy.
For a child in a lazy branch and other nested calls, each build expands the
current program and supplies its operands to reusable assembly instructions.
A library kernel that the program inlines, such as the normalizer of a
truncated prior, is reused while its binding and graph revision are unchanged.
Quoted arrays and callables
with mutable captures use ordinary construction. The handle holds the last eligible
assembly program. A consumer can release or evict it by dropping the handle.

Samplers on builds assembled from the same program with the same Julia
functions and child kernels share one preparation: the first
[`prepare_sampler`](@ref) assembles a private copy of that program, and later
samplers reuse its prepared density and gradient for their own data, as on a
retained model. The handle keeps that copy and the functions it calls for the
most recent such program. A build whose graph has been edited prepares its
own.
"""
mutable struct KernelBuildCache
    const lock::ReentrantLock
    entry::Union{Nothing,NamedTuple}
    # The private build samplers of `entry`'s replays prepare on
    # (`_replayed_sampler_spec`), or `nothing` before the first.
    shared::Any
end
KernelBuildCache() = KernelBuildCache(ReentrantLock(), nothing, nothing)

"""
    build_kernel(plan; cache=nothing) -> (; spec, layout, program)

Validate, assign layout, emit, and evaluate a self-contained `@kernel`
program for `plan`. `spec` is the `KernelSpec` (callable after `prepare`
with `have=(:unconstrained, data…)`); `layout` is its
[`LayoutTable`](@ref) (R10 read API for the sampler side). `program` is the
generated program the graph evaluates: [`prepare_query`](@ref) accepts any
bound plan that generates the same program, with other row counts and data
values or an equivalent lowering in another gensym-created isolation module,
and refuses one that generates another.

Repeated bindings of a retained `@rkppl` model can reuse the construction
of its most recent eligible program. Each build has fresh public ports and
an independently editable graph. Samplers on those builds can reuse the
model's preparation until their graph is edited. A program with a quoted
data array or a caller-owned function constructs its graph from those
inputs on every build.

Fresh models can share the lowered instructions for building a graph.
Each call supplies its own recipe sources, helper bindings and data.
Samplers on unedited builds from one [`KernelBuildCache`](@ref) that call the
same functions share their preparation, as on a retained model.
Concurrent tasks can call `build_kernel` independently.

The returned spec closes over build-time
eval'd code. Construction resolves module bindings in a package-owned
latest-world scope, including just-evaluated kernels; subsequent execution
uses its own boundary: `prepare` it and call it through [`prepare_query`](@ref) /
[`prepare_sampler`](@ref) (which carry the `Base.invokelatest` world-age
barrier) or wrap those calls in `Base.invokelatest` yourself.
"""
build_kernel(plan::StructuralPlan; cache::Union{KernelBuildCache,Nothing}=nothing) =
    _with_build_structural_cache() do
        Base.invokelatest(_build_kernel_latest, plan, cache)
    end

# A bound plan is a finished binding, so its structural analyses are computed
# once here too, and the ones `bind_data` computed for this plan are reused
# (`_with_build_structural_cache`). The plan is validated once: `_kernel_expr`
# emits the plan this function has just validated.
function _build_kernel_latest(plan::StructuralPlan, cache=nothing)
    validate_plan(plan)
    isbound(plan) || throw(ContractValidationError(
        "[generator] build_kernel requires a bound plan (bind_data first)"))
    layout = assign_layout(plan)
    def = _kernel_expr(plan, layout; validated = true)
    program = _program_identity(def)
    # This build generated `program` from `plan`, so the first query of the
    # build need not generate it again to check it (`_check_built_program`).
    _record_checked_program!(plan, program)
    if cache !== nothing
        spec, replay = _cached_build_spec(cache, def)
        _register_packed_check!(spec, layout)
        replay === nothing || _record_replayed_build!(cache, replay, spec, layout)
        return (; spec, layout, program)
    end
    owner = _structural_cache(plan).model_builds
    # A package-image workload prepares its example in that image's evaluation
    # module. Keep the example graph out of the model's runtime lookup.
    spec = owner isa _ModelBuilds && ReactiveKernels._image_target_module() === nothing ?
        _model_build_spec(owner, def, layout) :
        _fresh_build_spec(def, layout)
    return (; spec, layout, program)
end

_fresh_build_spec(def, layout) = _register_packed_check!(_eval_kernel_def(def), layout)

# The program must consist of package code and scalar literals. In particular,
# a missingness mask, a caller's global or a captured callable gets an ordinary
# fresh build. The raw definition retains the lexical identities that the
# public program summary normalizes for comparison across lowerings.
_build_module(m) =
    m in (Core, Base, ReactiveKernels, (@__MODULE__), PPLGeneratedModels, DistributionKernelSources)
_build_literal(x) = false
_build_literal(x::Union{LineNumberNode,String,Nothing}) = true
_build_literal(x::Number) = isprimitivetype(typeof(x)) || x isa Bool
_build_literal(x::Module) = _build_module(x)
_build_literal(x::Union{DataType,UnionAll}) = _build_module(parentmodule(x))
# A real scalar input admits its value type or the matching absence marker
# (`_data_arg`). Every member type and parameter must be package-owned.
_build_literal(x::Union) = _build_type(x)

_build_binding(globals, ref::GlobalRef) =
    _build_binding(globals, ref, ref.mod, ref.name, _build_literal) ||
    _build_library_function!(globals, ref)

# A model's module reaches library functions through its imports: lowered in
# `M`, `size(X, 2)` calls `M.size`, and with `using LogExpFunctions`,
# `softmax(z)` calls `M.softmax`. Such a constant is the library's singleton
# function, bound under its own name in its defining module, so its code is as
# stable as a package name's. Each hit compares the recorded binding
# (`_model_build_spec`): a module that rebinds the name gets a fresh build. The
# author's own functions, captured values and unbound names still do too.
function _build_library_function!(globals, ref::GlobalRef)
    binding = ReactiveKernels._global_value(ref.mod, ref.name)
    binding === nothing && return false
    ReactiveKernels._global_isconst(ref.mod, ref.name) || return false
    f = something(binding)
    f isa Function && Base.issingletontype(typeof(f)) || return false
    home = parentmodule(typeof(f))
    _stage_module(home) && ReactiveKernels._global_value(home, nameof(f)) === binding ||
        return false
    globals[ref] = binding
    return true
end

function _build_binding(globals, key, mod, name, literal, library_module=_build_module)
    haskey(globals, key) && return true
    library_module(mod) || return false
    # Local ports/variables need no global binding. Record that absence too:
    # a subsequent build resolves the same syntax in its current world.
    binding = ReactiveKernels._global_value(mod, name)
    if binding !== nothing
        ReactiveKernels._global_isconst(mod, name) || return false
        value = something(binding)
        safe = if value isa Function
            library_module(parentmodule(typeof(value))) &&
                (Base.issingletontype(typeof(value)) || value isa ReactiveKernels.DerivativeRule)
        else
            # Distribution objects reconstruct their endpoints from frozen snapshots.
            value isa Union{KernelObjectSpec,ReactiveKernels._KernelObjectSkeleton} ||
                literal(value)
        end
        safe || return false
    end
    globals[key] = binding
    return true
end

_build_source!(globals, x) = _build_literal(x)
_build_source!(globals, x::GlobalRef) = _build_binding(globals, x)
_build_source!(globals, x::Symbol) = _build_binding(globals, GlobalRef(PPLGeneratedModels, x))
_build_source!(globals, x::QuoteNode) = _build_source!(globals, x.value)
_build_source!(globals, x::Expr) = all(a -> _build_source!(globals, a), x.args)

# A native call's operand is a named port or a number the template retains, as
# BRM's `x_loc = constant(...)` helpers receive their fitted value. The
# template compares the number on every hit.
_build_native_operand(x::Symbol) = true
_build_native_operand(x::Number) = _stage_literal(x)
_build_native_operand(x) = false

# The call a replay builds the native operation from: one name per port, so a
# number reaches the callable through its own port and the operation stays the
# bare callable.
_build_native_ports(rhs) = Expr(:call, first(rhs.args),
    (a isa Symbol ? a : Symbol("##operand#", i) for (i, a) in enumerate(rhs.args[2:end]))...)

# Slot complete direct calls over named ports before checking the template.
# More involved calls need their current operands during expansion.
function _build_call(rhs, index; nested=false)
    Meta.isexpr(rhs, :call) && length(rhs.args) >= 2 || return nothing
    ref = first(rhs.args)
    ref isa GlobalRef && !_build_module(ref.mod) && isdefined(ref.mod, ref.name) || return nothing
    args = rhs.args[2:end]
    f = getglobal(ref.mod, ref.name)
    if f isa KernelSpec
        any(x -> x isa Expr && x.head in (:kw, :parameters, :...), args) && return nothing
        f.call_signature isa ReactiveKernels._KernelEndpointCallSignature && return nothing
        ReactiveKernels._kernel_inline_signature_supported(f.call_signature) || return nothing
        ins, outs = Tuple(ReactiveKernels.valtype(v) for v in inputs(f)), Tuple(ReactiveKernels.valtype(v) for v in outputs(f))
        length(ins) == length(args) && all(_build_type, ins) && all(_build_type, outs) ||
            return nothing
        call = rhs
    elseif !nested && all(_build_native_operand, args) &&
            allunique(Iterators.filter(x -> x isa Symbol, args)) &&
            f isa Function && isconst(ref.mod, ref.name) &&
            (Base.issingletontype(typeof(f)) ||
             ReactiveKernels._native_generated_function(f) isa ReactiveKernels.RuntimeGeneratedFunction)
        ins, outs = ntuple(_ -> Any, length(args)), (Any,)
        call = _build_native_ports(rhs)
    else
        return nothing
    end
    (; slot=ReactiveKernels._KernelBuildCall(index, ref.name, ins, outs), f, call)
end

# A parameterized package type can itself hold a private type or a value.
function _build_type(T)
    T === Union{} && return true
    T isa UnionAll && return _build_type(T.var) && _build_type(T.body)
    T isa TypeVar && return _build_type(T.lb) && _build_type(T.ub)
    T isa Union && return _build_type(T.a) && _build_type(T.b)
    T isa DataType && _build_module(parentmodule(T)) || return false
    all(p -> p isa Symbol || p isa Int || _build_type(p), T.parameters)
end

function _build_call_template(x, calls; nested=true)
    x isa Expr || return x
    x.head in (:quote, :inert) && return x
    call = _build_call(x, length(calls)+1; nested)
    if call !== nothing
        push!(calls, (call.call, call.f))
        return Expr(:call, ReactiveKernels._build_call_expr(call.slot),
                    Any[_build_call_template(a, calls) for a in x.args[2:end]]...)
    end
    Expr(x.head, Any[_build_call_template(a, calls) for a in x.args]...)
end

function _build_template(def)
    body = def.args[2]
    statements = Any[]
    calls = Tuple{Expr,Any}[]
    for stmt in body.args
        if Meta.isexpr(stmt, :(=), 2)
            stmt = Expr(:(=), stmt.args[1], _build_call_template(stmt.args[2], calls; nested=false))
        end
        push!(statements, stmt)
    end
    template = Expr(:(=), def.args[1], Expr(:block, statements...))
    # A nested call can refer to e.g. Base.transpose through the author's
    # module. Keep its defining binding in the template. Direct calls above
    # still supply their actual source and operation at replay.
    ReactiveKernels._canonical_globals(template), calls
end

# Only package code, safe literal types and generated boundary descriptions
# may reach the stored constructor. Check the source before expanding it.
_stage_literal(x) = _build_literal(x)
_stage_literal(x::Number) = _build_literal(x) && _build_type(typeof(x))
_stage_literal(T::Type) = _build_type(T) || _stage_named_type(T)

function _stage_named_type(T)
    T isa DataType || return false
    wrapper = T.name.wrapper
    _lowering_binding(wrapper) === nothing && return false
    all(p -> p isa Symbol || p isa Int || (p isa Type && _stage_literal(p)), T.parameters)
end

_stage_module(m) = _build_module(m) || m === LogExpFunctions

struct _StagedKernel
    binding::Some
    revision::Any
end

# A hit requires each retained binding unchanged, and each kernel unedited.
_staged_binding_current(key, recorded) = ReactiveKernels._global_value(key...) === recorded
_staged_binding_current(key, recorded::_StagedKernel) =
    ReactiveKernels._global_value(key...) === recorded.binding &&
    kernel_revision(something(recorded.binding)) == recorded.revision

# A GlobalRef to a name with no binding can contain a Julia Core.Binding
# allocated in a closed package during the workload. Julia cannot serialize
# that binding. Store the lookup, including an absent name, by module and name.
function _stage_global!(globals, mod, name)
    key = (mod, name)
    haskey(globals, key) && return true
    binding = ReactiveKernels._global_value(mod, name)
    if binding !== nothing && something(binding) isa ReactiveKernels.ScalarDerivativeRule
        # A library defines its scalar rules as constants, e.g. the log-gamma
        # in an LKJ normalizing constant. Retain only such a library binding.
        _stage_module(mod) && ReactiveKernels._global_isconst(mod, name) &&
            any(m -> ReactiveKernels._global_value(m, name) === binding,
                (ReactiveKernels, DistributionKernelSources)) || return false
        globals[key] = binding
        return true
    end
    if binding !== nothing && something(binding) isa KernelSpec
        # A library kernel the expansion inlines, e.g. the normalizer of a
        # truncated law, is code. `@kernel` binds it non-const and its graph is
        # editable, so each hit compares both the binding and the revision the
        # staged instructions were expanded from.
        _stage_module(mod) &&
            any(m -> ReactiveKernels._global_value(m, name) === binding,
                (ReactiveKernels, @__MODULE__, DistributionKernelSources)) || return false
        globals[key] = _StagedKernel(binding, kernel_revision(something(binding)))
        return true
    end
    if !_stage_module(mod)
        # A named singleton can also be imported from another package. Its
        # defining code is stable. Generated namespaces and closures still
        # supply their operations through the build's call slots.
        _lowering_named_module(mod) || return false
        binding === nothing && return false
        value = something(binding)
        value isa Function && _lowering_binding(value) !== nothing &&
            ReactiveKernels._global_isconst(mod, name) || return false
        globals[key] = binding
        return true
    end
    _build_binding(globals, key, mod, name, _stage_literal, _stage_module) || return false
    binding === nothing && return true
    value = something(binding)
    # Callers can add bindings to the evaluation module. Match the object
    # against its library binding before retaining its endpoint templates.
    if value isa Union{KernelObjectSpec,ReactiveKernels._KernelObjectSkeleton}
        return ReactiveKernels._global_value(DistributionKernelSources, name) === binding ||
            ReactiveKernels._global_value(@__MODULE__, name) === binding
    elseif value isa ReactiveKernels.DerivativeRule
        return ReactiveKernels._global_value(ReactiveKernels, name) === binding
    end
    true
end
_stage_source!(globals, ref::GlobalRef) = _stage_global!(globals, ref.mod, ref.name)
_stage_source!(globals, x::Symbol) = _stage_global!(globals, PPLGeneratedModels, x)
_stage_source!(globals, x) = _stage_literal(x)
_stage_source!(globals, x::Union{DataType,UnionAll}) = _stage_literal(x)
_stage_source!(globals, x::QuoteNode) = _stage_source!(globals, x.value)
_stage_source!(globals, x::Expr) = all(a -> _stage_source!(globals, a), x.args)
_stage_source!(globals, x::ReactiveKernels._KernelBuildCall) =
    all(_build_type, x.inputs) && all(_build_type, x.outputs)

# These inputs can participate when supplied anew on every build. A type
# annotation or nested child may belong to the caller's package. Neither its
# binding nor the parts of its graph spliced into a plate may enter the cache.
_current_build_source!(globals, x) = _stage_source!(globals, x)
_current_build_source!(globals, x::Type) = true
_current_build_source!(globals, x::QuoteNode) = _current_build_source!(globals, x.value)
_current_build_source!(globals, x::Expr) = all(a -> _current_build_source!(globals, a), x.args)
_current_build_source!(globals, name::Symbol) = _current_build_source!(globals, GlobalRef(PPLGeneratedModels, name))
function _current_build_source!(globals, ref::GlobalRef)
    _stage_source!(globals, ref) && return true
    binding = ReactiveKernels._global_value(ref.mod, ref.name)
    binding === nothing && return false
    value = something(binding)
    value isa Union{KernelSpec,ReactiveKernels.DerivativeRule,ReactiveKernels.ScalarDerivativeRule} ||
        (value isa Function && Base.issingletontype(typeof(value)) &&
         ReactiveKernels._global_isconst(ref.mod, ref.name))
end

function _build_with_current_operands(cache, def, template)
    mod = PPLGeneratedModels
    _current_build_source!(Dict{Tuple{Module,Symbol},Any}(), template) || return _eval_kernel_def(def)
    local constructor, operands
    try
        form, operands = ReactiveKernels._current_build_form(mod, def)
        constructor = lock(cache.lock) do
            entry = cache.entry
            if entry !== nothing && haskey(entry, :form) && _same_program(entry.form, form)
                return entry.constructor
            end
            steps, local_count = ReactiveKernels._build_steps(mod, form)
            unstaged = entry !== nothing && haskey(entry, :unstaged) ? entry.unstaged : nothing
            cache.entry = (; form, constructor=(; steps, local_count), unstaged)
            cache.entry.constructor
        end
    catch err
        err isa ReactiveKernels._UnsupportedConstructor || rethrow()
        return _eval_kernel_def(def)
    end
    ReactiveKernels._run_build_steps(constructor.steps, constructor.local_count, operands)
end

function _cached_build_spec(cache, def)
    template, calls = _build_template(def)
    entry = lock(cache.lock) do
        entry = cache.entry
        if entry !== nothing && haskey(entry, :definition) && _same_program(entry.definition, template) &&
                all(p -> _staged_binding_current(p.first, p.second), entry.globals)
            return entry
        end
        # Expansion refuses e.g. a child in a lazy branch, which the splicer
        # cannot reach. It refuses the same template again: expand it once.
        entry !== nothing && haskey(entry, :unstaged) && entry.unstaged !== nothing &&
            _same_program(entry.unstaged, template) && return nothing
        globals = Dict{Tuple{Module,Symbol},Any}()
        _stage_source!(globals, template) || return nothing
        constructor = try
            ReactiveKernels._stage_build(PPLGeneratedModels, template, length(calls))
        catch err
            err isa ReactiveKernels._UnsupportedConstructor || rethrow()
            cache.entry = (; unstaged=ReactiveKernels._deepcopy_code(template, IdDict()))
            return nothing
        end
        cache.entry = (; definition=ReactiveKernels._deepcopy_code(template, IdDict()), globals, constructor)
    end
    entry === nothing && return _build_with_current_operands(cache, def, template), nothing
    try
        ReactiveKernels._replay_build(entry.constructor, PPLGeneratedModels, calls),
            _BuildReplay(entry, calls, Any[_call_revision(f) for (_, f) in calls])
    catch err
        err isa ReactiveKernels._UnsupportedConstructor || rethrow()
        _eval_kernel_def(def), nothing
    end
end

# A replay of a cache entry's constructor: the entry, the calls it spliced and
# the revision of each child kernel among them when it did. Two replays of one
# entry with the same calls, unedited children and the same packed check
# assemble the same graph.
struct _BuildReplay
    entry::NamedTuple
    calls::Vector{Tuple{Expr,Any}}
    revisions::Vector{Any}
end
_call_revision(f) = f isa KernelSpec ? kernel_revision(f) : nothing
_same_replay(a::_BuildReplay, b::_BuildReplay) = a.entry === b.entry &&
    length(a.calls) == length(b.calls) &&
    all(((x, y),) -> x[1] == y[1] && x[2] === y[2], zip(a.calls, b.calls)) &&
    a.revisions == b.revisions

# The private build the samplers of a cache's replays prepare on, and the
# graph version it had when it was assembled (its packed check included).
struct _SharedReplay
    replay::_BuildReplay
    packed_total::Union{Int,Symbol}
    spec::KernelSpec
    version::Int
end

# A public build of a cache, as it was returned.
struct _ReplayedBuild
    cache::KernelBuildCache
    replay::_BuildReplay
    packed_total::Union{Int,Symbol}
    version::Int
    ports::Dict{Symbol,Value}
end

# Public builds by graph: `objectid(graph) => [(weak graph, record)]`. A
# public graph alone keeps its record; a collected one is swept now and then.
const _REPLAYED_BUILDS = Dict{UInt,Vector{Tuple{WeakRef,_ReplayedBuild}}}()
const _REPLAYED_BUILDS_LOCK = ReentrantLock()
const _REPLAYED_BUILDS_ADDED = Ref(0)

function _record_replayed_build!(cache, replay::_BuildReplay, spec::KernelSpec, layout)
    # A package-image workload keeps its handle in that image: as for a model
    # owner, its example graphs stay out of the runtime lookup.
    ReactiveKernels._image_target_module() === nothing || return nothing
    record = _ReplayedBuild(cache, replay, layout.packed_total, spec.graph.version,
        copy(spec.ports))
    graph = spec.graph
    lock(_REPLAYED_BUILDS_LOCK) do
        push!(get!(Vector{Tuple{WeakRef,_ReplayedBuild}}, _REPLAYED_BUILDS, objectid(graph)),
            (WeakRef(graph), record))
        if (_REPLAYED_BUILDS_ADDED[] += 1) % 256 == 0
            for (k, b) in _REPLAYED_BUILDS
                filter!(e -> e[1].value !== nothing, b)
                isempty(b) && delete!(_REPLAYED_BUILDS, k)
            end
        end
    end
    nothing
end

function _replayed_build(graph::Graph)
    lock(_REPLAYED_BUILDS_LOCK) do
        for (ref, record) in get(_REPLAYED_BUILDS, objectid(graph), ())
            ref.value === graph && return record
        end
        nothing
    end
end

# The private build a sampler of the unedited public build `spec` prepares
# on: the cache's, when it was replayed from the same entry with the same calls
# and children, or a new one replayed from the record when the cache still
# holds that entry with its bindings, and the children are unedited since.
function _replayed_sampler_spec(spec::KernelSpec)
    ReactiveKernels._image_target_module() === nothing || return nothing
    record = _replayed_build(spec.graph)
    record === nothing && return nothing
    record.version == spec.graph.version && record.ports == spec.ports || return nothing
    cache = record.cache
    lock(cache.lock) do
        shared = cache.shared
        shared isa _SharedReplay && shared.packed_total === record.packed_total &&
            shared.spec.graph.version == shared.version &&
            _same_replay(shared.replay, record.replay) && return shared.spec
        entry = record.replay.entry
        cache.entry === entry &&
            all(p -> _staged_binding_current(p.first, p.second), entry.globals) &&
            Any[_call_revision(f) for (_, f) in record.replay.calls] == record.replay.revisions ||
            return nothing
        # Replaying resolves the program's calls in the model's module, whose
        # bindings (a caller's helper function) can be newer than a caller that
        # defines a model and prepares it in one function. `build_kernel`
        # replays behind the same barrier (`_build_kernel_latest`).
        private = try
            Base.invokelatest(ReactiveKernels._replay_build, entry.constructor,
                PPLGeneratedModels, record.replay.calls)::KernelSpec
        catch err
            err isa ReactiveKernels._UnsupportedConstructor || rethrow()
            return nothing
        end
        _register_packed_check!(private, record.packed_total)
        cache.shared = _SharedReplay(record.replay, record.packed_total, private,
            private.graph.version)
        private
    end
end

function _model_build_spec(owner::_ModelBuilds, def, layout)
    lock(owner.lock) do
        entry = owner.entry
        if !(entry !== nothing && entry.spec.graph.version == entry.version &&
             entry.packed_total === layout.packed_total && _same_program(entry.definition, def) &&
             all(p -> ReactiveKernels._global_value(p.first.mod, p.first.name) === p.second,
                 entry.globals))
            globals = Dict{GlobalRef,Any}()
            _build_source!(globals, def) || return _fresh_build_spec(def, layout)
            spec = _fresh_build_spec(def, layout)
            definition = ReactiveKernels._deepcopy_code(def, IdDict())
            entry = _ModelBuildEntry(definition, globals, layout.packed_total, spec, spec.graph.version,
                WeakKeyDict{Graph,Tuple{Int,Dict{Symbol,Value}}}())
            owner.entry = entry
        end
        # rename allocates independent port identities and excludes preparations.
        # Copy the nested recipe bodies too, so edits to a public graph are local.
        spec = deepcopy(ReactiveKernels.rename(entry.spec))
        entry.public_graphs[spec.graph] = (spec.graph.version, copy(spec.ports))
        spec
    end
end

# Only a symbolic boundary, the sampler's or a named query's (`_query_build`),
# can use the owner's preparation. Direct graph queries keep the value
# identities of their public build. A graph edit
# (e.g. input_check!) must always prepare the caller's own graph. A build
# replayed from a `KernelBuildCache` shares the cache's private build instead.
function _sampler_build(built, plan)
    _has_spec(built) || return built
    shared = _owner_sampler_spec(_structural_cache(plan).model_builds, built.spec)
    shared === nothing && (shared = _replayed_sampler_spec(built.spec))
    shared === nothing ? built : merge(built, (; spec = shared))
end
_has_spec(built) = built isa NamedTuple && haskey(built, :spec) && built.spec isa KernelSpec

# A query of a preset or of authored values reaches a build only through its
# ports' names and returns values, as the sampler does. On an unedited build of
# the model's owner, or one replayed from a `KernelBuildCache`, it prepares on
# that private build too, so each binding rebinds the preparation an earlier
# one made there. A query with runtime `inputs` keeps the caller's build: it
# derives ports of its own from it.
function _query_build(built, plan, inputs)
    _has_spec(built) && inputs isa Tuple && isempty(inputs) || return built
    shared = _owner_sampler_spec(_structural_cache(plan).model_builds, built.spec)
    shared === nothing && (shared = _replayed_sampler_spec(built.spec))
    shared === nothing ? built : merge(built, (; spec = shared))
end

_owner_sampler_spec(owner, spec) = nothing
function _owner_sampler_spec(owner::_ModelBuilds, spec::KernelSpec)
    lock(owner.lock) do
        entry = owner.entry
        entry isa _ModelBuildEntry && entry.spec.graph.version == entry.version || return nothing
        stamp = get(entry.public_graphs, spec.graph, nothing)
        stamp === nothing && return nothing
        version, ports = stamp
        version == spec.graph.version && ports == spec.ports || return nothing
        entry.spec
    end
end

"""
    kernel_expr(plan, layout; name=:ppl_model) -> Expr

The `@kernel` definition expression (`Expr(:(=), signature, body)`).
Pure (no eval): the generator tests inspect and evaluate it. `plan` may also
be a binding with nothing left to observe (`model(; x)`), read as
`bind_data(binding)`, exactly as [`build_kernel`](@ref) reads it.
"""
kernel_expr(plan::StructuralPlan, layout::LayoutTable; name::Symbol = :ppl_model) =
    _kernel_expr(plan, layout; name)

# `validated`: the caller has run `validate_plan(plan)` on this plan.
function _kernel_expr(plan::StructuralPlan, layout::LayoutTable; name::Symbol = :ppl_model,
        validated::Bool = false)
    def = ReactiveKernels._within_kernel_names(name) do
        Base.invokelatest(_kernel_expr_latest, plan, layout; name, validated)
    end
    # The finishing passes read the model's bindings too (the callee of a
    # call they type): behind the same barrier.
    return Base.invokelatest(_finished_kernel_expr, plan, def)::Expr
end

function _finished_kernel_expr(plan::StructuralPlan, def::Expr)
    def = _finish_kernel_expr(plan, def)
    return isempty(plan.marginalized_integers) ? def : _integer_marginal_program(plan, def)
end

function _finish_kernel_expr(plan, def)
    def = _elide_named_location_aliases(plan, def)
    def = _pointwise_arithmetic_plates(plan, def)
    _name_plate_cells(def, _location_value_aliases(plan, def))
end

function _kernel_expr_latest(plan::StructuralPlan, layout::LayoutTable;
        name::Symbol = :ppl_model, density_sites = nothing, validated::Bool = false)
    validated || validate_plan(plan)
    isbound(plan) || throw(ContractValidationError(
        "[generator] kernel_expr requires a bound plan (bind_data first)"))
    stmts = Expr[]
    # Level gathers (`z[g]` over a `levels(h)` axis) read level-code
    # vectors; collect them from every expression before emitting.
    gathers = Set{Tuple{Symbol,Symbol,Int}}()
    assigns = _assignment_statements(plan; layout, gathers)
    free = _density_selection(plan, n -> n ∉ plan.conditioned)
    priors = _prior_statements(free, layout; gathers, context = plan, density_sites)
    transforms = Expr[layout.reads...]
    for e in layout.entries
        append!(transforms, transform_statements(e; path = get(layout.name_paths, e.name, (e.name,))))
    end
    coefs = _coef_reassembly_statements(plan, layout)
    conditioned = _conditioned_value_statements(plan)
    # A coefficient block that is a view of the packed point reads nothing an
    # assignment computes, so it goes ahead of the assignments. A
    # bound-statistics region starts after the producers of the live values it
    # reads; an assignment that only the authored rows need, such as the
    # `X * beta` beside an intercept, would otherwise stand in front of the
    # region and run on every call.
    affine = _affine_coefficient_statements(plan, layout)
    packed = map(_packed_view_statement, affine)
    values = Expr[affine[packed]..., assigns..., preprocessing_recipes(plan)...,
        _scan_reconstruction_statements(plan, layout)...,
        affine[.!packed]..., _predictor_statements(plan)...]
    likelihoods = _likelihood_statements(plan, layout; gathers,
        upstream = Expr[transforms..., coefs..., conditioned..., values...])
    append!(stmts, transforms)
    append!(stmts, coefs)
    append!(stmts, conditioned)
    append!(stmts, _array_level_index_statements(plan, gathers))
    append!(stmts, values)
    args = Expr[:(unconstrained::AbstractVector{Float64});
        [_data_arg(colname, col) for (colname, col) in _ordered_columns(plan)]]
    _has_integer_parameters(plan) && insert!(args, 2, :(_ppl_discrete::NamedTuple))
    append!(stmts, _named_value_statements(plan,
        Expr[args..., transforms..., coefs..., conditioned..., values...]))
    append!(stmts, likelihoods)
    append!(stmts, priors)
    append!(stmts, _log_jacobian_statements(plan, layout; density_sites))
    push!(stmts, :(posterior::Float64 = prior + likelihood + log_jacobian))
    push!(stmts, :(return posterior))
    sig = Expr(:call, name, args...)
    return Expr(:(=), sig, Expr(:block, stmts...))
end

# An authored alias the lowering absorbed into the value it names keeps its
# name (`plan.named_values`): a bare alias of that node. RK's canonical alias
# inherits the source's type. Repeating that type as a local declaration would
# instead ask Julia to convert the value, which need not be an identity for a
# user-owned type. `defined` holds the arguments and statements the aliases
# may read; it validates names without adding a conversion to an authored alias.
function _named_value_statements(plan::StructuralPlan, defined::Vector{Expr})
    isempty(plan.named_values) && return Expr[]
    names = Set{Symbol}()
    for ex in defined
        lhs = Meta.isexpr(ex, :(=), 2) ? ex.args[1] : ex
        Meta.isexpr(lhs, :(::), 2) && (lhs = lhs.args[1])
        lhs isa Symbol && push!(names, lhs)
    end
    out = Expr[]
    for (name, node) in plan.named_values
        name in names && throw(ContractValidationError(
            "[generator] authored name $name is already a graph value"))
        node in names || throw(ContractValidationError(
            "[generator] authored name $name reads $node, which no statement defines"))
        push!(out, :($name = $node))
        push!(names, name)
    end
    return out
end

# A generated definition with its private names (`gensym`s, which differ
# between lowerings) renamed in order of first appearance. References owned
# by a gensym-created lowering module get the same treatment: the module is an
# isolation namespace, not part of the emitted program. That holds for such a
# module held as a value or inside quoted data too: a caller-owned law's
# authored argument expressions are rebuilt as data, so a function of the
# model module they call is a `GlobalRef(module, name)` call whose module is
# read through its own binding. Other names in quoted data are data and keep
# their spelling. Stable named modules remain part of
# the identity. Compare the results with `_same_program`: Julia's Expr
# equality need not compare embedded array literals by value.
#
# A level axis's labels are not part of it. The program reads them from the
# binding (`_ppl_levels(h)`, `_ppl_unique(h)`, `_ppl_values(h)`;
# `_axis_labels_expr`), and everything sized by them reads their count, so a
# binding with other labels evaluates correctly on the same build. A path that
# still holds a label-derived literal differs here, and is refused.
function _program_identity(def)
    names = Dict{Symbol,Symbol}()
    modules = IdDict{Module,Symbol}()
    generated(m::Module) =
        get!(() -> Symbol("_rkppl_generated_module_", length(modules) + 1), modules, m)
    owner(x::Module) = Base.isgensym(nameof(x)) ? generated(x) : x
    owner(x::GlobalRef) = !Base.isgensym(nameof(x.mod)) ? x :
        x.name === nameof(x.mod) ? generated(x.mod) :
        Expr(:., generated(x.mod), QuoteNode(x.name))
    quoted(x::Union{Module,GlobalRef}) = owner(x)
    quoted(x::QuoteNode) = QuoteNode(quoted(x.value))
    quoted(x::Expr) = Expr(x.head, Any[quoted(a) for a in x.args]...)
    quoted(x) = x
    rename(x::Symbol) = Base.isgensym(x) ?
        get!(() -> Symbol("##", length(names) + 1), names, x) : x
    rename(x::Union{Module,GlobalRef}) = owner(x)
    rename(x::QuoteNode) = QuoteNode(quoted(x.value))
    rename(x::Expr) = Expr(x.head, Any[rename(a) for a in x.args]...)
    rename(x) = x
    return rename(def)
end

# Missing-observation guards contain freshly allocated quoted Bool arrays.
# On Julia 1.13, Expr/QuoteNode equality compares such literals by object
# identity. Their type, shape and contents determine this read-only program;
# allocation identity does not. Types still matter for dispatch, and symbols
# inside quoted data are not private bindings to rename.
_same_program(x, y) = typeof(x) === typeof(y) && isequal(x, y)
_same_program(x::QuoteNode, y::QuoteNode) = _same_program(x.value, y.value)
_same_program(x::Expr, y::Expr) = x.head === y.head &&
    length(x.args) == length(y.args) && all(_same_program(a, b) for (a, b) in zip(x.args, y.args))
_same_program(x::Array, y::Array) = typeof(x) === typeof(y) &&
    axes(x) == axes(y) && all(_same_program(a, b) for (a, b) in zip(x, y))

# The source surface admits ordinary dotted scalar math, but an opaque array
# assignment hides each producer from RK's plate-to-plate reduction fusion.
# OutputSignatures proves the ordinary scalar/vector operations and broadcast
# axes; PPL separately tracks sampled-value dependence. Every operand is read
# once. Other ranks, axes and callable leaves keep their authored expression.
const _POINTWISE_ARITHMETIC = Dict(Symbol(".+") => :+, Symbol(".-") => :-,
    Symbol(".*") => :*, Symbol("./") => :/, Symbol(".^") => :^)
# Julia's n-ary `+` and `*` fold from the left (`+(a, b, c)` is `(a + b) + c`),
# so a dotted sum or product of any number of operands (BRM's
# `.+(intercept, ranef, smooth)`) lowers to the same binary cell arithmetic.
const _POINTWISE_NARY = (Symbol(".+"), Symbol(".*"))

struct _PointwiseValue
    info::ReactiveKernels.OutputSignatures.ValueInfo
    live::Bool                        # reads a sampled value
end
const _OS = ReactiveKernels.OutputSignatures
const _POINTWISE_UNKNOWN = _PointwiseValue(_OS.ValueInfo(), false)

_pointwise_live(ex, values) = ex isa Symbol ?
    get(values, ex, _POINTWISE_UNKNOWN).live :
    ex isa Expr && any(a -> _pointwise_live(a, values), ex.args)
_pointwise_unknown(ex, values) = _PointwiseValue(_OS.ValueInfo(), _pointwise_live(ex, values))

_pointwise_vector(state::_PointwiseValue) = _OS.value_rank(state.info) === 1
function _pointwise_known(state::_PointwiseValue)
    _OS.value_rank(state.info) === 0 && return true
    _pointwise_vector(state) || return false
    ax = _OS.value_axes(state.info)
    return ax !== nothing && only(ax) isa Base.OneTo
end
# A matrix whose one-based axes are known: a column `A[:, k]` of it is a
# vector of known length that a cell may read in place.
function _pointwise_known_matrix(state::_PointwiseValue)
    _OS.value_rank(state.info) === 2 || return false
    ax = _OS.value_axes(state.info)
    return ax !== nothing && all(a -> a isa Base.OneTo, ax)
end

function _pointwise_call(ex, states, bound_names)
    info = ReactiveKernels._call_value_info(ex,
        _OS.ValueInfo[s.info for s in states], @__MODULE__, bound_names)
    return _PointwiseValue(info, any(s.live for s in states))
end

function _pointwise_leaf(ex, values::Dict{Symbol,_PointwiseValue})
    ex isa Symbol && return get(values, ex, _POINTWISE_UNKNOWN)
    ex isa Number && return _PointwiseValue(_OS.known_info(ex), false)
    if Meta.isexpr(ex, :ref, 2) && ex.args[1] isa Symbol &&
            ex.args[2] isa Integer
        base = _symbol_get(values, ex.args[1], _POINTWISE_UNKNOWN)
        return _pointwise_call(ex,
            [base, _PointwiseValue(_OS.known_info(ex.args[2]), false)], keys(values))
    end
    return _pointwise_unknown(ex, values)
end

# An undotted call inside a dotted expression is evaluated once, before the
# broadcast, as Julia evaluates it: `exp(log_sd) .* z[g]` computes one
# `exp(log_sd)`, and `X * b` one product. As a plate input it keeps that single
# evaluation. Its shape comes from OutputSignatures over its arguments' known
# shapes; an argument of unknown shape, a keyword or a splat leaves it unknown.
function _pointwise_call_leaf(ex, values, bound_names)
    state = _pointwise_leaf(ex, values)
    _pointwise_known(state) && return state
    Meta.isexpr(ex, :call) && length(ex.args) >= 2 || return state
    fn = ex.args[1]
    fn isa Symbol && startswith(String(fn), ".") && return state
    states = _PointwiseValue[]
    for a in ex.args[2:end]
        Meta.isexpr(a, (:kw, :parameters, :...)) && return _pointwise_unknown(ex, values)
        part = a isa Expr ? _pointwise_call_leaf(a, values, bound_names) :
            _pointwise_leaf(a, values)
        _pointwise_known(part) || _pointwise_known_matrix(part) ||
            return _pointwise_unknown(ex, values)
        push!(states, part)
    end
    return _pointwise_leaf_call(ex, states, bound_names)
end

# The plate reads such a leaf's result by position and never replaces the call,
# so a sound partial fact about that result is enough, as it is for RKPPL's
# value metadata (`_metadata_result`): a visible `@kernel` graph's output (BRM's
# HSGP value `brm_hsgp_spectral_graph`) has known axes although no numerical
# rule certifies the call itself (`ReactiveKernels._metadata_call`).
function _pointwise_leaf_call(ex, states, bound_names)
    r = ReactiveKernels._call_metadata(ex, _OS.ValueInfo[s.info for s in states],
        @__MODULE__, bound_names)
    info = r.status === :incompatible ? _OS.ValueInfo() : r.value
    return _PointwiseValue(info, any(s.live for s in states))
end

# A column gather `A[idx, k]` of a known matrix by a known integer index
# vector and a literal column: a vector of `idx`'s length.
function _pointwise_column_gather(ex, values, indices, bound_names)
    Meta.isexpr(ex, :ref, 3) && ex.args[1] isa Symbol && ex.args[2] isa Symbol &&
        ex.args[3] isa Integer || return nothing
    base = _symbol_get(values, ex.args[1], _POINTWISE_UNKNOWN)
    _pointwise_known_matrix(base) || return nothing
    idx = _symbol_get(indices, ex.args[2], nothing)
    idx === nothing && return nothing
    state = _pointwise_call(ex, [base, _PointwiseValue(idx, false),
        _PointwiseValue(_OS.known_info(ex.args[3]), false)], bound_names)
    _pointwise_vector(state) && _pointwise_known(state) || return nothing
    return state
end

# The borrowed view a recognized gather reads: `_readonly_gather(v, idx)` for
# `v[idx]`; for `A[idx, k]`, the same gather of the column `A[:, k]`, read in
# place by its own statement `_ppl_column_A_k = Base.view(A, :, k)`
# (`columns`, inserted by `_pointwise_column_statements!`). Each is a form RK's
# cell windows read at a cell's rows: a column read, and a linear gather of
# an input. Both check bounds as the authored indexing does.
function _pointwise_gather_expr(ex, columns::Dict{Tuple{Symbol,Int},Symbol},
        bound_names)
    length(ex.args) == 2 && return :(ReactiveKernels._readonly_gather($(ex.args...)))
    base, idx, k = ex.args
    column = get!(columns, (base::Symbol, k::Int)) do
        name = Symbol(:_ppl_column_, base, :_, k)
        while name in bound_names || name in values(columns)
            name = Symbol(name, :_)
        end
        name
    end
    return :(ReactiveKernels._readonly_gather($column, $idx))
end

# Insert each column view a recognized gather reads right after the statement
# that defines its matrix (or first, for bound data), when a statement still
# reads it.
function _pointwise_column_statements!(stmts, columns)
    isempty(columns) && return stmts
    defined_at(name) = findfirst(stmts) do st
        Meta.isexpr(st, :(=), 2) || return false
        lhs = st.args[1]
        (Meta.isexpr(lhs, :(::), 2) ? lhs.args[1] : lhs) === name
    end
    inserts = Tuple{Int,Expr}[]
    for ((base, k), column) in columns
        any(st -> _pointwise_occurrences(st, column) > 0, stmts) || continue
        at = something(defined_at(base), 0)
        push!(inserts, (at, :($column = Base.view($base, :, $k))))
    end
    sort!(inserts; by = first, rev = true)
    for (at, st) in inserts
        insert!(stmts, at + 1, st)
    end
    return stmts
end

# A concatenated numeric value may subsequently be gathered by observation
# indices. Its length is structural metadata for the pointwise pass; the
# concatenation itself remains the authored Julia call and runs once.
function _pointwise_concat_part(ex, values, bound_names)
    state = _pointwise_leaf(ex, values)
    _pointwise_known(state) && return state
    Meta.isexpr(ex, :call) && !isempty(ex.args) || return state
    fn = ex.args[1]
    if fn === :sum && :sum ∉ bound_names && length(ex.args) == 2
        part = _pointwise_concat_part(ex.args[2], values, bound_names)
        return _pointwise_call(ex, [part], bound_names)
    elseif _symbol_in(fn, (:+, :-)) && length(ex.args) == 2
        part = _pointwise_concat_part(ex.args[2], values, bound_names)
        return _pointwise_call(ex, [part], bound_names)
    end
    return _pointwise_unknown(ex, values)
end

# The shape of a definition's value that keeps its statement. The number check
# of a value an undotted law reads (a scalar factor's definition,
# `beta_last = -sum(beta_free)`) returns a number unchanged and throws for
# anything else, so a known scalar keeps its shape through it.
function _pointwise_definition_state(rhs, values, bound_names)
    if Meta.isexpr(rhs, :call, 3) &&
            rhs.args[1] === GlobalRef(@__MODULE__, :_one_distribution_argument)
        state = _pointwise_definition_state(rhs.args[2], values, bound_names)
        return _OS.value_rank(state.info) === 0 ? state :
            _pointwise_unknown(rhs, values)
    end
    state = _pointwise_concat_part(rhs, values, bound_names)
    _pointwise_known(state) && return state
    return _pointwise_call_leaf(rhs, values, bound_names)
end

function _pointwise_concat_state(rhs, values, bound_names)
    Meta.isexpr(rhs, :call) && length(rhs.args) >= 2 || return _POINTWISE_UNKNOWN
    fn = rhs.args[1]
    is_base_vcat = fn isa GlobalRef && isdefined(fn.mod, fn.name) &&
        getglobal(fn.mod, fn.name) === Base.vcat
    is_base_vcat || return _POINTWISE_UNKNOWN
    parts = [_pointwise_concat_part(a, values, bound_names) for a in rhs.args[2:end]]
    return _pointwise_call(rhs, parts, bound_names)
end

# The scalar operator a cell computes for an arithmetic call, or `nothing`.
# A dotted call is elementwise by its spelling. An undotted call of Base's
# arithmetic (`Base.:-(v)`, as the surface qualifies `-v` in a declared
# definition, `_whole_arithmetic_calls`) is elementwise exactly where Julia
# defines it entry by entry over the operands' known shapes: a negation, a sum
# or difference of equal ranks, a product with at most one vector, and a
# quotient by a number. Any other undotted call (a matrix product `X * b`, an
# operand of unknown shape) is not one, and stays a leaf evaluated once.
function _pointwise_operator(ex, values, indices, gathers, bound_names)
    Meta.isexpr(ex, :call) && !isempty(ex.args) || return nothing
    fn = ex.args[1]
    if _symbol_haskey(_POINTWISE_ARITHMETIC, fn)
        length(ex.args) in (2, 3) || _symbol_in(fn, _POINTWISE_NARY) || return nothing
        return _POINTWISE_ARITHMETIC[fn::Symbol]
    end
    _base_arithmetic_head(fn) || return nothing
    ranks = Int[]
    for a in ex.args[2:end]
        Meta.isexpr(a, (:kw, :parameters, :...)) && return nothing
        state = _pointwise_shape(a, values, indices, gathers, bound_names)
        _pointwise_known(state) || return nothing
        push!(ranks, _OS.value_rank(state.info))
    end
    n, op = length(ranks), fn.name
    elementwise = n >= 1 && (op in (:+, :-) ? (op === :+ || n <= 2) && allequal(ranks) :
        op === :* ? n == 2 && count(==(1), ranks) <= 1 :
        n == 2 && ranks[2] == 0)
    return elementwise ? op : nothing
end

function _pointwise_tree!(inputs, formals, ex, values, indices, gathers, bound_names,
        columns = Dict{Tuple{Symbol,Int},Symbol}())
    if ex isa Symbol && haskey(gathers, ex)
        return _pointwise_tree!(inputs, formals, gathers[ex], values, indices, gathers,
            bound_names, columns)
    end
    if Meta.isexpr(ex, :., 2) && ex.args[1] === :exp &&
            Meta.isexpr(ex.args[2], :tuple, 1)
        term, state = _pointwise_tree!(inputs, formals, only(ex.args[2].args),
            values, indices, gathers, bound_names, columns)
        result = _pointwise_call(ex, [state], bound_names)
        _pointwise_known(result) || return nothing, result
        return Expr(:call, :exp, term), result
    end
    op = _pointwise_operator(ex, values, indices, gathers, bound_names)
    if op !== nothing
        terms = Any[]
        states = _PointwiseValue[]
        for a in ex.args[2:end]
            term, state = _pointwise_tree!(inputs, formals, a, values, indices, gathers,
                bound_names, columns)
            _pointwise_known(state) || return nothing, state
            push!(terms, term)
            push!(states, state)
        end
        result = _pointwise_call(ex, states, bound_names)
        _pointwise_known(result) || return nothing, result
        return foldl((acc, t) -> Expr(:call, op, acc, t), terms[3:end];
            init = Expr(:call, op, terms[1:min(end, 2)]...)), result
    end
    column = _pointwise_column_gather(ex, values, indices, bound_names)
    leaf, state = if Meta.isexpr(ex, :ref, 2) && ex.args[1] isa Symbol &&
            ex.args[2] isa Symbol
        base = _symbol_get(values, ex.args[1], _POINTWISE_UNKNOWN)
        idx = _symbol_get(indices, ex.args[2], nothing)
        if _pointwise_vector(base) && idx !== nothing
            # This arithmetic cell reads scalar entries from the borrowed view.
            _pointwise_gather_expr(ex, columns, bound_names),
                _pointwise_call(ex, [base, _PointwiseValue(idx, false)], bound_names)
        else
            ex, _pointwise_unknown(ex, values)
        end
    elseif column !== nothing
        _pointwise_gather_expr(ex, columns, bound_names), column
    else
        ex, _pointwise_call_leaf(ex, values, bound_names)
    end
    _pointwise_known(state) || return nothing, state
    leaf isa Number && return leaf, state
    i = findfirst(x -> x === leaf, inputs)
    if i === nothing
        push!(inputs, leaf)
        push!(formals, Symbol(:_ppl_c, length(formals) + 1))
        i = length(inputs)
    end
    return formals[i], state
end

# The shape of a dotted expression the tree did not lower (an operand that is
# a matrix, for instance): the broadcast's own result, never one operand's.
function _pointwise_shape(ex, values, indices, gathers, bound_names)
    ex isa Symbol && haskey(gathers, ex) && return values[ex]
    shape(a) = _pointwise_shape(a, values, indices, gathers, bound_names)
    if Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
        return _pointwise_call(ex, _PointwiseValue[shape(a) for a in ex.args[2].args],
            bound_names)
    elseif Meta.isexpr(ex, :call) && !isempty(ex.args) &&
            (_symbol_haskey(_POINTWISE_ARITHMETIC, ex.args[1]) ||
             _pointwise_operator(ex, values, indices, gathers, bound_names) !== nothing)
        return _pointwise_call(ex, _PointwiseValue[shape(a) for a in ex.args[2:end]],
            bound_names)
    end
    column = _pointwise_column_gather(ex, values, indices, bound_names)
    column === nothing || return column
    if Meta.isexpr(ex, :ref, 2) && ex.args[1] isa Symbol && ex.args[2] isa Symbol &&
            _symbol_haskey(indices, ex.args[2])
        return _pointwise_call(ex, [_pointwise_leaf(ex.args[1], values),
            _PointwiseValue(indices[ex.args[2]::Symbol], false)], bound_names)
    end
    return _pointwise_call_leaf(ex, values, bound_names)
end

function _pointwise_rhs(ex, values, indices, gathers, bound_names,
        columns = Dict{Tuple{Symbol,Int},Symbol}())
    inputs, formals = Any[], Symbol[]
    body, state = _pointwise_tree!(inputs, formals, ex, values, indices, gathers,
        bound_names, columns)
    # A failed numerical query may have stopped before visiting a live operand.
    # Dependence follows the whole source expression independently of shape.
    live = _pointwise_live(ex, values)
    # An expression the tree did not lower keeps its authored form; only its
    # shape is recorded for the statements that read it.
    body === nothing && return ex, _PointwiseValue(
        _pointwise_shape(ex, values, indices, gathers, bound_names).info, live)
    state = _PointwiseValue(state.info, live)
    _pointwise_vector(state) && state.live && _pointwise_known(state) || return ex, state
    plate = Expr(:do, Expr(:call, :plate, inputs...),
        Expr(:->, Expr(:tuple, formals...), Expr(:block, body)))
    named = _name_plate_cell(plate, (_, input) -> input isa Symbol ? input :
        Meta.isexpr(input, :ref, 2) ? Symbol(input.args[1], :_, input.args[2]) :
        :value)
    return named, state
end

_pointwise_occurrences(ex, name) = ex === name ? 1 :
    ex isa Expr ? sum(_pointwise_occurrences(a, name) for a in ex.args; init = 0) : 0

# Whether a use can observe a gather's container representation. Arithmetic
# consumers have already been recognized and rewritten below. A plate iterates
# Float64 entries, whereas an opaque call may dispatch on Vector or inspect its
# parent/type even when it is pure. Aliases and query containers propagate the
# borrowed representation, so follow their readers as well.
function _pointwise_container(ex, name)
    _pointwise_occurrences(ex, name) == 0 && return true
    ex === name && return true
    ex isa Expr || return false
    ex.head in (:kw, :(=)) && return _pointwise_container(ex.args[2], name)
    return ex.head === :tuple && all(a -> _pointwise_container(a, name), ex.args)
end

function _pointwise_readonly_use(rhs, name, vector, bound)
    _pointwise_container(rhs, name) && return :borrow
    if Meta.isexpr(rhs, :return, 1) && _pointwise_container(rhs.args[1], name)
        return :value
    elseif vector && Meta.isexpr(rhs, :ref, 2) && rhs.args[1] === name && rhs.args[2] isa Integer
        return :value
    elseif vector && Meta.isexpr(rhs, :do, 2)
        call, cell = rhs.args
        Meta.isexpr(call, :call) && call.args[1] === :plate || return :sensitive
        all(a -> _pointwise_occurrences(a, name) == 0 || a === name,
            call.args[2:end]) || return :sensitive
        Meta.isexpr(cell, :->, 2) || return :sensitive
        args = Meta.isexpr(cell.args[1], :tuple) ? cell.args[1].args : Any[cell.args[1]]
        name in args || _pointwise_occurrences(cell.args[2], name) == 0 || return :sensitive
        return :value
    elseif vector && _pointwise_broadcast_operand(rhs, name, bound)
        return :value
    end
    return :sensitive
end

# Whether every read of `name` in `ex` is a direct operand of an elementwise
# broadcast: a dotted call `f.(…)` or operator `a .+ b`, nested only in
# others (`logistic.(a .+ ranef)`). Julia fuses the nest into one loop over
# the operands' entries, so a borrowed view is read entry by entry, as an
# arithmetic plate reads it. Every other operand must be a value of this
# body (`bound`) or a number: an unknown operand could bring its own
# broadcast style, which sees the container. Inside an undotted call
# (`f.(sum(v))`, `exp.(Ref(v))`) the container itself is an argument, and
# the use stays representation-sensitive.
function _pointwise_broadcast_operand(ex, name, bound)
    dotted = _is_dotted_call(ex)
    dotted || _is_dotted_operator_call(ex) || return false
    _pointwise_occurrences(ex.args[1], name) == 0 || return false
    return all(dotted ? ex.args[2].args : ex.args[2:end]) do a
        a === name || a isa Number || (a isa Symbol && a in bound) ||
            _pointwise_broadcast_operand(a, name, bound)
    end
end

function _pointwise_readonly_uses(stmts, name, bound, seen = Set{Symbol}();
        vector = true)
    name in seen && return true
    push!(seen, name)
    for st in stmts
        rhs = Meta.isexpr(st, :(=), 2) ? st.args[2] : st
        _pointwise_occurrences(rhs, name) == 0 && continue
        use = _pointwise_readonly_use(rhs, name, vector, bound)
        use === :sensitive && return false
        if use === :borrow && Meta.isexpr(st, :(=), 2)
            # A concrete container annotation is itself a representation boundary.
            lhs = st.args[1]
            lhs isa Symbol || return false
            # Indexing a tuple that contains the view can expose the array
            # itself; only direct vector aliases yield scalars when indexed.
            _pointwise_readonly_uses(stmts, lhs, bound, seen;
                vector = vector && rhs === name) || return false
        end
    end
    return true
end

# The integer positions a gather `v[name]` in an arithmetic cell may read through
# a borrowed view, with their value metadata: a bound integer column with
# one-based axes, or a level-code vector. A level-code vector is the
# compiler-owned data-only value `_ppl_lvx_… = _declared_codes(g, labels)`
# (`_array_level_index_statements`): one `Int` position per entry of the bound
# column `g`, optionally shifted to address a leading zero coefficient.
function _pointwise_index_infos(plan::StructuralPlan, stmts, bound_names)
    indices = Dict{Symbol,_OS.ValueInfo}()
    for (name, idx) in plan.columns
        idx isa Vector{<:Integer} && !(eltype(idx) <: Bool) &&
            axes(idx, 1) == Base.OneTo(length(idx)) || continue
        indices[name] = _OS.value_info(idx)
    end
    for st in stmts
        Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol || continue
        name, rhs = st.args
        startswith(String(name), "_ppl_lvx_") || continue
        Meta.isexpr(rhs, :call) && length(rhs.args) in (3, 4) &&
            rhs.args[1] === :_declared_codes &&
            !_symbol_in(rhs.args[1], bound_names) && rhs.args[2] isa Symbol || continue
        column = get(plan.columns, rhs.args[2], nothing)
        column isa AbstractVector || continue
        indices[name] = _OS.vector_info(Int, length(column))
    end
    return indices
end

function _pointwise_arithmetic_plates(plan::StructuralPlan, def::Expr)
    stmts = def.args[2].args
    values = Dict{Symbol,_PointwiseValue}()
    bound_names = Set{Symbol}(keys(plan.columns))
    for st in stmts
        Meta.isexpr(st, :(=), 2) || continue
        lhs = st.args[1]
        name = Meta.isexpr(lhs, :(::), 2) ? lhs.args[1] : lhs
        name isa Symbol && push!(bound_names, name)
    end
    indices = _pointwise_index_infos(plan, stmts, bound_names)
    gathers = Dict{Symbol,Expr}()
    gather_stmts = Dict{Symbol,Expr}()
    columns = Dict{Tuple{Symbol,Int},Symbol}()
    for (name, value) in plan.columns
        values[name] = _PointwiseValue(_OS.value_info(value), false)
    end
    for st in stmts
        Meta.isexpr(st, :(=), 2) || continue
        lhs, rhs = st.args
        name = Meta.isexpr(lhs, :(::), 2) ? lhs.args[1] : lhs
        name isa Symbol || continue
        declared = Meta.isexpr(lhs, :(::), 2) ? lhs.args[2] : nothing
        if declared === :Float64
            values[name] = _PointwiseValue(_OS.scalar_info(Float64), true)
            continue
        elseif Meta.isexpr(declared, :curly) &&
                declared.args == Any[:AbstractVector, :Float64]
            dims = _value_axes(plan, name; data_axes = true)
            if dims !== nothing && length(dims) == 1 && only(dims) isa Int
                values[name] = _PointwiseValue(_OS.vector_info(Float64, only(dims);
                    container_type = AbstractVector{Float64}), true)
            else
                values[name] = _PointwiseValue(_OS.vector_info(Float64;
                    container_type = AbstractVector{Float64}), true)
            end
            continue
        elseif Meta.isexpr(declared, :curly) &&
                declared.args == Any[:AbstractMatrix, :Float64]
            dims = _value_axes(plan, name; data_axes = true)
            values[name] = _PointwiseValue(
                dims !== nothing && length(dims) == 2 && all(d -> d isa Int, dims) ?
                    _OS.matrix_info(Float64, dims...;
                        container_type = AbstractMatrix{Float64}) :
                    _OS.matrix_info(Float64; container_type = AbstractMatrix{Float64}),
                true)
            continue
        end
        if Meta.isexpr(rhs, :ref, 2) &&
                rhs.args[1] isa Symbol && rhs.args[2] isa Symbol
            base = _symbol_get(values, rhs.args[1], _POINTWISE_UNKNOWN)
            idx = _symbol_get(indices, rhs.args[2], nothing)
            # A linear gather of a vector only: `_readonly_gather` borrows a
            # vector, and a matrix's linear read keeps its authored indexing.
            state = idx === nothing || !_pointwise_vector(base) ? _POINTWISE_UNKNOWN :
                _pointwise_call(rhs, [base, _PointwiseValue(idx, false)], bound_names)
            if _pointwise_vector(state) && _pointwise_known(state)
                # Recognition is transactional: substitute inside arithmetic
                # only when the entire consumer lowers to a typed plate.
                gathers[name] = rhs
                gather_stmts[name] = st
                values[name] = state
                continue
            end
        end
        column = _pointwise_column_gather(rhs, values, indices, bound_names)
        if column !== nothing
            gathers[name] = rhs
            gather_stmts[name] = st
            values[name] = column
            continue
        end
        concat = _pointwise_concat_state(rhs, values, bound_names)
        if _pointwise_vector(concat) && _pointwise_known(concat)
            values[name] = concat
            continue
        end
        if Meta.isexpr(rhs, :call) && !isempty(rhs.args) &&
                _symbol_haskey(_POINTWISE_ARITHMETIC, rhs.args[1])
            candidate, state = _pointwise_rhs(rhs, values, indices, gathers, bound_names,
                columns)
            values[name] = state
            st.args[2] = candidate
        elseif rhs isa Symbol && haskey(values, rhs)
            values[name] = values[rhs]
        else
            # A scalar coordinate remains a shared plate input. Its ordinary
            # indexed read retains the original bounds check. Any other value
            # keeps its statement; only its shape is recorded, so that dotted
            # arithmetic reading it (`pop .+ ranef` over `pop = X * b`) can
            # still lower to a plate.
            values[name] = _pointwise_definition_state(rhs, values, bound_names)
        end
    end
    for (name, rhs) in gathers
        # Read-only queries and any number of value consumers may share a view.
        # A representation-sensitive consumer retains the ordinary copied node;
        # recognized arithmetic still borrows directly from its parent.
        _pointwise_readonly_uses(stmts, name, bound_names) || continue
        gather_stmts[name].args[2] = _pointwise_gather_expr(rhs, columns, bound_names)
    end
    _pointwise_column_statements!(stmts, columns)
    return def
end

# Conditioning selects the same declaration-density graph as a prior. Its
# constrained value is a read-only input or a graph definition, with
# no layout entry or Jacobian.
function _density_selection(plan, selected)
    return _with(plan;
        parameters = filter(p -> selected(p.name), plan.parameters),
        factors = filter(p -> selected(p.name), plan.factors),
        array_parameters = filter(p -> selected(p.name), plan.array_parameters),
        vector_parameters = filter(p -> selected(p.name), plan.vector_parameters),
        plate_parameters = filter(p -> selected(p.name), plan.plate_parameters))
end

function _conditioned_value_statements(plan)
    stmts = Expr[]
    for name in sort!(collect(_conditioned_inputs(plan)))
        input = _conditioned_input(name)
        # Reading a conditioned scalar refuses its absence marker
        # (`_conditioned_scalar_value`). An array input's signature admits no
        # such marker, so an array-valued declaration (`y ~ LogDensity(f, …)`
        # observing a whole vector) is the input itself: an alias of its port,
        # which a query binds by the declaration's name (`bound = (; y)`).
        value = any(p -> p.name === name, plan.parameters) &&
                !(get(plan.columns, input, nothing) isa AbstractArray) ?
            Expr(:call, GlobalRef(@__MODULE__, :_conditioned_scalar_value), input) : input
        push!(stmts, :($name = $value))
        for p in plan.array_parameters
            p.name === name || continue
            nd = length(_array_dims(plan, p))
            if nd > 1 && !_is_structured_array(p)
                push!(stmts, :($(_array_flat_name(name, nd)) = vec($name)))
            end
        end
    end
    return stmts
end

# Pack references to constrained parameter values for the affine matmul.
# Only authored terms are expanded; array sizes remain array operations.
function _affine_coefficient_statements(plan::StructuralPlan, layout::LayoutTable)
    stmts = Expr[]
    for p in plan.predictors
        _parameter_terms(p) && !_has_factor_terms(p) || continue
        shape = design_shape(p, plan.columns; levelmaps = plan.levelmaps,
            matrices = plan.matrices)
        chunks = Any[]
        scalar_chunks = Any[]
        legacy_offset = 0
        for (t, b) in zip(p.terms, shape.blocks)
            b.width == 0 && continue
            if _parameter_term(t)
                value = t.options.parameter
                # A coefficient vector is negated elementwise, into the
                # conversion beside it, never as a whole array.
                value = t.options.sign == 1 ? value :
                    t.kind in (FactorTerm, MatrixTerm) ? :(.-$value) : :(-$value)
                push!(scalar_chunks, value)
                # All concatenation inputs are vectors, which keeps a scalar
                # off Julia's scalar-fill cat path.
                push!(chunks, t.kind in (FactorTerm, MatrixTerm) ?
                    :(Float64.($value)) : :([$value]))
            else
                push!(scalar_chunks, nothing)
                coef = block_name(p.name)
                slice = Expr(:ref, coef,
                    Expr(:call, :(:), legacy_offset + 1,
                        legacy_offset + b.width))
                push!(chunks, :(Float64.($slice)))
                legacy_offset += b.width
            end
        end
        terms = [t for (t, b) in zip(p.terms, shape.blocks) if b.width > 0]
        if _scalar_column_plate_eligible(plan, p, shape) &&
                all(!isnothing, scalar_chunks)
            # This path reads only scalar coordinates; no matrix consumer
            # needs an allocated coefficient vector.
            rhs = Expr(:tuple, scalar_chunks...)
        elseif length(chunks) == 1 && any(t -> _parameter_term(t) &&
                t.kind in (FactorTerm, MatrixTerm), terms)
            t = only(t for t in terms if _parameter_term(t))
            value = t.options.parameter
            rhs = t.options.sign == 1 ? value : :(.-$value)
        else
            # A coefficient vector of Float64s, declared as the layout's own
            # coordinate views are (`_plate_transform_statements`): a cell
            # that reads the predictor at its rows needs the vector's type to
            # compute `design * coefficients` there (`_cell_pushdowns`).
            rhs = _affine_coordinate_view(p, shape, layout)
            rhs === nothing && (rhs = :(vcat($(chunks...))))
            push!(stmts, :($(_affine_block_name(p))::AbstractVector{Float64} = $rhs))
            continue
        end
        push!(stmts, :($(_affine_block_name(p)) = $rhs))
    end
    return stmts
end

# A contiguous run of identity-transformed declarations needs no packing
# allocation. This is an optimization of parameter reads, not their layout.
# Whether an affine coefficient statement is `name = view(unconstrained, a:b)`
# (`_parameter_coordinate_view`), with or without a declared type.
function _packed_view_statement(st::Expr)
    Meta.isexpr(st, :(=), 2) || return false
    rhs = st.args[2]
    Meta.isexpr(rhs, :call, 3) && rhs.args[1] === :view && rhs.args[2] === :unconstrained
end

function _affine_coordinate_view(pred, shape, layout)
    reads = Tuple{Symbol,Int}[]
    for (t, b) in zip(pred.terms, shape.blocks)
        b.width == 0 && continue
        _parameter_term(t) && t.options.sign == 1 || return nothing
        push!(reads, (t.options.parameter, b.width))
    end
    return _parameter_coordinate_view(reads, layout)
end

# Parameters whose packed coordinates are not their values while a program is
# generated: the latents a charted program (`chart.jl`) computes from its
# chart coordinates. A reader of one reads the named value, never a view of
# its coordinates.
const _UNVIEWED_COORDINATES_KEY = :_ppl_unviewed_coordinates
_unviewed_coordinates() = get(task_local_storage(), _UNVIEWED_COORDINATES_KEY, ())::Tuple
_with_unviewed_coordinates(f, names::Tuple) =
    task_local_storage(f, _UNVIEWED_COORDINATES_KEY, names)

function _parameter_coordinate_view(reads, layout)
    unviewed = _unviewed_coordinates()
    any(r -> any(u -> u === first(r), unviewed), reads) && return nothing
    start = nothing
    stop = nothing
    for (name, width) in reads
        i = findfirst(e -> e.name === name, layout.entries)
        i === nothing && return nothing
        e = layout.entries[i]
        e.transform === :identity && e.size == width || return nothing
        # An entry read at its binding's positions is its own view.
        e.positions === nothing ||
            return length(reads) == 1 ? _entry_view(e) : nothing
        stop === nothing || e.offset == stop + 1 || return nothing
        start === nothing && (start = e.offset)
        stop = e.offset + e.size - 1
    end
    start === nothing && return nothing
    return :(view(unconstrained, $start:$stop))
end

# Reassemble split coefficient blocks: predictors whose layout holds
# several `:coefficient` entries (identity/interval runs from uniform
# priors) rejoin into the block name by offset order. Single-entry
# predictors emit nothing (their entry already binds the block name).
# Every segment is materialized with `Float64.(…)`: a `vcat` mixing a
# `SubArray` and a `Vector` lowers through a Union-typed path the
# native Enzyme reverse pass rejects (same rule as the leveled vector
# edges in `_vector_transform_statements`).
function _coef_reassembly_statements(plan::StructuralPlan, layout::LayoutTable)
    stmts = Expr[]
    for pred in plan.predictors
        segs = [e for e in layout.entries
            if e.kind === :coefficient && e.predictor === pred.name]
        length(segs) <= 1 && continue
        sort!(segs; by = e -> e.offset)
        mats = [Symbol(s.name, :_materialized) for s in segs]
        for (s, name) in zip(segs, mats)
            push!(stmts, :($name = Float64.($(s.name))))
        end
        push!(stmts, :($(block_name(pred.name))::AbstractVector{Float64} =
            vcat($(mats...))))
    end
    return stmts
end

_ordered_columns(plan::StructuralPlan) =
    sort!(collect(plan.columns); by = first)

# The element type and rank come from the column's type parameters, so this
# compiles no generic `eltype`/`ndims` call that other packages' array methods
# could invalidate. Storage is not an authored constraint: views and absent
# observations implement the same array interface as a supplied dense array.
_data_arg(name::Symbol, ::AbstractVector{T}) where {T} = Expr(:(::), name, AbstractVector{T})
_data_arg(name::Symbol, ::AbstractMatrix{T}) where {T} = Expr(:(::), name, AbstractMatrix{T})
_data_arg(name::Symbol, v::Number) = Expr(:(::), name, typeof(v))
# An omitted scalar carries its value type without containing a value. Both
# bindings must produce the same program, while a read still refuses absence.
_data_arg(name::Symbol, ::T) where {T<:Real} =
    Expr(:(::), name, Union{T,_AbsentNumber{T}})
_data_arg(name::Symbol, ::_AbsentNumber{T}) where {T} =
    Expr(:(::), name, Union{T,_AbsentNumber{T}})
_data_arg(name::Symbol, ::AbstractArray{T,N}) where {T,N} = Expr(:(::), name, AbstractArray{T,N})

# Dedicated eval scope for generated models. The `using` lines resolve via
# this package's own Project (by file location), so generated code loads in
# ANY consumer session with no LOAD_PATH dependence. Builds bind nothing
# here (see `_eval_kernel_def`).
module PPLGeneratedModels
using ReactiveKernels
import ..ReactiveKernelsPPL
# Printed graph-mapped endpoints qualify their helpers with this module.
import ReactiveKernelsDistributionKernels
import ReactiveKernelsDistributionKernels: DistributionKernelSources
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    normal, bernoulli, poisson, cauchy, exponential, gamma, lognormal,
    beta, inverse_gamma, binomial, negative_binomial2, beta_binomial,
    negative_binomial, weibull, inverse_gaussian,
    uniform, laplace, logistic,
    student_t, zero_inflated_poisson, zero_inflated_binomial,
    zero_inflated_binomial_logit_zi,
    rk_inverse_gaussian_tail, rk_von_mises_cdf, rk_logprob_tail,
    rk_von_mises_periodic_cdf, rk_ordinal_stopping_logpdf, rk_ordinal_stopping_logtail,
    _half_normal_logpdf_on_support, _half_cauchy_logpdf_on_support
using SpecialFunctions: besseli, besselix, erfc, loggamma
using ReactiveKernelsDistributionKernels.DistributionKernelSources: logbeta
# Selective (explicit imports win over any re-export chain, so no `using`
# ambiguity if ReactiveKernels ever exports these too): the only Statistics
# names in the assignment allowlist.
using Statistics: mean, std, var
using LinearAlgebra: dot
using LogExpFunctions: log1pexp
# Keep finite-tie derivatives in mixture marginalization and the scalar /
# dotted vocabulary, using the same primal as RK's streamed logsumexp fold.
const logaddexp = ReactiveKernels._tie_exact_logaddexp
# Plain `logistic` here is the Logistic distribution kernel object. Keep the
# inverse link as ordinary stable math, including its differentiated graph:
# differentiating a positive-tail exp(x)/(1 + exp(x)) produces Inf/Inf.
import LogExpFunctions: cexpexp as _ppl_cexpexp
_ppl_logistic(x) = exp(-log1pexp(-x))
_ppl_normcdf(x) = 0.5 * erfc(-x / sqrt(2))
# Bijector objects the generated program splices (constrained-parameter
# transforms); imported from the enclosing module so the emitted
# `positive_bijector()` / `unit_bijector()` calls resolve.
import ..positive_bijector, ..unit_bijector
# In-model grouping encoder (`_ppl_lvx_<…>` nodes call it with the raw
# column and the axis's labels) and the label values of a level axis
# (`preprocessing.jl`).
import .._declared_codes, .._ppl_levels, .._ppl_unique, .._ppl_values
# Stopping-ratio stage-lane tables (data-only recipes over the bound
# response; `preprocessing.jl`).
import .._ordinal_stage_obs, .._ordinal_stage_idx, .._ordinal_effects_matrix
import .._broadcast_gather
# Per-element prior arguments of a two-axis array, in packed order.
import .._array_prior_cells
# Multivariate slice priors (`mv_slices.jl`): orientations, per-slice
# arguments, simplex / ordered slice transforms and the slice densities.
import .._SliceRows, .._SliceCols, .._SliceWhole, .._PerSlice
import .._mvnormal_cholesky_slices_logpdf, .._mvnormal_slices_logpdf
import .._mvt_cholesky_slices_logpdf, .._mvt_slices_logpdf
import .._dirichlet_slices_logpdf, .._ordered_normal_slices_logpdf
import .._check_slice_vector_arg
import .._mvnormal_cholesky_slices_pointwise, .._mvnormal_slices_pointwise
import .._mvt_cholesky_slices_pointwise, .._mvt_slices_pointwise
import .._dirichlet_slices_pointwise, .._ordered_normal_slices_pointwise
import .._icar_slices_pointwise
import .._simplex_slices_constrain, .._simplex_slices_logjac
import .._simplex_slices_log, .._simplex_value_from_log, .._simplex_logjac_from_log
import .._ordered_slices_constrain, .._ordered_slices_logjac
end

# The module fixes how unqualified names in the constructor resolve.
const _kernel_constructors = ReactiveKernels._KernelConstructors(PPLGeneratedModels)
_eval_kernel_def(def::Expr) = ReactiveKernels._kernel_eval_definition(_kernel_constructors, def)

# An elementwise cell can take its scalar arguments and selected columns as
# plate operands. Strict indexing remains a gather even for singleton and
# longer columns. Each lane runs its scalar math and keeps its local bindings.
# Leave conditionals in the indexed cell: an inactive row must not be read.
function _selected_elementwise_plate(ex, plan)
    _selected_plate_indices(ex) === nothing && return ex
    indices = ex.args[1].args[2]
    formals, body = ex.args[2].args
    Meta.isexpr(formals, :tuple, 1) && Meta.isexpr(body, :block) || return ex
    index = only(formals.args)
    inputs, lanes = Any[], Symbol[]
    taken = _expr_names(ex)
    sources, locals = Dict{Symbol,Symbol}(), Set{Symbol}()
    function lane(value)
        entry = findfirst(isequal(value), inputs)
        entry === nothing || return lanes[entry]
        k = length(inputs) + 1
        while _dovar(k) in taken
            k += 1
        end
        name = _dovar(k)
        push!(taken, name)
        push!(inputs, value)
        push!(lanes, name)
        return name
    end
    indexed = false
    function read(node)
        if Meta.isexpr(node, :ref, 2) && node.args[2] === index
            col = get(sources, node.args[1], node.args[1])
            col isa Symbol && col ∉ locals || return nothing
            value = get(plan.columns, col, nothing)
            value isa AbstractArray{<:Real} || return nothing
            values = value isa AbstractVector ? col : Expr(:call, GlobalRef(Base, :vec), col)
            indexed = true
            return lane(Expr(:ref, values, indices))
        elseif node isa Symbol
            node in locals && return node
            (node === index || haskey(sources, node) || !_proven_scalar(plan, node)) && return nothing
            return lane(node)
        elseif node isa Real
            return node
        end
        Meta.isexpr(node, :call) && !isempty(node.args) || return nothing
        f = node.args[1]
        f isa Symbol && (Symbol(".", f) in ELEMENTWISE_OPS ||
            f in ELEMENTWISE_FNS || f in _COMPOSED_UNARY) || return nothing
        args = map(read, node.args[2:end])
        any(isnothing, args) && return nothing
        return Expr(:call, f, args...)
    end
    stmts = Any[]
    for st in body.args
        if Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol
            name, rhs = st.args
            (name === index || _symbol_in(name, locals) || _symbol_haskey(sources, name)) && return ex
            if Meta.isexpr(rhs, :call, 2) && rhs.args[1] == GlobalRef(Base, :vec) &&
                    rhs.args[2] isa Symbol
                _symbol_in(rhs.args[2], locals) && return ex
                sources[name] = rhs.args[2]
                continue
            end
            v = read(rhs)
            v === nothing && return ex
            push!(locals, name)
            push!(stmts, Expr(:(=), name, v))
        elseif st isa LineNumberNode
            push!(stmts, st)
        else
            v = read(st)
            v === nothing && return ex
            push!(stmts, v)
        end
    end
    indexed || return ex
    return Expr(:do, Expr(:call, :plate, inputs...),
        Expr(:->, Expr(:tuple, lanes...), Expr(:block, stmts...)))
end

# Scalar + derived assignments in topo order (params already constrained
# above, so every scalar name resolves; derived columns resolve as locals
# for the recipes below). Unannotated: Int temporaries (e.g. `length`)
# must not meet a Float64 assertion.
function _assignment_statements(plan::StructuralPlan;
        layout::LayoutTable,
        gathers::Set{Tuple{Symbol,Symbol,Int}} = Set{Tuple{Symbol,Symbol,Int}}())
    by_name = Dict{Symbol,Any}(a.name => a for a in plan.assignments)
    for d in plan.derived
        by_name[d.name] = d
    end
    # A selected argument plate always produces a vector, even when its
    # private name has no declared type. Give a directly used scale column
    # the same axis declaration as its scale use below, so the latter is an
    # alias and a cell query can compose the producer into its observation.
    selected_scales = Dict{Symbol,Symbol}()
    for r in plan.responses
        s = r.scale
        s isa ScalePredictorRef && s.link === IdentityLink || continue
        pred = _predictor(plan, s.predictor)
        _selected_cell_value(plan, r, pred.name) || continue
        selected_scales[only(only(pred.terms).columns)] = _predictor_value_type(plan, pred)
    end
    # Binding supplies cached data definitions (including reduced scales) as
    # arguments. Keep their producers too: a query can cut at a cached result
    # or compute it from its inputs without rebuilding the model.
    dataonly = Set{Symbol}(keys(plan.columns))
    order = Symbol[]
    rewritten = Dict{Symbol,Any}()
    for name in topological_order(plan)
        haskey(by_name, name) || continue
        ex = _guard_missing_observation_argument(name, by_name[name].expr, plan, plan.columns)
        ex === by_name[name].expr || !_guarded_argument_is_bound(ex, plan.columns) ||
            (ex = _concrete_guarded_argument(ex))
        ex = _selected_elementwise_plate(ex, plan)
        push!(order, name)
        rewritten[name] = _bound_extent_indices(name,
            _unit_logit_rewrite(_value_math_rewrite(
                _array_gather_rewrite(ex, plan, gathers)), layout), plan)
    end
    destructured = _destructuring_statements(order, rewritten)
    stmts = Expr[]
    for name in order
        targets, ex = get(destructured, name, ((name,), rewritten[name]))
        isempty(targets) && continue
        if _expr_value_symbols(ex) ⊆ dataonly
            union!(dataonly, targets)
        else
            ex = _observation_slice_views(
                _split_data_calls!(stmts, name, ex, dataonly), plan, dataonly)
        end
        lhs = length(targets) == 1 && targets[1] === name ? name : Expr(:tuple, targets...)
        if lhs isa Symbol && haskey(selected_scales, lhs)
            lhs = Expr(:(::), lhs, selected_scales[lhs])
        end
        push!(stmts, :($(lhs) = $(ex)))
    end
    return stmts
end

# A column read `P[:, j]` of a per-observation value (`_is_observation_slice`)
# reads that value in place. Julia's `getindex` copies every row of the slice,
# and native reverse mode then adds the copy's adjoint back into the value's,
# so separate reads of one product cost more than separate products. The
# value is never written after it is made, so the view reads the same numbers.
# A data-only value keeps Julia's copy: `bound=` folds the read once at
# preparation, outside the evaluated program, and a view would hold the
# caller's data.
function _observation_slice_views(ex, plan::StructuralPlan, dataonly::Set{Symbol})
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    _is_plate_column_expr(ex) && return ex
    if ex.head === :ref && ex.args[1] isa Symbol && !_symbol_in(ex.args[1], dataonly) &&
            _is_observation_slice(plan, ex)
        base = ex.args[1]
        indices = (_slice_view_index(i, base, k) for (k, i) in enumerate(ex.args[2:end]))
        return :(Base.view($base, $(indices...)))
    end
    return Expr(ex.head, (_observation_slice_views(a, plan, dataonly) for a in ex.args)...)
end

# One index of a slice read as a call argument: `:` is the whole axis, and
# `end`/`begin` (alone or in integer arithmetic) resolve against axis `k` of
# the sliced value, as Julia's indexing syntax resolves them.
_slice_view_index(i, base::Symbol, k::Int) =
    i === :(:) ? Expr(:call, GlobalRef(Base, :Colon)) : _slice_view_endpoint(i, base, k)
_slice_view_endpoint(i, base::Symbol, k::Int) =
    i === :end ? Expr(:call, GlobalRef(Base, :lastindex), base, k) :
    i === :begin ? Expr(:call, GlobalRef(Base, :firstindex), base, k) :
    i isa Expr ? Expr(i.head, (_slice_view_endpoint(a, base, k) for a in i.args)...) : i

# Destructuring `(a, b) = rhs` reaches the plan as one element read per name
# (`_desugar_destructuring`). Emit the reads of one `rhs` as Julia's single
# statement, at the first read's place in the topological order (every read
# has the same dependencies), so `rhs` runs once per evaluation. A
# function-shaped `KernelSpec` with several WANT ports is destructured at
# that whole boundary, which RK splices into the generated graph; a
# single-output `KernelSpec` returns its one value, so its element reads stay
# ordinary reads of that value. An element bound as data at bind takes a
# private name. Returns `name => (targets, rhs)`; the other reads of a
# reassembled statement map to `(), nothing`.
function _destructuring_statements(order::Vector{Symbol}, rewritten::Dict{Symbol,Any})
    groups = Dict{Any,Vector{Dict{Int,Symbol}}}()
    leaders = Dict{Symbol,Dict{Int,Symbol}}()
    for name in order
        read = _destructured_read(rewritten[name])
        read === nothing && continue
        rhs, i = read
        rhs isa Expr && rhs.head === :call || continue
        candidates = get!(() -> Dict{Int,Symbol}[], groups, rhs)
        k = findfirst(g -> !haskey(g, i), candidates)
        if k === nothing
            push!(candidates, Dict{Int,Symbol}())
            k = length(candidates)
            leaders[name] = candidates[k]
        end
        candidates[k][i] = name
    end
    out = Dict{Symbol,Tuple{Tuple,Any}}()
    for (leader, members) in leaders
        rhs, _ = _destructured_read(rewritten[leader])
        width = _destructured_width(rhs, maximum(keys(members)))
        width === nothing && continue
        targets = Tuple(get(members, i, Symbol(:_rkppl_, leader, :_unused_, i))
            for i in 1:width)
        out[leader] = (targets, rhs)
        for name in values(members)
            name === leader || (out[name] = ((), nothing))
        end
    end
    return out
end

# How many names a reassembled destructuring statement binds, or `nothing`
# to keep its element reads: a multi-output `KernelSpec` binds its whole WANT
# boundary (more reads than ports keep Julia's `BoundsError` at the read); any
# other call binds up to its last read, when that is past the first.
function _destructured_width(rhs::Expr, last::Int)
    spec = _called_kernel_spec(rhs)
    if spec !== nothing
        any(a -> Meta.isexpr(a, (:parameters, :kw, Symbol("..."))), rhs.args[2:end]) &&
            return nothing
        width = length(ReactiveKernels.outputs(spec))
        return width > 1 && last <= width ? width : nothing
    end
    return last > 1 ? last : nothing
end

function _called_kernel_spec(rhs::Expr)
    head = rhs.args[1]
    head isa GlobalRef && isdefined(head.mod, head.name) || return nothing
    value = getglobal(head.mod, head.name)
    return value isa KernelSpec ? value : nothing
end

# A retained plate column over a value whose extent binding supplied
# (`_bind_plate_extents!`) iterates `1:extent`, a data lane, instead of the
# live value's indices.
function _bound_extent_indices(name::Symbol, ex, plan::StructuralPlan)
    # Private cell-local columns share the public columns' authored domain.
    # Reuse its bound extent here too, or a data-only private column would
    # depend on a live value merely to obtain its indices.
    it = _value_plate_iterator(name, ex; include_generated = true)
    it === nothing && return ex
    input = _value_extent_input(it)
    _symbol_haskey(plan.columns, input) && !_symbol_haskey(plan.columns, it.args[2]) || return ex
    call = ex.args[1]
    domain = Expr(:call, :(:), 1, input)
    indices = Expr(:call, GlobalRef(Base, :collect), domain)
    # A generated cell-position lookup uses the same domain as its plate.
    # Leaving the old iterator here would read a sampled value merely to
    # address the cell's data-only shape and prior arguments.
    function positions(x)
        x isa Expr || return x
        x.head in (:quote, :inert) && return x
        if Meta.isexpr(x, :call, 3) &&
                x.args[1] == GlobalRef(@__MODULE__, :_ppl_cell_scan_position) && x.args[2] == it
            # The rewritten domain is 1:extent, so position equals index,
            # including when the domain is empty (no first-element read).
            return x.args[3]
        end
        Expr(x.head, map(positions, x.args)...)
    end
    return Expr(:do, Expr(:call, call.args[1], indices, call.args[3:end]...), positions(ex.args[2]))
end

# The generated scope's `logistic` names a distribution kernel. Values
# use the inverse-logit function, including inside reductions.
_value_math_rewrite(ex) = ex
function _value_math_rewrite(ex::Expr)
    args = Any[_value_math_rewrite(a) for a in ex.args]
    if ex.head in (:call, :.) && !isempty(args) && args[1] === :logistic
        args[1] = :_ppl_logistic
    end
    return Expr(ex.head, args...)
end

# A unit-interval sampled parameter has two exact representations in the
# built graph: its rounded constrained value and its source logit coordinate.
# Only a call to the resolved LogExpFunctions.logit on that sampled value
# selects the latter. Other functions and arbitrary probability expressions
# keep their authored operations.
function _unit_sample_coordinate(layout::LayoutTable, name::Symbol)
    for e in layout.entries
        e.kind === :sampled && e.name === name || continue
        # The rewrite below would depend on a data-derived bound's value.
        e.bound_reads === (nothing, nothing) || return nothing
        (e.transform === :logistic ||
            (e.transform === :interval && e.lo isa Real && e.hi isa Real &&
                iszero(e.lo) && isone(e.hi))) ||
            return nothing
        return coordinate_read(e.offset)
    end
    return nothing
end

_unit_logit_rewrite(ex, ::LayoutTable) = ex
function _unit_logit_rewrite(ex::Expr, layout::LayoutTable)
    # Do not rewrite a lexically scoped local that happens to share a sampled
    # parameter's name.
    ex.head in (:do, :->, :function, :let) && return ex
    if ex.head === :call && length(ex.args) == 2 &&
            ex.args[1] isa GlobalRef && ex.args[1].name === :logit &&
            isdefined(ex.args[1].mod, :logit) &&
            getglobal(ex.args[1].mod, :logit) === logit &&
            ex.args[2] isa Symbol
        coord = _unit_sample_coordinate(layout, ex.args[2])
        coord === nothing || return coord
    end
    return Expr(ex.head, Any[_unit_logit_rewrite(a, layout) for a in ex.args]...)
end

function _unit_complement_logit(plan::StructuralPlan, zi)
    zi isa Symbol || return nothing
    for a in plan.assignments
        a.name === zi || continue
        ex = a.expr
        ex isa Expr && ex.head === :call && length(ex.args) == 3 || return nothing
        f = ex.args[1]
        (f === :- || (f isa GlobalRef && f.mod === Base && f.name === :-)) ||
            return nothing
        ex.args[2] isa Real && isone(ex.args[2]) || return nothing
        ex.args[3] isa Symbol || return nothing
        coord = _unit_sample_coordinate(assign_layout(plan), ex.args[3])
        return coord === nothing ? nothing : :(-$coord)
    end
    return nothing
end

# Functions as values: a data-only module call nested in a parameter-
# dependent statement — a data-only definition inlined into the call that
# consumes it (`reads = f(g(s), b)`), or a gathered `(b .* g(gx))[oi]` —
# becomes its own statement. Preparation's `bound=` folding then
# evaluates it once, outside the differentiated program, rather than on
# every evaluation inside it. Only value compositions are entered: an
# operand of a lazy branch, a loop or a generator keeps its own
# evaluation (snag `interpolated-err-41772e14`).
function _split_data_calls!(stmts::Vector{Expr}, name::Symbol, ex,
        dataonly::Set{Symbol}; taken = Set{Symbol}(), prefix = :_ppl_data_)
    count = 0
    function walk(node)
        node isa Expr || return node
        _is_plate_column_expr(node) && return node
        if node.head in (:call, :ref, :.) && !_constructed_endpoint_call(node) &&
                _contains_module_call(node) &&
                _expr_value_symbols(node) ⊆ dataonly
            count += 1
            tmp = Symbol(prefix, name, :_, count)
            while tmp in taken
                count += 1
                tmp = Symbol(prefix, name, :_, count)
            end
            push!(taken, tmp)
            push!(stmts, :($(tmp) = $(node)))
            return tmp
        end
        if node.head === :call
            head = node.args[1]
            if _constructed_endpoint_head(head)
                constructor = head.args[1]
                # Owner arguments are value positions. Keep the constructor
                # itself for RK's endpoint splicer, while folding data-only
                # helper calls inside its arguments at preparation.
                owner = Expr(:call, constructor.args[1],
                    map(walk, constructor.args[2:end])...)
                head = Expr(:., owner, head.args[2])
            end
            return Expr(:call, head, map(walk, node.args[2:end])...)
        elseif node.head === :. && length(node.args) == 2 &&
                Meta.isexpr(node.args[2], :tuple)
            return Expr(:., node.args[1],
                Expr(:tuple, map(walk, node.args[2].args)...))
        elseif node.head === :kw && length(node.args) == 2
            return Expr(:kw, node.args[1], walk(node.args[2]))
        elseif node.head in (:ref, :parameters, :tuple, :vect)
            return Expr(node.head, map(walk, node.args)...)
        end
        return node
    end
    return walk(ex)
end

# Each predictor's value is the graph node named after the predictor: the
# authored definition it lowers (`mu = a .+ b .* x` emits `mu`), or the
# fresh name the lowering gave an inline one (`y_eta`).
function _predictor_plate_addition(plan::StructuralPlan, pred::PredictorSpec,
        terms, rows::Bool)
    rows && return false
    length(terms) > 1 && length(terms) == length(pred.terms) || return false
    _broadcast_affine(plan, pred) || return false
    # One plate needs one row count: responses observing different rows
    # through a shared predictor keep its ordinary broadcast.
    located = unique!([_response_rows(plan, r) for r in plan.responses
        if _response_uses_predictor(r, pred.name)])
    length(located) == 1 || return false
    n = only(located)
    axes = map(pred.terms) do t
        t.kind === InterceptTerm && return Any[]
        t.kind in (OffsetTerm, FactorTerm) && length(t.columns) == 1 &&
            return _value_axes(plan, only(t.columns); data_axes = true)
        # Multiplying the design by its coefficient vector preserves its row
        # axis. The hcat and its Float64 conversion still run once at binding.
        if t.kind === MatrixTerm && !isempty(t.columns) &&
                all(c -> _value_axes(plan, c; data_axes = true) == Any[n], t.columns)
            return Any[n]
        end
        t.kind === ComposedTerm &&
            return _value_axes(plan, _composed_expr(plan, pred, t);
                data_axes = true)
        return nothing
    end
    any(a -> a == Any[n], axes) &&
        all(a -> a == Any[] || a == Any[n], axes)
end

function _predictor_statements(plan::StructuralPlan)
    stmts = Expr[]
    for pred in plan.predictors
        shape = design_shape(pred, plan.columns; levelmaps = plan.levelmaps,
            matrices = plan.matrices)
        lp = pred.name
        if _scalar_column_plate_eligible(plan, pred, shape)
            coef = _affine_block_name(pred)
            inputs = Any[]
            formals = Symbol[]
            cell_terms = Any[]
            k = 1
            for b in shape.blocks
                if b.kind === OffsetTerm
                    offset = _dovar(length(formals) + 1)
                    push!(inputs, b.column)
                    push!(formals, offset)
                    push!(cell_terms, offset)
                    continue
                end
                c = _dovar(length(formals) + 1)
                push!(inputs, _coef_coord(coef, k))
                push!(formals, c)
                k += 1
                if b.kind === InterceptTerm
                    push!(cell_terms, c)
                else
                    x = _dovar(length(formals) + 1)
                    push!(inputs, b.column)
                    push!(formals, x)
                    push!(cell_terms, :($c * $x))
                end
            end
            cell = foldl((a, b) -> :($a + $b), cell_terms)
            rhs = Expr(:do, Expr(:call, :plate, inputs...),
                Expr(:->, Expr(:tuple, formals...), Expr(:block, cell)))
            push!(stmts, :($lp = $rhs))
            continue
        end
        terms = Any[]
        if _broadcast_affine(plan, pred)
            append!(terms, _affine_block_terms!(stmts, plan, pred, shape))
        elseif shape.width > 0
            push!(terms, :($(design_name(pred.name)) * $(_affine_block_name(pred))))
        end
        if any(b -> b.kind === OffsetTerm, shape.blocks)
            push!(terms, offset_name(pred.name))
        end
        # A latent term contributes the per-cell latent VECTOR directly
        # (identity design): `lp = theta` on its own, or added to fixed-effect
        # design/offset terms for a random-intercept-plus-covariates predictor.
        for b in shape.blocks
            b.kind === LatentTerm && push!(terms, b.column)
        end
        # A scan summand contributes its state's direct scaled expression
        # (`state .* coef`, SB's `ar` latent path with its free beta),
        # resolved from the TERMS like any summand.
        for t in pred.terms
            t.kind === ScanSummandTerm &&
                push!(terms, _scan_summand_expr(plan, pred, t))
        end
        # A composed term evaluates its combination tree in-graph:
        # sub-predictors resolve to their LP nodes (emitted above —
        # contract orders subs first), scalars to their constrained
        # locals (params constrained above, assignments emitted above).
        # Plain broadcast math: ordinary reverse mode on every backend.
        rows = false
        for t in pred.terms
            t.kind === ComposedTerm || continue
            ex = _composed_expr(plan, pred, t)
            rows |= _composed_needs_rows(plan, pred, t, ex)
            push!(terms, ex)
        end
        # Degenerate (e.g. single-level-factor-only) predictors carry a scalar
        # zero LP, which broadcasts everywhere a vector LP would.
        rhs = isempty(terms) ? :(0.0) : foldl((a, b) -> :($a .+ $b), terms)
        # A known one-axis predictor can add its summands per observation.
        # The authored plate then composes with a sole plate consumer, so the
        # intermediate predictor vector need not be materialized. Require a
        # bound rank/extent proof for every summand and keep scalar and
        # row-expanding predictors on their existing broadcast path.
        if _predictor_plate_addition(plan, pred, terms, rows)
            formals = [_dovar(i) for i in eachindex(terms)]
            cell = foldl((a, b) -> Expr(:call, :+, a, b), formals)
            rhs = Expr(:do, Expr(:call, :plate, terms...),
                Expr(:->, Expr(:tuple, formals...), Expr(:block, cell)))
        end
        # Full-length vector plans read one location entry per row. A value
        # of unknown shape gets those rows once, as Julia broadcasting
        # against the rows would, rather than a ones vector per summand.
        # A value of known extent other than the rows (a one-entry declared
        # array) broadcasts to them directly: its type then does not depend
        # on `_ppl_rows`'s run-time length test.
        if rows
            n = _located_rows_source(plan, pred)
            if _known_row_mismatch(plan, pred, rhs)
                rhs = Expr(:call, :.*, Expr(:call, :ones, n), rhs)
            else
                # The value gets its rows apart from its own computation, so
                # a cell computes that at its rows (`_ppl_rows_at`).
                if rhs isa Expr
                    summed = Symbol(:_ppl_located_, lp)
                    push!(stmts, :($summed = $rhs))
                    rhs = summed
                end
                rhs = Expr(:call, GlobalRef(@__MODULE__, :_ppl_rows), rhs, n)
            end
        end
        # A proven scalar declares its type, so plates statically read it
        # as a shared argument rather than through a runtime axis test.
        push!(stmts, _predictor_value_type(plan, pred) === :Number &&
            _scalar_valued_predictor(plan, pred) ?
            :($lp::Number = $rhs) : :($lp = $rhs))
    end
    return stmts
end

# Scalar coefficient-coordinate read (`coef[k]`, the `coordinate_read` shape
# over a coefficient block rather than the packed vector).
_coef_coord(coef::Symbol, k::Int) = :($coef[$k])

# A factor code selects one effect. When the declared axis can omit a row,
# index a table whose first entry is the zero effect and the remaining entries
# are the declared coefficients. This also handles an empty coefficient table.
function _factor_gather!(pre, plan, pred, term, block, value, i)
    codes = Symbol(:_ppl_lvx_, pred.name, :_, block.column, :_factor_, i)
    lookup = :(_declared_codes($(block.column), $(block.axis)))
    if !_factor_axis_covers_rows(plan, pred, term)
        push!(lookup.args, 1)
        value = Expr(:call, GlobalRef(Base, :vcat), 0.0, value)
    end
    if !(value isa Symbol)
        table = Symbol(:_ppl_effects_, pred.name, :_, i)
        push!(pre, :($table = $value))
        value = table
    end
    push!(pre, :($codes = $lookup))
    # A plate may borrow this named gather when its consumers read entries.
    gathered = Symbol(:_ppl_gathered_, pred.name, :_, i)
    push!(pre, :($gathered = $value[$codes]))
    return gathered
end

# Keep the authored broadcast axes of each affine block. Beside a factor,
# declared parameters are read at their own nodes, and a legacy
# PopulationPrior owns a packed block whose next coordinates each of its
# terms reads. Without a factor the predictor reads its declared coefficients
# as positions of its view of the packed point (`_affine_block_name`).
#
# The two reads are the same value but not the same program for a
# partitioned cell query: a view of the packed point stays at rows, while a
# scalar node becomes part of the cached shared prefix, whose coordinates
# invalidate the cache and cannot move under a live cell pass
# (test_cell_shared.jl, "A prefix reads only some shared coordinates"). The
# bound least-squares statistics read either form: a position of a live
# vector is a live coefficient like a live number.
function _affine_block_terms!(pre, plan, pred, shape)
    has_factors = _has_factor_terms(pred)
    coef = has_factors ? block_name(pred.name) : _affine_block_name(pred)
    terms = Any[]
    offset = 0
    for (i, (t, b)) in enumerate(zip(pred.terms, shape.blocks))
        t.kind in (InterceptTerm, ContinuousTerm, FactorTerm, MatrixTerm) || continue
        declared = has_factors && _parameter_term(t)
        value = if declared
            t.options.parameter
        elseif t.kind === FactorTerm && b.width == 0
            # A zero-width legacy block has no packed layout entry.
            :(Float64[])
        else
            first = _read_add(offset, 1)
            width = t.kind === FactorTerm ? _read_length(b.axis) : b.width
            offset = _read_add(offset, width)
            t.kind in (FactorTerm, MatrixTerm) ? :(view($coef, $first:$offset)) :
                :($coef[$first])
        end
        term = if t.kind === FactorTerm
            _factor_gather!(pre, plan, pred, t, b, value, i)
        elseif t.kind === MatrixTerm
            design = _matrix_block_expr(b, _predictor_rows_source(plan, pred.name))
            :($design * $value)
        elseif t.kind === ContinuousTerm
            :($(b.column) .* $value)
        else
            value
        end
        push!(terms, declared && t.options.sign == -1 ? :(.-($term)) : term)
    end
    return terms
end

function _scan_summand_expr(plan::StructuralPlan, pred::PredictorSpec, t::TermSpec)
    o = t.options
    any(s -> _symbol_in(o.scan_id, s.states), plan.scans) || throw(ContractValidationError(
        "[generator] scan summand in predictor $(pred.name) addresses " *
        "unknown scan :$(o.scan_id)"))
    o.coef === nothing && return o.scan_id
    _symbol_in(o.coef, _union_names(plan)) || throw(ContractValidationError(
        "[generator] scan summand coef :$(o.coef) is not a scalar name"))
    return Expr(:call, :.*, o.scan_id, o.coef)
end

const _COMPOSED_MAP_EMIT = Dict{Symbol,Symbol}(:exp => :exp,
    :logistic => :_ppl_logistic, :normcdf => :_ppl_normcdf,
    :cexpexp => :_ppl_cexpexp)

_composed_map_emit(f::Symbol) = get(_COMPOSED_MAP_EMIT, f, f)
_composed_map_emit(f) = f

"""Rewrite a composed tree to in-graph nodes (contract validated it)."""
function _composed_rewrite(node, subs::Vector{Symbol}, plan::StructuralPlan,
        pred::Symbol)
    if _is_plate_column_expr(node)
        original = node
        node = _guard_missing_observation_argument(pred, node, plan, plan.columns)
        lifted = _selected_elementwise_plate(node, plan)
        lifted === node || return _value_math_rewrite(lifted)
        value = Expr(:do, Expr(:call, :plate, node.args[1].args[2:end]...),
            node.args[2])
        return node !== original && _guarded_argument_is_bound(node, plan.columns) ?
            _concrete_guarded_argument(value) : value
    end
    if node isa Symbol
        _symbol_in(node, subs) || return node
        any(p -> p.name === node, plan.predictors) || throw(ContractValidationError(
            "[generator] composed term in predictor $pred addresses " *
            "unknown sub-predictor $node"))
        return node
    end
    # Dotted map `f.(x, ...)`: `Expr(:., f, Expr(:tuple, x, ...))`, the
    # map renamed to its generated-module math binding.
    node.head === :. && return Expr(:., _composed_map_emit(node.args[1]),
        Expr(:tuple, (_composed_rewrite(a, subs, plan, pred)
            for a in node.args[2].args)...))
    return Expr(node.head, node.args[1],
        (_composed_rewrite(a, subs, plan, pred) for a in node.args[2:end])...)
end

_composed_expr(plan::StructuralPlan, pred::PredictorSpec, t::TermSpec) =
    _composed_rewrite(t.options.tree, t.options.subs, plan, pred.name)

# A composition reading no sub-predictor and no column has no row axis of
# its own, and neither does one whose columns are proven scalars (a scalar
# definition another definition also reads, `la = a; l = exp(la)`, is a
# retained value read by name). Scalar shape is retained when observation
# operands need broadcasting; ordinary full-length vector plans, such as a
# plan with a design matrix, scan or latent plate, give it the location's rows.
function _composed_needs_rows(plan::StructuralPlan, pred::PredictorSpec,
        t::TermSpec, ex)
    # A predictor used only as a shared graph-law keyword has its own value
    # shape; there is no observation domain to expand it over.
    isempty(_located_responses(plan, pred.name)) && return false
    !_is_plate_column_expr(ex) && isempty(t.options.subs) &&
        all(c -> _proven_scalar(plan, c), t.columns) &&
        !_broadcast_affine(plan, pred) || return false
    # A composed scalar leaf can be a full-row view of an observation matrix.
    # Its derived column already has the response row axis; normalizing it again
    # adds a runtime union of the view and broadcast fallback to every plate.
    if ex isa Symbol
        i = findfirst(a -> a.name === ex, plan.assignments)
        i !== nothing && _full_observation_view(plan, plan.assignments[i].expr) &&
            return false
        i !== nothing && _authored_plate_result(plan.assignments[i].expr) &&
            return false
        # In an array-valued observation cell, an indexed location loc[i]
        # already supplies the outer lane. Sizing it from the response
        # would make even a predictive cut depend on the omitted values.
        if !isempty(plan.cell_broadcasts)
            located = _located_responses(plan, pred.name)
            !isempty(located) && all(r -> _cell_broadcast_response(plan, r) &&
                ex in plan.cell_broadcasts[r.response], located) && return false
        end
    end
    # A value with the located responses' own axes (a declared array
    # `theta[axes(y, 1)]` read whole by `Normal.(theta, s)`) already holds
    # one entry per row. It reads in place, as `_ppl_rows` would return it,
    # without that call's run-time choice between it and a broadcast copy.
    _has_located_axes(plan, pred, ex) && return false
    return true
end

function _has_located_axes(plan::StructuralPlan, pred::PredictorSpec, ex)
    a = _known_axes(plan, ex)
    a === nothing && return false
    located = _located_responses(plan, pred.name)
    return !isempty(located) && all(located) do r
        haskey(plan.columns, r.response) && r.range === nothing &&
            _value_axes(plan, r.response; data_axes = true) == a
    end
end

# A value whose known extent is not the location's rows (a one-entry
# declared array), so `_ppl_rows` would always take its broadcast branch.
function _known_row_mismatch(plan::StructuralPlan, pred::PredictorSpec, ex)
    a = _known_axes(plan, ex)
    return a !== nothing && prod(a) != _located_rows(plan, pred)
end

# The bound integer axes of an array value, or `nothing` when a scalar,
# unbound or of unknown shape.
function _known_axes(plan::StructuralPlan, ex)
    isbound(plan) || return nothing
    a = _value_axes(plan, ex; data_axes = true)
    a isa Vector && !isempty(a) && all(d -> d isa Int, a) || return nothing
    return a
end

# A called @kernel whose single result is an authored plate already has an
# array axis. Keeping that result directly in the observation lets RK compose
# its plate into a queried cell; wrapping it in `_ppl_rows` would make the
# entire plate an input to a separate recipe and force every row to run.
function _authored_plate_result(ex)
    Meta.isexpr(ex, :call) || return false
    fn = ex.args[1]
    fn isa GlobalRef && isdefined(fn.mod, fn.name) || return false
    spec = getfield(fn.mod, fn.name)
    spec isa KernelSpec || return false
    wants = outputs(spec)
    length(wants) == 1 || return false
    graph = kernel_graph(spec)
    producers = ReactiveKernels.producers_of(graph, only(wants).id)
    length(producers) == 1 || return false
    try
        plate_body(graph.recipes[only(producers)])
        return true
    catch err
        err isa ArgumentError || rethrow()
        return false
    end
end

function _full_observation_view(plan::StructuralPlan, ex)
    Meta.isexpr(ex, :call, 4) || return false
    f = ex.args[1]
    (f isa GlobalRef && f.name === :view && isdefined(f.mod, f.name) &&
        getfield(f.mod, f.name) === Base.view) ||
        return false
    axis = ex.args[3]
    (axis === :(:) || axis isa GlobalRef && axis.name === Symbol(":")) ||
        return false
    base = ex.args[2]
    base isa Symbol && any(d -> d.name === base, plan.derived) &&
        _is_matrix_value(base, plan) || return false
    return _is_observation_slice(plan, Expr(:ref, base, :(:), ex.args[4]))
end

# The responses a predictor locates: those reading it directly and, for a
# composed predictor's sub-predictor (`th` in `mu = be .* th`), those its
# reader locates, since the combination is elementwise over their rows.
function _located_responses(plan::StructuralPlan, name::Symbol,
        seen::Set{Symbol} = Set{Symbol}())
    name in seen && return LikelihoodSpec[]
    push!(seen, name)
    located = LikelihoodSpec[r for r in plan.responses
        if _response_uses_predictor(r, name)]
    for p in plan.predictors, t in p.terms
        t.kind === ComposedTerm && name in t.options.subs || continue
        for r in _located_responses(plan, p.name, seen)
            any(l -> l === r, located) || push!(located, r)
        end
    end
    return located
end

# Rows of the responses a predictor locates — their own observation axis,
# which is not `n_obs` when responses observe different rows.
function _located_rows(plan::StructuralPlan, pred::PredictorSpec)
    rows = unique!([_response_rows(plan, r)
        for r in _located_responses(plan, pred.name)])
    length(rows) == 1 || throw(ContractValidationError("[generator] " *
        "predictor $(pred.name) locates responses with rows $rows " *
        "(one row count per scalar-valued predictor)"))
    return only(rows)
end

# Row counts as graph source. A row count the lowering resolved from the
# bound data is emitted as `_observation_rows(anchors...)` over those same
# bound values, never as the build's number, so a built graph evaluates any
# binding of its program (snag rkppl-opaque-loc-37de7b80). The anchors
# mirror the row resolvers (`_located_rows`, `_response_rows`,
# `_value_rows`), which keep validating and measuring; `_rows_source`
# checks that the call reproduces their count on this binding. A count no
# bound value carries (no data anchor) stays a literal.
function _rows_source(n::Int, anchors::Vector)
    isempty(anchors) && return n
    values = Any[last(a) for a in anchors]
    _observation_rows_compatible(values) && _observation_rows(values...) == n ||
        return n
    return Expr(:call, GlobalRef(@__MODULE__, :_observation_rows),
        Any[first(a) for a in anchors]...)
end

_located_rows_source(plan::StructuralPlan, pred::PredictorSpec) =
    _rows_source(_located_rows(plan, pred), _response_rows_anchors(plan,
        first(_located_responses(plan, pred.name))))

_response_rows_source(plan::StructuralPlan, r::LikelihoodSpec) =
    _rows_source(_response_rows(plan, r), _response_rows_anchors(plan, r))

_predictor_rows_source(plan::StructuralPlan, name::Symbol) =
    _rows_source(_predictor_rows(plan, name), _value_rows_anchors(plan, name))

# The bound values `_value_rows` measures: the value itself when bound, else
# the per-observation columns it reads, else the rows of the responses that
# read it (of every response, when none does).
function _value_rows_anchors(plan::StructuralPlan, name::Symbol)
    haskey(plan.columns, name) && return Any[_column_anchor(plan, name)]
    reads = _response_reads(plan, name, _row_columns(plan))
    isempty(reads) || return Any[_column_anchor(plan, c) for c in sort!(collect(reads))]
    names = Set{Symbol}([name])
    users = [r for r in plan.responses if name in _response_reads(plan, r, names)]
    isempty(users) && (users = plan.responses)
    isempty(users) && return Any[]
    return _response_rows_anchors(plan, first(users))
end

_column_anchor(plan::StructuralPlan, c::Symbol) = c => plan.columns[c]

# A ranged response's selection, as its likelihood statements index it.
_selection_anchor(plan::StructuralPlan, r::LikelihoodSpec) =
    Expr(:ref, r.response, _range_index_expr(r), r.range.args[3:end]...) =>
        _selected_response_column(plan, r)

_range_index_expr(r::LikelihoodSpec) = r.range.args[2] === :(:) ?
    Expr(:call, :eachindex, r.response) : r.range.args[2]

# The program's indices of a ranged response: the bound input when the loop
# runs over the response's own indices (`_bind_response_range_indices!`).
function _range_index_read(plan::StructuralPlan, r::LikelihoodSpec)
    input = _response_range_input(r.label)
    haskey(plan.columns, input) && return input
    return :(collect($(_range_index_expr(r))))
end

# The bound values whose broadcast rows `_response_rows` measures: the
# response (or its selection) and the per-observation columns its
# broadcast domain reads; structured responses keep their row contract.
function _response_rows_anchors(plan::StructuralPlan, r::LikelihoodSpec)
    if !_uses_structured_observation_axes(plan) && haskey(plan.columns, r.response) &&
            _observation_axes(plan) !== nothing
        modelvals, managed = _axis_exempt_columns(plan)
        perobs = Set{Symbol}(k for (k, v) in plan.columns
            if k ∉ modelvals && k ∉ managed && v isa AbstractArray)
        head = r.range isa Expr ? _selection_anchor(plan, r) :
            _column_anchor(plan, r.response)
        # Indexed operands are validated to the selection's own axis.
        r.range isa Expr && r.response in plan.indexed_observations && return Any[head]
        reads = _response_reads(plan, r, perobs)
        values = r.range isa Expr ?
            _response_reads(plan, _with(r; range = nothing), perobs) : reads
        return Any[head; [_column_anchor(plan, c)
            for c in sort!(collect(setdiff(reads, (r.response,)))) if c in values]]
    end
    r.range isa Expr && return Any[_selection_anchor(plan, r)]
    r.mi_jobs === nothing && haskey(plan.columns, r.response) &&
        return Any[_column_anchor(plan, r.response)]
    reads = _response_reads(plan, r, _row_columns(plan))
    return Any[_column_anchor(plan, c) for c in sort!(collect(reads))]
end



_lik_name(label::Symbol) = Symbol(:_ppl_lik_, label)

# A stopping-ratio response observes one lane per visited stage, built from
# the bound levels and threshold lengths, or from the levels alone over
# thresholds the model computes. Evidence, and computed thresholds beside
# threshold effects, take one lane per observation instead, through the
# helper that retains the stage loop.
_ordinal_stage_lanes(plan, r) = r.family === OrdinalFam &&
    r.ordinal_structure === :stopping && r.evidence.kind === :none &&
    !(_computed_thresholds(plan, r) &&
        (r.threshold_effects !== nothing || !isempty(r.threshold_columns)))
# Whether those lanes visit any stage: over computed thresholds every level
# visits its own.
_ordinal_has_stages(plan, r) = _computed_thresholds(plan, r) || r.n_levels > 1

function _ordinal_pointwise_stmts(r, plan; grouped = false)
    pw = _pw_name(r.label)
    if !(_ordinal_stage_lanes(plan, r) && _ordinal_has_stages(plan, r) &&
            (_response_rows(plan, r) == 0 || _has_observed_response(plan, r)))
        return Expr[], pw
    end
    # A stopping-ratio lane represents a visited stage. Zero-threshold
    # observations visit no stage; the padded prefix also covers these.
    ends = Symbol(pw, :_ends)
    cumulative = Symbol(pw, :_cumulative)
    values = Symbol(pw, :_observations)
    observed = !grouped && r.range isa Expr ? Symbol(:_ppl_range_response_, r.label) :
        !grouped && r.mi_jobs !== nothing ? Symbol(:_ppl_mi_response_, r.label) : r.response
    endexpr = if _computed_thresholds(plan, r)
        # Observation i has a lane for each of its stages 1..y[i].
        :(cumsum($observed))
    elseif r.thresholds isa ThresholdRows
        # Stage membership is prepared after any response selection.
        obs = _stage_lane(r.label, :obs)
        :(searchsortedlast.(Ref($obs), eachindex($observed)))
    else
        levels = _ordinal_read_levels(plan, r)
        stages = _group_thresholds(plan, r) ? :(length($(r.thresholds))) :
            levels isa Int ? levels - 1 : :($levels - 1)
        :(cumsum(min.($observed, $stages)))
    end
    return Expr[:($ends = $endexpr),
        :($cumulative = vcat(0.0, cumsum($pw))[$ends .+ 1]),
        :($values = $cumulative .- vcat(0.0, $cumulative)[1:end-1])], values
end

function _likelihood_statements(plan::StructuralPlan, layout; gathers,
        upstream::Vector{Expr} = Expr[])
    stmts = Expr[]
    terms = Any[]
    points = Pair{Symbol,Any}[]
    arguments = Pair{Symbol,Any}[]
    laws = Pair{Symbol,Any}[]
    latents = Pair{Symbol,Any}[]
    uncovered_latents = Symbol[]
    for r in plan.responses
        _whole_response_range(plan, r) && (r = _with(r; range = nothing))
        # A cell-broadcast response observes every entry within each
        # selected index's array.
        rs = _cell_broadcast_response(plan, r) ?
            _cell_broadcast_stmts(r, plan,
                _response_likelihood_stmts(_with(r; range = nothing), plan), upstream) :
            _response_likelihood_stmts(r, plan)
        append!(stmts, rs)
        args = _observation_arguments(r, plan, rs)
        public_name = _observation_name(plan, r.response)
        args === nothing || push!(arguments, public_name => args)
        law = _law_entry(r, plan, rs)
        law === nothing || push!(laws, public_name => law)
        _membership_entry!(latents, uncovered_latents, r, rs)
        push!(terms, _lik_name(r.label))
        pw = _pw_name(r.label)
        if !_cell_broadcast_response(plan, r)
            pointstmts, pw = _ordinal_pointwise_stmts(r, plan)
            append!(stmts, pointstmts)
        end
        push!(points, public_name => pw)
    end
    for p in plan.external_observations
        observation = get(p.args, :observation, p.name)
        selected = observation === p.name ? p.name :
            Symbol(:_ppl_external_observed_, p.name)
        selection = observation === p.name ? Expr[] : Expr[:($selected = $observation)]
        # Presence is bound data beside the owned observation
        # (`_prepare_missing_external_observation!`), selected as it is.
        present = _observed_mask_name(p.name)
        if !haskey(plan.columns, present)
            present = nothing
        elseif observation !== p.name
            mask = present
            present = Symbol(:_ppl_external_present_, p.name)
            push!(selection, :($present = $(Expr(:ref, mask, observation.args[2:end]...))))
        end
        ps = _external_density_statements(p; observation=selected, present)
        # Select the authored observation axis before entering a grouped
        # cell. Its inner observations must not reuse those outer indices.
        append!(stmts, selection)
        append!(stmts, _cell_broadcast_observation(plan, p.name) ?
            _cell_broadcast_stmts(p, plan, ps, vcat(upstream, selection)) : ps)
        _hidden_state_entry!(stmts, latents, uncovered_latents, plan, p)
        push!(terms, Symbol(:_ppl_prior_, p.name))
        # An undotted observation is one whole-event density.
        push!(points, _observation_name(plan, p.name) => Symbol(
            p.args.broadcast ? :_ppl_pw_prior_ : :_ppl_prior_, p.name))
    end
    observed = _density_selection(plan, n -> n in plan.conditioned)
    _factor_density_statements!(stmts, terms, observed; context = plan, pointwise = points)
    _parameter_prior_statements!(stmts, terms, observed, layout;
        prefix = :_ppl_condition_, group_scalars = false)
    for p in observed.parameters
        push!(points, p.name => Symbol(
            p.family === :external && p.args.broadcast ? :_ppl_pw_prior_ : :_ppl_prior_, p.name))
        p.family === :external &&
            _hidden_state_entry!(stmts, latents, uncovered_latents, plan, p)
    end
    for p in observed.vector_parameters
        _vector_parameter_prior_stmts!(stmts, terms, plan, p)
        value = p.family === :vector_normal ?
            (p.size == 0 ? :(zeros(0)) : Symbol(:_ppl_pw_prior_, p.name)) :
            Symbol(:_ppl_prior_, p.name)
        push!(points, p.name => value)
    end
    for p in observed.plate_parameters
        if p.family === :external
            append!(stmts, _external_density_statements(p))
            _hidden_state_entry!(stmts, latents, uncovered_latents, plan, p)
            push!(terms, Symbol(:_ppl_prior_, p.name))
        else
            _vector_prior_stmts!(stmts, terms, p.name, p.family, p.args,
                p.support_override; conditioned = true, rows = _plate_rows(plan, p),
                float64_inputs = _float64_inputs(plan, values(p.args)))
        end
        push!(points, p.name => Symbol(:_ppl_pw_prior_, p.name))
    end
    _array_prior_stmts!(stmts, terms, observed, gathers; context = plan, pointwise = points,
        layout)
    _declare_observation_densities!(stmts, points)
    push!(stmts, :(likelihood::Float64 = $(_sum_terms(terms))))
    names = first.(points)
    length(unique(names)) == length(names) || throw(ContractValidationError(
        "[query] pointwise observation names must be unique, got $names"))
    values = isempty(points) ? :(NamedTuple()) :
        Expr(:tuple, (Expr(:(=), name, value) for (name, value) in points)...)
    push!(stmts, Expr(:(=), :pointwise, values))
    push!(stmts, _observations_statement(points, arguments))
    push!(stmts, _predictive_statement(points, laws))
    _latents_statement!(stmts, latents, uncovered_latents)
    return stmts
end

# The original location-scale fields of `:observations` are read off
# the response's final pointwise plate, whose inputs 1-2 are always the
# response and its location (`_plate_sum_stmts`); these families thread a
# non-literal scale as input 3 (`_scale_plate_arg`). Range selection, presence
# masks, evidence and weights rewrite or append inputs without moving these,
# so entry `i` of each argument belongs to entry `i` of the response's
# `:pointwise` densities. A location or scale shared by every observation stays
# a scalar.

function _observation_arguments(r::LikelihoodSpec, plan::StructuralPlan,
        rs::Vector{Expr})
    if _cell_broadcast_response(plan, r)
        name = _observation_argument_node(r)
        return any(st -> _assigned_name(st) === name, rs) ? name : nothing
    end
    inputs = _observation_argument_inputs(r, plan, rs)
    inputs === nothing && return nothing
    return _observation_tuple(inputs)
end

# The inverse link a definition's value is, by the head of its call.
_definition_link_of(head::Symbol) = get(_AUXILIARY_LINKS, head, nothing)
function _definition_link_of(head::GlobalRef)
    head == GlobalRef(PPLGeneratedModels, :_ppl_logistic) && return LogitLink
    name = _inverse_link_head(head)
    return name === nothing ? nothing : _AUXILIARY_LINKS[name]
end
_definition_link_of(head) = nothing

# The definition the model names for the natural value of a linked use: the
# inverse link over the one value the use's predictor reads (`sd = exp.(log_sd)`
# beside `y_scale_eta = log_sd`, `s = exp(ls)` beside `y_scale_eta = ls`).
# `nothing` when the model names none.
function _named_linked_value(plan::StructuralPlan, use::ScalePredictorRef)
    any(p -> p.name === use.predictor, plan.predictors) || return nothing
    term = _predictor(plan, use.predictor).terms
    length(term) == 1 || return nothing
    term = only(term)
    term.kind === ComposedTerm && term.options.tree isa Symbol || return nothing
    source = term.options.tree
    for definition in Iterators.flatten((plan.assignments, plan.derived))
        ex = definition.expr
        (_is_dotted_call(ex) || Meta.isexpr(ex, :call, 2)) || continue
        arguments = _is_dotted_call(ex) ? ex.args[2].args : ex.args[2:end]
        length(arguments) == 1 && only(arguments) === source || continue
        _definition_link_of(ex.args[1]) === use.link && return definition.name
    end
    return nothing
end

# The natural value of a link-space lane in the observation record: the
# definition the model names for it, or the inverse link written out. A lane
# that is not the whole predictor (a range, a mask) has no such definition.
function _linked_natural_value(plan::StructuralPlan, use::ScalePredictorRef, lane)
    name = lane === use.predictor ? _named_linked_value(plan, use) : nothing
    return name === nothing ? _inverse_link_expr(use.link, lane) : name
end

function _observation_argument_inputs(r::LikelihoodSpec, plan::StructuralPlan,
        rs::Vector{Expr})
    law = _location_scale_law(r.family)
    if law === nothing
        i = findlast(st -> _assigned_name(st) === _observation_argument_node(r), rs)
        i === nothing && return nothing
        return Pair{Symbol,Any}[f.args[1] => f.args[2] for f in rs[i].args[2].args]
    end
    pw = _pw_name(r.label)
    i = findlast(st -> Meta.isexpr(st, :(=), 2) && st.args[1] === pw, rs)
    i === nothing && return nothing
    rhs = rs[i].args[2]
    (Meta.isexpr(rhs, :do) && Meta.isexpr(rhs.args[1], :call) &&
        rhs.args[1].args[1] === :plate) || return nothing
    inputs = rhs.args[1].args[2:end]
    scale = r.scale isa Real ? r.scale : deepcopy(inputs[3])
    if r.scale isa ScalePredictorRef
        graph = getglobal(law.binding.mod, law.binding.name)
        port = _law_coordinate(graph, :scale, r.scale.link)
        port === :scale || (scale = _linked_natural_value(plan, r.scale, scale))
    end
    arguments = Pair{Symbol,Any}[:location => deepcopy(inputs[2]), :scale => scale]
    n = 2 + !(r.scale isa Real) + (r.nu !== nothing && !(r.nu isa Real))
    for (i, port) in enumerate(_location_scale_extra_ports(law))
        push!(arguments, port => deepcopy(inputs[n + i]))
    end
    return arguments
end

function _observations_statement(points::Vector{Pair{Symbol,Any}},
        arguments::Vector{Pair{Symbol,Any}})
    covered = Set(first.(arguments))
    missing = Tuple(name for (name, _) in points if !(name in covered))
    # A tuple literal of quoted names, so the printed program (`kernel_expr`)
    # parses back to the same call; a `QuoteNode` holding the tuple prints as
    # `$(QuoteNode(...))`, which `@kernel` cannot evaluate.
    isempty(missing) || return Expr(:(=), :_ppl_observations, Expr(:call,
        GlobalRef(@__MODULE__, :_ppl_observations_unsupported),
        Expr(:tuple, QuoteNode.(missing)...)))
    values = isempty(arguments) ? :(NamedTuple()) :
        Expr(:tuple, (Expr(:(=), name, value) for (name, value) in arguments)...)
    return Expr(:(=), :_ppl_observations, values)
end

_ppl_observations_unsupported(names::Tuple) = throw(ContractValidationError(
    "[query] :observations has no named distribution parameters for " *
    join(names, ", ")))

# A dotted `@plate` cell (`y[i] .~ D.(v[i], s)`) broadcasts over its own
# iteration's values, as Julia does. When the bound response holds one array
# per index, the response's ordinary statements run once per index inside an
# outer RK plate, giving RK's nested group and observation plates
# (`reactivekernels-use` §4e1). Values the cell reads per index, and values
# computed from them, supply that index's array or number; the cell reads
# every other value whole by closing over it. The pointwise result keeps the
# response's shape: one array of observation densities per index.
function _cell_broadcast_stmts(r::LikelihoodSpec, plan::StructuralPlan,
        stmts::Vector{Expr}, upstream::Vector{Expr})
    # The response's predictor nodes lie on its observation axis, here the
    # indices.
    pointstmts, pointvalue = _ordinal_pointwise_stmts(r, plan; grouped = true)
    arguments = _observation_argument_inputs(r, plan, stmts)
    # The flat tuple is rebuilt below from each parameter's group shape.
    stmts = filter(st -> _assigned_name(st) !== _observation_argument_node(r), stmts)
    return _cell_broadcast_group(plan, r.response, _lik_name(r.label), _pw_name(r.label),
        stmts, upstream, [p.name for p in plan.predictors],
        "response $(r.label) observes one array per index, and its $(r.family) statements";
        arguments,
        argument_node = _observation_argument_node(r), pointstmts, pointvalue,
        law = _law_name(r.label), selection = r)
end

# A caller-owned sampling RHS (`y[i] .~ LogDensity.(f, loc[i], s)`) in the
# same cell: its law, including a visible `KernelSpec` density, runs on each
# index's entries exactly as the flat observation plate runs on the entries
# of a numeric response.
function _cell_broadcast_stmts(p::SampledParameter, plan::StructuralPlan,
        stmts::Vector{Expr}, upstream::Vector{Expr})
    # Keep the outer cell even for an empty response: a constructor may read
    # per-group values, which must not become whole shared arguments merely
    # because this invocation has no groups.
    return _cell_broadcast_group(plan, p.name, Symbol(:_ppl_prior_, p.name),
        Symbol(:_ppl_pw_prior_, p.name), stmts, upstream, Symbol[],
        "observation $(p.name) holds one array per index, and its sampling-RHS statements")
end

# The base name of a lane's cell alias. A lane the lowering generated
# (`##_rkppl_selected#…`) gives its name without its counter, so the alias
# is an ordinary generated name with one counter, as RK's emitters read
# them: the JAX emitter renamed a twice-counted alias where the cell
# declares it but not where its body reads it.
_cell_alias_base(lane::Symbol) =
    Symbol(:_ppl_group_, replace(String(lane), r"#\d+" => "", "#" => ""))

function _cell_broadcast_group(plan::StructuralPlan, response::Symbol, node::Symbol,
        pw::Symbol, stmts::Vector{Expr}, upstream::Vector{Expr},
        axisnodes::Vector{Symbol}, what::String; arguments = nothing,
        argument_node::Symbol = :_ppl_unused_observation_arguments,
        pointstmts = Expr[], pointvalue = pw, law::Union{Nothing,Symbol} = nothing,
        selection::Union{Nothing,LikelihoodSpec} = nothing)
    k = findall(st -> Meta.isexpr(st, :(=), 2) && st.args[1] == :($node::Float64), stmts)
    (length(k) == 1 && stmts[only(k)].args[2] == :(sum($pw))) ||
        throw(ContractValidationError("[generator] $what have no summed " *
            "pointwise plate to run per index"))
    body = Expr[st for (i, st) in enumerate(stmts) if i != only(k)]
    # The law gets its own group plate below, zipping only what it reads.
    lawi = law === nothing ? nothing : findfirst(st -> _assigned_name(st) === law, body)
    lawstmt = lawi === nothing ? nothing : popat!(body, lawi)
    append!(body, pointstmts)
    defined = Set{Symbol}(something.(_assigned_name.(body), :_))
    known = Set{Symbol}(keys(plan.columns))
    for st in upstream
        union!(known, _assigned_names(st))
    end
    reads = Set{Symbol}()
    foreach(st -> _statement_value_reads!(reads,
        Meta.isexpr(st, :(=), 2) ? st.args[2] : st), body)
    inputs = sort!(collect(intersect(setdiff!(reads, defined), known)))
    # Per-index values: the response, the cell's indexed reads, nodes on the
    # response's observation axis and every upstream definition computed
    # from them.
    pergroup = Set{Symbol}([response; plan.cell_broadcasts[response]; axisnodes])
    # Presence belongs to the same outer cell as its response. Sharing the
    # full mask inside every cell would observe a missing cell under another
    # cell's true bit (including its guarded argument's neutral value).
    mask = _observed_mask_name(response)
    haskey(plan.columns, mask) && push!(pergroup, mask)
    # A named identity location may be elided below, leaving its authored
    # plate result as the actual argument of the observation cell.
    for node in axisnodes
        value = _identity_location_value(plan, node)
        value === nothing && continue
        i = findfirst(a -> a.name === value, plan.assignments)
        i !== nothing && _authored_plate_result(plan.assignments[i].expr) &&
            push!(pergroup, value)
    end
    for st in upstream
        names = _assigned_names(st)
        isempty(names) && continue
        used = _statement_value_reads!(Set{Symbol}(), st.args[2])
        isempty(intersect(used, pergroup)) || union!(pergroup, names)
    end
    # The ordinary response statements compute their location/scale before
    # the inner pointwise plate. Carry that dependency classification through
    # those statements as well, so a scale shared by all groups remains a
    # scalar while an indexed scale keeps its group/entry shape.
    shared_argument_pre = Expr[]
    group_argument_pre = Expr[]
    argument_pergroup = copy(pergroup)
    numbers = Dict{Symbol,Any}()
    if arguments !== nothing
        # A predictor proven scalar may be shared even though the density
        # cell treats every response predictor as an index-axis input.
        # Its upstream dependencies still make it per-group when it reads
        # an indexed cell value.
        for pred in plan.predictors
            _predictor_value_type(plan, pred) === :Number &&
                _scalar_valued_predictor(plan, pred) &&
                delete!(argument_pergroup, pred.name)
        end
        for st in upstream
            names = _assigned_names(st)
            isempty(names) && continue
            used = _statement_value_reads!(Set{Symbol}(), st.args[2])
            isempty(intersect(used, argument_pergroup)) ||
                union!(argument_pergroup, names)
        end
        # A number every index shares reaches the cell through a per-index
        # column (`_shared_cell_argument`). The arguments read the number
        # itself: computed from it alone, an argument is shared.
        merge!(numbers, _shared_cell_numbers(plan, argument_pergroup, pergroup))
        setdiff!(argument_pergroup, keys(numbers))
        computed = Set{Symbol}(keys(numbers))
        for st in body[1:end-1]
            name = _assigned_name(st)
            name === nothing && throw(ContractValidationError(
                "[generator] $what have an unrecognized argument statement"))
            used = _statement_value_reads!(Set{Symbol}(), st.args[2])
            if !isempty(intersect(used, argument_pergroup))
                push!(argument_pergroup, name)
                push!(group_argument_pre, deepcopy(st))
            else
                push!(shared_argument_pre, _shared_argument_statement(st, numbers, computed))
            end
        end
    end
    # The plate zips the per-index values; the cell reads every other input
    # whole by closing over it.
    lanes = Symbol[v for v in inputs if v in pergroup]
    # A lane holding one number every index shares (`nu` in
    # `y[i] .~ StudentT.(nu, m, s)`) is read as that number, as the cell
    # reads any other shared value, not zipped as one copy per index
    # (`groupplate_on`). What the number alone determines, such as Student t's
    # normalizer of `nu`, then runs once per evaluation rather than once per
    # index or entry. Its alias still types the cell's statements below.
    cell_numbers = _shared_cell_numbers(plan, lanes, pergroup)
    # Select the outer cells at runtime before their inner broadcasts.
    # The dependency classification above distinguishes per-index operands
    # from shared whole arrays. A producer already computed on these rows
    # keeps its selected order instead of being indexed a second time.
    selection_stmts = Expr[]
    selected_lanes = Dict{Symbol,Symbol}()
    if selection !== nothing && selection.range isa Expr
        idx = Symbol(:_ppl_range_indices_, selection.label)
        push!(selection_stmts, :($idx = $(_range_index_read(plan, selection))))
        for (i, value) in enumerate(lanes)
            haskey(cell_numbers, value) && continue
            value !== response && _selected_cell_value(plan, selection, value) && continue
            selected = Symbol(:_ppl_range_group_, selection.label, :_, i)
            expr = value === response || value === mask ?
                Expr(:ref, value, idx, selection.range.args[3:end]...) :
                Expr(:call, GlobalRef(@__MODULE__, :_ppl_range_values), value, idx)
            push!(selection_stmts, Expr(:(=), selected, expr))
            selected_lanes[value] = selected
        end
    end
    # Each per-index value enters the cells under a hygienic alias, a name no
    # authored name or fixed name of this lowering can equal. Spelled
    # `_ppl_group_<name>`, a response named `total` was the cells' own
    # `_ppl_group_total`, the reduction `cell_reductions` reports (snag
    # rkppl-group-tota-c0087cbe).
    aliases = Dict{Symbol,Symbol}(
        v => ReactiveKernels._kernel_gensym(_cell_alias_base(v)) for v in lanes)
    group = Symbol(pw, :_group)
    aliases[pw] = group
    cell = Expr[_hsubst(st, aliases) for st in body]
    _cell_value_types!(cell, Set{Symbol}(aliases[v::Symbol] for v in lanes))
    # Densities are Float64; declaring the observation cell's result also
    # types an empty index's densities (RK's empty-domain result evidence).
    for st in cell
        Meta.isexpr(st, :(=), 2) && st.args[1] === group &&
            Meta.isexpr(st.args[2], :do) && _declare_cell_result!(st.args[2].args[2])
    end
    # The pointwise query reads each index's densities and the likelihood
    # its per-index totals; RK evaluates only the plate a query selects. The
    # declared total type also seeds RK's summed plate when the operands'
    # element types are known only at run time (a composed child's output).
    function plate_expr(inputs, names, statements...)
        return Expr(:do, Expr(:call, :plate, inputs...), Expr(:->, Expr(:tuple, names...),
            Expr(:block, LineNumberNode(0, :generator), statements...)))
    end
    nested = response in plan.nested_broadcasts &&
        _nested_array_entries(plan.columns[response])
    # The cell reads each shared number (`cell_numbers`) in place of its
    # lane's alias.
    shared_aliases = Dict{Symbol,Any}(aliases[v] => value for (v, value) in cell_numbers)
    function groupplate_on(sub, statements, result...; total=false)
        zipped = Symbol[v for v in sub if !haskey(cell_numbers, v)]
        # Values reading only shared numbers keep the cell's other lanes, as
        # they keep them when they read no lane (`readlanes`).
        isempty(zipped) && (zipped = Symbol[v for v in lanes if !haskey(cell_numbers, v)])
        params = [aliases[v] for v in zipped]
        values = [get(selected_lanes, v, v) for v in zipped]
        cellbody = Any[_hsubst(st, shared_aliases; shadow = true)
            for st in Any[deepcopy(statements)..., result...]]
        nested || return plate_expr(values, params, cellbody...)
        # Hygienic as its alias is: no other alias or authored name is
        # `<alias>_outer`.
        outer = [Symbol(p, :_outer) for p in params]
        subject_values = plate_expr(outer, params, cellbody...)
        subjects = Symbol(pw, :_subjects)
        if total
            return plate_expr(values, outer, :($subjects = $subject_values),
                :(_ppl_endpoint_total::Float64 = sum($subjects)), :_ppl_endpoint_total)
        end
        return plate_expr(values, outer, :($subjects = $subject_values), subjects)
    end
    groupplate(statements, result...; total=false) =
        groupplate_on(lanes, statements, result...; total)
    # A value the observation's arguments determine (its law, its location
    # and scale) zips only the per-index values it reads: the response is
    # not among them, so a binding that leaves the response absent evaluates
    # it, with the indices the cell's other per-index values give.
    function readlanes(statements, value)
        # Its own name: a second assignment to `reads`, which closures above
        # and here capture, would box it.
        lawreads = _statement_value_reads!(Set{Symbol}(), value)
        foreach(st -> _statement_value_reads!(lawreads, st.args[2]), statements)
        sub = Symbol[v for v in lanes if aliases[v::Symbol] in lawreads]
        return isempty(sub) ? lanes : sub
    end
    totals = Symbol(pw, :_totals)
    result = Expr[
        :($pw = $(groupplate(cell, Expr(:call, GlobalRef(Base, :identity),
            _hsubst(pointvalue, aliases))))),
        :($totals = $(groupplate(cell, :(_ppl_group_total::Float64 = sum($group)),
            :_ppl_group_total; total=true))),
        :($node::Float64 = sum($totals))]
    if lawstmt !== nothing
        lawgroup = Symbol(law, :_group)
        la = copy(aliases)
        la[law] = lawgroup
        lawcell, _ = _needed_statements(
            Expr[(_hsubst(st, la) for st in body)..., _hsubst(lawstmt, la)])
        lawvalue = Expr(:call, GlobalRef(Base, :identity), lawgroup)
        sub = readlanes(lawcell, lawvalue)
        _cell_value_types!(lawcell, Set{Symbol}(aliases[v::Symbol] for v in sub))
        push!(result, :($law = $(groupplate_on(sub, lawcell, lawvalue))))
    end
    if arguments !== nothing
        # A number shared by every index is one argument value, not one
        # copy per index.
        arguments = Pair{Symbol,Any}[field =>
            deepcopy(_hsubst(value, numbers; shadow = true)) for (field, value) in arguments]
        grouped(x) = x isa Symbol && x in argument_pergroup
        append!(result, shared_argument_pre)
        groupfields = filter(p -> grouped(last(p)), arguments)
        if !isempty(groupfields)
            argument_cell = Expr[_hsubst(st, aliases) for st in group_argument_pre]
            fields = [field => _hsubst(value, aliases) for (field, value) in groupfields]
            value = length(fields) == 1 ? last(only(fields)) : _observation_tuple(fields)
            # Density-only preprocessing (for example converting a numeric
            # Bernoulli response to Bool) must not make a parameter query
            # read that response or use it as an otherwise unnecessary axis.
            groupvalue = Symbol(argument_node, :_value)
            argument_cell, _ = _needed_statements(Expr[argument_cell..., :($groupvalue = $value)])
            sub = readlanes(argument_cell, groupvalue)
            _cell_value_types!(argument_cell, Set{Symbol}(aliases[v::Symbol] for v in sub))
            grouped_node = Symbol(argument_node, :_groups)
            push!(result, :($grouped_node = $(groupplate_on(sub, argument_cell, groupvalue))))
            project(field) = nested ? :(plate($grouped_node) do group
                subject = plate(group) do argument
                    getproperty(argument, $(QuoteNode(field)))
                end
                subject
            end) : :(plate($grouped_node) do argument
                getproperty(argument, $(QuoteNode(field)))
            end)
            arguments = [field => (grouped(value) ?
                (length(fields) == 1 ? grouped_node : project(field)) : value)
                for (field, value) in arguments]
        end
        push!(result, :($argument_node = $(_observation_tuple(arguments))))
    end
    return Expr[selection_stmts..., result...]
end

# A dotted cell reads each argument through a per-index column, so that a
# shared vector broadcasts whole against each index's response
# (`_desugar_selected_plate`). A column whose cell reads neither its index nor
# a per-index value holds the same value at every index. When that value is
# a proven number (`sigma` in `y[i] .~ Normal.(m, sigma)`), this gives the
# number, and the observation query returns it, as for a flat response,
# instead of one copy per index. A predictor that only offsets such a column
# (`a` in `Normal.(a, sigma)`) gives it too. Anything else, a shared array
# included, keeps its per-index value: `nothing`.
_shared_cell_argument(plan::StructuralPlan, value, pergroup::Set{Symbol}) = nothing

# The index and the one value of a dotted cell's per-index column `name`,
# `plate(collect(indices)) do (index,); value end`; `nothing` for any other
# definition.
function _selected_column_value(plan::StructuralPlan, name::Symbol)
    exprs, _ = _definition_exprs(plan)
    ex = get(exprs, name, nothing)
    _selected_plate_indices(ex) === nothing && return nothing
    length(ex.args[1].args) == 2 && Meta.isexpr(ex.args[2], :->, 2) || return nothing
    lanes, body = ex.args[2].args
    Meta.isexpr(lanes, :tuple, 1) && only(lanes.args) isa Symbol &&
        Meta.isexpr(body, :block) || return nothing
    statements = Any[a for a in body.args if !(a isa LineNumberNode)]
    length(statements) == 1 || return nothing
    return only(lanes.args), only(statements)
end

# Each of `names` that `_shared_cell_argument` resolves to the number every
# index shares, mapped to that number.
function _shared_cell_numbers(plan::StructuralPlan, names, pergroup::Set{Symbol})
    numbers = Dict{Symbol,Any}()
    for name in names
        value = _shared_cell_argument(plan, name, pergroup)
        value === nothing || (numbers[name] = value)
    end
    return numbers
end

function _shared_cell_argument(plan::StructuralPlan, value::Symbol,
        pergroup::Set{Symbol})
    name = value
    p = findfirst(p -> p.name === name, plan.predictors)
    if p !== nothing
        terms = plan.predictors[p].terms
        length(terms) == 1 && only(terms).kind === OffsetTerm &&
            length(only(terms).columns) == 1 || return nothing
        name = only(only(terms).columns)
    end
    column = _selected_column_value(plan, name)
    column === nothing && return nothing
    index, shared = column
    reads = _statement_value_reads!(Set{Symbol}(), shared)
    index in reads && return nothing
    isdisjoint(reads, pergroup) || return nothing
    _proven_scalar(plan, shared) || return nothing
    return deepcopy(shared)
end

# An argument statement that reads no per-index value, computed once outside
# the index plate. One that reads a shared number's column (`numbers`), or a
# value `computed` from it, reads the number instead. Its declaration, which
# typed the per-index column (`::AbstractVector`), does not apply to it.
function _shared_argument_statement(st::Expr, numbers::Dict{Symbol,Any},
        computed::Set{Symbol})
    used = _statement_value_reads!(Set{Symbol}(), st.args[2])
    isdisjoint(used, computed) && return deepcopy(st)
    name = _assigned_name(st)
    push!(computed, name)
    return Expr(:(=), name, deepcopy(_hsubst(st.args[2], numbers; shadow = true)))
end

# The ordinary statements declare array types for values on the response's
# observation axis (`_ppl_sc_y::AbstractVector = …`). In a group cell such a
# value holds one index's value: an array, or a number when the cell reads a
# per-group scalar (`dose[i] * sigma`). Those statements keep their values
# and drop the axis declaration; scalar declarations and statements reading
# only shared values are unchanged.
function _cell_value_types!(cell::Vector{Expr}, pervalue::Set{Symbol})
    for st in cell
        Meta.isexpr(st, :(=), 2) || continue
        reads = _statement_value_reads!(Set{Symbol}(), st.args[2])
        isempty(intersect(reads, pervalue)) && continue
        lhs = st.args[1]
        if Meta.isexpr(lhs, :(::), 2) && _array_type_annotation(lhs.args[2])
            st.args[1] = lhs = lhs.args[1]
        end
        name = _assigned_name(st)
        name === nothing || push!(pervalue, name)
    end
    return cell
end

_array_type_annotation(T) = false
_array_type_annotation(T::Type) = T <: AbstractArray
_array_type_annotation(T::Symbol) =
    T in (:AbstractArray, :AbstractVector, :AbstractMatrix, :Array, :Vector, :Matrix)
_array_type_annotation(T::Expr) =
    Meta.isexpr(T, :curly) && _array_type_annotation(T.args[1])

# Every observation density is a `Float64` (`likelihood::Float64`). Declaring
# the density each cell of an observation's pointwise plate returns, as a
# grouped observation's totals plate already does, gives a partition of the
# observations (`prepare_partition`) the type of each observation's sum where
# inference through a helper (`*_scalar_logdensity`) or a censoring branch would
# give `Any`. RK guards an observation sum with no cell for a label, and the
# work only it reads, only for a known numeric sum (snag
# `empty-vector regression`). A grouped observation's pointwise plate returns
# each group's densities; its `_totals` plate is the declared one.
function _declare_observation_densities!(stmts, points)
    plates = Set{Symbol}(value for (_, value) in points if value isa Symbol)
    assigned = Set{Symbol}()
    foreach(st -> (name = _assigned_name(st); name === nothing || push!(assigned, name)), stmts)
    for st in stmts
        name = _assigned_name(st)
        name !== nothing && name in plates || continue
        Symbol(name, :_totals) in assigned && continue
        rhs = st.args[2]
        Meta.isexpr(rhs, :do, 2) && Meta.isexpr(rhs.args[1], :call) &&
            rhs.args[1].args[1] === :plate && Meta.isexpr(rhs.args[2], :(->), 2) &&
            Meta.isexpr(rhs.args[2].args[2], :block) || continue
        body = rhs.args[2].args[2]
        any(a -> Meta.isexpr(a, :(=), 2) && a.args[1] == :(_ppl_density::Float64), body.args) &&
            continue
        any(a -> !(a isa LineNumberNode), body.args) || continue
        _declare_cell_result!(rhs.args[2])
    end
    return stmts
end

function _declare_cell_result!(lambda::Expr)
    body = lambda.args[2]
    k = findlast(a -> !(a isa LineNumberNode), body.args)
    body.args[k] = Expr(:(=), :(_ppl_density::Float64), body.args[k])
    push!(body.args, :_ppl_density)
    return lambda
end

_assigned_name(st) = nothing
function _assigned_name(st::Expr)
    Meta.isexpr(st, :(=), 2) || return nothing
    lhs = st.args[1]
    Meta.isexpr(lhs, :(::), 2) && (lhs = lhs.args[1])
    return lhs isa Symbol ? lhs : nothing
end

# Every name a statement binds, including each name of a destructuring
# statement (`(a, b) = f(x)`).
function _assigned_names(st)
    Meta.isexpr(st, :(=), 2) && Meta.isexpr(st.args[1], :tuple) &&
        return Symbol[t for t in st.args[1].args if t isa Symbol]
    name = _assigned_name(st)
    return name === nothing ? Symbol[] : Symbol[name]
end

# Value names a generated statement reads: named call heads and keyword names
# are skipped, but a constructed callable's arguments are reads too. A plate
# cell or scan step reads the enclosing names it closes
# over (`_closure_reads`).
# `out` is always a `Set{Symbol}`; typed, so its `union!` below is not Base's
# generic vector path that a package adding `lastindex` invalidates.
_statement_value_reads!(out::Set{Symbol}, ex) = out
_statement_value_reads!(out::Set{Symbol}, ex::Symbol) = push!(out, ex)
function _statement_value_reads!(out::Set{Symbol}, ex::Expr)
    if ex.head === :do
        _statement_value_reads!(out, ex.args[1])
        _statement_value_reads!(out, ex.args[2])
    elseif ex.head === :(=) && length(ex.args) == 2 && _assigned_name(ex) !== nothing
        _statement_value_reads!(out, ex.args[2])
    elseif ex.head === :call && !isempty(ex.args)
        ex.args[1] isa Expr && _statement_value_reads!(out, ex.args[1])
        foreach(a -> _statement_value_reads!(out, a), ex.args[2:end])
    elseif ex.head === :. && length(ex.args) == 2
        ex.args[2] isa QuoteNode && _statement_value_reads!(out, ex.args[1])
        ex.args[2] isa Expr && foreach(a -> _statement_value_reads!(out, a),
            (ex.args[2]::Expr).args)
    elseif ex.head === :kw
        _statement_value_reads!(out, ex.args[2])
    elseif ex.head === :(->)
        union!(out, _closure_reads(ex))
    else
        foreach(a -> _statement_value_reads!(out, a), ex.args)
    end
    return out
end

# The enclosing names a cell or step body reads, as a Julia closure does: the
# names it reads less its arguments and the locals it assigns.
function _closure_reads(lambda::Expr)
    params = lambda.args[1]
    bound = Set{Symbol}()
    for p in (Meta.isexpr(params, :tuple) ? params.args : Any[params])
        Meta.isexpr(p, :(::)) && (p = p.args[1])
        p isa Symbol && push!(bound, p)
    end
    _assigned_names!(bound, lambda.args[2])
    return setdiff!(_statement_value_reads!(Set{Symbol}(), lambda.args[2]), bound)
end

# Locals a body assigns, outside its nested cells.
function _assigned_names!(out::Set{Symbol}, ex)
    ex isa Expr && ex.head !== :(->) || return out
    if ex.head === :tuple
        # `(y = value,)` names a field of a NamedTuple; it assigns no local,
        # so the body still reads an enclosing `y`.
        for a in ex.args
            _assigned_names!(out, Meta.isexpr(a, :(=), 2) ? a.args[2] : a)
        end
        return out
    end
    name = _assigned_name(ex)
    name === nothing || push!(out, name)
    if Meta.isexpr(ex, :(=), 2) && Meta.isexpr(ex.args[1], :tuple)
        for a in ex.args[1].args
            a isa Symbol && push!(out, a)
        end
    end
    for a in ex.args
        _assigned_names!(out, a)
    end
    return out
end

# Packed observations keep their own axis. Every other observation input
# uses the same retained gather plate, including bounds, weights and trials.
_mi_row_value(x::Number, i) = x
@traceable _mi_row_value(x::AbstractVector, i) = x[i]

_ppl_range_values(x::Number, indices) = x
# Its source lets a non-allocating kernel gather into a buffer of its own.
@traceable _ppl_range_values(x::AbstractArray, indices) = x[indices]
# It reads `x` at `indices` only, so a cell or partition query computes `x` at
# the selected rows (`ReactiveKernels._cell_gather_call`) and reads that window
# as the gather reads the whole value: one row as its entry, several rows in
# the order read. A number has no rows and stays shared.
@inline _ppl_range_values(x::ReactiveKernels._CellWindow, indices) = x[indices]
ReactiveKernels._cell_gather_call(::typeof(_ppl_range_values)) = true
# The selected rows (columns) of a matrix holding one slice per observation.
@traceable _ppl_range_rows(x::AbstractMatrix, indices) = x[indices, :]
@traceable _ppl_range_cols(x::AbstractMatrix, indices) = x[:, indices]

# `ones(n) .* x` without the ones operand: a number fills the rows, and a
# vector already holding one Float64 per row is that location value itself,
# including a view. Other values (integer, singleton or mismatched)
# keep Julia's broadcast against the rows, including its dimension errors.
@inline _ppl_rows(x::Float64, n::Int) = fill(x, n)
@inline _ppl_rows(x::AbstractVector{Float64}, n::Int) =
    axes(x, 1) == Base.OneTo(n) ? x : ones(n) .* x
@inline _ppl_rows(x, n::Int) = ones(n) .* x

# The same at a cell's rows (`ReactiveKernels._cell_row_method`): the cell reads
# the location at its rows, so it reads `x` at them and never computes all of
# `x`. Those rows are already aligned, so each call keeps one type.
@inline _ppl_rows_at(rows, x::Float64, n) = fill(x, length(rows))
@inline _ppl_rows_at(rows, x::AbstractArray{Float64}, n) = x
@inline _ppl_rows_at(rows, x, n) = ones(length(rows)) .* x
ReactiveKernels._cell_row_method(::typeof(_ppl_rows)) =
    (; at = _ppl_rows_at, rows = (1,), dims = (2,))

# Ordinary observation operands selected at the loop index. Categorical logit
# matrices have a separate slice axis; simplex and covariance values are shared.
_indexed_row_operands(r, plan) = _row_operands(r, () -> _location_node(r, plan))

# The names of a response's law arguments that hold one entry per
# observation row; `location()` names its location's value.
function _row_operands(r, location)
    rows = Set{Symbol}()
    if !_categorical_logit_slices(r) && !_joint_matrix_means(r) &&
            r.family ∉ (CategoricalFam, MultinomialFam)
        push!(rows, location())
        union!(rows, r.extra_predictors)
    end
    for slot in (r.scale, r.nu, r.zi, r.discrimination, r.weights, r.trials,
            r.evidence.lower, r.evidence.upper, r.threshold_columns...,
            r.count_columns..., r.extra_responses..., r.mixture_locs...,
            r.mixture_scales..., r.mixture_trials...)
        if slot isa ScalePredictorRef
            push!(rows, slot.predictor)
        elseif slot isa TrialsValue
            push!(rows, slot.name)
        elseif slot isa Symbol
            push!(rows, slot)
        end
    end
    r.thresholds isa ThresholdRows && push!(rows, r.thresholds.name)
    r.mixture_weights isa MixtureWeightRows && push!(rows, r.mixture_weights.name)
    # Each component reads its own argument columns at the authored index.
    # Graph components have already lowered those values to named ports;
    # their constructor/keyword names and shared mixing weights stay whole.
    for component in r.mixture_components
        for argument in _external_arguments(component.args)
            argument isa Symbol && push!(rows, argument)
        end
        for (index, keyword) in enumerate(_external_keywords(component.args))
            index in get(component.args, :keyword_rows, ()) || continue
            value = last(keyword.args)
            value isa Symbol && push!(rows, value)
        end
    end
    return rows
end

# A vector's own one-dimensional index set selects it unchanged. A loop
# also indexes its operands: only omit that selection if each one is shared
# or was already computed on this very iterator. This proof survives rebinding
# at different lengths; matrix slices and foreign iterators keep their gather.
function _whole_response_range(plan, r)
    Meta.isexpr(r.range, :ref, 2) || return false
    y = get(plan.columns, r.response, nothing)
    y isa AbstractVector && axes(y, 1) isa Base.OneTo || return false
    index = r.range.args[2]
    (index === :(:) || index == Expr(:call, :eachindex, r.response) ||
        index == Expr(:call, :axes, r.response, 1)) || return false
    r.response in plan.indexed_observations || return true
    _categorical_logit_slices(r) && return false
    return all(_indexed_row_operands(r, plan)) do value
        value === r.response || _selected_cell_value(plan, r, value) ||
            _proven_scalar(plan, value)
    end
end

# A selected plate column already holds one value per selected response cell
# (`_selected_plate_indices`); only whole operands are gathered at the
# authored indices. Positions and indices differ for a literal `a:b`. Read
# without a gather, the observation plate consumes the column's plate
# directly, so a cell query composes it and runs only that cell.
function _ranged_response_stmts(r, plan, stmts)
    idx = Symbol(:_ppl_range_indices_, r.label)
    selected = Symbol(:_ppl_range_response_, r.label)
    pre = Expr[:($idx = $(_range_index_read(plan, r)))]
    push!(pre, Expr(:(=), selected, Expr(:ref, r.response, idx, r.range.args[3:end]...)))
    aliases = Dict{Symbol,Symbol}(r.response => selected)
    if r.response in plan.indexed_observations
        if _categorical_logit_slices(r)
            alias = Symbol(:_ppl_range_logits_, r.label)
            getter = GlobalRef(@__MODULE__, r.logit_slices === :rows ?
                :_ppl_range_rows : :_ppl_range_cols)
            push!(pre, :($alias = $getter($(r.predictor), $idx)))
            aliases[r.predictor] = alias
        end
        for (i, value) in enumerate(sort!(collect(_indexed_row_operands(r, plan))))
            value === r.response && continue
            _selected_cell_value(plan, r, value) && continue
            alias = Symbol(:_ppl_range_operand_, r.label, :_, i)
            getter = GlobalRef(@__MODULE__, :_ppl_range_values)
            push!(pre, :($alias = $getter($value, $idx)))
            aliases[value] = alias
        end
    end
    stmts = Expr[_hsubst(st, aliases) for st in stmts]
    return Expr[pre..., stmts...]
end

# Pure scalar math keeps the CDF inside the selected censoring arm; endpoint
# expansion currently cannot splice the normal CDF's multi-recipe graph there.
_mixture_normal_cdf(x, mu, sigma) = 0.5 * erfc((mu - x) / (sqrt(2.0) * sigma))

function _response_likelihood_stmts(r::LikelihoodSpec, plan::StructuralPlan)
    # Keep the authored plate on an empty domain: it evaluates no cells and
    # sums to zero, while the same graph can later observe nonempty data.
    # Nonempty all-missing flat responses retain their presence specialization.
    # Grouped cells retain the masked plate: their outer loop still owns each
    # cell, and the same structure supports a different presence pattern.
    if !_cell_broadcast_response(plan, r) &&
            _response_rows(plan, r) > 0 && !_has_observed_response(plan, r)
        obs = _observation_axes(plan)
        shape = obs !== nothing && hasproperty(obs, :domains) ?
            length.(obs.domains[r.label]) :
            r.range isa Expr ? size(_selected_response_column(plan, r)) : size(plan.columns[r.response])
        stmts = Expr[
        :($(_pw_name(r.label)) = zeros($shape)),
        :($(_lik_name(r.label))::Float64 = 0.0)]
        return stmts
    end
    stmts = _response_likelihood_stmts_full(r, plan)
    parameters = _observation_parameter_stmts(r, stmts)
    if !isempty(parameters)
        i = findlast(st -> _assigned_name(st) === _pw_name(r.label), stmts)
        splice!(stmts, i:i-1, parameters)
    end
    # The law each observation is drawn from (`prepare_predictive`) is read
    # off the density's own plate before range, presence and packing rewrite
    # it, so those rewrites reach the law exactly as they reach the density.
    law = _law_statement(r, stmts)
    law === nothing || push!(stmts, law)
    if r.range isa Expr
        return _mask_response_stmts(r, plan, _ranged_response_stmts(r, plan, stmts))
    end
    stmts = _mask_response_stmts(r, plan, stmts)
    r.mi_jobs === nothing && return stmts
    if r.family === OrdinalFam && r.ordinal_structure === :stopping
        return _mi_stopping_response_stmts(r, plan, stmts)
    end
    pre = Expr[]
    jobs = r.mi_jobs
    packed = nothing
    if r.range !== nothing
        packed = Symbol(:_ppl_mi_packed_, r.label)
        selected = Symbol(:_ppl_mi_rows_, r.label)
        # Data-only selection runs at preparation; it never emits one body
        # per selected row. Jobs address the full axis, y the packed axis.
        rng = r.range
        push!(pre, :($packed = findall(j -> j in $rng, $jobs)))
        push!(pre, :($selected = $jobs[$packed]))
        jobs = selected
    end
    obsidx = findfirst(st -> st.head === :(=) && st.args[1] === _pw_name(r.label), stmts)
    obsidx === nothing && throw(ContractValidationError(
        "[generator] mi response $(r.label) has no observation plate"))
    let st = stmts[obsidx]
        call = st.args[2].args[1]
        call.args[1] === :plate || throw(ContractValidationError(
            "[generator] mi response $(r.label) needs an observation plate"))
        for i in 2:length(call.args)
            ref = call.args[i]
            # Shared whole values (e.g. a simplex) are read by the cell, not
            # zipped; only named inputs are rows.
            ref isa Symbol || continue
            ispacked = i == 2 || ref in _mi_packed_columns(r)
            ispacked && packed === nothing && continue
            rows = ispacked ? packed : jobs
            call.args[i] = _mi_gather_node!(pre, rows, ref, r.label)
        end
    end
    return Expr[stmts[1:obsidx-1]..., pre..., stmts[obsidx:end]...]
end

# Presence is bound data. RK's ordinary plate branch lowering partitions the
# lanes before density evaluation, so Missing/union values never enter RK or AD.
# Full response axes and all model declarations remain intact.
function _mask_response_stmts(r, plan, stmts)
    mask = _observed_mask_name(r.response)
    haskey(plan.columns, mask) || return stmts
    pre = Expr[]
    if r.range isa Expr
        selected = Symbol(:_ppl_present_range_, r.label)
        idx = Symbol(:_ppl_range_indices_, r.label)
        push!(pre, Expr(:(=), selected, Expr(:ref, mask, idx, r.range.args[3:end]...)))
        mask = selected
    end
    if _ordinal_stage_lanes(plan, r) && _ordinal_has_stages(plan, r)
        stages = Symbol(:_ppl_present_stages_, r.label)
        obs = _stage_lane(r.label, :obs)
        push!(pre, :($stages = $mask[$obs]))
        mask = stages
    end
    pw = _pw_name(r.label)
    i = findfirst(st -> st.head === :(=) && st.args[1] === pw, stmts)
    i === nothing && throw(ContractValidationError("[generator] response $(r.label) has no pointwise observation"))
    st = deepcopy(stmts[i])
    rhs = st.args[2]
    if Meta.isexpr(rhs, :do) && rhs.args[1].args[1] === :plate
        inputs, lambda = rhs.args[1], rhs.args[2]
        # A shared input has no dovar: take the first one the cell lacks.
        used = _statement_value_reads!(_bound_names!(Set{Symbol}(), lambda),
            lambda.args[2])
        k = 1
        while _dovar(k) in used
            k += 1
        end
        present = _dovar(k)
        push!(inputs.args, mask)
        push!(lambda.args[1].args, present)
        lambda.args[2] = Expr(:block, LineNumberNode(0, :generator),
            Expr(:if, present, lambda.args[2], 0.0))
        return Expr[stmts[1:i-1]..., pre..., st, stmts[i+1:end]...]
    end
    throw(ContractValidationError(
        "[generator] response $(r.label) needs an observation plate for presence guards"))
end

# Stopping-ratio inputs must be packed before stage expansion. Selecting
# its final plate would mistake stage lanes for full observation rows.
function _mi_stopping_response_stmts(r, plan, stmts)
    pre = Expr[]
    jobs = r.mi_jobs
    observed = Symbol(:_ppl_mi_response_, r.label)
    if r.range === nothing
        push!(pre, :($observed = $(r.response)))
    else
        packed = Symbol(:_ppl_mi_packed_, r.label)
        selected = Symbol(:_ppl_mi_rows_, r.label)
        push!(pre, :($packed = findall(j -> j in $(r.range), $jobs)),
            :($selected = $jobs[$packed]),
            :($observed = $(r.response)[$packed]))
        jobs = selected
    end
    aliases = Dict{Symbol,Symbol}(r.response => observed)
    rows = Set{Symbol}([_location_node(r, plan)])
    r.thresholds isa ThresholdRows && push!(rows, r.thresholds.name)
    for ref in (r.weights, r.discrimination, r.evidence.lower, r.evidence.upper,
            r.threshold_columns...)
        if ref isa ScalePredictorRef
            push!(rows, ref.predictor)
        elseif ref isa Symbol
            push!(rows, ref)
        end
    end
    for ref in sort!(collect(rows))
        aliases[ref] = _mi_gather_node!(pre, jobs, ref, r.label)
    end
    if r.threshold_effects !== nothing
        matrix = Symbol(:_ppl_mi_effects_, r.label)
        push!(pre, :($matrix = $(r.threshold_effects)[$jobs, :]))
        aliases[r.threshold_effects] = matrix
    end
    return Expr[pre..., (_hsubst(st, aliases) for st in stmts)...]
end

# One plate likelihood per response (pointwise plate + scalar sum node).
# Triples 2 and 3 (Bernoulli-logit) lower identically; the triple only
# selects the form. Branches are explicit per family; the else is a
# fail-closed guard for enum members without an emitter (never silent).
function _response_likelihood_stmts_full(r::LikelihoodSpec, plan::StructuralPlan)
    node = _lik_name(r.label)
    pw = _pw_name(r.label)
    law = _location_scale_law(r.family)
    if law !== nothing
        return _location_scale_plate_stmts(r, plan, node, pw, law)
    elseif r.family in (BernoulliLogitFam, BernoulliProbitFam, BernoulliCloglogFam)
        # Keep stable scalar arithmetic through the summed plate. The
        # algebraic dot(y, eta) - sum(log1pexp, eta) loses representable
        # positive tails. RK can fuse the predictor into this same plate.
        return _bernoulli_plate_stmts(r, plan, node, pw)
    elseif r.family === PoissonLogFam
        # A summed plate like every other law: RK fuses the predictor into
        # it, folds the data-only normalizer at binding and runs repeated
        # rows once.
        return _poisson_plate_stmts(r, plan, node, pw)
    elseif r.family === HurdlePoissonFam
        return _hurdle_plate_stmts(r, plan, node, pw)
    elseif r.family === ZeroInflatedPoissonFam
        return _zip_plate_stmts(r, plan, node, pw)
    elseif r.family === InverseGaussianFam
        return _law_plate_stmts(r, plan, node, pw, :inverse_gaussian, :mu, :lambda)
    elseif r.family === ExponentialLogFam
        return _law_plate_stmts(r, plan, node, pw, :exponential, :scale)
    elseif r.family === VonMisesFam
        return _vonmises_plate_stmts(r, plan, node, pw)
    elseif r.family in (BinomialLogitFam, BinomialProbitFam, BinomialCloglogFam)
        # Base GLM case: fused whole-vector reduction with the data-only
        # binomial coefficient a named recipe that preparation folds.
        r.evidence.kind === :none && r.weights === nothing &&
            r.range === nothing && r.mi_jobs === nothing && r.link === LogitLink &&
            !haskey(plan.columns, _observed_mask_name(r.response)) &&
            !_is_bare_param_location(r, plan) &&
            !_cell_broadcast_response(plan, r) &&
            _wholevec_location(r, plan) && _wholevec_trials(r, plan) &&
            return _binomial_wholevec_stmts(r, plan, node)
        return _binomial_plate_stmts(r, plan, node, pw)
    elseif r.family === BinomialProbFam
        return _binomial_prob_plate_stmts(r, plan, node, pw)
    elseif r.family === ZeroInflatedBinomialFam
        return _zib_plate_stmts(r, plan, node, pw)
    elseif r.family === NegativeBinomial2Fam
        return _nb2_plate_stmts(r, plan, node, pw)
    elseif r.family === NegativeBinomialFam
        return _law_plate_stmts(r, plan, node, pw, :negative_binomial, :r, :p;
            auxiliary_domain = :closed_unit)
    elseif r.family === WeibullFam || r.family === WeibullValueFam
        return _law_plate_stmts(r, plan, node, pw, :weibull, :theta, :k)
    elseif r.family === GammaLogFam || r.family === GammaValueFam
        return _law_plate_stmts(r, plan, node, pw, :gamma, r.family === GammaValueFam ? :scale : :mu, :shape)
    elseif r.family === BetaLogitFam
        return _law_plate_stmts(r, plan, node, pw, :beta, :mu, :precision; domain=:open_unit)
    elseif r.family === BetaShapeFam
        return _beta_shape_plate_stmts(r, plan, node, pw)
    elseif r.family === BetaBinomial2Fam
        return _law_plate_stmts(r, plan, node, pw, :beta_binomial, :mu, :precision; domain=:open_unit)
    elseif r.family === CategoricalLogitFam
        return _categorical_plate_stmts(r, plan, node, pw)
    elseif r.family === OrderedLogisticFam || r.family === OrdinalFam
        return _ordinal_plate_stmts(r, plan, node, pw)
    elseif r.family === MultinomialFam
        return _multinomial_plate_stmts(r, plan, node, pw)
    elseif r.family === CategoricalFam
        return _categorical_plain_plate_stmts(r, plan, node, pw)
    elseif r.family === MvNormalCholeskyFam
        return _mvn_cholesky_plate_stmts(r, plan, node, pw)
    elseif r.family === MixtureFam
        return _mixture_plate_stmts(r, plan, node, pw)
    else
        throw(ContractValidationError(
            "[generator] response family $(r.family) has no emitter"))
    end
end

# The log-sum-exp of K terms as one max-shifted sum: K `exp` and one `log`,
# where a chain of K - 1 `logaddexp` calls takes K - 1 `exp`/`log1p` pairs one
# after another. Its value is the chain's to rounding, non-finite terms
# included. A finite maximum shifts every term; where the maximum is not finite
# (every term -Inf, a +Inf term, a NaN) each shifted term is zero and the
# result is that maximum, as `_tie_exact_logaddexp` gives, with the
# derivative of the term `max` selects in place of 0/0. The ordinary
# derivative is the softmax: the shift's own terms cancel, so finite ties
# split equally. In a summed plate's cell RK runs the logarithm of the sum
# as vector code (`_vectorize_cell`). The maximum and the sum are binary
# calls, as the categorical normalizer writes them, which every backend's
# `max` and `+` take.
#
# One term is itself. Two terms stay one `logaddexp`, which is already their
# max-shifted log-sum-exp (the larger plus `log1pexp` of the difference): its
# reverse is Enzyme's own `exp` and `log1p` rules, where the shifted sum's
# vector logarithm is an RK derivative rule whose reverse stages a tape in
# every row, so in a two-component mixture over rows the shifted form's
# gradient was the slower one.
function _logsumexp_terms(terms)
    length(terms) == 1 && return only(terms)
    length(terms) == 2 && return :(logaddexp($(terms[1]), $(terms[2])))
    names = Symbol[ReactiveKernels._kernel_gensym(:_ppl_lse_term) for _ in terms]
    shift = ReactiveKernels._kernel_gensym(:_ppl_lse_max)
    finite = ReactiveKernels._kernel_gensym(:_ppl_lse_finite)
    shifted = [:(exp(ifelse($finite, $name - $shift, 0.0))) for name in names]
    return Expr(:block,
        (:($name = $term) for (name, term) in zip(names, terms))...,
        :($shift = $(foldl((a, b) -> :(max($a, $b)), names))),
        :($finite = isfinite($shift)),
        :($shift + log($(foldl((a, b) -> :($a + $b), shifted)))))
end

# Finite-mixture likelihood (SB `MixtureModel` mirror): K same-family
# components over dedicated slots lower to ONE plate; each row contributes
# the log-sum-exp of `logw_k + lpdf_k` (`_logsumexp_terms`: max-shifted from
# three components, one `logaddexp` for two; linear in K).
# Predictor locations ride their LP nodes
# (link-space, inverted per the component link like the single-family
# builders); sampled params thread scalar (broadcast) and literals inline
# (both constrained-scale, no inversion). K=1 uses the general form
# (exact: the single component contribution).
function _mixture_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan,
        node::Symbol, pw::Symbol)
    f = r.mixture_family
    K = _mixture_component_count(r)
    y = r.response
    inputs = Any[y]
    yv = _dovar(1)
    pre = Expr[]
    # Bernoulli widths: validated Bool-or-0/1-Int; the endpoint takes
    # Bool lanes (bind-folded `_ppl_yb_` recipe, never an in-cell
    # comparison — `_bernoulli_yplate!`).
    yref = yv
    if f === BernoulliLogitFam
        yin, yref = _bernoulli_yplate!(pre, plan, y, r.label, yv)
        inputs[1] = yin
    end
    # Equal trial arguments share one input; distinct arguments thread per component.
    nref = nothing
    if f === BinomialLogitFam
        inputs[1] = _count_yplate!(pre, plan, y, r.label)
        if r.trials !== nothing
            nref = _thread_ref!(inputs, r.trials, true)
        end
    end
    # Weights: literals fold at codegen; a simplex parameter binds one
    # log-vector hoisted out of the plate, which every cell reads whole
    # (the multinomial-plate precedent) — K logs, not n×K.
    w = r.mixture_weights
    logw_lit = w isa Vector ? log.(w) : nothing
    lwv = nothing
    logw_comp = nothing
    weight_guard = nothing
    if w isa Symbol
        logp = _logp_name(r.label)
        push!(pre, :($logp::AbstractVector{Float64} = log.($w)))
        push!(inputs, :(Ref($logp)))
        lwv = _dovar(length(inputs))
    elseif w isa MixtureComplementWeights
        # Complement pair (K == 2 by contract): both log weights are
        # model-level scalars hoisted out of the plate, like the simplex
        # log-vector above — 2 logs, not 2n. `log1p(-p)` is the stable
        # `log(1-p)` arm.
        logp = Symbol(:_ppl_mix_logw_, r.label)
        logq = Symbol(:_ppl_mix_logw_complement_, r.label)
        push!(pre, :($logp::Float64 = log($(w.param))),
            :($logq::Float64 = log1p(-$(w.param))))
        pv, qv = _thread_ref!(inputs, logp), _thread_ref!(inputs, logq)
        logw_comp = w.param_first ? (pv, qv) : (qv, pv)
    elseif w isa Union{MixtureWeightRows,MixtureWeightValue}
        push!(inputs, w isa MixtureWeightValue ? :(Ref($(w.name))) : w.name)
        weights = _dovar(length(inputs))
        # Ref keeps a computed vector whole; an ordinary operand supplies
        # one vector per cell. Check support before taking any logarithm.
        weight_guard = :($weights isa AbstractVector{<:Real} &&
            length($weights) == $K && all(isfinite, $weights) &&
            all(>=(0), $weights) && isapprox(sum($weights), 1.0; atol = 1e-8))
        # A zero-probability component contributes exactly zero density.
        # Keep that arm constant instead of differentiating log(0), which
        # is singular even when a logistic probability has saturated.
        logw_comp = [:($weights[$k] == 0 ? -Inf : log($weights[$k])) for k in 1:K]
    end
    terms = Expr[]
    densities = Any[]
    distributions = Any[]
    logweights = Any[]
    parameter_guards = Any[]
    weight_guard === nothing || push!(parameter_guards, weight_guard)
    component_statements = Expr[]
    for k in 1:K
        klab = Symbol(r.label, :_mix, k)
        lpdf = if isempty(r.mixture_components)
            locref, is_lp = _mixture_loc_ref(r, plan, k)
            nk = isempty(r.mixture_trials) ? nref :
                _thread_ref!(inputs, r.mixture_trials[k], true)
            _mixture_component_lpdf(f, r, plan, pre, inputs, k, klab,
                locref, is_lp, yv, yref, nk)
        else
            statements = _mixture_graph_component_call(r.mixture_components[k], inputs, yv)
            append!(component_statements, statements[1:end-1])
            last(statements)
        end
        if lpdf.head === :if
            push!(parameter_guards, lpdf.args[1])
            # One lazy domain guard encloses the entire mixture, including
            # its evidence corrections. Each component is evaluated only in
            # that valid arm, so repeating its guard inside the arm adds no
            # semantics and needlessly nests the differentiated branches.
            lpdf = lpdf.args[2]
        end
        logw_k = logw_lit === nothing ?
            (logw_comp === nothing ? :($lwv[$k]) : logw_comp[k]) :
            logw_lit[k]
        r.evidence.kind === :none || push!(distributions, _evidence_endpoint(lpdf))
        if !isempty(r.mixture_components)
            # A graph call must be a statement of its own: burying it in
            # the log-sum expression hides its independent recipes from
            # plate scheduling. Keep these statements inside the support
            # guard below, including their argument bindings.
            density = ReactiveKernels._kernel_gensym(:_ppl_component_density)
            push!(component_statements, :($density = $lpdf))
            lpdf = density
        end
        push!(terms, :($logw_k + $lpdf))
        push!(densities, lpdf)
        push!(logweights, logw_k)
    end
    cell = _logsumexp_terms(terms)
    # Component k's probability below (`upper = false`) or above `b`.
    function component_tail(k, b, upper)
        dist = distributions[k]
        if f === BernoulliLogitFam
            upper ? :($b < 0 ? 1.0 : ($b >= 1 ? 0.0 : $dist.cdf(true) - $dist.cdf(false))) :
                :($b < 0 ? 0.0 : ($b >= 1 ? 1.0 : $dist.cdf(false)))
        else
            upper ? :($dist.ccdf($b)) : :($dist.cdf($b))
        end
    end
    function tail(b, upper, logspace=false)
        pieces = map(eachindex(distributions)) do k
            t = component_tail(k, b, upper)
            logspace ? :($(logweights[k]) + $(_evidence_logtail(t))) :
                :(exp($(logweights[k])) * $t)
        end
        logspace ? _logsumexp_terms(pieces) :
            foldl((a, b) -> :($a + $b), pieces)
    end
    threaded = r.evidence.kind === :none ? nothing : _evidence_inputs!(r, inputs)
    cell = _wrap_evidence!(r, plan, pre, inputs, cell;
        cdf=b -> tail(b, false), ccdf=b -> tail(b, true),
        logcdf=b -> tail(b, false, true), logccdf=b -> tail(b, true, true), threaded)
    # Each observation's posterior over its component, from the weighted
    # component terms of its own evidence (`prepare_discrete_latents`): the
    # terms the likelihood sums. A censored or interval-censored observation
    # weighs each component by its own probability of the observed event. A
    # truncation's normalizer is the mixture's, common to every component, so
    # inside the window the terms are the plain densities. A weight scales the
    # observation's whole log density and leaves its terms unchanged. Presence
    # masks, packed rows, ranges and arrays per index have no membership
    # plate, and the query refuses them by name.
    memberships = if _mixture_memberships(r, plan)
        member_terms = threaded === nothing ? terms : map(1:K) do k
            kind = r.evidence.kind === :truncated ? :truncation_window : r.evidence.kind
            evidence = _wrap_evidence!(r, plan, pre, inputs, densities[k];
                cdf=b -> component_tail(k, b, false),
                ccdf=b -> component_tail(k, b, true), threaded, kind)
            :($(logweights[k]) + $evidence)
        end
        Expr(:block, component_statements...,
            :($(GlobalRef(@__MODULE__, :_ppl_membership_probabilities))(($(member_terms...),))))
    end
    if !isempty(component_statements)
        cell = Expr(:block, component_statements...,
            (cell isa Vector ? cell : Expr[cell])...)
    end
    if !isempty(parameter_guards)
        valid = foldl((a, b) -> :($a && $b), parameter_guards)
        shared = r.weights === nothing && r.range === nothing && r.mi_jobs === nothing ?
            _shared_mixture_guard(valid, inputs, plan, pre) : nothing
        if shared !== nothing
            # Compute model-level support once; the observation cell still
            # takes a lazy branch, retaining its own native/compiled loop.
            support = Symbol(:_ppl_mix_valid_, r.label)
            push!(pre, :($support::Bool = $shared))
            valid = _thread_ref!(inputs, support)
        end
        cell = :($valid ? $cell : -Inf)
        memberships === nothing || (memberships = :($valid ? $memberships :
            $(GlobalRef(@__MODULE__, :_ppl_membership_nan))($(GlobalRef(Base, :Val))($K))))
    end
    if r.weights !== nothing
        wv = _thread_ref!(inputs, r.weights)
        cell = _weighted_cell(wv, cell)
    end
    stmts = Expr[pre..., _plate_sum_stmts(pw, node, inputs, cell)...]
    memberships === nothing || push!(stmts, :($(_membership_name(r.label)) =
        $(_plate_closure(inputs, Expr[memberships]))))
    return stmts
end

function _mixture_graph_component_call(component, inputs, y)
    args = component.args
    ports = Any[value isa Number || value isa GlobalRef || value isa QuoteNode ? value :
        _thread_ref!(inputs, value) for value in _external_arguments(args)]
    keywords = _external_cell_keywords!(inputs, args)
    if component.builtin !== nothing
        # Owned distribution kernels use Float64 ports, just like scalar
        # priors. Promote only at this endpoint boundary: the authored
        # inputs and caller-owned graph components retain their types.
        ports = _float64_port.(ports)
        y = _float64_port(y)
        head = component.builtin::Symbol
        family = _PARAM_FAMILIES[head]
        length(ports) == SAMPLED_ARITY[family] || throw(ContractValidationError(
            "$head takes $(SAMPLED_ARITY[family]) arguments, got $(length(ports))"))
        density = _family_logpdf_expr(family, ports, y;
            float64_variate = true, float64_args = ports)
        # A scale, shape or degrees of freedom outside its domain makes the
        # whole mixture impossible; the guard is lazy, so the kernel never
        # sees it.
        guards = [:($port > 0) for (j, port) in enumerate(ports)
            if _distribution_role(head, j, length(ports)) in _POSITIVE_DISTRIBUTION_ROLES]
        isempty(guards) && return Expr[density]
        return Expr[:($(foldl((a, b) -> :($a && $b), guards)) ? $density : -Inf)]
    end
    graph = _external_graph_density(args)
    return _external_graph_density_call(graph,
        Any[y, ports[graph.first_argument:end]...], keywords)
end

# A support guard whose cell arguments are all model-level values, computed
# once before the plate: scalars, and a whole value every cell reads
# (`Ref(name)`, such as a computed shared probability vector). RK moves a
# cell's branch above the row loop only when Julia proves its condition
# invariant, and a check that loops over a vector is never proved, so left in
# the cell it would keep every component's shared work in the rows. The guard
# is the cell's first test, before any cell statement binds a name, so the
# other names it reads (`isfinite`, `AbstractVector`) mean the same before the
# plate.
function _shared_mixture_guard(valid, inputs, plan, pre)
    refs = _expr_value_symbols(valid)
    replacements = Dict{Symbol,Symbol}()
    for (i, input) in enumerate(inputs)
        ref = _dovar(i)
        ref in refs || continue
        if _is_shared_input(input) && input.args[2] isa Symbol
            replacements[ref] = input.args[2]
            continue
        end
        input isa Symbol || return nothing
        scalar = any(p -> p.name === input, plan.parameters) ||
            get(plan.columns, input, nothing) isa Number ||
            any(p -> p.name === input &&
                _predictor_value_type(plan, p) === :Number, plan.predictors) ||
            any(pre) do st
                st.head === :(=) && st.args[1] isa Expr &&
                    st.args[1].head === :(::) && st.args[1].args == Any[input, :Number]
            end
        scalar || return nothing
        replacements[ref] = input
    end
    return _subst_syms(valid, replacements)
end

# One mixture location slot → `(ref, is_lp)`: a predictor yields its LP
# node (link-space); a sampled parameter yields its name (threaded scalar
# at the use site); a literal yields its Float64 (inlined). Threading
# happens at the use site via `_thread_ref!`, never here: pre-statements
# need layout-legal refs (nodes, params, literals), not plate do-vars.
function _mixture_loc_ref(r::LikelihoodSpec, plan::StructuralPlan, k::Int)
    loc = r.mixture_locs[k]
    loc isa Real && return Float64(loc), false
    return loc, any(p -> p.name === loc, plan.predictors)
end

# One mixture component's scalar log-density: the single-family endpoint
# spelling over that component's slots (per-component precompute labels).
function _mixture_component_lpdf(f::LikelihoodFamily, r::LikelihoodSpec,
        plan::StructuralPlan, pre::Vector{Expr}, inputs::Vector{Any}, k::Int,
        klab::Symbol, locref, is_lp::Bool, yv::Symbol, yref, nref)
    # Components bind owner ports through the same graph lookup as a response.
    law, parameter = f === GaussianFam ? (:normal, :location) :
        f === BernoulliLogitFam ? (:bernoulli, :p) :
        f === BinomialLogitFam ? (:binomial, :p) :
        f === PoissonLogFam ? (:poisson, :rate) :
        f === NegativeBinomial2Fam ? (:negative_binomial2, :mu) :
        f === GammaLogFam ? (:gamma, :mu) :
        f === BetaLogitFam ? (:beta, :mu) :
        throw(ContractValidationError("[generator] mixture over $f has no cell emitter"))
    link = is_lp ? r.link : IdentityLink
    port = _law_coordinate(getglobal(DistributionKernelSources, law), parameter, link)
    value = locref
    if port === parameter && link !== IdentityLink
        value = _mu_name(klab)
        typ = _predictor_value_type(plan, _predictor(plan, r.mixture_locs[k]))
        push!(pre, :($value::$typ = $(_inverse_link_expr(link, locref))))
    end
    v = _thread_ref!(inputs, value)
    if f === BernoulliLogitFam || f === BinomialLogitFam || f === PoissonLogFam
        dist = f === BinomialLogitFam ? _law_object(law, :n => nref, port => v) :
            _law_object(law, port => v)
        y = f === BernoulliLogitFam ? yref : yv
        cell = :($dist.logpdf($y))
        port !== parameter && return cell
        valid = f === PoissonLogFam ? :($v >= 0) : :((0 <= $v) & ($v <= 1))
        return :($valid ? $cell : -Inf)
    end
    if f === GaussianFam
        s = _scale_use_plate_arg(r, plan, pre, r.mixture_scales[k], klab)
        sv = _thread_ref!(inputs, s)
        return :($sv > 0 ? normal($v, $sv).logpdf($yv) : -Inf)
    end
    aux = f === GammaLogFam ? :shape : f === BetaLogitFam ? :precision : :phi
    aux_port, aux_value = _scale_coordinate!(pre, r, plan, law, aux, r.mixture_scales[k], klab)
    sv = _thread_ref!(inputs, aux_value)
    complement = f === BetaLogitFam && port === parameter ?
        _unit_complement!(pre, inputs, law, parameter, value, klab) : nothing
    dist = complement === nothing ? _law_object(law, port => v, aux_port => sv) :
        _law_object(law, port => v, complement, aux_port => sv)
    cell = :($dist.logpdf($yv))
    aux_valid = aux_port === aux ? :($sv > 0) : :($sv > -Inf)
    lower = port === parameter ? 0.0 : -Inf
    valid = f === BetaLogitFam ? (port !== parameter ? :(isfinite($v)) :
            complement === nothing ? :(0 < $v && $v < 1) : :(0 < $v && 0 < $(last(complement)))) :
        f === NegativeBinomial2Fam ? :($v >= $lower) : :($v > $lower)
    return :($aux_valid && $valid ? $cell : -Inf)
end

_predictor(plan::StructuralPlan, name::Symbol) =
    only(p for p in plan.predictors if p.name === name)

# A scan-state or per-cell (plate) latent vector read directly as the
# location: `r.predictor` names that vector, not a PredictorSpec.
_is_latent_location(r::LikelihoodSpec, plan::StructuralPlan) =
    any(s -> r.predictor in s.states, plan.scans) || _is_plate_param(plan, r.predictor)

# A pure identity predictor over an authored value has no computation of its
# own. The value is available before predictors, so its graph node is the
# response location. Other predictors, including unnamed inline
# locations, keep their own nodes.
function _identity_location_value(plan::StructuralPlan, name::Symbol)
    any(r -> r.predictor === name || name in r.extra_predictors,
        plan.responses) || return nothing
    i = findfirst(p -> p.name === name, plan.predictors)
    i === nothing && return nothing
    pred = plan.predictors[i]
    length(pred.terms) == 1 || return nothing
    term = only(pred.terms)
    term.kind === ComposedTerm && term.options.tree isa Symbol || return nothing
    value = term.options.tree
    any(a -> a.name === value, plan.assignments) ||
        any(d -> d.name === value, plan.derived) || return nothing
    return value
end

function _location_node(r::LikelihoodSpec, plan::StructuralPlan)
    value = _identity_location_value(plan, r.predictor)
    value === nothing && return r.predictor
    pred = _predictor(plan, r.predictor)
    term = only(pred.terms)
    # Unknown-shape values still need the existing row normalization before
    # the plate; the generator will inline it at the read, under `value`.
    _composed_needs_rows(plan, pred, term, value) && return r.predictor
    return value
end

# The value shape of a response's location (see `_predictor_value_type`).
_location_value_type(r::LikelihoodSpec, plan::StructuralPlan) =
    _is_latent_location(r, plan) ? :AbstractVector :
        _predictor_value_type(plan, _predictor(plan, r.predictor))

# Entry count of a latent vector: a scan trajectory or a plate latent.
function _latent_rows(plan::StructuralPlan, name::Symbol)
    for s in plan.scans
        name in s.states && return _scan_length(plan, s)
    end
    i = findfirst(p -> p.name === name, plan.plate_parameters)
    return i === nothing ? nothing : _plate_rows(plan, plan.plate_parameters[i])
end

# The fused whole-vector Binomial likelihood (`dot(y, η)`) needs one
# location entry per response entry. A latent vector keeps its own length and
# broadcasts as a Julia array does (one entry stretches over every row), and so
# does a response: a number or one-entry `y` stretches over a longer location.
# The plate path evaluates that, so fusion requires equal lengths.
function _wholevec_location(r::LikelihoodSpec, plan::StructuralPlan)
    _is_latent_location(r, plan) || !_broadcast_affine(plan, _predictor(plan, r.predictor)) ||
        return false
    return _wholevec_rows(r, plan)
end

# The location has one row per response entry. A predictor that broadcasts a
# scalar intercept over a vector summand still has those rows; whether that
# predictor is read whole is the caller's choice.
function _wholevec_rows(r::LikelihoodSpec, plan::StructuralPlan)
    y = get(plan.columns, r.response, nothing)
    rows = y isa AbstractVector ? length(y) : nothing
    _is_latent_location(r, plan) && return _latent_rows(plan, r.predictor) == rows
    pred = _predictor(plan, r.predictor)
    # A predictor that reads or feeds several row counts (singleton operands
    # broadcast over responses of different lengths) has no single row
    # count, so it is not read whole.
    length(_value_row_counts(plan, pred.name)) > 1 && return false
    _predictor_rows(plan, pred.name) == rows || return false
    return all(pred.terms) do t
        t.kind === LatentTerm || return true
        n = _latent_rows(plan, only(t.columns))
        return n === nothing || n == rows
    end
end

# A bare sampled-parameter location (constrained-scale, no link inversion):
# `r.predictor` names a scalar parameter, not a PredictorSpec.
_is_bare_param_location(r::LikelihoodSpec, plan::StructuralPlan) =
    any(p -> p.name === r.predictor, plan.parameters)

_mu_name(label::Symbol) = Symbol(:_ppl_mu_, label)

# Bind the predictor to an input of the law's declared inverse-link recipe.
# This also works when a new law gives that coordinate a different port name.
const _LINK_OPERATIONS = Dict(LogLink => exp, LogitLink => LogExpFunctions.logistic,
    ProbitLink => PPLGeneratedModels._ppl_normcdf, CloglogLink => LogExpFunctions.cexpexp)

function _law_coordinate(graph, parameter, link)
    inverse_link = get(_LINK_OPERATIONS, link, nothing)
    inverse_link === nothing && return parameter
    return something(ReactiveKernels.kernel_input_port(graph, parameter, inverse_link), parameter)
end

function _response_coordinate!(pre, r, plan, law, parameter)
    link = _is_bare_param_location(r, plan) ? IdentityLink : r.link
    port = _law_coordinate(getglobal(DistributionKernelSources, law), parameter, link)
    port === parameter || return port, _location_node(r, plan)
    return parameter, _response_value_node!(pre, r, plan)
end

function _scale_coordinate!(pre, r, plan, law, parameter, s=r.scale, label=r.label)
    if s isa ScalePredictorRef
        graph = law isa GlobalRef ? getglobal(law.mod, law.name) : getglobal(DistributionKernelSources, law)
        port = _law_coordinate(graph, parameter, s.link)
        port === parameter || return port, s.predictor
    end
    return parameter, _scale_use_plate_arg(r, plan, pre, s, label)
end

_law_object(law, bindings::Pair...) =
    Expr(:call, law, Expr(:parameters, (Expr(:kw, name, value) for (name, value) in bindings)...))

# A parameter of the unit interval that reaches a cell as a value has rounded
# away its complement before the cell reads it: from a logit of about 37 a
# mean is exactly 1 and `1 - mean` is 0, and no formula inside the law brings
# it back. A law with a port for the complement (`<parameter>_complement`, as
# the Beta laws have for their mean) is therefore bound with both. The
# complement is a statement over the parameter's own node before the plate,
# where ReactiveKernels' stable rewrites compute `1 .- logistic.(eta)` from
# `eta`; a parameter that is not written through such a link gets the plain
# difference. Returns the binding `port => cell value`, or `nothing` for a law
# without that port.
function _unit_complement!(pre, inputs, law, parameter, node, label)
    graph = law isa GlobalRef ? getglobal(law.mod, law.name) : getglobal(DistributionKernelSources, law)
    port = Symbol(parameter, :_complement)
    haskey(ReactiveKernels.kernel_spec(graph).ports, port) || return nothing
    node isa Symbol || return port => 1 - Float64(node)
    name = Symbol(:_ppl_complement_, label)
    push!(pre, :($name = 1 .- $node))
    return port => _thread_ref!(inputs, name)
end

# A predictor that is one value for every row, by its value and not by how it
# is written: every summand is a proven scalar (`_predictor_value_type`): a
# sampled scalar, a scalar expression or definition, an intercept, a scalar
# offset or covariate. A vector whose entries happen to be equal is not one.
_one_value_predictor(plan::StructuralPlan, name::Symbol) =
    any(p -> p.name === name, plan.predictors) &&
        _predictor_value_type(plan, _predictor(plan, name)) === :Number

# The converted values a law's own density takes without losing a value or a
# derivative that the link-space input has: inside this window the cube of
# the value and of its reciprocal are normal numbers, which the reverse rules
# of the laws' own densities need (the inverse Gaussian's has the third power
# of its mean). At a scale of `exp(-400)` the Gamma density is finite in both
# coordinates, and its derivative only in link space.
const _CONVERTED_WINDOW = (2.0^-256, 2.0^256)
_converted_usable(value) =
    :(($(_CONVERTED_WINDOW[1]) <= $value) & ($value <= $(_CONVERTED_WINDOW[2])))

# The link-space values a conversion reads. For an exponential, those whose
# converted value lies in the window: between the logarithms of its ends. For
# a logit, twice that range: its converted value multiplies a second
# parameter of the window, and beyond twice the range no such product lies in
# the window. Inside either range the inverse link and its derivative are
# finite, however a law's recipes state them (an exponential overflows above
# 709). `nothing` for a link whose inverse this file cannot invert.
function _converted_link_window(link)
    lower, upper = log(_CONVERTED_WINDOW[1]), log(_CONVERTED_WINDOW[2])
    link === LogLink && return (lower, upper)
    link === LogitLink && return (2 * lower, 2 * upper)
    return nothing
end

# The converted value of the scalar predictor `eta` as a statement of its own:
# `inverse_link(eta)` inside the window, NaN outside it, which fails the
# cell's test. The inverse link is evaluated at zero where `eta` leaves the
# window: an exponential that overflowed would otherwise turn the zero
# derivative of the unused value into NaN on the way back. The window is
# decided on `eta` itself where the link's own function is known, so the
# inverse link runs once; otherwise a first evaluation is read by the window
# test alone and a second gives the value.
function _converted_value!(pre, name::Symbol, link, eta)
    window = _converted_link_window(link)
    inside = if window === nothing
        plain = Symbol(name, :_plain)
        push!(pre, :($plain::Number = $(_inverse_link_expr(link, eta))))
        _converted_usable(plain)
    else
        :(($(window[1]) <= $eta) & ($eta <= $(window[2])))
    end
    push!(pre, :($name::Float64 =
        ifelse($inside, $(_inverse_link_expr(link, :(ifelse($inside, $eta, 0.0)))), NaN)))
    return name
end
_cv_name(label::Symbol) = Symbol(:_ppl_cv_, label)
_is_converted_name(name) = name isa Symbol && startswith(String(name), "_ppl_cv_")

# A law's link-space input spares each row the inverse link and the logarithm
# that undoes it. A predictor that is one value for every row has no such
# round trip to spare, and a link-space density still exponentiates in every
# row, where the law's own density shares its per-call work (a factor outside
# the sum, a bound statistic). Such a predictor is converted once: these give
# the law's own port, the converted value as a plate input, and the test
# under which the cell binds it (`_with_converted_arm`). `nothing` for a
# predictor per row, which keeps the link-space input alone, and for a
# parameter of the unit interval: its converted value has lost the
# complement, which the law's density reads beside it
# (`_converted_parameters!` converts that one).
function _converted_response!(pre, inputs, r, plan, port, parameter, domain)
    port === parameter && return nothing
    domain === :positive || return nothing
    !_is_latent_location(r, plan) && _one_value_predictor(plan, r.predictor) || return nothing
    name = _converted_value!(pre, _cv_name(r.label), r.link, _location_node(r, plan))
    value = _thread_ref!(inputs, name)
    return (; port = parameter, value, usable = _converted_usable(value))
end
function _converted_scale!(pre, inputs, r, plan, port, parameter, domain,
        s=r.scale, label=r.label)
    port === parameter && return nothing
    domain === :positive || return nothing
    s isa ScalePredictorRef && _one_value_predictor(plan, s.predictor) || return nothing
    name = _converted_value!(pre, _cv_name(Symbol(label, :_, parameter)), s.link, s.predictor)
    value = _thread_ref!(inputs, name)
    return (; port = parameter, value, usable = _converted_usable(value))
end

# An argument beside the primary one that is one value for every row: a
# number, a sampled scalar or scalar definition, or a predictor that is one.
_one_value_argument(plan::StructuralPlan, s) = s isa ScalePredictorRef ?
    _one_value_predictor(plan, s.predictor) : _proven_scalar(plan, s)

# A mean of the unit interval that is one value for every row. Its converted
# value alone has lost the complement, so no value of the mean can stand for
# the logit. The law's own parameters can: the law states them from its
# link-space input without that loss (both shapes of a Beta law from the logit
# of its mean and the precision). They are derived through the law's graph, as
# the observation query derives them (`_observation_port`), so no formula of a
# law is written here, and the cell binds them in its second arm
# (`_with_converted_arm`).
#
# Where the second parameter is one value for every row too, the law's own
# parameters are derived once per call (`_converted_shared_parameters!`).
# Where it differs by row, what the link-space input alone decides is derived
# once (for a Beta law the mean and its complement), and each row derives the
# law's own parameters from that and its second parameter
# (`_converted_row_parameters!`).
#
# The inputs of a derivation are replaced where they leave their windows
# (`_converted_link_window`), so every derivative of an unused value is
# finite.
# Returns link-space port => alternative and the cell statements the
# alternatives read; both empty where the mean differs by row or the law's
# own parameters are not the two that the cell binds.
function _converted_parameters!(pre, inputs, r, plan, law, port, eta, aux_port, aux_input, aux)
    none = (Dict{Symbol,Any}(), Expr[])
    !_is_latent_location(r, plan) && _one_value_predictor(plan, r.predictor) || return none
    schema = get(_OBSERVATION_PARAMETERS, law, nothing)
    schema === nothing && return none
    bound = (port, aux_port)
    # The law's positional parameters, without the trials the cell binds as data.
    own = Symbol[p for p in first(schema) if !(p in bound) && (r.trials === nothing || p !== :n)]
    length(own) == length(bound) || return none
    window = _converted_link_window(r.link)
    window === nothing && return none
    stem = _cv_name(r.label)
    inside = :(($(window[1]) <= $eta) & ($eta <= $(window[2])))
    _one_value_argument(plan, r.scale) && return (_converted_shared_parameters!(pre, inputs,
        law, stem, inside, bound, (eta, aux_input), own), Expr[])
    return _converted_row_parameters!(pre, inputs, law, stem, inside, bound, eta, aux, own)
end

# Both parameters are one value for every row: the law's own parameters are
# values before the rows, NaN outside the windows, which fails the cell's test.
function _converted_shared_parameters!(pre, inputs, law, stem, inside, bound, values, own)
    converted = Dict{Symbol,Any}()
    inside = :($inside & $(_converted_usable(values[2])))
    inputs_inside = Dict{Symbol,Any}()
    for (name, value, fallback) in zip(bound, values, (0.0, 1.0))
        guarded = Symbol(stem, :_at_, name)
        # The law's graph takes its inputs as `Float64`.
        push!(pre, :($guarded::Float64 = ifelse($inside, float($value), $fallback)))
        inputs_inside[name] = guarded
    end
    for (replaced, parameter) in zip(bound, own)
        derived = Symbol(stem, :_derived_, parameter)
        name = Symbol(stem, :_, parameter)
        push!(pre, :($derived::Float64 = $(_observation_port(law, inputs_inside, parameter))))
        push!(pre, :($name::Float64 = ifelse($inside, $derived, NaN)))
        value = _thread_ref!(inputs, name)
        converted[replaced] = (; port = parameter, value, usable = _converted_usable(value))
    end
    return converted
end

# Whether the law's graph derives `want` from `have` alone.
function _law_derives(law::Symbol, have::Tuple, want::Symbol)
    try
        ReactiveKernels.plan(_observation_parameter_graph(law, have, want))
        return true
    catch err
        err isa ReactiveKernels.PlanningError || rethrow()
        return false
    end
end

# The second parameter differs by row. The named values of the law that the
# link-space input alone decides are derived once per call, at a replaced
# input outside the window, so they are finite everywhere, and a flag beside
# them is NaN there. Each row derives the law's own parameters from them and
# its second parameter in cell statements, at a replaced second parameter
# where that one leaves the window. The cell's test reads the flag, the
# second parameter and the derived parameters.
function _converted_row_parameters!(pre, inputs, law, stem, inside, bound, eta, aux, own)
    none = (Dict{Symbol,Any}(), Expr[])
    port, aux_port = bound
    ports = ReactiveKernels.kernel_spec(getfield(PPLGeneratedModels, law)).port_order
    decided = Symbol[name for name in ports
        if !(name in bound) && _law_derives(law, (port,), name)]
    isempty(decided) && return none
    have = Tuple(sort!(Symbol[decided..., aux_port]))
    all(parameter -> _law_derives(law, have, parameter), own) || return none
    at = Symbol(stem, :_at_, port)
    push!(pre, :($at::Float64 = ifelse($inside, float($eta), 0.0)))
    cell_inputs = Dict{Symbol,Any}()
    for name in decided
        value = Symbol(stem, :_, name)
        push!(pre, :($value::Float64 =
            $(_observation_port(law, Dict{Symbol,Any}(port => at), name))))
        cell_inputs[name] = _thread_ref!(inputs, value)
    end
    flag = Symbol(stem, :_inside)
    push!(pre, :($flag::Float64 = ifelse($inside, 1.0, NaN)))
    ok = :($(_converted_usable(_thread_ref!(inputs, flag))) & $(_converted_usable(aux)))
    at_aux = Symbol(stem, :_at_, aux_port)
    statements = Expr[:($at_aux::Float64 = ifelse($ok, float($aux), 1.0))]
    cell_inputs[aux_port] = at_aux
    converted = Dict{Symbol,Any}()
    for (replaced, parameter) in zip(bound, own)
        value = Symbol(stem, :_, parameter)
        push!(statements,
            :($value::Float64 = $(_observation_port(law, cell_inputs, parameter))))
        usable = _converted_usable(value)
        converted[replaced] = (; port = parameter, value,
            usable = replaced === port ? :($ok & $usable) : usable)
    end
    return converted, statements
end

_swap_expr(ex, old, new) = ex == old ? new :
    ex isa Expr ? Expr(ex.head, Any[_swap_expr(a, old, new) for a in ex.args]...) : ex

# `cell`, written over the law object of `bindings`, with a second arm that
# binds the converted values (`converted`: link-space port => alternative).
# The cell takes that arm wherever every converted value is usable, and the
# link-space inputs otherwise, so an inverse link that leaves the window
# keeps the density and the derivative its argument defines. The test reads
# one value for every row: a plate decides it once per call. Both arms are one
# law, and the readers of a cell's law take the link-space one
# (`_link_space_arms`).
function _with_converted_arm(cell, law, bindings, converted)
    isempty(converted) && return cell
    own = Pair[_symbol_haskey(converted, port) ?
        converted[port::Symbol].port => converted[port::Symbol].value :
        port => value for (port, value) in bindings]
    usable = foldl((a, b) -> :($a & $b), Any[c.usable for c in values(converted)])
    arm = _swap_expr(cell, _law_object(law, bindings...), _law_object(law, own...))
    return :($usable ? $arm : $cell)
end

# Emit the primary parameter in its available coordinate. Bounds belong around
# the evidence as well as the density: an invalid parameter rejects the row
# even if censoring would otherwise select a constant endpoint.
function _law_plate_stmts(r, plan, node, pw, law, parameter, auxiliary=nothing;
        domain=:positive, auxiliary_domain=:positive)
    pre = Expr[]
    y = r.trials === nothing ? r.response : _count_yplate!(pre, plan, r.response, r.label)
    inputs = Any[y]
    port, input = _response_coordinate!(pre, r, plan, law, parameter)
    value = _thread_ref!(inputs, input)
    bindings = Pair[port => value]
    # A unit-interval parameter that arrives as a value travels with its
    # complement, and both must be positive (`_unit_complement!`).
    complement = domain === :open_unit && port === parameter ?
        _unit_complement!(pre, inputs, law, parameter, input, r.label) : nothing
    complement === nothing || push!(bindings, complement)
    converted = Dict{Symbol,Any}()
    statements = Expr[]
    alternative = _converted_response!(pre, inputs, r, plan, port, parameter, domain)
    alternative === nothing || (converted[port] = alternative)
    valid = if domain === :open_unit
        port !== parameter ? :(isfinite($value)) :
            complement === nothing ? :((0 < $value) & ($value < 1)) :
            :((0 < $value) & (0 < $(last(complement))))
    else
        lower = port === parameter ? 0.0 : -Inf
        :($value > $lower)
    end
    if auxiliary !== nothing
        aux_port, aux_input = _scale_coordinate!(pre, r, plan, law, auxiliary)
        aux = _thread_ref!(inputs, aux_input)
        push!(bindings, aux_port => aux)
        alternative = _converted_scale!(pre, inputs, r, plan, aux_port, auxiliary,
            auxiliary_domain === :closed_unit ? :unit : :positive)
        alternative === nothing || (converted[aux_port] = alternative)
        aux_valid = if auxiliary_domain === :closed_unit
            aux_port === auxiliary ? :((0 <= $aux) & ($aux <= 1)) : :(!isnan($aux))
        else
            aux_port === auxiliary ? :($aux > 0) : :($aux > -Inf)
        end
        # These tests read only scalar inputs. Combine their booleans before
        # the single lazy branch that guards the density or evidence.
        valid = :($valid & $aux_valid)
        if domain === :open_unit && port !== parameter && aux_port === auxiliary
            alternatives, statements = _converted_parameters!(pre, inputs, r, plan, law, port,
                input, aux_port, aux_input, aux)
            merge!(converted, alternatives)
        end
    end
    if r.trials !== nothing
        push!(bindings, :n => _thread_ref!(inputs, r.trials, true))
    end
    dist = _law_object(law, bindings...)
    cell = :($dist.logpdf($(_dovar(1))))
    cell = _wrap_evidence!(r, plan, pre, inputs, cell)
    # A usable converted value is a valid one, so the tests above guard both arms.
    cell = _with_converted_arm(cell, law, bindings, converted)
    cell = :($valid ? $cell : -Inf)
    if r.weights !== nothing
        cell = _weighted_cell(_thread_ref!(inputs, r.weights), cell)
    end
    # The statements a converted arm reads come first in the cell.
    isempty(statements) ||
        (cell = Expr[statements..., (cell isa Expr ? (cell,) : cell)...])
    return Expr[pre..., _plate_sum_stmts(pw, node, inputs, cell)...]
end

# The predictor emits its raw Julia value; only this parameter use owns
# the inverse. Bare sampled locations already carry constrained values.
function _response_value_node!(pre::Vector{Expr}, r::LikelihoodSpec,
        plan::StructuralPlan)
    _is_bare_param_location(r, plan) && return r.predictor
    lp = _location_node(r, plan)
    r.link === IdentityLink && return lp
    value = _mu_name(r.label)
    rhs = _inverse_link_expr(r.link, lp)
    typ = _location_value_type(r, plan)
    push!(pre, :($value::$typ = $rhs))
    return value
end

_dovar(i::Int) = Symbol(:_ppl_c, i)
_pw_name(label::Symbol) = Symbol(:_ppl_pw_, label)

# A plate cell's arguments are named after the values the plate iterates,
# as a broadcast reads them: `y .~ Normal.(loc, s)` observes
# `plate(y, loc, s) do y, loc, s ... normal(loc, s).logpdf(y) ... end`.
# Emitters number the arguments (`_dovar`); `kernel_expr` names them here,
# once. An emitter may name an argument over a value it generated by the
# role it fills instead (`_plate_sum_stmts`' `names`: a prior's
# `normal(location, scale)`). An argument may shadow the array it iterates;
# a name the cell body already spells (a function, a captured value, a
# nested cell's argument) takes the first free `name_k` instead. An argument
# over an unnamed input (`view(...)`, a literal) keeps its number.
_is_dovar(x) = x isa Symbol && match(r"^_ppl_c\d+$", String(x)) !== nothing
_cell_argument_name(input::Symbol) = something(_array_flat_source(input), input)
function _cell_argument_name(input::Expr)
    if Meta.isexpr(input, :call, 2) && input.args[1] === :Ref
        return _cell_argument_name(input.args[2])
    end
    if Meta.isexpr(input, :call, 3) && input.args[1] isa GlobalRef &&
            input.args[1].mod === (@__MODULE__) &&
            input.args[1].name === :_ppl_rows
        return _cell_argument_name(input.args[2])
    end
    return nothing
end
_cell_argument_name(input) = nothing

_is_plate_do(ex) = Meta.isexpr(ex, :do, 2) && Meta.isexpr(ex.args[1], :call) &&
    ex.args[1].args[1] === :plate && Meta.isexpr(ex.args[2], :->) &&
    Meta.isexpr(ex.args[2].args[1], :tuple)

_name_plate_cells(x, aliases) = x
function _name_plate_cells(ex::Expr, aliases)
    ex = Expr(ex.head, Any[_name_plate_cells(a, aliases) for a in ex.args]...)
    _is_plate_do(ex) || return ex
    return _name_plate_cell(ex, (p, input) ->
        _cell_argument_name(input isa Symbol ? get(aliases, input, input) : input))
end

# A response location that merely names an already emitted definition reads
# that definition directly. Keep the predictor in the structural plan (its
# shape and layout still describe the response), but omit the generated
# `y_eta = loc` statement and use `loc` at every later read. The synthesized
# predictor for an inline expression, and aliases of sampled parameters, keep
# their own graph names. A cell parameter that shares the alias's name (the
# role-named `do value, location, scale` cells) is its own variable and keeps it.
function _elide_named_location_aliases(plan::StructuralPlan, def::Expr)
    aliases = Dict{Symbol,Symbol}()
    for pred in plan.predictors
        value = _identity_location_value(plan, pred.name)
        value === nothing || (aliases[pred.name] = value)
    end
    isempty(aliases) && return def
    defined = Set{Symbol}(keys(plan.columns))
    active = Dict{Symbol,Any}()
    stmts = Any[]
    for st in def.args[2].args
        lhs = _location_assignment_name(st)
        value = lhs === nothing ? nothing : get(aliases, lhs, nothing)
        if value !== nothing && value in defined &&
                _location_alias_rhs(st.args[2], value)
            active[lhs] = st.args[2]
            continue
        end
        push!(stmts, isempty(active) ? st : _hsubst(st, active; shadow = true))
        lhs === nothing || push!(defined, lhs)
    end
    return Expr(:(=), def.args[1], Expr(:block, stmts...))
end

_location_alias_rhs(rhs, value::Symbol) = rhs === value ||
    (Meta.isexpr(rhs, :call, 3) && rhs.args[1] isa GlobalRef &&
        rhs.args[1].mod === (@__MODULE__) &&
        rhs.args[1].name === :_ppl_rows && rhs.args[2] === value)

_location_assignment_name(st) = nothing
function _location_assignment_name(st::Expr)
    Meta.isexpr(st, :(=), 2) || return nothing
    lhs = st.args[1]
    Meta.isexpr(lhs, :(::), 2) && (lhs = lhs.args[1])
    return lhs isa Symbol ? lhs : nothing
end

# Remaining pure location aliases (such as a sampled scalar's `y_eta = mu`)
# give a plate cell argument the name of the value it reads.
function _location_value_aliases(plan::StructuralPlan, def::Expr)
    values = Dict{Symbol,Symbol}()
    for p in plan.predictors
        length(p.terms) == 1 || continue
        t = only(p.terms)
        t.kind === ComposedTerm && t.options.tree isa Symbol &&
            _symbol_in(t.options.tree, t.columns) && (values[p.name] = t.options.tree)
    end
    aliases = Dict{Symbol,Symbol}()
    !isempty(values) && Meta.isexpr(def, :(=), 2) &&
        Meta.isexpr(def.args[2], :block) || return aliases
    for st in def.args[2].args
        lhs = _location_assignment_name(st)
        lhs !== nothing && get(values, lhs, nothing) === st.args[2] &&
            (aliases[lhs] = st.args[2])
    end
    return aliases
end

# Name the numbered arguments of one `plate(...) do` cell: `choose(p, input)`
# gives the name for argument `p` over `input`, or `nothing` to keep it.
function _name_plate_cell(ex::Expr, choose)
    call, (params, body) = ex.args[1], ex.args[2].args
    inputs = call.args[2:end]
    length(params.args) == length(inputs) || return ex
    used = union!(setdiff!(_all_symbols!(Set{Symbol}(), body),
            Symbol[a for a in params.args if a isa Symbol]),
        filter(!_is_dovar, params.args))
    names = Dict{Symbol,Symbol}()
    for (p, input) in zip(params.args, inputs)
        _is_dovar(p) || continue
        base = choose(p, input)
        base === nothing && continue
        nm, k = base, 1
        while nm in used
            k += 1
            nm = Symbol(base, :_, k)
        end
        push!(used, nm)
        names[p] = nm
    end
    isempty(names) && return ex
    named = Expr(:tuple, Any[get(names, p, p) for p in params.args]...)
    return Expr(:do, call, Expr(:->, named, _rename_cell_arguments(body, names)))
end

# Rename cell arguments in a cell body; a nested cell that rebinds a name
# keeps its own argument.
_rename_cell_arguments(x::Symbol, names) = get(names, x, x)
_rename_cell_arguments(x, names) = x
function _rename_cell_arguments(ex::Expr, names)
    if ex.head === :->
        params = Meta.isexpr(ex.args[1], :tuple) ? ex.args[1].args : Any[ex.args[1]]
        inner = filter(kv -> !(first(kv) in params), names)
        return Expr(:->, ex.args[1], _rename_cell_arguments(ex.args[2], inner))
    end
    return Expr(ex.head, Any[_rename_cell_arguments(a, names) for a in ex.args]...)
end

# The sum of density terms as written, `a + b + c`; no terms is `0.0`.
_sum_terms(terms) = isempty(terms) ? :(0.0) : foldl((a, b) -> :($a + $b), terms)

# `pointwise = plate(inputs...) do dovars...; cell; end` + scalar sum node.
# A plate must be a whole recipe RHS (never nested under `sum`), and the
# do-block body carries a LineNumberNode or the cell types as Any. Response
# `y` and predictor `lp` are always inputs 1-2 (`_ppl_c1/_ppl_c2`). A
# builder marks a value every cell shares as a `Ref(value)` input; the cell
# reads it whole by closing over it (`_plate_closure`).
function _plate_sum_stmts(pointwise::Symbol, node::Symbol, inputs::Vector{Any},
        cell::Union{Expr,Vector{Expr}}; names = Dict{Symbol,Symbol}())
    doex = _plate_closure(inputs, cell isa Expr ? Expr[cell] : cell)
    isempty(names) || (doex = _name_plate_cell(doex, (p, _) -> get(names, p, nothing)))
    return Expr[:($pointwise = $doex), :($node::Float64 = sum($pointwise))]
end

# The data-only normalizer sums of likelihood `label`: the plate split's
# (`_additive_plate_stmts!`, a count law or one whose
# `observation_logdensity_split` holds) and the fused Binomial form's
# (`_binomial_wholevec_stmts`). Preparation folds each to one constant, and the
# C++ entries take it as an input their data entry computes
# (`_entry_normalizers`).
_normalizer_name(label) = Symbol(:_ppl_lnorm_, label)
_lchoose_name(label) = Symbol(:_ppl_lchoose_, label)
_normalizer_names(label) = (_normalizer_name(label), _lchoose_name(label))

# A likelihood whose distribution object splits `logpdf` into the
# parameter-dependent `logkernel` and the data-only `lognormalizer`.
# `law(method)` is the cell's density call through that endpoint, over
# `inputs`; `normalizer` is the `lognormalizer` call over `ninputs`, which hold
# only the response and the data the normalizer reads (its trials). The
# pointwise plate keeps the whole `logpdf`. The summed node adds the kernel
# plate to the normalizer plate, which reads bound data only, so preparation
# folds its sum to one constant and no `loggamma` runs per evaluation.
# Evidence, presence masks, packed rows, ranges and arrays per index rewrite
# the pointwise plate alone; they keep the whole-`logpdf` sum. So does a
# response that stretches over a longer location (a number or one entry
# beside more rows): the normalizer plate iterates the response, so it covers
# the kernel plate's cells only when the response spans the domain.
function _additive_plate_stmts!(pre::Vector{Expr}, r::LikelihoodSpec,
        plan::StructuralPlan, node::Symbol, pw::Symbol, inputs::Vector{Any},
        law, ninputs::Vector{Any}, normalizer::Expr; evidence_support = nothing)
    y = get(plan.columns, r.response, nothing)
    split = r.evidence.kind === :none && r.mi_jobs === nothing &&
        r.range === nothing &&
        !haskey(plan.columns, _observed_mask_name(r.response)) &&
        !_cell_broadcast_response(plan, r) &&
        y isa AbstractArray && length(y) == _response_rows(plan, r)
    cell = _wrap_evidence!(r, plan, pre, inputs, law(:logpdf))
    if r.evidence.kind !== :none && evidence_support !== nothing
        cell = :($evidence_support ? $cell : -Inf)
    end
    kernel = split ? law(:logkernel) : nothing
    if r.weights !== nothing
        wv = _thread_ref!(inputs, r.weights)
        cell = _weighted_cell(wv, cell)
        if split
            kernel = _weighted_cell(wv, kernel)
            normalizer = :($(_thread_ref!(ninputs, r.weights)) * $normalizer)
        end
    end
    stmts = _plate_sum_stmts(pw, node, inputs, cell)
    split || return stmts
    # Each sum is its own statement: a plate whose only consumer is `sum`
    # reduces in place, and the data-only normalizer sum folds by itself.
    pwk, kern = Symbol(:_ppl_pwk_, r.label), Symbol(:_ppl_kernel_, r.label)
    pwn, norm = Symbol(:_ppl_pwn_, r.label), _normalizer_name(r.label)
    return Expr[stmts[1],
        :($pwk = $(_plate_closure(inputs, kernel isa Expr ? Expr[kernel] : kernel))),
        :($kern::Float64 = sum($pwk)),
        :($pwn = $(_plate_closure(ninputs, Expr[normalizer]))),
        :($norm::Float64 = sum($pwn)),
        :($node::Float64 = $kern + $norm)]
end

_is_shared_input(x) = Meta.isexpr(x, :call, 2) &&
    (x.args[1] === :Ref || x.args[1] == GlobalRef(Base, :Ref))

# `plate(lanes...) do lane dovars...; cell; end`: the plate zips the inputs
# other than shared `Ref(value)` ones, and the cell reads each shared value in
# place of its dovar. A shared name is read directly; a shared expression is
# a cell statement reading only shared names, which RK evaluates once,
# outside the loop.
function _plate_closure(inputs::Vector{Any}, cell::Vector{Expr})
    lanes, dovars = Any[], Symbol[]
    names, prefix = Dict{Symbol,Any}(), Expr[]
    body = Expr(:block, cell...)
    bound = _bound_names!(Set{Symbol}(), body)
    for (i, x) in enumerate(inputs)
        if !_is_shared_input(x)
            push!(lanes, x)
            push!(dovars, _dovar(i))
            continue
        end
        value = x.args[2]
        reads = _statement_value_reads!(Set{Symbol}(), value)
        isempty(intersect(reads, bound)) || throw(ContractValidationError(
            "[generator] a plate cell rebinds $(join(intersect(reads, bound), ", ")), " *
            "which it reads as a shared value"))
        value isa Expr ? push!(prefix, :($(_dovar(i)) = $value)) :
            (names[_dovar(i)] = value)
    end
    lambda = Expr(:(->), Expr(:tuple, dovars...),
        Expr(:block, LineNumberNode(0, :generator), prefix...,
            _replace_dovars(body, names).args...))
    return Expr(:do, Expr(:call, :plate, lanes...), lambda)
end

# Every name a cell binds: the locals it assigns and the arguments of the
# cells nested in it.
function _bound_names!(out::Set{Symbol}, ex)
    ex isa Expr || return out
    name = _assigned_name(ex)
    name === nothing || push!(out, name)
    if ex.head === :(->)
        params = ex.args[1]
        for p in (Meta.isexpr(params, :tuple) ? params.args : Any[params])
            Meta.isexpr(p, :(::)) && (p = p.args[1])
            p isa Symbol && push!(out, p)
        end
    end
    foreach(a -> _bound_names!(out, a), ex.args)
    return out
end

# Replace each dovar by its shared value, except under a nested cell that
# takes an argument of the same name.
_replace_dovars(ex, names) = ex
_replace_dovars(ex::Symbol, names) = get(names, ex, ex)
function _replace_dovars(ex::Expr, names)
    isempty(names) && return ex
    if ex.head === :(->)
        inner = copy(names)
        params = ex.args[1]
        for p in (Meta.isexpr(params, :tuple) ? params.args : Any[params])
            Meta.isexpr(p, :(::)) && (p = p.args[1])
            p isa Symbol && delete!(inner, p)
        end
        return Expr(:(->), ex.args[1], _replace_dovars(ex.args[2], inner))
    end
    return Expr(ex.head, Any[_replace_dovars(a, names) for a in ex.args]...)
end

# Case-A `mi()` gather naming, per response (`_ppl_mi_<label>_<ref>`):
# twin responses sharing one predictor gather through distinct nodes.
_mi_gather_name(label::Symbol, ref::Symbol) = Symbol(:_ppl_mi_, label, :_, ref)

# Gather a computed full-length node by `Jobs` (an lp/rate/shape/scale
# node the emitter created), returning the short node. Scalars broadcast.
# The gather is its own short plate over `Jobs` whose cell closes over the
# source (the ordinal `c[yv]` per-lane-gather precedent).
function _mi_gather_node!(pre::Vector{Expr}, jobs::Symbol, node::Symbol,
        label::Symbol)
    g = _mi_gather_name(label, node)
    jv = _dovar(1)
    getter = GlobalRef(@__MODULE__, :_mi_row_value)
    body = Expr(:block, LineNumberNode(0, :generator), :($getter($node, $jv)))
    lambda = Expr(:(->), Expr(:tuple, jv), body)
    doex = Expr(:do, Expr(:call, :plate, jobs), lambda)
    push!(pre, :($g = $doex))
    return g
end

# Thread a Symbol ref as a plate input (returning its do-var); Real
# literals inline (`as_int` for Poisson bounds — validated integer-valued).
function _thread_ref!(inputs::Vector{Any}, ref, as_int::Bool = false)
    if ref isa Symbol
        push!(inputs, ref)
        return _dovar(length(inputs))
    end
    return as_int ? Int(ref) : Float64(ref)
end
# Trials read from the model's integer state: the cell reads that value as
# it reads a data column, one entry per observation or one shared number.
_thread_ref!(inputs::Vector{Any}, ref::TrialsValue, as_int::Bool = false) =
    _thread_ref!(inputs, ref.name, as_int)

# A weighted cell. A cell that is a lazy branch keeps the branch as its own
# cell statement (`_ppl_arm = c ? a : b`) with the weight applied after it:
# only a top-level branch is visible to plate lowering, which splits the
# lanes when the condition reads bound data only.
function _weighted_cell(wv, cell::Expr)
    cell.head === :if || return :($wv * $cell)
    return Expr[:(_ppl_arm::Float64 = $cell), :($wv * _ppl_arm)]
end

# Keep the response, location and any varying scale in the same plate
# positions for the observation query. A shared scale or degrees of freedom
# is then also visible to RK when it prepares the sum.
function _location_scale_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan,
        node::Symbol, pw::Symbol, law::_LocationScaleFamily)
    pre = Expr[]
    lp = _response_value_node!(pre, r, plan)
    inputs = Any[r.response, lp]
    yv, lpv = _dovar(1), _dovar(2)
    ref = law.binding
    # Preserve a caller's literal types too; only the owned law boundary
    # below may promote a numerical argument.
    thread(value) = value isa Real ? value : _thread_ref!(inputs, value)
    # A shape argument (`nu`, an extra port) the kernel reads as `Float64`
    # (`_reads_float64`) needs no promotion there: the law's ports in
    # `unported` take it as it is.
    unported = Set{Symbol}()
    function thread_shape(key::Symbol, value)
        value isa Symbol && _reads_float64(plan, value) && push!(unported, key)
        return thread(value)
    end
    scale_port, scale = _scale_coordinate!(pre, r, plan, ref, :scale)
    sref = thread(scale)
    values = (; location = :location => lpv, scale = scale_port => sref)
    valid = scale_port === :scale ? :($sref > 0) : :($sref > -Inf)
    if r.nu !== nothing
        nu_port, nu = _scale_coordinate!(pre, r, plan, ref, :nu, r.nu, Symbol(r.label, :_nu))
        nuv = thread_shape(:nu, nu)
        values = (; values..., nu = nu_port => nuv)
        lower = nu_port === :nu ? 0.0 : -Inf
        valid = :($valid && $nuv > $lower)
    end
    for (port, name) in zip(_location_scale_extra_ports(law), r.extra_predictors)
        values = merge(values, NamedTuple{(port,)}((port => thread_shape(port, name),)))
    end
    ctor = isdefined(PPLGeneratedModels, ref.name) &&
        getglobal(PPLGeneratedModels, ref.name) === getglobal(ref.mod, ref.name) ? ref.name : ref
    # The owned distribution kernels expose Float64 numerical ports. Adapt
    # their arguments at the same boundary as scalar priors; the source
    # values (including integer state) and other readers keep their types.
    # Caller-authored location-scale kernels retain their declared contract.
    # A law bound in link space takes its port by keyword; the adaptation is
    # the same for every port. A `Float64` shape argument is read as it is,
    # as by scalar priors: a shared `nu` then reaches the kernel itself,
    # which evaluates what `nu` alone determines once (RK
    # `_jax_guarded_scalar`). The scale keeps its port: RK's stable rewrites
    # divide by the unit product `1.0 * exp(x)` of a sampled scale with one
    # reciprocal before the plate's cells, in the law's lazy arm too
    # (`_rk_div_by_unit_scale`), and by a bare `exp(x)` there once per cell.
    owned = ref.mod === DistributionKernelSources
    port(value) = owned ? _float64_port(value) : value
    bindings = map(p -> first(values[p]) =>
        (p in unported ? last(values[p]) : port(last(values[p]))), law.ports)
    object = if first.(bindings) == law.ports
        Expr(:call, ctor, last.(bindings)...)
    else
        _law_object(ctor, bindings...)
    end
    endpoint(method, value) = Expr(:call,
        Expr(:., object, QuoteNode(method)), port(value))
    observations = get(plan.columns, r.response, nothing)
    if r.weights === nothing && r.evidence.kind === :none && observations isa AbstractArray &&
            observation_logdensity_split(getglobal(ref.mod, ref.name), eltype(observations))
        density = method -> :($valid ? $(endpoint(method, yv)) : -Inf)
        normalizer = Expr(:call, Expr(:., :($ctor(;)), QuoteNode(:lognormalizer)),
            port(_dovar(1)))
        stmts = _additive_plate_stmts!(pre, r, plan, node, pw, inputs, density,
                                      Any[r.response], normalizer)
        return Expr[pre..., stmts...]
    end
    cell = _wrap_evidence!(r, plan, pre, inputs, endpoint(:logpdf, yv);
        cdf = b -> endpoint(:cdf, b), ccdf = b -> endpoint(:ccdf, b))
    cell = :($valid ? $cell : -Inf)
    if r.weights !== nothing
        cell = _weighted_cell(_thread_ref!(inputs, r.weights), cell)
    end
    return Expr[pre..., _plate_sum_stmts(pw, node, inputs, cell)...]
end

# Bernoulli Bool normalization (snag `bernoulli-int-la-78487520`): a
# non-Bool validated 0/1 response column reads through a NAMED
# `_ppl_yb_<label>` recipe instead of an in-cell `yv != 0` comparison.
# The recipe is data-only so `bound=` folds it exactly once (the
# `_ppl_yf_` precedent — zero per-eval alloc, verified); the plate then
# reads Bool lanes and the endpoint's lazy branch never sees a computed
# comparison, which misdifferentiates under native Enzyme in some plate
# shapes (observed: -10.10 vs true -4.97, NaN on perturbation; the same
# math inline or over Bool lanes is exact). Dense `Vector{Bool}`:
# broadcast comparison yields a BitVector and BitArrays are
# overlay-hostile (the kernel-plate twin precedent). Bool columns skip
# the recipe. Returns the plate input symbol and the cell lane ref.
_ybool_name(label::Symbol) = Symbol(:_ppl_yb_, label)

# A column whose element type is exactly Bool. Type tests rather than an
# `eltype` call keep this check concretely inferred.
_is_bool_column(col) = col isa Bool || col isa AbstractArray{Bool}

# Count endpoints take integer values. Keep the caller's Bool column available
# to every other reader and form a separate zero/one integer value for the
# density. This data-only recipe is shared by native and compiled execution.
function _count_yplate!(pre::Vector{Expr}, plan::StructuralPlan,
        y::Symbol, label::Symbol)
    _is_bool_column(plan.columns[y]) || return y
    yi = Symbol(:_ppl_yi_, label)
    push!(pre, :($yi = Int.($y)))
    return yi
end

function _bernoulli_yplate!(pre::Vector{Expr}, plan::StructuralPlan,
        y::Symbol, label::Symbol, yv::Symbol)
    col = plan.columns[y]
    _is_bool_column(col) && return y, yv
    yb = _ybool_name(label)
    push!(pre, :($yb = Array{Bool}($y .!= 0)))
    return yb, yv
end

function _bernoulli_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    y = r.response
    yv = _dovar(1)
    pre = Expr[]
    yin, yref = _bernoulli_yplate!(pre, plan, y, r.label, yv)
    inputs = Any[yin]
    port, input = _response_coordinate!(pre, r, plan, :bernoulli, :p)
    pv = _thread_ref!(inputs, input)
    dist = _law_object(:bernoulli, port => pv)
    cell = :($dist.logpdf($yref))
    # An inverse probability link already produces a probability. Values
    # supplied directly still need their support checked before the density.
    if port === :p && (_is_bare_param_location(r, plan) ||
            r.link ∉ (LogitLink, ProbitLink, CloglogLink))
        cell = :((($pv >= 0) & ($pv <= 1)) ? $cell : -Inf)
    end
    cell = _wrap_evidence!(r, plan, pre, inputs, cell)
    if r.weights !== nothing
        wv = _thread_ref!(inputs, r.weights)
        cell = _weighted_cell(wv, cell)
    end
    return Expr[pre..., _plate_sum_stmts(pw, node, inputs, cell)...]
end

# A response converted to Float64, named so binding folds it.
_yfloat_name(label::Symbol) = Symbol(:_ppl_yf_, label)

# Fused whole-vector Binomial-logit likelihood (base case). For counts the
# contract keeps within `0..n`, `Σ binomial(; n = nᵢ, logit = ηᵢ).logpdf(yᵢ)`
# is `Σ yᵢ·ηᵢ − Σ nᵢ·log1pexp(ηᵢ) + C`, with `C = Σ log C(nᵢ, yᵢ)` a NAMED
# data-only recipe over the bound response and trials (`_ppl_lchoose_<label>`):
# `bound=` folds it to a constant, so no `loggamma` runs per evaluation, and
# a binding with other counts computes its own. Trials are a number (a
# literal or bound data), which scales one `sum(log1pexp, η)`, or a column
# with one entry per response entry (`_wholevec_trials`). Gradient stays
# ordinary AD.
function _binomial_wholevec_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol)
    y = r.response
    lp = _location_node(r, plan)
    yf = _yfloat_name(r.label)
    nf = Symbol(:_ppl_nf_, r.label)
    cterm = _lchoose_name(r.label)
    scalar = r.trials isa Int || get(plan.columns, r.trials, nothing) isa Number
    trials = r.trials isa Int ? Float64(r.trials) :
        scalar ? :(Float64($(r.trials))) : :(Float64.($(r.trials)))
    tail = scalar ?
        :($nf * sum(log1pexp, $lp)) : :(dot($nf, log1pexp.($lp)))
    # The two producers share their data-only binomial coefficient. A grouped
    # sum competes with the direct formula only when binding weighted its cells.
    pw = _pw_name(r.label)
    pwk = Symbol(:_ppl_pwk_, r.label)
    plate = _binomial_plate_stmts(r, plan, node, pw)
    point = findfirst(st -> _assigned_name(st) === pw, plate)
    rows = findfirst(st -> _assigned_name(st) === pwk, plate)
    yi = _is_bool_column(plan.columns[y]) ? Symbol(:_ppl_yi_, r.label) : y
    out = Expr[plate[1:point]...,
        :($yf = Float64.($yi)),
        :($nf = $trials),
        :($cterm::Float64 = sum(loggamma.($nf .+ 1.0) .- loggamma.($yf .+ 1.0) .-
            loggamma.($nf .- $yf .+ 1.0))),
        :($node::Float64 = dot($yf, $lp) - $tail + $cterm),
    ]
    if rows !== nothing
        push!(out, plate[rows], :($node::Float64 = $(GlobalRef(ReactiveKernels, :_grouped_sum))($pwk, $cterm)))
    end
    return out
end

# Trials the fused Binomial form reads: a number (a literal or bound data),
# or a column with one entry per response entry. A one-entry column
# stretching over the rows keeps the plate path, which broadcasts it.
function _wholevec_trials(r::LikelihoodSpec, plan::StructuralPlan)
    r.trials isa Int && return true
    t = get(plan.columns, r.trials, nothing)
    y = get(plan.columns, r.response, nothing)
    y isa AbstractVector || return false
    return t isa Integer || t isa AbstractVector && length(t) == length(y)
end

function _poisson_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    y = r.response
    pre = Expr[]
    inputs = Any[y]
    yv = _dovar(1)
    port, input = _response_coordinate!(pre, r, plan, :poisson, :rate)
    value = _thread_ref!(inputs, input)
    dist = _law_object(:poisson, port => value)
    law = m -> port === :rate ? :($value >= 0 ? $dist.$m($yv) : -Inf) : :($dist.$m($yv))
    # The keyword form binds no owner port: the normalizer reads none.
    normalizer = :(poisson(; ).lognormalizer($(_dovar(1))))
    stmts = _additive_plate_stmts!(pre, r, plan, node, pw, inputs, law, Any[y], normalizer)
    return Expr[pre..., stmts...]
end

# ZIP plate: the Poisson-plate shape with a zero-inflation argument —
# validation guarantees `zi` (a sampled name, a literal, or a
# predictor-fed zi submodel). The shared evidence algebra wraps the
# `zero_inflated_poisson` endpoint before optional weights. A zi
# predictor binds its constrained vector once (`_ppl_sc_`, the
# scale-predictor precedent — linked per use at the contract gate) and the
# plate iterates it per cell.
function _zip_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    y = r.response
    pre = Expr[]
    ziarg = _scale_use_plate_arg(r, plan, pre, r.zi, r.label)
    port, input = _response_coordinate!(pre, r, plan, :zero_inflated_poisson, :rate)
    inputs = Any[y, input]
    yv, value = _dovar(1), _dovar(2)
    ziref = _float64_slot_port(plan, ziarg, _thread_ref!(inputs, ziarg))
    dist = _law_object(:zero_inflated_poisson, port => value, :zi => ziref)
    valid = :(($ziref >= 0) & ($ziref <= 1))
    port === :rate && (valid = :($value >= 0 && $valid))
    cell = :($valid ? $dist.logpdf($yv) : -Inf)
    cell = _wrap_evidence!(r, plan, pre, inputs, cell)
    if r.weights !== nothing
        wv = _thread_ref!(inputs, r.weights)
        cell = _weighted_cell(wv, cell)
    end
    return Expr[pre..., _plate_sum_stmts(pw, node, inputs, cell)...]
end

# Hurdle-Poisson likelihood (SB `hurdle_poisson` mirror): a zero part
# plus a zero-truncated Poisson positive part. Per cell:
# `y == 0 ? log(p0) : log1p(-p0) + poisson_logpdf - log(1 - e^-λ)`.
# The Poisson factor reuses the `poisson(; log_rate)` endpoint HAVE
# (the Poisson-plate precedent). The truncation correction is the
# closed form `log(-expm1(-λ))` (Poisson cdf(0) is exactly e^-λ; SB
# subtracts `poisson_lccdf(0 | λ)` — the same quantity). The `y == 0`
# select is lazy, so the positive
# count's density and truncation correction remain inactive at zero.
# p_zero threads scalar or via the `_ppl_sc_` node
# (the scale-predictor precedent — a hurdle p_zero predictor is
# linked per use at the contract gate). The shared evidence algebra supplies
# the hurdle tails before optional weights. No whole-vector fusion yet: both parts carry
# per-cell parameter-dependent work (the truncation correction varies
# with λ even for scalar p_zero) — a perf-lane follow-up, not this
# slice.
function _hurdle_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    y = r.response
    pre = Expr[]
    sarg = _scale_plate_arg(r, plan, pre)
    port, input = _response_coordinate!(pre, r, plan, :poisson, :rate)
    inputs = Any[y, input]
    yv, value = _dovar(1), _dovar(2)
    p0v = _thread_ref!(inputs, sarg)
    rate = _observation_port(:poisson, Dict(port => value), :rate)
    distribution = _law_object(:poisson, port => value)
    base = :($distribution.logpdf($yv))
    trunc = :(log(-expm1(-$rate)))
    cell = :($yv == 0 ? log($p0v) : log1p(-$p0v) + $base - $trunc)
    cell = :($rate > 0 && (($p0v >= 0) & ($p0v <= 1)) ? $cell : -Inf)
    cell = _wrap_evidence!(r, plan, pre, inputs, cell;
        cdf = b -> :($b < 0 ? 0.0 : ($b == 0 ? $p0v :
            $p0v + (1 - $p0v) * ($distribution.cdf($b) - exp(-$rate)) / (-expm1(-$rate)))),
        ccdf = b -> :($b < 0 ? 1.0 : (1 - $p0v) * $distribution.ccdf($b) / (-expm1(-$rate))))
    if r.weights !== nothing
        wv = _thread_ref!(inputs, r.weights)
        cell = _weighted_cell(wv, cell)
    end
    return Expr[pre..., _plate_sum_stmts(pw, node, inputs, cell)...]
end

# Von-Mises likelihood (SB `brm_von_mises_lpdf` mirror): the branch
# structure spelled exactly — `kappa <= 0 → -Inf` outermost, then the
# support guard (exact: `y` outside inclusive `[mu - pi, mu + pi]`;
# circular: `y` outside half-open `[lo, hi)`), then the Stan-native
# in-support value `-log2π - log(I0(κ)) + κ*cos(y - mu)` with the SB
# `log2π` literal `1.8378770664093456` and the SB pi literal
# `3.141592653589793`. The circular mu wrap is the SB fmod spelling
# `lo + rem(rem(mu - lo, w) + w, w)`. The identity link needs no mu
# precompute (the lp node IS mu); kappa threads via `_scale_plate_arg`
# (scalar sampled/literal/assignment/column, or a log-link predictor —
# the hurdle precedent, linked per use at the contract gate). All guards are
# lazy `?:` (never eager `ifelse`); bound-data conditions (circular
# support, literal/column kappa) split the plate per taken arm at
# prepare, while live conditions (sampled/predictor kappa, exact
# moving support) keep their authored branch to the backend. Weights
# multiply the cell (the NB2 precedent). Evidence uses the shared wrapper algebra. No whole-vector fusion yet —
# a perf-lane follow-up, not this slice.
function _vonmises_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    y = r.response
    pre = Expr[]
    lp = _response_value_node!(pre, r, plan)
    sarg = _scale_plate_arg(r, plan, pre)
    inputs = Any[y, lp]
    yv, muv = _dovar(1), _dovar(2)
    kapv = _thread_ref!(inputs, sarg)
    if r.interval === nothing
        base = :(-1.8378770664093456 - log(besseli(0, $kapv)) +
            $kapv * cos($yv - $muv))
        inner = :($yv > $muv + 3.141592653589793 ? -Inf : $base)
        sup = :($yv < $muv - 3.141592653589793 ? -Inf : $inner)
    else
        lo = _thread_ref!(inputs, r.interval[1])
        hi = _thread_ref!(inputs, r.interval[2])
        w = :($hi - $lo)
        wmu = :($lo + rem(rem($muv - $lo, $w) + $w, $w))
        base = :(-1.8378770664093456 - log(besseli(0, $kapv)) +
            $kapv * cos($yv - $wmu))
        inner = :($yv >= $hi ? -Inf : $base)
        support = :($yv < $lo ? -Inf : $inner)
        valid = :(isfinite($lo) && isfinite($hi) && $lo < $hi &&
            abs($w - $(2 * Float64(pi))) <= $(8eps(Float64) * 2 * Float64(pi)))
        sup = :($valid ? $support : -Inf)
    end
    cell = :($kapv <= 0 ? -Inf : $sup)
    ecdf = if r.interval === nothing
        b -> :(rk_von_mises_cdf($muv, $kapv, $b))
    else
        lo, hi = r.interval
        b -> :(rk_von_mises_periodic_cdf($muv, $kapv, $b, $lo, $hi))
    end
    cell = _wrap_evidence!(r, plan, pre, inputs, cell; cdf=ecdf, ccdf=b -> :(1.0 - $(ecdf(b))))
    if r.weights !== nothing
        wv = _thread_ref!(inputs, r.weights)
        cell = _weighted_cell(wv, cell)
    end
    return Expr[pre..., _plate_sum_stmts(pw, node, inputs, cell)...]
end

function _binomial_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    y = r.response
    pre = Expr[]
    yin = _count_yplate!(pre, plan, y, r.label)
    inputs = Any[yin]
    yv = _dovar(1)
    port, input = _response_coordinate!(pre, r, plan, :binomial, :p)
    pv = _thread_ref!(inputs, input)
    nv = _thread_ref!(inputs, r.trials, true)
    dist = _law_object(:binomial, :n => nv, port => pv)
    law = m -> port === :p ? :((($pv >= 0) & ($pv <= 1)) ? $dist.$m($yv) : -Inf) :
        :($dist.$m($yv))
    ninputs, normalizer = _binomial_normalizer(yin, r, :binomial)
    stmts = _additive_plate_stmts!(pre, r, plan, node, pw, inputs, law, ninputs, normalizer)
    return Expr[pre..., stmts...]
end

# The `lognormalizer` cell of a Binomial-coefficient family (`binomial`,
# `zero_inflated_binomial`, or its logit-zi companion): it reads the response
# and the trials only.
function _binomial_normalizer(yin, r::LikelihoodSpec, family::Symbol)
    ninputs = Any[yin]
    nn = _thread_ref!(ninputs, r.trials, true)
    return ninputs, :($family(; n = $nn).lognormalizer($(_dovar(1))))
end

# Prob-space Binomial (SB `binomial(n, theta)` with a Beta prior — the Rate
# family): the location is the Beta parameter name itself (no LP node —
# the Categorical `r.predictor`-as-symbol precedent), threaded scalar
# through the plate against the positional prob-space kernel.
function _binomial_prob_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    y = r.response
    pre = Expr[]
    yin = _count_yplate!(pre, plan, y, r.label)
    inputs = Any[yin]
    yv = _dovar(1)
    nref = _thread_ref!(inputs, r.trials, true)
    pref = _thread_ref!(inputs, r.predictor)
    law = m -> :(binomial($nref, $pref).$m($yv))
    ninputs, normalizer = _binomial_normalizer(yin, r, :binomial)
    stmts = _additive_plate_stmts!(pre, r, plan, node, pw, inputs, law, ninputs, normalizer)
    return Expr[pre..., stmts...]
end

# Zero-inflated-Binomial plate (the ZIB head): prob-space scalar p (the
# BinomialProb precedent) plus the zi slot (the ZIP precedent). The
# kernel endpoint takes all three positionally; weights multiply the
# cell (the NB2 precedent).
function _zib_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    y = r.response
    pre = Expr[]
    zi_logit = _unit_complement_logit(plan, r.zi)
    family = zi_logit === nothing ? :zero_inflated_binomial : :zero_inflated_binomial_logit_zi
    port, p = _response_coordinate!(pre, r, plan, family, :p)
    if zi_logit === nothing
        ziarg = _scale_use_plate_arg(r, plan, pre, r.zi, Symbol(r.label, :_zi))
    else
        ziarg = Symbol(:_ppl_zilogit_, r.label)
        push!(pre, :($ziarg::Float64 = $zi_logit))
    end
    yin = _count_yplate!(pre, plan, y, r.label)
    inputs = Any[yin]
    yv = _dovar(1)
    nref = _thread_ref!(inputs, r.trials, true)
    pref = _thread_ref!(inputs, p)
    ziref = _float64_slot_port(plan, ziarg, _thread_ref!(inputs, ziarg))
    zi_port = zi_logit === nothing ? :zi : :zi_logit
    dist = _law_object(family, :n => nref, port => pref, zi_port => ziref)
    law = function (method)
        cell = :($dist.$method($yv))
        if zi_logit === nothing
            cell = :((($ziref >= 0) & ($ziref <= 1)) ? $cell : -Inf)
        end
        return port === :p ? :((($pref >= 0) & ($pref <= 1)) ? $cell : -Inf) : cell
    end
    ninputs, normalizer = _binomial_normalizer(yin, r, family)
    stmts = _additive_plate_stmts!(pre, r, plan, node, pw, inputs, law, ninputs, normalizer)
    return Expr[pre..., stmts...]
end

function _nb2_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    y = r.response
    pre = Expr[]
    port, input = _response_coordinate!(pre, r, plan, :negative_binomial2, :mu)
    inputs = Any[y, input]
    yv, value = _dovar(1), _dovar(2)
    phi_port, phi_input = _scale_coordinate!(pre, r, plan, :negative_binomial2, :phi)
    phi = _thread_ref!(inputs, phi_input)
    bindings = Pair[port => value, phi_port => phi]
    dist = _law_object(:negative_binomial2, bindings...)
    # One value for every row is converted once (`_converted_response!`). An
    # evidence cell reads its endpoints from one law object and keeps the
    # link-space inputs.
    converted = Dict{Symbol,Any}()
    if r.evidence.kind === :none
        alternative = _converted_response!(pre, inputs, r, plan, port, :mu, :positive)
        alternative === nothing || (converted[port] = alternative)
        alternative = _converted_scale!(pre, inputs, r, plan, phi_port, :phi, :positive)
        alternative === nothing || (converted[phi_port] = alternative)
    end
    law = m -> _with_converted_arm(:($dist.$m($yv)), :negative_binomial2, bindings, converted)
    normalizer = :(negative_binomial2(;).lognormalizer($(_dovar(1))))
    lower = port === :mu ? 0.0 : -Inf
    stmts = _additive_plate_stmts!(pre, r, plan, node, pw, inputs, law, Any[y], normalizer;
        evidence_support = :($phi > 0 && $value >= $lower))
    return Expr[pre..., stmts...]
end

# The scale argument a likelihood plate threads per cell: scalar scales
# (parameter, assignment, literal, raw data column) pass through untouched;
# a predictor-fed scale binds its constrained vector once
# (`_ppl_sc_<label>`, the `_ppl_mu_`/`_ppl_rate_` precompute precedent —
# the link inverts here, never inside the cell) and the plate iterates
# the node. Link inversion reuses the shared ordinary inverse-link
# mathematics used by generated arguments.
_sc_name(label::Symbol) = Symbol(:_ppl_sc_, label)

function _scale_plate_arg(r::LikelihoodSpec, plan::StructuralPlan, pre::Vector{Expr})
    return _scale_use_plate_arg(r, plan, pre, r.scale, r.label)
end

# One scale-slot use over a likelihood plate: scalar scales pass through
# untouched; a predictor-fed scale binds its constrained vector once
# (`_ppl_sc_<label>`) and the plate iterates the node. Mixture
# components pass their own use + per-component label.
function _scale_use_plate_arg(r::LikelihoodSpec, plan::StructuralPlan,
        pre::Vector{Expr}, s, label::Symbol)
    s isa ScalePredictorRef || return s
    pred = _predictor(plan, s.predictor)
    lp = pred.name
    sc = _sc_name(label)
    rhs = _inverse_link_expr(s.link, lp)
    # The annotation is load-bearing for AD, not decoration: it proves the
    # plate input `:axis` statically, so `prepare` lowers the straight-line
    # plate form. Unannotated (metadata-`Any`) vector inputs lower with the
    # runtime `_authored_plate_is_axis` / `_plate_dependency_changed` guards,
    # whose form defeats Enzyme's static-activity analysis on some endpoint
    # bodies (NB2, found by test: silently wrong gradients). The eltype-free
    # array annotation retains matrix/tensor axes and integer offset LPs;
    # a parameter-only composed expression retains scalar metadata.
    typ = _predictor_value_type(plan, pred)
    push!(pre, :($sc::$typ = $rhs))
    return sc
end

# Linked values retain the raw predictor's broadcast shape. The explicit
# scalar/array type also lets plate AD determine activity without a runtime
# shape guard. Ordinary vector designs keep their existing annotation.
function _predictor_value_type(plan::StructuralPlan, pred::PredictorSpec)
    _broadcast_affine(plan, pred) || return :AbstractVector
    _scalar_valued_predictor(plan, pred) && return :Number
    scalar = all(pred.terms) do t
        t.kind === InterceptTerm && return true
        t.kind in (ContinuousTerm, OffsetTerm) &&
            return all(c -> get(plan.columns, c, nothing) isa Number, t.columns)
        t.kind === ComposedTerm || return false
        isempty(t.columns) || return false
        return all(q -> _predictor_value_type(plan, _predictor(plan, q)) === :Number,
            t.options.subs)
    end
    return scalar ? :Number : :AbstractArray
end

# Inverse links are ordinary pure arithmetic in every slot. The same
# expression feeds primal, native AD and compiled AD.
_inverse_link_expr(link::LinkFunction, value) =
    _inverse_link_expr(Val(link), value)
_inverse_link_expr(::Val{IdentityLink}, value) = value
_inverse_link_expr(::Val{LogLink}, value) = :(exp.($value))
_inverse_link_expr(::Val{LogitLink}, value) = :(_ppl_logistic.($value))
_inverse_link_expr(::Val{ProbitLink}, value) = :(0.5 .* erfc.(.-$value ./ sqrt(2)))
_inverse_link_expr(::Val{CloglogLink}, value) = :(-expm1.(-exp.($value)))

function _beta_shape_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan,
        node::Symbol, pw::Symbol)
    pre = Expr[]
    inputs = Any[r.response, _location_node(r, plan)]
    y, alpha = _dovar(1), _dovar(2)
    beta_arg = _thread_ref!(inputs, _scale_plate_arg(r, plan, pre))
    valid = :(isfinite($alpha) && $alpha > 0 &&
        isfinite($beta_arg) && $beta_arg > 0)
    # The ordinary Beta density stays inside the domain branch. The
    # existing owned logbeta callable carries its generated derivative
    # rule; endpoint expansion cannot currently bind that global here.
    density = :(($alpha - 1) * log($y) +
        ($beta_arg - 1) * log1p(-$y) - logbeta($alpha, $beta_arg))
    density = _wrap_evidence!(r, plan, pre, inputs, density;
        cdf = b -> :(beta($alpha, $beta_arg).cdf($b)),
        ccdf = b -> :(beta($alpha, $beta_arg).ccdf($b)))
    cell = :($valid ? $density : -Inf)
    if r.weights !== nothing
        weight = _thread_ref!(inputs, r.weights)
        cell = _weighted_cell(weight, cell)
    end
    return Expr[pre..., _plate_sum_stmts(pw, node, inputs, cell)...]
end

# Reference-coded multi-logit categorical (SB `CategoricalLogit`): K−1
# linear predictors supply the non-reference logits; class 1 is the
# implicit zero reference. The cell is the `categorical_logit_ref` math
# in scalar form (per-row logit vectors would need matrix assembly):
# the observed term selects by `y` (ifelse chain) and the normalizer is
# a max-shifted log-sum-exp over (0, etas...) — linear-size in K (a
# nested logaddexp chain would double nodes per level; the max chain is
# re-embedded per term, so K² worst case — K is small).
function _categorical_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    _categorical_logit_slices(r) &&
        return _categorical_slices_plate_stmts(r, plan, node, pw)
    pre = Expr[]
    preds = [r.predictor; r.extra_predictors...]
    inputs = Any[r.response, preds...]
    yv = _dovar(1)
    etas = [_dovar(i) for i in 2:length(inputs)]
    K = length(preds) + 1
    obs = :(0.0)
    for j in K:-1:2
        obs = :(ifelse($yv == $j, $(etas[j-1]), $obs))
    end
    m = :(0.0)
    for e in etas
        m = :(max($m, $e))
    end
    sumexp = :(exp(0.0 - $m))
    for e in etas
        sumexp = :($sumexp + exp($e - $m))
    end
    cell = :($obs - ($m + log($sumexp)))
    function categorical_tail(b, upper)
        terms = Any[upper ? :($b < 1 ? exp(-$m) : 0.0) : :($b >= 1 ? exp(-$m) : 0.0)]
        for j in 2:K
            t = upper ? :($b < $j ? exp($(etas[j-1]) - $m) : 0.0) :
                :($b >= $j ? exp($(etas[j-1]) - $m) : 0.0)
            push!(terms,t)
        end
        numerator=foldl((a,b)->:($a+$b),terms)
        :($numerator / $sumexp)
    end
    cell = _wrap_evidence!(r,plan,pre,inputs,cell;
        cdf=b->categorical_tail(b,false),ccdf=b->categorical_tail(b,true))
    if r.weights !== nothing
        wv = _thread_ref!(inputs, r.weights)
        cell = _weighted_cell(wv,cell)
    end
    return Expr[pre..., _plate_sum_stmts(pw,node,inputs,cell)...]
end

# Reference-coded multi-logit categorical over the slices of one logit
# matrix (`y .~ CategoricalLogit.(eachrow(E))` / `eachcol(E)`). One plate
# pairs observation `i` with its slice, and the cell is the
# `categorical_logit_ref` law over that slice
# (`_ppl_categorical_logit_ref_logpdf`): the observed class's logit minus
# the log-sum-exp over the slice and the zero reference, in two passes that
# allocate nothing. The class count is the slice length + 1 when the model
# runs, so the emitted program is the same for every K. An observation
# beyond its slice is outside the law's support; the lazy guard keeps the
# gather in bounds.
function _categorical_slices_plate_stmts(r::LikelihoodSpec,
        plan::StructuralPlan, node::Symbol, pw::Symbol)
    pre = Expr[]
    slices = r.logit_slices === :rows ? :eachrow : :eachcol
    inputs = Any[r.response, :($slices($(r.predictor)))]
    yv, row = _dovar(1), _dovar(2)
    levels = :(length($row) + 1)
    law = :(ReactiveKernelsPPL._ppl_categorical_logit_ref_logpdf($row, $yv))
    tail = (b, upper) -> :(ReactiveKernelsPPL._ppl_categorical_logit_ref_tail(
        $row, $b, $upper))
    cell = r.evidence.kind === :none ? :(1 <= $yv && $yv <= $levels ? $law : -Inf) :
        _wrap_evidence!(r, plan, pre, inputs, law;
            cdf = b -> tail(b, false), ccdf = b -> tail(b, true), levels)
    if r.weights !== nothing
        wv = _thread_ref!(inputs, r.weights)
        cell = _weighted_cell(wv, cell)
    end
    return Expr[pre..., _plate_sum_stmts(pw, node, inputs, cell)...]
end

# The lower (`upper = false`: P(y ≤ b)) or upper (`upper = true`:
# P(y > b)) tail of the reference-coded categorical over its K−1
# non-reference logits, the positional emitter's `categorical_tail` with
# its class loop kept at run time. Each tail sums its own classes, so
# neither is formed as one minus the other. Its source is recorded so a JAX
# module translates it; the logits are Float64, as the response's are.
@traceable function _ppl_categorical_logit_ref_tail(nonreference::AbstractVector,
        b, upper::Bool)
    m = 0.0
    for j in eachindex(nonreference)
        m = max(m, nonreference[j])
    end
    reference = exp(-m)
    total = reference
    part = (upper ? b < 1 : b >= 1) ? reference : 0.0
    for j in eachindex(nonreference)
        term = exp(nonreference[j] - m)
        total += term
        part += (upper ? b < j + 1 : b >= j + 1) ? term : 0.0
    end
    return part / total
end

# Stable log-logistic (Stan `log_inv_logit`): `-log1pexp(-z)`, the RK
# Bernoulli-logit law's form. Its lazy branches evaluate one `exp` and one
# `log1p`, with no overflow in either tail. An eager `ifelse` of the two
# one-sided forms evaluated both, doubling every ordinal cell's work.
_log_inv_logit(z) = :(-log1pexp(-$z))

# Ordinal link log-CDF / log-CCDF over a scalar z. Probit shares the
# distribution's stable log tails with ordinary Normal evidence.
function _ordinal_logF(link::LinkFunction, z)
    link === LogitLink && return _log_inv_logit(z)
    link === ProbitLink && return :(normal(0.0, 1.0).logcdf($z))
    return :(log(-expm1(-exp($z))))
end
function _ordinal_logCC(link::LinkFunction, z)
    link === LogitLink && return _log_inv_logit(:(-$z))
    link === ProbitLink && return :(normal(0.0, 1.0).logccdf($z))
    return :(-exp($z))
end

_log_diff_exp(a, b) = _evidence_logdifference(a, b)

# Interior cumulative level `F(hi) - F(lo)` (hi = d*(c[y] - eta) ≥
# lo = d*(c[y-1] - eta); `gap` = d*(c[y-1] - c[y]) = lo - hi ≤ 0). Logit
# takes the exact identity F(hi) - F(lo) = F(hi) (1 - F(lo)) (1 - exp(gap))
# (Stan `log_inv_logit_diff`): log-CDF plus log-CCDF, each exact in both
# tails, plus a term that reads only the scaled cutpoint gap — absolute
# error ~eps for any gap, and no eta in it, so with data cutpoints the
# reverse pass skips it. `log_diff_exp` of two log-CDFs instead cancels when
# both cutpoints lie far above eta (both log-CDFs near 0), so probit and
# cloglog take the mass there from the complementary tails,
# CC(lo) (1 - CC(hi) / CC(lo)), whose log-CCDFs keep it. The selection is a
# lazy branch on the live `lo`: only its arm runs, so a log-CCDF that
# underflows in the other arm gives no NaN partial.
function _ordinal_interior_logmass(link::LinkFunction, hi, lo, gap)
    link === LogitLink && return :($(_ordinal_logF(link, hi)) +
        $(_ordinal_logCC(link, lo)) + log(-expm1($gap)))
    upper = :($(_ordinal_logCC(link, lo)) +
        log(-expm1($(_ordinal_logCC(link, hi)) - $(_ordinal_logCC(link, lo)))))
    lower = _log_diff_exp(_ordinal_logF(link, hi), _ordinal_logF(link, lo))
    return :($lo > 0 ? $upper : $lower)
end

# Modeled-scale precompute name (response `label`).
_disc_name(label::Symbol) = Symbol(:_ppl_disc_, label)

# Ordinal per-observation reference as a plate do-var: `nothing` inlines
# `absent`, a literal inlines, and a Symbol (data column / precompute)
# threads — directly for the per-observation cumulative plate
# (`rows === nothing`), or gathered onto the stopping-ratio stage lanes
# (`<lane> = ref[rows]`, emitted into `prests`).
function _ordinal_lane_ref!(inputs::Vector{Any}, prests::Vector{Expr}, ref,
        rows, lane::Symbol; absent = 1.0)
    ref === nothing && return absent
    ref isa Symbol || return Float64(ref)
    rows === nothing && return _thread_ref!(inputs, ref)
    push!(prests, :($lane = _broadcast_gather($ref, $rows)))
    return _thread_ref!(inputs, lane)
end

# Ordinal latent scale source: absent (`nothing` — the 3-positional form),
# a literal, a data column, or a log-link predictor's `exp` precompute
# (structural positivity — the Poisson `exp.(lp)` precedent).
function _ordinal_scale_source!(prests::Vector{Expr}, r::LikelihoodSpec,
        plan::StructuralPlan)
    d = r.discrimination
    if d isa ScalePredictorRef
        return _scale_use_plate_arg(r, plan, prests, d, Symbol(r.label, :_disc))
    end
    if d isa Symbol && any(p -> p.name === d, plan.predictors)
        return _disc_pre!(prests, r, plan, d)
    end
    return d
end

# Modeled-scale column: `exp` over the scale predictor's lp node (the
# predictor statements run before the likelihood, so the node exists;
# validation proved the link is LogLink). Explicit dotted form, evaluated
# once and threaded like the stage-effect columns.
function _disc_pre!(prests::Vector{Expr}, r::LikelihoodSpec,
        plan::StructuralPlan, sname::Symbol)
    pred = _predictor(plan, sname)
    lp = pred.name
    name = _disc_name(r.label)
    typ = _predictor_value_type(plan, pred)
    push!(prests, :($name::$typ = $(_inverse_link_expr(pred.link, lp))))
    return name
end

# Ordered response plate (OrderedLogistic + Ordinal; OrderedLogistic is
# cumulative-logit with d = 1 and no threshold effects). The thresholds
# are ONE shared vector that each cell reads whole and gathers by its own
# level, so nothing in the emitted program — statements or cell — grows
# with the level count K. K=1 lowers to a zero cell (SB's
# zero-information likelihood).
# A guarded data-only plate may leave a scalar placeholder at a missing
# observation; validate its shape before attempting any vector reads.
_ordinal_cutpoints_valid(c) = c isa AbstractVector && all(c[2:end] .> c[1:end-1])
_threshold_input(name::Symbol) = :(Ref($name))
_threshold_input(rows::ThresholdRows) = rows.name
_threshold_validity(name::Symbol) =
    Expr(:call, GlobalRef(@__MODULE__, :_ordinal_cutpoints_valid), name)
_threshold_validity(rows::ThresholdRows) =
    Expr(:., GlobalRef(@__MODULE__, :_ordinal_cutpoints_valid), Expr(:tuple, rows.name))
_threshold_stages(name::Symbol, obs, stage) = :($name[$stage])
_threshold_stages(rows::ThresholdRows, obs, stage) =
    :(getindex.(_broadcast_gather($(rows.name), $obs), $stage))

# An ordered response's level count as its program reads it: the length of a
# data-sized threshold vector, never this binding's number. Another count stays
# as authored: its thresholds need not be one vector of `K - 1`.
function _ordinal_read_levels(plan::StructuralPlan, r::LikelihoodSpec)
    _group_thresholds(plan, r) && return :(length($(r.thresholds)) + 1)
    # Computed thresholds have their length when the model runs. Rows of
    # them size the response as data rows do at binding: by the longest.
    if _computed_thresholds(plan, r)
        r.thresholds isa Symbol && return :(length($(r.thresholds)) + 1)
        return :(maximum(length, $(r.thresholds.name); init = 0) + 1)
    end
    (r.thresholds isa Symbol && r.n_levels isa Integer && r.n_levels > 1) || return r.n_levels
    i = findfirst(p -> p.name === r.thresholds, plan.vector_parameters)
    i === nothing && return r.n_levels
    p = plan.vector_parameters[i]
    extent = p.extent_expr
    return extent !== nothing && p.size == r.n_levels - 1 &&
        _read_tests(plan).reads_data(extent) ? :(length($(r.thresholds)) + 1) : r.n_levels
end

function _ordinal_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    K = _ordinal_read_levels(plan, r)
    K === nothing && throw(ContractValidationError(
        "[generator] ordered response $(r.label) has unresolved n_levels " *
        "(bind_data infers it)"))
    structure = r.family === OrderedLogisticFam ? :cumulative : r.ordinal_structure
    structure === :cumulative ||
        return _ordinal_stopping_stmts(r, plan, node, pw, K)
    lp = _location_node(r, plan)
    inputs = Any[r.response, lp]
    yv, etav = _dovar(1), _dovar(2)
    prests = Expr[]
    cutref = nothing
    validref = nothing
    dref = _ordinal_lane_ref!(inputs, prests,
        _ordinal_scale_source!(prests, r, plan), nothing, :_)
    cell = if K == 1
        # SB's zero-information likelihood; the cell stays a real Expr
        # over the (integer) response do-var (`:(0.0)` would quote to a
        # bare Float64, which the plate builder does not take).
        :(0.0 * $yv)
    else
        push!(inputs, _threshold_input(r.thresholds))
        cutref = _dovar(length(inputs))
        computed = _computed_thresholds(plan, r)
        levels = r.thresholds isa ThresholdRows || computed ?
            :(length($cutref) + 1) : K
        cumulative = _ordinal_cumulative_cell(r.link, levels, yv, etav, dref, cutref)
        (r.thresholds isa ThresholdRows || _group_thresholds(plan, r) || computed) &&
            (cumulative = :(isempty($cutref) ? 0.0 * $yv : $cumulative))
        # Binding cannot check a computed vector's length: a level beyond
        # it is outside the law's support, and its arm reads nothing.
        computed && (cumulative = :($yv <= $levels ? $cumulative : -Inf))
        # A response reads the authored vector; it does not impose an
        # Ordered transform or replace its prior. Guard before logarithms,
        # including when only boundary categories are observed.
        pi = findfirst(p -> p.name === r.thresholds, plan.vector_parameters)
        parameter = pi === nothing ? nothing : plan.vector_parameters[pi]
        if parameter !== nothing && _is_ordered_parameter(parameter.family) &&
                parameter.name ∉ plan.conditioned
            cumulative
        else
            valid = Symbol(:_ppl_cutpoints_valid_,r.label)
            check = _threshold_validity(r.thresholds)
            push!(prests,:($valid = $check))
            push!(inputs,valid)
            validref = _dovar(length(inputs))
            cumulative
        end
    end
    if r.discrimination !== nothing
        cell = :(isfinite($dref) && $dref > 0 ? $cell : -Inf)
    end
    c = cutref
    # Evidence reads the link's log-CDF / log-CCDF at a cutpoint directly:
    # exponentiating them first would underflow a tail mass below floatmin
    # to zero, and the wrapper's logarithm would then read -Inf.
    function ordinal_logtail(b, upper)
        empty, full = upper ? (0.0, -Inf) : (-Inf, 0.0)
        K == 1 && return :($b < 1 ? $empty : $full)
        levels = r.thresholds isa ThresholdRows || _computed_thresholds(plan, r) ?
            :(length($c) + 1) : K
        z = :($dref * ($c[$b] - $etav))
        logtail = upper ? _ordinal_logCC(r.link, z) : _ordinal_logF(r.link, z)
        :($b < 1 ? $empty : ($b >= $levels ? $full : $logtail))
    end
    cell = _wrap_evidence!(r, plan, prests, inputs, cell;
        logcdf=b -> ordinal_logtail(b, false), logccdf=b -> ordinal_logtail(b, true))
    validref === nothing || (cell = :($validref ? $cell : -Inf))
    if r.weights !== nothing
        cell = _weighted_cell(_thread_ref!(inputs, r.weights), cell)
    end
    return Expr[prests..., _plate_sum_stmts(pw, node, inputs, cell)...]
end

# Cumulative cell over the shared threshold vector `c`: the first level
# takes logF at `c[1]`, the last logCC at `c[K-1]`, an interior level `y`
# the log mass between `c[y-1]` and `c[y]` (`_ordinal_interior_logmass`;
# thresholds are ordered, so hi ≥ lo). Authored as lazy branches on the observed
# level: only the observation's own arm runs, so every gather is in bounds
# by construction; the branch condition reads bound data only, so plate
# lowering splits the lanes by arm before any backend sees a branch.
function _ordinal_cumulative_cell(link::LinkFunction, K, yv::Symbol,
        etav::Symbol, dref, c::Symbol)
    first = _ordinal_logF(link, :($dref * ($c[1] - $etav)))
    last = _ordinal_logCC(link, :($dref * ($c[$K - 1] - $etav)))
    K == 2 && return :($yv == 1 ? $first : $last)
    interior = _ordinal_interior_logmass(link, :($dref * ($c[$yv] - $etav)),
        :($dref * ($c[$yv - 1] - $etav)), :($dref * ($c[$yv - 1] - $c[$yv])))
    return :($yv == 1 ? $first :
        ($yv == $K ? $last : $interior))
end

# Stage-lane names for response `label`.
_stage_lane(label::Symbol, what::Symbol) = Symbol(:_ppl_srl_, what, :_, label)

# Stopping-ratio plate over the stage lanes: every lane column is gathered
# once by the (bound) lane tables — the observation's predictor/scale/weight,
# the stage's threshold `t[stage]`, and with per_threshold effects the
# stage's coefficient pack entries (stage-major: stage j occupies
# `(j-1)*p+1 .. j*p`) — so the cell itself reads only scalars. The cell survives (logCC) or stops
# (logF) by a lazy branch on the bound stage/level pair, which plate
# lowering splits by arm. K=1 runs zero stages (SB's zero-information
# likelihood) and lowers to a zero cell over the observations.
function _ordinal_stopping_stmts(r::LikelihoodSpec, plan::StructuralPlan,
        node::Symbol, pw::Symbol, K)
    _ordinal_stage_lanes(plan, r) || return _ordinal_stopping_evidence_stmts(r, plan, node, pw, K)
    y = r.response
    if K == 1
        return _plate_sum_stmts(pw, node, Any[y], :(0.0 * $(_dovar(1))))
    end
    lp = _location_node(r, plan)
    obs, stage = _stage_lane(r.label, :obs), _stage_lane(r.label, :stage)
    # The lanes come from bound data. Over computed thresholds, whose length
    # only the running program knows, observation i visits stages 1..y[i]:
    # a stage beyond the last threshold is the top level's (no stop) or lies
    # outside the support, and each lane reads its threshold lazily.
    computed = _computed_thresholds(plan, r)
    levels = computed ? :($y .+ 1) :
        r.thresholds isa ThresholdRows ? :(length.($(r.thresholds.name)) .+ 1) : K
    prests = Expr[:($obs = _ordinal_stage_obs($y, $levels)),
        :($stage = _ordinal_stage_idx($y, $levels))]
    level = _stage_lane(r.label, :y)
    eta = _stage_lane(r.label, :eta)
    thr = _stage_lane(r.label, :t)
    push!(prests, :($level = $y[$obs]), :($eta = _broadcast_gather($lp, $obs)))
    if computed && r.thresholds isa Symbol
        thr = :(Ref($(r.thresholds)))
    elseif computed
        push!(prests, :($thr = _broadcast_gather($(r.thresholds.name), $obs)))
    else
        push!(prests, :($thr = $(_threshold_stages(r.thresholds, obs, stage))))
    end
    inputs = Any[stage, level, eta, thr]
    sv, yv, etav, tv = _dovar(1), _dovar(2), _dovar(3), _dovar(4)
    dref = _ordinal_lane_ref!(inputs, prests,
        _ordinal_scale_source!(prests, r, plan), obs, _stage_lane(r.label, :d))
    z = if computed
        :($dref * ($tv[$sv] - $etav))
    elseif r.threshold_effects !== nothing
        matrix = _stage_lane(r.label, :effects_matrix)
        eff = _stage_lane(r.label, :eff)
        push!(prests,
            :($matrix = _ordinal_effects_matrix($(r.threshold_effects), $y, $K)),
            :($eff = $matrix[$obs .+ ($stage .- 1) .* length($y)]))
        push!(inputs, eff)
        :($dref * ($tv - $etav - $(_dovar(length(inputs)))))
    elseif isempty(r.threshold_columns)
        :($dref * ($tv - $etav))
    else
        eff = _stage_lane(r.label, :eff)
        p = length(r.threshold_columns)
        terms = Any[:($col[$obs] .* $(r.threshold_coefs)[($stage .- 1) .* $p .+ $ci])
            for (ci, col) in enumerate(r.threshold_columns)]
        push!(prests, :($eff = $(foldl((a, b) -> :($a .+ $b), terms))))
        push!(inputs, eff)
        :($dref * ($tv - $etav - $(_dovar(length(inputs)))))
    end
    cell = :($sv < $yv ? $(_ordinal_logCC(r.link, z)) : $(_ordinal_logF(r.link, z)))
    computed && (cell = :($sv <= length($tv) ? $cell :
        (($sv == $yv) & ($yv > length($tv) + 1) ? -Inf : 0.0)))
    if r.discrimination !== nothing
        cell = :(isfinite($dref) && $dref > 0 ? $cell : -Inf)
    end
    if r.weights !== nothing
        cell = _weighted_cell(_ordinal_lane_ref!(inputs, prests, r.weights,
            obs, _stage_lane(r.label, :w)), cell)
    end
    return Expr[prests..., _plate_sum_stmts(pw, node, inputs, cell)...]
end

function _ordinal_stopping_evidence_stmts(r, plan, node, pw, K)
    # One plate lane per observation; the helper retains the stage loop.
    # Evidence describes the whole ordinal law, rather than individual stops.
    K == 1 && return _ordinal_single_evidence_stmts(r, plan, node, pw)
    pre = Expr[]
    lp = _location_node(r, plan)
    row = _stage_lane(r.label, :evidence_row)
    push!(pre, :($row = collect(eachindex($(r.response)))))
    inputs = Any[r.response, lp, _threshold_input(r.thresholds), row]
    yv, eta, t, iv = (_dovar(i) for i in 1:4)
    d = _ordinal_lane_ref!(inputs, pre, _ordinal_scale_source!(pre, r, plan), nothing, :_)
    effects = nothing
    if r.threshold_effects !== nothing
        matrix = _stage_lane(r.label, :effects_matrix)
        push!(pre, :($matrix = _ordinal_effects_matrix($(r.threshold_effects), $(r.response), $K)))
        push!(inputs, :(Ref($matrix)))
        effects = _dovar(length(inputs))
    elseif !isempty(r.threshold_columns)
        matrix = _stage_lane(r.label, :effects_matrix)
        p = length(r.threshold_columns)
        push!(pre, :($matrix = hcat($(r.threshold_columns...)) * reshape($(r.threshold_coefs), $p, $K - 1)))
        push!(inputs, :(Ref($matrix)))
        effects = _dovar(length(inputs))
    end
    link = r.link === LogitLink ? :(Val(:logit)) :
        r.link === ProbitLink ? :(Val(:probit)) : :(Val(:cloglog))
    cell = :(rk_ordinal_stopping_logpdf($t, $eta, $d, $effects, $iv, Base.trunc(Int, $yv), $link))
    # A level beyond a computed vector is outside the law's support, and its
    # arm reads no stage beyond the vector.
    _computed_thresholds(plan, r) && (cell = :($yv <= length($t) + 1 ? $cell : -Inf))
    cell = _wrap_evidence!(r, plan, pre, inputs, cell;
        logcdf=b -> :(rk_ordinal_stopping_logtail($t, $eta, $d, $effects, $iv, $b, $link, false)),
        logccdf=b -> :(rk_ordinal_stopping_logtail($t, $eta, $d, $effects, $iv, $b, $link, true)))
    if r.discrimination isa ScalePredictorRef
        cell = :(isfinite($d) && $d > 0 ? $cell : -Inf)
    end
    r.weights === nothing || (cell = _weighted_cell(_thread_ref!(inputs, r.weights), cell))
    return Expr[pre..., _plate_sum_stmts(pw, node, inputs, cell)...]
end

function _ordinal_single_evidence_stmts(r, plan, node, pw)
    pre, inputs = Expr[], Any[r.response]
    cell = _wrap_evidence!(r, plan, pre, inputs, :(0.0 * $(_dovar(1)));
        logcdf=b -> :($b < 1 ? -Inf : 0.0), logccdf=b -> :($b < 1 ? 0.0 : -Inf))
    r.weights === nothing || (cell = _weighted_cell(_thread_ref!(inputs, r.weights), cell))
    return Expr[pre..., _plate_sum_stmts(pw, node, inputs, cell)...]
end

# Shared-simplex multinomial (SB `brm_multinomial` vector[K] method): the
# count matrix crosses as K raw columns — program structure (the count
# columns the model names), not a data-inferred size — and the level
# probabilities thread as one shared vector the cell reads per column.
# The cell is Stan's `multinomial_lpmf` in scalar form —
# `lgamma(N+1) − Σ lgamma(c+1) + Σ c*log(p)` — with the `0*log(0) = 0`
# convention guarded per term (Stan treats a zero count at a zero
# probability as 0, not NaN). A literal N folds its `lgamma(N+1)`
# host-side (exact same value, computed once).
function _multinomial_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    counts = [r.response; r.count_columns...]
    K = length(counts)
    inputs = Any[counts...]
    cvs = [_dovar(i) for i in 1:K]
    nref = _thread_ref!(inputs, r.trials, true)
    push!(inputs, :(Ref($(r.predictor))))
    pv = _dovar(length(inputs))
    lfact = r.trials isa Int ? loggamma(r.trials + 1.0) : :(loggamma($nref + 1.0))
    cell = :($lfact)
    stmts = Expr[]
    for (i, cv) in enumerate(cvs)
        term = Symbol(:_ppl_multinomial_term_, r.label, :_, i)
        # Bound zero counts take the constant arm during plate preparation.
        # Their logarithm and its derivative must never be evaluated.
        push!(stmts, :($term = if $cv == 0
            0.0
        else
            $cv * log($pv[$i])
        end))
        cell = :($cell - loggamma($cv + 1.0) + $term)
    end
    if r.weights !== nothing
        wv = _thread_ref!(inputs, r.weights)
        cell = :($wv * $cell)
    end
    push!(stmts, cell)
    return _plate_sum_stmts(pw, node, inputs, stmts)
end

# Plain categorical over shared-simplex probabilities (Stan
# `categorical_lpmf`): the level log-probabilities `log.(p)` are one
# vector statement, and each cell gathers its observed level's entry
# (`logp[y]`) — no per-level work in the cell. K=1 lowers to
# `log(1.0) = 0` uniformly.
_logp_name(label::Symbol) = Symbol(:_ppl_logp_, label)

function _categorical_plain_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan, node::Symbol, pw::Symbol)
    r.n_levels === nothing && throw(ContractValidationError(
        "[generator] categorical response $(r.label) has unresolved n_levels " *
        "(bind_data infers it)"))
    pre=Expr[]
    logp = _logp_name(r.label)
    inputs = Any[r.response, :(Ref($logp))]
    yv, lv = _dovar(1), _dovar(2)
    cell = :($lv[$yv])
    cell = _wrap_evidence!(r,plan,pre,inputs,cell;
        cdf=b -> :(rk_logprob_tail($lv,$b,false)),
        ccdf=b -> :(rk_logprob_tail($lv,$b,true)))
    if r.weights !== nothing
        wv = _thread_ref!(inputs, r.weights)
        cell = _weighted_cell(wv,cell)
    end
    return Expr[pre..., :($logp::AbstractVector{Float64} = log.($(r.predictor))),
        _plate_sum_stmts(pw, node, inputs, cell)...]
end

# Joint correlated-outcomes likelihood (SB's per-row
# `multi_normal_cholesky(mean_row, L)` with
# `L = diag_pre_multiply(scales, L_corr)`): one plate over the K outcome
# columns + K mean LPs sums the per-row density. The row cell is scalar
# forward substitution over threaded do-vars (the multinomial-cell shape —
# no matrix, no triangular solve in the cell).
# The L entries materialize as `_ppl_mvn_Le_` scalars (row-scaled layout
# temps) and thread as shared scalar plate inputs.
function _mvn_cholesky_plate_stmts(r::LikelihoodSpec, plan::StructuralPlan,
        node::Symbol, pw::Symbol)
    ap = _joint_factor_arrays(r, plan)
    if _joint_matrix_means(r)
        ap === nothing && throw(ContractValidationError(
            "[generator] joint response $(r.label) factor pieces unresolved " *
            "(validate_plan links them)"))
        sc, cr = ap
        G_sym = Symbol(:_ppl_mvn_G_, r.label)
        ld_sym = Symbol(:_ppl_mvn_logdet_, r.label)
        inv_call, ld_call = if r.factor_kind === :unit
            :($(GlobalRef(@__MODULE__, :_ppl_mvn_cholesky_inv_unit))($(cr.name))),
            :($(GlobalRef(@__MODULE__, :_ppl_mvn_cholesky_logdet_unit))($(cr.name)))
        elseif r.factor_kind === :scalar_scale
            :($(GlobalRef(@__MODULE__, :_ppl_mvn_cholesky_inv_scalar))($(sc.name), $(cr.name))),
            :($(GlobalRef(@__MODULE__, :_ppl_mvn_cholesky_logdet_scalar))($(sc.name), $(cr.name)))
        elseif r.factor_kind === :col_scale
            :($(GlobalRef(@__MODULE__, :_ppl_mvn_cholesky_inv_col))($(sc.name), $(cr.name))),
            :($(GlobalRef(@__MODULE__, :_ppl_mvn_cholesky_logdet_vec))($(sc.name), $(cr.name)))
        else
            :($(GlobalRef(@__MODULE__, :_ppl_mvn_cholesky_inv_row))($(sc.name), $(cr.name))),
            :($(GlobalRef(@__MODULE__, :_ppl_mvn_cholesky_logdet_vec))($(sc.name), $(cr.name)))
        end
        return Expr[
            :($G_sym::Matrix{Float64} = $inv_call),
            :($ld_sym::Float64 = $ld_call),
            :($pw::Vector{Float64} = $(GlobalRef(@__MODULE__, :_ppl_mvn_matrix_pointwise))(
                $(r.response), $(r.predictor), $G_sym, $ld_sym)),
            :($node::Float64 = $(GlobalRef(@__MODULE__, :_ppl_mvn_matrix_sum))(
                $(r.response), $(r.predictor), $G_sym, $ld_sym)),
        ]
    end
    preds = [r.predictor; r.extra_predictors...]
    K = length(preds)
    if ap === nothing
        si = findfirst(p -> p.name === r.factor_scales, plan.vector_parameters)
        ci = findfirst(p -> p.name === r.factor_corr, plan.vector_parameters)
        (si === nothing || ci === nothing) && throw(ContractValidationError(
            "[generator] joint response $(r.label) factor pieces unresolved " *
            "(validate_plan links them)"))
        sc, cr = plan.vector_parameters[si], plan.vector_parameters[ci]
        (sc.size == K && cr.size == K) || throw(ContractValidationError(
            "[generator] joint response $(r.label) factor sizes disagree " *
            "with the $K outcomes (validate_plan checks this)"))
    else
        sc, cr = ap
    end
    stmts = Expr[]
    outcomes = if r.joint_outcomes === :matrix
        cols = Symbol[]
        for k in 1:K
            cname = Symbol(:_ppl_mvn_col_, r.label, :_, k)
            push!(stmts, :($cname = $(r.response)[:, $k]))
            push!(cols, cname)
        end
        cols
    else
        [r.response; r.extra_responses...]
    end
    # L[i,j] (j ≤ i), one scalar per lower entry.
    for i in 1:K, j in 1:i
        corr = ap === nothing ? _rl_name(cr.name, i, j) : :($(cr.name)[$i, $j])
        rhs = if r.factor_kind === :unit
            corr
        elseif r.factor_kind === :scalar_scale
            :($(sc.name) * $corr)
        elseif r.factor_kind === :col_scale
            :($(sc.name)[$j] * $corr)
        else
            scale = ap === nothing ? _vector_elt_name(sc.name, i) : :($(sc.name)[$i])
            :($scale * $corr)
        end
        push!(stmts, :($(_mvn_L_entry(r.label, i, j))::Float64 = $rhs))
    end
    inputs = Any[outcomes...; preds...]
    yvs = [_dovar(i) for i in 1:K]
    mvs = [_dovar(K + i) for i in 1:K]
    Ld = Dict{Tuple{Int,Int},Symbol}()
    for i in 1:K, j in 1:i
        Ld[(i, j)] = _thread_ref!(inputs, _mvn_L_entry(r.label, i, j))
    end
    cell = _mvn_row_cell(K, yvs, mvs, Ld)
    append!(stmts, _plate_sum_stmts(pw, node, inputs, cell))
    return stmts
end

# In-graph L-entry name for a joint response (`_ppl_mvn_Le_<label>_<i>_<j>`,
# j ≤ i). All `_ppl_`-hygienic.
_mvn_L_entry(label::Symbol, i::Int, j::Int) =
    Symbol(:_ppl_mvn_Le_, label, :_, i, :_, j)

# One joint row's log-density as a single scalar expression: residuals,
# forward substitution (`z[i] = (d[i] − Σ L[i,j]·z[j]) / L[i,i]`, inlined —
# K is small), quadratic form, and the row constant. Pointwise-pure: each
# lane evaluates its row's full `multi_normal_cholesky` log-density.
function _mvn_row_cell(K::Int, yvs::Vector{Symbol}, mvs::Vector{Symbol},
        Ld::Dict{Tuple{Int,Int},Symbol})
    ds = [:( $(yvs[i]) - $(mvs[i]) ) for i in 1:K]
    zs = Any[]
    for i in 1:K
        num = ds[i]
        for j in 1:i-1
            num = :( $num - $(Ld[(i, j)]) * $(zs[j]) )
        end
        push!(zs, :( ($num) / $(Ld[(i, i)]) ))
    end
    quad = _sum_terms([:($z * $z) for z in zs])
    logdet = _sum_terms([:(log($(Ld[(i, i)]))) for i in 1:K])
    row_const = -0.5 * K * log(2 * pi)
    return :( $row_const - $logdet - 0.5 * $quad )
end

# One homogeneous coefficient plate over `coefaccess` (the block symbol or
# a static-range slice) with per-lane (location, scale[, nu]) vectors.
# A lane is a `Vector{Float64}` (literal lane, bound here) or a `Symbol`
# (shared hyperparameter, aliased here and threaded as a plate scalar —
# RK auto-threads an unthreaded signature scalar read by the cell — so
# the centered shape keeps one plate, O(1) in levels).
# The cell is the table-driven endpoint splice; only the 2-vs-3 arg
# plate shape differs (StudentT threads a nu vector; nu is always a
# literal — validation pins it).
# Bind one plate-prior lane: a literal lane vector, or a shared-hyper
# alias (the hyper name reads its constrained value — transforms and
# assignments all precede the prior statements in the generated body).
_bind_plate_prior_arg!(stmts::Vector{Expr}, name::Symbol,
    v::Vector{Float64}) = push!(stmts, :($name = Float64[$(v...)]))
_bind_plate_prior_arg!(stmts::Vector{Expr}, name::Symbol, v::Symbol) =
    push!(stmts, :($name = $v))
# A per-element lane mixing literals and names (`Normal.(0, [s1, 2.0])`):
# one in-graph vector over the constrained names.
_bind_plate_prior_arg!(stmts::Vector{Expr}, name::Symbol, v::Vector{Any}) =
    push!(stmts, :($name = [$(v...)]))

# Collapse one prior-arg position across a block's rows to its plate
# lane: all-literal rows give the literal lane vector; rows sharing one
# hyper name give the name; per-element names (or names mixed with
# literals) give one element per row.
function _plate_prior_lane(rows::Vector{PopulationPrior}, field::Symbol,
        what::String)
    vals = map(r -> getfield(r, field), rows)
    all(v -> v isa Real, vals) &&
        return Float64[v for v in vals]
    all(v -> v isa Symbol, vals) && allequal(vals) &&
        return vals[1]
    return Any[v isa Symbol ? v : Float64(v) for v in vals]
end

function _append_coef_plate!(stmts::Vector{Expr}, coefaccess::Any,
        node::Symbol, pw::Symbol, mut::Symbol, sdt::Symbol, nut::Symbol,
        loc::Union{Vector{Float64},Symbol,Vector{Any}},
        sca::Union{Vector{Float64},Symbol,Vector{Any}},
        nus::Vector{Float64}, fam::Symbol)
    fam === :flat && throw(ContractValidationError(
        "[generator] internal: flat coefficients contribute no plate"))
    _bind_plate_prior_arg!(stmts, mut, loc)
    _bind_plate_prior_arg!(stmts, sdt, sca)
    # The coefficients are sampled `Float64` coordinates, and a literal lane
    # is a `Float64[...]` vector; a cell reads both by their roles.
    float64_args = Set{Symbol}()
    if fam === :student_t
        push!(stmts, :($nut = Float64[$(nus...)]))
        cv, nuv, mv, sv = _dovar(1), _dovar(2), _dovar(3), _dovar(4)
        push!(float64_args, nuv)
        inputs = Any[coefaccess, nut, mut, sdt]
        args = Any[nuv, mv, sv]
    else
        cv, mv, sv = _dovar(1), _dovar(2), _dovar(3)
        inputs = Any[coefaccess, mut, sdt]
        args = Any[mv, sv]
    end
    loc isa Vector{Float64} && push!(float64_args, mv)
    sca isa Vector{Float64} && push!(float64_args, sv)
    cell = _family_logpdf_expr(fam, args, cv; float64_variate = true, float64_args)
    names = Dict{Symbol,Symbol}(cv => :value, mv => :location, sv => :scale)
    fam === :student_t && (names[nuv] = :nu)
    append!(stmts, _plate_sum_stmts(pw, node, inputs, cell; names))
    return nothing
end

# Endpoint args for one population row: a literal, or a parameter /
# assignment name read as its constrained local (transforms and
# assignments precede the prior statements). StudentT carries nu.
_prior_endpoint(v::Symbol) = v
_prior_endpoint(v::Real) = Float64(v)
_population_endpoint_args(pr::PopulationPrior) = pr.family === :student_t ?
    Any[Float64(pr.nu), _prior_endpoint(pr.location),
        _prior_endpoint(pr.scale)] :
    Any[_prior_endpoint(pr.location), _prior_endpoint(pr.scale)]

# Per-addressee emission for a MIXED predictor (the homogeneous fast path
# in `_prior_statements` keeps today's exact plate): width-1 blocks become
# scalar density nodes over literal coefficient reads (the heterogeneous
# sd-prior margins precedent); wide Factor/MatrixTerm blocks — one family
# per block, validated — become one plate each over a static-range slice
# (data-derived widths stay in loops); flat addressees contribute nothing.
function _mixed_prior_stmts!(stmts::Vector{Expr}, terms::Vector{Any},
        pred::PredictorSpec, shape::DesignShape,
        priors::Vector{PopulationPrior}; density_sites = nothing)
    by_addressee = Dict{Symbol,PopulationPrior}()
    for pr in priors
        pr.predictor === pred.name || continue
        by_addressee[pr.addressee] = pr
    end
    coef = block_name(pred.name)
    offset = 0
    for b in shape.blocks
        b.width == 0 && continue
        if b.kind === FactorTerm || b.kind === MatrixTerm
            elrows = b.kind === FactorTerm ?
                fill(by_addressee[b.addressee], b.width) :
                [by_addressee[e === nothing ? :Intercept : e]
                    for e in b.elements]
            fam = elrows[1].family
            if fam !== :flat
                _mixed_wide_block_stmts!(stmts, terms,
                    pred.name, b, coef, offset, elrows, fam; density_sites)
            elseif density_sites !== nothing
                tag = b.kind === FactorTerm ? b.addressee : b.column
                node = Symbol(:_ppl_prior_, pred.name, :_, tag)
                push!(stmts, :($node::Float64 = 0.0))
                _record_density!(density_sites, stmts, :prior, (pred.name, tag), node;
                    pointwise = :(zeros($(b.width))), count = b.width)
            end
        else
            b.width == 1 || throw(ContractValidationError(
                "[generator] internal: mixed-prior scalar block " *
                "$(b.addressee) of $(pred.name) has width $(b.width)"))
            pr = by_addressee[b.addressee]
            # Flat scalars contribute no node but still occupy their
            # design position — the offset accumulates below for every
            # block (a `continue` here would misalign every later
            # read).
            if pr.family !== :flat
                node = Symbol(:_ppl_prior_, pred.name, :_, b.addressee)
                expr = _family_logpdf_expr(pr.family,
                    _population_endpoint_args(pr),
                    Expr(:ref, coef, offset + 1))
                push!(stmts, :($node::Float64 = $expr))
                push!(terms, node)
                _record_density!(density_sites, stmts, :prior,
                    (pred.name, b.addressee), node)
            elseif density_sites !== nothing
                node = Symbol(:_ppl_prior_, pred.name, :_, b.addressee)
                push!(stmts, :($node::Float64 = 0.0))
                _record_density!(density_sites, stmts, :prior,
                    (pred.name, b.addressee), node)
            end
        end
        offset += b.width
    end
    return nothing
end

# One wide homogeneous block of a mixed predictor: a plate over the
# block's static-range slice with the block family's cell.
function _mixed_wide_block_stmts!(stmts::Vector{Expr}, terms::Vector{Any},
        pname::Symbol, b::DesignBlock, coef::Symbol, offset::Int,
        elrows::Vector{PopulationPrior}, fam::Symbol; density_sites = nothing)
    tag = b.kind === FactorTerm ? b.addressee : b.column
    node = Symbol(:_ppl_prior_, pname, :_, tag)
    pw = Symbol(:_ppl_pw_prior_, pname, :_, tag)
    mut = Symbol(:_ppl_prmu_, pname, :_, tag)
    sdt = Symbol(:_ppl_prsd_, pname, :_, tag)
    nut = Symbol(:_ppl_prnu_, pname, :_, tag)
    slice = Expr(:ref, coef,
        Expr(:call, :(:), offset + 1, offset + b.width))
    what = "$(b.kind) block $tag of $pname"
    loc = _plate_prior_lane(elrows, :location, what)
    sca = _plate_prior_lane(elrows, :scale, what)
    nus = [Float64(r.nu) for r in elrows]
    _append_coef_plate!(stmts, slice, node, pw, mut, sdt, nut, loc, sca,
        nus, fam)
    push!(terms, node)
    _record_density!(density_sites, stmts, :prior, (pname, tag), node;
        pointwise = pw, count = b.width)
    return nothing
end

# Group compatible literal scalar priors as an evaluation optimization.
# Declarations remain the owners of names, transforms and prior arguments.
function _parameter_prior_groups(plan)
    groups = Vector{SampledParameter}[]
    for family in (:normal, :cauchy, :laplace, :logistic, :student_t)
        ps = SampledParameter[p for p in plan.parameters
            if p.family === family && p.support_override === nothing &&
                all(v -> v isa Real, values(p.args))]
        length(ps) > 1 && push!(groups, ps)
    end
    return groups
end

function _parameter_prior_input(ps, plan, layout)
    names = [p.name for p in ps]
    for pred in plan.predictors
        _has_factor_terms(pred) && continue
        shape = design_shape(pred, plan.columns; levelmaps = plan.levelmaps,
            matrices = plan.matrices)
        terms = [t for (t, b) in zip(pred.terms, shape.blocks) if b.width > 0]
        all(t -> _parameter_term(t) && t.options.sign == 1, terms) || continue
        length(terms) == length(names) &&
            all(i -> terms[i].options.parameter === names[i], eachindex(terms, names)) || continue
        all(b -> b.width <= 1, shape.blocks) || continue
        return _affine_block_name(pred)
    end
    view = _parameter_coordinate_view([(n, 1) for n in names], layout)
    # A prior only reads these scalar values. An immutable pack keeps that
    # fact visible to ordinary Reverse; a temporary vector can obscure
    # invariance and induce native tapes in downstream observation loops.
    return view === nothing ? :(($(names...),)) : view
end

function _parameter_prior_statements!(stmts, terms, plan, layout;
        prefix = :_ppl_prior_, group_scalars = true, density_sites = nothing)
    grouped = Set{Symbol}()
    for ps in (group_scalars ? _parameter_prior_groups(plan) : Vector{SampledParameter}[])
        family = first(ps).family
        _, li, si, ni = _COEF_SHAPES[family]
        args = [collect(values(p.args)) for p in ps]
        loc = Float64[a[li] for a in args]
        sca = Float64[a[si] for a in args]
        nus = ni == 0 ? fill(NaN, length(ps)) : Float64[a[ni] for a in args]
        node = Symbol(prefix, :parameters_, family)
        _append_coef_plate!(stmts, _parameter_prior_input(ps, plan, layout),
            node, Symbol(node, :_pw), Symbol(node, :_mu), Symbol(node, :_sd),
            Symbol(node, :_nu), loc, sca, nus, family)
        push!(terms, node)
        union!(grouped, (p.name for p in ps))
    end
    for p in plan.parameters
        p.name in grouped && continue
        node = Symbol(:_ppl_prior_, p.name)
        if p.family === :external
            append!(stmts, _external_density_statements(p))
            push!(terms, node)
            _record_density!(density_sites, stmts, :prior, p.name, node)
            continue
        end
        prior = _sampled_prior_expr(p; pre = stmts, conditioned = p.name in plan.conditioned,
            float64_args = _float64_inputs(plan, values(p.args)))
        push!(stmts, :($node::Float64 = $prior))
        push!(terms, node)
        _record_density!(density_sites, stmts, :prior, p.name, node)
    end
    return nothing
end

function _factor_density_statements!(stmts, terms, plan; context = plan,
        pointwise = nothing, density_sites = nothing)
    for factor in plan.factors
        node = Symbol(:_ppl_factor_, factor.name)
        if factor.family === :external
            # A caller-owned law over the definition's graph value: one
            # whole-event density under `~`, one per entry under `.~`.
            pw = Symbol(:_ppl_pw_factor_, factor.name)
            append!(stmts, _external_density_statements(factor; node, pointwise = pw))
            push!(terms, node)
            pointwise === nothing ||
                push!(pointwise, factor.name => (factor.args.broadcast ? pw : node))
            _record_density!(density_sites, stmts, :prior, factor.name, node; owner = nothing)
            continue
        end
        if factor isa ArrayParameter
            value = _vector_factor_statements!(stmts, factor, context, node)
            push!(terms, node)
            pointwise === nothing || push!(pointwise, factor.name => value)
            # One factor site: the value's extent is known only when it runs.
            _record_density!(density_sites, stmts, :prior, factor.name, node; owner = nothing)
            continue
        end
        density = _sampled_prior_expr(factor; conditioned = true,
            float64_args = _float64_inputs(context, values(factor.args)))
        push!(stmts, :($node::Float64 = $density))
        push!(terms, node)
        pointwise === nothing || push!(pointwise, factor.name => node)
        _record_density!(density_sites, stmts, :prior, factor.name, node; owner = nothing)
    end
    return nothing
end

# The density of a vector definition's value: a declared array's prior with
# the definition's graph value in place of packed coordinates, so it adds no
# coordinate, transform or Jacobian. An elementwise law sums one support-
# checked density per entry in one plate (`d .~ Normal.(m, s)`); a joint law
# is the one-vector slice density (`d ~ MvNormal(m, S)`). Returns the value
# a pointwise query reads: the per-entry densities, or the joint density.
function _vector_factor_statements!(stmts::Vector{Expr}, factor::ArrayParameter,
        context, node::Symbol)
    if _is_slice_array(factor)
        density = _slice_prior_call!(stmts, factor)
        push!(stmts, :($node::Float64 = $density))
        return node
    end
    pw = Symbol(:_ppl_pw_factor_, factor.name)
    arg_values = Any[]
    float64_inputs = _float64_inputs(context, values(factor.args))
    for (i, a) in enumerate(values(factor.args))
        if a isa Real || a isa Symbol
            push!(arg_values, a)
            continue
        end
        local_name = Symbol(:_ppl_farg_, factor.name, :_, i)
        val = if _is_array_literal(a)
            push!(float64_inputs, local_name)
            _float64_array_literal(a)
        else
            a
        end
        push!(stmts, :($local_name = $val))
        push!(arg_values, local_name)
    end
    _vector_prior_stmts!(stmts, Any[], factor.name, factor.family,
        NamedTuple{keys(factor.args)}(Tuple(arg_values)), factor.support_override;
        conditioned = true, float64_inputs, node, pw)
    return pw
end

function _prior_statements(plan::StructuralPlan, layout::LayoutTable;
        gathers::Set{Tuple{Symbol,Symbol,Int}} = Set{Tuple{Symbol,Symbol,Int}}(),
        context = plan, density_sites = nothing)
    stmts = Expr[]
    terms = Any[]
    for pred in plan.predictors
        pred = _legacy_predictor(pred)
        shape = design_shape(pred, plan.columns; levelmaps = plan.levelmaps,
            matrices = plan.matrices)
        shape.width == 0 && continue
        node = Symbol(:_ppl_prior_, pred.name)
        pw = Symbol(:_ppl_pw_prior_, pred.name)
        mut = Symbol(:_ppl_prmu_, pred.name)
        sdt = Symbol(:_ppl_prsd_, pred.name)
        specs = coefficient_prior_specs(shape, plan.population_priors)
        fams = map(s -> s.family, specs)
        alllit = all(s -> s.location isa Real && s.scale isa Real, specs)
        if all(==(fams[1]), fams) && fams[1] !== :flat && alllit
            # Homogeneous fast path: today's exact plate, family cell.
            nut = Symbol(:_ppl_prnu_, pred.name)
            loc = [Float64(s.location) for s in specs]
            sca = [Float64(s.scale) for s in specs]
            nus = [Float64(s.nu) for s in specs]
            _append_coef_plate!(stmts, block_name(pred.name), node, pw,
                mut, sdt, nut, loc, sca, nus, fams[1])
            push!(terms, node)
            _record_density!(density_sites, stmts, :prior, pred.name, node;
                pointwise = pw, count = shape.width)
        elseif all(==(:flat), fams)
            push!(stmts, :($node::Float64 = 0.0))
            push!(terms, node)
            _record_density!(density_sites, stmts, :prior, pred.name, node;
                pointwise = :(zeros($(shape.width))), count = shape.width)
        else
            _mixed_prior_stmts!(stmts, terms, pred, shape,
                plan.population_priors; density_sites)
        end
    end
    _parameter_prior_statements!(stmts, terms, plan, layout;
        group_scalars = density_sites === nothing, density_sites)
    append!(terms, plan.cell_priors)
    if density_sites !== nothing
        for prior in plan.cell_priors
            geometry = findfirst(g -> g.prior === prior, plan.cell_geometries)
            geometry === nothing && throw(ContractValidationError(
                "[query] authored density factors for cell scans are not implemented"))
            g = plan.cell_geometries[geometry]
            n = length(_layout_lookup(layout, Dict{Symbol,Any}())(g.shapes))
            _record_density!(density_sites, stmts, :prior, g.name, prior;
                pointwise = Symbol(prior, :_cells), count = n)
        end
    end
    _factor_density_statements!(stmts, terms, plan; context, density_sites)
    # Vector latents (cutpoints/thresholds/simplexes/coefficient packs,
    # joint-factor scales/Cholesky): one plate-sum or broadcast per vector
    # (bound plans carry concrete sizes). Empty packs contribute 0.0.
    for p in plan.vector_parameters
        _vector_parameter_prior_stmts!(stmts, terms, plan, p)
        if density_sites !== nothing
            independent = haskey(_VECTOR_ELEMENT_FAMILIES, p.family) &&
                !_is_ordered_parameter(p.family)
            pw = independent && p.size > 0 ? Symbol(:_ppl_pw_prior_, p.name) : nothing
            if p.family === :positive_exponential
                independent = true
                # This legacy pack's width is the authored joint-outcome
                # dimension; its scalar edges already belong to those margins.
                pw = Expr(:vect, [:(exponential($(p.args.arg1)).logpdf(
                    $(_vector_elt_name(p.name, i)))) for i in 1:p.size]...)
            end
            _record_density!(density_sites, stmts, :prior, p.name, Symbol(:_ppl_prior_, p.name);
                pointwise = pw, count = independent ? p.size : 1)
        end
    end
    # Per-cell latent (plate) parameters: one plate over the block, summing the
    # shared-prior log-density across cells (the same plate-sum shape as a
    # population-prior coefficient block, generalized to any standard family).
    # Every value the cell reads is threaded as a plate PORT (the latent vector
    # plus each scalar prior arg) — captured free names are rejected by the
    # `@kernel` plate expander, exactly as the Gaussian-likelihood scale is
    # threaded.
    for p in plan.plate_parameters
        if p.family === :external
            append!(stmts, _external_density_statements(p))
            push!(terms, Symbol(:_ppl_prior_, p.name))
        else
            _vector_prior_stmts!(stmts, terms, p.name, p.family, p.args,
                p.support_override; rows = p.range isa UnitRange ? _plate_rows(plan, p) : nothing,
                float64_variate = p.name ∉ plan.conditioned,
                float64_inputs = _float64_inputs(plan, values(p.args)))
        end
        _record_density!(density_sites, stmts, :prior, p.name, Symbol(:_ppl_prior_, p.name);
            pointwise = Symbol(:_ppl_pw_prior_, p.name), count = _plate_rows(plan, p))
    end
    # Sequential-recurrence (scan) latents: setup + recurrence density.
    scanstmts, scannodes = _scan_prior_statements(plan, layout; density_sites)
    append!(stmts, scanstmts)
    append!(terms, scannodes)
    # Declared array parameters (`arrays.jl`).
    _array_prior_stmts!(stmts, terms, plan, gathers; context, density_sites, layout)
    push!(stmts, :(prior::Float64 = $(_sum_terms(terms))))
    return stmts
end

# Shared LKJ-prior node body (Stan `lkj_corr_cholesky_lpdf` op order,
# preserved verbatim from the host `lkj_corr_cholesky_logpdf`: constant
# literal first, then per-diagonal terms in row order — `(K-i)*log(L[i,i])`
# at `eta == 1.0`, else `a*log + b*log` with emission-time coefficients).
# Reads the named `_ppl_rlgd_` log-diagonal scalars — no matrix materializes, and
# the scalar-only form keeps the native Enzyme reverse pass on the same
# straight-line shape as every other prior. K=1 is the `0.0` literal
# (Stan's K=1 LKJ term is ±0.0 — no diagonal, zero constant).
# `nstack = S` is the stratified form: the diagonal edges are S-vectors
# (one entry per stratum), so the constant counts S times and each `log`
# term sums its vector.
function _lkj_prior_terms(L::Symbol, K::Int, eta::Float64;
        nstack::Union{Nothing,Int} = nothing, pointwise = false)
    K == 1 && return pointwise ? :(zeros($nstack)) : :(0.0)
    c = lkj_logconst(K, eta)
    terms = Any[pointwise ? :(fill($c, $nstack)) : nstack === nothing ? c : nstack * c]
    lg(i) = nstack === nothing ? _rlgd_name(L, i - 1, i) :
        pointwise ? _rlgd_name(L, i - 1, i) : :(sum($(_rlgd_name(L, i - 1, i))))
    for i in 2:K
        push!(terms, _lkj_prior_diagonal(lg(i), K, i, eta))
    end
    return foldl((a, c) -> pointwise ? :($a .+ $c) : :($a + $c), terms)
end

# Live eta uses the differentiable normalizer, including at eta == 1.
# Only the intrinsic factor width expands; stack/observation lengths are
# reductions over arrays. loggamma's adapters come from its owned math graph.
function _lkj_prior_terms(L::Symbol, K::Int, eta::Symbol;
        nstack::Union{Nothing,Int} = nothing)
    lgamma = GlobalRef(DistributionKernelSources, :loggamma)
    constant = :($(K - 1) * $lgamma($eta + $(0.5 * (K - 1))))
    for k in 1:(K - 1)
        constant = :($constant - $(0.5 * k * log(pi)) -
            $lgamma($eta + $(0.5 * (K - 1 - k))))
    end
    rhs = nstack === nothing ? constant : :($nstack * $constant)
    for i in 2:K
        diagonal = _rlgd_name(L, i - 1, i)
        term = nstack === nothing ? diagonal : :(sum($diagonal))
        rhs = :($rhs + ($(K - i) + 2 * $eta - 2) * $term)
    end
    return :(if isfinite($eta) && $eta > 0
        $rhs
    else
        -Inf
    end)
end

function _lkj_prior_diagonal(ld, K, i, eta)
    coefficient = i isa Int ? K - i : :($K - $i)
    return eta == 1.0 ? :($coefficient * $ld) :
        :($coefficient * $ld + $(2 * eta - 2) * $ld)
end

# One plate over a latent vector parameter,
# summing the shared-prior log-density across cells. The vector and each
# named scalar prior arg are plate arguments (a scalar repeats across
# cells), exactly as the Gaussian-likelihood scale is threaded.
function _vector_prior_stmts!(stmts::Vector{Expr}, terms::Vector{Any},
        name::Symbol, family::Symbol, args::NamedTuple,
        support::SupportOverride; conditioned = false, rows = nothing,
        float64_variate::Bool = false, label::Symbol = name,
        float64_inputs = (), cell_names = Dict{Symbol,Symbol}(),
        node::Symbol = Symbol(:_ppl_prior_, label),
        pw::Symbol = Symbol(:_ppl_pw_prior_, label), open_bounds::Bool = false,
        shared_categorical::Bool = family === :categorical)
    if family === :flat
        # An improper density contributes zero; evaluating a posterior does
        # not request a draw from the unnormalizable prior.
        push!(stmts, :($pw = zero.($name)), :($node::Float64 = 0.0))
        push!(terms, node)
        return nothing
    end
    if rows === 0
        # An empty authored loop evaluates no prior arguments or cell body.
        # Keep its pointwise identity so conditioned declarations retain shape.
        push!(stmts, :($pw = zeros(0)), :($node::Float64 = 0.0))
        push!(terms, node)
        return nothing
    end
    inputs = Any[name]
    tv = _dovar(1)
    # A Categorical law reads its whole probability vector in each cell,
    # unless each element has its own (`Categorical.(ws)`).
    argvals = shared_categorical ? Any[values(args)...] :
        Any[_thread_ref!(inputs, v) for v in values(args)]
    float64_args = Set{Symbol}(t for (v, t) in zip(values(args), argvals)
        if v isa Symbol && v in float64_inputs)
    cell = _family_logpdf_expr(family, argvals, tv; float64_variate, float64_args)
    thread(x) = x isa Expr ? Expr(x.head,
        (i == 1 && x.head === :call ? a : thread(a) for (i, a) in enumerate(x.args))...) :
        _thread_ref!(inputs, x)
    threaded_support = support isa Tuple ?
        (support[1], map(thread, support[2:end])...) : support
    pre = Expr[]
    corr = _support_correction(family, threaded_support, argvals; pre, stem = name,
        open_bounds)
    corr === nothing || (cell = :($cell + $corr))
    if conditioned || get(SAMPLED_SUPPORT, family, nothing) === :integer
        cell = _conditioned_support_guard(tv, threaded_support,
            isempty(pre) ? cell : Expr(:block, pre..., cell))
        empty!(pre)
    end
    names = Dict{Symbol,Symbol}(t => cell_names[v::Symbol] for (v, t) in zip(values(args), argvals)
        if v isa Symbol && haskey(cell_names, v))
    plate = _plate_sum_stmts(pw, node, inputs, Expr[pre..., cell]; names)
    # Keep the ordinary scalar plate for the sum as well as pointwise values.
    # A standardized temporary followed by dot(z,z) makes ordinary reverse AD
    # allocate that temporary and call BLAS twice for the same self-product.
    append!(stmts, plate)
    push!(terms, node)
    return nothing
end

# Sampled/prior family → distribution-kernel endpoint object. One row per
# family — a future family adds a row, never a branch.
const _PRIOR_ENDPOINTS = Dict{Symbol,Symbol}(
    :normal => :normal, :cauchy => :cauchy,
    :exponential => :exponential, :gamma => :gamma,
    :lognormal => :lognormal, :beta => :beta,
    :inverse_gamma => :inverse_gamma, :student_t => :student_t,
    :laplace => :laplace, :logistic => :logistic, :uniform => :uniform,
    :weibull => :weibull,
)

# Shared `<endpoint>(remapped args…).logpdf(x)` splice for a variate
# expression `x` (a scalar parameter name, a plate do-var, a scan
# setup/recurrence read, or a coefficient element read). Args are literals
# (inlined) or parameter/assignment/threaded refs (Distributions.jl
# semantics). Shared by scalar priors, per-cell plate priors, population
# priors, and the scan density. Gamma takes rate, so the contract's scale
# inverts; Flat() contributes zero. Explicit support is normalized below.
# Distribution kernels use Float64 ports. Promote at that boundary rather
# than redeclaring the source name: bound data and ordinary Julia helpers
# must retain their original numeric types. The same boundary applies to
# density and truncation endpoints, including threaded plate arguments.
# Multiplication by a floating unit preserves the value (and signed zero)
# through ordinary Julia numeric promotion and backend arithmetic. A numeric
# literal takes the same promotion (and Gamma's reciprocal) at emission. A
# variate the caller knows is a Float64 parameter (`float64_variate`), and an
# argument it knows is `Float64` (`float64_args`: a literal `Float64[...]`
# prior argument, `Float64` array elements, a sampled scalar), are read as they are.
_float64_port(v) = :(1.0 * $v)
_float64_port(v::Union{Bool,Base.BitInteger,Base.IEEEFloat}) = 1.0 * v

# A probability slot's threaded `ref` at an owned kernel's `Float64` port. A
# bound column of another real type (`z = Bool[1, 0, 1]`, `z = [1, 0, 1]`)
# keeps its ordinary meaning through the same promotion; a `Float64` column,
# a literal (`_thread_ref!` inlines it as a `Float64`) and a computed value
# are read as they are.
_float64_slot_port(plan::StructuralPlan, value, ref) =
    value isa Symbol && haskey(plan.columns, value) &&
        eltype(_value_type(plan.columns[value])) !== Float64 ? _float64_port(ref) : ref

# The names among `values` the kernel reads as `Float64`: a sampled scalar
# with a built-in transform (its constrained value) or bound `Float64` array
# elements. A scalar data input also admits its owned absence marker, so it
# must pass through the numeric boundary instead of redeclaring that input.
# A caller-owned geometry (`:external`) constrains through caller code.
# A dotted cell's per-index column whose every index holds one such name
# (`nu` in `y[i] .~ StudentT.(nu, m, s)`, `_selected_column_value`) holds
# its `Float64`: read as it is, the cell that shares the number reads the
# sampled scalar itself (`_cell_broadcast_group`).
_float64_inputs(plan::StructuralPlan, values) = Set{Symbol}(v for v in values
    if v isa Symbol && _reads_float64(plan, v))
function _reads_float64(plan::StructuralPlan, x::Symbol)
    (x ∉ plan.conditioned &&
        any(p -> p.name === x && p.family !== :external && !_integer_parameter(p), plan.parameters)) &&
        return true
    _value_type(get(plan.columns, x, nothing)) <: AbstractArray{Float64} && return true
    column = _selected_column_value(plan, x)
    column === nothing && return false
    index, value = column
    return value isa Symbol && value !== index && _reads_float64(plan, value)
end
_gamma_rate(v) = :(1 / $v)
_gamma_rate(v::Union{Bool,Base.BitInteger,Base.IEEEFloat}) = 1 / v

function _prior_endpoint_expr(family::Symbol, a, method::Symbol, x;
        float64_variate::Bool = false, float64_args = ())
    ep = get(_PRIOR_ENDPOINTS, family, nothing)
    ep === nothing && throw(ContractValidationError(
        "[generator] prior family $family has no endpoint object"))
    args = family === :gamma ? (a[1], _gamma_rate(a[2])) : Tuple(a)
    known = map(v -> v in float64_args, Tuple(a))
    args = map((v, k) -> k ? v : _float64_port(v), args, known)
    # These endpoints also enter authored cell expressions before module
    # resolution. Keep their library binding explicit there, independently
    # of similarly named functions in the model's module.
    endpoint = GlobalRef(PPLGeneratedModels, ep)
    return Expr(:call, Expr(:., Expr(:call, endpoint, args...), QuoteNode(method)),
        float64_variate ? x : _float64_port(x))
end

function _family_logpdf_expr(family::Symbol, a, x; float64_variate::Bool = false,
        float64_args = ())
    family === :flat && return :(0.0)
    family === :bernoulli && return _family_logpdf_expr(:binomial,
        Any[1, only(a)], x; float64_variate, float64_args)
    family === :categorical && return :(
        $(GlobalRef(DistributionKernelSources, :_categorical_distribution))($(only(a))).logpdf($x))
    family === :discrete_uniform && return :(
        isfinite($x) && isinteger($x) && isinteger($(a[1])) && isinteger($(a[2])) &&
        $(a[1]) <= $x && $x <= $(a[2]) ?
            -log(Float64($(a[2]) - $(a[1]) + 1)) : -Inf)
    family === :binomial && return :((isfinite($x) && floor($x) == $x &&
        isfinite($(a[1])) && isinteger($(a[1])) && $(a[1]) >= 0 &&
        isfinite($(a[2])) && 0 <= $(a[2]) && $(a[2]) <= 1) ?
        binomial(Int($(a[1])), $(_symbol_in(a[2], float64_args) ? a[2] : _float64_port(a[2]))).logpdf(Int($x)) : -Inf)
    # The counts of unbounded support use the observation families' kernels,
    # which hold the support check: a negative or fractional count has mass zero.
    port(v) = _symbol_in(v, float64_args) ? v : _float64_port(v)
    family === :poisson && return :(
        $(GlobalRef(PPLGeneratedModels, :poisson))($(port(only(a)))).logpdf($x))
    family === :negative_binomial && return :((isfinite($x) && floor($x) == $x) ?
        $(GlobalRef(PPLGeneratedModels, :negative_binomial))($(port(a[1])), $(port(a[2]))).logpdf(Int($x)) :
        -Inf)
    return _prior_endpoint_expr(family, a, :logpdf, x; float64_variate, float64_args)
end

# Normalize the base density over the declared support. Symmetric halves
# at literal zero add log(2); general bounds share the observation log-mass
# algebra, including the owned log-tail endpoints.
# `open_bounds`: a bound read at run time may be its side's infinity (one
# bound per element, `-Inf`/`Inf` entries leaving that element open), so the
# mass takes the one-sided form lazily there, as an observation's does.
function _support_correction(family::Symbol, ov::SupportOverride, argvals;
        pre::Vector{Expr} = Expr[], stem::Symbol = :prior, open_bounds::Bool = false)
    ov === nothing && return nothing
    ov isa Tuple && ov[1] === :restricted && return nothing
    ov isa Tuple && ov[1] === :restricted_half && return :(log(2))
    if ov isa Tuple && ov[1] === :truncated
        lo, hi = ov[2], ov[3]
        logcdf = x -> _evidence_logtail(_prior_endpoint_expr(family, argvals, :cdf, x))
        logccdf = x -> _evidence_logtail(_prior_endpoint_expr(family, argvals, :ccdf, x))
        lo == -Inf && hi == Inf && return nothing
        lo, hi = lo == -Inf ? nothing : lo, hi == Inf ? nothing : hi
        open_bounds && return :(-$(_evidence_open_logmass(logcdf, logccdf, lo, lo, hi, hi)))
        return :(-$(_evidence_logmass(logcdf, logccdf, lo, hi)))
    end
    if ov isa Tuple
        if ov[1] === :lower
            # `truncated(LogNormal(m, s), lo, Inf)`: `-log P(X > lo)` =
            # `-log Φ((m - log(lo)) / s)`; nothing at `lo == 0`. A data
            # name `lo` is a bound kernel argument.
            lo = ov[2]
            lo isa Real && lo == 0 && return nothing
            m, s = argvals[1], argvals[2]
            tail = _evidence_logtail(_prior_endpoint_expr(
                :normal, Any[:(-$m), s], :cdf, :(-log($lo))))
            return :(-$tail)
        end
        if ov[1] === :upper
            family === :flat && return nothing
            return :(-$(_evidence_logtail(_prior_endpoint_expr(family, argvals, :cdf, ov[2]))))
        end
        ov[1] === :interval || throw(ContractValidationError(
            "[generator] tuple support override must be (:interval, lo, hi), " *
            "or (:upper, hi), got $ov"))
        family === :flat && return nothing  # improper: Jacobian only
        lo, hi = ov[2], ov[3]
        mu, s = argvals[1], argvals[2]
        logcdf = x -> _evidence_logtail(_prior_endpoint_expr(:normal, Any[mu, s], :cdf, x))
        logccdf = x -> _evidence_logtail(_prior_endpoint_expr(:normal, Any[mu, s], :ccdf, x))
        return :(-$(_evidence_logmass(logcdf, logccdf, lo, hi)))
    end
    ov === :positive || throw(ContractValidationError(
        "[generator] support override must be :positive, got $ov"))
    return :(log(2))  # :positive half
end

# One normalized scalar prior body, shared by parameter and hyper-prior slots.
function _sampled_prior_expr(p::SampledParameter; pre::Vector{Expr} = Expr[], conditioned = false,
        float64_args = ())
    p.family === :branch && return _branch_prior_expr(p; conditioned, float64_args)
    argvals = Any[v for v in values(p.args)]
    if p.support_override === :positive && p.family in (:normal, :cauchy) &&
            argvals[1] isa Real && iszero(argvals[1])
        # HalfNormal/HalfCauchy are scalar priors. Preserve the existing
        # support guard and evaluate the same distribution graph behind one
        # named operation instead of splicing its internals into this model.
        call = p.family === :normal ? :_half_normal_logpdf_on_support :
            :_half_cauchy_logpdf_on_support
        x = conditioned ? _float64_port(p.name) : p.name
        scale = _symbol_in(argvals[2], float64_args) ? argvals[2] : _float64_port(argvals[2])
        density = Expr(:call, call, x, scale)
        return conditioned ? _conditioned_support_guard(p.name, p.support_override,
            density) : density
    end
    base = _family_logpdf_expr(p.family, argvals, p.name; float64_variate = !conditioned,
        float64_args)
    guarded = conditioned || _integer_parameter(p)
    local_pre = guarded ? Expr[] : pre
    corr = _support_correction(p.family, p.support_override, argvals; pre = local_pre, stem = p.name)
    rhs = corr === nothing ? base : :($base + $corr)
    return guarded ? _conditioned_support_guard(p.name, p.support_override,
        isempty(local_pre) ? rhs : Expr(:block, local_pre..., rhs)) : rhs
end

# A law chosen by a condition: a lazy branch over its arms, each arm's density
# exactly an ordinary declaration's, so only the selected arm runs and is
# differentiated. The arms share the parameter's support and transform.
function _branch_prior_expr(p::SampledParameter; conditioned = false, float64_args = ())
    density(law) = begin
        pre = Expr[]
        body = _sampled_prior_expr(law; pre, conditioned, float64_args)
        _untyped_branch_locals(isempty(pre) ? body : Expr(:block, pre..., body))
    end
    (_, fallback) = last(p.arms)
    expr = density(fallback)
    for (condition, law) in Iterators.reverse(p.arms[1:end-1])
        expr = Expr(:if, condition, density(law), expr)
    end
    return expr
end

# Sampling transforms enforce support; observations use a lazy density guard.
function _untyped_branch_locals(ex::Expr)
    # Branch locals are ordinary Julia assignments; the enclosing kernel node
    # already supplies the result type. Endpoint calls such as
    # `normal(m, s).cdf(x)` stay source: ReactiveKernels lowers an object
    # endpoint under a branch arm inside that arm.
    if ex.head === :(=) && first(ex.args) isa Expr && first(ex.args).head === :(::)
        return Expr(:(=), first(first(ex.args).args),
            _untyped_branch_locals(ex.args[2]))
    end
    return Expr(ex.head, map(_untyped_branch_locals, ex.args)...)
end
_untyped_branch_locals(ex) = ex

function _conditioned_support_guard(value, support, density)
    support === nothing && return density
    valid = if support === :positive
        :($value >= 0)
    elseif support[1] === :lower
        :($value >= $(support[2]))
    elseif support[1] === :upper
        :($value <= $(support[2]))
    else
        :($(support[2]) <= $value && $value <= $(support[3]))
    end
    density = _untyped_branch_locals(density)
    return :(if $valid
        $density
    else
        -Inf
    end)
end

# Vector-latent prior node `_ppl_prior_<name>`: elementwise Normal for
# threshold/coefficient packs as one plate-sum over the vector (Stan
# `ordered`/`vector` semantics — no factorial normalizer, matching
# `_BRMThresholdPrior`), Dirichlet for simplexes as vector reductions (Stan
# `dirichlet_lpdf`: the log-multivariate-Beta normalizer and α−1 are
# separate graph values, so bound concentrations fold during preparation),
# and — for the
# structural joint factor, whose size is the joint outcome count —
# elementwise Exponential over the scale scalars (a literal scale inlines;
# a sampled hyperparameter resolves as a body local) and the shared LKJ
# node over the Cholesky scalars. None of the leveled (data-sized) forms
# grows with the vector length. A simplex checks its concentration against
# its length as the layout reads it, so a bound concentration's length stays
# an input of the program, not a number in it.
function _vector_parameter_prior_stmts!(stmts::Vector{Expr}, terms::Vector{Any},
        plan::StructuralPlan, p::VectorParameter)
    m = p.size
    m === nothing && throw(ContractValidationError(
        "[generator] vector parameter $(p.name) has unresolved size " *
        "(bind_data infers it)"))
    node = Symbol(:_ppl_prior_, p.name)
    if haskey(_VECTOR_ELEMENT_FAMILIES, p.family)
        # An ordered vector whose length is data keeps its element prior at
        # every length, 0 included, as it keeps its transform (`layout.jl`):
        # one program serves every binding.
        data_length = _is_ordered_parameter(p.family) &&
            !(_vector_length_read(_read_tests(plan), p) isa Int)
        if m == 0 && !data_length
            push!(stmts, :($node::Float64 = 0.0))
            push!(terms, node)
            return nothing
        end
        _vector_prior_stmts!(stmts, terms, p.name,
            _VECTOR_ELEMENT_FAMILIES[p.family], p.args, nothing)
        return nothing
    end
    rhs = if p.family === :simplex_dirichlet
        alpha = p.args.arg1
        arg = alpha isa AbstractVector ? :(Float64[$(alpha...)]) : alpha
        concentration = Symbol(:_ppl_dirichlet_alpha_, p.name)
        valid = Symbol(:_ppl_dirichlet_valid_, p.name)
        normalizer = Symbol(:_ppl_dirichlet_normalizer_, p.name)
        powers = Symbol(:_ppl_dirichlet_powers_, p.name)
        lgamma = GlobalRef(DistributionKernelSources, :loggamma)
        k = _vector_length_read(_read_tests(plan), p)
        push!(stmts, :($concentration = $arg))
        push!(stmts, :($valid = begin
            _check_slice_vector_arg("the Dirichlet concentration", $concentration, 1, $k)
            all(isfinite.($concentration) .& ($concentration .> 0))
        end))
        push!(stmts, :($normalizer = if $valid
            $lgamma(sum($concentration)) - sum($lgamma.($concentration))
        else
            -Inf
        end))
        push!(stmts, :($powers = $concentration .- 1.0))
        :(if $valid
            $normalizer + sum($powers .* log.($(p.name)))
        else
            -Inf
        end)
    elseif p.family === :cholesky_corr_lkj
        _lkj_prior_terms(p.name, m, Float64(p.args.arg1))
    elseif p.family === :positive_exponential
        th = p.args.arg1
        theta = th isa Symbol ? th : Float64(th)
        _sum_terms(Any[:(exponential($theta).logpdf($(_vector_elt_name(p.name, i))))
            for i in 1:m])
    else
        throw(ContractValidationError(
            "[generator] vector parameter $(p.name) family $(p.family) " *
            "has no prior form"))
    end
    push!(stmts, :($node::Float64 = $rhs))
    push!(terms, node)
    return nothing
end

# --- Sequential-recurrence (scan) density (slice 1: CENTERED) ---

# Replace each lag read with its aligned-slice do-var, and history slices
# with views, as in the multi-state translator below.
function _subst_scan_lags(ex, state::Symbol, loopvar::Symbol, dovar::Dict{Int,Symbol})
    ex isa Expr || return ex
    ex.head === :quote && return ex
    if ex.head === :ref && length(ex.args) == 2 && ex.args[1] === state
        idx = ex.args[2]
        if idx isa Expr && idx.head === :call && length(idx.args) == 3 &&
           idx.args[1] === :- && idx.args[2] === loopvar && idx.args[3] isa Int
            return dovar[idx.args[3]]
        end
        if _history_is_slice(idx)
            return Expr(:call, GlobalRef(Base, :view), state,
                _subst_scan_lags(idx, state, loopvar, dovar))
        end
    end
    return Expr(ex.head,
        (_subst_scan_lags(a, state, loopvar, dovar) for a in ex.args)...)
end

# Value symbols in a (lag-substituted) recurrence arg that must be threaded as
# plate inputs: captured scalars (params/assignments). Excludes call heads (a
# dotted call's function too), keyword names (`_scan_value_args`), generator
# variables, the already-substituted lag do-vars (`_ppl_c…`) and a module path
# passed as a function (`_scan_function_path`; `isvalue` names the model
# values that shadow a module).
function _scan_cell_caps!(caps::Vector{Symbol}, ex, bound = Set{Symbol}();
        isvalue = Returns(false))
    if ex isa Symbol
        (startswith(string(ex), "_ppl_c") || ex in caps || ex in bound) ||
            push!(caps, ex)
        return nothing
    end
    ex isa Expr || return nothing
    _scan_function_path(ex, n -> n in bound || isvalue(n)) === nothing || return nothing
    if ex.head === :generator
        clauses, conds = _scan_generator_clauses(ex)
        inner = copy(bound)
        for (v, rng) in clauses
            _scan_cell_caps!(caps, rng, inner; isvalue)
            v isa Symbol && push!(inner, v)
        end
        for c in (ex.args[1], conds...)
            _scan_cell_caps!(caps, c, inner; isvalue)
        end
        return nothing
    end
    args = ex.head === :call ? ex.args[2:end] :
        _is_dotted_call(ex) ? ex.args[2].args : ex.args
    for a in _scan_value_args(args)
        _scan_cell_caps!(caps, a, bound; isvalue)
    end
    return nothing
end

# Replace symbols per `map` (leaves call heads alone — they never appear in the
# capture map). A keyword argument keeps its name: only the value it passes is
# a symbol the expression reads (`_scan_map_values`).
function _subst_syms(ex, map::Dict{Symbol,Symbol})
    ex isa Symbol && return get(map, ex, ex)
    ex isa Expr || return ex
    return Expr(ex.head, _scan_map_values(a -> _subst_syms(a, map), ex.args)...)
end

# --- Non-centered scan reconstruction (tuple carry) ---

_scan_where(s::ScanSpec) = "[generator] scan $(join(s.states, ", "))"

# A sampled seed's or step's stated density at `x`: the family density plus
# its support normalizer (`truncated` subtracts the interval mass, a half
# prior adds log(2); `restricted` and `Flat` keep the family density).
# `translate` maps the statement's argument and bound expressions into the
# enclosing block; the normalizer's intermediates go to `pre`.
function _scan_density!(pre::Vector{Expr}, st, translate, x, stem::Symbol)
    args = Any[translate(a) for a in st.args]
    support = st.support isa Tuple ?
        (st.support[1], map(translate, st.support[2:end])...) : st.support
    base = _family_logpdf_expr(st.family, args, x)
    corr = _support_correction(st.family, support, args; pre, stem)
    return corr === nothing ? base : :($base + $corr)
end

# The model values a scan's seeds and steps may read by name: parameters,
# definitions, supplied data, and whole values such as declared arrays and
# other scans' trajectories, indexed by the body as in a Julia loop. The
# scan's own carried arrays are read through their seeds, lags and history.
_scan_readable_names(plan::StructuralPlan, s::ScanSpec) = setdiff(
    union(_all_name_set(plan), Set{Symbol}(keys(plan.columns))),
    Set{Symbol}(s.states))

# The innovation steps of an emittable non-centered scan, in body order; a
# shape the emitter does not build (`_scan_shape_gap`) throws
# `ContractValidationError` naming the gap.
function _scan_innovations(s::ScanSpec)
    gap = _scan_shape_gap(s)
    gap === nothing || throw(ContractValidationError("[generator] " * gap))
    return ScanStep[st for st in s.step if st.kind === :sample]
end

# Positions in the latent slice: sampled seeds first (setup order), then each
# innovation's `n = T - m` per-step block (body order). Returns
# (seedpos::Dict{(state, index) => position}, innovation ranges).
function _scan_latent_positions(s::ScanSpec, innov, T::Int)
    seedpos = Dict{Tuple{Symbol,Int},Int}()
    pos = 0
    for f in s.setup
        f.kind === :sample || continue
        pos += 1
        seedpos[(f.target, f.index)] = pos
    end
    n = T - (s.lo - 1)
    ranges = UnitRange{Int}[(pos + (j - 1) * n + 1):(pos + j * n)
        for j in eachindex(innov)]
    return seedpos, ranges
end

# In-graph name of a seed's value (`_ppl_scan_init_<state>_<k>`).
_scan_init_name(a::Symbol, k::Int) = Symbol(:_ppl_scan_init_, a, :_, k)

# Translate a seed expression: an earlier seed `a[j]` becomes its value name;
# every other leaf must be a scalar parameter or definition, or a function
# passed as a value (`_scan_function_leaf`, `_scan_function_path`). A keyword
# argument's name is no leaf (`_scan_map_values`), nor is a dotted call's
# function.
function _scan_translate_seed(ex, s::ScanSpec, scalars)
    if ex isa Symbol
        ex in scalars && return ex
        f = _scan_function_leaf(ex)
        f === nothing || return f
        throw(ContractValidationError(
            "$(_scan_where(s)): seed leaf `$(ex)` is not a scalar parameter " *
            "or definition, or a function or type"))
    end
    ex isa Expr || return ex
    _scan_function_path(ex, n -> n in scalars || _symbol_in(n, s.states)) ===
        nothing || return ex
    _is_dotted_call(ex) &&
        return _scan_translate_dotted(ex, a -> _scan_translate_seed(a, s, scalars))
    if ex.head === :ref && length(ex.args) == 2 && _symbol_in(ex.args[1], s.states) &&
            ex.args[2] isa Int
        return _scan_init_name(ex.args[1], ex.args[2])
    end
    args = ex.head === :call ? ex.args[2:end] : ex.args
    newargs = _scan_map_values(a -> _scan_translate_seed(a, s, scalars), args)
    return ex.head === :call ?
        Expr(:call, _scan_translate_head(ex.args[1],
            h -> _scan_translate_seed(h, s, scalars)), newargs...) :
        Expr(ex.head, newargs...)
end

# A call head computed from values (`normal(m, s).logpdf(x)`, `f(a)(x)`)
# reads the same scope as the arguments, as in Julia. A function name or a
# module path (`Base.sqrt`) stays as written.
_scan_computed_head(h) = h isa Expr &&
    (h.head === :call || (h.head === :. && _scan_computed_head(h.args[1])))
# `logistic` is the inverse logit, as in a definition (`_value_math_rewrite`):
# the generated scope's `logistic` names a distribution kernel.
_scan_translate_head(h, translate) = _scan_computed_head(h) ? translate(h) :
    h === :logistic ? :_ppl_logistic : h

# A bare name a seed or step passes as a value when no model value has that
# name (`sum(abs2, p[(t - 2):(t - 1)])`, `map(exp, …)`) is the function a
# call of that name calls, and a type's name its type (`Float64[a, b]`), as in
# Julia: the generated PPL scope's, where the scan's call heads resolve
# (`_resolve_scan`), with `logistic` the inverse link. `nothing` when it
# names neither there.
_scan_function_leaf(ex::Symbol) =
    ex === :logistic || (isdefined(PPLGeneratedModels, ex) &&
        getfield(PPLGeneratedModels, ex) isa Union{Function,Type}) ?
    _scan_translate_head(ex, identity) : nothing

# A module path passed as a value (`sum(Base.abs2, x)`, `Core.Float64[a, b]`)
# is the function or type it names in the same scope, as the path does as a
# call head (`_scan_computed_head`), unless its first name is a model value
# (`isvalue`), which shadows the module as in Julia. `nothing` when it names
# neither.
function _scan_function_path(ex::Expr, isvalue)
    root = ex
    while Meta.isexpr(root, :., 2) && root.args[2] isa QuoteNode &&
            root.args[2].value isa Symbol
        root = root.args[1]
    end
    (root isa Symbol && root !== ex && !isvalue(root)) || return nothing
    return _scan_path_value(ex) isa Union{Function,Type} ? ex : nothing
end
_scan_path_value(ex::Symbol) =
    isdefined(PPLGeneratedModels, ex) ? getfield(PPLGeneratedModels, ex) : nothing
function _scan_path_value(ex::Expr)
    m, name = _scan_path_value(ex.args[1]), ex.args[2].value::Symbol
    return m isa Module && isdefined(m, name) ? getfield(m, name) : nothing
end

# A dotted call `f.(args...)`: `f` is a call head and only `args` are values.
function _scan_translate_dotted(ex, translate)
    head = _scan_translate_head(ex.args[1], translate)
    return Expr(:., head, Expr(:tuple, _scan_map_values(translate, ex.args[2].args)...))
end

# The carry window: each carried array read at backward lags keeps its last
# `L` values as `<state>_lag1 … <state>_lagL` fields of a NamedTuple carry.
_scan_lag_field(a::Symbol, k::Int) = Symbol(a, :_lag, k)

function _scan_windows(s::ScanSpec; active = s.states)
    lags = _scan_lags(s.step, s.states, s.loopvar)
    return [(a, isempty(lags[a]) ? 0 : max(s.maxlag, maximum(lags[a])))
        for a in s.states if a in active]
end

# Translate a step expression into the reconstruction's do-block: a lag read
# `a[t - k]` becomes its carry field, a current read `a[t]` the value written
# earlier this step, a history read an index into the fold's `history` (the
# trajectory so far), a read of a `completed` array an index into its finished
# trajectory, a local its in-step
# binding, and every other leaf must be a scalar parameter or definition,
# which the step reads by closing over it, or a function passed as a value
# (`_scan_function_leaf`, `_scan_function_path`); a dotted call's function is
# a call head, as in a `:call`. Generator variables are local to
# their generator. A keyword argument's name is no leaf: only the value it
# passes is translated (`_scan_map_values`), so `sum(…; init = 0.0)` keeps
# its keyword. The contract never inspects step expressions, so these
# leaves are the only screen for hand-built plans — everything else fails
# closed.
function _scan_translate_step(ex, s::ScanSpec, env, scalars)
    where = _scan_where(s)
    if ex isa Symbol
        haskey(env.binders, ex) && return ex
        haskey(env.locals, ex) && return env.locals[ex]
        ex in s.states && throw(ContractValidationError(
            "$where: bare read of the carried array `$(ex)` — read the " *
            "backward lag `$(ex)[$(s.loopvar) - 1]`"))
        ex in scalars && return ex
        f = _scan_function_leaf(ex)
        f === nothing || return f
        throw(ContractValidationError(
            "$where: step leaf `$(ex)` is not a scalar parameter or " *
            "definition or supplied data value, or a function or type"))
    end
    ex isa Expr || return ex
    _scan_function_path(ex, n -> haskey(env.binders, n) || haskey(env.locals, n) ||
        _symbol_in(n, s.states) || n in scalars) === nothing || return ex
    _is_dotted_call(ex) &&
        return _scan_translate_dotted(ex, a -> _scan_translate_step(a, s, env, scalars))
    if ex.head === :generator
        clauses, _ = _scan_generator_clauses(ex)
        for (v, _) in clauses
            v isa Symbol || throw(ContractValidationError(
                "$where: a generator iterates one name, got $(repr(v))"))
            (v === s.loopvar || v in s.states || haskey(env.locals, v)) &&
                throw(ContractValidationError(
                    "$where: the generator variable `$(v)` shadows a scan name"))
        end
        sub(x, binders) = _scan_translate_step(x, s, merge(env, (; binders)), scalars)
        return ReactiveKernels._history_map_generator(sub, sub, ex, s.loopvar,
            env.binders)
    end
    if ex.head === :ref && length(ex.args) == 2 && _symbol_in(ex.args[1], s.states)
        a, idx = ex.args[1], ex.args[2]
        if idx === s.loopvar
            _symbol_in(a, env.completed) && return :($a[_ppl_scan_index])
            _symbol_haskey(env.current, a) || throw(ContractValidationError(
                "$where: `$(a)[$(s.loopvar)]` is read before the step that " *
                "writes it"))
            return env.current[a::Symbol]
        end
        tidx = _scan_translate_step(idx, s, env, scalars)
        if _history_lag_form(idx, s.loopvar, env.binders) !== nothing
            _symbol_in(a, env.completed) && return Expr(:ref, a, tidx)
            k = _scan_lag_of(idx, a, s.loopvar)
            k isa Int || throw(ContractValidationError(
                "$where: lag `$(idx)` of `$(a)` is not resolved to an integer"))
            return Expr(:., :_ppl_carry, QuoteNode(_scan_lag_field(a, k)))
        end
        slice = _history_is_slice(idx)
        _history_is_earlier(idx, s.loopvar, s.lo, env.binders) ||
            throw(ContractValidationError("$where: `$(a)[$(idx)]` is not a " *
                "lag, a current read or an entry provably before the loop index"))
        available = env.hist isa AbstractVector ? _symbol_in(a, env.hist) : a === env.hist
        _symbol_in(a, env.completed) || available || throw(ContractValidationError(
            "$where: the history of `$(a)` is not available in the fold for " *
            "`$(something(env.hist, :density))`"))
        # A finished trajectory, or the fold's own `history`: the whole
        # trajectory `[seeds; outputs so far]`.
        source = _symbol_in(a, env.completed) ? a : env.hist isa AbstractVector ?
            Expr(:., :_ppl_hist, QuoteNode(a)) : :_ppl_hist
        return slice ? Expr(:call, GlobalRef(Base, :view), source, tidx) :
            Expr(:ref, source, tidx)
    end
    args = ex.head === :call ? ex.args[2:end] : ex.args
    newargs = _scan_map_values(a -> _scan_translate_step(a, s, env, scalars), args)
    return ex.head === :call ?
        Expr(:call, _scan_translate_head(ex.args[1],
            h -> _scan_translate_step(h, s, env, scalars)), newargs...) :
        Expr(ex.head, newargs...)
end

# The do-block body of one reconstruction: the steps in order, the next carry
# window, and `(next, <output>)`, or just the density for a plate. The step
# reads parameters and data values by closing over them. `completed` arrays
# are read from their trajectories
# and their writes are skipped; `exec` (statement indices) limits the body to
# the statements this fold needs; `hist` names the arrays whose earlier entries
# come from the scan's `history` argument.
function _scan_step_block(s::ScanSpec, innov, output, scalars;
        completed = Set{Symbol}(), exec = nothing, hist = nothing)
    env = (; locals = Dict{Symbol,Any}(s.loopvar => :_ppl_scan_index),
        current = Dict{Symbol,Symbol}(), binders = Dict{Symbol,Any}(),
        completed, hist)
    samples = Dict(st.target => Symbol(:_ppl_e, j) for (j, st) in enumerate(innov))
    body, logps = Expr[], Symbol[]
    for (i, st) in enumerate(s.step)
        exec === nothing || i in exec || continue
        (st.indexed && st.target in completed && output !== nothing) && continue
        rhs = if st.kind === :sample
            value = samples[st.target]
            if output === nothing
                lp = Symbol(:_ppl_scan_lp_, st.target)
                density = _scan_density!(body, st,
                    a -> _scan_translate_step(a, s, env, scalars), value, lp)
                push!(body, :($lp::Float64 = $density))
                push!(logps, lp)
            end
            value
        else
            _scan_translate_step(st.expr, s, env, scalars)
        end
        if st.indexed
            nm = Symbol(:_ppl_scan_n_, st.target)
            push!(body, :($nm = $rhs))
            env.current[st.target] = nm
        else
            nm = Symbol(:_ppl_scan_l_, st.target)
            push!(body, :($nm = $rhs))
            env.locals[st.target] = nm
        end
    end
    if output === nothing
        return Any[body..., _sum_terms(logps)]
    end
    active = exec === nothing ? setdiff(Set(s.states), completed) :
        Set(s.step[i].target for i in exec if s.step[i].indexed &&
            !(s.step[i].target in completed))
    fields = Expr[]
    for (a, L) in _scan_windows(s; active), k in 1:L
        val = k == 1 ? env.current[a] :
            Expr(:., :_ppl_carry, QuoteNode(_scan_lag_field(a, k - 1)))
        push!(fields, Expr(:(=), _scan_lag_field(a, k), val))
    end
    push!(body, :(_ppl_next = $(Expr(:tuple, fields...))))
    result = output isa AbstractVector ?
        ReactiveKernels._scan_named_tuple_expr(output, a -> env.current[a]) : env.current[output]
    push!(body, :((_ppl_next, $result)))
    return body
end

function _scan_fold(s, innov, ranges, zname, T, output, scalars;
        completed = Set{Symbol}(), exec = nothing, hist = nothing)
    m = s.lo - 1
    active = exec === nothing ? setdiff(Set(s.states), completed) :
        Set(s.step[i].target for i in exec if s.step[i].indexed &&
            !(s.step[i].target in completed))
    init = Expr[Expr(:(=), _scan_lag_field(a, k), _scan_init_name(a, m - k + 1))
        for (a, L) in _scan_windows(s; active) for k in 1:L]
    seqs = Any[:($(s.lo):$T), [:(view($zname, $(first(r)):$(last(r)))) for r in ranges]...]
    elems = Symbol[:_ppl_scan_index, [Symbol(:_ppl_e, j) for j in eachindex(innov)]...]
    hist === nothing || push!(elems, :_ppl_hist)
    body = _scan_step_block(s, innov, output, scalars; completed, exec, hist)
    lambda = Expr(:->, Expr(:tuple, :_ppl_carry, elems...), Expr(:block, body...))
    kws = Any[Expr(:kw, :init, Expr(:tuple, init...))]
    if hist !== nothing
        seed(a) = Expr(:vect, (_scan_init_name(a, k) for k in 1:m)...)
        leading = hist isa AbstractVector ?
            ReactiveKernels._scan_named_tuple_expr(output, seed) : seed(hist)
        push!(kws, Expr(:kw, :history, leading))
    end
    call = Expr(:call, :scan, Expr(:parameters, kws...), seqs...)
    return Expr(:do, call, lambda)
end

# All trajectories share one retained scan.
# Column projections give each trajectory its own graph value without replaying
# the recurrence when several outputs or the prior are requested together.
function _scan_reconstruction_statements(plan::StructuralPlan,
        layout::LayoutTable)
    stmts = Expr[]
    for raw in plan.scans
        s = _resolve_scan(plan, raw)
        _is_noncentered_scan(s) || continue
        scalars = _scan_readable_names(plan, s)
        innov = _scan_innovations(s)
        T = _scan_length(plan, s)
        zname = _scan_innovation_name(s)
        (_scan_latent_size(s, T) == 0 ||
            any(e -> e.kind === :scan && e.name === zname, layout.entries)) ||
            throw(ContractValidationError("$(_scan_where(s)): layout has no " *
                "latent slice :$zname"))
        seedpos, ranges = _scan_latent_positions(s, innov, T)
        ranges = _scan_read_ranges(plan, s, ranges, T)
        read_T = _scan_read_length(plan, s, T)
        for f in s.setup
            nm = _scan_init_name(f.target, f.index)
            val = f.kind === :sample ? :($zname[$(seedpos[(f.target, f.index)])]) :
                _scan_translate_seed(f.expr, s, scalars)
            push!(stmts, :($nm::Float64 = $val))
        end
        m = s.lo - 1
        if T == m
            for a in s.states
                seeds = [_scan_init_name(a, k) for k in 1:m]
                push!(stmts, :($a = [$(seeds...)]))
            end
            continue
        end
        # Every step statement samples its carried array (`a[t] ~ D`): the
        # slice holds each state's values themselves, so a trajectory is its
        # seeds followed by its own innovation range, and nothing is folded.
        if all(st -> st.kind === :sample && st.indexed, s.step)
            for a in s.states
                r = ranges[findfirst(st -> st.target === a, innov)]
                seeds = [_scan_init_name(a, k) for k in 1:m]
                push!(stmts, :($a = vcat([$(seeds...)],
                    view($zname, $(first(r)):$(last(r))))))
            end
            continue
        end
        history = _scan_has_history(s)
        if length(s.states) == 1
            a = only(s.states)
            fold = _scan_fold(s, innov, ranges, zname, read_T, a, scalars;
                hist = history ? a : nothing)
            if history
                push!(stmts, :($a = $fold))
            else
                rest = Symbol(:_ppl_scan_rest_, a)
                seeds = [_scan_init_name(a, k) for k in 1:m]
                push!(stmts, :($rest = $fold))
                push!(stmts, :($a = vcat([$(seeds...)], $rest)))
            end
            continue
        end
        outputs = s.states
        shared = Symbol(:_ppl_scan_outputs_, first(s.states))
        fold = _scan_fold(s, innov, ranges, zname, read_T, outputs, scalars;
            hist = history ? s.states : nothing)
        push!(stmts, :($shared = $fold))
        for a in outputs
            column = history ? Expr(:., shared, QuoteNode(a)) :
                ReactiveKernels._scan_column_expr(shared, a)
            if history
                push!(stmts, :($a = $column))
            else
                rest = Symbol(:_ppl_scan_rest_, a)
                seeds = [_scan_init_name(a, k) for k in 1:m]
                push!(stmts, :($rest = $column))
                push!(stmts, :($a = vcat([$(seeds...)], $rest)))
            end
        end
    end
    return stmts
end

# Conditional densities read the completed trajectories. Only the sampled
# statements and their local dependencies execute: no carried update is replayed.
# A plate keeps these densities independently selectable from state outputs.
function _scan_density_plate(s, innov, ranges, zname, T, scalars)
    completed = Set(s.states)
    exec = _history_fold_closure(_scan_fold_statements(s),
        _scan_statement_reads(s), nothing, completed)
    body = _scan_step_block(s, innov, nothing, scalars; completed, exec)
    seqs = Any[:($(s.lo):$T), [:(view($zname, $(first(r)):$(last(r)))) for r in ranges]...]
    elems = Symbol[:_ppl_scan_index, [Symbol(:_ppl_e, j) for j in eachindex(innov)]...]
    Expr(:do, Expr(:call, :plate, seqs...),
        Expr(:->, Expr(:tuple, elems...), Expr(:block, body...)))
end

# Seeds contribute their stated density once; the plate supplies each per-step
# sample's conditional density. Innovation scales may read carried values,
# locals, data and time in the original statement order.
function _scan_noncentered_prior!(stmts::Vector{Expr}, nodes::Vector{Symbol},
        s::ScanSpec, plan::StructuralPlan)
    s = _resolve_scan(plan, s)
    innov = _scan_innovations(s)
    T = _scan_length(plan, s)
    scalars = _scan_readable_names(plan, s)
    zname = _scan_innovation_name(s)
    seedpos, ranges = _scan_latent_positions(s, innov, T)
    ranges = _scan_read_ranges(plan, s, ranges, T)
    head = first(s.states)
    terms = Any[]
    for f in s.setup
        f.kind === :sample || continue
        lp = Symbol(:_ppl_scan_seedlp_, f.target, :_, f.index)
        density = _scan_density!(stmts, f, a -> _scan_translate_seed(a, s, scalars),
            :($zname[$(seedpos[(f.target, f.index)])]), lp)
        push!(stmts, :($lp::Float64 = $density))
        push!(terms, lp)
    end
    if T >= s.lo && !isempty(innov)
        pointwise = Symbol(:_ppl_scan_density_, head)
        node = Symbol(:_ppl_scan_stepslp_, head)
        push!(stmts, :($pointwise = $(_scan_density_plate(s, innov, ranges,
            zname, _scan_read_length(plan, s, T), scalars))))
        push!(stmts, :($node::Float64 = sum($pointwise)))
        push!(terms, node)
    end
    total = Symbol(:_ppl_scan_, head)
    push!(stmts, :($total::Float64 = $(_sum_terms(terms))))
    push!(nodes, total)
    return nothing
end

_scan_reads_carried(ex, s::ScanSpec) = ex isa Expr &&
    ((ex.head === :ref && !isempty(ex.args) && _symbol_in(ex.args[1], s.states)) ||
     any(a -> _scan_reads_carried(a, s), ex.args))

# Prior-density statements for every scan plus the total-node names to add to
# the prior sum. Centered: the recurrence body is exactly one indexed `~` of
# the carried state (`state[t] ~ dist`); the density is the seed term(s) plus
# a plate over aligned lagged slices (the recurrence factorizes given the
# state). Non-centered: conditional innovation densities over the `_ppl_scan_z_`
# slice, with any state-dependent arguments reading the trajectories from
# `_scan_reconstruction_statements`.
function _scan_prior_statements(plan::StructuralPlan, layout::LayoutTable;
        density_sites = nothing)
    stmts = Expr[]
    nodes = Symbol[]
    for raw in plan.scans
        sc = _resolve_scan(plan, raw)
        if _is_noncentered_scan(sc)
            _scan_noncentered_prior!(stmts, nodes, sc, plan)
            density_sites === nothing && continue
            # The sampled seeds and steps condition on each other through the
            # trajectory, so the scan's prior is one atomic event owning its
            # packed block, as a joint law is.
            zname = _scan_innovation_name(sc)
            i = findfirst(e -> e.kind === :scan && e.name === zname, layout.entries)
            i === nothing || _record_density!(density_sites, stmts, :prior, zname, nodes[end];
                owner = layout.entries[i])
            continue
        end
        gap = _scan_shape_gap(sc)
        gap === nothing || throw(ContractValidationError("[generator] " * gap))
        state = only(sc.states)
        step = sc.step[1]
        entry = only(e for e in layout.entries
                     if e.kind === :scan && e.name === state)
        T = entry.size
        scalars = _scan_readable_names(plan, sc)
        m = length(sc.setup)
        terms = Any[]
        for (k, f) in enumerate(sc.setup)
            push!(stmts, :($(_scan_init_name(state, k)) = $state[$k]))
            seed = Symbol(:_ppl_scan_seed_, state, :_, k)
            density = _scan_density!(stmts, f, a -> _scan_translate_seed(a, sc, scalars),
                :($(state)[$k]), seed)
            push!(stmts, :($seed::Float64 = $density))
            push!(terms, seed)
        end
        lags = sort!(collect(_scan_lags([step], [state], sc.loopvar)[state]))
        read_T = _scan_read_length(plan, sc, T)
        inputs = Any[:(view($(state), $(m + 1):$read_T))]     # hcur → do-var _ppl_c1
        dovar = Dict{Int,Symbol}()
        for (i, j) in enumerate(lags)
            stop = read_T isa Int ? read_T - j : :($read_T - $j)
            push!(inputs, :(view($(state), $(m + 1 - j):$stop)))
            dovar[j] = _dovar(i + 1)
        end
        # Substitute the lag reads; the cell reads the recurrence's other
        # scalars (params/assignments) by closing over them.
        push!(inputs, :($(sc.lo):$read_T))
        cellarg(a) = _subst_syms(_subst_scan_lags(a, state, sc.loopvar, dovar),
            Dict(sc.loopvar => _dovar(length(inputs))))
        # History reads (`h[s]` under `for s in 1:(t - 1)`) read the sampled
        # state whole; their bounds are re-checked for hand-built plans.
        history = _scan_has_history(sc)
        for a in _scan_reads(step)
            _history_foreach_read(a, sc.states, sc.loopvar) do _, idx, env
                (idx === sc.loopvar || _history_lag_form(idx, sc.loopvar, env) !== nothing) &&
                    return nothing
                _history_is_earlier(idx, sc.loopvar, sc.lo, env) ||
                    throw(ContractValidationError("$(_scan_where(sc)): " *
                        "`$(state)[$(idx)]` is not a lag or an entry provably " *
                        "before the loop index"))
            end
        end
        caps = Symbol[]
        for a in _scan_reads(step)
            _scan_cell_caps!(caps, cellarg(a); isvalue = n -> n in scalars || n === state)
        end
        sc.loopvar in caps && throw(ContractValidationError(
            "[generator] scan $(state): the recurrence uses the loop index " *
            "`$(sc.loopvar)` directly — not supported in slice 1"))
        for c in caps
            (c in scalars || (history && c === state) || _scan_function_leaf(c) === c) ||
                throw(ContractValidationError("$(_scan_where(sc)): unknown captured value $c"))
        end
        recnode = Symbol(:_ppl_scan_rec_, state)
        recpw = Symbol(:_ppl_scan_pw_, state)
        pre = Expr[]
        cell = _scan_density!(pre, step, cellarg, _dovar(1), recnode)
        append!(stmts, _plate_sum_stmts(recpw, recnode, inputs, Expr[pre..., cell]))
        push!(terms, recnode)
        total = Symbol(:_ppl_scan_, state)
        push!(stmts, :($total::Float64 = $(foldl((a, b) -> :($a + $b), terms))))
        push!(nodes, total)
        if density_sites !== nothing
            # Setup width is authored structure; recurrence length remains a
            # retained plate. Concatenation preserves event order.
            seeds = Any[Symbol(:_ppl_scan_seed_, state, :_, k) for k in 1:m]
            pw = :(vcat([$(seeds...)], $recpw))
            _record_density!(density_sites, stmts, :prior, state, total;
                pointwise = pw, count = T)
        end
    end
    return stmts, nodes
end

# A scalar constrained parameter's bijector `logjac` term is its own value
# named after the parameter (`var"sigma.logjac"`), so the built program reads
# `log_jacobian = var"sigma.logjac" + …` with that term's definition shown,
# not a value named after the sum.
function _log_jacobian_statements(plan::StructuralPlan, layout::LayoutTable;
        density_sites = nothing)
    stmts = Expr[]
    terms = Any[]
    for e in layout.entries
        t = jacobian_term(e)
        t === nothing && continue
        if density_sites !== nothing
            node = Symbol(:_ppl_density_jacobian_, length(density_sites) + 1)
            push!(stmts, :($node::Float64 = $t))
            _record_jacobian!(density_sites, stmts, e, node)
            push!(terms, node)
            continue
        end
        if _bijector_logjac_call(t)
            name = Symbol(e.name, ".logjac")
            push!(stmts, :($name::Float64 = $t))
            t = name
        end
        push!(terms, t)
    end
    # A joint cell latent's cells add its geometry's log-Jacobians
    # (`cell_latent.jl`); its packed array itself is untransformed.
    for site in sort!(collect(keys(plan.cell_geometries)))
        push!(terms, plan.cell_geometries[site].logjac)
        if density_sites !== nothing
            g = plan.cell_geometries[site]
            n = length(_layout_lookup(layout, Dict{Symbol,Any}())(g.shapes))
            _record_density!(density_sites, stmts, :log_jacobian, g.name, g.logjac;
                pointwise = Symbol(g.logjac, :_cells), count = n)
        end
    end
    jac = isempty(terms) ? :(0.0) : foldl((a, b) -> :($a + $b), terms)
    push!(stmts, :(log_jacobian::Float64 = $jac))
    return stmts
end

_bijector_logjac_call(t) = t isa Expr && t.head === :call && !isempty(t.args) &&
    t.args[1] isa Expr && t.args[1].head === :. &&
    t.args[1].args[2] == QuoteNode(:logjac)
