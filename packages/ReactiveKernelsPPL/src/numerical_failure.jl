# Whether a prepared program can throw a `ReactiveKernels.NumericalFailure`.
#
# A `SamplerQuery` answers `-Inf` (gradient `NaN`) where its program throws a
# `NumericalFailure`, and to catch one Julia enters an exception handler on
# every call: 2-8 ns on small models, as much as some whole densities.
# Julia's own exception inference cannot rule the failure out, since it answers
# `Any` for every prepared density and gradient. So `prepare_sampler` decides
# from what the prepared program can call, and a query whose program cannot
# fail enters no handler (`_InfallibleSampler`).
#
# Only code that can see `ReactiveKernels` can construct a `NumericalFailure`.
# Within ReactiveKernels, ReactiveKernelsPPL and ReactiveKernelsDistributionKernels,
# only the ODE solves throw one (`ODESolveFailure`, from RK's ODE extensions,
# reached through the entries in `_ODE_FUNCTIONS`); `test_sampler_direct_calls`
# pins that. Any other package that depends on RK, such as the caller's model
# module (a helper function, a caller-owned law `LogDensity.(f, …)`), may
# throw one. A package that does not depend on RK, Base included, could only
# pass one on from a function value the program hands it, and every such value
# is part of what is checked here. (A method added to a package's function for
# a package's types, type piracy, is outside this argument.)
#
# So a program cannot fail numerically when every module, function and type it
# references or holds belongs to one of `_numerical_failure_free_roots()` and
# no function is an ODE entry. The check walks what runs: a prepared kernel's
# compiled body (the `RuntimeGeneratedFunction`'s expression, whose bare names
# and `A.b` paths it resolves in the function's module), its operation table
# and its bound constants, into embedded kernels, closures' captured values and
# the fields of every other value, and the methods of what the build defined
# for the model (`_generated_scope`). Anything it does not recognize keeps the
# handler.

# Root modules whose code throws no `NumericalFailure` of its own: Base and
# Core, the standard libraries and packages these three packages use, none of
# which depends on ReactiveKernels, and the three packages themselves and their
# loaded extensions (the ODE entries and extensions aside). An extension is its
# own root module; Julia names it `uuid5(package uuid, extension name)`.
function _numerical_failure_free_roots()
    roots = Base.IdSet{Module}()
    for m in (Core, Base, ReactiveKernels, @__MODULE__,
              parentmodule(DistributionKernelSources),
              ReactiveKernels.LinearAlgebra, ReactiveKernels.Random,
              ReactiveKernels.LogExpFunctions, ReactiveKernels.RuntimeGeneratedFunctions,
              ReactiveKernels.OutputSignatures, ReactiveKernels.Random123,
              ReactiveKernels.DifferentiationInterface, ReactiveKernels.EnzymeCore,
              ReactiveKernels.DiffRules, ReactiveKernels.SLEEFPirates,
              parentmodule(ReactiveKernels.inverse), SpecialFunctions, DataAPI,
              MutatingFunctions, parentmodule(mean), parentmodule(sparsevec))
        push!(roots, Base.moduleroot(m))
    end
    isdefined(LogExpFunctions, :IrrationalConstants) &&
        push!(roots, Base.moduleroot(LogExpFunctions.IrrationalConstants))
    packages = map(p -> Base.PkgId(p).uuid,
                   (ReactiveKernels, @__MODULE__, parentmodule(DistributionKernelSources)))
    for m in Base.loaded_modules_array()
        nameof(m) in _ODE_EXTENSIONS && continue
        uuid = Base.PkgId(m).uuid
        uuid === nothing && continue
        any(p -> Base.uuid5(p, String(nameof(m))) == uuid, packages) && push!(roots, m)
    end
    return roots
end
# ReactiveKernels' ODE entries and the adapter behind them (`native_ode.jl`):
# their methods, in RK's ODE extensions, throw `ODESolveFailure`.
const _ODE_FUNCTIONS = (ReactiveKernels.rk_ode_bdf_tol, ReactiveKernels.rk_ode_rk45_tol,
    ReactiveKernels._native_ode_tol, ReactiveKernels._native_ode_steps_to_outputs,
    ReactiveKernels._native_ode_controller)
const _ODE_NAMES = map(nameof, _ODE_FUNCTIONS)
const _ODE_TYPES = map(typeof, _ODE_FUNCTIONS)
# The extensions that define their methods.
const _ODE_EXTENSIONS = (:ReactiveKernelsSciMLODEExt, :ReactiveKernelsBDFExt,
                         :ReactiveKernelsLowOrderRKExt)

# The check only spares a handler: if reading a program fails, the query keeps
# it, as before the check existed, and the failure is reported once. An
# interrupt is the caller's, not a failure to read.
"""
    _numerical_failure_possible(kernels...) -> Bool

Whether calling any of the prepared `kernels` (or differentiating it) may
throw a `ReactiveKernels.NumericalFailure`: `false` only when the check above
finds nothing that could. `_numerical_failure_witness` names the first thing
it found.
"""
function _numerical_failure_possible(@nospecialize(kernels...))
    witness = try
        _numerical_failure_witness(kernels...)
    catch err
        err isa InterruptException && rethrow()
        @warn "ReactiveKernelsPPL could not read a prepared program to rule out a \
               `ReactiveKernels.NumericalFailure`; its query keeps the exception handler" exception = (err, catch_backtrace()) maxlog = 1
        return true
    end
    return witness !== nothing
end

# In the latest world: a build defines the closures and globals its program
# reads just before it is prepared, often within the caller's own function.
_numerical_failure_witness(@nospecialize(kernels...)) =
    Base.invokelatest(_latest_failure_witness, kernels...)

# A program's values have types as large as the program, so the scan
# specializes on none of them: it reads fields through builtins
# (`_failure_free_fields`) and takes every value, kernels included, as
# `@nospecialize`. Otherwise it compiles a method instance for nearly every
# value it reads, which took minutes for a large program (todo `0yrjjhn`).
function _latest_failure_witness(@nospecialize(kernels...))
    scan = _FailureScan(_current_failure_free_roots())
    _failure_free_fields(scan, kernels) && return nothing
    return something(scan.witness[])
end

struct _FailureScan
    roots::Base.IdSet{Module}
    seen::Base.IdSet{Any}
    witness::Base.RefValue{Any}
    # Whether the scan read a mutable value, whose contents can change in the
    # same world: its answer is not kept (`_cached_part`).
    volatile::Base.RefValue{Bool}
end
_FailureScan(roots, seen, witness) = _FailureScan(roots, seen, witness, Ref(false))
_FailureScan(roots) = _FailureScan(roots, Base.IdSet{Any}(), Ref{Any}(nothing))

# What the check reads changes only with the world: the modules loaded, the
# methods defined, the constant bindings (an RGF's expression never changes) —
# except the contents of a mutable value, such as a constant `Vector{Any}` of
# functions. So the roots are computed once per world, and so is each compiled
# body's and each generated function's answer (`_cached_part`) whose reading
# met no mutable value. A world that moves without changing any of these (a
# method defined elsewhere) only reads them again.
const _WORLD_ANSWERS_LOCK = ReentrantLock()
const _ROOTS_BY_WORLD = Ref{Union{Nothing,Tuple{UInt,Base.IdSet{Module}}}}(nothing)

function _current_failure_free_roots()
    world = Base.get_world_counter()
    lock(_WORLD_ANSWERS_LOCK) do
        cached = _ROOTS_BY_WORLD[]
        cached !== nothing && first(cached) == world && return last(cached)
        roots = _numerical_failure_free_roots()
        _ROOTS_BY_WORLD[] = (world, roots)
        roots
    end
end

# Type => (world, roots, witness): `nothing`, or `Some` of what keeps the handler.
const _BODY_ANSWERS = IdDict{Any,Tuple{UInt,Base.IdSet{Module},Any}}()
const _METHOD_ANSWERS = IdDict{Any,Tuple{UInt,Base.IdSet{Module},Any}}()

# `read(scan)` checks one part (`key`) in a scan of its own; the answer is kept
# for this world and these roots unless the reading met a mutable value.
function _cached_part(read, scan::_FailureScan, answers::IdDict, @nospecialize(key))
    world = Base.get_world_counter()
    cached = lock(() -> get(answers, key, nothing), _WORLD_ANSWERS_LOCK)
    witness = if cached !== nothing && cached[1] == world && cached[2] === scan.roots
        cached[3]
    else
        own = _FailureScan(scan.roots)
        found = read(own) ? nothing :
            own.witness[] === nothing ? Some{Any}(key) : own.witness[]
        if own.volatile[]
            scan.volatile[] = true
        else
            lock(() -> answers[key] = (world, scan.roots, found), _WORLD_ANSWERS_LOCK)
        end
        found
    end
    witness === nothing && return true
    return _rejects(scan, something(witness))
end

# Record what keeps the handler: the first module, type or function found.
_rejects(scan::_FailureScan, @nospecialize(x)) =
    (scan.witness[] === nothing && (scan.witness[] = Some{Any}(x)); false)

_failure_free_module(scan::_FailureScan, m::Module) = Base.moduleroot(m) in scan.roots

function _failure_free_type(scan::_FailureScan, @nospecialize(T))
    T === Union{} && return true
    T isa TypeVar && return _failure_free_type(scan, T.lb) && _failure_free_type(scan, T.ub)
    T isa UnionAll && return _failure_free_type(scan, T.var) && _failure_free_type(scan, T.body)
    T isa Union && return _failure_free_type(scan, T.a) && _failure_free_type(scan, T.b)
    T isa DataType || return _rejects(scan, T)
    _failure_free_module(scan, T.name.module) || return _rejects(scan, T)
    # An ODE entry, also where it travels as a type (a singleton in a tuple).
    any(F -> T === F, _ODE_TYPES) && return _rejects(scan, T)
    _generated_scope(T.name.module) && !_failure_free_methods(scan, T) && return false
    T <: _CompiledBody && return _failure_free_compiled_body(scan, T)
    return all(p -> _failure_free_parameter(scan, p), T.parameters)
end

# A type parameter: a type, or a value a type can carry (symbols, numbers,
# tuples of them, a function's singleton instance).
_failure_free_parameter(scan::_FailureScan, @nospecialize(p)) =
    p isa Type || p isa TypeVar ? _failure_free_type(scan, p) : _failure_free(scan, p)

const _CompiledBody = ReactiveKernels.RuntimeGeneratedFunctions.RuntimeGeneratedFunction

# A compiled body's type names its expression (by `id`, in the cache of the
# cache tag's module) and the module its names resolve in (the context tag's,
# whose `generated_callfunc` method splices the expression in). The two tags
# mark modules and run nothing; the expression is what runs. RK compiles a body
# in its own module, except while a package image that prepares models
# precompiles: then the image's package holds the body, with every global
# qualified (RK's `_compile`). Such a body keeps the handler only if its
# expression calls something of the caller's. Read from the type, so a body
# counts wherever its type travels.
function _failure_free_compiled_body(scan::_FailureScan, T::DataType)
    T in scan.seen && return true
    push!(scan.seen, T)
    # Every preparation of a shared build holds the same compiled bodies.
    return _cached_part(own -> _read_compiled_body(own, T), scan, _BODY_ANSWERS, T)
end

function _read_compiled_body(scan::_FailureScan, T::DataType)
    argnames, cache_tag, context_tag, id, B = T.parameters
    _failure_free_parameter(scan, argnames) && _failure_free_parameter(scan, id) &&
        _failure_free_parameter(scan, B) || return false
    cache_tag isa DataType && context_tag isa DataType && argnames isa Tuple ||
        return _rejects(scan, T)
    body = ReactiveKernels.RuntimeGeneratedFunctions._lookup_body(cache_tag, id)
    body === nothing && return _rejects(scan, T)
    return _failure_free_body(scan, parentmodule(context_tag),
        Expr(:->, Expr(:tuple, argnames...), body))
end

# Values whose own type says everything about them.
_failure_free(scan::_FailureScan, ::Union{Nothing,Missing,Char,String,LineNumberNode}) = true
_failure_free(scan::_FailureScan, @nospecialize(x::Number)) =
    isbits(x) ? _failure_free_type(scan, typeof(x)) : _rejects(scan, x)
_failure_free(scan::_FailureScan, x::Symbol) = !(x in _ODE_NAMES) || _rejects(scan, x)
_failure_free(scan::_FailureScan, x::Module) = _failure_free_module(scan, x) || _rejects(scan, x)
_failure_free(scan::_FailureScan, x::Type) = _failure_free_type(scan, x)
_failure_free(scan::_FailureScan, x::TypeVar) = _failure_free_type(scan, x)
_failure_free(scan::_FailureScan, x::QuoteNode) = _failure_free(scan, x.value)
_failure_free(scan::_FailureScan, x::Expr) = all(a -> _failure_free(scan, a), x.args)

# A global the compiled body reads, in any module: what runs is the function or
# other value bound there, checked as such. RKPPL resolves names the model
# writes in the model's module (`Main.:(:)` for `2:H`), where they are often
# bindings of Base's functions. A binding that can change, or is not defined
# yet, may later hold anything.
function _failure_free(scan::_FailureScan, x::GlobalRef)
    !(x.name in _ODE_NAMES) && isdefined(x.mod, x.name) && isconst(x.mod, x.name) ||
        return _rejects(scan, x)
    return _failure_free(scan, getglobal(x.mod, x.name))
end

# A prepared kernel runs its compiled body over its constants and operation
# table (and a non-allocating one over its buffers); its plan and lowering are
# provenance.
_failure_free(scan::_FailureScan, @nospecialize(k::ReactiveKernels.PreparedKernel)) =
    _failure_free_value(scan, k, (k.f, k.constants, k.callables))
_failure_free(scan::_FailureScan, @nospecialize(k::ReactiveKernels.NonAllocatingKernel)) =
    _failure_free_value(scan, k, (k.f, k.constants, k.callables, k.caches, k.cache_apply))

# A compiled body keeps its expression in RuntimeGeneratedFunctions' cache, not
# in a field: its type check reads it (`_failure_free_compiled_body`).
_failure_free(scan::_FailureScan, @nospecialize(f::_CompiledBody)) =
    _failure_free_type(scan, typeof(f))

function _failure_free_body(scan::_FailureScan, context::Module, @nospecialize(x))
    x isa Symbol && return _failure_free(scan, x) &&
        (!isdefined(context, x) || _failure_free(scan, GlobalRef(context, x)))
    x isa Expr || return _failure_free(scan, x)
    # `A.b` with `A` a module reads a global of `A`.
    if x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode &&
       x.args[2].value isa Symbol
        m = _body_module(context, x.args[1])
        m === nothing || return _failure_free(scan, GlobalRef(m, x.args[2].value))
    end
    return all(a -> _failure_free_body(scan, context, a), x.args)
end

# The build evaluates a model's own code (its recipe closures and generator
# folds) in `PPLGeneratedModels`, not in the package: a function or closure
# defined there can call whatever the model names, so the code of its methods
# is read as well. The build defines only such callables there.
_generated_scope(m::Module) =
    m === PPLGeneratedModels || (p = parentmodule(m); p !== m && _generated_scope(p))

function _failure_free_methods(scan::_FailureScan, @nospecialize(T::DataType))
    T in scan.seen && return true
    push!(scan.seen, T)
    # Every preparation of a shared build holds the same model functions.
    return _cached_part(own -> _read_methods(own, T), scan, _METHOD_ANSWERS, T)
end

function _read_methods(scan::_FailureScan, @nospecialize(T::DataType))
    matches = Base._methods_by_ftype(Tuple{T,Vararg{Any}}, -1, Base.get_world_counter())
    matches isa Vector || return _rejects(scan, T)
    return all(match -> _failure_free_method(scan, match.method), matches)
end

function _failure_free_method(scan::_FailureScan, m::Method)
    m in scan.seen && return true
    push!(scan.seen, m)
    # Code a generator writes per call, or that has no source, is not read.
    Base.hasgenerator(m) && return _rejects(scan, m)
    isdefined(m, :source) && m.source !== nothing || return _rejects(scan, m)
    return all(s -> _failure_free_body(scan, m.module, s), Base.uncompressed_ast(m).code)
end

# The module a body expression names, if it names one through constant bindings.
function _body_module(context::Module, @nospecialize(x))
    x isa Module && return x
    ref = x isa Symbol ? GlobalRef(context, x) : x isa GlobalRef ? x :
        x isa Expr && x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode &&
        x.args[2].value isa Symbol ?
            (m = _body_module(context, x.args[1]); m === nothing ? nothing : GlobalRef(m, x.args[2].value)) :
        nothing
    ref === nothing && return nothing
    isdefined(ref.mod, ref.name) && isconst(ref.mod, ref.name) || return nothing
    value = getglobal(ref.mod, ref.name)
    return value isa Module ? value : nothing
end

_failure_free(scan::_FailureScan, @nospecialize(x)) = _failure_free_value(scan, x, x)

# `parts`: `x` itself (every field), or a tuple of the fields that run.
function _failure_free_value(scan::_FailureScan, @nospecialize(x), @nospecialize(parts))
    _failure_free_type(scan, typeof(x)) || return false
    isbits(x) && !_reaches_body(typeof(x)) && return true
    ismutable(x) && (scan.volatile[] = true)
    x in scan.seen && return true
    push!(scan.seen, x)
    _stores_elements(x) && return _failure_free_elements(scan, x)
    return _failure_free_fields(scan, parts)
end

# Every defined field of `x`, through builtins: `all` over a tuple specializes
# on the tuple's type.
function _failure_free_fields(scan::_FailureScan, @nospecialize(x))
    for i in 1:nfields(x)
        isdefined(x, i) && !_failure_free(scan, getfield(x, i)) && return false
    end
    return true
end

# A bits value's type says everything about it, except a compiled body it
# holds: a `RuntimeGeneratedFunction` is bits, and its type carries only the
# body's id.
_reaches_body(@nospecialize(T)) =
    T <: _CompiledBody ||
    T isa DataType && !isprimitivetype(T) && any(_reaches_body, fieldtypes(T))

# An array's (or memory's) elements are not fields.
@static if isdefined(Core, :GenericMemory)
    _stores_elements(@nospecialize(x)) = x isa Union{Array,Core.GenericMemory}
    _element_store(@nospecialize(T)) = T <: Union{Array,Core.GenericMemory}
else
    _stores_elements(@nospecialize(x)) = x isa Array
    _element_store(@nospecialize(T)) = T <: Array
end
# Elements whose type says everything about them, so that none is read: bits
# values that hold no compiled body, and arrays of such elements, such as a
# non-allocating kernel's per-cell buffers (one `Vector{Float64}` per cell). A
# concrete element type is every element's own type, which the array's type
# check has already read. Reading 2048 such cells one by one made the check of
# a non-allocating program about 3 ms dearer than that of its ordinary program,
# which holds none.
_plain_elements(@nospecialize(T)) =
    isbitstype(T) ? !_reaches_body(T) :
    isconcretetype(T) && _element_store(T) && _plain_elements(eltype(T))
_failure_free_elements(scan::_FailureScan, @nospecialize(x)) =
    _plain_elements(eltype(x)) ||
    all(i -> !isassigned(x, i) || _failure_free(scan, x[i]), eachindex(x))
