# Core graph identities: Value, Recipe, Graph.
#
# These objects are *compile/planning-time metadata only*. None of them are
# consulted inside a prepared kernel (see codegen.jl); the hot path sees only
# ordinary Julia values.

# What stores elements that its fields do not name. A walk over the objects that
# a value holds reads these by index. Since Julia 1.11 a dictionary or a set
# keeps its entries in a `Memory`, not in an `Array`.
const _ElementStorage = @static isdefined(Core, :GenericMemory) ?
    Union{Array,Core.GenericMemory} : Array

# Names, and what Julia keeps about code. A walk over the objects that a value holds
# stops here: none of these stores an array of a call. From Julia 1.12 on, the binding
# of a global lists the compiled code that reads it. That leads into the tables of the
# compiler, where a field can hold what is no Julia object, and a walk that reads it
# crashes. A `GlobalRef`, as in the source of a program, stands for the value of the
# global: a walk goes on there, and not through the binding.
const _CodeObject = Union{Module,Type,Symbol,String,Method,Core.MethodInstance,
                          Core.CodeInstance,Core.MethodTable,Core.TypeName,Core.Binding}

# Every `Value` has an identity independent of its name or of any particular
# graph. Identity must not depend solely on the name (gist §5), so two values
# may share a name yet remain distinct.
#
# Identities also cross process boundaries: a package image keeps the values its
# kernels were authored with, and the process that loads it makes values of its
# own. An identity is therefore the namespace that allocated it plus a number
# within that namespace. Each process allocates in a namespace of its own
# (`__init__`), so values from different package images and from the loading
# process never coincide, and a value one image refers to from another keeps its
# identity: loading preserves which namespace object it belongs to.
"""
    ValueNamespace

An allocator of `Value` identities. Identities from different namespaces are
distinct; a namespace is compared by object identity.
"""
mutable struct ValueNamespace
    # Identities allocated so far. Atomic because graphs may be built from
    # concurrent tasks, all allocating in this process's namespace.
    @atomic count::Int
    # The hash and order of identities. A namespace's address differs in every
    # process that loads it from a package image; this key travels with it.
    key::UInt
end
ValueNamespace(key::UInt) = ValueNamespace(0, key)
# A namespace is an identity, not data: a deep copy of a graph or a table keyed
# by value identities refers to the same values, so it keeps the namespace.
Base.deepcopy_internal(namespace::ValueNamespace, ::IdDict) = namespace

"""
    ValueId

The identity of a `Value`: the namespace that allocated it and its number there.
"""
struct ValueId
    namespace::ValueNamespace
    number::Int
end
Base.:(==)(a::ValueId, b::ValueId) =
    a.namespace === b.namespace && a.number == b.number
Base.hash(id::ValueId, h::UInt) = hash(id.number, hash(id.namespace.key, h))
# Allocation order within a namespace; namespaces in the order of their keys.
Base.isless(a::ValueId, b::ValueId) = a.namespace === b.namespace ?
    isless(a.number, b.number) : isless(a.namespace.key, b.namespace.key)
Base.show(io::IO, id::ValueId) =
    print(io, "ValueId(", id.number, "@", string(id.namespace.key; base = 16), ")")

# An identity as one `Int`, for the stateful kernel factory: its plan keys are
# type parameters, which a `ValueId` (it refers to its mutable namespace) cannot
# be. The number is the same in every process. It is not an identity by
# itself, so a graph whose identities would share one is refused
# (`_check_canon_ints`) rather than having two values merged.
function _canon_int(id::ValueId)
    n = reinterpret(Int, hash(id.number, id.namespace.key))
    n == 0 ? 1 : n
end
function _check_canon_ints(g)
    length(Set(_canon_int(id) for id in keys(g.values))) == length(g.values) ||
        throw(ArgumentError("two values of one graph share a kernel-factory " *
                            "identity number; rebuild the graph"))
    g
end

# The namespace of this package's own image. A process that loads it replaces
# it with one of its own (`__init__`).
const _VALUE_NAMESPACE = Ref(ValueNamespace(rand(RandomDevice(), UInt)))
function _next_value_id()
    namespace = _VALUE_NAMESPACE[]
    ValueId(namespace, @atomic namespace.count += 1)
end

# A `gensym` that no package image already holds. `gensym` counts from the
# start again in every process, while an image keeps the names its own process
# drew, so a name drawn at run time could be one an image binds, or a token its
# graphs carry (snag `traceable-signat-1db73ef2`). The key of this process's
# value namespace tells the processes apart, as it does for value identities:
# the image's own in a process that generates one, zero in one that loads them.
_image_gensym(base::Symbol) = gensym(Symbol(base, '#', _VALUE_NAMESPACE[].key))

function __init__()
    # A process that loads package images keeps a fixed key, so the order of
    # its own values relative to imported ones is the same in every session; a
    # process that generates an image gives that image a key of its own.
    generating = ccall(:jl_generating_output, Cint, ()) != 0
    _VALUE_NAMESPACE[] = ValueNamespace(generating ? rand(RandomDevice(), UInt) : zero(UInt))
    # The module generations an image generated (`_module_generation`) name
    # that process's module objects.
    _empty_entries!(_MODULE_GENERATIONS)
    # The clean value walks an image recorded name its process's programs and worlds
    # (`_CLEAN_VALUE_WALKS`).
    @lock _CLEAN_VALUE_WALKS_LOCK empty!(_CLEAN_VALUE_WALKS)
    # The inference identities of source bodies (`_source_body_token`).
    _empty_entries!(_SOURCE_BODY_TOKENS)
    # Programs that package images compiled (`compile`): those already loaded,
    # which in a system image are all the image holds, and those loaded later.
    _register_loaded_image_programs()
    push!(Base.package_callbacks, _register_image_programs)
    # This process measures its own vector width (shared_softplus.jl) and asks
    # its own compiler which calls stay vector code (vector_cells.jl).
    _VECTOR_DOUBLES[] = 0
    _VECTOR_FOLDS[] = 0
    @lock _VECTOR_COMPILED_LOCK empty!(_VECTOR_COMPILED)
    # This process reads its own project's type-stability preferences.
    foreach(_clear_preference!, _TYPE_STABILITY_PREFERENCES)
    # and its own `simplify` and `bound_statistics` preferences
    # (`simplify_setting.jl`).
    foreach(setting -> _clear_preference!(setting.preference), _PREPARATION_SETTINGS)
    # and its own `plate_reverse` preference (`plate_reverse.jl`).
    _clear_preference!(_PLATE_REVERSE_PREFERENCE)
    Base.Experimental.register_error_hint(_declared_view_hint, MethodError)
    # What a generator that is first to ask for one of them gets (`_load_preference`).
    _LOADED_PREFERENCES[] = Base.get_preferences(_PREFERENCE_UUID)
    nothing
end

# `role` says what the type does to the value: `:input` checks it, `:local` converts it, and
# `:assigned` converts what a recipe with a type gives to an input (`_kernel_typed_output!`).
struct _AuthoredDeclaration
    type::Type
    role::Symbol
end
_converts(d::_AuthoredDeclaration) = d.role === :local || d.role === :assigned
_converts(::Nothing) = false
_input_assignment(v) = v.declaration !== nothing && v.declaration.role === :assigned

"""
    Value{T}

A stable graph identity for a runtime value of Julia type `T`. `id` is the
identity (a `ValueId`, unique across processes and package images); `name`
exists only for diagnostics and for generated-code readability. Values are
immutable and cheap to hash/compare.
"""
struct Value{T}
    id::ValueId
    name::Symbol
    # Source declarations and inferred type metadata have different semantics.
    # In particular an inferred `T` never authorizes a conversion or rejection.
    declaration::Union{Nothing,_AuthoredDeclaration}
end
Value{T}(id::ValueId, name::Symbol) where {T} = Value{T}(id, name, nothing)

Value(name::Symbol, ::Type{T}) where {T} = Value{T}(_next_value_id(), name)

"""
    value(name, T)

Construct a standalone `Value{T}` with a fresh global identity. Use `value!` to
also register it into a graph.
"""
value(name::Symbol, ::Type{T}) where {T} = Value(name, T)

"The Julia type metadata of a graph value; source contracts are stored separately."
valtype(::Value{T}) where {T} = T

Base.:(==)(a::Value, b::Value) = a.id == b.id
Base.hash(v::Value, h::UInt) = hash(v.id, hash(:ReactiveKernelsValue, h))
# The name as Julia source writes it: a generated or scoped one is `var"…"`.
Base.show(io::IO, v::Value{T}) where {T} =
    (Base.show_unquoted(io, v.name); print(io, "::", T))

# The boundary of a kernel, as each kernel type's `show` writes it:
# `x, var"lp.scale" -> lp`, or `() -> lp` without inputs. A program can hold a
# kernel, so what `show` prints for one parses.
function _show_boundary(io::IO, have, want)
    source(names) = join((sprint(Base.show_unquoted, name) for name in names), ", ")
    print(io, isempty(have) ? "()" : source(have), " -> ", source(want))
end

struct _NoKernelSource end
const _NO_KERNEL_SOURCE = _NoKernelSource()

# A source-visible domain check. Backends retain this check at execution
# time; its predicate is nondifferentiable, and the exception is static
# diagnostic data rather than an active mathematical operand.
@inline function _runtime_check(valid, error::Exception)
    valid || throw(error)
    nothing
end

struct _RuntimeCheckCallback{E}
    error::E
end
(check::_RuntimeCheckCallback)(valid) = _runtime_check(valid, check.error)

"""
    Recipe

A pure computation mapping input graph values to one or more output graph
values via `op`. RK does not inspect `op` to prove purity: registering an
ordinary recipe asserts this contract. One departure is seen and repaired: a
native program gives an `op` that writes into an input a copy of it, where the
write is in a recorded source or behind a name that ends in `!`. Set `effectful=true` when the operation
is known not to satisfy it; effectful operations are rejected by the stateless
planner and therefore cannot enter a prepared kernel or plate. `cost` is a
deterministic planning hint (not measured runtime). `cse_key`, when
non-`nothing`, opts the operation into structural CSE (gist §8).
`source` is optional authored-RHS metadata for cold-path readable rendering; it
is kept on the planning recipe rather than the executable operation so it never
enters prepared hot-state tuples. [`recipe_kind`](@ref) classifies a recipe as an
authored plate, an authored scan or an ordinary recipe.

`inputs` and `outputs` (tuples of [`Value`](@ref)s in call order) and `op` are
part of the interface, and so are `name` and `id` of a `Value`. What `op` is for
an authored recipe is internal; it can be called with the values of `inputs`.
"""
struct Recipe
    id::Int
    inputs::Tuple{Vararg{Value}}
    outputs::Tuple{Vararg{Value}}
    op::Any
    cost::Float64
    cse_key::Any
    effectful::Bool
    source::Any
end
Recipe(id, inputs, outputs, op, cost, cse_key, effectful) =
    Recipe(id, inputs, outputs, op, cost, cse_key, effectful, _NO_KERNEL_SOURCE)

"""
    _TypeOperation{T}

A type used as a recipe's operation, such as the bare constructor call
`y = SVector{2,Float64}(a, b)` in a `@kernel` or `add!(g, x => y, Float64)`.
Calling it calls `T` with the same arguments. Every type has the one Julia
type `DataType` (or `UnionAll`), so a type stored in an operation table leaves
its identity to the runtime value: a call through it, and every result type
derived from it, is uninferred, and the generated body falls back to dynamic
dispatch. Native Enzyme reverse then fails static activity analysis on the
boxed arguments. As a singleton the type travels in the operation's own type.
Recipe registration (`_add_recipe!`) applies it, so every operation table and
type query sees it.
"""
struct _TypeOperation{T} end
@inline (::_TypeOperation{T})(args...) where {T} = T(args...)
_type_operation_type(::_TypeOperation{T}) where {T} = T

"""
    _KernelSourceOp{F,IG,CI}

An immutable wrapper marking a recipe operation SYNTHESIZED from captured `@kernel` source as
COMPILER-OWNED provenance (RK 07:21). Authoring wraps ONLY the anonymous-closure path of
`_kernel_operation` in this; a bare exact identity (`cholesky`/`+`/…) stays raw and is identity/domain
validated (`_kernel_source_op_callee` lists the Base callees that stay wrapped). `token` is a
definition-unique gensym baked in at graph build — NOT a security boundary (an internal
constructor cannot prevent deliberate internal misuse); it is trusted only because the
supported authoring path is the ONLY thing that wraps a closure, so an arbitrary public Graph closure is
never auto-wrapped. The token and the form are values, not type parameters (RK 0.1.27): the
operation's type is its source's, so every build of one program shares one executable type
and a prepared kernel holds the plan's operations themselves, with no execution copy.
`form` (RK 07:24)
distinguishes a `:portcall` — a call THROUGH A PORT, `callable(args…)`, whose first input is the callable
source and the rest are ordered args — from a general `:fused` expression, so a prepared handle can
self-derive the DESTINATION contract (a port-call with one owned buffer + one owned scalar output →
`f(dest, args…)::scalar`) from source SHAPE + typed slot roles, never from a name/Recipe id/inspection.
`f` is the source record (`_KernelSource`) or the metadata around one (`_KernelBranch`,
`_KernelSplit`, `_KernelReduction`); `mod` the module the source's names resolve in
(`nothing` for an operation built without one). A prepared kernel's callables table holds
`f`, never this wrapper: the record is executable state, the wrapper is provenance.
`source` retains a recipe's source when composition embeds its operation inside
another source body. Translators recover that body's embedded originals from it;
execution copies discard it along with the other build provenance.
`IG` holds the captured source's throw-stripped twin, selected only by an
explicit `on_error = :ignore` preparation; older internal fixtures use `nothing`.
`CI` retains the callable and lowering mode of an exact positional call through
a constant binding, when present. Composition can share these calls without
equating separately authored fused expressions or changing their definition tokens.
The call forwards INLINE. A RAW anonymous closure inserted into a Graph carries no wrapper and is
rejected as opaque when captured into a prepared handle.
"""
struct _KernelSourceOp{F,IG,CI}
    token::Symbol
    form::Symbol
    f::F
    ignored_throws::IG
    call_identity::CI
    mod::Any
    source::Any
end

# Every authored recipe creates source operations of new concrete types, and
# a constructor call compiles once per concrete type. Graph assembly only stores
# the operation, so build it from its parameters without specializing. The
# prepared kernel still sees the exact concrete operation type.
Base.@nospecializeinfer function _KernelSourceOp(
        @nospecialize(token::Val), @nospecialize(form::Val),
        @nospecialize(f),
        @nospecialize(ignored_throws = nothing), @nospecialize(call_identity = nothing),
        @nospecialize(mod = nothing), @nospecialize(source = _NO_KERNEL_SOURCE))
    T = _KernelSourceOp{typeof(f), typeof(ignored_throws), typeof(call_identity)}
    _kernel_new_instance(T, (_val_parameter(token)::Symbol, _val_parameter(form)::Symbol,
                             f, ignored_throws, call_identity, mod, source))::_KernelSourceOp
end

Base.@nospecializeinfer _val_parameter(@nospecialize(value::Val)) =
    (typeof(value)::DataType).parameters[1]

# Allocate an instance of a concrete struct type from field values of exactly
# the field types, as its default inner constructor would, without compiling
# that constructor for `T`. `jl_new_structv` is the runtime's own struct
# allocator (also used by the Serialization stdlib); it type-checks each field.
Base.@nospecializeinfer function _kernel_new_instance(@nospecialize(T::DataType),
                                                     @nospecialize(fields::Tuple))
    values = Any[fields...]
    ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, values, length(values))
end

# A module binding can be shadowed by a lexical callable captured in the
# execution body. Its value at construction need not identify later calls,
# especially when Julia retains a reassigned local in a shared Core.Box.
# The runtime callable must also match the binding resolved by lowering,
# which can have replaced the call and removed its lexical capture entirely.
Base.@nospecializeinfer function _KernelSourceOp(
        @nospecialize(token::Val), @nospecialize(form::Val), @nospecialize(f),
        @nospecialize(ignored_throws), @nospecialize(call_identity),
        @nospecialize(capture_name), @nospecialize(resolved_callable), @nospecialize(mod))
    if call_identity !== nothing &&
       (first(call_identity) !== resolved_callable ||
        (capture_name !== nothing &&
         capture_name in _source_capture_names(f)))
        call_identity = nothing
    end
    _KernelSourceOp(token, form, f, ignored_throws, call_identity, mod)
end

# A generated function that a package image compiles. Its cache-owning method may
# not yet be visible to a caller during consumer precompilation. Define the type
# before the source-call generator: its definition world must see this binding
# even when RK loads from source.
struct _PrecompileWarmFunction{F} <: Function
    f::F
end

# An authored source's executable record (RK 0.1.27, stage 3 of the
# operation-table migration): what runs, as data. `captures` are the values
# the source closed over (a `NamedTuple`, empty when none). `companion` is the
# source compiled as a runtime-generated function over `(captures, params...)`,
# callable from any later world without a method query; its type carries the
# canonical source's id and the authored parameter names, so every build of
# one program shares it and the compiled code behind it, and the names are
# read from the type. `native` is the closure Julia itself lowered, kept only
# for a source Julia must own (a local function, a generator or
# comprehension, an exception scope, a shared `Core.Box` cell): such a record
# has no companion and calls the closure, with a latest-world fallback where
# its method is not yet visible.
#
# The record holds executable state only: no token, parameter-name or module
# value. The token and the module live on the recipe's operation
# (`_KernelSourceOp`), which the plan and `lowered_recipes` keep; the
# parameter names are read from the companion's type (its argument names
# after the captures environment, a gensym among them in `_canonical_locals`'
# spelling, so two builds of one source have one type). The callables table
# of a prepared kernel holds the record, so a capture-free table is free of
# heap references that Enzyme would otherwise have to prove read-only
# (b259aa13f: such fields cost the Imperial COVID model's gradients 446 → 762
# allocations per call and 5 → 25 minutes of compile time).
struct _KernelSource{C,R,N} <: Function
    captures::C
    companion::R
    native::N
end

# One instance for every source type (`@nospecialize`, `getfield`): lowering
# reads these for every recipe of a program.
Base.@nospecializeinfer _source_record(@nospecialize(f)) = nothing
Base.@nospecializeinfer _source_record(@nospecialize(f::_KernelSource)) = f
Base.@nospecializeinfer _source_captures(@nospecialize(f::_KernelSource)) = getfield(f, :captures)
# The native closure of a source Julia owns, else `nothing`. A source built without Julia's
# lowering that reads shared cells has another record here (`_shared_variable_source`).
Base.@nospecializeinfer _source_native(@nospecialize(f::_KernelSource)) = getfield(f, :native)
# The source's parameter names when it takes `n`, else `nothing`: the
# companion's argument names after its captures environment (its type; a
# gensym parameter in `_canonical_locals`' spelling, `##name#k`), or the
# native closure's method. `_spelled_parameter_name` maps a name to the
# spelling of the recipe's source.
Base.@nospecializeinfer function _source_params(@nospecialize(f::_KernelSource), n)
    native = getfield(f, :native)
    native isa _KernelSource && return _source_params(native, n)
    native === nothing || return _closure_parameter_names(native, n)
    companion = _native_generated_function(getfield(f, :companion))
    names = (typeof(companion)::DataType).parameters[1]
    names isa Tuple && length(names) == n + 1 || return nothing
    Symbol[names[2:end]...]
end
# The captured names of the source behind `f` (a record, or metadata whose
# call is one); none for any other callable.
Base.@nospecializeinfer function _source_capture_names(@nospecialize(f))
    record = _source_record(f)
    record === nothing ? () : keys(getfield(record, :captures))
end

# A consumer owns its companion cache, whose binding can be newer than RK's
# source-call generator. Read that fixed binding as compiler metadata.
function _companion_cached_body(cache_tag, id)
    @static if isdefined(Base, :lookup_binding_partition)
        # A generator cannot advance its world with invokelatest. This is
        # compiler metadata: RGF creates the constant cache binding once,
        # before creating its tag type, and never replaces that binding.
        binding = GlobalRef(parentmodule(cache_tag), RuntimeGeneratedFunctions._cachename)
        partition = Base.lookup_binding_partition(typemax(UInt), binding)
        Base.is_defined_const_binding(Base.binding_kind(partition)) || return nothing
        cache = Base.partition_restriction(partition)
        body = RuntimeGeneratedFunctions._cache_getindex(cache, id)
        return body isa WeakRef ? body.value : body
    else
        return RuntimeGeneratedFunctions._lookup_body(cache_tag, id)
    end
end

"""`zip(its...)` without a call to `zip`, whose method table other packages
extend."""
_zip(its...) = Base.Iterators.Zip(its)

# The companion's body over the captures and the arguments, as
# `RuntimeGeneratedFunctions.generated_callfunc` splices it, so the call is
# this record method and not that generated function's: a source embedding
# other sources (a plate cell calling an endpoint) nests calls of one method
# over distinct record types, which `_mark_source_call_recursion!` tells
# inference is well founded, where nested `generated_callfunc` frames over
# distinct generated-function types hit Julia's recursion limit and infer
# `Any` (the atlas model's branch cells and a cell query's gathered cell lost
# their concrete types). `nothing` when the body is not in the cache.
# The record call's own arguments, named as no source can spell a local (see
# `_kernel_source_call_expr`); the method definition below spells them alike.
const _SOURCE_SELF = Symbol("#source#")
const _SOURCE_ARGS = Symbol("#args#")
Base.@nospecializeinfer function _companion_call_body(@nospecialize(R), @nospecialize(forwarded))
    R isa DataType && R <: _PrecompileWarmFunction && (R = R.parameters[1])
    R isa DataType && R <: RuntimeGeneratedFunctions.RuntimeGeneratedFunction || return nothing
    argnames, cache_tag, _, id = R.parameters[1:4]
    body = _companion_cached_body(cache_tag, id)
    body === nothing && return nothing
    count = length(forwarded)::Int
    argnames isa Tuple && length(argnames) == count + 1 || return nothing
    # Every argument is read before any parameter is bound: a parameter may
    # be named like this method's own arguments. Qualify the helper too:
    # an authored parameter named `getfield` is local throughout this body.
    temporaries = Symbol[gensym(:argument) for _ in 1:count]
    environment = gensym(:captures)
    setup = Any[Expr(:(=), environment,
                     Expr(:call, GlobalRef(Core, :getfield), _SOURCE_SELF, QuoteNode(:captures)))]
    for index in eachindex(temporaries)
        push!(setup, Expr(:(=), temporaries[index], forwarded[index]))
    end
    push!(setup, Expr(:(=), argnames[1], environment))
    for index in eachindex(temporaries)
        push!(setup, Expr(:(=), argnames[index + 1], temporaries[index]))
    end
    Expr(:block, Expr(:meta, :inline), setup..., body)
end

# The call is a forwarding shim and is never a call boundary: both generated
# bodies declare themselves inline. `@inline` on a `@generated` definition does
# not reach the generated code, and the call-site `@inline` of
# `_kernel_source_call` did not inline the shim once the source body was large
# (a scan step's log-sum-exp): such a step became a call per scan step, and
# native Enzyme reverse through it cost 2.5–3× the same kernel with the step
# inlined (HMM forward pass, snag `rkppl-hmm-forwar-89257681`).
# The static parameters are named as no source can spell a local: a local of
# the spliced body may not share a static parameter's name (`R = Z * F'` in a
# model's cell: "local variable name R conflicts with a static parameter").
# The arguments are too (`_SOURCE_SELF`, `_SOURCE_ARGS`). Named `f`, the
# record would share its slot with an authored local `f`, which the spliced
# body binds after reading every argument: natively the same result, but
# `js_source` then lost the record its later reads need (todo 1r19i5c).
# This is the body generator of the record call below; it receives the static
# parameters and then the argument types, as an `@generated` body would: `args`
# is the tuple of the vararg's types.
function _kernel_source_call_expr(var"#C", var"#R", var"#N", var"#K", f, args)
    @nospecialize
    forwarded = [Expr(:call, GlobalRef(Core, :getfield), _SOURCE_ARGS, index)
                 for index in 1:var"#K"::Int]
    if var"#N" === Nothing
        spliced = _companion_call_body(var"#R", forwarded)
        spliced === nothing || return spliced
        return Expr(:block, Expr(:meta, :inline),
            :(Base.@inline RuntimeGeneratedFunctions.generated_callfunc(
                getfield($_SOURCE_SELF, :companion), getfield($_SOURCE_SELF, :captures), $(forwarded...))))
    end
    # A native closure's method may be newer than the caller's world (a
    # kernel authored at run time). The query is `Core._hasmethod` on the
    # complete signature, which inference folds to a constant in the caller's
    # world on every supported Julia; `hasmethod` validates its tuple type in
    # a loop that stayed in every call from Julia 1.12 on, so a plate cell
    # walked its argument types once per cell and did not vectorize.
    signature = Expr(:curly, GlobalRef(Core, :Tuple),
                     :($(GlobalRef(Core, :Typeof))(getfield($_SOURCE_SELF, :native))), args...)
    quote
        $(Expr(:meta, :inline))
        if Core._hasmethod($signature)
            Base.@inline getfield($_SOURCE_SELF, :native)($(forwarded...))
        else
            Base.@inline _kernel_latest_native_call(getfield($_SOURCE_SELF, :native), $(forwarded...))
        end
    end
end

# Install compiler generator metadata without evaluating generated source:
# `generator` names the object that produces the method's code.
# The method carries no source location. Generated code takes its method's line,
# and path-specific coverage (`--code-coverage=@path`, which `Pkg.test` passes
# for `coverage = true`) counts every line in a tracked file, so Julia infers
# such code as not effect free. With a line in this file, no source record was
# proven pure while this package measured its own coverage: its plates kept the
# work that purity lets them share, and a least-squares plate lost its bound
# statistics (snag `rk-0-2-69-loses-1117c95c`). The location names no authored
# line, so a count of it would say nothing. From Julia 1.14 on a method without
# a line gets that of the macro call, so the empty one is written out.
macro _custom_generated(generator, definition)
    Base.remove_linenums!(definition)
    pushfirst!(definition.args[2].args,
        LineNumberNode(0, :none),
        Expr(:meta, :generated_only),
        Expr(:meta, :generated, getfield(__module__, generator)))
    esc(definition)
end

# Define a method without a source location. Under path-specific coverage, as
# above, Julia infers a method with a line in a tracked file as not effect
# free, and every caller inherits that. Use it only for a method that does
# nothing but call another function, so that coverage of this package does not
# change which kernels are proven pure.
macro _without_location(definition)
    method = Base.remove_linenums!(definition)
    while Meta.isexpr(method, :macrocall)  # `@inline f(x) = …`
        method = method.args[end]
    end
    method.args[2] = Expr(:block, LineNumberNode(0, :none), method.args[2])
    esc(definition)
end

# Whether this runs in a generated function's generator, where Julia refuses a
# task switch and so any wait for a lock.
_in_generator() = ccall(:jl_is_in_pure_context, Bool, ())

# `Base.moduleroot(m)`, which takes the lock that a task loading a package holds.
# A package's root module is its own parent; `Base`'s is not. From Julia 1.12 on
# `Base.moduleroot` calls the compiler, a module of `Base`, a root of its own. Here
# it is `Base`'s, as it is `Core`'s before.
function _module_root(m::Module)
    while !(m === Base || m === Core)
        parent = parentmodule(m)
        parent === m && break
        m = parent
    end
    m
end

# A table that a generated function's generator reads and extends, so it has no
# lock. Julia refuses a task switch in a generator: one that had to wait for a
# `ReentrantLock` ended with an error that inference discards, the call was
# inferred `Any`, and the waiting task stayed queued on the lock, to be run
# again after it had finished, which ends the process (snag
# `source-call-gene-902d0ddd`). Spinning is no way out: inference holds the
# compiler lock while it runs a generator, and the task that holds the spin lock
# may need that one to go on. Here a chain's links never change, and an entry is
# added by atomically replacing the chain's first link.
mutable struct _EntryLink{T}
    const entry::T
    const next::Union{Nothing,_EntryLink{T}}
end
mutable struct _EntryChain{T}
    @atomic first::Union{Nothing,_EntryLink{T}}
end
_entry_chains(::Type{T}, n::Int) where {T} = [_EntryChain{T}(nothing) for _ in 1:n]

# Add `entry` to a chain that was searched from `first`. Returns the chain's
# first link and whether `entry` was added: it is not when another task added
# one since, and the chain is then to be searched again from that link.
function _add_entry!(chain::_EntryChain{T}, first::Union{Nothing,_EntryLink{T}}, entry::T) where {T}
    @atomicreplace :acquire_release :acquire chain.first first => _EntryLink{T}(entry, first)
end

# For `__init__`, before the process has other tasks.
_empty_entries!(chains::Vector{<:_EntryChain}) =
    foreach(chain -> (@atomic chain.first = nothing), chains)

# Julia limits the argument types of a call when the same caller method has
# already made a call to the same method further up the inference stack
# (`edge_matches_sv`): the inner call is widened as possible unbounded
# recursion. Caller frames are told apart only by their method and by the
# method their generated code names for these heuristics
# (`CodeInfo.method_for_inference_limit_heuristics`). Every record runs its
# body in the one method below, so a higher-order function that two nested
# bodies call (RKPPL's `_apply_anonymous` for a `let` inside an anonymous
# call, `sum(i -> sum(j -> t * i * j, 1:3), 1:4)`) looked like recursion
# through that method: the inner call was widened and the program inferred
# `Any`, where the same program of native closures, one method each,
# inferred concretely (snag `rk-nested-constr-39073636`). Each companion
# body therefore names its own method object for those heuristics. It is
# never called, defined in a method table or displayed, and is compared only
# by identity. Frames of one body keep the same object, so they still limit
# each other, as frames of one closure do. A process makes its own objects
# (`__init__`).
struct _SourceBodyToken
    body::Any
    token::Method
end
const _SOURCE_BODY_TOKENS = _entry_chains(_SourceBodyToken, 1024)
function _source_body_token(@nospecialize(R))
    R isa DataType && R <: _PrecompileWarmFunction && (R = R.parameters[1])
    chain = _SOURCE_BODY_TOKENS[objectid(R) % length(_SOURCE_BODY_TOKENS) + 1]
    first = @atomic :acquire chain.first
    while true
        link = first
        while link !== nothing
            link.entry.body === R && return link.entry.token
            link = link.next
        end
        token = ccall(:jl_new_method_uninit, Ref{Method}, (Any,), @__MODULE__)
        first, added = _add_entry!(chain, first, _SourceBodyToken(R, token))
        added && return token
    end
end

# Julia's own stub lowers `_kernel_source_call_expr`'s body as `@generated`
# would: from Julia 1.12 it returns the CodeInfo (with its `isva` and binding
# edges), on 1.10 and 1.11 the lambda the runtime would lower next. A
# companion record's code then names its body's object.
struct _KernelSourceCallGenerator
    stub::Core.GeneratedFunctionStub
end
function (g::_KernelSourceCallGenerator)(world::UInt, source, @nospecialize(args...))
    code = g.stub(world, source, args...)
    code isa Core.CodeInfo || (code = ccall(:jl_expand, Any, (Any, Any), code, @__MODULE__))
    # `args` is the static parameters `#C`, `#R`, `#N`, `#K`, then the argument types.
    code isa Core.CodeInfo && args[3] === Nothing &&
        (code.method_for_inference_limit_heuristics = _source_body_token(args[2]))
    code
end
const _KERNEL_SOURCE_CALL_GENERATOR = _KernelSourceCallGenerator(Core.GeneratedFunctionStub(
    _kernel_source_call_expr, Core.svec(_SOURCE_SELF, _SOURCE_ARGS),
    Core.svec(Symbol("#C"), Symbol("#R"), Symbol("#N"), Symbol("#K"))))

@_custom_generated _KERNEL_SOURCE_CALL_GENERATOR function (var"#source#"::_KernelSource{var"#C",var"#R",var"#N"})(
        var"#args#"::Vararg{Any,var"#K"}) where {var"#C",var"#R",var"#N",var"#K"}
end

@inline function _kernel_latest_native_call(f, args::Vararg{Any,N}) where {N}
    result_type = Core.Compiler.return_type(f, typeof(args))
    Base.invokelatest(f, args...)::(result_type === Union{} ? Any : result_type)
end

# `Vararg{Any,N}` forces specialization on the argument count: Julia's
# default heuristic leaves a Vararg that is merely forwarded unspecialized,
# which materializes the arguments as one boxed tuple. Enzyme then meets that
# tuple as a dynamic `jl_f_tuple` and its runtime tuple rule refuses mixed
# activity (a constant array next to active ones) unless runtime activity is
# switched on. Specialized, the arguments stay individual values.
#
# The forwarding itself is spelled out positionally (no `args...` splat):
# Julia 1.12 inference refuses to unsplat a forwarded tuple of more than 32
# elements into a fixed-arity callee, so a fused closure with 33+ inputs
# (the memo joint's 43-argument log-Jacobian) devolves to dynamic
# `jl_apply_generic` dispatch. The primal still runs, but Enzyme cannot
# differentiate through the dynamic call (snag `joint-decl-memo-9642bb45`).
# A direct N-argument call infers on every version — the same remedy as
# `_prepared_call` (codegen.jl) for the 1.12 RGF splat-allocation cliff.
#
# The native call is CALLSITE-INLINED (`Base.@inline op.f(...)`, spelled out as
# the expression that macro expands to, so the generated body carries no
# macrocall). Julia's inlining heuristic refuses a closure whose body carries a
# loop — a plate cell such as `sum(f(i) for i in slots)` — so without the
# annotation the cell stayed a real function call on every plate coordinate,
# and the loop's invariants (`plan.shifts`, `eachindex`) were recomputed per
# cell. Measured on a 16321-observation, 3-dose superposition plate (Julia
# 1.10.11, x86-64): 70 µs per read as a plain call, 37 µs inlined — the same
# time as the cell body written inline in a hand loop — with allocation and
# values unchanged (snag `generator-plate-e160f4c2`). For a closure the
# heuristic already inlines the annotation changes nothing. Julia 1.12 inlines
# this closure on its own.
@inline @generated function _kernel_source_call(
        op::_KernelSourceOp, args::Vararg{Any,N}) where {N}
    forwarded = Any[:(getfield(args, $index)) for index in 1:N]
    value = gensym(:value)
    Expr(:block,
         Expr(:inline, true),
         Expr(:local, Expr(:(=), value, :(op.f($(forwarded...))))),
         Expr(:inline, false),
         value)
end
# The entry call forwards positionally too. Julia's inliner rewrites an
# `args...` splat into a direct call only up to 32 elements
# (`max_tuple_splat`, 1.10 and 1.12 alike); past that the call stays a dynamic
# `Core._apply_iterate`, codegen materializes the arguments in one tuple, and
# Enzyme meets a constant array stored next to active values: a 32-argument
# module call with a bound data vector failed reverse mode with
# `EnzymeRuntimeActivityError` (snag `rkppl-module-cal-79cad594`).
@inline @generated function (op::_KernelSourceOp)(args::Vararg{Any,N}) where {N}
    forwarded = Any[:(getfield(args, $index)) for index in 1:N]
    :(_kernel_source_call(op, $(forwarded...)))
end
# A deep copy of a plan copies its operations; the authoring module is a
# global object the copy shares (`deepcopy` refuses a `Module`).
# One method for every operation type: each authored recipe has an operation
# type of its own, and a copy of a large model compiled this once for each.
Base.@nospecializeinfer function Base.deepcopy_internal(@nospecialize(op::_KernelSourceOp),
                                                       stackdict::IdDict)
    haskey(stackdict, op) && return stackdict[op]
    copy = _KernelSourceOp(Val(getfield(op, :token)), Val(getfield(op, :form)),
                           Base.deepcopy_internal(getfield(op, :f), stackdict),
                           Base.deepcopy_internal(getfield(op, :ignored_throws), stackdict),
                           Base.deepcopy_internal(getfield(op, :call_identity), stackdict),
                           getfield(op, :mod),
                           _deepcopy_code(getfield(op, :source), stackdict))
    stackdict[op] = copy
end

# One instance for every operation type: the readers below run for every
# recipe of a program.
Base.@nospecializeinfer kernel_sourceop_token(@nospecialize(op::_KernelSourceOp)) =
    getfield(op, :token)::Symbol
Base.@nospecializeinfer kernel_sourceop_form(@nospecialize(op::_KernelSourceOp)) =
    getfield(op, :form)::Symbol

# A call through a port retains the same authored expression and positional
# bindings as a fused source. Keep its distinct tag for destination planning.
_kernel_expression_form(form::Symbol) = form === :fused || form === :portcall

# The function a callable of static type `F` is, when `F` says which: a
# singleton function type (`typeof(sin)`) has exactly one instance, so a port
# of that type, where its type is known for the call, holds that function.
# `nothing` for any other type, a closure with captures included.
Base.@nospecializeinfer _singleton_callable(@nospecialize(F)) =
    F isa DataType && F <: Function && Base.issingletontype(F) ? F.instance : nothing

# The element type of an empty plate is Julia's empty-broadcast type: inferred
# from the authored native cell over the operands' native element types, with
# no cell evaluated. `nothing` for any other callable, or when inference gives
# no concrete type.
_kernel_native_result_type(f, ::Type{<:Tuple}) = nothing
Base.@nospecializeinfer function _kernel_native_result_type(
        @nospecialize(op::_KernelSourceOp), @nospecialize(argtypes::Type{<:Tuple}))
    T = Core.Compiler.return_type(getfield(op, :f), argtypes)
    isconcretetype(T) ? T : nothing
end
# Read-only graph gathers may share their parent's storage, including in queries.
# Keep a packed vector's contiguous slice as the parent: Base.view would eagerly
# materialize range[indices] to flatten this pair of views. As with other borrowed
# graph values, neither the parent nor the indices are writable cache storage, so
# a `Vector` parent skips the alias check Base.view runs on each call too: a plate
# cell gathers once per outer cell, and on Julia 1.12 and later that check cost a
# nested gather's reverse pass more than a third of the whole gradient.
@inline _readonly_gather(array::AbstractVector, indices::AbstractVector{<:Integer}) =
    view(array, indices)
# One position (a cell's gather read as a number): that element.
@inline _readonly_gather(array::AbstractVector, index::Integer) = array[index]
# `array[indices]` copied into a fresh vector by a counted loop. Under Enzyme
# Reverse, Base's vector-index `getindex` left the reverse caches of its loops
# to libc on every call (`malloc`, and `realloc` per entry where the trip count
# is not known on entry); a gather made once per call, as RKPPL's compact
# overlay gathers its constant base per partition call, paid that per call.
@inline function _gather_copy(array::AbstractVector, indices::AbstractVector{<:Integer})
    checkbounds(array, indices)
    out = similar(array, axes(indices))
    o, i0 = firstindex(out) - 1, firstindex(indices) - 1
    @inbounds for t in 1:length(indices)
        out[o + t] = array[indices[i0 + t]]
    end
    out
end
# One position (a gather at one row, read as a number): that element.
@inline _gather_copy(array::AbstractVector, index::Integer) = array[index]
const _ReadOnlyContiguousSubVector = SubArray{<:Any,1,<:Array,
    <:Tuple{Vararg{Union{Base.BitInteger,AbstractUnitRange{<:Base.BitInteger},Base.Slice}}},true}
@inline function _readonly_gather(
        array::Union{Vector,_ReadOnlyContiguousSubVector},
        indices::Array{<:Base.BitInteger,1})
    checkbounds(array, indices)
    return Base.SubArray(array, (indices,))
end

# Base's generic broadcast constructor maps a wide operand tuple through a
# heap vector, losing its concrete tuple type. For Base's n-ary arithmetic on
# Base-owned numeric operands, spell out that structural map and style fold.
# User-owned functions and operands retain their specialized broadcasted
# dispatch, as do ranges, tuples and other containers with special protocols.
const _NativeBroadcastReal = Union{Bool,Base.HWReal,Float16,Int128,UInt128}
const _NativeBroadcastNumber = Union{_NativeBroadcastReal,Complex{<:_NativeBroadcastReal}}
const _NativeBroadcastArithmetic = Union{typeof(+),typeof(*),typeof(min),typeof(max)}

@inline _native_broadcast_operand(x) = false
@inline _native_broadcast_operand(
    x::Union{_NativeBroadcastNumber,Array{<:_NativeBroadcastNumber},BitArray,
             Base.RefValue{<:_NativeBroadcastNumber}}) = true
@inline _native_broadcast_operand(
    bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle}) =
    bc.axes === nothing && bc.f isa _NativeBroadcastArithmetic &&
    _native_broadcast_operands(bc.args)
@inline @generated function _native_broadcast_operands(args::Tuple)
    foldr((i, rest) -> :(_native_broadcast_operand(getfield(args, $i)) && $rest),
          1:fieldcount(args); init=true)
end

@inline _native_broadcasted(f, args...) = Base.broadcasted(f, args...)
@inline function _native_broadcasted(f::_NativeBroadcastArithmetic,
                                     args::Vararg{Any,N}) where {N}
    N > 32 && _native_broadcast_operands(args) || return Base.broadcasted(f, args...)
    _native_broadcast_construct(f, args)
end
@inline @generated function _native_broadcast_construct(f, args::Tuple)
    items = [:(getfield(mapped, $i)) for i in 1:fieldcount(args)]
    styles = [:(Base.Broadcast.combine_styles($item)) for item in items]
    style = foldr((a, b) -> :(Base.Broadcast.result_style($a, $b)), styles)
    quote
        mapped = _native_broadcast_map(Base.Broadcast.broadcastable, args)
        Base.Broadcast.broadcasted($style, f, $(items...))
    end
end

@inline _native_broadcast_materialize(value) = Base.materialize(value)
# Base's scalar/zero-dimensional path skips axis instantiation, including
# zero-argument dotted calls for which combine_axes has no method.
@inline _native_broadcast_materialize(
    bc::Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{0}}) =
    Base.materialize(bc)
@inline function _native_broadcast_materialize(
        bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle})
    # A deep fused broadcast can exhaust Julia's inlining budget at the
    # unannotated singleton combine_axes method. Passing its mixed active and
    # constant array descriptor across that call defeats native Reverse's
    # static activity analysis. Keep axis discovery at the materialization
    # site; the descriptor stays lazy until this materialization boundary.
    # Respect axes supplied by a specialized broadcasted implementation.
    bc.axes === nothing || return Base.materialize(bc)
    _native_broadcast_fill(_spreads_operands(bc) ? _spread_operands(bc) : bc)
end
@inline function _native_broadcast_fill(bc)
    if _native_broadcast_wide(bc)
        # Computing these axes already checks every pair, just as Base's
        # instantiate does when the original descriptor has no axes.
        ax = _native_broadcast_axes(bc)
        ready = Base.Broadcast.Broadcasted(bc.style, bc.f, bc.args, ax)
        T = _native_broadcast_eltype(ready)
        isconcretetype(T) || return Base.materialize(ready)
        return _native_broadcast_wide_copyto!(similar(ready, T), ready)
    end
    ax = Base.@inline Base.Broadcast.combine_axes(bc.args...)
    ready = Base.Broadcast.Broadcasted(bc.style, bc.f, bc.args, ax)
    _native_broadcast_copy(Base.Broadcast.instantiate(ready))
end

@inline function _native_broadcast_copy(bc)
    T = Base.Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(T) || return Base.materialize(bc)
    _native_broadcast_copyto!(similar(bc, T), bc)
end
@inline _native_broadcast_copyto!(dest, bc) = copyto!(dest, bc)
# `similar` has just allocated this dense output, so no input can alias it.
# Extrude with no destination before Base's copy loop: checking aliasing against
# the output would needlessly mix a constant input with a possible fresh copy.
# Other destination types retain their specialized copy/alias protocol.
@inline _native_broadcast_copyto!(dest::Array, bc) =
    copyto!(dest, Base.Broadcast.preprocess(nothing, bc))

# Base's recursive tuple tails and splats stop specializing past 32 operands.
# Wide fused expressions then rebuild successively shorter heap tuples during
# axis discovery, element typing, preprocessing and every element read. Expand
# only the structural operand tuple; array elements still use a runtime loop.
@inline _native_broadcast_wide(x) = false
@inline @generated function _native_broadcast_wide(
        bc::Base.Broadcast.Broadcasted{S,A,F,Args}) where {S,A,F,Args}
    fieldcount(Args) > 32 && return true
    foldr((i, rest) -> :(_native_broadcast_wide(getfield(bc.args, $i)) || $rest),
          1:fieldcount(Args); init=false)
end

@inline @generated function _native_broadcast_map(f::F, args::Tuple) where {F}
    Expr(:tuple, [:(f(getfield(args, $i))) for i in 1:fieldcount(args)]...)
end

@inline _native_broadcast_axes(x) = axes(x)
@inline function _native_broadcast_axes(
        bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle})
    bc.axes === nothing || return bc.axes
    isempty(bc.args) && return ()
    _plate_broadcast_shape(_native_broadcast_map(_native_broadcast_axes, bc.args))
end

@inline _native_broadcast_eltype(x) = Base.Broadcast._broadcast_getindex_eltype(x)
@inline function _native_broadcast_eltype(
        bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle})
    Base.promote_typejoin_union(
        _native_broadcast_result_type(bc.f, bc.args))
end
@inline @generated function _native_broadcast_result_type(f, args::Tuple)
    types = [:(_native_broadcast_eltype(getfield(args, $i)))
             for i in 1:fieldcount(args)]
    Expr(:call, :_promote_op, :f, types...)
end

@inline _native_broadcast_preprocess(x) = Base.Broadcast.preprocess(nothing, x)
@inline function _native_broadcast_preprocess(
        bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle})
    Base.Broadcast.Broadcasted(bc.style, bc.f,
        _native_broadcast_map(_native_broadcast_preprocess, bc.args), bc.axes)
end

Base.@propagate_inbounds _native_broadcast_getindex(x, i) =
    Base.Broadcast._broadcast_getindex(x, i)
Base.@propagate_inbounds @generated function _native_broadcast_getindex(
        bc::Base.Broadcast.Broadcasted{S,A,F,Args}, i) where
        {S<:Base.Broadcast.DefaultArrayStyle,A,F,Args}
    # As in Base, inbounds applies to operand reads, not to the user's f.
    values = [:(_native_broadcast_getindex(getfield(bc.args, $j), i))
              for j in 1:fieldcount(Args)]
    Expr(:call, :_native_positional_call, :(bc.f), Expr(:tuple, values...))
end
@inline @generated function _native_positional_call(f::F, args::Tuple) where {F}
    Expr(:call, :f, [:(getfield(args, $i)) for i in 1:fieldcount(args)]...)
end
# Base's n-ary methods for these scalar types are precisely a left fold.
# Expand that same order over the structural operands, avoiding afoldl's wide
# vararg splat. Other scalar functions/types retain their n-ary dispatch.
@inline @generated function _native_positional_call(f::_NativeBroadcastArithmetic,
        args::Tuple{Vararg{_NativeBroadcastNumber,N}}) where {N}
    values = [:(getfield(args, $i)) for i in 1:N]
    N <= 32 && return Expr(:call, :f, values...)
    foldl((a, b) -> Expr(:call, :f, a, b), values)
end

@inline _native_broadcast_wide_copyto!(dest, bc) = copyto!(dest, bc)
@inline function _native_broadcast_wide_copyto!(dest::Union{Array,BitArray}, bc)
    axes(dest) == axes(bc) || Base.Broadcast.throwdm(axes(dest), axes(bc))
    # This output is fresh: preprocess once, without an alias check against it.
    ready = _native_broadcast_preprocess(bc)
    @inbounds @simd for i in eachindex(ready)
        dest[i] = _native_broadcast_getindex(ready, i)
    end
    dest
end

# Native concatenation.  For `hcat` of dense vectors of the result's element
# type, one block copy per column avoids Base's element loop.  Keeping the
# operands separate also avoids iterating over a tuple of different types
# when a view sits beside an array.  Scalar and mixed scalar/array operands, as in
# the literals `[-a 0.0; a -b]` and `[M v; 0.0 1.0]`, reach whichever generic
# method claims them: SparseArrays, which Enzyme loads, extends `hcat`, `vcat`
# and `hvcat` to every list of `Number` and `AbstractVecOrMat{<:Number}`
# operands and sends dense ones through generic `typed_hcat`/`typed_hvcat`
# paths, several times slower than Base's scalar fill.  The native body calls
# these companions instead (`_kernel_native_calls`).  For `Number`, `Vector`
# and `Matrix` operands, and contiguous range views of a `Vector` with their
# matrix reshapes, whose promoted element type is isbits, they return
# Base's result, a freshly allocated `Matrix` or `Vector` of Base's shape,
# element type and values, and write each operand in its own inlined call, so
# every write stays tied to its tuple position.  A `Number` is a 1×1 block,
# and `vcat` of numbers and vectors alone is a vector, as in Base.  Any other
# operand, a non-isbits element type, and every `hcat`/`vcat` layout the
# companions do not lay out call Base itself, which keeps its result and error
# (including `vcat`'s fill of leading numbers across a wider matrix); for these
# operands Base returns a `Matrix` of the promoted element type or throws, so
# that call is asserted to keep the result inferred.  A layout `hvcat`
# rejects (unequal heights or widths, or block-row counts that do not
# describe the operands) throws the companion's own `DimensionMismatch` or
# `ArgumentError`.  Julia 1.10's `hvcat` silently drops operands beyond
# its block-row counts.
# A contiguous range view of a `Vector` (such as a parameter block read in
# place from a packed vector) stores its elements as the vector does, and so
# does that view reshaped to a matrix: both are dense column-major operands.
const _NativeVectorView = Base.FastContiguousSubArray{<:Any,1,<:Vector}

# A non-escaping vec of a dense matrix. The consumer sees one column and
# reads the matrix directly, including when differentiating the copy.
struct _LinearColumn{T} <: AbstractVector{T}
    data::Matrix{T}
end
Base.size(x::_LinearColumn) = (length(x.data),)
Base.IndexStyle(::Type{<:_LinearColumn}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(x::_LinearColumn, i::Int) = x.data[i]
Base.dataids(x::_LinearColumn) = Base.dataids(x.data)
Base.unaliascopy(x::_LinearColumn) = _LinearColumn(Base.unaliascopy(x.data))

const _NativeVector = Union{Vector,_NativeVectorView,_LinearColumn}
const _NativeMatrix = Union{Matrix,Base.ReshapedArray{<:Any,2,<:_NativeVectorView}}
const _NativeCatOperand = Union{Number,_NativeVector,_NativeMatrix}
# A destination can also receive a transpose. The block copy reads its
# entries in logical column order, as for a matrix.
const _BufferedHcatOperand = Union{_NativeCatOperand,
    LinearAlgebra.Transpose{<:Any,<:_NativeMatrix}}
const _NativeColumnOperand = Union{Number,_NativeVector}

@inline _native_cat_width(a::Union{Number,AbstractVector}) = 1
@inline _native_cat_width(a::AbstractMatrix) = size(a, 2)

# A layout `hcat`/`vcat` does not lay out calls Base for its error (or `vcat`'s
# fill of leading numbers).  Native Enzyme compiles that call even where it
# never runs, so a view operand reaches it as a copy: Base's values and errors,
# over the operand types it already differentiates.
@inline _native_cat_base_operand(a) = a
@inline _native_cat_base_operand(a::_NativeVectorView) = copy(a)
@inline _native_cat_base_operand(
    a::Base.ReshapedArray{<:Any,2,<:_NativeVectorView}) = copy(a)

# Julia leaves a splat of more than 32 operands, the one in `Base.tail`
# included, a `Core._apply_iterate` call dispatched at run time
# (`max_tuple_splat`). A design matrix of 33 columns reaches that, so every
# walk over a concatenation's operand tuple is spelled out from its length.
_operand_fields(args) = [:(getfield(args, $i)) for i in 1:fieldcount(args)]
# `f(args...)` and `(a, rest...)`. Base's `hcat` and `vcat` splat their own
# operands again, so a call of more than 32 is not inlined: the caller's code
# holds one static call, not Base's dispatch.
@inline @generated function _operands_call(f::F, args::Tuple) where {F}
    call = Expr(:call, :f, _operand_fields(args)...)
    fieldcount(args) <= 32 ? call : :(@noinline $call)
end
@inline @generated _operands_tuple(a, rest::Tuple) =
    Expr(:tuple, :a, [:(getfield(rest, $i)) for i in 1:fieldcount(rest)]...)
@inline @generated _native_cat_base_operands(args::Tuple) =
    Expr(:tuple, [:(_native_cat_base_operand($a)) for a in _operand_fields(args)]...)
# `Base.promote_eltypeof(args...)`: the same pairs, promoted in the same order.
@inline @generated _native_cat_eltype(args::Tuple) =
    foldr((a, b) -> :(promote_type($a, $b)),
          [:(Base.eltypeof($a)) for a in _operand_fields(args)])
@inline @generated _native_cat_eltypes_equal(::Type{T}, args::Tuple) where {T} =
    Expr(:block, [:(eltype($a) === T || return false) for a in _operand_fields(args)]...,
         true)

# Sizes over an operand tuple, one inlined call per operand.
@inline @generated _native_cat_width_sum(args::Tuple) =
    Expr(:block, :(total = 0),
         [:(total += _native_cat_width($a)) for a in _operand_fields(args)]..., :total)
@inline @generated _native_cat_height_sum(args::Tuple) =
    Expr(:block, :(total = 0),
         [:(total += size($a, 1)) for a in _operand_fields(args)]..., :total)
@inline @generated _native_cat_heights_equal(height, args::Tuple) =
    Expr(:block, [:(size($a, 1) == height || return false) for a in _operand_fields(args)]...,
         true)
@inline @generated _native_cat_widths_equal(width, args::Tuple) =
    Expr(:block, [:(_native_cat_width($a) == width || return false)
                  for a in _operand_fields(args)]..., true)
@inline @generated _native_cat_heights(args::Tuple) =
    Expr(:tuple, [:(size($a, 1)) for a in _operand_fields(args)]...)
@inline @generated _native_cat_widths(args::Tuple) =
    Expr(:tuple, [:(_native_cat_width($a)) for a in _operand_fields(args)]...)

# Write the operand `a` into `out` (column-major, `stride` rows) with its
# first element at row `row + 1`, column `column + 1`, converting to the
# output's element type as Base's `setindex!` does.  Callers allocate `out`
# from the operands' validated shapes, so every write is in bounds.
@inline function _native_cat_block!(out, stride, row, column, a::Number)
    @inbounds out[column * stride + row + 1] = a
    out
end
@inline function _native_cat_block!(out, stride, row, column, a::AbstractArray)
    height = size(a, 1)
    for j in 1:_native_cat_width(a), i in 1:height
        @inbounds out[(column + j - 1) * stride + row + i] =
            a[(j - 1) * height + i]
    end
    out
end
# A dense operand of the output's element type is copied in blocks.
@inline function _native_cat_block!(out::Array{T}, stride, row, column,
                                    a::_LinearColumn{T}) where {T}
    Base.unsafe_copyto!(out, column * stride + row + 1, a.data, 1, length(a))
    out
end
@inline function _native_cat_block!(out::Array{T}, stride, row, column,
                                    a::Array{T}) where {T}
    height = size(a, 1)
    if height == stride
        # Whole columns of `out` (then `row == 0`): one contiguous block.
        Base.unsafe_copyto!(out, column * stride + 1, a, 1, length(a))
    elseif height == 1
        # A row block has one element per column. A fixed copy length
        # lets Julia inline each copy while the column loop stays runtime.
        for j in 1:_native_cat_width(a)
            Base.unsafe_copyto!(out, (column + j - 1) * stride + row + 1,
                                a, j, 1)
        end
    else
        for j in 1:_native_cat_width(a)
            Base.unsafe_copyto!(out, (column + j - 1) * stride + row + 1,
                                a, (j - 1) * height + 1, height)
        end
    end
    out
end

@inline _native_hcat(args::Vararg{Any,N}) where {N} = _operands_call(hcat, args)
@inline function _native_hcat(a::_NativeCatOperand,
                              rest::Vararg{_NativeCatOperand,N}) where {N}
    args = _operands_tuple(a, rest)
    T = _native_cat_eltype(args)
    isbitstype(T) || return _operands_call(hcat, args)
    height = size(a, 1)
    _native_cat_heights_equal(height, rest) ||
        return _operands_call(hcat, _native_cat_base_operands(args))::Matrix{T}
    out = Matrix{T}(undef, height, _native_cat_width_sum(args))
    _native_hcat_copy!(out, height, 0, args)
end
@inline @generated _native_hcat_copy!(out, height, column, args::Tuple) =
    Expr(:block, [quote
        _native_cat_block!(out, height, 0, column, $a)
        column += _native_cat_width($a)
    end for a in _operand_fields(args)]..., :out)

@inline _native_vcat(args::Vararg{Any,N}) where {N} = _operands_call(vcat, args)
@inline function _native_vcat(a::_NativeColumnOperand,
                              rest::Vararg{_NativeColumnOperand,N}) where {N}
    args = _operands_tuple(a, rest)
    T = _native_cat_eltype(args)
    isbitstype(T) || return _operands_call(vcat, args)
    out = Vector{T}(undef, _native_cat_height_sum(args))
    _native_vcat_copy!(out, length(out), 0, args)
end
@inline function _native_vcat(a::_NativeCatOperand,
                              rest::Vararg{_NativeCatOperand,N}) where {N}
    args = _operands_tuple(a, rest)
    T = _native_cat_eltype(args)
    isbitstype(T) || return _operands_call(vcat, args)
    width = _native_cat_width(a)
    _native_cat_widths_equal(width, rest) ||
        return _operands_call(vcat, _native_cat_base_operands(args))::Matrix{T}
    height = _native_cat_height_sum(args)
    out = Matrix{T}(undef, height, width)
    _native_vcat_copy!(out, height, 0, args)
end
@inline @generated _native_vcat_copy!(out, height, row, args::Tuple) =
    Expr(:block, [quote
        _native_cat_block!(out, height, row, 0, $a)
        row += size($a, 1)
    end for a in _operand_fields(args)]..., :out)

# The errors of layouts `hvcat` rejects, built out of line from sizes only.
@noinline _native_hvcat_count_mismatch(rows, n) = ArgumentError(
    "block-row counts $rows do not describe $n blocks")
@noinline _native_hvcat_height_mismatch(i, expected, got) = DimensionMismatch(
    "mismatched height in block row $i (expected $expected, got $got)")
@noinline _native_hvcat_width_mismatch(i, expected, got) = DimensionMismatch(
    "block row $i has mismatched number of columns (expected $expected, got $got)")

# `hvcat(rows, blocks...)`: block row `i` holds the next `rows[i]` blocks,
# with equal heights within a block row and equal total widths across block
# rows.  `(height, width)` of the result; any other layout throws.
function _native_hvcat_shape(rows::Tuple{Vararg{Int}}, heights::Tuple,
                             widths::Tuple)
    n = length(heights)
    (!isempty(rows) && all(>=(1), rows) && sum(rows) == n) ||
        throw(_native_hvcat_count_mismatch(rows, n))
    k = 0
    height = 0
    width = -1
    for (i, count) in enumerate(rows)
        h = heights[k + 1]
        w = 0
        for _ in 1:count
            k += 1
            heights[k] == h ||
                throw(_native_hvcat_height_mismatch(i, h, heights[k]))
            w += widths[k]
        end
        width < 0 && (width = w)
        w == width || throw(_native_hvcat_width_mismatch(i, width, w))
        height += h
    end
    (height, width)
end

@inline _native_hvcat(rows, args::Vararg{Any,N}) where {N} =
    _operands_call(hvcat, _operands_tuple(rows, args))
@inline function _native_hvcat(rows::Tuple{Vararg{Int}}, a::_NativeCatOperand,
                               rest::Vararg{_NativeCatOperand,N}) where {N}
    args = _operands_tuple(a, rest)
    T = _native_cat_eltype(args)
    isbitstype(T) || return _operands_call(hvcat, _operands_tuple(rows, args))
    height, width = _native_hvcat_shape(rows, _native_cat_heights(args),
                                        _native_cat_widths(args))
    out = Matrix{T}(undef, height, width)
    _native_hvcat_copy!(out, height, rows, args)
end
# The next block starts a new block row after the last block of row `i`.
@inline @generated _native_hvcat_copy!(out, height, rows, args::Tuple) =
    Expr(:block, :(i = 1), :(j = 1), :(row = 0), :(column = 0), [quote
        _native_cat_block!(out, height, row, column, $a)
        last = j == rows[i]
        i, j, row, column = last ? i + 1 : i, last ? 1 : j + 1,
            last ? row + size($a, 1) : row, last ? 0 : column + _native_cat_width($a)
    end for a in _operand_fields(args)]..., :out)

# Native matrix products.  Base's `*` of a matrix and a vector or matrix with
# an operand that is not strided, such as a view of a lazily indexed vector,
# runs LinearAlgebra's generic `mul!`.  On Julia 1.10 that method allocates
# two 10 KB tile buffers per call, whatever the operand sizes, and it reaches
# its kernel through a call native Enzyme reverse cannot resolve statically,
# so the derivative runs through `runtime_generic_augfwd` and allocates the
# tiles' shadows besides: one row of a 2-column random-effect block
# (`z[r:r, :] * transpose(tau .* L)`, read from RKPPL's compact-cell overlay)
# cost 88 KB and 48 µs per gradient (snag `compact-cell-gra-ebf0a114`).  The
# native body calls this companion instead (`_kernel_native_calls`).  For two
# operands built only from `Array`s (and `SubArray`, `ReshapedArray`,
# `Adjoint` and `Transpose` wrappers of them, or another type that opts in
# through `_native_mul_operand`), one of them not strided, with one-based axes
# and isbits `Real` element types, it returns a fresh `Matrix` (or `Vector` for
# a vector right factor) of Base's element type, summed in the generic method's
# order over the shared dimension (each product added in turn to a zero start).
# That is Base's result on Julia 1.10.  From 1.11 on Base's matrix-matrix loop
# uses `muladd`, so the last digits can differ.  It also skips each zero of the
# right factor.  The loop here does not: with the skip, Reverse gives that zero
# a derivative of 0.  A strided real matrix times a strided vector, or a row
# vector times a strided matrix, makes Base's own BLAS call
# (`_native_mul_unlooped` below), and two dense matrices get Base's sums from
# `_native_matmat!` or its BLAS call from `_native_gemm!` where Base's own
# method would dispatch at run time or lose a derivative.  Every other operand
# list, including structured and static matrices and more than two factors,
# calls Base itself.
@inline _native_mul_operand(::Array) = true
@inline _native_mul_operand(
    A::Union{SubArray,Base.ReshapedArray,LinearAlgebra.Adjoint,LinearAlgebra.Transpose}) =
    _native_mul_operand(parent(A))
@inline _native_mul_operand(_) = false

@inline _native_mul_strided(::StridedVecOrMat) = true
@inline _native_mul_strided(::LinearAlgebra.AdjOrTrans{<:Any,<:StridedVecOrMat}) = true
@inline _native_mul_strided(_) = false

# For operands the loop handles, an incompatible shared dimension is an error.
# Falling back to `A * B` here keeps the entire generic multiplication reachable
# when Enzyme differentiates the valid product.
@noinline function _native_mul_dimension_error(A, B)
    @static if isdefined(LinearAlgebra, :matmul_size_check_error)
        LinearAlgebra.matmul_size_check_error(size(A), size(B))
    else
        # The generic matvec and matmat methods of Julia 1.10 and 1.11 report
        # these separately, and the matmat method of 1.11 names the axes.
        m, n = size(A)
        B isa AbstractVector && throw(DimensionMismatch(
            lazy"matrix A has dimensions ($m,$n), vector B has length $(length(B))"))
        k, p = size(B)
        throw(DimensionMismatch(@static VERSION < v"1.11-" ?
            lazy"matrix A has dimensions ($m,$n), matrix B has dimensions ($k,$p)" :
            lazy"matrix A has axes ($(axes(A, 1)),$(axes(A, 2))), matrix B has axes ($(axes(B, 1)),$(axes(B, 2)))"))
    end
end

# Whether `_native_mul` computes `A * B` with its own loop (the operands
# above), rather than leaving it to Base. The non-allocating program's product
# step (`_MatMulStep`) asks the same question for its cached destination.
@inline _native_mul_loops(A, B) = false
@inline function _native_mul_loops(A::AbstractMatrix{TA},
                                   B::AbstractVecOrMat{TB}) where {TA<:Real,TB<:Real}
    isbitstype(TA) && isbitstype(TB) || return false
    A isa LinearAlgebra.AdjOrTransAbsVec && return false
    B isa LinearAlgebra.AdjOrTransAbsVec && return false
    _native_mul_operand(A) && _native_mul_operand(B) || return false
    _native_mul_strided(A) && _native_mul_strided(B) && return false
    Base.has_offset_axes(A, B) && return false
    isbitstype(Base.promote_op(LinearAlgebra.matprod, TA, TB)) || return false
    size(A, 2) == size(B, 1) || _native_mul_dimension_error(A, B)
    true
end

# Adds `A * B` into `C` in the generic method's order over the shared
# dimension, each product added in turn; `C` holds zeros on entry.
@inline function _native_mul_accumulate!(C, A, B)
    m, n = size(A)
    @inbounds for j in 1:size(B, 2), k in 1:n
        b = B[k, j]
        for i in 1:m
            C[i, j] += A[i, k] * b
        end
    end
    C
end

# Strided matrix-vector products.  Base's `*` of a strided real matrix (or its
# transpose or adjoint) and a strided vector of the same BLAS element type
# calls LinearAlgebra's `gemv!` with the transpose code `tA` as an argument.
# `gemv!` is not inlined, so its compiled body takes `tA` as a run-time `Char`
# and keeps its symmetric and Hermitian fallback,
# `_generic_matvecmul!(y, 'N', wrap(A, tA), x, ...)`, whose `wrap` has no
# concrete type: a call dispatched at run time, though no product of these
# operands takes it.  For views (not for a `Matrix` times a `Vector`), native
# Enzyme reverse compiled that call as `runtime_generic_augfwd` and
# `runtime_generic_rev` with `tA` boxed, the derivative check reported all
# three, and `type_stability = :error` refused the program (snag
# `in-an-rkppl-dott-921fa09d`: a sampled matrix times a cell's sampled vector,
# both views of the sampler's parameter vector).  For these operands, built only from `Array`s
# (`_native_mul_operand`) with one-based axes, `_native_gemv!` makes the
# BLAS call `gemv!` makes, with its arguments, where BLAS takes the strides,
# and otherwise `gemv!`'s generic sum, which is `_native_mul_accumulate!`'s:
# Base's result, bit for bit.  A row vector times such a matrix is Base's
# transposed product of the matrix and the row's parent.
@inline _native_gemv_operand(A::StridedMatrix) = ('N', A)
@inline _native_gemv_operand(A::LinearAlgebra.AdjOrTrans{<:Real,<:StridedMatrix}) =
    ('T', parent(A))

@inline _native_mul_gemv(A, x) = false
@inline function _native_mul_gemv(
        A::Union{StridedMatrix{T},LinearAlgebra.AdjOrTrans{T,<:StridedMatrix{T}}},
        x::StridedVector{T}) where {T<:LinearAlgebra.BlasReal}
    _native_mul_operand(A) && _native_mul_operand(x) && !Base.has_offset_axes(A, x)
end

# Base's error for a mismatched shared dimension: `gemv!`'s own message where
# LinearAlgebra has no shared size check.
@noinline function _native_gemv_dimension_error(size_A::Tuple{Int,Int}, n::Int)
    @static if isdefined(LinearAlgebra, :matmul_size_check_error)
        LinearAlgebra.matmul_size_check_error(size_A, (n,))
    else
        throw(DimensionMismatch(lazy"second dimension of A, $(size_A[2]), does not match length of x, $n"))
    end
end

# Writes `A * x` into `y`, a strided vector of length `size(A, 1)` that aliases
# neither factor, for operands `_native_mul_gemv` accepts.
@inline function _native_gemv!(y::StridedVector{T}, A, x) where {T}
    tA, P = _native_gemv_operand(A)
    m, n = size(A)
    n == length(x) || _native_gemv_dimension_error((m, n), length(x))
    m == 0 && return y
    n == 0 && return fill!(y, zero(T))
    stride(P, 1) == 1 && abs(stride(P, 2)) >= size(P, 1) && !iszero(stride(x, 1)) &&
        return LinearAlgebra.BLAS.gemv!(tA, one(T), P, x, zero(T), y)
    _native_mul_accumulate!(fill!(y, zero(T)), A, x)
end

# Dense matrix-matrix products BLAS has no element type for, such as cells'
# vectors times a shared integer matrix (`V * transpose(A)`, a batched plate's
# tile).  On Julia 1.10 Base's `*` calls LinearAlgebra's `generic_matmatmul!`,
# which takes the transpose codes as run-time `Char`s and keeps a symmetric and
# Hermitian fallback, `wrap(A, tA)`, without a concrete type. So it dispatches
# its inner call at run time for every such product, native Enzyme reverse
# compiled that as `runtime_generic_augfwd` and `runtime_generic_rev` with both
# codes boxed, and `type_stability = :error` refused the gradient (snag
# `reverse-gradient-eb4c27d8`).  Later versions propagate the codes as constants,
# but their loop leaves out each entry of the right factor that is exactly zero.
# The entry's derivative is then lost: Reverse gave 0 for it, without an error.
# So RK makes the product there too if the right factor can carry a derivative
# and the left one is not transposed, which takes another loop.  Base's call
# stays for any number type a package defines, whose own `*` or `mul!` it may
# reach.
#
# On Julia 1.10 `_native_matmat!` gives Base's result bit for bit, and later for
# finite entries (`_native_matmat_unskipped!`). For a transposed or a
# `BitMatrix` left factor, whose columns are not in memory to add, it makes
# Base's inner call itself, with concrete arguments. Any other left factor is
# summed by columns here, which vectorizes and needs none of Base's 10 KB tile
# buffers, in Base's order: over the shared dimension in blocks of
# `_native_matmat_block`, each block added in turn to a zero start and then to
# the entry. Base writes 2x2 and 3x3 products out, without the zero start, which
# only the sign of a zero shows: `-0.0` is the start that changes nothing.
@inline _native_matmat_operand(A::StridedMatrix) = _native_mul_operand(A)
@inline _native_matmat_operand(::BitMatrix) = true
@inline _native_matmat_operand(A::LinearAlgebra.AdjOrTrans) = _native_matmat_operand(parent(A))
@inline _native_matmat_operand(_) = false

const _NativeMatmatNumber = Union{Bool,Base.BitInteger64,Float16,Float32,Float64}
@inline _native_mul_matmat(A, B) = false
@inline function _native_mul_matmat(A::AbstractMatrix{TA},
        B::AbstractMatrix{TB}) where {TA<:_NativeMatmatNumber,TB<:_NativeMatmatNumber}
    isconcretetype(TA) && isconcretetype(TB) || return false
    @static if VERSION < v"1.11-"
        TA <: LinearAlgebra.BlasReal && TB <: LinearAlgebra.BlasReal && return false
    else
        TA === TB && TA <: LinearAlgebra.BlasReal && return false
        TB <: AbstractFloat && !(A isa LinearAlgebra.AdjOrTrans) || return false
    end
    _native_matmat_operand(A) && _native_matmat_operand(B) && !Base.has_offset_axes(A, B)
end

# Whether the non-allocating step sums the product itself, with `_native_matmat!`.
# That includes two BLAS types that differ on Julia 1.10: `*` converts one matrix
# there and calls BLAS, but the step has no array to convert into, and Base's
# `mul!` would reach its loop by the dispatch at run time described above.
@inline _native_mul_step_matmat(A, B) = _native_mul_matmat(A, B)
@static if VERSION < v"1.11-"
    @inline function _native_mul_step_matmat(A::AbstractMatrix{TA},
            B::AbstractMatrix{TB}) where {TA<:LinearAlgebra.BlasReal,TB<:LinearAlgebra.BlasReal}
        TA !== TB && isconcretetype(TA) && isconcretetype(TB) || return false
        _native_matmat_operand(A) && _native_matmat_operand(B) && !Base.has_offset_axes(A, B)
    end
end

# The side of the square tiles Julia 1.10 sums a product in.
@inline _native_matmat_block(types...) =
    floor(Int, sqrt(LinearAlgebra.tilebufsize / max(map(sizeof, types)..., 1)))

# Writes `A * B` into `C`, a strided matrix of its size and element type that
# aliases neither factor, for operands `_native_mul_matmat` accepts.
@inline function _native_matmat!(C::StridedMatrix{T}, A, B) where {T}
    size(A, 2) == size(B, 1) || _native_mul_dimension_error(A, B)
    @static if VERSION < v"1.11-"
        unrolled = _native_matmat_unrolled(A, B)
        A isa StridedMatrix ? _native_matmat_columns!(C, A, B, unrolled ? -zero(T) : zero(T)) :
            _native_matmat_base!(C, A, B, unrolled)
    else
        _native_matmat_unskipped!(C, A, B)
    end
end
@inline _native_matmat_unrolled(A, B) =
    size(A) == size(B) && (size(A, 1) == 2 || size(A, 1) == 3)

# The generic loop of Julia 1.11 and later, without its skip of zeros in `B`.
# For finite entries the sum is the same: adding a zero changes no entry of `C`,
# which starts at 0.0.  Beside an `Inf` or `NaN` in `A`, a zero of `B` gives
# `NaN`, as it does in BLAS, in a matrix-vector product and on Julia 1.10.  A
# function of its own for the reason given at `_native_matmat_columns!`.
@noinline function _native_matmat_unskipped!(C::StridedMatrix{T}, A, B) where {T}
    fill!(C, zero(T))
    @inbounds for j in 1:size(B, 2), k in 1:size(B, 1)
        b = B[k, j]
        @simd for i in 1:size(A, 1)
            C[i, j] = muladd(A[i, k], b, C[i, j])
        end
    end
    C
end

@inline _native_matmat_code(A) = ('N', A)
@inline _native_matmat_code(A::LinearAlgebra.AdjOrTrans) = ('T', parent(A))
@inline function _native_matmat_base!(C, A, B, unrolled)
    (tA, P), (tB, Q) = _native_matmat_code(A), _native_matmat_code(B)
    add = LinearAlgebra.MulAddMul()
    unrolled || return LinearAlgebra._generic_matmatmul!(C, tA, tB, P, Q, add)
    size(A, 1) == 2 ? LinearAlgebra.matmul2x2!(C, tA, tB, P, Q, add) :
        LinearAlgebra.matmul3x3!(C, tA, tB, P, Q, add)
end

# A function of its own: inlined into a plate's loop over its tiles, the same
# sum's reverse pass takes about six times as long.
@noinline function _native_matmat_columns!(C::StridedMatrix{T}, A, B, start) where {T}
    fill!(C, start)
    m, n = size(A)
    block = _native_matmat_block(T, eltype(A), eltype(B))
    n <= block && return _native_mul_accumulate!(C, A, B)
    column = Vector{T}(undef, m)
    @inbounds for j in 1:size(B, 2), first in 1:block:n
        fill!(column, zero(T))
        for k in first:min(first + block - 1, n)
            b = B[k, j]
            for i in 1:m
                column[i] += A[i, k] * b
            end
        end
        for i in 1:m
            C[i, j] += column[i]
        end
    end
    C
end

# Dense matrix-matrix products of one BLAS element type, from Julia 1.11 on.
# Base's `*` reaches BLAS through `gemm_wrapper!`, which also takes the transpose
# codes and keeps `_generic_matmatmul!(C, wrap(A, tA), wrap(B, tB), ...)` for
# strides BLAS cannot take.  Compiled for codes known only at run time, that
# call is dispatched at run time.  The compiler removes it where the types alone
# show that the strides fit: for a `Matrix`, for a reshaped view, as which a
# sampled matrix lies in the sampler's vector, and from Julia 1.12 on for a view
# without gaps in its columns.  It stays for a view with a step in its rows or
# columns, or with one index for its first dimension: the derivative check
# reported `runtime_generic_augfwd` and `runtime_generic_rev`, and
# `type_stability = :error` refused the gradient (snag
# `gradient-of-a-ti-07f13314`).  Where BLAS cannot take the strides, that call
# also lost the derivative of zeros in the right factor, as above.
#
# `_native_gemm!` makes Base's BLAS call, with its arguments, where BLAS takes
# the strides: `syrk!` for a matrix times its own transpose, else `gemm!`.
# Otherwise it sums as Base does, with concrete types: a product of two
# transposed matrices by rows, each a matrix-vector product, one of a transposed
# and another matrix by Base's own loop, and any other without the skip.
@inline _native_gemm_plain(::Union{Array,Base.ReshapedArray}) = true
@inline _native_gemm_plain(A::LinearAlgebra.AdjOrTrans) = _native_gemm_plain(parent(A))
@inline _native_gemm_plain(::SubArray{<:Any,<:Any,<:Any,
    <:Tuple{AbstractUnitRange,Vararg{Union{AbstractUnitRange,Integer}}}}) = VERSION >= v"1.12-"
@inline _native_gemm_plain(_) = false

@inline _native_mul_gemm(A, B) = false
@static if VERSION >= v"1.11-"
    @inline function _native_mul_gemm(
            A::Union{StridedMatrix{T},LinearAlgebra.AdjOrTrans{T,<:StridedMatrix{T}}},
            B::Union{StridedMatrix{T},LinearAlgebra.AdjOrTrans{T,<:StridedMatrix{T}}},
            ) where {T<:LinearAlgebra.BlasReal}
        _native_gemm_plain(A) && _native_gemm_plain(B) && return false
        _native_mul_operand(A) && _native_mul_operand(B) && !Base.has_offset_axes(A, B)
    end
end

@inline _native_gemm_strides(A) = stride(A, 1) == 1 && stride(A, 2) >= size(A, 1)

# Base's error for a mismatched shared dimension: `gemm_wrapper!`'s own message
# on Julia 1.11.
@noinline function _native_gemm_dimension_error(A, B)
    @static if isdefined(LinearAlgebra, :matmul_size_check_error)
        LinearAlgebra.matmul_size_check_error(size(A), size(B))
    else
        (m, n), (k, p) = size(A), size(B)
        throw(DimensionMismatch(lazy"A has dimensions ($m,$n) but B has dimensions ($k,$p)"))
    end
end

# Writes `A * B` into `C`, a strided matrix of its size and element type that
# aliases neither factor, for operands `_native_mul_gemm` accepts.
@inline function _native_gemm!(C::StridedMatrix{T}, A, B) where {T}
    size(A, 2) == size(B, 1) || _native_gemm_dimension_error(A, B)
    (isempty(A) || isempty(B)) && return fill!(C, zero(T))
    (tA, P), (tB, Q) = _native_gemv_operand(A), _native_gemv_operand(B)
    blas = _native_gemm_strides(P) && _native_gemm_strides(Q) && _native_gemm_strides(C)
    unrolled = _native_matmat_unrolled(A, B)
    # Julia 1.13 asks for the matrix's own transpose before the small sizes.
    blas && P === Q && tA != tB && (VERSION >= v"1.13-" || !unrolled) &&
        return LinearAlgebra.copytri!(
            LinearAlgebra.BLAS.syrk!('U', tA, one(T), P, zero(T), C), 'U')
    unrolled && return _native_mul_accumulate!(fill!(C, -zero(T)), A, B)
    blas && return LinearAlgebra.BLAS.gemm!(tA, tB, one(T), P, Q, zero(T), C)
    _native_gemm_generic!(C, A, B)
end
@inline _native_gemm_generic!(C, A::StridedMatrix, B) = _native_matmat_unskipped!(C, A, B)
@inline _native_gemm_generic!(C, A::LinearAlgebra.AdjOrTrans, B::StridedMatrix) =
    _native_gemm_base!(C, transpose(parent(A)), B)
@static if VERSION >= v"1.12-"
    @inline _native_gemm_base!(C, A, B) = LinearAlgebra._generic_matmatmul!(C, A, B, true, false)
else
    @inline _native_gemm_base!(C, A, B) =
        LinearAlgebra._generic_matmatmul!(C, A, B, LinearAlgebra.MulAddMul())
end
@noinline function _native_gemm_generic!(C::StridedMatrix{T}, A::LinearAlgebra.AdjOrTrans,
        B::LinearAlgebra.AdjOrTrans) where {T}
    row = Vector{T}(undef, size(C, 2))
    for i in 1:size(C, 1)
        _native_gemv!(row, parent(B), view(parent(A), :, i))
        # A sum that starts at 0.0 is never -0.0.
        @inbounds for j in 1:size(C, 2)
            C[i, j] = zero(T) + row[j]
        end
    end
    C
end

# Whether `*` converts both matrices to their common type first, as Base's `*`
# does for a `Float32` and a `Float64` matrix.  The product then mostly goes to
# BLAS, several times as fast as a loop over both types, and a view with gaps
# gets `_native_gemm!`.  The non-allocating step has no array to convert into: it
# sums with `_native_matmat!`, where Base's `mul!` would run its own loop.
@inline _native_mul_converts(A, B) = false
@static if VERSION >= v"1.11-"
    @inline function _native_mul_converts(
            A::Union{StridedMatrix{TA},LinearAlgebra.AdjOrTrans{TA,<:StridedMatrix{TA}}},
            B::Union{StridedMatrix{TB},LinearAlgebra.AdjOrTrans{TB,<:StridedMatrix{TB}}},
            ) where {TA<:LinearAlgebra.BlasReal,TB<:LinearAlgebra.BlasReal}
        TA !== TB && isconcretetype(TA) && isconcretetype(TB) || return false
        _native_mul_operand(A) && _native_mul_operand(B) && !Base.has_offset_axes(A, B)
    end
end
@inline _native_converted(::Type{T}, A) where {T} = convert(AbstractArray{T}, A)
@inline _native_converted(::Type{T}, A::LinearAlgebra.Adjoint) where {T} =
    adjoint(_native_converted(T, parent(A)))
@inline _native_converted(::Type{T}, A::LinearAlgebra.Transpose) where {T} =
    transpose(_native_converted(T, parent(A)))

# The product of two operands `_native_mul` does not sum itself.
@inline function _native_mul_unlooped(A, B)
    _native_mul_gemv(A, B) && return _native_gemv!(similar(B, size(A, 1)), A, B)
    _native_mul_gemm(A, B) && return _native_gemm!(similar(B, (size(A, 1), size(B, 2))), A, B)
    if _native_mul_converts(A, B)
        S = promote_type(eltype(A), eltype(B))
        return _native_mul_unlooped(_native_converted(S, A), _native_converted(S, B))
    end
    _native_mul_matmat(A, B) || return A * B
    T = Base.promote_op(LinearAlgebra.matprod, eltype(A), eltype(B))
    _native_matmat!(similar(B, T, (size(A, 1), size(B, 2))), A, B)
end
@inline _native_mul_unlooped(
        x::LinearAlgebra.TransposeAbsVec{T}, A::StridedMatrix{T}) where {T<:LinearAlgebra.BlasReal} =
    transpose(_native_mul_unlooped(transpose(A), parent(x)))
@inline _native_mul_unlooped(
        x::LinearAlgebra.AdjointAbsVec{T}, A::StridedMatrix{T}) where {T<:LinearAlgebra.BlasReal} =
    adjoint(_native_mul_unlooped(adjoint(A), parent(x)))

# A kernel's `*` of numbers, such as the unit-coefficient adapter `1.0 * v`,
# reaches Base through this method. With a line in this file, a row with such
# a product was not proven pure while this package measured its own coverage,
# and its least-squares plate lost its bound statistics
# (`test_bound_statistics.jl`, snag `rk-0-2-69-loses-1117c95c`).
@_without_location @inline _native_mul(args...) = *(args...)
@inline function _native_mul(A::AbstractMatrix{TA},
                             B::AbstractVecOrMat{TB}) where {TA<:Real,TB<:Real}
    _native_mul_loops(A, B) || return _native_mul_unlooped(A, B)
    T = Base.promote_op(LinearAlgebra.matprod, TA, TB)
    m = size(A, 1)
    C = B isa AbstractVector ? zeros(T, m) : zeros(T, m, size(B, 2))
    _native_mul_accumulate!(C, A, B)
end

# The one method a call of `f` with arguments of `types` can reach, when a single
# method fully covers them, else `nothing`.
function _unique_method(f, types)
    matches = Base._methods_by_ftype(Tuple{typeof(f), types...}, -1,
                                     Base.get_world_counter())
    matches !== nothing && length(matches) == 1 && only(matches).fully_covers ||
        return nothing
    only(matches).method
end

# Whether `_native_mul` with arguments of `types` is `*` itself: no method
# above takes them, so the call is `_native_mul(args...) = *(args...)`.
_native_mul_forwards(types) =
    _unique_method(_native_mul, types) === _method_of(_native_mul, Tuple{Vararg{Any}})

# Whether `op(::A, ::B)` reaches Base's product or quotient of an array and a
# number (arraymath.jl): `a * x`, `x * a`, `x / a` or `a \ x`, each
# `broadcast_preserving_zero_d(op, A, B)`. A diagonal matrix, say, has its own.
function _scalar_array_method(op, A, B)
    kinds = (A <: Number ? Number : A <: AbstractArray ? AbstractArray : nothing,
             B <: Number ? Number : B <: AbstractArray ? AbstractArray : nothing)
    op === Base.:* && kinds in ((Number, AbstractArray), (AbstractArray, Number)) ||
        op === Base.:/ && kinds == (AbstractArray, Number) ||
        op === Base.:\ && kinds == (Number, AbstractArray) || return false
    _unique_method(op, (A, B)) === _method_of(op, Tuple{kinds...})
end

# What native source lowering puts in place of AbstractFFTs' functions
# (`_native_function_replacement`): the transform with its derivative rule for a
# dense vector, else AbstractFFTs' own. The AbstractFFTs extension defines them.
function _native_rfft end
function _native_irfft end
function _native_brfft end
function _native_fft end
function _native_ifft end
function _native_bfft end

# Whether `op` is one of them. Each stands for a package's function, so equal
# plate cells share its call as they share that function's (`_shared_call_op`).
Base.@nospecializeinfer _native_transform(@nospecialize(op)) =
    op === _native_rfft || op === _native_irfft || op === _native_brfft ||
    op === _native_fft || op === _native_ifft || op === _native_bfft

# The softmax of each column of a dense matrix. The exponentials are one pass
# over the whole output: a loop per column is as short as the column, most of
# it outside vector registers when the rows are a few categories. The output is
# fresh. Other arrays, element types and dimensions keep LogExpFunctions'
# dispatch. Measured by `benchmark/near_miss/softmax_rows.jl`.
@inline _native_softmax(args...; kwargs...) = LogExpFunctions.softmax(args...; kwargs...)
@inline function _native_softmax(x::Matrix{T}; dims=:) where {T<:Union{Float32,Float64}}
    dims isa Integer && dims == 1 || return LogExpFunctions.softmax(x; dims)
    # Keep the library's empty-reduction behavior, including its errors.
    isempty(x) && return LogExpFunctions.softmax(x; dims)
    _native_softmax_columns(x)
end

@inline function _native_softmax_columns(x::Matrix{T}) where {T<:Union{Float32,Float64}}
    out = similar(x)
    rows, columns = size(x)
    for j in 1:columns
        m = @inbounds x[1, j]
        @inbounds for i in 2:rows
            m = max(m, x[i, j])
        end
        @inbounds @simd for i in 1:rows
            out[i, j] = x[i, j] - m
        end
    end
    @inbounds @simd for i in eachindex(out)
        out[i] = _native_scalar_exp(out[i])
    end
    for j in 1:columns
        total = zero(T)
        @inbounds @simd for i in 1:rows
            total += out[i, j]
        end
        @inbounds @simd for i in 1:rows
            out[i, j] /= total
        end
    end
    out
end

# The per-step output type of a scan step applied to these argument types. An
# empty sequence runs no step, so its (empty) result is typed the way Base's
# `accumulate` types one: by inference, `Any` when inference cannot tell.
_scan_step_output_type(step, argument_types...) =
    _scan_step_types(step, argument_types...)[2]

# The carry and per-step output types of one step applied to these argument
# types, each `Any` when inference cannot tell.
function _scan_step_types(step, argument_types...)
    R = Base.promote_op(step, argument_types...)
    R isa DataType && R <: Tuple && length(R.parameters) == 2 ?
        (fieldtype(R, 1), fieldtype(R, 2)) : (Any, Any)
end

# A scan runs its first step outside the loop (peels it) only when that step
# has work to do there: typing a result whose output type inference cannot
# fix, or giving the loop the carry type the first step returns when it
# differs from the seed's. When the output type is concrete and the step
# returns the seed's carry type, every step has the same types, and the loop
# starts at the first index. On Julia 1.10 Enzyme Reverse of the peeled loop
# costs 5-8% more than the same loop without the peel, for no located cause
# (`CONTRIBUTING.md`).
@inline _scan_unpeeled(::Type{C}, ::Type{T}, seed) where {C,T} =
    isconcretetype(T) && C === typeof(seed)

# The indices after a scan's peeled first step, which every native scan loop
# that peels (`_scan_unpeeled`) iterates, here and in the generated lowering.
# For a unit range they are the
# unit range that starts one later; other index collections drop the first.
# Both give the same indices. Native Enzyme reverse can fail on the
# `Iterators.drop` loop of a scan nested in another scan's step, both in one
# body: with an inner sequence that is empty and the same at every outer step,
# it raises `OutOfMemoryError` from the second outer step on. The unit-range
# loop differentiates. `benchmark/repro_enzyme_guarded_inner_loop_cache.jl`
# reproduces both with Enzyme only. On Julia 1.12 and later, registered Enzyme
# also fails the unit-range loop there: it sizes the skipped loop's reverse
# cache with a negative count (EnzymeAD/Enzyme.jl#3787,
# `benchmark/repro_enzyme_skipped_inner_loop_count.jl`). That is Enzyme's to
# repair; the indices stay as they are.
@inline _scan_rest(indices::AbstractUnitRange{<:Integer}) =
    (first(indices) + oneunit(eltype(indices))):last(indices)
@inline _scan_rest(indices) = Iterators.drop(indices, 1)

# The sequential-scan primitive `scan(xs...; init) do carry, x… end` (shared values
# captured by the step, or `Ref(shared)` operands)
# lowers to this.  `step` is the prepared 2-`want` step kernel
# `(carry, x..., shared...) -> (new_carry, output)`; the scan threads `carry`
# (seeded by `init`) over the `iterated` sequences in lockstep, one element of
# each per step, and collects the per-step outputs in an ordinary native loop.
# `iterated` and `shared` are tuples; the common
# case is a one-tuple `iterated`, and `eachindex(iterated...)` validates that
# several sequences share axes (a `DimensionMismatch` otherwise). Empty
# sequences run no step and yield an empty result. `Val(true)` is the authored
# `include_init = true`: the result is `[init, output…]` in one buffer of
# element type `promote_type(typeof(init), output type)`, exactly the value of
# `vcat([init], outputs)`, and an empty sequence yields `[init]`.
#
# An empty sequence returns an empty result (or `[init]`) without running the
# step. As in the generated native lowering (`_lower_authored_scan_native!`),
# a concrete inferred output type is the first output's type, so the result is
# allocated once with it before the emptiness test; separate allocations in
# the two arms meet in one value that Enzyme's static activity analysis
# rejects when the empty arm's is never written actively. Otherwise each arm
# allocates, typed by the first output when there is one.
# Keep this ordinary loop visible at its caller. Julia 1.13 / Enzyme's
# readonly analysis otherwise rejects local allocation stores across the call
# boundary when the differentiated closure captures its constant sequence.
@inline function _scan_loop(step, init, iterated::Tuple, shared::Tuple,
                            ::Val{false} = Val(false))
    idx = eachindex(iterated...)
    C, T = _scan_step_types(
        step, typeof(init), map(eltype, iterated)..., map(typeof, shared)...)
    result = isconcretetype(T) ? similar(first(iterated), T) : nothing
    isempty(idx) && return result === nothing ? similar(first(iterated), T) : result
    if result !== nothing && _scan_unpeeled(C, T, init)
        carry = init
        for i in idx
            carry, out = step(carry, map(xs -> xs[i], iterated)..., shared...)
            result[i] = out
        end
        return result
    end
    i1 = first(idx)
    carry, out1 = step(init, map(xs -> xs[i1], iterated)..., shared...)
    result === nothing && (result = similar(first(iterated), typeof(out1)))
    result[i1] = out1
    for i in _scan_rest(idx)
        carry, out = step(carry, map(xs -> xs[i], iterated)..., shared...)
        result[i] = out
    end
    result
end

@inline function _scan_loop(step, init, iterated::Tuple, shared::Tuple, ::Val{true})
    idx = eachindex(iterated...)
    allocate(T) = similar(first(iterated), promote_type(typeof(init), T), length(idx) + 1)
    C, T = _scan_step_types(
        step, typeof(init), map(eltype, iterated)..., map(typeof, shared)...)
    result = isconcretetype(T) ? allocate(T) : nothing
    if isempty(idx)
        result === nothing && (result = allocate(T))
        result[1] = init
        return result
    end
    if result !== nothing && _scan_unpeeled(C, T, init)
        result[1] = init
        carry, position = init, 1
        for i in idx
            carry, out = step(carry, map(xs -> xs[i], iterated)..., shared...)
            position += 1
            result[position] = out
        end
        return result
    end
    i1 = first(idx)
    carry, out1 = step(init, map(xs -> xs[i1], iterated)..., shared...)
    result === nothing && (result = allocate(typeof(out1)))
    result[1] = init
    result[2] = out1
    position = 2
    for i in _scan_rest(idx)
        carry, out = step(carry, map(xs -> xs[i], iterated)..., shared...)
        position += 1
        result[position] = out
    end
    result
end

# `scan(...; history = h0)`: the step's last argument is a read-only view of
# the result vector being written, so step `j` reads the outputs of steps
# `1:j-1` and `h0` at `j` and after. Every backend hands the step that same
# full-length vector, so a step that reads beyond `j - 1` sees `h0` on each.
# `h0` is a scalar number and fixes the result's element type; each output is
# stored converted to it. The view has no `setindex!`, and a carry holding it
# is refused, because the native view aliases the vector the scan still writes.
#
# `history = leading` (a vector) puts the given entries first: the result is
# `[leading; outputs]`, step `j` writes entry `length(leading) + j` and reads
# the leading entries and earlier outputs below it, and entries not written
# yet read `zero` of the leading entries' element type. A recurrence seeded
# with `a[1:m]` then reads its whole trajectory from one vector.
struct _ScanHistory{T,A<:AbstractVector{T}} <: AbstractVector{T}
    outputs::A
end
Base.size(h::_ScanHistory) = size(h.outputs)
Base.axes(h::_ScanHistory) = axes(h.outputs)
Base.IndexStyle(::Type{<:_ScanHistory{T,A}}) where {T,A} = IndexStyle(A)
Base.@propagate_inbounds Base.getindex(h::_ScanHistory, i::Int...) = h.outputs[i...]

_scan_history_buffer(xs, fill::Number) =
    _scan_history_refill!(similar(xs, typeof(fill)), fill)
_scan_history_buffer(xs, leading::AbstractVector) = _scan_history_refill!(
    similar(xs, eltype(leading), length(leading) + length(xs)), leading)
_scan_history_buffer(xs, columns::NamedTuple) =
    map(column -> _scan_history_buffer(xs, column), columns)

# Every call starts a history buffer the same way, fresh or recycled: the
# outputs not yet written read `fill`, or the leading entries and then zeros.
_scan_history_refill!(buffer, fill::Number) = fill!(buffer, fill)
# Over tuples: Base's `map` of two named tuples allocates where it is not inlined.
_scan_history_refill!(buffers::NamedTuple{names}, columns::NamedTuple{names}) where {names} =
    NamedTuple{names}(map(_scan_history_refill!, values(buffers), values(columns)))
function _scan_history_refill!(buffer, leading::AbstractVector)
    fill!(buffer, zero(eltype(leading)))
    copyto!(buffer, firstindex(buffer), leading, firstindex(leading), length(leading))
end
# The axes of one history column's buffer.
_scan_history_axes(xs, ::Number) = axes(xs)
_scan_history_axes(xs, leading::AbstractVector) =
    (Base.OneTo(length(leading) + length(xs)),)

# Where step outputs start in a history buffer.
_scan_history_offset(::Number) = 0
_scan_history_offset(leading::AbstractVector) = length(leading)
_scan_history_offset(columns::NamedTuple) = map(_scan_history_offset, columns)

# The element type of a history scan's result from its history value's type.
_scan_history_element(::Type{T}) where {T} = T
_scan_history_element(::Type{V}) where {V<:AbstractVector} = eltype(V)
_scan_history_result_type(::Type{T}) where {T} = Vector{_scan_history_element(T)}
function _scan_history_result_type(::Type{NamedTuple{names,types}}) where {names,types}
    NamedTuple{names,Tuple{map(_scan_history_result_type, fieldtypes(types))...}}
end

_scan_history_views(buffer::AbstractVector) = _ScanHistory(buffer)
_scan_history_views(columns::NamedTuple) = map(_scan_history_views, columns)
@inline function _scan_history_record!(buffer::AbstractVector, offset, index, output)
    buffer[offset + index] = output
    nothing
end
@inline function _scan_history_record!(buffers::NamedTuple{names}, offsets::NamedTuple{names},
                                       index, outputs::NamedTuple{names}) where {names}
    map(buffers, offsets, outputs) do buffer, offset, output
        _scan_history_record!(buffer, offset, index, output)
    end
    nothing
end

# The native position driver supplies either its first-position scratch or a
# column of the owned output stack. A plate or scan overwrites the matching
# dense buffer in full; `nothing` means allocate. Match element type and axes
# before exposing storage to the generated body.
_replicated_column_type(::Type{Array{T,N}}) where {T,N} =
    SubArray{T,N - 1,Array{T,N},
             Tuple{ntuple(_ -> Base.Slice{Base.OneTo{Int}}, N - 1)...,Int},true}
_replicated_column_admitted(::Type{Array{T,N}}, ::Type{V}) where {T,N,V} =
    N > 1 && _replicated_column_type(Array{T,N}) <: V
@inline _lane_reuse(buffer, ::Type, output_axes) = nothing
@inline @generated function _lane_reuse(buffer, ::Type{T}, output_axes::NTuple{N,Any}) where {T,N}
    # An undeclared WANT's cache is heterogeneous. Narrow it here, where the
    # allocation's element type and rank are known, before entering its loop.
    column = _replicated_column_type(Array{T,N + 1})
    quote
        if buffer isa $column
            # A destination column has the first position's shape. A later
            # shape mismatch cannot be stacked, so reject it before writing.
            # Returning the column unconditionally after that check keeps the
            # hot loop's storage concrete instead of a view/Array union.
            axes(buffer) == output_axes || throw(DimensionMismatch(
                "position outputs must have the same shape at every position"))
            buffer::$column
        else
            buffer isa Array{$T,$N} && axes(buffer) == output_axes ?
                buffer::Array{$T,$N} : nothing
        end
    end
end

# A position intermediate's lane slot (`_lower_replicated_with_ops`): a
# `Ref{Any}` that keeps the dense buffer its producer allocated at an earlier
# position, or an earlier call of a borrowed reader. The slot is reused only
# when element type and axes match; any other value allocates afresh and
# replaces it. Intermediates never leave the call, and every WANT is copied
# into the stacked result before the next position runs, so no live value is
# overwritten (as for the input lanes, `_replicated_lane`).
#
# A non-allocating program's lane slot is typed by its value's array type
# (`_nonallocating_program`): the same reuse, read concretely. A buffer of
# another type is not kept.
#
# One method serves both slots. An undeclared result's cache has no concrete
# type, so `_lane_reuse(cache, ...)` can match every method, and Julia infers
# `Any` for a call that matches more than three. The MutatingFunctions
# extension adds a method for its row destinations, which is the third.
const _LaneSlot = Union{Base.RefValue{Any},
                        Base.RefValue{Union{Nothing,A}} where {A<:Array}}
@inline function _lane_reuse(slot::_LaneSlot, ::Type{T},
                             output_axes::NTuple{N,Any}) where {T,N}
    buffer = slot[]
    buffer isa Array{T,N} && axes(buffer) == output_axes ? buffer : nothing
end
# Record a freshly allocated buffer in a slot; other recycled values (WANT
# scratch, destination columns, `nothing`) are owned by the position driver.
# A typed slot (`_nonalloc_lane_slot`) holds a dense array or a history's
# named columns, and keeps only a value of its type.
@inline _lane_keep!(recycled, value) = value
@inline _lane_keep!(slot::Base.RefValue{Any}, value) = (slot[] = value; value)
@inline _lane_keep!(slot::Base.RefValue{Union{Nothing,A}},
                    value) where {A<:Union{Array,NamedTuple}} =
    (value isa A && (slot[] = value); value)

# The intermediates of a plate cell in a position residual keep lane slots
# across cells (`_plate_nested_native!`), but the cell's result is stored by
# reference in the plate's output. A result that shares memory with a slot's
# buffer (an opaque function returned the buffer or a view of it, a container
# holds it) takes the buffer with it: the slot is emptied, so a later cell
# allocates afresh instead of overwriting a stored result.
@inline function _lane_release!(result, slots::Vararg{Base.RefValue{Any},N}) where {N}
    isbits(result) && return result
    foreach(slots) do slot
        _lane_release_slot!(result, slot)
    end
    result
end
# The plate lanes of a non-allocating program (`_nonallocating_program`),
# typed by their values' array types, are released the same way. An unused
# slot passed as `nothing` has nothing to release.
@inline function _lane_release!(result, slots::Vararg{Any,N}) where {N}
    isbits(result) && return result
    _lane_release_slots!(result, slots)
    result
end
@inline _lane_release_slots!(result, ::Tuple{}) = nothing
@inline function _lane_release_slots!(result, slots::Tuple)
    _lane_release_slot!(result, first(slots))
    _lane_release_slots!(result, Base.tail(slots))
end
@inline function _lane_release_slot!(result, slot::Base.RefValue{Any})
    buffer = slot[]
    buffer === nothing || !_lane_may_reference(result, buffer) || (slot[] = nothing)
    nothing
end
# A typed slot's check keeps the buffer's type: it is the walk RK's other typed
# buffers use (`_replicated_aliases`), compiled for that type. The walk for an
# untyped buffer (`_lane_may_reference`) looks `Base.mightalias` up at run time
# and reads a callee's untyped slots, which `type_stability = :error` refuses
# in a program that has neither (snag plate-cell-recor-79de1e13). A result that
# holds a value neither walk sees into releases the buffer in both.
@inline function _lane_release_slot!(result,
        slot::Base.RefValue{Union{Nothing,A}}) where {A<:Union{Array,NamedTuple}}
    buffer = slot[]
    buffer === nothing && return nothing
    (_lane_opaque(typeof(result)) || _replicated_aliases(buffer, result)) && (slot[] = nothing)
    nothing
end
@inline _lane_release_slot!(result, ::Nothing) = nothing
# Whether a value of type `T` may hold an array out of reach of a walk over
# arrays, tuples and named tuples: a constant of the compiled caller, as
# `_replicated_may_contain_array` is.
function _lane_opaque_type(@nospecialize(T))
    T === Union{} && return false
    T isa Union && return any(_lane_opaque_type, Base.uniontypes(T))
    T <: AbstractArray && return _lane_opaque_type(eltype(T))
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) &&
        return any(_lane_opaque_type, fieldtypes(T))
    !isbitstype(T)
end
@generated _lane_opaque(::Type{T}) where {T} = _lane_opaque_type(T)

# The lane slots of an RK-owned callee called from a position residual
# (`_lane_call`): one state per call site, kept in that site's slot. A value
# that may hold one of these buffers releases the whole state, so the next
# call starts a fresh one (`_lane_may_reference`).
struct _LaneCalleeState
    slots::Vector{Base.RefValue{Any}}
end
@inline function _lane_callee_state!(slot::Base.RefValue{Any}, n::Int)
    state = slot[]
    state isa _LaneCalleeState && length(state.slots) == n && return state
    fresh = _LaneCalleeState(Base.RefValue{Any}[Base.RefValue{Any}(nothing) for _ in 1:n])
    slot[] = fresh
    fresh
end
function _lane_state_may_reference(result, state::_LaneCalleeState)
    for slot in state.slots
        held = slot[]
        held === nothing || !_lane_may_reference(result, held) || return true
    end
    false
end

# A plate of the position residual that stores its cells keeps one
# table per lane slot of a value computed at every cell (`_CELL_TABLES`): entry
# `k` holds the buffer cell `k`'s stored result held when the plate last ran,
# or a spare. A plate at the residual's top level runs once per position, and
# its stored results are dead once the next position (or, for a borrowed
# reader, the next call) runs it again: a WANT is stored by value, as numbers
# (`_replicated_output` refuses arrays of arrays). A plate inside another
# plate's cell runs once per outer cell, and its stored results are dead once
# the next outer cell runs it again, except those the outer cell's result
# holds, which leave the table (`_lane_tables_release!`). So cell `k` takes its
# entry into the slot before computing (`_lane_cell_take!`). A result that
# holds the slot's buffer gives
# it to the entry and the slot gets the entry's spare (`_lane_cell_release!`);
# every other cell keeps reusing the slot. Only the slot is ever written, and a
# buffer leaves the table only at its own cell, so no stored result is
# overwritten while it is live. A plate whose cells' element type `T` holds no
# array (numbers, tuples of them) keeps no table: its results never hold a
# buffer, and a table lookup per cell would only cost time. `every` says
# whether the slot's value is computed at every cell, a constant of the
# compiled body (`every_cell` in `_lower_authored_plate_loop_native!`); if
# not, one computed value can serve several cells, so the slot is released
# instead, as `_lane_release!` releases it. The take receives
# `every && _replicated_may_contain_array(T)`, decided before the plate's cells.
@inline function _lane_cell_table(table::Base.RefValue{Any}, cell::Int)
    entries = table[]
    entries isa Vector{Any} || (entries = Any[]; table[] = entries)
    entries = entries::Vector{Any}
    while length(entries) < cell
        push!(entries, nothing)
    end
    entries
end
@inline function _lane_cell_take!(slot::Base.RefValue{Any}, table::Base.RefValue{Any},
                                  cell::Int, takes::Bool)
    takes || return nothing
    entries = _lane_cell_table(table, cell)
    held = @inbounds entries[cell]
    held === nothing && return nothing
    @inbounds entries[cell] = slot[]
    slot[] = held
    nothing
end
@inline function _lane_cell_release!(result, cell::Int,
        slots::Vararg{Tuple{Base.RefValue{Any},Base.RefValue{Any},Bool},N}) where {N}
    isbits(result) && return result
    foreach(slots) do (slot, table, every)
        buffer = slot[]
        (buffer === nothing || !_lane_may_reference(result, buffer)) && return
        every || return (slot[] = nothing)
        entries = _lane_cell_table(table, cell)
        @inbounds slot[] = entries[cell]
        @inbounds entries[cell] = buffer
    end
    result
end

# The outer cell's result drops every entry of the tables of the plates inside
# that cell (`_plate_nested_native!`) it may hold: the next outer cell then
# allocates afresh for that inner cell instead of overwriting a live value.
@inline function _lane_tables_release!(result,
        tables::Vararg{Base.RefValue{Any},N}) where {N}
    isbits(result) && return result
    foreach(tables) do table
        entries = table[]
        entries isa Vector{Any} || return
        for cell in eachindex(entries::Vector{Any})
            held = @inbounds entries[cell]
            held === nothing || !_lane_may_reference(result, held) ||
                (@inbounds entries[cell] = nothing)
        end
    end
    result
end

# Any other value may hold an array.
# The walk runs once per cell. It specializes on the result only: a slot's
# buffer is untyped (`Ref{Any}`), so a method specialized on it would be found
# at run time and box the result, a tuple included. Tuples and named tuples
# recurse over their field indices and arrays loop, so the walk allocates
# nothing (`any` with a closure over a heterogeneous tuple boxed every item;
# `values` and `Base.tail` build a tuple of more than 32 fields with a call
# dispatched at run time, snag namedtuple-over-fb8dab52). It is not a generated
# function: called with an untyped buffer, one is itself dispatched at run time
# (Julia 1.10 to 1.13).
_lane_may_reference(result, @nospecialize(buffer)) = true
_lane_may_reference(value::Union{Number,Char}, @nospecialize(buffer)) = !isbitstype(typeof(value))
function _lane_may_reference(result::AbstractArray, @nospecialize(buffer))
    buffer isa _LaneCalleeState && return _lane_state_may_reference(result, buffer)
    # A history's named columns (`_scan_history_columns`) share one slot.
    buffer isa NamedTuple &&
        return any(column -> _lane_may_reference(result, column), values(buffer))
    _lane_mightalias(result, buffer) && return true
    # Such an array holds what its fields do. A mutable one can hold itself.
    _hides_storage(typeof(result)) && return ismutabletype(typeof(result)) ||
        _lane_fields_may_reference(result, buffer, Val(fieldcount(typeof(result))))
    _replicated_may_contain_array(eltype(result)) || return false
    for item in result
        _lane_may_reference(item, buffer) && return true
    end
    false
end
_lane_may_reference(result::Union{Tuple,NamedTuple}, @nospecialize(buffer)) =
    _lane_fields_may_reference(result, buffer, Val(fieldcount(typeof(result))))
# Whether one of the first `N` fields may, the first one first.
@inline _lane_fields_may_reference(result, @nospecialize(buffer), ::Val{0}) = false
@inline _lane_fields_may_reference(result, @nospecialize(buffer), ::Val{N}) where {N} =
    _lane_fields_may_reference(result, buffer, Val(N - 1)) ||
    isdefined(result, N) && _lane_may_reference(getfield(result, N), buffer)
# `Base.mightalias` on the untyped buffer was found at run time on every check
# (about 110 ns, 8 % of a borrowed population read, snag
# lane-cell-take-e-45c66e49). A slot holds a dense `Array` (`_lane_reuse`),
# usually of the result's own type: those checks are compiled in.
@inline _lane_mightalias(result::A, @nospecialize(buffer)) where {A<:AbstractArray} =
    buffer isa A ? Base.mightalias(result, buffer::A) :
    buffer isa Array ? Base.mightalias(result, buffer::Array) :
    buffer isa AbstractArray && Base.mightalias(result, buffer)

# The buffer an authored plate or scan fills (`_lane_allocation`): the matching
# recycled buffer, or `allocate(args...)`, kept when `recycled` is a lane slot.
# - Not inlined, with one fixed-arity method per allocation arity. Inline, the
#   reused and the fresh buffer merge into a phi of derived data pointers in
#   the filling loop, which reverse-mode Enzyme cannot keep rooted for the
#   garbage collector; a non-inlined varargs method boxes its arguments on
#   Julia 1.10; a tuple of them stores an active array, which Enzyme rejects.
# - A lane slot of a differentiated non-allocating program (`_ad_na_program`)
#   is a `Ref{Array{T,N}}` seeded with an owned copy of the exemplar call's
#   buffer (`_ad_na_concretize_cache`), and is only read: one inline load,
#   no store, no merge. A call that may store into the slot made Enzyme cache
#   loads conservatively (about 1 µs per gradient on small models), and a
#   merged buffer lost its derivative in scans. That program keeps the
#   exemplar's shapes and element types; another one fails loudly.
# - Each allocation argument has a type parameter of its own: Julia does not
#   specialize a method on an untyped argument that holds a type (the element
#   type `similar` receives), so the allocation inferred as `Any` there.
const _LANE_ACQUIRE_ARITIES = 1:4
for arity in _LANE_ACQUIRE_ARITIES
    args = [Symbol(:allocation_argument_, i) for i in 1:arity]
    params = [Symbol(:AllocationArgument, i) for i in 1:arity]
    typed = [:($a::$P) for (a, P) in zip(args, params)]
    @eval @noinline function _lane_acquire(recycled, ::Type{T}, output_axes,
                                           allocate::F, $(typed...)) where {T,F,$(params...)}
        buffer = _lane_reuse(recycled, T, output_axes)
        buffer === nothing ? _lane_keep!(recycled, allocate($(args...))) : buffer
    end
    @eval @inline function _lane_acquire(slot::Base.RefValue{B}, ::Type{T},
            output_axes::NTuple{N,Any}, allocate::F,
            $(args...)) where {B<:Array,T,N,F}
        buffer = slot[]
        buffer isa Array{T,N} && axes(buffer) == output_axes ||
            _lane_changed(buffer, T, output_axes)
        buffer::Array{T,N}
    end
    # No buffer to offer (the position driver's `nothing`, or a lane the
    # exemplar call never filled): allocate inline, as the ordinary program.
    @eval @inline _lane_acquire(::Nothing, ::Type{T}, output_axes, allocate::F,
                                $(args...)) where {T,F} = allocate($(args...))
end

@noinline _lane_changed(buffer, ::Type{T}, output_axes) where {T} =
    throw(ArgumentError(
        "a non-allocating gradient fills each materialized value into the " *
        "buffer it prepared from the exemplar call, a $(typeof(buffer)) with " *
        "axes $(axes(buffer)); this call's value is an array of $T with axes " *
        "$output_axes. Prepare the gradient again for the new shape"))

# Destination forms of a top-level dotted call and an array slice in a
# position residual (`_lane_source_expr`). Each returns exactly the value its
# source would (`_native_broadcast_materialize`, `getindex`): a matching
# recycled buffer is overwritten in full, and otherwise the ordinary result is
# allocated and kept. Every other shape takes the ordinary path.
@inline _lane_broadcast(recycled, value) = _native_broadcast_materialize(value)
@inline _lane_broadcast(recycled,
    bc::Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{0}}) =
    _native_broadcast_materialize(bc)
@inline function _lane_broadcast(recycled,
        bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle})
    bc.axes === nothing || return _native_broadcast_materialize(bc)
    _lane_broadcast_apply(recycled, bc.style, bc.f, bc.args...)
end

@inline function _lane_broadcast_body(recycled, bc)
    ax = Base.@inline Base.Broadcast.combine_axes(bc.args...)
    ready = Base.Broadcast.instantiate(
        Base.Broadcast.Broadcasted(bc.style, bc.f, bc.args, ax))
    T = Base.Broadcast.combine_eltypes(ready.f, ready.args)
    isconcretetype(T) || return Base.materialize(ready)
    buffer = _lane_reuse(recycled, T, ax)
    (buffer === nothing || _broadcast_reads_whole(buffer, ready)) && return _lane_keep!(recycled,
        _native_broadcast_copyto!(similar(ready, T), ready))
    copyto!(buffer, ready)
end

# Compile the array work independently of its containing program. Pass its
# operands separately: passing a Broadcasted or a vararg tuple through the
# boundary would materialize that temporary on Julia 1.10.
@inline _lane_broadcast_apply(recycled, style, f, args...) =
    _lane_broadcast_body(recycled, Base.Broadcast.Broadcasted(style, f, args))
for arity in 1:4
    args = [Symbol(:argument_, i) for i in 1:arity]
    types = [Symbol(:Argument, i) for i in 1:arity]
    typed = [:($arg::$T) for (arg, T) in zip(args, types)]
    @eval @noinline function _lane_broadcast_apply(recycled, style, f::F,
            $(typed...)) where {F,$(types...)}
        _lane_broadcast_body(recycled,
            Base.Broadcast.Broadcasted(style, f, ($(args...),)))
    end
end

# Base's scalar multiplication on dense numeric arrays is an elementwise
# product. Other operand pairs keep their original multiplication method.
const _LaneNumericArray = Union{Array{<:_NativeBroadcastNumber},
    SubArray{<:_NativeBroadcastNumber,<:Any,<:Array}}
@inline _lane_mul(recycled, a, b) = _native_mul(a, b)
@inline function _lane_mul(recycled, a::_NativeBroadcastNumber, b::_LaneNumericArray)
    ndims(b) == 0 && return _native_mul(a, b)
    _lane_broadcast(recycled, _native_broadcasted(*, a, b))
end
@inline function _lane_mul(recycled, a::_LaneNumericArray, b::_NativeBroadcastNumber)
    ndims(a) == 0 && return _native_mul(a, b)
    _lane_broadcast(recycled, _native_broadcasted(*, a, b))
end

const _LaneIndex = Union{Integer,AbstractRange{<:Integer},Colon,AbstractVector{<:Integer}}
@inline _lane_getindex(recycled, A, I...) = A[I...]
# A dense array or a view of one: its non-scalar `getindex` is a fresh
# `Array{T}` of the index shape, which a copy into a matching buffer equals.
@inline function _lane_getindex(recycled,
        A::Union{Array{T},SubArray{T,<:Any,<:Array}}, I::Vararg{_LaneIndex}) where {T}
    _lane_getindex_body(recycled, A, I)
end
@inline function _lane_getindex_body(recycled, A::AbstractArray{T}, I) where {T}
    all(index -> index isa Integer, I) && return A[I...]
    # One bounds check over the indices: the checked indices then read in
    # place, as `getindex` itself reads after its own check.
    checkbounds(A, I...)
    J = to_indices(A, I)
    buffer = _lane_reuse(recycled, T, Base.index_shape(J...))
    buffer === nothing && return _lane_keep!(recycled, @inbounds A[I...])
    copyto!(buffer, @inbounds view(A, J...))
end

# The common index arities use the same boundary without packing the indices
# at the caller. Other arities retain the inline path above.
for arity in 1:4
    indices = [Symbol(:index_, i) for i in 1:arity]
    typed = [:($index::_LaneIndex) for index in indices]
    scalar = [:($index::Integer) for index in indices]
    @eval @inline _lane_getindex(recycled,
        A::Union{Array{T},SubArray{T,<:Any,<:Array}}, $(scalar...)) where {T} =
        A[$(indices...)]
    @eval @noinline function _lane_getindex(recycled,
            A::Union{Array{T},SubArray{T,<:Any,<:Array}}, $(typed...)) where {T}
        _lane_getindex_body(recycled, A, ($(indices...),))
    end
end

# A slice that a dotted call reads as one of its operands, `f.(x[k])` or
# `a .* x[k]` (`_lane_gather_operand`). The broadcast materializes its result
# before anything else runs, so a dense array's slice is read in place: a
# checked view has the slice's axes, element type and values, and throws the
# `BoundsError` the slice throws. The broadcast unaliases a view from the
# buffer it fills (`Base.Broadcast.preprocess`). A dense array is an `Array`,
# a view of one, or a reshape of either: RKPPL's matrix latent
# `reshape(view(u, r), n, k)` is one, and its column `z[:, 1]` was copied on
# every call (snag fixed-matrix-col-e6c5dca3). A scalar index and any other
# array keep `getindex`.
const _LaneDenseParent = Union{Array,SubArray{<:Any,<:Any,<:Array}}
const _LaneDenseArray = Union{_LaneDenseParent,
    Base.ReshapedArray{<:Any,<:Any,<:_LaneDenseParent}}
@inline _lane_gathered(A, I...) = A[I...]
@inline function _lane_gathered(A::_LaneDenseArray, I::Vararg{_LaneIndex})
    all(index -> index isa Integer, I) && return A[I...]
    if A isa SubArray && length(I) == ndims(A)
        # Keep the existing view as the parent. Flattening it with `view`
        # indexes its parent indices, allocating a new index vector for a
        # gather such as `view(x, 2:n)[rows]`. The nested view reads the same
        # entries without that copy. One index per dimension needs no parent
        # reshape; other arities keep Base.view's normalization below.
        J = map(index -> Base.unalias(A, index), to_indices(A, I))
        checkbounds(A, J...)
        return Base.SubArray(A, J)
    end
    view(A, I...)
end

# `reduce(vcat, A)` (`_lane_source_expr`). For a vector of dense vectors,
# Base's method allocates `similar(A[1], T, n)`, a `Vector{T}` of the promoted
# element type and the total length, and copies the cells in order
# (`Base._typed_vcat!`); a matching recycled buffer is filled the same way.
# Any other argument, no cells (whose Base call throws) and a cell that may
# share memory with the buffer take Base's call.
@inline _lane_reduce_vcat(recycled, A) = reduce(vcat, A)
@inline function _lane_reduce_vcat(recycled,
        A::AbstractVector{<:Union{Array{<:Any,1},SubArray{<:Any,1,<:Array}}})
    isempty(A) && return reduce(vcat, A)
    T = mapreduce(eltype, promote_type, A)
    n = 0
    for cell in A
        n += length(cell)
    end
    buffer = _lane_reuse(recycled, T, (Base.OneTo(n),))
    buffer === nothing && return _lane_keep!(recycled, reduce(vcat, A))
    for cell in A
        Base.mightalias(cell, buffer) && return _lane_keep!(recycled, reduce(vcat, A))
    end
    Base._typed_vcat!(buffer, A)
end

# Base.stack of dense numeric vectors inserts a new axis for the cells.
# Base handles the first allocation, empty inputs and incompatible shapes.
@inline _lane_stack(recycled, cells, dims) = stack(cells; dims)
function _lane_stack(recycled, cells::Vector{Vector{T}}, dims::Int) where {T<:_NativeBroadcastNumber}
    isempty(cells) && return stack(cells; dims)
    n = length(first(cells))
    shape = dims == 1 ? (length(cells), n) : (n, length(cells))
    buffer = _lane_reuse(recycled, T, map(Base.OneTo, shape))
    buffer === nothing && return _lane_keep!(recycled, stack(cells; dims))
    for cell in cells
        if length(cell) != n || Base.mightalias(cell, buffer)
            return _lane_keep!(recycled, stack(cells; dims))
        end
    end
    if dims == 1
        for (i, cell) in enumerate(cells)
            @inbounds for j in eachindex(cell)
                buffer[i, j] = cell[j]
            end
        end
    else
        for (i, cell) in enumerate(cells)
            copyto!(buffer, (i - 1) * n + 1, cell, 1, n)
        end
    end
    buffer
end

# `vcat(args...)` of the native body (`_native_vcat`), nested in a position
# residual's source, as in `vcat(0.0, x[k])`. Numbers and dense vectors of a
# bits element type fill a matching recycled `Vector`, operand by operand, as
# `_native_vcat` fills its fresh one; any other operands, and an operand that
# may share memory with the buffer, take `_native_vcat`.
@inline _lane_vcat(recycled, args::Vararg{Any,N}) where {N} =
    _operands_call(_native_vcat, args)
@inline function _lane_vcat(recycled, a::_NativeColumnOperand,
                            rest::Vararg{_NativeColumnOperand,N}) where {N}
    args = _operands_tuple(a, rest)
    T = _native_cat_eltype(args)
    isbitstype(T) || return _operands_call(_native_vcat, args)
    n = _native_cat_height_sum(args)
    buffer = _lane_reuse(recycled, T, (Base.OneTo(n),))
    buffer === nothing && return _lane_keep!(recycled, _operands_call(_native_vcat, args))
    _lane_vcat_aliases(buffer, args) &&
        return _lane_keep!(recycled, _operands_call(_native_vcat, args))
    _native_vcat_copy!(buffer, n, 0, args)
end
@inline @generated _lane_vcat_aliases(buffer, args::Tuple) =
    Expr(:block, [:($a isa AbstractArray && Base.mightalias($a, buffer) && return true)
                  for a in _operand_fields(args)]..., false)

# `zeros`, `ones` and `fill` of integer dimensions in a lazy-branch arm
# (`_lane_source_expr`): Base's fresh array, or a matching recycled buffer
# filled with the same element. Other arguments (dimension tuples, a negative
# dimension's error) take Base's call.
@inline _lane_zeros(recycled, args...) = zeros(args...)
@inline _lane_zeros(recycled, dims::Vararg{Integer}) = _lane_zeros(recycled, Float64, dims...)
@inline _lane_zeros(recycled, ::Type{T}, dims::Vararg{Integer}) where {T} =
    _lane_filled(recycled, zeros, zero(T), T, dims)
@inline _lane_ones(recycled, args...) = ones(args...)
@inline _lane_ones(recycled, dims::Vararg{Integer}) = _lane_ones(recycled, Float64, dims...)
@inline _lane_ones(recycled, ::Type{T}, dims::Vararg{Integer}) where {T} =
    _lane_filled(recycled, ones, one(T), T, dims)
@inline _lane_fill(recycled, args...) = fill(args...)
@inline _lane_fill(recycled, value::Number, dims::Vararg{Integer}) =
    _lane_filled(recycled, fill, value, typeof(value), dims)
@inline function _lane_filled(recycled, make::F, value, ::Type{T}, dims) where {F,T}
    fresh() = make === fill ? fill(value, dims...) : make(T, dims...)
    all(d -> d >= 0, dims) || return fresh()
    buffer = _lane_reuse(recycled, T, map(d -> Base.OneTo(Int(d)), dims))
    buffer === nothing && return _lane_keep!(recycled, fresh())
    fill!(buffer, value)
end

_scan_history_buffer(recycled, xs, fill::Number) = _scan_history_refill!(
    _lane_acquire(recycled, typeof(fill), _scan_history_axes(xs, fill),
                  _scan_history_buffer, xs, fill), fill)
_scan_history_buffer(recycled, xs, leading::AbstractVector) = _scan_history_refill!(
    _lane_acquire(recycled, eltype(leading), _scan_history_axes(xs, leading),
                  _scan_history_buffer, xs, leading), leading)
# A history of named columns, `history = (alpha = 0.0, scaled = 0.0)`, keeps the
# named tuple of its column vectors in one lane slot, and each column is
# refilled as a one-column history's buffer is.
_scan_history_buffer(recycled, xs, columns::NamedTuple) =
    _scan_history_refill!(_scan_history_columns(recycled, xs, columns), columns)
_scan_history_buffer(recycled, xs, fill) = _scan_history_buffer(xs, fill)

# The type `_scan_history_buffer(xs, columns)` returns for a vector `xs`, as a
# constant, so the slot's checks compile away.
@generated _scan_history_columns_type(::Type{C}) where {C<:NamedTuple} =
    _scan_history_result_type(C)
_scan_history_columns_fit(buffers::NamedTuple{names}, xs,
                          columns::NamedTuple{names}) where {names} =
    all(values(map((buffer, column) -> axes(buffer) == _scan_history_axes(xs, column),
                   buffers, columns)))

# As `_lane_acquire` for one buffer: not inlined where a fresh and a reused
# value can meet, kept when `recycled` is a `Ref{Any}` lane slot, and only
# read from the concretely typed slot of a differentiated program.
@noinline function _scan_history_columns(recycled, xs, columns::NamedTuple)
    buffers = _lane_reuse_columns(recycled, xs, columns)
    buffers === nothing ? _lane_keep!(recycled, _scan_history_buffer(xs, columns)) : buffers
end
@inline _scan_history_columns(::Nothing, xs, columns::NamedTuple) =
    _scan_history_buffer(xs, columns)
@inline function _scan_history_columns(slot::Base.RefValue{B}, xs,
                                       columns::NamedTuple) where {B<:NamedTuple}
    buffers = slot[]
    buffers isa _scan_history_columns_type(typeof(columns)) &&
        _scan_history_columns_fit(buffers, xs, columns) ||
        _lane_columns_changed(buffers, xs, columns)
    buffers
end
@inline _lane_reuse_columns(recycled, xs, columns) = nothing
@inline function _lane_reuse_columns(slot::Base.RefValue{Any}, xs, columns::NamedTuple)
    B = _scan_history_columns_type(typeof(columns))
    buffers = slot[]
    buffers isa B && _scan_history_columns_fit(buffers, xs, columns) ? buffers::B : nothing
end
# A non-allocating program's slot typed by the columns' type
# (`_nonalloc_lane_slot`): the same reuse, read concretely. Read from a
# `Ref{Any}`, the columns inferred as `Any`, and a preparation with
# `type_stability = :error` refused the program.
@inline function _lane_reuse_columns(slot::Base.RefValue{Union{Nothing,A}}, xs,
                                     columns::NamedTuple) where {A<:NamedTuple}
    B = _scan_history_columns_type(typeof(columns))
    buffers = slot[]
    buffers isa B && _scan_history_columns_fit(buffers, xs, columns) ? buffers::B : nothing
end
@noinline _lane_columns_changed(buffers, xs, columns) = throw(ArgumentError(
    "a non-allocating gradient fills a history's columns into the buffers it " *
    "prepared from the exemplar call, a $(typeof(buffers)) with axes " *
    "$(map(axes, buffers)); this call's history `$(columns)` runs over " *
    "$(length(xs)) steps. Prepare the gradient again for the new shape"))
_scan_history_buffer(xs, fill) = throw(ArgumentError(
    "a scan's `history =` value must be a number (it fills the outputs not yet " *
    "written and fixes their element type), a vector of leading entries, " *
    "or a named tuple of these column specifications; " *
    "got a $(typeof(fill))"))

_scan_holds_history(::Type{<:_ScanHistory}) = true
_scan_holds_history(T::DataType) = (T <: Tuple || T <: NamedTuple) &&
    any(_scan_holds_history, fieldtypes(T))
_scan_holds_history(::Type) = false
@generated function _scan_history_carry(carry)
    _scan_holds_history(carry) ? :(throw(ArgumentError(
        "a `history =` scan step returned its history in the carry; the history " *
        "is read-only and valid only during its step. Carry the values it needs " *
        "instead."))) : :carry
end

function _scan_history_loop(step, init, fill, iterated::Tuple, shared::Tuple)
    idx = eachindex(iterated...)
    result = _scan_history_buffer(first(iterated), fill)
    offset = _scan_history_offset(fill)
    earlier = _scan_history_views(result)
    isempty(idx) && return result
    # The result's element type is the history's, so only the carry needs the
    # first step (`_scan_unpeeled`).
    C, _ = _scan_step_types(step, typeof(init), map(eltype, iterated)...,
                            map(typeof, shared)..., typeof(earlier))
    if C === typeof(init)
        carry = init
        for i in idx
            carry, out = step(carry, map(xs -> xs[i], iterated)..., shared..., earlier)
            carry = _scan_history_carry(carry)
            _scan_history_record!(result, offset, i, out)
        end
        return result
    end
    i1 = first(idx)
    carry, out1 = step(init, map(xs -> xs[i1], iterated)..., shared..., earlier)
    carry = _scan_history_carry(carry)
    _scan_history_record!(result, offset, i1, out1)
    for i in _scan_rest(idx)
        carry, out = step(carry, map(xs -> xs[i], iterated)..., shared..., earlier)
        carry = _scan_history_carry(carry)
        _scan_history_record!(result, offset, i, out)
    end
    result
end

# Lazy scalar control: inactive singular/overflowing transitions must not run.
@inline _recurrence_branch(pred, yes, no, args) = pred ? yes(args...) : no(args...)

"""
    _KernelBranch{CI,TI,EI}(call, condition, then_arm, else_arm)

A recipe whose authored right-hand side is a top-level lazy branch
(`c ? a : b`, `if`/`elseif`/`else`, `&&`, `||`) keeps that structure as
metadata beside its ordinary body. Calling it runs `call`, the authored
branch over every recipe argument — exactly the closure an unstructured
recipe would carry — so every lowering that treats the enclosing
`_KernelSourceOp` as opaque is unchanged. The parts are closures over their
OWN free ports, selected from the recipe's ordered arguments by the position
tuples `CI`/`TI`/`EI`; a nested branch arm is itself a `_KernelBranch` over
every argument. Plate partial evaluation reads them. A condition whose ports
are all bound data is evaluated per lane at preparation. A returned vector of
simple arithmetic can read those choices in one loop. Otherwise the plate
splits into one plate per taken arm, or with `branch_arms = :all` into one plate
per arm, over no lanes for an arm no lane takes (`_partition_plate_recipe`). Under
`:all`, a cell with two or more such branches side by side stays one plate
whose loop decides each per lane, so its program grows with the branches, not
with the combinations of their arms.

In a plate cell, a leaf arm may also carry its own graph, `then_spec` /
`else_spec`: a `KernelSpec` over the arm's ports (by name) whose one output is
the arm's value, authored as a cell body would be (`nothing` otherwise). The
native plate lowering reads them when the condition reads only shared
operands: the condition is decided once per call and the cells run the taken
arm's graph, whose shared recipes are hoisted above the cell loop like any
other cell invariant (`_plate_shared_branch`).
"""
struct _KernelBranch{CI,TI,EI,F,C,T,E}
    call::F
    condition::C
    then_arm::T
    else_arm::E
    # Cold lowering metadata, untyped: prepared operation tables carry this
    # branch, and a graph in its type would be compiled with every program.
    then_spec::Any
    else_spec::Any
end
_KernelBranch(ci::Val, ti::Val, ei::Val, call, condition, then_arm, else_arm) =
    _KernelBranch(ci, ti, ei, call, condition, then_arm, else_arm, nothing, nothing)
# Built once per authored branch, so assemble it without compiling a
# constructor per closure type (as `_KernelSourceOp` does).
Base.@nospecializeinfer function _KernelBranch(
        @nospecialize(ci::Val), @nospecialize(ti::Val), @nospecialize(ei::Val),
        @nospecialize(call), @nospecialize(condition), @nospecialize(then_arm),
        @nospecialize(else_arm), @nospecialize(then_spec), @nospecialize(else_spec))
    T = _KernelBranch{_val_parameter(ci), _val_parameter(ti), _val_parameter(ei),
                      typeof(call), typeof(condition), typeof(then_arm),
                      typeof(else_arm)}
    _kernel_new_instance(T, (call, condition, then_arm, else_arm,
                             then_spec, else_spec))::_KernelBranch
end
# Forwarded positionally and inlined (`Vararg{Any,N}` specializes on the
# count; a merely forwarded `args...` is left unspecialized and boxes the
# arguments as one tuple): the table holds the branch itself, which the
# generated body calls directly.
@inline @generated function (branch::_KernelBranch)(args::Vararg{Any,N}) where {N}
    forwarded = Any[:(getfield(args, $index)) for index in 1:N]
    :(Base.@inline getfield(branch, :call)($(forwarded...)))
end

# A `_KernelBranch` as plain data, which a graphics card can hold (`_without_plans`):
# what generated code reads and calls, without the two graphs that only lowering reads.
struct _PlainBranch{F,C,T,E}
    call::F
    condition::C
    then_arm::T
    else_arm::E
end
@inline (branch::_PlainBranch)(args::Vararg{Any,N}) where {N} = Base.@inline getfield(branch, :call)(args...)

"""
    _KernelSplit{S}(call, wholes, splits, root)

An authored expression (a fused recipe's right-hand side, or one leaf arm of a
`_KernelBranch`) whose strict subexpressions read fewer of its arguments than
their enclosing expression keeps those subexpressions as metadata beside its
ordinary body. Under some `bound=` binding each could read only bound data
while the expression around it does not. Calling it runs `call`, the authored
expression over every argument, so every lowering that treats the enclosing
`_KernelSourceOp` as opaque is unchanged.

`S` is `(ports, root, nodes)`: the expression's argument names in order, the
root's `(direct, kids)` and, for each split node in post-order,
`(own, direct, kids)`. `own` are the argument positions the node's whole
subexpression reads, `direct` those it reads outside its nested split nodes,
and `kids` the indices of those nested nodes. `wholes[i]` evaluates node `i`
from its `own` arguments. `splits[i]` (`nothing` for a node without kids)
evaluates it from its `direct` arguments followed by its kids' values, and
`root` evaluates the whole expression from the root's `direct` arguments
followed by the root kids' values. Plate partial evaluation reads them
(`_partial_split_recipes`): a node whose arguments are all bound data becomes
its own recipe there, so preparation evaluates it once per lane.
"""
struct _KernelSplit{S,F,W,P,R,I,Q,L}
    call::F
    wholes::W
    splits::P
    root::R
    # Cold source companions for the optional factor decomposition. They
    # preserve its ignore-mode policy without changing ordinary split choices.
    ignored::I
    factors::Q
    # Optional decomposition of a selected arm with closed numerical operands.
    literals::L
end
# Built once per authored recipe, of a new concrete type each time: construct
# it without compiling its constructor per type, as `_KernelSourceOp` does.
Base.@nospecializeinfer function _KernelSplit(@nospecialize(spec::Val), @nospecialize(call),
                                              @nospecialize(wholes::Tuple),
                                              @nospecialize(splits::Tuple),
                                              @nospecialize(root),
                                              @nospecialize(ignored = nothing),
                                              @nospecialize(factors = nothing),
                                              @nospecialize(literals = nothing))
    T = _KernelSplit{_val_parameter(spec), typeof(call), typeof(wholes),
                     typeof(splits), typeof(root), typeof(ignored), typeof(factors), typeof(literals)}
    _kernel_new_instance(T, (call, wholes, splits, root, ignored, factors, literals))::_KernelSplit
end
_kernel_split_spec(::_KernelSplit{S}) where {S} = S
# Source readers of the whole expression (destination forms, nonallocating
# decomposition) read the authored closure the split metadata wraps.
Base.@nospecializeinfer _source_record(@nospecialize(split::_KernelSplit)) =
    _source_record(getfield(split, :call))
# Forwarded positionally and inlined, as a source record's call forwards.
@inline @generated function (split::_KernelSplit)(args::Vararg{Any,N}) where {N}
    forwarded = Any[:(getfield(args, $index)) for index in 1:N]
    :(Base.@inline split.call($(forwarded...)))
end

"""
    _KernelSplitApply{P}(split)

A split expression (`_KernelSplit`) evaluated with some of its nodes supplied
as values: its arguments are the expression's own, followed by one value per
supplied node. `P` holds the root's kids in order, each `(:value, j)` (the
`j`-th supplied value), `(:whole, k)` (node `k` from its own arguments) or
`(:split, k, kids)` (node `k` from its direct arguments and its kids, given
the same way). Everything else is computed exactly where the authored
expression computes it, so a lazy arm holding the expression still runs only
when taken.
"""
struct _KernelSplitApply{P,S}
    split::S
end
_KernelSplitApply(::Val{P}, split::S) where {P,S} = _KernelSplitApply{P,S}(split)
function _split_apply_body(plan, spec, split, arg, wrap)
    ports, root, nodes = spec
    count = length(ports)
    function node(part)
        part[1] === :value && return arg(count + part[2])
        k = part[2]
        part[1] === :whole && return wrap(:(getfield(getfield($split, :wholes), $k)(
            $(map(arg, nodes[k][1])...))))
        wrap(:(getfield(getfield($split, :splits), $k)(
            $(map(arg, nodes[k][2])...), $(map(node, part[3])...))))
    end
    wrap(:(getfield($split, :root)($(map(arg, root[1])...), $(map(node, plan)...))))
end
@inline @generated function (apply::_KernelSplitApply{P,S})(args::Vararg{Any,N}) where {P,S,N}
    _split_apply_body(P, S.parameters[1], :(getfield(apply, :split)),
        i -> :(getfield(args, $i)), call -> :(Base.@inline $call))
end
Base.@nospecializeinfer _source_record(@nospecialize(apply::_KernelSplitApply)) =
    _source_record(getfield(apply, :split))

# One arm of a `_KernelBranchCall`: its operation over the arguments at `I`.
struct _KernelArm{I,F}
    f::F
end
@inline @generated function (arm::_KernelArm{I})(args::Vararg{Any,N}) where {I,N}
    :(Base.@inline getfield(arm, :f)($((:(getfield(args, $i)) for i in I)...)))
end

"""
    _KernelBranchCall{CI,TI,EI,Names}(condition, then_arm, else_arm)

The lazy branch of a `_KernelBranch` whose arms preparation rebuilt: the
condition over the arguments at `CI`, then exactly one arm through
`_recurrence_branch` (the native ternary). `Names` are its arguments' names in the recipe's readable source.
"""
struct _KernelBranchCall{CI,TI,EI,Names,C,T,E}
    condition::C
    then_arm::T
    else_arm::E
end
_KernelBranchCall(::Val{CI}, ::Val{TI}, ::Val{EI}, ::Val{Names}, condition::C,
                  then_arm::T, else_arm::E) where {CI,TI,EI,Names,C,T,E} =
    _KernelBranchCall{CI,TI,EI,Names,C,T,E}(condition, then_arm, else_arm)
# The body of a `_KernelBranchCall` over the arguments at `P`. A native `Bool`
# condition takes one arm with the ternary `_recurrence_branch` would apply,
# and an arm that is itself a rebuilt branch is expanded in place rather than
# entered through this generated method again: Julia 1.10's inference widens a
# recursive call of one method with a different signature, so nested rebuilt
# branches would otherwise make the whole cell infer `Any` (and native Reverse
# then meets a dynamic call). Any other condition keeps `_recurrence_branch`.
function _branch_call_body(b, @nospecialize(B), P, path)
    CI, TI, EI = B.parameters[1], B.parameters[2], B.parameters[3]
    T, E = fieldtype(B, :then_arm), fieldtype(B, :else_arm)
    c = Symbol("##branch_condition#", path)
    read(positions) = Any[:(getfield(args, $(P[i]))) for i in positions]
    then_arm, else_arm = :(getfield($b, :then_arm)), :(getfield($b, :else_arm))
    arms = :(_recurrence_branch($c, _KernelArm{$TI,$T}($then_arm),
        _KernelArm{$EI,$E}($else_arm), ($(read(eachindex(P))...),)))
    quote
        $c = getfield($b, :condition)($(read(CI)...))
        $c isa Bool ? ($c ? $(_branch_arm_body(then_arm, T, Tuple(P[i] for i in TI), path * "t")) :
                            $(_branch_arm_body(else_arm, E, Tuple(P[i] for i in EI), path * "e"))) :
            $arms
    end
end
function _branch_arm_body(arm, @nospecialize(A), P, path)
    if A <: Union{_KernelBranch,_PlainBranch} && fieldtype(A, :call) <: _KernelBranchCall
        return _branch_call_body(:(getfield($arm, :call)), fieldtype(A, :call), P, path)
    end
    :(Base.@inline $arm($((:(getfield(args, $i)) for i in P)...)))
end
@inline @generated function (b::_KernelBranchCall{CI,TI,EI})(args::Vararg{Any,N}) where {CI,TI,EI,N}
    _branch_call_body(:b, b, Tuple(1:N), "")
end

"""
    _KernelReduction{II,XI,KI,AI}(call, iterator, init, step, index, array,
                                   step_in, step_out)

A recipe whose authored right-hand side is a top-level unfiltered generator
sum with `init`, `sum(term for j in iterator; init = x)`, whose term either
reads one shared vector through Base's total gather (`get(A, K, D)`) or is
plain arithmetic (`_kernel_fold_arithmetic`), keeps its parts as metadata
beside its ordinary body. Calling it runs `call`, the authored expression over
every recipe argument, so every lowering that treats the enclosing
`_KernelSourceOp` as opaque is unchanged.

The native plate lowering reads the parts (`_lower_authored_plate_native!`):
when the iterator (and `A`) are plate invariants it runs the sum fold-outer —
one pass over the cells per element `j`, each cell accumulating
`Base.add_sum(acc, term)` in the authored order. For a gathered sum
(dose-outer) whose gather index advances by exactly one per cell, each pass
splits at the window where `K` is in range, reading `A` there without the
bounds test and using `D` outside it.
`iterator`/`init`/`array` are closures over their OWN ports, selected from
the recipe's ordered arguments by the position tuples `II`/`XI`/`AI`;
`index` takes `j` and the ports `KI`; the steps take the accumulator, `j`
(and `step_in` the gathered value) followed by every recipe argument. A
gather-free sum has empty `KI`/`AI` and `nothing` for `index`, `array`,
`step_in` and `step_out`.
"""
struct _KernelReduction{II,XI,KI,AI,F,IT,IN,ST,IX,AR,SI,SO}
    call::F
    iterator::IT
    init::IN
    step::ST
    index::IX
    array::AR
    step_in::SI
    step_out::SO
end
_KernelReduction(::Val{II}, ::Val{XI}, ::Val{KI}, ::Val{AI}, call::F,
                 iterator::IT, init::IN, step::ST, index::IX, array::AR,
                 step_in::SI, step_out::SO) where
        {II,XI,KI,AI,F,IT,IN,ST,IX,AR,SI,SO} =
    _KernelReduction{II,XI,KI,AI,F,IT,IN,ST,IX,AR,SI,SO}(
        call, iterator, init, step, index, array, step_in, step_out)
# The authored body carries a loop, which Julia's inlining heuristic refuses;
# inline it at this call site as `_kernel_source_call` inlines the wrapper.
@inline (reduction::_KernelReduction)(args::Vararg{Any,N}) where {N} =
    @inline reduction.call(args...)

# Inference of nested source operations. A recipe whose source inlines another
# kernel's endpoint (a plate cell `normal(mu, s).logpdf(y)`) embeds that
# kernel's source operations, so one call runs `(op::_KernelSourceOp)(...)`,
# `_kernel_source_call`, the source function and the authored closure, which
# calls the embedded operation through the same methods again. Julia's
# inference treats a caller-to-callee method edge that recurs on its stack as
# possible unbounded recursion: Julia 1.10 compares the inner call with the
# callee's declared `Vararg` signature, which every concrete multi-argument call
# exceeds, and widens it. The inner result, the cell, and a fused plate total
# then infer as `Any`, with a boxed value and an uninlined call per cell, and
# the enclosing kernel's code is cached that way. Only after the inner operation
# was compiled at top level, as a dynamic call from that first kernel does, did
# a later identical kernel infer concretely, so whichever kernel a process
# compiled first stayed slow (snag `first-prepared-s-e848620b`: 5 µs and 87
# allocations against 0.3 µs and 6 per sampler gradient, primal and Enzyme
# alike, on Julia 1.10 and, for other cells, 1.12).
#
# Nesting distinct source operations terminates: an operation embeds only
# operations that already exist, so each level holds a different callable
# type. `recursion_relation` tells inference that such an edge is well founded.
# The same callable again, or one whose type contains its caller's, keeps
# Julia's default limiting.
_source_callable_type(@nospecialize(T)) = false
_source_callable_type(::Type{<:Union{_KernelSourceOp,_KernelSource,
                                     _KernelBranch,_KernelReduction}}) = true

# The callee a source-call signature runs: its first source-callable parameter
# (the called object, or the operation `_kernel_source_call` forwards).
function _source_call_identity(@nospecialize(sig))
    tuple = Base.unwrap_unionall(sig)
    tuple isa DataType || return nothing
    for parameter in tuple.parameters
        parameter isa DataType && _source_callable_type(parameter) &&
            return parameter
    end
    return nothing
end

function _type_mentions(@nospecialize(T), @nospecialize(target),
                        seen::Base.IdSet{Any} = Base.IdSet{Any}())
    T === target && return true
    T isa DataType || return false
    T in seen && return false
    push!(seen, T)
    for parameter in T.parameters
        _type_mentions(parameter, target, seen) && return true
    end
    return false
end

# Called by inference with the recurring method, the callee method used for
# its limit heuristics, the new call signature, and the signature of the
# earlier frame of the same method; `true` means the recursion is well founded.
function _source_call_recursion_well_founded(
        @nospecialize(method), @nospecialize(callee),
        @nospecialize(sig), @nospecialize(parent_sig))
    inner = _source_call_identity(sig)
    outer = _source_call_identity(parent_sig)
    (inner === nothing || outer === nothing) && return false
    return inner !== outer && !_type_mentions(inner, outer)
end

# Every method a nested source operation re-enters. Run once all of them are
# defined (`ReactiveKernels.jl`, before the precompile workload).
function _mark_source_call_recursion!()
    hasfield(Method, :recursion_relation) || return nothing
    methods_to_mark = Method[
        which(Tuple{_KernelSourceOp,Vararg{Any}}),
        which(Tuple{_KernelSource,Vararg{Any}}),
        which(Tuple{_KernelBranch,Vararg{Any}}),
        which(Tuple{_KernelReduction,Vararg{Any}}),
        which(Tuple{_IgnoredThrowFunction,Vararg{Any}}),
        methods(_kernel_source_call)...,
        methods(_ignored_throw_call)...,
        _signature_call_methods(_KernelSignatureCallable)...,
        _signature_call_methods(_CompiledHelper)...,
        methods(_kernel_signature_invoke)...,
    ]
    for method in methods_to_mark
        method.recursion_relation = _source_call_recursion_well_founded
    end
    return nothing
end

# Whether a plate's fold-outer lowering of `reduction` keeps the authored
# semantics for these types: a concrete accumulator type `T` that the seed and
# every step return unchanged and, for a gathered sum, an `Int` gather index
# and a `Vector` gather source (or a contiguous column of a dense matrix). `S`
# is the tuple of the recipe's per-cell argument types. Everything here is a
# type computation, folded when the plate body is compiled.
@generated function _plate_reduction_ready(
        reduction::_KernelReduction{II,XI,KI,AI,F,IT,IN,ST,IX}, ::Type{T},
        ::Type{S}) where {II,XI,KI,AI,F,IT,IN,ST,IX,T,S<:Tuple}
    types = Any[fieldtype(S, i) for i in 1:fieldcount(S)]
    select(positions) = Any[types[i] for i in positions]
    promote = GlobalRef(Base, :promote_op)
    fold = quote
        isconcretetype($T) || return false
        iterator_type = $promote(reduction.iterator, $(select(II)...))
        element = eltype(iterator_type)
        isconcretetype(element) || return false
        $promote(reduction.init, $(select(XI)...)) === $T || return false
        $promote(reduction.step, $T, element, $(types...)) === $T || return false
    end
    IX === Nothing && return quote
        $fold
        true
    end
    quote
        $fold
        $promote(reduction.index, element, $(select(KI)...)) === Int || return false
        source = $promote(reduction.array, $(select(AI)...))
        _plate_dense_source(source) || return false
        $promote(reduction.step_in, $T, element, eltype(source), $(types...)) === $T ||
            return false
        $promote(reduction.step_out, $T, element, $(types...)) === $T
    end
end
# Whether the coefficient-outer lowering of an `evalpoly(x, c)` cell keeps
# Base's semantics for these types: a concrete cell type `T` that the seed
# `c[end]` already has and every `muladd(x, acc, c[i])` keeps, coefficients in
# an `AbstractVector` (a tuple keeps Base's unrolled method), a one-axis
# domain, and an `x` that is not `Complex` (Base evaluates a complex `x` with
# a different recurrence, `_evalpoly(z::Complex, p)`). Folded when the plate
# body is compiled.
@generated function _plate_evalpoly_ready(::Type{T}, ::Type{X}, ::Type{C},
                                          output_axes) where {T,X,C}
    output_axes <: Tuple{Any} && C <: AbstractVector && !(X <: Complex) ||
        return false
    quote
        isconcretetype($T) && eltype($C) === $T &&
            $(GlobalRef(Base, :promote_op))($(GlobalRef(Base, :muladd)), $X, $T, $T) === $T
    end
end
# Whether a scan's strip region can run over views of its outer lanes: every
# lane and every other scan sequence is a vector over one common axis.
@inline _plate_strip_ready() = false
@inline _plate_strip_ready(first::AbstractVector, rest...) =
    _plate_strip_same_axis(axes(first, 1), rest...)
@inline _plate_strip_ready(first, rest...) = false
@inline _plate_strip_same_axis(axis) = true
@inline _plate_strip_same_axis(axis, lane::AbstractVector, rest...) =
    axes(lane, 1) == axis && _plate_strip_same_axis(axis, rest...)
@inline _plate_strip_same_axis(axis, lane, rest...) = false
# Steps per strip of a strip-fused scan: the strip buffers of its plates stay
# in the first-level cache between the plate cells and the steps that read them.
const _PLATE_STRIP = 128

# Cells per tile of a fold-outer pass: the accumulators and the cell values of
# one tile stay in the first-level cache across the passes.
const _PLATE_FOLD_TILE = 256
# Whether a plate's output has one axis, which a fold-outer tile walks directly.
@inline _plate_one_axis(::Tuple{Any}) = true
@inline _plate_one_axis(output_axes) = false

# Cells per chunk of a coefficient-outer `evalpoly` cell: independent Horner
# chains whose accumulators and `x` values stay in vector registers across the
# coefficients, enough of them to cover the multiply-add latency.
const _PLATE_HORNER_CHUNK = 32

# `dest[i] = evalpoly(x[i], c)` for every `i` in `cells`, as Base computes it
# for a vector `c`: the seed `c[end]`, then `muladd(x[i], acc, c[j])` for
# `j = length(c)-1:-1:1`. A chunk of `_PLATE_HORNER_CHUNK` consecutive cells
# runs its chains side by side, its accumulators and `x` values in registers
# across the coefficients; the cells after the last full chunk run one at a
# time. The callers guarantee a one-based `c` and `x` and `dest` indexable at
# every cell; an empty `c` raises Base's `BoundsError` at the seed, as Base's
# `p[end]` does. Its own function: inlined into a large kernel body, the
# chunk's consecutive reads lose their adjacency to LLVM and its registers to
# the rest of the body.
@noinline function _plate_evalpoly_chunks!(dest, x, c, cells::AbstractUnitRange{Int})
    seed = c[lastindex(c)]
    degree = length(c) - 1
    cell = first(cells)
    stop = last(cells)
    while cell <= stop - (_PLATE_HORNER_CHUNK - 1)
        _plate_evalpoly_chunk!(dest, x, c, cell, seed, degree, Val(_PLATE_HORNER_CHUNK))
        cell += _PLATE_HORNER_CHUNK
    end
    while cell <= stop
        xi = @inbounds x[cell]
        acc = seed
        for j in degree:-1:1
            acc = muladd(xi, acc, @inbounds c[j])
        end
        @inbounds dest[cell] = acc
        cell += 1
    end
    dest
end
@generated function _plate_evalpoly_chunk!(dest, x, c, start::Int, seed, degree::Int,
                                           ::Val{W}) where {W}
    xs = [Symbol(:x_, k) for k in 1:W]
    accs = [Symbol(:acc_, k) for k in 1:W]
    quote
        $((:($(xs[k]) = @inbounds x[start + $(k - 1)]) for k in 1:W)...)
        $((:($(accs[k]) = seed) for k in 1:W)...)
        for j in degree:-1:1
            cj = @inbounds c[j]
            $((:($(accs[k]) = muladd($(xs[k]), $(accs[k]), cj)) for k in 1:W)...)
        end
        $((:(@inbounds dest[start + $(k - 1)] = $(accs[k])) for k in 1:W)...)
        nothing
    end
end

_plate_dense_source(::Type) = false
_plate_dense_source(::Type{<:Vector}) = true
_plate_dense_source(::Type{S}) where {T,P<:Matrix,S<:SubArray{T,1,P}} =
    S === _replicated_column_type(P)

# The gather index of one dose-outer pass as a function of the cell: the
# reduction's `index` part at the pass element over the cell's arguments, each
# either read per cell from a plate argument whose axes are the plate's (so
# every cell is in bounds, and a caller's `@inbounds` reaches the read, as in
# Base's broadcast) or shared. A struct, not a closure: a closure in a
# generated kernel body is an opaque closure over `Any` arguments, which
# dispatches dynamically on every call.
struct _PlateCellArgument{A}
    values::A
end
struct _PlateSharedArgument{A}
    value::A
end
Base.@propagate_inbounds _plate_argument(argument::_PlateCellArgument, cell) =
    Base.Broadcast._broadcast_getindex(argument.values, cell)
@inline _plate_argument(argument::_PlateSharedArgument, cell) = argument.value
Base.@propagate_inbounds _plate_arguments(::Tuple{}, cell) = ()
Base.@propagate_inbounds _plate_arguments(arguments::Tuple, cell) =
    (_plate_argument(first(arguments), cell),
     _plate_arguments(Base.tail(arguments), cell)...)
struct _PlateCellIndex{F,J,A<:Tuple}
    index::F
    element::J
    arguments::A
end
Base.@propagate_inbounds (index::_PlateCellIndex)(cell) =
    index.index(index.element, _plate_arguments(index.arguments, cell)...)
# Whether every per-cell argument of a gather index spans the plate's axes.
@inline _plate_spans(output_axes) = true
@inline _plate_spans(output_axes, values, rest...) =
    axes(values) == output_axes && _plate_spans(output_axes, rest...)

# The first gather index of a dose-outer pass and whether the index advances
# by exactly one per cell in `cells` order. A pure index map that passes this
# check reads one contiguous window of the source. `index` reads only cells of
# `cells` (`_PlateCellIndex` over arguments spanning them). Kept out of line: compiled
# alone, a shifted-lattice index (`t - shift`) folds the whole scan away, while
# inlined into the pass nest it ran as a full extra pass.
@noinline function _plate_affine_index(index, cells)
    n = length(cells)
    n == 0 && return (false, 0)
    first_index = (@inbounds index(cells[1]))::Int
    first_index > typemax(Int) - (n - 1) && return (false, first_index)
    for position in 2:n
        (@inbounds index(cells[position])) == first_index + (position - 1) ||
            return (false, first_index)
    end
    (true, first_index)
end

# Every cell of a plate, in coordinate order. A single axis iterates its range
# directly: `CartesianIndices` iteration of one axis is a loop the compiler does
# not vectorize (measured: a third of a dose-outer superposition read went to
# its `__inc` on the seed pass), while several axes keep the Cartesian
# iteration, which avoids converting linear positions per cell.
@inline _plate_cells(cells::CartesianIndices{1}) =
    Base.Generator(CartesianIndex, only(cells.indices))
@inline _plate_cells(cells::CartesianIndices) = cells
# The one cell of a plate whose domain is one cell by construction (a `cell`
# plate, a partition of one cell per label): its body runs once, at this cell.
@inline function _plate_one_cell(axes::Tuple)
    all(a -> length(a) == 1, axes) || _plate_one_cell_error(axes)
    CartesianIndex(map(first, axes))
end
@noinline _plate_one_cell_error(axes) = throw(ArgumentError(
    "internal: a plate of one cell by construction has axes $(axes)"))
# The first cell of a nonempty plate domain, the first that `_plate_cells` and
# the `@simd` iteration (`_plate_simd_cells`) visit. A guard evaluates the
# cell's own work there (`_plate_first_cell_prefix!`); the caller has
# established that the domain has cells.
@inline _plate_first_cell(axes::Tuple) = CartesianIndex(map(first, axes))
# A plate argument's value at that cell, read as the loop reads every cell
# (`_authored_plate_scalar_ref`): in bounds by construction, because the
# invariants, and the guard that reads this, run only for a plate that has
# cells. It is declared nonthrowing so that the guard's query proves the cell's
# own work on its arithmetic alone, as the split that hoisted the run did.
Base.@assume_effects :nothrow function _plate_first_cell_read(prepared, cell)
    @inline
    @inbounds Base.Broadcast._broadcast_getindex(prepared, cell)
end
# The `@simd` iteration space of a pure total-only plate (see
# `_lower_authored_plate_cells_native!`): one axis is its own indexable range,
# several are their `CartesianIndices`. The loop body rebuilds the cell index
# with `CartesianIndex`, which accepts either element.
@inline _plate_simd_cells(axes::Tuple{Any}) = only(axes)
@inline _plate_simd_cells(axes::Tuple) = CartesianIndices(axes)

# The one axis of a plate over arrays of several dimensions that all have its
# axes: the cells in memory order, read by linear index. Base's `@simd` over
# `CartesianIndices` starts a new vector loop at every column, 24 times slower
# than this one where a column has four rows.
@inline _plate_linear_axes(axes::Tuple) = (Base.OneTo(prod(map(length, axes))),)

# The leftover cells of a vector-softplus plate (vector_tails.jl). `width` is
# the cells one vector step holds (`_vector_doubles`). A primal call runs the
# loop over whole steps and the leftover cells as one more step of `width`
# cells, when at least `_LAST_STEP_MIN` are left over. A differentiated call,
# and a plate of several axes, runs every cell in the loop.
const _LAST_STEP_MIN = 2
@inline _plate_whole_steps_end(r::AbstractUnitRange{Int}, width::Int) =
    first(r) + width * fld(length(r), width)
@inline _plate_last_step(r::AbstractUnitRange{Int}, width::Int) =
    !EnzymeCore.within_autodiff() && length(r) % width >= _LAST_STEP_MIN
@inline _plate_last_step(r, width::Int) = false
@inline _plate_whole_steps(r::AbstractUnitRange{Int}, width::Int) = _plate_last_step(r, width) ?
    UnitRange{Int}(first(r), _plate_whole_steps_end(r, width) - 1) : UnitRange{Int}(r)
@inline _plate_whole_steps(r, width::Int) = r
# The cell lane `lane` (from 0) of the last step reads: past the last cell, the
# last cell again, whose value `_plate_step_value` then drops.
@inline _plate_step_cell(lane::Int, r::AbstractUnitRange{Int}, width::Int) =
    min(_plate_whole_steps_end(r, width) + lane, last(r))
@inline _plate_step_cell(lane::Int, r, width::Int) = first(r)
# `-0.0` is the additive identity of every float, `-0.0` itself included. The
# value has the cell's type: `-false` would be an `Int`.
@inline _plate_step_nothing(cell) = -zero(cell)
@inline _plate_step_nothing(::Bool) = false
@inline _plate_step_value(cell, lane::Int, r::AbstractUnitRange{Int}, width::Int) =
    ifelse(_plate_whole_steps_end(r, width) + lane <= last(r), cell, _plate_step_nothing(cell))
@inline _plate_step_value(cell, lane::Int, r, width::Int) = cell

# The cell positions whose gather index `first_index + position - 1` lies in
# `source`'s range, as `lo:hi` within `1:n` (empty when none do).
@inline function _plate_gather_window(source::AbstractVector, first_index::Int,
                                      n::Int)
    lo = clamp(widen(firstindex(source)) - first_index + 1, 1, n + 1)
    hi = clamp(widen(lastindex(source)) - first_index + 1, lo - 1, n)
    (Int(lo), Int(hi))
end

"""
    InputCheck(input, f, args)

A check of a HAVE input, run once at the entry of every prepared cut that takes
`input` and reads it: `f(args...)`, where each of `args` is a graph `Value` (the
input among them) or a literal. It throws when the input does not fit, such as a
packed parameter vector whose length is not its binding's packed total
(ReactiveKernelsPPL), and returns `nothing`. It is not a recipe: no value
depends on it and no read analysis (footprints, partitions, cells, activity)
sees it, so it must read its input's shape alone, never its entries. Register
one with `input_check!`.

A plan divided into parts can leave a check to a later one: `input` is known
before, but another argument is not. Such a check is `owed`, and every plan that
has all of its arguments runs it, whether it reads `input` or not (`_owe_checks`).

The check of a kernel that another one calls is `called`: `input` is what the call
gives it. It runs where the caller computes that value too.
"""
struct InputCheck
    input::ValueId
    f::Any
    args::Tuple
    owed::Bool
    called::Bool
end
InputCheck(input, f, args, owed = false) = InputCheck(input, f, args, owed, false)
# The same check of other values.
_moved_check(c::InputCheck, input::ValueId, f, args::Tuple) = InputCheck(input, f, args, c.owed, c.called)

# Authored argument contracts are distinct from the shape-only public
# InputCheck API. The planner retains these even for unused selected formals.
@inline _authored_argument(::Type{T}, value::T) where {T} = nothing
struct _AuthoredInputCheck{T,Name} end
# Two checks are equal when they are the same check, which is Base's answer for
# any type without fields. One method for every check type: comparing two
# programs that hold them (`_stable_rewrites`) compiled Base's method once for
# every declared input of a model. Not inferred per check type either: a caller
# that knows both types, as a comparison of two tuples does, otherwise still
# gets a version of its own.
Base.@nospecializeinfer Base.:(==)(@nospecialize(a::_AuthoredInputCheck),
                                   @nospecialize(b::_AuthoredInputCheck)) = a === b
Base.show(io::IO, ::_AuthoredInputCheck{T,Name}) where {T,Name} =
    (print(io, "@kernel argument "); Base.show_unquoted(io, QuoteNode(Name)); print(io, "::", T))
@inline function (check::_AuthoredInputCheck{T})(value) where {T}
    value isa T || throw(MethodError(check, (value,)))
    nothing
end
# What the refusal of an array adds where a view is declared (`__init__`).
function _declared_view_hint(io, e, argument_types, keywords)
    e.f isa _AuthoredInputCheck{<:SubArray} && e.args isa Tuple{Array} || return
    print(io, "\nThe argument is declared as a view, and a part `x[index]` is a copy. ",
          "Write `view(x, index)` for a view.")
end

# A live inlined call checks every supplied argument before its body. `body`
# contains compile-time graph identities for scheduling, never runtime data.
struct _AuthoredCallCheck{Types,Names}
    body::Tuple
end
# The function of an input check as a program holds it: without the `body` of a
# call's check, which only planning reads. `code_expr` then shows the check that
# runs, and its text holds no value of the graph.
_program_check(@nospecialize(f)) = f isa _AuthoredCallCheck ? typeof(f)(()) : f
# The checks an authored check makes, one for each argument, in argument order.
_authored_argument_checks(check::_AuthoredInputCheck) = Any[check]
# Compiled once: a call's check names its argument types and names in its type.
Base.@nospecializeinfer function _authored_argument_checks(@nospecialize(check::_AuthoredCallCheck))
    types, names = typeof(check).parameters
    checks = Any[]
    for k in 1:min(length(types.parameters), nfields(names))
        push!(checks, _AuthoredInputCheck{types.parameters[k],getfield(names, k)}())
    end
    checks
end
@generated function (::_AuthoredCallCheck{Types,Names})(args::Vararg{Any,N}) where {Types,Names,N}
    checks = _authored_argument_checks(_AuthoredCallCheck{Types,Names}(()))
    Expr(:block, [:($(checks[i])(args[$i])) for i in 1:N]..., :(nothing))
end
Base.@nospecializeinfer _authored_check(@nospecialize(f)) = f isa Union{_AuthoredInputCheck,_AuthoredCallCheck}

# What a recipe's assignment does to its output, for every lowering of a plan:
# native code, the plan rewrites and each source target. `x::T = expr` in a
# kernel is a Julia typed local, so assigning converts the value to `T`; an
# output without a declaration takes any value (`Any`). An inferred `Value{T}`
# is no declaration, and a declared input is checked, never converted. A bound
# constant is validated as a boundary value and is not assigned.
function _assigned_type(value::Value)
    declaration = value.declaration
    declaration !== nothing && _converts(declaration) ? declaration.type : Any
end
_assigned_type(recipe::Recipe, value::Value) =
    recipe.op isa _BoundConstant ? Any : _assigned_type(value)
# Whether a typed local of type `T` can hold another value than the one
# computed for it, where that is a `Float64` or an array of them: `Float32` and
# `Int` round or refuse it, and an array type of a package or an author, which
# no `Array` is of, converts with a method of its own. A stable rewrite reads
# the definition of such a local (`log(v)` of `v = exp(a)`) only where the local
# left the value as it was, that is where the computed type is a `T`.
_rounding_local(@nospecialize(T)) = T isa Type && !(Float64 <: T) &&
    !(T <: AbstractArray && typeintersect(T, Array) !== Union{} && Float64 <: eltype(T))

# Run `emit(check)` for each of the `pending` input checks that is `ready`, in
# order, and drop it: a lowering calls this wherever more values are known.
function _emit_ready_checks!(emit, pending::Vector{InputCheck}, ready)
    k = firstindex(pending)
    while k <= lastindex(pending)
        check = pending[k]
        if ready(check)
            deleteat!(pending, k)
            emit(check)
        else
            k += 1
        end
    end
    pending
end
# Whether `known(v)` holds for every graph value `v` that `check` reads; its
# other arguments are literals.
_check_arguments_known(known, check::InputCheck) =
    all(a -> !(a isa Value) || known(a), check.args)

# A cut runs an input check as `_input_check(f, args...)`. The check reads only
# its input's shape and returns `nothing`, so nothing about it is
# differentiable: Enzyme treats the call as constant, as it does
# `_partition_plan_labels_check`. The check itself still runs and throws.
# Differentiated, its error path entered the gradient: ReactiveKernelsPPL's
# message rewrite (a regex `replace`) segfaulted Julia's GC lowering or failed
# Enzyme's codegen type check.
# `Vararg{Any,N}` makes Julia specialize on the arguments, which it otherwise
# does not do for a vararg that is only passed on. Primal code inlines the
# check either way. Enzyme never inlines a function marked inactive, so an
# unspecialized check was a generic call through the boxed calling convention
# on every gradient: 10 to 14 ns on small models (snag
# `packed-point-inp-ce5df38b`).
function _input_check(f::F, args::Vararg{Any,N}) where {F,N}
    f(args...)
    nothing
end
EnzymeCore.EnzymeRules.inactive(::typeof(_input_check), args...) = nothing

# How a graph's values were defined, which its recipes and aliases alone do not
# say. `merge` and `compose` read it (merge_definitions.jl); nothing else does.
# A graph copied without it still plans and runs the same.
#
# A computation that structural CSE joined with an earlier equal one: the recipe
# as it was added, with the number of recipes the graph then had as its id, and
# the outputs of the earlier one, `into`.
struct _Joined
    recipe::Recipe
    into::Tuple{Vararg{Value}}
end
struct _Definitions
    # The ports an ordinary statement assigns, not only `@recipe`.
    assigned::Set{ValueId}
    # An alias => the value it was assigned from. The graph's aliases have no
    # direction: `z = y` and `y = z` give the same class.
    links::Dict{ValueId,ValueId}
    joins::Vector{_Joined}
end
_Definitions() = _Definitions(Set{ValueId}(), Dict{ValueId,ValueId}(), _Joined[])
Base.copy(d::_Definitions) = _Definitions(copy(d.assigned), copy(d.links), copy(d.joins))

"""
    Graph()

A mutable builder collecting `Value`s and `Recipe`s plus the producer index the
planner needs. Building executes nothing.
"""
mutable struct Graph
    values::Dict{ValueId,Value}          # id => Value
    recipes::Vector{Recipe}
    producers::Dict{ValueId,Vector{Int}} # canonical value id => indices into `recipes`
    aliases::Dict{ValueId,ValueId}       # value id => structurally-equal canonical id
    version::Int
    # The value-independent work of this graph's bound preparations, reused by
    # `prepare(…; bound)` (`_graph_preparations`, graphops.jl); `nothing` until
    # the first one. Not part of the graph's meaning.
    preparations::Any
    # Checks of HAVE inputs that every cut taking them runs (`InputCheck`).
    checks::Vector{InputCheck}
    definitions::_Definitions
    Graph(values, recipes, producers, aliases, version, preparations, checks, definitions) =
        new(_field(Dict{ValueId,Value}, values), _field(Vector{Recipe}, recipes),
            _field(Dict{ValueId,Vector{Int}}, producers),
            _field(Dict{ValueId,ValueId}, aliases), _field(Int, version), preparations,
            _field(Vector{InputCheck}, checks), _field(_Definitions, definitions))
end
Graph(values, recipes, producers, aliases, version, preparations, checks) =
    Graph(values, recipes, producers, aliases, version, preparations, checks, _Definitions())
Graph(values, recipes, producers, aliases, version) =
    Graph(values, recipes, producers, aliases, version, nothing, InputCheck[])
Graph(values, recipes, producers, aliases, version, preparations) =
    Graph(values, recipes, producers, aliases, version, preparations, InputCheck[])
Graph() = Graph(Dict{ValueId,Value}(), Recipe[], Dict{ValueId,Vector{Int}}(),
                Dict{ValueId,ValueId}(), 0)

# A copy of `g` that a pass may change: its values, recipes, aliases, checks and
# record of definitions are its own, and it keeps no preparations. Its lists of
# producers are those of `g`, read-only, unless `own_producers`: a caller that adds
# recipes to the copy (`_add_recipe!`) changes them.
function _graph_copy(g::Graph; recipes = copy(g.recipes), checks = copy(g.checks),
                     own_producers::Bool = false)
    producers = own_producers ?
        Dict{ValueId,Vector{Int}}(id => copy(ids) for (id, ids) in g.producers) :
        copy(g.producers)
    Graph(copy(g.values), recipes, producers, copy(g.aliases), g.version, nothing,
          checks, copy(g.definitions))
end
# The values of `g` with their aliases and checks, for a caller that adds the
# recipes. What its recipes recorded about definitions goes with them.
_graph_without_recipes(g::Graph; checks = copy(g.checks)) =
    Graph(copy(g.values), Recipe[], Dict{ValueId,Vector{Int}}(), copy(g.aliases),
          g.version, nothing, checks)

# The ids of the recipes a pass adds to those of a plan, one at each call: below
# every id in the plan, so that none is the position of a recipe in the graph.
mutable struct _FreshIds
    next::Int
end
_FreshIds(recipes::Vector{Recipe}) = _FreshIds(_first_fresh_id(recipes))
_first_fresh_id(recipes) = minimum((r.id for r in recipes); init = 0) - 1
(ids::_FreshIds)() = (id = ids.next; ids.next -= 1; id)

# One method for every value type: a cached plate rewrite registers its cache
# values, whatever their types, at every rebinding (`_partial_plate_recipe`).
_register!(g::Graph, @nospecialize(v::Value)) = (g.values[v.id] = v; v)
Base.@nospecializeinfer function _register_operands!(g::Graph, @nospecialize(values::Tuple))
    for index in 1:nfields(values)
        _register!(g, getfield(values, index)::Value)
    end
    nothing
end

"""
    canon_id(g, id) -> ValueId

Resolve a value id to its structural-CSE canonical representative (gist §8).
Absent any structural CSE this is the identity.
"""
canon_id(g::Graph, id::ValueId) =
    haskey(g.aliases, id) ? canon_id(g, g.aliases[id]) : id

# The canonical ids of a recipe's operands (`r.inputs`, `r.outputs`), in order.
# A recipe holds its operands as a tuple whose type names every operand's type,
# so `any(v -> …, r.inputs)`, a generator or a comprehension over them is
# compiled again for every such tuple type: thousands of versions while a large
# model is prepared. Most readers only ask which values a recipe reads or
# makes; over this vector each of them is compiled once. (`_input_list` in
# codegen.jl does the same for a reader that needs more than the ids.)
Base.@nospecializeinfer function _operand_ids(g::Graph, @nospecialize(values::Tuple))
    ids = Vector{ValueId}(undef, nfields(values))
    for index in eachindex(ids)
        ids[index] = canon_id(g, getfield(getfield(values, index)::Value, :id))
    end
    ids
end

# The canonical ids `recipes` make (`_output_ids`) or read (`_input_ids`), and
# the recipe that makes each of them. A generator over a recipe's operands is
# compiled for their tuple's type, whatever the ids are used for afterwards. An
# entry that is not a recipe (one a pass removed) is skipped.
function _output_ids(g::Graph, recipes)
    ids = Set{ValueId}()
    for r in recipes
        r isa Recipe || continue
        for id in _operand_ids(g, r.outputs)
            push!(ids, id)
        end
    end
    ids
end
function _input_ids(g::Graph, recipes)
    ids = Set{ValueId}()
    for r in recipes
        r isa Recipe || continue
        for id in _operand_ids(g, r.inputs)
            push!(ids, id)
        end
    end
    ids
end
function _producers(g::Graph, recipes)
    producer = Dict{ValueId,Recipe}()
    for r in recipes
        r isa Recipe || continue
        for id in _operand_ids(g, r.outputs)
            producer[id] = r
        end
    end
    producer
end

# The canonical identity of `v` in `g` as one `Int` (`_canon_int(::ValueId)`).
_canon_int(g::Graph, v::Value) = _canon_int(canon_id(g, v.id))

"""
    value!(g, name, T) -> Value{T}

Create a `Value{T}` and register it into graph `g`.
"""
function value!(g::Graph, name::Symbol, ::Type{T}; declaration = nothing) where {T}
    v = Value{T}(_next_value_id(), name, declaration)
    _register!(g, v)
    g.version += 1
    v
end

_astuple(v::Value) = (v,)
_astuple(t::Tuple) = t
_astuple(v::AbstractVector) = Tuple(v)

# A HAVE/WANT selection as one `Vector{Value}`, and a non-empty binding as one
# vector of `Value => data` pairs. A tuple of `Value`s or of pairs has a type of
# its own for every selection, so preparation code specialized on it (a keyword
# method's body, a closure that captures it) compiled again for every program,
# in time superlinear in the width: 27 of the 30 s of preparing a kernel with
# 655 bound ports (snag stack-overflow-i-549143aa). Anything else (one value or
# pair, an entry of another kind) is returned as it is, for the callee to take or
# refuse as before.
Base.@nospecializeinfer function _value_list(@nospecialize(vs))
    vs isa Tuple || return vs
    list = Value[]
    for i in 1:nfields(vs)
        v = getfield(vs, i)
        v isa Value || return vs
        push!(list, v)
    end
    list
end

# The values `_astuple(vs)` iterates, and `collect(Value, _astuple(vs))`,
# without compiling for the type of a tuple `vs`.
Base.@nospecializeinfer function _value_iter(@nospecialize(vs))
    list = _value_list(vs)
    list isa AbstractVector ? list : _astuple(list)
end
# `collect(Value, …)` of the vector or tuple `_value_iter` returns is a
# `Vector{Value}`. Inferred for an untyped argument, it could be an `Array{Value}`
# of any rank, and calls on it reached methods for other arrays: the planner's
# `any(f, want)` reached LinearAlgebra's `any` of a transposed matrix, so
# SparseArrays' `_any` for its matrices, loaded with RKPPL, invalidated the
# image's `_kernel_constructed_endpoint` (todo 0rb1oyw).
# A loop: `collect` also asks the untyped list for its `IteratorSize`, which
# SparseArrays extends.
Base.@nospecializeinfer function _value_vector(@nospecialize(vs))
    list = Value[]
    for v in _value_iter(vs)
        push!(list, v::Value)
    end
    list
end

Base.@nospecializeinfer function _bound_list(@nospecialize(bound))
    bound isa Tuple && nfields(bound) > 0 || return bound
    list = Pair{Value,Any}[]
    for i in 1:nfields(bound)
        entry = getfield(bound, i)
        entry isa Pair{<:Value} || return bound
        push!(list, entry)
    end
    list
end

# Not specialized on the output tuples: each combination of output types is a
# tuple type of its own, and `zip` over two of them is compiled for the pair.
Base.@nospecializeinfer function _cse_alias_plan(g::Graph, @nospecialize(new_outputs::Tuple),
        @nospecialize(old_outputs::Tuple), @nospecialize(cse_key))
    targets = Dict{ValueId,ValueId}()
    edges = Pair{ValueId,ValueId}[]

    for position in 1:min(nfields(new_outputs), nfields(old_outputs))
        new_output = getfield(new_outputs, position)::Value
        old_output = getfield(old_outputs, position)::Value
        new_type = valtype(new_output)
        old_type = valtype(old_output)
        new_type === old_type || throw(ArgumentError(
            "structural CSE output type mismatch for key $(repr(cse_key)) at position " *
            "$position: existing output $(old_output.name) has type $old_type, " *
            "new output $(new_output.name) has type $new_type"))

        source = canon_id(g, new_output.id)
        target = canon_id(g, old_output.id)
        source == target && continue
        if haskey(targets, source)
            targets[source] == target || throw(ArgumentError(
                "conflicting structural CSE output mapping for key $(repr(cse_key)) " *
                "at position $position: canonical value $source would map to both " *
                "$(targets[source]) and $target"))
            continue
        end
        targets[source] = target
        push!(edges, source => target)
    end

    # Validate the complete mapping before mutating the graph. In particular,
    # crossed multi-output mappings such as (a, b) => (b, a) must not create a
    # recursive alias chain.
    for start in sort!(collect(keys(targets)))
        seen = Set{ValueId}()
        current = start
        while haskey(targets, current)
            current in seen && throw(ArgumentError(
                "cyclic structural CSE output mapping for key $(repr(cse_key))"))
            push!(seen, current)
            current = targets[current]
        end
    end
    edges
end

function _reindex_producers!(g::Graph)
    empty!(g.producers)
    for recipe in g.recipes
        _index_producers!(g, recipe)
    end
    g
end

# File `recipe` under the value class of each of its outputs, once per class:
# two outputs of one recipe can share a class.
function _index_producers!(g::Graph, recipe::Recipe)
    outputs = recipe.outputs
    for position in eachindex(outputs)
        canonical = canon_id(g, outputs[position].id)
        _output_class_before(g, outputs, canonical, position) && continue
        push!(get!(g.producers, canonical, Int[]), recipe.id)
    end
    g
end

Base.@nospecializeinfer function _output_class_before(g::Graph, @nospecialize(outputs::Tuple),
        canonical::ValueId, position::Int)
    for earlier in 1:position-1
        canon_id(g, getfield(getfield(outputs, earlier)::Value, :id)) == canonical && return true
    end
    false
end

# Each list is filed under the root of its value class. Aliasing a root that
# has producers under another root leaves its list under an id that is no
# longer a root, and nothing else makes the index stale: `_add_recipe!` files
# every recipe it adds. A caller that only added aliases and recipes can
# therefore skip rebuilding an index whose keys are all still roots.
function _reindex_rerooted_producers!(g::Graph)
    aliases = g.aliases
    for id in keys(g.producers)
        haskey(aliases, id) && return _reindex_producers!(g)
    end
    g
end

"""
    add!(g, inputs => outputs, op; cost=1.0, cse_key=nothing, effectful=false)
    add!(g; inputs, outputs, op, cost=1.0, cse_key=nothing, effectful=false)

Register a recipe `(inputs...) --op--> (outputs...)`. `inputs`/`outputs` may be
a single `Value` or a tuple of `Value`s. Referenced values are auto-registered.
Returns the `Recipe`.

`op` must be pure: it changes none of its arguments, keeps no state and draws no
random numbers, and equal arguments give equal results. ReactiveKernels calls it
where and as often as an output needs it, and shares its result. It does not check
this, unlike [`@kernel`](@ref), which reads the statements it is given. An `op` that
is not pure can give wrong numbers.
"""
function add!(g::Graph; inputs, outputs, op,
              cost::Real = 1.0, cse_key = nothing, effectful::Bool = false,
              source = _NO_KERNEL_SOURCE)
    _add_recipe!(g, inputs, outputs, op, cost, cse_key, effectful, source)
end

# Compare canonical value ids elementwise. `==` on tuples of unknown length is an
# abstract call that any package method on tuples invalidates.
# Not specialized on the tuple either: a recipe's inputs have a tuple type of
# their own for every combination of operand types.
Base.@nospecializeinfer function _canonical_ids_equal(g::Graph,
        @nospecialize(values::Tuple{Vararg{Value}}), ids::Vector{ValueId})
    nfields(values) == length(ids) || return false
    for index in eachindex(ids)
        canon_id(g, getfield(getfield(values, index)::Value, :id)) == ids[index] || return false
    end
    true
end

# The keyed recipes of one graph by the hash of their key, for a caller that
# adds many keyed recipes to a graph nothing else holds (`merge`). Finding the
# earlier recipe with a recipe's key then reads the recipes sharing that hash
# instead of every recipe of the graph. `covered` counts the leading recipes
# filed so far, so recipes added without the table are filed on its next use.
mutable struct _KeyedRecipes
    const positions::Dict{UInt,Vector{Int}}
    covered::Int
end
_KeyedRecipes() = _KeyedRecipes(Dict{UInt,Vector{Int}}(), 0)

# One assembly of a graph from its construction instructions adds recipes to
# graphs nothing else holds yet, among them the keyed recipes of every nested
# kernel call it splices. Within `_with_assembly_tables` each such graph gets a
# table, so a splice does not read every recipe of its caller for each recipe
# it adds. The tables live for that assembly only.
const _ASSEMBLY_KEYED = gensym(:assembly_keyed_recipes)
_with_assembly_tables(f) =
    task_local_storage(f, _ASSEMBLY_KEYED, IdDict{Graph,_KeyedRecipes}())
function _assembly_table(g::Graph)
    tables = get(task_local_storage(), _ASSEMBLY_KEYED, nothing)
    tables === nothing ? nothing :
        get!(_KeyedRecipes, tables::IdDict{Graph,_KeyedRecipes}, g)
end

Base.@nospecializeinfer function _keyed_positions(g::Graph, keyed::_KeyedRecipes,
        @nospecialize(cse_key))
    recipes = g.recipes
    while keyed.covered < length(recipes)
        position = keyed.covered += 1
        r = recipes[position]
        r.effectful || r.cse_key === nothing ||
            push!(get!(keyed.positions, hash(r.cse_key), Int[]), position)
    end
    get(keyed.positions, hash(cse_key), nothing)
end

# The earlier recipe that computes what a recipe with `cse_key` over the
# canonical inputs `canon_ins` and the outputs `outs` would: the first in recipe
# order, among `positions` when a table names them and among all otherwise.
Base.@nospecializeinfer function _cse_recipe(g::Graph, @nospecialize(cse_key),
        canon_ins::Vector{ValueId}, @nospecialize(outs::Tuple),
        positions::Union{Nothing,Vector{Int}})
    recipes = g.recipes
    for index in (positions === nothing ? eachindex(recipes) : positions)
        r = recipes[index]
        r.effectful && continue
        r.cse_key === nothing && continue
        _same_recipe_key(g, r.cse_key, cse_key) || continue
        length(r.outputs) == nfields(outs) || continue
        _canonical_ids_equal(g, r.inputs, canon_ins) || continue
        _authored_key(cse_key) || _assigned_alike(r.outputs, outs) || continue
        return r
    end
    nothing
end
# Whether an author wrote `cse_key`, which says that the recipes are one, or the assembly
# named the call by it (`_kernel_provenance_key`, `_call_boundary_key`).
Base.@nospecializeinfer function _authored_key(@nospecialize(key))
    key isa _KernelProvenanceKey && return false
    key isa Tuple && nfields(key) > 0 || return true
    # `===`: another package may define `==` for a `Symbol`.
    kind = getfield(key, 1)
    !(kind === :kernel_lowered_call || kind === :kernel_plain_op || kind === :authored_call_boundary)
end
# Sharing a call also shares its assignments. A typed local can share a
# conversion with a typed recipe of an input, but an untyped expression
# must still give its original value to any later argument check.
Base.@nospecializeinfer function _assigned_alike(@nospecialize(a::Tuple), @nospecialize(b::Tuple))
    for i in 1:nfields(a)
        x, y = getfield(a, i)::Value, getfield(b, i)::Value
        _assigned_type(x) === _assigned_type(y) || return false
    end
    true
end

# A recipe's operands as the tuple it stores them in, from a value, a tuple or
# a vector of values. One compiled method for every combination of operand
# types, each of which is a tuple type of its own.
Base.@nospecializeinfer function _recipe_operands(@nospecialize(values))
    values isa Tuple{Vararg{Value}} && return values
    values isa Value && return (values,)
    convert(Tuple{Vararg{Value}}, _astuple(values))::Tuple{Vararg{Value}}
end

# Registration stores callable and provenance values as graph metadata. Its body
# does not need a new inferred executable for every numerical operation type,
# nor for every combination of operand types: building one large model
# compiled it for 159 input tuple types.
Base.@nospecializeinfer function _add_recipe!(g::Graph,
        @nospecialize(inputs), @nospecialize(outputs), @nospecialize(op),
        cost::Real, @nospecialize(cse_key), effectful::Bool, @nospecialize(source),
        keyed::Union{Nothing,_KeyedRecipes} = nothing)
    ins = _recipe_operands(inputs)
    outs = _recipe_operands(outputs)
    recipe_cost = Float64(cost)
    if !isfinite(recipe_cost) || recipe_cost < 0
        throw(ArgumentError("recipe cost must be finite and non-negative, got $cost"))
    end
    op isa Type && (op = _TypeOperation{op}())
    # Opt-in structural CSE (gist §8): if a prior recipe carries the same
    # non-`nothing` cse_key, the same canonical inputs, and the same output
    # arity, it computes the same thing. Alias the new outputs onto the existing
    # producer's outputs instead of adding a duplicate recipe.
    if cse_key !== nothing && !effectful
        canon_ins = _operand_ids(g, ins)
        keyed === nothing && (keyed = _assembly_table(g))
        positions = keyed === nothing ? nothing : _keyed_positions(g, keyed, cse_key)
        r = keyed !== nothing && positions === nothing ? nothing :
            _cse_recipe(g, cse_key, canon_ins, outs, positions)
        if r !== nothing
            alias_plan = _cse_alias_plan(g, outs, r.outputs, cse_key)
            _register_operands!(g, ins)
            _register_operands!(g, outs)
            for (source, target) in alias_plan
                g.aliases[source] = target
            end
            isempty(alias_plan) || _reindex_producers!(g)
            g.version += 1
            push!(g.definitions.joins, _Joined(Recipe(length(g.recipes), ins, outs, op,
                recipe_cost, cse_key, false, source), r.outputs))
            return r
        end
    end

    _push_recipe!(g, ins, outs, op, recipe_cost, cse_key, effectful, source)
end

# Append a recipe as given, with no structural CSE lookup. A copy of a whole
# graph (`rename`) keeps apart the recipes its source keeps apart: its aliases
# are copied first, so a lookup could join two recipes that the source added
# before an alias made their inputs one class.
Base.@nospecializeinfer function _push_recipe!(g::Graph, @nospecialize(ins::Tuple),
        @nospecialize(outs::Tuple), @nospecialize(op), cost::Float64, @nospecialize(cse_key),
        effectful::Bool, @nospecialize(source))
    inputs = _recipe_operands(ins)
    outputs = _recipe_operands(outs)
    _register_operands!(g, inputs)
    _register_operands!(g, outputs)
    r = Recipe(length(g.recipes) + 1, inputs, outputs, op, cost, cse_key,
               effectful, source)
    push!(g.recipes, r)
    _index_producers!(g, r)
    g.version += 1
    r
end

add!(g::Graph, pair::Pair, op; kwargs...) =
    add!(g; inputs = pair.first, outputs = pair.second, op = op, kwargs...)

"All recipes that can produce value id `vid` (resolved through structural CSE)."
producers_of(g::Graph, vid::ValueId) = get(g.producers, canon_id(g, vid), Int[])
