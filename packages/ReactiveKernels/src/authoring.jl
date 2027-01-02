# Declarative construction of the existing Graph/Recipe model.
#
# This file deliberately adds no planner or runtime abstraction. `@kernel`
# expands to ordinary `Graph`, `Value`, and `Recipe` construction, while
# `KernelSpec` only remembers stable names and a default have/want boundary.

# Expanding a `@kernel` names what the author left unnamed: a lifted cell
# invariant, a computed endpoint binding, a plate's computed argument. Such a
# name reaches types, as `_KernelSplit` carries its ports as a type parameter.
# Drawn from `gensym`'s process-global counter, it made each build of one program
# spell new types and compile its preparation again, without end (snag
# `gensym-in-kernel-54164b85`). So a name is a function of the definition and of
# its position in the expansion: `##base#<fingerprint><position>`, the shape of
# a `gensym`, which everything that recognizes one keeps recognizing.
#
# Two definitions with one fingerprint then spell the same names, as one
# definition called twice always has: a `Value` is identified by its id, a
# child's generated names are cloned into its caller unchanged, and `_varnames`
# gives each value its own local whatever it is called. A construction binds
# these names only inside its `let`, never in a module. What must distinguish
# separately authored definitions stays unique, across processes and the
# package images they generate too (`_image_gensym`): the source operation's
# provenance token.
mutable struct _KernelExpansionNames
    const fingerprint::String
    count::Int
    const mod::Union{Module,Nothing}
    const bindings::NamedTuple
end

# Task-local, as generators build programs from concurrent tasks.
const _KERNEL_EXPANSION_NAMES = :_rk_kernel_expansion_names

_with_kernel_names(f, source, mod = nothing, bindings = NamedTuple()) =
    task_local_storage(f, _KERNEL_EXPANSION_NAMES,
        _KernelExpansionNames(_kernel_source_fingerprint(source), 0, mod, bindings))

# Child lifting, branch arms and plate cells all look up names during expansion,
# before the constructor can supply any operands. Keep the bindings in the same
# task-local scope as the generated names. A nested expansion gets its own scope.
function _runtime_expansion()
    scope = get(task_local_storage(), _KERNEL_EXPANSION_NAMES, nothing)
    scope isa _KernelExpansionNames && scope.mod !== nothing ? scope : nothing
end

function _kernel_expansion_bindings(mod::Module)
    scope = _runtime_expansion()
    scope !== nothing && scope.mod === mod ? scope.bindings : nothing
end

# A generator names a whole program in several steps and calls itself for its
# parts (RKPPL lowers a submodel inside its caller's lowering). They share one
# flat program, so they continue one count instead of starting their own.
_within_kernel_names(f, source) =
    get(task_local_storage(), _KERNEL_EXPANSION_NAMES, nothing) === nothing ?
    _with_kernel_names(f, source) : f()

# Code that runs outside an expansion keeps `gensym`. A generated function's body
# must too: it runs when Julia compiles it, so it would advance this count in the
# first build only.
function _kernel_gensym(base)
    names = get(task_local_storage(), _KERNEL_EXPANSION_NAMES, nothing)
    names === nothing && return gensym(base)
    names = names::_KernelExpansionNames
    names.count += 1
    Symbol("##", base, '#', names.fingerprint, lpad(names.count, 6, '0'))
end

_kernel_source_fingerprint(source) =
    lpad(_kernel_source_hash(source, Dict{Symbol,Int}(), UInt(0))::UInt % UInt(10)^12, 12, '0')

# What a definition's fingerprint reads: its structure and authored names. A
# generator's own generated names count by first occurrence and a fresh module
# not at all, since each build mints new ones. A literal's value plays no part,
# so a value spliced into the source keeps the program's names.
_kernel_source_hash(@nospecialize(x), names, h::UInt) = hash(0x01, h)
_kernel_source_hash(::LineNumberNode, names, h::UInt) = h
_kernel_source_hash(x::QuoteNode, names, h::UInt) =
    _kernel_source_hash(x.value, names, hash(0x02, h))
_kernel_source_hash(x::GlobalRef, names, h::UInt) =
    _kernel_source_hash(x.name, names, _kernel_source_hash(x.mod, names, h))
_kernel_source_hash(x::Module, names, h::UInt) =
    _anonymous_module(x) ? hash(0x03, h) : hash(String(nameof(x)), h)
_kernel_source_hash(x::Symbol, names, h::UInt) = _lowering_gensym(x) ?
    hash(get!(names, x, length(names) + 1), h) : hash(String(x), h)
function _kernel_source_hash(x::Expr, names, h::UInt)
    h = hash(String(x.head), h)
    for arg in x.args
        h = _kernel_source_hash(arg, names, h)
    end
    h
end

# A parent can record its child's identity without retaining its graph.
mutable struct _KernelSpecIdentity end

"""
    KernelSpec

A declaratively authored kernel graph. `graph` is the ordinary [`Graph`](@ref)
consumed by the planner, `ports` maps author-facing names to graph [`Value`](@ref)
objects, and `inputs(spec)` / `outputs(spec)` report the default have/want
boundary declared by [`@kernel`](@ref).

Look up a named port with `spec.name` or `spec[:name]`. Dot names matching a
`KernelSpec` storage field (`graph`, `ports`, `port_order`, `have_names`,
`want_names`, or `call_signature`) return that field; a colliding port therefore
uses bracket lookup.
Planning and preparation accept either port names or `Value`s in their `have`
and `want` overrides.
"""
struct KernelSpec{S}
    graph::Graph
    ports::Dict{Symbol,Value}
    port_order::Vector{Symbol}
    have_names::Vector{Symbol}
    want_names::Vector{Symbol}
    call_signature::S
    _revision_identity::_KernelSpecIdentity
    KernelSpec{S}(g, p, order, have, want, signature) where {S} =
        new(_field(Graph, g), _field(Dict{Symbol,Value}, p), _field(Vector{Symbol}, order),
            _field(Vector{Symbol}, have), _field(Vector{Symbol}, want), signature,
            _KernelSpecIdentity())
end
# The type of a signature has the names of the kernel's arguments. What only
# passes one on is compiled once, not again for every kernel.
KernelSpec(g, p, order, have, want, @nospecialize(signature)) =
    KernelSpec{typeof(signature)}(g, p, order, have, want, signature)
_without_signature(spec::KernelSpec{Nothing}) = spec
_without_signature(@nospecialize(spec::KernelSpec)) =
    KernelSpec{Nothing}(getfield(spec, :graph), getfield(spec, :ports), getfield(spec, :port_order),
                        getfield(spec, :have_names), getfield(spec, :want_names), nothing)

KernelSpec(graph::Graph, ports::Dict{Symbol,Value}, port_order::Vector{Symbol},
           have_names::Vector{Symbol}, want_names::Vector{Symbol}) =
    KernelSpec(graph, ports, port_order, have_names, want_names, nothing)

"""
    kernel_revision(child::KernelSpec)

Record the child used to construct a parent kernel. Compare the saved result
with `kernel_revision(child)` using `==` before reusing the parent. A fresh
child, a graph edit through the graph API, a port remapping, or a change to
the order or default boundary invalidates the comparison. The revision holds
only the child's identity token, graph version, names and value identities.
"""
function kernel_revision(child::KernelSpec)
    (; identity=getfield(child, :_revision_identity), version=child.graph.version,
       ports=Dict(name => value.id for (name, value) in child.ports),
       order=copy(child.port_order), have=copy(child.have_names), want=copy(child.want_names))
end

"""
    input_check!(spec::KernelSpec, input::Symbol, f, args...) -> spec

Check the HAVE input `input` at the entry of every prepared cut of `spec` that
takes it and reads it: native, each `vectorize` lane, the primal of every
derivative operator, non-allocating and JAX. The cut calls `f(args...)` once,
as soon as it knows every argument, so a check of inputs alone runs before the
input is read. A `Symbol` in `args` names a value of the kernel (the
input itself, or a value computed from data such as a size) and anything else
is passed as written. `f` throws when the input does not fit and returns
`nothing`. It must read the input's shape alone, never its entries: no read
analysis (footprints, partitions, cells, activity) sees the check, so a check
reading entries would hide those reads. `f` is a function bound to a global
name, which the generated code calls (it prints in `code_expr`).

A cut computes the values `args` name even when nothing it returns needs them,
when it can compute them from its boundary. Where `input` is bound, the check runs
once when the data is bound, or at each call if one of its other arguments is
given there. Another split plan (a partition's prefix and residual,
`vectorize`'s shared work, [`data_split`](@ref)) runs the check on the side that
reads the input, or on the other side if only that one has all arguments. A graph
derived from this one (a query's cell or partition graph, `compose`, `rename`)
keeps the check on the same value, and runs it in each cut that takes that value as
an input.

A call of this kernel inside another runs the check on what the call gives `input`,
computed there or not, at every call: also in each cell of a plate and each step of a
scan. Where they all give it the same arguments, it runs once ahead of them. A plate or
scan without cells or steps makes no call and runs no check.

ReactiveKernelsPPL checks that a model's packed point holds its binding's
packed total: `input_check!(spec, :unconstrained, _ppl_check_packed,
:unconstrained, total)`.
"""
function input_check!(spec::KernelSpec, input::Symbol, f, args...)
    named(name) = haskey(spec.ports, name) ? spec.ports[name] :
        _kernel_named_value(spec.graph, name)
    target = named(input)
    target === nothing && throw(ArgumentError(
        "input_check!: `$input` is not a value of this kernel"))
    f isa Function && isdefined(_parentmodule(f), _nameof(f)) &&
        getglobal(_parentmodule(f), _nameof(f)) === f || throw(ArgumentError(
            "input_check!: the check $(repr(f)) must be a function bound to a global name"))
    resolved = Any[]
    for a in args
        value = a isa Symbol ? named(a) : a
        value === nothing && throw(ArgumentError(
            "input_check!: `$a` is not a value of this kernel"))
        push!(resolved, value)
    end
    push!(spec.graph.checks, InputCheck(target.id, f, Tuple(resolved)))
    # A plan, bound preparation or data cache made before the check would not
    # run it: they key on the graph's version.
    spec.graph.version += 1
    spec.graph.preparations = nothing
    spec
end
# The one value of `g` named `name`, or `nothing`.
function _kernel_named_value(g::Graph, name::Symbol)
    found = nothing
    for v in values(g.values)
        v.name === name || continue
        cid = canon_id(g, v.id)
        found === nothing || canon_id(g, found.id) == cid || throw(ArgumentError(
            "input_check!: more than one value of this kernel is named `$name`"))
        found = g.values[cid]
    end
    found
end

struct _KernelRequiredArgument end
const _KERNEL_REQUIRED_ARGUMENT = _KernelRequiredArgument()

struct _KernelCallSignature{P,K,M,Types,D}
    defaults::D
end

# A pure object endpoint has a full graph boundary, but authored endpoint
# application spells only the method parameters.  Owner HAVE ports are filled
# transparently by same-name caller ports during graph construction.
struct _KernelEndpointCallSignature{Implicit,Explicit} end
_kernel_endpoint_call_signature(::Val{I}, ::Val{E}) where {I,E} =
    _KernelEndpointCallSignature{I,E}()

function _kernel_call_signature(::Val{P}, ::Val{K}, ::Val{M}, defaults::D,
                                ::Type{Types}) where {P,K,M,D,Types}
    _KernelCallSignature{P,K,M,Types,D}(defaults)
end

struct _KernelSignatureCallable{F,S}
    target::F
    signature::S
end

# An ordinary function with the same argument layout as a kernel wrapper.
# It has no graph boundary and reports Julia call errors.
struct _CompiledHelper{F,S} <: Function
    target::F
    signature::S
end

Base.copy(callable::_KernelSignatureCallable{<:BorrowedBatchedKernel}) =
    _KernelSignatureCallable(copy(callable.target), callable.signature)
Base.copy(callable::_KernelSignatureCallable{<:_ScheduledBatchedKernel}) =
    _KernelSignatureCallable(copy(callable.target), callable.signature)

@inline function (callable::_KernelSignatureCallable)(args::Vararg{Any,N}; kwargs...) where {N}
    _kernel_signature_invoke(callable, args, NamedTuple(kwargs))
end

# A helper that calls another helper, or a kernel with keywords or defaults,
# runs the inner call through the wrapper methods of the outer one. Each
# wrapper holds the callables it can call, so the nesting is well founded like
# that of source operations (core.jl, `_mark_source_call_recursion!`). Without
# this, inference widened the inner call to `Any` unless something had inferred
# it before (snag `a-compiled-helpe-940f14ec`).
_source_callable_type(::Type{<:Union{_KernelSignatureCallable,_CompiledHelper}}) = true

# The methods one call of a wrapper runs: its positional method, its keyword
# method and the body both of them share.
function _signature_call_methods(@nospecialize(T::Type))
    method = which(Tuple{T,Vararg{Any}})
    Method[method, which(Tuple{typeof(Core.kwcall),NamedTuple,T,Vararg{Any}}),
           methods(Base.bodyfunction(method))...]
end

inputs(callable::_KernelSignatureCallable) = inputs(callable.target)
outputs(callable::_KernelSignatureCallable) = outputs(callable.target)
code_expr(callable::_KernelSignatureCallable; kwargs...) = code_expr(callable.target; kwargs...)

function Base.show(io::IO, callable::_KernelSignatureCallable)
    print(io, "KernelSignatureCallable(")
    show(io, callable.target)
    print(io, ")")
end

@generated function _kernel_signature_invoke(
    callable::Union{_KernelSignatureCallable{F,S},_CompiledHelper{F,S}}, args::A,
    kwargs::NamedTuple{N,KT},
) where {F,S,A,N,KT}
    helper = callable <: _CompiledHelper
    positional_names, keyword_names, default_mask = S.parameters[1:3]
    positional_count = length(positional_names)
    supplied_count = length(A.parameters)
    first_default = findfirst(identity, default_mask[1:positional_count])
    required_positionals = first_default === nothing ? positional_count : first_default - 1

    if supplied_count < required_positionals || supplied_count > positional_count
        return :(throw(MethodError(callable, args)))
    end
    unknown = Tuple(name for name in N if !(name in keyword_names))
    if !isempty(unknown)
        helper && return :(throw(MethodError(Core.kwcall, (kwargs, callable, args...))))
        accepted = join(string.(keyword_names), ", ")
        message = isempty(accepted) ?
                  "kernel does not accept keyword arguments; got $(unknown)" :
                  "unknown kernel keyword $(unknown); accepted keywords: $accepted"
        return :(throw(ArgumentError($message)))
    end

    body = Expr(:block)
    declared_types = S.parameters[4].parameters
    # Dispatch on supplied positionals precedes default evaluation in Julia.
    for index in 1:supplied_count
        T = declared_types[index]
        T === Any && continue
        if helper
            push!(body.args, :(args[$index] isa $T || throw(MethodError(callable, args))))
        else
            push!(body.args,
                :($(_AuthoredInputCheck{T,positional_names[index]}())(args[$index])))
        end
    end
    resolved = Symbol[]
    defaults = :(getfield(getfield(callable, :signature), :defaults))
    for index in 1:positional_count
        value = gensym(positional_names[index])
        if index <= supplied_count
            push!(body.args, :(local $value = args[$index]))
        else
            provider = :(getfield($defaults, $index))
            push!(body.args, :(local $value = $provider($(resolved...))))
        end
        push!(resolved, value)
    end
    # Julia's optional-argument wrapper evaluates all omitted positional
    # defaults before dispatching the full-arity call.
    for index in (supplied_count + 1):positional_count
        T = declared_types[index]
        value = resolved[index]
        T === Any && continue
        if helper
            push!(body.args, :($value isa $T || throw(MethodError(callable, ($(resolved...),)))))
        else
            push!(body.args, :($(_AuthoredInputCheck{T,positional_names[index]}())($value)))
        end
    end
    for (keyword_index, name) in enumerate(keyword_names)
        index = positional_count + keyword_index
        value = gensym(name)
        supplied_index = findfirst(==(name), N)
        if supplied_index !== nothing
            push!(body.args, :(local $value = getfield(kwargs, $supplied_index)))
        elseif default_mask[index]
            provider = :(getfield($defaults, $index))
            push!(body.args, :(local $value = $provider($(resolved...))))
        else
            push!(body.args, :(throw(UndefKeywordError($(QuoteNode(name))))))
        end
        T = declared_types[index]
        # Julia checks supplied keyword values while unpacking them. Omitted
        # keyword defaults are evaluated first, then enter the typed body.
        # An array of a method's storage is one of its type (`_takes_keyword`).
        (T === Any || supplied_index === nothing) || push!(body.args,
            :($value isa $T || _takes_keyword(args, $T, $value) || _refuses_keyword($T, $(string(name)), $value)))
        push!(resolved, value)
    end
    if helper
        for (k, name) in enumerate(keyword_names)
            index = positional_count + k
            T = declared_types[index]
            T === Any || name in N || push!(body.args,
                :($(resolved[index]) isa $T || throw(MethodError(callable, ($(resolved...),)))))
        end
    end
    target = :(getfield(callable, :target))
    push!(body.args, :(return $target($(resolved...))))
    body
end

_kernel_signature_callable(@nospecialize(target), ::Nothing) = target
_kernel_signature_callable(@nospecialize(target), @nospecialize(::_KernelEndpointCallSignature)) = target
function _kernel_signature_callable(
    @nospecialize(target), @nospecialize(signature::_KernelCallSignature{P,K,M}),
) where {P,K,M}
    isempty(K) && !any(M) && return target
    _KernelSignatureCallable(target, signature)
end

_kernel_batched_signature_callable(target, signature) =
    _kernel_signature_callable(target, signature)
function _kernel_batched_signature_callable(
    target, signature::_KernelCallSignature{P,K,M,T},
) where {P,K,M,T}
    batched = batched_ports(target)
    # The outer signature resolves defaults/keywords for the whole call.
    # Its scalar declaration checks still apply to shared inputs; batched
    # inputs are checked by the unchanged scalar graph at each position.
    # Keep this in the signature so copies and prepare_into retain the rule.
    types = Tuple{(name in batched ? Any : T.parameters[index]
                   for (index, name) in enumerate((P..., K...)))...}
    lifted = _kernel_call_signature(Val(P), Val(K), Val(M), signature.defaults, types)
    _kernel_signature_callable(target, lifted)
end

function Base.show(io::IO, spec::KernelSpec)
    print(io, "KernelSpec(")
    _show_boundary(io, spec.have_names, spec.want_names)
    print(io, "; ports = ", length(spec.ports), ", recipes = ",
          length(spec.graph.recipes), ")")
end

Base.keys(spec::KernelSpec) = Tuple(spec.port_order)
Base.haskey(spec::KernelSpec, name::Symbol) = haskey(spec.ports, name)

function Base.getproperty(spec::KernelSpec, name::Symbol)
    name !== :_revision_identity && name in fieldnames(KernelSpec) && return getfield(spec, name)
    ports = getfield(spec, :ports)
    haskey(ports, name) && return ports[name]
    getfield(spec, name)
end

function Base.propertynames(spec::KernelSpec, private::Bool = false)
    fields = private ? fieldnames(KernelSpec) : Base.front(fieldnames(KernelSpec))
    names = (fields..., spec.port_order...)
    Tuple(unique(names))
end

Base.@nospecializeinfer function Base.getindex(@nospecialize(spec::KernelSpec), name::Symbol)
    ports = getfield(spec, :ports)
    haskey(ports, name) && return ports[name]
    available = join(string.(getfield(spec, :port_order)), ", ")
    throw(KeyError("kernel has no port :$name; available ports: $available"))
end

"The underlying low-level [`Graph`](@ref) for a declaratively authored kernel."
kernel_graph(spec::KernelSpec) = spec.graph

"Look up a named graph port. Equivalent to `spec[name]`."
port(spec::KernelSpec, name::Symbol) = spec[name]

# `label` names the value in plans and generated code.
function _kernel_declare!(graph::Graph, ports::Dict{Symbol,Value},
                          order::Vector{Symbol}, name::Symbol, T, declaration = nothing,
                          label::Symbol = name)
    T isa Type || throw(ArgumentError(
        "kernel port :$name must be declared with a Julia type, got $(repr(T))"))
    if haskey(ports, name)
        existing = ports[name]
        valtype(existing) == T || throw(ArgumentError(
            "kernel port :$name has type $(valtype(existing)); cannot redeclare it as $T"))
        return existing
    end
    value = value!(graph, label, T; declaration)
    ports[name] = value
    push!(order, name)
    value
end

function _kernel_push_unique!(names::Vector{Symbol}, name::Symbol)
    name in names || push!(names, name)
    names
end

# Graph assembly stores the operation as a value; it does not execute it.
# Avoid inferring this construction path again for every authored closure and
# every input/output tuple arity. Numerical preparation still sees the exact op.
# Construction calls the positional `_add_recipe!` rather than the keyword
# `add!`: a keyword call's argument type names the op's concrete type, so it
# would compile a fresh keyword-call specialization for every authored op.
# `destructured` records an authored tuple left side, `(a, b) = rhs`. Several
# names bind the elements of the operation's result through the multi-output
# recipe's own destructuring; one name, `(a,) = rhs`, binds its first element.
Base.@nospecializeinfer function _kernel_add!(graph::Graph,
                      @nospecialize(ins), @nospecialize(outs), @nospecialize(op),
                      cost, cse_key, effectful,
                      source = _NO_KERNEL_SOURCE, destructured::Bool = false)
    if op isa _CheckedCells
        _add_cell_checks!(graph, ins, op)
        op = op.op
    end
    destructured && length(outs) == 1 || return _scan_fills_other_type(op, outs) ?
        _kernel_add_converted!(graph, ins, only(outs), op, cost, cse_key, effectful, source) :
        _add_recipe!(graph, ins, outs, op, cost, cse_key, effectful, source)
    whole = value!(graph, gensym(:destructured_value), Any)
    _add_recipe!(graph, ins, (whole,), op, cost, cse_key, effectful, source)
    _kernel_add_first!(graph, whole, only(outs))
end

# A `scan` fills an `Array`, its rows in the array its result is assigned to.
# Where no `Array` has the declared type of that result, as in `p::T = scan(…)`
# for an author's array type `T`, the scan gets a value of its own and `p` is
# assigned the finished array: `T`'s conversion reads it whole, once.
_scan_fills_other_type(@nospecialize(op), @nospecialize(outs)) =
    op isa _AuthoredScanOp && length(outs) == 1 &&
    (T = _assigned_type(only(outs)); T isa Type && typeintersect(T, Array) === Union{})

Base.@nospecializeinfer function _kernel_add_converted!(graph::Graph, @nospecialize(ins),
        output::Value, @nospecialize(op), cost, cse_key, effectful, @nospecialize(source))
    whole = value!(graph, gensym(:scan_result), Any)
    _add_recipe!(graph, ins, (whole,), op, cost, cse_key, effectful, source)
    _add_recipe!(graph, (whole,), (output,), identity, 1.0, nothing, false, whole.name)
end

# Element `i` of `(a, b, …) = value`: what Julia's lowering binds through
# `Base.indexed_iterate`, one step per name, each threading the previous step's
# state (an extra element is dropped, a missing one is a `BoundsError`).
# Tuples, named tuples and arrays read it directly.
@inline _kernel_destructure_element(value::Union{Tuple,NamedTuple}, i::Int) =
    getfield(value, i)
@inline _kernel_destructure_element(value::AbstractArray, i::Int) =
    value[firstindex(value) + i - 1]
function _kernel_destructure_element(value, i::Int)
    item, state = Base.indexed_iterate(value, 1)
    for k in 2:i
        item, state = Base.indexed_iterate(value, k, state)
    end
    return item
end

# Julia lowers `(a,) = value` to `a = getfield(Base.indexed_iterate(value, 1), 1)`:
# the first iterated element, not `value` itself.
@inline _kernel_destructure_first(value) = _kernel_destructure_element(value, 1)

# Element `I` as an operation. The index is a type parameter, so inference
# reads `getfield(value, I)` of a heterogeneous tuple exactly; a value-held
# index would widen to the union of its element types (`_PackIndex`).
struct _KernelDestructureElement{I} end
@inline (::_KernelDestructureElement{I})(value) where {I} =
    _kernel_destructure_element(value, I)

# The first-element read of a one-name destructuring, as its own recipe from
# the whole right-side value (an existing port, or a hidden value holding the
# right side's result).
Base.@nospecializeinfer function _kernel_add_first!(graph::Graph, whole::Value,
                                                    target::Value)
    source = Expr(:call, GlobalRef(@__MODULE__, :_kernel_destructure_first), whole.name)
    _add_recipe!(graph, (whole,), (target,), _kernel_destructure_first,
                 1.0, nothing, false, source)
end

# A multi-output nested call bound to one name is a record: a named tuple with
# one field per WANT name of the child. The child outputs stay separate hidden
# graph values, packed by one ordinary recipe, so the planner still sees every
# child recipe and `_kernel_synthesize_pack_edges!` adds the unpack edges. A
# caller that declares a tuple type gets the plain tuple.
@inline _kernel_tuple_pack(values...) = values
struct _KernelRecord{names} <: Function end
@inline (::_KernelRecord{names})(values...) where {names} = NamedTuple{names}(values)
_record_names(::_KernelRecord{names}) where {names} = names

# The field names of a child's results, or `nothing` where they name no record:
# one result, a name given twice, or one that no source can spell.
Base.@nospecializeinfer function _kernel_record_names(@nospecialize(spec::KernelSpec))
    names = Tuple(getfield(spec, :want_names))::Tuple{Vararg{Symbol}}
    length(names) > 1 && length(Set{Symbol}(names)) == length(names) &&
        !_any_of(_generated_value_name, names) ? names : nothing
end

# A branch keeps one type: where another arm gives a plain tuple, or a record of
# other names, a kernel's results stay a tuple there, and so they do under a
# declared tuple type. `_kernel_record_call` finds the call of a kernel that
# `_kernel_constructed_endpoint` made a record of, and gives its names.
_kernel_record_call(ex) = Meta.isexpr(ex, :call, 2) && Meta.isexpr(ex.args[1], :curly, 2) &&
    ex.args[1].args[1] === GlobalRef(Core, :NamedTuple) ? ex.args[1].args[2] : nothing
_kernel_arm_values(ex) = !(ex isa Expr) ? Any[ex] :
    ex.head in (:if, :elseif) ? reduce(vcat, (_kernel_arm_values(a) for a in ex.args[2:end]); init = Any[]) :
    ex.head === :block ? (k = findlast(a -> !_kernel_is_line(a), ex.args); k === nothing ? Any[] : _kernel_arm_values(ex.args[k])) : Any[ex]
# A declared type that is spelled as a tuple's.
_kernel_tuple_type(T) = T isa Type ? T <: Tuple : Meta.isexpr(T, :curly) ? _kernel_tuple_type(T.args[1]) : _symbol_in(T, (:Tuple, :NTuple))
# The call of a prepared kernel, whose several results are a tuple, as a record.
_kernel_record_value(names, call) = names === nothing ? call :
    Expr(:call, Expr(:curly, GlobalRef(Core, :NamedTuple), Expr(:tuple, map(QuoteNode, names)...)), call)
_kernel_plain_tuple(ex) = Meta.isexpr(ex, :tuple) && !_any_of(a -> Meta.isexpr(a, (:parameters, :(=), :kw)), ex.args)
function _kernel_arms_disagree(values, record_of)
    records = Any[]
    for value in values
        r = record_of(value)
        r === nothing || push!(records, r)
    end
    records = _unique(records)
    length(records) > 1 || (length(records) == 1 && _any_of(_kernel_plain_tuple, values))
end
function _kernel_plain_results(ex)
    ex isa Expr || return ex
    _kernel_record_call(ex) === nothing || return ex.args[2]
    ex.head in (:if, :elseif) && return Expr(ex.head, ex.args[1], Any[_kernel_plain_results(a) for a in ex.args[2:end]]...)
    ex.head === :block || return ex
    k = findlast(a -> !_kernel_is_line(a), ex.args)
    k === nothing ? ex : Expr(:block, ex.args[1:k-1]..., _kernel_plain_results(ex.args[k]), ex.args[k+1:end]...)
end

# The type of a multi-output child's value: a record with the fields `names`,
# or a tuple for `nothing`. No type when an output boundary is unannotated:
# like a single `Any` output, that is no type contract, and a `Tuple{Any,...}`
# annotation would box the caller's value.
function _kernel_outputs_type(spec::KernelSpec, names)
    types = Any[valtype(value) for value in outputs(spec)]
    any(T -> T === Any, types) && return nothing
    T = Core.apply_type(Tuple, types...)
    names === nothing ? T : Core.apply_type(NamedTuple, names, T)
end

# A definition-stable structural key for compiler-owned source operations.  It
# is deliberately unavailable to arbitrary Graph closures: only `@kernel` can
# mint a `_KernelSourceOp` with a token.  Reusing a captured child therefore reuses the
# key, while separately authored formulas have different tokens. A field, not a
# type parameter: the token is unique per definition, so as a parameter each build
# of one program compiled the recipes that hold it again.
#
# The token names the definition, not the values it closed over: a `@kernel`
# inside a function is one definition however often the function builds it,
# and each build captures that call's locals. `captures` holds them, so two
# builds over other values are two computations (snag
# `compose-merges-c-19d03261`: `lit(2)` and `lit(3)` composed into one caller
# both read 2). The key compares as `===` does (the default `isequal` and
# `hash` of an immutable struct): bits values by value, so two builds over
# equal numbers still share one computation, and mutable objects by identity,
# so two equal arrays stay two values, either of which may change before a call.
struct _KernelProvenanceKey
    token::Symbol
    captures::Any
end

# The values a source operation closed over: its source record's captures
# (`_KernelSource`, or the record behind branch, split, reduction or gather
# metadata, whose parts close over the same locals), else the callable itself,
# which `===` then compares whole.
Base.@nospecializeinfer function _kernel_provenance_captures(@nospecialize(op::_KernelSourceOp))
    f = getfield(op, :f)
    record = _source_record(f)
    record === nothing ? f : _source_captures(record)
end

# Graph assembly reads `recipe.op` as an unknown subtype of `_KernelSourceOp`.
# The token is a field read with the `getfield` builtin, so no reader is
# compiled again for every authored op type.
Base.@nospecializeinfer _kernel_source_token(@nospecialize(op::_KernelSourceOp)) =
    getfield(op, :token)::Symbol

# Inverse recognition uses the callable retained when an exact call was
# authored. Looking up a recipe's source binding later could observe a
# different function after a mutable global is rebound.
function _kernel_operation_identity(recipe::Recipe)
    op = recipe.op
    op isa _KernelSourceOp || return op
    call_identity = getfield(op, :call_identity)
    call_identity === nothing ? op : getfield(call_identity, 1)
end

# The callable of an exact call or a raw operation in a key that graph assembly
# makes. Julia compares this struct by `===` and hashes it by `objectid`. The
# callable itself would be asked by its author's `==` and `hash`, and two that
# call themselves equal can still compute different values.
struct _ByIdentity
    value::Any
end

# Provenance CSE key assigned when a child recipe is cloned into a parent
# graph (nested-spec splice and merge/compose). An explicit `cse_key` always
# wins and effectful recipes keep `nothing` (`add!` never CSE-merges those).
# Otherwise the key names the computation: compiler-owned source operations
# reuse their definition token with the values they captured
# (`_KernelProvenanceKey`), except exact calls retained through lowering.
# Those calls, like raw operations, key on callable identity, cost and output
# types, and on the lowering mode (whether the recipe is pure).
# Every other operation keys on `(op, cost, output types)`, the operation by
# identity (`_ByIdentity`), so that repeated splices of the same pure call merge
# instead of manufacturing one alternative producer per call site (the planner's
# exact search is exponential in the number of such producers).
# Cost rides along so a cheaper spelling still wins the plan instead of being
# absorbed by an earlier expensive one; output types ride along so a
# narrower/wider redeclaration never aliases (which `add!` would reject).
function _kernel_provenance_key(recipe::Recipe)
    recipe.cse_key !== nothing && return recipe.cse_key
    recipe.effectful && return nothing
    op = recipe.op
    if op isa _KernelSourceOp
        call_identity = getfield(op, :call_identity)
        call_identity === nothing &&
            return _KernelProvenanceKey(_kernel_source_token(op),
                                        _kernel_provenance_captures(op))
        return (:kernel_lowered_call, _ByIdentity(call_identity), recipe.cost,
                map(valtype, recipe.outputs))
    end
    (:kernel_plain_op, _ByIdentity(op), recipe.cost, map(valtype, recipe.outputs))
end

# The key of one of the two identity recipes around a guarded call's private
# boundary (`_kernel_add!`): `:entry` reads the child's result into the
# boundary, `:exit` reads the boundary into the call's result. A splice of the
# caller clones each with this key, so structural CSE merges it only with the
# same recipe of another invocation over the same value, whose check then also
# reads the merged boundary. Under the plain identity key the boundary's
# synthesized inverse (`child_result = identity(boundary)`,
# `_kernel_synthesize_inverse_edges!`) merged with the exit: the child's
# unchecked result joined the call's result, the child's own producer then
# computed that result without the boundary, and the plan left out the
# argument check. The output type rides along as in the plain key. The key of
# `:entry` also names the call's check and its arguments (`calls`): two calls with
# equal results share the boundary only where one check speaks for both. Otherwise
# a plan could not tell which of them it makes, and whose arguments are checked.
_call_boundary_key(role::Symbol, output::Value, calls = nothing) =
    (:authored_call_boundary, role, (valtype(output),), calls)

# Aliases can still join after a recipe is filed. Index the check by its
# signature alone and compare its operands in the current graph, just as
# _cse_recipe compares the ordinary inputs to a recipe.
struct _CallIdentity
    check::DataType
    args::Vector{ValueId}
end
Base.hash(c::_CallIdentity, h::UInt) = hash(c.check, h)
function _same_call(g::Graph, a::_CallIdentity, b::_CallIdentity)
    a.check === b.check && length(a.args) == length(b.args) &&
        all(i -> canon_id(g, a.args[i]) == canon_id(g, b.args[i]), eachindex(a.args))
end
const _CheckedEntryKey = Tuple{Symbol,Symbol,Tuple,Vector{_CallIdentity}}
Base.@nospecializeinfer function _same_recipe_key(g::Graph, @nospecialize(a), @nospecialize(b))
    a isa _CheckedEntryKey && b isa _CheckedEntryKey || return isequal(a, b)
    a[1] === b[1] && a[2] === b[2] && a[3] === b[3] || return false
    left, right = a[4], b[4]
    length(left) == length(right) && all(i -> _same_call(g, left[i], right[i]), eachindex(left))
end

# The keys that a clone of `source`'s recipes into `graph` gets, `mapped` being its values
# there: provenance keys, where an `:entry` names its call as `graph` knows it.
struct _SpliceKeys
    graph::Graph
    source::Graph
    mapped::Dict{ValueId,Value}
    calls::Dict{ValueId,Vector{InputCheck}}   # by the checked result, in `source`
end
function _SpliceKeys(graph::Graph, mapped::Dict{ValueId,Value}, source::Graph)
    calls = Dict{ValueId,Vector{InputCheck}}()
    for c in source.checks
        c.f isa _AuthoredCallCheck && push!(get!(Vector{InputCheck}, calls, canon_id(source, c.input)), c)
    end
    _SpliceKeys(graph, source, mapped, calls)
end
function (keys::_SpliceKeys)(recipe::Recipe)
    key = _kernel_provenance_key(recipe)
    _kernel_call_boundary(recipe) && key[2] === :entry || return key
    output = only(recipe.outputs)
    calls = _CallIdentity[]
    for c in get(keys.calls, canon_id(keys.source, output.id), ())
        call = _CallIdentity(typeof(c.f), ValueId[keys.mapped[a.id].id for a in c.args])
        any(other -> _same_call(keys.graph, other, call), calls) || push!(calls, call)
    end
    _call_boundary_key(:entry, output, calls)
end
# Whether `recipe` is one of those two identities, in the graph that spliced
# the call or in any graph a later splice cloned it into (a clone keeps its key).
_kernel_call_boundary(recipe::Recipe) = (key = recipe.cse_key;
    key isa Tuple && !isempty(key) && first(key) === :authored_call_boundary)

# Endpoint signature types are unique per generated endpoint view; these
# checks need only the signature's kind.
_kernel_inline_signature_supported(@nospecialize(::Any)) = false
_kernel_inline_signature_supported(::Nothing) = true
_kernel_inline_signature_supported(@nospecialize(::_KernelEndpointCallSignature)) = true
function _kernel_inline_signature_supported(
    ::_KernelCallSignature{P,K,M},
) where {P,K,M}
    isempty(K)
end

Base.@nospecializeinfer function _kernel_inline_call_inputs(ins, source,
                                                          @nospecialize(signature = nothing))
    signature isa _KernelEndpointCallSignature && return _tuple(ins)
    source isa Expr && source.head === :call || return _tuple(ins)
    available = Dict{Symbol,Any}(value.name => value for value in ins)
    args = _kernel_bound_arguments(source, signature)
    _all_of(arg -> arg isa Symbol && haskey(available, arg), args) || return _tuple(ins)
    _tuple(available[arg] for arg in args)
end

function _kernel_inline_alias!(graph::Graph, from::Value, to::Value, context)
    from_type = valtype(from)
    to_type = valtype(to)
    context == "input" || from_type == to_type || from_type === Any || to_type === Any || throw(ArgumentError(
        "nested kernel $context type mismatch: :$(from.name) has type $from_type, " *
        "but :$(to.name) has type $to_type; declare the caller boundary with the " *
        "exact nested boundary type"))
    # An omitted annotation is no type contract: an unannotated side reads the
    # other side's value directly (`_kernel_alias!`). A differing declaration
    # keeps the identity/conversion recipe of an ordinary typed assignment, so
    # neither the caller nor the child loses its declared boundary type.
    _kernel_alias!(graph, from, to, identity, context == "input" ? 0.0 : 1.0)
end

function _kernel_source_proves(graph::Graph, value::Value, T)
    declaration = value.declaration
    declaration === nothing && (declaration = graph.values[canon_id(graph, value.id)].declaration)
    declaration !== nothing && declaration.type <: T
end

# Elide only a conversion whose identity is fixed by a built-in scalar type
# and an explicit source contract. User-owned convert methods remain visible.
function _kernel_assignment_identity(graph::Graph, target::Value, source::Value)
    declaration = target.declaration
    declaration === nothing && return true
    _converts(declaration) || return true
    T = declaration.type
    T in (Bool, Int8, Int16, Int32, Int64, Int128,
          UInt8, UInt16, UInt32, UInt64, UInt128, Float16, Float32, Float64) &&
        _kernel_source_proves(graph, source, T)
end

# The boundary a nested call must match wherever a kernel body lowers it:
# spliced into a straight-line recipe (`_kernel_add!`), after
# `_kernel_bind_call` gave each port its argument, or applied in a lazy arm,
# loop or closure (`_kernel_unspliced_call_lowering`).
Base.@nospecializeinfer function _kernel_check_nested_call(
        @nospecialize(spec::KernelSpec), argument_count::Int)
    port_count = length(inputs(spec))
    argument_count == port_count || throw(ArgumentError(
        "nested KernelSpec call has $argument_count argument(s), but its default HAVE " *
        "boundary has $port_count port(s)"))
    nothing
end

# The values that a spliced call gives the HAVE ports, and the call that names
# them. `_kernel_bind_call` bound the calls whose child is known where the
# caller is written. A child that only the run of a builder knows, such as the
# argument of a function, is called here as written: `child(x)`. Its omitted
# defaults become recipes, and a call it cannot take is refused in the same
# words.
Base.@nospecializeinfer function _kernel_bind_inputs!(
        graph::Graph, call_inputs::Tuple, @nospecialize(spec::KernelSpec), source)
    getfield(spec, :call_signature) isa _KernelCallSignature && Meta.isexpr(source, :call) ||
        return call_inputs, source
    formals = _kernel_call_formals(spec)
    P, K = formals.positional, formals.keywords
    _any_of(identity, formals.optional) || !isempty(K) || return call_inputs, source
    positional, names, _, _ = _kernel_call_arguments(source.args[2:end])
    isempty(names) || return call_inputs, source
    n = length(positional)
    isempty(K) && n == length(P) && return call_inputs, source
    _kernel_required_count(formals) <= n <= length(P) &&
        _all_of(i -> formals.optional[length(P)+i], eachindex(K)) || _kernel_refuse_call(source, formals)
    bound = Any[call_inputs...]
    for (i, formal) in enumerate(inputs(spec))
        i <= n && continue
        argument = value!(graph, _kernel_gensym(:kernel_argument), valtype(formal))
        given = _tuple(bound)
        provider = formals.providers[i]
        _add_recipe!(graph, given, (argument,), provider, 1.0, nothing, false,
                     Expr(:call, QuoteNode(provider), (value.name for value in given)...))
        push!(bound, argument)
    end
    _tuple(bound), _kernel_bound_call(source.args[1], spec, Any[value.name for value in bound])
end

# Generated endpoint views give this structural splicer a new concrete
# `KernelSpec` type repeatedly. The splice only inspects and clones that value;
# avoiding inference per view leaves the cloned recipes unchanged.
"""
Splice a direct stateless `KernelSpec` call into its caller's graph.

The callee is cloned with fresh `Value` identities on every call, then its
default HAVE boundary is aliased to the call arguments and its default WANT
boundary to the assignment outputs. Consequently the outer planner sees every
callee recipe and can prune, fuse, CSE, visualize, or prepare it normally; no
runtime `KernelSpec` call remains.
"""
Base.@nospecializeinfer function _kernel_add!(
        graph::Graph, @nospecialize(ins), @nospecialize(outs),
        @nospecialize(spec::KernelSpec), cost, cse_key, effectful,
        source = _NO_KERNEL_SOURCE, destructured::Bool = false)
    cost == 1.0 && cse_key === nothing && effectful === false ||
        throw(ArgumentError(
            "nested KernelSpec calls do not accept call-site @recipe metadata; " *
            "put cost, cse_key, or effectful metadata on the nested kernel's recipes"))

    child_inputs = inputs(spec)
    child_outputs = outputs(spec)
    call_inputs, source = _kernel_bind_inputs!(graph,
        _kernel_inline_call_inputs(ins, source, getfield(spec, :call_signature)), spec, source)
    _kernel_check_nested_call(spec, length(call_inputs))

    # A multi-output child bound to ONE name (`t = child(x)`, or a strict
    # subexpression `child(x).a` lifted into a generated port) is a record of
    # its results. Splice the child into hidden output values and pack them
    # into the caller's port. The pack reads every output, so the complete
    # child WANT boundary is computed even when a later projection reads one
    # field; destructuring keeps per-output pruning.
    if !destructured && length(outs) == 1 && length(child_outputs) > 1
        packed = only(outs)
        tuple_type = Core.apply_type(Tuple, Any[valtype(value) for value in child_outputs]...)
        declared = valtype(packed)
        names = declared <: Tuple ? nothing : _kernel_record_names(spec)
        packed_type = names === nothing ? tuple_type : Core.apply_type(NamedTuple, names, tuple_type)
        typeintersect(packed_type, declared) === Union{} && throw(ArgumentError(
            "nested KernelSpec call returns the $(length(child_outputs)) results " *
            "$packed_type, but :$(packed.name) is declared $declared; destructure the " *
            "results, e.g. `(a, b) = f(x)`, or declare a named tuple or a tuple type"))
        hidden = Tuple(value!(graph, gensym(:nested_output), valtype(value))
                       for value in child_outputs)
        _kernel_add!(graph, call_inputs, hidden, spec, cost, cse_key, effectful, source,
                     true)
        pack_source = names === nothing ? Expr(:tuple, (value.name for value in hidden)...) :
            Expr(:tuple, Expr(:parameters, (Expr(:kw, n, value.name) for (n, value) in zip(names, hidden))...))
        _add_recipe!(graph, hidden, (packed,), names === nothing ? _kernel_tuple_pack : _KernelRecord{names}(),
                     cost, nothing, false, pack_source)
        return _reindex_rerooted_producers!(graph)
    end
    # A single-output child returns its one value, so `(a,) = child(x)` binds
    # that value's first element, as for any other right side.
    if destructured && length(outs) == 1 && length(child_outputs) == 1
        whole = value!(graph, gensym(:nested_output), valtype(only(child_outputs)))
        _kernel_add!(graph, call_inputs, (whole,), spec, cost, cse_key, effectful, source)
        _kernel_add_first!(graph, whole, only(outs))
        return _reindex_rerooted_producers!(graph)
    end
    # Julia's `(a,) = t` binds the leading elements and ignores the rest. The
    # unnamed trailing outputs become hidden values, so the planner still
    # prunes the child recipes only they need.
    if destructured && length(outs) < length(child_outputs)
        trailing = Tuple(value!(graph, gensym(:nested_output), valtype(value))
                         for value in child_outputs[length(outs)+1:end])
        outs = (Tuple(outs)..., trailing...)
    end
    length(outs) == length(child_outputs) || throw(ArgumentError(
        "nested KernelSpec call destructures $(length(outs)) name(s), but its default " *
        "WANT boundary has only $(length(child_outputs)) port(s)"))

    child_graph = getfield(spec, :graph)
    child_have = Set{ValueId}(_operand_ids(child_graph, Tuple(child_inputs)))
    argument_types = Tuple(_input_list(
        v -> v.declaration === nothing ? Any : v.declaration.type, Tuple(child_inputs)))
    guarded = false
    for (index, actual) in enumerate(call_inputs)
        index <= length(argument_types) || break
        T = argument_types[index]
        T !== Any && !_kernel_source_proves(graph, actual, T) && (guarded = true; break)
    end
    # The call owns a lexical namespace under the caller's name for its result:
    # the child's values are named `result.name`, as a bound child endpoint's
    # are `standard.name`, so an argument RK passes through a hygienic port
    # reads as `result.formal`. A result that joins the caller's result class
    # below keeps its own name and is shown by the caller's. One the call keeps
    # apart, behind an argument check or a conversion the child's own
    # declarations do not prove (as `_kernel_assignment_identity` decides below
    # for the clone), is a value of its own: it is scoped too, the returned
    # `__return__` included (`lp.logpdf`, `z.__return__`), rather than shown
    # by a bare child name that every call of the child shares. A generated
    # result name (a lifted subexpression) or several results scope nothing.
    scope = length(outs) == 1 && !_generated_value_name(first(outs).name) ?
        first(outs).name : nothing
    results = Set{ValueId}(_operand_ids(child_graph, Tuple(child_outputs)))
    apart = Set{ValueId}(canon_id(child_graph, result.id)
                         for (actual, result) in zip(outs, child_outputs)
                         if guarded || !_kernel_assignment_identity(child_graph, actual, result))
    cloned = Dict{ValueId,Value}()
    # An input recovered by an inverse can have a check of its own.
    formals = Set{ValueId}()
    for id in sort!(collect(keys(child_graph.values)))
        value = child_graph.values[id]
        class = canon_id(child_graph, id)
        value.declaration !== nothing && value.declaration.role === :input && push!(formals, class)
        name = scope === nothing ? value.name :
            class in apart && (value.name === _KERNEL_RETURN_PORT ||
                               !_generated_value_name(value.name)) ||
            !(class in results) && !_generated_value_name(value.name) ?
                _kernel_scoped_port(scope, value.name) : value.name
        # Formal contracts belong to this invocation, not to every parent
        # cut that happens to take the same actual as an input.
        declaration = canon_id(child_graph, id) in child_have ? nothing : value.declaration
        cloned[id] = value!(graph, name, valtype(value); declaration)
    end

    # Preserve all proven aliases before attaching the cloned boundary. Alias
    # chains remain valid if a later boundary attachment reparents their final
    # canonical representative.
    for id in sort!(collect(keys(child_graph.aliases)))
        root = canon_id(child_graph, id)
        # A converted value and its input are one value in the child already.
        # A typed local can likewise be the sole producer of an unannotated
        # result. The copied recipe still assigns to that local. Rebuilding
        # the alias as an assignment in the other direction would create
        # another conversion and a reverse identity for reading the result.
        if _input_assignment(child_graph.values[id]) ||
                (_converts(cloned[id].declaration) && cloned[root].declaration === nothing &&
                 valtype(cloned[id]) === valtype(cloned[root]) && !(root in formals) &&
                 _sole_assignment(child_graph, root, id))
            _kernel_join!(graph, cloned[id], cloned[root])
        else
            _kernel_inline_alias!(graph, cloned[id], cloned[root], "internal alias")
        end
    end
    for (actual, formal) in zip(call_inputs, child_inputs)
        _kernel_inline_alias!(graph, cloned[formal.id], actual, "input")
        _kernel_follow!(graph, cloned[formal.id], actual)
    end
    _kernel_clone_definitions!(graph, cloned, child_graph; hidden = true)
    child_read = Set{ValueId}(canon_id(child_graph, value.id)
                          for recipe in child_graph.recipes for value in recipe.inputs)
    cloned_ids = Set{ValueId}(value.id for value in values(cloned))
    guard_anchors = Value[]
    check_type = guarded ? _AuthoredCallCheck{Core.apply_type(Tuple, argument_types...),
        Tuple(_input_list(v -> v.name, Tuple(child_inputs)))} : Nothing
    for (actual, formal) in zip(outs, child_outputs)
        result = cloned[formal.id]
        root = canon_id(graph, result.id)
        result_type = valtype(graph.values[root])
        if guarded || !_kernel_assignment_identity(graph, actual, result)
            # Keep a live call boundary even for `child(x) = x` or a constant
            # child. Its argument checks must not vanish through aliasing.
            if guarded
                # A private boundary identifies this invocation even when
                # the caller's output has a different alternative producer.
                # Its identity is its own; its name is the caller's
                # (`lp.checked_call`), so the program reads the same whatever
                # the process built before it.
                boundary = value!(graph, _kernel_scoped_port(actual.name, :checked_call),
                                  valtype(result))
                call = _CallIdentity(check_type, ValueId[a.id for a in call_inputs])
                _add_recipe!(graph, (result,), (boundary,), identity, 0.0,
                             _call_boundary_key(:entry, boundary, [call]), false,
                             Expr(:call, GlobalRef(Base, :identity), result.name))
                push!(guard_anchors, boundary)
                result = boundary
            end
            _add_recipe!(graph, (result,), (actual,), identity, guarded ? 0.0 : 1.0,
                         guarded ? _call_boundary_key(:exit, actual) : nothing, false,
                         Expr(:call, GlobalRef(Base, :identity), result.name))
        elseif root in cloned_ids &&
           (result_type == valtype(graph.values[canon_id(graph, actual.id)]) ||
            result_type === Any && !(canon_id(child_graph, formal.id) in child_read))
            # The child's result is the caller's assigned value: the caller's
            # value stays canonical, so a port keeps its own name (plans name
            # HAVE values by their canonical value). An unannotated result that
            # no child recipe reads takes a caller declaration, which converts
            # it where the child computes it, exactly as `actual = identity(result)`.
            # That assignment is an identity (checked above). The reverse one,
            # which `_kernel_alias!` would check here, never runs: a typed
            # `result` is converted by the child's own recipe.
            _kernel_join!(graph, result, actual)
        else
            _kernel_inline_alias!(graph, actual, result, "output")
        end
        _kernel_follow!(graph, actual, result)
    end

    splice_key = _SpliceKeys(graph, cloned, child_graph)
    for recipe in child_graph.recipes
        # A nested recipe that produces only HAVE values recomputes
        # caller-supplied inputs: every nested HAVE is aliased to a caller
        # actual just above, so the values are available with no recipe.
        # Cloning it manufactures a spurious alternative producer for every
        # call site, and the planner's exact search is exponential in the
        # number of such producers. Recipes with any non-HAVE output are
        # kept unchanged, and effectful recipes are never skipped.
        if !recipe.effectful && all(
                o -> canon_id(child_graph, o.id) in child_have, recipe.outputs)
            continue
        end
        _add_recipe!(graph,
             Tuple(_input_list(value -> cloned[value.id], recipe.inputs)),
             Tuple(_input_list(value -> cloned[value.id], recipe.outputs)),
             recipe.op, recipe.cost, splice_key(recipe),
             recipe.effectful, recipe.source)
    end
    # The child's input checks follow its values: one runs in a cut that takes
    # the caller's actual as an input.
    _kernel_clone_checks!(graph, cloned, child_graph; called = child_have)
    if guarded
        body = Any[]
        for r in child_graph.recipes, v in r.outputs
            canon_id(child_graph, v.id) in child_have || push!(body, cloned[v.id])
        end
        check = check_type((body..., guard_anchors..., outs...))
        for output in guard_anchors
            push!(graph.checks, InputCheck(output.id, check, Tuple(call_inputs)))
        end
    end
    # The splice added aliases and recipes only, so the producer index is stale
    # only where an alias moved a class that already had producers.
    _reindex_rerooted_producers!(graph)
end

function _sole_assignment(g::Graph, root::ValueId, id::ValueId)
    producers = producers_of(g, root)
    length(producers) == 1 || return false
    r = g.recipes[only(producers)]
    length(r.outputs) == 1 && only(r.outputs).id == id
end

# A SINGLE-DEFINITION bare-identity recipe `b = a` (RHS a bare port, not a call) makes `b` a
# CANONICAL ALIAS of `a` (RK 2026-08-27): both authored names resolve to ONE canonical Value —
# one physical slot, one shared validity/currentness — instead of a distinct Value joined by an
# opaque identity Recipe. Both authored names stay in `ports`/`port_order` for reporting.
#
# SOUNDNESS: it merges canonical CLASSES (`src=canon_id(from)`, `dst=canon_id(to)`) and is a
# NO-OP when they already coincide, so a reverse/transitive `a=b; b=a` cannot build a cycle or
# reparent incorrectly. It collapses ONLY a PROVEN identity: both classes declare the same type,
# or `from`'s class declares none (an omitted annotation is no type contract, so `b = a` with an
# unannotated `b` reads `a` itself, declared type included). A typed conversion (`b::T = a::U`,
# T≠U, or `b::T` from an unannotated `a`) is uncertain, so the ordinary identity Recipe is kept.
# A class's root carries the class's declared type (`Any` when no member declares one).
# The caller hard-aliases only outputs with EXACTLY ONE authored definition (`b=a; b=c` are
# alternative producers, not a proof `a===c`).
function _kernel_alias!(graph::Graph, from::Value, to::Value, @nospecialize(op), cost,
                        @nospecialize(source = _NO_KERNEL_SOURCE))
    src = canon_id(graph, from.id)
    dst = canon_id(graph, to.id)
    src == dst && return graph                       # already one class (reverse/transitive)
    from_type = valtype(graph.values[src])
    if (from_type == valtype(graph.values[dst]) || from_type === Any) &&
       _kernel_assignment_identity(graph, from, to)
        _kernel_join!(graph, from, to)
    else                                             # typed conversion → keep the ordinary recipe
        _add_recipe!(graph, (to,), (from,), op, cost, nothing, false, source)
    end
    graph
end

# Make `from`'s class part of `to`'s, for a caller that has proven them equal.
function _kernel_join!(graph::Graph, from::Value, to::Value)
    src = canon_id(graph, from.id)
    dst = canon_id(graph, to.id)
    src == dst && return graph
    graph.aliases[src] = dst
    graph.version += 1                               # a real canonical mutation (like CSE/merge)
    graph
end

# `argument = result`, where `result` is the converted value of an inverse
# (`inv(f, z)::T`) and `argument` is `f`'s own. The argument stays the value of
# the pair: a caller supplies it by name, and a plan reports it. Of two
# different types each keeps its value, so the argument's check still runs.
function _kernel_alias_argument!(graph::Graph, argument::Value, result::Value,
                                 @nospecialize(op), cost,
                                 @nospecialize(source = _NO_KERNEL_SOURCE))
    type(v) = valtype(graph.values[canon_id(graph, v.id)])
    if type(argument) == type(result)
        _kernel_join!(graph, result, argument)
        _reindex_rerooted_producers!(graph)          # `result` already has its recipe
    else
        _add_recipe!(graph, (result,), (argument,), op, cost, nothing, false, source)
    end
    graph
end

# The value that a recipe with a type, `@recipe W::T = rhs`, assigns to `W`, an input of the
# kernel too: a value of its own, which converts as a typed local does, joined with the input. The
# input keeps its declaration, so a value that the caller or another recipe gives is checked.
function _kernel_typed_output!(graph::Graph, input::Value)
    declaration = input.declaration
    declaration === nothing && return input
    result = value!(graph, input.name, valtype(input);
                    declaration = _AuthoredDeclaration(declaration.type, :assigned))
    _kernel_join!(graph, result, input)
    _kernel_follow!(graph, result, input)
    result
end
# The values that recipes with a type assign to the input `port`, under its own name.
_kernel_input_assignments(graph::Graph, port::Value) =
    ValueId[id for (id, v) in graph.values if _input_assignment(v) && v.name === port.name &&
            canon_id(graph, id) == canon_id(graph, port.id)]
# `@recipe W::T = a`: one value where `a` is declared with such a type, else a conversion.
function _kernel_alias_typed!(graph::Graph, input::Value, from::Value, @nospecialize(op), cost,
                              @nospecialize(source = _NO_KERNEL_SOURCE))
    declaration = input.declaration
    declaration === nothing || _kernel_source_proves(graph, from, declaration.type) ||
        (input = _kernel_typed_output!(graph, input))
    _kernel_assign_alias!(graph, input, from, op, cost, source)
end

# --- macro parsing ---------------------------------------------------------

_kernel_is_line(ex) = ex isa LineNumberNode

function _kernel_port_decl(ex; typed::Bool = false)
    if ex isa Symbol
        typed && throw(ArgumentError(
            "new kernel port :$ex needs an explicit type annotation, for example $ex::Float64"))
        return ex, nothing
    end
    if ex isa Expr && ex.head === :(::) && length(ex.args) == 2
        name = ex.args[1]
        name isa Symbol && return name, ex.args[2]
    end
    throw(ArgumentError(
        "kernel ports must be names or typed names such as x::Float64; got $(_repr_of(ex))"))
end

function _kernel_bound_names!(names::Set{Symbol}, ex)
    ex isa Symbol && (push!(names, ex); return names)
    ex isa Expr || return names
    if ex.head === :(::) || ex.head === :kw || ex.head === :(=)
        _kernel_bound_names!(names, ex.args[1])
    elseif ex.head === :tuple || ex.head === :parameters
        for arg in ex.args
            _kernel_bound_names!(names, arg)
        end
    elseif ex.head === :(...)
        _kernel_bound_names!(names, ex.args[1])
    end
    names
end

function _kernel_assignment_names!(names::Set{Symbol}, lhs)
    if lhs isa Symbol
        push!(names, lhs)
    elseif lhs isa Expr && lhs.head in (:(::), :kw, :(...))
        _kernel_assignment_names!(names, lhs.args[1])
    elseif lhs isa Expr && lhs.head in (:tuple, :parameters)
        for arg in lhs.args
            _kernel_assignment_names!(names, arg)
        end
    elseif lhs isa Expr && lhs.head === :call && lhs.args[1] isa Symbol
        # Short-form local function definition: f(args...) = body.
        push!(names, lhs.args[1])
    elseif lhs isa Expr && lhs.head === :where
        _kernel_assignment_names!(names, lhs.args[1])
    end
    names
end

function _kernel_assignment_lhs_reads!(out::Vector{Symbol}, seen::Set{Symbol}, lhs,
                                       known::Set{Symbol}, assigned::Set{Symbol},
                                       hidden::Set{Symbol})
    lhs isa Symbol && return assigned
    lhs isa Expr || return assigned
    if lhs.head === :(::)
        _kernel_assignment_lhs_reads!(
            out, seen, lhs.args[1], known, assigned, hidden,
        )
        for annotation in lhs.args[2:end]
            _kernel_free_ports_flow!(
                out, seen, annotation, known, assigned, hidden,
            )
        end
    elseif lhs.head in (:tuple, :parameters)
        for target in lhs.args
            _kernel_assignment_lhs_reads!(
                out, seen, target, known, assigned, hidden,
            )
        end
    elseif lhs.head === :kw
        _kernel_assignment_lhs_reads!(
            out, seen, lhs.args[1], known, assigned, hidden,
        )
        _kernel_free_ports_flow!(
            out, seen, lhs.args[2], known, assigned, hidden,
        )
    elseif lhs.head === :(...)
        _kernel_assignment_lhs_reads!(
            out, seen, lhs.args[1], known, assigned, hidden,
        )
    else
        # Mutation targets such as `a[i]` and `obj.field` evaluate only their
        # receiver/index components; the ordinary expression walker already
        # treats property labels as inert.
        _kernel_free_ports_flow!(out, seen, lhs, known, assigned, hidden)
    end
    assigned
end

function _kernel_function_parameters!(names::Set{Symbol}, signature)
    if signature isa Expr && signature.head === :(::)
        _kernel_function_parameters!(names, signature.args[1])
    elseif signature isa Expr && signature.head === :where
        _kernel_function_parameters!(names, signature.args[1])
        for parameter in signature.args[2:end]
            target = parameter isa Expr && parameter.head in (:<:, :>:) ?
                     parameter.args[1] : parameter
            _kernel_bound_names!(names, target)
        end
    elseif signature isa Expr && signature.head === :call
        signature.args[1] isa Symbol && push!(names, signature.args[1])
        for arg in signature.args[2:end]
            _kernel_bound_names!(names, arg)
        end
    else
        _kernel_bound_names!(names, signature)
    end
    names
end

function _kernel_function_name!(names::Set{Symbol}, signature)
    if signature isa Expr && signature.head in (:(::), :where)
        _kernel_function_name!(names, signature.args[1])
    elseif signature isa Expr && signature.head === :call
        signature.args[1] isa Symbol && push!(names, signature.args[1])
    elseif signature isa Symbol
        push!(names, signature)
    end
    names
end

function _kernel_callable_name!(names::Set{Symbol}, signature)
    while signature isa Expr && signature.head in (:(::), :where)
        signature = signature.args[1]
    end
    if signature isa Expr && signature.head === :call &&
       signature.args[1] isa Symbol
        push!(names, signature.args[1])
    end
    names
end

function _kernel_where_names!(names::Set{Symbol}, signature)
    signature isa Expr || return names
    if signature.head === :where
        for parameter in signature.args[2:end]
            target = parameter isa Expr && parameter.head in (:<:, :>:) ?
                     parameter.args[1] : parameter
            _kernel_bound_names!(names, target)
        end
        _kernel_where_names!(names, signature.args[1])
    elseif signature.head === :(::)
        _kernel_where_names!(names, signature.args[1])
    end
    names
end

function _kernel_signature_annotations!(annotations::Vector{Any}, signature)
    signature isa Expr || return annotations
    if signature.head === :(::)
        _kernel_signature_annotations!(annotations, signature.args[1])
        append!(annotations, signature.args[2:end])
    elseif signature.head === :where
        _kernel_signature_annotations!(annotations, signature.args[1])
        for parameter in signature.args[2:end]
            if parameter isa Expr && parameter.head in (:<:, :>:)
                append!(annotations, parameter.args[2:end])
            end
        end
    elseif signature.head in (:call, :parameters, :tuple)
        start = signature.head === :call ? 2 : 1
        for argument in signature.args[start:end]
            _kernel_signature_annotations!(annotations, argument)
        end
    elseif signature.head === :kw || signature.head === :(...)
        _kernel_signature_annotations!(annotations, signature.args[1])
    end
    annotations
end

_kernel_signature_annotations(signature) =
    _kernel_signature_annotations!(Any[], signature)

function _kernel_function_arguments(signature)
    while signature isa Expr && signature.head in (:(::), :where)
        signature = signature.args[1]
    end
    signature isa Expr && signature.head === :call || return Any[]
    positional = Any[]
    keywords = Any[]
    for argument in signature.args[2:end]
        if argument isa Expr && argument.head === :parameters
            append!(keywords, argument.args)
        else
            push!(positional, argument)
        end
    end
    append!(positional, keywords)
end

_kernel_iterators(ex::Expr) = ex.head === :block ? ex.args : (ex,)

# Precollect only lexical declarations owned by the current hard scope. Plain
# assignments are handled in statement order below; nested loop/catch/function
# scopes must not turn a conditional write into an unconditional shadow.
function _kernel_explicit_locals!(names::Set{Symbol}, ex)
    ex isa Expr || return names
    ex.head === :quote && return names
    if ex.head === :function
        _kernel_function_name!(names, ex.args[1])
        return names
    elseif ex.head === :(=) && _kernel_is_method_signature(ex.args[1])
        _kernel_function_name!(names, ex.args[1])
        return names
    elseif ex.head in (:local, :global)
        for declaration in ex.args
            target = declaration isa Expr && declaration.head === :(=) ?
                     declaration.args[1] : declaration
            _kernel_assignment_names!(names, target)
        end
        return names
    elseif ex.head in (:->, :let, :generator, :comprehension,
                       :for, :while, :try)
        return names
    end
    for arg in ex.args
        _kernel_explicit_locals!(names, arg)
    end
    names
end

function _kernel_port_read!(out::Vector{Symbol}, seen::Set{Symbol}, name::Symbol,
                            known::Set{Symbol}, assigned::Set{Symbol},
                            hidden::Set{Symbol})
    if name in known && !(name in assigned) && !(name in hidden) && !(name in seen)
        push!(out, name)
        push!(seen, name)
    end
    assigned
end

function _kernel_function_default_reads!(
    out::Vector{Symbol}, seen::Set{Symbol}, signature, known::Set{Symbol},
    assigned::Set{Symbol}, hidden::Set{Symbol},
)
    signature_hidden = copy(hidden)
    _kernel_function_name!(signature_hidden, signature)
    _kernel_where_names!(signature_hidden, signature)
    for argument in _kernel_function_arguments(signature)
        if argument isa Expr && argument.head === :kw
            # Earlier positional/keyword parameters are in scope, while the
            # parameter currently being defaulted is not yet bound.
            _kernel_free_ports_flow!(
                out, seen, argument.args[2], known,
                copy(assigned), signature_hidden,
            )
            parameter_names = Set{Symbol}()
            _kernel_bound_names!(parameter_names, argument.args[1])
            union!(signature_hidden, parameter_names)
        else
            _kernel_bound_names!(signature_hidden, argument)
        end
    end
    nothing
end

function _kernel_validate_function_signature!(
    signature, known::Set{Symbol}, assigned::Set{Symbol}, hidden::Set{Symbol},
)
    # Outer locals/definite writes cannot make a runtime value legal in a local
    # method signature. Only signature-owned lexical names are exempt.
    signature_hidden = Set{Symbol}()
    _kernel_callable_name!(signature_hidden, signature)
    _kernel_where_names!(signature_hidden, signature)
    for annotation in _kernel_signature_annotations(signature)
        reads = Symbol[]
        _kernel_free_ports_flow!(
            reads, Set{Symbol}(), annotation, known,
            Set{Symbol}(), signature_hidden,
        )
        isempty(reads) || throw(ArgumentError(
            "graph port :$(first(reads)) cannot appear in a nested local function " *
            "signature annotation; Julia method signatures cannot capture runtime " *
            "local types. Use a runtime isa/convert check or a module-qualified " *
            "static type instead"))
    end
    nothing
end

function _kernel_generator_iterator_flow!(
    out::Vector{Symbol}, seen::Set{Symbol}, iterator, known::Set{Symbol},
    assigned::Set{Symbol}, hidden::Set{Symbol},
)
    if iterator isa Expr && iterator.head in (:(=), :in)
        _kernel_free_ports_flow!(
            out, seen, iterator.args[2], known, assigned, hidden,
        )
        _kernel_assignment_lhs_reads!(
            out, seen, iterator.args[1], known, assigned, hidden,
        )
        iterator_names = Set{Symbol}()
        _kernel_bound_names!(iterator_names, iterator.args[1])
        union!(hidden, iterator_names)
        union!(assigned, iterator_names)
    elseif iterator isa Expr && iterator.head === :filter
        # Parser order is predicates first and the iterator source last, while
        # comma-form iterator sources all resolve in the incoming outer scope.
        # Only after every source/type has been evaluated do their binders hide
        # graph ports for the predicate and body.
        _kernel_generator_binding_group_flow!(
            out, seen, iterator.args[2:end], known, assigned, hidden,
        )
        for predicate in iterator.args[1:1]
            _kernel_free_ports_flow!(
                out, seen, predicate, known, assigned, hidden,
            )
        end
    elseif iterator isa Expr && iterator.head === :block
        for nested in iterator.args
            _kernel_generator_iterator_flow!(
                out, seen, nested, known, assigned, hidden,
            )
        end
    else
        _kernel_free_ports_flow!(
            out, seen, iterator, known, assigned, hidden,
        )
    end
    nothing
end

function _kernel_generator_binding_group_flow!(
    out::Vector{Symbol}, seen::Set{Symbol}, iterators, known::Set{Symbol},
    assigned::Set{Symbol}, hidden::Set{Symbol},
)
    incoming_hidden = copy(hidden)
    iterator_names = Set{Symbol}()
    for iterator in iterators
        if iterator isa Expr && iterator.head in (:(=), :in)
            _kernel_free_ports_flow!(
                out, seen, iterator.args[2], known, assigned, incoming_hidden,
            )
            _kernel_assignment_lhs_reads!(
                out, seen, iterator.args[1], known, assigned, incoming_hidden,
            )
            _kernel_bound_names!(iterator_names, iterator.args[1])
        else
            _kernel_free_ports_flow!(
                out, seen, iterator, known, assigned, incoming_hidden,
            )
        end
    end
    union!(hidden, iterator_names)
    union!(assigned, iterator_names)
    nothing
end

function _kernel_generator_flow!(
    out::Vector{Symbol}, seen::Set{Symbol}, ex::Expr, known::Set{Symbol},
    assigned::Set{Symbol}, hidden::Set{Symbol},
)
    if ex.head === :comprehension || ex.head === :flatten
        for nested in ex.args
            nested isa Expr && _kernel_generator_flow!(
                out, seen, nested, known, copy(assigned), copy(hidden),
            )
        end
        return nothing
    end
    ex.head === :generator || return _kernel_free_ports_flow!(
        out, seen, ex, known, assigned, hidden,
    )

    generator_hidden = copy(hidden)
    generator_assigned = copy(assigned)
    iterators = ex.args[2:end]
    if length(iterators) > 1
        _kernel_generator_binding_group_flow!(
            out, seen, iterators, known, generator_assigned, generator_hidden,
        )
    else
        for iterator in iterators
            _kernel_generator_iterator_flow!(
                out, seen, iterator, known, generator_assigned, generator_hidden,
            )
        end
    end
    body = ex.args[1]
    if body isa Expr && body.head in (:generator, :flatten)
        _kernel_generator_flow!(
            out, seen, body, known, generator_assigned, generator_hidden,
        )
    else
        _kernel_explicit_locals!(generator_hidden, body)
        _kernel_free_ports_flow!(
            out, seen, body, known, generator_assigned, generator_hidden,
        )
    end
    nothing
end

# The signature of a function definition without its return type, and the
# return types it declares (at most one). `c::T` on its own is a parameter.
function _kernel_split_return_type(signature)
    signature isa Expr || return signature, Any[]
    if signature.head === :where
        inner, types = _kernel_split_return_type(signature.args[1])
        return Expr(:where, inner, signature.args[2:end]...), types
    elseif signature.head === :(::) &&
           Meta.isexpr(signature.args[1], (:call, :where, :tuple))
        return signature.args[1], signature.args[2:end]
    end
    signature, Any[]
end

# A local function, in either form. Its parameters are names of its body only:
# the statement around it still reads a port that has the name of one. A return
# type is evaluated in the body, so unlike the signature it may read a port.
function _kernel_function_flow!(
    out::Vector{Symbol}, seen::Set{Symbol}, definition, body,
    known::Set{Symbol}, assigned::Set{Symbol}, hidden::Set{Symbol},
)
    signature, return_types = _kernel_split_return_type(definition)
    _kernel_validate_function_signature!(signature, known, assigned, hidden)
    _kernel_function_default_reads!(out, seen, signature, known, assigned, hidden)
    # The body captures the enclosing locals already written.
    body_hidden = union(hidden, assigned)
    _kernel_function_parameters!(body_hidden, signature)
    _kernel_explicit_locals!(body_hidden, body)
    for part in Any[return_types..., body]
        _kernel_free_ports_flow!(out, seen, part, known, Set{Symbol}(), body_hidden)
    end
    _kernel_callable_name!(assigned, signature)
    assigned
end

function _kernel_free_ports_flow!(out::Vector{Symbol}, seen::Set{Symbol}, ex,
                                  known::Set{Symbol}, assigned::Set{Symbol},
                                  hidden::Set{Symbol})
    ex isa Symbol && return _kernel_port_read!(
        out, seen, ex, known, assigned, hidden,
    )
    ex isa Expr || return assigned
    ex.head === :quote && return assigned

    if ex.head === :block
        for statement in ex.args
            _kernel_free_ports_flow!(out, seen, statement, known, assigned, hidden)
        end
    elseif ex.head === :tuple
        # In tuple expression context `name = value` / `name = value` under a
        # `:parameters` node is a named-tuple field, not a local assignment.
        for item in ex.args
            fields = item isa Expr && item.head === :parameters ? item.args : (item,)
            for field in fields
                if field isa Expr && field.head in (:(=), :kw)
                    _kernel_free_ports_flow!(
                        out, seen, field.args[2], known, assigned, hidden,
                    )
                else
                    _kernel_free_ports_flow!(
                        out, seen, field, known, assigned, hidden,
                    )
                end
            end
        end
    elseif ex.head === :call && length(ex.args) > 1 && Meta.isexpr(ex.args[2], :parameters) &&
           _kernel_call_assigns(ex)
        # The parser puts the keyword list first. In f(2x; k = (x = y; 1))
        # the calculation reads the input x, but in f(x; k = ...) the bare
        # name reads the new x. Visit the normalized call in that order.
        for arg in ex.args
            Meta.isexpr(arg, :parameters) || _only_reads_a_name(arg) ||
                _kernel_free_ports_flow!(out, seen, arg, known, assigned, hidden)
        end
        _kernel_free_ports_flow!(out, seen, ex.args[2], known, assigned, hidden)
        for arg in ex.args
            _only_reads_a_name(arg) && _kernel_free_ports_flow!(out, seen, arg, known, assigned, hidden)
        end
    elseif ex.head === :kw
        _kernel_free_ports_flow!(out, seen, ex.args[2], known, assigned, hidden)
    elseif ex.head === :.
        _kernel_free_ports_flow!(out, seen, ex.args[1], known, assigned, hidden)
        if length(ex.args) > 1 && !(ex.args[2] isa QuoteNode) &&
           !(ex.args[2] isa Symbol)
            _kernel_free_ports_flow!(out, seen, ex.args[2], known, assigned, hidden)
        end
    elseif ex.head === :function ||
           (ex.head === :(=) && _kernel_is_method_signature(ex.args[1]))
        _kernel_function_flow!(
            out, seen, ex.args[1], ex.args[2], known, assigned, hidden,
        )
    elseif ex.head === :(=)
        # Pure binder leaves are not reads. Typed binders evaluate their type,
        # while indexed/property targets evaluate receiver/index components.
        # Julia evaluates the RHS first, so its definite writes are visible to
        # the later target evaluation.
        _kernel_free_ports_flow!(out, seen, ex.args[2], known, assigned, hidden)
        _kernel_assignment_lhs_reads!(
            out, seen, ex.args[1], known, assigned, hidden,
        )
        written = Set{Symbol}()
        _kernel_assignment_names!(written, ex.args[1])
        union!(assigned, written)
    elseif ex.head === :local
        for declaration in ex.args
            if declaration isa Expr && declaration.head === :(=)
                _kernel_free_ports_flow!(
                    out, seen, declaration.args[2], known, assigned, hidden,
                )
                _kernel_assignment_lhs_reads!(
                    out, seen, declaration.args[1], known, assigned, hidden,
                )
                _kernel_assignment_names!(assigned, declaration.args[1])
            else
                _kernel_assignment_lhs_reads!(
                    out, seen, declaration, known, assigned, hidden,
                )
                _kernel_assignment_names!(assigned, declaration)
            end
        end
    elseif ex.head === :global
        for declaration in ex.args
            if declaration isa Expr && declaration.head === :(=)
                _kernel_free_ports_flow!(
                    out, seen, declaration.args[2], known, assigned, hidden,
                )
            end
        end
    elseif ex.head === :if
        _kernel_free_ports_flow!(out, seen, ex.args[1], known, assigned, hidden)
        incoming = copy(assigned)
        then_assigned = copy(incoming)
        _kernel_free_ports_flow!(
            out, seen, ex.args[2], known, then_assigned, hidden,
        )
        else_assigned = copy(incoming)
        if length(ex.args) >= 3 && ex.args[3] !== nothing
            _kernel_free_ports_flow!(
                out, seen, ex.args[3], known, else_assigned, hidden,
            )
        end
        empty!(assigned)
        union!(assigned, intersect(then_assigned, else_assigned))
    elseif ex.head in (:&&, :||)
        _kernel_free_ports_flow!(out, seen, ex.args[1], known, assigned, hidden)
        branch_assigned = copy(assigned)
        _kernel_free_ports_flow!(
            out, seen, ex.args[2], known, branch_assigned, hidden,
        )
    elseif ex.head === :for
        loop_hidden = copy(hidden)
        for iterator in _kernel_iterators(ex.args[1])
            if iterator isa Expr && iterator.head in (:(=), :in)
                _kernel_free_ports_flow!(
                    out, seen, iterator.args[2], known, assigned, loop_hidden,
                )
                _kernel_assignment_lhs_reads!(
                    out, seen, iterator.args[1], known, assigned, loop_hidden,
                )
                iterator_names = Set{Symbol}()
                _kernel_bound_names!(iterator_names, iterator.args[1])
                union!(loop_hidden, iterator_names)
            else
                _kernel_free_ports_flow!(
                    out, seen, iterator, known, assigned, loop_hidden,
                )
            end
        end
        body_hidden = copy(loop_hidden)
        _kernel_explicit_locals!(body_hidden, ex.args[2])
        _kernel_free_ports_flow!(
            out, seen, ex.args[2], known, copy(assigned), body_hidden,
        )
    elseif ex.head === :while
        _kernel_free_ports_flow!(out, seen, ex.args[1], known, assigned, hidden)
        body_hidden = copy(hidden)
        _kernel_explicit_locals!(body_hidden, ex.args[2])
        _kernel_free_ports_flow!(
            out, seen, ex.args[2], known, copy(assigned), body_hidden,
        )
    elseif ex.head === :generator || ex.head === :comprehension
        _kernel_generator_flow!(
            out, seen, ex, known, assigned, hidden,
        )
    elseif ex.head === :let
        let_hidden = copy(hidden)
        let_assigned = copy(assigned)
        for binding in ex.args[1:end-1]
            if binding isa Expr && binding.head in (:(=), :kw)
                _kernel_free_ports_flow!(
                    out, seen, binding.args[2], known, let_assigned, let_hidden,
                )
                _kernel_assignment_lhs_reads!(
                    out, seen, binding.args[1], known, let_assigned, let_hidden,
                )
                binding_names = Set{Symbol}()
                _kernel_bound_names!(binding_names, binding.args[1])
                union!(let_hidden, binding_names)
                union!(let_assigned, binding_names)
            else
                _kernel_assignment_lhs_reads!(
                    out, seen, binding, known, let_assigned, let_hidden,
                )
                _kernel_bound_names!(let_hidden, binding)
                _kernel_bound_names!(let_assigned, binding)
            end
        end
        _kernel_explicit_locals!(let_hidden, ex.args[end])
        _kernel_free_ports_flow!(
            out, seen, ex.args[end], known, let_assigned, let_hidden,
        )
    elseif ex.head === :->
        _kernel_validate_function_signature!(
            ex.args[1], known, assigned, hidden,
        )
        # A closure reads the enclosing locals already written, not ports of
        # the same name (a `scan … do` step reading its plate cell's local).
        function_hidden = union(copy(hidden), assigned)
        _kernel_bound_names!(function_hidden, ex.args[1])
        _kernel_explicit_locals!(function_hidden, ex.args[2])
        _kernel_free_ports_flow!(
            out, seen, ex.args[2], known, Set{Symbol}(), function_hidden,
        )
    elseif ex.head === :try
        incoming = copy(assigned)
        try_hidden = copy(hidden)
        _kernel_explicit_locals!(try_hidden, ex.args[1])
        _kernel_free_ports_flow!(
            out, seen, ex.args[1], known, copy(incoming), try_hidden,
        )
        if length(ex.args) >= 3 && ex.args[3] !== false
            catch_hidden = copy(hidden)
            ex.args[2] !== false && _kernel_bound_names!(catch_hidden, ex.args[2])
            _kernel_explicit_locals!(catch_hidden, ex.args[3])
            _kernel_free_ports_flow!(
                out, seen, ex.args[3], known, copy(incoming), catch_hidden,
            )
        end
        if length(ex.args) >= 4 && ex.args[4] !== false
            finally_hidden = copy(hidden)
            _kernel_explicit_locals!(finally_hidden, ex.args[4])
            _kernel_free_ports_flow!(
                out, seen, ex.args[4], known, copy(incoming), finally_hidden,
            )
        end
    else
        for arg in ex.args
            _kernel_free_ports_flow!(out, seen, arg, known, assigned, hidden)
        end
    end
    assigned
end

function _kernel_free_ports(ex, known::Set{Symbol})
    out = Symbol[]
    hidden = Set{Symbol}()
    _kernel_explicit_locals!(hidden, ex)
    _kernel_free_ports_flow!(
        out, Set{Symbol}(), ex, known, Set{Symbol}(), hidden,
    )
    out
end

function _kernel_hygienic_catches(ex, known::Set{Symbol})
    ex isa Expr || return ex
    ex.head === :quote && return ex
    if ex.head === :try
        args = Any[_kernel_hygienic_catches(arg, known) for arg in ex.args]
        if length(args) >= 3 && args[2] isa Symbol && _symbol_in(args[2], known) &&
           args[3] !== false
            original = args[2]
            fresh = _kernel_gensym(original)
            args[2] = fresh
            args[3] = Expr(:let, Expr(:(=), original, fresh), args[3])
        end
        return Expr(:try, args...)
    end
    Expr(ex.head, (_kernel_hygienic_catches(arg, known) for arg in ex.args)...)
end

# `@recipe [options] assignment`. Without options it declares the assignment
# as an alternative producer of a name that another statement or the
# signature also provides. A plain second assignment is refused instead
# (`_kernel_expand`): in Julia it rebinds the name.
function _kernel_recipe(ex)
    if !(ex isa Expr && ex.head === :macrocall && length(ex.args) >= 3 &&
         ex.args[1] === Symbol("@recipe"))
        return ex, Dict{Symbol,Any}()
    end
    args = Any[a for a in ex.args[3:end] if !_kernel_is_line(a)]
    isempty(args) && throw(ArgumentError("@recipe must wrap a recipe assignment"))
    assignment = pop!(args)
    if length(args) == 1 && args[1] isa Expr && args[1].head === :tuple
        args = Any[args[1].args...]
    end
    metadata = Dict{Symbol,Any}()
    for arg in args
        arg isa Expr && arg.head === :(=) && arg.args[1] isa Symbol ||
            throw(ArgumentError(
                "@recipe metadata must use name=value entries before the assignment"))
        name = arg.args[1]
        _symbol_in(name, (:cost, :cse_key, :effectful)) || throw(ArgumentError(
            "unknown @recipe option :$name; expected cost, cse_key, or effectful"))
        _symbol_haskey(metadata, name) && throw(ArgumentError("duplicate @recipe option :$name"))
        metadata[name] = arg.args[2]
    end
    assignment, metadata
end

# In a call with keywords Julia delays these reads until after the computations
# before the semicolon (see Emission.call_order). From 1.14 on it reads a field in its place.
_only_reads_a_name(a) = a isa Symbol || Meta.isexpr(a, :..., 1) && _only_reads_a_name(a.args[1]) ||
    VERSION < v"1.14-" && Meta.isexpr(a, :., 2) && a.args[1] isa Symbol && a.args[2] isa QuoteNode

# An argument can update a caller's local even inside a `let`. Tuple fields
# and generator bindings do not assign in the caller.
function _kernel_call_assigns(ex, binding = false)
    ex isa Expr || return false
    head = ex.head
    head in (:quote, :inert) && return false
    (head === :(=) ? !binding : _plan_update_head(head)) && return true
    binds = head in (:tuple, :parameters, :generator)
    _any_of(arg -> _kernel_call_assigns(arg, binds), ex.args)
end

# The last keyword that cannot move after the semicolon: a computation before
# a later positional computation, or after a keyword that only reads a name.
# For example, f(k = x, l = (x = 2; 3)) reads x after computing l.
function _kernel_keyword_prefix(call)
    assigns = _kernel_call_assigns(call)
    delayed = false
    computed = prefix = 0
    for (i, arg) in pairs(call.args)
        if Meta.isexpr(arg, :kw)
            value = arg.args[2]
            if _only_reads_a_name(value)
                # A field read may itself throw. An ordinary name keeps its
                # value unless an argument rebinds it.
                delayed |= value isa Expr || assigns
            elseif value isa Expr
                computed = i
                delayed && (prefix = i)
            end
        elseif arg isa Expr && arg.head !== :parameters && !_only_reads_a_name(arg)
            prefix = computed
        end
    end
    prefix
end

# Keep the preceding computations in order, in the caller's scope. A splat
# computes its operand here but still expands at the call.
function _kernel_save_argument!(steps, arg)
    arg isa Expr && !_only_reads_a_name(arg) || return arg
    if arg.head === :kw
        return Expr(:kw, arg.args[1], _kernel_save_argument!(steps, arg.args[2]))
    elseif arg.head === :...
        return Expr(:..., _kernel_save_argument!(steps, arg.args[1]))
    end
    name = _kernel_gensym(:argument)
    push!(steps, Expr(:(=), name, arg))
    name
end

# Endpoint and operation lowering take one keyword list. Join the keywords
# before a `;` ahead of those after it, so a later `kws...` still replaces an
# earlier `name = value`. Keep computations that would change order in place.
function _kernel_normalize_call_kwargs(ex)
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    if ex.head === :function || (ex.head === :(=) && _kernel_is_method_signature(ex.args[1]))
        return Expr(ex.head, _kernel_normalize_signature_kwargs(ex.args[1]),
            (_kernel_normalize_call_kwargs(arg) for arg in ex.args[2:end])...)
    end
    if ex.head === :call && any(a -> Meta.isexpr(a, :kw), ex.args)
        prefix = _kernel_keyword_prefix(ex)
        steps = Any[]
        positional = Any[]
        keywords = Any[]
        after_semicolon = Any[]
        for (i, raw) in pairs(ex.args)
            arg = _kernel_normalize_call_kwargs(raw)
            if Meta.isexpr(arg, :parameters)
                append!(after_semicolon, arg.args)
            else
                i <= prefix && (arg = _kernel_save_argument!(steps, arg))
                push!(Meta.isexpr(arg, :kw) ? keywords : positional, arg)
            end
        end
        call = Expr(:call, positional[1], Expr(:parameters, keywords..., after_semicolon...), positional[2:end]...)
        return isempty(steps) ? call : Expr(:block, steps..., call)
    elseif Meta.isexpr(ex, :do, 2)
        call = _kernel_normalize_call_kwargs(ex.args[1])
        body = _kernel_normalize_call_kwargs(ex.args[2])
        Meta.isexpr(call, :block) || return Expr(:do, call, body)
        return Expr(:block, call.args[1:end-1]..., Expr(:do, call.args[end], body))
    elseif ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
        # `round.(x, digits = 2)`: the same for a dotted call's arguments.
        keywords = Any[arg for arg in ex.args[2].args if Meta.isexpr(arg, :kw)]
        if !isempty(keywords)
            positional = Any[arg for arg in ex.args[2].args if !Meta.isexpr(arg, :kw)]
            given = !isempty(positional) && Meta.isexpr(first(positional), :parameters) ?
                popfirst!(positional).args : Any[]
            dotted = Any[Expr(:parameters, keywords..., given...), positional...]
            return Expr(:., _kernel_normalize_call_kwargs(ex.args[1]),
                Expr(:tuple, (_kernel_normalize_call_kwargs(arg) for arg in dotted)...))
        end
    end
    return Expr(ex.head,
        (_kernel_normalize_call_kwargs(arg) for arg in ex.args)...)
end

# The signature of a local function is no call: `name = value` before its `;` is an
# optional positional argument and stays there. Calls inside the defaults are calls.
function _kernel_normalize_signature_kwargs(signature)
    signature isa Expr || return signature
    args = Any[_kernel_normalize_call_kwargs(arg) for arg in signature.args]
    _symbol_in(signature.head, (:where, :(::))) &&
        (args[1] = _kernel_normalize_signature_kwargs(signature.args[1]))
    Expr(signature.head, args...)
end

function _kernel_return_names(ex)
    items = ex isa Expr && ex.head === :tuple ? ex.args : Any[ex]
    names = Symbol[]
    for item in items
        item isa Symbol || throw(ArgumentError(
            "@kernel return values must be port names, got $(repr(item))"))
        push!(names, item)
    end
    names
end

const _KERNEL_RETURN_PORT = Symbol("__return__")
const _KERNEL_PLATE_VALUE_PORT = Symbol("__plate_value__")

# `return expr` is graph authoring, not an eager Julia return.  Normalize the
# expression to one ordinary recipe feeding a stable distinguished port, then
# let the existing named-boundary machinery do the rest. The boundary stores
# unique names and unwraps a single port. Keep a singleton tuple or repeated
# name as a tuple-valued recipe so neither its shape nor multiplicity is lost.
function _kernel_normalize_return_expressions(statements)
    normalized = Any[]
    for raw in statements
        if raw isa Expr && raw.head === :return && length(raw.args) == 1
            returned = only(raw.args)
            named = returned isa Symbol ||
                    (returned isa Expr && returned.head === :tuple &&
                     length(returned.args) != 1 && all(item -> item isa Symbol, returned.args) &&
                     allunique(returned.args))
            if !named
                push!(normalized, Expr(:(=), _KERNEL_RETURN_PORT, returned))
                push!(normalized, Expr(:return, _KERNEL_RETURN_PORT))
                continue
            end
        end
        push!(normalized, raw)
    end
    normalized
end

# A plate do-block follows ordinary Julia function semantics: its final
# expression is the scalar result even when the body contains earlier local
# recipes.  The general stateless graph grammar intentionally treats a bare
# statement such as `result` as an input declaration, so make the do-block's
# implicit result explicit before handing it to `_kernel_expand`.
function _kernel_implicit_plate_result_body(body)
    body isa Expr || return body
    body.head === :block || return body
    lines = body.args
    result_index = findlast(index -> !_kernel_is_line(lines[index]), eachindex(lines))
    result_index === nothing && throw(ArgumentError(
        "plate do-block must produce a scalar result"))
    result = body.args[result_index]
    result isa Expr && result.head === :return && return body

    statements = Any[body.args...]
    assigned_name = if result isa Expr && result.head === :(=)
        lhs = result.args[1]
        lhs isa Symbol ? lhs :
            lhs isa Expr && lhs.head === :(::) && lhs.args[1] isa Symbol ?
            lhs.args[1] : nothing
    else
        nothing
    end
    if assigned_name === nothing
        # A bare final VALUE expression (e.g. a nested object-endpoint call after
        # a cell-local) is the cell result. Route it through the distinguished
        # __plate_value__ port, exactly as the single-expression sugar in
        # `_kernel_expression_result_body` does, so the inferred boundary type is
        # applied to the result port below. Without this a multi-statement cell
        # returns through the untyped `__return__` port and a typed nested
        # endpoint output cannot be aliased onto it. A bare final Symbol is
        # already a named boundary and needs no synthetic port.
        if result isa Symbol
            statements[result_index] = Expr(:return, result)
        else
            statements[result_index] =
                Expr(:(=), _KERNEL_PLATE_VALUE_PORT, result)
            insert!(statements, result_index + 1,
                    Expr(:return, _KERNEL_PLATE_VALUE_PORT))
        end
    else
        insert!(statements, result_index + 1, Expr(:return, assigned_name))
    end
    Expr(:block, statements...)
end

# Whether the `i`-th child of `ex` is a strict position for constructed-endpoint
# lowering. A splice (`nested_specs` key) only lowers when the endpoint call is
# the whole recipe right-hand side (or a `:call` sub-expression lifted into its
# own recipe); under a lazy branch arm the call would be swept into the fused
# arm closure as a bare gensym with no method definition. Such positions inline
# the endpoint's planned recipes as source instead (see below), which keeps the
# arm lazy and evaluates the endpoint only when the arm is taken. Conditions
# and first `&&`/`||` operands always evaluate, so they stay strict. A loop,
# generator or comprehension term, closure, local function, `let` or `try`
# body is not strict either: Julia evaluates it zero or more times, and it can
# read names that scope binds (`m[s]` in `sum(f(m[s]) for s in 1:2)`), so a
# recipe hoisted out of it would run with a different count or read the
# names unbound (snag `rk-endpoint-call-d125dbaf`).
function _kernel_straight_child(ex, i)
    _symbol_in(ex.head, (:if, :elseif)) && return i == 1
    _symbol_in(ex.head, (:(&&), :(||))) && return i == 1
    return !_kernel_is_scope_expr(ex)
end

# The expressions whose bodies run in their own scope or more than once:
# loops, generators and comprehensions, closures, `do` blocks, local
# functions (both forms), `let` and `try`.
_kernel_is_scope_expr(ex::Expr) =
    ex.head in (:for, :while, :generator, :comprehension, :try, :->,
                :function, :do, :let) ||
    (ex.head === :(=) && _kernel_is_method_signature(ex.args[1]))

_kernel_is_method_signature(lhs) =
    Meta.isexpr(lhs, (:call, :where)) ||
    (Meta.isexpr(lhs, :(::)) && Meta.isexpr(lhs.args[1], (:call, :where)))

# The names a scope expression binds for the code inside it: loop and
# generator variables, closure and local-function parameters, `let`
# bindings, the `catch` variable, and the names its body assigns. A nested
# scope adds its own when the endpoint lowering reaches it. A name bound
# here is never a caller port inside the scope, so an endpoint argument
# spelling it stays in place.
function _kernel_scope_binders!(names::Set{Symbol}, ex::Expr)
    if ex.head === :for
        foreach(it -> _kernel_iterator_binders!(names, it),
                _kernel_iterators(ex.args[1]))
        _kernel_scope_assignments!(names, ex.args[2])
    elseif ex.head === :generator
        foreach(it -> _kernel_iterator_binders!(names, it), ex.args[2:end])
        _kernel_scope_assignments!(names, ex.args[1])
    elseif ex.head === :->
        _kernel_bound_names!(names, ex.args[1])
        _kernel_scope_assignments!(names, ex.args[2])
    elseif ex.head === :function || ex.head === :(=)
        _kernel_function_parameters!(names, ex.args[1])
        length(ex.args) >= 2 && _kernel_scope_assignments!(names, ex.args[2])
    elseif ex.head === :let
        bindings = ex.args[1]
        for binding in (Meta.isexpr(bindings, :block) ? bindings.args : (bindings,))
            target = Meta.isexpr(binding, :(=)) ? binding.args[1] : binding
            _kernel_bound_names!(names, target)
        end
        _kernel_scope_assignments!(names, ex.args[2])
    elseif ex.head === :while
        _kernel_scope_assignments!(names, ex.args[2])
    elseif ex.head === :try
        length(ex.args) >= 2 && ex.args[2] isa Symbol && push!(names, ex.args[2])
        foreach(block -> _kernel_scope_assignments!(names, block), ex.args)
    end
    names
end

function _kernel_iterator_binders!(names::Set{Symbol}, iterator)
    if Meta.isexpr(iterator, (:(=), :in))
        _kernel_bound_names!(names, iterator.args[1])
    elseif Meta.isexpr(iterator, (:filter, :block))
        foreach(it -> _kernel_iterator_binders!(names, it),
                iterator.args[(iterator.head === :filter ? 2 : 1):end])
    end
    names
end

# Assignment targets and `local` declarations of one scope body, without
# entering the scopes nested in it.
function _kernel_scope_assignments!(names::Set{Symbol}, ex)
    ex isa Expr || return names
    ex.head in (:quote, :inert) && return names
    if _kernel_is_scope_expr(ex)
        # A local function's name belongs to this scope, its body to its own.
        ex.head in (:function, :(=)) && _kernel_function_name!(names, ex.args[1])
        return names
    end
    if ex.head === :(=)
        _kernel_assignment_names!(names, ex.args[1])
    elseif ex.head === :local
        for declaration in ex.args
            _kernel_assignment_names!(names,
                Meta.isexpr(declaration, :(=)) ? declaration.args[1] : declaration)
        end
    end
    foreach(arg -> _kernel_scope_assignments!(names, arg), ex.args)
    names
end

# A caller without ports (a `@traceable` method) records no port types.
_kernel_note_endpoint_port_type!(::Nothing, actual::Symbol, formal; checked::Bool = false) =
    nothing
# Records `(type, checked)`. `checked`: every call that reads `actual` here is
# spliced or inlined with its input checks, as a composed kernel's call does.
# Such a formal types only a caller value the caller has not declared
# (`_kernel_endpoint_type`).
function _kernel_note_endpoint_port_type!(local_types, actual::Symbol, formal;
                                          checked::Bool = false)
    T = valtype(formal)
    # An untyped child formal places no type constraint on the caller port.
    # In particular, it must not redeclare an explicitly typed owner input.
    T === Any && return
    if haskey(local_types, actual)
        previous, previously_checked = local_types[actual]
        common = typeintersect(previous, T)
        common === Union{} && throw(ArgumentError(
            "plate do-block argument :$actual is used with incompatible " *
            "endpoint types $previous and $T"))
        # A caller value can satisfy distinct endpoint declarations, such as
        # Real and Int. Keep their common constraint, independent of call order.
        T = common
        checked &= previously_checked
    end
    local_types[actual] = (T, checked)
end
_kernel_endpoint_type(note) = first(note)

# A declared port that an object endpoint's typed argument reads keeps its
# declaration: the spliced call checks each value against the argument's type
# when it runs (`_kernel_expand`). A declaration with no value of that type
# (`location::String` read as `normal`'s `location::Float64`) could only fail
# there, so the kernel is refused when it is defined, as it was before ports
# kept their declarations (RK 0.1.570).
function _kernel_check_endpoint_argument(ports::Dict{Symbol,Value}, name::Symbol,
                                         @nospecialize(T))
    declared = valtype(ports[name])
    typeintersect(declared, T) === Union{} && throw(ArgumentError(
        "kernel port :$name is declared $declared, but an object endpoint argument " *
        "of type $T reads it, and no value has both types"))
    nothing
end

# Expression heads that bind names or otherwise cannot be relocated into a
# branch arm by substitution. A recipe source containing any of these (at any
# depth) is rejected loudly rather than inlined with changed meaning.
const _KERNEL_INLINE_REJECT_HEADS = Set{Symbol}([
    :(=), :for, :while, :let, :try, :(->), :function, :do, :macrocall,
    :generator, :comprehension, :typed_comprehension, :filter, :return,
    :break, :continue, :($), :where, :local, :global, :foreigncall,
    :cfunction, :new, :splatnew, :the_exception, :enter, :leave,
    :pop_exception, :meta, :module, :using, :import, :export, :toplevel,
    :struct, :abstract, :primitive, :goto, :label, :code_coverage_effect,
    :thunk, :isdefined,
])

_kernel_inline_reject(endpoint_name, context, why) = throw(ArgumentError(
    "endpoint :$endpoint_name $context cannot be evaluated in place under a " *
    "branch arm, loop, generator or closure ($why); call it in its own " *
    "recipe or plate cell outside them, where it splices transparently"))

# Substitute endpoint recipe inputs with caller expressions. Only pure value
# positions are rewritten: quoted content is inert data, keyword/named-field
# names are field labels rather than references, and any binding or
# control-flow form is rejected above instead of relocated.
function _kernel_substitute_endpoint_source(ex, subst::Dict{Symbol,Any},
                                            endpoint_name, context,
                                            field_parent::Bool = false)
    ex isa Symbol && return get(subst, ex, ex)
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    if ex.head === :(=) && field_parent
        length(ex.args) == 2 ||
            _kernel_inline_reject(endpoint_name, context,
                                  "a named-field label is malformed")
        _kernel_inline_reject_unless_symbol(ex.args[1], endpoint_name, context)
        return Expr(:(=), ex.args[1],
                    _kernel_substitute_endpoint_source(
                        ex.args[2], subst, endpoint_name, context))
    end
    ex.head in _KERNEL_INLINE_REJECT_HEADS &&
        _kernel_inline_reject(endpoint_name, context,
                              "its lowered form contains `$(ex.head)`")
    if ex.head === :kw
        length(ex.args) == 2 ||
            _kernel_inline_reject(endpoint_name, context,
                                  "a keyword label is malformed")
        _kernel_inline_reject_unless_symbol(ex.args[1], endpoint_name, context)
        return Expr(:kw, ex.args[1],
                    _kernel_substitute_endpoint_source(
                        ex.args[2], subst, endpoint_name, context))
    end
    if ex.head === :(.)
        first = _kernel_substitute_endpoint_source(
            ex.args[1], subst, endpoint_name, context)
        rest = ex.args[2] isa QuoteNode || ex.args[2] isa Symbol ? ex.args[2] :
            _kernel_substitute_endpoint_source(
                ex.args[2], subst, endpoint_name, context)
        return Expr(:., first, rest)
    end
    under_field = ex.head in (:tuple, :parameters)
    Expr(ex.head,
         (_kernel_substitute_endpoint_source(
              arg, subst, endpoint_name, context, under_field)
          for arg in ex.args)...)
end

function _kernel_inline_reject_unless_symbol(name, endpoint_name, context)
    name isa Symbol && return name
    _kernel_inline_reject(endpoint_name, context,
                           "a keyword or named-field label is not a name")
end

# A recipe keeps its callable when spliced into another object's graph.
# Resolve its source globals in that defining module, even when the branch
# belongs to a different caller module. The wrapper's module is core RK;
# its captured body carries the authored scope.
# One instance for every operation type (`@nospecialize`, `getfield`): see
# `_source_parameter_names`.
Base.@nospecializeinfer _kernel_endpoint_source_module(@nospecialize(op)) = parentmodule(typeof(op))
# A source record keeps no module; an operation built without one (a
# hand-built fixture) resolves in its native closure's module, else here.
Base.@nospecializeinfer function _kernel_endpoint_source_module(@nospecialize(f::_KernelSource))
    native = getfield(f, :native)
    native === nothing ? (@__MODULE__) : parentmodule(typeof(native))
end
Base.@nospecializeinfer function _kernel_endpoint_source_module(@nospecialize(op::_KernelSourceOp))
    mod = getfield(op, :mod)
    mod === nothing ? _kernel_endpoint_source_module(getfield(op, :f)) : mod::Module
end
Base.@nospecializeinfer _kernel_endpoint_source_module(@nospecialize(op::_KernelBranch)) =
    _kernel_endpoint_source_module(getfield(op, :call))
# A rebuilt branch's call is RK's own `_KernelBranchCall`; its authored condition,
# a closure of the source, names the module. Not so where the branch reads the
# condition's answer from binding (`_partial_hold_conditions!`): the condition is
# `identity` then, and only the operation around the branch knows the module.
Base.@nospecializeinfer _kernel_endpoint_source_module(@nospecialize(op::_KernelBranchCall)) =
    _kernel_endpoint_source_module(getfield(op, :condition))
Base.@nospecializeinfer _kernel_endpoint_source_module(@nospecialize(op::_KernelSplit)) =
    _kernel_endpoint_source_module(getfield(op, :call))

# Whether a recipe is a bare exact call `y = f(a, b)` of a callable object (an
# `ad_value_and_gradient_kernel`, a prepared kernel, a functor). Its operation
# is the object `f` named where the body was written (`_kernel_operation_body`
# keeps it raw), whose type's module need not bind `f`: the module that wrote
# the body is not recorded, and resolving `f` in the type's module refused
# `PB(q, w)` with `PB` an `ad_value_and_gradient_kernel` defined in `Main`
# (snag ad-kernel-by-bar-10aff382). The arm calls the object itself, as it
# calls a bare function operation.
function _kernel_bare_object_call(r::Recipe, known)
    source = r.source
    source isa Expr && source.head === :call || return false
    callee = source.args[1]
    callee isa Symbol && !(callee in known) || return false
    length(source.args) == length(r.inputs) + 1 &&
        _all_of(arg -> arg isa Symbol, @view source.args[2:end])
end

# Render a constructed-endpoint call as source for a branch-arm position.
# `actuals` are the call-site binding sources in the endpoint HAVE order
# (owner actuals, then explicit arguments). The used HAVE sources and each
# planned recipe's outputs become one sequential `let` whose body is the
# endpoint's value, so the arm evaluates the endpoint exactly when taken. A
# source that is a name or a literal is read in place; every other binding
# takes the endpoint's own name for its value (`let log_scale = log(s), …`),
# or a hygienic one when the arm already spells that name, so no binding can
# capture a name the arm reads. Recipe inputs map to their sources
# positionally — the same order `_kernel_expand` used when the endpoint was
# built — matched here by recomputing each recipe's free ports and checking
# the count (see below).
function _kernel_inline_endpoint_call(endpoint::KernelSpec, endpoint_name,
                                      actuals::Vector, context)
    p = plan(endpoint)
    g = endpoint.graph
    have_names = Tuple(endpoint.have_names)
    have_source = Dict{ValueId,Any}()
    for v in p.have
        position = findfirst(n -> n === v.name, have_names)
        position === nothing && _kernel_inline_reject(
            endpoint_name, context,
            "plan input :$(v.name) is not a caller boundary port")
        # Each HAVE port maps to its call-site source once; `actuals` runs in
        # HAVE order (owner actuals, then explicit arguments).
        cid = canon_id(g, v.id)
        haskey(have_source, cid) && _kernel_inline_reject(
            endpoint_name, context, "two boundary ports share one value")
        have_source[cid] = actuals[position]
    end
    length(p.want) == 1 || _kernel_inline_reject(
        endpoint_name, context, "it has $(length(p.want)) outputs")
    known = Set{Symbol}(endpoint.port_order)
    used = Set{ValueId}(canon_id(g, v.id) for v in p.want)
    for r in p.recipes, v in r.inputs
        push!(used, canon_id(g, v.id))
    end
    # Julia evaluates every actual before entering a call, including an
    # unused formal. Its source contract must also survive lazy inlining.
    union!(used, (canon_id(g, v.id) for v in p.have))
    taken = Set{Symbol}()
    foreach(actual -> _kernel_symbol_leaves!(taken, actual), actuals)
    function bind_name(value)
        name = value.name
        if _generated_value_name(name) || name in taken
            scoped = endpoint_name isa Symbol ?
                _kernel_scoped_port(endpoint_name, name) : nothing
            name = scoped === nothing || _generated_value_name(name) ||
                scoped in taken ? _kernel_gensym(name) : scoped
        end
        push!(taken, name)
        name
    end
    bindings = Any[]
    expr_of = Dict{ValueId,Any}()
    for v in p.have
        cid = canon_id(g, v.id)
        cid in used || continue
        source = have_source[cid]
        if source isa Union{Symbol,Number,AbstractString,Char,Nothing}
            expr_of[cid] = source
            continue
        end
        temp = bind_name(v)
        expr_of[cid] = temp
        push!(bindings, Expr(:(=), temp, source))
    end
    statements = bindings
    memo = _StoreMemo()
    pending_checks = copy(p.checks)
    ready(c) = _check_arguments_known(a -> haskey(expr_of, canon_id(g, a.id)), c)
    emit_checks!() = _emit_ready_checks!(pending_checks, ready) do c
        push!(statements, Expr(:call, GlobalRef(@__MODULE__, :_input_check),
            QuoteNode(_program_check(c.f)),
            (a isa Value ? expr_of[canon_id(g, a.id)] : a for a in c.args)...))
    end
    typed_locals = false
    function declare_outputs!(values, names)
        for (value, name) in zip(values, names)
            T = _assigned_type(value)
            T === Any && continue
            typed_locals = true
            push!(statements, Expr(:local, Expr(:(::), name, T)))
        end
    end
    for r in p.recipes
        emit_checks!()
        r.op isa Union{_AuthoredPlateOp,_AuthoredScanOp} &&
            _kernel_inline_reject(endpoint_name, context,
                                  "it contains a plate or scan")
        r.source === _NO_KERNEL_SOURCE && _kernel_inline_reject(
            endpoint_name, context, "one recipe has no source")
        if r.op isa Union{_KernelSourceOp,Function} || _kernel_bare_object_call(r, known)
            # Authored operations already retain their defining module and
            # body. Calling that operation inside the arm
            # preserves globals, port order and lazy evaluation, including
            # recipes spliced from a differently scoped child endpoint. A
            # validated bare function operation also keeps its defining module,
            # and a bare call of a callable object is that object.
            actual_inputs = Any[expr_of[canon_id(g, v.id)] for v in r.inputs]
            # A nested operation's companion has execution copies of its
            # embedded objects. Keep the recipe source on the provenance
            # wrapper so source translators can recover those objects even
            # after this recipe no longer belongs to the caller's plan.
            op = r.op
            if op isa _KernelSourceOp
                op = _KernelSourceOp(Val(op.token), Val(op.form), op.f,
                    op.ignored_throws, op.call_identity, op.mod, r.source)
            end
            # Over copies of what it writes into, as in the child's own plan.
            inlined = _owned_operations(Expr(:call, QuoteNode(op), actual_inputs...), memo)
            outs = Symbol[bind_name(v) for v in r.outputs]
            for (v, temp) in zip(r.outputs, outs)
                expr_of[canon_id(g, v.id)] = temp
            end
            declare_outputs!(r.outputs, outs)
            push!(statements, length(outs) == 1 ? Expr(:(=), outs[1], inlined) :
                Expr(:(=), Expr(:tuple, outs...), inlined))
            continue
        end
        # Spliced child recipes retain their bare port names and defining
        # callables. Recompute the ports, while qualifying globals from the
        # callable's module so a caller cannot change the endpoint's meaning.
        leaves = Set{Symbol}()
        _kernel_symbol_leaves!(leaves, r.source)
        reported = try
            _kernel_free_ports(r.source, union(known, leaves))
        catch e
            e isa ArgumentError || rethrow()
            _kernel_inline_reject(endpoint_name, context,
                                  "one recipe is not a pure value expression")
        end
        source_mod = _kernel_endpoint_source_module(r.op)
        globals = Dict{Symbol,Any}()
        for name in reported
            name in known && continue
            origin = isdefined(source_mod, name) ? source_mod :
                isdefined(Base, name) ? Base :
                isdefined(Core, name) ? Core : nothing
            origin === nothing || (globals[name] = GlobalRef(origin, name))
        end
        params = Symbol[name for name in reported
                        if name in known || !haskey(globals, name)]
        if length(params) != length(r.inputs)
            suspicious = [":$name" for name in params
                          if !(name in known) &&
                             !(isdefined(Base, name) || isdefined(Core, name))]
            hint = if isempty(suspicious)
                ""
            else
                verb = length(suspicious) == 1 ? "is" : "are"
                " (note: $(join(suspicious, ", ")) $verb neither an " *
                "endpoint port nor a `Base`/`Core` global)"
            end
            _kernel_inline_reject(endpoint_name, context,
                                  "one recipe mentions $(length(params)) " *
                                  "ports for $(length(r.inputs)) inputs$hint")
        end
        subst = globals
        for (name, v) in zip(params, r.inputs)
            cid = canon_id(g, v.id)
            haskey(expr_of, cid) || _kernel_inline_reject(
                endpoint_name, context,
                "one recipe reads a value that is not available")
            subst[name] = expr_of[cid]
        end
        inlined = _kernel_substitute_endpoint_source(
            r.source, subst, endpoint_name, context)
        outs = Symbol[bind_name(v) for v in r.outputs]
        for (v, temp) in zip(r.outputs, outs)
            cid = canon_id(g, v.id)
            haskey(expr_of, cid) && _kernel_inline_reject(
                endpoint_name, context,
                "one recipe produces an already-bound value")
            expr_of[cid] = temp
        end
        declare_outputs!(r.outputs, outs)
        push!(statements,
              length(outs) == 1 ? Expr(:(=), outs[1], inlined) :
              Expr(:(=), Expr(:tuple, outs...), inlined))
    end
    emit_checks!()
    want_cid = canon_id(g, only(p.want).id)
    haskey(expr_of, want_cid) || _kernel_inline_reject(
        endpoint_name, context, "its output is not available")
    result = expr_of[want_cid]
    # The last recipe's value is the endpoint's value: it is the body itself.
    if isempty(p.checks) && !typed_locals && !isempty(statements) && last(statements).args[1] === result
        result = pop!(statements).args[2]
    end
    # A `let` header binds one name each: several results of one call are declared.
    isempty(statements) ? result : isempty(p.checks) && !typed_locals && all(s -> s.args[1] isa Symbol, statements) ?
        Expr(:let, Expr(:block, statements...), result) :
        Expr(:let, Expr(:block), Expr(:block, _kernel_own_locals(statements)..., statements..., result))
end
# The names a spliced child assigns, declared as its own: in the body of a `let`
# an assignment writes a variable of that name around it.
function _kernel_own_locals(statements)
    typed = Set{Symbol}(only(s.args).args[1] for s in statements if Meta.isexpr(s, :local))
    own = Symbol[]
    for s in statements
        Meta.isexpr(s, :(=)) || continue
        for name in (s.args[1] isa Symbol ? (s.args[1],) : s.args[1].args)
            _symbol_in(name, typed) || _symbol_in(name, own) || push!(own, name::Symbol)
        end
    end
    (Expr(:local, name) for name in own)
end

# Every bare name in a recipe source, including quoted and label positions.
# `_kernel_free_ports` filters those positionally; this only widens the known
# set so spliced child recipes report their original bare names.
function _kernel_symbol_leaves!(out::Set{Symbol}, ex)
    ex isa Symbol && (push!(out, ex); return out)
    ex isa Expr || return out
    for arg in ex.args
        _kernel_symbol_leaves!(out, arg)
    end
    out
end

# Resolve a numerical graph call without confusing a callable caller port
# with a same-named module binding. Generated object endpoints use this same
# path, so argument lifting and child-value lifting have one graph boundary.
# `scoped` are the names the enclosing loops, generators, closures and `let`
# blocks bind: a callee one of them names is that value, as in Julia, and
# never the module's graph of the same name. So is `Mod.child` where one of them, or a
# caller port, is named `Mod`.
function _kernel_called_spec(ex, mod, locals, nested_specs, scoped = ())
    ex isa Expr && ex.head === :call && !isempty(ex.args) || return nothing
    callee = ex.args[1]
    (_native_callee_shadowed(callee, locals) || _native_callee_shadowed(callee, scoped)) && return nothing
    generated = callee isa Symbol ? get(nested_specs, callee, nothing) : nothing
    spec = generated === nothing ?
        (mod isa Module ? _kernel_resolve_binding(mod, callee) : nothing) : generated
    spec isa KernelSpec ? spec : nothing
end

# An argument whose place in the call is not its place in the source.
_kernel_spread_argument(arg) = Meta.isexpr(arg, (:parameters, :kw, :(...)))

# An argument the call leaves out. `provider` computes its default from the
# arguments before it, as in Julia.
struct _KernelOmittedArgument
    provider::Any
end

# What a call of `spec` can give: the arguments by position, then the keywords.
# `optional` says for each of them whether it has a default, and `providers`
# holds the defaults.
struct _KernelCallFormals
    positional::Vector{Symbol}
    keywords::Vector{Symbol}
    optional::Vector{Bool}
    providers::Vector{Any}
end

function _kernel_name_list(names)
    list = Symbol[]
    for name in names
        push!(list, name::Symbol)
    end
    list
end

# The place of `name` in `names`, or 0.
function _kernel_name_place(names::Vector{Symbol}, name::Symbol)
    for i in eachindex(names)
        names[i] === name && return i
    end
    0
end

Base.@nospecializeinfer function _kernel_call_formals(@nospecialize(spec::KernelSpec))
    signature = getfield(spec, :call_signature)
    if signature isa _KernelCallSignature
        P, K, M = typeof(signature).parameters
        optional, providers = Bool[], Any[]
        for (has_default, provider) in zip(Bool[has::Bool for has in M], Any[getfield(signature, :defaults)...])
            push!(optional, has_default)
            push!(providers, provider)
        end
        return _KernelCallFormals(_kernel_name_list(P), _kernel_name_list(K), optional, providers)
    end
    names = _kernel_name_list(signature isa _KernelEndpointCallSignature ?
        typeof(signature).parameters[2] : getfield(spec, :have_names))
    _KernelCallFormals(names, Symbol[], fill(false, length(names)), Any[nothing for _ in names])
end

# How many arguments a call has to give by position.
_kernel_required_count(formals::_KernelCallFormals) =
    _sum_of(i -> formals.optional[i] ? 0 : 1, eachindex(formals.positional))

# Append a positional argument, a splatted tuple of the source written out.
function _kernel_place_argument!(positional::Vector{Any}, arg)
    if Meta.isexpr(arg, :(...), 1) && _kernel_plain_tuple(arg.args[1])
        for element in arg.args[1].args
            _kernel_place_argument!(positional, element)
        end
    else
        push!(positional, arg)
    end
    positional
end

# `f(x; s = 2) do v … end` is `f(v -> …, x; s = 2)`, as in Julia.
function _kernel_do_call(call::Expr, block)
    at = length(call.args) > 1 && Meta.isexpr(call.args[2], :parameters) ? 2 : 1
    Expr(:call, call.args[1:at]..., block, call.args[at+1:end]...)
end

# The positional arguments of a call, its keywords' names and values, and
# whether a splat is left, whose length or names only the running program knows.
function _kernel_call_arguments(arguments)
    positional, names, given = Any[], Symbol[], Any[]
    splatted = false
    for arg in arguments
        if !Meta.isexpr(arg, (:parameters, :kw))
            _kernel_place_argument!(positional, arg)
            continue
        end
        for keyword in (arg.head === :parameters ? arg.args : Any[arg])
            # `f(; both...)` and `f(; name => value)` name them when they run.
            if !(keyword isa Symbol || Meta.isexpr(keyword, (:kw, :.)))
                splatted = true
                continue
            end
            # `f(; a)` and `f(; r.a)` are `f(; a = a)` and `f(; a = r.a)`.
            push!(names, (keyword isa Symbol ? keyword : keyword.head === :. ?
                keyword.args[2].value : keyword.args[1])::Symbol)
            push!(given, Meta.isexpr(keyword, :kw) ? keyword.args[2] : keyword)
        end
    end
    splatted |= _any_of(arg -> Meta.isexpr(arg, :(...)), positional)
    positional, names, given, splatted
end

# A call as its author reads it, for a message: `f(a = b)`, `f(x; a = b)`.
function _kernel_call_text(call::Expr)
    call.head === :call || return _text_of(Base.remove_linenums!(copy(call)))
    callee = call.args[1]
    callee isa Union{GlobalRef,KernelSpec} && (callee = _kernel_inline_callee_name(callee))
    positional, keywords = Any[], Any[]
    for arg in call.args[2:end]
        Meta.isexpr(arg, :parameters) ? append!(keywords, arg.args) :
            push!(Meta.isexpr(arg, :kw) ? keywords : positional, arg)
    end
    call = isempty(positional) && _all_of(k -> Meta.isexpr(k, :kw), keywords) || isempty(keywords) ?
        Expr(:call, callee, positional..., keywords...) :
        Expr(:call, callee, Expr(:parameters, keywords...), positional...)
    _text_of(Base.remove_linenums!(copy(call)))
end

# The call that gives by position what `authored` gives by the names of
# positional arguments, or `nothing` where it leaves one of them out.
function _kernel_positional_call(authored::Expr, formals::_KernelCallFormals, positional, names, given)
    placed, keywords = copy(positional), Any[]
    for i in length(positional)+1:length(formals.positional)
        at = _kernel_name_place(names, formals.positional[i])
        at == 0 ? (formals.optional[i] || return nothing) :
            length(placed) == i - 1 ? push!(placed, given[at]) : return nothing
    end
    for (name, value) in zip(names, given)
        at = _kernel_name_place(formals.positional, name)
        at == 0 ? push!(keywords, Expr(:kw, name, value)) :
            at > length(positional) || return nothing
    end
    Expr(:call, authored.args[1], placed..., keywords...)
end

# The refusal of a call that Julia would refuse when it runs, in the words of
# the call. A keyword that names an argument the kernel takes by position gets
# the call that gives it there.
function _kernel_refuse_call(authored::Expr, formals::_KernelCallFormals)
    P, K = formals.positional, formals.keywords
    positional, names, given, splatted = _kernel_call_arguments(
        authored.head === :. ? authored.args[2].args : authored.args[2:end])
    name = _kernel_inline_callee_name(authored.args[1])
    form = string("its call is `", name, "(", join(P, ", "),
                  isempty(K) ? "" : string("; ", join(K, ", ")), ")`")
    refuse(words...) = throw(ArgumentError(string("`", _kernel_call_text(authored), "` ", words...)))
    for (i, keyword) in enumerate(names)
        if _kernel_name_place(P, keyword) != 0
            call = splatted || authored.head !== :call ? nothing :
                _kernel_positional_call(authored, formals, positional, names, given)
            refuse("gives the keyword `", keyword, "`, but the kernel `", name, "` takes `", keyword,
                   "` by position", call === nothing ? string("; ", form) :
                   string(": write `", _kernel_call_text(call), "`"))
        end
        _kernel_name_place(K, keyword) == 0 && refuse("gives the keyword `", keyword,
            "`, which the kernel `", name, "` does not take; ", form)
        _kernel_name_place(names, keyword) < i && refuse("gives the keyword `", keyword, "` twice")
    end
    splatted && refuse("splats an argument whose length is not known here, but the endpoint `", name,
        "` takes its arguments by position, each written out; ", form)
    required = _kernel_required_count(formals)
    if required <= length(positional) <= length(P)
        for (i, keyword) in enumerate(K)
            formals.optional[length(P)+i] || _kernel_name_place(names, keyword) != 0 ||
                refuse("leaves out the keyword `", keyword, "`, which the kernel `", name, "` needs; ", form)
        end
    end
    refuse("gives ", length(positional), " argument(s) by position, but the kernel `", name, "` takes ",
           required < length(P) ? string(required, " to ") : "", length(P), "; ", form)
end

# The call of `callee` that gives the arguments `bound`, one for each HAVE port
# of the kernel `spec` in their order. Keywords stay keywords: the statement of
# a plate cell is lowered twice, and this form binds to itself.
function _kernel_bound_call(callee, spec::KernelSpec, bound)
    formals = _kernel_call_formals(spec)
    isempty(formals.keywords) && return Expr(:call, callee, bound...)
    n = length(formals.positional)
    keywords = Expr(:parameters)
    for (i, name) in enumerate(formals.keywords)
        push!(keywords.args, Expr(:kw, name, bound[n+i]))
    end
    Expr(:call, callee, keywords, bound[1:n]...)
end

# The arguments of a bound call in the order of the HAVE ports.
Base.@nospecializeinfer function _kernel_bound_arguments(source::Expr, @nospecialize(signature))
    args = source.args[2:end]
    signature isa _KernelCallSignature && !isempty(args) && Meta.isexpr(args[1], :parameters) ||
        return args
    positional, names, given, _ = _kernel_call_arguments(args)
    keywords = _kernel_name_list(typeof(signature).parameters[2])
    length(names) == length(keywords) || return args
    for name in keywords
        at = _kernel_name_place(names, name)
        at == 0 && return args
        push!(positional, given[at])
    end
    positional
end

# `call` of the kernel `spec` with its arguments bound as Julia binds them, and
# whether it now gives each HAVE port one argument, listed in the ports' order,
# so that the child's graph can stand in the place of the call.
#
# Keywords go to their ports and a splatted tuple of the source is written out.
# On a straight line an argument left out is a recipe over the arguments before
# it (`_KernelOmittedArgument`). Elsewhere, and where a splat is left, the call
# keeps its form for the child prepared with its signature
# (`_kernel_unspliced_call_lowering`), which binds it when it runs. A call that
# cannot be right is refused where the caller is defined, in every position:
# `authored` is the call as written, for the message.
function _kernel_bind_call(call::Expr, spec::KernelSpec, authored::Expr, straight::Bool;
                           for_inspection = false)
    arguments = call.args[2:end]
    signature = getfield(spec, :call_signature)
    endpoint = signature isa _KernelEndpointCallSignature
    if !_any_of(_kernel_spread_argument, arguments)
        endpoint && return call, true
        if _kernel_inline_signature_supported(signature)
            length(arguments) == length(inputs(spec)) && return call, true
            # Without a default there is one count that is right.
            _any_of(identity, _kernel_call_formals(spec).optional) ||
                _kernel_check_nested_call(spec, length(arguments))
        end
    end
    # A staged call describes only its boundary, not the child's signature.
    _build_call_slot(call.args[1]) === nothing || throw(_UnsupportedConstructor())
    formals = _kernel_call_formals(spec)
    P, K = formals.positional, formals.keywords
    positional, names, given, splatted = _kernel_call_arguments(arguments)
    n = length(positional)
    known = _all_of(i -> _kernel_name_place(K, names[i]) != 0 &&
                         _kernel_name_place(names, names[i]) == i, eachindex(names))
    placed = splatted ? !endpoint :
        endpoint || _kernel_required_count(formals) <= n <= length(P) &&
            _all_of(i -> formals.optional[length(P)+i] || _kernel_name_place(names, K[i]) != 0, eachindex(K))
    known && placed || _kernel_refuse_call(authored, formals)
    endpoint && return Expr(:call, call.args[1], positional...), true
    # Separate recipes in formal order cannot share a caller's reassignment,
    # as in child(x; k = (x = y; 1)). Apply the prepared child in place.
    # Inspection can still match the expressions to formals without running them.
    !for_inspection && !isempty(names) && _kernel_call_assigns(call) && return call, false
    if splatted || !straight && (n < length(P) || length(names) < length(K))
        bound = Expr(:call, call.args[1])
        for arg in arguments
            Meta.isexpr(arg, :parameters) && push!(bound.args, arg)
        end
        append!(bound.args, positional)
        for arg in arguments
            Meta.isexpr(arg, :kw) && push!(bound.args, arg)
        end
        return bound, false
    end
    for i in n+1:length(P)
        push!(positional, _KernelOmittedArgument(formals.providers[i]))
    end
    for (i, name) in enumerate(K)
        at = _kernel_name_place(names, name)
        push!(positional, at == 0 ? _KernelOmittedArgument(formals.providers[length(P)+i]) : given[at])
    end
    Expr(:call, call.args[1], positional...), true
end

# `call` with the prepared child in the place of its callee.
_kernel_applied_child(child, spec::KernelSpec, call::Expr, whole::Bool) =
    whole ? _kernel_bound_call(child, spec, call.args[2:end]) :
    Expr(:call, child, call.args[2:end]...)

# How a resolved graph call that the splicer will not reach is lowered.
# `:inline` renders the child's planned recipes as source through
# `_kernel_inline_endpoint_call`: a positional-only child applied to its whole
# default HAVE boundary with one output, whose recipes are all authored source
# without a plate or scan region. `whole` says that the call covers that
# boundary (`_kernel_bind_call`). `:prepared` applies the child as before but
# prepares it once, when the caller is defined (`_KernelPreparedChild`), with
# the signature that binds keywords, defaults and splats.
# `nothing` keeps the runtime `KernelSpec` application of a generated endpoint.
#
# `child()` is applied to no arguments, as a straight-line recipe splices it:
# a child without HAVE ports is its value, and one with HAVE ports is refused
# when the caller is defined. Left as the runtime call it would be
# `extract(child)`, the graph view `spec()` is outside a kernel body, so a
# lazy arm returned a `KernelSpec`, a loop failed on it, `cpp_source`
# evaluated the child and `jax_source` refused it (snag
# a-kernel-body-th-07868907).
function _kernel_unspliced_call_lowering(call::Expr, spec::KernelSpec,
                                         nested_specs, whole::Bool)
    callee = call.args[1]
    # Inlining reads recipes from the child, whereas a staged call describes
    # only its boundary. Expand the real child on this construction path.
    _build_call_slot(callee) === nothing || throw(_UnsupportedConstructor())
    callee isa Symbol && haskey(nested_specs, callee) && return nothing
    signature = spec.call_signature
    signature isa _KernelEndpointCallSignature && return nothing
    whole && length(outputs(spec)) == 1 && !_kernel_child_holds_regions(spec) ?
        :inline : :prepared
end

# The function a recipe applies to elements when it names a child kernel there:
# the callee of `child.(xs, ...)`, or `child` in `map(child, xs)` and in the
# other functions of `_kernel_applied_functions`. Left as written, the function was
# the `KernelSpec` itself, whose positional call looks its prepared kernel up
# in the graph's cache for every element. Inference cannot see through that
# lookup, so an empty input gave a `Vector{Any}`, and native Enzyme refused to
# differentiate it (snag dotted-call-of-a-1b021374). The function is lowered
# as a call at the same place in a comprehension is
# (`_kernel_unspliced_call_lowering`): a closure over the child's inputs whose
# body is its planned recipes, or the child prepared once when the caller is
# defined. `operands` are the arguments of one application; `nothing` where the
# function is no child kernel or its application stays a runtime call.
function _kernel_element_function(callee, operands, mod, locals, nested_specs,
                                  scoped, context)
    call = Expr(:call, callee, operands...)
    spec = _kernel_called_spec(call, mod, locals, nested_specs, scoped)
    spec === nothing && return nothing
    # The keywords and splats of a dotted call stay with it.
    spread = _any_of(_kernel_spread_argument, operands)
    _, whole = _kernel_bind_call(call, spec,
        spread ? Expr(:., callee, Expr(:tuple, operands...)) : call, false)
    lowering = _kernel_unspliced_call_lowering(call, spec, nested_specs, whole && !spread)
    lowering === nothing && return nothing
    name = _kernel_inline_callee_name(callee)
    # Two names of one input have no closure parameters of their own.
    formals = Any[value.name for value in inputs(spec)]
    if lowering === :inline &&
            allunique(canon_id(spec.graph, value.id) for value in inputs(spec))
        return Expr(:->, Expr(:tuple, formals...),
                    _kernel_inline_endpoint_call(spec, name, formals, context))
    end
    child = QuoteNode(Base.inferencebarrier(_kernel_prepare_child)(name, spec))
    # Several results are the record that a call at the same place gives.
    record = _kernel_record_names(spec)
    record === nothing && return child
    spread && return nothing
    elements = Any[_kernel_gensym(:element) for _ in operands]
    Expr(:->, Expr(:tuple, elements...), _kernel_record_value(record, Expr(:call, child, elements...)))
end

# The functions that Julia's `f` applies to elements, given the positional
# arguments of its call: the position of each and the arguments of one
# application. One element of each collection for `map`, one of a single
# collection for the reductions and searches, and two for an operation that
# combines elements.
function _kernel_applied_functions(@nospecialize(f), arguments)
    pair(x) = Any[x, x]
    if f === map || f === broadcast || f === sum || f === prod || f === maximum ||
       f === minimum || f === any || f === all || f === count || f === extrema ||
       f === findfirst || f === findlast || f === findall || f === filter ||
       f === argmax || f === argmin ||
       f isa Function && _nameof(f) === :mean && nameof(_parentmodule(f)) === :Statistics
        length(arguments) >= 2 && return Any[(1, arguments[2:end])]
    elseif f === mapreduce || f === mapfoldl || f === mapfoldr
        length(arguments) >= 3 &&
            return Any[(1, arguments[3:end]), (2, pair(arguments[3]))]
    elseif f === reduce || f === foldl || f === foldr || f === accumulate
        length(arguments) >= 2 && return Any[(1, pair(arguments[2]))]
    end
    Any[]
end

# `ex` with the child kernel it applies to elements lowered
# (`_kernel_element_function`), or `nothing` where it applies none.
function _kernel_elementwise_child(ex::Expr, mod, locals, nested_specs, scoped, context)
    if ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
        f = _kernel_element_function(ex.args[1], ex.args[2].args, mod, locals,
                                     nested_specs, scoped, context)
        return f === nothing ? nothing : Expr(:., f, ex.args[2])
    end
    ex.head === :call && length(ex.args) >= 3 || return nothing
    # The keywords of `sum(child, xs; init = 0.0)` are the reduction's.
    at = Meta.isexpr(ex.args[2], :parameters) ? 3 : 2
    child = ex.args[at]
    # Most calls end here: their first argument is a value of the body, and the
    # second is no name of another function (`mapreduce(f, child, xs)`).
    isvalue(arg) = arg isa Symbol && (arg in locals || arg in scoped)
    isvalue(child) && (length(ex.args) == at || !(ex.args[at+1] isa Symbol) ||
                       isvalue(ex.args[at+1])) && return nothing
    # A name the body binds is not Julia's function of that name.
    applied = _kernel_call_binding(mod, ex, locals)
    positions = Int[i for i in at:length(ex.args) if !Meta.isexpr(ex.args[i], :kw)]
    applications = _kernel_applied_functions(applied, Any[ex.args[i] for i in positions])
    isempty(applications) && return nothing
    _kernel_call_binding(mod, ex, scoped) === applied || return nothing
    args = copy(ex.args)
    for (i, operands) in applications
        isvalue(args[positions[i]]) && continue
        f = _kernel_element_function(args[positions[i]], operands, mod, locals,
                                     nested_specs, scoped, context)
        f === nothing || (args[positions[i]] = f)
    end
    args == ex.args ? nothing : Expr(:call, args...)
end

# Whether a child's planned recipes hold an authored plate or scan, or a recipe
# without authored source: a lazy arm or a closure then applies the child as a
# kernel prepared on its own (`_KernelPreparedChild`), not as inlined source.
_kernel_child_holds_regions(spec::KernelSpec) = any(plan(spec).recipes) do r
    r.op isa Union{_AuthoredPlateOp,_AuthoredScanOp} || r.source === _NO_KERNEL_SOURCE
end

# A child kernel prepared once when its caller is defined and applied where
# the splicer cannot reach (a lazy arm or a closure), in place of the runtime
# `(spec::KernelSpec)(args...)` that looks its kernel up in its graph's cache on
# every call. `name` is the
# authored callee, present in `code_expr`. `lane` is the child lowered for a
# position residual (`_lane_kernel`), or `nothing`; only that residual's
# destination forms call it (lane_sources.jl).
struct _KernelPreparedChild{K,L}
    name::Symbol
    kernel::K
    lane::L
end
_KernelPreparedChild(name::Symbol, kernel::PreparedKernel) =
    _KernelPreparedChild(name, kernel, _as_inner_program(_lane_kernel, kernel.plan))
# Preparing a child enters the planner. Keep the syntax walk independent of
# its inference so loading e.g. SparseArrays cannot invalidate the walk via
# the planner's array methods.
# A child with keyword inputs or defaults prepares to a callable that fills
# them; that callable is applied as it is, as a runtime helper applies it
# (`_helper_capture`).
_kernel_prepare_child(name, spec) =
    _kernel_prepared_child(name, _prepare_inner(spec))
_kernel_prepared_child(name, @nospecialize(kernel::PreparedKernel)) = _KernelPreparedChild(name, kernel)
_kernel_prepared_child(name, @nospecialize(callable::_KernelSignatureCallable)) = callable

# The child stays its own compiled call. Its source operations infer concretely
# inside the caller (`_source_call_recursion_well_founded`), and native Enzyme
# reverse on Julia 1.10 fails on the caller once the child's body is inlined
# there: `EnzymeRuntimeActivityError`, or a crash, for a scan child in a plate
# cell. As a call, the child is differentiated like any other callee.
# One positional method per operand count, each operand's type a parameter of
# its own (`_PlateCall` has the same methods). An unspecialized `args...` would
# box the arguments and dispatch at run time, which made a three-cell plate over
# a scan child five times slower. A `Vararg` method takes them as one tuple,
# which hides a structured operand's activity from Enzyme: a derivative rule in
# the child received its bound data record `Duplicated` (snag
# `derivativerule-r-0d7e245c`). Only a call past these methods takes that tuple.
for count in 0:_PLATE_CALL_MAX_ARGUMENTS
    local arguments = Any[Symbol("argument", index) for index in 1:count]
    local types = Any[Symbol("Argument", index) for index in 1:count]
    local typed = Any[:($a::$T) for (a, T) in zip(arguments, types)]
    @eval @noinline (child::_KernelPreparedChild)($(typed...)) where {$(types...)} =
        child.kernel($(arguments...))
end
@noinline (child::_KernelPreparedChild)(args::Vararg{Any,N}) where {N} =
    child.kernel(args...)

_kernel_inline_callee_name(callee::Symbol) = callee
_kernel_inline_callee_name(callee::GlobalRef) = callee.name
# A spliced kernel (`$child(x)`) has no name in the body.
_kernel_inline_callee_name(callee::KernelSpec) = :kernel
_kernel_inline_callee_name(callee) = Symbol(_text_of(callee))

# A composed graph called as a strict subexpression is lifted into its own
# caller port. The port is named for the call under the assignment it occurs
# in (`mu.bump` for `mu = a .* bump(a)`), so the spliced child's values read
# as `mu.bump.xi`, as a directly assigned call's read as `mu.xi`, instead of
# colliding with another call's `xi`. A repeated call within one assignment
# counts up (`mu.bump_2`). A call outside a named assignment, or a callee
# without a name, keeps a hygienic port.
_kernel_lift_scope(lhs::Symbol) = _generated_value_name(lhs) ? nothing : lhs
_kernel_lift_scope(lhs::Expr) =
    lhs.head === :(::) && length(lhs.args) == 2 ? _kernel_lift_scope(lhs.args[1]) :
    nothing
_kernel_lift_scope(lhs) = nothing

# A generated object-endpoint view is named by its endpoint (`logjac`); any
# other callee by the name it is called by.
# The signature type is new for every endpoint view; this reads no part of it.
Base.@nospecializeinfer function _kernel_lifted_call_name(@nospecialize(callee),
                                                          @nospecialize(spec::KernelSpec),
                                                          nested_specs)
    staged = _build_call_slot(callee)
    staged === nothing || return staged.name
    if callee isa Symbol && haskey(nested_specs, callee)
        names = getfield(spec, :want_names)
        return length(names) == 1 && !_generated_value_name(only(names)) ?
            only(names) : nothing
    end
    callee isa Symbol && return _generated_value_name(callee) ? nothing : callee
    callee isa GlobalRef && return callee.name
    callee isa Expr && callee.head === :. && length(callee.args) == 2 &&
        callee.args[2] isa QuoteNode && callee.args[2].value isa Symbol &&
        return callee.args[2].value
    nothing
end

function _kernel_lifted_port(locals, scope, name)
    (scope === nothing || name === nothing) && return _kernel_gensym(:endpoint_value)
    base = _kernel_scoped_port(scope, name)
    port, count = base, 1
    while port in locals
        count += 1
        port = Symbol(base, :_, count)
    end
    port
end

# Object endpoint extraction reconstructs and merges the object's frozen graph.
# A generated model commonly uses the same distribution endpoint in many plate
# bodies, so keep those read-only source views local to one macro expansion.
# The nested splicer clones recipes into each caller graph; it never mutates the
# cached source view, and a new cache preserves `extract`'s public fresh-view
# contract across separate authoring calls.
Base.@nospecializeinfer function _kernel_cached_object_extract!(cache, @nospecialize(object);
        have = _KERNEL_DEFAULT_BOUNDARY, want = _KERNEL_DEFAULT_BOUNDARY)
    views = get!(cache, object) do
        Dict{Any,KernelSpec}()
    end
    # Do not capture the object's complete template type in a cache closure.
    key = _untyped((:extract, have, want))
    haskey(views, key) && return views[key]
    views[key] = extract(object; have, want)
end

Base.@nospecializeinfer function _kernel_cached_object_full!(cache, @nospecialize(object))
    views = get!(cache, object) do
        Dict{Any,KernelSpec}()
    end
    key = _untyped((:full,))
    haskey(views, key) && return views[key]
    views[key] = _kernel_object_full_spec(object)
end

function _kernel_constructed_endpoint(ex, mod, locals::Set{Symbol},
                                      nested_specs::Dict{Symbol,Any},
                                      local_types::Union{Nothing,Dict{Symbol,Any}};
                                      context = "inside @kernel",
                                      materialized = Tuple{Symbol,Any,Any}[],
                                      cell_locals::Set{Symbol} = Set{Symbol}(),
                                      straight::Bool = true,
                                      graph_body::Bool = false,
                                      scoped::Set{Symbol} = Set{Symbol}(),
                                      endpoint_cache = IdDict{Any,Dict{Any,KernelSpec}}(),
                                      lift_scope::Union{Nothing,Symbol} = nothing,
                                      boundary_types = Dict{Symbol,Vector{Any}}())
    ex isa Expr || return ex, nothing
    # A recipe block executes its statements in order: lifting a child call
    # out of it would read arguments before preceding local assignments.
    # Only a plate's outer graph body declares independently planned recipes.
    straight = straight && (graph_body || ex.head !== :block)
    # Nested endpoints recurse with different scopes. Infer each walk on its
    # own so Julia can retain its native code when building a package image.
    return Base.inferencebarrier(_kernel_constructed_endpoint)(
        ex, mod, locals, nested_specs, local_types, context, materialized,
        cell_locals, straight, scoped, endpoint_cache, lift_scope, boundary_types)::Tuple{Any,Any}
end

function _kernel_constructed_endpoint(ex::Expr, mod, locals, nested_specs, local_types,
                                      context, materialized, cell_locals, straight,
                                      scoped, endpoint_cache, lift_scope, boundary_types,
                                      applied::Bool = false)
    _symbol_in(ex.head, (:quote, :inert)) && return ex, nothing
    # A nested plate/scan owns a different scalar caller scope. Its authoring
    # pass rewrites the do-block after registering that region's formals and
    # locals. Descending here would bind its endpoints against the enclosing
    # cell and lift their recipes outside the region that supplies the inputs.
    if ex.head === :do && length(ex.args) == 2
        call = ex.args[1]
        if _identical_in(_kernel_call_binding(mod, call, locals), (plate, scan))
            return ex, nothing
        end
        # A child with a `do` block is applied, prepared once, on a straight line
        # too (`applied`).
        _kernel_called_spec(call, mod, locals, nested_specs, scoped) === nothing ||
            return _kernel_constructed_endpoint(
                _kernel_do_call(call, ex.args[2]), mod, locals, nested_specs, local_types,
                context, materialized, cell_locals, false, scoped, endpoint_cache,
                lift_scope, boundary_types, true)
    end

    # `object(owner_args...).endpoint(endpoint_args...)` is source-level graph
    # application.  Resolve the object and endpoint while the macro expands,
    # retarget its implicit owner signature to the caller ports, and let the
    # established nested-KernelSpec splicer clone the complete endpoint graph.
    # An input or a local name hides an object of its name, as in Julia.
    if ex.head === :call && !isempty(ex.args)
        callee = ex.args[1]
        hidden(object) = _native_callee_shadowed(object, locals) || _native_callee_shadowed(object, scoped)
        if callee isa Expr && callee.head === :. && length(callee.args) == 2 &&
                callee.args[2] isa QuoteNode && !(callee.args[1] isa Expr &&
                callee.args[1].head === :call) && !hidden(callee.args[1])
            object = _kernel_resolve_binding(mod, callee.args[1])
            name = callee.args[2].value
            if object isa Union{KernelObjectSpec,_KernelObjectSkeleton} &&
                    name in kernel_endpoint_names(object)
                signature = _kernel_cached_object_extract!(
                    endpoint_cache, object; want = name).call_signature
                if signature isa _KernelEndpointCallSignature &&
                        isempty(first(typeof(signature).parameters))
                    # A zero-owner object has the same graph application with
                    # or without `()`. Normalize before descending into an arm,
                    # so `standard_normal.ccdf(z)` never plans at runtime/AD.
                    callee = Expr(:., Expr(:call, callee.args[1]), callee.args[2])
                    ex = Expr(:call, callee, ex.args[2:end]...)
                end
            end
        end
        if callee isa Expr && callee.head === :(.) && length(callee.args) == 2 &&
           callee.args[1] isa Expr && callee.args[1].head === :call &&
           callee.args[2] isa QuoteNode && !hidden(callee.args[1].args[1])
            constructor = callee.args[1]
            object = _kernel_resolve_binding(mod, constructor.args[1])
            endpoint_name = callee.args[2].value
            if object isa Union{_KernelObjectSkeleton,KernelObjectSpec} &&
               endpoint_name in kernel_endpoint_names(object)
                default_endpoint = _kernel_cached_object_extract!(
                    endpoint_cache, object; want = endpoint_name)
                signature = default_endpoint.call_signature
                signature isa _KernelEndpointCallSignature || throw(ArgumentError(
                    "constructed object endpoint :$endpoint_name has no transparent call signature"))
                endpoint_actuals = first(_kernel_bind_call(
                    ex, default_endpoint, ex, straight)).args[2:end]
                default_implicit, explicit = typeof(signature).parameters

                constructor_args = constructor.args[2:end]
                parameter_nodes = Any[arg for arg in constructor_args
                                      if arg isa Expr && arg.head === :parameters]
                length(parameter_nodes) <= 1 || throw(ArgumentError(
                    "kernel object constructor for :$endpoint_name has multiple keyword lists"))
                positional = Any[arg for arg in constructor_args
                                 if !(arg isa Expr && arg.head === :parameters)]

                owner_formals = Symbol[]
                owner_actuals = Any[]
                endpoint = default_endpoint
                if isempty(parameter_nodes)
                    append!(owner_formals, default_implicit)
                    append!(owner_actuals, positional)
                else
                    isempty(positional) || throw(ArgumentError(
                        "kernel object constructor for :$endpoint_name cannot mix positional " *
                        "and named owner bindings"))
                    for binding in only(parameter_nodes).args
                        name, actual = if binding isa Symbol
                            (binding, binding)
                        elseif binding isa Expr && binding.head in (:kw, :(=)) &&
                               length(binding.args) == 2 && binding.args[1] isa Symbol
                            (binding.args[1], binding.args[2])
                        else
                            throw(ArgumentError(
                                "kernel object constructor for :$endpoint_name requires named " *
                                "bindings such as `location = caller_port`"))
                        end
                        _symbol_in(name, owner_formals) && throw(ArgumentError(
                            "duplicate kernel object binding :$name for endpoint :$endpoint_name"))
                        name in explicit && throw(ArgumentError(
                            "kernel object binding :$name duplicates an explicit " *
                            "endpoint argument of :$endpoint_name"))
                        push!(owner_formals, name)
                        push!(owner_actuals, actual)
                    end
                    full = _kernel_cached_object_full!(endpoint_cache, object)
                    available = Tuple(keys(full))
                    for name in owner_formals
                        haskey(full, name) || throw(ArgumentError(
                            "unknown kernel object binding :$name for endpoint :$endpoint_name; " *
                            "available graph ports: $(_join_text(available, ", "))"))
                    end
                    endpoint = _kernel_cached_object_extract!(endpoint_cache, object;
                        have = Tuple((owner_formals..., explicit...)),
                        want = endpoint_name)
                end

                length(owner_actuals) == length(owner_formals) || throw(ArgumentError(
                    "kernel object constructor for :$endpoint_name expects $(length(owner_formals)) " *
                    "owner argument(s), got $(length(owner_actuals))"))
                length(endpoint_actuals) == length(explicit) || throw(ArgumentError(
                    "endpoint :$endpoint_name expects $(length(explicit)) argument(s), " *
                    "got $(length(endpoint_actuals))"))
                # Owner bindings are graph inputs, but their source spelling need not
                # already be a named caller port. Materialize literals and computed
                # expressions as hygienic caller recipes, typed by the selected child
                # boundary, then alias those generated ports into the cloned endpoint.
                # This preserves ordinary Julia-like construction such as
                # `normal(0.0, 5.0).logpdf(x)` without hiding runtime object calls.
                endpoint_inputs = inputs(endpoint)
                owner_ports = Any[]
                for (index, (formal, actual)) in
                        enumerate(zip(owner_formals, owner_actuals))
                    # A name an enclosing loop, generator, closure or `let`
                    # binds is read in place (`straight` is false there).
                    if actual isa Symbol && (actual in scoped || actual in locals)
                        push!(owner_ports, actual)
                        continue
                    elseif actual isa Symbol && !(actual in cell_locals)
                        throw(ArgumentError(
                            "kernel object binding :$formal $context refers to undeclared " *
                            "caller port :$actual"))
                    end
                    # A computed expression, or a plate cell-local name, binds
                    # through a hygienic caller recipe typed by the selected child
                    # boundary. Materializing a cell-local (rather than aliasing it
                    # directly) lets an untyped local still bind a typed owner port
                    # with no boundary type mismatch, matching how a top-level
                    # @kernel body already exposes its assigned names as ports.
                    # Under a branch arm the binding stays inline instead: hoisting
                    # it would evaluate the arm's endpoint inputs on lanes that do
                    # not take the arm.
                    rewritten_actual, _ = _kernel_constructed_endpoint(
                        actual, mod, locals, nested_specs, local_types;
                        context = context, materialized = materialized,
                        cell_locals = cell_locals, straight = straight,
                        scoped = scoped, endpoint_cache = endpoint_cache,
                        lift_scope = lift_scope, boundary_types = boundary_types)
                    if straight
                        generated_port = _kernel_gensym(Symbol(formal, :_binding))
                        generated_type = valtype(endpoint_inputs[index])
                        push!(materialized,
                              (generated_port, generated_type, rewritten_actual))
                        push!(locals, generated_port)
                        push!(owner_ports, generated_port)
                    else
                        push!(owner_ports, rewritten_actual)
                    end
                end

                # Endpoint method arguments (the observed value in `.logpdf(x)`) are
                # graph inputs too, and — exactly like the owner bindings above —
                # their source spelling need not already be a named caller port.
                # Materialize a literal or computed method argument such as
                # `normal(location, scale).logpdf(log(w))` as a hygienic caller
                # recipe, typed by the endpoint's explicit boundary, so it lowers
                # identically to the constructor-argument case rather than being
                # rejected. A bare name must resolve to a caller port or a declared
                # cell local; the latter materializes like an owner binding above.
                # Under a branch arm the argument stays inline, exactly like an
                # owner binding above.
                endpoint_ports = Any[]
                for (index, actual) in enumerate(endpoint_actuals)
                    if actual isa Symbol && (actual in scoped || actual in locals)
                        push!(endpoint_ports, actual)
                        continue
                    elseif actual isa Symbol && !(actual in cell_locals)
                        throw(ArgumentError(
                            "endpoint :$endpoint_name argument $context refers to " *
                            "undeclared caller port :$actual"))
                    end
                    rewritten_actual, _ = _kernel_constructed_endpoint(
                        actual, mod, locals, nested_specs, local_types;
                        context = context, materialized = materialized,
                        cell_locals = cell_locals, straight = straight, scoped = scoped,
                        endpoint_cache = endpoint_cache,
                        lift_scope = lift_scope, boundary_types = boundary_types)
                    if straight
                        generated_port = _kernel_gensym(Symbol(explicit[index], :_argument))
                        generated_type = valtype(
                            endpoint_inputs[length(owner_formals) + index])
                        push!(materialized,
                              (generated_port, generated_type, rewritten_actual))
                        push!(locals, generated_port)
                        push!(endpoint_ports, generated_port)
                    else
                        push!(endpoint_ports, rewritten_actual)
                    end
                end

                actuals = Any[owner_ports...; endpoint_ports...]
                if straight
                    for (actual, formal) in zip(actuals, inputs(endpoint))
                        _kernel_note_endpoint_port_type!(
                            local_types, actual, formal; checked = true)
                    end
                    generated = _kernel_gensym(Symbol(endpoint_name, :_endpoint))
                    retargeted = _kernel_endpoint_call_signature(
                        Val(Tuple(owner_ports)), Val(explicit))
                    # The retargeted signature type is new for every endpoint
                    # view; allocate the spec without compiling a constructor.
                    nested_specs[generated] = _kernel_new_instance(
                        KernelSpec{typeof(retargeted)},
                        (endpoint.graph, endpoint.ports, endpoint.port_order,
                         endpoint.have_names, endpoint.want_names, retargeted, _KernelSpecIdentity()))::KernelSpec
                    return Expr(:call, generated, endpoint_ports...),
                           valtype(only(outputs(endpoint)))
                end
                # Under a branch arm the endpoint graph cannot be spliced: no
                # recipe position inside the arm exists, and hoisting the call
                # above the branch would evaluate it on lanes that do not take
                # the arm. Inline the endpoint's planned recipes as source
                # instead, so each arm carries its own endpoint evaluation
                # with the authored lazy semantics — ordinary transparent
                # math, differentiable by the backend's usual reverse mode.
                # A loop, generator term or closure body is inlined the same
                # way: it runs once per iteration or call and may read the
                # names it binds. Only named caller ports take endpoint
                # boundary types; inline binding sources and scope-bound names
                # are not ports.
                for (actual, formal) in zip(actuals, inputs(endpoint))
                    actual isa Symbol && !(actual in scoped) ||
                        continue
                    # Inlining emits the planned input checks inside the arm,
                    # so a caller's own declaration survives just as when spliced.
                    _kernel_note_endpoint_port_type!(
                        local_types, actual, formal; checked = true)
                end
                inlined = _kernel_inline_endpoint_call(
                    endpoint, endpoint_name, actuals, context)
                return inlined, valtype(only(outputs(endpoint)))
            end
        end
    end

    rewritten = Any[]
    child_types = Any[]
    child_scoped = _kernel_is_scope_expr(ex) ?
        _kernel_scope_binders!(copy(scoped), ex) : scoped
    # A structured block remains inside its recipe closure. Its assignments
    # are local values, not exposed caller ports, just like assignments in a
    # loop or `let` body. Keep endpoint arguments that read them in place.
    if !straight && ex.head === :block
        child_scoped = _kernel_scope_assignments!(copy(child_scoped), ex)
    end
    for (i, arg) in enumerate(ex.args)
        child, child_type = _kernel_constructed_endpoint(
            arg, mod, locals, nested_specs, local_types;
            context = context, materialized = materialized,
            cell_locals = cell_locals,
            straight = straight && _kernel_straight_child(ex, i),
            scoped = child_scoped, endpoint_cache = endpoint_cache,
            lift_scope = ex.head === :(=) && i == 2 ?
                _kernel_lift_scope(ex.args[1]) : lift_scope,
            boundary_types = boundary_types)
        # Graph splicing operates on a whole recipe RHS. Lift a numerical
        # graph used as a strict subexpression into its own caller recipe,
        # including generated object endpoints. Otherwise a module KernelSpec
        # becomes an opaque runtime call, or an endpoint's generated name has
        # no callable binding. A multi-output child lifts to its record
        # (`child(x).a`). Lazy arms and deferred lexical scopes retain their
        # evaluation position (`_kernel_straight_child`).
        child_spec = _kernel_called_spec(child, mod, locals, nested_specs, scoped)
        if straight && _kernel_straight_child(ex, i) && child_spec !== nothing
            endpoint_port = _kernel_lifted_port(locals, lift_scope,
                _kernel_lifted_call_name(child.args[1], child_spec, nested_specs))
            push!(materialized, (endpoint_port, child_type, child))
            push!(locals, endpoint_port)
            child = endpoint_port
        end
        # Only the outer graph body of a plate is a straight block. Put
        # each child's arguments and call behind the preceding cell locals.
        # Prepending them to the block can schedule a later independent
        # call in the child before its first read of a cell local.
        if straight && ex.head === :block && !isempty(materialized)
            for (name, T, rhs) in materialized
                push!(rewritten, Expr(:(=), Expr(:(::), name, T), rhs))
            end
            empty!(materialized)
        end
        push!(rewritten, child)
        push!(child_types, child_type)
    end
    rewritten_ex = Expr(ex.head::Symbol, rewritten...)
    _symbol_in(ex.head, (:if, :elseif)) && _kernel_arms_disagree(_kernel_arm_values(rewritten_ex), _kernel_record_call) &&
        (rewritten_ex = _kernel_plain_results(rewritten_ex))
    # A local declared as a tuple holds a called kernel's results as one, as a
    # value of the kernel does.
    Meta.isexpr(ex, :(=), 2) && Meta.isexpr(ex.args[1], :(::), 2) && _kernel_tuple_type(ex.args[1].args[2]) &&
        (rewritten_ex = Expr(:(=), rewritten_ex.args[1], _kernel_plain_results(rewritten_ex.args[2])))
    elementwise = _kernel_elementwise_child(
        rewritten_ex, mod, locals, nested_specs, scoped, context)
    elementwise === nothing || return elementwise, nothing
    spec = _kernel_called_spec(rewritten_ex, mod, locals, nested_specs, scoped)
    record = nothing
    whole = false
    if spec !== nothing
        rewritten_ex, whole = _kernel_bind_call(rewritten_ex, spec, ex, straight)
        rewritten = rewritten_ex.args
    end
    if straight && whole
        # A composed numerical graph takes values, including literals and
        # computed/submodel-return expressions. Give each non-port argument
        # its own ordinary recipe before splicing the child. No model-sized
        # work is hidden in a PreparedKernel or expanded according to data.
        # A typed child formal is the call's declared contract for its
        # argument. A computed argument's port takes that type, and a bare
        # caller port records it for the caller's declaration pass
        # (`boundary_types`), so the boundary needs no `identity` recipe.
        record = _kernel_record_names(spec)
        formals = inputs(spec)
        typed = length(formals) == length(rewritten) - 1
        for i in 2:length(rewritten)
            arg = rewritten[i]
            arg isa _KernelOmittedArgument &&
                (arg = Expr(:call, QuoteNode(arg.provider), rewritten[2:i-1]...))
            T = typed ? valtype(formals[i - 1]) : Any
            if arg isa Symbol && arg in locals
                T === Any || push!(get!(Vector{Any}, boundary_types, arg), T)
                continue
            end
            argument_port = _kernel_gensym(:kernel_argument)
            push!(materialized, (argument_port, T === Any ? nothing : T, arg))
            push!(locals, argument_port)
            rewritten[i] = argument_port
        end
        rewritten_ex = _kernel_bound_call(rewritten[1], spec, rewritten[2:end])
    elseif spec !== nothing &&
           (lowering = _kernel_unspliced_call_lowering(
                rewritten_ex, spec, nested_specs, whole && !applied)) !== nothing
        # The splicer cannot reach a lazy arm or a deferred lexical scope, so
        # the call would stay a runtime `(spec::KernelSpec)(args...)`, which
        # looks the child's kernel up in its graph's cache (and prepares it at
        # the first call) on every evaluation; inside a differentiated kernel
        # that lookup reaches Enzyme. Render the
        # child's planned recipes as source at the call position instead, as
        # for an object endpoint under an arm: the arm still evaluates the
        # child only when taken, and the backend differentiates its math.
        # A child holding a plate or scan region is prepared once here and
        # applied in place, so it keeps its own lowering.
        name = _kernel_inline_callee_name(rewritten_ex.args[1])
        rewritten_ex = lowering === :inline ?
            _kernel_inline_endpoint_call(
                spec, name, Any[rewritten_ex.args[2:end]...], context) :
            _kernel_applied_child(QuoteNode(Base.inferencebarrier(_kernel_prepare_child)(name, spec)),
                                  spec, rewritten_ex, whole)
        # The prepared child returns several results as a tuple; at a call
        # position they are the same record a spliced child gives.
        lowering === :prepared && (record = _kernel_record_names(spec))
        rewritten_ex = _kernel_record_value(record, rewritten_ex)
    end
    inferred = if ex.head === :block
        index = findlast(i -> !_kernel_is_line(ex.args[i]), eachindex(ex.args))
        index === nothing ? nothing : child_types[index]
    elseif spec !== nothing
        if length(outputs(spec)) == 1
            output_type = valtype(only(outputs(spec)))
            # Any is an omitted boundary annotation, not an instruction to box
            # the caller result (notably a vector-valued plate cell).
            output_type === Any ? nothing : output_type
        else
            _kernel_outputs_type(spec, record)
        end
    else
        nothing
    end
    rewritten_ex, inferred
end

# The names a plate do-block assigns as cell-locals. Unlike a top-level @kernel
# body — where every assigned name is an exposed graph port — a plate cell's
# caller ports are only its do-block formals, so a nested object-endpoint owner
# binding that references a cell-local (`object(; log_rate = ll).logpdf(c)` with
# a cell-local `ll`) must be recognized here and materialized as a typed caller
# recipe rather than rejected as an undeclared port.
function _kernel_plate_cell_locals(body)
    names = Set{Symbol}()
    body isa Expr && body.head === :block || return names
    for statement in body.args
        statement isa Expr && statement.head === :(=) || continue
        _kernel_assignment_names!(names, statement.args[1])
    end
    names
end

# A recipe is the unit the plate lowerings hoist: a cell recipe that reads only
# shared operands runs once, above the cell loop. A subexpression written
# inline in a recipe that also reads the cell (`f(t, exp(log_k))`) was
# recomputed in every cell. Each maximal subexpression that reads only shared
# values (closure captures, `Ref` operands and cell locals computed from them)
# now becomes its own cell statement, exactly as if the author had named it,
# so native lowering runs it once per nonempty plate call (snag
# `plate-body-evalu-4235a1ca`). `varying` names
# the zipped formals and `shared` the others. A scan step is not split: its
# native lowering evaluates every step statement at every step, named or not.
# Like a named invariant, a lifted one remains cell work: native lowering
# skips it when the plate has no cells.
#
# Only strict positions are entered, as for `@node`: call and broadcast
# arguments, field reads, indexing, adjoints and tuple elements. A branch, loop,
# generator, closure or macro call keeps its own evaluation (its whole call may
# still be lifted when it reads only shared values). A branch's condition always
# runs, so costly shared work in one that also reads the cell is lifted; a
# condition over shared values alone stays, as the lowering decides it once
# for all cells. A mutating (`!`) call
# keeps its arguments, and an index expression reading `end`/`begin` stays in
# its brackets. A subexpression that reads no shared value (`2 * pi`) is left
# to Julia. Returns `body` itself when nothing is lifted.
function _kernel_hoist_cell_invariants(body, varying::Set{Symbol},
                                       shared::Set{Symbol})
    body isa Expr && body.head === :block || return body
    plain(statement) = statement isa Expr && statement.head === :(=) &&
        !(statement.args[1] isa Expr && _symbol_in(statement.args[1].head, (:call, :where)))
    locals = Set{Symbol}()
    opaque = Set{Symbol}()
    for statement in body.args
        _kernel_is_line(statement) && continue
        if plain(statement)
            _kernel_assignment_names!(locals, statement.args[1])
        elseif !(statement isa Expr && statement.head === :return)
            all_symbols!(opaque, statement)
        end
    end
    # Cell locals start per-coordinate; one computed only from shared values
    # is shared, whatever the statement order.
    variant = union(varying, opaque, locals)
    changed = true
    while changed
        changed = false
        for statement in body.args
            plain(statement) || continue
            names = _kernel_assignment_names!(Set{Symbol}(), statement.args[1])
            any(in(variant), names) || continue
            all(name -> !(name in varying) && !(name in opaque), names) || continue
            isempty(_kernel_free_ports(statement.args[2], variant)) || continue
            setdiff!(variant, names)
            changed = true
        end
    end
    invariant = union(shared, setdiff(locals, variant))
    statements = Any[]
    lifted_any = false
    for statement in body.args
        if plain(statement) && !isempty(_kernel_free_ports(statement.args[2], variant))
            lifted = Any[]
            rhs = _kernel_lift_invariant_operands!(
                lifted, statement.args[2], variant, invariant, false)
            if !isempty(lifted)
                lifted_any = true
                append!(statements, lifted)
                statement = Expr(:(=), statement.args[1], rhs)
            end
        end
        push!(statements, statement)
    end
    lifted_any ? Expr(:block, statements...) : body
end

function _kernel_lift_invariant_operands!(lifted, ex, variant, invariant,
                                          indexing::Bool, costly::Bool = false)
    ex isa Expr || return ex
    head = ex.head
    liftable = head === Symbol("'") || (head === :call && !_kernel_mutating_callee(ex.args[1])) ||
               (head === :. && length(ex.args) == 2 &&
                (ex.args[2] isa QuoteNode ||
                 (Meta.isexpr(ex.args[2], :tuple) &&
                  !_kernel_mutating_callee(ex.args[1])))) ||
               head === :ref
    if liftable && isempty(_kernel_free_ports(ex, variant)) &&
       !isempty(_kernel_free_ports(ex, invariant)) &&
       !(indexing && _kernel_reads_index_bound(ex)) &&
       (!costly || _kernel_split_worthwhile(ex) || _kernel_split_matrix_work(ex))
        name = _kernel_gensym(:cell_invariant)
        push!(lifted, Expr(:(=), name, ex))
        return name
    end
    lift(arg, indexing = indexing, costly = costly) =
        _kernel_lift_invariant_operands!(lifted, arg, variant, invariant, indexing, costly)
    if head === :call
        _kernel_mutating_callee(ex.args[1]) && return ex
        return Expr(:call, ex.args[1], Any[lift(arg) for arg in ex.args[2:end]]...)
    elseif head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
        _kernel_mutating_callee(ex.args[1]) && return ex
        return Expr(:., ex.args[1],
                    Expr(:tuple, Any[lift(arg) for arg in ex.args[2].args]...))
    elseif head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
        return Expr(:., lift(ex.args[1]), ex.args[2])
    elseif head === :ref && !isempty(ex.args)
        return Expr(:ref, lift(ex.args[1]),
                    Any[lift(arg, true) for arg in ex.args[2:end]]...)
    elseif head in (:tuple, :vect, :parameters)
        # `(a = value)` in a tuple is a named field, not an assignment.
        return Expr(head, Any[
            arg isa Expr && arg.head === :(=) && length(arg.args) == 2 ?
                Expr(:(=), arg.args[1], lift(arg.args[2])) : lift(arg)
            for arg in ex.args]...)
    elseif head === :kw && length(ex.args) == 2
        return Expr(:kw, ex.args[1], lift(ex.args[2]))
    elseif head in (:(::), :(...)) && !isempty(ex.args)
        return Expr(head, lift(ex.args[1]), ex.args[2:end]...)
    elseif head === Symbol("'") && length(ex.args) == 1
        return Expr(head, lift(ex.args[1]))
    elseif head in (:if, :&&, :||) && !isempty(_kernel_free_ports(ex.args[1], variant))
        return Expr(head, lift(ex.args[1], indexing, true), ex.args[2:end]...)
    end
    ex
end

# A callee whose name ends in `!` may mutate an argument, which may be a fresh
# buffer the cell owns; a callee that is not a plain name is not inspected.
function _kernel_mutating_callee(callee)
    name = callee isa Symbol ? callee :
           callee isa GlobalRef ? callee.name :
           callee isa Expr && callee.head === :. && length(callee.args) == 2 &&
               callee.args[2] isa QuoteNode && callee.args[2].value isa Symbol ?
               callee.args[2].value : nothing
    name === nothing && return true
    # An array made for one evaluation of a call that writes into it.
    (name === :_owned_copy || name === :_owned_here) && return true
    name !== :! && endswith(String(name::Symbol), "!")
end

_kernel_reads_index_bound(ex) = ex === :end || ex === :begin ||
    ex isa Expr && _any_of(_kernel_reads_index_bound, ex.args)

all_symbols!(names, ex) = ex isa Symbol ? push!(names, ex) :
    (ex isa Expr && _each(a -> all_symbols!(names, a), ex.args); names)

# JAX 0.1.83 imports this name from the core.
const _kernel_collect_symbols! = all_symbols!

"""
    without_line_numbers(ex)

A copy of `ex` without its `LineNumberNode`s, so that structurally identical
function literals on different lines (or a `do` block and an arrow) compare
equal.
"""
function without_line_numbers(ex)
    ex isa Expr || return ex
    args = Any[without_line_numbers(arg) for arg in ex.args if !(arg isa LineNumberNode)]
    ex.head === :block && length(args) == 1 && return only(args)
    Expr(ex.head, args...)
end

# Every name an `@kernel` block binds, with each of its type annotations
# (`nothing` where a binding has none): its signature inputs, declared inputs and
# recipe outputs. Statement order does not matter, because forward intermediates
# are ordinary graph edges. These are the enclosing locals an authored plate cell
# may capture. Pass 1 of `_kernel_expand` still validates each statement; this
# scan only collects declarations and stops at `return`, as pass 1 does.
function _kernel_enclosing_declarations(statements, signature_inputs)
    declarations = Tuple{Symbol,Any}[
        (Symbol(name), type_expr) for (name, type_expr) in signature_inputs]
    for raw in statements
        _kernel_is_line(raw) && continue
        raw isa Expr && raw.head === :return && break
        if raw isa Expr && raw.head === :macrocall && !isempty(raw.args) &&
           raw.args[1] === Symbol("@recipe")
            parts = Any[a for a in raw.args[3:end] if !_kernel_is_line(a)]
            isempty(parts) && continue
            raw = last(parts)
        end
        target = raw isa Expr && raw.head === :(=) ? raw.args[1] : raw
        items = something(_property_targets(target),
                          target isa Expr && target.head === :tuple ? target.args : Any[target])
        for item in items
            type_expr = nothing
            item isa Expr && item.head === :(::) && length(item.args) == 2 &&
                ((item, type_expr) = (item.args[1], item.args[2]))
            item isa Symbol && push!(declarations, (item, type_expr))
        end
    end
    declarations
end

# A kernel statement `(; a, b) = rhs` defines the ports `a` and `b` as `rhs.a`
# and `rhs.b`, with `rhs` evaluated once: the positional statement
# `(a, b) = let s = rhs; (s.a, s.b) end`, whose one recipe computes both, as
# that of `(a, b) = f(x)` does, and one target the plain `a = let s = rhs;
# s.a end`. A typed target keeps its annotation, and `@recipe` metadata stays
# (todo 15olkdc).
_kernel_recipe_wrapper(ex) =
    Meta.isexpr(ex, :macrocall) && length(ex.args) >= 3 && ex.args[1] === Symbol("@recipe")
function _kernel_property_statement(ex)
    if _kernel_recipe_wrapper(ex)
        i = findlast(a -> !_kernel_is_line(a), ex.args)
        return Expr(:macrocall, ex.args[1:i-1]..., _kernel_property_statement(ex.args[i]))
    end
    _property_binding(ex) || return ex
    slot = _kernel_gensym(:destructured)
    targets = _property_targets(ex.args[1])
    reads = Any[Expr(:., slot, QuoteNode(t isa Symbol ? t : t.args[1])) for t in targets]
    length(targets) == 1 &&
        return Expr(:(=), only(targets), Expr(:let, Expr(:(=), slot, ex.args[2]), only(reads)))
    Expr(:(=), Expr(:tuple, targets...),
         Expr(:let, Expr(:(=), slot, ex.args[2]), Expr(:tuple, reads...)))
end
_kernel_property_statement_form(ex) = _property_binding(
    _kernel_recipe_wrapper(ex) ? ex.args[findlast(a -> !_kernel_is_line(a), ex.args)] : ex)
function _kernel_property_statements(statements, mod, ports, unread)
    _any_of(_kernel_property_statement_form, statements) || return statements
    out = Any[]
    for s in statements
        append!(out, _property_binding(s) ? _kernel_property_call(s, mod, ports, unread) :
                     Any[_kernel_property_statement(s)])
    end
    out
end

# A call of a kernel (`(; a, b) = child(x)`) binds its results by name, as
# the positional statement in the kernel's own order does, so a result nothing
# reads is not computed; `unread` collects the names given to those between.
# A call through a port (`(; a, b) = f(x)` with `f` a port) stays a recipe of its
# own whose value the targets read, as `r = f(x); a = r.a` does.
function _kernel_property_call(ex, mod, ports, unread)
    targets, rhs = _property_targets(ex.args[1]), ex.args[2]
    Meta.isexpr(rhs, :call) || return Any[_kernel_property_statement(ex)]
    name(t) = t isa Symbol ? t : t.args[1]
    if _symbol_in(rhs.args[1], ports)
        slot = _kernel_gensym(:destructured)
        return Any[Expr(:(=), slot, rhs); (Expr(:(=), t, Expr(:., slot, QuoteNode(name(t)))) for t in targets)...]
    end
    spec = _kernel_called_spec(rhs, mod, ports, Dict{Symbol,Any}())
    results = spec === nothing ? nothing : _kernel_record_names(spec)
    results === nothing && return Any[_kernel_property_statement(ex)]
    names = Any[name(t) for t in targets]
    missing_names = _unique(Any[n for n in names if !_symbol_in(n, results)])
    isempty(missing_names) || throw(ArgumentError(_text_of("@kernel: `", ex, "` reads `", _join_text(missing_names, "`, `"),
        "`, but the kernel's results are `", _join_text(results, "`, `"), "`")))
    positions = Int[findfirst(result -> result === n, results)::Int for n in names]
    bound = Any[_kernel_gensym(n) for n in results[1:maximum(positions)]]
    for (k, t) in enumerate(targets)
        bound[positions[k]] = t
    end
    union!(unread, (b for b in bound if !(b in targets)))
    Any[Expr(:(=), Expr(:tuple, bound...), rhs)]
end

# The enclosing names whose every annotation names a `Number` type. Julia
# broadcasts a number as one value, so such a name passed to `plate` is the
# same in every cell, like a `Ref` operand. An unannotated binding, or one whose
# annotation does not resolve to a type in `mod`, is not known to be scalar.
function _kernel_scalar_ports(declarations, mod)
    mod isa Module || return Set{Symbol}()
    scalar = Dict{Symbol,Bool}()
    for (name, type_expr) in declarations
        T = type_expr === nothing ? nothing : _kernel_resolve_binding(mod, type_expr)
        scalar[name] = _symbol_get(scalar, name, true) && T isa Type && T <: Number
    end
    Set{Symbol}(name for (name, known) in scalar if known)
end

function _kernel_authored_plate_expr(rhs, mod,
                                     caller_locals = Set{Symbol}();
                                     endpoint_cache =
                                         IdDict{Any,Dict{Any,KernelSpec}}(),
                                     scalar_ports = Set{Symbol}())
    rhs isa Expr && rhs.head === :do && length(rhs.args) == 2 || return nothing
    call, lambda = rhs.args
    _kernel_call_binding(mod, call, caller_locals) === plate || return nothing
    lambda isa Expr && lambda.head === :(->) && length(lambda.args) == 2 ||
        throw(ArgumentError("plate do-block requires an ordinary argument list and body"))
    formals_expr, scalar_body = lambda.args
    formals = formals_expr isa Symbol ? Symbol[formals_expr] :
              formals_expr isa Expr && formals_expr.head === :tuple &&
              all(arg -> arg isa Symbol, formals_expr.args) ?
              Symbol[formals_expr.args...] : throw(ArgumentError(
                  "plate do-block arguments must be bare names"))
    authored_arguments = call.args[2:end]
    length(authored_arguments) == length(formals) || throw(ArgumentError(
        "plate received $(length(authored_arguments)) argument(s), but its do-block has " *
        "$(length(formals)) parameter(s)"))
    arguments = Symbol[]
    atomic = Int[]
    materialized_arguments = Tuple{Symbol,Any}[]
    for (index, argument) in enumerate(authored_arguments)
        if argument isa Symbol
            push!(arguments, argument)
        elseif argument isa Expr && argument.head === :call &&
               length(argument.args) == 2 &&
               _kernel_resolve_binding(mod, argument.args[1]) === Ref
            value = argument.args[2]
            name = if value isa Symbol
                value
            else
                generated = _kernel_gensym(:plate_argument)
                push!(materialized_arguments, (generated, value))
                generated
            end
            push!(arguments, name)
            push!(atomic, index)
        else
            generated = _kernel_gensym(:plate_argument)
            push!(materialized_arguments, (generated, argument))
            push!(arguments, generated)
        end
    end
    length(_unique(formals)) == length(formals) || throw(ArgumentError(
        "plate do-block argument names must be unique"))

    # A caller name the cell reads without threading it is a closure capture: the
    # cell sees the whole value, exactly as a Julia closure does. It enters as an
    # atomic operand, like an explicit `Ref(name)`, so only the plate's explicit
    # non-`Ref` arguments define the zipped axes. A captured scalar is shared, as
    # before; a captured array, tuple or struct is no longer broadcast per cell.
    caller_names = _runtime_call(Set{Symbol}, caller_locals)::Set{Symbol}
    caller_free = filter!(
        name -> name in caller_names && !(name in formals),
        _kernel_free_ports(scalar_body, Set(caller_names)),
    )
    for name in caller_free
        push!(formals, name)
        push!(arguments, name)
        push!(atomic, length(arguments))
    end

    scope = union(Set(formals), caller_locals)
    # A zipped argument declared as a number is the same in every cell, so the
    # cell's subexpressions of it are lifted as for a `Ref` operand. It stays a
    # zipped operand: the prepared plate runs a lifted recipe once because its
    # root has no plate dimension.
    shared = Set{Symbol}(formals[i] for i in eachindex(formals)
                 if i in atomic || arguments[i] in scalar_ports)
    varying = setdiff(Set(formals), shared)
    branch_arm_specs = _kernel_plate_branch_arms(
        scalar_body, formals, shared, mod, scope; endpoint_cache)
    cell = _kernel_plate_cell_spec(scalar_body, formals, varying, shared, mod,
        scope; endpoint_cache, branch_arm_specs)
    operation = Expr(:call, GlobalRef(@__MODULE__, :_kernel_authored_plate),
                     cell.spec,
                     Expr(:call, GlobalRef(Base, :Val), QuoteNode(Tuple(atomic))))
    numbers = Int[i for i in eachindex(formals) if !(i in atomic) && formals[i] in shared]
    isempty(numbers) || push!(operation.args, Expr(:call, GlobalRef(Base, :Val), QuoteNode(Tuple(numbers))))
    (; arguments, operation, inferred = cell.inferred, atomic = Tuple(atomic),
       materialized_arguments)
end

# The `KernelSpec` construction expression of one plate cell body over
# `formals`, and the inferred type of its value. `varying` names the zipped
# formals and `shared` the atomic ones (`_kernel_hoist_cell_invariants`);
# `scope` is every caller-side name the body may read as a port.
function _kernel_plate_cell_spec(scalar_body, formals::Vector{Symbol},
                                 varying::Set{Symbol}, shared::Set{Symbol},
                                 mod, scope::Set{Symbol};
                                 endpoint_cache, branch_arm_specs = nothing)
    original_statements = scalar_body isa Expr && scalar_body.head === :block ?
        scalar_body.args : Any[scalar_body]
    authored_declarations = _kernel_enclosing_declarations(original_statements,
        Tuple{Symbol,Any}[(name, nothing) for name in formals])
    nested_specs = Dict{Symbol,Any}()
    local_types = Dict{Symbol,Any}()
    materialized = Tuple{Symbol,Any,Any}[]
    cell_locals = _kernel_plate_cell_locals(scalar_body)
    rewritten, inferred = _kernel_constructed_endpoint(
        scalar_body, mod, scope, nested_specs, local_types;
        context = "inside plate", materialized = materialized,
        cell_locals = cell_locals, graph_body = true, endpoint_cache = endpoint_cache)
    signature = Tuple{Symbol,Any}[
        (name, haskey(local_types, name) ? _kernel_endpoint_type(local_types[name]) :
            GlobalRef(Core, :Any)) for name in formals]
    scalar_graph_body = _kernel_expression_result_body(
        _KERNEL_PLATE_VALUE_PORT, signature, rewritten, true)
    scalar_graph_body = _kernel_implicit_plate_result_body(scalar_graph_body)
    if !isempty(materialized)
        lifted = Any[
            Expr(:(=), Expr(:(::), name, T), rhs)
            for (name, T, rhs) in materialized
        ]
        scalar_graph_body = if scalar_graph_body isa Expr &&
                               scalar_graph_body.head === :block
            Expr(:block, lifted..., scalar_graph_body.args...)
        else
            Expr(:block, lifted..., scalar_graph_body)
        end
    end
    if inferred !== nothing && scalar_graph_body isa Expr &&
       scalar_graph_body.head === :block
        assignment_index = findfirst(scalar_graph_body.args) do statement
            statement isa Expr && statement.head === :(=) &&
                statement.args[1] === _KERNEL_PLATE_VALUE_PORT
        end
        assignment_index === nothing ||
            (scalar_graph_body.args[assignment_index].args[1] =
                Expr(:(::), _KERNEL_PLATE_VALUE_PORT, inferred))
    end
    scalar_graph_body = _kernel_hoist_cell_invariants(scalar_graph_body,
                                                      varying, shared)
    spec = _kernel_expand(
        scalar_graph_body, signature, nothing, mod;
        nested_specs = nested_specs, endpoint_cache = endpoint_cache,
        branch_arm_specs = branch_arm_specs, authored_declarations)
    (; spec, inferred)
end

# Each top-level lazy branch of a plate cell, keyed by the cell value it
# assigns (the last value expression assigns `__plate_value__`, as
# `_kernel_expression_result_body` and `_kernel_implicit_plate_result_body`
# name it), mapped to the graphs of its leaf arms: `(; then_arm, else_arm)`
# per branch level (`_kernel_branch_callable`). A leaf arm's graph is authored
# exactly as a cell whose whole body is that arm, so its constructed endpoints
# splice as recipes, and the native lowering can hoist the shared ones when
# the condition reads only shared values (`_plate_shared_branch`). `nothing`
# when the cell has no such branch.
function _kernel_plate_branch_arms(scalar_body, formals::Vector{Symbol},
                                   shared::Set{Symbol}, mod, scope::Set{Symbol};
                                   endpoint_cache)
    statements = scalar_body isa Expr && scalar_body.head === :block ?
        Any[s for s in scalar_body.args if !_kernel_is_line(s)] : Any[scalar_body]
    names = union(Set(formals), _kernel_plate_cell_locals(scalar_body))
    arm_scope = union(scope, names)
    table = Dict{Symbol,Any}()
    for (index, statement) in enumerate(statements)
        name, rhs = if statement isa Expr && statement.head === :(=)
            lhs = statement.args[1]
            (lhs isa Symbol ? lhs :
             lhs isa Expr && lhs.head === :(::) && lhs.args[1] isa Symbol ?
                lhs.args[1] : nothing, statement.args[2])
        elseif index == length(statements) && !(statement isa Symbol) &&
               !(statement isa Expr && statement.head === :return)
            (_KERNEL_PLATE_VALUE_PORT, statement)
        else
            (nothing, nothing)
        end
        name === nothing && continue
        arms = _kernel_plate_arm_entries(rhs, names, shared, mod, arm_scope;
                                         endpoint_cache)
        arms === nothing || (table[name] = arms)
    end
    isempty(table) ? nothing : table
end

# `bind_arguments` (a top-level branch, `_kernel_expand`) binds the computed
# arguments of a call of a region-holding child first
# (`_kernel_arm_bound_arguments`); a plate cell's arms keep their spelling.
function _kernel_plate_arm_entries(rhs, names, shared, mod, scope; endpoint_cache,
                                   bind_arguments::Bool = false)
    parts = _kernel_branch_parts(rhs)
    parts === nothing && return nothing
    _, then_side, else_side = parts
    entry(side) = _kernel_branch_parts(side) === nothing ?
        _kernel_plate_arm_spec(side, names, shared, mod, scope; endpoint_cache,
                               bind_arguments) :
        _kernel_plate_arm_entries(side, names, shared, mod, scope; endpoint_cache,
                                  bind_arguments)
    then_entry, else_entry = entry(then_side), entry(else_side)
    then_entry === nothing && else_entry === nothing && return nothing
    (; then_arm = then_entry, else_arm = else_entry)
end

# A leaf arm's graph over the cell names it reads, or `nothing` for an arm that
# is not a pure value expression: a bare name (there is nothing to lift),
# loops, closures, macro calls, or graph calls that cannot splice over ports.
# Sequential local bindings in an arm remain
# separate recipes, so a plate can share a binding without evaluating the arm
# on a lane that does not take it.
function _kernel_plate_arm_spec(side, names, shared, mod, scope; endpoint_cache,
                                bind_arguments::Bool = false)
    arm = _kernel_branch_unwrap(side)
    arm isa Symbol && return nothing
    # A plate cell's arm keeps its spelling in the cell; only its graph sees
    # each spliceable child call's computed or written arguments bound first.
    arm = _kernel_arm_bound_arguments(arm, mod; any_child = !bind_arguments)
    _kernel_plate_arm_value(arm, mod) || return nothing
    # A plate can hoist this arm as a graph of independent recipes. Apply
    # the cell rules before graph construction loses assignment order.
    if Meta.isexpr(arm, :block)
        # The arm is one statement as written, so it may write into its arrays:
        # it stays whole, for its parts would run in no fixed order.
        locals = Set{Symbol}(first(d) for d in _kernel_enclosing_declarations(arm.args, ()))
        known = union!(_symbol_set(names), locals)
        _any_of(s -> !isempty(_written_values(s, mod, known)) || _writes_somewhere(s, mod), arm.args) &&
            return nothing
        bind_arguments || _kernel_check_cell_statements(arm, names, "a plate cell branch", mod)
    end
    ports = _kernel_free_ports(arm, names)
    statements = arm isa Expr && arm.head === :block ? deepcopy(arm.args) : Any[deepcopy(arm)]
    body = Expr(:block, LineNumberNode(0, :plate_branch_arm), statements...)
    _kernel_plate_cell_spec(body, ports,
        Set(port for port in ports if !(port in shared)),
        Set(port for port in ports if port in shared), mod, scope;
        endpoint_cache).spec
end

# Marks an arm graph's construction expression inside a branch operation, so
# operation post-processing (`_kernel_source_functions`) leaves its recipe
# closures and construction groups as `_kernel_expand` emitted them.
_kernel_branch_arm_graph(@nospecialize(spec)) = spec
_kernel_is_branch_arm_graph(ex) = ex isa Expr && ex.head === :call &&
    !isempty(ex.args) && ex.args[1] == GlobalRef(@__MODULE__, :_kernel_branch_arm_graph)

function _kernel_plate_arm_value(ex, mod)
    ex isa Expr || return true
    if ex.head === :block
        statements = Any[arg for arg in ex.args if !_kernel_is_line(arg)]
        isempty(statements) && return false
        for statement in statements[1:end-1]
            statement isa Expr && statement.head === :(=) &&
                (statement.args[1] isa Symbol ||
                 statement.args[1] isa Expr && statement.args[1].head === :(::) &&
                 statement.args[1].args[1] isa Symbol) &&
                _kernel_plate_arm_value(statement.args[2], mod) || return false
        end
        return _kernel_plate_arm_value(last(statements), mod)
    end
    ex.head in (:call, :., :ref, :tuple, :vect, :hcat, :vcat, :row, :comparison,
                :&&, :||, :if, :elseif, :kw, :parameters, :(::), :..., :curly,
                :string) || return false
    if ex.head === :call
        child = _kernel_called_spec(ex, mod, Set{Symbol}(), Dict{Symbol,Any}())
        if child !== nothing
            # The arm's cell builder splices this complete positional call
            # into its graph. Preserve that graph boundary so a shared arm
            # can schedule the child's invariant recipes independently.
            arguments = ex.args[2:end]
            return _kernel_inline_signature_supported(child.call_signature) &&
                length(arguments) == length(inputs(child)) &&
                length(outputs(child)) == 1 && _all_of(arg -> arg isa Symbol, arguments)
        end
    end
    _all_of(arg -> _kernel_plate_arm_value(arg, mod), ex.args)
end

# A top-level arm with each computed argument of a call of a region-holding
# child (`_kernel_child_holds_regions`) bound to a local of its own first, as
# an author writes `t = log.(x); child(t)`. The arm's graph can then splice the
# call over names (`_kernel_plate_arm_value`), and a top-level branch is lowered
# from that graph (branch_regions.jl) instead of applying the child as a kernel
# prepared on its own. A straight-line body gives a child call's computed
# argument its own recipe the same way (`_kernel_constructed_endpoint`). A call
# in a lazy position of the arm (under `if`, `&&` or `||`) keeps its
# arguments, so the arm evaluates nothing it would not evaluate when taken.
# With `any_child`, a plate cell's arm graph binds the arguments of every
# spliceable child call this way: a written number or computed argument then
# splices like a name, so the graph exists whatever the arguments' spelling.
function _kernel_arm_bound_arguments(arm, mod; any_child::Bool = false)
    statements = arm isa Expr && arm.head === :block ? arm.args : Any[arm]
    rewritten = Any[]
    for statement in statements
        bindings = Any[]
        value = statement isa Expr && statement.head === :(=) ?
            Expr(:(=), statement.args[1],
                 _kernel_bind_child_arguments!(bindings, statement.args[2], mod, any_child)) :
            _kernel_bind_child_arguments!(bindings, statement, mod, any_child)
        append!(rewritten, bindings)
        push!(rewritten, value)
    end
    length(rewritten) == length(statements) ? arm : Expr(:block, rewritten...)
end

_kernel_bind_child_arguments!(bindings, ex, mod, any_child::Bool = false) = ex
function _kernel_bind_child_arguments!(bindings, ex::Expr, mod, any_child::Bool = false)
    ex.head in (:if, :elseif, :&&, :||, :block, :let, :->, :function, :do,
                :macrocall, :quote, :generator, :comprehension) && return ex
    call = Expr(ex.head, Any[_kernel_bind_child_arguments!(bindings, arg, mod, any_child)
                             for arg in ex.args]...)
    child = _kernel_called_spec(call, mod, Set{Symbol}(), Dict{Symbol,Any}())
    child === nothing && return call
    arguments = call.args[2:end]
    all(arg -> arg isa Symbol, arguments) && return call
    any(arg -> arg isa Expr && arg.head in (:parameters, :kw, :(...)), arguments) &&
        return call
    _kernel_inline_signature_supported(child.call_signature) &&
        length(arguments) == length(inputs(child)) && length(outputs(child)) == 1 &&
        (any_child || _kernel_child_holds_regions(child)) || return call
    for i in 2:length(call.args)
        call.args[i] isa Symbol && continue
        name = _kernel_gensym(:arm_argument)
        push!(bindings, Expr(:(=), name, call.args[i]))
        call.args[i] = name
    end
    call
end

Base.@nospecializeinfer function _kernel_authored_plate(
        @nospecialize(spec::KernelSpec), @nospecialize(atomic::Val), @nospecialize(numbers::Val = Val(())))
    A = _val_parameter(atomic)
    # A number is the same in every cell, whether the plate passes it with `Ref` or not.
    shared = union(A, _val_parameter(numbers))
    spec, checks = _shared_cell_checks(spec, shared)
    # Store the graph's operation boundary explicitly: an expanded nested
    # region can coincidentally have the same table length as its parent DAG.
    # Length equality alone does not establish one operation per recipe.
    p = _plate_cell_plan(plan(spec))
    p = _checked_cell_values(p, (canon_id(p.graph, p.have[k].id) for k in shared))
    kernel = _prepare(p, _lower_with_ops(p; inline_embedded = false)...)
    _checked_cells(_authored_plate_op(kernel, A), setdiff(eachindex(p.have), shared), checks)
end

# The chosen plan of a plate cell, with each multi-output recipe (an authored
# destructuring `(a, b, …) = f(x…)`, also inside a kernel the cell calls) split
# into one recipe computing the whole value and one element read per name.
# Every plate lowering, from the native cell loop to compiled regions and
# bound-data partitions, reads single-output scalar recipes. Planning has
# already chosen the recipe with its cost and CSE key; the split changes only
# how the chosen cell is lowered. The cell graph is copied, never `p`'s own.
function _plate_cell_plan(p::Plan)
    any(r -> length(r.outputs) > 1, p.recipes) || return p
    g = p.graph
    graph = _graph_copy(g; own_producers = true)
    recipes = Recipe[]
    for r in p.recipes
        # A region is lowered with all its results, and a pass can put one into the plan alone.
        if length(r.outputs) == 1 || _region_arms(r.op) !== nothing
            push!(recipes, r)
            continue
        end
        # The graph's recipe itself, or one that a pass put in its place in the plan alone:
        # over copies of its inputs (`_owned_inputs`), or reading the parts of it that bound
        # data alone gives (`_partial_split_recipes`, `_partial_speculate_recipes`). `root`
        # takes the inputs that it has in the plan.
        known = get(graph.recipes, r.id, nothing)
        known isa Recipe && known.outputs == r.outputs || throw(ArgumentError(
            "plate cell recipe $(r.id) is not its graph's recipe $(r.id)"))
        whole = value!(graph, gensym(:destructured_value), Any)
        root = Recipe(r.id, r.inputs, (whole,), r.op, r.cost, r.cse_key,
                      r.effectful, r.source)
        graph.recipes[r.id] = root
        for output in r.outputs
            filter!(!=(r.id), graph.producers[canon_id(graph, output.id)])
        end
        push!(get!(graph.producers, canon_id(graph, whole.id), Int[]), r.id)
        push!(recipes, root)
        for (i, output) in enumerate(r.outputs)
            source = Expr(:call, GlobalRef(@__MODULE__, :_kernel_destructure_element),
                          whole.name, i)
            push!(recipes, _add_recipe!(graph, (whole,), (output,),
                _KernelDestructureElement{i}(), 1.0, nothing, false, source))
        end
    end
    _partial_subplan(Plan(graph, p.have, p.want, p.recipes, p.producer, p.cost,
                          p.candidates), p.have, p.want, recipes)
end

# `scan(xs...; init = c0) do carry, x...  …; (new_carry, output)  end`, reading shared
# values as closures or trailing `Ref(shared)...` operands and formals
# authors a bounded SEQUENTIAL recurrence.  Unlike `plate` (a pure per-element
# broadcast map), `scan` threads a `carry` value: the do-block's FIRST formal is
# the carry (seeded by `init`, never a positional argument), the SECOND is the
# per-step element drawn from the single non-`Ref` positional `xs`, and any
# further formals are `Ref`-wrapped shared/atomic operands (broadcast-invariant,
# exactly like plate's atomic args).  The do-block returns the 2-tuple
# `(new_carry, output)`; `scan` returns the vector `[output…]`, or, with the
# literal `include_init = true`, `[init, output…]` in one buffer.  The step is an
# ordinary TWO-`want` KernelSpec (`want = (:new_carry, :output)`), run as a
# plain ordered loop.
# With `history = h0` the do-block takes one more, LAST formal: the read-only
# vector of the outputs so far (`h0` at and after the current step); `h0` is
# the op's last argument, atomic like the carry seed.
function _kernel_authored_scan_expr(rhs, mod,
                                    caller_locals = Set{Symbol}();
                                    endpoint_cache =
                                        IdDict{Any,Dict{Any,KernelSpec}}())
    rhs isa Expr && rhs.head === :do && length(rhs.args) == 2 || return nothing
    call, lambda = rhs.args
    _kernel_call_binding(mod, call, caller_locals) === scan || return nothing
    lambda isa Expr && lambda.head === :(->) && length(lambda.args) == 2 ||
        throw(ArgumentError("scan do-block requires an ordinary argument list and body"))
    formals_expr, scalar_body = lambda.args
    formals = formals_expr isa Expr && formals_expr.head === :tuple &&
              all(arg -> arg isa Symbol, formals_expr.args) ?
              Symbol[formals_expr.args...] : throw(ArgumentError(
                  "scan do-block arguments must be bare names: (carry, x, shared...)"))
    length(formals) >= 2 || throw(ArgumentError(
        "scan do-block needs at least (carry, x): the threaded carry and the per-step element"))
    length(_unique(formals)) == length(formals) || throw(ArgumentError(
        "scan do-block argument names must be unique"))

    # Split the call into positional operands, the required `init =` carry seed
    # and the optional `include_init =` literal and `history =` fill value.
    positional = Any[]
    keywords = Dict{Symbol,Any}()
    _scan_keyword!(kw) = begin
        (kw isa Expr && kw.head === :kw &&
         _symbol_in(kw.args[1], (:init, :include_init, :history))) || throw(ArgumentError(
            "scan accepts only the `init =`, `include_init =` and `history =` keywords"))
        _symbol_haskey(keywords, kw.args[1]) && throw(ArgumentError(
            "scan received the `$(kw.args[1]) =` keyword twice"))
        keywords[kw.args[1]] = kw.args[2]
    end
    for arg in call.args[2:end]
        if arg isa Expr && arg.head === :parameters
            foreach(_scan_keyword!, arg.args)
        elseif arg isa Expr && arg.head === :kw
            _scan_keyword!(arg)
        else
            push!(positional, arg)
        end
    end
    init_expr = get(keywords, :init, nothing)
    init_expr === nothing && throw(ArgumentError("scan requires an `init =` carry seed"))
    include_init = get(keywords, :include_init, false)
    include_init isa Bool || throw(ArgumentError(
        "scan's `include_init` must be the literal `true` or `false`: it " *
        "fixes the result's length (n + 1 or n) when the kernel is defined"))
    history_expr = get(keywords, :history, nothing)
    history = history_expr !== nothing
    include_init && history && throw(ArgumentError(
        "scan's `include_init = true` and `history =` cannot be combined: the " *
        "history is the result vector itself, whose entries are the step outputs"))
    if history
        length(positional) == length(formals) - 2 || throw(ArgumentError(
            "scan with `history =` received $(length(positional)) positional argument(s), " *
            "but its do-block has $(length(formals) - 2) parameter(s) between the carry " *
            "and the history (x, shared...); the history is the do-block's last argument"))
    else
        length(positional) == length(formals) - 1 || throw(ArgumentError(
            "scan received $(length(positional)) positional argument(s), but its do-block has " *
            "$(length(formals) - 1) non-carry parameter(s) (x, shared...)"))
    end

    # The scan op's outer arguments are (carry-seed, xs..., shared...); the carry
    # seed and every `Ref`-wrapped shared operand are atomic (broadcast-invariant),
    # while each bare positional is an iterated sequence advanced in lockstep.
    # Atomic indices are 1-based over the op's argument tuple, with the carry seed
    # at index 1.
    arguments = Symbol[]
    atomic = Int[]
    materialized_arguments = Tuple{Symbol,Any}[]
    _push_operand!(value, is_atomic) = begin
        name = if value isa Symbol
            value
        else
            generated = _kernel_gensym(:scan_argument)
            push!(materialized_arguments, (generated, value))
            generated
        end
        push!(arguments, name)
        is_atomic && push!(atomic, length(arguments))
        name
    end
    _is_ref(a) = a isa Expr && a.head === :call && length(a.args) == 2 &&
                 _kernel_resolve_binding(mod, a.args[1]) === Ref
    _push_operand!(init_expr, true)                     # index 1: the carry seed (atomic)
    isempty(positional) && throw(ArgumentError(
        "scan needs a sequence positional as its first argument"))
    _is_ref(positional[1]) && throw(ArgumentError(
        "scan's first positional must be a sequence to scan over, not Ref-wrapped"))
    # Leading non-Ref positionals are iterated sequences, advanced together in
    # lockstep (index 2+, non-atomic).  Once a `Ref(x)` shared operand appears the
    # remaining positionals must all be `Ref` (broadcast-invariant, atomic).  This
    # lets one step read several co-varying per-step sequences — e.g. a first-order
    # recurrence carry_i = a[i] * carry_{i-1} + b[i] over two per-step sequences.
    seen_shared = false
    for (position, operand) in enumerate(positional)
        if _is_ref(operand)
            seen_shared = true
            _push_operand!(operand.args[2], true)       # shared (atomic)
        else
            seen_shared && throw(ArgumentError(
                "scan's iterated sequences must precede its Ref(...) shared operands; " *
                "a non-Ref positional cannot follow a Ref(...) operand"))
            _push_operand!(operand, false)              # iterated sequence (non-atomic)
        end
    end
    # A caller name the step reads without passing it is a closure capture, as
    # in a plate cell: it enters whole as one more shared (atomic) operand, after
    # the explicit `Ref(...)` operands and before the history fill, so the
    # iterated sequences stay the only per-step operands.
    caller_names = _runtime_call(Set{Symbol}, caller_locals)::Set{Symbol}
    captured = filter!(
        name -> name in caller_names && !(name in formals),
        _kernel_free_ports(scalar_body, Set(caller_names)),
    )
    foreach(name -> _push_operand!(name, true), captured)
    formals = history ? Symbol[formals[1:(end - 1)]..., captured..., formals[end]] :
              Symbol[formals..., captured...]
    history && _push_operand!(history_expr, true)       # last: the history fill (atomic)

    # Build the step body's 2-want spec. Its HAVE boundary is the do-block formals
    # (carry, x, shared...) plus the captures above. Formals are unannotated, like
    # omitted `@kernel` signature types: an endpoint argument declaration that
    # receives a formal directly then supplies its port type, as it does for
    # plate formals, instead of conflicting with a placeholder `Any`.
    signature = Tuple{Symbol,Any}[(name, nothing) for name in formals]
    # The do-block ends with a 2-tuple `(new_carry, output)`.  `@kernel` return
    # values must be PORT names, so bind the two components to synthetic result
    # ports and return those, yielding a 2-`want` step spec.
    stmts = scalar_body isa Expr && scalar_body.head === :block ?
        filter(s -> !_kernel_is_line(s), scalar_body.args) : Any[scalar_body]
    isempty(stmts) && throw(ArgumentError("scan do-block body is empty"))
    result = last(stmts)
    result isa Expr && result.head === :return && (result = result.args[1])
    (result isa Expr && result.head === :tuple && length(result.args) == 2) ||
        throw(ArgumentError(
            "scan do-block must end with a 2-tuple `(new_carry, output)`"))
    carry_expr, output_expr = result.args
    step_stmts = Any[]
    append!(step_stmts, stmts[1:(end - 1)])
    push!(step_stmts, Expr(:(=), :__scan_carry__, carry_expr))
    push!(step_stmts, Expr(:(=), :__scan_output__, output_expr))
    push!(step_stmts, Expr(:return, Expr(:tuple, :__scan_carry__, :__scan_output__)))
    step_body = Expr(:block, step_stmts...)
    # The ordinary graph builder first collects every step-local port, then
    # lowers object endpoints and computed arguments at their recipe positions.
    # Rewriting the whole body first would miss assigned locals and could lift
    # arguments out of the recipe/lexical scope that defines them.
    step_spec = _kernel_expand(
        step_body, signature, nothing, mod; endpoint_cache = endpoint_cache)
    operation = Expr(:call, GlobalRef(@__MODULE__, :_kernel_authored_scan),
                     step_spec,
                     Expr(:call, GlobalRef(Base, :Val), QuoteNode(Tuple(atomic))),
                     Expr(:call, GlobalRef(Base, :Val), include_init),
                     Expr(:call, GlobalRef(Base, :Val), history))
    (; arguments, operation, inferred = nothing, atomic = Tuple(atomic),
       materialized_arguments)
end

function _kernel_authored_scan(spec::KernelSpec, ::Val{A},
                               ::Val{I} = Val(false),
                               ::Val{H} = Val(false)) where {A,I,H}
    count = length(inputs(spec))
    # The carry and the outputs so far differ between steps, although they are whole values.
    shared = Int[i for i in 2:(count - H) if i in A]
    spec, checks = _shared_cell_checks(spec, shared)
    kernel = _as_inner_program(_scan_split_shared, _prepare_step(spec, shared), A, H)
    _checked_cells(_AuthoredScanOp{typeof(kernel),A,I,H}(kernel),
                   Int[i for i in 2:count if !(i in A)], checks)
end

# The prepared scan step with each recipe that reads a step-varying value (the
# carry, a sequence element, the `history` vector) split around its maximal
# subexpressions that read only shared operands (closure captures and `Ref`
# operands), as `bound=` partial evaluation splits around bound data
# (`_partial_split_recipes`). Each such subexpression is then a recipe of its
# own whose value is the same at every step, which the native lowerings run
# once (`_authored_scan_invariant_locals`): `mu[rows]` in
# `phi * carry + mu[rows][t]`. Branch arms, short-circuit operands,
# generators and closures are not entered, and the parts apply the authored
# operations to the same operands, so values are unchanged. `kernel` itself
# when nothing splits.
#
# A step that owns a plate, a scan or an embedded kernel is not split. Scan
# lowerings embed the step's own body, so `prepare` has already lowered that
# nested region into it. Preparing the split step with one operation per recipe
# would put the region back as a call of its fallback loop, and its sources no
# longer pair with the step's recipes. The plan's operations decide this: a
# lowered step's operation table can coincide with its recipe count.
function _scan_split_shared(kernel, atomic, history::Bool)
    p = kernel.plan
    any(r -> r.op isa _LoweredOnlyOp || _embedded_kernel(r.op) !== nothing,
        p.recipes) && return kernel
    shared = Set{ValueId}(canon_id(p.graph, p.have[i].id)
                          for i in 2:(length(p.have) - history) if i in atomic)
    isempty(shared) && return kernel
    readable = _dict_from(Dict{Int,Any}, (q.id => source for (q, source) in
                                          _zip(p.recipes, kernel.lowered_recipes)))
    # Of these parts, preparation with bound data runs what reads that data alone
    # (`_partial_scan_step`), so they keep their own nested nodes.
    split = _partial_split_recipes(p, shared, Set{Int}(), readable; nested = true)
    split === p && return kernel
    _position_cell_kernel(split, readable)
end

# A dotted operator such as `.*` is broadcast *syntax*, not a bound function:
# `a .* b` lowers to `broadcast(*, a, b)` and there is no callable named `.*`.
# Splicing the bare symbol as a recipe callee errors at construction with
# `UndefVarError: .* not defined`, so such recipes must take the closure path.
function _is_broadcast_operator(sym::Symbol)
    s = String(sym)
    length(s) >= 2 && s[1] === '.' && s[2] !== '.' &&
        Base.isoperator(Symbol(s[2:end]))
end

# Hygiene qualifies the dotted spelling too. Resolve the underlying
# operator in the same module, e.g. Main.:+ for GlobalRef(Main, Symbol(".+")).
_broadcast_operator_callee(x) = nothing
_broadcast_operator_callee(x::Symbol) =
    _is_broadcast_operator(x) ? Symbol(String(x)[2:end]) : nothing
function _broadcast_operator_callee(x::GlobalRef)
    name = _broadcast_operator_callee(x.name)
    name === nothing ? nothing : GlobalRef(x.mod, name)
end

# Julia's literal-power lowering is syntactic: a bare/resolved `^` and an
# Int literal. Aliases, property-qualified calls, Bool and unsigned literals
# stay ordinary calls, even when they resolve to the same function.
_kernel_literal_power(callee, args) =
    (callee === :^ || callee isa GlobalRef && callee.name === :^) &&
    length(args) == 2 && args[2] isa Int

# A recipe that is exactly a call of one of these Base functions (or of
# `LinearAlgebra.dot`) over its ports stays a source operation rather than a
# raw identity, as these calls always have; a callee shadowed by a graph port
# keeps its port meaning.
_kernel_source_op_callee(callee::Symbol) =
    callee in (:vcat, :hcat, :cat, :vect, :eachcol, :getindex, :get, :dot)
function _kernel_source_op_callee(callee::GlobalRef)
    _kernel_source_op_function(_kernel_global_binding(callee.mod, callee.name))
end
_kernel_source_op_function(fn) = false
function _kernel_source_op_function(fn::Function)
    # A resolved call (including an imported binding or alias) names the
    # same function as its bare spelling; a caller-owned function that merely
    # has the same name is not one of them.
    _parentmodule(fn) === Base && return _kernel_source_op_callee(_nameof(fn))
    fn === dot
end
_kernel_source_op_callee(callee) = false
function _kernel_source_op_callee(callee, mod::Union{Module,Nothing})
    callee isa GlobalRef && return _kernel_source_op_callee(callee)
    mod === nothing && return _kernel_source_op_callee(callee)
    fn = _kernel_resolve_binding(mod, callee)
    fn === nothing ? _kernel_source_op_callee(callee) : _kernel_source_op_function(fn)
end

# Whether a `for` iterator is a data-length range: `a:b`, `eachindex`, `axes`,
# `range` or `OneTo` (`_kernel_native_folds` rewrites a generator fold over one
# as an explicit-accumulator loop).
_kernel_range_iterator(iter) =
    iter isa Expr && iter.head === :call && !isempty(iter.args) && (
        iter.args[1] === :(:) ||
        _symbol_in(iter.args[1], (:eachindex, :axes, :range)) ||
        (iter.args[1] isa Expr && iter.args[1].head === :. &&
         iter.args[1].args[end] isa QuoteNode &&
         _symbol_in(iter.args[1].args[end].value, (:OneTo, :eachindex, :axes, :range))))

# A generator reduction written without `init`.
struct _NoFoldInit end

# The parts `(; term, condition, variable, iterator, init)` of a generator
# reduction `sum(term for i in iter [if condition] [; init = x])`, or
# `nothing`. `init` is `_NoFoldInit()` for a fold written without one.
function _kernel_generator_fold_parts(ex)
    ex isa Expr && ex.head === :call && length(ex.args) >= 2 || return nothing
    callee = ex.args[1]
    callee === :sum || callee == GlobalRef(Base, :sum) || return nothing
    generator = nothing
    init = _NoFoldInit()
    for arg in ex.args[2:end]
        if arg isa Expr && arg.head === :parameters
            for parameter in arg.args
                if parameter === :init
                    init isa _NoFoldInit || return nothing
                    init = :init
                elseif parameter isa Expr && parameter.head === :kw &&
                       parameter.args[1] === :init
                    init isa _NoFoldInit || return nothing
                    init = parameter.args[2]
                else
                    return nothing
                end
            end
        elseif arg isa Expr && arg.head === :kw && arg.args[1] === :init
            init isa _NoFoldInit || return nothing
            init = arg.args[2]
        elseif arg isa Expr && arg.head === :generator && generator === nothing
            generator = arg
        else
            return nothing
        end
    end
    # A literal `init = nothing` keeps Base's call, as it always has.
    (generator === nothing || init === nothing) && return nothing
    length(generator.args) == 2 || return nothing
    term, clause = generator.args
    condition = nothing
    if clause isa Expr && clause.head === :filter
        length(clause.args) == 2 || return nothing
        condition, clause = clause.args
    end
    clause isa Expr && clause.head === :(=) && length(clause.args) == 2 &&
        clause.args[1] isa Symbol || return nothing
    (; term, condition, variable = clause.args[1], iterator = clause.args[2], init)
end

# The `init` form only, for the readers that decompose a fold around its seed
# (`_kernel_reduction_callable`, a cell's footprint walk).
function _kernel_generator_sum_parts(ex)
    parts = _kernel_generator_fold_parts(ex)
    parts === nothing || parts.init isa _NoFoldInit ? nothing : parts
end

# The NATIVE body of authored source (a recipe, a plate cell, a scan step, a
# `@traceable` method) with each generator fold over a data-length iterator,
# `sum(term for i in iter [if condition] [; init = x])` with `iter` matching
# `_kernel_native_range_iterator` (`_kernel_range_iterator`, or the same call
# with a resolved head), spelled as its explicit-accumulator loop.  With `init`:
#
#     let it = iter, acc = x
#         for i in it
#             [if condition] acc = add_sum(acc, term) [end]
#         end
#         acc
#     end
#
# That is Base's evaluation of the fold — `sum` with `init` is the left fold
# `foldl(add_sum, …; init)` on Julia 1.10 through 1.13, evaluating the
# iterator, then `init`, then per element the condition and the term — so the
# value is Base's, bitwise. Without `init` the loop starts unseeded. The first
# accepted element goes through `Base.reduce_first`, including widening small
# integers, and only subsequent ones through `add_sum`. This writes a nested
# term only once, even when the first accepted index depends on a filter.
#
# The loops exist for two reasons.  Julia 1.10's inference: a Base fold
# inferred while inferring another fold's term (a nested sum, or a sum inside a
# helper that term calls) re-enters `mapfoldl` with a larger signature, and
# inference widens that frame to `Any`.  Every element then dispatches
# dynamically and boxes (a 4 × 4 nested sum: 10 allocations per call), though
# Julia 1.12 infers the same nest concretely.  The loop has no such
# frame, so a fold the rewrite reaches never re-enters `mapfoldl`, and a nest
# keeps at most one Base fold. The loop needs no generator closure. Generated
# kernels can also represent a remaining read-only generator as a source
# record (`_constructor_generator`).
#
# The rewrite keeps to terms and conditions that are plain expressions.  One
# that assigns, declares, returns, jumps, loops, or holds a macro call keeps
# Base's `sum`: a `return` or `break` there belongs to the generator's closure,
# and in the loop it would leave the enclosing method or loop.  So does a fold
# whose `sum` is not Base's (a local, a port, or a module binding of that
# name), a generator with several `for` clauses, and a fold over any other
# iterator: a tuple's fold is Base's unrolled one, which a loop over a
# heterogeneous tuple is not.
function _kernel_native_body(ex, mod, names)
    ex = _kernel_expand_dots(ex, mod)
    shadowed = _local_symbols!(Set{Symbol}(names), ex)
    _kernel_native_broadcasts(_kernel_native_calls(
        _kernel_native_folds(ex, mod, shadowed), mod, shadowed))
end

# Base's `@.` is a purely syntactic rewrite. It is expanded before the passes
# read the body's calls, so that `@. y * log(p)` is the same kernel as
# `y .* log.(p)`. A dotted assignment stays as written.
function _kernel_expand_dots(ex, mod)
    ex isa Expr || return ex
    ex.head in (:quote, :inert, :meta) && return ex
    if ex.head === :macrocall
        mod isa Module || return ex
        args = Any[a for a in ex.args if !(a isa LineNumberNode)]
        length(args) == 2 && !(args[2] isa Expr && _kernel_assignment_head(args[2].head)) ||
            return ex
        expanded = _lane_expand_dot(Expr(:macrocall, args...), mod)
        return expanded === nothing ? ex : _kernel_expand_dots(expanded, mod)
    end
    args = Any[_kernel_expand_dots(a, mod) for a in ex.args]
    _all_of(i -> args[i] === ex.args[i], eachindex(args)) ? ex : Expr(ex.head, args...)
end

# Julia's untyped vector and concatenation literals as ordinary Base calls.
# This is a shallow syntax conversion: callers retain their own scope walk.
# In particular, a vector of arrays keeps its entries; it is not a vcat.
function _array_literal_call(ex::Expr)
    args = ex.args
    ex.head === :vect && return Expr(:call, GlobalRef(Base, :vect), args...)
    if ex.head === :hcat
        return Expr(:call, GlobalRef(Base, :hcat), args...)
    elseif ex.head === :vcat
        any(arg -> arg isa Expr && arg.head === :row, args) ||
            return Expr(:call, GlobalRef(Base, :vcat), args...)
        # `[a b; c d]` is `hvcat((2, 2), a, b, c, d)`: one count per block row.
        rows = Int[arg isa Expr && arg.head === :row ? length(arg.args) : 1
                   for arg in args]
        operands = Any[]
        for arg in args
            arg isa Expr && arg.head === :row ? append!(operands, arg.args) :
                push!(operands, arg)
        end
        # A splatted block has no static row count; keep Julia's lowering.
        any(arg -> arg isa Expr && arg.head === :..., operands) &&
            return ex
        return Expr(:call, GlobalRef(Base, :hvcat),
                    Expr(:tuple, rows...), operands...)
    end
    return ex
end

# The NATIVE body's resolved calls: Base's `exp` selects the owned matrix
# primitive for Matrix{Float64}, preserving Base for all other inputs. Base's
# concatenations are lowered in the same binding-aware walk:
# a call of Base's `hcat`, `vcat` or `hvcat`
# by any resolved spelling (bare, qualified, imported, aliased or a
# `GlobalRef`), and the bracket syntax Julia lowers to them (`[a b]`,
# `[a; b]`, `[a b; c d]`), call the per-operand companions in core.jl
# (`_native_hcat`, `_native_vcat`, `_native_hvcat`).  They return Base's
# result and send every operand combination they do not specialize back to
# Base. They copy dense columns in blocks and keep scalar and mixed literals
# off the generic methods SparseArrays substitutes for Base's (core.jl).
# Base's `*` likewise calls `_native_mul`, which
# computes a matrix product BLAS cannot take with a typed loop instead of
# LinearAlgebra's generic `mul!` (core.jl). LogExpFunctions' `softmax` calls
# a dense column companion that retains other arrays and dimensions through
# the original function, with its keyword arguments. A
# callee that a port or local shadows keeps its own meaning, as does a
# function that merely shares the name; bracket syntax always means Base's
# functions, as in Julia.
function _kernel_native_calls(ex, mod, shadowed::Set{Symbol})
    ex isa Expr || return ex
    ex.head in (:quote, :inert, :meta, :macrocall) && return ex
    ex.head in (:hcat, :vcat) && (ex = _array_literal_call(ex))
    args = Any[_kernel_native_calls(arg, mod, shadowed) for arg in ex.args]
    if ex.head === :call && !isempty(args)
        callee = ex.args[1]
        folded = _native_wide_fold(callee, args, mod, shadowed)
        folded === nothing || return folded
        replacement = _native_callee_shadowed(callee, shadowed) ? nothing :
            _native_callee_replacement(callee, mod)
        has_keywords = any(arg -> arg isa Expr && arg.head === :parameters, args)
        has_keywords && replacement !== :_native_softmax && (replacement = nothing)
        if replacement !== nothing
            target = replacement isa Symbol ? GlobalRef(@__MODULE__, replacement) : replacement
            return Expr(:call, target, args[2:end]...)
        end
    end
    Expr(ex.head, args...)
end

# A call of one of Base's folded operators (`a + b + c + …` is one call of
# `+`) with more operands than `_NATIVE_FOLD_OPERANDS`, as the left-nested
# binary calls it computes. Base's method for three or more operands is
# `afoldl(op, op(op(a, b), c), rest...)`, which applies `op` pairwise from the
# left (operators.jl), so each binary call here is one that call makes, in
# its order, and the value and its derivative are the same. Base specializes
# `afoldl` on at most 34 arguments (its method table's `max_args`): from 36
# operands it is inferred over a tuple of unknown length, which may throw and
# may not terminate, so a plate cell that computes it hoists nothing past it
# and runs no vector loop, and every call is a dynamic call with a heap tuple.
# A regression with 35 predictors written out took 29 µs at 46 rows where 34
# took 0.3 µs (todo 0qr5dgw). The split starts below that limit, so it does
# not rest on Base's exact count. A splatted operand or a keyword keeps the
# call.
const _NATIVE_FOLD_OPERANDS = 32
const _NATIVE_FOLDED_OPERATORS = (:+, :*, :&, :|, :xor, :min, :max)
function _native_wide_fold(callee, args, mod, shadowed)
    length(args) - 1 > _NATIVE_FOLD_OPERANDS || return nothing
    any(arg -> Meta.isexpr(arg, (:..., :parameters, :kw)), args) && return nothing
    _native_callee_shadowed(callee, shadowed) && return nothing
    fn = callee isa GlobalRef ? _kernel_global_binding(callee.mod, callee.name) :
        mod isa Module ? _kernel_resolve_binding(mod, callee) : nothing
    fn === nothing && return nothing
    name = findfirst(op -> fn === getglobal(Base, op), _NATIVE_FOLDED_OPERATORS)
    name === nothing && return nothing
    op = GlobalRef(Base, _NATIVE_FOLDED_OPERATORS[name])
    foldl((left, right) -> Expr(:call, op, left, right), args[4:end];
          init = Expr(:call, op, args[2], args[3]))
end

_native_callee_shadowed(callee, shadowed) = false
_native_callee_shadowed(callee::Symbol, shadowed) = _any_of(s -> s === callee, shadowed)
_native_callee_shadowed(callee::Expr, shadowed) =
    callee.head === :. && !isempty(callee.args) &&
    _native_callee_shadowed(callee.args[1], shadowed)

_native_function_replacement(fn) =
    fn === Base.hcat ? :_native_hcat :
    fn === Base.vcat ? :_native_vcat :
    fn === Base.hvcat ? :_native_hvcat :
    fn === Base.exp ? :_native_exp :
    fn === LogExpFunctions.softmax ? :_native_softmax :
    fn === Base.:* ? :_native_mul : nothing
function _native_callee_replacement(callee, mod)
    if callee isa GlobalRef
        return _runtime_call(_native_function_replacement,
                             _kernel_global_binding(callee.mod, callee.name))
    end
    # Only a resolved binding is rewritten: a module that does not bind the
    # name, or source lowered without a module, keeps the call as written.
    mod isa Module || return nothing
    fn = _kernel_resolve_binding(mod, callee)
    fn === nothing ? nothing : _runtime_call(_native_function_replacement, fn)
end

# Whether `head` assigns: `=` and every updating form such as `+=` or `.=`.
function _kernel_assignment_head(head)
    head === :(=) && return true
    head isa Symbol || return false
    spelling = String(head)
    endswith(spelling, "=") || return false
    !(spelling in ("==", "!=", "<=", ">=", "=>"))
end

# `opaque`: the heads whose expressions stay as written.
function _kernel_native_broadcasts(ex; in_dotted::Bool = false,
                                   opaque = (:quote, :inert, :meta, :macrocall))
    ex isa Expr || return ex
    ex.head in opaque && return ex
    # Julia owns destination/alias handling for dotted assignments. Leave
    # their entire fused RHS intact, including compound forms such as .+=.
    startswith(String(ex.head), ".") &&
        _kernel_assignment_head(ex.head) && return ex
    callee = ex.head === :call && !isempty(ex.args) ?
        _broadcast_operator_callee(ex.args[1]) : nothing
    if callee !== nothing
        arguments = ex.args[2:end]
    elseif ex.head === :. && length(ex.args) == 2 &&
           ex.args[2] isa Expr && ex.args[2].head === :tuple
        callee = ex.args[1]
        arguments = (ex.args[2]::Expr).args
    elseif ex.head in (Symbol(".&&"), Symbol(".||"))
        callee = GlobalRef(Base, ex.head === Symbol(".&&") ? :andand : :oror)
        arguments = ex.args
    else
        # A code generator can put a dotted call into a broadcast that is written
        # already (`Emission.written_comparisons`). It is part of that one.
        in_dotted = ex.head === :call && !isempty(ex.args) &&
            ex.args[1] == GlobalRef(@__MODULE__, :_native_broadcasted)
        return Expr(ex.head, Any[_kernel_native_broadcasts(arg; in_dotted, opaque) for arg in ex.args]...)
    end
    any(arg -> arg isa Expr && arg.head === :parameters, arguments) && return ex
    if _kernel_literal_power(callee, arguments)
        arguments = Any[callee, arguments[1],
            Expr(:call, GlobalRef(Base, :Val), arguments[2])]
        callee = GlobalRef(Base, :literal_pow)
    end
    # Match Julia's fusion boundary: a non-dotted parent materializes its
    # dotted children; only a directly nested dotted call stays lazy.
    lazy = Expr(:call, GlobalRef(@__MODULE__, :_native_broadcasted), callee,
                (_kernel_native_broadcasts(arg; in_dotted = true, opaque)
                 for arg in arguments)...)
    in_dotted && return lazy
    Expr(:call, GlobalRef(@__MODULE__, :_native_broadcast_materialize), lazy)
end

function _kernel_native_folds(ex, mod, shadowed::Set{Symbol})
    mod isa Module || return ex
    :sum in shadowed && return ex
    _kernel_name_value(mod, :sum, Base.sum) === Base.sum || return ex
    _kernel_native_folds_walk(ex)
end

# A data-length iterator of the native fold rewrite: `_kernel_range_iterator`'s
# syntax, or the same call with a resolved head, a `GlobalRef` whose binding is
# Base's `:`, `eachindex`, `axes`, `range` or `OneTo`.  `@rkppl` lowering
# resolves every call head in the model module, so its `1:P` arrives as
# `GlobalRef(<model module>, :(:))(1, P)`; reading that binding keeps the
# rewrite, and its loop, for generated model bodies too.  Any other binding of
# those names keeps its own call.
_kernel_native_range_iterator(iter) = _kernel_range_iterator(iter) ||
    (iter isa Expr && iter.head === :call && !isempty(iter.args) &&
     _kernel_base_range_head(iter.args[1]))
_kernel_base_range_head(head) = false
function _kernel_base_range_head(head::GlobalRef)
    isdefined(head.mod, head.name) || return false
    f = getglobal(head.mod, head.name)
    any(g -> f === g, (Base.:(:), Base.eachindex, Base.axes, Base.range, Base.OneTo))
end

# Julia lowers a generator of its own variable with `identity`. For every
# other term it uses an anonymous function, which has no empty reduction.
# Ask Base about that case with a stand-in for the function. No term is
# called and a filtered iterator is never traversed a second time.
struct _NativeEmptySumTerm end
@inline _native_sum_add(::_NoFoldInit, x) = Base.reduce_first(Base.add_sum, x)
@inline _native_sum_add(acc, x) = Base.add_sum(acc, x)
@inline _native_sum_value(acc, mapper, it) = acc
@inline _native_sum_value(::_NoFoldInit, mapper, it) =
    Base.mapreduce_empty_iter(mapper, Base.add_sum, it, Base.IteratorEltype(it))

function _kernel_native_folds_walk(ex)
    ex isa Expr || return ex
    ex.head in (:quote, :inert, :meta, :macrocall) && return ex
    parts = _kernel_generator_fold_parts(ex)
    parts !== nothing && _kernel_native_fold_eligible(parts) &&
        return _kernel_native_fold_loop(parts, _kernel_native_folds_walk)
    Expr(ex.head, (_kernel_native_folds_walk(arg) for arg in ex.args)...)
end

# Whether the rewrite takes a generator fold's `parts`: a data-length iterator,
# a plain term and a plain condition.
_kernel_native_fold_eligible(parts) =
    _kernel_native_range_iterator(parts.iterator) &&
    !_kernel_fold_term_escapes(parts.term) &&
    (parts.condition === nothing || !_kernel_fold_term_escapes(parts.condition))

# The explicit-accumulator loop of a generator fold's `parts` (above), each of
# its parts spelled by `walk`. `prepare_nonallocating` lowers the same loop
# when it meets the fold in a comprehension's entry (`_traced_update_expr`).
function _kernel_native_fold_loop(parts, walk)
    iterator = _kernel_gensym(:native_sum_iterator)
    accumulator = _kernel_gensym(:native_sum)
    if parts.init isa _NoFoldInit
        init = Expr(:call, GlobalRef(@__MODULE__, :_NoFoldInit))
        add = GlobalRef(@__MODULE__, :_native_sum_add)
        mapper = parts.term === parts.variable ? GlobalRef(Base, :identity) :
            Expr(:call, GlobalRef(@__MODULE__, :_NativeEmptySumTerm))
        result = Expr(:call, GlobalRef(@__MODULE__, :_native_sum_value),
                      accumulator, mapper, iterator)
    else
        init = walk(parts.init)
        add = GlobalRef(Base, :add_sum)
        result = accumulator
    end
    update = Expr(:(=), accumulator, Expr(:call, add, accumulator, walk(parts.term)))
    parts.condition === nothing ||
        (update = Expr(:if, walk(parts.condition), update))
    Expr(:let,
        Expr(:block,
             Expr(:(=), iterator, walk(parts.iterator)),
             Expr(:(=), accumulator, init)),
        Expr(:block,
             Expr(:for, Expr(:(=), parts.variable, iterator), Expr(:block, update)),
             result))
end

# Whether a fold's term (or condition) is anything but a plain expression: an
# assignment or declaration (scoping the rewrite does not reason about),
# `return`/`break`/`continue`/a label (they belong to the generator's closure),
# a loop, a `let` other than a plain binding list (`_kernel_fold_plain_let`),
# `try`, or a macro call (opaque syntax).  A nested generator's
# `for` clauses bind its own variables and are not assignments; their
# iterators and the generator's term are checked.
const _KERNEL_JULIA_SCOPE_HEADS = (:return, :break, :continue, :local, :global, :const,
    :for, :while, :try, :macrocall, :function, :symboliclabel, :symbolicgoto)
function _kernel_fold_term_escapes(ex)
    ex isa Expr || return false
    ex.head in (:quote, :inert, :meta) && return false
    ex.head === :let && return !_kernel_fold_plain_let(ex)
    ex.head in _KERNEL_JULIA_SCOPE_HEADS && return true
    _kernel_assignment_head(ex.head) && return true
    if ex.head === :kw && length(ex.args) == 2
        return _kernel_fold_term_escapes(ex.args[2])
    elseif ex.head === :generator || ex.head === :filter
        return _any_of(ex.args) do arg
            arg isa Expr && arg.head === :(=) && length(arg.args) == 2 ?
                _kernel_fold_term_escapes(arg.args[2]) : _kernel_fold_term_escapes(arg)
        end
    end
    _any_of(_kernel_fold_term_escapes, ex.args)
end

# A `let` whose header only binds names to plain values and whose body is a
# plain expression (`let a = m[s], b = log(a); b - a end`, the form a
# constructed endpoint takes when inlined in a generator term) is itself a
# plain expression: its bindings are new locals in the loop body exactly as
# in the generator's closure.
function _kernel_fold_plain_let(ex::Expr)
    length(ex.args) == 2 || return false
    bindings = ex.args[1]
    list = Meta.isexpr(bindings, :block) ? bindings.args : Any[bindings]
    _all_of(binding -> Meta.isexpr(binding, :(=)) && length(binding.args) == 2 &&
                   binding.args[1] isa Symbol &&
                   !_kernel_fold_term_escapes(binding.args[2]), list) &&
        !_kernel_fold_term_escapes(ex.args[2])
end

# `begin`/`end` inside an index denote the indexed array's first/last index;
# Julia resolves them while lowering `a[...]`. Once a rewrite turns the
# indexing into a call (RKPPL's gathers) they would be free variables, so resolve them
# against the array first, as Julia does: in position `k` of `n` indices,
# `end` becomes `lastindex(a, k)` (`lastindex(a)` for a single index) and
# `begin` `firstindex`. A nested `b[...]` resolves its own endpoints.
function _kernel_ref_endpoints(ex, array, k::Int, n::Int)
    if ex === :end || ex === :begin
        f = GlobalRef(Base, ex === :end ? :lastindex : :firstindex)
        return n == 1 ? Expr(:call, f, array) : Expr(:call, f, array, k)
    end
    ex isa Expr || return ex
    ex.head in (:ref, :quote, :inert) && return ex
    Expr(ex.head, (_kernel_ref_endpoints(arg, array, k, n) for arg in ex.args)...)
end

_kernel_ref_has_endpoint(ex) = ex === :end || ex === :begin ||
    (ex isa Expr && !(ex.head in (:ref, :quote, :inert)) &&
     any(_kernel_ref_has_endpoint, ex.args))

function _kernel_ref_indices(array, indices)
    n = length(indices)
    Any[_kernel_ref_endpoints(index, array, k, n) for (k, index) in enumerate(indices)]
end

"""
    @traceable f(args...) = body
    @traceable function f(args...) ... end

Define an ordinary method of `f` whose generator folds over a data-length
iterator, `sum(term for i in iter [if condition])` with or without `init = x`
and with `iter` an `eachindex`, `axes`, `range` or `a:b` call, run as their
explicit-accumulator loop: Base's value, bitwise (and Base's answer for no
elements), without the `Any` that Julia 1.10 infers for a
nested Base fold (the compiler page, "Lowering and emitted ABI"). The method's
source is recorded for source-reading compilers ([`jax_source`](@ref)), and an
`on_error = :ignore` preparation calls its throw-stripped twin.

A call of a kernel-object endpoint (`normal(m, s).logpdf(x)`, or
`standard_normal.logpdf(z)` for an object without owner ports) and a call of a
kernel the module binds are lowered where they are written, as in a lazy arm
or a loop of an `@kernel` body: the endpoint's recipes run at that position
each time the method reaches it, natively and in the recorded source. The
object or kernel is the one the module binds when the method is defined, and
the owner and endpoint argument counts are checked then. A name the method
binds (an argument, a local, a loop variable or a closure parameter) keeps its
own meaning. Each argument value must have its endpoint port's declared type.

Supported: positional arguments with optional defaults, a trailing Vararg
argument (`args...`, `args::T...`, `args::Vararg{T,N}`, whose name the
recorded source reads as the tuple of the trailing arguments, as the method
does), `where` clauses, and a return-type annotation.  A docstring before `@traceable` documents the
method, as it does a plain definition.  An `@inline` or `@noinline` on the
definition, written before or after `@traceable`, gives the method that hint
as it does a plain definition; the recorded source is the same without it.
A `@traceable` method of a function
from Base, Core or ReactiveKernels is rejected, as is a `return` inside a loop.
Body-level early returns are recorded as lazy
conditional expressions; the ordinary method keeps its authored control flow.
Keyword arguments keep Julia's defaults, required arguments and type checks.
"""
macro traceable(def)
    _traceable_definition(def, __module__)
end

const _TRACEABLE_HINTS = (
    (Symbol("@inline"), :inline), (:(Base.var"@inline"), :inline),
    (GlobalRef(Base, Symbol("@inline")), :inline),
    (Symbol("@noinline"), :noinline), (:(Base.var"@noinline"), :noinline),
    (GlobalRef(Base, Symbol("@noinline")), :noinline))

# `@traceable @inline f(args...) = body`: the hint of a leading `@inline` or
# `@noinline` goes into the method's body, where Julia's own macro writes it,
# so either order of the two macros defines the same method.
function _traceable_hinted_definition(def)
    hints = Symbol[]
    inner = def
    while inner isa Expr && inner.head === :macrocall
        # `inner` is reassigned, so a closure that read it would box it and
        # leave `inner.head` below untyped.
        name = inner.args[1]
        position = findfirst(hint -> (_untyped(first(hint)) == name)::Bool, _TRACEABLE_HINTS)
        position === nothing && break
        pushfirst!(hints, last(_TRACEABLE_HINTS[position]))
        inner = inner.args[end]
    end
    isempty(hints) && return def
    inner isa Expr && inner.head in (:(=), :function) && length(inner.args) == 2 || return def
    body = inner.args[2]
    statements = body isa Expr && body.head === :block ? body.args : Any[body]
    Expr(inner.head, inner.args[1],
         Expr(:block, (Expr(:meta, hint) for hint in hints)..., statements...))
end

# The body a source reader translates: the method's value. A compiler hint
# (`Expr(:meta, :inline)`) is the native method's and states no value.
_traceable_without_hints(body) = body isa Expr && body.head === :block ?
    Expr(:block, (arg for arg in body.args if !(arg isa Expr && arg.head === :meta))...) : body

function _traceable_definition(def, mod::Module)
    usage = "`@traceable f(args...) = body` or `@traceable function f(args...) ... end`"
    def = _traceable_hinted_definition(def)
    def isa Expr && def.head in (:(=), :function) && length(def.args) == 2 ||
        throw(ArgumentError("@traceable expects a method definition, $usage; got `$(_text_of(def))`."))
    signature, body = def.args
    wheres = Any[]
    while signature isa Expr && signature.head === :where
        push!(wheres, signature.args[2:end])
        signature = signature.args[1]
    end
    result = nothing
    signature isa Expr && signature.head === :(::) && length(signature.args) == 2 &&
        ((signature, result) = signature.args)
    signature isa Expr && signature.head === :call && !isempty(signature.args) ||
        throw(ArgumentError("@traceable expects a method definition, $usage; got `$(_text_of(def))`."))
    callee = signature.args[1]
    callee isa Symbol || (callee isa Expr && callee.head === :.) || throw(ArgumentError(
        "@traceable defines a method of a named function; got the callee `$(_text_of(callee))`."))
    if callee isa Symbol && isdefined(mod, callee) && getglobal(mod, callee) isa Function
        owner = parentmodule(getglobal(mod, callee))
        _module_root(owner) in (Base, Core, @__MODULE__) && throw(ArgumentError(
            "@traceable cannot add a method to `$(callee)`, which $(owner) owns; " *
            "define a helper function of your own."))
    end
    formals = signature.args[2:end]
    names = Set{Symbol}()
    for formal in formals
        if formal isa Expr && formal.head === :parameters
            for keyword in formal.args
                keyword isa Expr && keyword.head === :kw && (keyword = keyword.args[1])
                _lhs_symbols!(names, keyword)
            end
            continue
        end
        formal isa Expr && formal.head === :kw && (formal = formal.args[1])
        formal isa Expr && formal.head === :... && (formal = formal.args[1])
        _lhs_symbols!(names, formal)
    end
    for layer in wheres, parameter in layer
        parameter isa Expr && parameter.head in (:<:, :>:) && (parameter = parameter.args[1])
        parameter isa Symbol && push!(names, parameter)
    end
    body = _traceable_graph_calls(body, mod, names)
    sourcebody = _traceable_tail_body(_traceable_without_hints(body), signature)
    native = Expr(def.head, def.args[1], _kernel_native_body(body, mod, names))
    ignored = _kernel_ignored_traceable_methods(callee, formals, wheres, result, body, mod, names)
    source = _traceable_source_method(callee, formals, wheres, sourcebody, mod)
    form = _traceable_form_method(callee, formals, wheres, sourcebody, mod, source)
    result === nothing || _any_of(a -> Meta.isexpr(a, :parameters), formals) ||
        append!(source, _traceable_source_method(callee, formals, wheres, result, mod; registry = :_traceable_result))
    # The records do not say that a call converts its result to a declared type.
    result === nothing && append!(source, _traceable_default_methods(callee, formals, wheres, sourcebody, mod))
    esc(Expr(:block, _documentable(native), ignored..., source..., form..., callee))
end

# The graph calls of a `@traceable` body, lowered where they are written: a
# constructed kernel-object endpoint (`normal(m, s).logpdf(x)`), an endpoint
# of an object without owner ports (`standard_normal.logpdf(z)`) and a call of
# a `KernelSpec` the module binds. A method has no recipe position to splice a
# graph into, so every position is lowered as a lazy arm or a closure of an
# `@kernel` body is (`_kernel_constructed_endpoint` with `straight = false`):
# the endpoint's planned recipes become source at the call, which Julia
# evaluates each time it reaches that position, and the same source is what
# the method records for source readers. Without this the method ran Julia's
# own `normal(m, s)`, which binds kernel-valued ports and rejects numbers.
#
# A method has no caller ports, so the walk takes none and records no port
# types. `names` are the method's formals and `where` parameters. A callee one
# of them or a name the body assigns shadows keeps its own meaning, as for the
# native rewrites (`_kernel_native_body`), and so does one an inner loop,
# closure or `let` binds; the first set is not flow-sensitive. An argument is
# read in place whatever it names (a formal, a local or a module binding), as
# in any method: every symbol of the body is a readable name.
function _traceable_graph_calls(body, mod, names)
    body isa Expr || return body
    rewritten, _ = _kernel_constructed_endpoint(
        body, mod, Set{Symbol}(), Dict{Symbol,Any}(), nothing;
        context = "inside @traceable", straight = false,
        scoped = _local_symbols!(Set{Symbol}(names), body),
        cell_locals = all_symbols!(Set{Symbol}(), body))
    rewritten
end

# The authored method, marked for a preceding docstring to document it.
_documentable(def) = Expr(:macrocall, GlobalRef(Core, Symbol("@__doc__")), nothing, def)

"""
    @_record_source f(args...) = body
    @_record_source function f(args...) ... end
    @_record_source @inline f(args...) = body

Define the method as written and record its source for source-reading
compilers (`jax_source`), as [`@traceable`](@ref) records it, without
`@traceable`'s fold rewrite or throw-stripped twin: execution stays exactly
the method's, including a leading `@inline`.
"""
macro _record_source(def)
    method = _record_source_method(def)
    method isa Expr && method.head in (:(=), :function) && length(method.args) == 2 ||
        throw(ArgumentError("@_record_source expects a method definition; got `$(def)`."))
    signature = method.args[1]
    wheres = Any[]
    while signature isa Expr && signature.head === :where
        push!(wheres, signature.args[2:end])
        signature = signature.args[1]
    end
    signature isa Expr && signature.head === :(::) && (signature = signature.args[1])
    signature isa Expr && signature.head === :call ||
        throw(ArgumentError("@_record_source expects a method definition; got `$(def)`."))
    body = _traceable_tail_body(method.args[2], signature)
    source = _traceable_source_method(signature.args[1], signature.args[2:end], wheres, body,
                                      __module__)
    form = _traceable_form_method(signature.args[1], signature.args[2:end], wheres, body, __module__, source)
    esc(Expr(:block, _documentable(def), source..., form..., signature.args[1]))
end

# The method definition under a leading `@inline` (`Base.@inline` included),
# which the defined method keeps; the recorded source is the method's.
function _record_source_method(def)
    while def isa Expr && def.head === :macrocall &&
            def.args[1] in (Symbol("@inline"), :(Base.var"@inline"), GlobalRef(Base, Symbol("@inline")))
        def = def.args[end]
    end
    def
end

"""
    _traceable_source(::Type{typeof(f)}, argument_types...) -> (names, body, module, signature, statics, vararg) or nothing

The authored source of the `@traceable` method of `f` that arguments of
`argument_types` call: its formal names, its body, the module the body's
globals resolve in, the method's signature type, its `where` parameters as
those types bind them (a named tuple; `nothing` for one they leave unbound),
for a body that reads one (`exp(k * x)` of a `::Val{k}`), and whether its last
formal is a Vararg one (`args...`, `args::Vararg{T,N}`), whose name the body
reads as the tuple of the trailing arguments ([`_traceable_arguments`](@ref)).
Source-reading compilers (`jax_source`) translate the helper from it. A more
specific plain method of `f` is the one native execution calls; comparing its
`which(...).sig` with the signature tells the two apart. `nothing` for a
function without a `@traceable` method.
"""
_traceable_source(@nospecialize(args...)) = nothing

# Separate from positional source: source readers that do not bind keywords
# continue to execute the ordinary Julia call instead of reading free locals.
_traceable_keyword_source(@nospecialize(args...)) = nothing

# The records of a method with default arguments and no keywords, separate for the same
# reason: `prepare_nonallocating` reads them, and other source readers go on with the
# method Julia compiled.
_traceable_default_source(@nospecialize(args...)) = nothing

# `_traceable_form(::Type{typeof(f)}, ::Val{key}) -> (parameters, body, module, captures)`:
# a definition of `f` as written, one method for each whose signature
# `_traceable_source` does not describe: with a default, a keyword or an argument
# that is taken apart. No translator reads it. `_owned_inputs` does, to see which
# arguments the definition writes into. `captures` are the variables of the `let` it
# stands in, as a named tuple, for which the module may have another value or none. A
# record that a package writes itself, for `Val{:writes}`, can leave them out.
function _traceable_form end
function _traceable_form_method(callee, formals, wheres, body, mod, source)
    isempty(source) || _any_of(a -> Meta.isexpr(a, :parameters), formals) || return Any[]
    signature = Expr(:call, GlobalRef(@__MODULE__, :_traceable_form),
        Expr(:(::), Expr(:curly, :Type, Expr(:call, GlobalRef(Core, :typeof), callee))),
        Expr(:(::), Expr(:curly, GlobalRef(Base, :Val), hash(string(mod, formals, wheres)))))
    Any[Expr(:(=), signature, Expr(:tuple, QuoteNode(Tuple(formals)), QuoteNode(body), mod, _traceable_captures(formals, wheres, body, mod)))]
end
# The names of a definition that are variables around it, with their values. Only lowering
# can tell which ones are (`:islocal`). One without a value yet is left out. An
# all-underscore name cannot be read, nor can `.+`, which is no name, unlike `..`. A
# `where` parameter hides the variable of its name.
function _traceable_captures(formals, wheres, body, mod)
    names = _nonalloc_mentions!(Set{Symbol}(), body)
    _each(formal -> _nonalloc_mentions!(names, formal), formals)
    # The code of a macro may have names that its call does not show. A macro that fails
    # does so in the definition itself, where Julia reports it.
    for part in (body, formals...)
        _has_macrocall(part) || continue
        _nonalloc_mentions!(names, try macroexpand(mod, part) catch; nothing end)
    end
    for layer in wheres, arg in layer
        delete!(names, Meta.isexpr(arg, (:<:, :>:)) ? arg.args[1] : Meta.isexpr(arg, :comparison) ? arg.args[3] : arg)
    end
    dotted(name) = name != ".." && startswith(name, '.') && Base.isoperator(Symbol(chop(name; head = 1, tail = 0)))
    filter!(name -> !all(==('_'), string(name)) && !dotted(string(name)), names)
    held = Any[Expr(:if, Expr(:islocal, name),
                    Expr(:if, Expr(:isdefined, name), Expr(:tuple, QuoteNode(name), name), nothing), nothing)
               for name in sort!(collect(names))]
    Expr(:call, GlobalRef(@__MODULE__, :_captured_values), Expr(:tuple, held...))
end
function _captured_values(@nospecialize(held::Tuple))
    found = Any[pair for pair in held if pair !== nothing]
    NamedTuple{Tuple(Symbol[first(pair) for pair in found])}(Tuple(Any[last(pair) for pair in found]))
end

# The declared type of a method's result, `f(x)::Float64 = …`, as a record of the same
# kind with the type in place of the body. A method without one has no record.
_traceable_result(@nospecialize(args...)) = nothing

# Every record of `f` in one of these registries, with the world that it is from. Only what
# does not depend on the types of the arguments is meant to be read (the names, the body,
# the module, the signature), so each method is called with `Union{}` for every type that
# it matches.
function _recorded_sources(@nospecialize(f), registry)
    records = @NamedTuple{source::Tuple, world::UInt}[]
    for m in methods(registry, Tuple{Type{typeof(f)},Vararg{Any}})
        signature = Base.unwrap_unionall(m.sig)
        length(signature.parameters) >= 2 && signature.parameters[2] == Type{typeof(f)} ||
            continue
        last = signature.parameters[end]
        fixed = length(signature.parameters) - 2 - Base.isvarargtype(last)
        count = Base.isvarargtype(last) && isdefined(last, :N) && last.N isa Int ? last.N : 0
        record = Base.invoke(registry, Base.tuple_type_tail(m.sig), typeof(f),
                             ntuple(_ -> Union{}, fixed + count)...)
        record isa Tuple && length(record) >= 6 && push!(records, (; source = record, world = m.primary_world))
    end
    records
end

"""
    _traceable_arguments(source, args, group) -> Vector or nothing

The values the formals of a recorded `source` (what [`_traceable_source`](@ref)
returns, or its first three entries) take in a call with `args`, one per name
in `source[1]`: each fixed formal its argument and, for a Vararg source, the
last formal `group(trailing arguments)`, the value a source reader makes of
them (a tuple, as the method receives them). `nothing` when the number of
arguments does not fit the formals.
"""
function _traceable_arguments(source, args, group)
    names = first(source)
    vararg = length(source) >= 6 && source[6]::Bool
    fixed = length(names) - vararg
    values = collect(args)
    (vararg ? length(values) >= fixed : length(values) == fixed) || return nothing
    vararg || return values
    bound = Any[values[i] for i in 1:fixed]
    push!(bound, group(values[fixed+1:end]))
end

# The records (`_traceable_default_source`) of a method with default arguments: one for
# the method with all its arguments, and one for each shorter call Julia adds a method for,
# which ends with the defaults of the arguments left out. How many of them the shorter
# method computes itself is for Julia to say (`_defaults_passed`). A shorter call has no
# record where a `where` parameter is not in the arguments left.
function _traceable_default_methods(callee, formals, wheres, body, mod)
    first_default = findfirst(a -> Meta.isexpr(a, :kw, 2), formals)
    (first_default === nothing || any(a -> Meta.isexpr(a, :parameters), formals)) && return Any[]
    registry = :_traceable_default_source
    plain = Any[Meta.isexpr(a, :kw, 2) ? a.args[1] : a for a in formals]
    records = _traceable_source_method(callee, plain, wheres, body, mod; registry)
    isempty(records) && return records
    fixed = length(plain) - (_traceable_vararg(last(plain), length(plain)) !== nothing)
    for count in first_default-1:fixed-1
        given = Expr(:tuple, plain[1:count]...)
        all(layer -> all(p -> _traceable_bound_parameter(p, given), layer), wheres) || continue
        defaults = (Any[(_traceable_formal_name(plain[k], k), formals[k].args[2]) for k in count+1:fixed]...,)
        append!(records, _traceable_source_method(callee, plain[1:count], wheres, nothing, mod; registry, defaults))
    end
    records
end
# The record of a definition in a local scope, or `nothing` where its source names a variable
# of that scope: the method holds the variable, and the source would read the constant of the
# module that has this name. `known` are the arguments and the `where` parameters.
function _traceable_unless_captured(record, known::Vector{Symbol}, body, defaults)
    mentioned = _nonalloc_mentions!(Set{Symbol}(), body)
    for default in _items(defaults)
        _nonalloc_mentions!(mentioned, last(default))
    end
    for name in sort!(collect(setdiff!(mentioned, known)))
        all(==('_'), string(name)) && continue
        record = Expr(:if, Expr(:islocal, name), nothing, record)
    end
    record
end
# The name a record gives a formal, which has none in `::Val{1}`.
_traceable_formal_name(formal, k) = formal isa Symbol ? formal :
    length(formal.args) == 2 ? formal.args[1] : Symbol("_unnamed_", k)
function _traceable_bound_parameter(parameter, formals)
    parameter isa Expr && parameter.head in (:<:, :>:) && (parameter = parameter.args[1])
    parameter isa Symbol && _kernel_mentions(formals, parameter)
end

_traceable_is_vararg(x) = x === :Vararg || x == GlobalRef(Core, :Vararg) ||
    (x isa Expr && x.head === :. && _symbol_in(x.args[1], (:Core, :Base)) && x.args[2] == QuoteNode(:Vararg))

# A Vararg formal (`args...`, `args::T...`, `args::Vararg{T}`,
# `args::Vararg{T,N}`, or one of them unnamed) as `(name, element type, count)`,
# the count `nothing` when the formal leaves it free; `nothing` for any other
# formal.
function _traceable_vararg(formal, k)
    unnamed = Symbol("_unnamed_", k)
    if formal isa Expr && formal.head === :... && length(formal.args) == 1
        inner = only(formal.args)
        inner isa Symbol && return (inner, GlobalRef(Core, :Any), nothing)
        inner isa Expr && inner.head === :(::) && length(inner.args) in (1, 2) || return nothing
        name = length(inner.args) == 2 ? inner.args[1] : unnamed
        return name isa Symbol ? (name, inner.args[end], nothing) : nothing
    end
    formal isa Expr && formal.head === :(::) && length(formal.args) in (1, 2) || return nothing
    name = length(formal.args) == 2 ? formal.args[1] : unnamed
    name isa Symbol || return nothing
    V = formal.args[end]
    _traceable_is_vararg(V) && return (name, GlobalRef(Core, :Any), nothing)
    V isa Expr && V.head === :curly && length(V.args) in (2, 3) &&
        _traceable_is_vararg(V.args[1]) || return nothing
    (name, V.args[2], length(V.args) == 3 ? V.args[3] : nothing)
end

# A method of `_traceable_source` over the argument TYPES, with the method's own
# formals as type bounds, so dispatch selects the source of the method that
# values of those types call. A trailing Vararg formal bounds each trailing
# argument type by its element type, and its count by the formal's. Keyword
# methods also record their default-positional forwarding methods. Others with
# defaults have records of their own (`_traceable_default_methods`), and
# destructured formals record no source.
function _traceable_source_method(callee, formals, wheres, body, mod;
                                  registry = :_traceable_source, keywords = nothing,
                                  defaults = ())
    keyword_index = findfirst(a -> a isa Expr && a.head === :parameters, formals)
    if keyword_index !== nothing
        keywords = formals[keyword_index].args
        positional = Any[a for (i, a) in enumerate(formals) if i != keyword_index]
        return _traceable_source_method(callee, positional, wheres, body, mod;
                                        registry = :_traceable_keyword_source, keywords)
    end
    if keywords !== nothing
        first_default = findfirst(a -> a isa Expr && a.head === :kw, formals)
        if first_default !== nothing
            plain = Any[a isa Expr && a.head === :kw ? a.args[1] : a for a in formals]
            records = _traceable_source_method(callee, plain, wheres, body, mod; registry, keywords)
            fixed = length(formals) - (_traceable_vararg(last(formals), length(formals)) !== nothing)
            for count in first_default-1:fixed-1
                append!(records, _traceable_source_method(callee, plain[1:count], wheres, body, mod;
                    registry, keywords, defaults = Tuple(formals[count+1:fixed])))
            end
            return records
        end
    end
    params = Any[]
    names = Symbol[]
    bounds = Any[]
    vararg = false
    for (k, formal) in enumerate(formals)
        formal isa Symbol && (push!(params, :(::Type)); push!(names, formal);
                              push!(bounds, GlobalRef(Core, :Any)); continue)
        va = _traceable_vararg(formal, k)
        if va !== nothing
            # Julia rejects a Vararg formal before the last one when it
            # defines the method itself.
            k == length(formals) || return Any[]
            name, T, count = va
            counts = count === nothing ? () : (count,)
            push!(params, Expr(:(::), Expr(:curly, GlobalRef(Core, :Vararg),
                                           Expr(:curly, :Type, Expr(:<:, T)), counts...)))
            push!(names, name)
            push!(bounds, Expr(:curly, GlobalRef(Core, :Vararg), T, counts...))
            vararg = true
            continue
        end
        # An unnamed formal (`::typeof(exp)`, a method selected by an argument
        # it never reads) takes a placeholder name.
        formal isa Expr && formal.head === :(::) && length(formal.args) == 1 &&
            (formal = Expr(:(::), Symbol("_unnamed_", k), formal.args[1]))
        formal isa Expr && formal.head === :(::) && length(formal.args) == 2 &&
            formal.args[1] isa Symbol || return Any[]
        push!(params, Expr(:(::), Expr(:curly, :Type, Expr(:<:, formal.args[2]))))
        push!(names, formal.args[1])
        push!(bounds, formal.args[2])
    end
    signature = Expr(:call, GlobalRef(@__MODULE__, registry),
                     Expr(:(::), Expr(:curly, :Type, Expr(:call, GlobalRef(Core, :typeof), callee))),
                     params...)
    # The method's own signature type, built once where it is defined: inside
    # the source method its `where` names are bound to the matched types.
    method_type = Expr(:curly, GlobalRef(Core, :Tuple),
                       Expr(:call, GlobalRef(Core, :typeof), callee), bounds...)
    for layer in reverse(wheres)
        signature = Expr(:where, signature, layer...)
        method_type = Expr(:where, method_type, layer...)
    end
    # A constant of the defining module, which may be one a package image
    # defines and this method is added to at run time.
    held = _image_gensym(:traceable_signature)
    statics = Any[]
    parameters = Symbol[]
    for layer in wheres, parameter in layer
        parameter isa Expr && parameter.head in (:<:, :>:) && (parameter = parameter.args[1])
        parameter isa Symbol || continue
        push!(parameters, parameter)
        push!(statics, Expr(:(=), parameter,
                            Expr(:if, Expr(:isdefined, parameter), parameter, nothing)))
    end
    # A definition with defaults may stand in a local scope (a `let`, a `@testset`), where
    # Julia allows no constant. Its record makes the type, under `where` names of its own.
    constant = registry !== :_traceable_default_source
    record = Expr(:tuple, QuoteNode(Tuple(names)), QuoteNode(body), mod, constant ? held : method_type,
                  Expr(:tuple, statics...), vararg)
    constant || isempty(defaults) || push!(record.args, QuoteNode(defaults))
    constant || (record = _traceable_unless_captured(record, [names; parameters], body, defaults))
    if keywords !== nothing
        # A type annotation can be a call. Reading the record must not
        # evaluate it again. Prefix the already recorded positional signature.
        keyword_type = Expr(:call, GlobalRef(@__MODULE__, :_traceable_keyword_signature), held)
        append!(record.args, (QuoteNode(Tuple(keywords)), keyword_type, QuoteNode(defaults)))
    end
    constant || return Any[Expr(:(=), signature, record)]
    Any[Expr(:const, Expr(:(=), held, method_type)), Expr(:(=), signature, record)]
end

function _traceable_keyword_signature(@nospecialize(signature))
    args = Base.unwrap_unionall(signature).parameters
    Base.rewrap_unionall(Tuple{typeof(Core.kwcall),NamedTuple,args...}, signature)
end

# Record a method as one expression. A body-level return ends that path;
# its continuation belongs only in the branches that fall through. This is
# independent of data values and leaves loops intact. Returns crossing a
# loop or another unsupported scope are still rejected by `_traceable_no_return`.
function _traceable_tail_body(ex, signature, owner = "@traceable")
    if ex isa Expr && ex.head === :return
        return _traceable_no_return(isempty(ex.args) ? nothing : only(ex.args), signature, owner)
    elseif ex isa Expr && ex.head === :block
        position = findlast(arg -> !(arg isa LineNumberNode), ex.args)
        position === nothing && return ex
        args = Any[]
        for (i, arg) in enumerate(ex.args)
            if i == position
                push!(args, _traceable_tail_body(arg, signature, owner))
            elseif _traceable_has_return(arg)
                push!(args, _traceable_return_continuation(arg, ex.args[i+1:end], signature, owner))
                return Expr(:block, args...)
            else
                push!(args, arg)
            end
        end
        return Expr(:block, args...)
    elseif ex isa Expr && ex.head in (:if, :elseif)
        return Expr(ex.head, _traceable_no_return(ex.args[1], signature, owner),
            (_traceable_tail_body(arg, signature, owner) for arg in ex.args[2:end])...)
    elseif ex isa Expr && ex.head in (:&&, :||) && _traceable_has_return(ex)
        return _traceable_return_continuation(ex, Any[], signature, owner)
    end
    _traceable_no_return(ex, signature, owner)
end

function _traceable_has_return(ex)
    ex isa Expr || return false
    ex.head in (:->, :function, :quote, :inert) && return false
    ex.head === :return || _any_of(_traceable_has_return, ex.args)
end

function _traceable_return_continuation(ex, tail, signature, owner)
    ex.head === :return && return _traceable_tail_body(ex, signature, owner)
    ex.head === :block && return _traceable_tail_body(Expr(:block, ex.args..., tail...), signature, owner)
    if ex.head in (:&&, :||)
        condition, arm = ex.args
        # Where `arm` does not run, `a && arm` is `false` and `a || arm` is
        # `true`. That value is the result only when nothing follows; more of
        # the body discards it, so that side then holds `nothing`, as the
        # missing arm of `if a; arm; end` does, and is no statement of its own.
        skipped = any(x -> !(x isa LineNumberNode), tail) ? nothing : ex.head === :||
        ex = ex.head === :&& ? Expr(:if, condition, arm, skipped) :
                              Expr(:if, condition, skipped, arm)
    end
    if ex.head in (:if, :elseif)
        condition = _traceable_no_return(ex.args[1], signature, owner)
        arms = length(ex.args) == 3 ? ex.args[2:3] : Any[ex.args[2], nothing]
        return Expr(ex.head, condition,
            (_traceable_tail_body(Expr(:block, arm, tail...), signature, owner) for arm in arms)...)
    end
    _traceable_no_return(ex, signature, owner)
end

function _traceable_no_return(ex, signature, owner = "@traceable")
    ex isa Expr || return ex
    ex.head in (:->, :function, :quote, :inert) && return ex
    ex.head === :return && throw(ArgumentError(
        "$owner cannot normalize this nested `return` in `$(_text_of(signature))`; " *
        "body-level early returns are supported, but returns crossing loops or other expression scopes are not."))
    _each(arg -> _traceable_no_return(arg, signature, owner), ex.args)
    ex
end

"""
    TraceableSource(argument_names, body, mod::Module; keywords = ())

The Julia source of one method, as a package that generates the method hands
it to source emitters through [`register_source_provider!`](@ref):
the method's formal names in order, its body, and the module whose globals the
body reads.

`keywords` declares the method's keyword formals in order, as Julia writes
them after the `;`: `k`, `k::T`, `k = default` or `k::T = default`, for
example `(:k, :(domain = (-1.0, 1.0)))`. A call binds each keyword it passes
and runs the defaults of the others in the method's scope, left to right, as
Julia's keyword sorter does, so a default reads the arguments and the
keywords before it; a missing required keyword, an unknown keyword or a
value of another declared type is refused. A method with keyword formals
must declare them, whether its calls pass keywords or not. `jax_source` translates a call of the method from this body as it
translates an [`@traceable`](@ref) body: a `for` loop becomes
`jax.lax.fori_loop`, an `if` becomes `jax.lax.cond`, `A[i] = v` becomes
`A.at[i].set(v)`, and `prepare_data` runs the body as host Python with Python
loops and branches. `cpp_source` likewise translates it as it translates an
`@traceable` body. `wgsl_source` uses bodies without keyword formals for
positional calls that it can translate like an `@traceable` call.

The body is one expression whose value is the method's result. Body-level
early returns become lazy conditional expressions; returns inside loops
remain unsupported. Code that runs
inside the JAX functions takes the subset an `@traceable` body takes there:
no `break`, and a `for` binds one name over one range. A `continue` keeps
the current carry and skips the rest of that iteration. `prepare_data`
also supports `break`. Static parameters of the method (`where T`) are not bound: the body
reads its arguments and the globals of `mod`.

Native execution and `prepare` still use the method itself.
"""
struct TraceableSource
    argument_names::Tuple{Vararg{Symbol}}
    body::Any
    mod::Module
    keywords::Tuple
    function TraceableSource(argument_names, body, mod::Module; keywords = ())
        names = Tuple(argument_names)
        for name in names
            name isa Symbol || throw(ArgumentError(
                "TraceableSource takes the method's argument names as `Symbol`s; got `$(repr(name))`."))
        end
        allunique(names) || throw(ArgumentError(
            "TraceableSource got the argument name `$(first(n for n in names if count(==(n), names) > 1))` twice."))
        declarations = Tuple(_source_keyword_declaration(k) for k in keywords)
        all_names = (names..., (_source_keyword_name(k) for k in declarations)...)
        allunique(all_names) || throw(ArgumentError(
            "TraceableSource got the keyword name `$(first(n for n in all_names if count(==(n), all_names) > 1))` " *
            "twice, or as an argument name too."))
        new(names, _traceable_tail_body(body, Expr(:tuple, names...), "TraceableSource"), mod, declarations)
    end
end

# A keyword formal as `@traceable` records one: `k`, `k::T`, or `Expr(:kw, …)`
# with its default (a quoted `k = default` is an assignment).
function _source_keyword_declaration(k)
    defaulted = k isa Expr && k.head in (:kw, :(=)) && length(k.args) == 2
    formal = defaulted ? k.args[1] : k
    formal isa Symbol || formal isa Expr && formal.head === :(::) && length(formal.args) == 2 &&
        formal.args[1] isa Symbol || throw(ArgumentError(
            "TraceableSource takes keyword formals as Julia writes them after the `;` (`k`, `k::T`, " *
            "`k = default` or `k::T = default`); got `$(repr(k))`."))
    defaulted ? Expr(:kw, formal, k.args[2]) : formal
end
_source_keyword_name(k) = (k isa Expr && k.head === :kw ? _source_keyword_name(k.args[1]) :
                           k isa Expr ? k.args[1] : k)::Symbol

const _SOURCE_PROVIDERS = Any[]
const _SOURCE_PROVIDERS_LOCK = ReentrantLock()

"""
    register_source_provider!(provider) -> provider

Register `provider` to supply the Julia source of methods that `jax_source`,
`cpp_source` and `wgsl_source` have no other source for, so their loops and branches
translate. For a method that a package generates, such as one a macro writes
into its caller's module, the method's author cannot write
[`@traceable`](@ref); the generating package supplies the source instead.

When `jax_source` meets a call of a function `f` with no translation of its
own and no `@traceable` method for the call, it calls
`provider(f, argument_types)`, with `argument_types` the `Tuple` type of the
call's argument types, in the JAX functions and in `prepare_data` alike.
`cpp_source` asks the same way for a call with no C++ translation and no
`@traceable` method. `wgsl_source` asks for named positional calls with
concrete inferred Julia argument types and no matching `@traceable` method.
It uses a body without keyword formals for both storage measurement and the
shader. `wgsl_precision` and `wgsl_refusals` use the same translation.
The provider returns `nothing` when it has no source for that call, or the
[`TraceableSource`](@ref) of the method that arguments of those types call
natively, so the translation computes what native execution computes.
`jax_source` and `cpp_source` ask the same question for keyword calls, since Julia selects
the method of a keyword call by its positional argument types alone; the
source then declares the method's keyword formals (`keywords`), which bind the
call's keywords and defaults. `jax_source` translates a keyword call whose
source declares no keyword formals from lowered code; `cpp_source` refuses it.
WGSL keeps its ordinary Julia translation for keyword calls and sources
with keyword formals. Inside a supplied body it can also recognize a helper
that forwards its arguments directly to `fill`, `zeros` or `ones` even when
no provider supplies that helper.
Providers are asked in the order they were registered, and the first source
wins. A call that no provider answers is translated by `jax_source` from its
lowered code, which must be straight-line; `cpp_source` refuses it with a
`CppEmissionError`. An error the provider throws propagates out of
`jax_source`, `cpp_source` and `wgsl_source`.

Register a provider once, from the `__init__` of the package extension that
loads with ReactiveKernels; registering the same provider again changes
nothing. Registration leaves native execution unchanged.
"""
function register_source_provider!(provider)
    Base.@lock _SOURCE_PROVIDERS_LOCK begin
        any(p -> p === provider, _SOURCE_PROVIDERS) || push!(_SOURCE_PROVIDERS, provider)
    end
    provider
end

# The source a registered provider supplies for a call of `f` with arguments of
# `types`, as `(names, body, module)` (the first entries of what
# `_traceable_source` returns), or `nothing` when no provider has one. A source
# with keyword formals takes the layout `@traceable` records a keyword method
# with: no recorded signature, static parameters or vararg, then the keyword
# declarations, which `jax_source` and `cpp_source` bind.
function _provided_source(f, types)
    providers = Base.@lock _SOURCE_PROVIDERS_LOCK copy(_SOURCE_PROVIDERS)
    isempty(providers) && return nothing
    argument_types = Tuple{types...}
    for provider in providers
        source = provider(f, argument_types)
        source === nothing && continue
        source isa TraceableSource || throw(ArgumentError(
            "the source provider `$(provider)` returned a `$(typeof(source))` for `$(f)` with " *
            "argument types $(argument_types); a provider returns `nothing` or a `TraceableSource`."))
        length(source.argument_names) == length(types) || throw(ArgumentError(
            "the source provider `$(provider)` returned a source over " *
            "$(length(source.argument_names)) arguments $(source.argument_names) for a call of " *
            "`$(f)` with $(length(types)), argument types $(argument_types)."))
        isempty(source.keywords) && return (source.argument_names, source.body, source.mod)
        return (source.argument_names, source.body, source.mod, nothing, NamedTuple(), false,
                source.keywords)
    end
    nothing
end

function _kernel_operation(rhs, deps::Vector{Symbol}, known::Set{Symbol};
                           kwargs...)
    normal = _kernel_operation_body(rhs, deps, known; kwargs...)
    # A bare exact-identity operation keeps its original identity. Transparent
    # helpers have separate opted-in methods; source closures retain a twin.
    normal isa Expr && normal.head === :call &&
        normal.args[1] == GlobalRef(@__MODULE__, :_KernelSourceOp) || return normal
    mod = get(kwargs, :mod, nothing)
    ignored_rhs = _kernel_ignore_throw_source(rhs, mod, known)
    # Branch arm graphs belong to the authored source only; the throw-stripped
    # twin keeps its arms as closures, and no split nodes.
    ignored = _kernel_operation_body(ignored_rhs, deps, known;
        (key => value for (key, value) in kwargs if key !== :branch_arms)...,
        split = false)
    Expr(:call, GlobalRef(@__MODULE__, :_kernel_with_ignored_throws),
         _kernel_source_functions(normal, mod), _kernel_source_functions(ignored, mod))
end

# Each default that may call something over an earlier argument, with its text:
# `_kernel_default` gives it copies of what it writes into.
function _kernel_owned_defaults(ex, mod)
    ex isa Expr || return ex
    if ex.head === :->
        parameters, value = ex.args
        closure = _statement_locals(ex, mod)
        return isempty(parameters.args) || !(value isa Expr) ? closure :
            Expr(:call, GlobalRef(@__MODULE__, :_kernel_default), closure, QuoteNode(ex), QuoteNode(mod))
    end
    Expr(ex.head, Any[_kernel_owned_defaults(arg, mod) for arg in ex.args]...)
end

# Convert the leaves of compiler-owned branch/reduction metadata as well as
# ordinary fused bodies. Nested lambdas belong to the leaf's lexical scope;
# ordinary Julia lowering handles them inside that body.
function _kernel_source_functions(ex, mod)
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    # A branch arm's graph is complete construction code of its own.
    _kernel_is_branch_arm_graph(ex) && return ex
    ex.head === :-> && return Expr(:call,
        GlobalRef(@__MODULE__, :_kernel_source_function), _statement_locals(ex, mod),
        QuoteNode(ex), QuoteNode(mod))
    Expr(ex.head, Any[_kernel_source_functions(arg, mod) for arg in ex.args]...)
end

# The values that a closure holds, by the names under which its source reads them. A name that
# is missing here is read from the module: another value, or none. Two kinds of names are not
# those of the closure's fields. Where a variable hides another of the same name around the
# closure, or a macro made it, Julia calls the field `#614#a`, while the source still says `a`.
# And a type parameter of the function around it (`where {T}`) stands in the closure's type alone.
Base.@nospecializeinfer function _kernel_captures(@nospecialize(f), source::Expr)
    T = typeof(f)
    fields = fieldnames(T)
    values = Any[getfield(f, i) for i in 1:length(fields)]
    # A captured value whose type is a parameter gives that parameter the name of its field.
    variables = (Base.unwrap_unionall(T.name.wrapper)::DataType).parameters
    others = Int[i for i in 1:length(variables) if variables[i] isa TypeVar && !(variables[i].name in fields)]
    isempty(others) && all(name -> _kernel_authored_name(name) === name, fields) && return NamedTuple{fields}(Tuple(values))
    mentioned = _kernel_mentioned_names!(Set{Symbol}(), source)
    names = Symbol[_kernel_name_in_source(name, mentioned) for name in fields]
    types = Any[typeof(value) for value in values]
    for i in others
        name, value = _kernel_name_in_source(variables[i].name, mentioned), T.parameters[i]
        name in mentioned || continue
        push!(names, name)
        push!(values, value)
        push!(types, Core.Typeof(value))
    end
    allunique(names) || throw(ArgumentError(string("@kernel: a statement reads two variables that are both written `",
        first(name for name in names if count(==(name), names) > 1), "`. Give one of them another name.")))
    NamedTuple{Tuple(names),Tuple{types...}}(Tuple(values))
end

# `field` without the prefixes that Julia put before it, as far as the source mentions the name:
# a macro and a variable that hides another each add one (`#21##12#a`). A name that the source
# never mentions stays as it is.
function _kernel_name_in_source(field::Symbol, mentioned::Set{Symbol})
    name = field
    while !(name in mentioned)
        shorter = _kernel_authored_name(name)
        shorter === name && return field
        name = shorter
    end
    name
end

# `a` for a name `#614#a` that Julia made of `a`; any other name as it is, also `##a#226` of `gensym`.
function _kernel_authored_name(name::Symbol)
    text = String(name)
    startswith(text, '#') || return name
    stop = findnext('#', text, 2)
    (stop === nothing || stop == 2 || stop == lastindex(text) || !all(isdigit, SubString(text, 2, stop - 1))) && return name
    Symbol(SubString(text, stop + 1))
end

# The record of an authored source closure `f` (`_KernelSource`, `src/core.jl`):
# its captured values from the closure's fields, and either the source
# compiled as a runtime-generated function over `(captures, params...)`, with
# the authored parameter names kept in its type, or, for a source Julia must
# own, the closure itself. Inferring this construction helper for every fresh
# closure type only repeats compiler work before the callable is prepared.
Base.@nospecializeinfer function _kernel_source_function(@nospecialize(f), source::Expr, mod::Module)
    captures = _kernel_captures(f, source)
    # Local functions, generators and exception scopes are lowered by Julia
    # itself. Do not reinterpret those scopes through RGF's closure converter.
    # Julia owns shared lexical cells too: retain their exact read/write and
    # undefined-binding behavior rather than reconstructing Box operations.
    # Such a closure keeps the type every build of its source shares.
    if _kernel_source_native_scope(source.args[2]) ||
       any(value -> value isa Core.Box, values(captures))
        native = _kernel_shared_closure(f, source)
        T = _KernelSource{typeof(captures),Nothing,typeof(native)}
        return _kernel_new_instance(T, (captures, nothing, native))::_KernelSource
    end
    _kernel_compiled_source(captures, source, mod)
end

# Graph construction can supply the free bindings directly, without first
# creating a closure to hold them.
Base.@nospecializeinfer function _kernel_compiled_source(
        @nospecialize(captures::NamedTuple), source::Expr, mod::Module)
    captures = _constructor_environment(captures)
    names = keys(captures)
    params = source.args[1]
    body = _type_capture_scope(source.args[2], captures)
    body === source.args[2] || (source = Expr(:->, params, body))
    params = params isa Expr && params.head === :tuple ? params.args : Any[params]
    # Printers and the plate reverse read the companion's calls.
    companion = _compile_as_written(_kernel_hygienic_source(source, names, params, mod))
    T = _KernelSource{typeof(captures),typeof(companion),Nothing}
    _kernel_new_instance(T, (captures, companion, nothing))::_KernelSource
end

# The companion's source with its globals qualified by Julia's own hygiene, the
# capture fields bound from a leading environment argument.
#
# The hygiene pass runs in Julia's front end and cost about 0.6 ms per source:
# one build of the Wren announcement model `mnist_batch` passed 345 sources
# here, 103 of them distinct, and spent about 200 ms of a 357 ms build in it
# (finding `44fd2ae2`). For a source without a macro call the pass only
# renames locals and qualifies free names in `mod`: its result is a
# function of the source, the capture names and the module, whatever the world
# and the module's bindings. It is kept per such key and copied for each
# caller. Each build still compiles its companion (`compile` reads the current
# bindings) and holds its own captures. Gensyms the pass made are the first
# expansion's; `compile` spells them canonically in every build. A source
# matches a kept one only exactly (`_ExactSource`). A macro's expansion depends
# on the world, so a source holding a macro call anywhere, such as in a quote's
# interpolation (`_kernel_source_native_scope` sends the others to Julia's own
# lowering), is expanded each time. Nothing is kept while Julia
# writes a package image, whose `Dict` would hash the module key by an identity
# the loaded image does not keep, nor in a generator (`_keeps_results`).
# An expression compared exactly: the same tree with every leaf egal (`===`).
# `isequal` takes `1` for `1.0`, and two arrays with equal contents for each
# other, so an `isequal` hit could hand one source another's literal.
struct _ExactSource
    source::Expr
    hash::UInt
end
_ExactSource(source::Expr) = _ExactSource(source, _exact_hash(source, zero(UInt)))
# Keyed by concrete types (the parameter names are `fieldnames`, Symbols, kept
# as a vector): a lookup under an abstract key type, or a tuple of any length,
# compares its parts as `Any`, and a package that defines `==` between its own
# type and a Symbol invalidates the walk that looks a source up (todo 0rb1oyw).
const _HYGIENIC_SOURCES = Dict{Tuple{_ExactSource,Vector{Symbol},Module},Expr}()
const _HYGIENIC_SOURCES_LOCK = ReentrantLock()
const _HYGIENIC_SOURCES_LIMIT = 4096
Base.hash(key::_ExactSource, h::UInt) = hash(key.hash, h)
Base.isequal(a::_ExactSource, b::_ExactSource) =
    a.hash == b.hash && _exact_equal(a.source, b.source)

function _exact_hash(x::Expr, h::UInt)
    h = hash(x.head, h)
    for arg in x.args
        h = _exact_hash(arg, h)
    end
    hash(length(x.args), h)
end
_exact_hash(x::QuoteNode, h::UInt) = _exact_hash(x.value, hash(QuoteNode, h))
_exact_hash(x, h::UInt) = hash(objectid(x), h)

_exact_equal(x, y) = _exact_equal(===, x, y)
# The same with `leaf` for what stands in the tree.
_exact_equal(leaf::F, x::Expr, y::Expr) where {F} = x.head === y.head &&
    length(x.args) == length(y.args) &&
    _all_of(i -> _exact_equal(leaf, x.args[i], y.args[i]), eachindex(x.args))
_exact_equal(leaf::F, x::QuoteNode, y::QuoteNode) where {F} = _exact_equal(leaf, x.value, y.value)
_exact_equal(leaf::F, x, y) where {F} = leaf(x, y)

# Whether two sources are written the same. `1` and `1.0` are two numbers: a call may have
# a method for each. A copy of data may stand for the original. A callable must be
# the same object even when passed to `map`. It need not be a Function.
_same_code(x, y) = _exact_equal(_same_or_copy, x, y)
_same_or_copy(x, y) = x === y || typeof(x) === typeof(y) && !(x isa Function) &&
    isempty(_seen_methods(x, Tuple{Vararg{Any}})) && _same_data(x, y)
_same_data(x, y) = isequal(x, y)
_same_data(x::T, y::T) where {T<:Union{Array,Tuple,NamedTuple}} =
    keys(x) == keys(y) && all(k -> _same_code(x[k], y[k]), keys(x))
# A dictionary may hold the callable too. A successful lookup alone does not
# imply that the stored keys are the same callable.
function _same_data(x::T, y::T) where {T<:Dict}
    length(x) == length(y) && all(x) do (k, v)
        haskey(y, k) && _same_code(k, getkey(y, k, nothing)) && _same_code(v, y[k])
    end
end

# Each of `sources` once, compared exactly, or by `same`.
_exact_unique(sources::Vector) = _exact_unique(_exact_equal, sources)
function _exact_unique(same::F, sources::Vector{T}) where {F,T}
    kept = T[]
    for x in sources
        _any_of(y -> same(x, y), kept) || push!(kept, x)
    end
    kept
end

_has_macrocall(ex) = ex isa Expr && (ex.head === :macrocall || _any_of(_has_macrocall, ex.args))

# `(; a, b) = x` binds `a = x.a` and `b = x.b`, evaluating `x` once, and its
# value is `x`. A target may declare a type: `(; a::T) = x`. Julia's macro
# hygiene (1.10 to 1.13) does not bind these targets as locals, as it does the
# targets of `(a, b) = x`. It qualifies them as globals of the module instead,
# and lowering then refuses the assignment ("invalid assignment location"). It
# does the same to `for (; a, b) in xs`. So `_julia_hygiene` writes the plain
# assignments first, and so does a backend that translates a recorded body
# (`_cpp_source_body`). A `let` binds its targets in order, each a new local, as
# its other bindings; a loop binds its entry, and each target in the body as a
# new local per iteration. A generator's, `global`'s or `const`'s targets stay,
# for Julia's own lowering.
function _property_targets(lhs)
    Meta.isexpr(lhs, :tuple, 1) && Meta.isexpr(lhs.args[1], :parameters) || return nothing
    targets = lhs.args[1].args
    !isempty(targets) && _all_of(t -> t isa Symbol || Meta.isexpr(t, :(::), 2) && t.args[1] isa Symbol,
                             targets) || return nothing
    targets
end
_property_binding(ex) = Meta.isexpr(ex, :(=), 2) && _property_targets(ex.args[1]) !== nothing
# Each target bound to the property of its name of `slot`.
_property_reads(lhs, slot) = Any[Expr(:(=), t, Expr(:., slot, QuoteNode(t isa Symbol ? t : t.args[1])))
                                 for t in _property_targets(lhs)]
_property_names(lhs) = Set{Symbol}(t isa Symbol ? t : t.args[1] for t in _property_targets(lhs))
_destructures_properties(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (_property_binding(ex) || _any_of(_destructures_properties, ex.args))

# The statements of `(; a, b) = x`, the last one its value.
function _property_statements(ex)
    slot = gensym(:destructured)
    statements = Any[Expr(:(=), slot, _split_property_destructuring(ex.args[2]))]
    _push_each!(statements, _property_reads(ex.args[1], slot))
    push!(statements, slot)
end
# A binding whose target stays: only its value is rewritten.
_split_binding_value(b) = Meta.isexpr(b, :(=), 2) ?
    Expr(:(=), b.args[1], _split_property_destructuring(b.args[2])) : _split_property_destructuring(b)

function _split_property_destructuring(ex)
    _destructures_properties(ex) || return ex
    head = ex.head
    if head === :block
        out = Any[]
        for (i, x) in enumerate(ex.args)
            if _property_binding(x)
                statements = _property_statements(x)
                # A statement's value is unused unless it ends the block.
                append!(out, i == length(ex.args) ? statements : statements[1:end-1])
            else
                push!(out, _split_property_destructuring(x))
            end
        end
        return Expr(:block, out...)
    elseif _property_binding(ex)
        return Expr(:block, _property_statements(ex)...)
    elseif head === :let && length(ex.args) == 2
        bindings = Any[]
        for b in (Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]])
            if _property_binding(b)
                slot = gensym(:destructured)
                push!(bindings, Expr(:(=), slot, _split_property_destructuring(b.args[2])))
                append!(bindings, _property_reads(b.args[1], slot))
            else
                push!(bindings, _split_binding_value(b))
            end
        end
        return Expr(:let, Expr(:block, bindings...), _split_property_destructuring(ex.args[2]))
    elseif head === :for && length(ex.args) == 2
        specs = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        out, reads = Any[], Any[]
        for (i, spec) in enumerate(specs)
            # `for (; n) in xs, j in 1:n` reads `n` in a later range, before
            # the body: that one stays.
            if _property_binding(spec) &&
                    !_any_of(s -> _kernel_mentions_any(s, _property_names(spec.args[1])), specs[i+1:end])
                slot = gensym(:entry)
                push!(out, Expr(:(=), slot, _split_property_destructuring(spec.args[2])))
                append!(reads, Any[Expr(:local, r) for r in _property_reads(spec.args[1], slot)])
            else
                push!(out, _split_binding_value(spec))
            end
        end
        iteration = length(out) == 1 && !Meta.isexpr(ex.args[1], :block) ? only(out) : Expr(:block, out...)
        return Expr(:for, iteration, Expr(:block, reads..., _split_property_destructuring(ex.args[2])))
    elseif head === :local && length(ex.args) == 1 && _property_binding(ex.args[1])
        statements = _property_statements(only(ex.args))
        return Expr(:block, statements[1], Any[Expr(:local, r) for r in statements[2:end-1]]...,
                    statements[end])
    elseif head in (:generator, :filter)
        return Expr(head, _split_property_destructuring(ex.args[1]),
                    Any[_split_binding_value(a) for a in ex.args[2:end]]...)
    elseif head in (:local, :global, :const)
        return Expr(head, Any[_split_binding_value(a) for a in ex.args]...)
    end
    Expr(head, Any[_split_property_destructuring(a) for a in ex.args]...)
end

# `(a, rest...) = x` binds `rest` to what is left of `x`. Julia's macro hygiene
# does not bind a slurped name as a local either: 1.10 makes it a global of the
# module, which every call on every thread then writes, or refuses it where the
# module imports the name; 1.11 refuses it; 1.12 writes a global that has the
# name. A name assigned alone is a local. So `_julia_hygiene` and `compile` first
# slurp into a local of its own, which the name then takes. A generator's or a
# function argument's slurp stays: Julia lowers those sources itself.
_slurps(lhs) = Meta.isexpr(lhs, :tuple) && _any_of(t -> Meta.isexpr(t, :..., 1) || _slurps(t), lhs.args)
_slurping_binding(ex) = Meta.isexpr(ex, :(=), 2) && _slurps(ex.args[1])
_has_slurping(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (_slurping_binding(ex) || _any_of(_has_slurping, ex.args))

# The statements of `lhs = value` for a slurping `lhs` and the name `value`. From
# the first target that slurps, each takes its value from a local, in order: a
# later target may read an earlier one, as in `(r..., v[length(r)]) = x`.
function _slurping_statements(lhs, value::Symbol)
    targets, locals, later = Any[], Any[], Any[]
    for t in lhs.args
        slurped = Meta.isexpr(t, :..., 1)
        if isempty(later) && !slurped && !_slurps(t)
            push!(targets, t)
            continue
        end
        slot = gensym(:slurped)
        push!(locals, Expr(:local, slot))
        push!(targets, slurped ? Expr(:..., slot) : slot)
        target = slurped ? t.args[1] : t
        _slurps(target) ? append!(later, _slurping_statements(target, slot)) :
            push!(later, Expr(:(=), target, slot))
    end
    # Pushed: `Any[a; b; c]` of an `Expr` and lists reaches Base's `cat`, which
    # asks for `axes`, and SparseArrays adds a method for them. Julia 1.12 then
    # drops the stored code of every caller, the whole lowering with it.
    push!(locals, Expr(:(=), Expr(:tuple, targets...), value))
    return _push_each!(locals, later)
end
# The names that a loop, a `let` or `local` declares for `lhs`: Julia declares
# no slurped name. Such a name is the enclosing scope's where that has one. A
# name of underscores holds no value.
function _slurping_declared!(names, lhs)
    if lhs isa Symbol
        _all_of(c -> c === '_', String(lhs)) || push!(names, lhs)
    elseif Meta.isexpr(lhs, :(::), 2)
        _slurping_declared!(names, lhs.args[1])
    elseif Meta.isexpr(lhs, :tuple)
        for t in lhs.args
            _slurping_declared!(names, t)
        end
    end
    names
end
function _slurping_declaration(lhs, value::Symbol)
    names = _slurping_declared!(Any[], lhs)
    statements = _slurping_statements(lhs, value)
    isempty(names) ? statements : Any[Expr(:local, names...); statements]
end

function _split_slurping(ex)
    _has_slurping(ex) || return ex
    head = ex.head
    if _slurping_binding(ex)
        value = gensym(:slurping)
        return Expr(:block, Expr(:(=), value, _split_slurping(ex.args[2])),
                    _slurping_statements(ex.args[1], value)..., value)
    elseif head === :local
        length(ex.args) == 1 ||
            return Expr(:block, Any[_split_slurping(Expr(:local, a)) for a in ex.args]...)
        _slurping_binding(ex.args[1]) || return Expr(:local, _split_slurping_value(ex.args[1]))
        lhs, x = ex.args[1].args
        value = gensym(:slurping)
        return Expr(:block, Expr(:(=), value, _split_slurping(x)), _slurping_declaration(lhs, value)..., value)
    elseif head === :let && length(ex.args) == 2
        body = _split_slurping(ex.args[2])
        bindings = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        _any_of(_slurping_binding, bindings) ||
            return Expr(:let, Expr(:block, Any[_split_slurping_value(b) for b in bindings]...), body)
        # Later bindings and the body see the names: one nested `let` for each
        # binding, its slurp the first statements of the next.
        for b in reverse(bindings)
            b isa LineNumberNode && continue
            if _slurping_binding(b)
                value = gensym(:slurping)
                body = Expr(:let, Expr(:(=), value, _split_slurping(b.args[2])),
                            Expr(:block, _slurping_declaration(b.args[1], value)..., body))
            else
                body = Expr(:let, _split_slurping_value(b), Expr(:block, body))
            end
        end
        return body
    elseif head === :for && length(ex.args) == 2
        specs = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        out, reads = Any[], Any[]
        for (i, spec) in enumerate(specs)
            if !_slurping_binding(spec)
                push!(out, _split_slurping_value(spec))
                continue
            end
            entry = gensym(:entry)
            push!(out, Expr(:(=), entry, _split_slurping(spec.args[2])))
            statements = _slurping_declaration(spec.args[1], entry)
            if i == length(specs)
                append!(reads, statements)
                continue
            end
            # Once per entry, before the later ranges, which may read the names:
            # a loop of one pass whose range slurps. `break` still ends them all.
            # That loop binds the declared names, so each pass of a later one
            # starts with their values, as in Julia.
            names = _slurping_declared!(Any[], spec.args[1])
            push!(out, Expr(:(=), isempty(names) ? gensym(:once) : Expr(:tuple, names...),
                Expr(:block, statements..., Expr(:tuple, isempty(names) ? nothing : Expr(:tuple, names...)))))
        end
        return Expr(:for, Meta.isexpr(ex.args[1], :block) ? Expr(:block, out...) : only(out),
                    Expr(:block, reads..., _split_slurping(ex.args[2])))
    elseif head in (:generator, :filter)
        return Expr(head, _split_slurping(ex.args[1]), Any[_split_slurping_value(a) for a in ex.args[2:end]]...)
    elseif head === :global && length(ex.args) == 1 && _slurping_binding(ex.args[1])
        names = _slurping_declared!(Any[], ex.args[1].args[1])
        assignment = _split_slurping(ex.args[1])
        return isempty(names) ? assignment : Expr(:block, Expr(:global, names...), assignment)
    elseif head in (:global, :const)
        return Expr(head, Any[_split_slurping_value(a) for a in ex.args]...)
    end
    Expr(head, Any[_split_slurping(a) for a in ex.args]...)
end
# A binding whose target stays: only its value is rewritten.
_split_slurping_value(b) = Meta.isexpr(b, :(=), 2) ?
    Expr(:(=), b.args[1], _split_slurping(b.args[2])) : _split_slurping(b)

# Julia's own hygiene for `ex` in `mod`: locals renamed and free names
# qualified in `mod`.
_julia_hygiene(mod::Module, ex) =
    macroexpand(mod, Expr(Symbol("hygienic-scope"),
                          _split_slurping(_qualify_outer_reads(mod, _split_property_destructuring(ex))), mod))

function _kernel_hygienic_source(source::Expr, names::Tuple, params, mod::Module)
    retained = _keeps_results() && !_has_macrocall(source)
    key = (_ExactSource(source), collect(Symbol, names), mod)
    if retained
        hit = @lock _HYGIENIC_SOURCES_LOCK get(_HYGIENIC_SOURCES, key, nothing)
        hit === nothing || return copy(hit)
    end
    environment = gensym(:captures)
    bindings = [Expr(:(=), name, Expr(:call, GlobalRef(Core, :getfield),
        environment, QuoteNode(name))) for name in names]
    body = Expr(:let, Expr(:block, bindings...), source.args[2])
    runtime_source = Expr(:->, Expr(:tuple, environment, params...), body)
    qualified = _julia_hygiene(mod, runtime_source)
    # Hygiene renames the parameters too; the authored names are what the
    # readers of the companion's type and the JAX translation bind (`compile`
    # then spells a gensym among them canonically, the same in every build).
    qualified = _native_parameter_names(runtime_source, qualified)
    retained || return qualified
    # The key holds its own copy of the tree, its leaves the same objects: a
    # caller may edit its source afterwards.
    stored = (_ExactSource(copy(source), first(key).hash), key[2], mod)
    @lock _HYGIENIC_SOURCES_LOCK begin
        length(_HYGIENIC_SOURCES) >= _HYGIENIC_SOURCES_LIMIT && empty!(_HYGIENIC_SOURCES)
        _HYGIENIC_SOURCES[stored] = copy(qualified)
    end
    qualified
end

# Julia lowers a closure it owns (above) itself, and each evaluation of one
# source defines a new closure type, so each build of one program had its own
# executable types and compiled its readers and kernels again (snag
# `compiled-reader-be3cadbb`: the arms of a branch in a kernel BRM evaluates
# into a fresh module per build). A closure whose source, up to
# generated names, the owners of its qualified globals (`_canonical_globals`)
# and the provenance of the source operations a composed call spliced into it
# (`_canonical_embedded`), equals an earlier closure's takes that closure's
# type only when the two read the same globals. It holds its own captured
# values. A package image records its closures, so a build after
# loading the image takes the image's types and runs the code it compiled.
const _SHARED_CLOSURES = Dict{Any,Vector{Any}}()
const _SHARED_CLOSURES_LOCK = ReentrantLock()

Base.@nospecializeinfer function _kernel_shared_closure(@nospecialize(f), source::Expr)
    T = typeof(f)
    T isa DataType || return f
    home = parentmodule(T)
    globals, scope = _kernel_closure_scope(f, home, source)
    numbered = Dict{Symbol,Symbol}()
    # This is a key, not executable code. Number even a local method's
    # parameters here. The labels its callers use are recorded separately.
    canonical = _canonical_embedded(_canonical_locals(_canonical_globals(source), numbered;
                                                      preserve_labels = false))
    key = (:closure, RuntimeGeneratedFunctions.expr_to_id(
        Expr(:block, canonical, _kernel_told_names(source, globals, numbered)...)))
    _kernel_closure_literals!(scope, canonical, home)
    S = _image_shared_closure(key, scope, T)
    if S === nothing
        entry = @lock _SHARED_CLOSURES_LOCK begin
            entries = get!(() -> Any[], _SHARED_CLOSURES, _untyped(key))
            index = findfirst(e -> _kernel_same_scope(first(e), scope), entries)
            index === nothing ? (push!(entries, (scope, T.name.wrapper)); last(entries)) :
                entries[index]
        end
        target = _image_target_module()
        target === nothing || _record_image_closure!(target, key, entry)
        S = _kernel_closure_type(T, last(entry))
    end
    (S === nothing || S === T) && return f
    _kernel_new_instance(S, Tuple(Any[getfield(f, i) for i in 1:fieldcount(T)]))
end

# Can this closure wrapper hold the caller's captures, in the same fields?
Base.@nospecializeinfer function _kernel_closure_type(@nospecialize(T::DataType),
                                                      @nospecialize(wrapper))
    wrapper === T.name.wrapper && return T
    # A captured variable that Julia keeps in a box, because it is assigned more than once, has
    # no parameter in the closure's type: one source can give types with more of them or fewer.
    length((Base.unwrap_unionall(wrapper)::DataType).parameters) == length(T.parameters) || return nothing
    S = isempty(T.parameters) ? wrapper : wrapper{T.parameters...}
    (S isa DataType && _runtime_call(==, fieldnames(S), fieldnames(T))::Bool && _runtime_call(==, fieldtypes(S), fieldtypes(T))::Bool) ||
        return nothing
    S
end

# The generated names of `source` that say what it computes, each with its number: a macro may give
# the author's function such a name, or a keyword. The others are names of the source's own
# variables. A name can be both a variable and a global read, as in `let f = f`.
function _kernel_told_names(source::Expr, globals::Set{Symbol}, numbered::Dict{Symbol,Symbol})
    own, labels = Set{Symbol}(), Set{Symbol}()
    _kernel_source_binds!(own, labels, source)
    told = Tuple{String,Symbol}[]
    for (name, number) in numbered
        name in own && !(name in labels) && !(name in globals) && continue
        push!(told, (String(number), name))
    end
    Any[Expr(:(=), Symbol(number), name) for (number, name) in sort!(told)]
end

# Adds to `own` every name that `ex` binds in any of its scopes, also inside of a macro call, and to
# `labels` the names that it gives to keywords, fields and globals.
function _kernel_source_binds!(own::Set{Symbol}, labels::Set{Symbol}, ex)
    ex isa Expr || return nothing
    head, args = ex.head, ex.args
    head in (:quote, :inert) && return nothing
    first_value = 1
    if head in (:->, :function) && !isempty(args) ||
            _kernel_assignment_head(head) && !startswith(String(head), '.')
        _kernel_target_binds!(own, labels, args[1], head in (:->, :function))
        first_value = 2
    elseif head === :where
        return _kernel_target_binds!(own, labels, ex, false)
    elseif head === :local
        return foreach(arg -> _kernel_target_binds!(own, labels, arg, false), args)
    elseif head === :global
        return foreach(arg -> _kernel_target_binds!(labels, labels, arg, false), args)
    elseif head === :let
        declared = args[1]
        for arg in (Meta.isexpr(declared, :block) ? declared.args : Any[declared])
            _kernel_target_binds!(own, labels, arg, false)
        end
        first_value = 2
    elseif head === :try && length(args) > 1 && args[2] isa Symbol
        push!(own, args[2])
    end
    for arg in args[first_value:end]
        # `(a = 1,)` and `f(x; a = 1)`; in `f((a = 1))` a variable is assigned.
        if (Meta.isexpr(arg, :kw, 2) || head === :tuple && Meta.isexpr(arg, :(=), 2)) && arg.args[1] isa Symbol
            push!(labels, arg.args[1])
            _kernel_source_binds!(own, labels, arg.args[2])
        elseif head === :parameters && arg isa Symbol
            push!(labels, arg)
        else
            _kernel_source_binds!(own, labels, arg)
        end
    end
    nothing
end

# The same for what stands before an `=` or is a function's signature, whose parameters are a
# `list`: there `(a; b)` takes a keyword, and elsewhere `(; b)` reads the field `b`.
function _kernel_target_binds!(own::Set{Symbol}, labels::Set{Symbol}, ex, list::Bool)
    ex isa Symbol && (push!(own, ex); return nothing)
    ex isa Expr || return nothing
    head, args = ex.head, ex.args
    values = 1:0
    if head in (:tuple, :parameters, :block, :call)
        for arg in args
            head === :tuple && !list && Meta.isexpr(arg, :parameters) &&
                _kernel_target_binds!(labels, labels, arg, false)
            _kernel_target_binds!(own, labels, arg, false)
        end
    elseif head === :where
        _kernel_target_binds!(own, labels, args[1], list)
        for arg in args[2:end]
            # `T`, `T <: A` or `A <: T <: B`
            name = Meta.isexpr(arg, (:<:, :>:)) ? arg.args[1] : Meta.isexpr(arg, :comparison) ? arg.args[3] : arg
            name isa Symbol && push!(own, name)
        end
        values = 2:length(args)
    elseif head in (:(::), :kw, :(=), :..., :outer) && !(head === :(::) && length(args) == 1)
        _kernel_target_binds!(own, labels, args[1], list)
        values = 2:length(args)
    elseif head === :macrocall
        # `f(@nospecialize(x)) = x`
        foreach(arg -> _kernel_target_binds!(own, labels, arg, false), args[2:end])
    else
        # `x[i] = v`, `x.a = v` and `::T` bind nothing.
        _kernel_source_binds!(own, labels, ex)
    end
    foreach(i -> _kernel_source_binds!(own, labels, args[i]), values)
    nothing
end

# Julia has already resolved lexical scopes, including those of defaults,
# generators and nested methods. Read their code without expanding macros
# again. A macro can read a global that the author never wrote. Ignore
# only Julia's own names for the types of the functions we just read.
Base.@nospecializeinfer function _kernel_closure_scope(@nospecialize(f), home::Module, source::Expr)
    reads = _NameReads()
    _read_closure_names!(reads, f)
    nested = Set{Symbol}(nameof(T) for T in reads.closures if parentmodule(T) === home)
    globals = Set{Symbol}()
    scope = Any[]
    for (m, name) in Iterators.flatten((reads.read, reads.settled))
        # Julia can lower Lib.f directly to a reference to f in Lib.
        if m === home
            name in nested || push!(globals, name)
        else
            push!(scope, GlobalRef(m, name))
        end
    end
    annotations = Set{Symbol}()
    _kernel_annotation_names!(annotations, source)
    for name in annotations
        _global_value(home, name) === nothing || push!(globals, name)
    end
    for name in sort!(collect(globals))
        _kernel_closure_binding!(scope, home, name)
    end
    globals, scope
end

# An annotation can have been evaluated already, when Julia defined a
# nested method. Its type name need not occur in that method's body.
function _kernel_annotation_names!(names, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return
    if ex.head === :(::)
        _kernel_mentioned_names!(names, last(ex.args))
    elseif ex.head === :where
        _each(bound -> _kernel_mentioned_names!(names, bound), ex.args[2:end])
    end
    _each(arg -> _kernel_annotation_names!(names, arg), ex.args)
end

# Snapshot the binding when the closure is made. Looking both values up
# later misses a replaced module, even when both closures come from Main.
# Only defined constants can be shared by value across modules. An unbound
# or mutable name must keep the module that will supply its value.
function _kernel_closure_binding!(scope, home, name)
    value = _global_value(home, name)
    if value !== nothing && _global_isconst(home, name)
        push!(scope, (name, value))
    else
        push!(scope, GlobalRef(home, name))
        # A non-constant type alias may change between method definitions.
        value !== nothing && something(value) isa Type && push!(scope, value)
    end
    nothing
end

# The content id names a module by path. Keep the actual objects in source
# order too: two `Module(:Lib)`s can supply different functions at that path.
function _kernel_closure_literals!(scope, @nospecialize(x), home)
    if x isa Expr
        if x.head === :macrocall
            macro_function = _kernel_resolve_binding(home, x.args[1])
            push!(scope, macro_function === var"@__MODULE__" ? home : macro_function)
        end
        foreach(arg -> _kernel_closure_literals!(scope, arg, home), x.args)
    elseif x isa QuoteNode
        _kernel_closure_literals!(scope, x.value, home)
    elseif x isa Union{GlobalRef,Module,Function,Type}
        push!(scope, x)
    end
    nothing
end

_kernel_same_scope(a::Vector{Any}, b::Vector{Any}) =
    length(a) == length(b) && all(i -> a[i] === b[i], eachindex(a))

function _kernel_source_native_scope(ex)
    ex isa Expr || return false
    ex.head in (:quote, :inert) && return false
    ex.head in (:->, :function, :generator, :try, :macrocall) && return true
    if ex.head === :(=) && ex.args[1] isa Expr
        signature = ex.args[1]
        while signature isa Expr && signature.head in (:(::), :where)
            signature = signature.args[1]
        end
        signature isa Expr && signature.head === :call && return true
    end
    _any_of(_kernel_source_native_scope, ex.args)
end

# Only a stable callable binding establishes the same lowered call across
# definitions. Computed callees, graph-port calls and mutable globals retain
# their definition-specific provenance.
function _kernel_constant_callable(mod, callee)
    callee isa GlobalRef && return _kernel_global_binding(
        callee.mod, callee.name; constant = true) isa Function
    mod isa Module || return false
    root = Meta.isexpr(callee, :., 2) ? first(callee.args) : callee
    root isa Symbol || return false
    bindings = _kernel_expansion_bindings(mod)
    bindings !== nothing && haskey(bindings, root) && return false
    value = _kernel_global_binding(mod, root; constant = true)
    callee isa Symbol && return value isa Function
    name = last(callee.args)
    value isa Module && name isa QuoteNode && name.value isa Symbol &&
        _kernel_global_binding(value, name.value; constant = true) isa Function
end

# Whether the definition reads `name` from a shared cell (`_shared_variable_source`). Its value can
# change, so a call of it is no call of the function that it holds now.
function _kernel_shared_binding(mod, name::Symbol)
    bindings = mod isa Module ? _kernel_expansion_bindings(mod) : nothing
    bindings !== nothing && haskey(bindings, name) && getfield(bindings, name) isa Core.Box
end

function _kernel_operation_body(rhs, deps::Vector{Symbol}, known::Set{Symbol};
                           pure::Bool = true,
                           mod::Union{Module,Nothing} = nothing,
                           nested_specs::Dict{Symbol,Any} = Dict{Symbol,Any}(),
                           branch_arms = nothing,
                           split::Bool = true)
    form = :fused
    call_identity = nothing
    call_capture_name = nothing
    resolved_callable = nothing
    if rhs isa Expr && rhs.head === :call && !isempty(rhs.args)
        callee = rhs.args[1]
        args = rhs.args[2:end]
        # Also `Mod.child` where `Mod` names a port: the call goes through that value.
        callee_is_port = _native_callee_shadowed(callee, known)
        generated_spec = callee isa Symbol ? get(nested_specs, callee, nothing) : nothing
        resolved = generated_spec === nothing && mod isa Module && !callee_is_port ?
                   _kernel_resolve_binding(mod, callee) : generated_spec
        if (generated_spec !== nothing || resolved isa KernelSpec) && !callee_is_port
            # A call between an object's methods names the source of a graph that
            # only the object's builder has, and gives each port by position.
            spliced = resolved isa KernelSpec
            given = spliced ? _kernel_bound_arguments(rhs, getfield(resolved, :call_signature)) : args
            for arg in given
                arg isa Symbol && arg in known || throw(ArgumentError(string(
                    spliced ? string("`", _kernel_call_text(rhs), "` gives the kernel `",
                                     _kernel_inline_callee_name(callee), "`") :
                              "a call of one of this object's methods gives",
                    " the argument `", arg,
                    "`, which is no name of this kernel's text; give it one first")))
            end
            # Use the graph that expansion actually inspected. A second
            # lookup could bind an import or run a graph constructor again.
            _runtime_expansion() !== nothing && return resolved
            return generated_spec === nothing ? callee : generated_spec
        end
        # An interpolated prepared kernel, `$child(x)`, and one of a module, `Mod.child(x)`, are
        # that kernel, as its name alone would be. As the source of a call they hid its program
        # and its stored arrays from the caller.
        named = callee isa Symbol && !callee_is_port && !_is_broadcast_operator(callee) &&
            !_kernel_shared_binding(mod, callee)
        if (named || callee isa PreparedKernel || resolved isa PreparedKernel) &&
           (!pure || !_kernel_source_op_callee(callee, mod)) &&
           _native_callee_replacement(callee, mod) === nothing &&
           length(args) == length(deps) &&
           all(i -> args[i] === deps[i], eachindex(args))
            return callee                                   # BARE exact identity — stays raw (validated)
        end
        if !_native_callee_shadowed(callee, known) &&
           _kernel_constant_callable(mod, callee) &&
           length(args) == length(deps) &&
           all(i -> args[i] === deps[i], eachindex(args))
            call_identity = Expr(:tuple, callee, pure)
            call_capture_name = callee isa Symbol ? QuoteNode(callee) :
                callee isa Expr ? QuoteNode(first(callee.args)) : nothing
            resolved_callable = QuoteNode(callee isa GlobalRef ?
                _kernel_global_binding(callee.mod, callee.name) : _kernel_resolve_binding(mod, callee))
        end
        # a call THROUGH A PORT — `callable(args…)` where the callee itself is a port (RK 07:24): the
        # first dep is the callable source, the rest are ordered args. Tagged `:portcall` so a prepared
        # handle self-derives the destination contract from source shape + typed slots.
        callee_is_port && !isempty(deps) && deps[1] === callee && (form = :portcall)
    end
    # A recipe operation synthesized from captured @kernel source, wrapped as COMPILER-OWNED provenance
    # with a definition-unique gensym token (RK 07:21) + its Form, so a prepared handle distinguishes it
    # from a manually-inserted raw (opaque) closure without IR inspection. Call forwards inline.
    # `gensym`, not `_kernel_gensym`: CSE merges recipes on this token, and two
    # definitions of one source can capture different values. Drawn apart
    # from every package image's tokens, which a run-time graph can meet.
    deftoken = _image_gensym(:rk_srcop)
    # An effectful recipe is never evaluated at preparation, so it keeps no
    # split nodes; neither does the throw-stripped twin.
    split &= pure
    if _kernel_branch_parts(rhs) !== nothing
        # A top-level lazy branch keeps its parts as `_KernelBranch` metadata
        # (same lazy call semantics) so plate partial evaluation can split
        # lanes on a data-bound condition. In a plate cell its leaf arms also
        # carry their graphs (`branch_arms`, `_kernel_plate_branch_arms`).
        native, _ = _kernel_branch_callable(rhs, deps, known, mod;
                                            arms = branch_arms, split)
        return Expr(:call, GlobalRef(@__MODULE__, :_KernelSourceOp),
             Expr(:call, GlobalRef(Base, :Val), QuoteNode(deftoken)),
             Expr(:call, GlobalRef(Base, :Val), QuoteNode(form)), native,
             nothing, nothing, QuoteNode(mod))
    end
    reduction = _kernel_reduction_callable(rhs, deps, mod, known)
    if reduction !== nothing
        # A gathered generator sum keeps its parts as `_KernelReduction`
        # metadata (same call semantics) for the native plate lowering.
        return Expr(:call, GlobalRef(@__MODULE__, :_KernelSourceOp),
             Expr(:call, GlobalRef(Base, :Val), QuoteNode(deftoken)),
             Expr(:call, GlobalRef(Base, :Val), QuoteNode(form)), reduction,
             nothing, nothing, QuoteNode(mod))
    end
    native = Expr(:->, Expr(:tuple, deps...), _kernel_native_body(rhs, mod, known))
    if split && _kernel_expression_form(form)
        native = _kernel_split_callable(rhs, deps, native,
            _kernel_split_native_body(mod, known), _kernel_split_ignored_body(mod, known))
    end
    Expr(:call, GlobalRef(@__MODULE__, :_KernelSourceOp),
         Expr(:call, GlobalRef(Base, :Val), QuoteNode(deftoken)),
         Expr(:call, GlobalRef(Base, :Val), QuoteNode(form)),
         native, nothing, call_identity, call_capture_name, resolved_callable,
         QuoteNode(mod))
end

# Part bodies of a split expression: the same native rewrite as its whole
# body, with the kid placeholders among the closure's own names.
_kernel_split_native_body(mod, known) =
    (e, params) -> _kernel_native_body(e, mod, union(known, params))
_kernel_split_ignored_body(mod, known) = (e, params) -> begin
    names = union(known, params)
    _kernel_native_body(_kernel_ignore_throw_source(e, mod, names), mod, names)
end

# `(condition, then, else)` of a value-producing top-level lazy branch —
# `c ? a : b` / `if … elseif … else … end` (an `elseif` tail is the nested
# else arm), `a && b` (else `false`), `a || b` (then `true`) — or `nothing`.
# An `if` without `else` produces `nothing` on its inactive side and is not a
# value branch.
function _kernel_branch_parts(ex)
    ex = _kernel_branch_unwrap(ex)
    ex isa Expr || return nothing
    if ex.head in (:if, :elseif) && length(ex.args) == 3
        return (_kernel_branch_unwrap(ex.args[1]), ex.args[2], ex.args[3])
    elseif ex.head === :&& && length(ex.args) == 2
        return (_kernel_branch_unwrap(ex.args[1]), ex.args[2], false)
    elseif ex.head === :|| && length(ex.args) == 2
        return (_kernel_branch_unwrap(ex.args[1]), true, ex.args[2])
    end
    nothing
end

function _kernel_branch_unwrap(ex)
    ex isa Expr || return ex
    ex.head === :block || return ex
    statements = Any[arg for arg in ex.args if !(arg isa LineNumberNode)]
    length(statements) == 1 ? _kernel_branch_unwrap(only(statements)) : ex
end

# A tree of calls and qualified names has no local bindings or control flow.
_kernel_call_tree(x) = !(x isa Expr) ||
    (x.head in (:call, :.) && _all_of(_kernel_call_tree, x.args))

# One part of a branch recipe as a construction expression, plus the recipe
# arguments it consumes: a leaf is a closure over its own free ports (in
# recipe-argument order); a nested branch is a `_KernelBranch` consuming every
# argument. The condition is always a leaf (any branch inside it stays an
# inline lazy branch of that closure). `arms` mirrors the branch's nesting
# (`(; then_arm, else_arm)`, `_kernel_plate_branch_arms`): a leaf arm's entry
# is its graph's construction expression or `nothing`.
function _kernel_branch_callable(part, deps::Vector{Symbol}, known::Set{Symbol},
                                 mod; leaf::Bool = false,
                                 arms = nothing, split::Bool = false)
    parts = leaf ? nothing : _kernel_branch_parts(part)
    if parts === nothing
        read = Set(_kernel_free_ports(part, Set{Symbol}(deps)))
        ports = Symbol[d for d in deps if d in read]
        body = _kernel_native_body(part, mod, known)
        closure = Expr(:->, Expr(:tuple, ports...), body)
        # An arm leaf runs exactly when its lane takes it, so its split nodes
        # are evaluated at preparation on those lanes only. The condition is
        # read whole.
        if split && !leaf
            closure = _kernel_split_callable(part, ports, closure,
                _kernel_split_native_body(mod, known), _kernel_split_ignored_body(mod, known); mod)
        end
        return closure, ports
    end
    condition, then_side, else_side = parts
    positions(ports) = Tuple(findfirst(==(p), deps) for p in ports)
    call = Expr(:->, Expr(:tuple, deps...), _kernel_native_body(part, mod, known))
    cex, cports = _kernel_branch_callable(condition, deps, known, mod; leaf = true)
    then_arms = arms === nothing ? nothing : arms.then_arm
    else_arms = arms === nothing ? nothing : arms.else_arm
    tex, tports = _kernel_branch_callable(then_side, deps, known, mod;
        arms = then_arms isa NamedTuple ? then_arms : nothing, split)
    eex, eports = _kernel_branch_callable(else_side, deps, known, mod;
        arms = else_arms isa NamedTuple ? else_arms : nothing, split)
    val(ports) = Expr(:call, GlobalRef(Base, :Val), positions(ports))
    leaf_spec(entry) = entry isa NamedTuple || entry === nothing ? nothing :
        Expr(:call, GlobalRef(@__MODULE__, :_kernel_branch_arm_graph), entry)
    Expr(:call, GlobalRef(@__MODULE__, :_KernelBranch),
         val(cports), val(tports), val(eports), call, cex, tex, eex,
         leaf_spec(then_arms), leaf_spec(else_arms)), deps
end

# ---------------------------------------------------------------------------
# Data-only split nodes (`_KernelSplit`).
#
# Plate partial evaluation caches a cell recipe whose inputs are all bound
# data, but a recipe that mixes bound and live arguments ran whole in every
# cell, so a data-only subexpression written inside it (the log binomial
# coefficient of a count likelihood, `log(y)` of a positive family) was
# recomputed on every evaluation (todo `14jgmez`, the user's principle that
# RK precomputes all worthwhile work that depends only on data). Which
# arguments are bound is known only at preparation, so authoring records every
# subexpression that some binding could make data-only while the expression
# around it is not: a SPLIT NODE is a strict subexpression (a call, field read
# or index, as `_kernel_hoist_cell_invariants` lifts) that reads some but
# fewer of the expression's arguments than its nearest enclosing such
# subexpression, and does work worth caching. A separate decomposition with
# `factors=true` retains sums, indexed reads, eager broadcast operands and the
# broadcast operands of undotted array arithmetic for cell factor queries. For any bound set, the maximal
# data-only subexpressions are exactly the split nodes whose arguments are all
# bound and whose enclosing split node (or root) reads a live one.
#
# Only strict positions are entered: a branch, short-circuit, generator,
# closure, `let` or macro call keeps its own evaluation, so a node never runs
# where the authored expression would not (CONTRIBUTING.md, "Preserve
# lazy branches"); its whole enclosing call can still be a node. A dotted call
# keeps its nested dotted calls fused; its eager operands can be nodes. The
# decomposition is a function of the expression and its argument names alone,
# so preparation recomputes it from the recipe's retained source for the
# readable recipes of the parts it splits out.

# Calls no more expensive to recompute in a cell than to read from a cache: a
# subexpression made only of these (and names, literals, field reads and
# indexing) is not worth a cached array.
const _KERNEL_SPLIT_CHEAP = Set{Symbol}([
    :+, :-, :*, :/, :\, :muladd, :fma, :min, :max, :abs, :abs2, :inv, :ifelse,
    :<, :<=, :>, :>=, :(==), :!=, :!, :&, :|, :xor, :sign, :copysign, :flipsign,
    :zero, :one, :oftype, :convert, :float, :Float64, :Float32, :Float16, :Int,
    :Int64, :Int32, :Bool, :identity, :first, :last, :getindex, :getfield,
    :length, :size, :tuple, :(:)])

_kernel_split_callee_name(callee::Symbol) = callee
_kernel_split_callee_name(callee::GlobalRef) = callee.name
_kernel_split_callee_name(callee::Expr) =
    callee.head === :. && length(callee.args) == 2 && callee.args[2] isa QuoteNode &&
        callee.args[2].value isa Symbol ? callee.args[2].value : nothing
_kernel_split_callee_name(callee) = nothing

# Whether evaluating `ex` does work worth caching: a call other than the
# cheap ones above, with Julia's literal integer powers counted as cheap
# multiplications, an index that may gather an array, or a loop, generator
# or macro. Literal integer indices (notably tuple fields) stay cheap; other
# indices cannot be classified as scalar from syntax alone.
function _kernel_split_worthwhile(ex)
    ex isa Expr || return false
    ex.head in (:quote, :inert) && return false
    if _cell_index_source(ex)
        indices = ex.head === :ref ? ex.args[2:end] : ex.args[3:end]
        _any_of(index -> !(index isa Integer), indices) && return true
    end
    ex.head in (:generator, :comprehension, :typed_comprehension, :macrocall,
                :for, :while, :do) && return true
    if ex.head === :call && !isempty(ex.args)
        name = _kernel_split_callee_name(ex.args[1])
        if name === nothing
            return true
        elseif name === :^
            length(ex.args) == 3 && ex.args[3] isa Integer || return true
        else
            text = String(name)
            base = startswith(text, ".") && length(text) > 1 ? Symbol(text[2:end]) : name
            _symbol_in(base, _KERNEL_SPLIT_CHEAP) || return true
        end
        return _any_of(_kernel_split_worthwhile, ex.args[2:end])
    elseif ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
        name = _kernel_split_callee_name(ex.args[1])
        (name === nothing || !(_symbol_in(name, _KERNEL_SPLIT_CHEAP))) && return true
        return _any_of(_kernel_split_worthwhile, ex.args[2].args)
    end
    _any_of(_kernel_split_worthwhile, ex.args)
end

# Whether evaluating `ex` does the work of a matrix although each name in it is
# a cheap one: a solve `K \ y`, or a product, quotient or inverse of a
# transposed value (`X' * X`). Between numbers, `\` and `'` are hardly written.
function _kernel_split_matrix_work(ex)
    ex isa Expr || return false
    ex.head in (:quote, :inert) && return false
    if ex.head === :call && length(ex.args) > 1
        name = _kernel_split_callee_name(ex.args[1])
        name === :\ && return true
        (name === :* || name === :/ || name === :inv) &&
            _any_of(_kernel_split_transposed, @view(ex.args[2:end])) && return true
    end
    _any_of(_kernel_split_matrix_work, _kernel_split_children(ex))
end
_kernel_split_transposed(ex) = Meta.isexpr(ex, Symbol("'"), 1) || Meta.isexpr(ex, :call, 2) &&
    _symbol_in(_kernel_split_callee_name(ex.args[1]), (:adjoint, :transpose))

# A subexpression that can be evaluated on its own: a call (whose callee does
# not end in `!`), a field read, a dotted call or an index.
_kernel_split_liftable(ex) = ex isa Expr && (
    (ex.head === :call && !isempty(ex.args) && !_kernel_mutating_callee(ex.args[1])) ||
    (ex.head === :. && length(ex.args) == 2 &&
     (ex.args[2] isa QuoteNode ||
      (Meta.isexpr(ex.args[2], :tuple) && !_kernel_mutating_callee(ex.args[1])))) ||
    ex.head === :ref)

# The strict operand positions of `ex`, as `_kernel_lift_invariant_operands!`
# enters them, including eager operands of dotted calls.
function _kernel_split_children(ex)
    ex isa Expr || return ()
    head = ex.head
    if head === :call && !isempty(ex.args)
        _kernel_mutating_callee(ex.args[1]) && return ()
        return ex.args[2:end]
    elseif head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
        return (ex.args[1],)
    elseif _cell_dotted_call(ex) && !_kernel_mutating_callee(ex.args[1])
        return ex.args[2].args
    elseif head === :ref && !isempty(ex.args)
        return Any[ex.args[1],
                   (arg for arg in ex.args[2:end] if !_kernel_reads_index_bound(arg))...]
    elseif head === Symbol("'") && length(ex.args) == 1
        return (ex.args[1],)
    elseif head in (:tuple, :vect, :parameters)
        return Any[arg isa Expr && arg.head in (:(=), :kw) && length(arg.args) == 2 ?
                       arg.args[2] : arg for arg in ex.args]
    elseif head === :kw && length(ex.args) == 2
        return (ex.args[2],)
    elseif head in (:(::), :(...)) && !isempty(ex.args)
        return (ex.args[1],)
    end
    ()
end

# A closed call has no graph port to establish its invariance. A numerical
# rule supplies that contract even when inference cannot see through a foreign
# special function. Other calls need an inferred foldable scalar result.
_kernel_math_rule(f) = false
function _kernel_literal_scalar_call(ex, mod)
    mod isa Module && Meta.isexpr(ex, :call) && length(ex.args) > 1 || return false
    _all_of(x -> x isa Real && isbits(x), @view(ex.args[2:end])) || return false
    _kernel_split_worthwhile(ex) || return false
    head = ex.args[1]
    f = if head isa QuoteNode
        head.value isa Function || return false
        head.value
    else
        _kernel_constant_callable(mod, head) || return false
        _kernel_resolve_binding(mod, head)
    end
    _kernel_math_rule(f) && return true
    # Use the same cost test as arm preparation for a resolved literal call.
    # Base functions such as log fold on a written scalar in the closure.
    _shared_call_op(f) || return false
    signature = Tuple{map(typeof, ex.args[2:end])...}
    Core.Compiler.is_foldable(Base.infer_effects(f, signature)) || return false
    T = Core.Compiler.return_type(f, signature)
    T <: Real && isbitstype(T)
end

# An inlined endpoint calls its original recipe operations in a sequential
# let. Recognize a closed scalar recipe by its executable source, preserving
# the operation itself (including its argument order) for evaluation.
function _kernel_literal_let_call(rhs, mod, scoped)
    Meta.isexpr(rhs, :call) && length(rhs.args) > 1 || return false
    _all_of(x -> x isa Real && isbits(x), @view(rhs.args[2:end])) || return false
    head = rhs.args[1]
    if !(head isa QuoteNode && head.value isa _KernelSourceOp)
        return isdisjoint(scoped, all_symbols!(Set{Symbol}(), head)) &&
            _kernel_literal_scalar_call(rhs, mod)
    end
    op = head.value
    rec = _source_record(op.f)
    rec isa _KernelSource && _source_native(rec) === nothing &&
        isempty(_source_captures(rec)) && rec.companion !== nothing || return false
    ast = _program_expression(_native_generated_function(rec.companion))
    Meta.isexpr(ast, :->, 2) || return false
    body = without_line_numbers(ast.args[2])
    if Meta.isexpr(body, :let, 2) && Meta.isexpr(body.args[1], :block, 0)
        body = body.args[2]
    end
    Meta.isexpr(body, :return, 1) && (body = only(body.args))
    Meta.isexpr(body, :call) || return false
    params = _source_params(rec, length(rhs.args)-1)
    params === nothing && return false
    isdisjoint(params, all_symbols!(Set{Symbol}(), body.args[1])) || return false
    actuals = Dict(zip(params, rhs.args[2:end]))
    call = Expr(:call, body.args[1], (get(actuals, arg, arg) for arg in body.args[2:end])...)
    _kernel_literal_scalar_call(call, _kernel_endpoint_source_module(op))
end

# The closed scalar right-hand sides of an inlined endpoint's `let`, in lexical
# order, as split nodes appended to `found`; their indices, or `nothing` when a
# head binding is not a plain assignment. An endpoint inlines either as head
# bindings (`let x = f(2.0); ...`) or, as now, as body statements
# (`local x::Float64; x = f(2.0)`) beside its argument checks. Every name a
# statement binds or reads before a right-hand side is scoped for it.
function _kernel_split_let_literals!(found, root, portset, mod)
    kids = Int[]
    scoped = copy(portset)
    function binding!(name, rhs)
        if _kernel_literal_let_call(rhs, mod, scoped)
            push!(found, (rhs, Set{Symbol}(), Int[]))
            push!(kids, length(found))
        end
        push!(scoped, name)
    end
    for stmt in root.args[1].args
        stmt isa LineNumberNode && continue
        Meta.isexpr(stmt, :(=), 2) && stmt.args[1] isa Symbol || return nothing
        binding!(stmt.args[1], stmt.args[2])
    end
    body = root.args[2]
    for stmt in (Meta.isexpr(body, :block) ? body.args : Any[body])
        stmt isa LineNumberNode && continue
        if Meta.isexpr(stmt, :(=), 2)
            lhs = stmt.args[1]
            Meta.isexpr(lhs, :(::), 2) && (lhs = lhs.args[1])
            if lhs isa Symbol
                binding!(lhs, stmt.args[2])
                continue
            end
        end
        all_symbols!(scoped, stmt)
    end
    kids
end

_kernel_split_placeholder(index::Int) = Symbol("__rk_split_", index)

# Replace expressions by identity with their cached names or residual calls.
function _kernel_split_replace(ex, mapping::IdDict)
    haskey(mapping, ex) && return mapping[ex]
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    Expr(ex.head, Any[_kernel_split_replace(arg, mapping) for arg in ex.args]...)
end

function _kernel_split_unique!(seen::Base.IdSet{Any}, ex)
    ex isa Expr || return true
    ex in seen && return false
    push!(seen, ex)
    _all_of(arg -> _kernel_split_unique!(seen, arg), ex.args)
end

_cell_sum_source(ex) = ex isa Expr && ex.head === :call && length(ex.args) == 2 &&
    _kernel_split_callee_name(ex.args[1]) === :sum

_cell_index_source(ex) = ex isa Expr && (ex.head === :ref ||
    ex.head === :call && _kernel_split_callee_name(ex.args[1]) === :getindex)

# An operand of an undotted `+`, `-`, `*`, `/` or `\` that is a broadcast
# (`-((t ./ theta) .^ omega)`, `s * (a .+ b)`) or another such call
# (`s * a - a / s`): Base's elementwise array arithmetic reads it by name
# (`_cell_arithmetic_form`), so a cell computes it at its rows once it is
# outlined (`_cell_outline_nodes`). The call materializes a broadcast operand
# either way, so no fusion is lost.
_cell_arithmetic_call(ex) = ex isa Expr && ex.head === :call && !isempty(ex.args) &&
    _symbol_in(_kernel_split_callee_name(ex.args[1]), (:+, :-, :*, :/, :\))
_cell_arithmetic_operand(parent, child) = _cell_arithmetic_call(parent) &&
    (_cell_dotted(child) || _cell_arithmetic_call(child))

"""
    _kernel_split_nodes(ex, ports; factors = false) -> nothing | (; root, nodes)

The split nodes of authored expression `ex` over its ordered argument names
`ports`, or `nothing` when it has none. Each node, in post-order, is
`(; expr, own, direct, kids, body)`: its subexpression, the positions in
`ports` its whole subexpression reads and those it reads outside its kids, the
indices of its immediately nested nodes, and its subexpression with those kids
replaced by `_kernel_split_placeholder(kid)`. `root` has the same `direct`,
`kids` and `body` for the whole expression. A pure function of `ex` and
`ports` and the boundary policy: preparation recomputes it from a recipe's
source. `factors=true` adds sum, index and eager-operand boundaries while keeping
nested broadcasts fused. Ordinary partial evaluation uses the default.
"""
function _kernel_split_nodes(ex, ports::Vector{Symbol}; factors::Bool = false, mod = nothing)
    root = _kernel_branch_unwrap(ex)
    root isa Expr || return nothing
    _kernel_split_unique!(Base.IdSet{Any}(), root) || return nothing
    portset = Set{Symbol}(ports)
    free(e) = try
        Set{Symbol}(_kernel_free_ports(e, portset))
    catch err
        err isa ArgumentError || rethrow()
        nothing
    end
    reference = free(root)
    reference === nothing && return nothing
    found = Any[]
    failed = Ref(false)
    function walk(e, enclosing::Set{Symbol}, in_sum::Bool = false)
        kids = Int[]
        in_sum |= _cell_sum_source(e)
        children = factors && _cell_dotted_call(e) ? e.args[2].args :
            _kernel_split_children(e)
        for child in children
            child isa Expr || continue
            if _kernel_split_liftable(child)
                reads = free(child)
                reads === nothing && (failed[] = true; return kids)
                # Keep a sum and its operand as independent source functions
                # even when they read the same ports. Cell factor queries cut
                # here; ordinary execution still calls the original function.
                reduction = factors && (_cell_sum_source(e) || _cell_sum_source(child) ||
                    (in_sum && _cell_named_operand(e, child)) ||
                    (_cell_dotted(e) && !_cell_dotted(child)) ||
                    _cell_arithmetic_operand(e, child) ||
                    _cell_index_source(e) || _cell_index_source(child))
                fused_child = factors && _cell_dotted(e) && _cell_dotted(child)
                literal = isempty(reads) && !factors && _kernel_literal_scalar_call(child, mod)
                if !fused_child && (!isempty(reads) || literal) && issubset(reads, enclosing) &&
                   (reduction || (length(reads) < length(enclosing) &&
                                  (_kernel_split_worthwhile(child) ||
                                   !factors && _kernel_split_matrix_work(child))))
                    inner = walk(child, reads, in_sum)
                    push!(found, (child, reads, inner))
                    push!(kids, length(found))
                else
                    append!(kids, walk(child, reads, in_sum))
                end
            else
                append!(kids, walk(child, enclosing, in_sum))
            end
        end
        kids
    end
    root_kids = if mod isa Module && Meta.isexpr(root, :let, 2) && Meta.isexpr(root.args[1], :block)
        _kernel_split_let_literals!(found, root, portset, mod)
    else
        walk(root, reference)
    end
    root_kids === nothing && return nothing
    (failed[] || isempty(found)) && return nothing
    placeholders = Set{Symbol}(_kernel_split_placeholder(i) for i in eachindex(found))
    isempty(intersect(placeholders, all_symbols!(Set{Symbol}(), root))) ||
        return nothing
    positions(reads) = [i for (i, port) in enumerate(ports) if port in reads]
    function part(e, kids)
        mapping = IdDict{Any,Symbol}(found[k][1] => _kernel_split_placeholder(k)
                                     for k in kids)
        body = _kernel_split_replace(e, mapping)
        reads = free(body)
        reads === nothing && return nothing
        (; direct = positions(reads), kids = kids, body = body)
    end
    nodes = Any[]
    for (child, reads, kids) in found
        p = part(child, kids)
        p === nothing && return nothing
        push!(nodes, (; expr = child, own = positions(reads), p...))
    end
    top = part(root, root_kids)
    top === nothing && return nothing
    (; root = top, nodes)
end

# `(ports, root, nodes)`: the shape `_KernelSplit` carries as its type
# parameter and preparation checks a recomputed decomposition against.
_kernel_split_shape(ports, split) = (
    _tuple(ports), (_tuple(split.root.direct), _tuple(split.root.kids)),
    _tuple((_tuple(n.own), _tuple(n.direct), _tuple(n.kids)) for n in split.nodes))

# Wrap the closure expression `closure` of authored expression `ex` over
# `ports` in its `_KernelSplit` construction, or return it unchanged when `ex`
# has no split node. `body(e, params)` builds a part's function body (the
# native rewrite of `e`) for closure parameters `params`.
function _kernel_split_callable(ex, ports::Vector{Symbol}, closure, body,
                                ignorebody = nothing; mod = nothing)
    # The ordinary decomposition never depends on `mod`. Closed literal calls
    # form a separate one, read only once an arm is selected.
    split = _kernel_split_nodes(ex, ports)
    literals = nothing
    if mod !== nothing
        closed = _kernel_split_nodes(ex, ports; mod)
        if closed !== nothing && any(n -> isempty(n.own), closed.nodes)
            literals = _kernel_split_expression(closed, ports, closure, body, ignorebody, nothing)
        end
    end
    factors = _kernel_split_nodes(ex, ports; factors = true)
    split === nothing && factors === nothing && literals === nothing && return closure
    # Both decompositions retain their error-policy companions. Bound partial
    # evaluation's residual parts, like factor parts, must remain eligible for
    # native row analysis without confusing checked and ignore-mode bodies.
    extra = factors === nothing ? nothing :
        _kernel_split_expression(factors, ports, closure, body, ignorebody, nothing)
    # Factor-only boundaries are not candidates for ordinary partial
    # evaluation. Retain its original decomposition, including no nodes.
    split === nothing && (split = (; nodes = Any[],
        root = (; direct = collect(eachindex(ports)), kids = Int[],
                  body = _kernel_branch_unwrap(ex))))
    _kernel_split_expression(split, ports, closure, body, ignorebody, extra, literals)
end

function _kernel_split_expression(split, ports, closure, body, ignorebody, factors, literals = nothing)
    function lambda(params, e, rewrite = body)
        Expr(:->, Expr(:tuple, params...), rewrite(e, params))
    end
    kid_names(kids) = Symbol[_kernel_split_placeholder(k) for k in kids]
    wholes = Any[lambda(ports[n.own], n.expr) for n in split.nodes]
    splits = Any[isempty(n.kids) ? nothing :
                 lambda(vcat(ports[n.direct], kid_names(n.kids)), n.body)
                 for n in split.nodes]
    root = lambda(vcat(ports[split.root.direct], kid_names(split.root.kids)),
                  split.root.body)
    ignored = if ignorebody === nothing
        nothing
    else
        iw = Expr(:tuple, (lambda(ports[n.own], n.expr, ignorebody) for n in split.nodes)...)
        ip = Expr(:tuple, (isempty(n.kids) ? nothing :
            lambda(vcat(ports[n.direct], kid_names(n.kids)), n.body, ignorebody)
            for n in split.nodes)...)
        ir = lambda(vcat(ports[split.root.direct], kid_names(split.root.kids)),
                    split.root.body, ignorebody)
        Expr(:tuple, Expr(:(=), :wholes, iw), Expr(:(=), :splits, ip), Expr(:(=), :root, ir))
    end
    Expr(:call, GlobalRef(@__MODULE__, :_KernelSplit),
         Expr(:call, GlobalRef(Base, :Val), QuoteNode(_kernel_split_shape(ports, split))),
         closure, Expr(:tuple, wholes...), Expr(:tuple, splits...), root, ignored, factors, literals)
end

# The parts of a generator sum as a `_KernelReduction` construction
# expression, or `nothing`: a top-level `sum(term for j in iterator; init = x)`
# without a filter (a filter can skip the term, and with it the gather index,
# which the dose-outer check evaluates at every cell) whose term either
# evaluates a call `get(A, K, D)` of Base's `get` unconditionally — reached
# through eager call arguments only — with an `A` that does not read `j` (a
# gathered sum), or is plain arithmetic (`_kernel_fold_arithmetic`, a
# gather-free sum, which has no gather parts).
function _kernel_reduction_callable(rhs, deps::Vector{Symbol}, mod,
                                    known::Set{Symbol} = Set{Symbol}(deps))
    mod isa Module || return nothing
    parts = _kernel_generator_sum_parts(rhs)
    parts === nothing && return nothing
    parts.condition === nothing || return nothing
    variable = parts.variable
    gather = _kernel_reduction_gather(parts.term, variable, mod)
    gather === nothing && !_kernel_fold_arithmetic(parts.term, mod, known) &&
        return nothing
    portset = Set{Symbol}(deps)
    function own(ex, known)
        read = Set(_kernel_free_ports(ex, known))
        Symbol[d for d in deps if d in read]
    end
    positions(ports) = Expr(:call, GlobalRef(Base, :Val),
                            Tuple(findfirst(==(p), deps) for p in ports))
    accumulator = _kernel_gensym(:reduction_sum)
    element = _kernel_gensym(:reduction_element)
    bind(body) = Expr(:let, Expr(:(=), variable, element), body)
    add(term) = Expr(:call, GlobalRef(Base, :add_sum), accumulator, term)
    closure(formals, body) = Expr(:->, Expr(:tuple, formals...),
                                  _kernel_native_body(body, mod, known))
    iterator_ports = own(parts.iterator, portset)
    init_ports = own(parts.init, portset)
    fold = (positions(iterator_ports), positions(init_ports))
    calls = (closure(deps, rhs),
             closure(iterator_ports, parts.iterator),
             closure(init_ports, parts.init),
             closure(Any[accumulator, element, deps...], bind(add(parts.term))))
    if gather === nothing
        return Expr(:call, GlobalRef(@__MODULE__, :_KernelReduction), fold...,
                    Expr(:call, GlobalRef(Base, :Val), ()),
                    Expr(:call, GlobalRef(Base, :Val), ()),
                    calls..., nothing, nothing, nothing, nothing)
    end
    path, source, index, default = gather
    source_ports = own(source, portset)
    index_ports = own(index, setdiff(portset, (variable,)))
    gathered = _kernel_gensym(:reduction_gathered)
    Expr(:call, GlobalRef(@__MODULE__, :_KernelReduction), fold...,
         positions(index_ports), positions(source_ports), calls...,
         closure(Any[element, index_ports...], bind(index)),
         closure(source_ports, source),
         closure(Any[accumulator, element, gathered, deps...],
                 bind(add(_kernel_replace_at(parts.term, path, gathered)))),
         closure(Any[accumulator, element, deps...],
                 bind(add(_kernel_replace_at(parts.term, path, default)))))
end

# Whether a generator sum's term is plain arithmetic that a loop across cells
# vectorizes: literals, names, field reads, indexing, and calls of Base's
# arithmetic, comparison, `min`/`max`/`abs`/`ifelse` and small literal powers,
# which Julia lowers to multiplications. A cell of such terms runs fold-outer
# (`_lower_plate_reduction_native(::Val{:sum}, ...)`). Any other call, such as
# `exp`, `sqrt` (whose domain check stays scalar) or a helper, costs the same
# or more per cell fold-outer, so it keeps the cell loop. A callee that is a
# port or an authored local is not Base's function.
const _KERNEL_FOLD_ARITHMETIC = (+, -, *, /, muladd, fma, min, max, abs, abs2,
                                 inv, ifelse, <, <=, >, >=, ==, !=)
_kernel_fold_arithmetic(ex, mod::Module, known::Set{Symbol}) =
    ex isa Union{Symbol,Number}
function _kernel_fold_arithmetic(ex::Expr, mod::Module, known::Set{Symbol})
    if ex.head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
        return _kernel_fold_arithmetic(ex.args[1], mod, known)
    end
    operands = ex.head === :ref ? ex.args :
               ex.head === :call ? ex.args[2:end] : return false
    _any_of(arg -> arg isa Expr && arg.head in (:parameters, :kw, :...), operands) &&
        return false
    if ex.head === :call
        callee = ex.args[1]
        _native_callee_shadowed(callee, known) && return false
        f = _kernel_resolve_binding(mod, callee)
        if f === (^)
            length(operands) == 2 && operands[2] isa Int && -2 <= operands[2] <= 3 ||
                return false
        else
            _any_of(g -> f === g, _KERNEL_FOLD_ARITHMETIC) || return false
        end
    end
    _all_of(arg -> _kernel_fold_arithmetic(arg, mod, known), operands)
end

# The first `get(A, K, D)` call of Base's `get` in `term` that every evaluation
# of `term` evaluates (the path from `term` crosses only call arguments) and
# whose `A` does not mention `variable`, as `(path, A, K, D)`; `nothing` if none.
function _kernel_reduction_gather(term, variable::Symbol, mod::Module)
    if term isa Expr && term.head === :call
        callee = term.args[1]
        if length(term.args) == 4 && _kernel_is_base_get(callee, mod) &&
           !any(arg -> arg isa Expr && arg.head in (:parameters, :kw, :...),
                term.args[2:end]) &&
           !_kernel_mentions(term.args[2], variable)
            return ((), term.args[2], term.args[3], term.args[4])
        end
        for position in 2:length(term.args)
            found = _kernel_reduction_gather(term.args[position], variable, mod)
            found === nothing && continue
            return ((position, found[1]...), Base.tail(found)...)
        end
    end
    nothing
end

_kernel_is_base_get(callee, mod::Module) =
    (callee === :get || callee == :(Base.get) || callee == GlobalRef(Base, :get)) &&
    _kernel_resolve_binding(mod, callee) === Base.get

_kernel_mentions(ex, name::Symbol) = ex === name ||
    (ex isa Expr && !(ex.head in (:quote, :inert)) &&
     _any_of(arg -> _kernel_mentions(arg, name), ex.args))

function _kernel_replace_at(ex, path::Tuple, replacement)
    isempty(path) && return replacement
    args = copy(ex.args)
    args[first(path)] = _kernel_replace_at(args[first(path)], Base.tail(path), replacement)
    Expr(ex.head::Symbol, args...)
end

function _kernel_nested_endpoint_deps(rhs, deps::Vector{Symbol}, known::Set{Symbol},
                                      mod, nested_specs::Dict{Symbol,Any})
    rhs isa Expr && rhs.head === :call && !isempty(rhs.args) || return deps
    callee = rhs.args[1]
    generated = callee isa Symbol ? get(nested_specs, callee, nothing) : nothing
    spec = generated isa KernelSpec ? generated :
           (mod isa Module && !_native_callee_shadowed(callee, known) ? _kernel_resolve_binding(mod, callee) : nothing)
    spec isa KernelSpec || return deps
    signature = getfield(spec, :call_signature)
    signature isa _KernelEndpointCallSignature || return deps
    implicit, explicit = typeof(signature).parameters
    args = rhs.args[2:end]
    length(args) == length(explicit) || throw(ArgumentError(
        "endpoint application expects $(length(explicit)) explicit argument(s) " *
        "($(_join_text(explicit, ", "))), got $(length(args))"))
    _all_of(arg -> arg isa Symbol && arg in known, args) || throw(ArgumentError(
        "endpoint application arguments must be named caller ports"))
    for name in implicit
        _symbol_in(name, known) || throw(ArgumentError(
            "endpoint application needs implicit owner port :$name in the caller graph"))
    end
    Symbol[implicit...; args...]
end

# `@node(expr)` recipe-node promotion, used by `_kernel_expand`. Kept HERE (ahead of
# `_kernel_expand`, not in kernel_stateful.jl) because authoring.jl loads first and a
# `@doc`-embedded `@kernel` expands at load time — a forward ref would be undefined.

# Is a macrocall head NAMED `@node` (bare or module-qualified)? A SYNTACTIC CANDIDATE
# only — identity (the genuine RK `@node` binding vs a foreign `Evil.@node`) is
# confirmed via `_kernel_resolve_binding`.
_kernel_is_node_macro(m) =
    m === Symbol("@node") ||
    (m isa Expr && m.head === :(.) && length(m.args) >= 2 &&
        m.args[2] == QuoteNode(Symbol("@node")))

# Any `@node(...)` CANDIDATE (by name) anywhere in `x`?
_kernel_has_node_marker(x) =
    x isa Expr && (
        (x.head === :macrocall && !isempty(x.args) && _kernel_is_node_macro(x.args[1])) ||
        _any_of(_kernel_has_node_marker, x.args))

# Resolve a callee/macro-head AST (`name`, `Mod.name`, `Mod.Sub.name`, or a `GlobalRef`) to its
# BINDING VALUE in `mod`, or `nothing`. A qualified name resolves its owner first, at any depth.
# Reads bindings and opted-in structural graph constructors, never ordinary
# Julia calls — inside the compiler boundary.
_kernel_resolve_binding(::Module, callee::GlobalRef) =
    _kernel_global_binding(callee.mod, callee.name)

# Compiler integrations can reconstruct an authored graph from a printable
# constructor expression. This is an opt-in structural operation, not Julia
# evaluation: the default resolves no calls, and a specialization must decode
# only its own static syntax and return a KernelSpec (or nothing). Active
# arguments belong to the outer graph application, never this constructor.
Base.@nospecializeinfer _kernel_resolve_graph_constructor(
    @nospecialize(f), @nospecialize(arguments), mod::Module) = nothing

# Before Julia 1.12 even probing a name supplied by `using` can pin the
# import in the provider. Read the holder as source canonicalization does: a
# name in a kernel's text can be an input or a local, which the author's module
# must still be able to define (`schedule = ...` after a kernel of `schedule`).
function _kernel_global_binding(mod, name, default = nothing; constant = false)
    holder = _binding_holder(mod, name)
    holder === nothing && return default
    isdefined(holder, name) && (!constant || isconst(holder, name)) ?
        getglobal(holder, name) : default
end

function _kernel_name_value(mod, name, default = nothing)
    bindings = _kernel_expansion_bindings(mod)
    bindings !== nothing && haskey(bindings, name) && return getfield(bindings, name)
    _kernel_global_binding(mod, name, default)
end

function _kernel_resolve_binding(mod::Module, callee)
    if callee isa Symbol
        _kernel_name_value(mod, callee)
    elseif _kernel_is_kernel_argument(callee)
        # A kernel spliced into a body (`$child(x)`) is that kernel, so its
        # call lowers as a named child's does. As a runtime application it was
        # prepared at its first call, inside a differentiated caller too, where
        # native Enzyme refused it (snag ad-kernel-by-bar-10aff382).
        callee
    elseif Meta.isexpr(callee, :call) && !isempty(callee.args)
        f = _kernel_resolve_binding(mod, first(callee.args))
        spec = if _runtime_expansion() === nothing
            Base.invokelatest(_kernel_resolve_graph_constructor, f, callee.args[2:end], mod)
        else
            _runtime_call(_kernel_resolve_graph_constructor, f, callee.args[2:end], mod)
        end
        spec isa KernelSpec ? spec : nothing
    elseif callee isa Expr && callee.head === :(.) && length(callee.args) == 2 &&
           callee.args[2] isa QuoteNode
        outerval = _kernel_resolve_binding(mod, callee.args[1])
        inner = callee.args[2].value
        if outerval isa Module
            inner isa Symbol ? _kernel_global_binding(outerval, inner) : nothing
        elseif outerval isa Union{_KernelObjectSkeleton,KernelObjectSpec}
            inner in kernel_endpoint_names(outerval) ? getproperty(outerval, inner) : nothing
        else
            nothing
        end
    else
        nothing
    end
end

# Code from which lifting an `@node` OUT would change semantics: either CONTROL-
# DEPENDENT (branch/loop — the node would become unconditional in the static graph) or
# a DEFERRED/LEXICAL scope (lambda/function/do/let/quote — the node would escape a local
# binding it references, an accidental capture). A genuine `@node` beneath any of these
# is rejected, never silently hoisted. (Syntactic only — no Julia IR inference.)
_kernel_is_nonstraight(ex::Expr) = _kernel_is_scope_expr(ex) || ex.head in (:if, :(&&), :(||), :quote)

# The names that the straight-line code of `ex` assigns or, with `deep`, that any part of it binds: parameters
# and loop variables too. A name counts as often as it is bound. `label`: `ex` stands in a tuple, `(k = 1,)`.
function _kernel_binders!(out::Vector{Symbol}, ex, deep::Bool, label::Bool = false)
    ex isa Expr || return out
    ex.head in (:quote, :inert) && return out
    bound = Set{Symbol}()
    if !deep && _kernel_is_nonstraight(ex)
        # The name of a function is set where the function stands.
        ex.head in (:function, :(=)) && _kernel_function_name!(bound, ex.args[1])
        return append!(out, bound)
    end
    if ex.head === :(=) ? !label : _plan_update_head(ex.head)
        _kernel_assignment_names!(bound, ex.args[1])
        deep && _kernel_is_method_signature(ex.args[1]) && _kernel_function_parameters!(bound, ex.args[1])
    elseif ex.head in (:(->), :function)
        _kernel_function_parameters!(bound, ex.args[1])
    elseif ex.head === :try && ex.args[2] isa Symbol
        push!(bound, ex.args[2])
    end
    append!(out, bound)
    _each(a -> _kernel_binders!(out, a, deep, ex.head in (:tuple, :parameters)), ex.args)
    out
end

# `ex` with other names, or values, for some that it reads. Fields and keywords keep theirs: `(; k)` becomes `(; k = new)`.
_kernel_rename_reads(ex, names::Dict{Symbol}) =
    _rename_variables(s -> get(names, s, s), ex, true)

function _rename_variables(rename::F, ex, preserve_labels::Bool, label::Bool = false) where {F}
    ex isa Symbol && return rename(ex)
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    renamed(a, inside = false) = _rename_variables(rename, a, preserve_labels, inside)
    if preserve_labels && (ex.head === :kw || ex.head === :(=) && label)
        return Expr(ex.head, ex.args[1], renamed(ex.args[2]))
    elseif preserve_labels && Meta.isexpr(ex, :., 2) && !(ex.args[2] isa Expr)
        return Expr(:., renamed(ex.args[1]), ex.args[2])
    elseif preserve_labels && ex.head === :parameters
        args = Any[]
        for arg in ex.args
            value = renamed(arg, true)
            push!(args, arg isa Symbol && value !== arg ? Expr(:kw, arg, value) : value)
        end
        return Expr(:parameters, args...)
    end
    # Collect into Any directly. Widening a mapped array for each different
    # embedded plate call took a fifth of a large program's preparation.
    Expr(ex.head, Any[renamed(a, ex.head === :tuple) for a in ex.args]...)
end

# The parts of `ex` that become statements of their own before the one they stand in: each `plate` and `@node`.
function _kernel_lifted_parts!(parts::Vector{Any}, ex, mod, locals)
    ex isa Expr || return parts
    if Meta.isexpr(ex, :do, 2)
        _kernel_call_binding(mod, ex.args[1], locals) === plate && push!(parts, ex)
        return parts
    elseif ex.head === :macrocall && mod isa Module && _kernel_is_node_macro(ex.args[1]) &&
           _kernel_resolve_binding(mod, ex.args[1]) === var"@node"
        push!(parts, ex.args[end])
        return parts
    end
    _kernel_is_nonstraight(ex) || _each(a -> _kernel_lifted_parts!(parts, a, mod, locals), ex.args)
    parts
end

# The statements of a block, with those of the blocks that stand in it as statements.
function _kernel_block_steps!(steps::Vector{Any}, ex)
    Meta.isexpr(ex, :block) ? _each(a -> _kernel_block_steps!(steps, a), ex.args) : _kernel_is_line(ex) || push!(steps, ex)
    steps
end

# A `plate` or `@node` becomes a statement of its own before the one it stands in. In
#
#     total = begin
#         k = length(y)
#         sum(plate(x) do v v * k end)
#     end
#
# it would leave the block that sets `k`, and read an input `k` of the kernel in its place, or nothing. So the
# statements of such a block go before it, each name under a new one that nothing else has. That needs plain
# assignments that set each name once and write into no array. Any other block is refused. A `let` is such a block too.
function _kernel_unfold_blocks(block, mod, locals)
    Meta.isexpr(block, :block) || return block
    result = Any[]
    for statement in block.args
        _kernel_unfold_block!(result, statement, mod, locals)
    end
    length(result) == length(block.args) ? block : Expr(:block, result...)
end
function _kernel_unfold_block!(result, statement, mod, locals)
    whole = Meta.isexpr(statement, :return, 1) ? 1 : Meta.isexpr(statement, :(=), 2) ? 2 : 0
    whole == 0 && return push!(result, statement)
    body = statement.args[whole]
    scoped = Meta.isexpr(body, :let, 2)
    parts = _kernel_lifted_parts!(Any[], scoped ? body.args[2] : body, mod, locals)
    scoped && filter!(part -> Meta.isexpr(part, :do), parts)
    isempty(parts) && return push!(result, statement)
    steps = _kernel_block_steps!(Any[], scoped ? Expr(:block, body.args...) : body)
    names = Set{Symbol}()
    _each(step -> union!(names, _kernel_binders!(Symbol[], step, false)), steps)
    read = Symbol[]
    _each(part -> union!(read, _kernel_free_ports(part, names)), parts)
    scoped || !isempty(read) || return push!(result, statement)
    # The last statement gives the value, also as `s = value`.
    Meta.isexpr(steps[end], :(=), 2) && steps[end].args[1] isa Symbol && (steps[end] = steps[end].args[2])
    if !((scoped || Meta.isexpr(body, :block)) && _kernel_plain_steps(steps, mod, names, locals) &&
         !_any_of(name -> name in read, _kernel_binders!(Symbol[], steps[end], false)))
        set = isempty(read) ? sort!(collect(names)) : read
        shown = join(("`$name`" for name in set), ", ", " and ")
        throw(ArgumentError(string("@kernel: `", _kernel_shown_statement(statement), "` sets ", shown,
            isempty(read) ? " in a `let` with a `plate`" : " and has a `plate` or `@node` that reads $(length(set) == 1 ? "it" : "them")",
            ". A `plate` and a `@node` are computed before the statement they stand in. Give ", shown,
            " a line of $(length(set) == 1 ? "its" : "their") own in the kernel, before this one.")))
    end
    given = Dict{Symbol,Symbol}()
    for step in steps[1:end-1]
        value = _kernel_rename_reads(step.args[2], given)
        for name in _kernel_assignment_names!(Set{Symbol}(), step.args[1])
            given[name] = _kernel_gensym(name)
        end
        _kernel_unfold_block!(result, Expr(:(=), _kernel_rename_reads(step.args[1], given), value), mod, locals)
    end
    value = _kernel_rename_reads(steps[end], given)
    _kernel_unfold_block!(result, Expr(statement.head::Symbol, statement.args[1:whole-1]..., value), mod, locals)
end
# Whether each step but the last is a plain assignment that can be a statement of the kernel: it sets names that
# nothing else in the block binds, no step writes into an array of another one, and none has a function that reads
# what a later one sets: it can be called after that.
function _kernel_plain_steps(steps, mod, names, locals)
    counts, later = _kernel_binders!(Symbol[], Expr(:block, steps...), true), Set{Symbol}()
    once(name) = name isa Symbol && count(==(name), counts) == 1
    for k in length(steps):-1:1
        step = steps[k]
        isempty(_written_values(step, mod, names)) && !_kernel_function_reads(step, later, mod, locals) || return false
        k == length(steps) && continue
        Meta.isexpr(step, :(=), 2) || return false
        target = Meta.isexpr(step.args[1], :(::), 2) ? step.args[1].args[1] : step.args[1]
        Meta.isexpr(target, :tuple) ? _all_of(once, target.args) : once(target) || return false
        set = _kernel_assignment_names!(Set{Symbol}(), target)
        Meta.isexpr(step.args[2], :(->)) && !isempty(_kernel_free_ports(step.args[2], set)) && return false
        union!(later, set)
    end
    true
end
# Whether a function in `ex` reads one of `names`. The cells of a `plate` are computed where it stands.
_kernel_function_reads(ex, names, mod, locals) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head in (:(->), :function) || ex.head === :(=) && _kernel_is_method_signature(ex.args[1]) ?
        !isempty(_kernel_free_ports(ex, names)) :
     Meta.isexpr(ex, :do, 2) && _kernel_call_binding(mod, ex.args[1], locals) === plate ?
        _kernel_function_reads(ex.args[1], names, mod, locals) :
     _any_of(a -> _kernel_function_reads(a, names, mod, locals), ex.args))

# Promote every GENUINE RK `@node(expr)` in a recipe block into a distinct hygienic
# recipe node immediately before its enclosing statement, replacing each occurrence
# with its node name. Three soundness rules
# (RK 2026-08-26): (a) IDENTITY-AWARE — a foreign `@node` (e.g. `Evil.@node`) sharing
# only the name is NOT promoted, it is left to expand as its own macro; (b) COLLISION-
# FREE — the generated name is a `gensym`, so it cannot alias an authored port; (c) a
# genuine `@node` in a NON-straight-line (branch/loop) context is REJECTED rather than
# silently made unconditional. Returns the SAME block object (byte-identical) when
# nothing is promoted. `mod === nothing` (no definition module) never promotes.
function _kernel_lift_nodes(block, mod)
    (block isa Expr && block.head === :block) || return block
    _kernel_has_node_marker(block) || return block
    result = Expr(:block)
    is_rk_node = head -> mod isa Module && _kernel_resolve_binding(mod, head) === var"@node"
    local rewrite
    rewrite = function (x, straight::Bool)
        x isa Expr || return x
        if x.head === :macrocall && !isempty(x.args) && _kernel_is_node_macro(x.args[1])
            if is_rk_node(x.args[1])
                straight || throw(ArgumentError(
                    "@node is only valid in a straight-line recipe context — not beneath a " *
                    "branch/loop (?:/if/&&/||/for/while/try) or a deferred/lexical scope " *
                    "(->/function/do/let/quote), whose local bindings a hoisted node would " *
                    "escape. Increment 1 rejects it rather than silently changing semantics."))
                inner = rewrite(x.args[end], straight)      # nested @node promoted first
                nm = _kernel_gensym(:node)
                push!(result.args, Expr(:(=), nm, inner))
                return nm
            else
                # a foreign `@node` by name only — leave it for its own macro to expand.
                return Expr(x.head, Any[rewrite(a, straight) for a in x.args]...)
            end
        end
        sub = _kernel_is_nonstraight(x) ? false : straight
        Expr(x.head, Any[rewrite(a, sub) for a in x.args]...)
    end
    for statement in block.args
        # Emit dependencies after earlier definitions and before their consumer.
        rewritten = rewrite(statement, true)
        push!(result.args, rewritten)
    end
    length(result.args) == length(block.args) ? block : result
end

# `ex` with each `plate` as a dotted call, `(v -> cell).(xs)`, which has the same cells. For code that its
# statement does not run once: an arm of a branch, a loop, a function. A `plate` there is no region of the graph,
# and stays lazy.
function _kernel_deferred_plates(ex, mod, locals)
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    if Meta.isexpr(ex, :do, 2)
        callee = _kernel_call_binding(mod, ex.args[1], locals)
        callee === scan && return ex
        if callee === plate
            cell = _kernel_deferred_plates(ex.args[2], mod, locals)
            inputs = Any[_kernel_deferred_plates(a, mod, locals) for a in ex.args[1].args[2:end]]
            return Expr(:., _owned_deferred_cell(cell, mod, locals), Expr(:tuple, inputs...))
        end
    end
    Expr(ex.head, Any[_kernel_deferred_plates(a, mod, locals) for a in ex.args]...)
end

# Lift a plate used as a sub-expression into a named region in the same
# straight-line scope. Deferred and lazy scopes keep theirs as a dotted call; a
# plate's own body is processed recursively when its scalar graph is constructed.
function _kernel_lift_plate_expressions(statements, mod, locals)
    result = Any[]
    for statement in statements
        lifted = Any[]
        # A name that the code itself gives to something else is not this `plate`.
        deferred(ex) = _kernel_deferred_plates(ex, mod, _push_each!(Set{Symbol}(locals), _kernel_binders!(Symbol[], ex, true)))
        rewrite(@nospecialize(ex), root = false) = ex
        function rewrite(ex::Expr, root = false)
            if ex.head === :do && length(ex.args) == 2
                callee = _kernel_call_binding(mod, ex.args[1], locals)
                if callee === plate
                    root && return ex
                    name = _kernel_gensym(:nested_plate)
                    push!(lifted, Expr(:(=), name, ex))
                    return name
                end
                return callee === scan ? ex : deferred(ex)
            elseif ex.head in (:if, :(&&), :(||))
                # The condition runs whenever the statement does.
                return Expr(ex.head, rewrite(ex.args[1]), Any[deferred(a) for a in ex.args[2:end]]...)
            end
            _kernel_is_nonstraight(ex) && return deferred(ex)
            Expr(ex.head, (rewrite(arg) for arg in ex.args)...)
        end
        rewritten = if statement isa Expr && statement.head === :(=)
            Expr(:(=), statement.args[1], rewrite(statement.args[2], true))
        else
            statement
        end
        append!(result, lifted)
        push!(result, rewritten)
    end
    result
end

# Lift a recognized reduction of a plate, such as `sum(identity, p)` of a name `p`
# that a `plate(...)` statement of the same body defines, out of a larger
# straight-line expression (`scale^2 * sum(terms)`) into a statement of its
# own, so that the plate sums its cells as it computes them instead of
# storing them (`_authored_plate_total_recipe` reads a fold only as a whole
# statement). The total is the statement form's, bit for bit; against reducing
# the stored cells as a vector, only the rounding of the reduction can differ.
# Each plate keeps at most one fold statement, which that selection requires:
# every occurrence of one fold of `p` reads the same statement, an existing
# untyped `name = sum(p)` included. A plate folded by more than one function,
# or by a statement with a declared type or the returned value, keeps its
# folds where they are. Branches, loops and other deferred scopes stay intact.
function _kernel_lift_plate_folds(statements, mod, locals)
    mod === nothing && return statements
    assignment(st) = st isa Expr && st.head === :(=)
    named(lhs) = lhs isa Symbol ? lhs :
        Meta.isexpr(lhs, :(::), 2) && lhs.args[1] isa Symbol ? lhs.args[1] : nothing
    function plate_call(ex)
        call = Meta.isexpr(ex, :do, 2) ? ex.args[1] : ex
        _kernel_call_binding(mod, call, locals) === plate
    end
    plates = Set{Symbol}()
    for st in statements
        assignment(st) || continue
        name = named(st.args[1])
        name !== nothing && plate_call(st.args[2]) && push!(plates, name)
    end
    isempty(plates) && return statements
    # A nested fold becomes its own recipe. Keep the actual call as its
    # key: a local callable can shadow one spelling of a module binding, and
    # a seed or mapper can change the result.
    function fold_function(ex)
        Meta.isexpr(ex, :call) && length(ex.args) >= 2 &&
            _symbol_in(last(ex.args), plates) || return nothing
        function resolve(arg)
            _kernel_constant_callable(mod, arg) || return nothing
            arg isa GlobalRef ? getglobal(arg.mod, arg.name) : _kernel_resolve_binding(mod, arg)
        end
        _plate_fold_call(ex, resolve) === nothing ? nothing : ex
    end
    # The folds of each plate, whole statements and sub-expressions alike.
    folds = Dict{Symbol,Set{Any}}()
    whole = Dict{Tuple{Any,Symbol},Symbol}()
    blocked = Set{Symbol}()
    function collect!(ex)
        ex isa Expr || return
        f = fold_function(ex)
        f === nothing || push!(get!(Set{Any}, folds, last(ex.args)::Symbol), f)
        _kernel_is_nonstraight(ex) && return
        foreach(collect!, ex.args)
    end
    for st in statements
        assignment(st) || continue
        collect!(st.args[2])
        f = fold_function(st.args[2])
        f === nothing && continue
        # `fold_function` accepts only a plate's name as the last argument.
        # Asserting it keeps the Symbol lookups typed on Julia 1.10, where
        # an untyped key compiles comparisons a package's own Symbol
        # comparison invalidates.
        plate_name = last(st.args[2].args)::Symbol
        st.args[1] isa Symbol && st.args[1] !== _KERNEL_RETURN_PORT ?
            (whole[(f, plate_name)] = st.args[1]) : push!(blocked, plate_name)
    end
    liftable(p::Symbol) = !(p in blocked) && length(get(folds, p, ())) == 1
    any(liftable, plates) || return statements
    result = Any[]
    for st in statements
        lifted = Any[]
        function rewrite(ex, root = false)
            ex isa Expr || return ex
            f = fold_function(ex)
            if f !== nothing && !root && liftable(last(ex.args)::Symbol)
                key = (f, last(ex.args)::Symbol)
                name = get(whole, key, nothing)
                if name === nothing
                    name = whole[key] = _kernel_gensym(:plate_fold)
                    push!(lifted, Expr(:(=), name, ex))
                end
                return name
            end
            _kernel_is_nonstraight(ex) && return ex
            Expr(ex.head, (rewrite(arg) for arg in ex.args)...)
        end
        rewritten = assignment(st) ?
            Expr(:(=), st.args[1], rewrite(st.args[2], true)) : st
        append!(result, lifted)
        push!(result, rewritten)
    end
    result
end

# Error messages quote a statement as the user wrote it, type annotations
# included, without the places it was written at. `Base.remove_linenums!` keeps
# the place of a macro call such as `@.`.
_kernel_shown_statement(ex) = _display_expr(ex)

function _kernel_forward_read(statement, name::Symbol, definition)
    line = string("`", _kernel_shown_statement(statement), "` reads `", name, "`, which ",
        definition === nothing ? "no statement above it defines" :
            string("a later statement defines (`", _kernel_shown_statement(definition), "`)"))
    throw(ArgumentError(string("@kernel: ", line,
        ". Statements are read in order, as in Julia: move the definition of `", name,
        "` above this statement, or declare `", name, "` as an input above it.")))
end

function _kernel_check_definition_order(entries, signature_inputs, known::Set{Symbol},
                                        sources::Dict{Int,Any} = Dict{Int,Any}())
    defined = Set{Symbol}(name for (name, _) in signature_inputs)
    # `sources` maps an entry's index to the statement as written.
    shown(index) = haskey(sources, index) ? sources[index] :
        (entry = entries[index];
         entry[1] === :input ? entry[2] :
         Expr(:(=), length(entry[2]) == 1 ? entry[2][1][1] :
                    Expr(:tuple, (name for (name, _) in entry[2])...), entry[3]))
    for (index, entry) in enumerate(entries)
        if entry[1] === :input
            push!(defined, entry[2])
        elseif entry[1] === :recipe
            _, outputs, rhs, _, plate_expr, _ = entry
            reads = plate_expr === nothing ? _kernel_free_ports(rhs, known) :
                    collect(plate_expr.arguments)::Vector{Symbol}
            for name in reads
                (name in defined || !(name in known)) && continue
                later = findfirst(index+1:length(entries)) do j
                    other = entries[j]
                    other[1] === :input ? other[2] === name :
                        other[1] === :recipe && _any_of(o -> o[1] === name, other[2])
                end
                _kernel_forward_read(shown(index), name,
                    later === nothing ? nothing : shown(index + later))
            end
            for (name, _) in outputs
                push!(defined, name)
            end
        end
    end
    nothing
end

function _kernel_expand(block, signature_inputs = Tuple{Symbol,Any}[],
                        call_signature = nothing, mod::Union{Module,Nothing} = nothing;
                        nested_specs = Dict{Symbol,Any}(),
                        endpoint_cache = IdDict{Any,Dict{Any,KernelSpec}}(),
                        branch_arm_specs = nothing, authored_declarations = nothing,
                        converted_argument = nothing, authored_order::Bool = false,
                        copy_checks = nothing)
    if authored_declarations === nothing
        original_statements = block isa Expr && block.head === :block ? block.args : Any[block]
        authored_declarations = _kernel_enclosing_declarations(original_statements, signature_inputs)
    end
    authored_names = Set{Symbol}(name for (name, _) in authored_declarations)
    declared_writes = nothing
    if authored_order
        copy_checks === nothing && (copy_checks = Dict{Symbol,String}())
        given = Set{Symbol}(first(f) for f in signature_inputs)
        _kernel_check_cell_bodies(block, mod, given, copy_checks)
        declared_writes = _check_kernel_writes(block isa Expr && block.head === :block ? block.args : Any[block],
                                               mod, authored_declarations, copy_checks)
    end
    # Promote genuine RK `@node(expr)` markers into distinct schedulable recipe nodes
    # (identity-aware, collision-free, straight-line-only). A no-op — byte-identical —
    # for bodies with no `@node` (or only foreign `@node`).
    block = _kernel_normalize_call_kwargs(_kernel_lift_nodes(_kernel_unfold_blocks(block, mod, authored_names), mod))
    raw_statements = block isa Expr && block.head === :block ? block.args : Any[block]
    unread = Set{Symbol}()
    raw_statements = _kernel_property_statements(_kernel_desugar_loops(raw_statements, mod), mod,
        _push_each!(Set{Symbol}(authored_names), (first(f) for f in signature_inputs)), unread)
    normalized = _kernel_normalize_return_expressions(raw_statements)
    lifted = _kernel_lift_plate_expressions(normalized, mod, authored_names)
    statements = _kernel_lift_plate_folds(lifted, mod, authored_names)
    declarations = _kernel_enclosing_declarations(statements, signature_inputs)
    authored_types = Dict{Symbol,Any}(name => T for (name, T) in authored_declarations if T !== nothing)
    enclosing_ports = Set{Symbol}(name for (name, _) in declarations)
    scalar_ports = _kernel_scalar_ports(declarations, mod)
    graph_var = _kernel_gensym(:kernel_graph)
    ports_var = _kernel_gensym(:kernel_ports)
    order_var = _kernel_gensym(:kernel_port_order)
    have_var = _kernel_gensym(:kernel_have)
    want_var = _kernel_gensym(:kernel_want)
    port_indices = Dict{Symbol,Int}()
    port_values_var = _kernel_gensym(:kernel_port_values)
    port_order = Symbol[]
    annotations = Dict{Symbol,Vector{Any}}()
    # Declared ports read as an object endpoint's typed argument:
    # `(name, argument type)`, checked once every port is declared.
    endpoint_arguments = Tuple{Symbol,Any}[]
    have_names = Symbol[]
    want_names = Symbol[]
    entries = Any[]
    saw_return = false
    inferred_port_types = Dict{Symbol,Any}()

    declare_ref = GlobalRef(@__MODULE__, :_kernel_declare!)
    push_unique_ref = GlobalRef(@__MODULE__, :_kernel_push_unique!)
    add_ref = GlobalRef(@__MODULE__, :_kernel_add!)
    first_ref = GlobalRef(@__MODULE__, :_kernel_add_first!)
    alias_ref = GlobalRef(@__MODULE__, :_kernel_assign_alias!)
    synthesize_ref = GlobalRef(@__MODULE__, :_kernel_synthesize_inverse_edges!)
    spec_ref = GlobalRef(@__MODULE__, :KernelSpec)
    graph_ref = GlobalRef(@__MODULE__, :Graph)
    value_ref = GlobalRef(@__MODULE__, :Value)
    dict_ref = GlobalRef(Base, :Dict)
    symbol_ref = GlobalRef(Core, :Symbol)

    function register!(name::Symbol, type_expr)
        if !(name in port_order)
            push!(port_order, name)
            annotations[name] = Any[]
        end
        type_expr === nothing || push!(annotations[name], type_expr)
        name
    end

    # Signature arguments and standalone input lines both supply a port.
    # Record them as they appear so definition order still follows the body.
    inputs = Set{Symbol}()
    function register_input!(name::Symbol, type_expr)
        register!(name, type_expr)
        if !(name in inputs)
            push!(inputs, name)
            push!(have_names, name)
        end
        push!(entries, (:input, name))
    end

    # Function-shaped definitions put the default HAVE boundary in the
    # signature, matching ordinary Julia and ReactiveObjects authoring. An
    # omitted annotation is metadata-only `Any`; Julia still specializes the
    # prepared straight-line function on the concrete runtime argument types.
    for (name, type_expr) in signature_inputs
        register_input!(name, type_expr)
    end

    # A plain assignment to a name an earlier statement assigns, or to an
    # input, is Julia's rebinding. A kernel body is a set of recipes:
    # the second assignment would be an alternative
    # producer that planning never selects, a silently different value. It is
    # refused; an alternative producer is declared with `@recipe`.
    assigned = Set{Symbol}()
    plain_outputs = Set{Symbol}()
    last_statement = findlast(s -> !_kernel_is_line(s), statements)
    entry_sources = Dict{Int,Any}()

    # Pass 1: collect the complete named-port namespace, all type annotations,
    # and the boundary. Dependency inference itself does not use statement
    # order (planning selects recipes by what is supplied and wanted); an
    # authored body is checked separately for definition before use.
    for (index, raw) in enumerate(statements)
        _kernel_is_line(raw) && continue
        saw_return && throw(ArgumentError("@kernel statements cannot follow return"))

        # A final bare value already computed by this body is its result,
        # not another input that would suppress the computation.
        if authored_order && index == last_statement && raw isa Symbol && raw in plain_outputs
            raw = Expr(:return, raw)
        end
        if raw isa Expr && raw.head === :return
            saw_return = true
            returned = _kernel_return_names(only(raw.args))
            for name in returned
                _kernel_push_unique!(want_names, name)
            end
            push!(entries, (:return, returned))
            continue
        end

        assignment, metadata = _kernel_recipe(raw)
        if assignment isa Expr && assignment.head === :(=) &&
           !(assignment.args[1] isa Symbol &&
             assignment.args[2] isa Expr && assignment.args[2].head === :function)
            lhs, rhs = assignment.args
            destructured = lhs isa Expr && lhs.head === :tuple
            lhs_items = destructured ? lhs.args : Any[lhs]
            outputs = Tuple{Symbol,Any}[]
            declared = assignment !== raw
            for item in lhs_items
                name, type_expr = _kernel_port_decl(item)
                if authored_order && !declared && (name in assigned || name in inputs)
                    throw(ArgumentError(string(
                        "@kernel: `", name, "` is ",
                        name in assigned ? "assigned twice" : "an argument and is assigned in the body",
                        " (`", _kernel_shown_statement(raw), "`). A kernel body is a set of recipes, not statements that run in order, ",
                        "so this assignment would not replace the value as it does in Julia. ",
                        "Give the new value its own name, or declare an alternative producer ",
                        "of `", name, "` with `@recipe`.")))
                end
                push!(assigned, name)
                authored_order && !declared && push!(plain_outputs, name)
                register!(name, type_expr)
                push!(outputs, (name, type_expr))
            end
            plate_expr = _kernel_authored_plate_expr(
                rhs, mod, enclosing_ports; endpoint_cache, scalar_ports)
            plate_expr === nothing &&
                (plate_expr = _kernel_authored_scan_expr(
                    rhs, mod, enclosing_ports; endpoint_cache = endpoint_cache))
            if plate_expr !== nothing
                length(outputs) == 1 || throw(ArgumentError(
                    "an authored plate/scan produces exactly one named output port"))
                # A derived iterable is ordinary graph work outside the plate.
                # Materialize it as a hygienic named recipe, then feed that port
                # through the same broadcast/Ref boundary as explicit authoring.
                # This is source sugar for `columns = eachcol(matrix); plate(columns)`;
                # the plate lowering still owns the sole traversal.
                for (name, expression) in plate_expr.materialized_arguments
                    register!(name, nothing)
                    push!(entries,
                          (:recipe, Tuple{Symbol,Any}[(name, nothing)], expression,
                           Dict{Symbol,Any}(), nothing, false))
                end
                # `(a,) = plate(...)` binds the first cell, not the array.
                if !destructured && outputs[1][2] === nothing &&
                   plate_expr.inferred !== nothing
                    push!(annotations[outputs[1][1]],
                          :(Array{$(plate_expr.inferred)}))
                    inferred_port_types[outputs[1][1]] = plate_expr.inferred
                end
            elseif length(outputs) == 1 && outputs[1][2] === nothing &&
                   outputs[1][1] === _KERNEL_RETURN_PORT &&
                   rhs isa Expr && rhs.head === :call && length(rhs.args) == 2 &&
                   (rhs.args[1] === :sum || rhs.args[1] === GlobalRef(Base, :sum)) &&
                   rhs.args[2] isa Symbol && _symbol_haskey(inferred_port_types, rhs.args[2])
                push!(annotations[outputs[1][1]], inferred_port_types[rhs.args[2]])
            end
            push!(entries, (:recipe, outputs, rhs, metadata, plate_expr, destructured))
            entry_sources[length(entries)] = assignment
            continue
        end

        isempty(metadata) || throw(ArgumentError("@recipe must wrap a recipe assignment"))
        if raw isa Symbol || (Meta.isexpr(raw, :(::), 2) && raw.args[1] isa Symbol)
            name, type_expr = _kernel_port_decl(raw)
            if authored_order && name in plain_outputs
                throw(ArgumentError(
                    "@kernel: input `$name` follows a plain assignment to `$name`. " *
                    "Supplying it would hide the assigned value. Use `return $name` for " *
                    "the result, or declare the alternative producer with `@recipe`."))
            end
            register_input!(name, type_expr)
            entry_sources[length(entries)] = raw
            continue
        end
        throw(ArgumentError(
            "unsupported @kernel statement $(repr(raw)); expected an input name, recipe assignment, or return"))
    end

    known = Set(port_order)
    for name in want_names
        name in known || throw(ArgumentError("@kernel returns undeclared port :$name"))
    end

    # Definition before use: a statement reads only names that the signature,
    # an input line above it or an assignment above it defines, as Julia reads
    # a function body. Planning still selects recipes by what is supplied and
    # wanted; the written order only has to be one Julia would accept. Checked
    # on the statements as written (`authored_order`, set where a macro hands
    # over the user's body), before endpoint expansion adds its own argument
    # bindings; plate-cell, branch-arm and scan-step bodies are generated.
    authored_order && _kernel_check_definition_order(entries, signature_inputs, known, entry_sources)

    # Lower constructed object endpoints in ordinary recipes as well as authored
    # plate bodies. Named constructor bindings select the exact owner HAVE cut;
    # endpoint arguments remain the explicit method boundary. The resulting
    # generated KernelSpec is handled by the same transparent nested splicer as
    # a bare `object.endpoint(args...)` call, so no KernelObjectSpec survives to
    # runtime.
    rewritten_entries = Any[]
    # Scalar kernels can later be composed into a plate. Keep their lazy
    # arms' graphs before endpoint expansion turns a nested call into source;
    # otherwise the plate's binding pass sees an opaque call inside that arm.
    # Key by the recipe expression, not its output name: alternative producers
    # of one value can have different branches and dependency boundaries.
    ordinary_branch_arms = IdDict{Any,Any}()
    boundary_types = Dict{Symbol,Vector{Any}}()
    for entry in entries
        if entry[1] === :recipe && entry[5] === nothing
            _, outputs, authored_rhs, metadata, plate_expr, destructured = entry
            arms = length(outputs) == 1 && !get(metadata, :effectful, false) &&
                (branch_arm_specs === nothing ||
                 !_symbol_haskey(branch_arm_specs, outputs[1][1])) ?
                _kernel_plate_arm_entries(authored_rhs, known, Set{Symbol}(),
                    mod, known; endpoint_cache, bind_arguments = true) : nothing
            local_types = Dict{Symbol,Any}()
            materialized = Tuple{Symbol,Any,Any}[]
            rewritten, inferred = _kernel_constructed_endpoint(
                authored_rhs, mod, known, nested_specs, local_types;
                materialized = materialized, endpoint_cache = endpoint_cache,
                lift_scope = length(outputs) == 1 && !destructured ?
                    _kernel_lift_scope(outputs[1][1]) : nothing,
                boundary_types = boundary_types)
            if length(outputs) == 1 && !destructured && _kernel_tuple_type(outputs[1][2])
                rewritten = _kernel_plain_results(rewritten)
            end
            materialized_names = Set{Symbol}()
            for (name, T, rhs) in materialized
                register!(name, T)
                push!(known, name)
                push!(materialized_names, name)
                push!(rewritten_entries,
                      (:recipe, Tuple{Symbol,Any}[(name, T)], rhs,
                       Dict{Symbol,Any}(), nothing, false))
            end
            for (name, (T, checked)) in local_types
                name in materialized_names && continue
                # A declared port keeps its declaration (a HAVE port's is the
                # kernel's boundary): a spliced or inlined endpoint checks it
                # against the formal's type when it runs, as Julia's call
                # would, rather than redeclaring the port. A declaration
                # that no value of the argument's type satisfies is refused
                # at definition (`_kernel_check_endpoint_argument`).
                if checked && haskey(authored_types, name)
                    push!(endpoint_arguments, (name, T))
                    continue
                end
                push!(annotations[name], T)
            end
            # `inferred` types the whole RHS value; a destructured `(a,)` binds
            # an element of it, so only a plain one-name target takes it.
            if !destructured && length(outputs) == 1 && outputs[1][2] === nothing &&
               inferred !== nothing
                push!(annotations[outputs[1][1]::Symbol], inferred)
            end
            push!(rewritten_entries,
                  (:recipe, outputs, rewritten, metadata, plate_expr, destructured))
            arms === nothing || (ordinary_branch_arms[rewritten] = arms)
        else
            push!(rewritten_entries, entry)
        end
    end
    entries = rewritten_entries

    # An unannotated internal value passed to a typed child formal takes that
    # formal's declared type, as a value passed to an object endpoint's typed
    # argument does (`_kernel_note_endpoint_port_type!`) and an unannotated
    # call result takes the child's declared output type. The formal then reads
    # the caller's value with no `identity` recipe, and a typed-local body
    # converts where the caller computes the value. A port that declares its
    # own type, a HAVE or WANT port (the kernel's public boundary), a bare
    # alias, and a value passed to differently typed formals keep the
    # boundary's conversion recipe.
    aliased = Set{Symbol}()
    for entry in entries
        entry[1] === :recipe && length(entry[2]) == 1 && entry[3] isa Symbol &&
            _symbol_in(entry[3], known) && push!(aliased, entry[2][1][1])
    end
    for (name, types) in boundary_types
        (name in have_names || name in want_names || name in aliased) && continue
        isempty(annotations[name]) && allequal(types) || continue
        push!(annotations[name], first(types))
    end

    for (index, name) in enumerate(port_order)
        port_indices[name] = index
    end

    # Pass 2: declare every port before adding any recipe, then emit recipes in
    # authored order. Repeated annotations are checked by `_kernel_declare!` so
    # incompatible declarations fail during construction with their real types.
    prelude = Any[]
    if copy_checks !== nothing
        for (f, msg) in copy_checks
            # Runtime construction has explicit bindings instead of lexical variables.
            scope = _runtime_expansion()
            reader = scope === nothing ? Expr(:->, Expr(:tuple), f) : nothing
            owner = scope !== nothing && haskey(scope.bindings, f) ? nothing : mod
            push!(prelude, :($(GlobalRef(@__MODULE__, :_kernel_check_copy_binding))(
                $f, $(QuoteNode(f)), $reader, $(QuoteNode(owner)), $msg)))
        end
    end
    for name in port_order
        type_exprs = isempty(annotations[name]) ? Any[GlobalRef(Core, :Any)] :
                     annotations[name]
        declaration = haskey(authored_types, name) ? Expr(:call,
            GlobalRef(@__MODULE__, :_AuthoredDeclaration), authored_types[name],
            QuoteNode(name in have_names ? :input : :local)) : nothing
        # The converted value of an inverse is the argument it computes.
        label = converted_argument !== nothing && name === last(converted_argument) ?
                (QuoteNode(first(converted_argument)),) : ()
        for type_expr in type_exprs
            push!(prelude, :($port_values_var[$(port_indices[name])] = $declare_ref(
                $graph_var, $ports_var, $order_var, $(QuoteNode(name)), $type_expr,
                $declaration, $(label...))))
        end
    end
    if declared_writes !== nothing
        # Use the declaration the graph already has. Never evaluate an
        # annotation again or infer a type by running the author's code.
        for (alias, msg) in declared_writes
            haskey(authored_types, alias.port) && haskey(port_indices, alias.port) || continue
            push!(prelude, :($(GlobalRef(@__MODULE__, :_kernel_check_declared_write))(
                $(alias.callee), $(QuoteNode(alias.operation)), $port_values_var[$(port_indices[alias.port])], $msg)))
        end
    end
    for name in have_names
        push!(prelude, :($push_unique_ref($have_var, $(QuoteNode(name)))))
    end
    for (name, T) in endpoint_arguments
        push!(prelude, :($(GlobalRef(@__MODULE__, :_kernel_check_endpoint_argument))(
            $ports_var, $(QuoteNode(name)), $T)))
    end

    # Count authored recipe DEFINITIONS per output name — only a SINGLE-definition output may be
    # hard-aliased (`b=a; b=c` are alternative producers of `b`, never a proof `a===c`).
    def_count = Dict{Symbol,Int}()
    for entry in entries
        entry[1] === :recipe || continue
        for (name, _) in entry[2]
            def_count[name] = _symbol_get(def_count, name, 0) + 1
        end
    end

    # The value that a recipe assigns to `name`, annotated with `T` or not.
    function assigned_value(name, T)
        port = :($port_values_var[$(port_indices[name])])
        T !== nothing && _symbol_in(name, have_names) ? :($(GlobalRef(@__MODULE__, :_kernel_typed_output!))($graph_var, $port)) : port
    end
    recipe_statements = Any[]
    consumed_names = Set{Symbol}()
    produced_names = Symbol[]
    for entry in entries
        entry[1] === :recipe || continue
        _, outputs, authored_rhs, metadata, plate_expr, destructured = entry
        # `(b,) = a` over a declared port reads `a`'s first element: one recipe
        # from `a` itself, never an alias of the whole value.
        if destructured && length(outputs) == 1 && authored_rhs isa Symbol &&
           authored_rhs in known && authored_rhs !== outputs[1][1] && isempty(metadata)
            push!(recipe_statements, :($first_ref($graph_var,
                                     $port_values_var[$(port_indices[authored_rhs])],
                                     $(assigned_value(outputs[1][1]::Symbol, outputs[1][2])))))
            _kernel_push_unique!(produced_names, outputs[1][1])
            push!(consumed_names, authored_rhs)
            continue
        end
        # ALIAS-AT-EXPANSION (RK 2026-08-27): a bare-identity `b = a` — single output, RHS a bare
        # DECLARED port (`known` is the full predeclared port namespace, forward refs included),
        # not `b` itself, no `@recipe` metadata, and `b` has exactly ONE authored definition — is
        # emitted as a canonical alias (proven same-type; typed conversions keep their recipe).
        # No identity recipe is emitted for the collapsed pair; both labels stay for reporting.
        if !destructured && length(outputs) == 1 && authored_rhs isa Symbol &&
           authored_rhs in known && authored_rhs !== outputs[1][1] && isempty(metadata) &&
           def_count[outputs[1][1]::Symbol] == 1
            op = _kernel_operation(authored_rhs, Symbol[authored_rhs], known; mod = mod)
            cost = 1.0
            join_ref = _runtime_call(==, outputs[1][1] => authored_rhs, converted_argument)::Bool ?
                       GlobalRef(@__MODULE__, :_kernel_alias_argument!) :
                       outputs[1][2] !== nothing && _symbol_in(outputs[1][1], have_names) ?
                       GlobalRef(@__MODULE__, :_kernel_alias_typed!) : alias_ref
            push!(recipe_statements, :($join_ref($graph_var,
                                     $port_values_var[$(port_indices[outputs[1][1]::Symbol])],
                                     $port_values_var[$(port_indices[authored_rhs])],
                                     $op, $cost,
                                     $(QuoteNode(authored_rhs)))))
            _kernel_push_unique!(produced_names, outputs[1][1])
            push!(consumed_names, authored_rhs)
            continue
        end
        rhs = _kernel_hygienic_catches(authored_rhs, known)
        deps = plate_expr === nothing ? _kernel_free_ports(rhs, known) :
               collect(plate_expr.arguments)::Vector{Symbol}
        deps = plate_expr === nothing ? _kernel_nested_endpoint_deps(
            rhs, deps, known, mod, nested_specs) : deps
        _all_of(name -> _symbol_in(name, known), deps) || throw(ArgumentError(
            "authored plate arguments must be declared graph ports"))
        union!(consumed_names, deps)
        for (name, _) in outputs
            _kernel_push_unique!(produced_names, name)
        end
        dep_values = Expr(:tuple, (:($port_values_var[$(port_indices[name::Symbol])])
                                   for name in deps)...)
        out_values = Expr(:tuple, (assigned_value(name::Symbol, T) for (name, T) in outputs)...)
        cost = get(metadata, :cost, 1.0)
        cse_key = get(metadata, :cse_key, nothing)
        effectful = get(metadata, :effectful, false)
        branch_arms = branch_arm_specs === nothing || length(outputs) != 1 ?
            nothing : get(branch_arm_specs, outputs[1][1], nothing)
        branch_arms === nothing &&
            (branch_arms = get(ordinary_branch_arms, authored_rhs, nothing))
        # The recorded source is what every later reader sees, so an `@.` in it
        # is expanded here, as it is in the operation's own body.
        plate_expr === nothing && (rhs = _kernel_expand_dots(rhs, mod))
        op = plate_expr === nothing ? _kernel_operation(
            rhs, deps, known; pure = !effectful, mod = mod,
            nested_specs = nested_specs, branch_arms = branch_arms) :
            plate_expr.operation
        add = :($add_ref($graph_var, $dep_values, $out_values,
                         $op, $cost, $cse_key, $effectful, $(QuoteNode(rhs))))
        destructured && push!(add.args, true)
        push!(recipe_statements, add)
    end
    if !saw_return
        for name in produced_names
            name in consumed_names || name in unread || _kernel_push_unique!(want_names, name)
        end
    end
    postlude = Any[]
    for name in want_names
        push!(postlude, :($push_unique_ref($want_var, $(QuoteNode(name)))))
    end
    # Provision automatic reverse edges (InverseFunctions inverses and tuple
    # unpacks) once every authored recipe is in place; see inverse_edges.jl.
    push!(postlude, :($synthesize_ref($graph_var)))
    isempty(plain_outputs) || push!(postlude, :($(GlobalRef(@__MODULE__, :_kernel_assigned!))(
        $graph_var, $ports_var, $(QuoteNode(Tuple(name for name in port_order if name in plain_outputs))))))

    # CHUNK the recipe emission statements. Each recipe's `_KernelSourceOp` /
    # `_KernelOperation` closure is an inline lambda in the emitted expression;
    # Julia's lowering cost of N nested lambdas in one scope is O(N²). Wrapping
    # fixed-size groups in an immediately-invoked zero-argument closure bounds
    # each enclosing scope, making the total lowering cost O(N·chunk).
    body = Any[]
    recipe_count = length(recipe_statements)
    if recipe_count <= _KERNEL_EXPAND_CHUNK
        append!(body, recipe_statements)
    else
        for lo in 1:_KERNEL_EXPAND_CHUNK:recipe_count
            hi = min(lo + _KERNEL_EXPAND_CHUNK - 1, recipe_count)
            # Keep the IIFE syntactically direct. Giving it a generated local
            # name adds that binding to the enclosing scope and changes Julia's
            # capture lowering for caller-authored hygienic locals in the
            # nested recipe closures.
            push!(body,
                  Expr(:call,
                       Expr(:->, Expr(:tuple,),
                            Expr(:block, recipe_statements[lo:hi]...))))
        end
    end
    append!(body, postlude)

    quote
        let
            $graph_var = $graph_ref()
            $ports_var = $dict_ref{$symbol_ref,$value_ref}()
            $order_var = $symbol_ref[]
            $have_var = $symbol_ref[]
            $want_var = $symbol_ref[]
            $port_values_var = $(GlobalRef(Base, :Vector)){$(GlobalRef(Core, :Any))}(
                $(GlobalRef(Core, :undef)), $(length(port_order)))
            $(prelude...)
            $(body...)
            $spec_ref($graph_var, $ports_var, $order_var, $have_var, $want_var,
                      $call_signature)
        end
    end
end

function _kernel_signature_argument(argument)
    has_default = argument isa Expr && argument.head === :kw
    declaration = has_default ? argument.args[1] : argument
    declaration isa Expr && declaration.head === :(...) && throw(ArgumentError(
        "@kernel signatures do not support variadic positional or keyword ports"))
    name, type_expr = _kernel_port_decl(declaration)
    default_expr = has_default ? argument.args[2] : nothing
    (; name, type_expr, has_default, default_expr)
end

# Field `field` of every parsed argument, as a tuple. The arguments are named
# tuples whose type depends on what each declares.
Base.@nospecializeinfer function _argument_fields(@nospecialize(arguments), field::Symbol)
    values = Any[]
    for argument in arguments
        push!(values, getproperty(argument, field))
    end
    Tuple(values)
end

Base.@nospecializeinfer function _kernel_call_signature_expr(@nospecialize(positional), @nospecialize(keywords))
    positional_names = _argument_fields(positional, :name)
    keyword_names = _argument_fields(keywords, :name)
    arguments = Any[positional..., keywords...]
    default_mask = _argument_fields(arguments, :has_default)
    previous = Symbol[]
    providers = Any[]
    required_ref = GlobalRef(@__MODULE__, :_KERNEL_REQUIRED_ARGUMENT)
    for argument in arguments
        if argument.has_default
            parameters = Expr(:tuple, previous...)
            push!(providers, Expr(:->, parameters, argument.default_expr))
        else
            push!(providers, required_ref)
        end
        push!(previous, argument.name)
    end
    signature_ref = GlobalRef(@__MODULE__, :_kernel_call_signature)
    val_ref = GlobalRef(Base, :Val)
    types = Expr(:curly, GlobalRef(Core, :Tuple),
        (argument.type_expr === nothing ? GlobalRef(Core, :Any) : argument.type_expr
         for argument in arguments)...)
    :($signature_ref(
        $val_ref($(QuoteNode(positional_names))),
        $val_ref($(QuoteNode(keyword_names))),
        $val_ref($(QuoteNode(default_mask))),
        $(Expr(:tuple, providers...)),
        $types,
    ))
end

function _kernel_signature_arguments(signature)
    positional_raw = Any[]
    keyword_raw = Any[]
    for argument in signature.args[2:end]
        if argument isa Expr && argument.head === :parameters
            append!(keyword_raw, argument.args)
        else
            push!(positional_raw, argument)
        end
    end
    positional = _runtime_collect(_kernel_signature_argument(argument) for argument in positional_raw)
    keywords = _runtime_collect(_kernel_signature_argument(argument) for argument in keyword_raw)

    optional_seen = false
    for argument in positional
        if argument.has_default
            optional_seen = true
        elseif optional_seen
            throw(ArgumentError(
                "@kernel optional positional arguments must occur at the end"))
        end
    end

    seen = Set{Symbol}()
    for argument in (positional..., keywords...)
        _symbol_in(argument.name, seen) && throw(ArgumentError(
            "@kernel signature repeats port :$(argument.name)"))
        push!(seen, argument.name)
    end
    positional, keywords
end

function _kernel_named_signature(signature)
    signature isa Expr && signature.head === :call || return nothing
    name = first(signature.args)
    name isa Symbol || throw(ArgumentError(
        "@kernel function name must be a symbol, got $(repr(name))"))
    positional, keywords = _kernel_signature_arguments(signature)
    inputs = Tuple{Symbol,Any}[
        (argument.name, argument.type_expr)
        for argument in (positional..., keywords...)
    ]
    # The first positional name is the Mode-2 subject candidate (a body mutating its
    # fields selects the free-method path); keywords are never the subject.
    positional_names = _argument_fields(positional, :name)
    name, inputs, _kernel_call_signature_expr(positional, keywords), positional_names
end

function _kernel_definition_parts(ex::Expr)
    # Returns (name, inputs, call_signature, positional_names, raw_signature, block).
    # `raw_signature` = `ex.args[1]` — the FULL authored signature AST (a stateful
    # front end retains it for free methods).
    if ex.head === :(=) && length(ex.args) == 2
        named = _kernel_named_signature(ex.args[1])
        named === nothing || return (named..., ex.args[1], ex.args[2])
    elseif ex.head === :function && length(ex.args) == 2
        named = _kernel_named_signature(ex.args[1])
        named === nothing || return (named..., ex.args[1], ex.args[2])
    end
    nothing
end

# A short, expression-bodied stateless definition exposes its value as a port
# named after the kernel:
#
#     @kernel square(x) = x * x     # HAVE x, WANT square
#
# Leave block bodies to `_kernel_expand`, which knows whether a trailing
# name already has a producer. Introduce the synthetic result assignment
# only after the discriminators have rejected the stateful paths.
function _kernel_expression_result_body(name::Symbol, inputs, body, short_form::Bool)
    # Julia wraps the RHS of `f(x) = expr` in a block of a LineNumberNode and
    # `expr`. An explicit `begin ... end` has its own inner line marker/statements
    # and stays on the established graph-body path. From 1.14 on an `expr` that
    # starts on a later line than `=` has a second marker too. A `begin` block of
    # one value parses to the same `Expr` there, so it is the result as well.
    short_form || return body
    body isa Expr && body.head === :block || return body
    parsed_alike = VERSION >= v"1.14-"
    markers = length(body.args) - 1
    markers == 1 || (parsed_alike && markers == 2) || return body
    _all_of(_kernel_is_line, body.args[1:markers]) || return body
    result = last(body.args)
    # No value starts with `@recipe`, so a lone one stands in a `begin` block and is
    # a statement of the graph. A block can be the value: a definition built as an
    # expression has one where it interpolates its body.
    parsed_alike && _kernel_recipe_wrapper(result) && return body
    # Preserve the pre-existing compact graph forms `f(x) = (y = rhs)` and
    # `f(x) = (x::T)`. Expression-result sugar applies to value expressions.
    result isa Expr && (result.head === :(=) || result.head === :return ||
        (result.head === :(::) && result.args[1] isa Symbol)) && return body

    any(input -> input[1] === name, inputs) && throw(ArgumentError(
        "expression-bodied @kernel `$name` cannot expose its result as :$name because " *
        "the signature already declares an input port with that name; use a block body " *
        "and choose an explicit result port"))

    # A bare input result is a proven identity. Preserve its declared metadata
    # type on the synthetic result so `_kernel_alias!` can collapse both labels
    # to one canonical value/physical slot. Untyped inputs and computed results
    # retain the ordinary metadata-only `Any` behavior.
    lhs = name
    if result isa Symbol
        input_index = findfirst(input -> input[1] === result, inputs)
        if input_index !== nothing
            input_type = inputs[input_index][2]
            input_type === nothing || (lhs = Expr(:(::), name, input_type))
        end
    end
    Expr(:block, Expr(:(=), lhs, result), Expr(:return, name))
end

"""
    @kernel model(f, x) = begin
        y = f(x)
    end

    kernel = prepare(model)
    kernel(sin, 1.0)

    @kernel affine(x, scale = 2; offset = scale - 1) = begin
        y = scale * x + offset
    end

    prepare(affine)(3; offset = 4)

    @kernel square(x) = x * x

    prepare(square)(3)

    @kernel begin
        x::Float64
        y::Float64 = f(x)
        return y
    end

Build a named [`KernelSpec`](@ref) without executing any recipe RHS. The primary
form mirrors an ordinary Julia function definition: its signature names the
default `have` ports, including function-valued inputs. The macro binds the
function name to the resulting `KernelSpec`; [`prepare`](@ref) turns it into the
callable straight-line kernel. Both short and long definitions are supported.
Trailing positional defaults and fixed keyword arguments use ordinary Julia
call syntax. Defaults are evaluated at call time, from left to right, and may
refer to earlier positional or keyword arguments. A keyword without a default
is required. Defaulted and keyword arguments remain exposed `have` ports; the
signature adapter only fills their values before entering the same generated
positional kernel. Variadic positional and keyword splats are not supported.

Explicit input annotations constrain arguments without converting them, and
typed local assignments convert their values, as in Julia. So does the return
type of a method in the body: `state()::Float64 = total` returns a `Float64`
for an integer `total`. Inferred graph types remain metadata. Omitting annotations does not add dynamic dispatch to a
prepared kernel: Julia specializes the generated function on the concrete
operation and input types at the call site. An assignment creates one
recipe; tuple assignment creates a multi-output recipe.

A statement can read a port defined in the signature, on an input line above
it or by an earlier assignment. A forward read is refused. A plain assignment
cannot rebind an earlier assignment or an input, including a standalone
`x` or `x::Float64` declaration. The planner could ignore that assignment
when the input is supplied. Declare an alternative producer with `@recipe`,
which may also carry planning options.

    @kernel lognormal_scale(scale::Float64) = begin
        log_scale::Float64 = log(scale)
        @recipe scale::Float64 = exp(log_scale)    # used when only `log_scale` is supplied
        @recipe (cost = 2) log_scale::Float64 = 2 * log(sqrt(scale))
        return log_scale
    end

Endpoint methods, plate cells and scan steps follow the same two rules. Use
a fresh name for a value computed from an owner port or a captured variable.
Planning selects recipes by what is supplied and wanted. When a caller global
has the same name as a port, qualify the global with its module name.

Every signature argument and assignment is exposed by name. Use `return`
to select the result. A final bare name computed by a plain assignment also
selects that result. Otherwise derived sink ports form the default `want`
boundary. `return (y,)` and `return y, y` preserve the tuple, including
repeated elements. Every port remains selectable through `spec[:name]` or
`want = :name`.

A direct call to another stateless `KernelSpec` on a recipe RHS splices that
kernel's recipes into this graph during construction. The call takes what the
kernel's signature takes, as in Julia: arguments by position, declared keywords
(`child(x; s = 2)`), and omitted defaults, which become recipes of this graph.
A splat of a value (`child(both...)`), whose length only the running program
knows, applies the prepared child instead, and so does a call with a `do`
block. A call that the signature cannot take is refused here. Destructure the
nested default output boundary exactly. Every call site receives fresh internal
value identities, so repeated calls remain independent while the outer planner
can prune or CSE their recipes. No runtime call of a spliced child remains in a
prepared kernel.

A child applied to elements, as in `child.(xs)`, `map(child, xs)` or
`sum(child, xs)`, is lowered as the call `child(x)` in a comprehension is: its
recipes are inlined, or a child that holds a plate or a scan is prepared once,
when this kernel is defined.

A `plate` in an arm of a branch, a loop or a function runs only when that code does,
as the dotted call `(v -> cell).(xs)` with the same cells. It then has no storage of its own, and Julia may
not infer the type of one `plate` inside another there. If that costs time, give the
arm a kernel of its own and call it: `n > 0 ? total(x) : 0.0`. A `plate` in the
condition always runs, so it is computed like any other.

Calling a spec itself with values, `spec(args...)` or `spec(args...; s = 2)`,
runs its default boundary, as `prepare(spec)(args...; s = 2)` does. The graph
keeps that prepared kernel, so only the first call per graph version prepares it
(and the first under another preparation setting, such as `simplify`); later
calls cost a cache lookup on top of the kernel's own call. A hot loop that holds
`prepare(spec)` skips the lookup as well.

A short expression body is a compact single-result kernel. Its value is exposed
as a port named after the kernel, and that port is the default `want` boundary:
`@kernel square(x) = x * x` creates ports `:x` and `:square`. A bare identity
such as `@kernel passthrough(x) = x` aliases the result port directly to the
input without an identity recipe or an additional physical slot. Block bodies
retain the graph-oriented sink/explicit-return behavior described above.

Recipe metadata uses the compact form

    @recipe (cost = 1.2, cse_key = :combined) (a::T, b::T) = combined(u)

Recipe bodies capture names they only read in the caller's scope. A variable
assigned in a statement or argument default is local to that invocation, even
when a variable of the same name surrounds the kernel definition. The macro
only constructs closures and graph metadata; recipe bodies run only when a
prepared kernel is invoked.

`@kernel` supports two authoring modes, discriminated by the body. A methodless
recipe body authors a stateless graph `KernelSpec` — this docstring's primary form.
A body with nested method definitions authors an OBJECT kernel with an IMPLICIT
synthesized receiver: pure straight-line methods are transparent named endpoints.
Nested methods declare no `self`/`__self__` formal, bare unshadowed names are the
owner's fields, and `__self__` appears only as a sibling object-pass actual
(`flip!(__self__, depth)`). ReactiveKernels compiles pure kernels only: a methodless
body that mutates a field of its first positional subject, or any `!!` name (a
strong same-object update such as `nuts!!(state; rng)`), is a stateful free method
and raises an `ArgumentError`. Reactive mutation of a compiled stateless kernel
remains available through [`prepare_reactive`](@ref), [`set!`](@ref),
[`mutate!`](@ref), and [`touch!`](@ref).
"""
macro kernel(ex)
    _with_kernel_names(() -> _kernel_macro(ex, __module__), ex)
end

function _kernel_macro(ex, __module__)
    definition = ex isa Expr ? _kernel_definition_parts(ex) : nothing
    if definition === nothing && ex isa Expr && ex.head === :(=) &&
       length(ex.args) == 2 && ex.args[1] isa Symbol &&
       ex.args[2] isa Expr && ex.args[2].head === :call
        target = _kernel_resolve_binding(__module__, ex.args[2].args[1])
        if target isa Union{_KernelObjectSkeleton,KernelObjectSpec}
            # Construction-time specialization sugar.  The call returns a
            # transparent object specification; the new binding remains a
            # stable top-level definition just like a method-bearing @kernel,
            # whose values' endpoints compile for its type
            # (`_kernel_object_value_definitions`).
            return Expr(:block, _documentable(Expr(:const, Expr(:(=), esc(ex.args[1]), esc(ex.args[2])))),
                        esc(_kernel_object_value_definitions(ex.args[1])), esc(ex.args[1]))
        end
    end
    definition === nothing &&
        return esc(_kernel_expand(ex, Tuple{Symbol,Any}[], nothing, __module__;
                                  authored_order = true))
    name, inputs, call_signature, _, signature, block = definition
    # Discriminator (V7): nested methods ⇒ object kernel; else a methodless body that
    # MUTATES a field of the FIRST positional subject, or a `!!` name, is a stateful
    # free method, which is rejected; else the stateless expansion.
    if _kernel_body_has_methods(block)
        _check_default_arguments(signature, __module__)
        return _kernel_stateful_expand(name, inputs, call_signature, block, __module__)
    end
    esc(Expr(:(=), name, _kernel_stateless_definition(ex, definition, __module__)))
end

function _kernel_stateless_definition(ex, definition, mod)
    name, inputs, call_signature, positional_names, signature, block = definition
    copy_checks = Dict{Symbol,String}()
    _check_default_arguments(signature, mod, copy_checks)
    if _kernel_is_bangbang_name(name) ||
       (!isempty(positional_names) &&
        _kernel_body_mutates_subject(block, positional_names[1]))
        throw(ArgumentError(
            "@kernel `$name` is a stateful free method: its body updates its first " *
            "argument in place, or its name ends in `!!`. ReactiveKernels compiles " *
            "pure kernels only."))
    end
    stateless_body = _kernel_expression_result_body(name, inputs, block, ex.head === :(=))
    original_statements = block isa Expr && block.head === :block ? block.args : Any[block]
    authored_declarations = _kernel_enclosing_declarations(original_statements, inputs)
    # Default argument providers are lambdas over the earlier arguments.
    call_signature = _kernel_owned_defaults(call_signature, mod)
    # A runtime definition represents them just like recipe sources.
    if _kernel_expansion_bindings(mod) !== nothing
        call_signature = _kernel_source_functions(call_signature, mod)
    end
    _kernel_expand(stateless_body, inputs, call_signature, mod;
                   authored_declarations, authored_order = true, copy_checks)
end

"""
    _kernel_eval_definition(mod::Module, definition::Expr;
                            latest_world_native_sources=false) -> KernelSpec

Build a stateless `@kernel` definition (`name(args...) = body`) in the scope
of `mod`, without binding its name. Program generators such as ReactiveKernelsPPL
supply the same definition they expose for inspection.

The expansion's graph-building instructions run with fresh operands and
locals. Each instruction is shared by call shape across models. A closed
recipe compiles from its source without defining a closure in `mod`. Julia
still lowers native scopes such as local functions and `try`, default
argument closures, and syntax outside the construction vocabulary. During
image generation any such evaluation uses a module owned by the image.

`latest_world_native_sources` is accepted for compatibility and ignored.
"""
function _kernel_eval_definition(mod::Module, definition::Expr;
                                 latest_world_native_sources::Bool = false)
    _kernel_construct(mod, _kernel_definition_construction(mod, definition))
end

function _kernel_definition_construction(mod::Module, definition::Expr)
    expanded = macroexpand(mod, Expr(:macrocall, Symbol("@kernel"),
                                     LineNumberNode(@__LINE__, Symbol(@__FILE__)),
                                     definition))
    expanded isa Expr && expanded.head === :(=) && length(expanded.args) == 2 &&
        expanded.args[1] isa Symbol || throw(ArgumentError(
            "_kernel_eval_definition requires a stateless `name(args...) = body` " *
            "@kernel definition"))
    expanded.args[2]
end

# Fallback for syntax requiring Julia's own lexical scopes or lowering,
# such as a local function in a type annotation.
function _kernel_eval_construction(mod::Module, construction::Expr,
                                   @nospecialize(captures::NamedTuple = NamedTuple()))
    locals = Set{Symbol}()
    _kernel_construction_locals!(locals, construction)
    mod = _kernel_eval_module(mod, construction)
    # Bare exact callees are construction values rather than recipe closures;
    # they read the same lexical environment as the separately built closures.
    bindings = Any[Expr(:(=), name, QuoteNode(value)) for (name, value) in pairs(captures)]
    body = _kernel_toplevel_construction(construction, mod, locals, captures)
    _constructor_eval(mod, Expr(:let, Expr(:block, bindings...), body))
end

# While a package image is generated, Julia refuses evaluation into a module of
# another package (it is closed), and closures defined outside the package being
# built would not be kept in its image. Evaluate such a construction in a fresh
# child module of that package instead. It binds every name the construction
# mentions, including in the quoted recipe sources that later lowering
# re-evaluates in a recipe's module, to the value the name has in `mod`, so the
# recipes resolve exactly as they would in `mod`. The module imports nothing
# else, so a name the construction reads but does not bind is an
# `UndefVarError` when it is read. Outside image generation, and for a module
# of the package being built, this is `mod` itself.
function _kernel_eval_module(mod::Module, construction::Expr)
    target = _image_target_module()
    (target === nothing || _module_root(mod) === target) && return mod
    _kernel_scope_module(target, mod, construction)
end

# A fresh child module of `parent` in which `construction` resolves every name
# it reads as in `mod`. It records `mod` as its origin (`_kernel_scope_origin`).
function _kernel_scope_module(parent::Module, mod::Module, construction::Expr)
    names = _kernel_mentioned_names!(Set{Symbol}(), construction)
    # The construction may read bindings `mod` gained just before it was built.
    aliases = Base.invokelatest(_kernel_scope_aliases, mod, names)
    push!(aliases, Expr(:const, Expr(:(=), _KERNEL_SCOPE_ORIGIN, mod)))
    _constructor_eval(parent, Expr(:module, false, gensym(nameof(mod)), Expr(:block, aliases...)))
end

# The module a scope module stands in for, or `mod` itself. A generated body
# names a scope module's alias by the binding it stands in for
# (`_canonical_globals`), so a program built while an image is generated reads
# the same references as one built at run time.
const _KERNEL_SCOPE_ORIGIN = Symbol("#_ReactiveKernels_scope_origin")
_kernel_scope_origin(mod::Module) =
    _binding_query(isdefined, mod, _KERNEL_SCOPE_ORIGIN) ?
        _binding_query(getglobal, mod, _KERNEL_SCOPE_ORIGIN)::Module : mod

function _kernel_scope_aliases(mod::Module, names::Set{Symbol})
    aliases = Any[]
    for name in names
        value = _global_value(mod, name)
        value === nothing ||
            push!(aliases, Expr(:const, Expr(:(=), name, QuoteNode(something(value)))))
    end
    aliases
end

# Every name lowering can read from `ex`. Besides its symbols, lowering reads
# names the source spells only as syntax: an expression head (`x'` calls `'`,
# `T <: S` calls `<:`) and the operator that a dotted or updating operator
# applies (`x .+ y` broadcasts `+`, `s -= y` calls `-`). A name that lowering
# does not read only costs an unused binding.
function _kernel_mentioned_names!(names::Set{Symbol}, @nospecialize(ex))
    if ex isa Symbol
        _kernel_mention!(names, ex)
    elseif ex isa QuoteNode
        _kernel_mentioned_names!(names, ex.value)
    elseif ex isa Expr
        _kernel_mention!(names, ex.head)
        for arg in ex.args
            _kernel_mentioned_names!(names, arg)
        end
    end
    names
end

function _kernel_mention!(names::Set{Symbol}, name::Symbol)
    push!(names, name)
    Base.isoperator(name) || return names
    text = String(name)
    startswith(text, '.') && (text = text[2:end])
    Base.operator_precedence(name) == Base.prec_assignment && endswith(text, '=') &&
        (text = chop(text))
    isempty(text) || push!(names, Symbol(text))
    names
end

# Zero-argument closures invoked in place: `_kernel_expand`'s recipe groups.
_kernel_is_group_call(@nospecialize(ex)) =
    ex isa Expr && ex.head === :call && length(ex.args) == 1 &&
    ex.args[1] isa Expr && ex.args[1].head === :-> &&
    ex.args[1].args[1] == Expr(:tuple)

# The expansion embeds values of new types (nested specs, operations), so these
# walkers take every node unspecialized and loop instead of mapping closures,
# which would compile once per embedded value type.

# Names the construction code itself assigns (its gensym'd graph-building
# locals), outside any recipe closure.
function _kernel_construction_locals!(locals::Set{Symbol}, @nospecialize(ex))
    ex isa Expr || return locals
    ex.head in (:quote, :inert) && return locals
    if _kernel_is_group_call(ex)
        return _kernel_construction_locals!(locals, ex.args[1].args[2])
    end
    ex.head === :-> && return locals
    if ex.head === :(=) && ex.args[1] isa Symbol
        push!(locals, ex.args[1])
    elseif ex.head === :let
        bindings = ex.args[1]
        for binding in (Meta.isexpr(bindings, :block) ? bindings.args : (bindings,))
            binding isa Symbol && push!(locals, binding)
            Meta.isexpr(binding, :(=)) && binding.args[1] isa Symbol &&
                push!(locals, binding.args[1])
        end
    end
    # Named-tuple field labels in recipe metadata do not bind construction
    # locals. Their values can still contain construction code.
    for arg in _program_evaluated(ex)
        _kernel_construction_locals!(locals, arg)
    end
    locals
end

function _kernel_mentions_any(@nospecialize(ex), names::Set{Symbol})
    ex isa Symbol && return ex in names
    ex isa Expr && !(ex.head in (:quote, :inert)) || return false
    for arg in ex.args
        _kernel_mentions_any(arg, names) && return true
    end
    false
end

# Inline the recipe groups and evaluate every closure the construction code
# creates as its own top-level expression in `mod`.
function _kernel_toplevel_construction(@nospecialize(ex), mod::Module, locals::Set{Symbol},
                                       @nospecialize(captures::NamedTuple = NamedTuple()))
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    _kernel_is_group_call(ex) &&
        return _kernel_toplevel_construction(ex.args[1].args[2], mod, locals, captures)
    if ex.head === :->
        _kernel_mentions_any(ex, locals) && throw(ArgumentError(
            "internal error: a @kernel recipe closure refers to a construction local; " *
            "it cannot be evaluated separately"))
        # A recovered branch arm was authored in a lexical environment, not
        # just in `mod`. Bind its free captures around each new closure so
        # `_kernel_source_function` records them on the whole operation and
        # on every split/ignore companion. Local binders still shadow them.
        names = _kernel_free_ports(ex, Set{Symbol}(keys(captures)))
        bindings = Any[Expr(:(=), name, QuoteNode(getfield(captures, name)))
                       for name in names]
        closure = isempty(bindings) ? ex : Expr(:let, Expr(:block, bindings...), ex)
        return Expr(:call, GlobalRef(@__MODULE__, :_constructor_eval), mod, QuoteNode(closure))
    end
    args = Vector{Any}(undef, length(ex.args))
    for (index, arg) in enumerate(ex.args)
        args[index] = _kernel_toplevel_construction(arg, mod, locals, captures)
    end
    Expr(ex.head, args...)
end

# --- named boundaries ------------------------------------------------------

struct _KernelDefaultBoundary end
const _KERNEL_DEFAULT_BOUNDARY = _KernelDefaultBoundary()

# Emission chunk size for `_kernel_expand`. Recipe statements above this count
# are grouped into immediately-invoked closures to avoid O(N²) lowering of a
# single giant scope (each inline lambda contributes a nested function scope
# whose lowering cost grows with the enclosing scope size).
# Smaller groups lower faster (lowering is quadratic in the lambdas per scope)
# and compile no slower: measured on 8- and 16-regression RKPPL models, 10
# cut lowering 2.5-3x versus 50 and slightly reduced construction time,
# while 3 made construction slower again.
const _KERNEL_EXPAND_CHUNK = 10

Base.@nospecializeinfer _kernel_selection(@nospecialize(spec::KernelSpec),
                           selection, defaults::Vector{Symbol}, label::Symbol) =
    Tuple(_kernel_selected_values(spec, selection, defaults, label))

# The selection as one `Vector{Value}`, for preparation code that would
# otherwise specialize on a tuple type of the selection's width (`_value_list`).
Base.@nospecializeinfer function _kernel_selected_values(@nospecialize(spec::KernelSpec),
                           @nospecialize(selection), defaults::Vector{Symbol}, label::Symbol)
    chosen = selection === _KERNEL_DEFAULT_BOUNDARY ? Tuple(defaults) : selection
    items = chosen isa Tuple || chosen isa AbstractVector ? chosen : (chosen,)
    values = Value[]
    for item in items
        if item isa Symbol
            push!(values, spec[item])
        elseif item isa Value
            owned = get(getfield(spec, :graph).values, item.id, nothing)
            if owned === nothing || typeof(owned) !== typeof(item) ||
               owned.id != item.id || owned.name !== item.name
                throw(ArgumentError(
                "$label value $(item) does not belong to this KernelSpec"))
            end
            push!(values, owned)
        elseif label === :want && item isa Union{Tuple,NamedTuple}
            throw(ArgumentError(
                "the shaped want $(repr(chosen)) names the fields of a prepared result: " *
                "`prepare`, `prepare!`, `js_source` and `jax_source` accept one; " *
                "this call takes port names or Value objects"))
        else
            throw(ArgumentError(
                "$label entries must be port names or Value objects, got $(repr(item))"))
        end
    end
    values
end

# --- shaped WANTs ------------------------------------------------------------
# A WANT is a port name or `Value`, or a tuple of them: the flat boundary, which
# a prepared kernel returns positionally, a single value bare. A shaped WANT is
# a `NamedTuple`, or a tuple holding a tuple or one, whose leaves are port names
# or `Value`s (`(curve = :curve, count = :n)`, nested as deep as wanted): the
# WANT `js_source` and `jax_source` accept. `prepare` plans a shape's distinct
# leaves as a flat boundary and returns each result in the shape
# (`_ShapedKernel`), as an emitted module returns it (snag
# `kernelspec-prepa-ca8878b6`).

function _kernel_default_want_shape(spec::KernelSpec)
    names = getfield(spec, :want_names)
    length(names) == 1 ? only(names) : Tuple(names)
end

_kernel_want_leaves(w::Union{Symbol,Value}) = (w,)
_kernel_want_leaves(w::Union{Tuple,NamedTuple}) =
    Tuple(leaf for x in values(w) for leaf in _kernel_want_leaves(x))
_kernel_want_leaves(w) = throw(ArgumentError(
    "a want is a port name, a Value, or a Tuple or NamedTuple of them; got $(repr(w))"))

_kernel_shaped_want(w::NamedTuple) = true
_kernel_shaped_want(w::Tuple) = any(x -> x isa Union{Tuple,NamedTuple}, w)
_kernel_shaped_want(w) = false

# The positions of a shape's leaves in its flat boundary, in the shape's form:
# `S` is a tree of `Int`s, `N` the boundary's length.
struct _KernelWantShape{S,N} end

# `(flat, shape)`: the WANT to plan, and the shape of its result, or `nothing`
# for a flat WANT, which is planned as given.
function _kernel_want_shape(want)
    _kernel_shaped_want(want) || return want, nothing
    flat = Any[]
    for leaf in _kernel_want_leaves(want)
        any(x -> x === leaf, flat) || push!(flat, leaf)
    end
    isempty(flat) && throw(ArgumentError("the want $(repr(want)) names no port"))
    Tuple(flat), _KernelWantShape{_kernel_want_positions(want, flat),length(flat)}()
end
_kernel_want_positions(w::Union{Symbol,Value}, flat) = findfirst(x -> x === w, flat)::Int
_kernel_want_positions(w::Union{Tuple,NamedTuple}, flat) =
    map(x -> _kernel_want_positions(x, flat), w)

"""
A prepared kernel whose result takes the form of a shaped WANT: it calls
`target`, the kernel of the shape's flat boundary, and arranges its values as
the shape `S` places them (see `_kernel_want_shape`).
"""
struct _ShapedKernel{S,N,F}
    target::F
end

_kernel_shaped(::Nothing, kernel) = kernel
_kernel_shaped(::_KernelWantShape{S,N}, kernel) where {S,N} =
    _ShapedKernel{S,N,typeof(kernel)}(kernel)

@inline (kernel::_ShapedKernel)(args::Vararg{Any,N}; kwargs...) where {N} =
    _kernel_shaped_call(kernel, args, NamedTuple(kwargs))
@inline _kernel_shaped_call(kernel::_ShapedKernel, args, ::NamedTuple{()}) =
    _kernel_shape_result(kernel, kernel.target(args...))
@inline _kernel_shaped_call(kernel::_ShapedKernel, args, kwargs::NamedTuple) =
    _kernel_shape_result(kernel, kernel.target(args...; kwargs...))

# The generator runs in its definition world, so define its helpers first.
_kernel_shape_expr(position::Int, flat) = :(getfield($flat, $position))
_kernel_shape_expr(shape::Tuple, flat) =
    Expr(:tuple, (_kernel_shape_expr(x, flat) for x in shape)...)
_kernel_shape_expr(shape::NamedTuple, flat) =
    :(NamedTuple{$(keys(shape))}($(_kernel_shape_expr(Tuple(shape), flat))))

@generated function _kernel_shape_result(::_ShapedKernel{S,N}, out) where {S,N}
    # A one-value boundary returns its value bare.
    _kernel_shape_expr(S, N == 1 ? :((out,)) : :out)
end

inputs(kernel::_ShapedKernel) = inputs(kernel.target)
outputs(kernel::_ShapedKernel) = outputs(kernel.target)
code_expr(kernel::_ShapedKernel; kwargs...) = code_expr(kernel.target; kwargs...)

function Base.show(io::IO, kernel::_ShapedKernel{S}) where {S}
    print(io, "ShapedKernel(", S, ", ")
    show(io, kernel.target)
    print(io, ")")
end

"""
    extract(spec::KernelSpec; have=inputs(spec), want=outputs(spec)) -> KernelSpec

Create a transparent named-boundary view of `spec`.  The returned value shares
the same ordinary graph and named ports; only its default HAVE/WANT boundary is
changed.  Planning and preparation therefore use exactly the same recipes as
an explicit `plan(spec; have, want)` call.
"""
extract(@nospecialize(spec::KernelSpec); have = _KERNEL_DEFAULT_BOUNDARY,
        want = _KERNEL_DEFAULT_BOUNDARY) = _extract(_without_signature(spec), have, want)
function _extract(spec::KernelSpec{Nothing}, @nospecialize(have), @nospecialize(want))
    names(values) = Symbol[value.name for value in values]
    KernelSpec{Nothing}(spec.graph, spec.ports, spec.port_order,
                        names(_kernel_selected_values(spec, have, spec.have_names, :have)),
                        names(_kernel_selected_values(spec, want, spec.want_names, :want)), nothing)
end

# Construction sugar for an already-authored boundary.  Runtime values still
# go through `prepare(spec)(args...)`; calling the declarative spec itself is a
# graph-view operation and cannot hide execution.
(spec::KernelSpec)(; have = _KERNEL_DEFAULT_BOUNDARY,
                   want = _KERNEL_DEFAULT_BOUNDARY) =
    extract(spec; have = have, want = want)

# Application runs the default boundary, as `prepare(spec)(args...; kwargs...)`
# does. The graph keeps that kernel (`_graph_preparations`, graphops.jl), so
# the first call per graph version and preparation setting prepares it and
# every later call looks it up: about 1 ms of planning and lowering per call
# for a five-input kernel before (snag `direct-call-of-a-30927f43`). A caller
# holding `prepare(spec)` skips the lookup too.
(spec::KernelSpec)(arg, args...; kwargs...) =
    _kernel_direct_callable(spec)(arg, args...; kwargs...)

Base.@nospecializeinfer _kernel_direct_callable(@nospecialize(spec::KernelSpec)) =
    _kernel_signature_callable(_kernel_direct_kernel(spec), getfield(spec, :call_signature))

# The prepared kernel of the default boundary, from the graph's cache: the one
# positional application runs (and `ad_value_and_gradient(spec, …)`
# differentiates), prepared at the first call per graph version and setting.
Base.@nospecializeinfer function _kernel_direct_kernel(@nospecialize(spec::KernelSpec))
    g = getfield(spec, :graph)
    cache = _graph_preparations(g)
    # The key `_prepare_unbound!` computes, read from the port table without
    # building the boundary's values: those were most of a hit's cost.
    have_sig = _kernel_port_sig(spec, getfield(spec, :have_names); have = true)
    want_sig = _kernel_port_sig(spec, getfield(spec, :want_names))
    kernel = if have_sig === nothing || want_sig === nothing
        nothing
    else
        key = _unbound_key(g, nothing, have_sig, want_sig, (), nothing)
        @lock cache.lock get(cache.kernels, key, nothing)
    end
    kernel === nothing && (kernel = _prepare_unbound!(cache, g,
        _kernel_selected_values(spec, _KERNEL_DEFAULT_BOUNDARY, spec.have_names, :have),
        _kernel_selected_values(spec, _KERNEL_DEFAULT_BOUNDARY, spec.want_names, :want),
        (), nothing))
    kernel
end

# Read the canonical signature without constructing the boundary. When a
# HAVE repeats a class through an alias, only the full lookup (_have_sig)
# distinguishes repeated names from distinct positional slots.
Base.@nospecializeinfer function _kernel_port_sig(@nospecialize(spec::KernelSpec),
                                                  names::Vector{Symbol}; have = false)
    g, ports = getfield(spec, :graph), getfield(spec, :ports)
    ids = ValueId[]
    aliased = false
    for name in names
        port = get(ports, name, nothing)
        port === nothing && return nothing
        id = (port::Value).id
        cid = canon_id(g, id)
        aliased |= id != cid
        push!(ids, cid)
    end
    have && aliased && !allunique(ids) && return nothing
    ids
end

Base.@nospecializeinfer function _plan_with_inputs(@nospecialize(spec::KernelSpec), have, want)
    _plan_with_inputs(getfield(spec, :graph),
        _kernel_selected_values(spec, have, getfield(spec, :have_names), :have),
        _kernel_selected_values(spec, want, getfield(spec, :want_names), :want))
end

Base.@nospecializeinfer function plan(@nospecialize(spec::KernelSpec);
        have = _KERNEL_DEFAULT_BOUNDARY, want = _KERNEL_DEFAULT_BOUNDARY)
    first(_plan_with_inputs(spec, have, want))
end

Base.@nospecializeinfer function required_input_names(@nospecialize(spec::KernelSpec);
        have = _KERNEL_DEFAULT_BOUNDARY, want = _KERNEL_DEFAULT_BOUNDARY)
    flat, _ = _kernel_want_shape(want)
    p, requested = _plan_with_inputs(spec, have, flat)
    _required_input_names(p, requested)
end

# Resolve the spec-level `bound` NamedTuple (authored port name => data) into
# the `Value => data` pairs the plan-level partial-evaluation pass consumes,
# as one vector whatever the number of bound ports (`_bound_list`).
Base.@nospecializeinfer function _kernel_bound_pairs(@nospecialize(spec::KernelSpec),
                                                     @nospecialize(bound))
    bound isa NamedTuple || throw(ArgumentError(
        "spec-level bound must be a NamedTuple of authored port name => data; " *
        "got $(typeof(bound))"))
    ports = _kernel_selected_values(spec, keys(bound), spec.have_names, :have)
    pairs = Pair{Value,Any}[]
    for (index, port) in enumerate(ports)
        push!(pairs, port => getfield(bound, index))
    end
    pairs
end

"""
    prepare(spec::KernelSpec; have, want, passes=(), bound=(;), binding_cache=nothing, on_error=nothing, exemplars=nothing, type_stability=nothing, type_stability_level=nothing, unbound_names=nothing) -> callable

Prepare an authored kernel. With a non-empty `bound` NamedTuple
(`bound = (; X, y)`), the [`partial_evaluation`](@ref) pre-pass runs first:
each named HAVE port is fixed to the supplied value, the data-only subgraph
reachable from only those ports executes once here, and the returned kernel is
positional over the remaining HAVE ports in their selected order. The authored
signature convenience layer (positional defaults and keywords) applies only to
unbound default-boundary preparations. Do not change a bound array afterwards:
the kernel may keep what it computed from the old values. Bind the new values
with another `prepare`.

Names that alias one graph value may all be bound when their supplied values
have the same type and are `isequal`; the value is bound once. Conflicting
values for one graph value raise `ArgumentError`, including on a rebinding.

`exemplars` follows [`prepare`](@ref) on a `Plan`: it opts into native type
evidence for the remaining positional HAVE ports after binding.

A repeated bound preparation of the same kernel, boundary and bound port set
reuses the plan and compiled code of earlier bindings and runs only the
data-only subgraph on the new values (see `prepare` on a `Graph`), so binding
per request needs no caller-held cache; [`prepare!`](@ref) with a
[`PreparationCache`](@ref) gives that reuse an explicit lifetime.
To share data-only results across preparations of one binding, pass the
same [`BindingCache`](@ref) as `binding_cache` to each `prepare`.

The default `on_error = nothing` preserves authored assertions and throws.
Opt in with `on_error = :ignore` to replace visible `throw(...)` sites in
captured `@kernel` and `@traceable` source with `nothing`, including expanded
`@assert`s. The policy applies to native execution, tracing and bound-data
mathematics. Ordinary opaque function bodies keep their behavior. The policy
does not catch exceptions or return a fallback. A helper still converts its
result to the declared type, so returning `1.5` as `Int` throws `InexactError`.

`type_stability` selects whether preparation warns about a type instability or
refuses it, and `type_stability_level` how far it checks, as for
[`prepare`](@ref) on a `Plan`. `unbound_names` selects the same for a name the
kernel reads and its module does not define: `:warn` or `:error`.

`want` is a port name, whose value the kernel returns, or a tuple of them,
returned as a tuple (one name returns its value). It may also be a shaped
WANT: a `NamedTuple`, or a tuple holding a tuple or a `NamedTuple`, whose
leaves are port names, nested as deep as wanted, as `js_source` and
`jax_source` accept. The kernel then returns that shape, each name replaced by
its port's value: `want = (curve = :curve, count = :n)` returns
`(curve = …, count = …)`, and `want = (a = (:x, :y), b = :z)` returns
`(a = (x, y), b = z)`. A port named twice is computed once.
"""
prepare(@nospecialize(spec::KernelSpec); options...) =
    _prepare_spec(_without_signature(spec), getfield(spec, :call_signature); options...)
function _prepare_spec(spec::KernelSpec{Nothing}, @nospecialize(signature); have = _KERNEL_DEFAULT_BOUNDARY,
                 want = _KERNEL_DEFAULT_BOUNDARY, passes = (),
                 bound = NamedTuple(), binding_cache = nothing, on_error = nothing,
                 exemplars = nothing, type_stability = nothing,
                 type_stability_level = nothing, unbound_names = nothing,
                 branch_arms = nothing, simplify = nothing, bound_statistics = nothing,
                 _data_cache = nothing, _nonallocating = nothing)
    flat_want, shape = _kernel_want_shape(want)
    # A shaped WANT and the default boundary wrap the kernel they prepare; a
    # non-allocating one is prepared only where it is returned as it is.
    selection = shape === nothing && have !== _KERNEL_DEFAULT_BOUNDARY ? _nonallocating : nothing
    _kernel_shaped(shape, _with_unbound_names(unbound_names) do
    _with_branch_arms(branch_arms) do
    _with_settings(simplify, bound_statistics) do
        _with_type_stability(type_stability, type_stability_level) do
            isempty(bound) || return prepare(spec.graph;
                have = _kernel_selected_values(spec, have, spec.have_names, :have),
                want = _kernel_selected_values(spec, flat_want, spec.want_names, :want),
                passes = passes, bound = _kernel_bound_pairs(spec, bound),
                on_error = on_error, exemplars, binding_cache, _data_cache, _nonallocating = selection)
            prepared = prepare(plan(spec; have = have, want = flat_want); passes = passes,
                               on_error = on_error, exemplars, _nonallocating = selection)
            have === _KERNEL_DEFAULT_BOUNDARY || return prepared
            _kernel_signature_callable(prepared, signature)
        end
    end
    end
    end)
end

"""
    prepare!(cache, spec::KernelSpec; have, want, passes=(), bound=(;), type_stability=nothing, type_stability_level=nothing, unbound_names=nothing) -> callable

Like [`prepare`](@ref) on an authored kernel, reusing `cache`. With a
non-empty `bound` NamedTuple the [`partial_evaluation`](@ref) pre-pass runs as
in `prepare`, and the cache keeps the plan and the prepared data-only prefix per
bound port set and the compiled residual per type of the values it reads.
Rebinding data of types seen before costs the prefix's execution and nothing
else, but for the two kinds of kernels that [`PreparationCache`](@ref) names.
Use it where one graph is prepared repeatedly with fresh bound data (a
request-time binding per user interaction); the returned kernel is positional
over the remaining HAVE ports exactly as `prepare(spec; bound)` returns it.
A shaped `want` returns its shape, as for `prepare`.
"""
function prepare!(cache::PreparationCache, spec::KernelSpec;
                  have = _KERNEL_DEFAULT_BOUNDARY,
                  want = _KERNEL_DEFAULT_BOUNDARY, passes = (),
                  bound = NamedTuple(), on_error = nothing, type_stability = nothing,
                  type_stability_level = nothing, unbound_names = nothing,
                  simplify = nothing, bound_statistics = nothing)
    flat_want, shape = _kernel_want_shape(want)
    shape === nothing || return _kernel_shaped(shape, prepare!(cache, spec; have,
        want = flat_want, passes, bound, on_error, type_stability, type_stability_level,
        unbound_names, simplify, bound_statistics))
    isempty(bound) || return prepare!(cache, spec.graph;
        have = _kernel_selected_values(spec, have, spec.have_names, :have),
        want = _kernel_selected_values(spec, want, spec.want_names, :want),
        passes = passes, bound = _kernel_bound_pairs(spec, bound), on_error = on_error,
        type_stability, type_stability_level, unbound_names, simplify, bound_statistics)
    prepared = prepare!(cache, spec.graph;
                        have = _kernel_selection(spec, have, spec.have_names, :have),
                        want = _kernel_selection(spec, want, spec.want_names, :want),
                        passes = passes, on_error = on_error, type_stability,
                        type_stability_level, unbound_names, simplify)
    have === _KERNEL_DEFAULT_BOUNDARY || return prepared
    _kernel_signature_callable(prepared, spec.call_signature)
end

function prepare_nonallocating(spec::KernelSpec, exemplars...;
                               have = _KERNEL_DEFAULT_BOUNDARY,
                               want = _KERNEL_DEFAULT_BOUNDARY, passes = (),
                               bound = NamedTuple(), simplify = nothing,
                               bound_statistics = nothing, type_stability = nothing,
                               type_stability_level = nothing, unbound_names = nothing)
    isempty(bound) || return prepare_nonallocating(spec.graph, exemplars...;
        have = _kernel_selection(spec, have, spec.have_names, :have),
        want = _kernel_selection(spec, want, spec.want_names, :want),
        passes = passes, bound = _kernel_bound_pairs(spec, bound), simplify,
        bound_statistics, type_stability, type_stability_level, unbound_names)
    prepared = prepare_nonallocating(spec.graph, exemplars...;
        have = _kernel_selection(spec, have, spec.have_names, :have),
        want = _kernel_selection(spec, want, spec.want_names, :want),
        passes = passes, simplify, type_stability, type_stability_level, unbound_names)
    have === _KERNEL_DEFAULT_BOUNDARY || return prepared
    _kernel_signature_callable(prepared, spec.call_signature)
end

"""
    replica(spec::KernelSpec; batched, have=inputs(spec), want=outputs(spec), passes=())

Prepare the scalar authored kernel and lift the complete callable over a shared
trailing replica axis. See [`replica(::PreparedKernel)`](@ref).
"""
function replica(spec::KernelSpec;
                 batched,
                 have = _KERNEL_DEFAULT_BOUNDARY,
                 want = _KERNEL_DEFAULT_BOUNDARY,
                 passes = ())
    prepared = prepare(plan(spec; have = have, want = want); passes = passes)
    replicated = replica(prepared; batched = batched)
    have === _KERNEL_DEFAULT_BOUNDARY || return replicated
    _kernel_batched_signature_callable(replicated, spec.call_signature)
end

function replica(callable::_KernelSignatureCallable; batched)
    replicated = _replica(callable.target, batched)
    _kernel_batched_signature_callable(replicated, callable.signature)
end

"""
    prepare_batched(spec::KernelSpec; batched, have=inputs(spec),
                    want=outputs(spec), passes=(), reuse=false,
                    schedule=nothing, simplify=nothing) -> callable

First-class position batching for a scalar `@kernel`. The named HAVE ports
carry one shared trailing batch axis; all other HAVE ports are shared by every
position. A scalar batched port becomes a vector, a rank-`r` array batched port
becomes rank-`r + 1`, and every selected output is stacked on the same trailing
axis. Tuple and named-tuple trees preserve their structure. Native Julia stacks
a custom struct of type `T` as a `Vector{T}`, taking an independent snapshot
at each position with `deepcopy` for objects that can hold references.
An array-valued cell keeps its shape and is copied into
the outer stack: member arrays can differ in shape between members and
positions. The outer array shape and element type must agree across positions.
Untyped ports infer their rank from the actual batch container;
known numeric annotations retain strict rank checks. `batched` may be one port
name or a tuple of names; those names must be
unique and agree on the batch length.

This is position batching, not a likelihood `plate`: one scalar parameter
position is evaluated at each slice while data remains shared. The scalar graph
stays the mathematical authority, `plan` still owns HAVE/WANT selection and CSE,
and native execution evaluates independent positions in a generated typed
driver. A `PreparedADKernel` lifted with [`replica`](@ref) produces one
gradient per position.

The lifted kernel requires pure recipes and retains their internal loops and
lazy branches. Native execution hoists shared-only recipes, including plates,
scans and embedded kernels, and lowers both the hoisted prefix and the
per-position residual as `prepare` lowers a scalar kernel, so an inline plate
runs as its fused loop at every position. Unless `simplify = false`, each part
computes numerically fragile compositions in their stable form, as `prepare`
does; a composition of a per-position value over a hoisted one (`log(s)` of a
shared `s = exp(a)`) is computed as written, so the hoisted value is computed
once. The default allocates fresh stacked outputs;
retaining a result across calls is safe. It is not the allocation-free reducing
`plate` contract.

Native batching is serial unless `schedule=NativeScheduling(chunk_size=...,
workers=...)` explicitly opts in. The scheduler computes shared-only work once,
then distributes runtime position ranges among independent borrowed workers.
Each worker retains at most `chunk_size` positions and copies completed chunks
into the final stacked result. The result still spans the whole batch. Hints
are caller-selected: there is no automatic cost threshold. One job runs on
the calling task. Empty batches use the declared output types. For a scheduled
reader, `code_expr(reader)` returns `(; prefix, worker)`, the generated Julia
expressions. The prefix is `nothing` when there is no shared computation.
Scheduled instances, including
owning ones, retain worker buffers and are not reentrant; use `copy(template)`
per concurrent caller. Copies share computation and start with empty buffers.
Scheduling applies to native primal evaluation; prepare scalar AD with `scalar_kernel` and
lift it with `replica` for the existing per-position derivative path.

`reuse=true` opts into native borrowed stacked-output buffers. A later call may
overwrite every returned array; consume synchronously or `deepcopy` before
publishing, retaining or passing it to a callback. Prepare a template once,
then use `copy(template)` for each independent caller. Copy shares the scalar
graph and compiled callable with fresh empty buffer slots, without planning,
lowering or code generation, even when the template was already called.
Keyword/default signatures are preserved. Bound data and computation metadata
remain shared and read-only; previous outputs are neither shared nor copied.
Use one instance per concurrent caller. The reader keeps compatible dense outputs
for the two most recent nonempty batch widths, so a full chunk and a short tail
can alternate after warm-up. New element types or leading shapes require new
buffers. Buffers that overlap an input detach. Native lane scratch is shared
across widths for dense array inputs, authored plates and scans, top-level dotted
calls, numeric scalar–array products and array slices. Plate cells also reuse
eligible intermediate values. Serial readers also reuse buffers for eligible
shared computations, including `stack(cells; dims=1)` and `dims=2` for dense
numeric vectors. Shared inputs are read afresh on every call.
Use [`prepare_into`](@ref) to supply the final storage on each call.

To bind shared values, lift `prepare(spec; have, want, bound=(; shared...))` with
`vectorize`. Rebinding new values to the same ports and vectorizing again
reuses the position drivers lowered for an earlier binding with the same compiled
residual, and only the bound-data work runs again; [`PreparationCache`](@ref)
says when a binding is lowered again. To retain position-dependent work across calls, build a named
intermediate with one vectorized WANT cut, then supply that stacked intermediate
as a batched HAVE in a second cut of the same graph. No second model is needed.
"""
function prepare_batched(spec::KernelSpec;
                         batched,
                         have = _KERNEL_DEFAULT_BOUNDARY,
                         want = _KERNEL_DEFAULT_BOUNDARY,
                         passes = (),
                         reuse = false,
                         schedule = nothing,
                         simplify = nothing)
    selected_have = have === _KERNEL_DEFAULT_BOUNDARY ? inputs(spec) : have
    selected_want = want === _KERNEL_DEFAULT_BOUNDARY ? outputs(spec) : want
    replicated = _with_simplify(simplify) do
        prepared = prepare(plan(spec; have = selected_have, want = selected_want);
                           passes = passes)
        vectorize(prepared; batched, reuse, schedule)
    end
    have === _KERNEL_DEFAULT_BOUNDARY || return replicated
    _kernel_batched_signature_callable(replicated, spec.call_signature)
end

"""
    vectorize(kernel::PreparedKernel; batched, reuse=false, schedule=nothing,
              simplify=nothing) -> callable
    vectorize(spec::KernelSpec; batched, have=inputs(spec),
              want=outputs(spec), passes=(), reuse=false, schedule=nothing,
              simplify=nothing) -> callable

Lift a scalar kernel over position batching. This is the concise public spelling
for [`prepare_batched`](@ref); `replica` remains the equivalent lower-level
name. See that docstring for the batch-axis, output-shape, purity, and
allocation contract.

`simplify` is as for [`prepare`](@ref): unless it is `false`, the position
driver computes numerically fragile compositions in their stable form. A
`PreparedKernel` argument contributes its plan, not its setting, as for
[`prepare_nonallocating`](@ref).

For a native `reuse=true` result, `copy(kernel)` creates an independent execution
instance with empty output buffers and the same prepared computation. See
[`prepare_batched`](@ref) for its lifetime and concurrency contract.
"""
function vectorize(@nospecialize(kernel::PreparedKernel); batched, reuse = false,
                   schedule = nothing, simplify = nothing)
    # One method instance and one closure body for every kernel: a kernel's
    # type holds its whole operation table, and this entry and its closure,
    # compiled per type, cost 0.45 s of LLVM optimization in a web-simulator
    # first view (todo 181xtys). Julia types a closure by its captures' types,
    # so the kernel is captured through a `Ref{Any}` cell.
    captured = Ref{Any}((kernel, batched, schedule))
    _with_simplify(simplify) do
        target, names, scheduling = captured[]
        # A kernel `prepare(…; bound)` rebound from a cached template reuses
        # the position drivers lowered for an earlier binding (bound_vectorize.jl).
        _vectorize(getfield(target, :rebinding), target, names, reuse, scheduling)
    end
end

function vectorize(spec::KernelSpec;
                   batched,
                   have = _KERNEL_DEFAULT_BOUNDARY,
                   want = _KERNEL_DEFAULT_BOUNDARY,
                   passes = (),
                   reuse = false,
                   schedule = nothing,
                   simplify = nothing)
    prepare_batched(spec; batched, have, want, passes, reuse, schedule, simplify)
end

function vectorize(@nospecialize(callable::_KernelSignatureCallable); batched, reuse = false,
                   schedule = nothing, simplify = nothing)
    replicated = vectorize(callable.target; batched, reuse, schedule, simplify)
    _kernel_batched_signature_callable(replicated, callable.signature)
end

"Names of HAVE ports carrying the shared trailing batch axis."
batched_ports(kernel::ReplicatedKernel{B}) where {B} =
    Tuple(kernel.inputs[index].name for index in B)
batched_ports(kernel::GraphReplicatedKernel{B}) where {B} =
    Tuple(kernel.inputs[index].name for index in B)
batched_ports(kernel::BorrowedBatchedKernel) = batched_ports(kernel.target)
batched_ports(kernel::_KernelSignatureCallable) = batched_ports(kernel.target)

"The scalar prepared kernel retained as the mathematical authority."
scalar_kernel(kernel::ReplicatedKernel) = kernel.target
scalar_kernel(kernel::GraphReplicatedKernel) = kernel.target
scalar_kernel(kernel::BorrowedBatchedKernel) = scalar_kernel(kernel.target)
scalar_kernel(kernel::_KernelSignatureCallable) = scalar_kernel(kernel.target)

"""
    plate(spec::KernelSpec; have, want, batched, reduce = :+, simplify = nothing) -> PreparedKernel

Prepare a batched, loop-invariant-hoisting kernel from a scalar `@kernel` spec.
The `batched` HAVE ports (a name or a collection of names) are passed as arrays;
recipes that depend only on shared scalar ports are computed once, and the
single scalar `want` is mapped over the batched values and reduced (a sum by
default). Pass `reduce = nothing` to collect the per-element wants instead.

The native sum needs no intermediate array for a concrete numeric result.
It infers the cell type even for empty inputs and widens small integers as
Julia's `sum` does. When inference leaves the result unknown, it collects
the cells for `sum`. Declare the output type to give an empty batch a zero
in that case. See [`lower_batched`](@ref). `simplify` is as for
[`prepare`](@ref): unless it is `false`, numerically fragile compositions are
computed in their stable form (`log(exp(u))` as `u`).
"""
function plate(spec::KernelSpec; have, want, batched, reduce = :+, simplify = nothing)
    p = plan(spec; have = have, want = want)
    _prepare_batched(p; batched = batched, reduce = reduce, simplify = simplify)
end

"""
    scan(xs, ys...; init, include_init = false) do carry, x, y...
        …
        (new_carry, output)
    end
    scan(xs, ys...; init, history = h0) do carry, x, y..., earlier
        …
        (new_carry, output)
    end

Author a bounded SEQUENTIAL recurrence inside a `@kernel` / `@ppl` body. The
positionals are the sequences to scan over, advanced in lockstep (they must
share axes); `init` seeds the threaded `carry`. The step reads any other
enclosing value whole, as a closure. A trailing `Ref(shared)` operand also passes
a value whole. The do-block
receives `(carry, x, y...)` and must end with the 2-tuple `(new_carry,
output)`; `scan` returns the vector `[output…]`. A compound carry may be carried
as a `NamedTuple` (`init = (; a, b)`, read `carry.a`). Empty sequences run no
step and return an empty vector of the step's inferred output type.

With the literal `include_init = true`, `scan` returns `[init, output…]`, one
element longer than the sequences and written into a single buffer: the
trajectory `[R₀, R₁, …, Rₙ]` of a recurrence whose output is its next carry.
Its value and element type (`promote_type(typeof(init), output type)`) are
those of `vcat([init], scan(…; init))` without the second vector; empty
sequences return `[init]`.

With `history = h0` (a number) the do-block takes one more, last argument: the
result vector being written, read-only. At step `j` its entry `i` is step `i`'s
output for `i < j` and `h0` from `j` on, on every backend, so a recurrence over
all earlier outputs (`sum(earlier[i] * u[j - i] for i in 1:j-1; init = 0.0)`,
with `j` from a lockstep `eachindex(xs)`) needs no carried copy of them. The
result's element type is `typeof(h0)`. A carry may not hold the history, and
`history` cannot be combined with `include_init = true`.

With `history = leading` (a vector), the result starts with those entries:
it is `[leading; output…]`, step `j` writes entry `length(leading) + j`, and
the last argument is that whole vector, with entries not written yet at
`zero(eltype(leading))`. A recurrence seeded with `a[1:m]` thus reads its seeds
and earlier steps from one vector.

With `history = (a = leading_a, b = leading_b, ...)`, each named column uses
the number or vector semantics above independently. The last argument and
the scan result are named tuples of column vectors; the step returns a named
tuple of scalar outputs with those same names. Each vector seed contributes
its own prefix, and each column retains its seed's element type.

It lowers to one retained ordered loop, so a natural sequential recurrence
needs no closed-form rewrite. This is `@kernel` authoring sugar recognized by
the macro as a recipe's right-hand side, like an authored `plate`; it is not a
callable runtime function outside a kernel body.
"""
function scan(args...; kwargs...)
    throw(ArgumentError(
        "`scan(...) do carry, x … end` is @kernel authoring sugar, recognized " *
        "inside a @kernel/@ppl body; it is not a runtime function. Author it in a " *
        "kernel body."))
end

# Boundary reads never use the call-signature parameter `S`, which is unique
# per authored kernel; specializing on it would compile these once per spec.
Base.@nospecializeinfer inputs(@nospecialize(spec::KernelSpec)) = _kernel_selection(
    spec, _KERNEL_DEFAULT_BOUNDARY, getfield(spec, :have_names), :have)
Base.@nospecializeinfer outputs(@nospecialize(spec::KernelSpec)) = _kernel_selection(
    spec, _KERNEL_DEFAULT_BOUNDARY, getfield(spec, :want_names), :want)

# --- pure named-port composition ------------------------------------------

# `port_name` maps each of `spec`'s port names to its name in `ports`
# (`rename`); composition keeps every name.
function _kernel_clone_value_map!(graph::Graph, ports::Dict{Symbol,Value},
                                  spec::KernelSpec, port_name = identity)
    public_ids = Dict(value.id => ports[port_name(name)] for (name, value) in spec.ports)
    # What a recipe assigns to an input is shown under the input's name.
    renamed = Dict{ValueId,Symbol}()
    port_name === identity || for (name, value) in spec.ports
        value.declaration === nothing && continue
        foreach(id -> renamed[id] = port_name(name), _kernel_input_assignments(spec.graph, value))
    end
    mapped = Dict{ValueId,Value}()
    for id in sort!(collect(keys(spec.graph.values)))
        source = spec.graph.values[id]
        mapped[id] = get(public_ids, id) do
            # Nested inclusions carry graph-visible values which intentionally
            # are not public ports.  Preserve them by identity mapping rather
            # than assuming every recipe value can be recovered by name.
            value!(graph, get(renamed, id, source.name), valtype(source);
                   declaration = source.declaration)
        end
    end
    mapped
end

function _kernel_clone_recipes!(graph::Graph, mapped::Dict{ValueId,Value},
                                spec::KernelSpec,
                                keyed::Union{Nothing,_KeyedRecipes} = nothing)
    # The merged graph's recipe for each of `spec`'s.
    placed = Int[]
    splice_key = _SpliceKeys(graph, mapped, spec.graph)
    for recipe in spec.graph.recipes
        ins = Tuple(_input_list(value -> mapped[value.id], recipe.inputs))
        outs = Tuple(_input_list(value -> mapped[value.id], recipe.outputs))
        push!(placed, _add_recipe!(graph, ins, outs, recipe.op, recipe.cost,
             splice_key(recipe), recipe.effectful, recipe.source, keyed).id)
    end
    placed
end

# The input checks of `source` (`InputCheck`), on the values `mapped` clones.
# A call's check names the values of that call, so a result that `merge`
# replaced (`old`) stays the call's own.
function _kernel_clone_checks!(graph::Graph, mapped::Dict{ValueId,Value}, source::Graph,
                               old::Dict{ValueId,Value} = Dict{ValueId,Value}(); called = ())
    for c in source.checks
        f = c.f isa _AuthoredCallCheck ?
            typeof(c.f)(Tuple(_input_list(v -> get(old, v.id, mapped[v.id]), c.f.body))) : c.f
        push!(graph.checks, InputCheck(mapped[c.input].id, f,
            map(a -> a isa Value ? mapped[a.id] : a, c.args), c.owed,
            c.called || canon_id(source, c.input) in called))
    end
    graph
end

function _kernel_clone_aliases!(graph::Graph, mapped::Dict{ValueId,Value},
                                spec::KernelSpec,
                                relations = sort!([(id, canon_id(spec.graph, id))
                                                   for id in keys(spec.graph.aliases)]))
    for (source_id, target_id) in relations
        alias = mapped[source_id]
        canonical = mapped[target_id]
        alias_id = alias.id
        canonical_id = canon_id(graph, canonical.id)
        source_id = canon_id(graph, alias_id)
        source_id == canonical_id && continue
        source_type = valtype(graph.values[source_id])
        canonical_type = valtype(graph.values[canonical_id])
        if source_type != canonical_type
            # An unannotated class joins a typed one under the typed root
            # (`_kernel_alias!`); two different declarations do not merge.
            source_type === Any || canonical_type === Any || throw(ArgumentError(
                "cannot merge structural aliases for value :$(alias.name): " *
                "$source_type does not match $canonical_type"))
            source_type === Any ? (graph.aliases[source_id] = canonical_id) :
                                  (graph.aliases[canonical_id] = source_id)
        elseif source_id != alias_id
            # A repeated transparent inclusion can attach the same public
            # boundary to another fresh internal child value.  Union that new
            # root into the already-established canonical class instead of
            # requiring one alias source to point at two targets.
            graph.aliases[canonical_id] = source_id
        else
            graph.aliases[source_id] = canonical_id
        end
        graph.version += 1
    end
    graph
end

function _kernel_reindex_producers!(graph::Graph)
    empty!(graph.producers)
    for recipe in graph.recipes, output in recipe.outputs
        producers = get!(graph.producers, canon_id(graph, output.id), Int[])
        recipe.id in producers || push!(producers, recipe.id)
    end
    graph.version += 1
    graph
end

"""
    merge(base::KernelSpec, fragment::KernelSpec; boundary=:base, replace=()) -> KernelSpec

Create a fresh composed kernel by unifying same-name, same-type ports and
copying both recipe sets into a new ordinary graph. Type mismatches are rejected
before construction. The inputs and outputs of `base` remain the default, so a
fragment that merely adds observables preserves the base kernel's drop-in call
contract. Use the explicit `boundary=:fragment` option to replace both defaults
with the fragment boundary.

A name has one computation. If both kernels assign it and compute it
differently, `merge` throws an `ArgumentError` that names it: the merged kernel
would use one of the two and ignore the other. Equal computations are fine, and
so is one that a kernel declares with `@recipe` as another way to compute the
same value. `x + 1` and `x + 1.0` are two computations, because a function may
have a method for each type.

`replace = (:y, ...)` names values that `fragment` computes anew. The merged
kernel computes them as `fragment` does, and everything in `base` that reads
such a value reads the new one:

    @kernel model(x::Float64) = begin
        y::Float64 = exp(x)
        total::Float64 = 2y
    end
    @kernel linear(x::Float64) = begin
        y::Float64 = 1 + x
    end
    merge(model, linear; replace = (:y,))   # total = 2 * (1 + x)

To extend a value instead of replacing it, `ReactiveKernels.rename` the old one
and compute the new one from it.
"""
function Base.merge(base::KernelSpec, fragment::KernelSpec; boundary::Symbol = :base,
                    replace = ())
    boundary in (:base, :fragment) || throw(ArgumentError(
        "kernel merge boundary must be :base or :fragment, got $(_repr_of(boundary))"))
    _kernel_merge((base, fragment), boundary === :base ? base : fragment, replace)
end

# One fresh graph with the recipes of every spec, in order, and the boundary of
# `chosen`. Each spec is cloned once: merging them pairwise instead clones the
# first again for every later one. A spec's type names its call signature, so
# this is not compiled again for every combination of specs.
Base.@nospecializeinfer function _kernel_merge(
        @nospecialize(specs::Tuple{Vararg{KernelSpec}}), @nospecialize(chosen::KernelSpec),
        @nospecialize(replace = ()))
    replaced = Symbol[]
    for name in (replace isa Symbol ? (replace,) : replace)
        push!(replaced, name::Symbol)
    end
    cuts = _kernel_replacements(specs, replaced)
    graph = Graph()
    ports = Dict{Symbol,Value}()
    order = Symbol[]
    for position in eachindex(specs)
        spec = specs[position]::KernelSpec
        spec_ports = getfield(spec, :ports)
        # A later spec joins the ports declared so far. The second spec joins
        # the first spec's own ports.
        known = position == 2 ? getfield(specs[1]::KernelSpec, :ports) : ports
        if position > 1
            for name in sort!(collect(intersect(keys(known), keys(spec_ports))))
                left = valtype(known[name])
                right = valtype(spec_ports[name])
                left == right || throw(ArgumentError(
                    "cannot merge kernel port :$name: base type $left does not match fragment type $right"))
            end
        end
        for name in getfield(spec, :port_order)
            if haskey(ports, name)
                old = ports[name]
                declaration = spec_ports[name].declaration
                if declaration !== nothing && (old.declaration === nothing ||
                   declaration.role === :local && old.declaration.role === :input &&
                   declaration.type === old.declaration.type)
                    replacement = Value{valtype(old)}(old.id, old.name, spec_ports[name].declaration)
                    ports[name] = replacement
                    graph.values[old.id] = replacement
                end
                continue
            end
            _kernel_declare!(graph, ports, order, name, valtype(spec_ports[name]),
                             spec_ports[name].declaration)
        end
    end
    values = Dict{ValueId,Value}[]
    for spec in specs
        push!(values, _kernel_clone_value_map!(graph, ports, spec))
    end
    # The hidden value that takes the result of each computation a spec gives up.
    olds = Dict{ValueId,Value}[Dict{ValueId,Value}() for _ in specs]
    for position in eachindex(specs), id in sort!(collect(cuts[position]))
        v = getfield(specs[position]::KernelSpec, :graph).values[id]
        # Another name can still share this result. Keep its conversion, including
        # the distinction between typed and untyped recipes of inputs, but leave
        # the input's own check on the public port.
        declaration = _converts(v.declaration) ? v.declaration : nothing
        olds[position][id] = value!(graph, _kernel_scoped_port(v.name, :replaced), valtype(v);
                                     declaration)
    end
    # Boundary/internal aliases must be established before recipe insertion so
    # provenance CSE sees the final canonical inputs.
    for position in eachindex(specs)
        isempty(cuts[position]) ?
            _kernel_clone_aliases!(graph, values[position], specs[position]) :
            _kernel_clone_aliases!(graph, values[position], specs[position],
                                   _kernel_kept_aliases(specs[position], cuts[position]))
    end
    # Every recipe of the new graph is cloned here, each under its provenance
    # key: look an earlier recipe with that key up by the key.
    keyed = _KeyedRecipes()
    placed = Vector{Int}[]
    for position in eachindex(specs)
        spec, cut = specs[position]::KernelSpec, cuts[position]
        push!(placed, isempty(cut) ?
            _kernel_clone_recipes!(graph, values[position], spec, keyed) :
            _kernel_rebuild_recipes!(graph, values[position], spec, keyed, olds[position]))
        _kernel_clone_definitions!(graph, values[position], getfield(spec, :graph);
                                   placed = placed[position], cut)
    end
    for position in eachindex(specs)
        _kernel_clone_checks!(graph, values[position],
            getfield(specs[position]::KernelSpec, :graph), olds[position])
    end
    _kernel_reindex_producers!(graph)
    _kernel_check_definitions(graph, specs, placed, replaced)

    KernelSpec(graph, ports, order, copy(getfield(chosen, :have_names)),
               copy(getfield(chosen, :want_names)), getfield(chosen, :call_signature))
end

"""
    compose(specs::KernelSpec...; boundary=:base, replace=()) -> KernelSpec

Compose declarative specs by named ports. The default preserves the first
spec's boundary through every merge. `boundary=:fragment` explicitly adopts
the final spec's boundary. To join a port to a value of another name, rename
the port first with `ReactiveKernels.rename`.

As for `merge`, a name that two specs assign from different computations is an
error, and `replace = (:y, ...)` takes the last spec's computation of `y`.
"""
function compose(first::KernelSpec, rest::KernelSpec...; boundary::Symbol = :base, replace = ())
    boundary in (:base, :fragment) || throw(ArgumentError(
        "kernel composition boundary must be :base or :fragment, got $(repr(boundary))"))
    isempty(rest) && return Base.merge(first, @kernel(begin end); boundary = :base, replace)
    _kernel_merge((first, rest...), boundary === :base ? first : rest[end], replace)
end

"""
    ReactiveKernels.rename(spec::KernelSpec, old => new, ...) -> KernelSpec

Create a fresh kernel whose port `old` is named `new`, for each pair. The
recipes, their operations and their plate and scan bodies are the same; `spec`
is unchanged. The port order, the default HAVE/WANT boundary and the call
signature keep their positions under the new names, so a renamed keyword port
takes its new name as the keyword.

Use it to [`compose`](@ref) a kernel whose port has a different name from the
value that should feed it, for example a summary written once against a port
`prediction` and a model whose prediction value is named at run time:

    compose(model, ReactiveKernels.rename(summaries, :prediction => node))

Renaming evaluates no source, so it also works while a downstream package
image is generated. Each `old` must be a port of `spec`, named once, and the
renamed ports must have distinct names; ports are joined by `compose`, not
by renaming them to one name. `rename` is not exported, since `DataFrames`
exports a function of that name.
"""
Base.@nospecializeinfer function rename(@nospecialize(spec::KernelSpec),
                                        pairs::Pair{Symbol,Symbol}...)
    ports = getfield(spec, :ports)
    order = getfield(spec, :port_order)
    names = Dict{Symbol,Symbol}()
    for (old, new) in pairs
        haskey(ports, old) || throw(ArgumentError(
            "cannot rename :$old: the kernel has no port :$old; available ports: " *
            join(string.(order), ", ")))
        haskey(names, old) && throw(ArgumentError(
            "cannot rename :$old twice (to :$(names[old]) and to :$new)"))
        names[old] = new
    end
    port_name(name::Symbol) = get(names, name, name)
    renamed = Symbol[port_name(name) for name in order]
    if !allunique(renamed)
        for name in unique(renamed)
            sources = order[renamed .== name]
            length(sources) == 1 || throw(ArgumentError(
                "cannot rename ports to :$name: it would name the ports " *
                join(string.(":", sources), " and ") * "; rename onto a free name, " *
                "or join same-name ports with `compose`"))
        end
    end

    graph = Graph()
    new_ports = Dict{Symbol,Value}()
    new_order = Symbol[]
    for name in order
        _kernel_declare!(graph, new_ports, new_order, port_name(name),
                         valtype(ports[name]), ports[name].declaration)
    end
    values = _kernel_clone_value_map!(graph, new_ports, spec, port_name)
    _kernel_clone_aliases!(graph, values, spec)
    # The same recipes, each with its own `cse_key`. The provenance keys that a
    # splice assigns (`_kernel_clone_recipes!`) would merge recipes this graph
    # keeps apart: an authored call's checked boundary with its synthesized
    # inverse, which joined the caller's value to the unchecked child result.
    for recipe in spec.graph.recipes
        _push_recipe!(graph, Tuple(_input_list(v -> values[v.id], recipe.inputs)),
                      Tuple(_input_list(v -> values[v.id], recipe.outputs)), recipe.op,
                      recipe.cost, recipe.cse_key, recipe.effectful, recipe.source)
    end
    _kernel_clone_checks!(graph, values, spec.graph)
    _kernel_clone_definitions!(graph, values, spec.graph)
    _kernel_reindex_producers!(graph)
    KernelSpec(graph, new_ports, new_order,
               Symbol[port_name(name) for name in getfield(spec, :have_names)],
               Symbol[port_name(name) for name in getfield(spec, :want_names)],
               _kernel_rename_signature(getfield(spec, :call_signature), port_name))
end

_kernel_rename_signature(::Nothing, port_name) = nothing
_kernel_rename_signature(signature::_KernelCallSignature{P,K,M,T}, port_name) where {P,K,M,T} =
    _kernel_call_signature(Val(map(port_name, P)), Val(map(port_name, K)), Val(M),
                           signature.defaults, T)
# An endpoint signature names owner ports, or holds a caller's values once
# retargeted; only names are renamed.
function _kernel_rename_signature(::_KernelEndpointCallSignature{I,E}, port_name) where {I,E}
    rename_name(x) = x isa Symbol ? port_name(x) : x
    _kernel_endpoint_call_signature(Val(map(rename_name, I)), Val(map(rename_name, E)))
end

# The field `Name` of a record: the operation `record_input` gives each port it
# reads from a record. Native evaluation calls it, and `cpp_source` and
# `jax_source` translate it as they translate a kernel body's `record.Name`.
struct _RecordField{Name} end
@inline (::_RecordField{Name})(record) where {Name} = getfield(record, Name)
Base.show(io::IO, ::_RecordField{Name}) where {Name} = print(io, "record.", Name)

"""
    ReactiveKernels.record_input(spec::KernelSpec, name => fields) -> KernelSpec

Create a fresh kernel that takes the input ports `fields` lists as the fields
of one input `name`, a `NamedTuple`. `fields` is a tuple or vector of
`field => port` pairs, or of port names for a field named like its port. Each
listed port is read from its field and is no longer an input; `name` takes the
place of the first of them among the inputs. A recipe of `spec` that computes a
listed port, such as a value [`cpp_data_split`](@ref) prepared, is left out, so
the field is the port's only source. The other inputs, the ports, the other
recipes, the outputs and `spec` itself are unchanged.

Use it to pass the data a kernel reads under many names as one value:

    k = ReactiveKernels.record_input(model, :data => (:cases => :cases, :s => :s_value))
    prepare(k)(u, (; cases, s))

A record may have more fields than the kernel reads. Each read is the field
read `record.field` a kernel body writes, so native evaluation,
differentiation with respect to the other inputs, `cpp_source` and
`jax_source` treat the kernel as one written with those reads. Building it
evaluates no source, so it also works while a downstream package image is
generated. Each listed port must be an input of `spec`, listed once, the
fields must be distinct, and `name` must not name a port of `spec`. The new
kernel is called positionally over its inputs. `record_input` is not exported.
"""
Base.@nospecializeinfer function record_input(@nospecialize(spec::KernelSpec),
                                              @nospecialize(input::Pair))
    name, fields = input
    name isa Symbol || throw(ArgumentError(
        "a record input is `name => fields` with a Symbol name; got $(repr(name))"))
    ports = getfield(spec, :ports)
    order = getfield(spec, :port_order)
    have = getfield(spec, :have_names)
    haskey(ports, name) && throw(ArgumentError(
        "cannot take a record input :$name: the kernel has a port :$name; " *
        "give the record another name"))
    reads = Pair{Symbol,Symbol}[_record_field_pair(f) for f in fields]
    isempty(reads) && throw(ArgumentError("the record input :$name reads no field"))
    read = Symbol[]
    for (field, port) in reads
        haskey(ports, port) || throw(ArgumentError(
            "cannot read :$port from the record :$name: the kernel has no port :$port; " *
            "available ports: " * join(string.(order), ", ")))
        port in have || throw(ArgumentError(
            "cannot read :$port from the record :$name: it is not an input of the kernel; " *
            "its inputs are " * join(string.(have), ", ")))
        port in read && throw(ArgumentError(
            "cannot read :$port from the record :$name twice"))
        push!(read, port)
    end
    fieldnames_ = first.(reads)
    allunique(fieldnames_) || throw(ArgumentError(
        "the record input :$name reads the field :" *
        string(first(f for f in fieldnames_ if count(==(f), fieldnames_) > 1)) *
        " for two ports; each field feeds one port"))

    graph = Graph()
    new_ports = Dict{Symbol,Value}()
    new_order = Symbol[]
    anchor = first(p for p in order if p in read)
    for port in order
        port === anchor && _kernel_declare!(graph, new_ports, new_order, name, NamedTuple)
        _kernel_declare!(graph, new_ports, new_order, port, valtype(ports[port]),
                         ports[port].declaration)
    end
    values = _kernel_clone_value_map!(graph, new_ports, spec)
    _kernel_clone_aliases!(graph, values, spec)
    # The same recipes, each with its own `cse_key`, as `rename` copies them,
    # except that none computes a listed port: an input is given, and the planner
    # would otherwise weigh its recipe against the field read. A recipe that
    # computes other values too keeps those.
    given = Set(canon_id(graph, new_ports[port].id) for port in read)
    placed = Int[]
    for recipe in spec.graph.recipes
        outputs, key = Tuple(_input_list(v -> values[v.id], recipe.outputs)), recipe.cse_key
        listed = Bool[]
        for v in outputs
            push!(listed, canon_id(graph, v.id) in given)
        end
        if isempty(listed) || !all(listed)
            if any(listed)
                outputs = map((v, l) -> l ? value!(graph, v.name, valtype(v); declaration = v.declaration) : v,
                              outputs, Tuple(listed))
                key = nothing
            end
            _push_recipe!(graph, Tuple(_input_list(v -> values[v.id], recipe.inputs)), outputs, recipe.op,
                          recipe.cost, key, recipe.effectful, recipe.source)
        end
        push!(placed, length(graph.recipes))
    end
    record = new_ports[name]
    for (field, port) in reads
        _push_recipe!(graph, (record,), (new_ports[port],), _RecordField{field}(),
                      0.0, nothing, false, _NO_KERNEL_SOURCE)
    end
    _kernel_clone_checks!(graph, values, spec.graph)
    _kernel_clone_definitions!(graph, values, spec.graph; placed)
    _kernel_reindex_producers!(graph)
    new_have = Symbol[]
    for port in have
        port in read ? (name in new_have || push!(new_have, name)) : push!(new_have, port)
    end
    KernelSpec(graph, new_ports, new_order, new_have,
               copy(getfield(spec, :want_names)), nothing)
end

_record_field_pair(read::Pair{Symbol,Symbol}) = read
_record_field_pair(port::Symbol) = port => port
_record_field_pair(read) = throw(ArgumentError(
    "a record field is `field => port` or a port name; got $(repr(read))"))

include("constructor_scopes.jl")
include("statement_locals.jl")
include("kernel_constructors.jl")
