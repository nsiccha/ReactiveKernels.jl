@inline function (f::_CompiledHelper)(args::Vararg{Any,N}; kwargs...) where {N}
    _kernel_signature_invoke(f, args, NamedTuple(kwargs))
end

# Resolve annotations as names or type applications. A call in a signature
# would execute provider code at build time.
function _helper_type(ex, mod, bindings)
    ex === nothing && return Any
    ex isa Type && return ex
    if Meta.isexpr(ex, :curly)
        base = _helper_type(first(ex.args), mod, bindings)
        return Core.apply_type(base, (_helper_type(a, mod, bindings) for a in ex.args[2:end])...)
    end
    T = _helper_binding(ex, mod, bindings)
    T isa Type || throw(ArgumentError("compile_helper cannot resolve the type `$ex`"))
    T
end

function _helper_binding(ex, mod, bindings)
    # Generated sources can splice the owner of a qualified name directly.
    # Resolve its fields on that module even when a local has the same name.
    if ex isa Module
        return ex
    elseif ex isa QuoteNode && ex.value isa Module
        return ex.value
    elseif ex isa Symbol
        haskey(bindings, ex) && return getfield(bindings, ex)
        return isdefined(mod, ex) ? getglobal(mod, ex) : nothing
    elseif ex isa GlobalRef
        return _kernel_resolve_binding(mod, ex)
    elseif Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode
        parent = _helper_binding(ex.args[1], mod, bindings)
        name = ex.args[2].value
        parent isa Module && name isa Symbol && isdefined(parent, name) &&
            return getglobal(parent, name)
    end
    nothing
end

# Module and DataType fields erase which module or type the caller supplied.
# Keep that identity in the environment type, even for two modules with the
# same path. Julia's let handles local shadowing, field names and quotes.
_helper_value(::Val{v}) where {v} = v

# On Julia 1.10 reading a field of type Type{T} gives inference Type{T},
# but applying parameters to that read (T{...}) can still infer Any when T
# is a UnionAll. Reading the same T as a method parameter gives Core.Const(T).
# Keep the actual type in the field for graph inspection and source emitters.
_helper_value(::Type{T}) where {T} = T

Base.@nospecializeinfer function _type_capture_scope(body, @nospecialize(captures::NamedTuple),
                                                     renamed = nothing)
    isempty(captures) && return body
    names = Symbol[]
    for name in keys(captures)
        value = getfield(captures, name)
        value isa UnionAll && _constructor_type_binding(value) || continue
        push!(names, renamed === nothing ? name : renamed[name])
    end
    _helper_scope(body, names)
end

function _helper_scope(body, constants)
    isempty(constants) && return body
    reads = [Expr(:(=), n, Expr(:call, GlobalRef(@__MODULE__, :_helper_value), n))
             for n in constants]
    Expr(:let, Expr(:block, reads...), body)
end

# The source emitters resolve a module or type from the captured object.
# Unpack just the leading bindings generated above, leaving the authored
# body and any ordinary Val arguments untouched.
Base.@nospecializeinfer function _helper_unpack_scope(body, @nospecialize(captures))
    Meta.isexpr(body, :let, 2) && Meta.isexpr(body.args[1], :block) || return body, captures
    fields = Pair{Symbol,Any}[]
    for binding in body.args[1].args
        Meta.isexpr(binding, :(=), 2) || return body, captures
        name, read = binding.args
        name isa Symbol && Meta.isexpr(read, :call, 2) &&
            read.args[1] === GlobalRef(@__MODULE__, :_helper_value) &&
            read.args[2] === name && haskey(captures, name) || return body, captures
        field = getfield(captures, name)
        field isa Union{Val,UnionAll} || return body, captures
        value = _helper_value(field)
        value isa Union{Module,Type} || return body, captures
        push!(fields, name => value)
    end
    isempty(fields) && return body, captures
    body.args[2], merge(captures, (; fields...))
end

# A `KernelSpec` called by position looks its prepared kernel up in its graph on
# every call, which inference cannot see through. A scope that only calls the
# kernel holds the prepared one instead, as a lazy arm of a kernel does
# (`_kernel_prepare_child`). Any other read, such as `child(; want = :y)` or
# `map(child, xs)`, keeps the graph.
_helper_capture(value, name, body) = value
_helper_capture(spec::KernelSpec, name, body) =
    _helper_only_calls(body, name) ? _kernel_direct_callable(spec) : spec

# Whether `x` reads `name` only as the function of `name(a, ...)` or
# `name.(a, ...)`.
_helper_only_calls(x, name) = true
_helper_only_calls(x::Symbol, name) = x !== name
function _helper_only_calls(x::Expr, name)
    operands = if Meta.isexpr(x, :call) && x.args[1] === name
        x.args[2:end]
    elseif Meta.isexpr(x, :., 2) && x.args[1] === name && Meta.isexpr(x.args[2], :tuple)
        x.args[2].args
    else
        return all(a -> _helper_only_calls(a, name), x.args)
    end
    !isempty(operands) &&
        !any(a -> a isa Expr && a.head in (:parameters, :kw, :(...)), operands) &&
        all(a -> _helper_only_calls(a, name), operands)
end

# Each default and the body have their own lexical scope. In particular a
# default can read an outer binding hidden in the body by a later argument.
function _helper_record(params, body, mod, bindings, native = _kernel_source_native_scope(body))
    own = Set{Symbol}(params)
    if native
        refusal = _constructor_refusal(Expr(:->, Expr(:tuple, params...), body), keys(bindings))
        refusal === nothing || throw(ArgumentError(
            "compile_helper cannot build this body without Julia's own closure lowering: " *
            "$refusal. A nested function takes plain names or one typed name and assigns only " *
            "its own locals, and what it reads from the scope around it must be assigned " *
            "before the function is created and not again"))
        # An assigned name is a local of the helper and hides the binding.
        union!(own, _scope_function_locals(body))
    end
    mentioned = _kernel_mentioned_names!(Set{Symbol}(), body)
    names = Tuple(n for n in keys(bindings) if n in mentioned && !(n in own))
    constants = Tuple(n for n in names if getfield(bindings, n) isa Union{Module,Type})
    captures = NamedTuple{names}(map(names) do n
        value = getfield(bindings, n)
        n in constants ? Val(value) : _helper_capture(value, n, body)
    end)
    arguments = Expr(:tuple, params...)
    native && (body = _constructor_lift(body, union!(own, names), mod, constants))
    source = Expr(:->, arguments, _helper_scope(body, constants))
    _kernel_compiled_source(captures, source, mod)
end

"""
    compile_helper(def::Expr; mod::Module, bindings::NamedTuple = (;)) -> Function

Build a callable from one named Julia function definition supplied as a value.
The caller can immediately invoke it or pass it as a callback. The name in
`def` is never installed in `mod`. Free names read the supplied `bindings`
and then globals of `mod`. Each build holds its own values. You can bind
modules and types directly, for example `(; scope = Statistics, T = Float64)`
for a body `T(scope.mean(x))`. The compiler sees the specific module and
type while numerical captures remain runtime values.

For example, `compile_helper(:(shift(x; offset) = leaf(x) .+ offset);
mod = @__MODULE__, bindings = (; leaf = identity))` returns a function that
accepts a required keyword `offset`.

Use ordinary named arguments with optional type names and defaults. Keywords
may be required. A lambda or `do` block with one argument can give it a type
such as `i::Int`. A mismatched argument raises a `MethodError`. These functions and
generators can read the arguments and locals around them and assign their own
locals. A declaration such as `local t::Float64` converts each assignment to
`t`. A typed comprehension such as `Float64[x^2 for x in xs]` converts each
element. A local hides an entry of `bindings`, as it would a global.

A nested function keeps the values its surroundings have when it is created. One
that assigns a variable of the scope around it, or reads one that is assigned
again later, therefore raises an `ArgumentError`. So do loops, `global`
and writes such as `x[i] = v` in a definition that contains a nested function.
Multiple methods, `where` parameters, varargs and macros are unsupported.
Supply trusted code only. Calls execute the Julia operations in the definition.

Use [`@kernel`](@ref) for a graph with named inputs and outputs. A helper
called in a kernel is translated within each exporter's supported subset,
generators included.
"""
function compile_helper(def::Expr; mod::Module, bindings::NamedTuple = (;))
    def.head in (:function, :(=)) && length(def.args) == 2 &&
        Meta.isexpr(def.args[1], :call) && !isempty(def.args[1].args) &&
        def.args[1].args[1] isa Symbol || throw(ArgumentError(
            "compile_helper expects one definition `function name(args...) ... end` or `name(args...) = ...`"))
    sig, body = def.args
    positional, keywords = _kernel_signature_arguments(sig)
    p = Tuple(a.name for a in positional)
    k = Tuple(a.name for a in keywords)
    arguments = (positional..., keywords...)
    mask = Tuple(a.has_default for a in arguments)
    types = Tuple{(_helper_type(a.type_expr, mod, bindings) for a in arguments)...}
    names = (p..., k...)
    defaults = map(eachindex(arguments)) do i
        a = arguments[i]
        a.has_default || return _KERNEL_REQUIRED_ARGUMENT
        _helper_record(names[1:i-1], a.default_expr, mod, bindings)
    end
    signature = _kernel_call_signature(Val(p), Val(k), Val(mask), Tuple(defaults), types)
    target = _helper_record(names, _traceable_tail_body(body, sig, "compile_helper"), mod, bindings)
    _CompiledHelper(target, signature)
end

# The source readers bind positional and keyword defaults in the same order
# as native calls. Pass them the actual source records: both emitters already
# know how to read their qualified bodies and per-instance capture fields. A
# kernel with keywords or defaults that a helper holds (`_helper_capture`) has
# the same argument layout around its prepared kernel.
function _provided_source(f::Union{_CompiledHelper{F,S},_KernelSignatureCallable{F,S}},
                          types) where {F,S}
    p, k, mask, declared = S.parameters[1:4]
    n = length(types)
    n <= length(p) && all(mask[n+1:length(p)]) || return nothing
    all(i -> types[i] <: declared.parameters[i], 1:n) || return nothing
    names = (p..., k...)
    function declaration(i)
        T = declared.parameters[i]
        formal = T === Any ? names[i] : Expr(:(::), names[i], QuoteNode(T))
        mask[i] || return formal
        default = Expr(:call, QuoteNode(f.signature.defaults[i]), names[1:i-1]...)
        Expr(:kw, formal, default)
    end
    keywords = Tuple(declaration(length(p) + i) for i in eachindex(k))
    defaults = Tuple(declaration(i) for i in n+1:length(p))
    body = Expr(:call, QuoteNode(f.target), names...)
    (p[1:n], body, @__MODULE__, nothing, NamedTuple(), false, keywords, nothing, defaults)
end

"""
    seldom(condition::Bool)

`condition` itself, saying that the branch it decides is seldom taken:

    factor = seldom(changed) ? rk_cholesky_lower(metric) : factor

[`jax_source`](@ref) reads it. Under `jax.vmap` a branch whose condition differs
between the lanes runs both arms for every lane. With `seldom` the module first
tests whether any lane takes the first arm, and otherwise runs the second arm
alone. A lane that takes the arm makes every lane compute it, and the test costs
time of its own, so state it only for an expensive arm that most evaluations
skip for the whole batch. A step with a Cholesky factor of 100 by 100 numbers took,
on a CPU with 16 lanes, 0.06 ms instead of 0.51 ms if no lane took the arm, and
0.63 ms instead of 0.56 ms if one did; on a GPU with 512 lanes, 0.29 ms instead of
2.73 ms, and 3.03 ms instead of 2.75 ms. Values and derivatives do not change.
Every other target ignores it.

The condition of the branch must be the call itself: write `seldom(a && b)`, not
`seldom(a) && b`. In a [method's form](@ref ReactiveKernels.Procedures.If) write
`If(condition, yes, no; mark = :seldom)`. For a cheap arm that may as well always
run, see [`only_saves_work`](@ref).
"""
@_record_source @inline seldom(condition::Bool) = condition

"""
    only_saves_work(condition::Bool)

`condition` itself, saying that the branch it decides only saves work: the first
arm may run where the condition is false, and nothing that is read changes.

    joined = only_saves_work(height > 0) ? join(left, right) : left

Here nobody reads `joined` at height 0. [`jax_source`](@ref) then computes the
first arm always and prints no branch: under `jax.vmap` both arms would run
anyway, and a `jax.lax.cond` takes time to compile. A condition known while JAX
traces the module still picks its arm. Every other target runs an ordinary
branch, and skips the work.

It is a promise of the author, and nothing checks it. The first arm must also run
without an error where the condition is false. The condition of the branch must be the
call itself, as for [`seldom`](@ref). In a
[method's form](@ref ReactiveKernels.Procedures.If) write
`If(condition, yes, no; mark = :only_saves_work)`.
"""
@_record_source @inline only_saves_work(condition::Bool) = condition
