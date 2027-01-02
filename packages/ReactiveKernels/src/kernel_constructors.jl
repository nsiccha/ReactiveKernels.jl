# One assembly instruction. `run(frame, operands, indices, slots)` reads build
# local `j` as `frame[slots[j]]` and operand `j` as `operands[indices[j]]`.
struct _BuildStep
    run::Any
    indices::Vector{Int}
    slots::Vector{Int}
end

# A generator may repeatedly build the same program with fresh helper graphs.
# Keep the instructions for a few assembly shapes, never their operands,
# graphs or recipe closures. The generator's module fixes name resolution.
struct _KernelConstructors
    mod::Module
    thunks::Dict{Expr,Tuple{Vector{_BuildStep},Int}}
    lock::ReentrantLock
end
_KernelConstructors(mod::Module) =
    _KernelConstructors(mod, Dict{Expr,Tuple{Vector{_BuildStep},Int}}(), ReentrantLock())

# Older ReactiveKernelsPPL constructor tests check that a build leaves the
# caller's task-local inputs untouched. The steps now take operands directly.
const _CONSTRUCTOR_INPUTS = gensym(:constructor_inputs)
const _CONSTRUCTOR_ARGUMENT = gensym(:constructor_argument)
_constructor_inputs() = task_local_storage(_CONSTRUCTOR_INPUTS)::Vector{Any}

function _constructor_input!(inputs, @nospecialize(value))
    push!(inputs, value)
    Expr(:call, GlobalRef(Base, :getindex), _CONSTRUCTOR_ARGUMENT, length(inputs))
end

# An evaluation need not define a binding or advance Julia's world counter.
# Count the escapes to Julia separately, including a native recipe in a replay.
const _CONSTRUCTION_EVALUATIONS = Threads.Atomic{Int}(0)
_construction_evaluations() = _CONSTRUCTION_EVALUATIONS[]
function _constructor_eval(mod::Module, ex::Expr)
    Threads.atomic_add!(_CONSTRUCTION_EVALUATIONS, 1)
    Core.eval(mod, ex)
end

function _constructor_closure(mod::Module, source::Expr)
    _constructor_eval(_kernel_eval_module(mod, source), source)
end

"""
    expression_type(ex, types::NamedTuple = (;); mod::Module) -> Type

The type that Julia infers for the expression `ex` with inputs of the given `types`. Any
other name is a global of `mod`. `ex` is not run, and a macro can ask while a package is
precompiled. A type need not be concrete. For a pair `p` from `zip((u, w), (v, t))`, where
`u` and `v` are numbers and `w` and `t` are vectors:

```jldoctest; setup = :(using ReactiveKernels)
julia> part = Union{Float64,Vector{Float64}};

julia> expression_type(:(p[1]), (; p = Tuple{part,part}); mod = Main)
Union{Float64, Vector{Float64}}
```

`Any` says that Julia knows nothing of the value, and `Union{}` that there is none, as after
an error. Each call defines one anonymous function.
"""
function expression_type(ex, types::NamedTuple = (;); mod::Module)
    f = _constructor_closure(mod, Expr(:->, Expr(:tuple, keys(types)...), ex))
    # The caller's world is older than `f`.
    Base.invokelatest(Base.promote_op, f, types...)
end

# A unary callback can put its argument type directly in its call method.
# In particular applicable(f, x) then sees the same restriction as f(x).
struct _TypedUnary{T,F} <: Function
    target::F
    _TypedUnary(target::F, ::Type{T}) where {T,F} = new{T,F}(target)
end
@inline (f::_TypedUnary{T})(x::T) where {T} = f.target(x)

# Evaluate the iterator first without adding a fresh name to the cached source.
@inline _constructor_collect(iter, T) = collect(T, iter)

# In a generated recipe, an anonymous function that only reads its
# surroundings can use the same source record as the enclosing recipe. Its
# code is shared. Its environment is assembled where the lambda occurs, from
# the argument values of that invocation (including an outer iteration).
# A name its body assigns is its own local (`_constructor_refusal`), also where
# an entry of `visible` from the bindings has that name.
# The constructors keep the names of outer constants a `Tuple{Vararg{Symbol}}`
# through each filter, which on a tuple infers as `Tuple`: an untyped name
# compares with `isequal` or `==`, which a package's method on its own type and
# `Symbol` would invalidate (`test_nonallocating_symbol_invalidation.jl`).
const _ConstructorNames = Tuple{Vararg{Symbol}}

function _constructor_lambda(params, body, visible, mod, constants::_ConstructorNames)
    own = union!(_scope_function_locals(body), params)
    outer = filter(n -> !(n in own), constants)::_ConstructorNames
    lifted = _constructor_lift(body, union(visible, own), mod, outer)
    expr = Expr(:->, Expr(:tuple, params...), lifted)
    names = Tuple(_kernel_free_ports(expr, setdiff(visible, own)))
    # A returned callback needs the same module and type identities after
    # it has escaped its parent's call. Only rewrap the names it captures.
    expr.args[2] = _helper_scope(lifted, filter(in(outer), names))
    code = _compile_as_written(_kernel_hygienic_source(expr, names, params, mod))
    values = Any[n in outer ? Expr(:call, GlobalRef(Base, :Val), n) : n for n in names]
    fields = Expr(:call, NamedTuple{names}, Expr(:tuple, values...))
    Expr(:call, GlobalRef(@__MODULE__, :_KernelSource), fields, QuoteNode(code), nothing)
end

# As in Julia, a comma group takes a product of the ranges before binding
# the iteration names, whereas another `for` iterates a generator of
# generators. Never collect either one unless the source requests it.
function _constructor_generator(gen, visible, mod, constants::_ConstructorNames)
    clauses, filters = _history_generator_clauses(gen)
    vars = Symbol[v for (v, _) in clauses]
    ranges = Any[_constructor_lift(range, visible, mod, constants) for (_, range) in clauses]
    one = length(vars) == 1
    function mapper(body)
        f = _constructor_lambda(vars, body, visible, mod, constants)
        one ? f : Expr(:call, GlobalRef(Base, :splat), f)
    end
    it = one ? only(ranges) : Expr(:call, GlobalRef(Base.Iterators, :product), ranges...)
    if !isempty(filters)
        it = Expr(:call, GlobalRef(Base.Iterators, :filter), mapper(only(filters)), it)
    end
    term = gen.args[1]
    f = one && term === only(vars) ? GlobalRef(Base, :identity) : mapper(term)
    Expr(:call, GlobalRef(Base, :Generator), f, it)
end

# In `a[[end - i for i in 1:4]]` the element becomes a function outside the brackets
# that give `end` its meaning. So `end` and `begin` in such a function are first
# spelled as the calls they stand for, as Julia does, here `lastindex(a)`. That
# function then reads `a`, which `_constructor_refusal` has to see as well. Beside a
# splatted index, and for an array without a name, `end` stays and is an error.
_constructor_moves_end(ex) = ex.args[1] isa Symbol && !_symbol_in(ex.args[1], (:begin, :end)) &&
    _any_of(_constructor_end_in_function, _slice(ex.args, 2:length(ex.args))) &&
    !_any_of(i -> Meta.isexpr(i, :...), ex.args)
_constructor_end_in_function(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head in (:->, :do, :generator) ? _footprint_free_end(ex) :
     _any_of(_constructor_end_in_function, ex.head === :ref ? _slice(ex.args, 1:1) : ex.args))
function _constructor_spell_ends(ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    ex.head === :ref && _constructor_moves_end(ex) && return _footprint_spell_ends(ex)
    Expr(ex.head, Any[_constructor_spell_ends(a) for a in ex.args]...)
end

function _constructor_lift(ex, visible, mod, constants::_ConstructorNames = ())
    ex isa Expr || return ex
    head = ex.head
    head in (:quote, :inert, :meta) && return ex
    if head === :->
        params = ex.args[1]
        vars = Meta.isexpr(params, :tuple) ? params.args : Any[params]
        all(v -> v isa Symbol, vars) &&
            return _constructor_lambda(vars, ex.args[2], visible, mod, constants)
        # A signature belongs to the enclosing scope. The lifted body
        # receives the argument after dispatch, with no conversion.
        _kernel_validate_function_signature!(params, setdiff(visible, constants),
                                             Set{Symbol}(), Set{Symbol}())
        name, type = only(vars).args
        target = _constructor_lambda(Symbol[name], ex.args[2], visible, mod, constants)
        return Expr(:call, GlobalRef(@__MODULE__, :_TypedUnary), target, type)
    elseif head === :do
        # `f(x) do v … end` is `f(v -> …, x)`.
        return _constructor_lift(Emission.desugar_do(ex.args...), visible, mod, constants)
    elseif head === :generator
        return _constructor_generator(ex, visible, mod, constants)
    elseif head === :typed_comprehension
        T, gen = ex.args
        type = _constructor_lift(T, visible, mod, constants)
        iter = _constructor_lift(gen, visible, mod, constants)
        # Julia evaluates the ranges before the element type for a simple
        # comprehension, but calls collect(T, generator) directly for a
        # filter or nested for. Keep that order, including for empty inputs.
        if Meta.isexpr(gen, :generator) && !Meta.isexpr(gen.args[2], :filter)
            return Expr(:call, GlobalRef(@__MODULE__, :_constructor_collect), iter, type)
        end
        return Expr(:call, GlobalRef(Base, :collect), type, iter)
    elseif head === :comprehension || head === :flatten
        f = head === :flatten ? GlobalRef(Base.Iterators, :flatten) : GlobalRef(Base, :collect)
        return Expr(:call, f, _constructor_lift(only(ex.args), visible, mod, constants))
    elseif head === :let
        locals = copy(visible)
        bindings = Expr(:block)
        for binding in (Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : (ex.args[1],))
            name, value = binding.args
            name = name::Symbol
            push!(bindings.args, Expr(:(=), name, _constructor_lift(value, locals, mod, constants)))
            push!(locals, name)
            constants = filter(!=(name), constants)::_ConstructorNames
        end
        declared = _kernel_explicit_locals!(Set{Symbol}(), ex.args[2])
        union!(locals, declared)
        constants = filter(!in(declared), constants)::_ConstructorNames
        return Expr(:let, bindings, _constructor_lift(ex.args[2], locals, mod, constants))
    elseif head === :ref && _constructor_moves_end(ex)
        return _constructor_lift(_footprint_spell_ends(ex), visible, mod, constants)
    elseif head in _SCOPE_UPDATES
        # As Julia lowers it, so the operator is a name like any other.
        name, value = ex.args
        return Expr(:(=), name, Expr(:call, _scope_update_operator(head), name,
                                     _constructor_lift(value, visible, mod, constants)))
    end
    Expr(head, Any[_constructor_lift(a, visible, mod, constants) for a in ex.args]...)
end

# A type in a method signature is fixed when Julia defines the method.
# Do not move an arbitrary call in that position into each invocation.
function _constructor_type_name(ex)
    ex isa Union{Symbol,GlobalRef,Type} && return true
    Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode && return _constructor_type_name(ex.args[1])
    Meta.isexpr(ex, :curly) && all(_constructor_type_name, ex.args)
end

# Restrict the lifting to simple binders. `_constructor_refusal` checks the
# scopes; escaping control flow and macros still need Julia's own.
function _constructor_simple_binders(ex, outer = false)
    ex isa Expr || return true
    ex.head in (:quote, :inert) && return false
    # The walk below reads a `do` block's parameters and body as a lambda's.
    ex.head === :do && !Meta.isexpr(first(ex.args), :call) && return false
    if ex.head === :->
        p = ex.args[1]
        vars = Meta.isexpr(p, :tuple) ? p.args : Any[p]
        if !outer && length(vars) == 1 && Meta.isexpr(only(vars), :(::), 2)
            name, type = only(vars).args
            name isa Symbol && _constructor_type_name(type) || return false
        else
            _distinct_symbol_binders(identity, vars) || return false
        end
    elseif ex.head === :generator
        parts = _history_generator_clauses(ex)
        parts === nothing && return false
        clauses, filters = parts
        isempty(clauses) && return false
        isempty(filters) || (length(filters) == 1 && length(ex.args) == 2) || return false
        _distinct_symbol_binders(first, clauses) || return false
        Meta.isexpr(first(ex.args), :(=)) && return false
    end
    all(_constructor_simple_binders, ex.args)
end

# Whether `binder(x)` is a Symbol for every `x` in `xs`, each a different one.
# A loop into a `Vector{Symbol}`, not `allunique(first.(clauses))`: the
# clauses are `Tuple{Any,Any}`, so broadcasting `first` widens its result with
# `similar(Array{T}, dims)` for a `T` known only at run time, which
# CategoricalArrays extends (construction_iteration.jl; snag
# rk-constructor-s-72ec396e).
function _distinct_symbol_binders(binder, xs::Vector)
    names = Symbol[]
    for x in xs
        name = binder(x)
        name isa Symbol || return false
        _symbol_in(name, names) && return false
        push!(names, name)
    end
    return true
end

# The captures no local in `own` hides.
Base.@nospecializeinfer function _constructor_unhidden(@nospecialize(captures::NamedTuple),
                                                       own::Set{Symbol})
    names = Tuple(Symbol[n for n in keys(captures) if !(n in own)])
    length(names) == length(captures) ? captures :
        NamedTuple{names}(Tuple(Any[getfield(captures, n) for n in names]))
end

# A plain NamedTuple stores Float64 as a DataType, so a call through the
# field infers Any. Keep the type itself in the field type. Both the recipe
# and its inlined form read the original value with getfield. A type with
# free variables cannot parameterize a concrete environment. `Core.Typeof(T)`
# is `Type{T}` before Julia 1.14. From there on a read of a `Type{T}` field no
# longer tells inference which type it is, and one of `Core.TypeEgal{T}` does.
_constructor_type_binding(@nospecialize(x)) = x isa Type && !Base.has_free_typevars(x)

Base.@nospecializeinfer function _constructor_environment(@nospecialize(captures::NamedTuple))
    fields = values(captures)
    _any_of(_constructor_type_binding, fields) || return captures
    types = Any[_constructor_type_binding(x) ? Core.Typeof(x) : typeof(x) for x in fields]
    _kernel_new_instance(NamedTuple{keys(captures),Tuple{types...}}, fields)
end

# RKPPL also uses the two-argument form to bind a data-only generator.
# A recovered branch supplies the free fields of the original closure.
Base.@nospecializeinfer function _constructor_source(
        source::Expr, mod::Module, @nospecialize(captures::NamedTuple = NamedTuple()))
    if _kernel_source_native_scope(source.args[2])
        params, body = source.args
        if !_constructor_can_lift(source, keys(captures))
            return _kernel_source_function(_constructor_closure(mod, source), source, mod)
        end
        own = _scope_function_locals(body)
        captures = _constructor_unhidden(captures, own)
        locals = union!(own, keys(captures))
        union!(locals, Meta.isexpr(params, :tuple) ? params.args : (params,))
        # A lifted callback builds a fresh environment when it runs. Forward
        # the type names so it keeps their identity there too.
        constants = Tuple(Symbol[n for n in keys(captures)
                                 if _constructor_type_binding(getfield(captures, n))])
        source = Expr(:->, params, _constructor_lift(body, locals, mod, constants))
    end
    _any_of(x -> x isa Core.Box, values(captures)) && return _shared_variable_source(captures, source, mod)
    _kernel_compiled_source(captures, source, mod)
end

# A local that Julia keeps in a shared cell, because the code around the kernel assigns it more
# than once. The closure of a `@kernel` equation reads the cell on every call, so this source does
# too, and a variable without a value raises `UndefVarError` where it is read, not before. The
# cells go in under names of their own, and the variables are locals that start from them. The
# record that runs is the `native` one of a record with the authored names: what reads the captures
# sees a cell, as it does for a closure, and no pass takes the cell for the value of the variable.
Base.@nospecializeinfer function _shared_variable_source(
        @nospecialize(captures::NamedTuple), source::Expr, mod::Module)
    names, reads = Symbol[], Any[]
    for (name, value) in pairs(captures)
        value isa Core.Box || (push!(names, name); continue)
        cell = Symbol("#shared#", name)
        push!(names, cell)
        push!(reads, Expr(:local, name),
              Expr(:if, Expr(:call, GlobalRef(Core, :isdefined), cell, QuoteNode(:contents)),
                   Expr(:(=), name, Expr(:call, GlobalRef(Core, :getfield), cell, QuoteNode(:contents)))))
    end
    params, body = source.args
    running = _kernel_compiled_source(NamedTuple{Tuple(names)}(values(captures)),
                                      Expr(:->, params, Expr(:block, reads..., body)), mod)
    T = _KernelSource{typeof(captures),Nothing,typeof(running)}
    _kernel_new_instance(T, (captures, nothing, running))::_KernelSource
end

struct _UnsupportedConstructor <: Exception end

# Marks a recipe capture whose value an earlier assembly step computes, such as
# the prepared callee of an endpoint call in a lazy arm. The step that builds
# the recipe reads it then.
struct _StepCapture end
_constructor_captures(fixed::NamedTuple, names::Tuple, values...) =
    merge(fixed, NamedTuple{names}(values))

# Julia gives some surface calls special lowering based on their syntax
# (e.g. x^-1 selects literal_pow). Only lift arguments out of calls emitted
# by the graph builder itself. Authored recipe bodies travel intact as inputs.
function _constructor_call(callee)
    Meta.isexpr(callee, :curly) && return true
    callee === GlobalRef(Base, :Val) && return true
    # A separate guard keeps callee typed for the name checks on Julia 1.10.
    callee isa GlobalRef || return false
    callee.mod === (@__MODULE__) || return false
    callee.name in (:Graph, :KernelSpec, :_AuthoredDeclaration, :valtype) && return true
    name = String(callee.name)
    startswith(name, "_kernel_") || startswith(name, "_Kernel")
end

# An opt-in graph constructor such as `source(:piece)(x)` is the one case
# where _kernel_operation_body puts the original call head, itself a call,
# directly in _kernel_add!'s operation slot. The expander has already
# resolved it to a KernelSpec. Run the constructor with this build's operands
# at the same point as the expansion. Only its arguments can contain syntax
# constructors. A staged splice uses _bind_build_calls instead.
function _constructor_graph_call(x)
    x.head === :call && length(x.args) >= 9 &&
        first(x.args) === GlobalRef(@__MODULE__, :_kernel_add!) || return false
    op, source = x.args[5], x.args[9]
    Meta.isexpr(op, :call) && source isa QuoteNode && Meta.isexpr(source.value, :call) &&
        isequal(op, first(source.value.args))
end

# An input annotation occurs in the declaration, its authored metadata and
# the signature's Tuple type. An endpoint can also check it against a port.
function _constructor_type_slot(callee)
    callee === GlobalRef(@__MODULE__, :_kernel_declare!) && return 6
    callee === GlobalRef(@__MODULE__, :_AuthoredDeclaration) && return 2
    callee === GlobalRef(@__MODULE__, :_kernel_call_signature) && return 6
    callee === GlobalRef(@__MODULE__, :_kernel_check_endpoint_argument) && return 4
    0
end

# Julia prints a named function's type as typeof(M.f). Check the spelling
# without reading the operand. The assembly step reads it in this build's scope.
function _constructor_reference(x)
    while Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol
        x = x.args[1]
    end
    x isa Symbol || x isa GlobalRef
end

# A printed GlobalRef to a syntax constructor becomes a dotted name. The
# printer also uses unqualified typeof and Symbol. Check those bindings too.
function _constructor_printed_call(x, context, mod, locals, @nospecialize(captures))
    callee = first(x.args)
    if callee isa Symbol
        callee === :typeof || callee === :Symbol || return false
        (callee in locals || haskey(captures, callee)) && return false
        _kernel_global_binding(mod, callee; constant = true) === getglobal(Core, callee) ||
            return false
        name = callee
    elseif callee isa GlobalRef
        callee.mod === Core || return false
        name = callee.name
    elseif Meta.isexpr(callee, :., 2) && callee.args[1] === :Core &&
           callee.args[2] isa QuoteNode
        (:Core in locals || haskey(captures, :Core)) && return false
        _kernel_global_binding(mod, :Core; constant = true) === Core || return false
        name = callee.args[2].value
    else
        return false
    end
    if context === :port_type
        return name === :typeof && length(x.args) == 2 && _constructor_reference(x.args[2])
    end
    name === :Expr || name === :QuoteNode || name === :GlobalRef ||
        (name === :Symbol && length(x.args) == 2 && x.args[2] isa String)
end

# :stage compiles closed leaves for replay. :runtime supplies lexical operands
# and must also exclude native closures when the environment happens to be empty.
function _constructor_form(@nospecialize(x), inputs, locals, mod, mode,
                           @nospecialize(captures::NamedTuple = NamedTuple()), context = :ordinary)
    x isa LineNumberNode && return x
    x === _CONSTRUCTOR_ARGUMENT && throw(_UnsupportedConstructor())
    x isa Symbol && return x
    x isa QuoteNode && return _constructor_input!(inputs, x.value)
    if x isa GlobalRef
        x.mod in (Core, Base, (@__MODULE__), mod) && return x
        # Read the binding when the instruction executes. An earlier call
        # can change it, and a read in an untaken branch must stay untaken.
        return Expr(:call, GlobalRef(Core, :getglobal),
                    _constructor_input!(inputs, x.mod), _constructor_input!(inputs, x.name))
    end
    x isa Expr || return _constructor_input!(inputs, x)
    _kernel_is_group_call(x) &&
        return _constructor_form(x.args[1].args[2], inputs, locals, mod, mode, captures)
    if Meta.isexpr(x, :call, 4) && x.args[1] === GlobalRef(@__MODULE__, :_kernel_source_function)
        f, source, quoted_scope = x.args[2], x.args[3], x.args[4]
        if Meta.isexpr(f, :->, 2) && source isa QuoteNode && Meta.isexpr(source.value, :->, 2) &&
                quoted_scope isa QuoteNode && quoted_scope.value === mod &&
                (_exact_equal(f, source.value) ||
                 (!_has_macrocall(source.value) && _exact_equal(f, _statement_locals(source.value, mod))))
            # The explicit locals protect the closure at the definition site.
            # Build the same companion as an ordinary call, from authored source.
            f = source.value
            _kernel_mentions_any(f, locals) && throw(_UnsupportedConstructor())
            if mode === :stage
                _kernel_source_native_scope(f.args[2]) && throw(_UnsupportedConstructor())
                # Compile the closed leaf once. Each replay creates its own recipe.
                return _constructor_input!(inputs, _kernel_compiled_source(NamedTuple(), f, mod))
            end
            stepped = Symbol[]
            captured = if isempty(captures) && mode === :normal
                NamedTuple()
            else
                # A native closure needs actual lexical bindings, including
                # shared boxes. Leave those to Julia before any step runs.
                _kernel_source_native_scope(f.args[2]) && !_constructor_can_lift(f, keys(captures)) &&
                    throw(_UnsupportedConstructor())
                names = _kernel_free_ports(f, Set{Symbol}(keys(captures)))
                fixed = Symbol[]
                for name in names
                    push!(getfield(captures, name) isa _StepCapture ? stepped : fixed, name)
                end
                NamedTuple{Tuple(fixed)}(_tuple(getfield(captures, name) for name in fixed))
            end
            fields = _constructor_input!(inputs, captured)
            isempty(stepped) ||
                (fields = Expr(:call, GlobalRef(@__MODULE__, :_constructor_captures), fields,
                               _constructor_input!(inputs, Tuple(stepped)), stepped...))
            return Expr(:call, GlobalRef(@__MODULE__, :_constructor_source),
                        _constructor_input!(inputs, f), _constructor_input!(inputs, mod), fields)
        end
    end
    if x.head === :->
        _kernel_mentions_any(x, locals) && throw(_UnsupportedConstructor())
        (mode !== :normal || !isempty(captures)) && throw(_UnsupportedConstructor())
        return Expr(:call, GlobalRef(@__MODULE__, :_constructor_closure),
                    _constructor_input!(inputs, mod), _constructor_input!(inputs, x))
    elseif Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol
        return Expr(:., _constructor_form(x.args[1], inputs, locals, mod, mode, captures), x.args[2])
    elseif x.head === :call
        callee = first(x.args)
        context === :graph_call || _constructor_call(callee) ||
            (context in (:port_type, :graph_argument) &&
             _constructor_printed_call(x, context, mod, locals, captures)) ||
            throw(_UnsupportedConstructor())
    elseif x.head === :(=)
        # A short-form function definition needs Julia's lexical scope.
        lhs = first(x.args)
        lhs isa Symbol || Meta.isexpr(lhs, :ref) || throw(_UnsupportedConstructor())
    end
    # Only descend through syntax in RK's constructor vocabulary. In
    # particular quote interpolation and new Julia scopes need Julia's own
    # lowering. Decide eligibility before executing any instructions.
    x.head in (:let, :block, :(=), :ref, :call, :curly, :vect, :tuple, :parameters,
               :kw, :(...), :if, :&&, :||) || throw(_UnsupportedConstructor())
    splice = mode !== :stage && _constructor_graph_call(x)
    type_slot = mode !== :stage && x.head === :call ? _constructor_type_slot(first(x.args)) : 0
    # A build frame has explicit operands and globals, no lexical boxes.
    # Keep the actual function in this build's frame. Compiling a closure
    # just to inspect its fields would need Julia evaluation during replay.
    binding_check = Meta.isexpr(x, :call, 6) &&
        first(x.args) === GlobalRef(@__MODULE__, :_kernel_check_copy_binding) &&
        _symbol_in(x.args[2], (:copy, :similar)) && x.args[3] isa QuoteNode && x.args[3].value === x.args[2] &&
        Meta.isexpr(x.args[4], :->, 2) && Meta.isexpr(x.args[4].args[1], :tuple, 0) &&
        x.args[4].args[2] === x.args[2] && x.args[5] isa QuoteNode && x.args[6] isa String
    form = Expr(x.head)
    sizehint!(form.args, length(x.args))
    for (i, a) in enumerate(x.args)
        binding_check && i == 4 && (a = nothing)
        binding_check && i == 5 && haskey(captures, x.args[2]) && (a = nothing)
        child = if splice && i == 5
            :graph_call
        elseif i == type_slot || (context === :port_type && x.head === :curly)
            :port_type
        elseif context in (:graph_call, :graph_argument) && !(x.head === :call && i == 1)
            :graph_argument
        else
            :ordinary
        end
        push!(form.args, _constructor_form(a, inputs, locals, mod, mode, captures, child))
    end
    form
end

function _kernel_eval_definition(cache::_KernelConstructors, definition::Expr)
    _kernel_construct(cache.mod, _kernel_definition_construction(cache.mod, definition);
                      cache)
end

function _construction_steps(mod, form, cache)
    # A downstream image owns its generated instructions. Do not retain
    # these in another package's cache.
    (cache === nothing || _image_target_module() !== nothing) && return _build_steps(mod, form)
    lock(cache.lock) do
        existing = get(cache.thunks, form, nothing)
        existing === nothing || return existing
        steps = _build_steps(mod, form)
        length(cache.thunks) >= 8 && empty!(cache.thunks)
        cache.thunks[form] = steps
    end
end

function _construction_form(mod, construction, @nospecialize(captures::NamedTuple);
                            strict=false, parameters=(), prepared=())
    locals = setdiff!(_kernel_construction_locals!(Set{Symbol}(), construction), prepared)
    operands = Any[]
    for name in parameters
        push!(locals, name)
    end
    bindings = isempty(parameters) ? nothing :
        Any[Expr(:(=), name, _constructor_input!(operands, nothing)) for name in parameters]
    mode = strict ? :runtime : :normal
    visible = isempty(prepared) ? captures :
        merge(captures, NamedTuple{prepared}(map(_ -> _StepCapture(), prepared)))
    form = _constructor_form(construction, operands, locals, mod, mode, visible)
    if !isempty(captures) || !isempty(parameters)
        bindings === nothing && (bindings = Any[])
        # Exact callees can also be bare construction values. Put their
        # bindings in this build's frame, not in the shared instruction.
        for (name, value) in pairs(captures)
            push!(bindings, Expr(:(=), name, _constructor_input!(operands, value)))
        end
        form = Expr(:let, Expr(:block), Expr(:block, bindings..., form))
    end
    form, operands
end

# Use the same assembly instructions as staged builds. Decide whether the
# expansion fits before executing any instruction: a throwing constructor
# may already have read or changed caller state and must never be retried.
function _construction_plan(mod, construction, @nospecialize(captures::NamedTuple);
                            cache=nothing, strict=false, parameters=(), prepared=())
    try
        form, operands = _construction_form(mod, construction, captures;
                                            strict, parameters, prepared)
        steps, local_count = _construction_steps(mod, form, cache)
        return (; steps, local_count, operands)
    catch err
        err isa _UnsupportedConstructor || rethrow()
        strict && throw(ArgumentError(
            "This runtime definition cannot be built without Julia evaluation. " *
            "Pass computed types and helper functions as bindings, and use recipe closures " *
            "that assign only their own local variables."))
        return nothing
    end
end

function _kernel_construct(mod::Module, construction::Expr,
                           @nospecialize(captures::NamedTuple = NamedTuple());
                           cache=nothing, strict=false)
    plan = _construction_plan(mod, construction, captures; cache, strict)
    plan === nothing && return _kernel_eval_construction(mod, construction, captures)
    _run_build_steps(plan.steps, plan.local_count, plan.operands)
end

_runtime_macro_error() = throw(ArgumentError(
    "A runtime definition cannot contain Julia macros"))

"""
    KernelSpec(definition::Expr; mod::Module, bindings::NamedTuple = (;))

Build a stateless, function-shaped [`@kernel`](@ref) definition supplied at
run time. Free names read `bindings` first, then globals in `mod`, which must
therefore see `plate` and `scan` if the definition uses them. The name
in the signature is never installed. A bound child kernel is available during
graph expansion, including inside a lazy branch.

Use trusted definitions, as for `@kernel`. Construction does not evaluate
generated Julia code. Syntax requiring Julia's own lowering, such as a
`try` block, and macros left after graph expansion raise `ArgumentError`.
Pass an already defined helper as a binding for such a recipe.
"""
function KernelSpec(definition::Expr; mod::Module, bindings::NamedTuple = NamedTuple())
    _kernel_from_expr(definition, mod, bindings, false)
end

"""
    kernel_from_expr(definition::Expr; mod::Module, bindings::NamedTuple = (;))

Build a trusted function-shaped [`@kernel`](@ref) definition supplied at run
time. Without inner methods this returns a [`KernelSpec`](@ref). Pure inner
methods define a kernel object instead. Pass it as a binding to another
definition to splice calls such as `child(x).value()` into that graph.

Free names read `bindings` before globals in `mod`. Neither form evaluates
generated definitions or installs names or methods. Use `@kernel` for native
calls on object values outside a graph. Use `KernelSpec(definition; mod, bindings)`
when only a function graph is acceptable.
"""
kernel_from_expr(definition::Expr; mod::Module, bindings::NamedTuple = NamedTuple()) =
    _kernel_from_expr(definition, mod, bindings, true)

function _kernel_from_expr(definition, mod, bindings, allow_object)
    _with_kernel_names(definition, mod, bindings) do
        parts = _kernel_definition_parts(definition)
        if parts === nothing
            throw(ArgumentError(allow_object ? "kernel_from_expr requires a function definition" :
                                "KernelSpec requires a stateless function definition"))
        elseif _kernel_body_has_methods(last(parts))
            allow_object && return _runtime_kernel_object(parts, mod, bindings)
            throw(ArgumentError("KernelSpec requires a stateless function definition"))
        end
        construction = _kernel_stateless_definition(definition, parts, mod)
        _has_macrocall(construction) && _runtime_macro_error()
        _kernel_construct(mod, construction, bindings; strict = true)
    end
end

struct _RuntimeEndpointBuilder
    steps::Vector{_BuildStep}
    local_count::Int
    operands::Vector{Any}
end

function (builder::_RuntimeEndpointBuilder)(owner, children)
    operands = copy(builder.operands)
    operands[1] = owner
    operands[2] = children
    _run_assembly_steps(builder.steps, builder.local_count, operands)::Vector{KernelSpec}
end

function _runtime_kernel_object(parts, mod, bindings)
    name, inputs, signature, _, authored_signature, block = parts
    _check_default_arguments(authored_signature, mod)
    (; spec_expr, endpoints, methods) =
        _kernel_object_parts(inputs, _kernel_source_functions(signature, mod), block, mod)
    for method in methods
        method.name === :inv || _symbol_in(method.name, endpoints.method_names::Tuple{Vararg{Symbol}}) ||
            throw(ArgumentError("kernel_from_expr requires a pure endpoint for :$(method.name)"))
    end
    (_has_macrocall(spec_expr) || _has_macrocall(endpoints.body)) && _runtime_macro_error()
    plan = _construction_plan(mod, endpoints.body, bindings;
                              strict = true, parameters = endpoints.parameters,
                              prepared = endpoints.prepared)
    builder = _RuntimeEndpointBuilder(plan.steps, plan.local_count, plan.operands)
    templates = _KernelEndpointTemplates(endpoints.binding_names, endpoints.method_names,
                                         endpoints.method_args, builder)
    owner = _kernel_construct(mod, spec_expr, bindings; strict = true)
    _StatefulKernelSkeleton(name, _kernel_capture_child(name, owner), templates)
end

# The generator can stage a direct positional call by its port types alone.
# Expanding this expression sees a child with the same boundary as the actual
# call. The emitted splice reads this build's operation and source at replay.
struct _KernelBuildCall
    index::Int
    name::Symbol
    inputs::Tuple
    outputs::Tuple
end

function _kernel_build_call end
function _kernel_resolve_graph_constructor(::typeof(_kernel_build_call), args, ::Module)
    length(args) == 1 && only(args) isa QuoteNode || return nothing
    call = only(args).value
    call isa _KernelBuildCall || return nothing
    g = Graph()
    ports = Dict{Symbol,Value}()
    # A loop into a `Vector{Symbol}`: `map` over the port types, a `Tuple` of
    # unknown length, infers no element type, so it and the `vcat` below
    # widen with `similar`, which CategoricalArrays extends
    # (construction_iteration.jl).
    function boundary(prefix, types)
        names = Symbol[]
        for i in eachindex(types)
            name = Symbol(prefix, i)
            ports[name] = value!(g, name, types[i])
            push!(names, name)
        end
        names
    end
    have, want = boundary(:in, call.inputs), boundary(:out, call.outputs)
    KernelSpec(g, ports, [have; want], have, want)
end

_build_call_expr(call) = Expr(:call, GlobalRef(@__MODULE__, :_kernel_build_call), QuoteNode(call))
_build_call_slot(x) = Meta.isexpr(x, :call, 2) &&
    first(x.args) === GlobalRef(@__MODULE__, :_kernel_build_call) &&
    last(x.args) isa QuoteNode && last(x.args).value isa _KernelBuildCall ?
    last(x.args).value : nothing

struct _BuildRecipeOperand
    index::Int
    ports::Vector{Symbol}
end

# Metadata can contain the entire authored plate, including calls inside its
# cell. Keep their callees as slots, even when lowering lifted the arguments
# into intermediate ports. The operation itself must have a real splice.
struct _BuildRecipeSource
    source::Expr
end

function _has_build_call(x)
    x isa QuoteNode && return _has_build_call(x.value)
    x isa Expr || return false
    _build_call_slot(x) !== nothing || any(_has_build_call, x.args)
end

function _build_recipe_source(x, calls)
    x isa QuoteNode && return QuoteNode(_build_recipe_source(x.value, calls))
    x isa Expr || return x
    slot = _build_call_slot(x)
    slot === nothing || return first(calls[slot.index][1].args)
    Expr(x.head, Any[_build_recipe_source(a, calls) for a in x.args]...)
end

function _bind_build_calls(x, seen)
    x isa QuoteNode && _has_build_call(x) && throw(_UnsupportedConstructor())
    x isa Expr || return x
    if x.head === :call && length(x.args) >= 9 &&
            x.args[1] === GlobalRef(@__MODULE__, :_kernel_add!)
        args = copy(x.args)
        slot = _build_call_slot(x.args[5])
        if slot !== nothing
            push!(seen, slot.index)
            # Expansion gave each argument a port, including literals. Keep
            # the names the recipe reads, not the replay's placeholder names.
            ports = Symbol[args[9].value.args[2:end]...]
            args[5] = QuoteNode(_BuildRecipeOperand(slot.index, ports))
        end
        if args[9] isa QuoteNode && args[9].value isa Expr && _has_build_call(args[9])
            args[9] = QuoteNode(_BuildRecipeSource(args[9].value))
        end
        return Expr(:call, Any[_bind_build_calls(a, seen) for a in args]...)
    end
    _build_call_slot(x) === nothing || throw(_UnsupportedConstructor())
    Expr(x.head, Any[_bind_build_calls(a, seen) for a in x.args]...)
end

# What a range of instructions built in the last replay that ran them: the
# prepared operation of one authored plate cell, or the whole program
# (`_BuildConstructor.whole`). `range` holds the instructions. A cell's touch
# no build local outside it, and `result` is the local that receives its
# operation. The result is a function of the constructor's own operands, its
# dynamic operands `operands` (a child kernel or a recipe source) and the
# bindings `globals` it reads, so `key` records those. Each build gets its own
# copy of `value`. `used` says that a replay has copied the whole program kept
# here (`_build_program_put!`).
mutable struct _BuildMemo
    const range::UnitRange{Int}
    const result::Int
    const operands::Vector{Int}
    const globals::Vector{Tuple{Module,Symbol}}
    const lock::ReentrantLock
    key::Any
    value::Any
    used::Bool
end
_BuildMemo(range, result, operands, globals) =
    _BuildMemo(range, result, operands, globals, ReentrantLock(), nothing, nothing, false)

struct _BuildConstructor
    steps::Vector{_BuildStep}
    local_count::Int
    operands::Vector{Any}
    dynamic::Vector{Int}
    memos::Vector{_BuildMemo}
    # The memo of the whole program; `nothing` when an instruction reads a
    # binding that cannot be named.
    whole::Union{Nothing,_BuildMemo}
end

function _build_callable(mod, form)
    source = Expr(:->, _CONSTRUCTOR_ARGUMENT, form)
    compile(_julia_hygiene(mod, source))
end

# Compile one assembly call at a time. Each instruction reads its locals and
# operands by position, so its Julia method depends only on the call's shape.
# Different definitions then share the methods for e.g. declaring a typed port,
# building a recipe or splicing a two-input child, regardless of the port
# names, positions, recipes or the number of statements in either model.
# A recipe group, or the plate cell graph built inside a call's argument, is
# unnested into such calls too. Calls keep Julia's left-to-right evaluation
# order. Syntax with its own evaluation rules (a branch, keyword arguments,
# splatting, `end` in an index) stays in one instruction.
const _BUILD_FRAME = gensym(:build_frame)
const _BUILD_INDICES = gensym(:build_indices)
const _BUILD_SLOTS = gensym(:build_slots)

_build_operand(@nospecialize(x)) = Meta.isexpr(x, :call, 3) &&
    x.args[1] === GlobalRef(Base, :getindex) && x.args[2] === _CONSTRUCTOR_ARGUMENT &&
    x.args[3] isa Int

# Read in place by the instruction that uses it: a name, a literal, an operand
# or a type expression of constant parameters, e.g. `Dict{Symbol,Value}`.
function _build_inline(@nospecialize(x))
    x isa Expr || return true
    _build_operand(x) && return true
    x.head === :curly && all(a -> !(a isa Symbol) && !_build_operand(a) && _build_inline(a), x.args)
end

_build_mentions_end(@nospecialize(x)) = x === :end || x === :begin ||
    x isa Expr && any(_build_mentions_end, x.args)

# A call, tuple, array, index or field read whose parts evaluate left to right.
function _build_node(@nospecialize(x))
    x isa Expr || return false
    x.head === :. && return length(x.args) == 2 && x.args[2] isa QuoteNode
    x.head in (:call, :tuple, :vect, :ref, :curly) || return false
    args = x.head === :call ? x.args[2:end] : x.args
    any(a -> Meta.isexpr(a, (:parameters, :kw, :..., :(=))), args) && return false
    !(x.head === :ref && any(_build_mentions_end, x.args[2:end]))
end
_build_parts(x::Expr) = x.head === :. ? Any[x.args[1]] : x.args
_build_rebuild(x::Expr, leaves) =
    x.head === :. ? Expr(:., only(leaves), x.args[2]) : Expr(x.head, leaves...)

_build_sequence(@nospecialize(x)) = Meta.isexpr(x, :block) ||
    Meta.isexpr(x, :let, 2) && Meta.isexpr(x.args[1], :block, 0)
_build_statements(x::Expr) =
    filter(a -> !(a isa LineNumberNode), (x.head === :let ? x.args[2] : x).args)

function _build_assigned!(names, @nospecialize(x))
    x isa Expr || return names
    Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol && push!(names, x.args[1])
    for a in _program_evaluated(x)
        _build_assigned!(names, a)
    end
    names
end

# The instructions of one assembly, in evaluation order: `name => value`
# assigns a build local, `nothing => value` only evaluates. `locals` holds
# every name the construction assigns; any other name is a global. A
# temporary is a fresh local that only its own instruction assigns.
struct _BuildFlat
    out::Vector{Pair{Union{Nothing,Symbol},Any}}
    locals::Set{Symbol}
    temps::Set{Symbol}
    # The instructions of each authored plate cell (`_build_cell_call`).
    cells::Vector{UnitRange{Int}}
end
_BuildFlat(locals) =
    _BuildFlat(Pair{Union{Nothing,Symbol},Any}[], locals, Set{Symbol}(), UnitRange{Int}[])

# An authored plate cell's construction and preparation, whose result is the
# cell's operation (`_kernel_authored_plate_expr`).
_build_cell_call(@nospecialize(x)) = Meta.isexpr(x, :call) &&
    first(x.args) === GlobalRef(@__MODULE__, :_kernel_authored_plate)

# Can a read of `x` change before a later part of the same call executes?
function _build_mutable_read(@nospecialize(x), assigned, flat)
    x isa Symbol && return !(x in flat.temps) && (x in assigned || !(x in flat.locals))
    x isa GlobalRef && return !_global_isconst(x.mod, x.name)
    false
end

function _build_temp!(flat, @nospecialize(x))
    t = gensym(:build_value)
    push!(flat.temps, t)
    push!(flat.out, t => x)
    t
end

# Evaluate `parts` in order. A part that is a call gets its own instructions;
# a read of a name that a later such part can assign takes its value first.
function _build_parts!(flat, parts)
    n = length(parts)::Int
    hoist = Bool[!_build_inline(p) for p in parts]
    stop = something(findlast(hoist), 0)
    after = [Set{Symbol}() for _ in 1:n]
    for i in stop-1:-1:1
        union!(after[i], after[i+1])
        _build_assigned!(after[i], parts[i+1])
    end
    leaves = Vector{Any}(undef, n)
    for i in 1:n
        leaf = hoist[i] ? _build_value!(flat, parts[i]) : parts[i]
        i < stop && _build_mutable_read(leaf, after[i], flat) && (leaf = _build_temp!(flat, leaf))
        leaves[i] = leaf
    end
    leaves
end
_build_node!(flat, x::Expr) = _build_rebuild(x, _build_parts!(flat, _build_parts(x)))

# `a[i...] = v` evaluates `v` before `a` and `i`.
_build_index_assignment(@nospecialize(x)) = Meta.isexpr(x, :(=), 2) &&
    Meta.isexpr(x.args[1], :ref) && length(x.args[1].args) >= 1 &&
    !_any_of(a -> Meta.isexpr(a, (:parameters, :kw, :..., :(=))), x.args[1].args) &&
    !_any_of(_build_mentions_end, x.args[1].args[2:end])

function _build_index_assign!(flat, x)
    leaves = _build_parts!(flat, Any[x.args[2]; x.args[1].args])
    Expr(:(=), Expr(:ref, leaves[2:end]...), leaves[1]), leaves[1]
end

# The value of `a = v` or `a[i] = v` is `v`, even once something reassigns `a`.
_build_kept!(flat, @nospecialize(value)) =
    value isa GlobalRef || value isa Symbol && !(value in flat.temps) ?
        _build_temp!(flat, value) : value

# Emit `x`, whose value is unused, as instructions.
function _build_statement!(flat, @nospecialize(x))
    x isa LineNumberNode && return flat
    if _build_sequence(x)
        for s in _build_statements(x)
            _build_statement!(flat, s)
        end
    elseif Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol
        lhs, rhs = x.args
        start = length(flat.out) + 1
        value = _build_node(rhs) ? _build_node!(flat, rhs) :
            _build_inline(rhs) ? rhs : _build_value!(flat, rhs)
        push!(flat.out, lhs => value)
        _build_cell_call(rhs) && push!(flat.cells, start:length(flat.out))
    elseif _build_index_assignment(x)
        push!(flat.out, nothing => first(_build_index_assign!(flat, x)))
    elseif _build_node(x)
        push!(flat.out, nothing => _build_node!(flat, x))
    else
        push!(flat.out, nothing => x)
    end
    flat
end

# Emit `x` as instructions. Return what reads its value afterwards: a name,
# a literal or an operand.
function _build_value!(flat, @nospecialize(x))
    _build_inline(x) && return x
    if _build_sequence(x)
        body = _build_statements(x)
        isempty(body) && return nothing
        for s in body[1:end-1]
            _build_statement!(flat, s)
        end
        return _build_value!(flat, body[end])
    elseif Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol
        value = _build_kept!(flat, _build_value!(flat, x.args[2]))
        push!(flat.out, x.args[1] => value)
        return value
    elseif _build_index_assignment(x)
        assignment, value = _build_index_assign!(flat, x)
        value = _build_kept!(flat, value)
        push!(flat.out, nothing => assignment)
        return value
    end
    start = length(flat.out) + 1
    value = _build_temp!(flat, _build_node(x) ? _build_node!(flat, x) : x)
    _build_cell_call(x) && push!(flat.cells, start:length(flat.out))
    value
end

function _build_step_form(x, slot, indices, slots)
    if x isa Symbol && haskey(slot, x)
        push!(slots, slot[x])
        return Expr(:ref, _BUILD_FRAME, Expr(:ref, _BUILD_SLOTS, length(slots)))
    end
    x isa Expr || return x
    if _build_operand(x)
        push!(indices, x.args[3])
        return Expr(:ref, _CONSTRUCTOR_ARGUMENT, Expr(:ref, _BUILD_INDICES, length(indices)))
    end
    # A keyword's name is not a read; `f(; a)` passes the value of `a` as `a`.
    Meta.isexpr(x, :kw, 2) && x.args[1] isa Symbol &&
        return Expr(:kw, x.args[1], _build_step_form(x.args[2], slot, indices, slots))
    # A branch capture can share a name with a field of the split metadata.
    # Only the field value reads the frame.
    if x.head === :tuple && any(a -> Meta.isexpr(a, :(=), 2), x.args)
        return Expr(:tuple, Any[Meta.isexpr(a, :(=), 2) ?
            Expr(:(=), a.args[1], _build_step_form(a.args[2], slot, indices, slots)) :
            _build_step_form(a, slot, indices, slots) for a in x.args]...)
    end
    if x.head === :parameters
        return Expr(:parameters, Any[a isa Symbol && haskey(slot, a) ?
            Expr(:kw, a, _build_step_form(a, slot, indices, slots)) :
            _build_step_form(a, slot, indices, slots) for a in x.args]...)
    end
    Expr(x.head, Any[_build_step_form(a, slot, indices, slots) for a in x.args]...)
end

_build_steps(mod, form) = Base.front(_build_program(mod, form))

# The instructions, the number of build locals, and the cells' instructions
# with the local their operation is assigned to. Instruction `j` is `out[j]`.
function _build_program(mod, form)
    while Meta.isexpr(form, :block)
        body = filter(x -> !(x isa LineNumberNode), form.args)
        length(body) == 1 || throw(_UnsupportedConstructor())
        form = only(body)
    end
    Meta.isexpr(form, :let, 2) && Meta.isexpr(form.args[1], :block, 0) &&
        Meta.isexpr(form.args[2], :block) || throw(_UnsupportedConstructor())
    flat = _BuildFlat(_build_assigned!(Set{Symbol}(), form))
    result = _build_value!(flat, form)
    out = flat.out
    (isempty(out) || first(out[end]) !== result) && push!(out, nothing => result)
    slot = Dict{Symbol,Int}()
    for (target, _) in out
        target === nothing || get!(slot, target, length(slot)+1)
    end
    steps = _BuildStep[]
    functions = Dict{Expr,Any}()
    for (target, value) in out
        indices, slots = Int[], Int[]
        body = if target === nothing
            _build_step_form(value, slot, indices, slots)
        else
            push!(slots, slot[target])
            lhs = Expr(:ref, _BUILD_FRAME, Expr(:ref, _BUILD_SLOTS, 1))
            Expr(:(=), lhs, _build_step_form(value, slot, indices, slots))
        end
        source = Expr(:->, Expr(:tuple, _BUILD_FRAME, _CONSTRUCTOR_ARGUMENT,
                                _BUILD_INDICES, _BUILD_SLOTS), body)
        run = get!(functions, source) do
            compile(_julia_hygiene(mod, source))
        end
        push!(steps, _BuildStep(run, indices, slots))
    end
    steps, length(slot), (; out, cells = flat.cells, slot)
end

# The cells a replay can take from a memo. A cell qualifies when its
# instructions read and write only build locals they assign themselves, and no
# other instruction reads or writes those locals except the one that receives
# the operation, so skipping the cell changes nothing else. A cell nested in a
# qualifying cell is covered by it.
function _build_memos(steps, program, operands, dynamic, mod)
    (; out, cells, slot) = program
    users = Dict{Int,Vector{Int}}()
    for (j, step) in enumerate(steps), s in step.slots
        push!(get!(() -> Int[], users, s), j)
    end
    dynamic = BitSet(dynamic)
    memos = _BuildMemo[]
    covered = 0
    for range in sort(cells; by = r -> (first(r), -last(r)))
        first(range) > covered || continue
        target = first(out[last(range)])
        target === nothing && continue
        result = slot[target]
        inside = BitSet(slot[t] for (t, _) in out[range] if t !== nothing)
        all(s -> s in inside, (s for j in range for s in steps[j].slots)) || continue
        all(s -> s == result || all(in(range), users[s]), inside) || continue
        globals = Tuple{Module,Symbol}[]
        all(j -> _build_memo_globals!(globals, last(out[j]), operands, mod), range) || continue
        reads = sort!(unique!([i for j in range for i in steps[j].indices if i in dynamic]))
        push!(memos, _BuildMemo(range, result, reads, unique!(globals)))
        covered = last(range)
    end
    memos
end

# The memo of the whole program: every instruction, every dynamic operand and
# every binding an instruction reads. A replay that finds its key returns a
# copy of the kept program and runs no instruction (`_replay_build`).
function _build_program_memo(steps, program, operands, dynamic, mod)
    globals = Tuple{Module,Symbol}[]
    all(j -> _build_memo_globals!(globals, last(program.out[j]), operands, mod),
        eachindex(steps)) || return nothing
    _BuildMemo(1:length(steps), 0, copy(dynamic), unique!(globals))
end

# The bindings an instruction reads when it executes: `Core.getglobal` of a
# module and name operand, and a reference into the evaluation module.
function _build_memo_globals!(globals, @nospecialize(x), operands, mod)
    if x isa GlobalRef
        x.mod === mod && push!(globals, (x.mod, x.name))
        return true
    end
    x isa Expr || return true
    if Meta.isexpr(x, :call, 3) && x.args[1] === GlobalRef(Core, :getglobal)
        m, n = x.args[2], x.args[3]
        _build_operand(m) && _build_operand(n) || return false
        m, n = operands[m.args[3]], operands[n.args[3]]
        m isa Module && n isa Symbol || return false
        push!(globals, (m, n))
        return true
    end
    all(a -> _build_memo_globals!(globals, a, operands, mod), x.args)
end

# The kernels that a recipe source holds by value, as the callee of a call.
function _build_source_kernels!(kernels::Vector{KernelSpec}, @nospecialize(x))
    if x isa KernelSpec
        push!(kernels, x)
    elseif x isa QuoteNode
        _build_source_kernels!(kernels, x.value)
    elseif x isa Expr
        for a in x.args
            _build_source_kernels!(kernels, a)
        end
    end
    kernels
end

# What a memo's result depends on beyond the constructor. A child kernel is
# compared by its revision, a recipe source by its expression (`_same_code`), a binding by
# its object (and a kernel's revision). An expression compares a kernel it
# holds by identity, which an edit of the kernel keeps, so the key also has the
# revision of each such kernel. `nothing`: it cannot be compared.
function _build_memo_key(memo::_BuildMemo, args)
    key = Any[]
    revised = IdDict{Any,Nothing}()
    held = KernelSpec[]
    for i in memo.operands
        x = args[i]
        if x isa KernelSpec
            push!(key, kernel_revision(x))
            revised[x] = nothing
        elseif x isa Expr
            push!(key, x)
            _build_source_kernels!(held, x)
        else
            return nothing
        end
    end
    for x in held
        haskey(revised, x) && continue
        push!(key, kernel_revision(x))
        revised[x] = nothing
    end
    for (m, n) in memo.globals
        binding = _global_value(m, n)
        value = binding === nothing ? nothing : something(binding)
        push!(key, value isa KernelSpec ? (binding, kernel_revision(value)) : binding)
    end
    key
end

_build_memo_same(a::Expr, b::Expr) = _same_code(a, b)
_build_memo_same(a::NamedTuple, b::NamedTuple) = a == b
_build_memo_same(a::Tuple, b::Tuple) =
    length(a) == length(b) && all(map(_build_memo_same, a, b))
_build_memo_same(a, b) = a === b
_build_memo_same(a::Vector{Any}, b::Vector{Any}) =
    length(a) == length(b) && all(_build_memo_same(x, y) for (x, y) in zip(a, b))

# A table for `_deepcopy_code` whose copies share `kernels`.
function _build_sharing(kernels::Vector{KernelSpec})
    copies = IdDict()
    for x in kernels
        copies[x] = x
    end
    copies
end

# A replay can install the source operand itself in an editable recipe.
# Detach it only when saving the key. Bindings still compare by identity, and
# so does a kernel in a source: a copy of it would match no later key.
function _build_own_sources!(key)
    for i in eachindex(key)
        x = key[i]
        x isa Expr || continue
        key[i] = _deepcopy_code(x, _build_sharing(_build_source_kernels!(KernelSpec[], x)))
    end
end

function _build_memo_get(memo::_BuildMemo, key)
    stored, value = @lock memo.lock (memo.key, memo.value)
    stored !== nothing && _build_memo_same(stored, key) || return nothing
    Some(_build_memo_copy(value))
end

function _build_memo_put!(memo::_BuildMemo, key, @nospecialize(value))
    kept = _build_memo_kept(value)
    kept === nothing && return nothing
    _build_own_sources!(key)
    @lock memo.lock begin
        memo.key = key
        memo.value = kept
    end
    nothing
end

# What a memo keeps of a replay's result, which the replay's caller goes on to
# use and may edit; `nothing` when the result cannot be kept.
_build_memo_kept(@nospecialize(value)) = nothing
_build_memo_kept(op::_AuthoredPlateOp) =
    getfield(op, :kernel) isa PreparedKernel ? _build_memo_copy(op) : nothing

# A build's own instance of a kept prepared kernel. Like a freshly prepared
# one, it plans over a graph of its own. It shares the values, recipes,
# operations and compiled program, as graphs that `merge`, `compose` and
# `rename` derive share their recipes' operations: no build changes those.
Base.@nospecializeinfer function _build_memo_kernel(@nospecialize(k::PreparedKernel))
    p = getfield(k, :plan)
    plan = Plan(_graph_copy(p.graph; own_producers = true), copy(p.have), copy(p.want), copy(p.recipes),
                copy(p.producer), p.cost, copy(p.candidates), copy(p.checks))
    _executed_prepared_kernel(getfield(k, :f), getfield(k, :constants),
        getfield(k, :callables), getfield(k, :inputs), getfield(k, :outputs), plan,
        getfield(k, :ast), getfield(k, :lowered_recipes), _exact_signature(k),
        getfield(k, :rebinding), getfield(k, :simplify))
end

# A build's own instance of a kept cell operation.
Base.@nospecializeinfer function _build_memo_copy(@nospecialize(op::_AuthoredPlateOp))
    kernel = _build_memo_kernel(getfield(op, :kernel)::PreparedKernel)
    _kernel_new_instance(typeof(op), (kernel, getfield(op, :axis_checks)))::_AuthoredPlateOp
end

# ── A kept program ───────────────────────────────────────────────────
#
# A build that copies a kept program gets what a replay gives it. Two replays
# share what belongs to the kernels the program calls, and every operation
# that holds nothing of a build's own. Each replay makes the rest anew: its
# values, graph and ports, the source of each recipe it assembles (lowering
# keys a cache by the identity of a source, `_plate_branch_source_graphs`), a
# prepared plate cell (`_build_memo_copy`), and an operation that it copied
# from the constructor's operands, such as a lazy arm with the kernel of each
# of its branches.

# `spec` is a program as a replay built it, never handed out. `order` holds
# its values' identities in allocation order. `operations` and `sources` are
# the recipes whose operation, and whose source, each build gets anew.
# `kernels` are the kernels that the replay's source operands hold: the
# sources of every replay hold those kernels themselves, not copies.
struct _KeptProgram
    spec::KernelSpec
    order::Vector{ValueId}
    operations::Vector{Int}
    sources::Vector{Int}
    kernels::Vector{KernelSpec}
end

# Whether each build gets `x` anew: `x` holds a kernel, which plans over a
# graph that a build may prepare or edit, or an object that the replay copied
# from the constructor's operands (`copied`). `nothing` when `x` holds a
# mutable object of another kind: whether replays share it is not known.
Base.@nospecializeinfer function _build_anew(@nospecialize(x), copied::IdDict{Any,Nothing})
    x isa Union{Symbol,String,Module,Type,Nothing,ValueNamespace} && return false
    T = typeof(x)
    isbitstype(T) && return false
    (x isa PreparedKernel || x isa KernelSpec) && return true
    if ismutabletype(T)
        haskey(copied, x) && return true
        # Code and plain data that every replay shares are never written.
        (x isa Expr || (x isa Array && isbitstype(eltype(x)))) && return false
        return nothing
    end
    isstructtype(T) || return false
    anew = false
    for i in 1:nfields(x)
        isdefined(x, i) || return nothing
        field = _build_anew(getfield(x, i), copied)
        field === nothing && return nothing
        anew |= field
    end
    anew
end

# A build's own instance of an operation of a kept program: a prepared plate
# cell as the cell's memo gives one, and any other as a replay copies an
# operand. `copies` is the build's table of copies, so that an object which
# two of its operations or sources share is copied once.
Base.@nospecializeinfer _build_own(@nospecialize(op), copies::IdDict) =
    op isa _AuthoredPlateOp && getfield(op, :kernel) isa PreparedKernel ?
        _build_memo_copy(op) : _deepcopy_code(op, copies)

_build_fresh_value(v::Value{T}) where {T} = Value{T}(_next_value_id(), v.name, v.declaration)

# An isomorphic copy of `spec` over fresh values, allocated in the order of
# `order`, which is the order a replay allocates them in. The recipes in
# `operations` get an operation of their own (`_build_own`) and those in
# `sources` a copy of their source, which shares `kernels`; both lists are
# sorted.
Base.@nospecializeinfer function _build_program_copy(@nospecialize(spec::KernelSpec),
        order::Vector{ValueId}, operations::Vector{Int}, sources::Vector{Int},
        kernels::Vector{KernelSpec})
    g = getfield(spec, :graph)
    fresh = Dict{ValueId,Value}()
    values = Dict{ValueId,Value}()
    sizehint!(fresh, length(order))
    sizehint!(values, length(order))
    for id in order
        v = _build_fresh_value(g.values[id])
        fresh[id] = v
        values[v.id] = v
    end
    copies = _build_sharing(kernels)
    recipes = Vector{Recipe}(undef, length(g.recipes))
    nextop, nextsource = 1, 1
    for (i, r) in enumerate(g.recipes)
        op, source, key = r.op, r.source, r.cse_key
        if nextop <= length(operations) && operations[nextop] == i
            op = _build_own(op, copies)
            # Composition compares captures by identity. A key that still
            # names the original captures would merge two independent copies.
            if key isa _KernelProvenanceKey && op isa _KernelSourceOp
                key = _KernelProvenanceKey(key.token, _kernel_provenance_captures(op))
            elseif key isa Tuple && length(key) == 4 && key[1] === :kernel_plain_op &&
                   key[2] === _ByIdentity(r.op)
                key = (:kernel_plain_op, _ByIdentity(op), key[3], key[4])
            end
            nextop += 1
        end
        if nextsource <= length(sources) && sources[nextsource] == i
            source = _deepcopy_code(source, copies)
            nextsource += 1
        end
        ins = Tuple(Value[fresh[v.id] for v in r.inputs])
        outs = Tuple(Value[fresh[v.id] for v in r.outputs])
        recipes[i] = Recipe(r.id, ins, outs, op, r.cost, key, r.effectful, source)
    end
    producers = Dict{ValueId,Vector{Int}}()
    sizehint!(producers, length(g.producers))
    for (id, ids) in g.producers
        producers[fresh[id].id] = copy(ids)
    end
    aliases = Dict{ValueId,ValueId}()
    sizehint!(aliases, length(g.aliases))
    for (a, b) in g.aliases
        aliases[fresh[a].id] = fresh[b].id
    end
    graph = Graph(values, recipes, producers, aliases, g.version)
    # Inlined calls also name body values in the check itself.
    _kernel_clone_checks!(graph, fresh, g)
    _kernel_clone_definitions!(graph, fresh, g)
    ports = Dict{Symbol,Value}()
    sizehint!(ports, length(getfield(spec, :ports)))
    for (name, v) in getfield(spec, :ports)
        ports[name] = fresh[v.id]
    end
    KernelSpec(graph, ports, copy(getfield(spec, :port_order)),
        copy(getfield(spec, :have_names)), copy(getfield(spec, :want_names)),
        getfield(spec, :call_signature))
end

# The recipe sources and operations of the kernels that a program's key
# names. A replay that splices such a kernel into its program shares them
# with the kernel, and so with every other build. It also shares the kernels
# that its source operands hold.
function _build_key_parts(memo::_BuildMemo, args)
    theirs = IdDict{Any,Nothing}()
    function add(@nospecialize(spec::KernelSpec))
        for r in getfield(spec, :graph).recipes
            isbits(r.source) || (theirs[r.source] = nothing)
            isbits(r.op) || (theirs[r.op] = nothing)
        end
    end
    held = KernelSpec[]
    for i in memo.operands
        x = args[i]
        x isa KernelSpec ? add(x) : _build_source_kernels!(held, x)
    end
    for x in held
        theirs[x] = nothing
    end
    for (m, n) in memo.globals
        binding = _global_value(m, n)
        binding === nothing && continue
        value = something(binding)
        value isa KernelSpec && add(value)
    end
    theirs
end

# The program to keep of a replay's result, or `nothing` when one of its
# operations holds a mutable object that replays may share or make anew.
# `copied` holds the objects that the replay copied from the constructor's
# operands, and `theirs` the parts of the kernels the program calls.
Base.@nospecializeinfer function _build_program_kept(@nospecialize(spec::KernelSpec),
        copied::IdDict{Any,Nothing}, theirs::IdDict{Any,Nothing})
    g = getfield(spec, :graph)
    operations, sources = Int[], Int[]
    for (i, r) in enumerate(g.recipes)
        op, source = r.op, r.source
        if !haskey(theirs, op)
            anew = _build_anew(op, copied)
            anew === nothing && return nothing
            anew && push!(operations, i)
        end
        source isa Union{Symbol,String,Module,Type,Nothing} || isbits(source) ||
            haskey(theirs, source) || push!(sources, i)
    end
    kernels = KernelSpec[x for x in keys(theirs) if x isa KernelSpec]
    kept = _build_program_copy(spec, sort!(collect(keys(g.values))), operations, sources, kernels)
    _KeptProgram(kept, sort!(collect(keys(getfield(kept, :graph).values))), operations, sources,
                 kernels)
end

# A build's own instance of a kept program.
_build_memo_copy(program::_KeptProgram) =
    _build_program_copy(program.spec, program.order, program.operations, program.sources,
                        program.kernels)

# A copy of the program kept under `key`, or `nothing`.
function _build_program_get(memo::_BuildMemo, key)
    program = @lock memo.lock begin
        value = memo.value
        value isa _KeptProgram && _build_memo_same(memo.key, key) || return nothing
        memo.used = true
        value
    end
    _build_memo_copy(program)
end

# Record the program a replay built under `key`. Keeping it costs a copy of
# the program, which pays when a later replay has the same key. Builds that
# each bring a child kernel of their own never have: they share the
# instructions and nothing else. So a program is kept when none was recorded
# before, when its key is the recorded one, or when the kept program was
# copied since it was kept; otherwise only the key is recorded, and a replay
# that repeats it keeps its program. `false` records a program that cannot be
# kept (`_build_program_kept`). `copies` is the replay's table of the operands
# it copied, and `args` holds its operands.
function _build_program_put!(memo::_BuildMemo, key, @nospecialize(spec::KernelSpec),
        copies::IdDict, args)
    keep = @lock memo.lock begin
        stored, value = memo.key, memo.value
        if stored === nothing
            true
        elseif _build_memo_same(stored, key)
            value === nothing
        else
            value isa _KeptProgram && memo.used
        end
    end
    kept = nothing
    if keep
        copied = IdDict{Any,Nothing}()
        for x in values(copies)
            copied[x] = nothing
        end
        kept = something(_build_program_kept(spec, copied, _build_key_parts(memo, args)), false)
    end
    _build_own_sources!(key)
    @lock memo.lock begin
        same = memo.key !== nothing && _build_memo_same(memo.key, key)
        # A concurrent replay of the same key may have recorded its program.
        same && !keep && return nothing
        memo.key = key
        memo.value = kept
        memo.used = false
    end
    nothing
end

function _stage_build(mod, definition, count)
    construction = try
        _kernel_definition_construction(mod, definition)
    catch err
        err isa LoadError && err.error isa _UnsupportedConstructor && throw(err.error)
        rethrow()
    end
    seen = BitSet()
    construction = _bind_build_calls(construction, seen)
    length(seen) == count || throw(_UnsupportedConstructor())
    locals = _kernel_construction_locals!(Set{Symbol}(), construction)
    operands = Any[]
    form = _constructor_form(construction, operands, locals, mod, :stage)
    dynamic = findall(x -> x isa Union{_BuildRecipeOperand,_BuildRecipeSource}, operands)
    steps, local_count, program = _build_program(mod, form)
    memos = _build_memos(steps, program, operands, dynamic, mod)
    whole = _build_program_memo(steps, program, operands, dynamic, mod)
    _BuildConstructor(steps, local_count, operands, dynamic, memos, whole)
end

# Expansion of a nested child (e.g. a call inside a plate) reads the child's
# actual graph. Repeat that expansion, but share the instructions for
# assembling its result. All source records, modules, values and types from
# this invocation travel in operands. Only the instruction form is reusable.
function _current_build_form(mod, definition)
    _construction_form(mod, _kernel_definition_construction(mod, definition), NamedTuple())
end

function _current_build_operation(mod, callee, deps, @nospecialize(f))
    f isa KernelSpec && return f
    rhs = Expr(:call, callee, deps...)
    op = _kernel_operation(rhs, deps, Set(deps); mod)
    args = Any[]
    form = _constructor_form(op, args, Set{Symbol}(), mod, :stage)
    _build_callable(mod, form)(args)
end

function _replay_build(entry::_BuildConstructor, mod, calls)
    args = Vector{Any}(undef, length(entry.operands))
    for i in entry.dynamic
        slot = entry.operands[i]
        if slot isa _BuildRecipeSource
            args[i] = _build_recipe_source(slot.source, calls)
        else
            rhs, f = calls[slot.index]
            args[i] = _current_build_operation(mod, first(rhs.args), slot.ports, f)
        end
    end
    # The program of the last replay with these dynamic operands and bindings
    # is the program this replay would build: the caller gets a copy of it,
    # with its own instance of everything a replay makes anew.
    whole = entry.whole
    key = whole === nothing ? nothing : _build_memo_key(whole, args)
    if key !== nothing
        kept = _build_program_get(whole, key)
        kept === nothing || return kept
    end
    # Recipe sources and embedded endpoint fragments can be edited through a
    # returned graph. The owner keeps its own operands, including during a
    # concurrent replay. Each returned spec owns its prepared graph.
    copies = IdDict()
    dynamic = BitSet(entry.dynamic)
    for (i, x) in enumerate(entry.operands)
        i in dynamic || (args[i] = _deepcopy_code(x, copies))
    end
    spec = _run_build_steps(entry.steps, entry.local_count, args, entry.memos)
    key === nothing || _build_program_put!(whole, key, spec, copies, args)
    spec
end

_run_build_steps(steps, local_count, args, memos=_BuildMemo[]) =
    _run_assembly_steps(steps, local_count, args, memos)::KernelSpec

function _run_assembly_steps(steps, local_count, args, memos=_BuildMemo[])
    frame = Vector{Any}(undef, local_count)
    result = nothing
    function execute(j)
        step = steps[j]
        step.run(frame, args, step.indices, step.slots)
    end
    # The instructions build this definition's graphs and nothing else holds
    # them yet: nested kernel calls find their keyed recipes by key.
    _with_assembly_tables() do
        j, next = 1, 1
        while j <= length(steps)
            if next <= length(memos) && first(memos[next].range) == j
                memo = memos[next]
                next += 1
                key = _build_memo_key(memo, args)
                kept = key === nothing ? nothing : _build_memo_get(memo, key)
                if kept === nothing
                    for i in memo.range
                        result = execute(i)
                    end
                    key === nothing || _build_memo_put!(memo, key, frame[memo.result])
                else
                    result = frame[memo.result] = something(kept)
                end
                j = last(memo.range) + 1
            else
                result = execute(j)
                j += 1
            end
        end
    end
    result
end
