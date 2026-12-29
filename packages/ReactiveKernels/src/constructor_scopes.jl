# Which nested functions of a runtime definition can be lifted out of Julia's
# closure lowering (`_constructor_lift`).
#
# A lifted function holds a copy of each variable it reads, taken where it is
# created. Julia's closure shares the variable instead. The two agree when
# - no nested function assigns a variable of a scope around it, and
# - a variable it reads is assigned on every path to the point where the
#   function is created, and never again afterwards.
# This file resolves the names of a body as Julia does and checks both. The
# bodies it accepts have no loop, so "afterwards" follows the order of the source.
#
# Scope rules: a function body and a `let` open a scope; `begin`, `if` and a call
# do not. A name assigned anywhere in a scope is the variable of that name of an
# enclosing function or `let` if there is one, wherever it is assigned there,
# unless `local` introduces a fresh variable. A global, or an entry of `bindings`, is no
# such variable: the new local hides it. `let a = x, b = y` nests two `let`s, and
# the value of a binding belongs to the scope around that binding.

const _SCOPE_UPDATES = (:+=, :-=, :*=, :/=, ://=, :\=, :^=, :÷=, :%=, :<<=, :>>=,
                        :>>>=, :|=, :&=, :⊻=)

# The operator of `x op= y`, which Julia lowers as `x = x op y`.
_scope_update_operator(head::Symbol) = Symbol(chop(String(head)))

# In a parameter or a local declaration only the name is bound. The type
# expression is a read, not another binding.
_scope_name(decl) = Meta.isexpr(decl, :(::), 2) ? decl.args[1] : decl

# The names an assignment binds, or `nothing` for one that writes into a value
# (`x[i] = v`, `x.a = v`, `x .= v`) or needs Julia's own lowering (a declared
# type, a nested or slurping pattern, a short function definition). A name of
# underscores alone discards its value and binds nothing.
function _scope_targets(ex::Expr)
    lhs = first(ex.args)
    names = Symbol[]
    if lhs isa Symbol
        ex.head === :(=) || ex.head in _SCOPE_UPDATES || return nothing
        targets = Any[lhs]
    else
        ex.head === :(=) && Meta.isexpr(lhs, :tuple) && !isempty(lhs.args) || return nothing
        targets = something(_property_targets(lhs), lhs.args)
    end
    for target in targets
        target isa Symbol || return nothing
        all(==('_'), String(target)) || push!(names, target)
    end
    names
end

_scope_let_bindings(ex::Expr) =
    Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]

# A named tuple spells its fields as assignments, and a call its keywords.
_scope_field_value(ex) = Meta.isexpr(ex, (:(=), :kw), 2) ? ex.args[2] : ex

# Adds to `names` what `ex` assigns in the scope it stands in. With `blocks`,
# also what its `let` blocks assign without binding it: every name whose
# variable belongs to the function `ex` stands in.
function _scope_assigned!(names::Set{Symbol}, ex, blocks::Bool)
    ex isa Expr || return names
    head = ex.head
    if head in (:quote, :inert, :meta, :->)
        # A nested function's assignments are its own.
    elseif head === :do
        _scope_assigned!(names, ex.args[1], blocks)
    elseif head === :generator
        # The ranges are evaluated outside the function of the term.
        for (_, range) in first(_history_generator_clauses(ex))
            _scope_assigned!(names, range, blocks)
        end
    elseif head === :let
        _scope_let_assigned!(names, _scope_let_bindings(ex), 1, ex.args[2], blocks)
    elseif head === :local
        for arg in ex.args
            decl = Meta.isexpr(arg, :(=), 2) ? arg.args[1] : arg
            name = _scope_name(decl)
            name isa Symbol && push!(names, name)
            Meta.isexpr(arg, :(=), 2) && _scope_assigned!(names, arg.args[2], blocks)
        end
    elseif head in (:tuple, :parameters)
        for arg in ex.args
            _scope_assigned!(names, _scope_field_value(arg), blocks)
        end
    elseif head === :kw
        _scope_assigned!(names, ex.args[2], blocks)
    elseif _kernel_assignment_head(head)
        targets = _scope_targets(ex)
        targets === nothing || union!(names, targets)
        _scope_assigned!(names, ex.args[2], blocks)
    else
        for arg in ex.args
            _scope_assigned!(names, arg, blocks)
        end
    end
    names
end

function _scope_let_assigned!(names::Set{Symbol}, bindings, k::Int, body, blocks::Bool)
    if k > length(bindings)
        if blocks
            # Explicit locals of a let never hide a binding in the function
            # around it, even when assigned in the body.
            inner = _scope_assigned!(Set{Symbol}(), body, true)
            union!(names, setdiff!(inner, _kernel_explicit_locals!(Set{Symbol}(), body)))
        end
        return names
    end
    name, value = bindings[k].args
    _scope_assigned!(names, value, blocks)
    blocks || return names
    inner = _scope_let_assigned!(Set{Symbol}(), bindings, k + 1, body, true)
    union!(names, delete!(inner, name))
end

# The names of the variables that belong to a function with this body, besides
# its parameters and the names a `let` header binds.
_scope_function_locals(body) = _scope_assigned!(Set{Symbol}(), body, true)

# What holds at a point of a function body. A variable is an index into
# `_ScopeCheck`'s vectors.
struct _ScopeFlow
    defined::BitSet     # assigned on every path to this point
    captured::BitSet    # read by a nested function created on some path
    assigned::BitSet    # assigned on some path
end
_ScopeFlow() = _ScopeFlow(BitSet(), BitSet(), BitSet())
Base.copy(flow::_ScopeFlow) =
    _ScopeFlow(copy(flow.defined), copy(flow.captured), copy(flow.assigned))

struct _ScopeFunction
    depth::Int
    captures::BitSet        # the variables of enclosing functions it reads
    outside::Set{Symbol}    # the names it reads that are no variable
    nested::Set{Symbol}     # those a function nested in it reads
    blocks::Set{Symbol}     # the names its `let` blocks add by assigning them
end
_ScopeFunction(depth::Int) =
    _ScopeFunction(depth, BitSet(), Set{Symbol}(), Set{Symbol}(), Set{Symbol}())

mutable struct _ScopeCheck
    names::Vector{Symbol}               # per variable, its name
    owners::Vector{Int}                 # and the depth of its function
    supplied::Set{Symbol}               # the names the definition is given values for
    problem::Union{Nothing,String}      # the first obstacle found
end

function _scope_problem!(check::_ScopeCheck, parts...)
    check.problem === nothing && (check.problem = string(parts...)::String)
    nothing
end

function _scope_variable!(check::_ScopeCheck, fn::_ScopeFunction, env::Dict{Symbol,Int},
                          name::Symbol)
    push!(check.names, name)
    push!(check.owners, fn.depth)
    env[name] = length(check.owners)
end

function _scope_walk!(check::_ScopeCheck, fn::_ScopeFunction, flow::_ScopeFlow,
                      env::Dict{Symbol,Int}, ex)
    if ex isa Symbol
        id = get(env, ex, 0)
        if id == 0
            push!(fn.outside, ex)
        elseif check.owners[id] != fn.depth
            push!(fn.captures, id)
        end
        return nothing
    end
    ex isa Expr || return nothing
    head = ex.head
    if head in (:quote, :inert, :meta)
        return nothing
    elseif head === :block
        for arg in ex.args
            _scope_walk!(check, fn, flow, env, arg)
        end
    elseif head in (:if, :elseif, :&&, :||)
        _scope_walk!(check, fn, flow, env, ex.args[1])
        _scope_arms!(check, fn, flow, env, ex.args[2:end],
                     head in (:&&, :||) || length(ex.args) == 2)
    elseif head === :->
        params = ex.args[1]
        _scope_function!(check, fn, flow, env,
                         Meta.isexpr(params, :tuple) ? params.args : Any[params], ex.args[2])
    elseif head === :do
        _scope_walk!(check, fn, flow, env, Emission.desugar_do(ex.args...))
    elseif head === :generator
        _scope_generator!(check, fn, flow, env, ex)
    elseif head === :let
        _all_of(b -> Meta.isexpr(b, :(=), 2) && b.args[1] isa Symbol, _scope_let_bindings(ex)) ||
            return _scope_problem!(check, "it has a `let` that does more than bind names to values")
        _scope_let!(check, fn, flow, env, _scope_let_bindings(ex), 1, ex.args[2])
    elseif head === :local
        for arg in ex.args
            initialized = Meta.isexpr(arg, :(=), 2)
            decl = initialized ? arg.args[1] : arg
            name = _scope_name(decl)
            name isa Symbol || return _scope_problem!(check, "it contains `local` without a simple name")
            decl isa Expr && _scope_walk!(check, fn, flow, env, decl.args[2])
            # A declaration alone does not give a closure a value to copy.
            initialized && _scope_assign!(check, fn, flow, env, Expr(:(=), name, arg.args[2]))
        end
    elseif head === :kw
        _scope_walk!(check, fn, flow, env, ex.args[2])
    elseif head in (:tuple, :parameters)
        _scope_group!(check, fn, flow, env, Any[_scope_field_value(a) for a in ex.args])
    elseif _kernel_assignment_head(head)
        _scope_assign!(check, fn, flow, env, ex)
    elseif head in _KERNEL_JULIA_SCOPE_HEADS
        _scope_problem!(check, "it contains `", head === :macrocall ? ex.args[1] : head, "`")
    else
        # Some operands of `a < b < c` and of a dotted `&&` may not be evaluated.
        _scope_group!(check, fn, flow, env, ex.args;
                      definite = !(head in (:comparison, :.&&, :.||)))
    end
    nothing
end

# Alternative continuations of one point, and with `skip` the one that runs none.
function _scope_arms!(check, fn, flow::_ScopeFlow, env, arms, skip::Bool)
    start = copy(flow)
    for (k, arm) in enumerate(arms)
        path = copy(start)
        _scope_walk!(check, fn, path, env, arm)
        union!(flow.captured, path.captured)
        union!(flow.assigned, path.assigned)
        skip && continue
        k == 1 ? union!(flow.defined, path.defined) : intersect!(flow.defined, path.defined)
    end
    nothing
end

# Operands of one expression. Julia hoists some of them past others (a call's
# keywords), so none may rely on what another assigns, and a nested function in
# one may not read what another assigns.
function _scope_group!(check, fn, flow::_ScopeFlow, env, operands; definite::Bool = true)
    start = copy(flow)
    captured, assigned = BitSet(), BitSet()
    for operand in operands
        path = _ScopeFlow(copy(start.defined), copy(start.captured), BitSet())
        _scope_walk!(check, fn, path, env, operand)
        created = setdiff(path.captured, start.captured)
        isdisjoint(created, assigned) && isdisjoint(captured, path.assigned) ||
            _scope_problem!(check, "one operand of an expression assigns a variable that a ",
                            "function in another operand reads")
        union!(captured, created)
        union!(assigned, path.assigned)
        definite && union!(flow.defined, path.defined)
    end
    union!(flow.captured, captured)
    union!(flow.assigned, assigned)
    nothing
end

function _scope_assign!(check, fn, flow::_ScopeFlow, env, ex::Expr)
    targets = _scope_targets(ex)
    targets === nothing && return _scope_problem!(check,
        "`", first(ex.args), " ", ex.head, " …` is not an assignment to plain names")
    ex.head === :(=) || _scope_walk!(check, fn, flow, env, first(ex.args))
    _scope_walk!(check, fn, flow, env, ex.args[2])
    for name in targets
        id = get(env, name, 0)
        if id == 0 || check.owners[id] != fn.depth
            _scope_problem!(check, "it assigns `", name, "`, a variable of the scope around it")
            continue
        end
        id in flow.captured && _scope_problem!(check,
            "`", name, "` is assigned again after a nested function that reads it is created")
        push!(flow.defined, id)
        push!(flow.assigned, id)
    end
    nothing
end

# Adds the variables a new scope introduces by assigning them in `ex`.
function _scope_enter!(check, fn, env, ex, block::Bool)
    declared = _kernel_explicit_locals!(Set{Symbol}(), ex)
    for name in _scope_assigned!(Set{Symbol}(), ex, false)
        haskey(env, name) && !(name in declared) && continue
        _scope_variable!(check, fn, env, name)
        block && push!(fn.blocks, name)
    end
    env
end

function _scope_let!(check, fn, flow, env, bindings, k::Int, body)
    inner = copy(env)
    if k > length(bindings)
        # Only `let; …; end` reaches this: a binding below opens the last scope.
        _scope_enter!(check, fn, inner, body, true)
        return _scope_walk!(check, fn, flow, inner, body)
    end
    name, value = bindings[k].args
    _scope_walk!(check, fn, flow, env, value)
    push!(flow.defined, _scope_variable!(check, fn, inner, name))
    if k < length(bindings)
        _scope_enter!(check, fn, inner, bindings[k+1].args[2], true)
        _scope_let!(check, fn, flow, inner, bindings, k + 1, body)
    else
        _scope_enter!(check, fn, inner, body, true)
        _scope_walk!(check, fn, flow, inner, body)
    end
end

# A nested function. Its body is walked from its own start: each call has fresh
# locals, and what it reads from outside it reads as its creation found it.
function _scope_function!(check, fn::_ScopeFunction, flow::_ScopeFlow, env, params, body)
    inner, start, scope = _ScopeFunction(fn.depth + 1), _ScopeFlow(), copy(env)
    for param in params
        push!(start.defined, _scope_variable!(check, inner, scope, _scope_name(param)))
    end
    _scope_enter!(check, inner, scope, body, false)
    _scope_walk!(check, inner, start, scope, body)
    # The lifted function would hold a supplied value under this name, and so
    # would one nested in it: the block would assign that copy. A global has no
    # copy (`_qualify_outer_reads`).
    for name in inner.blocks
        (name in inner.nested || name in inner.outside && name in check.supplied) &&
            _scope_problem!(check, "`", name, "` is a local of one ",
                "`let` block and a name from outside the function elsewhere in it")
    end
    union!(fn.outside, inner.outside)
    union!(fn.nested, inner.outside)
    for id in inner.captures
        if check.owners[id] != fn.depth
            push!(fn.captures, id)
            continue
        end
        id in flow.defined || _scope_problem!(check, "a nested function reads `",
            check.names[id], "`, which may not be assigned yet where that function is created")
        push!(flow.captured, id)
    end
    nothing
end

# The ranges are evaluated where the generator stands; its term and its filter
# are functions of the iteration names.
function _scope_generator!(check, fn, flow, env, ex::Expr)
    clauses, filters = _history_generator_clauses(ex)
    names = Any[name for (name, _) in clauses]
    function_of(body) = Expr(:->, Expr(:tuple, names...), body)
    _scope_group!(check, fn, flow, env,
        Any[function_of(ex.args[1]); Any[function_of(f) for f in filters];
            Any[range for (_, range) in clauses]])
end

# Why the nested functions of `source`, itself a function, need Julia's closure
# lowering, or `nothing` when they can be lifted. `supplied`: the names the
# definition is given values for (its bindings or captures).
function _constructor_refusal(source::Expr, supplied)
    _constructor_simple_binders(source, true) ||
        return "it has unsupported syntax or arguments that are not plain names or a single typed name"
    # Without an assignment every variable keeps the value it starts with.
    _kernel_fold_term_escapes(source.args[2]) || return nothing
    check = _ScopeCheck(Symbol[], Int[], Set{Symbol}(supplied), nothing)
    _scope_walk!(check, _ScopeFunction(0), _ScopeFlow(), Dict{Symbol,Int}(),
                 _constructor_spell_ends(source))
    check.problem
end
_constructor_can_lift(source, supplied) = _constructor_refusal(source, supplied) === nothing

# Julia's macro hygiene qualifies the globals of a source (`_julia_hygiene`). It
# takes every name that a `let` or a loop binds for a local of the whole function
# around it, so `(let g = x; g end) + g` read a local `g` that nothing assigns
# where Julia reads the global. The reads of such a name outside the scopes that
# bind it are qualified here first, as hygiene qualifies any other global.
# A name counts as a local wherever that is in doubt, which leaves it to hygiene.
# So does a source with a nested function, `try` or macro call.
function _qualify_outer_reads(mod::Module, ex)
    Meta.isexpr(ex, :->, 2) || return ex
    params, body = ex.args
    blocks = _block_names!(Set{Symbol}(), body)
    isempty(blocks) && return ex
    _kernel_source_native_scope(body) && return ex
    locals = _level_names!(_kernel_bound_names!(Set{Symbol}(), params), body)
    Expr(:->, params, _outer_reads(mod, body, locals, blocks))
end

const _OPAQUE_HEADS = (:quote, :inert, :meta, :where, :global, :const, :escape,
                       Symbol("hygienic-scope"), :break, :continue, :symboliclabel, :symbolicgoto)

# The names `ex` assigns or declares in the scope it stands in.
function _level_names!(names::Set{Symbol}, ex)
    ex isa Expr || return names
    head = ex.head
    if head in (:global, :const)
        foreach(arg -> _kernel_assignment_names!(names, Meta.isexpr(arg, :(=)) ? arg.args[1] : arg), ex.args)
    elseif head in _OPAQUE_HEADS
        # Binds nothing here.
    elseif head in (:let, :for) && length(ex.args) == 2
        # The values of a header stand outside the block.
        for binding in _scope_let_bindings(ex)
            Meta.isexpr(binding, :(=), 2) && _level_names!(names, binding.args[2])
        end
    elseif head === :while
        _level_names!(names, first(ex.args))
    elseif head === :local
        for arg in ex.args
            _kernel_assignment_names!(names, Meta.isexpr(arg, :(=)) ? arg.args[1] : arg)
            _level_names!(names, arg)
        end
    elseif head in (:tuple, :parameters)
        foreach(arg -> _level_names!(names, _scope_field_value(arg)), ex.args)
    elseif head === :kw
        _level_names!(names, last(ex.args))
    else
        head === :(=) || head in _SCOPE_UPDATES ?
            _kernel_assignment_names!(names, first(ex.args)) : nothing
        foreach(arg -> _level_names!(names, arg), ex.args)
    end
    names
end

# The names the `let` blocks and loops in `ex` bind, at any depth.
function _block_names!(names::Set{Symbol}, ex)
    # Each guard on its own line: a guard joined to the type test by `&&` leaves
    # `ex` untyped after it, and an untyped `ex.head in (:let, :for)` compares
    # with `==`, which a package's method on `Symbol` and its own type would
    # invalidate (`test_nonallocating_symbol_invalidation.jl`).
    ex isa Expr || return names
    ex.head in (:quote, :inert, :meta) && return names
    if ex.head in (:let, :for) && length(ex.args) == 2
        for binding in _scope_let_bindings(ex)
            _kernel_assignment_names!(names, Meta.isexpr(binding, :(=)) ? binding.args[1] : binding)
        end
        _level_names!(names, ex.args[2])
    elseif ex.head === :while
        _level_names!(names, last(ex.args))
    end
    foreach(arg -> _block_names!(names, arg), ex.args)
    names
end

function _outer_reads(mod::Module, ex, locals::Set{Symbol}, blocks::Set{Symbol})
    ex isa Symbol && return ex in blocks && !(ex in locals) ? GlobalRef(mod, ex) : ex
    # Two guards, as in `_block_names!`, so `ex` stays an `Expr` below.
    ex isa Expr || return ex
    ex.head in _OPAQUE_HEADS && return ex
    head = ex.head
    read(x) = _outer_reads(mod, x, locals, blocks)
    if head in (:let, :for) && length(ex.args) == 2
        scope = copy(locals)
        bindings = Any[]
        for binding in _scope_let_bindings(ex)
            if Meta.isexpr(binding, :(=), 2)
                target, value = binding.args
                push!(bindings, Expr(:(=), target, _outer_reads(mod, value, scope, blocks)))
                _kernel_assignment_names!(scope, target)
            else
                push!(bindings, binding)
                _kernel_assignment_names!(scope, binding)
            end
        end
        _level_names!(scope, ex.args[2])
        return Expr(head, Meta.isexpr(ex.args[1], :block) ? Expr(:block, bindings...) : only(bindings),
                    _outer_reads(mod, ex.args[2], scope, blocks))
    elseif head === :while
        return Expr(:while, read(ex.args[1]),
                    _outer_reads(mod, ex.args[2], _level_names!(copy(locals), ex.args[2]), blocks))
    elseif (head === :(=) || head in _SCOPE_UPDATES) && length(ex.args) == 2
        return Expr(head, _outer_target_reads(mod, ex.args[1], locals, blocks), read(ex.args[2]))
    elseif head === :local
        return Expr(:local, Any[Meta.isexpr(arg, :(=)) ? read(arg) : arg for arg in ex.args]...)
    elseif head === :kw && length(ex.args) == 2
        return Expr(:kw, ex.args[1], read(ex.args[2]))
    elseif head in (:tuple, :parameters)
        # `a = v` labels a field, and `(; a)` is `(; a = a)`.
        return Expr(head, Any[Meta.isexpr(arg, :(=), 2) ? Expr(:(=), arg.args[1], read(arg.args[2])) :
            head === :parameters && arg isa Symbol && !(read(arg) isa Symbol) ?
            Expr(:kw, arg, read(arg)) : read(arg) for arg in ex.args]...)
    elseif head === :. && length(ex.args) == 2
        return Expr(:., read(ex.args[1]), ex.args[2] isa Symbol ? ex.args[2] : read(ex.args[2]))
    end
    Expr(head, Any[read(arg) for arg in ex.args]...)
end

# An assignment's target reads only what it indexes or takes a field of.
function _outer_target_reads(mod::Module, target, locals::Set{Symbol}, blocks::Set{Symbol})
    target isa Expr || return target
    target.head in (:ref, :.) && return _outer_reads(mod, target, locals, blocks)
    target.head === :tuple || return target
    Expr(:tuple, Any[_outer_target_reads(mod, t, locals, blocks) for t in target.args]...)
end
