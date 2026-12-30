# The stable rewrites of a source-reading backend (snag `cpp-source-skips-2a29579b`).
#
# Native preparation rewrites the whole inlined program (`stable_rewrites.jl`).
# `jax_source` and `cpp_source` translate a plan one recipe at a time, so they
# rewrite one recipe's computation at a time, through the same rule catalogue
# and this one adapter: the recipe's expression (`_stable_view`), each input a
# single-output recipe of the plan computed bound to that recipe's expression
# (`_stable_definition`), so a composition across statements (`v = exp(a)`
# read as `log(v)`) is found as native finds it, and the rewrite reading the
# producer's operands where the backend's scope holds them. The helpers a
# rewrite introduces (`_rk_log_of`, …) record their sources, which each backend
# translates as it translates any recorded source.
#
# A backend answers two questions through its scope:
# - `Emission.translated_value(scope, g, v)`: its translated value of graph value `v`, or
#   `nothing` where its current scope does not hold it;
# - `Emission.enclosing_value(scope, g, v)`: the `(plan, value)` of an enclosing plan that
#   a nested plan's input `v` is (a branch arm's, a plate cell's unmapped
#   argument), or `nothing`;
# - `Emission.translated_type(scope, x)`: the Julia type of its translated value `x`.
# A backend that does not link nested plans answers `nothing` to the second.

# A recipe's computation through the stable rewrites: its expression `view.expr`
# over the values `operands` of plan `p` (translated values `inputs`), named
# `view.names`. Returns the rewritten expression with the names and values it
# reads (the producers' operands appended) and the module its free names
# resolve in, or `nothing` when no rule applies. `alone`: whether the
# expression can be rewritten without definitions (a function's call over its
# inputs composes only with their definitions).
function _stable_rewrite(scope, p::Plan, view, operands, inputs; alone::Bool)
    params = Symbol[view.names...]
    values = collect(inputs)
    definitions = Dict{Symbol,Any}()
    for (name, v) in zip(view.names, operands)
        # A parameter the source assigns again has no single definition.
        name in view.assigned && continue
        d = _stable_definition(scope, p, v, length(definitions) + 1)
        d === nothing && continue
        definitions[name] = d[1]
        append!(params, d[2])
        append!(values, d[3])
    end
    alone || !isempty(definitions) || return nothing
    types = Dict{Symbol,Any}(name => Emission.translated_type(scope, x) for (name, x) in zip(params, values))
    body = _stable_body(view, params, definitions, types)
    body === nothing ? nothing : (expr = body, names = params, values = values, mod = view.mod)
end

# An embedded operation's generated body (`Emission.operation_body`) over its formals
# `params`, through the stable rewrites, or the body itself when no rule
# applies. A spliced endpoint calls its scalar operations directly, including
# the arms of a nested branch, so these calls bypass recipe-level
# simplification; a body that is a tree of calls over no captured values is
# rewritten by itself (no definitions).
function _stable_spliced_body(body, params, captures, mod::Module)
    _simplify() || return body
    root = _kernel_branch_unwrap(body)
    captures isa NamedTuple && isempty(captures) && _kernel_call_tree(root) || return body
    stable = _stable_body(_stable_view(root, params, mod), params)
    stable === nothing ? body : stable
end

# `types` holds the Julia types of the parameters that the backend knows: whether
# `exp(x)` in a dotted call is a matrix function (`_rw_term`).
function _stable_body(view, params, definitions = Dict{Symbol,Any}(), types = Dict{Symbol,Any}())
    ast = Expr(:->, Expr(:tuple, params...), Expr(:block, _stable_lazy(view)))
    rewritten = _stable_rewrites(ast, (), definitions; parts = false, asks = types)
    rewritten === ast && return nothing
    body = rewritten.args[2]
    body = length(body.args) == 1 ? only(body.args) : body
    _stable_unqualify(_stable_dotted(body), view.mod, view.assigned, view.names)
end

# The rules read a dotted call at its lazy node, as the native lowering spells
# it (`_kernel_native_broadcasts`): `(1 .- p) .* k` is
# `_native_broadcast_materialize(_native_broadcasted(*, _native_broadcasted(-, 1, p), k))`.
# A view's expression in that spelling, each dotted callee qualified in the
# view's module as a plain call's is (`_stable_qualify_callees`), so a rule
# matches the function the source broadcasts. A source that broadcasts a name
# it binds itself (a local callable) stays as written: no rule may read such a
# name as the function the module binds it to. So does what the rules never
# read (a closure, a quoted expression). The view itself keeps the source's
# syntax.
const _STABLE_OPAQUE = (_RW_OPAQUE..., _RW_CLOSURES..., :macrocall)
function _stable_lazy(view)
    lazy = _kernel_native_broadcasts(view.expr; opaque = _STABLE_OPAQUE)
    bound = union(Set{Symbol}(view.names), view.assigned)
    lazy == view.expr || _stable_local_callee(lazy, bound) ? view.expr :
        _stable_lazy_callees(lazy, view.mod)
end
_stable_lazy_node(ex) = ex isa Expr && ex.head === :call && length(ex.args) >= 2 &&
    ex.args[1] == GlobalRef(@__MODULE__, :_native_broadcasted)
# Whether a lazy node of `ex` broadcasts a name of `bound`.
function _stable_local_callee(ex, bound::Set{Symbol})
    ex isa Expr && !(ex.head in _STABLE_OPAQUE) || return false
    _stable_lazy_node(ex) && _symbol_in(ex.args[2], bound) && return true
    _any_of(a -> _stable_local_callee(a, bound), ex.args)
end
function _stable_lazy_callees(ex, mod::Module)
    ex isa Expr || return ex
    ex.head in _STABLE_OPAQUE && return ex
    args = Any[_stable_lazy_callees(a, mod) for a in ex.args]
    _stable_lazy_node(ex) && args[2] isa Symbol && isdefined(mod, args[2]) &&
        (args[2] = GlobalRef(mod, args[2]))
    Expr(ex.head, args...)
end

# The rewritten source in the dotted syntax the translation reads: each lazy
# node as the dotted call it was (`a .- b` for an operator, `f.(x)` for any
# other callee), and a dotted stable form as the dotted call of its helper
# over its operands (`_rk_one_minus_of.(1, logistic, x)`). What no rule
# rewrote is the source as written.
function _stable_dotted(ex)
    ex isa Expr || return ex
    ex.head in _STABLE_OPAQUE && return ex
    if ex.head === :call && length(ex.args) == 2 &&
       ex.args[1] == GlobalRef(@__MODULE__, :_native_broadcast_materialize)
        return _stable_dotted(ex.args[2])
    elseif _stable_lazy_node(ex)
        callee = ex.args[2]
        name = callee isa GlobalRef ? callee.name : callee
        args = Any[_stable_dotted(_rw_unwrap_fn(a)) for a in ex.args[3:end]]
        name isa Symbol && _is_broadcast_operator(Symbol(:., name)) &&
            return Expr(:call, Symbol(:., name), args...)
        callee == GlobalRef(Base, :andand) && return Expr(Symbol(".&&"), args...)
        callee == GlobalRef(Base, :oror) && return Expr(Symbol(".||"), args...)
        return Expr(:., callee, Expr(:tuple, args...))
    end
    Expr(ex.head, Any[_stable_dotted(a) for a in ex.args]...)
end

# A recipe's computation as the stable rewrites read it: its expression, the
# names it reads its inputs by (one per input, in order), the names it assigns
# itself and the module its free names resolve in; else `nothing`. A source
# operation's expression is its source, each called name qualified in that
# module, so a rule matches the function the name means there (a module's own
# `log` is not `Base.log`). A function operation's (the statement
# `total = log(v)`) is the call of that function over its inputs.
function _stable_view(recipe::Recipe)
    op = recipe.op
    if op isa _KernelSourceOp
        _has_source(recipe) && recipe.source isa Expr || return nothing
        names = _recipe_source_names(recipe)
        length(names) == length(recipe.inputs) || return nothing
        return _stable_view(recipe.source, names, _kernel_endpoint_source_module(op))
    elseif op isa Function
        names = Symbol[Symbol("#input#", i) for i in eachindex(recipe.inputs)]
        return (expr = Expr(:call, op, names...), names = names, assigned = Set{Symbol}(),
                mod = @__MODULE__)
    end
    nothing
end

# Source expression `ex` over `names` in module `mod`, as above.
function _stable_view(ex, names, mod::Module)
    assigned = Set{Symbol}(keys(_rw_count!(Dict{Symbol,Int}(), ex)))
    expr = _stable_qualify_callees(ex, mod, union(Set{Symbol}(names), assigned))
    (expr = expr, names = names, assigned = assigned, mod = mod)
end

# The expression that computed `v`, when a single-output recipe of `p` with a
# view (`_stable_view`) did and the backend's scope holds that recipe's inputs:
# its input names renamed apart (the `k`-th definition), with those names and
# their values; else `nothing`. A source operation's lazy branch or split is no
# definition. An input of a nested plan (an arm's, a cell's unmapped argument)
# is the enclosing plan's value it is linked to (`Emission.enclosing_value`), whose
# operands the nested function reads where the backend's scope holds them.
# Its dotted calls are spelled as the rules read them (`_stable_lazy`).
function _stable_definition(scope, p::Plan, v::Value, k::Int)
    producer = _stable_producer(scope, p, v)
    producer === nothing && return nothing
    r, values = producer
    view = _stable_view(r)
    view === nothing && return nothing
    fresh = Symbol[Symbol("#stable_definition#", k, "#", i) for i in eachindex(view.names)]
    _rw_substitute(_stable_lazy(view), _named_values(view.names, fresh)), fresh, values
end
# The recipe that defines `v` as above, and the values of its inputs.
function _stable_producer(scope, p::Plan, v::Value)
    r = get(p.producer, canon_id(p.graph, v.id), nothing)
    if r === nothing
        link = Emission.enclosing_value(scope, p.graph, v)
        return link === nothing ? nothing : _stable_producer(scope, link[1], link[2])
    end
    r isa Recipe && length(r.outputs) == 1 || return nothing
    r.op isa _KernelSourceOp && !(getfield(r.op, :f) isa _KernelSource) && return nothing
    # A value that is another under a new name (`mu::AbstractVector = m`) is
    # defined as that value is.
    _stable_renames(r) && return _stable_producer(scope, p, only(r.inputs))
    values = Any[]
    for u in r.inputs
        val = Emission.translated_value(scope, p.graph, u)
        val === nothing && return nothing
        push!(values, val)
    end
    _stable_rounds(scope, r, values) && return nothing
    r, values
end
# Whether recipe `r` gives its one input a new name (`p = b`).
_stable_renames(r::Recipe) = r.op isa _KernelSourceOp && _has_source(r) && r.source isa Symbol &&
    length(r.inputs) == 1 && Any[r.source] == Any[_recipe_source_names(r)...]

# The C++ read pass runs before translation. An inferred type cannot prove
# that a parameter is a dense vector. Require the actual checked input.
function _stable_checked_vector(proof, x::Value)
    d = x.declaration
    d !== nothing && d.role === :input && _rw_dense_float_vector(d.type) || return nothing
    proof === nothing && return d.type
    get(proof.have, x.id, nothing) === x && x.id in proof.checked &&
        !haskey(proof.plan.producer, x.id) || return nothing
    d.type
end

# Follow one scale of a checked vector through the selected producer.
# A HAVE can replace that producer. Keep the scale itself in the program.
function _stable_scaled_vector(proof, a::Value)
    plan = proof.plan
    canon_id(plan.graph, a.id) == a.id || return false
    haskey(proof.have, a.id) && return false
    r = get(plan.producer, a.id, nothing)
    r isa Recipe && length(r.inputs) == length(r.outputs) == 1 &&
        only(r.outputs) === a && _stable_checked_vector(proof, only(r.inputs)) === Vector{Float64} || return false
    d = a.declaration
    d === nothing || (d.role === :local && d.type === Vector{Float64}) || return false
    view = _stable_view(r)
    view === nothing && return false
    rhs = _stable_lazy(view)
    Meta.isexpr(rhs, :call, 2) && rhs.args[1] isa GlobalRef &&
        rhs.args[1] == _rw_helper(:_native_broadcast_materialize) || return false
    bc = rhs.args[2]
    _stable_lazy_node(bc) && length(bc.args) == 4 && bc.args[2] isa GlobalRef &&
        _rw_resolve(bc.args[2], view.mod) === (*) || return false
    x, left, right = only(view.names), bc.args[3], bc.args[4]
    (left === x && right isa Float64) || (left isa Float64 && right === x)
end

# Whether recipe `r` can go once nothing reads its value, as a statement of the
# native program does (`_rw_drop_dead!`): a call of a pure, total inner function
# of the rules (`exp.(a)`), or a new name for a value. Kept, its reverse could
# still form `0 * Inf`. A typed local that can round or refuse the value stays.
function _stable_droppable(r::Recipe, proof = nothing)
    length(r.outputs) == 1 && !_rounding_local(_assigned_type(r, only(r.outputs))) || return false
    _stable_renames(r) && return true
    view = _stable_view(r)
    view === nothing && return false
    rhs = _stable_lazy(view)
    bc = _rw_dense_broadcast(rhs)
    if length(r.inputs) == 1 && _rw_dense_unary(bc) === only(view.names)
        a, b = only(r.inputs), only(r.outputs)
        if proof !== nothing
            plan = proof.plan
            canon_id(plan.graph, b.id) == b.id && get(plan.producer, b.id, nothing) === r || return false
        end
        T = _assigned_type(r, b)
        input = _stable_checked_vector(proof, a)
        T === Any && input !== nothing && return true
        proof === nothing && return false
        # exp.(::Vector{Float64}) already has the exact destination type.
        # No such exemption for a typed probability or any rounding cast.
        T === Any || (T === Vector{Float64} && b.declaration.role === :local &&
                      _rw_resolve(bc.args[2], view.mod) === exp) || return false
        return input === Vector{Float64} || _stable_scaled_vector(proof, a)
    end
    ctx = _RwContext((), Dict{Symbol,Int}(), Set{Symbol}(), Ref(0), false, _RwLoop[], false, false, Any[], nothing)
    _rw_pure(rhs, ctx)
end
# Whether the typed local that recipe `r` assigns can hold another value than
# `r` computes from `values` (`_rounding_local`), so that it defines nothing.
function _stable_rounds(scope, r::Recipe, values)
    T = _assigned_type(r, only(r.outputs))
    _rounding_local(T) || return false
    S = only(_recipe_inferred_output_types(r, Any[Emission.translated_type(scope, x) for x in values]))
    !(S isa Type && S !== Union{} && S <: T)
end

# `ex` with each called name (`f(x)`, `f.(x)`) that `bound` does not bind
# qualified in `mod`, so the rewrite matches the function the source calls.
function _stable_qualify_callees(ex, mod::Module, bound)
    ex isa Expr || return ex
    (ex.head in _RW_OPAQUE || ex.head in _RW_CLOSURES) && return ex
    args = Any[_stable_qualify_callees(a, mod, bound) for a in ex.args]
    called = ex.head === :call && !isempty(args) ||
             ex.head === :. && length(args) == 2 && args[2] isa Expr && args[2].head === :tuple
    called && args[1] isa Symbol && !_symbol_in(args[1], bound) && isdefined(mod, args[1]) &&
        (args[1] = GlobalRef(mod, args[1]))
    Expr(ex.head, args...)
end
# The rewritten source as the translation reads it: a name of `mod` that the
# source does not bind itself is spelled bare again (the translation resolves
# it in `mod`, and reads some calls, such as a range's `:`, by their spelling).
_stable_unqualify(ex, mod::Module, assigned, names) =
    _stable_unqualify(ex, mod, union(Set{Symbol}(names), assigned))
function _stable_unqualify(ex, mod::Module, bound::Set{Symbol})
    ex isa GlobalRef && return ex.mod === mod && !(ex.name in bound) ? ex.name : ex
    ex isa Expr || return ex
    (ex.head in _RW_OPAQUE || ex.head in _RW_CLOSURES) && return ex
    Expr(ex.head, Any[_stable_unqualify(a, mod, bound) for a in ex.args]...)
end
