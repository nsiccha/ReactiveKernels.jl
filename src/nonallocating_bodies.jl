# Helper bodies with loops that make several arrays
# =================================================
#
# `_decompose_copy_update!` covers a helper that makes one array, fills it by
# indexed stores and returns it, and `_decompose_traced_statement!` covers a
# straight line of expressions. The rule here covers any mix of the two: a
# body that makes several arrays, at any point, returns them in a tuple, calls
# other `@traceable` helpers and stores into what they return, or makes an
# array inside a loop or a branch.
#
# The emitted code is the helper's own: its statements, loops and branches in
# their order, with every name replaced by a fresh one of the same scope. Only
# two things change. An expression that makes an array becomes the steps the
# expression grammar gives it (`_decompose`), at the place where the helper
# evaluates it, and a call of another `@traceable` helper is decomposed the
# same way, so the arrays it makes get buffers too.
#
# A buffer stands in for a fresh array only while nothing else can still read
# what it held:
# - An array the helper returns may come back as an input. Every array the body
#   makes with `zeros`, `ones` or `copy` therefore passes all inputs that can
#   hold storage (`guards`) to the alias check of the destination driver, in
#   nested helpers as well; the check is dropped again for an array the helper
#   does not return (`_body_buffers!`). The step of another expression
#   (`2 .* x`) passes only what it reads, and may write over it. If the helper
#   may return its array, it keeps its buffer only if no input that could be
#   that array is read later (`_body_unguarded!`).
# - A step inside a loop runs again. It keeps its buffer only if no name that
#   may still hold the array of an earlier iteration is read later
#   (`_body_live!`).
# - A call may keep an array it is passed. Only calls known to keep nothing
#   (`_body_call_keeps`) may receive a buffer.
# A step that fails one of the last two makes a fresh array on every call, as
# the helper does. The others keep their buffers.

# What a body is lowered with: the enclosing decomposition, whose tables its
# steps join, and the operands every array it makes is checked against.
struct _BodyLowering
    ctx::_FusedDecomposition
    guards::Vector{Tuple{Any,Any}}
end

# An expression of the body: the source `node`, what its names stand for there
# (`scope`), and the calls outside `_TRACED_UPDATE_CALLS` in its translation by
# the update grammar. It is the second argument of an `Expr(:body_value, …)`,
# after that translation, or after `nothing` for an expression outside that
# grammar, such as a dotted call.
struct _BodyValue
    lowering::_BodyLowering
    node::Any
    scope::Dict{Symbol,Any}
    calls::Vector{Any}
end

const _BODY_STORES = (:(=), :(+=), :(-=), :(*=), :(/=))

function _body_value(b::_BodyLowering, ex, scope::Dict{Symbol,Any})
    calls = Any[]
    translated = _traced_update_expr(ex, b.ctx.mod, scope, :nothing, Set{Symbol}(), calls)
    Expr(:body_value, translated, _BodyValue(b, ex, scope, calls))
end

# --- names -------------------------------------------------------------------

# The names `ex` assigns in the scope it is in. A loop, a `let` and a generator
# have scopes of their own.
function _body_assigned!(names::Vector{Symbol}, ex)
    ex isa Expr || return names
    ex.head in (:for, :while, :let, :generator, :comprehension, :typed_comprehension,
                :->, :function, :quote, :inert) && return names
    if ex.head === :tuple
        foreach(a -> _body_assigned!(names, Meta.isexpr(a, :(=), 2) ? a.args[2] : a), ex.args)
        return names
    end
    if ex.head in _BODY_STORES && length(ex.args) == 2
        for name in _lhs_names!(Set{Symbol}(), ex.args[1])
            _symbol_in(name, names) || push!(names, name)
        end
    end
    foreach(a -> _body_assigned!(names, a), ex.args)
    names
end

# The names `ex` assigns at any depth.
function _body_assigned_anywhere!(names::Set{Symbol}, ex)
    ex isa Expr || return names
    (ex.head === :quote || ex.head === :inert) && return names
    if ex.head === :tuple
        foreach(a -> _body_assigned_anywhere!(names, Meta.isexpr(a, :(=), 2) ? a.args[2] : a),
                ex.args)
        return names
    end
    ex.head in _BODY_STORES && length(ex.args) == 2 && _lhs_names!(names, ex.args[1])
    foreach(a -> _body_assigned_anywhere!(names, a), ex.args)
    names
end

# The scope of a loop's or a `let`'s body: a name assigned there that no
# enclosing scope has is new in every iteration, as in Julia.
function _body_inner_scope(scope::Dict{Symbol,Any}, body)
    inner = copy(scope)
    for name in _body_assigned!(Symbol[], body)
        haskey(inner, name) || (inner[name] = gensym(name))
    end
    inner
end

# --- translation -------------------------------------------------------------

# Translate one statement into `out`. `false` for a statement outside the
# grammar, which leaves the helper to its plain call.
function _body_statement!(out::Vector{Any}, b::_BodyLowering, st, scope::Dict{Symbol,Any})
    st isa Symbol && return st === :nothing || haskey(scope, st)
    st isa Expr || return true
    if st.head === :block
        return all(s -> _body_statement!(out, b, s, scope), st.args)
    elseif st.head === :break || st.head === :continue
        push!(out, Expr(st.head))
        return true
    elseif st.head in _BODY_STORES && length(st.args) == 2
        lhs, rhs = st.args
        if lhs isa Symbol
            st.head === :(=) || (rhs = Expr(:call, _body_operator(st.head), lhs, rhs))
            return _body_assign!(out, b, scope[lhs], rhs, scope)
        elseif st.head === :(=) && Meta.isexpr(lhs, :tuple)
            return _body_destructure!(out, b, lhs.args, rhs, scope)
        end
        return _body_store!(out, b, st.head, lhs, rhs, scope)
    elseif st.head === :if || st.head === :elseif
        return _body_branch!((arm, ex) -> _body_statement!(arm, b, ex, scope), out, b, st, scope)
    elseif (st.head === :&& || st.head === :||) && length(st.args) == 2
        # `condition || throw(…)` as a statement is a branch.
        condition, arm = st.args
        st.head === :|| && (condition = Expr(:call, GlobalRef(Base, :!), condition))
        return _body_statement!(out, b, Expr(:if, condition, arm), scope)
    elseif Meta.isexpr(st, :for, 2)
        spec, body = st.args
        if Meta.isexpr(spec, :block)
            # `for i in a, j in b` is a loop over `j` in a loop over `i`, whose
            # `break` would leave both.
            _body_breaks(body) && return false
            specs = filter(s -> !(s isa LineNumberNode), spec.args)
            nest = foldr((s, inner) -> Expr(:for, s, inner), specs; init = body)
            return _body_statement!(out, b, nest, scope)
        end
        Meta.isexpr(spec, :(=), 2) && spec.args[1] isa Symbol || return false
        index = gensym(spec.args[1]::Symbol)
        range = _body_value(b, spec.args[2], scope)
        inner = _body_inner_scope(merge(scope, Dict{Symbol,Any}(spec.args[1]::Symbol => index)), body)
        statements = Any[]
        _body_statement!(statements, b, body, inner) || return false
        push!(out, Expr(:for, Expr(:(=), index, range), Expr(:block, statements...)))
        return true
    elseif Meta.isexpr(st, :while, 2)
        condition = _body_value(b, st.args[1], scope)
        statements = Any[]
        _body_statement!(statements, b, st.args[2], _body_inner_scope(scope, st.args[2])) ||
            return false
        push!(out, Expr(:while, condition, Expr(:block, statements...)))
        return true
    elseif st.head === :macrocall && length(st.args) == 3 &&
           _update_inbounds_macro(b.ctx.mod, st.args[1])
        statements = Any[]
        _body_statement!(statements, b, st.args[3], scope) || return false
        push!(out, Expr(:body_inbounds, statements...))
        return true
    elseif st.head === :call
        push!(out, Expr(:(=), gensym(:statement), _body_value(b, st, scope)))
        return true
    end
    false
end

# Whether a loop with this body has a `break` of its own.
_body_breaks(ex) = ex isa Expr && (ex.head === :break ||
    !(ex.head in (:for, :while, :->, :function, :quote)) && any(_body_breaks, ex.args))

_body_operator(head::Symbol) = GlobalRef(Base, head === :(+=) ? :+ : head === :(-=) ? :- :
                                               head === :(*=) ? :* : :/)

# A branch, each arm translated by `arm!(statements, source)`.
function _body_branch!(arm!, out::Vector{Any}, b::_BodyLowering, ex::Expr, scope::Dict{Symbol,Any})
    lines = _nonalloc_straight_line(ex.args[1])
    lines !== nothing && isempty(lines[1]) || return false
    branch = Expr(:if, _body_value(b, lines[2], scope))
    for arm in ex.args[2:end]
        statements = Any[]
        arm!(statements, arm) || return false
        push!(branch.args, Expr(:block, statements...))
    end
    push!(out, branch)
    true
end

# `name = rhs`, with the statements of a block and of a branch's arms run as
# statements. A conditional of plain scalar math stays the expression it is.
function _body_assign!(out::Vector{Any}, b::_BodyLowering, name, rhs, scope::Dict{Symbol,Any})
    if Meta.isexpr(rhs, :block)
        lines = _nonalloc_straight_line(rhs)
        lines === nothing && return false
        all(s -> _body_statement!(out, b, s, scope), lines[1]) || return false
        return _body_assign!(out, b, name, lines[2], scope)
    elseif Meta.isexpr(rhs, :(=), 2) && rhs.args[1] isa Symbol
        # `a = b = value`
        _body_statement!(out, b, rhs, scope) || return false
        return _body_assign!(out, b, name, rhs.args[1], scope)
    end
    value = _body_value(b, rhs, scope)
    if (Meta.isexpr(rhs, :if, 3) || Meta.isexpr(rhs, :elseif, 3)) &&
       (value.args[1] === nothing || !isempty(value.args[2].calls))
        return _body_branch!((arm, ex) -> _body_assign!(arm, b, name, ex, scope), out, b, rhs, scope)
    end
    push!(out, Expr(:(=), name, value))
    true
end

# `a, b = x, y` evaluates every value before it assigns a name. `a, b = f(x)`
# reads the fields of the tuple `f` returns.
function _body_destructure!(out::Vector{Any}, b::_BodyLowering, names, rhs, scope::Dict{Symbol,Any})
    all(name -> name isa Symbol, names) || return false
    literal = Meta.isexpr(rhs, :tuple, length(names)) &&
        !any(a -> Meta.isexpr(a, (:(=), :..., :parameters, :kw)), rhs.args)
    values = Any[]
    if literal
        for value in rhs.args
            push!(values, gensym(:value))
            _body_assign!(out, b, last(values), value, scope) || return false
        end
    else
        tuple = gensym(:tuple)
        _body_assign!(out, b, tuple, rhs, scope) || return false
        append!(values, (Expr(:call, GlobalRef(Core, :getfield), tuple, i) for i in eachindex(names)))
    end
    for (name, value) in _zip(names, values)
        name === :_ || push!(out, Expr(:(=), scope[name::Symbol], value))
    end
    true
end

# `x[i, j] = value` or `x[i, j] += value`, where an index may also be a range or
# `:`, as in `x[:, k] = column`.
function _body_store!(out::Vector{Any}, b::_BodyLowering, head::Symbol, lhs, rhs, scope::Dict{Symbol,Any})
    Meta.isexpr(lhs, :ref) && length(lhs.args) >= 2 || return false
    array = _symbol_get(scope, lhs.args[1], nothing)
    array isa Symbol || return false
    push!(out, Expr(head, Expr(:ref, array, (_body_value(b, i, scope) for i in lhs.args[2:end])...),
                    _body_value(b, rhs, scope)))
    true
end

# --- types -------------------------------------------------------------------

# The static type of a body's expression, for `_update_expr_type`.
function _body_value_type(ex::Expr, env)
    translated, value = ex.args
    T = translated === nothing ? Any : _update_expr_type(translated, env)
    T === Any || return T
    ctx = _body_context(value, env, nothing)
    ctx === nothing && return Any
    # Not typed yet: a name it reads has no type so far.
    any(==(Union{}), values(ctx.argtypes)) && return Union{}
    d = _decompose(ctx, value.node, false)
    d === nothing ? Any : d[2]
end

# The decomposition of one expression, over the names it reads. With
# `active === nothing` it only finds a type: no helper is decomposed, and its
# steps join no table.
function _body_context(value::_BodyValue, env, active)
    outer = value.lowering.ctx
    argmap, argtypes = Dict{Symbol,Any}(), Dict{Symbol,Any}()
    for name in _nonalloc_mentions!(Set{Symbol}(), value.node)
        haskey(value.scope, name) || continue
        operand = value.scope[name]
        operand === nothing && return nothing
        argmap[name] = operand
        argtypes[name] = _update_expr_type(operand, env)
    end
    ops, caches = active === nothing ? (Any[], Any[]) : (outer.ops, outer.caches)
    _FusedDecomposition(outer.mod, argmap, argtypes, Any[], ops, caches, outer.offset,
                        outer.cache_apply, value.lowering.guards, active)
end

# --- emission ----------------------------------------------------------------

# Emit a translated statement. `inbounds` is whether it stands in an
# `@inbounds` block of the helper.
function _body_emit!(out::Vector{Any}, ex, env, inbounds::Bool)
    ex isa Expr || return true
    if ex.head === :block
        return all(a -> _body_emit!(out, a, env, inbounds), ex.args)
    elseif ex.head === :body_inbounds
        push!(out, Expr(:inbounds, true))
        all(a -> _body_emit!(out, a, env, true), ex.args) || return false
        push!(out, Expr(:inbounds, :pop))
        return true
    elseif ex.head === :if
        condition = _body_emit_value!(out, ex.args[1], env, inbounds)
        condition === nothing && return false
        arms = Any[]
        for arm in ex.args[2:end]
            push!(arms, Expr(:block))
            _body_emit!(last(arms).args, arm, env, inbounds) || return false
        end
        push!(out, Expr(:if, something(condition), arms...))
        return true
    elseif ex.head === :for
        index, range = ex.args[1].args
        range = _body_emit_value!(out, range, env, inbounds)
        range === nothing && return false
        body = Expr(:block)
        _body_emit!(body.args, ex.args[2], env, inbounds) || return false
        push!(out, Expr(:for, Expr(:(=), index, something(range)), body))
        return true
    elseif ex.head === :break || ex.head === :continue
        push!(out, ex)
        return true
    elseif ex.head === :while
        # The condition is read before every pass, so it holds no step.
        before = Any[]
        condition = _body_emit_value!(before, ex.args[1], env, inbounds)
        condition !== nothing && isempty(before) || return false
        body = Expr(:block)
        _body_emit!(body.args, ex.args[2], env, inbounds) || return false
        push!(out, Expr(:while, something(condition), body))
        return true
    end
    lhs, rhs = ex.args
    if Meta.isexpr(lhs, :ref)
        A = _symbol_get(env, lhs.args[1], Any)
        A isa DataType && A <: StridedArray && isbitstype(eltype(A)) || return false
        indices = Any[]
        block = false
        for i in lhs.args[2:end]
            I = _update_expr_type(i, env)
            I <: Integer || (block = I === Colon || I isa DataType && I <: AbstractUnitRange{Int}) ||
                return false
            index = _body_emit_value!(out, i, env, inbounds)
            index === nothing && return false
            push!(indices, something(index))
        end
        lhs = Expr(:ref, lhs.args[1], indices...)
        # A block takes an array of numbers, whose entries the store copies;
        # `x[:, k] += v` would make the sum anew.
        block && !(ex.head === :(=) && _body_block_value(_update_expr_type(rhs, env))) &&
            return false
    end
    if Meta.isexpr(rhs, :body_value)
        value = _body_emit_value!(out, rhs, env, inbounds)
        value === nothing && return false
        rhs = something(value)
    elseif Meta.isexpr(rhs, :call, 3) && rhs.args[1] == GlobalRef(Core, :getfield)
        T = _symbol_get(env, rhs.args[2], Any)
        T isa DataType && T <: Tuple && isconcretetype(T) && rhs.args[3] <= fieldcount(T) ||
            return false
    end
    push!(out, Expr(ex.head, lhs, rhs))
    true
end

_body_block_value(T) = T isa DataType && T <: StridedArray && isbitstype(eltype(T))

# The expression of a value, as `Some`, after the statements it needs: the
# update grammar's translation for a number computed from numbers, and
# otherwise what the expression grammar makes of it. An expression outside
# that grammar keeps its plain translation, whose arrays are fresh.
function _body_emit_value!(out::Vector{Any}, ex::Expr, env, inbounds::Bool)
    translated, value = ex.args
    translated isa Symbol && return Some(translated)
    translated !== nothing && _update_bits_type(_update_expr_type(ex, env)) &&
        _update_calls_bits(value.calls, env) && return Some(translated)
    outer = value.lowering.ctx
    ctx = _body_context(value, env, outer.active)
    ctx === nothing && return nothing
    marks = (length(ctx.ops), length(ctx.caches))
    d = _decompose(ctx, value.node, false)
    if d === nothing
        resize!(ctx.ops, marks[1])
        resize!(ctx.caches, marks[2])
        return translated === nothing ? nothing : Some(translated)
    end
    # An `@inbounds` block of the helper does not reach into the helpers it
    # calls.
    checked = inbounds && !isempty(ctx.stmts)
    checked && push!(out, Expr(:inbounds, false))
    append!(out, ctx.stmts)
    checked && push!(out, Expr(:inbounds, :pop))
    Some(d[1])
end

# --- the rule ----------------------------------------------------------------

# Decompose a helper's body, or the `begin … end` block of a `@kernel`
# statement: `statements`, then the value `result`. `statics` holds the values
# of a helper's static parameters. `nothing`, with no step left behind, when
# the body is outside the grammar or no array it makes can be reused. Without a
# helper `f`, the body's own type counts.
Base.@nospecializeinfer function _decompose_body!(
        ctx::_FusedDecomposition, statements, result, @nospecialize(f), types,
        @nospecialize(statics))
    S = f === nothing ? nothing : _static_type(f, types...)
    f === nothing || S isa Type && isconcretetype(S) || return nothing
    translated = _body_code(ctx, statements, result, statics)
    translated === nothing && return nothing
    code, env, value = translated
    f === nothing && (S = env[value])
    S isa Type && isconcretetype(S) || return nothing
    nested = ctx.guards !== nothing
    marks = (length(ctx.ops), length(ctx.caches))
    out = Any[]
    if !all(st -> _body_emit!(out, st, env, false), code) ||
       !nested && !_body_buffers!(out, ctx, marks[1], env, value)
        resize!(ctx.ops, marks[1])
        resize!(ctx.caches, marks[2])
        return nothing
    end
    append!(ctx.stmts, out)
    (value, S)
end

# A body's translation, the types of its names and the name of its result, or
# `nothing` for a body outside the grammar.
Base.@nospecializeinfer function _body_code(
        ctx::_FusedDecomposition, statements, result, @nospecialize(statics))
    guards = ctx.guards !== nothing ? copy(ctx.guards) : Tuple{Any,Any}[]
    scope, env = Dict{Symbol,Any}(), Dict{Symbol,Any}()
    for (name, value) in pairs(statics)
        scope[name] = value isa Type || isbits(value) && !(value isa Nothing) ? value : nothing
    end
    for (name, operand) in ctx.argmap
        T = get(ctx.argtypes, name, Any)
        _update_readable_type(T) || _comprehension_operand(T) || _kept_type(T) || _kept_list(T) ||
            return nothing
        scope[name] = operand
        operand isa Symbol && (env[operand] = T)
        _body_guard(T) && !any(g -> first(g) === operand, guards) && push!(guards, (operand, T))
    end
    b = _BodyLowering(ctx, guards)
    body = Expr(:block, statements..., result)
    code = Any[]
    # A formal the body assigns is a local that starts as the argument.
    for name in _body_assigned_anywhere!(Set{Symbol}(), body)
        haskey(ctx.argmap, name) || continue
        push!(code, Expr(:(=), gensym(name), scope[name]))
        scope[name] = last(code).args[1]
    end
    scope = _body_inner_scope(scope, body)
    bound = Set{Symbol}(keys(ctx.argmap))
    for st in statements
        name = Meta.isexpr(st, :(=), 2) ? st.args[1] : nothing
        if name isa Symbol && name in bound
            # `x = copy(x)` between loops: from here on `x` is another value, so
            # it gets a name of its own, and a store into the copy is not taken
            # for a store into what `x` was before.
            renamed = gensym(name)
            _body_assign!(code, b, renamed, st.args[2], scope) || return nothing
            scope = copy(scope)
            scope[name] = renamed
        else
            _body_statement!(code, b, st, scope) || return nothing
        end
        _body_assigned_anywhere!(bound, st)
    end
    value = gensym(:result)
    _body_assign!(code, b, value, result, scope) || return nothing
    _update_types_settled!(env, code) ? (code, env, value) : nothing
end

# Whether an input of type `T` can be, or hold, an earlier result. An array the
# body makes with `zeros`, `ones` or `copy` is checked against those only: a
# number holds no storage, and an array of integers is none of the arrays of
# `Float64` a buffer is reused as. (`copy` of another element type passes the
# copied array itself, as an update does.)
_body_guard(T) = !isbitstype(T) &&
    !(T <: Array && isbitstype(eltype(T)) && eltype(T) <: Integer)

# --- which steps keep a buffer -----------------------------------------------

# Give every step of the emitted body `out` that cannot reuse its buffer a
# fresh array instead (see the top of this file). Runs once, over the
# outermost body with every nested helper in place. `false` when no step keeps
# a buffer, or when the body writes into an input.
function _body_buffers!(out::Vector{Any}, ctx::_FusedDecomposition, before::Int, operands,
                        result::Symbol)
    length(ctx.ops) > before || return false
    emitted = Expr(:block, out...)
    steps = ctx.offset + length(ctx.ops)
    # The same code with each step's index and type in place of its call.
    code = _nonalloc_map_steps!(deepcopy(emitted), steps) do j, call
        slot = ctx.caches[j-ctx.offset]
        Expr(:body_step, j, _nonalloc_slot_value(eltype(slot)), call.args[4:end]...)
    end
    env = Dict{Symbol,Any}(name => T for (name, T) in operands)
    _update_types_settled!(env, Any[code]) || return false
    origins = Dict{Symbol,Set{Int}}()
    for name in _body_assigned_anywhere!(Set{Symbol}(), code)
        origins[name] = Set{Int}()
    end
    while _body_origins!(origins, code, env)
    end
    fresh = Set{Int}()
    _body_kept!(fresh, code, origins, env, ctx) || return false
    _body_entries_kept(code, origins, env) || return false
    reads = _BodyLiveness()
    _body_live!(Set{Symbol}(), reads, code, false)
    for (j, names) in reads.repeated
        any(name -> j in get(origins, name, ()), names) && push!(fresh, j)
    end
    _body_unguarded!(fresh, code, reads, origins, origins[result], env, ctx)
    delete!(fresh, _BODY_INPUT)
    length(fresh) < length(ctx.ops) - before || return false
    _nonalloc_map_steps!(emitted, steps) do j, call
        operands = call.args[4:end]
        if j in fresh
            ctx.caches[j-ctx.offset] = nothing
            return _plain_call(j, operands...)
        end
        # No input can be an array the helper never returned.
        j in origins[result] ||
            resize!(call.args, 3 + _body_step_operands(ctx.ops[j-ctx.offset], operands))
        call
    end
    true
end
# How many of a step's operands make its array; the rest are only checked for
# sharing memory with it.
_body_step_operands(::_FillForUpdate{F,N}, operands) where {F,N} = N
_body_step_operands(::_CopyForUpdate, operands) = 1
_body_step_operands(op, operands) = length(operands)


# Collect in `fresh` the steps without guards that could write over an array the
# body still reads: an input that may be the step's previous array, which only
# an array in `returned` can be, or, in a loop, that array itself. A broadcast
# (`_MaterializeStep`) and a comprehension (`_CollectStep`) may have such an
# operand, since they give the right values or a new array then, so for them
# only later reads count. Another operation, such as `v = A * v`, reads its
# operands while it writes.
function _body_unguarded!(fresh::Set{Int}, ex, reads, origins, returned::Set{Int}, env,
                          ctx::_FusedDecomposition)
    ex isa Expr || return fresh
    if ex.head === :body_step
        j, T = ex.args[1]::Int, ex.args[2]
        op = ctx.ops[j-ctx.offset]
        may_be_input(name) = j in returned &&
            _BODY_INPUT in get(origins, name, (_BODY_INPUT,)) &&
            _body_may_share(get(env, name, Any), T)
        if !(op isa Union{_FillForUpdate,_CopyForUpdate,_CollectEntriesStep})
            operands = op isa Union{_MaterializeStep,_CollectStep} ? Set{Symbol}() :
                _symbol_refs!(Set{Symbol}(), Expr(:tuple, ex.args[3:end]...))
            own(name) = haskey(reads.repeated, j) && j in get(origins, name, ())
            (any(may_be_input, reads.after[j]) ||
             any(name -> may_be_input(name) || own(name), operands)) && push!(fresh, j)
        end
    end
    foreach(a -> _body_unguarded!(fresh, a, reads, origins, returned, env, ctx), ex.args)
    fresh
end

# Whether a value of type `S` can be, or hold, an array of type `T`.
_body_may_share(S, T) = !(S isa Type) || !isbitstype(S) && !(S <: Type) &&
    !(S <: Array && isbitstype(eltype(S)) && T <: Array && isbitstype(eltype(T)) &&
      eltype(S) !== eltype(T))

# The storage a value may be, or share memory with: the steps whose buffers
# those are, and `_BODY_INPUT` for storage the body did not make. The rule reads
# every assignment without regard to order.
const _BODY_INPUT = 0
function _body_reached(ex, origins::Dict{Symbol,Set{Int}}, env)
    reached = Set{Int}()
    _body_reached!(reached, ex, origins, env)
    reached
end
function _body_reached!(reached::Set{Int}, ex, origins, env)
    if ex isa Expr
        if ex.head === :body_step
            push!(reached, ex.args[1]::Int)
            _nonalloc_holds_no_references(ex.args[2]) ||
                foreach(a -> _body_reached!(reached, a, origins, env), ex.args[3:end])
        elseif ex.head === :block
            isempty(ex.args) || _body_reached!(reached, last(ex.args), origins, env)
        elseif ex.head === :if || ex.head === :elseif
            foreach(a -> _body_reached!(reached, a, origins, env), ex.args[2:end])
        elseif ex.head === :(=)
            _body_reached!(reached, ex.args[2], origins, env)
        elseif !_update_bits_type(_update_expr_type(ex, env))
            foreach(a -> _body_reached!(reached, a, origins, env), ex.args)
        end
    elseif ex isa Symbol
        T = get(env, ex, Any)
        _update_bits_type(T) || union!(reached, get(origins, ex, (_BODY_INPUT,)))
    elseif !(ex isa LineNumberNode || ex isa QuoteNode)
        T = _update_expr_type(ex, env)
        T isa DataType && (isbitstype(T) || T <: Type) || push!(reached, _BODY_INPUT)
    end
    reached
end

# One pass over the assignments, a loop's variable included, which may be an
# array of the array of arrays it iterates. Whether any name gained an origin.
function _body_origins!(origins::Dict{Symbol,Set{Int}}, ex, env)
    ex isa Expr || return false
    changed = false
    name = ex.head === :(=) ? ex.args[1] : nothing
    if name isa Symbol
        held = origins[name]
        before = length(held)
        _update_bits_type(get(env, name, Any)) ||
            union!(held, _body_reached(ex.args[2], origins, env))
        changed = length(held) > before
    end
    for a in ex.args
        changed |= _body_origins!(origins, a, env)
    end
    changed
end

# Collect in `kept` the steps whose arrays a call may keep. `false` when the
# body stores into storage it did not make.
function _body_kept!(kept::Set{Int}, ex, origins, env, ctx::_FusedDecomposition)
    ex isa Expr || return true
    if ex.head in _BODY_STORES && Meta.isexpr(ex.args[1], :ref)
        _BODY_INPUT in _body_reached(ex.args[1].args[1], origins, env) && return false
    elseif ex.head === :call
        args = ex.args[2:end]
        reached = Set{Int}()
        foreach(a -> _body_reached!(reached, a, origins, env), args)
        any(!=(_BODY_INPUT), reached) &&
            _body_call_keeps(_body_callee(ex.args[1], env, ctx),
                             Any[_update_expr_type(a, env) for a in args]) &&
            union!(kept, reached)
    end
    all(a -> _body_kept!(kept, a, origins, env, ctx), ex.args)
end

# The function a call of the emitted code calls, as `Some`, or `nothing`.
function _body_callee(callee, env, ctx::_FusedDecomposition)
    if callee isa GlobalRef
        return isdefined(callee.mod, callee.name) && isconst(callee.mod, callee.name) ?
            Some(getglobal(callee.mod, callee.name)) : nothing
    elseif Meta.isexpr(callee, :call, 3) && callee.args[1] == GlobalRef(Core, :getglobal)
        return Some(getglobal(callee.args[2], callee.args[3].value))
    elseif callee isa Symbol
        f = _singleton_callable(get(env, callee, Any))
        return f === nothing ? nothing : Some(f)
    end
    # `NamedTuple{names}(values)`
    Meta.isexpr(callee, :curly) && callee.args[1] == GlobalRef(Core, :NamedTuple) &&
        return Some(NamedTuple)
    callee isa Union{Function,Type} ? Some(callee) : nothing
end

# Whether a call may keep an array it is passed, for a later call to read.
# Julia's own functions and this package's do not, except that a mutating one
# (`push!`) may put it into another argument. Any other function may, unless
# inference proves that it writes nothing outside its own result, or nothing
# outside arguments that cannot hold an array.
function _body_call_keeps(callee, types)
    callee === nothing && return true
    f = something(callee)
    if f === Base.Broadcast.broadcasted
        # The function runs on the elements, which are numbers, unless an
        # operand holds an array as one element (`Ref(x)`).
        all(T -> T isa DataType && (T <: Base.Broadcast.Broadcasted || T <: Number ||
                                    T <: AbstractArray && isbitstype(eltype(T))),
            types[2:end]) && return false
        return true
    end
    root = Base.moduleroot(f isa Union{Function,Type} ? parentmodule(f) : parentmodule(typeof(f)))
    if any(==(root), (Base, Core, @__MODULE__, LinearAlgebra, LogExpFunctions))
        mutating = f isa Function && endswith(String(nameof(f)), "!")
        return mutating && !all(_nonalloc_holds_no_references, types)
    end
    all(T -> T isa Type, types) || return true
    effects = try
        Base.infer_effects(f, Tuple{types...})
    catch
        return true
    end
    !(Core.Compiler.is_effect_free(effects) ||
      Core.Compiler.is_inaccessiblemem_or_argmemonly(effects) &&
      all(_nonalloc_holds_no_references, types))
end

# What `_body_live!` finds for each step.
struct _BodyLiveness
    after::Dict{Int,Set{Symbol}}
    repeated::Dict{Int,Set{Symbol}}
    # For each loop around the code walked, outermost first, the names read
    # after its `break` and after its `continue`.
    exits::Vector{NTuple{2,Set{Symbol}}}
end
_BodyLiveness() = _BodyLiveness(Dict{Int,Set{Symbol}}(), Dict{Int,Set{Symbol}}(), NTuple{2,Set{Symbol}}[])

# Which names are read after `ex`, given those read later (`live`), walked
# backwards in evaluation order: afterwards `live` holds the names read from
# `ex` on. `reads.after[j]` collects the names read after step `j` has written
# its buffer, and `reads.repeated[j]` the same for a step inside a loop, which
# has written it before.
function _body_live!(live::Set{Symbol}, reads::_BodyLiveness, ex, looped::Bool)
    ex isa Symbol && return push!(live, ex)
    ex isa Expr || return live
    if ex.head === :block
        foreach(a -> _body_live!(live, reads, a, looped), Iterators.reverse(ex.args))
    elseif ex.head === :(=) && ex.args[1] isa Symbol
        delete!(live, ex.args[1]::Symbol)
        _body_live!(live, reads, ex.args[2], looped)
    elseif ex.head === :local
        foreach(a -> a isa Symbol ? delete!(live, a) : _body_live!(live, reads, a, looped),
                Iterators.reverse(ex.args))
    elseif ex.head === :if || ex.head === :elseif || ex.head === :&& || ex.head === :||
        after = copy(live)
        length(ex.args) == 3 && empty!(live)
        for arm in ex.args[2:end]
            union!(live, _body_live!(copy(after), reads, arm, looped))
        end
        _body_live!(live, reads, ex.args[1], looped)
    elseif ex.head === :for || ex.head === :while
        head = ex.args[1]
        after = copy(live)
        ex.head === :while && _body_live!(live, reads, head, true)
        while true
            push!(reads.exits, (after, copy(live)))
            start = _body_live!(copy(live), reads, ex.args[2], true)
            pop!(reads.exits)
            if ex.head === :for
                delete!(start, head.args[1]::Symbol)
            else
                union!(start, after)
                _body_live!(start, reads, head, true)
            end
            issubset(start, live) && break
            union!(live, start)
        end
        ex.head === :for && _body_live!(live, reads, head.args[2], looped)
    elseif ex.head === :break || ex.head === :continue
        # Nothing after it in the block runs.
        broken, continued = last(reads.exits)
        empty!(live)
        union!(live, ex.head === :break ? broken : continued)
    elseif ex.head === :body_step
        j = ex.args[1]::Int
        union!(get!(Set{Symbol}, reads.after, j), live)
        looped && union!(get!(Set{Symbol}, reads.repeated, j), live)
        _body_live_operands!(live, reads, ex.args[3:end], looped)
    elseif !(ex.head in (:inbounds, :meta, :line, :boundscheck, :quote, :inert))
        _body_live_operands!(live, reads, ex.args, looped)
    end
    live
end

# Operands are all evaluated before they are used, so an array read by one is
# still in use while a step in another runs.
function _body_live_operands!(live::Set{Symbol}, reads::_BodyLiveness, operands, looped::Bool)
    foreach(a -> _symbol_refs!(live, a), operands)
    foreach(a -> _body_live!(live, reads, a, looped), Iterators.reverse(operands))
    foreach(a -> _symbol_refs!(live, a), operands)
    live
end

# --- arrays a body makes -----------------------------------------------------

# `zeros`, `ones` or `copy` in a body (`_decompose_body!`): the step of an
# update (`_FillForUpdate`, `_CopyForUpdate`), whose operands let the
# destination driver refuse a buffer that came back as an input.
function _decompose_body_array(ctx::_FusedDecomposition, f, args, types, T)
    ctx.guards === nothing && return nothing
    T isa DataType && isconcretetype(T) && T <: Array || return nothing
    if f === Base.copy && length(types) == 1 && only(types) === T && isbitstype(eltype(T)) &&
       which(copy, Tuple{T}) === which(copy, Tuple{Array})
        op, dims = _CopyForUpdate(), args
    elseif f === Base.zeros || f === Base.ones
        !isempty(types) && first(types) === Type{Float64} && ((args, types) = (args[2:end], types[2:end]))
        !isempty(types) && all(t -> t isa Type && t <: Integer, types) &&
            T === Array{Float64,length(types)} || return nothing
        op, dims = _FillForUpdate(f, Val(length(types))), args
    else
        return nothing
    end
    operands = Any[dims..., (g[1] for g in ctx.guards)...]
    _nonalloc_destination(ctx.cache_apply, op, T,
                          (types..., (g[2] for g in ctx.guards)...)) || return nothing
    (_emit_step!(ctx, op, T, operands...), T)
end
