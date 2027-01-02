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
#   makes with `zeros`, `ones`, `fill` or `copy` therefore passes all inputs that can
#   hold storage (`guards`) to the alias check of the destination driver, in
#   nested helpers as well; the check is dropped again for an array the helper
#   does not return (`_body_buffers!`). The step of another expression
#   (`2 .* x`) passes only what it reads, and may write over it. If the helper
#   may return its array, it keeps its buffer only if no input that could be
#   that array is read later (`_body_step_reads!`). In a loop, the helper then
#   returns a copy of the array, whose step has that check too, and the steps of
#   the loop keep their buffers (`_body_copied_result!`).
# - A step inside a loop runs again. It keeps its buffer only if no name that
#   holds the array of an earlier iteration at that point is read later
#   (`_body_live!`, `_body_flow!`).
# - A call may keep an array it is passed. Only calls known to keep nothing
#   (`_body_call_keeps`) may receive a buffer.
# A step that fails one of the last two makes a fresh array on every call, as
# the helper does. The others keep their buffers.

# What a body is lowered with: the enclosing decomposition, whose tables its
# steps join, the operands every array it makes is checked against, how often
# the body names each name, its arguments once more, and the names that only
# arms of a branch use, each for itself (`_body_arm_names`).
struct _BodyLowering
    ctx::_FusedDecomposition
    guards::Vector{Tuple{Any,Any}}
    names::_ProgramNameCounts
    arm_names::Set{Symbol}
end
function _BodyLowering(ctx::_FusedDecomposition, guards, body, arguments)
    names = _program_symbol_counts(body)
    foreach(name -> push!(names, name), arguments)
    _BodyLowering(ctx, guards, names, _body_arm_names(body))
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

# A loop, a `let` and a generator have scopes of their own.
const _BODY_SCOPES = (:for, :while, :let, :generator, :comprehension, :typed_comprehension,
                      :->, :function, :quote, :inert)

# What of a loop, a comprehension or a `let` runs in the scope around it: what it runs
# over, the condition of a `while`, and the value of the first name of a `let`. What the
# second loop of `for i in a, j in b` runs over is in the scope of the first one, and
# counts here too.
function _body_outer_parts(ex::Expr)
    ex.head === :while && return Any[ex.args[1]]
    (ex.head === :comprehension || ex.head === :typed_comprehension) && return ex.args
    if ex.head === :let
        bindings = _body_let_bindings(ex)
        return isempty(bindings) || !Meta.isexpr(first(bindings), :(=), 2) ? Any[] : Any[first(bindings).args[2]]
    end
    specs = ex.head === :generator ? ex.args[2:end] : ex.head === :for ? ex.args[1:1] : Any[]
    parts = Any[]
    while !isempty(specs)
        spec = popfirst!(specs)
        Meta.isexpr(spec, :(=), 2) ? push!(parts, spec.args[2]) :
            Meta.isexpr(spec, :filter) ? append!(specs, spec.args[2:end]) :
            Meta.isexpr(spec, :block) && append!(specs, spec.args)
    end
    parts
end

# The names `ex` assigns in the scope it is in.
function _body_assigned!(names::Vector{Symbol}, ex)
    ex isa Expr || return names
    if ex.head in _BODY_SCOPES
        foreach(a -> _body_assigned!(names, a), _body_outer_parts(ex))
        return names
    end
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

# The names `ex` assigns at any depth, without the variables that its loops, comprehensions
# and `let`s bind.
function _body_set_names!(names::Set{Symbol}, ex)
    ex isa Expr || return names
    (ex.head === :quote || ex.head === :inert) && return names
    if ex.head === :for || ex.head === :generator
        foreach(a -> _body_set_names!(names, a), _body_outer_parts(ex))
        return _body_set_names!(names, ex.args[ex.head === :for ? 2 : 1])
    elseif ex.head === :let
        foreach(a -> Meta.isexpr(a, :(=), 2) && _body_set_names!(names, a.args[2]), _body_let_bindings(ex))
        return _body_set_names!(names, ex.args[2])
    elseif ex.head === :tuple
        foreach(a -> _body_set_names!(names, Meta.isexpr(a, :(=), 2) ? a.args[2] : a), ex.args)
        return names
    end
    ex.head in _BODY_STORES && length(ex.args) == 2 && _lhs_names!(names, ex.args[1])
    foreach(a -> _body_set_names!(names, a), ex.args)
    names
end

# The names `ex` mentions, but for the variables of its comprehensions and `let`s.
function _body_free_names!(names::Set{Symbol}, ex)
    ex isa Symbol && push!(names, ex)
    ex isa Expr || return names
    if ex.head === :generator
        inner, variables = _body_free_names!(Set{Symbol}(), ex.args[1]), Set{Symbol}()
        for spec in ex.args[2:end]
            filtered = Meta.isexpr(spec, :filter)
            filtered && _body_free_names!(inner, spec.args[1])
            foreach(s -> Meta.isexpr(s, :(=), 2) && _lhs_names!(variables, s.args[1]), filtered ? spec.args[2:end] : (spec,))
        end
        union!(names, setdiff!(inner, variables))
        foreach(a -> _body_free_names!(names, a), _body_outer_parts(ex))
        return names
    elseif ex.head === :let
        inner = _body_free_names!(Set{Symbol}(), ex.args[2])
        for binding in Iterators.reverse(_body_let_bindings(ex))
            set = Meta.isexpr(binding, :(=), 2)
            setdiff!(inner, _lhs_names!(Set{Symbol}(), set ? binding.args[1] : binding))
            set && _body_free_names!(inner, binding.args[2])
        end
        return union!(names, inner)
    end
    foreach(a -> _body_free_names!(names, a), ex.args)
    names
end

# Whether the first of `lines` with the name `name` sets it, and does not read it.
function _body_sets_first(lines, name::Symbol)
    k = findfirst(st -> _kernel_mentions(st, name), lines)
    k !== nothing && _symbol_in(name, _body_line_names(lines[k])) && !_kernel_mentions(lines[k].args[2], name)
end
# The names that the statement `a = value` or `a, b = value` sets.
function _body_line_names(st)
    Meta.isexpr(st, :(=), 2) || return Symbol[]
    target = st.args[1]
    target isa Symbol ? Symbol[target] :
        Meta.isexpr(target, :tuple) && all(a -> a isa Symbol, target.args) ? Symbol[target.args...] : Symbol[]
end

# The names that only arms of branches mention, where each arm first sets the name in a
# statement of its own: no other code reads what such an arm sets.
function _body_arm_names(body)
    others = Set{Symbol}()
    _body_outside_arms!(others, body, Symbol[])
    setdiff!(_body_set_names!(Set{Symbol}(), body), others)
end
function _body_outside_arms!(names::Set{Symbol}, ex, own::Vector{Symbol})
    ex isa Symbol && !_symbol_in(ex, own) && push!(names, ex)
    ex isa Expr && ex.head !== :quote && ex.head !== :inert || return
    branch = ex.head === :if || ex.head === :elseif
    for (i, a) in enumerate(ex.args)
        _body_outside_arms!(names, a, branch && i > 1 ? [own; _body_arm_own(a)] : own)
    end
end
function _body_arm_own(arm)
    lines = _nonalloc_straight_line(arm)
    lines === nothing && return Symbol[]
    lines = Any[lines[1]..., lines[2]]
    own, deeper = Symbol[], Set{Symbol}()
    for st in lines
        names = _body_line_names(st)
        append!(own, names)
        _body_set_names!(deeper, isempty(names) ? st : st.args[2])
    end
    filter(name -> !(name in deeper) && _body_sets_first(lines, name), unique(own))
end

# The names `ex` declares `local` in the scope it is in.
function _body_declared!(names::Set{Symbol}, ex)
    ex isa Expr || return names
    ex.head in _BODY_SCOPES && return names
    if ex.head === :local
        foreach(a -> _lhs_names!(names, Meta.isexpr(a, :(=), 2) ? a.args[1] : a), ex.args)
    end
    foreach(a -> _body_declared!(names, a), ex.args)
    names
end

# What a `let` binds before its body runs.
_body_let_bindings(ex::Expr) = Meta.isexpr(ex.args[1], :block) ?
    filter(a -> !(a isa LineNumberNode), ex.args[1].args) : Any[ex.args[1]]

# The scope of a body, with the names that are its own: those it declares
# `local`, and those it assigns that no enclosing scope has. In a loop they are
# new in every iteration, as in Julia.
function _body_inner_scope(scope::Dict{Symbol,Any}, body)
    inner, own = copy(scope), _body_declared!(Set{Symbol}(), body)
    for name in _body_assigned!(Symbol[], body)
        haskey(scope, name) || push!(own, name)
    end
    for name in own
        inner[name] = gensym(name)
    end
    inner, own
end

# --- translation -------------------------------------------------------------

# Translate the statements of a body in order. `own` are the names of its scope
# that no enclosing scope has, and `bound` those that have a value already. An
# own name that a statement of the body itself assigns again is another value
# from there on, so it gets a name of its own: it may have another type, and a
# store into it is not taken for a store into what the name was before.
function _body_statements!(out::Vector{Any}, b::_BodyLowering, statements, scope::Dict{Symbol,Any},
                           own::Set{Symbol}, bound::Set{Symbol})
    for st in statements
        assigned = Meta.isexpr(st, :local, 1) ? only(st.args) : st
        name = Meta.isexpr(assigned, :(=), 2) ? assigned.args[1] : nothing
        if name isa Symbol && name in own && name in bound
            renamed = gensym(name)
            _body_assign!(out, b, renamed, assigned.args[2], scope) || return nothing
            scope = copy(scope)
            scope[name] = renamed
        else
            _body_statement!(out, b, st, scope) || return nothing
        end
        _body_assigned_anywhere!(bound, st)
    end
    scope
end
function _body_loop_statements!(out::Vector{Any}, b::_BodyLowering, body, outer::Dict{Symbol,Any})
    if Meta.isexpr(body, :body_copied, 2)
        names, body = body.args
        outer = copy(outer)
        for name in names
            own = gensym(name)
            push!(out, Expr(:(=), own, outer[name]))
            outer[name] = own
        end
    end
    scope, own = _body_inner_scope(outer, body)
    statements = Meta.isexpr(body, :block) ? body.args : Any[body]
    _body_statements!(out, b, statements, scope, own, Set{Symbol}()) !== nothing
end

# `Expr(:inbounds, true)` and `Expr(:inbounds, :pop)` around statements are what
# `@inbounds` leaves in its place, as generated source writes them. The source with the
# macro's call again, which Julia reads the same way and which the grammar takes. Marks
# that do not close in their own block stay, and leave the body to its plain call.
function _body_inbounds_calls(ex)
    _body_has_marks(ex) || return ex
    _body_inbounds_calls(ex, _program_symbol_counts(ex))
end
_body_has_marks(ex) = ex isa Expr && ex.head !== :quote && ex.head !== :inert &&
    (ex.head === :inbounds || any(_body_has_marks, ex.args))
_body_inbounds_calls(ex, counts) = ex
function _body_inbounds_calls(ex::Expr, counts)
    _body_has_marks(ex) && ex.head !== :inbounds || return ex
    args = Any[_body_inbounds_calls(a, counts) for a in ex.args]
    ex.head === :block || return Expr(ex.head, args...)
    # `closed` holds the statements of the last pair of marks that this block closes.
    out, open, closed = Any[], Int[], nothing
    for a in args
        if Meta.isexpr(a, :inbounds, 1) && only(a.args) !== :pop
            push!(open, length(out) + 1)
        elseif Meta.isexpr(a, :inbounds, 1) && !isempty(open)
            first_mark = pop!(open)
            if only(out[first_mark].args) === true
                closed = Expr(:block, @view(out[first_mark+1:end])...)
                resize!(out, first_mark - 1)
                a = _body_inbounds_call(closed)
            end
        end
        push!(out, a)
    end
    # `@inbounds value` leaves `local x = value` between the marks and then `x`. Only the
    # pair closed in this very block counts, not another macro's call or a nested pair.
    lines = filter(a -> !(a isa LineNumberNode), out)
    if closed !== nothing && length(lines) == 2 && lines[2] isa Symbol && counts[lines[2]] == 2 &&
       Meta.isexpr(lines[1], :macrocall, 3) && lines[1].args[3] === closed
        marked = filter(a -> !(a isa LineNumberNode), closed.args)
        if length(marked) == 1 && Meta.isexpr(marked[1], :local, 1) &&
           Meta.isexpr(marked[1].args[1], :(=), 2) && marked[1].args[1].args[1] === lines[2]
            return _body_inbounds_call(marked[1].args[1].args[2])
        end
    end
    Expr(:block, out...)
end
_body_inbounds_call(ex) =
    Expr(:macrocall, GlobalRef(Base, Symbol("@inbounds")), LineNumberNode(0), ex)

# The variables of a loop, `i` or `(i, x)`, each new in every iteration, or
# `nothing` for anything else in their place.
function _body_loop_variables!(scope::Dict{Symbol,Any}, variable)
    if variable isa Symbol
        scope[variable] = gensym(variable)
    else
        Meta.isexpr(variable, :tuple) || return nothing
        all(v -> _body_loop_variables!(scope, v) !== nothing, variable.args) || return nothing
    end
    scope
end
# `(i, x) = entry`: every variable reads its field of the tuple `entry`.
function _body_loop_fields!(out::Vector{Any}, entry::Symbol, variables, scope::Dict{Symbol,Any})
    for (k, variable) in pairs(variables)
        variable === :_ && continue
        name = variable isa Symbol ? scope[variable] : gensym(:entry)
        push!(out, Expr(:(=), name, Expr(:call, GlobalRef(Core, :getfield), entry, k)))
        variable isa Symbol || _body_loop_fields!(out, name, variable.args, scope)
    end
end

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
    elseif st.head === :loopinfo
        # What `@simd` leaves in its loop for the compiler: the passes may run several at
        # a time and add up in any order. It names no variable and reads nothing. The promise
        # of `@simd ivdep`, that no pass reads or writes the memory of another, is left out:
        # an array that is new in every pass of the source is one reused buffer here.
        push!(out, Expr(:loopinfo, (a === Symbol("julia.ivdep") ? nothing : a for a in st.args)...))
        return true
    elseif st.head === :local
        # Its scope has the name already (`_body_inner_scope`).
        return all(st.args) do a
            a isa Symbol || Meta.isexpr(a, :(=), 2) && _body_statement!(out, b, a, scope)
        end
    elseif st.head === :let && length(st.args) == 2
        return _body_let!(out, b, nothing, st, scope)
    elseif st.head in _BODY_STORES && length(st.args) == 2
        lhs, rhs = st.args
        if lhs isa Symbol
            st.head === :(=) || (rhs = Expr(:call, _body_operator(st.head), lhs, rhs))
            name = _symbol_get(scope, lhs, nothing)
            return name !== nothing && _body_assign!(out, b, name, rhs, scope)
        elseif st.head === :(=) && Meta.isexpr(lhs, :tuple)
            return _body_destructure!(out, b, lhs.args, rhs, scope)
        end
        return _body_store!(out, b, st.head, lhs, rhs, scope)
    elseif _write_dotted(st.head) && length(st.args) == 2
        return _body_dotted_store!(out, b, st.head, st.args[1], st.args[2], scope)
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
            all(s -> Meta.isexpr(s, :(=), 2), specs) || return false
            # Every pass starts with the variables of both, whatever the pass
            # before assigned to them.
            variables = Set{Symbol}()
            foreach(s -> _lhs_names!(variables, s.args[1]), specs[1:end-1])
            delete!(variables, :_)
            copied = filter(in(variables), _body_assigned_anywhere!(Set{Symbol}(), body))
            isempty(copied) || (body = Expr(:body_copied, collect(Symbol, copied), body))
            nest = foldr((s, inner) -> Expr(:for, s, inner), specs; init = body)
            return _body_statement!(out, b, nest, scope)
        end
        Meta.isexpr(spec, :(=), 2) || return false
        variable = spec.args[1]
        outer = _body_loop_variables!(copy(scope), variable)
        outer === nothing && return false
        range = _body_operand!(out, b, spec.args[2], scope)
        range === nothing && return false
        statements = Any[]
        index = variable isa Symbol ? outer[variable] : gensym(:entry)
        variable isa Symbol || _body_loop_fields!(statements, index, variable.args, outer)
        _body_loop_statements!(statements, b, body, outer) || return false
        push!(out, Expr(:for, Expr(:(=), index, range), Expr(:block, statements...)))
        return true
    elseif Meta.isexpr(st, :while, 2)
        condition = _body_value(b, st.args[1], scope)
        statements = Any[]
        _body_loop_statements!(statements, b, st.args[2], scope) || return false
        push!(out, Expr(:while, condition, Expr(:block, statements...)))
        return true
    elseif st.head === :macrocall && length(st.args) == 3 &&
           _update_inbounds_macro(b.ctx.mod, st.args[1])
        statements = Any[]
        _body_statement!(statements, b, st.args[3], scope) || return false
        push!(out, Expr(:body_inbounds, statements...))
        return true
    elseif st.head === :call
        return _body_assign!(out, b, gensym(:statement), st, scope)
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
    condition = _body_operand!(out, b, lines[2], scope)
    condition === nothing && return false
    branch = Expr(:if, condition)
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
    elseif _body_operation(rhs)
        return _body_operation!(out, b, name, rhs, scope)
    end
    if Meta.isexpr(rhs, :let, 2)
        value = _body_value(b, rhs, scope)
        # As a conditional: a block of plain scalar math stays the expression it is.
        value.args[1] === nothing || !isempty(value.args[2].calls) ||
            return (push!(out, Expr(:(=), name, value)); true)
        return _body_let!(out, b, name, rhs, scope)
    end
    value = _body_operand!(out, b, rhs, scope)
    value === nothing && return false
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
    all(name -> name isa Symbol && (name === :_ || _symbol_haskey(scope, name)), names) || return false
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
    indices = _kernel_ref_indices(lhs.args[1], lhs.args[2:end])
    if _body_has_inline(rhs)
        if head !== :(=)
            # `x[i] += v` reads `i` and `x[i]` before it computes `v`. `x[i] = v` computes `v` first.
            scope = copy(scope)
            indices = _body_hold_indices!(out, b, indices, scope)
            indices === nothing && return false
            lhs = Expr(:ref, lhs.args[1], indices...)
            return _body_store!(out, b, :(=), lhs, Expr(:call, _body_operator(head), lhs, rhs), scope)
        end
        value = gensym(:value)
        _body_assign!(out, b, value, rhs, scope) || return false
        scope = copy(scope)
        scope[value] = value
        rhs = value
    end
    push!(out, Expr(head, Expr(:ref, array, (_body_value(b, i, scope) for i in indices)...),
                    _body_value(b, rhs, scope)))
    true
end

# `x .= value`, `x[:, k] .= value` or `x .+= value`. As in Julia, the last is
# `x .= x .+ value`, with a view of the entries on both sides where `x` has an index.
function _body_dotted_store!(out::Vector{Any}, b::_BodyLowering, head::Symbol, lhs, rhs,
                             scope::Dict{Symbol,Any})
    indexed = Meta.isexpr(lhs, :ref) && length(lhs.args) >= 2
    named = indexed ? lhs.args[1] : lhs
    array = named isa Symbol ? _symbol_get(scope, named, nothing) : nothing
    array isa Symbol || return false
    indices = indexed ? _kernel_ref_indices(named, lhs.args[2:end]) : ()
    if indexed && _body_has_inline(rhs)
        # Julia reads the indices before `v`, and for `x[i] .+= v` a copy of the entries.
        head !== :.= && _may_store(rhs, b.ctx.mod, (;), _StoreMemo()) && return false
        scope = copy(scope)
        indices = _body_hold_indices!(out, b, indices, scope)
        indices === nothing && return false
    end
    head === :.= || (rhs = Expr(:call, Symbol(chop(String(head))),
        indexed ? Expr(:call, GlobalRef(Base, :view), named, indices...) : named, rhs))
    value = _body_operand!(out, b, rhs, scope)
    value === nothing && return false
    push!(out, Expr(:.=, indexed ? Expr(:ref, array, (_body_value(b, i, scope) for i in indices)...) :
                         array, value))
    true
end

# The indices of a store with names for what they read of an array, or `nothing`: a later
# statement may write there. The names in them are not assigned again (`_body_rebinds`).
function _body_hold_indices!(out::Vector{Any}, b::_BodyLowering, indices, scope::Dict{Symbol,Any})
    held = Any[]
    for index in indices
        value = _body_hold_index!(out, b, index, scope)
        value === nothing && return nothing
        push!(held, something(value))
    end
    held
end
function _body_hold_index!(out::Vector{Any}, b::_BodyLowering, ex, scope::Dict{Symbol,Any})
    ex isa Expr || return Some(ex)
    Meta.isexpr(ex, :call) && ex.args[1] isa Symbol && _symbol_in(ex.args[1], (:(:), :+, :-, :*)) ||
        return _body_taken!(out, b, ex, scope)
    args = _body_hold_indices!(out, b, @view(ex.args[2:end]), scope)
    args === nothing ? nothing : Some(Expr(:call, ex.args[1], args...))
end

# --- blocks and calls that run in place ----------------------------------------

# The statements of `let a = x; …; value end`, with a name of its own for each name
# it binds or makes: `name = value` at its end, or no value where `name` is `nothing`.
# What it assigns of the scope around it, it assigns there, as in Julia.
function _body_let!(out::Vector{Any}, b::_BodyLowering, name, ex::Expr, scope::Dict{Symbol,Any})
    inner, formals = scope, Set{Symbol}()
    for (k, binding) in enumerate(_body_let_bindings(ex))
        if Meta.isexpr(binding, :(=), 2)
            binding, value = binding.args
            binding isa Symbol || return false
            # What a later value sets belongs to the `let` from there on, unless a scope
            # around it has the name. What the first one sets does not (`_body_outer_parts`).
            set = k == 1 ? Symbol[] : filter(name -> !haskey(inner, name), _body_assigned!(Symbol[], value))
            isempty(set) || (inner = copy(inner))
            foreach(name -> inner[name] = gensym(name), set)
            own = gensym(binding)
            _body_assign!(out, b, own, value, inner) || return false
            push!(formals, binding)
        else
            binding isa Symbol || return false
            own = gensym(binding)
        end
        # The value before it was read by the names so far.
        inner = copy(inner)
        inner[binding] = own
    end
    body = ex.args[2]
    if name === nothing
        statements = Meta.isexpr(body, :block) ? body.args : Any[body]
        return _body_own_statements!(out, b, body, statements, inner, formals) !== nothing
    end
    lines = _nonalloc_straight_line(body)
    lines === nothing && return false
    inner = _body_own_statements!(out, b, body, lines[1], inner, formals)
    inner !== nothing && _body_assign!(out, b, name, lines[2], inner)
end

# Translate `statements` of `body`, whose own scope starts with the names `formals`
# bound. The scope at their end, or `nothing`. A name declared with a type
# (`local x::Float64`) converts what it is assigned.
function _body_own_statements!(out::Vector{Any}, b::_BodyLowering, body, statements,
                               scope::Dict{Symbol,Any}, formals::Set{Symbol})
    declared = _body_declared!(Set{Symbol}(), body)
    isdisjoint(declared, formals) || return nothing
    types = Dict{Symbol,Any}()
    for st in statements, a in (Meta.isexpr(st, :local) ? st.args : ())
        Meta.isexpr(a, :(::), 2) && a.args[1] isa Symbol && a.args[2] isa Type &&
            (types[a.args[1]] = a.args[2])
    end
    scope, own = _body_inner_scope(scope, body)
    if !isempty(types)
        # Only names that direct statements assign, each to one value: what the
        # recipes of a kernel called here are.
        body = Expr(:block, statements...)
        assigned = _body_assigned_anywhere!(Set{Symbol}(), Expr(:block,
            (st for st in statements if !(Meta.isexpr(st, :(=), 2)))...))
        isdisjoint(keys(types), assigned) || return nothing
        statements = Any[]
        for st in body.args
            Meta.isexpr(st, :local) && (st = Expr(:local, (Meta.isexpr(a, :(::), 2) ?
                a.args[1] : a for a in st.args)...))
            push!(statements, st)
            Meta.isexpr(st, :(=), 2) || continue
            names = filter(n -> haskey(types, n), collect(_lhs_names!(Set{Symbol}(), st.args[1])))
            for n in names
                push!(statements, Expr(:(=), n, Expr(:call, GlobalRef(Base, :convert), types[n], n)))
            end
        end
    end
    _body_statements!(out, b, statements, scope, union!(own, formals), copy(formals))
end

# Whether `ex` calls an operation of a kernel by its value, as the recipes of a
# kernel called in a loop or a branch stand in the source around the call.
_body_operation(ex) = Meta.isexpr(ex, :call) && ex.args[1] isa QuoteNode &&
    ex.args[1].value isa _KernelSourceOp

# `name = operation(arguments…)`: the statements of the operation's own source, over
# its arguments, with the names of the module it was written in.
function _body_operation!(out::Vector{Any}, b::_BodyLowering, name, ex::Expr, scope::Dict{Symbol,Any})
    records = _operation_records(ex.args[1].value, length(ex.args) - 1)
    isempty(records) && return false
    given, source, mod, captures = only(records)
    # As Symbols: a lookup of an untyped name is code that another package's `==` or
    # `isequal` with a Symbol discards (construction_iteration.jl).
    parameters = _vector(p -> p::Symbol, Symbol, given)
    allunique(parameters) || return false
    inner = Dict{Symbol,Any}()
    for (key, value) in pairs(captures)
        inner[key] = value isa Type || isbits(value) && !(value isa Nothing) ? value : nothing
    end
    formals = Set{Symbol}(parameters)
    assigned = _body_assigned_anywhere!(Set{Symbol}(), source)
    for (parameter, argument) in zip(parameters, @view ex.args[2:end])
        operand = argument isa Symbol ? _symbol_get(scope, argument, nothing) : argument
        operand === nothing && return false
        if operand isa Expr || parameter in assigned
            own = gensym(parameter)
            _body_assign!(out, b, own, argument, scope) || return false
            operand = own
        end
        inner[parameter] = operand
    end
    ctx = b.ctx
    source = _body_inbounds_calls(source)
    own = _BodyLowering(_FusedDecomposition(mod, ctx.argmap, ctx.argtypes, ctx.stmts, ctx.ops,
        ctx.caches, ctx.offset, ctx.cache_apply, ctx.guards, ctx.active), b.guards, source, parameters)
    lines = _nonalloc_straight_line(source)
    lines === nothing && return false
    called = Any[]
    inner = _body_own_statements!(called, own, source, lines[1], inner, formals)
    inner !== nothing && _body_assign!(called, own, name, lines[2], inner) || return false
    push!(out, Expr(:body_called, called...))
    true
end

# The value of `ex` (`_body_value`), after the statements of the blocks and operations
# in it, or `nothing`.
function _body_operand!(out::Vector{Any}, b::_BodyLowering, ex, scope::Dict{Symbol,Any})
    value = _body_value(b, ex, scope)
    _body_has_inline(ex) && (value.args[1] === nothing || !isempty(value.args[2].calls)) ||
        return value
    taken = copy(scope)
    ex = _body_take_inline!(out, b, ex, taken)
    ex === nothing ? nothing : _body_value(b, something(ex), taken)
end

# Whether `ex` has a `let` or an operation (`_body_operation`) in a place that
# `_body_take_inline!` reaches.
_body_has_inline(ex) = ex isa Expr && (ex.head === :let || _body_operation(ex) ||
    (ex.head in _BODY_STRICT ? any(_body_has_inline, ex.args) :
     ex.head === :ref && _body_has_inline(ex.args[1])))
const _BODY_STRICT = (:call, :., :tuple, :vect, :..., Symbol("'"))

# `ex` with a name in the place of each `let` and operation in it, whose statements
# go to `out`. Julia evaluates operands from left to right, so one before a `let` gets
# a name too, unless the `let` cannot change its value. `nothing` where the order
# would differ.
function _body_take_inline!(out::Vector{Any}, b::_BodyLowering, ex, scope::Dict{Symbol,Any})
    _body_has_inline(ex) || return Some(ex)
    if ex.head === :let || _body_operation(ex)
        _body_rebinds(ex, scope, Set{Symbol}()) && return nothing
        return _body_taken!(out, b, ex, scope)
    end
    args = copy(ex.args)
    last_inline = ex.head === :ref ? 1 : findlast(_body_has_inline, args)::Int
    for k in 1:last_inline
        # A callee is a constant.
        k == 1 && ex.head in (:call, :.) && (_body_has_inline(args[k]) ? (return nothing) : continue)
        taken = (_body_has_inline(args[k]) ? _body_take_inline! : _body_hold!)(out, b, args[k], scope)
        taken === nothing && return nothing
        args[k] = something(taken)
    end
    Some(Expr(ex.head, args...))
end
function _body_taken!(out::Vector{Any}, b::_BodyLowering, ex, scope::Dict{Symbol,Any})
    name = gensym(:taken)
    _body_assign!(out, b, name, ex, scope) || return nothing
    scope[name] = name
    Some(name)
end
# An operand whose value is fixed here, before the statements of a later one. Julia
# reads the arrays of a dotted call when it runs the loop, after its operands. A method for
# `Expr`: compared as a value of any type, its head is code that other packages discard.
_body_hold!(out::Vector{Any}, b::_BodyLowering, ex, scope::Dict{Symbol,Any}) = Some(ex)
function _body_hold!(out::Vector{Any}, b::_BodyLowering, ex::Expr, scope::Dict{Symbol,Any})
    ex.head === :quote && return Some(ex)
    dotted = ex.head === :. && Meta.isexpr(ex.args[2], :tuple) ||
        ex.head === :call && ex.args[1] isa Symbol && _nonalloc_undotted(ex.args[1]) !== nothing
    dotted || ex.head in (:tuple, :...) || return ex.head in (:parameters, :kw) ? Some(ex) :
        _body_taken!(out, b, ex, scope)
    args = copy(ex.args)
    for k in (dotted ? 2 : 1):length(args)
        held = _body_hold!(out, b, args[k], scope)
        held === nothing && return nothing
        args[k] = something(held)
    end
    Some(Expr(ex.head, args...))
end

# Whether `ex` assigns a name of the scope around it, which an operand before it may
# have read. `hidden` are the names that `ex` has bound itself.
function _body_rebinds(ex, scope::Dict{Symbol,Any}, hidden::Set{Symbol})
    ex isa Expr && !(ex.head in (:quote, :inert)) || return false
    if ex.head === :let
        # Each value of the header is computed before its name is bound.
        hidden = copy(hidden)
        for binding in _body_let_bindings(ex)
            Meta.isexpr(binding, :(=), 2) && _body_rebinds(binding.args[2], scope, hidden) && return true
            _lhs_names!(hidden, Meta.isexpr(binding, :(=), 2) ? binding.args[1] : binding)
        end
        return _body_rebinds(ex.args[2], scope, _body_declared!(hidden, ex.args[2]))
    elseif ex.head in _BODY_STORES && length(ex.args) == 2
        any(n -> haskey(scope, n) && !(n in hidden), _lhs_names!(Set{Symbol}(), ex.args[1])) &&
            return true
    end
    any(a -> _body_rebinds(a, scope, hidden), ex.args)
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
    d === nothing && return Any
    # A call that never returns gives the name no value, so the name has the type
    # that the other arm of the branch gives it.
    d[2] === Any && _nonalloc_throws(ctx, value.node) ? Union{} : d[2]
end

# The decomposition of one expression, over the names it reads. With
# `active === nothing` it only finds a type: no helper is decomposed, and its
# steps join no table. What the expression sets, in an arm of a branch, stays
# inside it (`_decompose_branch`): `nothing` if other code may read it.
function _body_context(value::_BodyValue, env, active)
    outer = value.lowering.ctx
    argmap, argtypes = Dict{Symbol,Any}(), Dict{Symbol,Any}()
    own = _body_set_names!(Set{Symbol}(), value.node)
    if !isempty(own)
        names = _program_symbol_counts(value.node)
        filter!(name -> names[name] == value.lowering.names[name] || name in value.lowering.arm_names, own)
        all(in(own), _body_assigned!(Symbol[], value.node)) || return nothing
    end
    for name in _body_free_names!(Set{Symbol}(), value.node)
        if name in own
            argmap[name], argtypes[name] = nothing, Any
            continue
        end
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
    elseif ex.head === :body_called
        # An `@inbounds` around the call of a kernel does not reach into the kernel.
        inbounds && push!(out, Expr(:inbounds, false))
        all(a -> _body_emit!(out, a, env, false), ex.args) || return false
        inbounds && push!(out, Expr(:inbounds, :pop))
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
    elseif ex.head === :break || ex.head === :continue || ex.head === :loopinfo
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
    ex.head === :.= && return _body_emit_dotted!(out, ex.args[1], ex.args[2], env, inbounds)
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

# `x .= value` runs the broadcast into `x` itself, as Julia does: it makes no array
# for the value. An array of numbers alone, whose entries hold no other array.
function _body_emit_dotted!(out::Vector{Any}, lhs, rhs::Expr, env, inbounds::Bool)
    A = _symbol_get(env, Meta.isexpr(lhs, :ref) ? lhs.args[1] : lhs, Any)
    A isa DataType && A <: StridedArray && isbitstype(eltype(A)) || return false
    if Meta.isexpr(lhs, :ref)
        indices = Any[]
        for i in lhs.args[2:end]
            I = _update_expr_type(i, env)
            I <: Integer || I === Colon || I isa DataType && I <: AbstractUnitRange{Int} || return false
            index = _body_emit_value!(out, i, env, inbounds)
            index === nothing && return false
            push!(indices, something(index))
        end
        lhs = Expr(:ref, lhs.args[1], indices...)
    end
    value = _body_emit_value!(out, rhs, env, inbounds, true)
    value === nothing && return false
    push!(out, Expr(:.=, lhs, something(value)))
    true
end

_body_block_value(T) = T isa DataType && T <: StridedArray && isbitstype(eltype(T))

# The expression of a value, as `Some`, after the statements it needs: the
# update grammar's translation for a number computed from numbers, and
# otherwise what the expression grammar makes of it. An expression outside
# that grammar keeps its plain translation, whose arrays are fresh. `lazy` leaves a
# dotted call to the store that reads it (`_body_emit_dotted!`).
function _body_emit_value!(out::Vector{Any}, ex::Expr, env, inbounds::Bool, lazy::Bool = false)
    translated, value = ex.args
    translated isa Symbol && return Some(translated)
    translated !== nothing && _update_bits_type(_update_expr_type(ex, env)) &&
        _update_calls_bits(value.calls, env) && return Some(translated)
    outer = value.lowering.ctx
    ctx = _body_context(value, env, outer.active)
    ctx === nothing && return nothing
    marks = (length(ctx.ops), length(ctx.caches))
    d = _decompose(ctx, value.node, lazy)
    if d === nothing
        resize!(ctx.ops, marks[1])
        resize!(ctx.caches, marks[2])
        return translated === nothing ? nothing : Some(translated)
    end
    # An `@inbounds` block of the helper does not reach into the helpers it
    # calls, whose value may itself be a read (`pick(rows, k) = rows[k]`, or a view).
    result = d[1]
    read = inbounds && _body_calls_helper(value) && _body_reads_entry(result, env, ctx)
    checked = inbounds && (read || !isempty(ctx.stmts))
    checked && push!(out, Expr(:inbounds, false))
    append!(out, ctx.stmts)
    if read
        result = gensym(:checked)
        push!(out, Expr(:(=), result, d[1]))
    end
    checked && push!(out, Expr(:inbounds, :pop))
    Some(result)
end

# Whether an expression may read an array at an index, whose check an `@inbounds`
# around it would switch off: an index, or a call with an array other than those that
# read the whole of it or only its size.
const _BODY_WHOLE_READS = Any[sum, prod, maximum, minimum, any, all, length, size, axes,
    eachindex, isempty, ndims, eltype, typeof, tuple, getfield, getproperty]
function _body_reads_entry(ex, env, ctx)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return false
    ex.head === :ref && return true
    if ex.head === :call
        callee = _body_callee(first(ex.args), env, ctx)
        callee !== nothing && _identical_in(something(callee), _BODY_WHOLE_READS) ||
            all(a -> _update_bits_type(_update_expr_type(a, env)), @view ex.args[2:end]) || return true
    end
    any(a -> _body_reads_entry(a, env, ctx), ex.args)
end

# The modules whose functions neither keep nor write an array they are passed, except
# those named with `!`.
_body_known_module(f) = _module_root(_parentmodule(f isa Union{Function,Type} ? f : typeof(f))) in
    (Base, Core, @__MODULE__, LinearAlgebra, LogExpFunctions)

# Whether an expression calls a function that may be a helper, whose body is then
# part of its translation.
function _body_calls_helper(value::_BodyValue, ex = value.node)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return false
    if ex.head === :call
        callee = _update_callee(value.lowering.ctx.mod, first(ex.args), value.scope)
        callee !== nothing && _body_known_module(first(callee)) || return true
    end
    any(a -> _body_calls_helper(value, a), ex.args)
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
    fused = ctx.guards === nothing && f isa _KernelSourceOp && kernel_sourceop_form(f) === :fused
    translated = _body_code(ctx, statements, result, statics, fused)
    translated === nothing && return nothing
    code, env, value, guards, declared = translated
    f === nothing && (S = env[value])
    S isa Type && isconcretetype(S) || return nothing
    f === nothing || !_converts_result(f, types, env[value]) || return nothing
    nested = ctx.guards !== nothing
    marks = (length(ctx.ops), length(ctx.caches))
    out = Any[]
    emitted = all(st -> _body_emit!(out, st, env, false), code)
    if emitted && !nested
        value = _body_buffers!(out, ctx, marks[1], env, value, S, guards)
    end
    if !emitted || value === nothing
        resize!(ctx.ops, marks[1])
        resize!(ctx.caches, marks[2])
        return nothing
    end
    # The assignment has the declared type already. Keep Julia's declaration
    # on its translated name, outside the two passes over the buffer steps.
    declared === nothing || push!(ctx.stmts, Expr(:local, Expr(:(::), declared, Vector{Float64})))
    append!(ctx.stmts, out)
    (value, S)
end

# Resolve only simple constant names. A formal or a local, even one whose
# spelling is a constant in the author's module, has its own binding.
function _body_constant(ctx, scope, name, @nospecialize(expected))
    name isa GlobalRef || name isa Symbol && !haskey(scope, name) || return false
    binding = _nonalloc_resolve_function(ctx.mod, name)
    binding !== nothing && first(binding) === expected
end

# Expose a stored probability to the stable log rule. Only this complete
# straight-line body rules out another assignment or a write through an alias
# between the definition and the read. The caller also checks the type the
# assignment actually produces before accepting the declaration.
function _body_probability_local(ctx, scope, statements, result)
    length(statements) == 2 || return nothing
    decl, store = statements
    Meta.isexpr(decl, :local, 1) || return nothing
    slot = only(decl.args)
    Meta.isexpr(slot, :(::), 2) || return nothing
    p, typ = slot.args
    p isa Symbol && Meta.isexpr(store, :(=), 2) && store.args[1] === p || return nothing
    typ === Vector{Float64} ||
        (Meta.isexpr(typ, :curly, 2) && _body_constant(ctx, scope, typ.args[1], Vector) &&
         _body_constant(ctx, scope, typ.args[2], Float64)) || return nothing
    rhs = store.args[2]
    Meta.isexpr(rhs, :., 2) && Meta.isexpr(rhs.args[2], :tuple, 1) &&
        _body_constant(ctx, scope, rhs.args[1], LogExpFunctions.logistic) || return nothing
    x = only(rhs.args[2].args)
    x isa Symbol && x !== p && get(ctx.argmap, x, nothing) isa Symbol &&
        get(ctx.argtypes, x, nothing) === Vector{Float64} || return nothing
    Meta.isexpr(result, :call, 2) && _body_constant(ctx, scope, result.args[1], sum) || return nothing
    logged = result.args[2]
    Meta.isexpr(logged, :., 2) && Meta.isexpr(logged.args[2], :tuple, 1) &&
        only(logged.args[2].args) === p && _body_constant(ctx, scope, logged.args[1], log) ||
        return nothing
    get(scope, p, nothing)
end

# A body's translation, the types of its names and the name of its result, or
# `nothing` for a body outside the grammar.
Base.@nospecializeinfer function _body_code(
        ctx::_FusedDecomposition, statements, result, @nospecialize(statics), fused::Bool = false)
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
        !isbitstype(T) && !any(g -> first(g) === operand, guards) && push!(guards, (operand, T))
    end
    body = Expr(:block, statements..., result)
    if _body_has_marks(body)
        body = _body_inbounds_calls(body)
        statements, result = _nonalloc_straight_line(body)
    end
    b = _BodyLowering(ctx, guards, body, keys(ctx.argmap))
    code = Any[]
    # A formal the body assigns is a local that starts as the argument.
    for name in _body_assigned_anywhere!(Set{Symbol}(), body)
        haskey(ctx.argmap, name) || continue
        push!(code, Expr(:(=), gensym(name), scope[name]))
        scope[name] = last(code).args[1]
    end
    # Julia refuses `local x` for an argument `x`.
    any(name -> haskey(ctx.argmap, name), _body_declared!(Set{Symbol}(), body)) && return nothing
    formals = Set{Symbol}(keys(ctx.argmap))
    scope, own = _body_inner_scope(scope, body)
    declared = fused && _simplify() ? _body_probability_local(ctx, scope, statements, result) : nothing
    declared === nothing || (statements = statements[2:end])
    scope = _body_statements!(code, b, statements, scope, union!(own, formals), formals)
    scope === nothing && return nothing
    value = gensym(:result)
    _body_assign!(code, b, value, result, scope) || return nothing
    _update_types_settled!(env, code) || return nothing
    declared === nothing || get(env, declared, nothing) === Vector{Float64} || return nothing
    (code, env, value, guards, declared)
end

# The inputs an array of type `T` is checked against, which the body makes with
# `zeros`, `ones`, `fill` or `copy`: those that can be, or hold, an earlier result of
# that type.
_body_guards(guards, T) = filter(g -> _body_may_share(g[2], T), guards)

# --- which steps keep a buffer -----------------------------------------------

# Give every step of the emitted body `out` that cannot reuse its buffer a
# fresh array instead (see the top of this file). Runs once, over the
# outermost body with every nested helper in place. The name of the result, or
# `nothing` when no step keeps a buffer, or when the body writes into an input.
function _body_buffers!(out::Vector{Any}, ctx::_FusedDecomposition, before::Int, operands,
                        result::Symbol, S, guards)
    length(ctx.ops) > before || return nothing
    emitted = Expr(:block, out...)
    steps = ctx.offset + length(ctx.ops)
    # The same code with each step's index and type in place of its call. The
    # code may hold a module as a literal value, which `deepcopy` refuses.
    code = _nonalloc_map_steps!(_deepcopy_code(emitted, IdDict()), steps) do j, call
        slot = ctx.caches[j-ctx.offset]
        Expr(:body_step, j, _nonalloc_slot_value(eltype(slot)), call.args[4:end]...)
    end
    code = _body_name_ranges!(code)
    env = Dict{Symbol,Any}(name => T for (name, T) in operands)
    _update_types_settled!(env, Any[code]) || return nothing
    reads = _BodyLiveness()
    _body_live!(Set{Symbol}(), reads, code)
    flow = _BodyFlow(ctx, env, reads.after)
    held = _BodyHeld()
    for name in _body_assigned_anywhere!(Set{Symbol}(), code)
        held[name] = _BODY_NOTHING
        flow.origins[name] = Set{Int}()
    end
    held = _body_flow!(held, flow, code)
    flow.stores_input[] && return nothing
    _body_entries_kept(code, flow.origins, env, ctx) || return nothing
    returned, fresh = held[result], flow.fresh
    unsafe = filter(j -> j in returned && !(j in fresh), flow.reads_input)
    if !isdisjoint(unsafe, flow.looped)
        # The loop would make this array anew in every pass. It keeps the buffer if
        # the body returns a copy.
        copied = _body_copied_result!(out, ctx, result, S, guards)
        copied === nothing ||
            return _body_buffers!(out, ctx, before, operands, copied, S, guards)
    end
    union!(fresh, unsafe)
    delete!(fresh, _BODY_INPUT)
    length(fresh) < length(ctx.ops) - before || return nothing
    _nonalloc_map_steps!(emitted, steps) do j, call
        operands = call.args[4:end]
        if j in fresh
            ctx.caches[j-ctx.offset] = nothing
            return _plain_call(j, operands...)
        end
        if !(j in returned)
            # No input can be an array the helper never returned.
            op, T = ctx.ops[j-ctx.offset], _nonalloc_slot_value(eltype(ctx.caches[j-ctx.offset]))
            resize!(call.args, 3 + _body_step_operands(op, operands))
            j in flow.looped && !(j in flow.reshaped) && _resized_step(op, T) &&
                (ctx.ops[j-ctx.offset] = _ResizedStep(op))
        end
        call
    end
    result
end

# Give what each `for` loop runs over a name. The loop reads it in every pass,
# whatever the names in its expression hold by then.
_body_name_ranges!(ex) = ex
function _body_name_ranges!(ex::Expr)
    for (i, a) in pairs(ex.args)
        a isa Expr && (ex.args[i] = _body_name_ranges!(a))
    end
    ex.head === :for || return ex
    index, range = ex.args[1].args
    name = gensym(:range)
    Expr(:block, Expr(:(=), name, range), Expr(:for, Expr(:(=), index, name), ex.args[2]))
end

# Copy the result, an array or a tuple of arrays and numbers, at the end of the
# body `out`. Its name, or `nothing` for another result. The step of the copy
# checks its buffer against the inputs (`guards`), as every `copy` in a body does.
function _body_copied_result!(out::Vector{Any}, ctx::_FusedDecomposition, result::Symbol, S, guards)
    own = _FusedDecomposition(ctx.mod, Dict{Symbol,Any}(), Dict{Symbol,Any}(), Any[], ctx.ops,
                              ctx.caches, ctx.offset, ctx.cache_apply, guards, ctx.active)
    marks = (length(ctx.ops), length(ctx.caches))
    function copied(value, T)
        _update_bits_type(T) && return value
        d = _decompose_body_array(own, Base.copy, Any[value], Any[T], T)
        d === nothing ? nothing : first(d)
    end
    S isa DataType && S <: Union{Array,Tuple} || return nothing
    if S <: Array
        name = copied(result, S)
    else
        values = Any[]
        for (i, T) in pairs(fieldtypes(S))
            field = gensym(:field)
            push!(own.stmts, Expr(:(=), field, Expr(:call, GlobalRef(Core, :getfield), result, i)))
            push!(values, copied(field, T))
        end
        name = any(isnothing, values) ? nothing : gensym(:result)
        push!(own.stmts, Expr(:(=), name, Expr(:tuple, values...)))
    end
    if name === nothing
        resize!(ctx.ops, marks[1])
        resize!(ctx.caches, marks[2])
        return nothing
    end
    append!(out, own.stmts)
    name
end
# How many of a step's operands make its array; the rest are only checked for
# sharing memory with it.
_body_step_operands(::_FillForUpdate{F,N}, operands) where {F,N} = N
_body_step_operands(::_FillForUpdate{typeof(fill),N}, operands) where {N} = N + 1
_body_step_operands(::_CopyForUpdate, operands) = 1
_body_step_operands(op, operands) = length(operands)

# Whether a value of type `S` can be, or hold, an array of type `T`.
_body_may_share(S, T) = !(S isa Type) || !isbitstype(S) && !(S <: Type) &&
    !(S <: Array && isbitstype(eltype(S)) && T <: Array && isbitstype(eltype(T)) &&
      eltype(S) !== eltype(T))

# The storage a value may be, or share memory with: the steps whose buffers
# those are, and `_BODY_INPUT` for storage the body did not make. `origins` says
# it of each name.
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
        T isa DataType && (isbitstype(T) || T <: Type) || _type_value(T) !== nothing ||
            push!(reached, _BODY_INPUT)
    end
    reached
end

# The storage each name holds at one point of the body, for the names the body
# assigns. The sets are shared between points and never changed. A name without a
# value holds nothing, and at a point no run reaches every name does.
const _BodyHeld = Dict{Symbol,Set{Int}}
const _BODY_NOTHING = Set{Int}()

# What the walk of `_body_flow!` finds, given the names read `after` each step
# (`_BodyLiveness`). Mutable, so that a call of the walk copies no fields.
mutable struct _BodyFlow
    ctx::_FusedDecomposition
    env::Dict{Symbol,Any}
    after::Dict{Int,Set{Symbol}}
    # Steps that cannot reuse their buffer, and steps that could write over an
    # input, which only an array the body returns can be.
    fresh::Set{Int}
    reads_input::Set{Int}
    # Steps in a loop, and steps whose memory a `reshape` shares.
    looped::Set{Int}
    reshaped::Set{Int}
    # Whether the body stores into storage it did not make.
    stores_input::Base.RefValue{Bool}
    # What each name holds at any point.
    origins::Dict{Symbol,Set{Int}}
    # For each loop around the code walked, outermost first, what the names hold
    # at its `break`s and at its `continue`s.
    exits::Vector{NTuple{2,_BodyHeld}}
    # For each loop body walked, what the names held before the loop, at the start
    # of a pass and after the loop (as in `_BodyLiveness`).
    loops::IdDict{Expr,NTuple{3,_BodyHeld}}
    # For each call walked, whether it may keep an array and whether it reshapes.
    calls::IdDict{Expr,NTuple{2,Bool}}
    # For each step, the names it reads and the set of its own array alone.
    operands::Dict{Int,Set{Symbol}}
    own::Dict{Int,Set{Int}}
end
_BodyFlow(ctx, env, after) =
    _BodyFlow(ctx, env, after, Set{Int}(), Set{Int}(), Set{Int}(), Set{Int}(), Ref(false),
              Dict{Symbol,Set{Int}}(), NTuple{2,_BodyHeld}[], IdDict{Expr,NTuple{3,_BodyHeld}}(),
              IdDict{Expr,NTuple{2,Bool}}(), Dict{Int,Set{Symbol}}(), Dict{Int,Set{Int}}())

# Let `held` also cover what `other` holds. Whether it gained anything.
function _body_join!(held::_BodyHeld, other::_BodyHeld)
    changed = false
    for (name, steps) in other
        known = get(held, name, _BODY_NOTHING)
        (known === steps || issubset(steps, known)) && continue
        held[name] = isempty(known) ? steps : union!(copy(known), steps)
        changed = true
    end
    changed
end

# What a name holds that is assigned `ex`, a set nobody changes.
function _body_assigned_steps(held::_BodyHeld, flow::_BodyFlow, name::Symbol, ex)
    _update_bits_type(get(flow.env, name, Any)) && return _BODY_NOTHING
    if ex isa Symbol
        haskey(held, ex) && !_update_bits_type(get(flow.env, ex, Any)) && return held[ex]
    elseif Meta.isexpr(ex, :body_step) && _nonalloc_holds_no_references(ex.args[2])
        j = ex.args[1]::Int
        return get!(() -> Set{Int}(j), flow.own, j)
    end
    _body_reached(ex, held, flow.env)
end

# Follow `ex` in evaluation order from a point where the names hold `held`, and
# give what they hold after it. An assignment replaces what a name held, so a
# name that is assigned again no longer keeps the first array from its next use.
function _body_flow!(held::_BodyHeld, flow::_BodyFlow, ex)
    ex isa Expr || return held
    head = ex.head
    if head === :(=) && ex.args[1] isa Symbol
        name = ex.args[1]::Symbol
        held = _body_flow!(held, flow, ex.args[2])
        held[name] = steps = _body_assigned_steps(held, flow, name, ex.args[2])
        union!(flow.origins[name], steps)
    elseif head === :if || head === :elseif || head === :&& || head === :||
        before = _body_flow!(held, flow, ex.args[1])
        held = _body_flow!(copy(before), flow, ex.args[2])
        _body_join!(held, length(ex.args) == 3 ? _body_flow!(before, flow, ex.args[3]) : before)
    elseif head === :for
        index, range = ex.args[1].args[1]::Symbol, ex.args[1].args[2]
        held = _body_flow!(held, flow, range)
        # A loop over arrays has one of them as its variable.
        entry = _update_bits_type(get(flow.env, index, Any)) ? _BODY_NOTHING :
            _body_reached(range, held, flow.env)
        union!(flow.origins[index], entry)
        held = _body_flow_loop!(held, flow, nothing, index => entry, ex.args[2])
    elseif head === :while
        held = _body_flow_loop!(held, flow, ex.args[1], nothing, ex.args[2])
    elseif head === :break || head === :continue
        broken, continued = last(flow.exits)
        _body_join!(head === :break ? broken : continued, held)
        for name in collect(keys(held))
            held[name] = _BODY_NOTHING
        end
    elseif !(head in (:inbounds, :loopinfo, :meta, :line, :boundscheck, :quote, :inert))
        for a in ex.args
            held = _body_flow!(held, flow, a)
        end
        if head === :body_step
            _body_step_reads!(flow, held, ex)
        elseif head === :.=
            _body_flow_dotted!(held, flow, ex.args[1])
        elseif head in _BODY_STORES
            _body_flow_store!(held, flow, ex)
        elseif head === :call
            _body_call_keeps!(flow, held, ex)
        end
    end
    held
end

# A loop, walked until its first iteration and every later one have been seen.
function _body_flow_loop!(held::_BodyHeld, flow::_BodyFlow, condition, variable, body::Expr)
    before = copy(held)
    known = get(flow.loops, body, nothing)
    if known !== nothing
        known[1] == before && return copy(known[3])
        _body_join!(held, known[2])
    end
    while true
        start = copy(held)
        held = _body_flow!(held, flow, condition)
        done = copy(held)
        variable === nothing || (held[first(variable)::Symbol] = last(variable))
        push!(flow.exits, (_BodyHeld(), _BodyHeld()))
        held = _body_flow!(held, flow, body)
        broken, continued = pop!(flow.exits)
        _body_join!(continued, held)
        if !_body_join!(start, continued)
            _body_join!(done, broken)
            flow.loops[body] = (before, start, copy(done))
            return done
        end
        held = start
    end
end

# `x[i] = v` stores into the arrays `x` may be. `x += v` and `a, b = v` give names
# values that may share memory with `v`.
function _body_flow_store!(held::_BodyHeld, flow::_BodyFlow, ex::Expr)
    lhs, rhs = ex.args
    if Meta.isexpr(lhs, :ref)
        _BODY_INPUT in _body_reached(lhs.args[1], held, flow.env) && (flow.stores_input[] = true)
        return
    end
    steps = _body_reached(rhs, held, flow.env)
    for name in _lhs_names!(Set{Symbol}(), lhs)
        _update_bits_type(get(flow.env, name, Any)) && continue
        held[name] = union(get(held, name, _BODY_NOTHING), steps)
        union!(get!(Set{Int}, flow.origins, name), steps)
    end
end

# `x .= v` and `x[:, k] .= v` store into the arrays `x` may be.
function _body_flow_dotted!(held::_BodyHeld, flow::_BodyFlow, lhs)
    array = Meta.isexpr(lhs, :ref) ? lhs.args[1] : lhs
    _BODY_INPUT in _body_reached(array, held, flow.env) && (flow.stores_input[] = true)
    nothing
end

# Whether step `j` can write its buffer where it stands. It cannot in a loop while
# a name that is read later holds the array of an earlier iteration. A step
# without guards could also write over an array it reads itself, that array or an
# input that is its array of the last call. A broadcast (`_MaterializeStep`) and
# a comprehension (`_CollectStep`) may have such an operand, since they give the
# right values or a new array then, so for them only later reads count. Another
# operation, such as `v = A * v`, reads its operands while it writes.
function _body_step_reads!(flow::_BodyFlow, held::_BodyHeld, ex::Expr)
    j, T = ex.args[1]::Int, ex.args[2]
    op, after = flow.ctx.ops[j-flow.ctx.offset], flow.after[j]
    holds(name) = j in get(held, name, ())
    isempty(flow.exits) || push!(flow.looped, j)
    j in flow.fresh && return
    _any_of(holds, after) && push!(flow.fresh, j)
    op isa Union{_FillForUpdate,_CopyForUpdate,_CollectEntriesStep} && return
    operands = get!(flow.operands, j) do
        op isa Union{_MaterializeStep,_CollectStep} ? Set{Symbol}() :
            _symbol_refs!(Set{Symbol}(), Expr(:tuple, ex.args[3:end]...))
    end
    _any_of(holds, operands) && push!(flow.fresh, j)
    may_be_input(name) = _BODY_INPUT in get(held, name, (_BODY_INPUT,)) &&
        _body_may_share(get(flow.env, name, Any), T)
    (_any_of(may_be_input, after) || _any_of(may_be_input, operands)) && push!(flow.reads_input, j)
    nothing
end

# A call that may keep an array it is passed (`_body_call_keeps`) needs fresh ones.
function _body_call_keeps!(flow::_BodyFlow, held::_BodyHeld, ex::Expr)
    args = @view ex.args[2:end]
    keeps, reshapes = get!(flow.calls, ex) do
        callee = _body_callee(ex.args[1], flow.env, flow.ctx)
        types = Any[_update_expr_type(a, flow.env) for a in args]
        # A call of numbers alone has no array to keep.
        any(T -> !_update_bits_type(T), types) || return (false, false)
        _body_call_keeps(callee, types),
        callee !== nothing && _identical_in(something(callee), (reshape, vec, dropdims, permutedims))
    end
    keeps || reshapes || return
    reached = Set{Int}()
    foreach(a -> _body_reached!(reached, a, held, flow.env), args)
    keeps && union!(flow.fresh, reached)
    reshapes && union!(flow.reshaped, reached)
    nothing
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
    _body_known_module(f) && return _body_mutating(f) && !all(_nonalloc_holds_no_references, types)
    effects = _body_effects(f, types)
    effects === nothing && return true
    !(Core.Compiler.is_effect_free(effects) ||
      Core.Compiler.is_inaccessiblemem_or_argmemonly(effects) &&
      all(_nonalloc_holds_no_references, types))
end

_body_mutating(f) = f isa Function && endswith(String(_nameof(f)), "!")
function _body_effects(f, types)
    all(T -> T isa Type, types) || return nothing
    try
        Base.infer_effects(f, Tuple{types...})
    catch
        nothing
    end
end

# What `_body_live!` finds for each step.
struct _BodyLiveness
    after::Dict{Int,Set{Symbol}}
    # For each loop around the code walked, outermost first, the names read
    # after its `break` and after its `continue`.
    exits::Vector{NTuple{2,Set{Symbol}}}
    # For each loop walked, the names read after it, and those read from the start
    # of a pass on. A loop in a loop is walked again with more names, and starts
    # from what it had, so that the cost does not double with each level.
    loops::IdDict{Expr,NTuple{2,Set{Symbol}}}
end
_BodyLiveness() = _BodyLiveness(Dict{Int,Set{Symbol}}(), NTuple{2,Set{Symbol}}[],
                                IdDict{Expr,NTuple{2,Set{Symbol}}}())

# Which names are read after `ex`, given those read later (`live`), walked
# backwards in evaluation order: afterwards `live` holds the names read from
# `ex` on. `reads.after[j]` collects the names read after step `j` has written
# its buffer.
function _body_live!(live::Set{Symbol}, reads::_BodyLiveness, ex)
    ex isa Symbol && return push!(live, ex)
    ex isa Expr || return live
    if ex.head === :block
        foreach(a -> _body_live!(live, reads, a), Iterators.reverse(ex.args))
    elseif ex.head === :(=) && ex.args[1] isa Symbol
        delete!(live, ex.args[1]::Symbol)
        _body_live!(live, reads, ex.args[2])
    elseif ex.head === :local
        foreach(a -> a isa Symbol ? delete!(live, a) : _body_live!(live, reads, a),
                Iterators.reverse(ex.args))
    elseif ex.head === :if || ex.head === :elseif || ex.head === :&& || ex.head === :||
        after = copy(live)
        length(ex.args) == 3 && empty!(live)
        for arm in ex.args[2:end]
            union!(live, _body_live!(copy(after), reads, arm))
        end
        _body_live!(live, reads, ex.args[1])
    elseif ex.head === :for || ex.head === :while
        head = ex.args[1]
        after = copy(live)
        known = get(reads.loops, ex, nothing)
        if known !== nothing
            union!(live, known[2])
            known[1] == after && return live
        end
        # Every pass reads what the loop runs over (`_body_name_ranges!`).
        _body_live!(live, reads, ex.head === :for ? head.args[2] : head)
        while true
            push!(reads.exits, (after, copy(live)))
            start = _body_live!(copy(live), reads, ex.args[2])
            pop!(reads.exits)
            if ex.head === :for
                delete!(start, head.args[1]::Symbol)
            else
                union!(start, after)
                _body_live!(start, reads, head)
            end
            issubset(start, live) && break
            union!(live, start)
        end
        reads.loops[ex] = (after, copy(live))
    elseif ex.head === :break || ex.head === :continue
        # Nothing after it in the block runs.
        broken, continued = last(reads.exits)
        empty!(live)
        union!(live, ex.head === :break ? broken : continued)
    elseif ex.head === :body_step
        j = ex.args[1]::Int
        union!(get!(Set{Symbol}, reads.after, j), live)
        _body_live_operands!(live, reads, ex.args[3:end])
    elseif !(ex.head in (:inbounds, :loopinfo, :meta, :line, :boundscheck, :quote, :inert))
        _body_live_operands!(live, reads, ex.args)
    end
    live
end

# Operands are all evaluated before they are used, so an array read by one is
# still in use while a step in another runs.
function _body_live_operands!(live::Set{Symbol}, reads::_BodyLiveness, operands)
    foreach(a -> _symbol_refs!(live, a), operands)
    foreach(a -> _body_live!(live, reads, a), Iterators.reverse(operands))
    foreach(a -> _symbol_refs!(live, a), operands)
    live
end

# --- arrays of another length in every pass ------------------------------------

# A loop over rows of different lengths makes arrays of other lengths in every
# pass. A step there changes the length of its buffer, which keeps the memory of
# the longest one, where a step elsewhere takes a new array. Only a vector the body
# does not return has such a step: nobody outside the body has it, and only the
# step itself may read what it held, which it checks before it changes the length.
# A vector the body reshapes has none (`_BodyFlow`). Differentiated programs run the
# step itself (`_unresized`).
struct _ResizedStep{O}
    step::O
end
@inline (op::_ResizedStep)(args::Vararg{Any,N}) where {N} = _operands_call(op.step, args)
_resized_step(op, T) = T isa DataType && T <: Vector && isbitstype(eltype(T)) &&
    op isa Union{_MaterializeStep,_GatherStep,_MatMulStep,_CopyForUpdate,_FillForUpdate{<:Any,1},_CollectStep}

# The length of the vector a step makes of these operands, or -1.
@inline _step_length(step, args::Vararg{Any,N}) where {N} = -1
@inline _step_length(::_MaterializeStep, bc::Base.Broadcast.Broadcasted) = length(Base.Broadcast.instantiate(bc))
@inline function _step_length(::_GatherStep, x::AbstractArray, idx::Vararg{Any,N}) where {N}
    checkbounds(x, idx...)
    prod(map(length, Base.index_shape(to_indices(x, idx)...)))
end
@inline _step_length(::_MatMulStep, A::AbstractMatrix, x) = size(A, 1)
@inline _step_length(::_CopyForUpdate, x, inputs::Vararg{Any,N}) where {N} = length(x)
@inline _step_length(::Union{_FillForUpdate{<:Any,1},_CollectStep{<:Any,1}}, args::Vararg{Any,N}) where {N} =
    only(_fill_update_dims(Val(1), args))

# Julia 1.10 refuses for a vector that shares its memory with a `reshape` of it,
# which a function the body calls may have made. The step then finds a buffer that
# does not fit and makes a new one.
@noinline function _resize_buffer!(buffer::Vector, n::Int)
    try
        resize!(buffer, n)
    catch err
        err isa Union{ErrorException,ArgumentError} || rethrow()
    end
    nothing
end

_unresized(op) = op
_unresized(op::_ResizedStep) = op.step
@generated function _unresized(ops::Tuple)
    any(T -> T <: _ResizedStep, fieldtypes(ops)) || return :ops
    Expr(:tuple, (:(_unresized(getfield(ops, $i))) for i in 1:fieldcount(ops))...)
end

# --- arrays a body makes -----------------------------------------------------

# `zeros`, `ones`, `fill` or `copy` in a body (`_decompose_body!`): the step of an
# update (`_FillForUpdate`, `_CopyForUpdate`), whose operands let the
# destination driver refuse a buffer that came back as an input.
function _decompose_body_array(ctx::_FusedDecomposition, f, args, types, T)
    ctx.guards === nothing && return nothing
    T isa DataType && isconcretetype(T) && T <: Array || return nothing
    if f === Base.copy && length(types) == 1 && only(types) === T && isbitstype(eltype(T)) &&
       which(copy, Tuple{T}) === which(copy, Tuple{Array})
        op, dims, optypes = _CopyForUpdate(), args, types
    elseif f === Base.zeros || f === Base.ones
        sizes = _fill_sizes(args, types, T)
        sizes === nothing && return nothing
        dims, optypes = sizes
        op = _FillForUpdate(f, Val(length(optypes)), eltype(T))
    elseif f === Base.fill
        # An author's own method runs as written: no step stands in for it.
        _julias_fill(types) || return (Expr(:call, GlobalRef(Base, :fill), args...), T)
        ndims(T) >= 1 && eltype(T) <: _NativeBroadcastNumber || return nothing
        D = last(types)
        optypes = Any[(D <: Tuple ? fieldtypes(D) : types[2:end])..., first(types)]
        op = _FillForUpdate(f, Val(ndims(T)), eltype(T))
    else
        return nothing
    end
    guards = _body_guards(ctx.guards, T)
    _nonalloc_destination(ctx.cache_apply, op, T,
                          (optypes..., (g[2] for g in guards)...)) || return nothing
    # Only now is anything of the call computed: without a step, the call runs as
    # written and computes its arguments itself.
    if f === Base.fill
        # The number is computed once, before the array is made, and follows the sizes.
        value, _ = _traced_value!(ctx, (first(args), first(types)))
        sizes, _ = _fill_dimensions(ctx, args[2:end], types[2:end])
        dims = Any[sizes..., value]
    elseif f !== Base.copy
        _fill_type!(ctx, args, types, T)
    end
    (_emit_step!(ctx, op, T, dims..., (g[1] for g in guards)...), T)
end
