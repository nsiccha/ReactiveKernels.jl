# A local function reads the variables around it when it is called, not when it is
# made:
#
#     c = x[1]; f = y -> y * c; c = 2.0; f(3.0)            # 6.0
#
# A translated one holds the values from where it was made. So where such a variable
# may change between the two, `f` is written there as the function it names:
#
#     (y -> y * c)(3.0)
#
# That reads the present values, and every analysis of the source sees the read. All
# other uses stay as they are. A place where the function cannot be written, as another
# variable hides one it reads, is refused once it is translated.

# One variable of a source, whatever others share its name. `loops` are the loops that
# make a new one at each step. Names of one array share a `root`.
mutable struct _JaxVariable
    name::Symbol
    loops::Vector{Int}
    root::Union{Nothing,_JaxVariable}
end
function _jax_shared_root(v::_JaxVariable)
    while v.root !== nothing
        v = v.root
    end
    v
end
const _JaxVariables = Dict{Symbol,_JaxVariable}

# When something happens: its place in the source's order, the loops around it, and
# the arms and bodies it is in, which may not run.
struct _JaxMoment
    at::Int
    loops::Vector{Int}
    arms::Vector{Int}
end

# A value given to a variable that names functions: the function `ex` with the
# variables it reaches (`reads`) and the names it uses for others (`others`), or
# nothing known (`ex === nothing`), which may still hold functions that read `reads`.
# A second name `g = f` has the function of `f`, made at `made`.
struct _JaxFunctionValue
    given::_JaxMoment
    made::_JaxMoment
    source::Int
    ex::Any
    reads::Vector{_JaxVariable}
    others::Set{Symbol}
    _JaxFunctionValue(given, made, source, ex, reads, others) =
        new(_field(_JaxMoment, given), _field(_JaxMoment, made), _field(Int, source), ex,
            _field(Vector{_JaxVariable}, reads), _field(Set{Symbol}, others))
end
struct _JaxFunctionUse
    variable::_JaxVariable
    moment::_JaxMoment
    variables::_JaxVariables
    # In the body of another function, which may run later.
    later::Bool
    # The variables that the call which receives the function writes.
    written::Vector{_JaxVariable}
end

# A write of `variable`: a new `:value`, `:entries` of its array, or the `:whole` array.
struct _JaxVariableWrite
    variable::_JaxVariable
    moment::_JaxMoment
    kind::Symbol
end

mutable struct _JaxFunctionsPass
    callee::Any
    host::Bool
    memo::Dict{Tuple{Any,Int},Bool}
    names::Set{Symbol}
    clock::Int
    loops::Vector{Int}
    arms::Vector{Int}
    bodies::Int
    values::Dict{_JaxVariable,Vector{_JaxFunctionValue}}
    writes::Vector{_JaxVariableWrite}
    # The variables that a named local function writes, at each mention of it.
    writers::Dict{_JaxVariable,Vector{_JaxVariable}}
    uses::Vector{_JaxFunctionUse}
    # The second walk: what each use becomes, a value's number or a refusal, and the
    # functions as that walk has written them.
    replaced::Dict{Int,Union{Int,String}}
    written::Dict{Int,Any}
    count::Int
    sources::Int
    # The types that variables are declared with, the variable of each assignment in
    # order, and, in the second walk, the type that an assignment is written with.
    declared::Dict{_JaxVariable,Any}
    assigned::Vector{_JaxVariable}
    typed::Dict{Int,Any}
end
_JaxFunctionsPass(callee, host, memo, names, replaced = Dict{Int,Union{Int,String}}(),
                  typed = Dict{Int,Any}()) =
    _JaxFunctionsPass(callee, host, memo, names, 0, Int[], Int[], 0,
        Dict{_JaxVariable,Vector{_JaxFunctionValue}}(), _JaxVariableWrite[],
        Dict{_JaxVariable,Vector{_JaxVariable}}(), _JaxFunctionUse[], replaced, Dict{Int,Any}(), 0, 0,
        Dict{_JaxVariable,Any}(), _JaxVariable[], typed)

const _JAX_REFUSED_FUNCTION = Symbol("@refused_function")

# `source` with each local function written out where a variable it reads may have
# changed since, and with a declared type (`k::Int = v`) at every assignment to its
# variable, which all convert in Julia: `k += 1` becomes `k::Int += 1`. `names` are the
# source's arguments; `host` says that it is translated for `prepare_data`.
function _jax_current_functions(source, names, callee, memo; host::Bool)
    source isa Expr || return source
    functions = _jax_function_names!(Set{Symbol}(), source)
    isempty(functions) && !_jax_declares_type(source) && return source
    walk(s) = _jax_functions!(s, source, _jax_scope_variables(s, _JaxVariables(
        n => _JaxVariable(n, Int[], nothing) for n in names), source))
    s = _JaxFunctionsPass(callee, host, memo, functions)
    walk(s)
    replaced = Dict{Int,Union{Int,String}}()
    for (k, u) in enumerate(s.uses)
        r = _jax_replaced_function(s, u)
        r === nothing || (replaced[k] = r)
    end
    typed = Dict{Int,Any}(k => s.declared[v] for (k, v) in enumerate(s.assigned) if haskey(s.declared, v))
    isempty(replaced) && isempty(typed) ? source :
        walk(_JaxFunctionsPass(callee, host, memo, functions, replaced, typed))
end

# A definition that `_local_functions_anonymous` left as written.
_jax_refused_local_function(ctx, signature) =
    _jax_error("the local function `", Emission.without_line_numbers(signature), "` has no JAX translation. One has if ",
               "its name has one definition and no other value, its parameters are names with or without a type, and it ",
               "does not call itself. If it has default arguments or keywords, it must also be used only in calls ",
               "that come after its definition", _jax_where(ctx))

# Whether `ex` declares the type of a local somewhere, `k::Int = v` or `local k::Int`.
_jax_typed_name(ex) = Meta.isexpr(ex, :(::), 2) && ex.args[1] isa Symbol
function _jax_declares_type(ex)
    ex isa Expr || return false
    ex.head in (:quote, :inert) && return false
    target(a) = _jax_typed_name(a) || Meta.isexpr(a, (:tuple, :parameters)) && any(target, a.args)
    ex.head === :local && any(target, ex.args) ||
        (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && target(ex.args[1]) ||
        any(_jax_declares_type, ex.args)
end
# The target of an assignment to `v`, with the type that `v` is declared with.
function _jax_typed_target!(s, target, v)
    push!(s.assigned, v)
    _jax_typed_name(target) && (s.declared[v] = target.args[2]; return target)
    haskey(s.typed, length(s.assigned)) ? Expr(:(::), target, s.typed[length(s.assigned)]) : target
end

# The names that are given a function somewhere in `ex`, under any of their names.
function _jax_function_names!(names, ex)
    count = -1
    while length(names) != count
        count = length(names)
        _jax_function_names_once!(names, ex)
    end
    names
end
function _jax_function_names_once!(names, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return
    if ex.head === :(=) && length(ex.args) == 2
        name = Meta.isexpr(ex.args[1], :(::)) ? ex.args[1].args[1] : ex.args[1]
        name isa Symbol && _jax_holds_function(ex.args[2], names) && push!(names, name)
    end
    _each(a -> _jax_function_names_once!(names, a), ex.args)
end
_jax_function_literal(ex) = Meta.isexpr(ex, :->, 2) ||
    Meta.isexpr(ex, :function, 2) && !(Meta.isexpr(ex.args[1], (:call, :where)))
_jax_holds_function(ex, names) = ex isa Symbol ? ex in names : _jax_function_literal(ex) ||
    Meta.isexpr(ex, :call) && any(a -> _jax_holds_function(a, names), @view ex.args[2:end])

_jax_moment(s::_JaxFunctionsPass) = _JaxMoment(s.clock += 1, copy(s.loops), copy(s.arms))
function _jax_inside!(f, stack::Vector{Int}, s::_JaxFunctionsPass)
    push!(stack, s.clock += 1)
    try
        f()
    finally
        pop!(stack)
    end
end

# `variables` within a scope whose body is `ex`: a name it assigns or declares, and no
# scope around it has, is a variable of its own.
function _jax_scope_variables(s, variables, ex)
    inner = copy(variables)
    for n in _jax_function_scope_names!(_jax_scope_assigned!(Set{Symbol}(), ex), ex)
        haskey(inner, n) || (inner[n] = _JaxVariable(n, copy(s.loops), nothing))
    end
    for n in _jax_declared_locals!(Set{Symbol}(), ex)
        inner[n] = _JaxVariable(n, copy(s.loops), nothing)
    end
    inner
end
# The local functions with a name of their own, `f(y) = ...`, that a scope defines.
function _jax_function_scope_names!(names, ex)
    ex isa Expr && !(ex.head in (:quote, :inert, :->, :for, :while, :let, :try, :comprehension,
                                 :generator, :do)) || return names
    signature = _jax_named_function(ex)
    signature === nothing || return push!(names, signature.args[1])
    ex.head === :function || _each(a -> _jax_function_scope_names!(names, a), ex.args)
    names
end
function _jax_named_function(ex)
    Meta.isexpr(ex, (:(=), :function), 2) || return nothing
    signature = Meta.isexpr(ex.args[1], :where) ? ex.args[1].args[1] : ex.args[1]
    Meta.isexpr(signature, :call) && signature.args[1] isa Symbol ? signature : nothing
end
_jax_new_variables!(s, variables, target) =
    _each(n -> variables[n] = _JaxVariable(n, copy(s.loops), nothing),
          _jax_binder_names!(Set{Symbol}(), target))

# `ex` in the order Julia runs it, with its uses of local functions replaced.
function _jax_functions!(s::_JaxFunctionsPass, ex, variables)
    ex isa Symbol && return _jax_function_use!(s, ex, variables)
    ex isa Expr || return ex
    ex.head in (:quote, :inert, :meta, :line, :global) && return ex
    walk(a) = _jax_functions!(s, a, variables)
    arm(a) = _jax_inside!(() -> walk(a), s.arms, s)
    head = ex.head
    if _jax_function_literal(ex)
        return first(_jax_function_value!(s, ex, variables))
    elseif _jax_named_function(ex) !== nothing
        return _jax_local_writer!(s, ex, variables)
    elseif head in (:if, :elseif, :&&, :||)
        return _jax_with_args(ex, Any[walk(ex.args[1]); _vector(arm, Any, ex.args[2:end])])
    elseif head === :for
        inner = copy(variables)
        block = Meta.isexpr(ex.args[1], :block)
        iterations = _vector(Any, block ? ex.args[1].args : ex.args[1:1]) do it
            Meta.isexpr(it, :(=), 2) || return it
            values = _jax_functions!(s, it.args[2], inner)
            _jax_new_variables!(s, inner, it.args[1])
            _jax_share!(inner, it.args[1], it.args[2])
            _jax_with_args(it, Any[it.args[1], values])
        end
        body = _jax_loop_body!(s) do
            _each(it -> Meta.isexpr(it, :(=), 2) && _jax_new_variables!(s, inner, it.args[1]), iterations)
            _jax_functions!(s, ex.args[2], _jax_scope_variables(s, inner, ex.args[2]))
        end
        return _jax_with_args(ex, Any[block ? _jax_with_args(ex.args[1], iterations) : only(iterations), body])
    elseif head === :while
        return _jax_loop_body!(s) do
            _jax_with_args(ex, Any[walk(ex.args[1]),
                _jax_functions!(s, ex.args[2], _jax_scope_variables(s, variables, ex.args[2]))])
        end
    elseif head === :let
        inner = copy(variables)
        block = Meta.isexpr(ex.args[1], :block)
        bindings = _vector(Any, block ? ex.args[1].args : ex.args[1:1]) do b
            Meta.isexpr(b, :(=), 2) && !Meta.isexpr(b.args[1], :call) ||
                (b isa LineNumberNode || Meta.isexpr(b, :(=)) || _jax_new_variables!(s, inner, b); return b)
            around = copy(inner)
            _jax_new_variables!(s, inner, b.args[1])
            _jax_function_assignment!(s, b, around, inner)
        end
        body = _jax_functions!(s, ex.args[2], _jax_scope_variables(s, inner, ex.args[2]))
        return _jax_with_args(ex, Any[block ? _jax_with_args(ex.args[1], bindings) : only(bindings), body])
    elseif head === :generator
        inner = copy(variables)
        specs = _vector(Any, ex.args[2:end]) do sp
            it = Meta.isexpr(sp, :filter) ? sp.args[end] : sp
            Meta.isexpr(it, :(=), 2) || return sp
            values = _jax_functions!(s, it.args[2], inner)
            _jax_new_variables!(s, inner, it.args[1])
            it = _jax_with_args(it, Any[it.args[1], values])
            Meta.isexpr(sp, :filter) ?
                _jax_with_args(sp, Any[_jax_inside!(() -> _jax_functions!(s, sp.args[1], inner), s.arms, s), it]) : it
        end
        body = _jax_loop_body!(s) do
            _jax_functions!(s, ex.args[1], _jax_scope_variables(s, inner, ex.args[1]))
        end
        return _jax_with_args(ex, Any[body; specs])
    elseif head === :try
        blocks = _vector(Any, ex.args) do a
            a isa Expr || return a
            _jax_inside!(() -> _jax_functions!(s, a, _jax_scope_variables(s, variables, a)), s.arms, s)
        end
        return _jax_with_args(ex, Any[blocks...])
    elseif head === :do
        call = walk(ex.args[1])
        return _jax_with_args(ex, Any[call, walk(ex.args[2])])
    elseif (head === :(=) || haskey(_JAX_UPDATING, head) || _jax_dotted_store(ex)) && length(ex.args) == 2
        return _jax_function_assignment!(s, ex, variables, variables)
    elseif head === :local
        _each(a -> _jax_typed_name(a) && (s.declared[variables[a.args[1]::Symbol]] = a.args[2]), ex.args)
        return _jax_with_args(ex, Any[Meta.isexpr(a, :(=), 2) ? walk(a) : a for a in ex.args])
    elseif head in (:tuple, :parameters)
        return _jax_with_args(ex, Any[Meta.isexpr(a, (:(=), :kw), 2) ?
            _jax_with_args(a, Any[a.args[1], walk(a.args[2])]) : walk(a) for a in ex.args])
    elseif head === :kw
        return _jax_with_args(ex, Any[ex.args[1], walk(ex.args[2])])
    elseif head === :(::)
        return _jax_with_args(ex, Any[walk(ex.args[1]); ex.args[2:end]])
    elseif head === :macrocall
        return _jax_with_args(ex, Any[ex.args[1:2]; _vector(walk, Any, ex.args[3:end])])
    elseif head === :call
        return _jax_function_call!(s, ex, variables)
    end
    _jax_with_args(ex, _vector(walk, Any, ex.args))
end
_jax_with_args(ex::Expr, args::Vector{Any}) = _jax_same_arguments(args, ex) ? ex : Expr(ex.head, args...)
_jax_loop_body!(f, s) = _jax_inside!(() -> _jax_inside!(f, s.arms, s), s.loops, s)

# A function written in place: its text, the variables it reaches and its other names.
function _jax_function_value!(s, ex, variables)
    inner = copy(variables)
    signature, body = ex.args
    _jax_new_variables!(s, inner, signature)
    inner = _jax_scope_variables(s, inner, body)
    s.bodies += 1
    body = try
        _jax_inside!(() -> _jax_functions!(s, body, inner), s.arms, s)
    finally
        s.bodies -= 1
    end
    reads, others = _JaxVariable[], Set{Symbol}()
    parameters = _jax_binder_names!(Set{Symbol}(), signature)
    for n in setdiff!(Emission.all_symbols!(Set{Symbol}(), ex), parameters)
        haskey(variables, n) ? push!(reads, variables[n]) : push!(others, n)
    end
    # What the functions it names reach, it reaches too.
    for v in copy(reads), value in get(s.values, v, ())
        union!(reads, value.reads)
        union!(others, value.others)
    end
    _jax_with_args(ex, Any[signature, body]), reads, others
end

_jax_note_write!(s, v, kind, now = _jax_moment(s)) = (push!(s.writes, _JaxVariableWrite(v, now, kind)); nothing)
function _jax_function_use!(s, name, variables; written = _JaxVariable[])
    v = _symbol_get(variables, name, nothing)
    v === nothing && return name
    # A mention of a local function with a name of its own may be its call.
    _each(w -> _jax_note_write!(s, w, :entries), get(s.writers, v, ()))
    _symbol_in(name, s.names) || return name
    push!(s.uses, _JaxFunctionUse(v, _jax_moment(s), variables, s.bodies > 0, written))
    r = get(s.replaced, s.count += 1, nothing)
    r === nothing ? name : r isa String ? Expr(:macrocall, _JAX_REFUSED_FUNCTION, QuoteNode(r)) :
        haskey(s.written, r) ? copy(s.written[r]) : name
end

# `f(y) = ...`, which the host reads at each call: a mention of `f` writes what its
# body writes.
function _jax_local_writer!(s, ex, variables)
    signature = _jax_named_function(ex)
    inner = copy(variables)
    _each(p -> _jax_new_variables!(s, inner, Meta.isexpr(p, :kw) ? p.args[1] : p), signature.args[2:end])
    first_write = length(s.writes) + 1
    s.bodies += 1
    body = try
        _jax_inside!(() -> _jax_functions!(s, ex.args[2], _jax_scope_variables(s, inner, ex.args[2])), s.arms, s)
    finally
        s.bodies -= 1
    end
    known = collect(values(variables))
    f = get!(() -> _JaxVariable(signature.args[1], copy(s.loops), nothing), variables, signature.args[1]::Symbol)
    s.writers[f] =
        unique!(_JaxVariable[w.variable for w in @view(s.writes[first_write:end]) if w.variable in known])
    _jax_with_args(ex, Any[ex.args[1], body])
end

# `lhs = rhs`, `lhs += rhs` and `lhs .= rhs`. The right side is read in `around`.
function _jax_function_assignment!(s, ex, around, variables)
    lhs, rhs = ex.args
    name = Meta.isexpr(lhs, :(::)) ? lhs.args[1] : lhs
    if ex.head === :(=) && name isa Symbol && haskey(variables, name)
        v = variables[name]
        value = nothing
        if _jax_function_literal(rhs)
            rhs, reads, others = _jax_function_value!(s, rhs, around)
            now = _jax_moment(s)
            s.written[s.sources += 1] = rhs
            value = _JaxFunctionValue(now, now, s.sources, rhs, reads, others)
        elseif rhs isa Symbol && rhs in s.names && haskey(around, rhs)
            values = _jax_reaching_values(s, around[rhs], _jax_moment(s))
            rhs = _jax_functions!(s, rhs, around)
            now = _jax_moment(s)
            value = length(values) == 1 && only(values).ex !== nothing ?
                (o = only(values); _JaxFunctionValue(now, o.made, o.source, o.ex, o.reads, o.others)) :
                _jax_unknown_function(s, now, values)
        else
            held = _jax_held_functions!(s, _JaxFunctionValue[], ex.args[2], around)
            rhs = _jax_functions!(s, rhs, around)
            now = _jax_moment(s)
            name in s.names && (value = _jax_unknown_function(s, now, held))
        end
        lhs = _jax_typed_target!(s, lhs, v)
        value === nothing || push!(get!(() -> _JaxFunctionValue[], s.values, v), value)
        _jax_note_write!(s, v, :value, now)
        _jax_share!(variables, name, ex.args[2])
        return _jax_with_args(ex, Any[lhs, rhs])
    end
    rhs = _jax_functions!(s, rhs, around)
    dotted = _jax_dotted_store(ex)
    lhs = _jax_function_target!(s, lhs, variables, dotted)
    _jax_with_args(ex, Any[lhs, rhs])
end
function _jax_function_target!(s, target, variables, dotted)
    name = _jax_typed_name(target) ? target.args[1] : target
    if name isa Symbol
        haskey(variables, name) || return target
        v, now = variables[name], _jax_moment(s)
        name in s.names && push!(get!(() -> _JaxFunctionValue[], s.values, v), _jax_unknown_function(s, now, ()))
        _jax_note_write!(s, v, dotted ? :whole : :value, now)
        return dotted ? target : _jax_typed_target!(s, target, v)
    elseif Meta.isexpr(target, :(::))
        return _jax_with_args(target, Any[_jax_function_target!(s, target.args[1], variables, dotted); target.args[2:end]])
    elseif Meta.isexpr(target, (:tuple, :parameters))
        return _jax_with_args(target, Any[_jax_function_target!(s, t, variables, dotted) for t in target.args])
    elseif Meta.isexpr(target, (:ref, :.))
        root = target
        while Meta.isexpr(root, (:ref, :.))
            root = root.args[1]
        end
        args = Any[target.args[1]; _vector(a -> _jax_functions!(s, a, variables), Any, target.args[2:end])]
        root isa Symbol && haskey(variables, root) && _jax_note_write!(s, variables[root], dotted ? :whole : :entries)
        return _jax_with_args(target, args)
    end
    target
end
# A value that is no function itself, and may hold one: `Base.Fix2(f, 2.0)`.
_jax_unknown_function(s, now, held) = _JaxFunctionValue(now,
    isempty(held) ? now : argmin(m -> m.at, _JaxMoment[h.made for h in held]), 0, nothing,
    unique!(reduce(vcat, (h.reads for h in held); init = _JaxVariable[])), Set{Symbol}())
function _jax_held_functions!(s, held, ex, variables)
    Meta.isexpr(ex, :call) && s.callee(ex.args[1]) isa Type || return held
    for a in ex.args[2:end]
        if _jax_function_literal(a)
            reads = _JaxVariable[variables[n] for n in Emission.all_symbols!(Set{Symbol}(), a) if haskey(variables, n)]
            now = _JaxMoment(s.clock, copy(s.loops), copy(s.arms))
            push!(held, _JaxFunctionValue(now, now, 0, nothing, reads, Set{Symbol}()))
        elseif a isa Symbol && a in s.names && haskey(variables, a)
            append!(held, _jax_reaching_values(s, variables[a], _jax_moment(s)))
        else
            _jax_held_functions!(s, held, a, variables)
        end
    end
    held
end

# A call writes the arguments its function writes. A function it is given would read
# those while it runs.
function _jax_function_call!(s, ex, variables)
    head = ex.args[1]
    f = head isa Symbol && haskey(variables, head) ? nothing : s.callee(head)
    named = head isa Symbol ? head : Meta.isexpr(head, :.) && head.args[2] isa QuoteNode ? head.args[2].value : :none
    changes = named isa Symbol && endswith(String(named), '!')
    own, others = _JaxVariable[], _JaxVariable[]
    positional = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args[2:end])
    for (k, a) in enumerate(positional)
        a isa Union{Symbol,Expr} && !_jax_function_literal(a) || continue
        sure = f !== nothing && _jax_may_write(f, k, s.memo)
        sure || changes || head isa Symbol && haskey(s.writers, get(variables, head, nothing)) || continue
        append!(sure ? own : others, (variables[n] for n in _jax_sharing_names!(Set{Symbol}(), a)
                                      if haskey(variables, n)))
    end
    use_head() = head isa Symbol ? _jax_function_use!(s, head, variables) : _jax_functions!(s, head, variables)
    # The function runs after its arguments and reads what they wrote, but Julia takes the
    # one that its name has before them.
    renamed = head isa Symbol && _any_of(a -> _jax_rebinds(a, head), ex.args[2:end])
    args = Any[renamed ? use_head() : nothing]
    for a in ex.args[2:end]
        push!(args, a isa Symbol ? _jax_function_use!(s, a, variables; written = own) :
                    _jax_functions!(s, a, variables))
    end
    renamed || (args[1] = use_head())
    _each(v -> _jax_note_write!(s, v, :entries), own)
    _each(v -> _jax_note_write!(s, v, :entries), others)
    _jax_with_args(ex, args)
end

# The names whose array the value of `ex` may be, or hold a part of.
function _jax_sharing_names!(names, ex)
    ex isa Symbol && return push!(names, ex)
    ex isa Expr && !(ex.head in (:quote, :inert, :->, :function, :comprehension, :typed_comprehension,
                                 :generator)) || return names
    if ex.head === :call
        f = ex.args[1]
        f isa Symbol && Base.isoperator(f) && return names
        _each(a -> _jax_sharing_names!(names, a), @view ex.args[2:end])
    elseif ex.head === :ref
        _jax_sharing_names!(names, ex.args[1])
    elseif ex.head === :.
        ex.args[2] isa QuoteNode && _jax_sharing_names!(names, ex.args[1])
    else
        _each(a -> _jax_sharing_names!(names, a), ex.args)
    end
    names
end
function _jax_share!(variables, target, ex)
    from = _jax_sharing_names!(Set{Symbol}(), ex)
    for n in _jax_binder_names!(Set{Symbol}(), target), m in from
        haskey(variables, n) && haskey(variables, m) || continue
        a, b = _jax_shared_root(variables[n]), _jax_shared_root(variables[m])
        a === b || (a.root = b)
    end
end

# The values `v` may have at `now`: the last one given on every path there, those given
# since on some, and those a later part of a loop around `now` gave in the step before.
function _jax_reaching_values(s, v, now)
    all_values = get(s.values, v, _JaxFunctionValue[])
    within(a, b) = length(a) <= length(b) && a == @view b[1:length(a)]
    last = nothing
    for x in all_values
        x.given.at < now.at && within(x.given.arms, now.arms) && (last = x)
    end
    filter(all_values) do x
        x === last && return true
        x.given.at < now.at && return last === nothing || x.given.at > last.given.at
        any(l -> l in now.loops && !(l in v.loops) && (last === nothing || !(l in last.given.loops)),
            x.given.loops)
    end
end
# Whether what happens at `w` may do so after `made` and before `now`.
_jax_between(made, w, now) = made.at < w.at < now.at ||
    any(l -> l in now.loops && !(l in made.loops), w.loops) ||
    made.at > now.at && any(l -> l in now.loops && l in made.loops, w.loops)

# What a use of a local function becomes: the number of the function to write there, a
# refusal, or `nothing` where the function as it was made is right.
#
# A function of `prepare_data` reads its variables by name, in the present Python. That
# is right for a new value and for entries stored through the same name, wherever the
# function went, so no such use is refused. A function has no name there.
function _jax_replaced_function(s, u::_JaxFunctionUse)
    values, name = _jax_reaching_values(s, u.variable, u.moment), u.variable.name
    for value in values, v in value.reads, w in u.written
        _jax_shared_root(v) === _jax_shared_root(w) && !(s.host && v === w) || continue
        return string("the local function `", name, "` reads `", v.name, "`, which the call that `",
                      name, "` is passed to writes. JAX emission cannot give `", name,
                      "` the new values there")
    end
    changed, followed = nothing, s.host
    for value in values, v in value.reads, w in s.writes
        (w.kind === :value ? w.variable === v : _jax_shared_root(w.variable) === _jax_shared_root(v)) &&
            (u.later && w.moment.at > value.made.at || _jax_between(value.made, w.moment, u.moment)) || continue
        followed &= w.variable === v && w.kind !== :whole && !haskey(s.values, v)
        changed === nothing && (changed = v)
    end
    changed === nothing && return nothing
    refusal(why) = followed ? nothing :
        string("the local function `", name, "` reads `", changed.name, "`, which changes after `", name,
               "` is made, ", why, ". JAX emission cannot give `", name, "` the new value there: make ",
               "the function where it is used")
    length(values) == 1 || return refusal("and more than one function may have that name")
    value = only(values)
    value.ex === nothing && return refusal("and is part of another value")
    value.made.at < u.moment.at || return refusal("in a loop that makes it after its use")
    for v in value.reads
        get(u.variables, v.name, nothing) === v ||
            return refusal(string("and another `", v.name, "` hides the one it reads"))
        # A function it calls is another one by now.
        any(x -> _jax_between(value.made, x.given, u.moment), get(s.values, v, ())) &&
            return refusal(string("and it calls `", v.name, "`, which changes too"))
    end
    for n in value.others
        haskey(u.variables, n) && return refusal(string("and `", n, "` is another variable there"))
    end
    value.source
end
