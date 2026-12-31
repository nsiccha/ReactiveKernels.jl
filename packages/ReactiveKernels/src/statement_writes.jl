# A kernel's graph is pure: its statements pass values on, and the lowerings
# compute a value where and as often as they need it. What several cells or steps
# share is computed once, bound data at preparation, and `log.(exp.(w))` as `w`.
# So a statement writes only into arrays it makes itself, and a call of a kernel
# never changes its inputs. In
#
#     buf = copy(w)
#     s = begin buf[1] += 1.0; sum(buf) end
#
# `buf` would hold one number before `s` and another after it, and what reads it
# would depend on which came first. Such a statement is refused where it is written.
#
# A write is an assignment to an entry or a field, a dotted assignment, or a call
# `f!(a, …)`, which by Julia's convention writes into `a`, or into the argument
# after a function (`f!(g, a, …)`). A function that writes into an argument without
# saying so in its name is not found, and neither is an array that is reached
# through a function this file does not know. A write on one of the statement's paths
# counts, whichever path a call takes.

# Some calls share storage only for particular array types. Follow a mark
# for the result of a direct call on a port. If the mark reaches a write,
# the port's actual declaration can settle it when the kernel is built.
struct _PossibleAlias
    port::Symbol
    operation::Symbol
    callee::Union{Symbol,GlobalRef}
end
struct _AliasMarks
    names::Dict{_PossibleAlias,Symbol}
    sources::Dict{Symbol,_PossibleAlias}
end
_AliasMarks() = _AliasMarks(Dict{_PossibleAlias,Symbol}(), Dict{Symbol,_PossibleAlias}())

# A loop settles when another pass adds no names. Give the same possible
# alias the same name on every pass, including after a break or continue.
function _alias_mark!(marks::_AliasMarks, alias::_PossibleAlias)
    get!(marks.names, alias) do
        name = gensym(:alias)
        marks.sources[name] = alias
        name
    end
end

const _ARRAY_CONVERSIONS = (float, real, conj, complex, permutedims, Base.broadcastable, Base.materialize, values)

function _shares_declared_array(operation, @nospecialize(T))
    T <: Array || return false
    operation === :permutedims && return T <: Vector
    operation === :float && return T <: Array{<:AbstractFloat}
    operation === :complex && return T <: Array{<:Complex}
    operation in (:conj, :real) && return T <: Array{<:Real}
    operation in (:broadcastable, :materialize, :values)
end

function _kernel_check_declared_write(@nospecialize(actual), operation, port::Value, msg)
    actual === getglobal(Base, operation) || return nothing
    declaration = port.declaration
    declaration === nothing && return nothing
    _shares_declared_array(operation, declaration.type) && throw(ArgumentError(msg))
    nothing
end

# Refuse a write of `statement` into one of `values`; `holder(name)` says whose
# array it is. Refuse a draw from a random generator too (`statement_draws.jl`):
# `names` are those that stand for values, numbers included, not for functions.
function _check_statement_writes(statement, mod, values, holder;
                                 counters = (), names = values, checks = nothing, aliases = nothing)
    assignment, options = _kernel_recipe(statement)
    get(options, :effectful, false) === true && return nothing
    body = Meta.isexpr(assignment, :(=), 2) && !Meta.isexpr(assignment.args[1], (:ref, :., :call, :where)) ?
        assignment.args[2] : assignment
    # `Base.copy`, because the author's module may have a `copy` of its own.
    new_array(name) = string("Make the array and write into it in one statement, for example `y = begin a = Base.copy(",
        name, "); a[1] = 0.0; sum(a) end`.")
    message(name, advice) = string(
        "@kernel: `", _kernel_shown_statement(assignment), "` writes into `", name, "`, ", holder(name),
        ". The statements of a kernel are pure: a value is computed once and shared, so what reads `",
        name, "` could find it as it was before the write or after it. ", advice,
        _calls_own_writer(body, mod) ? string(" A call `f!(a, …)` counts as a write into `a`. If yours writes into ",
            "a later argument only, call it in a function whose name has no `!`.") : "")
    marks = aliases === nothing ? nothing : aliases.marks
    for name in _written_values(body, mod, values, counters; marks)
        alias = marks === nothing ? nothing : get(marks.sources, name, nothing)
        alias === nothing && throw(ArgumentError(message(name, new_array(name))))
        _symbol_in(alias.callee, names) || get!(aliases.written, alias, message(alias.port, new_array(alias.port)))
    end
    for f in (:copy, :similar)
        _calls_unqualified(body, f) || continue
        writes = _written_values(body, mod, values, counters; shadow = f)
        isempty(writes) && continue
        # If the call returns its input, this is the write to report. `f` may be a name of the
        # kernel, another function, or Julia's own under a name that can be assigned again.
        msg = message(first(writes), string("`", f, "` is not certain to be Julia's own here, so it could return its ",
            "argument and not a new array. Write `Base.", f, "` in place of `", f, "`."))
        f in names && throw(ArgumentError(msg))
        if checks === nothing
            # Defaults and methods of an object have a top-level owner or
            # explicit bindings. No surrounding local scope to inspect.
            bindings = _kernel_expansion_bindings(mod)
            owner = bindings !== nothing && haskey(bindings, f) ? nothing : mod
            _kernel_check_copy_binding(_kernel_name_value(mod, f), f, nothing, owner, msg)
        else
            get!(checks, f, msg)
        end
    end
    _check_statement_draws(assignment, body, mod, names)
end

_calls_unqualified(ex, f) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head === :call && ex.args[1] === f || _any_of(a -> _calls_unqualified(a, f), ex.args))

# A function around @kernel can supply its own copy or similar. A captured
# variable in a box can change after construction, even when it holds Base.copy
# now. Inspect the closure without calling the function that the author supplied.
function _kernel_check_copy_binding(@nospecialize(actual), name::Symbol, @nospecialize(reader), mod, msg)
    expected = getglobal(Base, name)
    actual === expected || throw(ArgumentError(msg))
    # A global leaves no field in the closure. It too must stay fixed.
    if reader === nothing || fieldcount(typeof(reader)) == 0
        mod === nothing || _kernel_global_binding(mod, name; constant = true) === expected ||
            throw(ArgumentError(msg))
    elseif _any_field(T -> T === Core.Box, typeof(reader))
        throw(ArgumentError(msg))
    end
    nothing
end

# Whether `ex` calls a function `f!` that is not one of Julia's own.
_calls_own_writer(ex, mod) = ex isa Expr && (_any_of(a -> _calls_own_writer(a, mod), ex.args) ||
    ex.head in (:call, :.) && _is_writing_name(ex.args[1]) && !_is_julias(_written_callee(mod, ex.args[1])))
_is_julias(f) = f isa Function && _module_root(_parentmodule(f)) in (Base, Core, LinearAlgebra, Random)

# A declared integer takes one entry, just like a loop counter. It can select
# an array to write into even when the integer itself cannot be written into.
function _check_kernel_writes(statements, mod, declarations, checks)
    arrays, counters = Set{Symbol}(), Set{Symbol}()
    for (name, annotation) in declarations
        T = _written_callee(mod, annotation)
        _is_bits_type(T) || push!(arrays, name)
        T isa Type && T <: Integer && push!(counters, name)
    end
    made = _made_names(statements, mod)
    names = union(made, Set{Symbol}(name for (name, _) in declarations))
    aliases = (; marks = _AliasMarks(), written = Dict{_PossibleAlias,String}())
    for statement in statements
        _kernel_is_line(statement) || _check_statement_writes(statement, mod, union(arrays, made), name ->
            name in made ? "which another statement makes" : "an input of the kernel"; names, counters, checks, aliases)
    end
    aliases.written
end

_is_bits_type(T) = T isa Type && isbitstype(T)

# The default values of the arguments. Each is computed at a call from the arguments
# before it, so a write into one of those changes an input as well.
function _check_default_arguments(signature, mod, checks = nothing)
    arrays, before = Set{Symbol}(), Set{Symbol}()
    arguments = Any[]
    keywords = Any[]
    for argument in signature.args[2:end]
        Meta.isexpr(argument, :parameters) ? append!(keywords, argument.args) : push!(arguments, argument)
    end
    for raw in [arguments; keywords]
        argument = _kernel_signature_argument(raw)
        argument.has_default && _check_statement_writes(
            Expr(:(=), argument.name, argument.default_expr), mod, arrays, name -> "an argument of the kernel";
            names = before, checks)
        push!(before, argument.name)
        _is_bits_type(_written_callee(mod, argument.type_expr)) || push!(arrays, argument.name)
    end
end

# The names that statements assign, and the arrays that their loops write.
function _made_names(statements, mod)
    names = Set{Symbol}()
    for statement in statements
        assignment, _ = _kernel_recipe(statement)
        Meta.isexpr(assignment, :(=), 2) && _kernel_assignment_names!(names, assignment.args[1])
        union!(names, _loop_outputs(assignment, mod))
    end
    names
end
# The arrays that an `@plate for` or `@scan` statement makes: `out` of each `out[i] = …`.
function _loop_outputs(ex, mod)
    names = Symbol[]
    _kernel_is_plate_loop(mod, ex) || _kernel_is_scan_loop(mod, ex) || return names
    loop = ex.args[end]
    Meta.isexpr(loop, :block) && !isempty(loop.args) && (loop = last(loop.args))
    Meta.isexpr(loop, :for, 2) || return names
    indices = _kernel_loop_variables(loop.args[1])
    for statement in (Meta.isexpr(loop.args[2], :block) ? loop.args[2].args : loop.args[2:2])
        Meta.isexpr(statement, :(=), 2) || continue
        target = statement.args[1]
        Meta.isexpr(target, :(::), 2) && (target = target.args[1])
        Meta.isexpr(target, :ref, 2) || continue
        name, index = target.args[1], target.args[2]
        name isa Symbol && _symbol_in(index, indices) && push!(names, name)
    end
    names
end

# The names of `values` that `statement` writes into, on one of its paths, in the
# order of the writes: through the name itself, a second name (`b = buf`) or a view.
# `counters` are names known to take one entry when used as indices.
function _written_values(statement, mod, names, counters = (); shadow = nothing, marks = nothing)
    values = _symbol_set(names)
    found, scope = Symbol[], _StatementScope(statement, shadow, marks)
    union!(scope.counters, counters)
    _follow_writes!(found, statement, mod, values, scope)
    unique!(found)
end

# A local function can write into its arguments, and can leave an outer
# variable referring to one of them or to another array in its scope.
const _Rebinding = Tuple{Symbol,Vector{Symbol},Vector{Int}}
struct _StatementFunction
    writes::Vector{Int}
    changes::Vector{_Rebinding}
end
_StatementFunction(writes) = _StatementFunction(writes, _Rebinding[])
_combined(a::_StatementFunction, b::_StatementFunction) = a === b ? a :
    _StatementFunction(union(a.writes, b.writes), union(a.changes, b.changes))

# Only a splatted call needs the individual arguments. Index by the identity
# of a tuple's list of arrays. Aliases keep that list, joins make a new one.
const _SplatEntries = IdDict{Vector{Symbol},Vector{Vector{Symbol}}}
_has_statement_splat(ex) = ex isa Expr && (ex.head === :(...) || _any_of(_has_statement_splat, ex.args))

# What the names a statement assigns stand for at a point of it.
struct _StatementScope
    arrays::Dict{Symbol,Vector{Symbol}}    # the values whose array it is or views, none for a new one
    functions::Dict{Symbol,_StatementFunction}
    splats::Union{Nothing,_SplatEntries}
    shadow::Union{Nothing,Symbol}           # an outer name that might mean another function
    marks::Union{Nothing,_AliasMarks}
    counters::Set{Symbol}                  # single-entry indices
    dotted::Bool                           # below `@.`
    views::Bool                            # below `@views`
    repeated::Bool                         # in a later pass over a loop
    left::Vector{_StatementScope}              # where a `break` or `continue` left the loop's body
end
_StatementScope(statement, shadow, marks) = _StatementScope(Dict{Symbol,Vector{Symbol}}(), Dict{Symbol,_StatementFunction}(),
                            _has_statement_splat(statement) ? _SplatEntries() : nothing, shadow, marks, Set{Symbol}(),
                            false, false, false, _StatementScope[])
_inner_scope(s::_StatementScope; repeated = s.repeated, left = s.left) =
    _StatementScope(copy(s.arrays), copy(s.functions), s.splats, s.shadow, s.marks,
                    copy(s.counters), s.dotted, s.views, repeated, left)
_named_arrays(scope::_StatementScope, values::Set{Symbol}, name) = get(() -> name in values ? Symbol[name] : Symbol[], scope.arrays, name)

# Array lists are read-only after binding. Distinct empty lists mark a local
# `copy = Base.copy` or `similar = Base.similar`. Reassignment or a join
# gives the name a different list and drops the proof.
const _LOCAL_ALLOCATORS = (copy = Symbol[], similar = Symbol[])
function _base_allocator(value, name, mod, values, scope)
    expected = getglobal(Base, name)
    value === expected || value === GlobalRef(Base, name) ||
        Meta.isexpr(value, :., 2) && value.args[1] === :Base &&
        !haskey(scope.arrays, :Base) && !(:Base in values) && _written_callee(mod, value) === expected
end

# After `parts` of which one has run, or `perhaps` none: a name stands for what any
# of them left it.
function _join_scopes!(scope::_StatementScope, values::Set{Symbol}, parts::_StatementScope...; perhaps::Bool)
    isempty(parts) && return nothing
    before = copy(scope.arrays)
    changed = Set{Symbol}()
    for part in parts, (name, arrays) in part.arrays
        get(before, name, nothing) === arrays || push!(changed, name)
    end
    for name in changed
        known = get(() -> name in values ? Symbol[name] : Symbol[], before, name)
        joined = perhaps ? known : Symbol[]
        for part in parts
            joined = union(joined, get(part.arrays, name, known))
        end
        scope.arrays[name] = joined
    end
    for part in parts
        mergewith!(_combined, scope.functions, part.functions)
    end
    nothing
end
# In `part`, the names of its own stand again for what they are in `scope` around it.
function _drop_names!(part::_StatementScope, scope::_StatementScope, own)
    for name in own
        haskey(scope.arrays, name) ? (part.arrays[name] = scope.arrays[name]) : delete!(part.arrays, name)
        haskey(scope.functions, name) ? (part.functions[name] = scope.functions[name]) : delete!(part.functions, name)
    end
    part
end
# The names that `local` declares in `ex`, but not in a scope inside it.
function _local_names!(names, ex)
    ex isa Expr || return names
    if ex.head === :local
        foreach(a -> _kernel_collect_binders!(names, Meta.isexpr(a, :(=)) ? a.args[1] : a), ex.args)
    elseif ex.head in (:block, :if, :elseif, :&&, :||)
        foreach(a -> _local_names!(names, a), ex.args)
    end
    names
end
# Whether what follows `ex` never runs after it.
_leaves(ex) = Meta.isexpr(ex, (:return, :break, :continue)) ||
    Meta.isexpr(ex, :call) && _symbol_in(_called_name(ex.args[1]), (:error, :throw, :rethrow)) ||
    Meta.isexpr(ex, :block) && _any_of(_leaves, ex.args) ||
    Meta.isexpr(ex, (:if, :elseif), 3) && _leaves(ex.args[2]) && _leaves(ex.args[3])

# Records the writes of `ex` in `found`, and gives the values whose array the
# value of `ex` is or views.
function _follow_writes!(found, ex, mod, values, scope::_StatementScope)
    follow(part, inner = scope) = _follow_writes!(found, part, mod, values, inner)::Vector{Symbol}
    ex isa Symbol && return _named_arrays(scope, values, ex)
    ex isa Expr || return Symbol[]
    head, args = ex.head::Symbol, ex.args::Vector{Any}
    head in (:quote, :inert) && return Symbol[]
    # Names of their own, for a test `isa Symbol` says nothing about the next `args[1]`.
    place, value = get(args, 1, nothing), get(args, 2, nothing)
    if head === :block || head === :return
        arrays = Symbol[]
        for a in args
            a isa LineNumberNode || (arrays = follow(a))
        end
        return arrays
    elseif head === :break || head === :continue
        push!(scope.left, _inner_scope(scope))
        return Symbol[]
    elseif _is_function_expression(ex)
        _follow_function!(found, ex, mod, values, scope)
        return Symbol[]
    elseif head === :(=) && place isa Symbol && _is_function_expression(_without_macros(value))
        written = _follow_function!(found, _without_macros(value), mod, values, scope)
        scope.arrays[place] = Symbol[]
        scope.functions[place] = written
        return Symbol[]
    elseif head === :(=) && place isa Symbol && value isa Symbol && haskey(scope.functions, value)
        scope.arrays[place] = Symbol[]
        scope.functions[place] = scope.functions[value]
        return Symbol[]
    elseif head === :(=) && Meta.isexpr(args[1], :tuple) && Meta.isexpr(args[2], :tuple, length(args[1].args)) &&
            !_any_of(side -> _any_of(a -> Meta.isexpr(a, (:(...), :parameters)), side.args), args)
        _assign_tuple!(found, place, value, mod, values, scope)
        return Symbol[]
    elseif head === :(=)
        arrays, one = follow(args[2]), _is_one_index(args[2], scope.counters)
        if _symbol_in(place, (:copy, :similar)) && _base_allocator(value, place, mod, values, scope)
            arrays = getfield(_LOCAL_ALLOCATORS, place)
        end
        _assign_array!(found, args[1], arrays, mod, values, scope)
        one && place isa Symbol && push!(scope.counters, place)
        return arrays
    elseif _kernel_is_assign_head(head)
        follow(args[2])
        if place isa Symbol && !startswith(String(head), ".") && !scope.dotted
            scope.arrays[place] = Symbol[]
        else
            append!(found, _place_arrays!(found, args[1], mod, values, scope))
        end
        return Symbol[]
    elseif head === :tuple
        return _follow_tuple!(found, ex, mod, values, scope)
    elseif head in (:if, :elseif)
        follow(args[1])
        parts = [_inner_scope(scope) for _ in args[2:end]]
        # In a loop: for a splatted call, the type of the union is not known.
        arrays = Symbol[]
        for (a, part) in _zip(args[2:end], parts)
            union!(arrays, follow(a, part))
        end
        staying = [part for (a, part) in _zip(args[2:end], parts) if !_leaves(a)]
        _join_scopes!(scope, values, staying...; perhaps = length(args) == 2)
        return arrays
    elseif head in (:&&, :||)
        first_arrays, part = follow(args[1]), _inner_scope(scope)
        arrays = union(first_arrays, follow(args[2], part))
        _leaves(args[2]) || _join_scopes!(scope, values, part; perhaps = true)
        return arrays
    elseif head === :try
        # The handler runs after some part of the body.
        body, handler = _inner_scope(scope), _inner_scope(scope)
        arrays = follow(args[1], body)
        _join_scopes!(handler, values, body; perhaps = true)
        value isa Symbol && (handler.arrays[value] = Symbol[])
        arrays = union(arrays, follow(args[3], handler))
        _join_scopes!(scope, values, (_leaves(args[3]) ? (body,) : (body, handler))...; perhaps = false)
        foreach(follow, args[4:end])
        return arrays
    elseif head in (:for, :while, :generator)
        return _follow_loop!(found, ex, mod, values, scope)
    elseif head === :let
        inner = _inner_scope(scope)
        bindings = Meta.isexpr(args[1], :block) ? args[1].args : args[1:1]
        own = Set{Symbol}()
        for b in bindings
            follow(b, inner)
            _kernel_collect_binders!(own, Meta.isexpr(b, :(=)) ? b.args[1] : b)
        end
        arrays = follow(args[2], inner)
        _drop_names!(inner, scope, _local_names!(own, args[2]))
        merge!(scope.arrays, inner.arrays)
        merge!(scope.functions, inner.functions)
        return arrays
    elseif head === :do
        return _follow_call!(found, args[1], args[2], mod, values, scope)
    elseif head === :call
        return _follow_call!(found, ex, nothing, mod, values, scope)
    elseif head === :. && Meta.isexpr(last(args), :tuple)
        _follow_call!(found, Expr(:call, args[1], last(args).args...), nothing, mod, values, scope)
        return Symbol[]
    elseif head === :.
        return length(args) == 2 ? follow(args[1]) : Symbol[]    # a field, or an operator (`.+`)
    elseif head === :ref
        return _follow_index!(found, args[1], args[2:end], mod, values, scope; view = scope.views)
    elseif head === :(::) || head === Symbol("'")
        return follow(args[1])
    elseif head === :macrocall
        foreach(name -> scope.arrays[name] = Symbol[], _loop_outputs(ex, mod))
        name = _called_name(args[1])
        inner = _StatementScope(scope.arrays, scope.functions, scope.splats, scope.shadow, scope.marks, scope.counters,
                            scope.dotted || _symbol_in(name, (Symbol("@."), Symbol("@__dot__"))),
                            scope.views || _symbol_in(name, (Symbol("@view"), Symbol("@views"))), scope.repeated, scope.left)
        arrays = Symbol[]
        for a in args[3:end]
            arrays = follow(a, inner)
        end
        return _symbol_in(name, _TRANSPARENT_MACROS) ? arrays : Symbol[]
    end
    foreach(follow, args)
    Symbol[]
end
# An assignment-like head: `=` or an augmented `op=` (`+=`, `-=`, `.=`, …), but
# NOT a comparison that merely ends in `=` (`==`, `<=`, `===`, `.==`, …).
function _kernel_is_assign_head(h)
    h isa Symbol || return false
    s = String(h)
    endswith(s, "=") || return false
    h in (:(==), :(!=), :(<=), :(>=), :(===), :(!==),
          :(.==), :(.!=), :(.<=), :(.>=)) && return false
    true
end

const _TRANSPARENT_MACROS = Symbol.(("@view", "@views", "@inbounds", "@fastmath", "@inline", "@noinline"))
function _without_macros(ex)
    while Meta.isexpr(ex, :macrocall) && length(ex.args) == 3 && _symbol_in(_called_name(ex.args[1]), _TRANSPARENT_MACROS)
        ex = ex.args[3]
    end
    ex
end
# Whether the index `i` takes one entry, as far as its spelling says.
function _is_one_index(i, counters)
    i isa Symbol && return i in counters || i in (:end, :begin)
    Meta.isexpr(i, :call) || return i isa Integer
    called = _called_name(i.args[1])
    _symbol_in(called, (:length, :firstindex, :lastindex)) || called === :size && length(i.args) == 3 ||
        _symbol_in(called, (:+, :-, :*, :÷, :%, :div, :rem, :mod, :mod1, :min, :max)) &&
        _all_of(a -> _is_one_index(a, counters), i.args[2:end])
end

# In (b[1], b) = (v, x), Julia binds b to x before the indexed store.
# In (b[1], b) = (v, copy(x)), the call is saved in a temporary and b
# is assigned only after the store. A swap must use both old values too.
function _assign_tuple!(found, lhs, rhs, mod, values, scope)
    targets, sources = lhs.args, rhs.args
    early = BitSet()
    if !scope.dotted && _any_of(t -> t isa Expr, targets) && !_any_of(a -> Meta.isexpr(a, :(=)), sources)
        assigned = _kernel_mentioned_names!(Set{Symbol}(), lhs)
        later = Set{Symbol}()
        for i in reverse(eachindex(targets))
            t, s = targets[i], sources[i]
            t isa Symbol && !(t in later) && !(s isa Expr) && !(s isa Symbol && s in assigned) && push!(early, i)
            _kernel_mentioned_names!(later, s)
        end
    end
    given = Vector{Symbol}[]
    for (k, a) in enumerate(sources)
        item = Meta.isexpr(a, :(=), 2) ? a.args[2] : a
        push!(given, _follow_writes!(found, item, mod, values, scope))
        k in early && _assign_array!(found, targets[k], given[k], mod, values, scope)
    end
    for (k, a) in enumerate(targets)
        k in early || _assign_array!(found, a, given[k], mod, values, scope)
    end
end

# A tuple keeps its entries. For a known position in a literal, only the
# selected entry can be the result, but every entry is evaluated in order.
function _follow_tuple!(found, ex, mod, values, scope, index = nothing)
    args = ex.args::Vector{Any}
    if length(args) == 1 && Meta.isexpr(args[1], :parameters)
        args = args[1].args::Vector{Any}
    end
    position = index === :begin ? 1 : index === :end ? length(args) : index
    known = position isa Integer && !_any_of(a -> Meta.isexpr(a, (:(...), :parameters)), args)
    entries = scope.splats !== nothing && index === nothing &&
        !_any_of(a -> Meta.isexpr(a, :(...)), args) ? Vector{Symbol}[] : nothing
    arrays = Symbol[]
    for (k, a) in enumerate(args)
        # A named tuple's labels do not bind names in the statement.
        item = Meta.isexpr(a, (:(=), :kw), 2) ? a.args[2] : a
        own = _follow_writes!(found, Meta.isexpr(item, :(...)) ? item.args[1] : item, mod, values, scope)::Vector{Symbol}
        entries === nothing || push!(entries, own)
        (!known || k == position) && append!(arrays, own)
    end
    entries === nothing || (scope.splats[arrays] = entries)
    unique!(arrays)
end

# Brackets and getindex take the same entries. An array of indices takes a
# fresh slice, except where @view or @views changes the brackets into a view.
function _follow_index!(found, source, indices, mod, values, scope; view = false)
    arrays = Meta.isexpr(source, :tuple) && length(indices) == 1 ?
        _follow_tuple!(found, source, mod, values, scope, only(indices)) :
        _follow_writes!(found, source, mod, values, scope)
    _each(i -> _follow_writes!(found, i, mod, values, scope), indices)
    view || _all_of(i -> _is_one_index(i, scope.counters), indices) ? arrays : Symbol[]
end

function _follow_loop!(found, ex, mod, values, scope)
    head = ex.head
    ranges = head === :for ? ex.args[1:1] : head === :generator ? ex.args[2:end] : Any[]
    body = head === :generator ? ex.args[1] : ex.args[2]
    function pass!(inner)
        for range in ranges, r in (Meta.isexpr(range, (:block, :filter)) ? range.args : (range,))
            Meta.isexpr(r, :(=), 2) ? _loop_variable!(found, r.args..., mod, values, inner) :
                _follow_writes!(found, r, mod, values, inner)
        end
        head === :while && _follow_writes!(found, ex.args[1], mod, values, inner)
        _follow_writes!(found, body, mod, values, inner)
    end
    head === :generator && (pass!(_inner_scope(scope)); return Symbol[])
    own = head === :for ? _local_names!(_bound_names(ranges), body) : _local_names!(Set{Symbol}(), body)
    # What the names stand for before a pass: what they did before the loop, or what
    # an earlier pass left them. Loops inside repeat for the first pass alone.
    start, parts = scope, _StatementScope[]
    while true
        inner = _inner_scope(start; repeated = scope.repeated || start !== scope, left = _StatementScope[])
        pass!(inner)
        after = _inner_scope(start)
        parts = [_drop_names!(part, scope, own) for part in [inner; inner.left]]
        _join_scopes!(after, values, parts...; perhaps = true)
        settled = all(((name, arrays),) -> arrays ⊆ _named_arrays(start, values, name), after.arrays)
        start = after
        (settled || scope.repeated) && break
    end
    _join_scopes!(scope, values, parts...; perhaps = !(head === :for && _runs(ex.args[1])))
    Symbol[]
end
# Whether a loop over `range` surely runs, as far as its spelling says.
_runs(range) = Meta.isexpr(range, :block) ? _all_of(_runs, range.args) : Meta.isexpr(range, :(=), 2) && _is_filled(range.args[2])
_is_filled(range) = Meta.isexpr(range, (:tuple, :vect)) ? !isempty(range.args) :
    Meta.isexpr(range, :call, 3) && _called_name(range.args[1]) === :(:) && _all_of(a -> a isa Integer, range.args[2:3]) && range.args[2] <= range.args[3]
# The names that the headers of a loop bind.
function _bound_names(ranges)
    names = Set{Symbol}()
    for range in ranges, r in (Meta.isexpr(range, :block) ? range.args : (range,))
        Meta.isexpr(r, :(=), 2) && _kernel_collect_binders!(names, r.args[1])
    end
    names
end
function _loop_variable!(found, target, range, mod, values, scope)
    follow(part) = _follow_writes!(found, part, mod, values, scope)::Vector{Symbol}
    assign!(name, arrays) = _assign_array!(found, name, arrays, mod, values, scope)
    called = Meta.isexpr(range, :call) ? _called_name(range.args[1]) : nothing
    parts = Meta.isexpr(range, :call) ? range.args[2:end] : Any[]
    if Meta.isexpr(target, :tuple, 2) && _symbol_in(called, (:enumerate, :pairs)) && length(parts) == 1
        # A position, and the entry there.
        assign!(target.args[1], Symbol[])
        assign!(target.args[2], follow(parts[1]))
    elseif Meta.isexpr(target, :tuple, length(parts)) && called === :zip
        for (k, name) in enumerate(target.args)
            assign!(name, follow(parts[k]))
        end
    elseif Meta.isexpr(range, (:tuple, :vect))
        # Each of some arrays in turn.
        arrays = Symbol[]
        for a in range.args
            union!(arrays, follow(a))
        end
        assign!(target, arrays)
    else
        # An entry of the range, or what it views (`eachcol(buf)`).
        assign!(target, follow(range))
    end
    counter = _counter_name(target, range)
    counter isa Symbol && push!(scope.counters, counter)
    nothing
end
# The name in `target` that counts, where `target` takes the entries of `range` in
# turn, or `nothing`.
function _counter_name(target, range)
    Meta.isexpr(range, :call) || return nothing
    args = range.args::Vector{Any}
    called, n = _called_name(args[1]), length(args) - 1
    if _symbol_in(called, (:enumerate, :pairs)) && n == 1
        Meta.isexpr(target, :tuple, 2) || return nothing
        target = target.args[1]
    elseif !(_symbol_in(called, (:(:), :eachindex)) || called === :axes && n == 2)
        return nothing
    end
    Meta.isexpr(target, :(::), 2) && (target = target.args[1])
    target isa Symbol ? target : nothing
end
# What the parameters of the function `given` take the entries of, in their order,
# where `f`, the function that `call` calls, is known to call it on the entries of the
# other arguments. A `do` block is not among the arguments.
function _entry_ranges(f, call, given)
    ranges = Any[]
    f === nothing && return ranges
    if f === scan
        push!(ranges, nothing)    # the carry
    elseif f !== plate && !_any_of(g -> g === f, _ENTRYWISE_FUNCTIONS)
        return ranges
    end
    for a in (call.args::Vector{Any})[2:end]
        Meta.isexpr(a, :(...)) && break
        a === given || Meta.isexpr(a, (:kw, :parameters)) || push!(ranges, a)
    end
    ranges
end
# The parameters of a function that count, where they take the entries of `ranges`.
function _counting_parameters(head, ranges)
    names, k = Symbol[], 0
    for parameter in _parameter_list(head)
        (parameter isa LineNumberNode || Meta.isexpr(parameter, :parameters)) && continue
        (k += 1) <= length(ranges) || break
        name = _counter_name(parameter, ranges[k])
        name isa Symbol && push!(names, name)
    end
    names
end
_parameter_list(head) = Meta.isexpr(head, :call) ? head.args[2:end] :
    Meta.isexpr(head, (:tuple, :block)) ? head.args : Any[head]

# A function written in the statement: `x -> …`, `function (x) … end`, `f(x) = …`.
_is_function_expression(ex) = Meta.isexpr(ex, :->, 2) || Meta.isexpr(ex, :function, 2) ||
    Meta.isexpr(ex, :(=), 2) && _is_function_head(ex.args[1])
_is_function_head(target) = Meta.isexpr(target, (:call, :where)) ||
    Meta.isexpr(target, :(::)) && _is_function_head(target.args[1])
# Follow the function without applying its changes to the caller until a call.
# The parameters take the entries of `ranges`, as far as that is known.
function _follow_function!(found, ex, mod, values, scope, ranges = Any[])
    head = ex.args[1]
    while Meta.isexpr(head, (:where, :(::))) && head.args[1] isa Expr
        head = head.args[1]
    end
    name = Meta.isexpr(head, :call) && ex.head !== :-> && head.args[1] isa Symbol ? head.args[1]::Symbol : nothing
    name === nothing || (scope.arrays[name] = Symbol[])
    parameters = _parameter_list(head)
    inner = _inner_scope(scope; left = _StatementScope[])
    marks, writes = Symbol[], Symbol[]
    private = _local_names!(Set{Symbol}(), ex.args[2])
    for (position, parameter) in enumerate(filter(p -> !(p isa LineNumberNode), parameters))
        # Keywords follow a semicolon, which makes a block of `(x; n) -> …`.
        keyword = Meta.isexpr(parameter, :parameters) || Meta.isexpr(head, :block) && position > 1
        own = Symbol[]
        for p in (Meta.isexpr(parameter, :parameters) ? parameter.args : (parameter,))
            while Meta.isexpr(p, (:kw, :(=), :(...)))
                length(p.args) == 2 && _follow_writes!(writes, p.args[2], mod, values, inner)
                p = p.args[1]
            end
            Meta.isexpr(p, :(::), 1) || append!(own, _kernel_collect_binders!(Set{Symbol}(), p))
        end
        keyword || push!(marks, gensym(:parameter))
        union!(private, own)
        foreach(name -> inner.arrays[name] = keyword ? Symbol[] : Symbol[last(marks)], own)
        setdiff!(inner.counters, own)
    end
    union!(inner.counters, _counting_parameters(head, ranges))
    _follow_writes!(writes, ex.args[2], mod, values, inner)
    append!(found, filter(name -> !(name in marks), writes))
    positions = Int[k for (k, mark) in enumerate(marks) if mark in writes]
    changes = _Rebinding[]
    for (key, after) in inner.arrays
        key in private && continue
        after === get(scope.arrays, key, nothing) && continue
        # Rebinding a local copy or similar can lose the proof of its identity.
        isempty(after) && !(key in (:copy, :similar)) && continue
        push!(changes, (key, setdiff(after, marks), Int[k for (k, mark) in enumerate(marks) if mark in after]))
    end
    effect = _StatementFunction(positions, changes)
    # Another method of a function adds to what it writes.
    name === nothing || (scope.functions[name] = _combined(get(scope.functions, name, effect), effect))
    effect
end

# `target = value`, where `arrays` are those of the value, or of what it is an entry of.
function _assign_array!(found, target, arrays, mod, values, scope)
    if target isa Symbol && !scope.dotted
        scope.arrays[target] = arrays
        delete!(scope.functions, target)
        delete!(scope.counters, target)
    elseif Meta.isexpr(target, (:tuple, :parameters))
        _each(a -> _assign_array!(found, a, arrays, mod, values, scope), target.args)
    elseif Meta.isexpr(target, (:(::), :(...)))
        # What `(a, rest...) = x` leaves for `rest` is new.
        _assign_array!(found, target.args[1], target.head === :(...) ? Symbol[] : arrays, mod, values, scope)
    else
        append!(found, _place_arrays!(found, target, mod, values, scope))
    end
    nothing
end
# The arrays that an assignment to the place `target` writes into.
function _place_arrays!(found, target, mod, values, scope)
    while Meta.isexpr(target, (:ref, :., :(::)))
        # In (a, b)[2][i] = v the inner index selects the array being changed.
        Meta.isexpr(target, :ref, 2) && Meta.isexpr(target.args[1], :tuple) && break
        target.head === :ref && _each(i -> _follow_writes!(found, i, mod, values, scope), target.args[2:end])
        target = target.args[1]
    end
    _follow_writes!(found, target, mod, values, scope)::Vector{Symbol}
end

# A call, with its `do` block if present.
function _follow_call!(found, call, block, mod, values, scope)
    callee = call.args[1]
    # Computing the function can write or bind a name its arguments use.
    # A literal function's body runs only after the arguments are evaluated.
    literal = _is_function_expression(callee)
    callee isa Expr && !literal && _follow_writes!(found, callee, mod, values, scope)
    binding = _symbol_get(scope.arrays, callee, nothing)
    effect = _symbol_get(scope.functions, callee, nothing)
    f = _called_function(callee, mod, values, scope)
    passed = block === nothing ? nothing :
        _follow_function!(found, block, mod, values, scope, _entry_ranges(f, call, block))
    if passed === nothing
        if f === getindex && length(call.args) >= 2
            return _follow_index!(found, call.args[2], call.args[3:end], mod, values, scope)
        elseif (f === first || f === last || f === only) && length(call.args) == 2
            # first(a, n) and last(a, n) make a new collection.
            index = f === last ? :end : :begin
            return _follow_index!(found, call.args[2], (index,), mod, values, scope)
        end
    end
    arrays = passed === nothing ? Vector{Symbol}[] : [Symbol[]]
    splat = 0
    for a in call.args[2:end]
        if isempty(arrays) && !Meta.isexpr(a, (:kw, :parameters))
            passed = _passed_function!(found, a, call, mod, values, scope)
            passed === nothing || (push!(arrays, Symbol[]); continue)
        end
        spread = Meta.isexpr(a, :(...))
        item = spread ? a.args[1] : Meta.isexpr(a, :kw) ? a.args[2] : a
        own = _follow_writes!(found, item, mod, values, scope)::Vector{Symbol}
        Meta.isexpr(a, (:kw, :parameters)) && continue
        if spread
            entries = get(scope.splats, own, nothing)
            entries === nothing || (append!(arrays, entries); continue)
            splat == 0 && (splat = length(arrays) + 1)
        end
        push!(arrays, own)
    end
    # An unknown number of arguments can shift every position from here on.
    uncertain = splat
    argument(k) = 0 < uncertain <= k ? union(Symbol[], arrays[uncertain:end]...) :
        checkbounds(Bool, arrays, k) ? arrays[k] : Symbol[]
    write!(k) = (a = argument(k); append!(found, a); a)
    function apply!(effect, offset = 0)
        for k in effect.writes
            write!(k + offset)
        end
        for (key, captured, positions) in effect.changes
            # The function may have been defined before this outer variable.
            haskey(scope.arrays, key) || continue
            extra = union(scope.arrays[key], captured)
            for k in positions
                union!(extra, argument(k + offset))
            end
            scope.arrays[key] = extra
        end
    end
    if literal
        apply!(_follow_function!(found, callee, mod, values, scope))
        return Symbol[]
    elseif binding !== nothing
        effect === nothing || apply!(effect)
        # A local binding inside the statement hides the one the kernel's
        # construction can see. Only its assignment can justify the write.
        if _symbol_in(callee, (:copy, :similar)) && binding !== getfield(_LOCAL_ALLOCATORS, callee)
            return argument(1)
        end
        return Symbol[]
    elseif isempty(arrays)
        return Symbol[]
    elseif callee isa Symbol && callee === scope.shadow
        return arrays[1]
    end
    f isa KernelSpec && return Symbol[]
    if f !== nothing && _any_of(g -> g === f, _ENTRYWISE_FUNCTIONS)
        passed === nothing || apply!(passed, 1)
        return Symbol[]
    end
    _is_writing_name(callee) && return write!(_written_argument(f, call, length(arrays), passed !== nothing))
    # A selection can hand any of its alternatives on. A conversion can
    # return its operand unchanged when it already has the requested type.
    if f === ifelse && length(arrays) == 3
        return union(arrays[2], arrays[3])
    elseif (f === oftype || f === convert) && length(arrays) == 2
        return arrays[2]
    elseif f === something || f === coalesce
        return union(Symbol[], arrays...)
    elseif length(arrays) == 1 && f === (*)
        # Unary * of a matrix.
        return arrays[1]
    elseif scope.marks !== nothing && length(call.args) == 2 && _any_of(g -> g === f, _ARRAY_CONVERSIONS)
        # An intervening call can change both rank and element type. In
        # particular permutedims(reshape(x, m, n)) gives a new matrix.
        arg = call.args[2]
        arg isa Symbol && arg in values && !haskey(scope.arrays, arg) || return Symbol[]
        op = _nameof(f)
        alias = _PossibleAlias(arg, op, callee isa Symbol ? callee : GlobalRef(Base, op))
        return Symbol[_alias_mark!(scope.marks, alias)]
    end
    # The array follows a type in `reinterpret(T, a)`.
    f !== nothing && _any_of(g -> g === f, _VIEWING_FUNCTIONS) ? arrays[passed === nothing ? 1 : end] : Symbol[]
end
# What `callee` names outside the statement and its values, or `nothing`.
_called_function(callee, mod, values::Set{Symbol}, scope) =
    callee isa Symbol && (haskey(scope.arrays, callee) || callee in values) ? nothing : _written_callee(mod, callee)
_positional_count(call) = _count_of(a -> !Meta.isexpr(a, (:kw, :parameters)), call.args) - 1
# The positions that a function writes into which is passed as `a`, the first argument
# of `call`, or `nothing` for another value.
function _passed_function!(found, a, call, mod, values::Set{Symbol}, scope)
    _is_function_expression(a) && return _follow_function!(found, a, mod, values, scope,
        _entry_ranges(_called_function(call.args[1], mod, values, scope), call, a))
    a isa Symbol && haskey(scope.arrays, a) && return get(scope.functions, a, nothing)
    # Named by a Symbol, `M.f` or a GlobalRef, or the function itself.
    (a isa Symbol ? !(a in values) : a isa Union{GlobalRef,Function,Type} || Meta.isexpr(a, :.)) || return nothing
    f = _written_callee(mod, a)
    f isa Function || f isa Type || return nothing
    _StatementFunction(_is_writing_name(a) ? [_written_argument(f, Expr(:call, a), _positional_count(call) - 1, false)] : Int[])
end
# Functions that call their first argument on the entries of the others.
const _ENTRYWISE_FUNCTIONS = (foreach, map, sum, prod, maximum, minimum, any, all, count, filter)
# Functions whose result is their first argument, or reads and writes its entries.
const _VIEWING_FUNCTIONS = (view, reshape, vec, transpose, adjoint, parent, identity, selectdim, eachcol, eachrow,
    eachslice, PermutedDimsArray, reinterpret, dropdims, LinearAlgebra.Transpose, LinearAlgebra.Adjoint,
    LinearAlgebra.Symmetric, LinearAlgebra.Hermitian, LinearAlgebra.Diagonal, LinearAlgebra.LowerTriangular,
    LinearAlgebra.UpperTriangular, LinearAlgebra.UnitLowerTriangular, LinearAlgebra.UnitUpperTriangular)
# Which of `n` arguments the call of a function `f!` writes into, 0 where that is not
# known: the first, or the one after a function, but for some of Julia's own.
function _written_argument(f, call, n::Int, after_function::Bool)
    is(functions...) = f !== nothing && _any_of(g -> g === f, functions)
    name = _called_name(call.args[1])
    if f isa Function && _parentmodule(f) === LinearAlgebra.BLAS
        return _symbol_in(name, (:gemv!, :gemm!, :gbmv!, :symv!, :symm!, :hemv!, :hemm!, :sbmv!, :spmv!, :trmv!, :trmm!, :trsv!,
                        :trsm!, :ger!, :syr!, :her!, :syrk!, :herk!, :syr2k!, :her2k!, :axpy!, :axpby!)) ||
            name === :scal! && n == 2 ? n : 0
    elseif f isa Function && _parentmodule(f) === LinearAlgebra.LAPACK
        return n == 1 ? 1 : 0
    elseif is(map!, broadcast!, filter!, accumulate!, mergewith!)
        return 2
    elseif is(sum!, prod!, maximum!, minimum!, Base.any!, Base.all!, Base.count!)
        return max(1, n - 1)
    elseif is(LinearAlgebra.axpy!, LinearAlgebra.axpby!, LinearAlgebra.lmul!, unique!, Random.randn!, Random.randexp!,
              Random.shuffle!, Random.randperm!, Random.randcycle!) || is(LinearAlgebra.ldiv!) && n == 2
        return n
    elseif is(Random.rand!)
        # `rand!(rng, a)` or `rand!(a, values)`.
        written_out(a) = Meta.isexpr(a, (:tuple, :vect)) || Meta.isexpr(a, :call) && _called_name(a.args[1]) === :(:)
        return n == 2 ? (written_out(last(call.args)) ? 1 : 0) : max(1, n - 1)
    elseif is(replace!) && !after_function && n == 2 && !_any_of(a -> Meta.isexpr(a, :call) && _called_name(a.args[1]) === :(=>), call.args)
        return 0    # `replace!(f, a)` or `replace!(a, pair)`
    end
    after_function ? 2 : 1
end
# Whether `ex` calls a function `f!` of which it is not known which argument it writes into.
_writes_somewhere(ex, mod) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (Meta.isexpr(ex, :call) && _is_writing_name(ex.args[1]) &&
     _written_argument(_written_callee(mod, ex.args[1]), ex, _positional_count(ex), false) == 0 ||
     _any_of(a -> _writes_somewhere(a, mod), ex.args))
_called_name(f) = f isa GlobalRef ? f.name : f isa Function ? _nameof(f) :
    Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode ? f.args[2].value : f
function _is_writing_name(callee)
    name = _called_name(callee)
    name isa Symbol && !(name in (:!, :.!)) && endswith(String(name), "!")
end
_written_callee(mod, callee) = callee isa Function || callee isa Type || callee isa KernelSpec ? callee :
    mod isa Module && (callee isa Union{Symbol,GlobalRef} || Meta.isexpr(callee, :.)) ?
    _kernel_resolve_binding(mod, callee) : nothing
