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

# Refuse a write of `statement` into one of `values`; `holder(name)` says whose
# array it is. Refuse a draw from a random generator too (`statement_draws.jl`):
# `names` are those that stand for values, numbers included, not for functions.
function _check_statement_writes(statement, mod, values, holder; counters = (), names = values)
    assignment, options = _kernel_recipe(statement)
    get(options, :effectful, false) === true && return nothing
    body = Meta.isexpr(assignment, :(=), 2) && !Meta.isexpr(assignment.args[1], (:ref, :., :call, :where)) ?
        assignment.args[2] : assignment
    for name in _written_values(body, mod, values, counters)
        throw(ArgumentError(string(
            "@kernel: `", _kernel_shown_statement(assignment), "` writes into `", name, "`, ", holder(name),
            ". The statements of a kernel are pure: a value is computed once and shared, so what reads `",
            name, "` could find it as it was before the write or after it. Make the array and write into it ",
            "in one statement, for example `y = begin a = copy(", name, "); a[1] = 0.0; sum(a) end`.",
            _calls_own_writer(body, mod) ? string(" A call `f!(a, …)` counts as a write into `a`. If yours writes into ",
                "a later argument only, call it in a function whose name has no `!`.") : "")))
    end
    _check_statement_draws(assignment, body, mod, names)
end

# Whether `ex` calls a function `f!` that is not one of Julia's own.
_calls_own_writer(ex, mod) = ex isa Expr && (_any_of(a -> _calls_own_writer(a, mod), ex.args) ||
    ex.head in (:call, :.) && _is_writing_name(ex.args[1]) && !_is_julias(_written_callee(mod, ex.args[1])))
_is_julias(f) = f isa Function && Base.moduleroot(_parentmodule(f)) in (Base, Core, LinearAlgebra, Random)

# A declared integer takes one entry, just like a loop counter. It can select
# an array to write into even when the integer itself cannot be written into.
function _check_kernel_writes(statements, mod, declarations)
    arrays, counters = Set{Symbol}(), Set{Symbol}()
    for (name, annotation) in declarations
        T = _written_callee(mod, annotation)
        _is_bits_type(T) || push!(arrays, name)
        T isa Type && T <: Integer && push!(counters, name)
    end
    made = _made_names(statements, mod)
    names = union(made, Set{Symbol}(name for (name, _) in declarations))
    for statement in statements
        _kernel_is_line(statement) || _check_statement_writes(statement, mod, union(arrays, made), name ->
            name in made ? "which another statement makes" : "an input of the kernel"; names, counters)
    end
end

_is_bits_type(T) = T isa Type && isbitstype(T)

# The default values of the arguments. Each is computed at a call from the arguments
# before it, so a write into one of those changes an input as well.
function _check_default_arguments(signature, mod)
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
            names = before)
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
function _written_values(statement, mod, names, counters = ())
    values = _symbol_set(names)
    found, scope = Symbol[], _StatementScope()
    union!(scope.counters, counters)
    _follow_writes!(found, statement, mod, values, scope)
    unique!(found)
end

# What the names a statement assigns stand for at a point of it.
struct _StatementScope
    arrays::Dict{Symbol,Vector{Symbol}}    # the values whose array it is or views, none for a new one
    functions::Dict{Symbol,Vector{Int}}    # which of its arguments a function of the statement writes into
    counters::Set{Symbol}                  # single-entry indices
    dotted::Bool                           # below `@.`
    views::Bool                            # below `@views`
    repeated::Bool                         # in a later pass over a loop
    left::Vector{_StatementScope}              # where a `break` or `continue` left the loop's body
end
_StatementScope() = _StatementScope(Dict{Symbol,Vector{Symbol}}(), Dict{Symbol,Vector{Int}}(), Set{Symbol}(),
                            false, false, false, _StatementScope[])
_inner_scope(s::_StatementScope; repeated = s.repeated, left = s.left) =
    _StatementScope(copy(s.arrays), copy(s.functions), copy(s.counters), s.dotted, s.views, repeated, left)
_named_arrays(scope::_StatementScope, values::Set{Symbol}, name) = get(() -> name in values ? Symbol[name] : Symbol[], scope.arrays, name)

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
    for part in parts, (name, positions) in part.functions
        scope.functions[name] = union(get(scope.functions, name, Int[]), positions)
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
        given = Vector{Symbol}[]
        for a in args[2].args
            push!(given, follow(Meta.isexpr(a, :(=), 2) ? a.args[2] : a))
        end
        for (k, a) in enumerate(args[1].args)
            _assign_array!(found, a, given[k], mod, values, scope)
        end
        return Symbol[]
    elseif head === :(=)
        arrays, one = follow(args[2]), _is_one_index(args[2], scope.counters)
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
        inner = _StatementScope(scope.arrays, scope.functions, scope.counters,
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

# A tuple keeps its entries. For a known position in a literal, only the
# selected entry can be the result, but every entry is evaluated in order.
function _follow_tuple!(found, ex, mod, values, scope, index = nothing)
    args = ex.args::Vector{Any}
    if length(args) == 1 && Meta.isexpr(args[1], :parameters)
        args = args[1].args::Vector{Any}
    end
    position = index === :begin ? 1 : index === :end ? length(args) : index
    known = position isa Integer && !_any_of(a -> Meta.isexpr(a, (:(...), :parameters)), args)
    arrays = Symbol[]
    for (k, a) in enumerate(args)
        # A named tuple's labels do not bind names in the statement.
        item = Meta.isexpr(a, (:(=), :kw), 2) ? a.args[2] : a
        own = _follow_writes!(found, item, mod, values, scope)::Vector{Symbol}
        (!known || k == position) && append!(arrays, own)
    end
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
# Follows it, and gives the positions of the parameters it writes into: they are its caller's arrays.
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
        foreach(name -> inner.arrays[name] = keyword ? Symbol[] : Symbol[last(marks)], own)
        setdiff!(inner.counters, own)
    end
    union!(inner.counters, _counting_parameters(head, ranges))
    _follow_writes!(writes, ex.args[2], mod, values, inner)
    append!(found, filter(name -> !(name in marks), writes))
    positions = Int[k for (k, mark) in enumerate(marks) if mark in writes]
    # Another method of a function adds to what it writes.
    name === nothing || (scope.functions[name] = union(get(scope.functions, name, Int[]), positions))
    positions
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
    for a in call.args[2:end]
        if isempty(arrays) && !Meta.isexpr(a, (:kw, :parameters))
            passed = _passed_function!(found, a, call, mod, values, scope)
            passed === nothing || (push!(arrays, Symbol[]); continue)
        end
        own = _follow_writes!(found, Meta.isexpr(a, :kw) ? a.args[2] : a, mod, values, scope)::Vector{Symbol}
        Meta.isexpr(a, (:kw, :parameters)) || push!(arrays, Meta.isexpr(a, :(...)) ? Symbol[] : own)
    end
    write!(position) = checkbounds(Bool, arrays, position) ? (append!(found, arrays[position]); arrays[position]) : Symbol[]
    if literal
        _each(write!, _follow_function!(found, callee, mod, values, scope))
        return Symbol[]
    elseif isempty(arrays)
        return Symbol[]
    elseif _symbol_haskey(scope.arrays, callee)
        _each(write!, _symbol_get(scope.functions, callee, ()))
        return Symbol[]
    end
    f isa KernelSpec && return Symbol[]
    if f !== nothing && _any_of(g -> g === f, _ENTRYWISE_FUNCTIONS)
        passed === nothing || _each(position -> write!(position + 1), passed)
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
    _is_writing_name(a) ? [_written_argument(f, Expr(:call, a), _positional_count(call) - 1, false)] : Int[]
end
# Functions that call their first argument on the entries of the others.
const _ENTRYWISE_FUNCTIONS = (foreach, map, sum, prod, maximum, minimum, any, all, count, filter)
# Functions whose result is their first argument, or reads and writes its entries.
const _VIEWING_FUNCTIONS = (view, reshape, vec, transpose, adjoint, parent, identity, selectdim, eachcol, eachrow,
    eachslice, PermutedDimsArray, reinterpret, LinearAlgebra.Transpose, LinearAlgebra.Adjoint,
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
