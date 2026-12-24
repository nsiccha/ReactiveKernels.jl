# A kernel's graph is pure: its statements pass values on, and the lowerings
# compute a value where and as often as they need it. What several cells or steps
# share is computed once, bound data at preparation, and `log.(exp.(w))` as `w`.
# So a statement writes only into arrays it makes itself. In
#
#     buf = copy(w)
#     s = begin buf[1] += 1.0; sum(buf) end
#
# `buf` would hold one number before `s` and another after it, and what reads it
# would depend on which came first. Such a statement is refused where it is written.
#
# A write is an assignment to an entry or a field, a dotted assignment, or a call
# `f!(a, …)`, which by Julia's convention writes into `a`. A function that writes
# into an argument without saying so in its name is not found, and neither is an
# array that is reached through a function this file does not know. An input that
# only one statement of the kernel reads is the caller's to give, and may be
# written into there.

# Refuse a write of `statement` into one of `values`, unless `holder(name)`, which
# says whose array it is, is `nothing`.
function _check_statement_writes(statement, mod, values, holder)
    assignment, options = _kernel_recipe(statement)
    get(options, :effectful, false) === true && return nothing
    body = Meta.isexpr(assignment, :(=), 2) && _kernel_binds_names(assignment.args[1]) ?
        assignment.args[2] : assignment
    for name in _written_values(body, mod, values)
        whose = holder(name)
        whose === nothing || _refuse_write(string("`", _kernel_shown_statement(assignment), "`"), name, whose)
    end
    nothing
end
_refuse_write(writer, name, whose) = throw(ArgumentError(string(
    "@kernel: ", writer, " writes into `", name, "`, ", whose, ". The statements of a kernel are pure: ",
    "a value is computed once and shared, so what reads `", name, "` could find it as it was before the ",
    "write or after it. Make the array and write into it in one statement, for example ",
    "`y = begin a = copy(", name, "); a[1] = 0.0; sum(a) end`.")))

# The statements of a kernel's own body. Gives whether one writes into an input
# that no other reads.
function _check_kernel_writes(statements, mod, inputs, names)
    writes_input = Ref(false)
    for statement in statements
        _kernel_is_line(statement) && continue
        _check_statement_writes(statement, mod, names, function (name)
            name in inputs || return "which another statement makes"
            read = any(s -> s !== statement && !_kernel_is_line(s) &&
                            !isempty(_kernel_free_ports(s, Set{Symbol}((name,)))), statements)
            read && return "an input that another statement reads"
            writes_input[] = true
            nothing
        end)
    end
    writes_input[]
end

# The inputs of a finished kernel that a statement of it writes into.
function _written_inputs(r::Recipe)
    r.op isa _KernelSourceOp && _spells_write(r.source) || return Int[]
    names = _recipe_source_names(r)
    written = _written_values(r.source, _kernel_endpoint_source_module(r.op), Set{Symbol}(names))
    Int[i for (i, name) in enumerate(names) if name in written]
end
_spells_write(ex) = ex isa Expr && (_kernel_is_assign_head(ex.head) && ex.args[1] isa Expr ||
    ex.head === :.= || ex.head === :macrocall || ex.head in (:call, :.) && _is_writing_name(ex.args[1]) ||
    any(_spells_write, ex.args))
function _written_inputs(spec::KernelSpec)
    graph = getfield(spec, :graph)
    ids = Set{ValueId}(canon_id(graph, r.inputs[i].id) for r in graph.recipes for i in _written_inputs(r))
    isempty(ids) ? Int[] : Int[i for (i, name) in enumerate(getfield(spec, :have_names))
                               if canon_id(graph, getfield(spec, :ports)[name].id) in ids]
end
# Joined kernels: what one of them writes into, the other may make or read.
function _check_graph_writes(graph::Graph)
    for r in graph.recipes, i in _written_inputs(r)
        id = canon_id(graph, r.inputs[i].id)
        any(graph.recipes) do other
            other !== r && any(v -> canon_id(graph, v.id) == id, (other.inputs..., other.outputs...))
        end || continue
        _refuse_write(string("the statement of `", first(r.outputs).name, "`"), r.inputs[i].name,
                      "which another statement makes or reads")
    end
end

# The names of `values` that `statement` certainly writes into, in the order of
# the writes: through the name itself, a second name (`b = buf`) or a view.
function _written_values(statement, mod, values)
    found = Symbol[]
    _follow_writes!(found, statement, mod, values, _WriteScope())
    unique!(found)
end

# What the names a statement assigns stand for at a point of it: the values whose
# array each is or views (none for a new array), and which names count a loop.
struct _WriteScope
    arrays::Dict{Symbol,Vector{Symbol}}
    counters::Set{Symbol}
    dotted::Bool    # below `@.`
    views::Bool     # below `@views`
end
_WriteScope() = _WriteScope(Dict{Symbol,Vector{Symbol}}(), Set{Symbol}(), false, false)
_inner_scope(s::_WriteScope; dotted = s.dotted, views = s.views) =
    _WriteScope(copy(s.arrays), copy(s.counters), dotted, views)
# After a part that may have run: a name may stand for what it did before.
function _join_scopes!(scope::_WriteScope, parts...)
    before = copy(scope.arrays)
    for part in parts, (name, arrays) in part.arrays
        known = get(before, name, nothing)
        known == arrays || (scope.arrays[name] = union(get(scope.arrays, name, Symbol[name]), arrays))
    end
end

# Records the writes of `ex` in `found`, and gives the values whose array the
# value of `ex` is or views.
function _follow_writes!(found, ex, mod, values, scope::_WriteScope)
    follow(part, inner = scope) = _follow_writes!(found, part, mod, values, inner)
    ex isa Symbol && return get(scope.arrays, ex, ex in values ? Symbol[ex] : Symbol[])
    ex isa Expr && !(ex.head in (:quote, :inert)) || return Symbol[]
    head, args = ex.head, ex.args
    if head === :block || head === :return
        arrays = Symbol[]
        for a in args
            a isa LineNumberNode || (arrays = follow(a))
        end
        return arrays
    elseif head === :(=) && _is_function_head(args[1])
        # A function of the statement's own: its name says nothing of its arguments.
        scope.arrays[_function_name(args[1])] = Symbol[]
        return _follow_function!(found, args[1], args[2], mod, values, scope)
    elseif head === :(=) && Meta.isexpr(args[1], :tuple) && Meta.isexpr(args[2], :tuple, length(args[1].args)) &&
            !any(a -> Meta.isexpr(a, (:(...), :parameters)), [args[1].args; args[2].args])
        arrays = [follow(a) for a in args[2].args]
        foreach((a, value) -> _assign_array!(found, a, value, mod, values, scope), args[1].args, arrays)
        return Symbol[]
    elseif head === :(=)
        arrays = follow(args[2])
        _assign_array!(found, args[1], arrays, mod, values, scope)
        return arrays
    elseif _kernel_is_assign_head(head)
        follow(args[2])
        if args[1] isa Symbol && !startswith(String(head), ".") && !scope.dotted
            scope.arrays[args[1]] = Symbol[]
        else
            append!(found, _place_arrays!(found, args[1], mod, values, scope))
        end
        return Symbol[]
    elseif head in (:if, :elseif)
        follow(args[1])
        parts = [_inner_scope(scope) for _ in args[2:end]]
        arrays = union!(Symbol[], (follow(a, part) for (a, part) in zip(args[2:end], parts))...)
        _join_scopes!(scope, parts...)
        return arrays
    elseif head in (:&&, :||)
        return union!(Symbol[], (follow(a) for a in args)...)
    elseif head in (:for, :while, :generator)
        inner = _inner_scope(scope)
        ranges = head === :for ? args[1:1] : head === :generator ? args[2:end] : Any[]
        for range in ranges, r in (Meta.isexpr(range, (:block, :filter)) ? range.args : (range,))
            Meta.isexpr(r, :(=), 2) || (follow(r, inner); continue)
            _loop_variable!(r.args[1], follow(r.args[2], inner), inner)
        end
        head === :while && follow(args[1], inner)
        follow(head === :generator ? args[1] : args[2], inner)
        head === :generator || _join_scopes!(scope, inner)
        return Symbol[]
    elseif head === :let
        inner = _inner_scope(scope)
        bindings = Meta.isexpr(args[1], :block) ? args[1].args : Any[args[1]]
        foreach(b -> follow(b, inner), bindings)
        arrays = follow(args[2], inner)
        own = Set{Symbol}(b isa Symbol ? b : b.args[1] for b in bindings
                          if b isa Symbol || Meta.isexpr(b, :(=)) && b.args[1] isa Symbol)
        foreach(((name, a),) -> name in own || (scope.arrays[name] = a), inner.arrays)
        return arrays
    elseif head === :-> || head === :function
        head === :function && _is_function_head(args[1]) && (scope.arrays[_function_name(args[1])] = Symbol[])
        return length(args) == 2 ? _follow_function!(found, args[1], args[2], mod, values, scope) : Symbol[]
    elseif head === :do
        _follow_function!(found, args[2].args[1], args[2].args[2], mod, values, scope)
        return _follow_call!(found, args[1], 1, mod, values, scope)
    elseif head === :call
        return _follow_call!(found, ex, 0, mod, values, scope)
    elseif head === :. && Meta.isexpr(args[2], :tuple)
        arrays = [follow(a) for a in args[2].args]
        _is_writing_name(args[1]) && !isempty(arrays) && append!(found, first(arrays))
        return Symbol[]
    elseif head === :.
        return follow(args[1])
    elseif head === :ref
        arrays = follow(args[1])
        foreach(follow, args[2:end])
        # A view, or one entry, which may be an array itself; otherwise a new array.
        return scope.views || all(i -> i isa Integer || i in (:end, :begin) || i in scope.counters, args[2:end]) ?
            arrays : Symbol[]
    elseif head === :(::) || head === Symbol("'")
        return follow(args[1])
    elseif head === :macrocall
        name = args[1] isa GlobalRef ? args[1].name : Meta.isexpr(args[1], :.) ? args[1].args[2].value : args[1]
        inner = _WriteScope(scope.arrays, scope.counters, scope.dotted || name in (Symbol("@."), Symbol("@__dot__")),
                            scope.views || name in (Symbol("@view"), Symbol("@views")))
        arrays = Symbol[]
        for a in args[3:end]
            arrays = follow(a, inner)
        end
        return name in _TRANSPARENT_MACROS ? arrays : Symbol[]
    end
    foreach(follow, args)
    Symbol[]
end
const _TRANSPARENT_MACROS = Symbol.(("@view", "@views", "@inbounds", "@fastmath", "@inline", "@noinline"))
_is_function_head(target) = Meta.isexpr(target, (:call, :where)) ||
    Meta.isexpr(target, :(::)) && _is_function_head(target.args[1])

_function_name(head) = head isa Symbol ? head : head isa Expr ? _function_name(head.args[1]) : :nothing

# A function's parameters are arrays of its caller.
function _follow_function!(found, head, body, mod, values, scope)
    inner = _inner_scope(scope)
    names = Set{Symbol}()
    _kernel_collect_binders!(names, _function_parameters(head))
    foreach(name -> inner.arrays[name] = Symbol[], names)
    _follow_writes!(found, body, mod, values, inner)
    Symbol[]
end
_function_parameters(head) = Meta.isexpr(head, (:where, :(::))) && !(head.args[1] isa Symbol) ?
    _function_parameters(head.args[1]) :
    Meta.isexpr(head, :call) ? Expr(:tuple, head.args[2:end]...) : head

function _loop_variable!(target, arrays, scope)
    names = Set{Symbol}()
    _kernel_collect_binders!(names, target)
    union!(scope.counters, names)
    foreach(name -> scope.arrays[name] = target isa Symbol ? arrays : Symbol[], names)
end

# `target = value`, where `arrays` are those of the value.
function _assign_array!(found, target, arrays, mod, values, scope)
    if target isa Symbol && !scope.dotted
        scope.arrays[target] = arrays
        delete!(scope.counters, target)
    elseif Meta.isexpr(target, (:tuple, :parameters))
        foreach(a -> _assign_array!(found, a, Symbol[], mod, values, scope), target.args)
    elseif Meta.isexpr(target, (:(::), :(...)))
        _assign_array!(found, target.args[1], arrays, mod, values, scope)
    else
        append!(found, _place_arrays!(found, target, mod, values, scope))
    end
    nothing
end
# The arrays that an assignment to the place `target` writes into.
function _place_arrays!(found, target, mod, values, scope)
    while Meta.isexpr(target, (:ref, :., :(::)))
        target.head === :ref && foreach(i -> _follow_writes!(found, i, mod, values, scope), target.args[2:end])
        target = target.args[1]
    end
    _follow_writes!(found, target, mod, values, scope)
end

# A call; `before` counts the functions that a `do` block puts before its arguments.
function _follow_call!(found, call, before::Int, mod, values, scope)
    arrays = Vector{Symbol}[]
    for a in call.args[2:end]
        own = _follow_writes!(found, Meta.isexpr(a, :kw) ? a.args[2] : a, mod, values, scope)
        Meta.isexpr(a, (:kw, :parameters)) || push!(arrays, Meta.isexpr(a, :(...)) ? Symbol[] : own)
    end
    isempty(arrays) && return Symbol[]
    haskey(scope.arrays, call.args[1]) && return Symbol[]
    f = _written_callee(mod, call.args[1])
    if f isa KernelSpec
        for position in _written_inputs(f)
            checkbounds(Bool, arrays, position) && append!(found, arrays[position])
        end
        return Symbol[]
    elseif _is_writing_name(call.args[1])
        position = _written_argument(f, length(arrays) + before) - before
        checkbounds(Bool, arrays, position) || return Symbol[]
        append!(found, arrays[position])
        return arrays[position]
    end
    f !== nothing && _any_of(g -> g === f, _VIEWING_FUNCTIONS) ? first(arrays) : Symbol[]
end
# Functions whose result is their first argument, or reads and writes its entries.
const _VIEWING_FUNCTIONS = (view, reshape, vec, transpose, adjoint, parent, identity, selectdim, eachcol, eachrow,
    eachslice, PermutedDimsArray, reinterpret, LinearAlgebra.Transpose, LinearAlgebra.Adjoint,
    LinearAlgebra.Symmetric, LinearAlgebra.Hermitian, LinearAlgebra.Diagonal, LinearAlgebra.LowerTriangular,
    LinearAlgebra.UpperTriangular, LinearAlgebra.UnitLowerTriangular, LinearAlgebra.UnitUpperTriangular)
# Which of `n` arguments a function `f!` writes into: the first, but for some of Julia's own.
function _written_argument(f, n::Int)
    is(functions...) = f !== nothing && _any_of(g -> g === f, functions)
    is(map!, broadcast!, filter!, accumulate!) ? 2 :
        is(sum!, prod!, maximum!, minimum!) ? max(1, n - 1) :
        is(LinearAlgebra.axpy!, LinearAlgebra.axpby!, LinearAlgebra.lmul!) || is(LinearAlgebra.ldiv!) && n == 2 ? n : 1
end
function _is_writing_name(callee)
    name = callee isa GlobalRef ? callee.name : callee isa Function ? nameof(callee) :
        Meta.isexpr(callee, :., 2) && callee.args[2] isa QuoteNode ? callee.args[2].value : callee
    name isa Symbol && name !== :! && endswith(String(name), "!")
end
_written_callee(mod, callee) = callee isa Function || callee isa Type ? callee :
    mod isa Module && (callee isa Union{Symbol,GlobalRef} || Meta.isexpr(callee, :.)) ?
    _kernel_resolve_binding(mod, callee) : nothing
