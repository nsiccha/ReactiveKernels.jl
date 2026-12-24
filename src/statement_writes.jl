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
# through a function this file does not know.

# Refuse a write of `statement` into one of `values`; `holder(name)` says whose
# array it is.
function _check_statement_writes(statement, mod, values, holder)
    assignment, options = _kernel_recipe(statement)
    get(options, :effectful, false) === true && return nothing
    body = Meta.isexpr(assignment, :(=), 2) && !Meta.isexpr(assignment.args[1], (:ref, :., :call, :where)) ?
        assignment.args[2] : assignment
    for name in _written_values(body, mod, values)
        throw(ArgumentError(string(
            "@kernel: `", _kernel_shown_statement(assignment), "` writes into `", name, "`, ", holder(name),
            ". The statements of a kernel are pure: a value is computed once and shared, so what reads `",
            name, "` could find it as it was before the write or after it. Make the array and write into it ",
            "in one statement, for example `y = begin a = copy(", name, "); a[1] = 0.0; sum(a) end`.")))
    end
    nothing
end

# The statements of a kernel's own body, whose names are `names`.
function _check_kernel_writes(statements, mod, names)
    made = _made_names(statements, mod)
    for statement in statements
        _kernel_is_line(statement) || _check_statement_writes(statement, mod, union(names, made), name ->
            name in made ? "which another statement makes" : "an input of the kernel")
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
        Meta.isexpr(target, :ref, 2) && target.args[1] isa Symbol && target.args[2] in indices &&
            push!(names, target.args[1])
    end
    names
end

# The names of `values` that `statement` writes into, on one of its paths, in the
# order of the writes: through the name itself, a second name (`b = buf`) or a view.
function _written_values(statement, mod, values)
    found = Symbol[]
    _follow_writes!(found, statement, mod, values, _WriteScope())
    unique!(found)
end

# What the names a statement assigns stand for at a point of it.
struct _WriteScope
    arrays::Dict{Symbol,Vector{Symbol}}    # the values whose array it is or views, none for a new one
    functions::Dict{Symbol,Vector{Int}}    # which of its arguments a function of the statement writes into
    counters::Set{Symbol}                  # names that count a loop
    dotted::Bool                           # below `@.`
    views::Bool                            # below `@views`
    repeated::Bool                         # in the second pass over a loop
end
_WriteScope() = _WriteScope(Dict{Symbol,Vector{Symbol}}(), Dict{Symbol,Vector{Int}}(), Set{Symbol}(), false, false, false)
_inner_scope(s::_WriteScope; repeated = s.repeated) =
    _WriteScope(copy(s.arrays), copy(s.functions), copy(s.counters), s.dotted, s.views, repeated)
_named_arrays(scope::_WriteScope, values, name) = get(() -> name in values ? Symbol[name] : Symbol[], scope.arrays, name)

# After `parts` of which one has run, or `perhaps` none: a name stands for what any
# of them left it.
function _join_scopes!(scope::_WriteScope, values, parts...; perhaps::Bool)
    before = copy(scope.arrays)
    for name in Set{Symbol}(name for part in parts for (name, arrays) in part.arrays if get(before, name, nothing) !== arrays)
        known = get(() -> name in values ? Symbol[name] : Symbol[], before, name)
        scope.arrays[name] = union(perhaps ? known : Symbol[], (get(part.arrays, name, known) for part in parts)...)
    end
end

# Records the writes of `ex` in `found`, and gives the values whose array the
# value of `ex` is or views.
function _follow_writes!(found, ex, mod, values, scope::_WriteScope)
    follow(part, inner = scope) = _follow_writes!(found, part, mod, values, inner)
    ex isa Symbol && return _named_arrays(scope, values, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return Symbol[]
    head, args = ex.head, ex.args
    if head === :block || head === :return
        arrays = Symbol[]
        for a in args
            a isa LineNumberNode || (arrays = follow(a))
        end
        return arrays
    elseif _is_function_expression(ex)
        _follow_function!(found, ex, mod, values, scope)
        return Symbol[]
    elseif head === :(=) && args[1] isa Symbol && _is_function_expression(args[2])
        written = _follow_function!(found, args[2], mod, values, scope)
        scope.arrays[args[1]] = Symbol[]
        scope.functions[args[1]] = written
        return Symbol[]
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
    elseif head === :tuple
        # The fields of a named tuple are no names of the statement.
        foreach(a -> follow(Meta.isexpr(a, :(=), 2) ? a.args[2] : a), args)
        return Symbol[]
    elseif head in (:if, :elseif)
        follow(args[1])
        parts = [_inner_scope(scope) for _ in args[2:end]]
        arrays = union(Symbol[], (follow(a, part) for (a, part) in zip(args[2:end], parts))...)
        _join_scopes!(scope, values, parts...; perhaps = length(args) == 2)
        return arrays
    elseif head in (:&&, :||)
        first_arrays, part = follow(args[1]), _inner_scope(scope)
        arrays = union(first_arrays, follow(args[2], part))
        _join_scopes!(scope, values, part; perhaps = true)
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
        foreach(((name, a),) -> name in own || (scope.arrays[name] = a), inner.arrays)
        return arrays
    elseif head === :do
        return _follow_call!(found, args[1], _follow_function!(found, args[2], mod, values, scope), mod, values, scope)
    elseif head === :call
        return _follow_call!(found, ex, nothing, mod, values, scope)
    elseif head === :. && Meta.isexpr(last(args), :tuple)
        _follow_call!(found, Expr(:call, args[1], last(args).args...), nothing, mod, values, scope)
        return Symbol[]
    elseif head === :.
        return length(args) == 2 ? follow(args[1]) : Symbol[]    # a field, or an operator (`.+`)
    elseif head === :ref
        arrays = follow(args[1])
        foreach(follow, args[2:end])
        # A view, or one entry, which may be an array itself; otherwise a new array.
        return scope.views || all(i -> i isa Integer || i in (:end, :begin) || i in scope.counters, args[2:end]) ?
            arrays : Symbol[]
    elseif head === :(::) || head === Symbol("'")
        return follow(args[1])
    elseif head === :macrocall
        foreach(name -> scope.arrays[name] = Symbol[], _loop_outputs(ex, mod))
        name = _called_name(args[1])
        inner = _WriteScope(scope.arrays, scope.functions, scope.counters,
                            scope.dotted || name in (Symbol("@."), Symbol("@__dot__")),
                            scope.views || name in (Symbol("@view"), Symbol("@views")), scope.repeated)
        arrays = Symbol[]
        for a in args[3:end]
            arrays = follow(a, inner)
        end
        return name in _TRANSPARENT_MACROS ? arrays : Symbol[]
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
    inner = _inner_scope(scope)
    pass!(inner)
    head === :generator && return Symbol[]
    # A later pass finds what this one left under a name.
    if !scope.repeated && any(((name, arrays),) -> !(arrays ⊆ _named_arrays(scope, values, name)), inner.arrays)
        inner = _inner_scope(inner; repeated = true)
        pass!(inner)
    end
    _join_scopes!(scope, values, inner; perhaps = true)
    Symbol[]
end
function _loop_variable!(found, target, range, mod, values, scope)
    follow(part) = _follow_writes!(found, part, mod, values, scope)
    # Each of some arrays in turn, or what the range views (`eachcol(buf)`).
    arrays = Meta.isexpr(range, (:tuple, :vect)) ? union(Symbol[], (follow(a) for a in range.args)...) : follow(range)
    names = _kernel_collect_binders!(Set{Symbol}(), target)
    foreach(name -> scope.arrays[name] = target isa Symbol ? arrays : Symbol[], names)
    setdiff!(scope.counters, names)
    called = Meta.isexpr(range, :call) ? _called_name(range.args[1]) : nothing
    if target isa Symbol && (called in (:(:), :eachindex) || called === :axes && length(range.args) == 3)
        push!(scope.counters, target)
    elseif Meta.isexpr(target, :tuple, 2) && called === :enumerate
        target.args[1] isa Symbol && push!(scope.counters, target.args[1])
        # The second is an entry of what is counted.
        target.args[2] isa Symbol && length(range.args) == 2 && (scope.arrays[target.args[2]] = follow(range.args[2]))
    end
end

# A function written in the statement: `x -> …`, `function (x) … end`, `f(x) = …`.
_is_function_expression(ex) = Meta.isexpr(ex, :->, 2) || Meta.isexpr(ex, :function, 2) ||
    Meta.isexpr(ex, :(=), 2) && _is_function_head(ex.args[1])
_is_function_head(target) = Meta.isexpr(target, (:call, :where)) ||
    Meta.isexpr(target, :(::)) && _is_function_head(target.args[1])
# Follows it, and gives the positions of the parameters it writes into: they are its caller's arrays.
function _follow_function!(found, ex, mod, values, scope)
    head = ex.args[1]
    while Meta.isexpr(head, (:where, :(::))) && head.args[1] isa Expr
        head = head.args[1]
    end
    name = Meta.isexpr(head, :call) && ex.head !== :-> && head.args[1] isa Symbol ? head.args[1] : nothing
    name === nothing || (scope.arrays[name] = Symbol[])
    parameters = Meta.isexpr(head, :call) ? head.args[2:end] : Meta.isexpr(head, (:tuple, :block)) ? head.args : Any[head]
    inner = _inner_scope(scope)
    marks = Symbol[]
    for (position, parameter) in enumerate(filter(p -> !(p isa LineNumberNode), parameters))
        # Keywords follow a semicolon, which makes a block of `(x; n) -> …`.
        keyword = Meta.isexpr(parameter, :parameters) || Meta.isexpr(head, :block) && position > 1
        own = Symbol[]
        for p in (Meta.isexpr(parameter, :parameters) ? parameter.args : (parameter,))
            while Meta.isexpr(p, (:kw, :(=), :(...)))
                length(p.args) == 2 && _follow_writes!(found, p.args[2], mod, values, inner)
                p = p.args[1]
            end
            Meta.isexpr(p, :(::), 1) || append!(own, _kernel_collect_binders!(Set{Symbol}(), p))
        end
        keyword || push!(marks, gensym(:parameter))
        foreach(name -> inner.arrays[name] = keyword ? Symbol[] : Symbol[last(marks)], own)
        setdiff!(inner.counters, own)
    end
    writes = Symbol[]
    _follow_writes!(writes, ex.args[2], mod, values, inner)
    append!(found, filter(name -> !(name in marks), writes))
    positions = Int[k for (k, mark) in enumerate(marks) if mark in writes]
    name === nothing || (scope.functions[name] = positions)
    positions
end

# `target = value`, where `arrays` are those of the value.
function _assign_array!(found, target, arrays, mod, values, scope)
    if target isa Symbol && !scope.dotted
        scope.arrays[target] = arrays
        delete!(scope.functions, target)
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

# A call; `passed` are the positions that the function of a `do` block writes into.
function _follow_call!(found, call, passed, mod, values, scope)
    arrays = passed === nothing ? Vector{Symbol}[] : [Symbol[]]
    for a in call.args[2:end]
        if isempty(arrays) && !Meta.isexpr(a, (:kw, :parameters))
            passed = _passed_function!(found, a, mod, values, scope)
            passed === nothing || (push!(arrays, Symbol[]); continue)
        end
        own = _follow_writes!(found, Meta.isexpr(a, :kw) ? a.args[2] : a, mod, values, scope)
        Meta.isexpr(a, (:kw, :parameters)) || push!(arrays, Meta.isexpr(a, :(...)) ? Symbol[] : own)
    end
    isempty(arrays) && return Symbol[]
    callee = call.args[1]
    write!(position) = checkbounds(Bool, arrays, position) ? (append!(found, arrays[position]); arrays[position]) : Symbol[]
    if _is_function_expression(callee)
        foreach(write!, _follow_function!(found, callee, mod, values, scope))
        return Symbol[]
    elseif haskey(scope.arrays, callee)
        foreach(write!, get(scope.functions, callee, ()))
        return Symbol[]
    end
    f = callee in values ? nothing : _written_callee(mod, callee)
    f isa KernelSpec && return Symbol[]
    if f === foreach || f === map
        passed === nothing || foreach(position -> write!(position + 1), passed)
        return Symbol[]
    end
    _is_writing_name(callee) && return write!(_written_argument(f, call, length(arrays), passed !== nothing))
    # The array follows a type in `reinterpret(T, a)`.
    f !== nothing && _any_of(g -> g === f, _VIEWING_FUNCTIONS) ? arrays[passed === nothing ? 1 : end] : Symbol[]
end
# The positions that a function passed as the argument `a` writes into, or `nothing` for another value.
function _passed_function!(found, a, mod, values, scope)
    _is_function_expression(a) && return _follow_function!(found, a, mod, values, scope)
    a isa Symbol && haskey(scope.arrays, a) && return get(scope.functions, a, nothing)
    a isa Symbol && !(a in values) || Meta.isexpr(a, :.) || return nothing
    f = _written_callee(mod, a)
    f isa Function || f isa Type ? (_is_writing_name(a) ? [1] : Int[]) : nothing
end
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
    if f isa Function && parentmodule(f) === LinearAlgebra.BLAS
        return name in (:gemv!, :gemm!, :gbmv!, :symv!, :symm!, :hemv!, :hemm!, :sbmv!, :spmv!, :trmv!, :trmm!, :trsv!,
                        :trsm!, :ger!, :syr!, :her!, :syrk!, :herk!, :syr2k!, :her2k!, :axpy!, :axpby!) ||
            name === :scal! && n == 2 ? n : 0
    elseif f isa Function && parentmodule(f) === LinearAlgebra.LAPACK
        return 0
    elseif is(map!, broadcast!, filter!, accumulate!, mergewith!)
        return 2
    elseif is(sum!, prod!, maximum!, minimum!, Base.any!, Base.all!, Base.count!)
        return max(1, n - 1)
    elseif is(LinearAlgebra.axpy!, LinearAlgebra.axpby!, LinearAlgebra.lmul!, unique!, Random.randn!, Random.randexp!,
              Random.shuffle!, Random.randperm!, Random.randcycle!) || is(LinearAlgebra.ldiv!) && n == 2
        return n
    elseif is(Random.rand!) || is(replace!) && !after_function && n == 2 && !_any_of(a -> Meta.isexpr(a, :call) && a.args[1] === :(=>), call.args)
        # `rand!(a)`, but `rand!(rng, a)` and `rand!(a, values)`; `replace!(f, a)` and `replace!(a, pair)`.
        return n == 1 ? 1 : 0
    end
    after_function ? 2 : 1
end
_called_name(f) = f isa GlobalRef ? f.name : f isa Function ? nameof(f) :
    Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode ? f.args[2].value : f
function _is_writing_name(callee)
    name = _called_name(callee)
    name isa Symbol && !(name in (:!, :.!)) && endswith(String(name), "!")
end
_written_callee(mod, callee) = callee isa Function || callee isa Type || callee isa KernelSpec ? callee :
    mod isa Module && (callee isa Union{Symbol,GlobalRef} || Meta.isexpr(callee, :.)) ?
    _kernel_resolve_binding(mod, callee) : nothing
