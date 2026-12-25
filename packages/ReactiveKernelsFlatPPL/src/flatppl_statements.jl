# Bodies with statements. FlatPPL functions are single expressions, so each
# local stands for the value it holds where it is read.

# A deferred child call is a let with argument bindings, checks, and
# the child's operations in order.
# `read(ex, env)` translates one value. An arm of a branch passes a reader
# that protects each operation, so its locals stay as lazy as the arm.
# `statement(ex, env)` runs an `if` whose value nothing reads.
# With `arm`, `body` is a block, whose assignments go to the surrounding
# scope. The caller settles what they mean after the arm.
function scoped!(read, bindings, body, outer; type, bind=identity, statement=nothing, arm=false)
    env = copy(outer)
    arm || (body = typed_locals(body))
    value(ex) = scope_value(read, ex, env)
    for b in (Meta.isexpr(bindings, :block) ? bindings.args : (bindings,))
        b isa LineNumberNode && continue
        Meta.isexpr(b, :(=), 2) && b.args[1] isa Symbol || unsupported("let binding")
        # A binding reads the previous scope before it shadows the name.
        env[b.args[1]] = bind(value(b.args[2]))
    end
    lines = statements(body)
    # A local read before its assignment must not resolve to a global. A name
    # the body declares is its own, whatever is around it.
    for name in RK._kernel_scope_assignments!(Set{Symbol}(), body)
        get(env, name, nothing) === nothing || arm || any(x -> declared_name(x) === name, lines) ||
            unsupported("reassignment of $name in let")
        get!(env, name, nothing)
    end
    for line in lines
        declared_name(line) === nothing || (env[declared_name(line)] = nothing)
    end
    run!(read, lines, env; type, bind, statement)
end

# The name that a line such as `local x` or `local x::Float64` declares.
function declared_name(line)
    Meta.isexpr(line, :local, 1) || return
    x = only(line.args)
    x isa Symbol ? x : is_typed_name(x) ? first(x.args) : nothing
end

# An `if` or a block can hold assignments of its own. A later read of such a
# name is refused, because this reader does not follow which arm ran.
function scope_value(read, ex, env)
    names = RK._kernel_scope_assignments!(Set{Symbol}(), ex)
    isempty(names) || Meta.isexpr(ex, (:if, :elseif, :block)) || unsupported("nested assignment in let")
    result = read(ex, env)
    foreach(name -> env[name] = nothing, names)
    result
end

# The statements of a block. A recorded early return leaves a `nothing` before
# the code that an arm falls through to.
function statements(ex)
    lines = filter(x -> !(x isa LineNumberNode), Meta.isexpr(ex, :block) ? collect(Any, ex.args) : Any[ex])
    [line for (k, line) in enumerate(lines) if line !== nothing || k == length(lines)]
end

# A type on a local, as in `z::Float64 = x`, holds for every assignment to the
# name in its scope. An arm opens no scope, so the other arm converts as well.
# Returns the body with the type on each of them, for `assign!` to apply.
function typed_locals(body)
    types = Dict{Symbol,Any}()
    declared_types!(types, body)
    isempty(types) ? body : type_assignments(body, types)
end
is_typed_name(x) = Meta.isexpr(x, :(::), 2) && first(x.args) isa Symbol
in_scope(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) && !RK._kernel_is_scope_expr(ex)
# The `=` of a named tuple entry assigns nothing.
is_assignment(ex, parent) = Meta.isexpr(ex, :(=), 2) && !Meta.isexpr(parent, :tuple)
function declared_types!(types, ex, parent=nothing)
    in_scope(ex) || return
    if is_assignment(ex, parent)
        declared_names!(types, first(ex.args))
    elseif ex.head === :local
        foreach(x -> declared_names!(types, x), ex.args)
    end
    foreach(x -> declared_types!(types, x, ex), ex.args)
end
function declared_names!(types, target)
    if is_typed_name(target)
        name, T = target.args
        get!(types, name, T) == T || unsupported("repeated declaration of $name in let")
    elseif Meta.isexpr(target, :tuple)
        foreach(x -> declared_names!(types, x), target.args)
    end
end
function type_assignments(ex, types, parent=nothing)
    in_scope(ex) || return ex
    args = Any[type_assignments(x, types, ex) for x in ex.args]
    typed(x::Symbol) = haskey(types, x) ? Expr(:(::), x, types[x]) : x
    typed(x) = Meta.isexpr(x, :tuple) ? Expr(:tuple, map(typed, x.args)...) : x
    is_assignment(ex, parent) && (args[1] = typed(args[1]))
    Expr(ex.head, args...)
end

# `type` reads the type that an expression spells, or returns `nothing`.
function assign!(env, target, value; type, bind=identity)
    target isa Symbol && return env[target] = bind(value)
    is_typed_name(target) && return assign_typed!(env, target.args..., value; type, bind)
    Meta.isexpr(target, :tuple) && all(x -> x isa Symbol || is_typed_name(x), target.args) ||
        unsupported("assignment to $target")
    value isa Tuple && length(value) >= length(target.args) ||
        unsupported("destructuring of a value that is not a tuple")
    foreach((x, v) -> assign!(env, x, v; type, bind), target.args, value)
    value
end
# Julia converts to the declared type. FlatPPL can only turn integers into the
# real numbers that they are, so any other value must have the type already.
function assign_typed!(env, name, declared, value; type, bind)
    T = type(declared, env)
    T === nothing && unsupported("the declared type $declared of $name")
    S = contract_type(value)
    S <: T && return env[name] = bind(value)
    value isa Term && value.element === Int && keeps_value(S, T) ||
        unsupported("local conversion of $name in let")
    env[name] = bind(to_real(value))
    # The assignment itself still has the value on its right.
    value
end

# Run the lines in order in `env` and return the value of the last one.
function run!(read, lines, env; type, bind=identity, statement=nothing)
    result = nothing
    for (k, line) in enumerate(lines)
        if Meta.isexpr(line, :local)
            declared_name(line) === nothing && unsupported("local declaration in let")
            result = nothing
        elseif Meta.isexpr(line, :(=), 2)
            target, rhs = line.args
            result = assign!(env, target, scope_value(read, rhs, env); type, bind)
        elseif Meta.isexpr(line, :call) && first(line.args) === GlobalRef(RK, :_input_check)
            check = line.args[2]
            check isa QuoteNode && RK._authored_check(check.value) ||
                unsupported("non-authored check in let")
            # The check compares types alone, which this binding fixes. It
            # emits nothing, so an unused arm has no check left to run.
            check_contract(check.value, [scope_value(read, x, env) for x in line.args[3:end]])
            result = nothing
        elseif statement !== nothing && is_statement(line, k == length(lines))
            statement(line, env)
            result = nothing
        else
            result = scope_value(read, line, env)
        end
    end
    result === nothing && unsupported("let without a value")
    result
end

# An `if` whose value nothing reads, or a condition that guards a throw.
is_statement(ex, last) = Meta.isexpr(ex, :if, 2) || !last && Meta.isexpr(ex, (:if, :&&, :||))

# The throw that an arm always ends in, or `nothing`. Every line of a block
# runs. The lines before the throw can only build what it reports.
function thrown(ex, mod, captures)
    while Meta.isexpr(ex, :block)
        lines = statements(ex)
        isempty(lines) && return
        ex = last(lines)
    end
    Meta.isexpr(ex, :call) || return
    f = first(ex.args)
    f isa Function || (f = RK._helper_binding(f, mod, captures))
    f === throw || f === error ? ex : nothing
end

# Run both arms on their own bindings. A name that both arms leave with a
# value selects between the two, and any other name has none.
function run_branch!(ctx, ex, env, mod, captures, active)
    Meta.isexpr(ex, :&&) && (ex = Expr(:if, ex.args...))
    Meta.isexpr(ex, :||) && (ex = Expr(:if, Expr(:call, !, ex.args[1]), ex.args[2]))
    names = RK._kernel_scope_assignments!(Set{Symbol}(), ex)
    # A name that only the other arm assigns is still a local of this body.
    foreach(name -> get!(env, name, nothing), names)
    c = condition(branch!(ctx, ex.args[1], env, mod, captures, active))
    choice = literal_value(ctx, c)
    k = choice isa Bool ? (choice ? 2 : 3) : settled_arm!(ctx, c, ex, mod, captures, active)
    arms = [ex.args[2], length(ex.args) == 3 ? ex.args[3] : Expr(:block)]
    if k !== nothing
        k == 1 || run_arm!(ctx, arms[k-1], env, mod, captures, active)
        return nothing
    end
    under(c) = active === nothing ? c : mapped(predicate!(ctx, &, (active, c)), true)
    yes, no = copy(env), copy(env)
    run_arm!(ctx, arms[1], yes, mod, captures, under(c))
    run_arm!(ctx, arms[2], no, mod, captures, under(mapped(predicate!(ctx, !, (c,)), true)))
    for name in names
        a, b = get(yes, name, nothing), get(no, name, nothing)
        env[name] = a === nothing || b === nothing ? nothing : a === b ? a : arm_select!(ctx, c, a, b)
    end
end
function run_arm!(ctx, body, env, mod, captures, active)
    lines = statements(body)
    isempty(lines) && return
    foreach(name -> get!(env, name, nothing), RK._kernel_scope_assignments!(Set{Symbol}(), body))
    # The arm need not end in a value.
    run!((x, env) -> branch!(ctx, x, env, mod, captures, active), [lines; true], env;
         type=(T, env) -> julia_type(T, env, mod, captures), bind=x -> bind!(ctx, x), statement=(x, env) -> run_branch!(ctx, x, env, mod, captures, active))
    return
end

# FlatPPL has no exceptions. A check on bound integers or flags holds or fails
# here for this binding, as an input check does, and leaves no text. Returns
# the position in `ex` of the value that remains, or `nothing` if no arm throws.
function settled_arm!(ctx, c, ex, mod, captures, active)
    for k in 2:length(ex.args)
        failure = thrown(ex.args[k], mod, captures)
        failure === nothing && continue
        runs = k == 2 && ex.head !== :|| ? c : predicate!(ctx, !, (c,))
        settle_check!(ctx, runs, ex.args[1], failure, active)
        return length(ex.args) == 3 ? 5 - k : 1
    end
end
function settle_check!(ctx, c, test, failure, active)
    lanes = broadcast(active === nothing ? true : known(ctx, active), known(ctx, c)) do runs, fails
        runs === false || fails === false ? false : runs === true && fails === true ? true : missing
    end
    lanes isa Union{Bool,Missing} && (lanes = (lanes,))
    any(x -> x === true, lanes) && unsupported("a check fails for these inputs: $failure")
    any(ismissing, lanes) && unsupported("a check that throws reads a value which the inputs do " *
        "not fix, and FlatPPL has no exceptions: $test")
    nothing
end
