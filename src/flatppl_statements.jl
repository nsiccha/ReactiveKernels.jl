# Bodies with statements. FlatPPL functions are single expressions, so each
# local stands for the value it holds where it is read.

# A deferred child call is a let with argument bindings, checks, and
# the child's operations in order.
# `read(ex, env)` translates one value. An arm of a branch passes a reader
# that protects each operation, so its locals stay as lazy as the arm.
# `statement(ex, env)` runs an `if` whose value nothing reads.
# With `arm`, `body` is a block, whose assignments go to the surrounding
# scope. The caller settles what they mean after the arm.
function scoped!(read, bindings, body, outer; bind=identity, statement=nothing, arm=false)
    env = copy(outer)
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
        get(env, name, nothing) === nothing || arm || any(x -> declares(x, name), lines) ||
            unsupported("reassignment of $name in let")
        get!(env, name, nothing)
    end
    for line in lines
        Meta.isexpr(line, :local, 1) && only(line.args) isa Symbol && (env[only(line.args)] = nothing)
    end
    run!(read, lines, env; bind, statement)
end

declares(line, name) = Meta.isexpr(line, :local, 1) && only(line.args) === name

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

function assign!(env, target, value; bind=identity)
    target isa Symbol && return env[target] = bind(value)
    Meta.isexpr(target, :tuple) && all(x -> x isa Symbol, target.args) ||
        unsupported("assignment to $target")
    value isa Tuple && length(value) >= length(target.args) ||
        unsupported("destructuring of a value that is not a tuple")
    foreach((name, x) -> env[name] = bind(x), target.args, value)
    value
end

# Run the lines in order in `env` and return the value of the last one.
function run!(read, lines, env; bind=identity, statement=nothing)
    declarations = Dict{Symbol,Type}()
    result = nothing
    for (k, line) in enumerate(lines)
        if Meta.isexpr(line, :local, 1) && only(line.args) isa Symbol
            result = nothing
        elseif Meta.isexpr(line, :local, 1)
            decl = only(line.args)
            Meta.isexpr(decl, :(::), 2) && decl.args[1] isa Symbol &&
                decl.args[2] isa Type || unsupported("local declaration in let")
            name, T = decl.args
            env[name] === nothing && !haskey(declarations, name) ||
                unsupported("repeated declaration of $name in let")
            declarations[name] = T
            result = nothing
        elseif Meta.isexpr(line, :(=), 2)
            target, rhs = line.args
            result = scope_value(read, rhs, env)
            if target isa Symbol && haskey(declarations, target)
                contract_type(result) <: declarations[target] ||
                    unsupported("local conversion of $target in let")
            end
            result = assign!(env, target, result; bind)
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
         bind=x -> bind!(ctx, x), statement=(x, env) -> run_branch!(ctx, x, env, mod, captures, active))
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
