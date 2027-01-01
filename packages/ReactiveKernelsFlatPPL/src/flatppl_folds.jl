# Julia div truncates toward zero. FlatPPL div floors, so a negative
# non-integral quotient needs one more unit. Neither operand passes
# through floating point, even when the quotient is used as an index.
function integer_division!(ctx, f, a, b, n)
    a.element === b.element === Int || unsupported("$f requires two Int operands")
    a.bounds !== nothing && b.bounds !== nothing || unsupported("unverified $f operands")
    lo, hi = b.bounds
    divisors = b.bounds
    if lo <= 0 <= hi
        raw = get(ctx.indices, mapped(b, false), nothing)
        raw === nothing && unsupported("$f divisor may be zero")
        any(iszero, raw) && unsupported("$f by zero")
        # In a signed column the largest magnitudes can occur next to zero.
        divisors = raw
    end
    dot = n === nothing ? "" : "."
    adjust = "((a < 0) != (b < 0)) && (mod(a, b) != 0)"
    if f === rem
        # Julia's remainder has the dividend's sign. Take one divisor
        # off the modulus exactly when the quotient needs the extra unit.
        bound = maximum(v -> v < 0 ? -(v + 1) : v - 1, b.bounds)
        bounds = (max(-bound, min(0, first(a.bounds))), min(bound, max(0, last(a.bounds))))
        name = once!(id -> "$id(a, b) = mod(a, b) - ifelse($adjust, b, 0)", ctx, :rem)
        return Term("$name$dot($a, $b)", Int, n, bounds)
    end
    first(a.bounds) == typemin(Int) && lo <= -1 <= hi && unsupported("div may overflow Int")
    bounds = extrema(div(i,j) for i in a.bounds for j in divisors)
    # Sizes are never negative, so floor and truncation agree. FlatPPL needs
    # the plain quotient to see that an array of this size has a fixed shape.
    is_size(ctx, a) && is_size(ctx, b) &&
        return Term("div($a, $b)", Int, nothing, bounds)
    name = "$(ctx.name)_div$(length(ctx.definitions)+1)"
    push!(ctx.definitions, "$name(a, b) = div(a, b) + ifelse($adjust, 1, 0)")
    Term("$name$dot($a, $b)", Int, n, bounds)
end

# Whether the core has made this loop from a generator's sum
# (`_kernel_native_fold_loop`): what it adds with stands in no other loop. Julia
# 1.14 puts a line number before each statement of a source that has one.
function is_fold(body)
    lines = statements(body)
    length(lines) == 2 && Meta.isexpr(first(lines), :for, 2) && adds_to_sum(first(lines).args[2])
end
function adds_to_sum(ex)
    lines = statements(ex)
    length(lines) == 1 || return false
    step = only(lines)
    Meta.isexpr(step, :if, 2) && return adds_to_sum(step.args[2])
    Meta.isexpr(step, :(=), 2) && Meta.isexpr(step.args[2], :call) &&
        first(step.args[2].args) in (GlobalRef(Base, :add_sum), GlobalRef(RK, :_native_sum_add))
end

# Check the whole loop produced by _kernel_native_fold_loop. In particular
# the addend must not refer to an earlier accumulator or shadow a port.
function fold_parts(bindings, body, env)
    fail() = unsupported("expected an initialized generator sum")
    Meta.isexpr(bindings, :block, 2) || fail()
    range, seed = bindings.args
    loop, result = statements(body)
    Meta.isexpr(range, :(=), 2) && Meta.isexpr(seed, :(=), 2) &&
        Meta.isexpr(loop, :for, 2) || fail()
    iter, init = range.args[2], seed.args[2]
    control, block = loop.args
    Meta.isexpr(control, :(=), 2) && control.args[2] === range.args[1] &&
        length(statements(block)) == 1 || fail()
    update = only(statements(block))
    counter = control.args[1]
    names = (counter, result, range.args[1])
    all(s -> s isa Symbol && !haskey(env,s), names) && allunique(names) || fail()
    Meta.isexpr(update, :(=), 2) && update.args[1] === seed.args[1] === result || fail()
    add = update.args[2]
    Meta.isexpr(add, :call, 3) && add.args[1] === GlobalRef(Base, :add_sum) &&
        add.args[2] === result && Meta.isexpr(iter, :call, 3) &&
        iter.args[1] === GlobalRef(Base, :(:)) || fail()
    term = add.args[3]
    RK._kernel_mentions_any(term, Set([result, range.args[1]])) && fail()
    iter, init, counter, term
end

function fold_sum!(ctx, bindings, body, env, mod, captures, active=nothing)
    iter, init, counter, term = fold_parts(bindings, body, env)
    lower(x) = expr!(ctx, x, env, mod, captures)
    if iter.args[2] === 0 && active === nothing
        init === 0.0 || unsupported("lag sum needs a zero real initializer")
        return lag_sum!(ctx, lower, counter, iter.args[3], term)
    end
    iter.args[2] === 1 || unsupported("expected a sum starting at one")
    ordered_fold!(ctx, lower(iter), lower(init), counter, term, env, mod, captures, active)
end

# What the body of a fold reads. Pass shared arrays intact and each mapped
# scalar separately: `lane` is the text that reads its entry in the body.
function fold_operands!(ctx, inner, term, env, acc, lane="")
    vars = sort!([s for s in keys(env) if s !== acc && mentions(term, s) && !(env[s] isa Static)])
    args = [env[s] for s in vars]
    all(x -> x isa Union{MatrixTerm,Group,FillHistory} || x isa Term && x.element in (Int, Float64), args) || unsupported("sum arguments")
    localenv = Dict{Symbol,Any}(s => f for (s, f) in env if f isa Static)
    columns, passed = Pair{String,Any}[], Pair{String,Any}[]
    # The size of an inner fold is fixed outside the step, so pass its axis.
    term = pass_axes!(columns, term)
    for (j, s) in enumerate(vars)
        x = args[j]
        x isa FillHistory && continue
        if x isa Group
            localenv[s] = pass_fields!(ctx, inner, passed, x, "data", "v$j")
            continue
        end
        localenv[s] = x isa MatrixTerm ? MatrixTerm("data.v$j", x.rows, x.cols, x.julia_type, nothing) :
                      x.mapped ? Term("data.v$j$lane", x.element, nothing, x.bounds) :
                      formal_arg(ctx, inner, x, "data.v$j")
        push!(columns, "v$j" => x)
    end
    (; term, vars, args, localenv, columns, passed)
end
pass_axes!(columns, ex) = ex isa Expr ? Expr(ex.head, map(x -> pass_axes!(columns, x), ex.args)...) : ex
function pass_axes!(columns, fold::FillFold)
    ids = fold.ids
    if ids isa Term
        k = findfirst(c -> last(c).code == ids.code, columns)
        k === nothing && push!(columns, "axis$(length(columns)+1)" => ids)
        ids = rename(ids, "data.$(first(columns[something(k, end)]))")
    end
    FillFold(fold.init, fold.index, ids, fold.accumulator, pass_axes!(columns, fold.update))
end

# A generator supplies an addend. A loop that fills a vector supplies
# the complete next accumulator, possibly through a call of a helper.
function ordered_fold!(ctx, ids, start, counter, term, env, mod, captures, active, acc=nothing)
    start isa Term && start.element === Float64 && branch_scalar(start) ||
        unsupported("sum needs a real scalar initializer")

    # The accumulator starts at init so that the additions keep Julia's order.
    inner = local_context(ctx)
    (; term, vars, args, localenv, columns, passed) = fold_operands!(ctx, inner, term, env, acc)
    moving(x) = x isa Term && x.mapped
    n = axis(x for x in (start, args...) if moving(x))
    localenv[counter] = Term("i", Int, nothing, ids.bounds)
    acc === nothing || (localenv[acc] = Term("acc", Float64))
    before = length(ctx.definitions)
    if active === nothing && acc === nothing
        x = expr!(inner, term, localenv, mod, captures)
    else
        # In an arm each term is as lazy as the arm. Lanes are the first
        # dimension of the known values, terms the second. The terms of a
        # fold inside another fold have the next dimension to themselves.
        depth = ctx.depth
        inner = merge(inner, (; depth=depth+1))
        lanes(v) = v isa AbstractVector ? reshape(v, :, 1) : v
        know!(inner, localenv[counter],
              reshape(first(ids.bounds):last(ids.bounds), ntuple(_ -> 1, depth)..., :))
        foreach((s, a) -> moving(a) && know!(inner, localenv[s], lanes(known(ctx, a))), vars, args)
        for (s, h) in zip(vars, args)
            h isa FillHistory || continue
            k = findfirst(==(h.clock), args)
            k === nothing && unsupported("a lag without the step index")
            localenv[s] = FillHistory(localenv[vars[k]], localenv[counter])
            push!(columns, "memory" => Term("state.mem", Float64, ids.n))
        end
        on = nothing
        if active !== nothing
            push!(args, active)
            push!(columns, "active" => active)
            on = Term("data.active", Bool)
            know!(inner, on, lanes(known(ctx, active)))
            n = axis(x for x in (start, args...) if moving(x))
        end
        x = branch!(inner, term, localenv, mod, captures, on)
    end
    x isa Term && x.n === nothing && x.element === Float64 || unsupported("non-real summand")
    append!(columns, read_fields(passed, "data", ["$x"; ctx.definitions[before+1:end]]))
    name = "$(ctx.name)_fold$(length(ctx.definitions)+1)"
    params = join(["init", "ids", ("a$j" for j in eachindex(columns))...], ", ")
    data = isempty(columns) ? "0" : "record($(join(("$f = a$j" for (j, (f, _)) in enumerate(columns)), ", ")))"
    update = acc === nothing ? "acc + $x" : x.code
    push!(ctx.definitions, "$(name)_step(acc, i, data) = $update")
    push!(ctx.definitions, "$name($params) = scan($(name)_step, init, ids, $data)[lengthof(ids)]")
    actual(x) = n !== nothing && !moving(x) && (x isa MatrixTerm || x.n !== nothing) ? "[$x]" : x.code
    inputs = join(actual.((start, ids, last.(columns)...)), ", ")
    code = n === nothing ? "$name($inputs)" : "broadcast($name, $inputs)"
    Term(code, Float64, n, nothing, n !== nothing)
end

# For d = 0:min(D-1,H+t-1) the two branches x[t-d] and past[H+(t-d)]
# select the same position in the timeline past followed by x. Prove this
# identity before constructing the window. No branch computes an index
# into the other array, and an unavailable lag is excluded before multiplying.
function lag_sum!(ctx, lower, lag, stop, term)
    fail() = unsupported("unverified lag sum index or range")
    function pair(ex, op)
        Meta.isexpr(ex, :call, 3) && ex.args[1] === op || fail()
        ex.args[2], ex.args[3]
    end
    function minus_one(ex)
        x, one = pair(ex, GlobalRef(Base, :-))
        one === 1 || fail()
        x
    end
    function vector(ref, index)
        Meta.isexpr(ref, :ref, 2) && ref.args[1] isa Symbol && ref.args[2] == index || fail()
        x = lower(ref.args[1])
        x isa Term && !x.mapped && x.n !== nothing && x.element === Float64 || fail()
        x
    end
    function extent(ex, x)
        ex isa Symbol || fail()
        d = lower(ex)
        d isa Term && d.element === Int && d.n === nothing && d.bounds == (x.n,x.n) ||
            unsupported("lag sum extent does not match vector length")
    end
    plus = GlobalRef(Base, :+)
    width, available = pair(stop, GlobalRef(Base, :min))
    weight, value = pair(term, GlobalRef(RK, :_native_mul))
    w = vector(weight, Expr(:call, plus, lag, 1))
    extent(minus_one(width), w)
    cursor = minus_one(available)
    history = Meta.isexpr(value, :if, 3)
    h, clock = history ? pair(cursor, plus) : (nothing, cursor)
    clock isa Symbol && clock !== lag || fail()
    index = Expr(:call, GlobalRef(Base, :-), clock, lag)
    if history
        guard, current, previous = value.args
        guard == Expr(:call, GlobalRef(Base, :>=), index, 1) || fail()
        past = vector(previous, Expr(:call, plus, h, index))
        extent(h, past)
        value = current
    end
    x = vector(value, index)
    t = lower(clock)
    t isa Term && t.mapped && t.julia_type <: AbstractUnitRange{Int} &&
        t.n == x.n && t.bounds == (1, x.n) || fail()

    # Fixed capacity, one slot per weight. Only the occupied slots count.
    name = "$(ctx.name)_lag$(length(ctx.definitions)+1)"
    start = "zeros(lengthof($w))"
    if history
        rev = "$past[(lengthof($past) + 1) .- indicesof($past)]"
        start = "cat($rev, $start)[indicesof($w)]"
    end
    hlen = history ? "lengthof($past)" : "0"
    push!(ctx.definitions, "$(name)_sum(mem, w, n) = record(mem = mem, " *
          "value = sum(ifelse.(indicesof(w) .<= min(lengthof(w), n), w, 0.0) .* mem))")
    push!(ctx.definitions, "$name(s, i, data) = $(name)_sum(" *
          "cat([data.x[i]], s.mem)[indicesof(data.w)], data.w, data.h + i)")
    init = "record(mem = $start, value = 0.0)"
    data = "record(w = $w, x = $x, h = $hlen)"
    Term("scan($name, $init, $t, $data).value", Float64, x.n, nothing, true)
end
