# At step t the window runs backwards from output H+t-1. Position 1
# contains the newest value. A direct lag needs at most H slots. A
# weighted sum needs one slot per weight, including on the first step.
mutable struct HistoryWindow
    prefix::Term
    clock::Term
    shared::IdDict{Term,Term}
    weights::Union{Nothing,Term}
    direct::Bool
    # Whether a read needs the whole path, the axes of its sums with their
    # sizes, and those of them that a lag runs over.
    whole::Bool
    axes::Vector{Pair{String,Term}}
    lags::Set{String}
end

# Prove i = t + offset, with a bounded offset. An interval for i alone
# cannot show that no step reads its own output or a future one.
function follows_clock(ctx, i, clock)
    i === clock && return true
    op = get(ctx.offsets, i, nothing)
    op === nothing && return false
    f, a, b = op
    fixed(x) = x.bounds !== nothing && first(x.bounds) == last(x.bounds)
    (f === (+) || f === (-)) && fixed(b) && follows_clock(ctx, a, clock) && return true
    f === (+) && fixed(a) && follows_clock(ctx, b, clock)
end

function read_index(ctx, h::HistoryWindow, i)
    i isa Term && i.element === Int && i.n === nothing &&
        follows_clock(ctx, i, h.clock) && 1 <= first(i.bounds) <= h.prefix.n ||
        return guarded_read(ctx, h, i, nothing)
    h.direct = true
    Term("state.mem[(lengthof(data.seed) + t) - $i]", Float64)
end

history_call(ex, f) = Meta.isexpr(ex, :call, 3) && ex.args[1] === f ? (ex.args[2], ex.args[3]) : nothing

# Recognize the reduction's recorded iterator, initializer and update,
# independent of the model's port names. The range must be exactly
# 1:min(length(w), H+t-1) and the update w[s] * earlier[H+t-s]. This sum
# needs only a window of length(w) values. Return nothing for any other sum.
function aligned_sum!(ctx, f::RK._KernelReduction{II,XI}, args) where {II,XI}
    function parts(op, values)
        names, body, captures = RK.Emission.operation_body((m...) -> unsupported(string(m...)), op, RK._NO_KERNEL_SOURCE)
        env = Dict{Symbol,Any}(zip(names, values))
        lower(x) = expr!(ctx, x, env, RK._kernel_endpoint_source_module(op), captures)
        names, body, lower
    end
    call(ex, f) = something(history_call(ex, f), (nothing, nothing))
    # Names and their integer offsets, which translate without a definition.
    position(x) = x isa Union{Symbol,Int} || Meta.isexpr(x, :call, 3) &&
        x.args[1] in (GlobalRef(Base, :+), GlobalRef(Base, :-)) && all(position, x.args[2:3])
    _, init, _ = parts(f.init, (args[j] for j in XI))
    init === 0.0 || return nothing
    _, iter, bound = parts(f.iterator, (args[j] for j in II))
    lo, stop = call(iter, GlobalRef(Base, :(:)))
    width, available = call(stop, GlobalRef(Base, :min))
    cursor, one = call(available, GlobalRef(Base, :-))
    lo === 1 && one === 1 && position(width) && position(cursor) || return nothing
    names, body, lower = parts(f.step, (nothing, nothing, args...))
    Meta.isexpr(body, :let, 2) && Meta.isexpr(body.args[1], :block, 1) || return nothing
    binding = only(body.args[1].args)
    Meta.isexpr(binding, :(=), 2) && binding.args[1] isa Symbol && binding.args[2] === names[2] ||
        return nothing
    lag = binding.args[1]
    acc, term = call(body.args[2], GlobalRef(Base, :add_sum))
    weight, value = call(term, GlobalRef(RK, :_native_mul))
    acc === names[1] && Meta.isexpr(weight, :ref, 2) && weight.args[2] === lag &&
        Meta.isexpr(value, :ref, 2) || return nothing
    at, index = call(value.args[2], GlobalRef(Base, :-))
    index === lag && position(at) && value.args[1] isa Symbol && weight.args[1] isa Symbol ||
        return nothing
    g, write = bound(width), bound(cursor)
    h, w = lower(value.args[1]), lower(weight.args[1])
    h === ctx.history && lower(at) === write &&
        write isa Term && write.element === Int && write.n === nothing &&
        follows_clock(ctx, write, h.clock) && first(write.bounds) == h.prefix.n + 1 &&
        w isa Term && haskey(h.shared, w) && w.element === Float64 && w.n !== nothing &&
        g isa Term && g.n === nothing && g.element === Int && g.bounds == (w.n, w.n) &&
        (h.weights === nothing || h.weights === h.shared[w]) || return nothing
    h.weights = h.shared[w]
    # The unfilled tail has no weight. Mask before multiplying so an
    # unused weight, even a nonfinite one, cannot affect the result.
    ids = "indicesof($w)"
    Term("sum(ifelse.($ids .< $write, $w, 0.0) .* state.mem[$ids])", Float64)
end

# The lag of H+t-k is k. Over the axis k of a sum it needs one slot for each
# entry of the axis. The lag of P+t-k, for an axis of P entries, is at most H.
# Sizes are the same where their text is, for the text serves every size.
function axis_lag!(ctx, h, i)
    added, taken = Term[], Term[]
    function split!(x, plus, minus)
        op = get(ctx.values, mapped(x, false), nothing)
        op isa Deferred && length(op.args) == 2 && (op.f === (+) || op.f === (-)) || return push!(plus, x)
        split!(op.args[1], plus, minus)
        op.f === (+) ? split!(op.args[2], plus, minus) : split!(op.args[2], minus, plus)
    end
    split!(i, added, taken)
    clock = findfirst(==(h.clock), added)
    clock !== nothing && length(added) == 2 && length(taken) == 1 || return false
    size = get(h.shared, added[3-clock], nothing)
    k = findfirst(a -> "data." * first(a) == only(taken).code, h.axes)
    (size === nothing || k === nothing) && return false
    name, entries = h.axes[k]
    if size == call!(ctx, length, (h.prefix,))
        push!(h.lags, name)
    elseif size == entries
        h.direct = true
    else
        return false
    end
    true
end

# A read at any position of the path so far. Its index is proven for every
# step, and for every term of a sum, from the integers of this binding.
function guarded_read(ctx, h::HistoryWindow, i, active)
    scalar_index(i) || unsupported("history= expected a scalar integer index")
    selected = active === nothing ? true : known(ctx, active)
    all(broadcast((c, j, t) -> c === false || j !== missing && 1 <= j < h.prefix.n + t,
                  selected, known(ctx, i), known(ctx, h.clock))) || unsupported(
        "history= index must read the prefix or a strictly earlier output, and $i is not proven to")
    axis_lag!(ctx, h, i) || (h.whole = true)
    dot = i.n === nothing ? "" : "."
    lag = Term("((lengthof(data.seed) + t) $dot- $i)", Int, i.n, nothing, i.mapped)
    at = guarded_index(lag, active)
    Term("state.mem[$at]", Float64, at.n, nothing, at.n !== nothing)
end

# A history step reads its indices and locals many times. Emit it as functions
# over the scan state, so that each expression is an argument and not a copy.
atomic(x) = occursin(r"^[\w.]+(\[\w+\])?\z", x.code)
function history_step!(ctx, f, args, source, mod)
    names, actual, locals = Term[], Term[], Pair{Term,Term}[]
    inner = merge(ctx, (; locals))
    formals = map(enumerate(args)) do (i, x)
        x isa Term && x.n === nothing && !atomic(x) || return x
        push!(actual, x)
        push!(names, know!(ctx, rename(x, "arg$i"), known(ctx, x)))
        last(names)
    end
    function define(params, body)
        id = "$(ctx.name)_helper$(length(ctx.definitions)+1)"
        push!(ctx.definitions, "$id($(join(params, ", "))) = $body")
        id
    end
    function call(y::Term)
        literal(y) && return y
        y.n === nothing || unsupported("history= step value must be scalar")
        # Keep the locals that this value reads, directly or through another.
        used, texts = Pair{Term,Term}[], [y.code]
        for l in Iterators.reverse(locals)
            any(text -> occursin(Regex("\\b$(first(l))\\b"), text), texts) || continue
            pushfirst!(used, l)
            push!(texts, last(l).code)
        end
        body = y.code
        if !isempty(used) && y == first(last(used))
            body = last(pop!(used)).code
        end
        scope = ["state", "t", "data", names..., first.(used)...]
        id = define(scope, body)
        # A local may read the ones before it, so bind the last one first.
        for l in Iterators.reverse(used)
            pop!(scope)
            id = define(scope, "$id($(join([scope..., last(l)], ", ")))")
        end
        z = Term("$id($(join(["state", "t", "data", actual...], ", ")))", y.element, nothing, y.bounds)
        y.element === Int ? know!(ctx, z, known(inner, y)) : z
    end
    call(y::Tuple) = map(call, y)
    call(y) = unsupported("history= step result")
    call(source!(inner, f, formals, source; mod, read=(xs...) -> expr!(xs...)))
end

# Give a scalar expression in a history step a name. Outside of one, and in
# the separate function of a call inside an arm, it keeps its text.
bind!(::Nothing, x) = x
function bind!(ctx, x)
    locals = ctx.locals
    locals !== nothing && x isa Term && x.n === nothing && !atomic(x) && !literal(x) || return x
    y = know!(ctx, rename(x, "local$(length(locals)+1)"), known(ctx, x))
    push!(locals, y => x)
    y
end

reads_history(ctx, ex, env) = haskey(ctx, :history) &&
    any(p -> p.second === ctx.history && RK._kernel_mentions_any(ex, Set([p.first])), env)

# A sum over 1:n or 1:min(n, m), where n is a size shared by all steps. The
# axis has n terms at every step. A term beyond m is not selected, so its
# reads and its product use valid operands and it adds zero.
function masked_sum!(ctx, bindings, body, env, mod, captures, active)
    iter, init, counter, term = fold_parts(bindings, body, env)
    iter.args[2] === 1 && init === 0.0 ||
        unsupported("history= sum must start at one with a zero real initializer")
    stop = iter.args[3]
    limits = Meta.isexpr(stop, :call, 3) && stop.args[1] === GlobalRef(Base, :min) ?
        stop.args[2:3] : [stop]
    limits = [branch!(ctx, x, env, mod, captures, active) for x in limits]
    h = ctx.history
    k = findfirst(x -> haskey(h.shared, x) && x.element === Int && x.bounds !== nothing &&
                       first(x.bounds) == last(x.bounds) > 0, limits)
    k === nothing && unsupported("history= sum needs a positive size shared by all steps")
    n = first(limits[k].bounds)
    name = "axis_" * replace(limits[k].code, "data." => "")
    any(a -> first(a) == name, h.axes) || push!(h.axes, name => h.shared[limits[k]])
    id = Term("data.$name", Int, n, (1, n), true)
    # Steps are the first dimension of the known values, terms the second.
    know!(ctx, id, reshape(1:n, 1, n))
    mask = nothing
    if length(limits) == 2
        mask = mapped(predicate!(ctx, <=, (id, limits[3-k])), true)
        active = active === nothing ? mask : mapped(predicate!(ctx, &, (active, mask)), true)
    end
    x = branch!(ctx, term, merge(env, Dict{Symbol,Any}(counter => id)), mod, captures, active)
    x isa Term && x.mapped && x.n == n && x.element === Float64 || unsupported("history= sum of a non-real term")
    mask === nothing || (x = selection(mask, x, Term("0.0", Float64)))
    bind!(ctx, Term("sum($x)", Float64))
end

function history_scan!(ctx, op, step, args)
    haskey(ctx, :history) && unsupported("nested history= scan")
    haskey(ctx, :cell) && unsupported("history= scan inside a plate")
    seed, prefix = first(args), last(args)
    prefix isa Term && !prefix.mapped && prefix.element === Float64 && prefix.n !== nothing ||
        unsupported("history= needs a real vector prefix")
    seed isa Term && seed.n === nothing && seed.element in (Int, Float64) ||
        unsupported("history= needs a scalar carry")
    shared = RK._scan_shared_parameters(op)
    iterated = [j for j in 2:length(args)-1 if !(j in shared || args[j] isa Function)]
    isempty(iterated) && unsupported("history= needs a step axis")
    all(j -> args[j] isa Function || args[j] isa Union{MatrixTerm,Group} && j in shared ||
             args[j] isa Term && !args[j].mapped && args[j].element in (Int, Float64), eachindex(args)) &&
        all(j -> args[j].n !== nothing, iterated) ||
        unsupported("history= needs real or integer sequences")
    n = axis(args[iterated])
    n > 0 || unsupported("empty history= step axis")
    clock = Term("t", Int, nothing, (1,n))
    h = HistoryWindow(prefix, clock, IdDict{Term,Term}(), nothing, false, false, Pair{String,Term}[], Set{String}())
    inner = merge(local_context(ctx), (; history=h, trajectories=empty(ctx.trajectories)))
    know!(inner, clock, 1:n)
    params = Any[Term("state.carry", seed.element)]
    columns = ["seed = $prefix"]
    passed = Pair{String,Any}[]
    before = length(ctx.definitions)
    for j in 2:length(args)-1
        a = args[j]
        if a isa Function
            push!(params, a)
            continue
        elseif a isa Group
            known_fields = length(passed)
            push!(params, pass_fields!(ctx, inner, passed, a, "data", "arg$j"))
            for (f, x) in passed[known_fields+1:end]
                x isa Term && (h.shared[rename(x, "data.$f")] = x)
            end
            continue
        elseif a isa MatrixTerm
            push!(params, MatrixTerm("data.arg$j", a.rows, a.cols, a.julia_type, nothing))
        elseif j in shared
            formal = formal_arg(ctx, inner, a, "data.arg$j")
            h.shared[formal] = a
            push!(params, formal)
        elseif a.julia_type <: AbstractUnitRange{Int} && a.bounds == (1, n)
            push!(params, clock)
            continue
        else
            push!(params, step_arg(ctx, inner, a, "data.arg$j[t]"))
        end
        push!(columns, "arg$j = $a")
    end
    push!(params, h)
    state, value = body!(inner, step, params)
    state isa Term && state.n === nothing && state.element === seed.element &&
        value isa Term && value.n === nothing && value.element === Float64 ||
        unsupported("history= needs a fixed scalar carry and one real output")
    mem = "$prefix[(lengthof($prefix) + 1) .- indicesof($prefix)]"
    append!(columns, "$f = $x" for (f, x) in
            read_fields(passed, "data", ["$state $value"; ctx.definitions[before+1:end]]))
    append!(columns, ("$name = indicesof(zeros($n))" for (name, n) in h.axes))
    # What a window must hold beside the prefix, and its positions. A window is
    # fixed for this binding, even when the number of available lags grows.
    windows = ["zeros($n)" => "indicesof(zeros($n))" for (name, n) in h.axes if name in h.lags && !h.whole]
    w = h.weights
    w === nothing || push!(windows, "zeros(lengthof($w))" => "indicesof($w)")
    # No size of a shorter window follows from the shapes alone.
    h.whole && pushfirst!(windows, "zeros(lengthof($(args[first(iterated)])))" => "")
    isempty(windows) || (mem = "cat($(join([mem; first.(windows)], ", ")))")
    # Retain the full prefix for direct reads.
    length(windows) == 1 && !h.whole && !h.direct && (mem = "$mem[$(last(only(windows)))]")
    xs = args[first(iterated)]
    code = window_scan!(ctx, mem, columns, "indicesof($xs)", seed, state, value)
    path = Term("cat($prefix, $code)", Float64, prefix.n + n)
    ctx.trajectories[path] = (prefix, Term(code, Float64, n))
    path
end

# The newest value goes in slot one. In a helper that fills a fresh
# vector the prefix is empty and the first step computes the first entry.
function window_scan!(ctx, mem, columns, series, seed, state, value)
    name = "$(ctx.name)_step$(length(ctx.definitions)+1)"
    push!(ctx.definitions, "$(name)_push(mem, c, y) = " *
          "record(mem = cat([y], mem)[indicesof(mem)], carry = c, value = y)")
    push!(ctx.definitions, "$name(state, t, data) = $(name)_push(state.mem, $state, $value)")
    initial = "record(mem = $mem, carry = $seed, value = 0.0)"
    data = "record($(join(columns, ", ")))"
    "scan($name, $initial, $series, $data).value"
end

function history_tail(ctx, x, start)
    path = x isa Term ? get(ctx.trajectories, x, nothing) : nothing
    path === nothing && unsupported("expected a seeded scan before an end slice")
    prefix, outputs = path
    offset = start isa Term ? get(ctx.offsets, start, nothing) : nothing
    offset !== nothing && offset[1] === (+) &&
        (offset[2] === call!(ctx, length, (prefix,)) ||
         is_size(ctx, offset[2]) && offset[2].bounds == (prefix.n, prefix.n)) &&
        offset[3] === Term("1", Int, nothing, (1, 1)) ||
        unsupported("expected the first output after the history= prefix")
    outputs
end
