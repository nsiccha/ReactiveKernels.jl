# At step t the window runs backwards from output H+t-1. Position 1
# contains the newest value. A direct lag needs at most H slots. A
# weighted sum needs one slot per weight, including on the first step.
mutable struct HistoryWindow
    prefix::Term
    clock::Term
    shared::IdDict{Term,Term}
    weights::Union{Nothing,Term}
    direct::Bool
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
        unsupported("history= index must read the prefix or a strictly earlier output")
    h.direct = true
    Term("state.mem[(lengthof(data.seed) + t) - $i]", Float64)
end

function history_call(ex, f)
    Meta.isexpr(ex, :call, 3) && ex.args[1] === f ||
        unsupported("unverified history= reduction")
    ex.args[2], ex.args[3]
end

# Recognize the reduction's recorded iterator, initializer and update,
# independent of the model's port names. The range must be exactly
# 1:min(length(w), H+t-1) and the update w[s] * earlier[H+t-s].
function history_sum!(ctx, f::RK._KernelReduction{II,XI}, args) where {II,XI}
    function parts(op, values)
        names, body, captures = RK._translation_op_body(op, RK._NO_KERNEL_SOURCE)
        env = Dict{Symbol,Any}(zip(names, values))
        lower(x) = expr!(ctx, x, env, RK._kernel_endpoint_source_module(op), captures)
        names, body, lower
    end
    _, init, _ = parts(f.init, (args[j] for j in XI))
    init === 0.0 || unsupported("history= sum needs a zero real initializer")
    _, iter, bound = parts(f.iterator, (args[j] for j in II))
    lo, stop = history_call(iter, GlobalRef(Base, :(:)))
    width, available = history_call(stop, GlobalRef(Base, :min))
    cursor, one = history_call(available, GlobalRef(Base, :-))
    lo === 1 && one === 1 || unsupported("history= lag range must begin at one")
    g, write = bound(width), bound(cursor)
    names, body, lower = parts(f.step, (nothing, nothing, args...))
    Meta.isexpr(body, :let, 2) && Meta.isexpr(body.args[1], :block, 1) ||
        unsupported("history= sum needs one lag variable")
    binding = only(body.args[1].args)
    Meta.isexpr(binding, :(=), 2) && binding.args[1] isa Symbol && binding.args[2] === names[2] ||
        unsupported("history= sum needs one lag variable")
    lag = binding.args[1]
    acc, term = history_call(body.args[2], GlobalRef(Base, :add_sum))
    weight, value = history_call(term, GlobalRef(RK, :_native_mul))
    acc === names[1] && Meta.isexpr(weight, :ref, 2) && weight.args[2] === lag &&
        Meta.isexpr(value, :ref, 2) || unsupported("history= sum needs aligned lag weights")
    at, index = history_call(value.args[2], GlobalRef(Base, :-))
    h, w = lower(value.args[1]), lower(weight.args[1])
    h === ctx.history && index === lag && lower(at) === write &&
        write isa Term && write.element === Int && write.n === nothing &&
        follows_clock(ctx, write, h.clock) &&
        first(write.bounds) == h.prefix.n + 1 ||
        unsupported("history= lag must read strictly earlier outputs")
    w isa Term && haskey(h.shared, w) && w.element === Float64 && w.n !== nothing &&
        g isa Term && g.n === nothing && g.element === Int && g.bounds == (w.n, w.n) ||
        unsupported("history= sum needs the length of its shared weight vector")
    h.weights === nothing || h.weights === h.shared[w] ||
        unsupported("history= sums need one shared weight vector")
    h.weights = h.shared[w]
    # The unfilled tail has no weight. Mask before multiplying so an
    # unused weight, even a nonfinite one, cannot affect the result.
    ids = "indicesof($w)"
    Term("sum(ifelse.($ids .< $write, $w, 0.0) .* state.mem[$ids])", Float64)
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
    iterated = setdiff(2:length(args)-1, shared)
    isempty(iterated) && unsupported("history= needs a step axis")
    all(x -> x isa Term && !x.mapped && x.element in (Int, Float64), args) &&
        all(j -> args[j].n !== nothing, iterated) ||
        unsupported("history= needs real or integer sequences")
    n = axis(args[iterated])
    n > 0 || unsupported("empty history= step axis")
    clock = Term("t", Int, nothing, (1,n))
    h = HistoryWindow(prefix, clock, IdDict{Term,Term}(), nothing, false)
    inner = merge(local_context(ctx), (; history=h, trajectories=empty(ctx.trajectories)))
    know!(inner, clock, 1:n)
    params = Any[Term("state.carry", seed.element)]
    columns = ["seed = $prefix"]
    for j in 2:length(args)-1
        a = args[j]
        if j in shared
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
    if h.weights !== nothing
        # The window is fixed for this binding, even when the number of
        # available lags grows. Retain the full prefix for direct reads.
        w = h.weights
        mem = "cat($mem, zeros(lengthof($w)))"
        h.direct || (mem = "$mem[indicesof($w)]")
    end
    name = "$(ctx.name)_step$(length(ctx.definitions)+1)"
    push!(ctx.definitions, "$(name)_push(mem, c, y) = " *
          "record(mem = cat([y], mem)[indicesof(mem)], carry = c, value = y)")
    push!(ctx.definitions, "$name(state, t, data) = $(name)_push(state.mem, $state, $value)")
    xs = args[first(iterated)]
    initial = "record(mem = $mem, carry = $seed, value = 0.0)"
    data = "record($(join(columns, ", ")))"
    code = "scan($name, $initial, indicesof($xs), $data).value"
    path = Term("cat($prefix, $code)", Float64, prefix.n + n)
    ctx.trajectories[path] = (prefix, Term(code, Float64, n))
    path
end

function history_tail(ctx, x, start)
    path = x isa Term ? get(ctx.trajectories, x, nothing) : nothing
    path === nothing && unsupported("expected a seeded scan before an end slice")
    prefix, outputs = path
    offset = start isa Term ? get(ctx.offsets, start, nothing) : nothing
    offset !== nothing && offset[1] === (+) &&
        offset[2] === call!(ctx, length, (prefix,)) &&
        offset[3] === Term("1", Int, nothing, (1, 1)) ||
        unsupported("expected the first output after the history= prefix")
    outputs
end
