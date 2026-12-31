# A private vector filled in order. Prove coverage from the source, before
# reading any branch, even one that is unreachable for the current inputs.
# A write becomes the value of its arm. An inner loop becomes an ordered
# scalar fold, and only a read of the result requires a history window.
struct FillFold
    init::Any
    index::Symbol
    ids::Any
    accumulator::Symbol
    update::Any
end
# The range lo:hi of an inner loop whose ends depend on the outer pass.
struct Interval
    lo::Any
    hi::Any
end

# An inner loop can hold another one, so these also look inside a fold.
mentions(ex, name) = ex === name ||
    ex isa Expr && !(ex.head in (:quote, :inert)) && any(x -> mentions(x, name), ex.args)
mentions(x::Interval, name) = mentions(x.lo, name) || mentions(x.hi, name)
mentions(x::FillFold, name) = any(y -> mentions(y, name), (x.init, x.ids, x.update))
has_fold(ex) = ex isa FillFold || ex isa Expr && any(has_fold, ex.args)

struct FillHistory
    clock::Term
    lag::Union{Nothing,Term}
end

# The only two positions a step can read are t-1 and t-k for the counter
# of its inner fold. Neither a coincidentally equal input nor a later step
# can stand in for one of these. Check availability under the actual guard.
function guarded_read(ctx, h::FillHistory, i, active)
    scalar_index(i) || unsupported("expected a scalar lag index")
    op = get(ctx.offsets, i, nothing)
    op !== nothing && op[1] === (-) && op[2] === h.clock &&
        (op[3] === h.lag || op[3].code == "1") ||
        unsupported("expected an earlier entry indexed by the step minus a positive lag, got $i")
    selected_inside(ctx, i, last(h.clock.bounds), active) ||
        unsupported("read of an uninitialized entry at $i")
    memory = h.lag === nothing ? "state.mem" : "data.memory"
    Term("$memory[$(op[3])]", Float64)
end

# While the vector is incomplete its only use can be an indexed read.
# Its length, shape or identity cannot be inferred from a history window.
function check_fill_reads(ex, output)
    ex === output && unsupported("use of the unfinished vector $output")
    ex isa Expr || return
    if Meta.isexpr(ex, :ref, 2) && first(ex.args) === output
        check_fill_reads(last(ex.args), output)
    else
        foreach(x -> check_fill_reads(x, output), ex.args)
    end
end

# Constructors can appear directly or as the entire source of a call
# supplied by a registered provider. Read that source with the actual types.
function fill_shape(ctx, ex, env, mod, rank; provider=true)
    if Meta.isexpr(ex, :block)
        lines = statements(ex)
        length(lines) == 1 && (ex = only(lines))
    end
    array = Array{Float64,rank}
    Meta.isexpr(ex, :call) || unsupported("expected a fresh $array, got $ex")
    lower(x) = expr!(ctx, x, env, mod, (;))
    head = first(ex.args)
    T = julia_type(head, env, mod, (;))
    if T === Array{Float64} || T === array
        length(ex.args) >= 3 && lower(ex.args[2]) === Constant(undef) ||
            unsupported("expected $array made with undef in $ex")
        dims = Tuple(lower(x) for x in ex.args[3:end])
        length(dims) == 1 && only(dims) isa Tuple && (dims = only(dims))
        length(dims) == rank && all(n -> n isa Term && n.element === Int && n.n === nothing &&
            n.bounds !== nothing && first(n.bounds) == last(n.bounds) > 0, dims) ||
            unsupported("expected $rank positive dimensions in $ex")
        return dims
    end
    if provider && T === nothing
        f = lower(head)
        args = lower.(ex.args[2:end])
        source = RK._provided_source(f, Tuple(argument_type(x) for x in args))
        if source !== nothing && length(source) == 3
            names, body, owner = source
            return fill_shape(ctx, body, Dict{Symbol,Any}(zip(names, args)), owner, rank; provider=false)
        end
    end
    unsupported("expected a fresh $array in $ex")
end

function fill_control(loop)
    Meta.isexpr(loop, :for, 2) && Meta.isexpr(loop.args[1], :(=), 2) &&
        loop.args[1].args[1] isa Symbol || unsupported("expected one loop index in $loop")
    loop.args[1].args
end

# Only the final statement of a pass, or of each of its arms, may write.
# No other mutation, loop-carried local or nested assignment is implicit.
function fill_value(ex, output, index)
    if Meta.isexpr(ex, :block)
        lines = statements(ex)
        isempty(lines) && unsupported("missing write to $output[$index]")
        return Expr(:block, lines[1:end-1]..., fill_value(last(lines), output, index))
    elseif Meta.isexpr(ex, (:if, :elseif), 3)
        return Expr(:if, ex.args[1], (fill_value(a, output, index) for a in ex.args[2:3])...)
    end
    Meta.isexpr(ex, :(=), 2) && ex.args[1] == Expr(:ref, output, index) ||
        unsupported("expected exactly one write to $output[$index], got $ex")
    ex.args[2]
end

function fill_locals(ex, reserved)
    names = RK._kernel_scope_assignments!(Set{Symbol}(), ex)
    for name in names
        name in reserved && unsupported("loop would reassign $name in $ex")
    end
    union(reserved, names)
end

function fill_expression(ex)
    ex isa Expr || return
    ex.head in (:(=), :for, :while, :let, :local, :return, :break, :continue) &&
        unsupported("unexpected statement $ex")
    foreach(fill_expression, ex.args)
end

# The next accumulator of one pass. An `if` without an else keeps it.
function fold_value(ex, acc)
    if Meta.isexpr(ex, :block)
        lines = statements(ex)
        isempty(lines) && unsupported("empty inner loop")
        return Expr(:block, lines[1:end-1]..., fold_value(last(lines), acc))
    elseif Meta.isexpr(ex, (:if, :elseif))
        other = length(ex.args) == 3 ? fold_value(ex.args[3], acc) : acc
        return Expr(:if, ex.args[1], fold_value(ex.args[2], acc), other)
    end
    Meta.isexpr(ex, :(=), 2) && ex.args[1] === acc || unsupported("expected an update of $acc, got $ex")
    ex.args[2]
end

# The axis of an inner loop. One that all outer passes share is a range from
# one. Otherwise keep both ends, to read them where the loop runs.
function fold_axis!(ctx, domain, env, mod, reserved, axes)
    fill_expression(domain)
    if RK._kernel_mentions_any(domain, setdiff(reserved, keys(env)))
        Meta.isexpr(domain, :call, 3) && expr!(ctx, domain.args[1], env, mod, (;)) === (:) ||
            unsupported("inner range $domain depends on a loop local")
        return Interval(domain.args[2:3]...)
    end
    ids = expr!(ctx, domain, env, mod, (;))
    is_vector(ids) && ids.julia_type <: AbstractUnitRange{Int} &&
        ids.bounds == (1, ids.n) && ids.n > 0 || unsupported("expected a range from one, got $domain")
    push!(axes, ids)
    ids
end

# Reconstruct the inner update as written, including temporaries introduced
# by Julia for a conditional summand. Its only carry is the initialized local.
function fill_body(ctx, ex, env, mod, reserved, axes)
    if Meta.isexpr(ex, (:if, :elseif), 3)
        fill_expression(ex.args[1])
        return Expr(:if, ex.args[1], (fill_body(ctx, a, env, mod, reserved, axes) for a in ex.args[2:3])...)
    elseif !Meta.isexpr(ex, :block)
        fill_expression(ex)
        return ex
    end
    lines = statements(ex)
    out = Any[]
    for line in lines[1:end-1]
        if Meta.isexpr(line, :for)
            binding = isempty(out) ? nothing : pop!(out)
            Meta.isexpr(binding, :(=), 2) && binding.args[1] isa Symbol && !has_fold(binding) ||
                unsupported("expected an initializer before $line")
            acc, init = binding.args
            counter, domain = fill_control(line)
            counter in reserved && unsupported("shadowed index $counter")
            ids = fold_axis!(ctx, domain, env, mod, reserved, axes)
            update = fold_value(line.args[2], acc)
            names = fill_locals(update, union(reserved, [counter]))
            update = fill_body(ctx, update, env, mod, names, axes)
            push!(out, Expr(:(=), acc, FillFold(init, counter, ids, acc, update)))
        else
            check_update(line)
            push!(out, line)
        end
    end
    Expr(:block, out..., fill_body(ctx, last(lines), env, mod, reserved, axes))
end

function check_update(line)
    if Meta.isexpr(line, :(=), 2)
        first(line.args) isa Symbol || unsupported("unexpected write $line")
        fill_expression(last(line.args))
    elseif Meta.isexpr(line, :block)
        foreach(check_update, statements(line))
    elseif Meta.isexpr(line, (:if, :elseif), 3)
        fill_expression(line.args[1])
        foreach(check_update, line.args[2:3])
    else
        fill_expression(line)
    end
end

function branch!(ctx, fold::FillFold, env, mod, captures, active=nothing)
    start = branch!(ctx, fold.init, env, mod, captures, active)
    history = any(x -> x isa FillHistory, values(env))
    if fold.ids isa Interval
        history && unsupported("a range that changes with the step, beside a read of an earlier entry")
        return interval_fold!(ctx, start, fold, env, mod, captures, active)
    end
    ids = history ? rename(fold.ids, "data.lags") : fold.ids
    ordered_fold!(ctx, ids, start, fold.index, fold.update, env, mod, captures,
                  active, fold.accumulator)
end

# RK checks the reads of an interval at each of its steps, up to this many.
# For more steps it knows only their range, so a wide range costs no memory.
const CHECKED_STEPS = 2^20

# One end of an interval: the integer input it reads at the output index, or
# `nothing` for an end that all passes share, and its value in each pass.
function interval_end!(ctx, x, ex, n)
    x isa Term && x.element === Int && branch_scalar(x) || unsupported("range end $ex is not an integer")
    plain(y) = !y.mapped && occursin(r"^[\w.]+\z", y.code)
    if x.mapped
        source = get(ctx.values, mapped(x, false), nothing)
        if source isa Deferred && source.f === getindex
            from, at = source.args
            raw = get(ctx.indices, from, nothing)
            raw !== nothing && plain(from) && length(raw) == n && counts_to(at, n) && return from, raw
        end
    elseif plain(x) || literal(x) || is_size(ctx, x)
        value = known(ctx, x)
        value isa Int && return nothing, fill(value, n)
    end
    unsupported("range end $ex must be shared, or read at the output index from an integer input " *
        "with one entry per output")
end

# All passes together take one scan over their steps in order. The first step
# of a pass starts from its initial value. FlatPPL needs the number of steps
# as a size, and can add up an integer input but not a computed vector.
function interval_fold!(ctx, start, fold, env, mod, captures, active)
    active === nothing || unsupported("a range that changes with the output index, in a conditional arm")
    ctx.depth == 1 || unsupported("a range that changes with an enclosing inner loop")
    start isa Term && start.element === Float64 && branch_scalar(start) ||
        unsupported("sum needs a real scalar initializer")
    lo, hi = (branch!(ctx, ex, env, mod, captures) for ex in (fold.ids.lo, fold.ids.hi))
    k = findfirst(x -> x isa Term && x.mapped, (lo, hi))
    k === nothing && unsupported("a range that does not change with the output index")
    lane = (lo, hi)[k]
    from, los = interval_end!(ctx, lo, fold.ids.lo, lane.n)
    to, his = interval_end!(ctx, hi, fold.ids.hi, lane.n)
    lo, hi = (startswith(x.code, "-") ? rename(x, "($x)") : x for x in (lo, hi))
    # Check each sum that the text takes, before anything is as long as it.
    checked_sum(xs) = foldl(Base.checked_add, xs; init=0)
    if literal(lo) && first(los) > 0
        skip = first(los) - 1
        # Only the passes that take a step count.
        checked_sum(b for b in his if b > skip)
        widths = [b > skip ? b - skip : 0 for b in his]
        axis = "max.($hi, $skip) .- $skip, $(first(step_total!(ctx, skip)))($to)"
    else
        foreach(checked_sum, (los, his))
        widths = map((a, b) -> Base.checked_add(Base.checked_sub(b, a), 1), los, his)
        k = findfirst(<(0), widths)
        k === nothing || unsupported("the range $(los[k]):$(his[k]) stops before $(los[k] - 1). FlatPPL sizes " *
            "the scan by the sums of the range ends, so an empty range must end at $(los[k] - 1)")
        total(x, input) = input === nothing ? "$x * lengthof($lane)" : "sum($input)"
        axis = "$hi .- $lo .+ 1, $(total(hi, to)) - $(total(lo, from)) + lengthof($lane)"
    end
    # The path holds the initial value of each pass and then all steps.
    count = checked_sum(widths)
    Base.checked_add(count, lane.n)

    inner = local_context(ctx)
    (; term, vars, args, localenv, columns) =
        operands = fold_operands!(ctx, inner, fold.update, env, fold.accumulator, "[cell]")
    # Without any step no read can fail, whatever its index.
    run = widths .> 0
    localenv[fold.index] = Term("i", Int, nothing,
        count == 0 ? (1, 2) : (minimum(los[run]), maximum(his[run])))
    localenv[fold.accumulator] = Term("acc", Float64)
    if count <= CHECKED_STEPS
        cells = [r for (r, width) in enumerate(widths) for _ in 1:width]
        know!(inner, localenv[fold.index], [t for (a, b) in zip(los, his) for t in a:b])
        for (s, a) in zip(vars, args)
            a isa Term && a.mapped || continue
            value = known(ctx, a)
            know!(inner, localenv[s], value isa AbstractVector ? value[cells] : value)
        end
    end
    before = length(ctx.definitions)
    x = try
        branch!(inner, term, localenv, mod, captures)
    catch e
        count > CHECKED_STEPS && is_refusal(e) || rethrow()
        throw(ArgumentError("$(e.msg). RK checks single steps only up to $CHECKED_STEPS steps, and there are $count"))
    end
    x isa Term && x.n === nothing && x.element === Float64 || unsupported("non-real summand")
    append!(columns, read_fields(operands.passed, "data", ["$x"; ctx.definitions[before+1:end]]))

    name = "$(ctx.name)_interval$(length(ctx.definitions)+1)"
    finish = once!(ctx, :lastsum) do id
        "$id(axis, init, path) = cat(init, path)[ifelse.(axis.widths .== 0, " *
        "indicesof(init), lengthof(init) .+ axis.ends)]"
    end
    first_step = lo.mapped ? "data.first[cell]" : "data.first"
    push!(ctx.definitions, "$(name)_add(acc, i, cell, data) = $x")
    push!(ctx.definitions, "$(name)_at(acc, position, cell, data) = $(name)_add(" *
          "ifelse(position == 1, data.init[cell], acc), $first_step + position - 1, cell, data)")
    push!(ctx.definitions, "$(name)_step(acc, item, data) = " *
          "$(name)_at(acc, data.axis.values[item], data.axis.cells[item], data)")
    params = join(["axis", "init", "first", ("a$j" for j in eachindex(columns))...], ", ")
    fields = join(["axis = axis", "init = init", "first = first",
                   ("$f = a$j" for (j, (f, _)) in enumerate(columns))...], ", ")
    push!(ctx.definitions, "$name($params) = $finish(axis, init, " *
          "scan($(name)_step, 0.0, indicesof(axis.cells), record($fields)))")
    init = start.code
    if !start.mapped
        repeated = once!(id -> "$id(value, cell) = value", ctx, :repeated)
        init = "$repeated.($start, $lane)"
    end
    Term("$name($(join(("$(step_axis!(ctx))($axis)", init, lo, last.(columns)...), ", ")))", Float64, lane.n, nothing, true)
end

function fill_entries!(ctx, value, env, mod, output, index, ids)
    check_fill_reads(value, output)
    reserved = fill_locals(value, Set([keys(env)..., output, index]))
    axes = Term[]
    body = fill_body(ctx, value, env, mod, reserved, axes)
    # An assignment in one arm makes its name local in every arm.
    vars = Dict{Symbol,Any}(s => nothing for s in reserved)
    if !RK._kernel_mentions(value, output)
        # As in a comprehension, only the iteration variable is mapped.
        merge!(vars, env)
        vars[index] = mapped(ids, true)
        y = branch!(ctx, body, vars, mod, (;))
        branch_scalar(y) && y.element in (Int, Float64) || unsupported("expected a scalar entry")
        y = to_real(y)
        y.mapped && y.n == ids.n && return mapped(y, false)
        y.n === nothing || unsupported("wrong entry axis")
        return filled!(ctx, (y, call!(ctx, length, (ids,))))
    end

    folds(ex) = ex isa FillFold ? has_fold(ex.update) : ex isa Expr && any(folds, ex.args)
    folds(body) && unsupported("nested inner loops beside a read of $output")
    # A lag k needs one slot per entry of its axis, even at the first
    # step. The slot is zero until a step has written it.
    all(a -> a.code == first(axes).code, axes) || unsupported("different lag axes")
    inner = local_context(ctx)
    columns = String[]
    clock = know!(inner, Term("t", Int, nothing, ids.bounds), 1:ids.n)
    vars[index] = clock
    vars[output] = FillHistory(clock, nothing)
    for s in sort!(collect(keys(env)))
        RK._kernel_mentions(value, s) || continue
        x = env[s]
        if x isa Static
            vars[s] = x
        else
            x isa Term && !x.mapped || unsupported("expected a shared operand for $s")
            field = "arg$(length(columns)+1)"
            vars[s] = formal_arg(ctx, inner, x, "data.$field")
            push!(columns, "$field = $x")
        end
    end
    # FlatPPL fixes the shape outside the step, even for an integer port.
    isempty(axes) || push!(columns, "lags = $(first(axes))")
    isempty(columns) && push!(columns, "steps = $ids")
    y = branch!(inner, body, vars, mod, (;))
    y isa Term && y.n === nothing && y.element in (Int, Float64) || unsupported("expected a scalar step")
    mem = isempty(axes) ? "zeros(1)" : "zeros(lengthof($(first(axes))))"
    code = window_scan!(ctx, mem, columns, ids, "0.0", "state.carry", to_real(y))
    Term(code, Float64, ids.n)
end

# The two loops must do nothing but copy a complete row at each step.
# Compare the translated sizes themselves. Equal numbers in this binding
# cannot prove that the loops cover the same axes on another input.
function copied_rows!(ctx, loop, write, output, dims, env, lower)
    row, rows = fill_control(loop)
    inner = statements(loop.args[2])
    length(inner) == 1 || unsupported("expected only a column loop")
    col, cols = fill_control(only(inner))
    col !== row && col !== output && !haskey(env, col) || unsupported("shadowed column index $col")
    reserved = Set([output, row, col])
    for (domain, n) in zip((rows, cols), dims)
        fill_expression(domain)
        !RK._kernel_mentions_any(domain, reserved) &&
            Meta.isexpr(domain, :call, 3) && lower(domain.args[1]) === (:) &&
            domain.args[2] === 1 && lower(domain.args[3]) === n ||
            unsupported("range $domain does not cover the allocation")
    end
    lhs, rhs = write.args
    lhs == Expr(:ref, output, row, col) && Meta.isexpr(rhs, :ref, 3) &&
        rhs.args[1] isa Symbol && rhs.args[3] === col ||
        unsupported("expected a row copy into $output[$row, $col]")
    position = rhs.args[2]
    Meta.isexpr(position, :ref, 2) && position.args[1] isa Symbol && position.args[2] === row ||
        unsupported("expected a row index from a vector at $row")
    x = get(env, rhs.args[1], nothing)
    indices = get(env, position.args[1], nothing)
    x isa MatrixTerm && is_vector(indices) && indices.element === Int ||
        unsupported("expected a real matrix and an integer index vector")
    m, n = dims
    (m === call!(ctx, length, (indices,)) || m === call!(ctx, size, (indices, literal_index(1)))) &&
        n === call!(ctx, size, (x, literal_index(2))) ||
        unsupported("matrix dimensions must match the index count and source width")
    matrix_index(x, indices, (:))
end

function fill_loop!(ctx, f, lines, env, mod, read)
    k = findfirst(x -> Meta.isexpr(x, :for), lines)
    loop = lines[k]
    try
        read === expr! || refuse_loop(loop)
        index, domain = fill_control(loop)
        lastline = loop.args[2]
        while Meta.isexpr(lastline, (:block, :if, :elseif))
            parts = statements(lastline)
            isempty(parts) && unsupported("empty loop")
            lastline = lastline.head === :block ? last(parts) : last(lastline.args)
        end
        matrix = Meta.isexpr(lastline, :for, 2)
        if matrix
            body = statements(lastline.args[2])
            length(body) == 1 || unsupported("expected one matrix write")
            lastline = only(body)
        end
        Meta.isexpr(lastline, :(=), 2) && Meta.isexpr(first(lastline.args), :ref, matrix ? 3 : 2) &&
            first(lastline.args).args[1] isa Symbol || refuse_loop(loop)
        output = first(lastline.args).args[1]
        haskey(env, output) && unsupported("write to input $output")
        ctx.columns && throw(NeedsWholeCell())
        any(x -> x isa Term && x.mapped, values(env)) && unsupported("a vector in each mapped lane")
        value = matrix ? nothing : fill_value(loop.args[2], output, index)
        dims = seed = nothing
        lower(x) = expr!(ctx, x, env, mod, (;))
        prefix = lines[1:k-1]
        locals = RK._kernel_scope_assignments!(Set{Symbol}(), Expr(:block, prefix...))
        for line in prefix
            check = Meta.isexpr(line, :call)
            check || Meta.isexpr(line, :(=), 2) || unsupported("unexpected statement $line")
            rhs = check ? line : last(line.args)
            fill_expression(rhs)
            RK._kernel_mentions_any(rhs, setdiff(locals, keys(env))) && unsupported("early read in $line")
            if check
                # Translate the call in order, so a failed or undecidable
                # check refuses. Never discard a calculation such as log(x).
                lower(line) === Constant(nothing) || unsupported("unexpected statement $line")
                continue
            end
            name = first(line.args)
            if name === output && dims === nothing
                dims = fill_shape(ctx, rhs, env, mod, matrix ? 2 : 1)
            elseif !matrix && Meta.isexpr(name, :ref, 2) && name.args[1] === output && name.args[2] === 1 &&
                   dims !== nothing && seed === nothing
                # The initializer runs before the loop binds its index.
                seed = gensym(:initial)
                initial = lower(rhs)
                is_factor(initial) || unsupported("expected a scalar initializer in $line")
                env[seed] = to_real(initial)
            else
                name isa Symbol && name !== output && !haskey(env, name) ||
                    unsupported("unexpected write $line")
                env[name] = lower(rhs)
            end
        end
        dims !== nothing || unsupported("no allocation of $output")
        index !== output && !haskey(env, index) || unsupported("shadowed loop index $index")
        if matrix
            k + 1 == length(lines) && last(lines) === output || unsupported("expected result $output")
            return copied_rows!(ctx, loop, lastline, output, dims, env, lower)
        end
        width = only(dims)
        fill_expression(domain)
        # Only eachindex(output) can name the unfinished vector here.
        # Its name already shadows any global when Julia takes the range.
        if RK._kernel_mentions(domain, output)
            Meta.isexpr(domain, :call, 2) && domain.args[2] === output &&
                !RK._kernel_mentions(domain.args[1], output) ||
                unsupported("use of $output in range $domain")
        end
        if Meta.isexpr(domain, :call, 3) && lower(domain.args[1]) === (:)
            domain.args[2] === (seed === nothing ? 1 : 2) && lower(domain.args[3]) === width ||
                unsupported("range $domain does not cover the allocation")
        elseif !(seed === nothing && Meta.isexpr(domain, :call, 2) && lower(domain.args[1]) === eachindex &&
                 (domain.args[2] === output || call!(ctx, length, (lower(domain.args[2]),)) === width))
            unsupported("range $domain does not cover the allocation")
        end
        ids = call!(ctx, (:), (Term("1", Int, nothing, (1,1)), width))
        if seed !== nothing
            value = Expr(:if, Expr(:call, ==, index, 1), seed, value)
        end
        env[output] = fill_entries!(ctx, value, env, mod, output, index, ids)
        k < length(lines) || unsupported("missing result")
        foreach(fill_expression, lines[k+1:end])
        lower(Expr(:block, lines[k+1:end]...))
    catch e
        is_refusal(e) || rethrow()
        statement = Base.remove_linenums!(copy(loop))
        unsupported("in function $f at $statement: $(chopprefix(e.msg, REFUSAL))")
    end
end
