# Fewer blocks before the control flow is rebuilt. Julia's loops test flags that
# each way in sets to `true` or `false`; those ways go straight to the block the
# test chooses.

_reads!(names, x) = names
_reads!(names, x::Symbol) = push!(names, x)
_reads!(names, x::Expr) = (foreach(a -> _reads!(names, a), x.args[2:end]); names)
_literal(x) = x isa Union{Number,Bool}
_ways(last::Goto) = (last.to,)
_ways(last::Branch) = (last.yes, last.no)
_ways(::Finish) = ()
_with_ways(f, last::Goto) = Goto(f(last.to))
_with_ways(f, last::Branch) = Branch(last.condition, f(last.yes), f(last.no))
_with_ways(f, last::Finish) = last
_with_value(f, last::Goto) = last
_with_value(f, last::Branch) = Branch(f(last.condition), last.yes, last.no)
_with_value(f, last::Finish) = Finish(f(last.value))

# A function of numbers that the text has: WGSL takes `log(0f)` in it for a mistake.
const _OF_LITERALS = Dict{Symbol,Any}(:exp => exp, :exp2 => exp2, :log => log, :log2 => log2, :pow => ^, :sqrt => sqrt, :abs => abs,
    :floor => floor, :ceil => ceil, :trunc => trunc, :round => round, :neg => -, :fma => fma, :+ => +, :- => -, :* => *, :/ => /,
    :< => <, :<= => <=, :(==) => ==, :!= => !=, :is_nan => isnan, :is_inf => isinf)
function _worked_out(op, a)
    try
        _OF_LITERALS[op](a...)
    catch e
        # Only code that does not run asks for this.
        e isa DomainError || rethrow()
        NaN
    end
end
# `x` with the variables in `known` replaced, and what is then a literal worked out.
_folded(x, known) = x
_folded(x::Symbol, known) = get(known, x, x)
function _folded(x::Expr, known)
    op, a = x.args[1], Any[_folded(y, known) for y in x.args[2:end]]
    if op === :! && a[1] isa Bool
        return !a[1]
    elseif op === :taken && a[1] isa Number
        return a[1]
    elseif op in (:&&, :||) && any(y -> y isa Bool, a)
        k = findfirst(y -> y isa Bool, a)
        return a[k] == (op === :||) ? a[k] : a[3-k]
    elseif op === :select && (a[3] isa Bool || isequal(a[1], a[2]))
        return a[3] === true ? a[2] : a[1]
    elseif haskey(_OF_LITERALS, op) && (all(y -> y isa Int, a) && !(op in (:/, :%)) || all(y -> y isa AbstractFloat, a))
        return _worked_out(op, a)
    elseif op === :to && a[2] isa AbstractFloat && a[1] === :i32 && abs(a[2]) < 2.0^31
        return trunc(Int, a[2])
    elseif op === :to && a[2] isa Int && a[1] === :f32
        return Float64(a[2])
    elseif op === :(==) && all(y -> y isa Bool, a)
        return a[1] == a[2]
    elseif op === :(==) && any(y -> y === true, a)
        return a[1] === true ? a[2] : a[1]
    elseif op in (:+, :-) && a[2] === 0 || op === :* && a[2] === 1
        return a[1]
    elseif op === :+ && a[1] === 0 || op === :* && a[1] === 1
        return a[2]
    elseif op === :* && any(y -> y === 0, a)
        return 0
    end
    Expr(:call, op, a...)
end

# `in_place = false` leaves every operation a statement of its own.
function simplify!(item::Item; in_place::Bool = true)
    in_place && _drop_digits!(item)
    while true
        changed = _propagate!(item)
        changed |= _shorten!(item)
        changed |= _drop_unread!(item)
        changed |= _join_copies!(item)
        changed || break
    end
    in_place ? _put_in_place!(item) : item
end

# A shader has only the 32 bits of a draw (`words.jl`).
_drop_digits!(item::Item) = foreach(b -> map!(s -> _is_drawn(s.value) ? Assign(s.target, s.value.args[2]) : s, b.code, b.code), item.blocks)
_is_drawn(x) = x isa Expr && x.args[1] === :drawn

# Variables that get the same values in the same places are one, the first of them.
function _join_copies!(item::Item)
    histories, order, places = Dict{Symbol,Vector{Any}}(), Symbol[], Dict{Tuple{Symbol,Int},Int}()
    for (b, block) in enumerate(item.blocks)
        # How often each variable was assigned before: a value read before and
        # one read after an assignment differ.
        count = Dict{Symbol,Int}()
        for (k, s) in enumerate(block.code)
            s.target === nothing && continue
            haskey(histories, s.target) || push!(order, s.target)
            places[(s.target, b)] = k
            effect = _reads_memory(s.value) ? objectid(s) : 0
            versions = [n => get(count, n, 0) for n in _reads!(Symbol[], s.value)]
            push!(get!(() -> Any[], histories, s.target), (b, s.value, versions, effect))
            count[s.target] = get(count, s.target, 0) + 1
        end
    end
    first_with, known = Dict{Any,Symbol}(), Dict{Symbol,Any}()
    for name in order
        same = get!(first_with, (item.types[name], name in item.narrow, histories[name]), name)
        same === name && continue
        blocks = Int[first(h) for h in histories[name]]
        # Until its own assignment `name` still holds what it had before.
        allunique(blocks) && all(blocks) do b
            from, to = places[(same, b)], places[(name, b)]
            from < to && !any(s -> name in _reads!(Symbol[], s.value), item.blocks[b].code[from+1:to])
        end || continue
        known[name] = same
        name in item.open && push!(item.open, same)
    end
    isempty(known) && return false
    for block in item.blocks
        filter!(s -> s.target === nothing || !haskey(known, s.target), block.code)
        map!(s -> Assign(s.target, _folded(s.value, known)), block.code, block.code)
        block.last = _with_value(x -> _folded(x, known), block.last)
    end
    true
end
_reads_memory(x) = x isa Expr && (x.args[1] in (:load, :counter) || any(_reads_memory, x.args[2:end]))

# An expression that one later statement of its block reads, and nothing else,
# goes there, if what it reads has not changed until then.
function _put_in_place!(item::Item)
    count = Dict{Symbol,Int}()
    note(x) = foreach(n -> count[n] = get(count, n, 0) + 1, _reads!(Symbol[], x))
    sets = Dict{Symbol,Int}()
    for block in item.blocks
        foreach(s -> (note(s.value); s.target === nothing || (sets[s.target] = get(sets, s.target, 0) + 1)), block.code)
        block.last isa Branch && note(block.last.condition)
        block.last isa Finish && note(block.last.value)
    end
    for block in item.blocks
        waiting, kept = Dict{Symbol,Any}(), Assign[]
        for s in block.code
            value = _folded(s.value, waiting)
            foreach(n -> delete!(waiting, n), _reads!(Symbol[], s.value))
            if s.target !== nothing && sets[s.target] == 1 && get(count, s.target, 0) == 1 && !_reads_memory(value) && _size(value) < 12
                waiting[s.target] = value
                continue
            end
            # What waits and reads the variable assigned here is worked out before.
            for (n, x) in collect(waiting)
                s.target !== nothing && s.target in _reads!(Symbol[], x) || continue
                push!(kept, Assign(n, x))
                delete!(waiting, n)
            end
            push!(kept, Assign(s.target, value))
        end
        ending = block.last isa Branch ? block.last.condition : block.last isa Finish ? block.last.value : nothing
        block.last = _with_value(x -> _folded(x, waiting), block.last)
        foreach(n -> delete!(waiting, n), _reads!(Symbol[], ending))
        # Another block reads these.
        append!(kept, Assign(n, x) for (n, x) in sort!(collect(waiting); by = w -> string(first(w))))
        block.code = kept
    end
    item
end
_size(x) = x isa Expr ? 1 + sum(_size, x.args[2:end]; init = 0) : 0

_unchanged(a, b) = isequal(a, b) && typeof(a) === typeof(b)

# A variable assigned once, from a literal or from another such variable, is that.
# One that some way into its block leaves alone is not: in a loop it may hold a
# value of an earlier pass.
function _propagate!(item::Item)
    count = Dict{Symbol,Int}()
    for block in item.blocks, s in block.code
        s.target === nothing || (count[s.target] = get(count, s.target, 0) + 1)
    end
    once(x) = _literal(x) || x isa Symbol && get(count, x, 0) <= 1 && !(x in item.open)
    known, changed = Dict{Symbol,Any}(), false
    several = Set{Symbol}()
    for block in item.blocks, s in block.code
        s.target === nothing && continue
        # Every way in gives it the same value.
        s.value !== s.target && once(s.value) && (_literal(s.value) || !(s.target in item.open)) && isequal(get(known, s.target, s.value), s.value) ?
            (known[s.target] = s.value) : push!(several, s.target)
    end
    foreach(n -> delete!(known, n), several)
    for k in collect(keys(known))
        while known[k] isa Symbol && haskey(known, known[k])
            known[k] = known[known[k]]
        end
    end
    for block in item.blocks
        # Within a block also what a variable of several assignments holds there.
        here = copy(known)
        for (k, s) in enumerate(block.code)
            value = _folded(s.value, here)
            _unchanged(value, s.value) || (block.code[k] = Assign(s.target, value); changed = true)
            s.target === nothing || haskey(known, s.target) || _holds!(here, known, s.target, value, once)
        end
        block.last = _with_value(block.last) do x
            value = _folded(x, here)
            _unchanged(value, x) || (changed = true)
            value
        end
    end
    changed
end

# From here on in its block, `name` holds `value`.
function _holds!(here, known, name, value, once)
    for (n, x) in collect(here)
        x === name && !haskey(known, n) && delete!(here, n)
    end
    once(value) ? (here[name] = value) : delete!(here, name)
end

function _drop_unread!(item::Item)
    needed, sources = Set{Symbol}(), Dict{Symbol,Vector{Any}}()
    for block in item.blocks
        for s in block.code
            s.target === nothing ? _reads!(needed, s.value) : push!(get!(() -> Any[], sources, s.target), s.value)
        end
        block.last isa Branch && _reads!(needed, block.last.condition)
        block.last isa Finish && _reads!(needed, block.last.value)
    end
    queue = collect(needed)
    while !isempty(queue)
        for value in get(sources, pop!(queue), ()), name in _reads!(Symbol[], value)
            name in needed || (push!(needed, name); push!(queue, name))
        end
    end
    before = sum(b -> length(b.code), item.blocks)
    foreach(b -> filter!(s -> s.target === nothing || s.target in needed && s.target !== s.value, b.code), item.blocks)
    sum(b -> length(b.code), item.blocks) != before
end

function _shorten!(item::Item)
    blocks, changed = item.blocks, false
    for block in blocks
        last = block.last
        if last isa Branch && (last.condition isa Bool || last.yes == last.no)
            block.last, changed = Goto(last.condition === false ? last.no : last.yes), true
        end
    end
    # Past blocks that only lead on.
    function target(b)
        seen = Set{Int}()
        while isempty(blocks[b].code) && blocks[b].last isa Goto && !(b in seen)
            push!(seen, b)
            b = blocks[b].last.to
        end
        b
    end
    for block in blocks
        last = _with_ways(target, block.last)
        last == block.last || (block.last = last; changed = true)
    end
    changed |= _keep_reachable!(item)
    order = _order(item)
    # Through a test whose outcome the way in decides. Not into a loop past its
    # first block: it would then have two entries.
    for block in item.blocks
        block.last isa Goto || continue
        to = block.last.to
        test = item.blocks[to]
        test !== block && test.last isa Branch && length(test.code) <= 6 && !(to in order.headers) &&
            all(s -> s.target !== nothing, test.code) || continue
        known = Dict{Symbol,Any}()
        note(s) = (value = _folded(s.value, known); _literal(value) ? (known[s.target] = value) : delete!(known, s.target); value)
        foreach(s -> s.target === nothing || note(s), block.code)
        code = [Assign(s.target, note(s)) for s in test.code]
        outcome = _folded(test.last.condition, known)
        outcome isa Bool || continue
        append!(block.code, code)
        block.last, changed = Goto(outcome ? test.last.yes : test.last.no), true
    end
    changed |= _keep_reachable!(item)
    # A block with one way in, from a block with one way out, is part of that.
    ways = zeros(Int, length(item.blocks))
    foreach(b -> foreach(to -> ways[to] += 1, unique(_ways(b.last))), item.blocks)
    ways[1] += 1
    for (k, block) in enumerate(item.blocks)
        while block.last isa Goto && ways[block.last.to] == 1 && block.last.to != k
            next = item.blocks[block.last.to]
            ways[block.last.to] = 0
            append!(block.code, next.code)
            block.last, changed = next.last, true
            next.code, next.last = Assign[], Finish(0)
        end
    end
    _keep_reachable!(item) | changed
end

function _keep_reachable!(item::Item)
    seen, queue = Set{Int}(1), [1]
    while !isempty(queue)
        for to in _ways(item.blocks[pop!(queue)].last)
            to in seen || (push!(seen, to); push!(queue, to))
        end
    end
    length(seen) == length(item.blocks) && return false
    kept = sort!(collect(seen))
    place = Dict(b => k for (k, b) in enumerate(kept))
    item.blocks = [Block(item.blocks[b].code, _with_ways(to -> place[to], item.blocks[b].last)) for b in kept]
    true
end

# The blocks in an order where each comes before those only it leads to, the block
# through which every way to a block goes, and the first blocks of loops.
struct Order
    place::Vector{Int}
    above::Vector{Int}
    ways_in::Vector{Vector{Int}}
    headers::Set{Int}
end
function _order(item::Item)
    n = length(item.blocks)
    done, after = falses(n), Int[]
    stack = [(1, 1)]
    done[1] = true
    while !isempty(stack)
        b, k = pop!(stack)
        ways = _ways(item.blocks[b].last)
        if k > length(ways)
            push!(after, b)
            continue
        end
        push!(stack, (b, k + 1))
        done[ways[k]] || (done[ways[k]] = true; push!(stack, (ways[k], 1)))
    end
    order, place = reverse(after), zeros(Int, n)
    foreach(((k, b),) -> place[b] = k, enumerate(order))
    ways_in = [Int[] for _ in 1:n]
    for b in order, to in unique(_ways(item.blocks[b].last))
        push!(ways_in[to], b)
    end
    above = zeros(Int, n)
    above[1] = 1
    meet(a, b) = (while a != b; place[a] > place[b] ? (a = above[a]) : (b = above[b]); end; a)
    while true
        before = copy(above)
        for b in order[2:end]
            above[b] = foldl(meet, filter(a -> above[a] != 0, ways_in[b]))
        end
        above == before && break
    end
    headers = Set{Int}()
    leads(a, b) = (while place[b] > place[a]; b = above[b]; end; a == b)
    for b in order, to in _ways(item.blocks[b].last)
        place[to] <= place[b] || continue
        leads(to, b) || _refuse("a loop that can be entered in two places, which an `@goto` into it makes")
        push!(headers, to)
    end
    Order(place, above, ways_in, headers)
end
