# A procedure for many items at once: every value an item has of its own is
# stacked along a new last axis, and loops with independent passes run the
# steps for each item. Many chains of a sampler are the first use.
#
# Without calls made at once there is one such loop, around all steps. A call
# made at once stands between two of them, so the values that items keep across
# it are stacked too. The branches and loops around such a call are the same
# for all items, and stay outside the loops over the items.

struct _Batch
    procedure::Procedure
    # The callees called at once, each with the one that takes all items.
    at_once::Vector{Pair{Callee,Callee}}
    # The names whose value may differ between items.
    varies::Set{Symbol}
    count::Symbol
    item::Symbol
    suffix::String
    # The names in use, and with their types the stacked ones and others that are new.
    used::Set{Symbol}
    stacked::Dict{Symbol,Type}
    added::Dict{Symbol,Type}
end

_batch_refuse(p::Procedure, parts...) = throw(ProcedureError("procedure `", p.name, "` cannot be batched: ", parts...))

"""
    batched(procedure; whole = (), at_once = (;), count = :items, item = :item, suffix = "_all") -> Procedure

`procedure` applied to every item of a batch. An input named in `whole` is
passed as it is and is the same for all items. Every other input `x` becomes
`x_all`: the values of all items along a new last axis, a vector for numbers.
Every result is stacked the same way and returned under the original result
name. `count` names the new first input, the number of items.

A result that is not an input also becomes an input `x_all`: the array the
results are written into. So every array has its size before the first item
runs, and nothing depends on what a target can find out about sizes.

The steps run once per item in a counted loop whose passes are independent,
so a target may run the items in any order or all at once. Batch after
[`cut_at`](@ref) and before [`update_in_place`](@ref).

`at_once` names calls that are made once for all items, each with the callee
that does it, such as `(; slope = slopes)` for a model with its data. That callee takes
every argument that differs between items stacked along a new last axis, and
the others as they are, and returns every result stacked. `Mapped` makes one
of any callee. The loops and branches around such a call have to be the same
for all items: name what they count or test in `whole`. Where they differ,
the batch is refused; cut the procedure at the call instead.

With `at_once`, a step whose values are all the same for every item is done once,
unless it is in a branch or loop of one item. A call whose arguments are all the
same is then made with the callee that the procedure has, so an open call may
need both functions. A value that an item keeps across a
call made at once is held in an array for all items: an input `x_all` as for a
result, unless the call itself returns that array. Its entries are not read before they
are written, and the value has the same size at every such call. Between two calls
each item takes its value out and puts it back whole, so a large table that a
loop fills column by column is copied at every pass.
"""
function batched(p::Procedure; whole = (), at_once = (;), count::Symbol = :items, item::Symbol = :item, suffix = "_all")
    refuse(parts...) = _batch_refuse(p, parts...)
    whole = _names(whole)
    _has_storage(p.body) && refuse("it already says where storage is reused; batch first")
    assigned = Set{Symbol}()
    foreach(s -> assigned_in(s, assigned), p.body)
    for n in whole
        n in p.inputs || refuse("`", n, "` is not an input")
        n in assigned && refuse("`", n, "` is assigned, so every item has its own")
    end
    own = [n for n in p.inputs if !(n in whole)]
    results = unique(n for n in p.outputs if !(n in whole))
    isempty(own) && refuse("no input is left that differs between items")
    made = _made_at_once(p, at_once)
    used = Set{Symbol}(Symbol(v.name, suffix) for v in p.variables)
    union!(used, keys(p.index))
    for n in (count, item)
        n in used && refuse("it already has a value named `", n, "`")
        push!(used, n)
    end
    q, varies = isempty(made) ? (p, Set{Symbol}(v.name for v in p.variables if !(v.name in whole))) : _one_use_each(p, own, used)
    b = _Batch(q, made, varies, count, item, suffix, used, Dict{Symbol,Type}(), Dict{Symbol,Type}())
    body = _batch_block!(b, q.body, liveness(q))
    # A result that is the same for all items is written for each at the end.
    same = unique(n => m for (n, m) in zip(p.outputs, q.outputs) if !(n in whole) && !(m in varies))
    isempty(same) || push!(body, Repeat(count, Step[_put(b, n, m) for (n, m) in same]; index = item, independent = true))
    returned = [n in whole ? n : _stacked!(b, n, m) for (n, m) in zip(p.outputs, q.outputs)]
    inputs = Pair{Symbol,Type}[count => Int; [n in whole ? n => type_of(p, n) : _stacked!(b, n) => _stacked_type(type_of(p, n)) for n in p.inputs]]
    # Every other array that is written slice by slice, the results first.
    needed = _live_block(body, Set{Symbol}(returned), nothing)
    for n in unique([results; [v.name for v in p.variables]])
        all = Symbol(n, suffix)
        all in needed && !(n in p.inputs) && haskey(b.stacked, all) && push!(inputs, all => b.stacked[all])
    end
    for n in sort!(collect(keys(b.stacked)))
        haskey(p.index, n) && refuse("it already has a value named `", n, "`; pass another `suffix`")
    end
    written = Set{Symbol}()
    foreach(s -> assigned_in(s, written), body)
    types = merge(Dict{Symbol,Type}(v.name => v.type for v in q.variables), b.stacked, b.added)
    Procedure(Symbol(p.name, :_batched); inputs, outputs = returned, output_names = p.output_names, body,
        types = Dict{Symbol,Type}(n => T for (n, T) in types if n in written && n !== item))
end

function _made_at_once(p::Procedure, at_once)
    found = Pair{Callee,Callee}[]
    called = callees(p)
    for (name, callee) in pairs(at_once)
        callee isa Callee || _batch_refuse(p, "`at_once` gives `", name, "` a ", typeof(callee), ", which is no callee")
        named = [c for c in called if callee_name(c) === name]
        length(named) == 1 || _batch_refuse(p, "`at_once` names `", name, "`, and ", isempty(named) ? "no callee has" : "several callees have",
            " that name; it calls ", join((string("`", callee_name(c), "`") for c in called), ", "))
        push!(found, only(named) => callee)
    end
    found
end
function _at_once(b::_Batch, s::Step)
    s isa Call || return nothing
    for (callee, all) in b.at_once
        callee === s.callee && return all
    end
    nothing
end
_calls_at_once(b::_Batch, s::Step) =
    _at_once(b, s) !== nothing || any(block -> any(t -> _calls_at_once(b, t), block), blocks(s))

# What decides which steps inside `s` run, and what a loop itself assigns.
_steers(s::Step) = blocks(s) === () ? Symbol[] : reads(s)
_steers(s::While) = Symbol[s.condition]
_own_writes(s::Step) = writes(s)
_own_writes(s::Repeat) = s.index === nothing ? writes(s) : [writes(s); s.index]

# The names whose value may differ between items, given some that do: whatever
# is computed from one of them, and whatever is assigned in a branch or a loop
# that one of them steers.
function _varying(body::Block, names)
    varies, before = Set{Symbol}(names), 0
    while length(varies) > before
        before = length(varies)
        _vary!(varies, body, false)
    end
    varies
end
function _vary!(varies::Set{Symbol}, block::Block, steered::Bool)
    for s in block
        if s isa Assign && !steered
            for (d, n) in zip(s.destinations, s.sources)
                n in varies && push!(varies, d)
            end
        elseif steered || !isdisjoint(reads(s), varies)
            union!(varies, _own_writes(s))
        end
        inside = steered || !isdisjoint(_steers(s), varies)
        for inner in blocks(s)
            _vary!(varies, inner, inside)
        end
    end
end
# Whether `s` reads or assigns a value of one item.
_per_item(varies::Set{Symbol}, s::Step) = !isdisjoint(reads(s), varies) || !isdisjoint(_own_writes(s), varies) ||
    any(block -> any(t -> _per_item(varies, t), block), blocks(s))

# The array with the values of all items for `name`, of the type that `value` has.
function _stacked!(b::_Batch, name::Symbol, value::Symbol = name)
    all = Symbol(name, b.suffix)
    b.stacked[all] = _stacked_type(type_of(b.procedure, value))
    all
end

# --- one use for each name ------------------------------------------------------
#
# A method may use one name for several values that have nothing to do with each
# other: a count that is the same for all items here, and one that is not there.
# What a name holds between two points where nobody needs its value is one use of
# it. Whether a value differs between items is decided for each use.

# `p` with names of their own for the uses that are the same for all items,
# where a name has several uses, and the names whose value may differ.
function _one_use_each(p::Procedure, own, used::Set{Symbol})
    uses = Dict{Symbol,Vector{Symbol}}()
    use!(n) = (k = get!(uses, n, Symbol[]); push!(k, Symbol(n, "#", length(k) + 1)); last(k))
    facts = liveness(p)
    given = Dict{Symbol,Symbol}(n => use!(n) for n in p.inputs)
    # A result is the input of that name only if the input is needed all the way.
    returned = Dict{Symbol,Symbol}(n => haskey(given, n) && all(f -> n in f.before, facts) ? given[n] : use!(n) for n in unique(p.outputs))
    body = _uses(p.body, facts, given, use!, returned)
    varies = _varying(body, [given[n] for n in own])
    # A reserved value has no entries, and what an item puts into its array has to
    # have them: from a reserve whose value may get there, the value is the item's own.
    reserved, handed = Set{Symbol}(), Pair{Symbol,Symbol}[]
    foreach(s -> _reserved_in!(reserved, handed, s), body)
    _reach!(reserved, handed)
    while true
        own_too = [n for n in reserved if !(n in varies) && (n in values(returned) || any(((from, to),) -> from === n && to in varies, handed))]
        isempty(own_too) && break
        varies = _varying(body, union(varies, own_too))
    end
    names = Dict{Symbol,Symbol}()
    for (n, found) in uses
        free = !any(in(varies), found)
        for use in found
            names[use] = use in varies ? n : free ? n : _fresh_name!(used, n)
            use in varies || (free = false)
        end
    end
    final(n) = names[returned[n]]
    body = _renamed(body, names)
    assigned = Set{Symbol}()
    foreach(s -> assigned_in(s, assigned), body)
    types = Dict{Symbol,Type}(names[use] => type_of(p, n) for (n, found) in uses for use in found if names[use] in assigned)
    q = Procedure(p.name; inputs = [n => type_of(p, n) for n in p.inputs], outputs = [final(n) for n in p.outputs],
        output_names = p.output_names, body, types)
    q, Set{Symbol}(names[use] for use in varies)
end
# The reserved names, and the pairs `from => to` of names whose value is passed
# on as it is. No other step takes a value that was not written.
function _reserved_in!(found::Set{Symbol}, handed, s::Step)
    s isa Reserve && push!(found, s.destination)
    append!(handed, _handed(s))
    for block in blocks(s), t in block
        _reserved_in!(found, handed, t)
    end
end
_handed(s::Step) = Pair{Symbol,Symbol}[]
_handed(s::Assign) = Pair{Symbol,Symbol}[from => to for (from, to) in zip(s.sources, s.destinations)]
function _reach!(found::Set{Symbol}, handed)
    before = -1
    while length(found) > before
        before = length(found)
        for (from, to) in handed
            from in found && push!(found, to)
        end
    end
end
function _fresh_name!(used::Set{Symbol}, name::Symbol)
    k = 2
    while Symbol(name, :_, k) in used
        k += 1
    end
    push!(used, Symbol(name, :_, k))
    Symbol(name, :_, k)
end

# `block` with a name for every use. `outside` has the uses of the names whose
# value comes from before the block, and `later` those of the names needed after it.
function _uses(block::Block, facts::Vector{Live}, outside::Dict{Symbol,Symbol}, use!, later::Dict{Symbol,Symbol} = outside)
    isempty(block) && return block
    points = [first(facts).before; [f.after for f in facts]]
    # The step with which the last use of a name begins, if the block hands it on.
    from = Dict{Symbol,Int}(n => something(findlast(live -> !(n in live), points), 0) for n in last(points))
    current = Dict{Symbol,Symbol}(n => outside[n] for n in first(points) if haskey(outside, n))
    out = Step[]
    for (i, (s, f)) in enumerate(zip(block, facts))
        here = Dict{Symbol,Symbol}()
        for n in sort!(collect(_touched_in!(Set{Symbol}(), s)))
            here[n] = n in f.before ? current[n] : get(from, n, typemax(Int)) <= i ? later[n] : use!(n)
            current[n] = here[n]
        end
        push!(out, _renamed(with_blocks(s, (_uses(b, g, here, use!) for (b, g) in zip(blocks(s), f.inner))...), here, false))
    end
    out
end
function _touched_in!(found::Set{Symbol}, s::Step)
    union!(found, reads(s), _own_writes(s), _steers(s))
    for block in blocks(s), t in block
        _touched_in!(found, t)
    end
    found
end

# A step with other names, by default also in its blocks. What it declares about
# the names it joins is found again.
_renamed(block::Block, names) = Step[_renamed(s, names) for s in block]
_renamed(s::Step, names, deep::Bool = true) = _other_names(deep ? with_blocks(s, (_renamed(b, names) for b in blocks(s))...) : s, n -> names[n])
_other_names(s::Call, f) = Call(f.(s.outputs), s.callee, f.(s.inputs))
_other_names(s::Assign, f) = Assign(f.(s.destinations), f.(s.sources))
_other_names(s::Copy, f) = Copy(f(s.destination), f(s.source))
_other_names(s::Literal, f) = Literal(f(s.destination), s.value)
_other_names(s::Reserve, f) = Reserve(f(s.destination); like = s.like === nothing ? nothing : f(s.like),
    size = s.size === nothing ? nothing : [e isa Int ? e : e isa Symbol ? f(e) : f(first(e)) => last(e) for e in s.size])
_other_names(s::ReadSlice, f) = ReadSlice(f(s.destination), f(s.array), f(s.index), s.dimension, s.origin)
_other_names(s::ReplaceSlice, f) =
    ReplaceSlice(f(s.destination), f(s.array), f(s.index), f(s.value), s.dimension, s.origin, s.in_place, s.add)
_other_names(s::Positive, f) = Positive(f(s.destination), f(s.count))
_other_names(s::Check, f) = Check(f(s.condition), s.site)
_other_names(s::If, f) = If(f(s.condition), s.yes, s.no; mark = s.mark)
_other_names(s::Switch, f) = Switch(f(s.selector), s.cases)
_other_names(s::While, f) = While(s.test, f(s.condition), s.body)
_other_names(s::Repeat, f) = Repeat(f(s.count), s.body; index = s.index === nothing ? nothing : f(s.index),
    first = s.first isa Symbol ? f(s.first) : s.first, until = s.until === nothing ? nothing : f(s.until),
    next = s.next === nothing ? nothing : f(s.next), s.independent, s.at_least_once)

# --- the steps of a batch -------------------------------------------------------

# The steps of `block` for all items. Steps of one item are collected into one
# loop over the items, as far as nothing stands between them that is done for all
# at once. A step that is the same for all runs before that loop, unless the loop
# still needs what the step overwrites.
function _batch_block!(b::_Batch, block::Block, facts::Vector{Live})
    out, group, after = Step[], Step[], Set{Symbol}()
    for (whole, f) in zip(block, facts), s in _split!(b, whole)
        if isempty(b.at_once)
            push!(group, s)
            after = f.after
        elseif !_per_item(b.varies, s)
            assigned = assigned_in(s)
            any(t -> _reads_any(t, assigned), group) && _flush!(b, out, group, after)
            push!(out, s)
        elseif _calls_at_once(b, s) || _assigns_shared(b, s, f)
            _flush!(b, out, group, after)
            push!(out, _for_all!(b, s, f))
        else
            push!(group, s)
            after = f.after
        end
    end
    _flush!(b, out, group, after)
    out
end
# A step that gives values of one item and values of all, in parts that give one
# kind. A call that would be made at once, but has the same arguments for all
# items, is made once as it is.
function _split!(b::_Batch, s::Step)
    s isa Call && isdisjoint(s.inputs, b.varies) && !isdisjoint(s.outputs, b.varies) &&
        (_at_once(b, s) !== nothing || !issubset(s.outputs, b.varies)) || return Step[s]
    results = [_added!(b, n) for n in s.outputs]
    [Step[Call(results, s.callee, s.inputs)]; _split!(b, Assign(s.outputs, results))]
end
function _split!(b::_Batch, s::Assign)
    own = [d in b.varies for d in s.destinations]
    any(own) && !all(own) || return Step[s]
    Step[Assign(s.destinations[own], s.sources[own]), Assign(s.destinations[.!own], s.sources[.!own])]
end
# Whether a branch or loop assigns a value of all items that is read outside of
# it. In a loop over the items every item would assign it.
_assigns_shared(b::_Batch, s::Step, f::Live) = !isempty(blocks(s)) &&
    any(n -> !(n in b.varies) && (n in f.before || n in f.after), assigned_in(s))
_reads_any(s::Step, names) = !isdisjoint(reads(s), names) || any(block -> any(t -> _reads_any(t, names), block), blocks(s))
function _added!(b::_Batch, name::Symbol)
    new = _fresh_name!(b.used, name)
    b.added[new] = type_of(b.procedure, name)
    new
end
function _flush!(b::_Batch, out::Block, group::Block, after::Set{Symbol})
    isempty(group) || push!(out, _each_item!(b, group, after))
    empty!(group)
end

# `steps` in a loop over the items. An item takes its values out of the stacked
# arrays, and puts back those that are needed `after` the steps.
function _each_item!(b::_Batch, steps::Block, after::Set{Symbol})
    assigned = Set{Symbol}()
    foreach(s -> assigned_in(s, assigned), steps)
    order = [v.name for v in b.procedure.variables if v.name in b.varies]
    kept = [n for n in order if n in assigned && n in after]
    # Between two such loops an array has entries, also where the value is only reserved.
    isempty(b.at_once) || (steps = _unreserved!(b, steps, Dict{Symbol,Symbol}(n => n for n in kept)))
    needed = _live_block(steps, Set{Symbol}(kept), nothing)
    Repeat(b.count, Step[[_take(b, n) for n in order if n in needed]; steps; [_put(b, n, n) for n in kept]];
        index = b.item, independent = true)
end
function _take(b::_Batch, name::Symbol, into::Symbol = name)
    all = _stacked!(b, name)
    ReadSlice(into, all, b.item; dimension = ndims(b.stacked[all]))
end
function _put(b::_Batch, name::Symbol, value::Symbol)
    all = _stacked!(b, name, value)
    ReplaceSlice(all, all, b.item, value; dimension = ndims(b.stacked[all]))
end
# `block` where a value that is only reserved, and may still be so when an item
# puts it into its array, is what the array has there. `goes` says for a name
# whose array its value gets into, first after the block and then before it.
function _unreserved!(b::_Batch, block::Block, goes::Dict{Symbol,Symbol})
    out = Step[]
    for s in Iterators.reverse(block)
        pushfirst!(out, _unreserved!(b, s, goes))
    end
    out
end
function _unreserved!(b::_Batch, s::Step, goes::Dict{Symbol,Symbol})
    there = [from => goes[to] for (from, to) in _handed(s) if haskey(goes, to)]
    foreach(n -> delete!(goes, n), writes(s))
    _add_new!(goes, there)
    s
end
_unreserved!(b::_Batch, s::Reserve, goes::Dict{Symbol,Symbol}) =
    haskey(goes, s.destination) ? _take(b, pop!(goes, s.destination), s.destination) : s
function _unreserved!(b::_Batch, s::Union{If,Switch}, goes::Dict{Symbol,Symbol})
    after = copy(goes)
    empty!(goes)
    with_blocks(s, map(blocks(s)) do block
        before = copy(after)
        inner = _unreserved!(b, block, before)
        _add_new!(goes, before)
        inner
    end...)
end
# After a block of a loop comes another one, or what is after the loop.
function _unreserved!(b::_Batch, s::Union{Repeat,While}, goes::Dict{Symbol,Symbol})
    while true
        known = length(goes)
        inner = map(blocks(s)) do block
            before = copy(goes)
            steps = _unreserved!(b, block, before)
            _add_new!(goes, before)
            steps
        end
        length(goes) == known && return with_blocks(s, inner...)
    end
end
_add_new!(goes::Dict{Symbol,Symbol}, found) = foreach(((n, array),) -> get!(goes, n, array), found)

# A call made once for all items, or a branch or loop around what is done for all
# at once. What a branch joins and a loop threads has other names now. The passes
# of such a loop follow one another: each makes a call for all items.
_for_all!(b::_Batch, s::Call, f::Live) = Call([_stacked!(b, n) for n in s.outputs], _at_once(b, s),
    [n in b.varies ? _stacked!(b, n) : n for n in s.inputs])
function _for_all!(b::_Batch, s::Step, f::Live)
    for n in [_steers(s); _own_writes(s)]
        n in b.varies && _batch_refuse(b.procedure, "`", _step_label(s), "` is around a call made for all items at once, and `",
            n, "` differs between items. Name the inputs it comes from in `whole`, or cut at the call and batch what `cut_at` gives")
    end
    _around(s, [_batch_block!(b, block, g) for (block, g) in zip(blocks(s), f.inner)])
end
_around(s::If, inner) = If(s.condition, inner[1], inner[2]; mark = s.mark)
_around(s::Switch, inner) = Switch(s.selector, inner)
_around(s::While, inner) = While(inner[1], s.condition, inner[2])
_around(s::Repeat, inner) = Repeat(s.count, inner[1]; s.index, s.first, s.until, s.next, s.at_least_once)
