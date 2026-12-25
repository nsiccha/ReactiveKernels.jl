# What a cut method has to keep between two entries.
#
# `cut_at` returns every name that some path from the entry may read. It does not
# follow its own flags: a gradient that is used up before the method waits again
# counts as read, because the step that reads it stands under another flag than
# the one that takes it. A slot has storage and copies to pay for each such name,
# so here the flags are followed.

# The known values of a cut's flags, and the names that are certainly written.
const _Known = Dict{Symbol,Any}
const _States = Dict{_Known,Set{Symbol}}
# More combinations of flags than this are not followed.
const MOST_STATES = 256

struct _Needs
    # The flags: the names that are given a literal truth value, and the phase.
    flags::Set{Symbol}
    found::Set{Symbol}
end

_join!(states::_States, known, written) =
    (states[known] = haskey(states, known) ? intersect(states[known], written) : written; states)
_join!(a::_States, b::_States) = (foreach((k, w) -> _join!(a, k, w), keys(b), values(b)); a)

function _follow(x::_Needs, steps, states::_States)
    for s in steps
        states = _follow(x, s, states)
        length(states) > MOST_STATES && throw(OverflowError("too many combinations of flags"))
    end
    states
end
_follow_all(x::_Needs, s, states::_States, step!) =
    (out = _States(); foreach((k, w) -> step!(out, k, w), keys(states), values(states)); out)
_reads!(x::_Needs, names, written) = for n in names
    n in written || push!(x.found, n)
end

# A step without blocks: what it reads and has not been written is needed.
function _follow(x::_Needs, s::Step, states::_States)
    out = _States()
    for (known, written) in states
        _reads!(x, Procedures.reads(s), written)
        s isa Check && get(known, s.condition, true) === false && continue
        after = filter(p -> !(first(p) in Procedures.writes(s)), known)
        for (n, value) in _values(s, known)
            n in x.flags && value !== nothing && (after[n] = value)
        end
        _join!(out, after, union(written, Procedures.writes(s)))
    end
    out
end
_values(s::Step, known) = ()
_values(s::Literal, known) = ((s.destination, s.value),)
_values(s::Assign, known) = ((d, get(known, source, nothing)) for (d, source) in zip(s.destinations, s.sources))

function _follow(x::_Needs, s::If, states::_States)
    out = _States()
    for (known, written) in states
        _reads!(x, (s.condition,), written)
        taken = get(known, s.condition, nothing)
        taken === false || _join!(out, _follow(x, s.yes, _States(known => written)))
        taken === true || _join!(out, _follow(x, s.no, _States(known => written)))
    end
    out
end
function _follow(x::_Needs, s::Switch, states::_States)
    out = _States()
    for (known, written) in states
        _reads!(x, (s.selector,), written)
        k = get(known, s.selector, nothing)
        for (j, case) in enumerate(s.cases)
            k === nothing || k == j || continue
            _join!(out, _follow(x, case, _States(known => written)))
        end
    end
    out
end

# The states at the head of a loop, after any number of passes.
function _around(pass, states::_States)
    head = copy(states)
    while true
        next = _join!(copy(head), pass(head))
        next == head && return head
        length(next) > MOST_STATES && throw(OverflowError("too many combinations of flags"))
        head = next
    end
end
_where(states::_States, name, value::Bool) = filter(p -> get(first(p), name, value) === value, states)
_written(states::_States, names) = _join_all((filter(p -> !(first(p) in names), k), union(w, names)) for (k, w) in states)
_join_all(pairs) = (out = _States(); foreach(((k, w),) -> _join!(out, k, w), pairs); out)

function _follow(x::_Needs, s::Repeat, states::_States)
    foreach(w -> _reads!(x, s.first isa Symbol ? (s.count, s.first) : (s.count,), w), values(states))
    goes_on(states) = s.until === nothing ? states :
        (foreach(w -> _reads!(x, (s.until,), w), values(states)); _where(states, s.until, false))
    index = s.index === nothing ? () : (s.index,)
    pass(h) = _follow(x, s.body, _written(goes_on(h), index))
    head = _around(pass, s.at_least_once ? pass(states) : states)
    s.next === nothing ? head : _written(head, (s.next,))
end
function _follow(x::_Needs, s::While, states::_States)
    tested(h) = (t = _follow(x, s.test, h); foreach(w -> _reads!(x, (s.condition,), w), values(t)); t)
    head = _around(h -> _follow(x, s.body, _where(tested(h), s.condition, true)), states)
    _where(tested(head), s.condition, false)
end

function _literals!(found, steps)
    for s in steps
        s isa Literal && s.value isa Bool && push!(found, s.destination)
        foreach(b -> _literals!(found, b), Procedures.blocks(s))
    end
    found
end

"""
    needed_between(cut) -> Set{Symbol}

The names whose values a slot has to hold between two entries of a cut method:
those that an entry may read before it writes them, with the results, which a
slot that has finished still holds.
"""
function needed_between(c::Cut)
    q = c.procedure
    x = _Needs(push!(_literals!(Set{Symbol}(), q.body), c.phase), Set{Symbol}())
    body = q.body[_first_step(q):end]
    try
        for phase in 1:c.finished
            left = _follow(x, body, _States(_Known(c.phase => phase) => Set{Symbol}((c.phase,))))
            foreach(w -> _reads!(x, c.results, w), values(left))
        end
    catch e
        e isa OverflowError || rethrow()
        return Set{Symbol}(q.inputs)
    end
    push!(x.found, c.phase)
end

# The cut method that sets aside, on entry, what no entry reads. Its value would
# otherwise be taken and handed on.
function forgetting(c::Cut)
    q, needed = c.procedure, needed_between(c)
    forgotten = [n for n in q.outputs if n in q.inputs && !(n in needed) && _can_reserve(Procedures.type_of(q, n))]
    body = q.body[_first_step(q):end]
    Cut(c, Procedures.with_body(q, Step[map(Reserve, forgotten); body])), forgotten
end
