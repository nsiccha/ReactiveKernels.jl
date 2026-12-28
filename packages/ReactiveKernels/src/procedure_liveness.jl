# Which names are needed at each point of a procedure. One backward pass, with
# loops iterated to their fixed point. Everything a target or a transform has
# to know about what a branch joins, what a loop threads and what must be
# saved across a cut is read from this.

"""
    Facts{T}

A fact of type `T` before and after one step, with the same for the steps of
each of its nested blocks (`inner[k][i]` for step `i` of block `k`).
"""
struct Facts{T}
    before::T
    after::T
    inner::Vector{Vector{Facts{T}}}
end

const Live = Facts{Set{Symbol}}

# The names live before `block`, given those live after it; `facts` receives
# one entry per step when it is not `nothing`.
function _live_block(block::Block, after::Set{Symbol}, facts)::Set{Symbol}
    live = after
    collected = facts === nothing ? nothing : Vector{Live}(undef, length(block))
    for i in length(block):-1:1
        entry = _live_step(block[i], live, facts !== nothing)::Live
        collected === nothing || (collected[i] = entry)
        live = entry.before
    end
    facts === nothing || append!(facts, collected)
    live
end

function _simple(step::Step, after::Set{Symbol})
    before = setdiff(after, writes(step))::Set{Symbol}
    union!(before, reads(step))
    Live(before, after, Vector{Live}[])
end
_live_step(step::Step, after::Set{Symbol}, keep::Bool) = _simple(step, after)

function _live_step(s::If, after::Set{Symbol}, keep::Bool)
    yes, no = Live[], Live[]
    before = union(_live_block(s.yes, after, keep ? yes : nothing),
                   _live_block(s.no, after, keep ? no : nothing))::Set{Symbol}
    push!(before, s.condition)
    Live(before, after, keep ? [yes, no] : Vector{Live}[])
end

function _live_step(s::Switch, after::Set{Symbol}, keep::Bool)
    inner = [Live[] for _ in s.cases]
    before = Set{Symbol}((s.selector,))
    for (case, facts) in zip(s.cases, inner)
        union!(before, _live_block(case, after, keep ? facts : nothing))
    end
    Live(before, after, keep ? inner : Vector{Live}[])
end

# The names live at the top of a pass of a counted loop: after the last pass
# the loop is left, after any other the next pass begins. The index is
# assigned at the top of each pass, `until` is read there, and `next` is
# assigned when the loop is left.
function _repeat_head(s::Repeat, after::Set{Symbol})
    head = copy(after)
    s.next === nothing || delete!(head, s.next)
    s.until === nothing || push!(head, s.until)
    while true
        top = _live_block(s.body, head, nothing)
        # An empty body gives `head` itself back, so nothing is deleted in place.
        next = union(head, s.index === nothing ? top : setdiff(top, (s.index,)))::Set{Symbol}
        next == head && return head
        head = next
    end
end
function _live_step(s::Repeat, after::Set{Symbol}, keep::Bool)
    head = _repeat_head(s, after)
    body = Live[]
    top = keep || s.at_least_once ? _live_block(s.body, head, keep ? body : nothing) : head
    # A loop that runs at least once is entered at the top of a pass. Any other may
    # be left at once, so what is live after it is live before it.
    before = copy(s.at_least_once ? top : head)
    s.at_least_once && s.index !== nothing && delete!(before, s.index)
    push!(before, s.count)
    s.first isa Symbol && push!(before, s.first)
    Live(before, after, keep ? [body] : Vector{Live}[])
end

# The names live before the test of a `while`: the test runs, then either the
# loop is left or the body runs and the test again.
function _while_head(s::While, after::Set{Symbol})
    head = Set{Symbol}()
    while true
        tested = union(after, _live_block(s.body, head, nothing))::Set{Symbol}
        push!(tested, s.condition)
        next = union(head, _live_block(s.test, tested, nothing))
        next == head && return head
        head = next
    end
end
function _live_step(s::While, after::Set{Symbol}, keep::Bool)
    head = _while_head(s, after)
    test, body = Live[], Live[]
    if keep
        tested = union(after, _live_block(s.body, head, body))
        push!(tested, s.condition)
        _live_block(s.test, tested, test)
    end
    Live(copy(head), after, keep ? [test, body] : Vector{Live}[])
end

"""
    liveness(procedure) -> Vector{Facts{Set{Symbol}}}

For every step of the body, the names whose values are still needed before
and after it. After the last step these are the outputs.
"""
function liveness(p::Procedure)
    facts = Live[]
    _live_block(p.body, Set{Symbol}(p.outputs), facts)
    facts
end

"""
    assigned_in(step, found = Set{Symbol}()) -> Set{Symbol}

Every name assigned anywhere inside a step: by the step itself, by the steps
of its nested blocks, and a loop's index.
"""
function assigned_in(s::Step, found = Set{Symbol}())
    union!(found, writes(s))
    s isa Repeat && s.index !== nothing && push!(found, s.index)
    for block in blocks(s), inner in block
        assigned_in(inner, found)
    end
    found
end

"""
    joined(step, facts) -> Vector{Symbol}

The names a branch joins or a loop threads: those assigned inside `step` whose
values are needed after it, or, in a loop, by a later pass. Sorted. The `next`
of a counted loop is not among them: the loop assigns it once, as it is left.
"""
function joined(s::Union{If,Repeat,While,Switch}, facts::Live)
    needed = copy(facts.after)
    s isa Repeat && union!(needed, _repeat_head(s, facts.after))
    s isa While && union!(needed, facts.before)
    inside = Set{Symbol}()
    s isa Repeat && s.index !== nothing && push!(inside, s.index)
    for block in blocks(s), inner in block
        assigned_in(inner, inside)
    end
    sort!(collect(intersect(inside, needed)))
end

"""
    while_state(step::While, facts) -> (entering, tested)

The names a `while` threads, at its two points: `entering` its test (before
the first pass and after every pass) and `tested` (after the test, where the
loop is left or the body runs). [`joined`](@ref) gives neither: a name the
test assigns and only the body reads, the condition among them, is in
`tested` alone. Both are sorted.
"""
function while_state(s::While, facts::Live)
    written = assigned_in(s)
    head = facts.before
    body_top = isempty(s.body) ? head : first(facts.inner[2]).before
    tested = isempty(s.test) ? push!(union(facts.after, body_top), s.condition) : last(facts.inner[1]).after
    sort!(collect(intersect(written, head))), sort!(collect(intersect(written, tested)))
end

# A step's declared hint (`merged`, `carried`) must cover what liveness finds.
_hint(s::If) = s.merged
_hint(s::Union{Repeat,While}) = s.carried
_hint(::Step) = nothing
function _check_hints(p::Procedure)
    walk(block, facts) = for (s, f) in zip(block, facts)
        hint = _hint(s)
        if hint !== nothing
            missed = setdiff(joined(s, f), hint)
            isempty(missed) || throw(ProcedureError("procedure `", p.name, "`: `", _step_label(s),
                "` declares ", hint, " and also carries ", missed))
        end
        foreach(walk, blocks(s), f.inner)
    end
    walk(p.body, liveness(p))
    nothing
end

# Whether every step of `block` that touches the array `name` reads a slice
# of it or replaces one in it.
function _only_sliced(block::Block, name::Symbol)
    for s in block
        sliced = (s isa ReadSlice && s.array === name && s.destination !== name && s.index !== name) ||
            (s isa ReplaceSlice && s.array === name && s.destination === name && s.value !== name && s.index !== name)
        sliced || !(name in reads(s) || name in writes(s)) || return false
        for b in blocks(s)
            _only_sliced(b, name) || return false
        end
    end
    true
end

# The arrays an independent loop hands on: assigned in its body, and there
# only by replacing slices.
function _sliced_arrays(s::Repeat)
    assigned = Set{Symbol}()
    foreach(t -> assigned_in(t, assigned), s.body)
    sort!([n for n in assigned if _only_sliced(s.body, n)])
end

# The passes of an independent loop may hand on nothing but arrays they
# touch by slices.
function _check_independent(p::Procedure)
    walk(block, facts) = for (s, f) in zip(block, facts)
        if s isa Repeat && s.independent
            refuse(parts...) = throw(ProcedureError("procedure `", p.name, "`: the passes of `", _step_label(s),
                "` are not independent: ", parts...))
            s.until === nothing && s.next === nothing && s.first isa Int || refuse(
                "the loop is left early or starts at a named pass")
            for n in joined(s, f)
                n === s.index && refuse("its index `", n, "` is read after the loop or assigned in it")
                type_of(p, n) <: AbstractArray || refuse("`", n, "` is handed from one pass to the next")
                _only_sliced(s.body, n) || refuse("the array `", n, "` is read or assigned whole")
            end
            s.index === nothing || any(t -> s.index in assigned_in(t), s.body) && refuse(
                "the body assigns its index `", s.index, "`")
        end
        foreach(walk, blocks(s), f.inner)
    end
    walk(p.body, liveness(p))
    nothing
end

# Every step in `block` that reads or assigns `name`, in the order of the text.
function _touching(block, name::Symbol, top::Bool = true, found = Tuple{Step,Bool}[])
    for s in block
        (name in reads(s) || name in writes(s)) && push!(found, (s, top))
        _each(inner -> _touching(inner, name, false, found), blocks(s))
    end
    found
end

# What `block` did to the array `name`: the index of the slice it replaced, or
# one of these.
const NOT_YET, PERHAPS = Symbol("not yet"), Symbol("perhaps")
function _after_replacing(refuse, name::Symbol, block, state::Symbol, adds::Bool)
    for s in block
        if s isa ReplaceSlice && s.array === name
            state === NOT_YET || refuse(s.add ? "adds to" : "replaces", " slices of `", name,
                "` in two steps that do not all use the index of the loop")
            state = s.index
        elseif s isa ReadSlice && s.array === name
            state === NOT_YET || state === s.index && !adds || refuse("reads a slice of `", name,
                adds ? "` after it added to one" : "` after it replaced one, and not the same slice by the same index")
        elseif s isa Union{If,Switch}
            states = _unique(_after_replacing(refuse, name, arm, state, adds) for arm in blocks(s))
            state = length(states) == 1 ? only(states) : PERHAPS
            continue
        else
            for inner in blocks(s)
                _any_of(t -> first(t) isa ReplaceSlice, _touching(inner, name)) && refuse(
                    adds ? "adds to" : "replaces", " a slice of `", name, "` in a loop inside it, and not every step that touches `", name, "` uses the index of the loop")
                _after_replacing(refuse, name, inner, state, adds)
            end
        end
        _symbol_in(state, assigned_in(s)) && (state = PERHAPS)    # the index moved on
    end
    state
end
