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
function _live_block(block::Block, after::Set{Symbol}, facts)
    live = after
    collected = facts === nothing ? nothing : Vector{Live}(undef, length(block))
    for i in length(block):-1:1
        entry = _live_step(block[i], live, facts !== nothing)
        collected === nothing || (collected[i] = entry)
        live = entry.before
    end
    facts === nothing || append!(facts, collected)
    live
end

function _simple(step::Step, after::Set{Symbol})
    before = setdiff(after, writes(step))
    union!(before, reads(step))
    Live(before, after, Vector{Live}[])
end
_live_step(step::Step, after::Set{Symbol}, keep::Bool) = _simple(step, after)

function _live_step(s::If, after::Set{Symbol}, keep::Bool)
    yes, no = Live[], Live[]
    before = union(_live_block(s.yes, after, keep ? yes : nothing),
                   _live_block(s.no, after, keep ? no : nothing))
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
        s.index === nothing || delete!(top, s.index)
        next = union(head, top)
        next == head && return head
        head = next
    end
end
function _live_step(s::Repeat, after::Set{Symbol}, keep::Bool)
    head = _repeat_head(s, after)
    body = Live[]
    keep && _live_block(s.body, head, body)
    before = copy(head)
    push!(before, s.count)
    s.first isa Symbol && push!(before, s.first)
    Live(before, after, keep ? [body] : Vector{Live}[])
end

# The names live before the test of a `while`: the test runs, then either the
# loop is left or the body runs and the test again.
function _while_head(s::While, after::Set{Symbol})
    head = Set{Symbol}()
    while true
        tested = union(after, _live_block(s.body, head, nothing))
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

# Every name assigned anywhere inside a step, its nested blocks included.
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
