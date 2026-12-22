# What a target with fixed shapes and explicitly threaded state reads from the
# form besides `liveness` and `joined`. Nothing in this file is about JAX: a
# GPU kernel needs the same answers. It is here until the form has them, and it
# reads only what `Procedures` exports.

# Every name a step assigns, its nested blocks and a loop's index included.
function assigned(s::Step, found = Set{Symbol}())
    union!(found, writes(s))
    s isa Repeat && s.index !== nothing && push!(found, s.index)
    for block in blocks(s), inner in block
        assigned(inner, found)
    end
    found
end

"""
    while_state(step::While, facts) -> (entering, tested)

The names a `while` threads, at its two points: `entering` its test (before
the first pass and after every pass) and `tested` (after the test, where the
loop is left or the body runs). `joined` gives neither: a name the test assigns
and only the body reads, the condition among them, is in `tested` alone.
Both are sorted.
"""
function while_state(s::While, facts)
    written = assigned(s)
    head = facts.before
    body_top = isempty(s.body) ? head : first(facts.inner[2]).before
    tested = isempty(s.test) ? push!(union(facts.after, body_top), s.condition) : last(facts.inner[1]).after
    sort!(collect(intersect(written, head))), sort!(collect(intersect(written, tested)))
end

"""
    Known

The integer names whose values are known before a procedure runs, at the
point before one step, with the same for the steps of its nested blocks.
"""
struct Known
    before::Set{Symbol}
    inner::Vector{Vector{Known}}
end

is_size(@nospecialize(T)) = T <: Integer && T !== Bool

"""
    static_names(procedure, static) -> Vector{Known}

For every step of the body, the integer names known before the procedure
runs: the inputs in `static`, an integer literal, and a copy of either. A name
that a branch or loop assigns is not known at the top of its blocks nor after
it; inside one block it is known again from a literal or a copy onwards. A
size has to be such a name.
"""
function static_names(p::Procedure, static)
    _known_block(p, p.body, Set{Symbol}(static))
end

function _known_block(p::Procedure, block, state::Set{Symbol})
    Known[_known_step(p, s, state) for s in block]
end

# `state` holds the known names before the step and, on return, after it.
function _known_step(p::Procedure, s::Step, state::Set{Symbol})
    before = copy(state)
    _move!(p, s, state)
    Known(before, Vector{Known}[])
end
function _known_step(p::Procedure, s::Union{If,Repeat,While}, state::Set{Symbol})
    before = copy(state)
    setdiff!(state, assigned(s))
    inner = if s isa While
        # The body starts where the test ends.
        inside = copy(state)
        [_known_block(p, s.test, inside), _known_block(p, s.body, inside)]
    else
        [_known_block(p, block, copy(state)) for block in blocks(s)]
    end
    Known(before, inner)
end

_keep!(state, name, known::Bool) = known ? push!(state, name) : delete!(state, name)
_move!(::Procedure, s::Step, state) = setdiff!(state, writes(s))
_move!(p::Procedure, s::Literal, state) = _keep!(state, s.destination, is_size(type_of(p, s.destination)))
_move!(::Procedure, s::Copy, state) = _keep!(state, s.destination, s.source in state)
function _move!(::Procedure, s::Assign, state)
    known = [n in state for n in s.sources]
    foreach((d, k) -> _keep!(state, d, k), s.destinations, known)
end
