# Which integer values are known before a procedure runs. A target whose
# shapes are fixed (a traced JAX function, a device kernel) reads its sizes
# from these.

"""
    Known

The integer names whose values are known before a procedure runs, at the
point before one step, with the same for the steps of its nested blocks.
"""
struct Known
    before::Set{Symbol}
    inner::Vector{Vector{Known}}
    Known(before, inner) = new(_field(Set{Symbol}, before), _field(Vector{Vector{Known}}, inner))
end

"""
    static_names(procedure, static; results = (callee, known) -> ()) -> Vector{Known}

For every step of the body, the integer names known before the procedure
runs: the inputs in `static`, an integer literal, and a copy of either. A name
that a branch or loop assigns is not known at the top of its blocks nor after
it; inside one block it is known again from a literal or a copy onwards.

A target that knows the shapes of arrays may know more: a kernel can read a
length from an array. It says so with `results(callee, known)`, where `known`
has one truth value for each argument of a call, whether that is a known
integer. The answer has one for each result, or is empty where none is known.

A size has to be such a name: every entry of a `Reserve(…; size)`, and every
argument at a position an open call names in `sizes`.
"""
function static_names(p::Procedure, static; results = _no_known_results)
    static = _names(static)
    for n in static
        n in p.inputs && _is_count(type_of(p, n)) || throw(ProcedureError("procedure `", p.name,
            "`: `", n, "` is named static and is no integer input"))
    end
    _known_block(p, results, p.body, Set{Symbol}(static))
end
_no_known_results(callee, known) = ()

_known_block(p::Procedure, @nospecialize(results), block, state::Set{Symbol}) =
    Known[_known_step(p, results, s, state) for s in block]

# `state` holds the known names before the step and, on return, after it.
function _known_step(p::Procedure, @nospecialize(results), s::Step, state::Set{Symbol})
    before = copy(state)
    if isempty(blocks(s))
        s isa Call ? _move_call!(p, results, s, state) : _move!(p, s, state)
        return Known(before, Vector{Known}[])
    end
    setdiff!(state, assigned_in(s))
    inner = if s isa While
        # The body starts where the test ends.
        inside = copy(state)
        [_known_block(p, results, s.test, inside), _known_block(p, results, s.body, inside)]
    else
        [_known_block(p, results, block, copy(state)) for block in blocks(s)]
    end
    Known(before, inner)
end

_keep!(state, name, known::Bool) = known ? push!(state, name) : delete!(state, name)
_move!(::Procedure, s::Step, state) = setdiff!(state, writes(s))
_move!(p::Procedure, s::Literal, state) = _keep!(state, s.destination, _is_count(type_of(p, s.destination)))
_move!(::Procedure, s::Copy, state) = _keep!(state, s.destination, s.source in state)
function _move!(::Procedure, s::Assign, state)
    known = [n in state for n in s.sources]
    foreach((d, k) -> _keep!(state, d, k), s.destinations, known)
end
function _move_call!(p::Procedure, @nospecialize(results), s::Call, state)
    found = results(s.callee, Bool[n in state && _is_count(type_of(p, n)) for n in s.inputs])
    isempty(found) || length(found) == length(s.outputs) || throw(ProcedureError("`results` answers for ",
        length(found), " results of `", callee_name(s.callee), "`, which has ", length(s.outputs)))
    setdiff!(state, s.outputs)
    union!(state, (n for (n, k) in zip(s.outputs, found) if k && _is_count(type_of(p, n))))
end

"""
    unknown_sizes(procedure, static; results) -> Vector{Pair{String,Symbol}}

The sizes that are not known before the procedure runs, as `step => name`
pairs in the order of the text: entries of a `Reserve(…; size)` and arguments
at the size positions of an open call. Empty when a target with fixed shapes
can take the procedure with these static inputs. `results` is that of
[`static_names`](@ref).
"""
function unknown_sizes(p::Procedure, static; results = _no_known_results)
    found = Pair{String,Symbol}[]
    size_arguments(c::External, inputs) = inputs[c.sizes]
    size_arguments(c::Mapped, inputs) = size_arguments(c.callee, inputs)
    size_arguments(::Callee, inputs) = Symbol[]
    walk(block, known) = for (s, k) in zip(block, known)
        needed = s isa Reserve && s.size !== nothing ? Symbol[e for e in s.size if e isa Symbol] :
            s isa Call ? size_arguments(s.callee, s.inputs) : Symbol[]
        append!(found, (_step_label(s) => n for n in needed if !_symbol_in(n, k.before)))
        foreach(walk, blocks(s), k.inner)
    end
    walk(p.body, static_names(p, static; results))
    found
end
