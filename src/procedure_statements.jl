# The walk over the steps of a procedure that is shared by the targets which
# run one statement after another: Julia, C++, JavaScript. The walk fixes what
# these have in common: the order of evaluation, the temporaries and their
# types, when a count is captured and checked, how a slice position is
# computed and checked, the order of the moves of a parallel assignment, and
# how a `while` is laid out. A target supplies only its own code fragments.

"""
    StatementTarget

A target that runs a procedure one statement after another. `statements(target,
procedure)` walks the steps once and calls the functions below; a target
defines them for its own fragments (an `Expr`, a string). `T` is always the
Julia type of the value concerned.

Operands, each returning a fragment:

- `spelling(target, name)`: the target's identifier for a name, as a `Symbol`;
  `reserved_names(target)`: identifiers no name may take.
- `variable(target, identifier, T)`, `temporary(target, k, T)`, `literal(target, value)`.
- `shifted(target, x, offset)`: `x + offset` as an `Int`.
- `extent(target, array, T, dimension)`: the length of one axis.
- `within(target, position, extent)`: `1 <= position <= extent`.
- `at_least(target, x, bound)`, `more_than(target, x, bound)`, `at_most(target, x, y)`,
  `negated(target, x)`, `successor(target, x, T)`: `x + 1` in the integer type `T`.
- `fits(target, array, T, value, dimension)`: `value` has the size of a slice.
- `call_of(target, position, callee, arguments, number)`: a call of callee
  number `position` of [`callees`](@ref).
- `slice_of(target, array, T, dimension, position)`: a slice in storage of its own.
- `copied(target, x, T)`: `x` in storage of its own.
- `placeholder(target, T)`: a value for a reserved name.

Statements, each appended to the block `out`:

- `block(target)`: a new empty block.
- `assign!(target, out, destination, value, T)`.
- `assign_all!(target, out, destinations, call, types)`: the results of one call.
- `check!(target, out, condition, site, number)`: fail with the
  [`ErrorSite`](@ref) unless `condition`.
- `store!(target, out, array, T, dimension, position, value, add)`: write one slice,
  or add to it.
- `branch!(target, out, condition, yes, no)`; `no` is `nothing` when empty.
- `marked(target, condition, mark)`, the condition of a branch with a mark; by
  default `condition` itself.
- `counted!(target, out, pass, first, last, T, body)`: `body` for `pass` from
  `first` to `last`, both of the integer type `T`.
- `counted_once!`, with the same arguments, where `first <= last` is checked
  before: the body runs at least once, and names that only it assigns are read
  after the loop. By default `counted!`, which is right for a target that gives
  every name a value where it declares it.
- `forever!(target, out, body)` and `leave_unless!(target, body, condition)`.
- `choose!(target, out, selector, cases, site, number)`: run the block
  `cases[selector]`, and fail with `site` for any other number.

A target that manages storage itself also defines these two; by default they
do nothing:

- `enter_loop!(target, out)`: called before a loop; its result is passed on.
- `end_pass!(target, out, entered, kept)`: called at the end of each pass, with
  the names the loop threads that may hold arrays, as `operand => T`. No other
  name assigned in the loop is read again.

`number` is the failure's place in [`error_sites`](@ref)`(procedure)`; for a
call, that of the first of its [`sites`](@ref), if it has any. A target that
reports a status returns it, and one that throws needs only `site`.

A temporary is assigned for the first time in the block that encloses all its
uses, so a target may declare it there. A named value may be used outside
the block that assigns it first.
"""
abstract type StatementTarget end

function spelling end
function reserved_names end
function variable end
function temporary end
function literal end
function shifted end
function extent end
function within end
function at_least end
function more_than end
function at_most end
function negated end
function successor end
function choose! end
function fits end
function call_of end
function slice_of end
function copied end
function placeholder end
function block end
function assign! end
function assign_all! end
function check! end
function store! end
function branch! end
marked(target, condition, mark::Symbol) = condition
function counted! end
counted_once!(target, out, pass, first, last, @nospecialize(T), body) = counted!(target, out, pass, first, last, T, body)
function forever! end
function leave_unless! end
enter_loop!(::StatementTarget, out) = nothing
end_pass!(::StatementTarget, out, entered, kept) = nothing

"""
    Statements

The result of the walk: the body as the target's block, the target's
identifier of every name, the type of every temporary in order, and the
callees in call order.
"""
mutable struct Statements{T<:StatementTarget}
    const target::T
    const procedure::Procedure
    const names::Dict{Symbol,Symbol}
    const positions::IdDict{Callee,Int}
    const temporaries::Vector{Type}
    # The failures of the steps before the current one, and with its own.
    before::Int
    counted::Int
    # What liveness says about the current step.
    facts::Live
    body::Any
end

# One identifier per name: the target's spelling, numbered where two names
# would share it or it is reserved.
function _identifiers(target::StatementTarget, p::Procedure)
    names, used = Dict{Symbol,Symbol}(), Set{Symbol}(reserved_names(target))
    for v in p.variables
        base = spelling(target, v.name)
        candidate, k = base, 1
        while candidate in used
            k += 1
            candidate = Symbol(base, "_", k)
        end
        push!(used, candidate)
        names[v.name] = candidate
    end
    names
end

_operand(w::Statements, name::Symbol) = variable(w.target, w.names[name], type_of(w.procedure, name))
function _temporary!(w::Statements, @nospecialize(T))
    push!(w.temporaries, T)
    temporary(w.target, length(w.temporaries), T)
end

"""
    statements(target, procedure) -> Statements

Walk `procedure` once for `target`.
"""
function statements(target::StatementTarget, p::Procedure)
    w = Statements(target, p, _identifiers(target, p),
        IdDict{Callee,Int}(c => i for (i, c) in enumerate(callees(p))), Type[], 0, 0, Live(Set{Symbol}(), Set{Symbol}(), []), nothing)
    w.body = _walk!(w, block(target), p.body, liveness(p))
    w
end

function _walk!(w::Statements, out, steps::Block, facts)
    for (s, f) in zip(steps, facts)
        w.facts = f
        w.before = w.counted
        w.counted += length(sites(s))
        _walk!(w, out, s)
    end
    out
end
# The number of the current step's own failure `k`. A step with blocks asks for
# this and for its facts before it walks them.
_number(w::Statements, k::Int) = w.before + k

function _walk!(w::Statements, out, s::Call)
    t = w.target
    call = call_of(t, w.positions[s.callee], s.callee, Any[_operand(w, n) for n in s.inputs], _number(w, 1))
    if length(s.outputs) == 1
        n = only(s.outputs)
        assign!(t, out, _operand(w, n), call, type_of(w.procedure, n))
    else
        assign_all!(t, out, Any[_operand(w, n) for n in s.outputs], call, Type[type_of(w.procedure, n) for n in s.outputs])
    end
end

# A parallel assignment as moves in an order that reads every source before
# it is overwritten. A move's destination or source is a name, or the number
# of a temporary that holds one value of a cycle.
function sequential_moves(destinations, sources)
    pending = Tuple{Any,Any}[(d, s) for (d, s) in zip(destinations, sources) if d !== s]
    moves, saved = Tuple{Any,Any}[], 0
    while !isempty(pending)
        k = findfirst(m -> !any(o -> o[2] === m[1], pending), pending)
        if k === nothing
            # Every destination is still to be read: save one and read the copy.
            held = first(pending)[1]
            saved += 1
            push!(moves, (saved, held))
            map!(m -> m[2] === held ? (m[1], saved) : m, pending, pending)
        else
            push!(moves, popat!(pending, k))
        end
    end
    moves
end

function _walk!(w::Statements, out, s::Assign)
    saved = Dict{Int,Any}()
    for (destination, source) in sequential_moves(s.destinations, s.sources)
        if destination isa Int
            T = type_of(w.procedure, source)
            saved[destination] = _temporary!(w, T)
            assign!(w.target, out, saved[destination], _operand(w, source), T)
        else
            assign!(w.target, out, _operand(w, destination),
                source isa Int ? saved[source] : _operand(w, source), type_of(w.procedure, destination))
        end
    end
end

function _walk!(w::Statements, out, s::Copy)
    T = type_of(w.procedure, s.destination)
    assign!(w.target, out, _operand(w, s.destination), copied(w.target, _operand(w, s.source), T), T)
end
function _walk!(w::Statements, out, s::Literal)
    T = type_of(w.procedure, s.destination)
    assign!(w.target, out, _operand(w, s.destination), literal(w.target, convert(T, s.value)), T)
end
function _walk!(w::Statements, out, s::Reserve)
    T = type_of(w.procedure, s.destination)
    assign!(w.target, out, _operand(w, s.destination), placeholder(w.target, T), T)
end

# The checked position of a slice: the index itself when it counts from one,
# else a temporary.
function _position!(w::Statements, out, s::Union{ReadSlice,ReplaceSlice})
    t, A = w.target, type_of(w.procedure, s.array)
    position = _operand(w, s.index)
    if s.origin != 1
        shift = shifted(t, position, 1 - s.origin)
        position = _temporary!(w, Int)
        assign!(t, out, position, shift, Int)
    end
    check!(t, out, within(t, position, extent(t, _operand(w, s.array), A, s.dimension)), SLICE_RANGE, _number(w, 1))
    position
end

function _walk!(w::Statements, out, s::ReadSlice)
    t, A = w.target, type_of(w.procedure, s.array)
    position = _position!(w, out, s)
    assign!(t, out, _operand(w, s.destination), slice_of(t, _operand(w, s.array), A, s.dimension, position),
        type_of(w.procedure, s.destination))
end

function _walk!(w::Statements, out, s::ReplaceSlice)
    t, A = w.target, type_of(w.procedure, s.array)
    array, value, destination = _operand(w, s.array), _operand(w, s.value), _operand(w, s.destination)
    position = _position!(w, out, s)
    ndims(A) == 1 || check!(t, out, fits(t, array, A, value, s.dimension), SLICE_AXES, _number(w, 2))
    s.in_place || assign!(t, out, destination, copied(t, array, A), A)
    store!(t, out, destination, A, s.dimension, position, value, s.add)
end

# A count read once into a temporary and checked.
function _count!(w::Statements, out, count::Symbol, least::Int = 0, site::ErrorSite = REPEAT_COUNT)
    t, C = w.target, type_of(w.procedure, count)
    captured = _temporary!(w, C)
    assign!(t, out, captured, _operand(w, count), C)
    check!(t, out, at_least(t, captured, least), site, _number(w, 1))
    captured
end

function _walk!(w::Statements, out, s::Positive)
    captured = _count!(w, out, s.count)
    assign!(w.target, out, _operand(w, s.destination), more_than(w.target, captured, 0), Bool)
end

_walk!(w::Statements, out, s::Check) = check!(w.target, out, _operand(w, s.condition), s.site, _number(w, 1))

function _walk!(w::Statements, out, s::If)
    t, (yes_facts, no_facts) = w.target, w.facts.inner
    yes = _walk!(w, block(t), s.yes, yes_facts)
    condition = _operand(w, s.condition)
    branch!(t, out, s.mark === nothing ? condition : marked(t, condition, s.mark), yes, isempty(s.no) ? nothing : _walk!(w, block(t), s.no, no_facts))
end

# The names a loop threads that may hold arrays, with their types.
_kept(w::Statements, s::Union{Repeat,While}) = Any[_operand(w, n) => type_of(w.procedure, n)
    for n in joined(s, w.facts) if !isbitstype(type_of(w.procedure, n))]

function _walk!(w::Statements, out, s::Repeat)
    t, C = w.target, type_of(w.procedure, s.count)
    captured = _count!(w, out, s.count, _least_count(s), _count_site(s))
    first = s.first isa Symbol ? _operand(w, s.first) : literal(t, convert(C, s.first))
    pass = _temporary!(w, C)
    body, facts = block(t), only(w.facts.inner)
    kept, entered = _kept(w, s), enter_loop!(t, out)
    if s.until === nothing && s.next === nothing
        s.index === nothing || assign!(t, body, _operand(w, s.index), pass, C)
        _walk!(w, body, s.body, facts)
        end_pass!(t, body, entered, kept)
        return (s.at_least_once ? counted_once! : counted!)(t, out, pass, first, captured, C, body)
    end
    # A loop that can be left early counts by hand.
    assign!(t, out, pass, first, C)
    leave_unless!(t, body, at_most(t, pass, captured))
    s.until === nothing || leave_unless!(t, body, negated(t, _operand(w, s.until)))
    s.index === nothing || assign!(t, body, _operand(w, s.index), pass, C)
    _walk!(w, body, s.body, facts)
    end_pass!(t, body, entered, kept)
    s.until === nothing || leave_unless!(t, body, negated(t, _operand(w, s.until)))
    assign!(t, body, pass, successor(t, pass, C), C)
    forever!(t, out, body)
    s.next === nothing || assign!(t, out, _operand(w, s.next), pass, C)
end

function _walk!(w::Statements, out, s::Switch)
    number = _number(w, 1)
    cases = [_walk!(w, block(w.target), case, facts) for (case, facts) in zip(s.cases, w.facts.inner)]
    choose!(w.target, out, _operand(w, s.selector), cases, SWITCH_RANGE, number)
end

function _walk!(w::Statements, out, s::While)
    t, (test_facts, body_facts) = w.target, w.facts.inner
    kept, entered = _kept(w, s), enter_loop!(t, out)
    body = _walk!(w, block(t), s.test, test_facts)
    leave_unless!(t, body, _operand(w, s.condition))
    _walk!(w, body, s.body, body_facts)
    end_pass!(t, body, entered, kept)
    forever!(t, out, body)
end
