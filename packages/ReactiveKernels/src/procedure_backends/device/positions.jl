# Which arguments of a call are one array. A callee that gets Julia's own arrays
# (`OnJulias`) gets a converted copy of each argument, and two copies of one array
# would answer `x === y` with no. The steps say which names hold the same array.
# The slot does not: two empty arrays can have the same place in it.

# For two names, `true` if moves give both the same value on every path to here.
# `false` if they do on some path, or if a launch may copy one of them on the way.
# Two inputs for which the caller can give one array start with `false`. Without an
# entry nothing relates them, which is no proof: a call can return its argument.
const _Moves = Dict{Tuple{Symbol,Symbol},Bool}
_pair(x::Symbol, y::Symbol) = isless(x, y) ? (x, y) : (y, x)
_relation(moves, x, y) = x === y ? true : get(moves, _pair(x, y), nothing)
function _forget(moves, names)
    isempty(names) && return moves
    _Moves(k => v for (k, v) in moves if !(k[1] in names || k[2] in names))
end
# Where paths meet, only what every one of them proves is certain.
_meet(a::_Moves, b::_Moves) = _Moves(k => get(a, k, false) && get(b, k, false) for k in union(keys(a), keys(b)))

# All sources are read before any destination changes.
function _moved(p, own, before, s::Assign, live)
    from = Dict(zip(s.destinations, s.sources))
    # `assign!` gives an owned name a copy of an array that all slots share. The
    # temporary of a cycle is no owned name.
    copied = Set{Symbol}(d for (d, x) in Procedures.sequential_moves(s.destinations, s.sources)
        if d isa Symbol && d in own && !(x isa Symbol && x in own) && _holds_array(type_of(p, d)))
    after = _forget(before, s.destinations)
    for d in s.destinations, n in live
        d in live && d !== n || continue
        same = _relation(before, from[d], get(from, n, n))
        same === nothing || (after[_pair(d, n)] = same && !(d in copied || n in copied))
    end
    after
end

# One call where it stands in a procedure. `first_use[i]` is the first position whose
# argument is certainly the same array as argument `i`, or `i` itself. The pairs of
# positions in `uncertain` are the same on some paths only.
function _occurrence(p, moves, s::Call)
    types = Any[type_of(p, n) for n in s.inputs]
    first_use, uncertain = collect(eachindex(s.inputs)), Tuple{Int,Int}[]
    for i in eachindex(s.inputs), j in 1:i-1
        same = _relation(moves, s.inputs[i], s.inputs[j])
        same === true && (first_use[i] = min(first_use[i], first_use[j]))
        same === false && _holds_array(types[i]) && push!(uncertain, (j, i))
    end
    _ProcessorCall(s, types, Tuple(first_use), uncertain)
end

# The moves after `steps`, given those before them. `found(facts, s, moves)` gets
# each call once, in the order of the steps. What a pass of a loop starts with is
# found first, without it. A pass can only lose what the one before had, so that ends.
function _follow_moves(p, own, steps, facts, moves, found = Returns(nothing))
    for (s, f) in zip(steps, facts)
        inside(k, before, found = found) = _follow_moves(p, own, Procedures.blocks(s)[k], f.inner[k], before, found)
        if s isa Assign
            moves = _moved(p, own, moves, s, f.after)
        elseif s isa ReplaceSlice && s.in_place
            # The slot changes the array itself, and the interpreter a copy of it.
            moves = _Moves(k => v && !(s.array in k) for (k, v) in moves)
        elseif s isa Union{If,Switch}
            # The arms in their order, as `found` gets the calls in them.
            moves = reduce(_meet, [inside(k, moves) for k in eachindex(f.inner)])
        elseif s isa Repeat
            index = s.index === nothing ? () : (s.index,)
            head = _settled(_forget(moves, index)) do head
                _forget(inside(1, head, Returns(nothing)), index)
            end
            after = inside(1, head)
            moves = _forget(s.at_least_once ? after : _meet(moves, after), Procedures.writes(s))
        elseif s isa While
            head = _settled(moves) do head
                inside(2, inside(1, head, Returns(nothing)), Returns(nothing))
            end
            moves = inside(1, head)
            inside(2, moves)
        else
            # A copy is an array of its own. So is what a call gives, as far as is known.
            s isa Call && found(f, s, moves)
            moves = _forget(moves, Procedures.writes(s))
        end
    end
    moves
end
function _settled(pass, head)
    while true
        next = _meet(head, pass(head))
        next == head && return head
        head = next
    end
end

# Every call in the order of the steps. `found(facts, occurrence)` also gets the
# facts of its step, which stand for the place of the call: one `Call` can be in
# several places, with other arguments the same in each.
function _direct_occurrences(found, p::Procedure, facts = Procedures.liveness(p), given = _Moves())
    _follow_moves(p, _own_names(p), p.body, facts, given, (f, s, moves) -> found(f, _occurrence(p, moves, s)))
    nothing
end
_direct_occurrences(p::Procedure, given = _Moves()) = (all = _ProcessorCall[]; _direct_occurrences((_, x) -> push!(all, x), p, Procedures.liveness(p), given); all)

# Whether several arguments of a call are one array. Only a callee on Julia's own
# arrays then gets anything else (`_with_repetitions`).
_repeats(x::_ProcessorCall) = any(i -> x.first_use[i] != i && _holds_array(x.types[i]), eachindex(x.types))
# Without a call that has two arguments with arrays there is nothing to find.
_can_repeat(p::Procedure, steps = p.body) = any(steps) do s
    s isa Call && count(n -> _holds_array(type_of(p, n)), s.inputs) > 1 || any(b -> _can_repeat(p, b), Procedures.blocks(s))
end

# What `_with_repetitions` gets for a call: the first positions of the arguments that
# are one array, and the pairs of those that are one on some paths only, where there
# are any. Nothing if the callee gets neither. The callee is the one within every
# layer of a `Mapped`. A run and `storage_bound` both ask here.
function _same_operands(call::_ProcessorCall)
    c = call.step.callee
    while c isa Mapped
        call, c = _project_call(call, c.mapped), c.callee
    end
    first_use = call.first_use
    pairs = Tuple(_unproven_pairs(call))
    isempty(pairs) || return (Val(first_use), Val(pairs))
    any(i -> first_use[i] != i && _holds_array(call.types[i]), eachindex(call.types)) ? (Val(first_use),) : ()
end
# An argument that is certainly an earlier one follows it.
_unproven_pairs(call) = [(j, i) for (j, i) in call.uncertain if call.first_use[j] == j && call.first_use[i] == i && _holds_array(call.types[i])]

# A callee on Julia's own arrays whose argument `i` is its argument `I[i]`. The place
# of the call decides, whatever made the callee need them and whenever that was. The
# arguments of a pair in `P` are one array if they have one place in the slot, which
# only a run sees.
struct _RepeatedOperands{I,P,F}
    f::F
end
