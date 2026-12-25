# Loops whose passes a target may run together, worked out from their steps.
#
# `for k: i = index[k]; …; mean[:, i] = next` stores at a position that a
# vector gives. Passes with different positions do not touch each other. A pass
# whose position an earlier one had must come after it. So the passes run in
# rounds: first those whose position no earlier pass has, then those with one
# earlier pass, and so on. Every slice is read and replaced in the order of the
# plain loop. Only additions (`add = true`) may come in another order.

# The round of each pass. A pass that is not `taken` touches no position: it runs
# in the first round and holds nobody up.
@kernel _rounds_of(index, taken) = begin
    rounds = [1 + sum((j < k) & taken[j] & taken[k] & (index[j] == index[k]) ? 1 : 0 for j in eachindex(index))
              for k in eachindex(index)]
end
# A pass past the last position reads none, or fails as in the plain loop: in the
# first round.
@kernel _last_round(rounds) = begin
    last_round = isempty(rounds) ? 1 : maximum(rounds)
end
@kernel _none_taken(index) = begin
    taken = [false for k in eachindex(index)]
end
@kernel _in_round(rounds, pass, origin, round) = begin
    at = pass - origin + 1
    now = ((1 <= at) & (at <= length(rounds)) ? rounds[at] : 1) == round
end
# Prepared once in a process, by the first method that needs them.
const _ROUND_CALLEES = Ref{Union{Nothing,NTuple{4,KernelCallee}}}(nothing)
function _round_callees()
    _ROUND_CALLEES[] === nothing && (_ROUND_CALLEES[] = map(KernelCallee, (_none_taken, _rounds_of, _last_round, _in_round)))
    _ROUND_CALLEES[]
end

# Why the passes of a loop cannot run together.
struct _InOrder <: Exception
    reason::String
end
_in_order(parts...) = throw(_InOrder(string(parts...)))

_assigns(s, name) = name in Procedures.writes(s) || s isa Procedures.Repeat && s.index === name
function _reads_or_writes(block, name, found = Procedures.Step[])
    for s in block
        (name in Procedures.reads(s) || _assigns(s, name)) && push!(found, s)
        foreach(inner -> _reads_or_writes(inner, name, found), Procedures.blocks(s))
    end
    found
end

# The step that reads the position the passes of the loop `s` store at, and the
# steps that touch an array there. `nothing` where each pass keeps to its own
# number. Throws `_InOrder` for any other loop.
function _pass_position(p::Procedures.Procedure, s::Procedures.Repeat, facts)
    s.index === nothing && _in_order("its passes have no number")
    s.until === nothing && s.next === nothing || _in_order("it may be left early")
    s.first isa Int || _in_order("it starts at a pass that `", s.first, "` names")
    assigned = Set{Symbol}()
    foreach(t -> Procedures.assigned_in(t, assigned), s.body)
    s.index in assigned && _in_order("its body assigns the number of the pass, `", s.index, "`")
    key, touching = nothing, Procedures.Step[]
    for n in Procedures.joined(s, facts)
        n === s.index && _in_order("the number of the pass, `", n, "`, is read after it")
        Procedures.type_of(p, n) <: AbstractArray || _in_order("a pass reads the `", n, "` of the pass before")
        Procedures._only_sliced(s.body, n) || _in_order("a pass reads or assigns the array `", n, "` whole")
        steps = _reads_or_writes(s.body, n)
        allequal((t.dimension, t.origin) for t in steps) || _in_order("a pass takes slices of `", n, "` along two dimensions")
        all(t -> t.index === s.index, steps) && continue
        # What `jax.vmap` can write: one slice of an array for each pass.
        adds = any(t -> t isa Procedures.ReplaceSlice && t.add, steps)
        ProceduresJAX._after_replacing((parts...) -> _in_order("a pass ", parts...), n, s.body, ProceduresJAX.NOT_YET, adds)
        all(t -> t isa Procedures.ReplaceSlice && t.add, steps) && continue
        at = unique(t.index for t in steps)
        length(at) == 1 || _in_order("a pass touches `", n, "` at `", at[1], "` and at `", at[2], "`")
        key === nothing || key === only(at) || _in_order("the passes store at `", key, "` and at `", only(at), "`")
        key = only(at)
        append!(touching, steps)
    end
    key === nothing && return nothing, touching
    s.count in assigned && _in_order("its body assigns the number of its passes, `", s.count, "`")
    givers = [t for t in _reads_or_writes(s.body, key) if _assigns(t, key)]
    read = length(givers) == 1 ? only(givers) : nothing
    read isa Procedures.ReadSlice && read.index === s.index && Procedures.type_of(p, read.array) <: AbstractVector{<:Integer} ||
        _in_order("the position `", key, "` is not read from a vector at the number of the pass")
    read.array in assigned && _in_order("the loop writes `", read.array, "`, which gives the position `", key, "`")
    read, touching
end

_holds(block, steps) = any(s -> any(t -> t === s, steps) || any(b -> _holds(b, steps), Procedures.blocks(s)), block)

# The steps that decide whether a pass gets to `touching`, with `there` where it
# does. Whatever cannot be decided before the loop counts as getting there, and
# so does a branch that a target may run in any case (`only_saves_work`).
function _way_to(block, touching, there, assigned)
    at = findall(s -> _holds((s,), touching), block)
    s = length(at) == 1 ? block[only(at)] : nothing
    s isa Procedures.If && s.mark !== :only_saves_work && count(b -> _holds(b, touching), Procedures.blocks(s)) == 1 || return there
    arms = map(b -> _holds(b, touching) ? _way_to(b, touching, there, assigned) : Procedures.Step[], Procedures.blocks(s))
    needed, steps = Set{Symbol}((s.condition,)), Procedures.Step[Procedures.If(s.condition, arms...)]
    union!(needed, _needed_by(arms))
    for t in Iterators.reverse(block[1:only(at)-1])
        isdisjoint(Procedures.assigned_in(t), needed) && continue
        t isa Union{Procedures.ReadSlice,Procedures.Assign,Procedures.Literal,Procedures.Copy} ||
            t isa Procedures.Call && t.callee isa Union{KernelCallee,Procedures.FunctionCallee} || return there
        setdiff!(needed, Procedures.writes(t))
        union!(needed, Procedures.reads(t))
        pushfirst!(steps, t)
    end
    isdisjoint(needed, assigned) ? steps : there
end
# The names that `blocks` read before they assign them.
function _needed_by(blocks, found = Set{Symbol}())
    for block in blocks
        own = Set{Symbol}()
        for s in block
            union!(found, setdiff!(union(Procedures.reads(s), _needed_by(Procedures.blocks(s))), own))
            union!(own, Procedures.writes(s))
        end
    end
    found
end

# `body` is the loop's own body, or the one with its inner loops in rounds.
function _in_rounds(s::Procedures.Repeat, body, read::Procedures.ReadSlice, touching, used)
    new(name) = (n = Symbol(name); k = 1; while n in used; n = Symbol(name, "_", k += 1); end; push!(used, n); n)
    taken, yes, rounds, last_round, origin, round, now =
        map(new, ("taken", "yes", "rounds", "last_round", "first_position", "round", "now"))
    none_taken, rounds_of, last_of, in_round = _round_callees()
    assigned = Set{Symbol}()
    foreach(t -> Procedures.assigned_in(t, assigned), s.body)
    takes = Procedures.Step[Procedures.Literal(yes, true),
        Procedures.ReplaceSlice(taken, taken, s.index, yes; dimension = 1, origin = read.origin)]
    Procedures.Step[
        Procedures.Call(taken, none_taken, read.array),
        Procedures.Repeat(s.count, _way_to(s.body, touching, takes, assigned); s.index, s.first, independent = true, s.at_least_once),
        Procedures.Call(rounds, rounds_of, (read.array, taken)),
        Procedures.Call(last_round, last_of, rounds),
        Procedures.Literal(origin, read.origin),
        Procedures.Repeat(last_round, [Procedures.Repeat(s.count, [
            Procedures.Call(now, in_round, (rounds, s.index, origin, round)),
            Procedures.If(now, body)]; s.index, s.first, independent = true)]; index = round)]
end

# `block` with its loops in rounds, also those inside others. `ordered` collects
# the loops that stay in order, with the reasons.
function _together(p, block, facts, used, ordered)
    out = Procedures.Step[]
    for (s, f) in zip(block, facts)
        position = nothing
        if s isa Procedures.Repeat && !s.independent
            position = try
                _pass_position(p, s, f)
            catch e
                e isa _InOrder || rethrow()
                push!(ordered, Procedures._step_label(s) => e.reason)
                nothing
            end
        elseif s isa Procedures.While
            push!(ordered, Procedures._step_label(s) => "its number of passes is not known before it")
        end
        inner = [_together(p, b, g, used, ordered) for (b, g) in zip(Procedures.blocks(s), f.inner)]
        if position === nothing
            push!(out, Procedures.with_blocks(s, inner...))
        elseif first(position) === nothing
            push!(out, Procedures.Repeat(s.count, only(inner); s.index, s.first, independent = true, s.at_least_once))
        else
            append!(out, _in_rounds(s, only(inner), position..., used))
        end
    end
    out
end

function Procedures.run_together(p::Procedures.Procedure)
    Procedures._has_storage(p.body) && throw(Procedures.ProcedureError("procedure `", p.name,
        "` already says where storage is reused: call `run_together` before `update_in_place`"))
    ordered = Pair{String,String}[]
    Procedures.with_body(p, _together(p, p.body, Procedures.liveness(p), Set{Symbol}(v.name for v in p.variables), ordered))
end
function Procedures.loops_in_order(p::Procedures.Procedure)
    ordered = Pair{String,String}[]
    _together(p, p.body, Procedures.liveness(p), Set{Symbol}(v.name for v in p.variables), ordered)
    ordered
end
