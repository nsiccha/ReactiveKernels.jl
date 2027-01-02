# A call that the reverse needs twice is written once. The table is filled from
# the steps written so far, whoever wrote them, when a call is looked up.

"""
    pure(step) -> Bool

Whether `step` gives the same value whenever it runs with the same operands,
writes into no array that another step can read, and reads none that is written
later. A kind of step says so with a method of its own. Behind any other step
nothing written before it is found again.
"""
pure(step) = false

# Recognizing a function must not run the author's ==, isequal or hash.
is_one_of(f, choices::Tuple) = any(g -> f === g, choices)
function identity_table(fs)
    table = Base.IdSet{Any}(fs)
    # These names mean loops of this package here, which no kernel calls.
    for f in (any, all, findall)
        f in table && error("a table of functions names `", f, "` of this package. Write `Base.", f, "`.")
    end
    table
end

struct Same
    value::Any
end
Base.:(==)(a::Same, b::Same) = a.value === b.value
Base.hash(a::Same, h::UInt) = hash(objectid(a.value), h)

# What tells one call from another. `1`, `1.0` and `true` are equal and give
# results of different types, and `-0.0` is not `0.0`. What can change is equal
# only to itself.
call_key(f, args, dotted::Bool) = Any[Same(f), dotted, map(atom_key, args)...]
atom_key(a) = Same(a)
atom_key(a::GlobalRef) = (GlobalRef, a.mod, a.name)
atom_key(a::QuoteNode) = (QuoteNode, atom_key(a.value))

"The steps of one block that can be found again: its first `seen`, up to `last`, are in `names`."
mutable struct Calls
    const names::Dict{Vector{Any},Symbol}
    seen::Int
    last::Any
end
Calls() = Calls(Dict{Vector{Any},Symbol}(), 0, nothing)

"Whether a call that equals the step `s` may take the value of `s`."
found_again(s) = false

# A name can be entered before its step is written, so whoever takes steps back says so.
function forget!(calls::Calls)
    empty!(calls.names)
    calls.seen = 0
    nothing
end
# Steps that were moved or replaced: the last step seen is then not in its place.
function forget_what_is_gone!(calls::Calls, steps)
    calls.seen == 0 || calls.seen <= length(steps) && steps[calls.seen] === calls.last || forget!(calls)
end

# What the author's own calls are merged for: reads and arithmetic.
const ALWAYS_THE_SAME = identity_table(Any[getindex, firstindex, lastindex, length, (:), +, -, *, /, ^, inv, abs, abs2,
    sqrt, exp, log, log1p, expm1, <, <=, >, >=, ==, !=, !, &, |, ifelse, sum, dot, transpose, adjoint])

"The name of a call that is written already in the same block, or `nothing`."
function written_already(calls::Calls, steps::Vector{Any}, f, args, dotted::Bool)
    forget_what_is_gone!(calls, steps)
    for s in @view steps[calls.seen+1:end]
        pure(s) || empty!(calls.names)
        found_again(s) && get!(calls.names, call_key(s.f, s.args, s.dotted), s.name)
    end
    calls.seen = length(steps)
    calls.last = isempty(steps) ? nothing : last(steps)
    get(calls.names, call_key(f, args, dotted), nothing)
end
