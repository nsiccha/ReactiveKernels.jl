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

# What tells one call from another. `1`, `1.0` and `true` are equal and give
# results of different types, and `-0.0` is not `0.0`.
call_key(f, args, dotted::Bool) = Any[f, dotted, map(atom_key, args)...]
atom_key(a) = (typeof(a), a)
atom_key(a::GlobalRef) = (GlobalRef, a.mod, a.name)
atom_key(a::QuoteNode) = (QuoteNode, a.value)

"The steps of one block that can be found again: `seen` of its steps are in `names`."
mutable struct Calls
    const names::Dict{Vector{Any},Symbol}
    seen::Int
end
Calls() = Calls(Dict{Vector{Any},Symbol}(), 0)

"Whether a call that equals the step `s` may take the value of `s`."
found_again(s) = false

# Steps have been taken back, so what is there is looked up anew.
forget!(calls::Calls) = (empty!(calls.names); calls.seen = 0; nothing)

# What the author's own calls are merged for: reads and arithmetic.
const ALWAYS_THE_SAME = Set{Any}(Any[getindex, firstindex, lastindex, length, (:), +, -, *, /, ^, inv, abs, abs2,
    sqrt, exp, log, log1p, expm1, <, <=, >, >=, ==, !=, !, &, |, ifelse, sum, dot, transpose, adjoint])

"The name of a call that is written already in the same block, or `nothing`."
function written_already(calls::Calls, steps::Vector{Any}, f, args, dotted::Bool)
    for s in @view steps[calls.seen+1:end]
        pure(s) || empty!(calls.names)
        found_again(s) && get!(calls.names, call_key(s.f, s.args, s.dotted), s.name)
    end
    calls.seen = length(steps)
    get(calls.names, call_key(f, args, dotted), nothing)
end
