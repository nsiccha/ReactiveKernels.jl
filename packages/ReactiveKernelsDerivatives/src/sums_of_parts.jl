# `sum(g, p)` where the gradient flows through what `sum` runs over, and that is no array: a tuple
# whose parts are known, a `zip` or an `enumerate`. Julia adds the terms from the left.

"The type in which Julia's `sum` adds terms of the type `T`: `Int` for `Bool` and `Int8`. `nothing` for no number of Julia's."
function added_as(T)
    S = isconcretetype(T) && T <: Number ? Core.Compiler.return_type(Tuple{typeof(Base.add_sum),T,T}) : Any
    S <: Union{Base.IEEEFloat,Base.BitInteger} && isconcretetype(S) ? S : nothing
end
function as_added!(b::Builder, term)
    T = atom_type(b, term)
    S = added_as(T)
    S === nothing || S === T ? term : write!(b, convert, type_name(S), term)
end
add_term!(b::Builder, x, y) = apply!(b, +, GlobalRef(Base, :+), Any[x, y], false)

"`g(p[1]) + g(p[2])` for `sum(g, p)`, with a tuple, a pair or a named tuple `p`. `g(p[1])` may be an array."
function sum_over_parts!(b::Builder, g, gref, p::Parts)
    terms = Any[apply!(b, g, gref, Any[a], false) for a in p.atoms]
    foldl((x, y) -> add_term!(b, x, y), terms[2:end]; init = first_added!(b, terms[1]))
end

"What the head `x` of a call names in `s`: a global, or a function as lowered code has it. `nothing` for a name of the scope's own."
named_function(s::Scope, x) = x isa Union{Function,Type} ? x : x isa GlobalRef ? (isdefined(x.mod, x.name) ? getglobal(x.mod, x.name) : nothing) :
    x isa Symbol && !haskey(s.names, x) && isdefined(s.mod, x) ? getglobal(s.mod, x) : nothing

"`zip` or `enumerate` if the expression `x` is a call of it with positional arguments, else `nothing`."
function in_step(s::Scope, x)
    Meta.isexpr(x, :call) && length(x.args) > 1 && !any(a -> Meta.isexpr(a, (:..., :kw, :parameters)), x.args) || return nothing
    f = named_function(s, x.args[1])
    f === zip || f === enumerate && length(x.args) == 2 ? f : nothing
end
"What the call `x` of `zip` or `enumerate` runs over in the end."
run_over(s::Scope, x) = in_step(s, x) === nothing ? Any[x] : reduce(vcat, (run_over(s, a) for a in x.args[2:end]))
"Names for what one step of `x` gives, as the variable of a `for` has them."
function names_in_a_step(b::Builder, s::Scope, x)
    f = in_step(s, x)
    f === nothing && return fresh!(b, :entry)
    inside = Any[names_in_a_step(b, s, a) for a in x.args[2:end]]
    Expr(:tuple, (f === enumerate ? Any[fresh!(b, :k); inside] : inside)...)
end

# Julia's `sum` has no value for a `zip` without a step.
@inline at_least_one(n::Int) = n > 0 ? n : throw(ArgumentError("reducing over an empty collection is not allowed"))

"""
`sum(g, zip(x, y))`, also of an `enumerate`, as the loop that Julia runs: `total += g((x[k], y[k]))`.
`nothing` where the gradient does not flow through what it runs over.
"""
function sum_over_steps!(b::Builder, s::Scope, g, gref, x)
    in_step(s, x) === nothing && return nothing
    # This is lowered twice, to see whether the gradient flows through it and for the loop.
    any(sets_or_writes, run_over(s, x)) && refuse("`", x, "`, which sets or writes what the `sum` runs over; do that on a line of its own")
    before = mark(b)
    flows = any(a -> is_active(b, lower!(b, s, a)), run_over(s, x))
    take_back!(b, before)
    flows || return nothing
    region_of!(b, [:total]) do inner
        inner.apart = true
        total_of_steps!(inner, s, g, gref, x)
    end
end
function total_of_steps!(b::Builder, s::Scope, g, gref, x)
    variable = names_in_a_step(b, s, x)
    passes, bind!, each_way = each_pass!(b, s, variable, x)
    G = Core.Typeof(g)
    for T in each_way, (f, types) in ((sum, Any[G, T]), (mapreduce, Any[G, typeof(Base.add_sum), T]), (mapfoldl, Any[G, typeof(Base.add_sum), T]))
        runs_an_own_method(b, f, types) && refuse("`sum` of a `", nameof(in_step(s, x)), "` runs a method of yours for `", nameof(f), "`, which the gradient does not take")
    end
    foreach(T -> refuse_an_own_way(b, sum, G, Any[T]), each_way)
    S = g isa Union{Function,Type} ? added_as(Core.Compiler.return_type(Tuple{G,mapreduce(eltype, typejoin, each_way)})) : nothing
    S === nothing && refuse("a `sum` over a `", nameof(in_step(s, x)), "` whose terms are no numbers of one type of Julia's")
    # From `-0.0`, which leaves the sign of a first `-0.0`.
    only(loop!(b, write!(b, at_least_one, passes; base = :n), [:total], Any[-zero(S)]) do inner, position, inside
        scope = copy(s)
        bind!(inner, scope, position)
        term = apply!(inner, g, gref, Any[lower!(inner, scope, variable)], false)
        Any[add_term!(inner, only(inside), as_added!(inner, term))]
    end)
end
