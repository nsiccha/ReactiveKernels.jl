# A function that stands in the call itself: `sum(x -> x^2 * w[1], q)`, or behind a `do`. Its body
# is read with the names of the code around it, as Julia's closure has them when the call runs it.
# The call runs it at once and keeps nothing of it.

"""
A function written in place, of one argument, in the scope `scope`. `type` is what is written behind `::`, or `Any`. `needed` has the
names that its values were found to read.
"""
struct InPlace
    argument::Symbol
    type::Any
    body::Any
    scope::Scope
    needed::Set{Symbol}
end
const IN_PLACE = "a function written in place"

"`f(xs...) do x ... end` as the call that Julia makes of it, with the function in front of `xs`."
function without_do(ex::Expr)
    call, g = ex.args
    Meta.isexpr(call, :call) || refuse("`", ex, "` (do)")
    front = Meta.isexpr(get(call.args, 2, nothing), :parameters) ? 2 : 1
    Expr(:call, call.args[1:front]..., g, call.args[front+1:end]...)
end

function function_in_place(b::Builder, s::Scope, ex::Expr)
    left, body = ex.args
    given = Meta.isexpr(left, :tuple) ? left.args : Any[left]
    x = length(given) == 1 ? only(given) : nothing
    name, type = Meta.isexpr(x, :(::), 2) ? (x.args[1], type_in(b, s, x.args[2])) : (x, Any)
    name isa Symbol && type isa Type || refuse(IN_PLACE, " that takes `", left, "`; it is read where it takes one name")
    has_loop(body) && refuse(IN_PLACE, " that has a loop or writes into an array")
    # Without a `local`, Julia sets the variable of the code around it, also one that gets its first value further on.
    own = push!(local_names!(Set{Symbol}(), body), name)
    outside = union!(sets_somewhere!(Set{Symbol}(), s.body), keys(s.names))
    for n in assigned_names!(Symbol[], body)
        n in own || !(n in outside) || refuse(IN_PLACE, " that sets `", n, "` of the code around it")
    end
    InPlace(name, type, body, s, Set{Symbol}())
end
"The names that `x` sets anywhere, those of a `let` or a loop in it too, but not what a function written there sets."
sets_somewhere!(names, x) = names
function sets_somewhere!(names, x::Expr)
    x.head in (:->, :function, :quote, :inert) && return names
    (x.head === :(=) || x.head === :local || updates(x.head) !== nothing) && foreach(a -> union!(names, names_bound(a)), x.head === :local ? x.args : x.args[1:1])
    foreach(a -> sets_somewhere!(names, a), x.args)
    names
end

"The value of `g` for the argument `x`, as steps of `b`."
function value_in_place!(b::Builder, g::InPlace, x)
    T = atom_type(b, x)
    T <: g.type || refuse("it takes a ", g.type, " and gets a ", T)
    names = copy(g.scope.names)
    names[g.argument] = x
    # Else a step from before would be found again, and it would not show below that this body has it too.
    find_none_from_before!(b.calls, b.steps)
    before = length(b.steps)
    value = lower!(b, Scope(names, g.scope.mod, g.body, Symbol[], copy(g.scope.hidden)), g.body)
    steps, results = b.steps[before+1:end], Any[whole(a) for a in leaves(value) if a isa Union{Symbol,Each,Column}]
    loses_an_error(b, steps, results) && refuse("it works out something that can throw and that nobody reads")
    read = Dict{Symbol,Int}()
    foreach(a -> count_names!(read, a), Any[results; live(Block(steps, results))])
    union!(g.needed, keys(read))
    value
end
"From here on no call is found again among `steps`. After `forget!` they would all be entered once more."
function find_none_from_before!(calls::Calls, steps)
    empty!(calls.names)
    calls.seen = length(steps)
    calls.last = isempty(steps) ? nothing : last(steps)
    nothing
end
"Refused where `g` names a value of the code around it and never needs it: the step that gives it may be dropped, with the error it throws."
function refuse_unneeded(b::Builder, g::InPlace)
    for n in unique(named_within!(Symbol[], g.body))
        n !== g.argument && haskey(g.scope.names, n) && !(g.scope.names[n] isa Unreadable) || continue
        given = Symbol[whole(a) for a in pieces(g.scope.names[n]) if a isa Union{Symbol,Each,Column}]
        filter!(a -> !haskey(b.bindings, a), given)
        isempty(given) || any(in(g.needed), given) || refuse("it names `", n, "` and does not need it. Julia works `", n, "` out all the same, which can throw")
    end
end
"Whether one of `steps` can throw and is dropped, as `results` do not need it. Julia runs it, and throws."
function loses_an_error(b::Builder, steps, results)
    kept = Dict{Symbol,Any}(n => s for s in live(Block(steps, results)) for n in results_of(s))
    any(steps) do s
        # What is noted beside another step runs nothing of its own.
        s isa KnownStep && return false
        k = findfirst(n -> haskey(kept, n), results_of(s))
        k === nothing && return can_throw(b, s)
        s isa Choice || return false
        now = kept[results_of(s)[k]]
        loses_an_error(b, s.yes.steps, now.yes.results) || loses_an_error(b, s.no.steps, now.no.results)
    end
end
"""
What the names in the body of `g` stand for in the code around it, each value once. Refused where the gradient flows through
none of them and not through `x` either: on a line of its own such a call stays the one that the author wrote.
"""
function captured(b::Builder, g::InPlace, x)
    found, s = Any[], g.scope
    for n in unique(named_within!(Symbol[], g.body))
        n === g.argument && continue
        a = haskey(s.names, n) ? s.names[n] : isdefined(s.mod, n) ? GlobalRef(s.mod, n) : continue
        a isa Unreadable || append!(found, pieces(a))
    end
    is_active(b, x) || any(a -> is_active(b, a), found) || refuse("no gradient flows through it; put it on a line of its own")
    unique(found)
end

"""
    entries_in_place!(builder, g, x) -> the name of an array

`g` of each entry of `x`. Steps over all entries where that can be, as for a function with a name. A number of the code
around it that the gradient flows through is one of their operands: a branch hands slopes back to its operands alone.
Where `g` reads an array, one loop over the entries.
"""
function entries_in_place!(b::Builder, g::InPlace, x)
    from_around = captured(b, g, x)
    b.as_a_loop = nothing
    any(a -> is_array(atom_type(b, a)), from_around) && return each_in_a_loop!(b, g, x)
    before = mark(b)
    args = Any[x; filter(a -> is_active(b, a), from_around)]
    entries = Type[eltype(atom_type(b, x)); Type[atom_type(b, a) for a in args[2:end]]]
    try
        each_entry!((cell, operands) -> value_in_place!(cell, g, first(operands)), b, Symbol("->"), args, entries)
    catch e
        e isa GradientError && e.try_a_loop || rethrow()
        take_back!(b, before)
        empty!(g.needed)
        try
            each_in_a_loop!(b, g, x)
        catch second
            second isa GradientError || rethrow()
            throw(e)
        end
    end
end
"""
The same as one loop that fills an array. It is made with `fill`: Julia adds up the entries of an array in pairs, and of one made
with `zeros` `sum_in_the_loop!` would make a running total.
"""
function each_in_a_loop!(b::Builder, g::InPlace, x)
    b.apart && refuse("it reads an array, inside a loop or a statement that writes")
    b.in_an_arm && refuse("it reads an array, in a branch")
    x isa Symbol && b.types[x] <: AbstractVector || refuse("it reads an array, for the entries of a ", atom_type(b, x))
    name = region_of!(b, Any[:v]) do inner
        inner.apart = inner.in_cells = true
        passes, entry = each_entry!(inner, x)
        array = Ref{Any}(nothing)
        loop!(inner, passes, Symbol[], Any[]) do body, k, _
            filled = Symbol[]
            body.definitions[k] = AnyOrder(Symbol[x], filled)
            value = value_in_place!(body, g, entry(body, k, :entry))
            T = atom_type(body, value)
            T <: AbstractFloat && isconcretetype(T) || refuse("it gives a ", T)
            refuse_own_entries(b, Vector{T}, "for what " * IN_PLACE * " gives")
            array[] = write_instead!(inner, fill, zero(T), passes)
            push!(filled, array[])
            store!(body, array[], value, Any[k])
            Any[]
        end
        array[]
    end
    shaped_like!(b, name, x)
end

"""
The call of `head` with `args`, of which one is a function written in place. Julia makes a type of its own for each such
function, which no method of the author's can name. One for any `Function` can run, so these are asked about, as `own_way`
has it, with `identity` in its place.
"""
function call_in_place!(b::Builder, s::Scope, head, args, keywords, dotted::Bool; summed::Bool = false)
    here = string("the call of `", head, "` with ", IN_PLACE)
    G = typeof(identity)
    ex = first(args)
    !dotted && isempty(keywords) && length(args) == 2 && Meta.isexpr(ex, :->) && !Meta.isexpr(args[2], :->) || refuse(here)
    # The result of a branch, as in `f = ok ? sum : error()`, is no function that `callee` knows, whatever its type is.
    f, ref = callee(b, s, head)
    any(g -> f === g, (sum, maximum, minimum, map, ntuple)) || refuse(here)
    ref isa GlobalRef && !isconst(ref.mod, ref.name) && refuse(here, ", where `", head, "` is a global variable and no constant")
    in_step(s, args[2]) === nothing || refuse(here, " over a `", nameof(in_step(s, args[2])), "`")
    try
        # Julia works out each part, also one that nobody reads. The gradient would drop that part, with the error it throws.
        f === ntuple && !summed && refuse("it is taken inside `sum(...)` alone, which reads each part")
        f === ntuple && return ntuple_in_place!(b, s, ex, args[2], G)
        b.in_cells && refuse("it stands in the cell of a plate")
        x = named_array!(b, lower!(b, s, args[2]))
        T = atom_type(b, x)
        # Over an array without an index of its own Julia adds from the left, and in pairs over the plain array that the entries are here.
        x isa Symbol && T <: AbstractArray{<:Number} && isconcretetype(eltype(T)) && IndexStyle(T) === IndexLinear() || refuse("it runs over a ", T)
        runs_an_own_method(b, f, Any[G, T]) && refuse("`", nameof(f), "` runs a method of yours here, which the gradient does not take")
        refuse_an_own_way(b, f, G, Any[T])
        f === map || refuse_an_own_fold(b, f, G, x)
        g = function_in_place(b, s, ex)
        entries = entries_in_place!(b, g, x)
        refuse_unneeded(b, g)
        E = atom_type(b, entries)
        is_array(E) && eltype(E) <: Number && isconcretetype(eltype(E)) && ndims(E) == ndims(T) || refuse("its values are a ", E)
        if f === map
            # `similar` says which array Julia fills, such as an `SVector` for one.
            R = Base.promote_op(map, G, T)
            R <: Array && E <: Array || refuse("`map` gives a ", R, " here")
            # Of `x -> x` too it is an array of its own.
            return entries === x ? over_entries!(b, identity, x) : entries
        end
        total = write_instead!(b, f, entries)
        f === sum || return total
        # A loop has read each entry of `x`, so that `x` is an array already.
        some = get(b.definitions, entries, nothing) isa Region ? x : entries
        return once_it_has_entries!(b, some, total)
    catch e
        e isa GradientError || rethrow()
        refuse_inside(e, here, ": ")
    end
end
"`ntuple(g, n)` for an `n` that stands in the text, as `3` or `Val(3)`. How many parts it has is known, and each is a value of its own."
function ntuple_in_place!(b::Builder, s::Scope, ex, count, G)
    n = Meta.isexpr(count, :call, 2) && named_constant(s, count.args[1]) === Val ? count.args[2] : count
    n isa Int && n > 0 || refuse("`ntuple` with `", count, "` parts; it is taken for a number that stands there")
    N = n === count ? Int : Val{n}
    runs_an_own_method(b, ntuple, Any[G, N]) && refuse("`ntuple` runs a method of yours here, which the gradient does not take")
    refuse_an_own_way(b, ntuple, G, Any[N])
    g = function_in_place(b, s, ex)
    captured(b, g, n)
    values = Any[value_in_place!(b, g, k) for k in 1:n]
    refuse_unneeded(b, g)
    Parts(values)
end
"The call of `ntuple` with a function written in place that `x` is, without its `do`, or `nothing`."
function tuple_in_place(s::Scope, x)
    call = Meta.isexpr(x, :do, 2) && Meta.isexpr(x.args[1], :call) ? without_do(x) : x
    Meta.isexpr(call, :call) && named_constant(s, call.args[1]) === ntuple && any(a -> Meta.isexpr(a, :->), call.args) ? call : nothing
end
"`sum(ntuple(g, n))`, which reads each part."
function sum_of_tuple!(b::Builder, s::Scope, head, call)
    args, keywords, _ = by_keyword(call.args[1], call.args[2:end])
    parts = call_in_place!(b, s, call.args[1], args, keywords, false; summed = true)
    f, ref = callee(b, s, head)
    apply!(b, f, ref, Any[parts], false)
end
