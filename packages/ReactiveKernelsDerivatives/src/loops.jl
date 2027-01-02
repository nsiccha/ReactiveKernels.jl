# Statements with loops. Such a statement becomes one `Region`: steps that run in
# order, may write into arrays the statement makes itself, and repeat. The number
# of passes is data; a body is written once, whatever that number is.

"One entry of an array that the region has made: `array[index...] = value`, or `+=`."
struct Store
    array::Symbol
    value::Any
    index::Vector{Any}
    adds::Bool
end

"""
`array .+= value`, entry by entry, for an array that the region has made. With an
`index` such as a vector of positions it is added to the entries that this reads.
"""
struct StoreAll
    array::Symbol
    value::Any
    index::Vector{Any}
end
StoreAll(array, value) = StoreAll(array, value, Any[])

"""
    Loop

`passes` times the steps of `body`, with `position` counting from 1. `carried` are names whose value goes from one pass to
the next: they start as `seeds`, `body.results` are their next values, and
`finals` name what they hold after the last pass. `kept` are pairs of an array
and a number of the body: each pass writes the number to its position. A loop that
runs from the last pass to the first has a `counter` of its own.
"""
struct Loop
    position::Symbol
    passes::Any
    carried::Vector{Symbol}
    seeds::Vector{Any}
    finals::Vector{Symbol}
    body::Block
    kept::Vector{Tuple{Symbol,Symbol}}
    counter::Union{Symbol,Nothing}
end

"One statement whose steps run in order. `names` take its results."
mutable struct Region
    names::Vector{Symbol}
    steps::Vector{Any}
    results::Vector{Any}
end
# A write is not `pure`: what was read before it is read again after it.
pure(s::Loop) = isempty(stored_arrays((s,)))
pure(::Region) = true
results_of(::Union{Store,StoreAll}) = ()
results_of(s::Loop) = (s.finals..., (array for (array, _) in s.kept)...)
results_of(s::Region) = s.names

function count_names!(uses, s::Union{Store,StoreAll})
    count_names!(uses, s.array)
    count_names!(uses, s.value)
    foreach(a -> count_names!(uses, a), s.index)
end
function count_names!(uses, s::Loop)
    count_names!(uses, s.passes)
    foreach(a -> count_names!(uses, a), s.seeds)
    foreach(a -> count_names!(uses, a), s.body.results)
    foreach(a -> count_names!(uses, a), s.body.steps)
    foreach(((_, a),) -> count_names!(uses, a), s.kept)
end
function count_names!(uses, s::Region)
    foreach(a -> count_names!(uses, a), s.results)
    foreach(a -> count_names!(uses, a), s.steps)
end

"The names that `steps` read, those of their own values included."
function names_read(steps)
    uses = Dict{Symbol,Int}()
    foreach(s -> count_names!(uses, s), steps)
    Set{Symbol}(keys(uses))
end

"Call `f` on each step, also on those inside loops and branches."
function each_step(f, steps)
    for s in steps
        f(s)
        s isa Loop && each_step(f, s.body.steps)
        s isa Region && each_step(f, s.steps)
        s isa Choice && (each_step(f, s.yes.steps); each_step(f, s.no.steps))
    end
end
function stored_arrays(steps)
    stored = Set{Symbol}()
    each_step(s -> s isa Union{Store,StoreAll} && push!(stored, s.array), steps)
    stored
end

"What a step gives to those after it: its results, and the arrays it writes into."
changes(s) = union!(stored_arrays((s,)), results_of(s))
"The names that a step reads and does not make itself."
names_from_outside(s) = names_read((s,))
names_from_outside(s::Region) = names_from_outside(s.steps, s.results)
names_from_outside(s::Choice) =
    union!(names_read((Written(:_, s.condition, false),)), (names_from_outside(written_steps(a), a.results) for a in (s.yes, s.no))...)
function names_from_outside(s::Loop)
    inside = names_from_outside(s.body.steps, Any[s.body.results; Any[a for (_, a) in s.kept]])
    setdiff!(inside, s.carried, (s.position,))
    union!(inside, Symbol[a for a in (s.passes, s.seeds...) if a isa Symbol])
end
function names_from_outside(steps, results)
    read = Set{Symbol}(a for a in results if a isa Symbol)
    foreach(s -> union!(read, names_from_outside(s)), steps)
    setdiff!(read, names_made(steps))
end
function names_made(steps)
    made = Set{Symbol}()
    for s in steps, n in results_of(s)
        push!(made, n)
    end
    made
end

# --- from the author's source ------------------------------------------------------

is_entry(x) = Meta.isexpr(x, :ref) || Meta.isexpr(x, :(::), 2) && is_entry(x.args[1])

"Whether a statement repeats or writes into an array, so that it has to be a `Region`."
has_loop(x) = false
function has_loop(x::Expr)
    x.head in (:quote, :inert, :->, :function) && return false
    x.head in (:for, :while) && return true
    (x.head === :(=) || updates(x.head) !== nothing) && is_entry(x.args[1]) && return true
    is_filled(x) && return true
    any(has_loop, x.args)
end

"The statement `source` as one region of `b`, with a name for each of its results."
function region!(b::Builder, s::Scope, source, bases)
    region_of!(b, bases) do inner
        inner.apart = true
        lower!(inner, s, source)
    end
end

# What an arm of a branch may do so far: compute.
function only_computes(steps)
    isempty(stored_arrays(steps)) || refuse("a write into an array inside a branch")
    # `finish!` relies on this too: the way back through a branch works on copies.
    any(a -> a isa Loop, steps) && refuse("a loop inside a branch")
end

"What `fill` writes into a builder of its own, as one region of `b`."
function region_of!(fill, b::Builder, bases)
    # Regions in the loop over a plate's cells are not covered by tests against Enzyme yet.
    b.apart && b.in_cells && refuse("a loop in the cell of a plate")
    inner = nested(b)
    value = fill(inner)
    never(b, value) && refuse("a statement with a loop or a write that always throws")
    results = Any[sized!(inner, a, inner.sizes) for a in leaves(value)]
    length(bases) == length(results) || (bases = leaf_names(bases, value))
    names = Symbol[]
    for (base, a) in zip(bases, results)
        name = fresh!(b, base)
        b.types[name] = atom_type(b, a)
        keep_maker!(b, name, a)
        is_active(b, a) && push!(b.active, name)
        push!(names, name)
    end
    keep_sizes!(b, inner)
    push!(b.steps, Region(names, inner.steps, results))
    made_by!(b, last(b.steps))
    with_leaves(value, names)
end

# Leaving a loop early makes the number of passes depend on values.
refuse_jumps(x) = nothing
function refuse_jumps(x::Expr)
    x.head in (:break, :continue, :return) && refuse("a loop with `", x.head,
        "`: how many passes run has to be known before the loop starts")
    x.head in (:->, :function, :quote) || foreach(refuse_jumps, x.args)
end

# The names `x` assigns in the scope it stands in.
assigned_names!(names, x) = names
function assigned_names!(names, x::Expr)
    x.head in (:->, :function, :quote, :generator, :comprehension) && return names
    if x.head === :(=) || updates(x.head) !== nothing || is_filled(x)
        for target in targets(x.args[1])
            name = bound_name(target)
            name === nothing || name in names || push!(names, name)
        end
    elseif x.head === :let || x.head === :for
        # What its head binds or its body declares `local` is its own. What a part of the head computes runs before that
        # part binds its name: in `for k in (k += 1; 1:k)` the first `k` is the one outside.
        own = Set{Symbol}()
        outside!(part) = foreach(n -> n in own || n in names || push!(names, n), assigned_names!(Symbol[], part))
        for a in (Meta.isexpr(x.args[1], :block) ? x.args[1].args : Any[x.args[1]])
            Meta.isexpr(a, :(=), 2) && !Meta.isexpr(a.args[1], (:call, :where)) && outside!(a.args[2])
            x.head === :for ? variables!(own, Meta.isexpr(a, :(=), 2) ? a.args[1] : nothing) : union!(own, names_bound(a))
        end
        local_names!(own, x.args[2])
        outside!(x.args[2])
        return names
    end
    # `(a = 1, b = 2)` names two entries and sets no name.
    foreach(a -> assigned_names!(names, x.head === :tuple && Meta.isexpr(a, :(=), 2) ? a.args[2] : a), x.args)
    names
end
sets_or_writes(x) = !isempty(assigned_names!(Symbol[], x)) || !isempty(written_names!(Set{Symbol}(), x))
variables!(names, x) = names
variables!(names, x::Symbol) = push!(names, x)
variables!(names, x::Expr) = (foreach(a -> variables!(names, a), x.args); names)

# What a second attempt at a loop's body must not find of the first.
tables(b::Builder) = (b.types, b.active, b.definitions, b.own, b.used, b.parent, b.axes, b.bindings, b.held.makers, b.held.types, b.held.asked)
snapshot(b::Builder) = (map(copy, tables(b)), length(b.steps))
function restore!(b::Builder, (saved, steps))
    for (now, before) in zip(tables(b), saved)
        empty!(now)
        now isa Dict ? merge!(now, before) : union!(now, before)
    end
    resize!(b.steps, steps)
    # The names are given back too, so what was entered could mean another value by now.
    forget!(b.calls)
end

# Returns the check of its passes, as `lower_statement!` does: one value for all of
# them, which has none before the first.
function lower_loop!(b::Builder, s::Scope, ex::Expr)
    ex.head === :while && refuse("a `while` loop: how many passes run has to be known before the loop starts")
    ex.head === :for || refuse("a loop (`", ex.head, "`)")
    spec, body = ex.args
    if Meta.isexpr(spec, :block)
        # `for i in a, j in b` is a loop over `j` in a loop over `i`, but each of its passes
        # finds the `i` that `a` gives, whatever the pass before has set it to.
        specs = filter(a -> !(a isa LineNumberNode), spec.args)
        outer = setdiff!(foldl(variables!, (a.args[1] for a in specs[1:end-1]); init = Set{Symbol}()), (:_,))
        reset = filter(in(outer), assigned_names!(Symbol[], body))
        isempty(reset) || (body = Expr(:let, Expr(:block, (Expr(:(=), n, n) for n in reset)...), body))
        return lower_loop!(b, s, foldr((a, inner) -> Expr(:for, a, inner), specs; init = body))
    end
    refuse_jumps(body)
    own = local_names!(Set{Symbol}(), body)
    variables!(own, spec.args[1])
    any(in(keys(declared_types(body, own))), variables!(Set{Symbol}(), spec.args[1])) && refuse("a type declared for the variable of a loop")
    # Before the first pass: what this sets, the loop starts with.
    read = Any[]
    passes, bind! = each_pass!(b, s, spec.args[1], spec.args[2], read)
    carried = filter(n -> haskey(s.names, n) && !(n in own), assigned_names!(Symbol[], body))
    seeds = Any[s.names[n] for n in carried]
    for (n, a) in zip(carried, seeds)
        # It has no value before the loop, so none after a loop without a pass.
        a isa Unreadable && refuse("`", n, "` ", a.why)
    end
    filled = intersect(carried, filled_names!(Set{Symbol}(), body))
    # `x .= …` gives `x` another vector here, and the loop would go on with the entries of the old one. In front of
    # `not_shared`: a loop over a view of `x` is refused there too, and this one says what to do.
    for n in filled, each in read
        isdisjoint(memory(b, s.names[n]), memory(b, each)) ||
            refuse("a loop over the entries of `", n, "` that writes into all of `", n, "`; let it run over `eachindex(", n, ")` or over a copy")
    end
    foreach(n -> not_shared(b, s, n, s.names[n]), filled)
    # Each part of a carried tuple is carried on its own.
    whole = Parts(seeds)
    # Each carried vector has a column of its own in a pass, also where another value has the same
    # vector: since before the loop, or since the last pass. No write into one of these is taken.
    beside = Any[(a for (n, a) in s.names if !(n in carried))..., s.hidden...]
    shared = Set{Int}(not_alone(b, leaves(whole), beside))::Set{Int}
    bases = one_list(((n, a),) -> leaf_names(n, a), zip(carried, seeds))
    overwritten = Set{Symbol}()
    finals = loop!(b, passes, Any[bases..., :check], Any[leaves(whole)..., nothing]) do inner, position, inside
        local scope, check, next
        start = snapshot(inner)
        while true
            scope = copy(s)
            foreach((n, a) -> scope.names[n] = a, carried, with_leaves(whole, inside[1:end-1]).atoms)
            foreach(n -> scope.names[n] = NOT_SET, own)
            declare_own!(scope, own, body)
            foreach(j -> shared!(inner, inside[j]), shared)
            # A later pass finds in an array what an earlier one wrote.
            foreach(a -> out_of_date!(inner, a), overwritten)
            bind!(inner, scope, position)
            check = lower_statement!(inner, scope, body)
            for n in carried
                scope.names[n] isa Unreadable && refuse("`", n, "` ", scope.names[n].why)
                same_parts(scope.names[n], s.names[n]) || refuse("a loop in which `", n, "` is a ", atom_type(b, s.names[n]),
                    " and then a ", atom_type(b, scope.names[n]))
            end
            next = leaves(Parts(Any[scope.names[n] for n in carried]))
            more = filter(a -> !(a in overwritten) && any(d -> is_read_from(d..., a), first(start)[3]), stored_arrays(inner.steps))
            now_shared = setdiff(not_alone(inner, next, beside), shared)
            isempty(more) && isempty(now_shared) && break
            union!(overwritten::Set{Symbol}, more)
            union!(shared::Set{Int}, now_shared)
            restore!(inner, start)
            empty!(inner.sizes)
        end
        Any[next..., check]
    end
    foreach(j -> shared!(b, finals[j]), shared)
    foreach((n, a) -> s.names[n] = a, carried, with_leaves(whole, finals[1:end-1]).atoms)
    last(finals)
end

# Julia adds `init` and the entries of a vector up from the first to the last, unlike `sum(x)`.
# These names stand in no source.
const SUMMED, ONE_ENTRY, SUM_SO_FAR = Symbol("all entries"), Symbol("one entry"), Symbol("sum so far")
has_sum_from(x) = x isa Expr && (Meta.isexpr(x, :call) && x.args[1] === :sum && :init in by_keyword(:sum, x.args[2:end])[2] || any(has_sum_from, x.args))
"`sum(x; init)` or `sum(f, x; init)` of the vector `x`, as a loop. `args` is `(x,)` or `(f, x)` as written."
function sum_from!(b::Builder, s::Scope, args, x, init)
    any(a -> a isa Union{Each,Column}, (x, init)) && refuse("a `sum` with `init` in the cell of a plate, which is a loop")
    # Two numbers of few bits Julia adds in a wider type.
    T, wide = atom_type(b, x), Union{AbstractFloat,Int,UInt}
    T <: Vector{<:wide} || refuse("`sum` with `init` of a ", T, "; it is taken of a `Vector` of floating-point numbers, `Int` or `UInt`")
    atom_type(b, init) <: wide || refuse("`sum` with an `init` that is a ", atom_type(b, init))
    G = length(args) == 1 ? typeof(identity) : Core.Typeof(first(callee(b, s, args[1])))
    any(((f, types),) -> runs_an_own_method(b, f, types), ((sum, length(args) == 1 ? Any[T] : Any[G, T]), (mapreduce, Any[G, typeof(Base.add_sum), T]))) &&
        refuse("`sum` with `init` runs a method of yours here, which the gradient does not take")
    refuse_an_own_way(b, sum, G, Any[T])
    inside = copy(s)
    inside.names[SUMMED], inside.names[SUM_SO_FAR] = x, init
    entry = length(args) == 1 ? ONE_ENTRY : Expr(:call, args[1], ONE_ENTRY)
    pass = Expr(:(=), SUM_SO_FAR, Expr(:call, GlobalRef(Base, :+), SUM_SO_FAR, entry))
    region!(b, inside, Expr(:block, Expr(:for, Expr(:(=), ONE_ENTRY, SUMMED), pass), SUM_SO_FAR), [SUM_SO_FAR])
end

"""
    loop!(body, builder, passes, bases, seeds) -> finals

A loop of `passes` passes. `body(inner, position, inside)` writes one pass, given
the names that the carried values have in it, and returns their next values. A
value whose type or whose gradient only shows at the end of a pass is carried as
such from the start, so the body can be written more than once.
"""
function loop!(body, b::Builder, passes, bases, seeds)
    reads_active(b, passes) && refuse("a loop whose number of passes depends on an input that the gradient is taken in")
    any(a -> is_array(atom_type(b, a)), seeds) && return loop_with_vectors!(body, b, passes, bases, seeds)
    types = Type[atom_type(b, a) for a in seeds]
    active = Bool[is_active(b, a) for a in seeds]
    saved = snapshot(b)
    arrays = Set{Symbol}()
    for _ in 1:2length(seeds)+16
        inner = nested(b)
        position = fresh!(b, :k)
        b.types[position] = Int
        inside = Symbol[fresh!(b, n) for n in bases]
        for (a, T, moves) in zip(inside, types, active)
            b.types[a] = T
            moves && push!(b.active, a)
        end
        before = copy(b.active)
        next = body(inner, position, inside)
        given, again = copy(next), false
        for (j, a) in enumerate(next)
            T = atom_type(b, a)
            if T !== types[j]
                wide = T <: Number && types[j] <: Number ? promote_type(T, types[j]) : Any
                isconcretetype(wide) || refuse("a loop in which `", bases[j], "` is a ", types[j], " and then a ", T)
                wide === types[j] ? (next[j] = write!(inner, convert, type_name(wide), a)) : (types[j] = wide; again = true)
            end
            is_active(b, next[j]) && !active[j] && (active[j] = again = true)
        end
        # Arrays from before the loop that the gradient flows through from now on.
        for a in stored_arrays(inner.steps)
            a in b.active && !(a in before) && haskey(first(first(saved)), a) && (push!(arrays, a); again = true)
        end
        if again
            restore!(b, saved)
            union!(b.active, arrays)
            continue
        end
        narrow = Dict{Symbol,Type}()
        j = changes_type(inner, narrow, inside, types, seeds, given)
        if j !== nothing
            S, T = atom_type(b, seeds[j]), atom_type(b, given[j])
            refuse("a loop in which `", bases[j], "` is a ", S, " and then a ", S === T ? types[j] : T,
                ", so that its passes compute with different types; give it one type from the start")
        end
        check_in_pass!(inner, inner.sizes)
        keep_sizes!(b, inner)
        leaves_loop!(b, inner.steps, Set{Symbol}((position, inside...)), passes)
        # What is `nothing` after every pass need not be carried.
        gone = isempty(next) || last(next) !== nothing || types[end] !== Nothing ? 0 : 1
        gone == 0 || (resize!(inside, length(next) - gone); resize!(next::Vector, length(next) - gone))
        starts = Type[atom_type(b, a) for (a, _) in zip(seeds, inside)]
        seeds = Any[start!(b, T, a) for (T, a, _) in zip(types, seeds, inside)]
        finals = Any[]
        for (n, T, moves, _) in zip(bases, types, active, inside)
            name = fresh!(b, n)
            b.types[name] = T
            moves && push!(b.active, name)
            push!(finals, name)
        end
        # In Julia they can have the type of the start, after no pass, or the one that a pass makes of it.
        for (name, n, T, S, a) in zip(finals, bases, types, starts, given)
            T <: AbstractFloat || continue
            makes_a_pass(b, passes) || S === T || may_be!(b, name, S; shown = n)
            G = get(narrow, a, atom_type(b, a))
            G === T || may_be!(b, name, G; shown = n)
        end
        push!(b.steps, Loop(position, passes, inside, seeds, Symbol[finals...], Block(inner.steps, next), Tuple{Symbol,Symbol}[], nothing))
        made_by!(b, last(b.steps))
        return gone == 0 ? finals : push!(finals, nothing)
    end
    refuse("a loop whose values have no type that stays the same")
end

"""
Whether a pass of the loop computes the same as in Julia, although each of its carried values
`inside` has one type in every pass: `types`. Before the first pass they are `seeds`, and the
pass makes `given` of them. Those of another type than their `types` are followed through the
steps of the pass, as if they had it, and stand in `narrow` after that. `nothing`, or the first
of them that a pass may differ for.

A step may make an `Int` of an `Int` again, which holds the same number up to 2^53, or 2^24 in
32 bits. Any other step has to make the same type of it: `s / 3` is a `Float64` for an `Int`,
and a `Float32` for a `Float32`. And it has to be one of `SAME_FOR_WHOLE`: a function may go by
the type, as `c === 3` does. Of the others only a 0 with fewer bits is taken, where each step
that reads it computes in the wide type in any case: `c * 1f30 * 1.0` is infinite for a
`Float32`, and a number for a `Float64`.
"""
function changes_type(b::Builder, narrow, inside, types, seeds, given)
    differs(j, a) = (T = atom_type(b, a); T !== types[j] && T !== Nothing)
    for (j, a) in enumerate(inside)
        S, T = atom_type(b, seeds[j]), atom_type(b, given[j])
        whole = types[j] <: AbstractFloat
        differs(j, seeds[j]) && (S === Int && whole || S in (Float16, Float32) && is_zero(b, seeds[j]) ? (narrow[a] = S) : return j)
        differs(j, given[j]) && (T === Int && whole && get(narrow, a, Int) === Int ? (narrow[a] = T) : return j)
    end
    isempty(narrow) && return nothing
    first_one = findfirst(a -> haskey(narrow, a), inside)
    stays_same!(b, narrow, b.steps, inside, given) && !goes_by_type(b, narrow) ? nothing : first_one
end
"""
Follow the values that may have the type in `narrow` in place of their own through the `steps`,
again and again where these hand `next` on as `carried`. What the steps make of them joins
`narrow`. `false` where a step computes with another type.
"""
function stays_same!(b::Builder, narrow, steps, carried, next)
    while true
        all(s -> step_stays_same!(b, narrow, s), steps) || return false
        before = length(narrow)
        for (a, x) in zip(carried, next)
            hands_on!(narrow, a, x) || return false
        end
        length(narrow) == before && return true
    end
end
# An `Int` is handed on. A number with fewer bits is one only at the start of a loop, and behind it. `a` has one other type at most.
hands_on!(narrow, a, x) = !haskey(narrow, x) || (eltype(narrow[x]) === Int || haskey(narrow, NOTED)) && get!(narrow, a, narrow[x]) === narrow[x]
"""
Every choice of those among `args` that have their type in `narrow`, each as such a dictionary: two loops can end
differently, so that one number is still an `Int` and the other is not. `nothing` where they are too many.
"""
function each_choice(narrow, args)
    names = Symbol[]
    for a in args, x in pieces(a)
        x isa Symbol && haskey(narrow, x) && !(x in names) && push!(names, x)
    end
    length(names) <= 6 || return nothing
    (Dict{Symbol,Type}(x => narrow[x] for (k, x) in enumerate(names) if isodd(n >> (k - 1))) for n in 1:2^length(names)-1)
end
function step_stays_same!(b::Builder, narrow, s::Statement)
    any(a -> haskey(narrow, a), s.args) || return true
    choices = each_choice(narrow, s.args)
    choices === nothing && return false
    # The types of the result that are not the one it has here.
    results = Type[]
    all(some -> step_stays_same!(results, b, narrow, some, s), choices) || return false
    isempty(results) && return true
    result = last(results)
    narrow[s.name] = result <: AbstractArray ? result : s.dotted && is_array(b.types[s.name]) ? Array{Int,ndims(b.types[s.name])} : Int
    true
end
"The same where those in `some` have the other type and no others. What the step makes of them joins `results`."
function step_stays_same!(results::Vector{Type}, b::Builder, narrow, some, s::Statement)
    # A method of the author's may go by the type, also one for `*`.
    any(types -> may_run_an_own_method(b, s, types), (Any[get(some, a, atom_type(b, a)) for a in s.args], Any[atom_type(b, a) for a in s.args])) && return false
    # `s^-1` is `inv(s)`: the exponent stands in the source.
    f, args = s.f === (^) && s.args[2] isa Int && s.args[2] < 0 ? (inv, s.args[1:1]) : (s.f, s.args)
    entry(T) = s.dotted && T <: AbstractArray ? eltype(T) : T
    small, wide = Type[entry(get(some, a, atom_type(b, a))) for a in args], Type[entry(atom_type(b, a)) for a in args]
    # Julia throws there for the `Int` that a loop without a pass leaves, as a law with a `Float64` parameter does.
    noted = haskey(narrow, NOTED)
    noted && Base.promote_op(f, small...) === Union{} && return true
    fewer_bits(a) = haskey(some, a) && eltype(some[a]) !== Int
    whole = !any(fewer_bits, args)
    (whole ? same_for_whole(f, narrow, args) || noted && has_a_derivative(f, length(args)) :
        is_conversion(f) || all(a -> !fewer_bits(a) || mixes_with(b, s, a, some), args)) || return false
    # A sum or product of several numbers is computed from left to right.
    result = nothing
    for n in (is_one_of(f, (+, *)) && length(args) > 2 ? (2:length(args)) : (length(args):length(args)))
        now, then = Base.promote_op(f, small[1:n]...), Base.promote_op(f, wide[1:n]...)
        result = now === then ? nothing : whole && may_be_whole(now, then) ? now : return false
    end
    result === nothing || push!(results, result)
    true
end
# `ifelse(c, s, 0.5)` gives the one or the other.
may_be_whole(now, then) = now !== Union{} && (now <: AbstractArray ? eltype(now) === Int : Int <: now <: Union{Int,then})
# An array has one type of entries, whatever is written into it.
step_stays_same!(b::Builder, narrow, s::Store) = !haskey(narrow, s.array) && !any(a -> haskey(narrow, a), s.index)
function step_stays_same!(b::Builder, narrow, s::Choice)
    all(arm -> stays_same!(b, narrow, arm.steps, s.names, arm.results), (s.yes, s.no))
end
step_stays_same!(b::Builder, narrow, s::Region) = stays_same!(b, narrow, s.steps, s.names, s.results)
function step_stays_same!(b::Builder, narrow, s::Loop)
    haskey(narrow, s.passes) && return false
    all(((a, x),) -> hands_on!(narrow, a, x), zip(s.carried, s.seeds)) || return false
    stays_same!(b, narrow, s.body.steps, s.carried, s.body.results) || return false
    all(((a, x),) -> hands_on!(narrow, a, x), zip(s.finals, s.carried))
end
step_stays_same!(b::Builder, narrow, s) = !any(a -> haskey(narrow, a), names_read((s,)))
"""
What gives the same for `3` and `3.0`, up to the type of the result. Each number is taken for what
it is and not for its type, and those that are computed with take one type first.
"""
const SAME_FOR_WHOLE = Any[+, -, *, /, ^, muladd, abs, abs2, inv, sqrt, exp, expm1, log, log1p, log2, log10, sin, cos, tan, sinpi, cospi, asin,
    acos, atan, sinh, cosh, tanh, sech, asinh, acosh, atanh, zero, one, min, max, clamp, sign, signbit, floor, ceil, round, trunc, ==, !=, <, <=,
    >, >=, isless, isequal, iszero, isone, isnan, isinf, isfinite, isinteger, !, ifelse, identity, float, convert, sum, prod, dot, maximum, minimum,
    logsumexp, logaddexp, fill, copy, Base.vect, vcat, hcat, getindex, view, readonly_gather, length, size, eachindex, vec, adjoint, transpose, only]
same_for_whole(f, narrow, args) = any(g -> g === f, SAME_FOR_WHOLE) || is_conversion(f) ||
    any(g -> g === f, (after, with_one_size, with_rows_of, with_columns_of)) ||
    f === of_kind && !haskey(narrow, first(args))
"Whether `f` is a conversion, as `lp::Float32` asks for one. It gives the same for `0.1f0` and for the `Float64` with that value."
is_conversion(f) = f === convert || f isa Type && f <: Real
"""
Note that the call `f(args...)` was written for the types of `args` and has left no step that
says so: `typeof(x)`, and a function that is taken apart, of which these types pick the method.
"""
function note_types!(b::Builder, f, args, dotted::Bool)
    any(a -> any(x -> x isa Symbol, pieces(a)), args) || return
    mark = fresh!(b, :types)
    b.types[mark] = Nothing
    b.definitions[mark] = Statement(mark, ByType(f, dotted), GlobalRef(@__MODULE__, :ByType), Any[args...], false)
end
struct ByType
    f::Any
    dotted::Bool
end
"Whether a loop of `passes` passes surely makes one, as `for i in 1:2` does."
function makes_a_pass(b::Builder, passes)
    passes isa Symbol || return passes isa Int && passes > 0
    n = get(b.definitions, passes, nothing)
    n isa Statement && n.f === length && !n.dotted && only(n.args) isa Symbol || return false
    r = get(b.definitions, only(n.args), nothing)
    r isa Statement && r.f === (:) && all(a -> a isa Int, r.args) && !isempty((:)(r.args...))
end
"""
    may_be!(b, name, T; shown = name)

Note that `name` can be a `T` in Julia, with the same value: a loop without a pass, or a sum without a term, leaves
the `Int` that it starts from, and `name` is a `Float64` here. A kernel with a later step that goes by its type is
refused. `shown` is the author's name of it.
"""
function may_be!(b::Builder, name::Symbol, T::Type; shown = name)
    mark = fresh!(b, :types)
    b.types[mark] = Nothing
    b.definitions[mark] = Statement(mark, MayBe(T, sprint(print, shown)), GlobalRef(@__MODULE__, :MayBe), Any[name], false)
end
struct MayBe
    type::Type
    shown::String
end
# Not a name of a value: it tells the walk over the steps that it follows what `may_be!` noted.
const NOTED = Symbol("noted by may_be!")
"Refuse a kernel with a step that goes by the type of a value that can have another one in Julia."
function check_types_behind!(b::Builder)
    marks = [d for d in values(b.definitions) if d isa Statement && d.f isa MayBe]
    isempty(marks) && return
    narrow = Dict{Symbol,Type}(NOTED => Nothing)
    # A value that can have several types there is none of them for sure.
    clear = all(d -> get!(narrow, only(d.args), d.f.type) === d.f.type, marks)
    clear && stays_same!(b, narrow, b.steps, (), ()) && !goes_by_type(b, narrow) && return
    # The name that a `sum` or a fold gives its own number says nothing to the author.
    shown = sort!(unique!(String["`$(d.f.shown)`" for d in marks if Base.isidentifier(d.f.shown)]))
    refuse("a step that goes by the type of ", isempty(shown) ? "a number" : join(shown, " or "), ", where Julia can have ",
        join(sort!(unique!(String[an(d.f.type) for d in marks])), " or "), " and the gradient has ", an(b.types[only(first(marks).args)]),
        ": a loop without a pass and a sum without a term leave what they start from; give it one type from the start, as `s = 0.0`")
end
an(T::Type) = T === Int ? "an `Int`" : "a `$T`"
"Whether the gradient knows a derivative of `f` in `n` numbers. Such a function is one of the number and not of its type: `loggamma(2)` is `loggamma(2.0)`."
has_a_derivative(f, n) = f isa OwnedRule || scalar_partials(f, :result, Any[Symbol(:operand_, k) for k in 1:n]) !== nothing
"Whether a call that was written for the types of its operands is another one for some of those in `narrow`."
goes_by_type(b::Builder, narrow) = any(values(b.definitions)) do d
    d isa Statement && d.f isa ByType && any(a -> any(x -> haskey(narrow, x), pieces(a)), d.args) || return false
    f = d.f.f
    # Of a tuple with such a number no type is made up here.
    (is_one_of(f, (typeof, eltype)) || any(a -> !(a isa Symbol) && any(x -> haskey(narrow, x), pieces(a)), d.args)) && return true
    entry(T) = d.f.dotted && T <: AbstractArray ? eltype(T) : T
    of(type) = Base._which(Tuple{Core.Typeof(f),(entry(type(a)) for a in d.args)...}; raise = false)
    then, choices = of(a -> atom_type(b, a)), each_choice(narrow, d.args)
    then === nothing || choices === nothing || any(choices) do some
        now = of(a -> get(some, a, atom_type(b, a)))
        # Behind a loop Julia throws where there is no method.
        now === nothing && return !haskey(narrow, NOTED)
        # A method with a `where` can read the type.
        now.method !== then.method || now.method.sig isa UnionAll
    end
end
is_zero(b::Builder, x) = x isa Number ? iszero(x) :
    x isa Symbol && (d = get(b.definitions, x, nothing); d isa Statement && d.f === zero)
"Whether the first number that the step `s` takes together with `a` makes the type of `a` of it, although `a` has the type in `some`. Julia goes from left to right."
function mixes_with(b::Builder, s::Statement, a::Symbol, some)
    k = findall(==(a), s.args)
    is_one_of(s.f, (+, -, *, /)) && length(k) == 1 && length(s.args) > 1 || return false
    number(V) = V <: AbstractArray ? eltype(V) : V
    types = Type[number(get(some, x, atom_type(b, x))) for x in s.args]
    all(V -> V <: Number, types) || return false
    with = only(k) == 1 ? types[2] : promote_type(types[1:only(k)-1]...)
    promote_type(types[only(k)], with) === promote_type(number(atom_type(b, a)), with)
end

# Calls of numbers that no value of them makes throw, and those that can.
const NEVER_THROWS = (+, -, *, /, zero, one, abs, exp, expm1, tanh, sinh, cosh, sech, atan, inv)
const MAY_THROW = (getindex, log, log2, log10, log1p, sqrt, sin, cos, tan, sinpi, cospi, asin, acos, acosh, atanh, ^)

"""
Take the steps whose value is the same in every pass out of a loop's body. A
loop without a pass runs none of them, so one that can throw asks for a pass.
"""
function leaves_loop!(b::Builder, steps, changing::Set{Symbol}, passes)
    written, some = stored_arrays(steps), nothing
    is_fixed(a) = !(a in changing) && !(a in written)
    # The gradient takes the derivatives in `Known` instead of the step beside it, which
    # it can only do where both are in one block.
    known = Set{Symbol}(s.name for s in steps if s isa KnownStep)
    filter!(steps) do s
        # An array made anew in every pass, such as `mu[rows]`, would cost its length each time.
        leaves = s isa Statement && (is_number(b.types[s.name]) || b.types[s.name] <: Array) && !(s.name in written) && !(s.name in known) &&
            any(f -> f === s.f, (NEVER_THROWS..., MAY_THROW...)) && all(is_fixed, s.args)
        if !leaves
            union!(changing, results_of(s))
        elseif all(a -> is_number(atom_type(b, a)), s.args) && any(f -> f === s.f, NEVER_THROWS) || passes isa Int && passes > 0
            push!(b.steps, s)
        else
            some === nothing && (some = write!(b, >, passes, 0; base = :some))
            is_gather(b, s) ? gather!(b, some, s) : push!(b.steps, only_if!(b, some, s))
        end
        !leaves
    end
end
is_gather(b::Builder, s::Statement) = !s.dotted && s.f === getindex && length(s.args) == 2 &&
    b.types[s.args[1]] <: Vector{<:Number} && atom_type(b, s.args[2]) <: AbstractVector{<:Integer} && !(atom_type(b, s.args[2]) <: AbstractVector{Bool})
"""
The entries `x[index]` of the step `s`, one at a time into an array made with
`zeros`, which a non-allocating kernel makes once. It is empty unless `condition` holds.
"""
function gather!(b::Builder, condition, s::Statement)
    x, index = s.args
    n = write!(b, ifelse, condition, write!(b, length, index), 0; base = :n)
    refuse_an_own_method(b, zeros, Any[Type{eltype(b.types[x])}, Int])
    made = Statement(s.name, zeros, GlobalRef(Base, :zeros), Any[type_name(eltype(b.types[x])), n], false)
    push!(b.steps, made)
    b.definitions[s.name] = made
    loop!(b, n, Symbol[], Any[]) do body, k, _
        store!(body, s.name, write!(body, getindex, x, write!(body, getindex, index, k)), Any[k])
        Any[]
    end
end
"""
    filled!(entry, builder, bases, types, n) -> Parts of the arrays' names

Arrays of `n` numbers of the given `types`, all filled in one loop over their
places: `entry(body, k)` writes the steps for the place `k` into the builder `body`
and returns one value for each array. So a call that gives several numbers at
once runs once for each place. `entry` itself is called again when an array turns
out to carry a gradient, so it keeps nothing from an earlier call.
"""
filled!(entry, b::Builder, bases, types, n) = region_of!(b, bases) do inner
    arrays = Any[write!(inner, zeros, type_name(T), n; base) for (base, T) in zip(bases, types)]
    loop!(inner, n, Symbol[], Any[]) do body, k, _
        foreach((array, value) -> store!(body, array, value, Any[k]), arrays, entry(body, k))
        Any[]
    end
    Parts(arrays)
end
"The step `s` where `condition` holds, and elsewhere 0 for a number and an empty array for an array."
function only_if!(b::Builder, condition, s::Statement)
    T, inside = b.types[s.name], fresh!(b, s.name)
    b.types[inside] = T
    s.name in b.active && push!(b.active, inside)
    b.forward && push!(b.own, inside)
    b.definitions[inside] = Statement(inside, s.f, s.ref, s.args, s.dotted)
    otherwise = nested(b)
    nought = is_number(T) ? zero(T) : write!(otherwise, zeros, type_name(eltype(T)), (0 for _ in 1:ndims(T))...)
    choice = Choice([s.name], condition, Block(Any[b.definitions[inside]], Any[inside]), Block(otherwise.steps, Any[nought]))
    made_by!(b, choice)
    choice
end
type_name(T::Type) = GlobalRef(parentmodule(T), nameof(T))
start!(b::Builder, T::Type, a) = atom_type(b, a) === T ? a : a isa Number ? T(a) : write!(b, convert, type_name(T), a)

"""
How many passes a loop over `iterator` makes, what gives `variable` its value
in each of them, and the type of what the loop runs over.
"""
function each_pass!(b::Builder, s::Scope, variable, iterator, read = Any[])
    f = Meta.isexpr(iterator, :call) ? named_function(s, iterator.args[1]) : nothing
    if f === enumerate && Meta.isexpr(variable, :tuple, 2) && length(iterator.args) == 2
        passes, bind!, T = each_pass!(b, s, variable.args[2], iterator.args[2], read)
        refuse_an_own_step(b, enumerate, Any[T])
        return passes, (inner, scope, k) -> (set_variable!(scope, variable.args[1], k); bind!(inner, scope, k)), object_of_julias(b, steps_through(b, Iterators.Enumerate{T}))
    elseif f === zip && Meta.isexpr(variable, :tuple) && length(variable.args) == length(iterator.args) - 1
        # What a part runs over is in use while the next one is computed.
        parts, before = Any[], length(s.hidden)
        try
            for (v, x) in zip(variable.args, iterator.args[2:end])
                first_read = length(read) + 1
                push!(parts, each_pass!(b, s, v, x, read))
                append!(s.hidden, read[first_read:end])
            end
        finally
            resize!(s.hidden, before)
        end
        passes = foldl((m, n) -> write!(b, min, m, n), first.(parts))
        types = Any[T for (_, _, T) in parts]
        refuse_an_own_step(b, zip, types)
        return passes, (inner, scope, k) -> foreach(((_, bind!),) -> bind!(inner, scope, k), parts), object_of_julias(b, steps_through(b, Iterators.Zip{Tuple{types...}}))
    end
    variable isa Symbol || refuse("a loop over `", iterator, "` that sets `", variable, "`")
    each = lower!(b, s, iterator)
    push!(read, each)
    passes, entry = each_entry!(b, each)
    passes, (inner, scope, k) -> set_variable!(scope, variable, entry(inner, k, variable)), steps_through(b, atom_type(b, each))
end
refuse_an_own_step(b::Builder, f, types) = runs_an_own_method(b, f, types) &&
    refuse("this loop goes on by a method of yours for `", nameof(f), "`, which the gradient does not follow. Loop over `eachindex(x)` instead")
"The type `T` of what a loop runs over, which is read by position here. Not where the author has an `iterate` for it."
function steps_through(b::Builder, T)
    refuse_an_own_step(b, iterate, Any[T])
    refuse_an_own_step(b, iterate, Any[T, Any])
    refuse_an_own_way(b, iterate, typeof(identity), Any[T])
    T
end
"""
Whether the entries of an array of the type `T` are counted from 1 in every direction, as the loops here count them. Those of
`view(x, Base.IdentityUnitRange(2:3))` are its entries 2 and 3. The one range that StaticArrays has as an axis, `SOneTo`, starts at 1.
"""
function counted_from_1(T)
    T <: Array && return true
    R = Base.promote_op(axes, T)
    R <: Tuple{Vararg{Base.OneTo}} ||
        R isa DataType && R <: Tuple && all(I -> I isa DataType && (I <: Base.OneTo || I <: AbstractUnitRange && is_static_arrays(Base.moduleroot(home_of(I)))), R.parameters)
end
"""
How many entries the vector or range `each` has, and `entry(builder, k, base)`,
which writes the entry at the position `k`.
"""
function each_entry!(b::Builder, each)
    columns_in(b, each) === nothing || return each_column!(b, each)
    T = atom_type(b, each)
    T <: AbstractVector && isconcretetype(T) && eltype(T) <: Number || refuse("a loop over a ", T)
    own = read_by_own_methods(T)
    own === nothing || refuse("a loop", by_own_methods(own))
    d = each isa Symbol ? get(b.definitions, each, nothing) : nothing
    passes = write!(b, length, each; base = :n)
    if T <: Base.OneTo{Int} || T <: AbstractUnitRange{Int} && d isa Statement && d.f === (:) && d.args[1] === 1
        return passes, (inner, k, base) -> k
    elseif T <: AbstractUnitRange{Int}
        from = d isa Statement && d.f === (:) ? d.args[1] : write!(b, first, each)
        before = from isa Int ? from - 1 : write!(b, -, from, 1; base = :before)
        return passes, (inner, k, base) -> write!(inner, +, k, before; base)
    end
    # Of a part of an array too: what goes to its entries goes on to that array.
    T <: Array || T <: AbstractRange || T <: SubArray{<:Number,1} && is_plain(T) || refuse("a loop over a ", T)
    counted_from_1(T) || refuse("a loop over a ", T, ", whose first entry does not have the number 1")
    passes, (inner, k, base) -> read_at!(inner, each, k; base)
end
set_variable!(scope::Scope, name::Symbol, value) = name === :_ || (scope.names[name] = value)

"Whether the value of `a`, not only its size, depends on something the gradient flows through."
function reads_active(b::Builder, a, seen = Set{Symbol}())
    a isa Symbol && !(a in seen) || return false
    push!(seen, a)
    a in b.active && return true
    s = get(b.definitions, a, nothing)
    s === nothing && return false
    # The size of an array says nothing about its entries.
    s isa Statement && any(f -> f === s.f, (length, size, axes, eachindex, firstindex, lastindex, ndims, common_length)) &&
        return any(x -> size_reads_active(b, x, seen), s.args)
    s isa Statement && return any(x -> reads_active(b, x, seen), s.args)
    everything() = any(x -> haskey(b.types, x) && reads_active(b, x, seen), names_read((s,)))
    s isa Region || return everything()
    any(k -> reads_active(b, s.results[k], seen), findall(==(a), s.names)) && return true
    # What is written into an array does not show in the step that made it.
    !isdisjoint(stored_arrays(s.steps), seen) && everything()
end
# The size of what these give follows from the sizes of the arrays they read. A number beside
# them is a value.
const SIZED_BY_ARRAYS = Any[*, +, -, /, copy, collect, vec, adjoint, transpose, eachindex]
"Whether the size of `a` depends on a value that the gradient flows through."
function size_reads_active(b::Builder, a, seen)
    s = a isa Symbol ? get(b.definitions, a, nothing) : nothing
    s === nothing && return false
    sizes(xs) = any(x -> size_reads_active(b, x, seen), xs)
    s isa Region && return sizes(s.results[k] for k in findall(==(a), s.names))
    s isa Statement || return reads_active(b, a, seen)
    is_array(b.types[a]) || b.types[a] <: LinearAlgebra.Factorization || return reads_active(b, a, seen)
    # A number under a dot has no size: `q[1] .+ q[2] .* x` has that of `x`. In `zeros.(n)` it
    # is the size, but `call!` makes a dot over numbers alone an ordinary call.
    s.dotted && return sizes(x for x in s.args if !is_number(atom_type(b, x)))
    s.f === axes && return sizes(s.args)
    (s.f === getindex || is_a_view(s.f)) && return any(i -> index_size_reads_active(b, first(s.args), i, seen), s.args[2:end]) ||
        entry_size_reads_active(b, s, seen)
    any(f -> f === s.f, SIZED_BY_ARRAYS) && return sizes(x for x in s.args if !is_number(atom_type(b, x)))
    # `reshape(x, m, n)` has the size it is given, where `:` is what the size of `x` leaves.
    s.f === reshape && return any(x -> reads_active(b, x, seen), s.args[2:end]) ||
        any(x -> has_colon(atom_type(b, x)), s.args[2:end]) && size_reads_active(b, first(s.args), seen)
    s.f === convert && return size_reads_active(b, last(s.args), seen)
    # These check the sizes of the others and hand on the first.
    is_one_of(s.f, (with_one_size, with_rows_of, with_columns_of)) && return size_reads_active(b, first(s.args), seen)
    # `similar(x)` has the size of `x`, or the one it is given. It reads no entry of `x`.
    s.f === similar && return size_reads_active(b, first(s.args), seen) || any(x -> reads_active(b, x, seen), s.args[2:end])
    # `zeros(n)` and its kind, `1:n`: the numbers are the size. Any other call may count entries.
    any(f -> f === s.f, (zeros, ones, fill, Base.vect, (:))) ?
        any(x -> atom_type(b, x) <: Union{Integer,Tuple} && reads_active(b, x, seen), s.args) : any(x -> reads_active(b, x, seen), s.args)
end
"Whether `:` is among the sizes of type `T`, which can stand in a tuple."
has_colon(T::Type) = T === Colon || T <: Tuple && (!isconcretetype(T) || Colon in fieldtypes(T))
# What an index has to do with the size of the part it reads: `:` takes the size of the array,
# a mask counts what is `true` in it, and a list or a range has a size of its own.
function index_size_reads_active(b::Builder, array, i, seen)
    T = atom_type(b, i)
    T === Colon ? size_reads_active(b, array, seen) :
        T <: AbstractArray{Bool} ? reads_active(b, i, seen) : size_reads_active(b, i, seen)
end
# An entry of a list of arrays has the size of what the list holds there. That of an input is fixed.
entry_size_reads_active(b::Builder, s, seen) = !(eltype(atom_type(b, first(s.args))) <: Number) &&
    haskey(b.definitions, first(s.args)) && reads_active(b, first(s.args), seen)
"Note which step made the names of `s`, for `reads_active`."
made_by!(b::Builder, s) = foreach(n -> b.definitions[n] = s, results_of(s))

# `x[i] = value` for an array that the statement itself has made.
const OWN_MEMORY = Any[getindex, copy, collect, length, size, axes, eachindex, +, -, *, /, similar]
const MAKES_ARRAY = Any[zeros, ones, fill, copy, collect, similar, Base.vect]
"""
Whether the step `d` runs a method that came with its function, and so does what that is known for. Any other one, of the
author's or of a package's, may hand back an array it is given: `x[Mine()]` can be `x`.
"""
does_as_named(b::Builder, d::Statement) =
    # The method of a law, as in `d.logpdf`, is no value with a type here.
    any(a -> any(x -> x isa LawMethod, leaves(a)), d.args) ||
    does_as_named(b, d.f, (atom_type(b, a) for a in d.args)...)
function does_as_named(b::Builder, f, types...)
    # The call never runs.
    Union{} in types && return true
    callee = Tuple{Core.Typeof(f),types...}
    found = Base._which(callee; raise = false)
    found === nothing && return false
    root = Base.moduleroot(found.method.module)
    (by_convention(root) || is_known_package(root) || root === Base.moduleroot(home_of(Core.Typeof(f)))) &&
        (Base.isdispatchtuple(callee) || !runs_an_own_method(b, f, types))
end
"Refuse a write into `array`, known as `name`, unless the statement made it and nothing else, `but` aside, shows its memory."
function own_array(b::Builder, name, array; but = nothing)
    made = array isa Symbol ? get(b.definitions, array, nothing) : nothing
    made isa Statement && (made.dotted || any(f -> f === made.f, MAKES_ARRAY) && does_as_named(b, made)) && b.types[array] <: Array ||
        refuse("a write into `", name, "`, which is not an array made with `zeros`, `ones`, `fill` or `copy`")
    shows_nowhere(b, name, array; but)
end
function shows_nowhere(b::Builder, name, array; but = nothing)
    for (other, d) in b.definitions
        # A note about types holds no array.
        d isa Statement && d.f isa ByType && continue
        other === but && continue
        # A view shares its memory, and what it shows changes with this write.
        reads = d isa Statement ? array in d.args : d isa Written ? array in names_read((d,)) :
            d isa Choice && any(arm -> array in arm.results, (d.yes, d.no))
        # What checks a size hands on its first argument.
        reads && !(is_number(b.types[other]) || d isa Statement && (d.dotted || any(f -> f === d.f, OWN_MEMORY) && does_as_named(b, d) ||
                is_one_of(d.f, (with_one_size, with_rows_of, with_columns_of)) && first(d.args) !== array)) &&
            refuse("a write into `", name, "`, which another value may share")
    end
end
# `x[i]::T = v` asserts the type of the entry that stands there, and writes `v` as it is.
function lower_store!(b::Builder, s::Scope, target, source; type = Any)
    Meta.isexpr(target, :(::), 2) && return lower_store!(b, s, target.args[1], source; type = target.args[2])
    # Julia takes the right side before the index.
    for (sets, side, reads, other) in ((source, "right", target, "left"), (target, "left", source, "right")), n in assigned_names!(Symbol[], sets)
        mentions(reads, n) > 0 && refuse("the write `", target, " = …`, whose ", side, " side sets `", n, "`, which its ", other, " side reads")
    end
    # The same for arrays that one of them writes into. The array itself has a name, and each side finds in it what is there by then.
    at = target.args[1] isa Symbol ? target.args[2:end] : target.args
    for (writes, side, reads, other) in ((source, "right side", at, "index"), (at, "index", source, "right side"))
        written = written_by(written_names!, b, s, Expr(:block, (writes isa Vector ? writes : Any[writes])...))
        isempty(written) || isdisjoint(shown(b, s, written), shown(b, s, named_within!(Set{Symbol}(), reads))) ||
            refuse("the write `", target, " = …`, whose ", side, " writes into what its ", other, " reads; do that on a line of its own")
    end
    array = lower!(b, s, target.args[1])
    own_array(b, target.args[1], array)
    array in b.held.perhaps_copied && has_one_name(b, s, target.args[1], array, "which has a second name, and Julia may have made a copy where one was declared " *
        "with a type. Where two arrays are meant, write `copy(…)` for one of them")
    T, E = type_in(b, s, type), eltype(b.types[array])
    T isa Type && !(E <: T) && refuse("the write `", target, "::", type, " = …`, where the array has entries of the type ", E)
    n = length(target.args) - 1
    index = lower_indices!(b, s, target.args[1], array, target.args[2:end])
    n == ndims(b.types[array]) && all(i -> atom_type(b, i) <: Integer && atom_type(b, i) !== Bool, index) ||
        refuse("a write into `", target, "`, which is more than one entry")
    value = lower!(b, s, source)
    out_of_date!(b, array)
    store!(b, array, value, index)
    value
end
function store!(b::Builder, array::Symbol, value, index)
    T, V = eltype(b.types[array]), atom_type(b, value)
    V <: Number || refuse("a write of a ", V, " into an array of ", T)
    refuse_an_own_write(b, setindex!, b.types[array], V, (atom_type(b, i) for i in index)...)
    if is_active(b, value)
        carries(T) || refuse("a write of a value the gradient flows through into an array of ", T)
        V === T || (value = write!(b, convert, type_name(T), value))
        push!(b.active, array)
    end
    push!(b.steps, Store(array, value, index, false))
end

"""
What the last write into `array` put into its entry `index`, or `nothing` where another entry was
written since, which may be the same one. Read back as that number, the entry is not needed on the
way back, where later passes may have written over it: `L[i, j] = v; s += L[i, j]^2`.
"""
function written_there(b::Builder, array, index)
    k = array isa Symbol ? findlast(s -> array in stored_arrays((s,)), b.steps) : nothing
    k === nothing && return nothing
    s = b.steps[k]
    s isa Store && !s.adds && !is_column(s) && length(s.index) == length(index) && all(((i, j),) -> i === j, zip(s.index, index)) &&
        atom_type(b, s.value) === eltype(b.types[array]) ? s.value : nothing
end

# From an author's write into it on, an array is no longer what the call that made it gave,
# and what was computed from it before is a value of its own: no step may stand for that
# call again. Only the number of entries is what it was.
earlier(xs...) = nothing
is_sum(s::Statement) = is_one_of(s.f, (sum, stored_sum, dot)) || s.f === earlier && !s.dotted
is_read_from(name, s, array) =
    s isa Statement && (s.dotted || is_one_of(s.f, (sum, stored_sum))) && s.f !== earlier && (name === array || array in s.args)
function out_of_date!(b::Builder, array::Symbol)
    for (name, s) in collect(b.definitions)
        is_read_from(name, s, array) || continue
        b.definitions[name] = Statement(name, earlier, GlobalRef(@__MODULE__, :earlier), s.args, s.dotted)
    end
end

# --- back to source ------------------------------------------------------------------

"""
The steps that `used` needs, and nothing else; the names they need join `used`.
In a loop, a value that one pass needs keeps what an earlier pass does for it.
"""
function needed_steps!(used::Set{Symbol}, steps)
    kept = Any[]
    for s in Iterators.reverse(steps)
        any(in(used), changes(s)) || continue
        s = s isa Loop ? needed_part(used, s) : s
        pushfirst!(kept, s)
        union!(used, names_from_outside(s))
    end
    kept
end
function needed_part(used::Set{Symbol}, l::Loop)
    kept = filter(((array, _),) -> array in used, l.kept)
    needs = Bool[f in used for f in l.finals]
    inside = union!(copy(used), Symbol[a for (_, a) in kept])
    while true
        foreach((a, needed) -> needed && a isa Symbol && push!(inside, a), l.body.results, needs)
        steps = needed_steps!(copy(inside), l.body.steps)
        read = union!(names_read(steps), Symbol[a for a in l.body.results[needs] if a isa Symbol], inside)
        more = Bool[needs[j] || l.carried[j] in read for j in eachindex(needs)]
        arrays = intersect(read, stored_arrays(l.body.steps))
        if more == needs && arrays ⊆ inside
            return Loop(l.position, l.passes, l.carried[needs], l.seeds[needs], l.finals[needs],
                Block(steps, l.body.results[needs]), kept, l.counter)
        end
        needs = more
        union!(inside, arrays)
    end
end

"""
Put the arrays that a region gives behind its numbers. The core makes such an array anew in each call if a later line reads an input, since that could be the
result of the last call. With no such line it writes the array into the same memory each time. A column that a number is computed from is read through a `view`
there, and copied at the end.
"""
function results_last!(b::Builder, steps, results)
    behind = something(findlast(s -> !(s isa Union{Statement,Written}), steps), 0)
    last, read = Any[], Set{Symbol}()
    for k in length(steps):-1:behind+1
        s = steps[k]
        if s.name in results && is_array(b.types[s.name])
            if !(s.name in read)
                pushfirst!(last, s)
                deleteat!(steps, k)
                continue
            elseif s isa Statement && s.f === getindex && any(a -> atom_type(b, a) === Colon, s.args) && reads_as_julia(b, s, packages_at_hand(b, steps))
                copied = fresh!(b, s.name)
                b.types[copied] = b.types[s.name]
                b.definitions[copied] = Statement(copied, s.f, s.ref, s.args, false)
                pushfirst!(last, b.definitions[copied])
                replace!(results, s.name => copied)
            end
        end
        union!(read, names_from_outside(s))
    end
    append!(steps, last)
end

"A region as one assignment to those of its names that something reads."
function lines_of(b::Builder, r::Region, uses, operand, stored)
    read = [k for (k, n) in enumerate(r.names) if haskey(uses, n)]
    names, results = r.names[read], r.results[read]
    steps = needed_steps!(Set{Symbol}(a for a in results if a isa Symbol), r.steps)
    results_last!(b, steps, results)
    read_in_place!(b, steps, results)
    lines, atoms = written(b, Block(steps, results); steps, stored = stored_arrays(steps))
    value = marked(Expr(:block, lines..., length(atoms) == 1 ? only(atoms) : Expr(:tuple, atoms...)))
    Any[Expr(:(=), length(names) == 1 ? only(names) : Expr(:tuple, names...), value)]
end
lines_of(b::Builder, s::Store, uses, operand, stored) =
    Any[Expr(s.adds ? :(+=) : :(=), Expr(:ref, s.array, map(operand, s.index)...), operand(s.value))]
lines_of(b::Builder, s::StoreAll, uses, operand, stored) =
    Any[isempty(s.index) ? Expr(:call, GlobalRef(@__MODULE__, :add_all!), s.array, operand(s.value)) :
        Expr(:call, GlobalRef(@__MODULE__, :add_at!), s.array, operand(s.value), map(operand, s.index)...)]

function lines_of(b::Builder, l::Loop, uses, operand, stored)
    lines = Any[Expr(:(=), x, operand(a)) for (x, a) in zip(l.carried, l.seeds)]
    for (array, a) in l.kept
        refuse_an_own_method(b, zeros, Any[Type{b.types[a]}, Int])
        refuse_own_entries(b, Vector{b.types[a]}, "for the numbers that the passes of a loop make")
        push!(lines, Expr(:(=), array, Expr(:call, GlobalRef(Base, :zeros), type_name(b.types[a]), l.passes)))
    end
    values = Any[l.body.results; Any[a for (_, a) in l.kept]]
    inside, atoms = written(b, Block(l.body.steps, values); steps = l.body.steps, stored)
    foreach(((array, a),) -> push!(inside, Expr(:(=), Expr(:ref, array, l.position), a)), l.kept)
    next = [(x, a) for (x, a) in zip(l.carried, atoms) if x !== a]
    if any(((_, a),) -> a in l.carried, next)
        push!(inside, Expr(:(=), Expr(:tuple, first.(next)...), Expr(:tuple, last.(next)...)))
    else
        foreach(((x, a),) -> push!(inside, Expr(:(=), x, a)), next)
    end
    counter = something(l.counter, l.position)
    # The module of the kernel can have a `:`, a `+` or a `-` of its own.
    of_julia(name) = spelled(b, GlobalRef(Base, name))
    l.counter === nothing ||
        pushfirst!(inside, Expr(:(=), l.position, Expr(:call, of_julia(:-), Expr(:call, of_julia(:+), l.passes, 1), counter)))
    push!(lines, arranged(b, l, Expr(:for, Expr(:(=), counter, Expr(:call, of_julia(:(:)), 1, l.passes)), Expr(:block, inside...))))
    foreach((f, x) -> haskey(uses, f) && push!(lines, Expr(:(=), f, x)), l.finals, l.carried)
    lines
end
