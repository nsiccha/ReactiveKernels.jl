# Branches. Both arms are written apart from each other, so that only one runs.

"`value`, once `check` is through. A check that fails throws before that."
@inline after(value, check) = value
# The cotangent waits for the check too, for whoever asks for the gradient alone.
function array_rule!(w::Sweep, ::typeof(after), s::Statement, c)
    c isa Number && (c = eltype(w.b.types[s.name])(c))
    give!(w, s.args[1], write!(w.b, after, c, s.args[2]))
end

# An expression that always throws has this type, and fits wherever a value does.
never(b::Builder, a) = a isa Symbol && b.types[a] === Union{}

# Two checks as one, and a value that waits for a check.
both!(b::Builder, x, y) = x === nothing ? y : y === nothing || never(b, x) ? x : never(b, y) ? y : write!(b, after, x, y; base = :check)
checked!(b::Builder, p::Parts, check) = never(b, check) ? check : like(p, Any[checked!(b, a, check) for a in p.atoms])
function checked!(b::Builder, value, check)
    check === nothing || never(b, value) ? value : never(b, check) || value === nothing ? check : begin
        name = write!(b, after, value, check; base = value isa Symbol ? value : :v)
        value isa Symbol && is_array(b.types[value]) && shaped_like!(b, name, value)
        # It is the value itself, under the type that Julia has for it.
        keep_maker!(b, name, value)
        name
    end
end

"""
Lower `ex` where nobody reads its value: for what it assigns, and for what it
checks. Returns the check, an atom that holds `nothing`, or `nothing` itself.
"""
function lower_statement!(b::Builder, s::Scope, ex)
    ex isa Expr || return nothing
    head, args = ex.head, ex.args
    if head === :block
        check = nothing
        for a in args
            check = both!(b, check, lower_statement!(b, s, a))
            never(b, check) && break
        end
        return check
    elseif head === :if || head === :elseif
        return choice!(b, s, lower!(b, s, args[1]), args[2], length(args) == 3 ? args[3] : nothing; value = false)
    elseif head === :&& || head === :||
        condition = lower!(b, s, length(args) == 2 ? args[1] : Expr(head, args[1:end-1]...))
        arms = head === :&& ? (args[end], nothing) : (nothing, args[end])
        return choice!(b, s, condition, arms...; value = false)
    elseif head === :macrocall
        return lower_statement!(b, s, without_macro(s, ex))
    elseif head === :let
        return lower_let!(lower_statement!, b, s, args)
    elseif head === :do
        return lower_statement!(b, s, without_do(ex))
    elseif head === :local
        assigned = filter(a -> Meta.isexpr(a, :(=), 2), args)
        return foldl((check, a) -> both!(b, check, lower_statement!(b, s, a)), assigned; init = nothing)
    elseif head === :for || head === :while
        return lower_loop!(b, s, ex)
    elseif head in (:call, :ref) || head === :(::) && args[1] isa Expr || head === :. && length(args) == 2 && Meta.isexpr(args[2], :tuple)
        before = length(b.steps)
        result = lower!(b, s, ex)
        never(b, result) && return result
        steps = b.steps[before+1:end]
        # What it does beside its result would be lost.
        foreach(step -> only_gives_its_result(b, step), steps)
        # A call that was written before is found again, so what the result reads counts too.
        results = Any[a for a in leaves(result) if a isa Union{Symbol,Each,Column}]
        needed = live(Block(b.steps, Any[whole(a) for a in results]))
        any(step -> can_throw(b, step) && !reads_own_entry(b, step), needed) || return nothing
        any(a -> a isa Union{Each,Column}, results) && refuse_without_loop("a call that can fail and that nobody reads, in the cell of a plate")
        return foldl((check, a) -> both!(b, check, write!(b, after, nothing, a; base = :check)), results; init = nothing)
    end
    # `x = for ... end` gives `x` the check of the loop.
    result = lower!(b, s, ex)
    result isa Symbol && (never(b, result) || b.types[result] === Nothing) ? result : nothing
end

# What the compiler knows about a step. A dotted one makes a new array and else does
# what its function does with the entries.
effects(b::Builder, s::Statement) = ((f, types) = run_in(b, s); Base.infer_effects(f, Tuple{types...}))
"The function that Julia runs in the step `s`, and the types it gets: those of one entry for a dotted step."
function run_in(b::Builder, s::Statement)
    types = Any[atom_type(b, a) for a in s.args]
    s.dotted || return by_julia(s.f, s.args, types)
    # A power of data keeps the author's dots, which need not go entry by entry.
    if is_literal(s.f, s.args) && !is_active(b, s.args[1]) && why_its_dots_write(b, Base.literal_pow, Any[s.f, s.args[1], Val(s.args[2])]) !== nothing
        g, over = by_julia(s.f, s.args, types)
        return with_dots, Any[Core.Typeof(g), over...]
    end
    by_julia(s.f, s.args, Any[is_array(T) ? eltype(T) : T for T in types])
end
can_throw(b::Builder, s::Statement) = b.types[s.name] === Union{} || s.dotted && count(a -> is_array(atom_type(b, a)), s.args) > 1 ||
    !Core.Compiler.is_nothrow(effects(b, s))
can_throw(b::Builder, s::Choice) = any(block -> any(step -> can_throw(b, step), block.steps), (s.yes, s.no))
can_throw(b::Builder, s) = true
only_gives_its_result(b::Builder, s::Statement) = Core.Compiler.is_effect_free(effects(b, s)) ||
    refuse("the result of ", show_call(s.ref, s.dotted), " is not used")
only_gives_its_result(b::Builder, s::Choice) =
    foreach(block -> foreach(step -> only_gives_its_result(b, step), block.steps), (s.yes, s.no))
only_gives_its_result(b::Builder, s) = refuse("a call whose result is not used")

"""
Lower a branch and return what it gives: its value, or with `value = false` its
check, as `lower_statement!` does. An `if` has no names of its own, so what its
arms assign is read after it.
"""
function choice!(b::Builder, s::Scope, condition, yes, no; value::Bool = true)
    if condition isa Bool
        arm = condition ? yes : no
        return value ? lower!(b, s, arm) : lower_statement!(b, s, arm)
    end
    atom_type(b, condition) === Bool || refuse("a branch on a ", atom_type(b, condition))
    condition isa Each && return choice_in_cells!(b, s, condition, yes, no; value)
    arms = map((yes, no)) do ex
        arm, inside = nested(b), copy(s)
        arm.in_an_arm = true
        result = value ? lower!(arm, inside, ex) : lower_statement!(arm, inside, ex)
        (; b = arm, names = inside.names, result)
    end
    foreach(arm -> only_computes(arm.b.steps), arms)
    # What the arms give, one pair of atoms for each name of the branch.
    names, pairs = Symbol[], Any[]
    foreach(arm -> remember_sizes!(b, arm.b), arms)
    # Such as `eachrow(A)`: what is read of it later would count as data.
    loses_slope(T, atoms) = b.forward && any(a -> is_active(b, a), atoms) && !(carries(T) || is_followed(T))
    function give(base, atoms)
        if any(a -> a isa Parts, atoms)
            # Each part of a tuple is a result of its own.
            any(a -> never(b, a), atoms) || same_parts(atoms...) ||
                refuse("a branch that gives a tuple written there or one that was made elsewhere")
            whole = atoms[1] isa Parts ? atoms[1] : atoms[2]
            of(a, k) = a isa Parts ? a.atoms[k] : a
            return like(whole, Any[give(name, map(a -> of(a, k), atoms)) for (k, name) in enumerate(part_names(base, whole))])
        end
        any(a -> a isa Column, atoms) && refuse_without_loop("a branch that gives a column in the cell of a plate")
        # In the cell of a plate, one arm can give the same in every cell.
        cells = findfirst(a -> a isa Each, atoms)
        every = cells === nothing ? nothing : size_name(b, atoms[cells].name)
        every === nothing || (atoms = map((arm, a) -> never(b, a) ? a : in_all_cells!(arm.b, a, every), arms, atoms))
        types = Type[atom_type(b, a) for a in atoms]
        T = types[1] === Union{} ? types[2] : types[1]
        name = fresh!(b, base)
        b.types[name] = T
        foreach(a -> never(b, a) || keep_maker!(b, name, a), atoms)
        loses_slope(T, atoms) && refuse("a branch that gives a ", T)
        b.forward && any(a -> is_active(b, a), atoms) && push!(b.active, name)
        note_axes!(b, name, atoms)
        push!(names, name)
        push!(pairs, atoms)
        every === nothing && return name
        b.parent[name] = every
        Each(name)
    end
    ends = map(arm -> never(b, arm.result), arms)
    result = nothing
    if value || any(arm -> arm.result !== nothing, arms)
        types = Type[atom_type(b, arm.result) for arm in arms]
        any(ends) || allequal(types) || refuse("a branch gives ", join(types, " or "))
        result = all(ends) ? give(:never, map(arm -> arm.result, arms)) :
            give(value ? :chosen : :check, map(arm -> arm.result, arms))
    end
    if !all(ends)
        for name in sort!(collect(union(keys(arms[1].names), keys(arms[2].names))))
            before = get(s.names, name, NOT_SET)
            atoms = map((arm, ended) -> ended ? arm.result : get(arm.names, name, NOT_SET), arms, ends)
            if any(ends)
                # Only the other arm goes on from here. What it has not computed itself
                # is the same outside.
                atom = atoms[findfirst(!, ends)]
                atom === before && continue
                atom isa Symbol || (s.names[name] = atom; continue)
            end
            all(a -> a === before, atoms) && continue
            atoms[1] === atoms[2] && (s.names[name] = atoms[1]; continue)
            unreadable = findfirst(a -> a isa Unreadable, atoms)
            s.names[name] = if unreadable !== nothing
                atoms[unreadable] === NOT_SET ? NOT_SET_IN_EVERY_ARM : atoms[unreadable]
            elseif !any(ends) && atom_type(b, atoms[1]) !== atom_type(b, atoms[2])
                Unreadable(string("is a ", atom_type(b, atoms[1]), " after one arm of a branch and a ",
                    atom_type(b, atoms[2]), " after the other"))
            elseif !any(ends) && !any(a -> a isa Parts, atoms) && loses_slope(atom_type(b, atoms[1]), atoms)
                Unreadable(string("is what a branch that gives a ", atom_type(b, atoms[1]), " leaves"))
            else
                give(name, atoms)
            end
        end
    end
    isempty(names) && return nothing
    blocks = map(arms, (1, 2)) do arm, k
        Block(arm.b.steps, Any[is_active(b, pair[k]) ? sized!(arm.b, pair[k], arm.b.sizes) : pair[k] for pair in pairs], arm.b.sizes)
    end
    push!(b.steps, Choice(names, condition, blocks...))
    made_by!(b, last(b.steps))
    result
end
"What is known of the sizes of the arrays made in `arm`: the way back through it reads them too."
function remember_sizes!(b::Builder, arm::Builder)
    for s in arm.steps, name in results_of(s)
        size_name(arm, name) === name || (b.parent[name] = size_name(arm, name))
    end
end
const NOT_SET_IN_EVERY_ARM = Unreadable("is not set in every arm of a branch before it")

"The branch without the results that nobody reads."
function with_used(s::Choice, uses)
    all(n -> haskey(uses, n), s.names) && return s
    kept = findall(n -> haskey(uses, n), s.names)
    Choice(s.names[kept], s.condition, (Block(a.steps, a.results[kept], a.sizes) for a in (s.yes, s.no))...)
end

# --- the reverse -------------------------------------------------------------------

# The branch taken on the way forward is taken on the way back. Its reverse is
# written behind its own steps where that is possible, so that it runs once and
# gives its results together with the cotangents of what it read from outside.
# The cotangents of the results are known only later, unless they are numbers in
# the source. A branch that is read for one number gives its derivatives, and the
# cotangent is multiplied in afterwards. Any other runs a second time, where the
# cotangents are known. So does every branch in a loop, whose passes may run back in
# a loop of their own.
function hand_back!(w::Sweep, forward::Choice)
    b = w.b
    given = findall(n -> has_cotangent(w, n), forward.names)
    cotangents = Any[k in given ? total!(w, forward.names[k]) : nothing for k in eachindex(forward.names)]
    later = !all(k -> cotangents[k] isa Number, given)
    once = w.inside === nothing && (!later || length(given) == 1 && is_number(b.types[forward.names[only(given)]]))
    factor = once && later ? cotangents[only(given)] : nothing
    factor === nothing || (cotangents[only(given)] = 1)
    parent = once ? sizes_known_before(b, forward) : b.parent
    s = once ? forward : Choice(Symbol[], forward.condition, again(forward.yes), again(forward.no))
    arms = map((s.yes, s.no)) do block
        steps = copy(block.steps)
        arm = Sweep(nested(b, block.steps, copy(parent)), inside_arm(w, forward, steps))
        made = Set{Symbol}(n for step in block.steps for n in results_of(step))
        # An arm that throws has no way back, and its error stands for every result.
        k = findfirst(a -> never(b, a), block.results)
        thrown = k === nothing ? nothing : block.results[k]
        if thrown === nothing
            foreach((a, c) -> c === nothing || give!(arm, a, c), block.results, cotangents)
            backwards!(arm, steps)
        end
        once || empty!(block.results)
        arm, made, thrown
    end
    reached = sort!(unique(Symbol[x for (arm, made) in arms for d in (arm.whole, arm.entries)
                                  for x in keys(d) if !(x in made)]))
    for x in reached, (index, outside) in places(arms, x, s.condition)
        T = index === nothing ? total_type(b.types[x]) : eltype(b.types[x])
        for ((arm, _, thrown), block) in zip(arms, (s.yes, s.no))
            part = thrown !== nothing ? thrown :
                index === nothing ? handed_out!(arm.b, x, total!(arm, x)) : number_at!(arm, T, x, index)
            push!(block.results, once || thrown !== nothing ? part : sized!(arm.b, part, block.sizes))
        end
        n = fresh!(b, string(x, "_bar"))
        b.types[n] = T
        index === nothing && is_array(T) && shaped_like!(b, n, x)
        push!(s.names, n)
        part = factor === nothing ? n : scaled_slope!(b, eltype(T), factor, n)
        index === nothing ? give!(w, x, part) : give_entry!(w, x, part, outside)
    end
    # An arm that only adds to the shadow of an array gives nothing, and still has to run.
    once || isempty(s.names) && isempty(stored_arrays((s,))) || push!(b.steps, s)
    w.inside === nothing || (w.inside.shadows.came_from[s] = forward)
    nothing
end

is_arithmetic(::typeof(scaled_slope)) = true
function scaled_slope!(b::Builder, T::Type, c, slope)
    minus, c = unsigned(b, c)
    part = over_entries!(b, scaled_slope, c, slope)
    minus ? negative!(b, T, part) : part
end

# What is known about sizes, without the arrays that are made behind the branch `s`:
# there one of these can stand for the size of an array before it.
function sizes_known_before(b::Builder, s::Choice)
    k = findlast(step -> step === s, b.steps)
    later = Set{Symbol}(n for step in @view b.steps[k:end] for n in results_of(step))
    parent = Dict{Symbol,Symbol}()
    for x in keys(b.parent)
        y = x
        while haskey(b.parent, y) && !(b.parent[y] in later)
            y = b.parent[y]
        end
        y === x || (parent[x] = y)
    end
    parent
end

# A block of its own with the same steps, to write more behind them.
again(s) = s
again(s::Choice) = Choice(copy(s.names), s.condition, again(s.yes), again(s.no))
again(block::Block) = Block(Any[again(s) for s in block.steps], copy(block.results), block.sizes)

# In front of an index: only the arm that runs where `condition` is `value` reads the
# entry. Where the other one runs, there may be no such entry.
struct InArm
    condition::Symbol
    value::Bool
end

# Where in `x` the arms' cotangents go, as the arms and as what is outside names it:
# single entries, or `nothing` for all of `x`.
function places(arms, x::Symbol, condition)
    found = Vector{Any}[]
    for (arm, made) in arms
        haskey(arm.whole, x) && return Any[(nothing, nothing)]
        for (c, index) in get(arm.entries, x, ())
            !is_update(c) && all(i -> atom_type(arm.b, i) <: Integer && !(i in made), index) || return Any[(nothing, nothing)]
            any(other -> same_place(other, index), found) || push!(found, index)
        end
    end
    map(found) do index
        reads = map(arms) do (arm, _, thrown)
            thrown !== nothing || any(((_, other),) -> same_place(other, index), get(arm.entries, x, ()))
        end
        index, all(reads) ? index : Any[InArm(condition, first(reads)); index]
    end
end

# `new` with `c` added to it at `index`.
function added(new, c, index)
    guard = first(index)
    guard isa InArm || return Expr(:call, GlobalRef(@__MODULE__, :add_at!), new, c, index...)
    runs = guard.value ? guard.condition : Expr(:call, GlobalRef(Base, :!), guard.condition)
    Expr(:call, GlobalRef(@__MODULE__, :add_if!), new, runs, c, index[2:end]...)
end

# What one branch gives to the entry of `x` at `index`, as a number of type `T`.
function number_at!(arm::Sweep, T::Type, x::Symbol, index)
    c = foldl((a, (c, place)) -> !same_place(place, index) ? a : a === nothing ? c : plus!(arm.b, T, a, c),
        get(arm.entries, x, ()); init = nothing)
    c === nothing ? zero(T) : c isa Number ? T(c) : atom_type(arm.b, c) === T ? c : write!(arm.b, of_kind, zero(T), c)
end
