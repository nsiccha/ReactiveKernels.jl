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
        value isa Symbol && is_array(b.types[value]) && (b.parent[name] = size_name(b, value))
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
    elseif head === :local
        assigned = filter(a -> Meta.isexpr(a, :(=), 2), args)
        return foldl((check, a) -> both!(b, check, lower_statement!(b, s, a)), assigned; init = nothing)
    elseif head === :for || head === :while
        return lower_loop!(b, s, ex)
    elseif head in (:call, :ref) || head === :. && length(args) == 2 && Meta.isexpr(args[2], :tuple)
        before = length(b.steps)
        result = lower!(b, s, ex)
        never(b, result) && return result
        steps = b.steps[before+1:end]
        # What it does beside its result would be lost.
        foreach(step -> only_gives_its_result(b, step), steps)
        # A call that was written before is found again, so what the result reads counts too.
        needed = live(Block(b.steps, Any[result]))
        return any(step -> can_throw(b, step), needed) ? write!(b, after, nothing, result; base = :check) : nothing
    end
    # `x = for ... end` gives `x` the check of the loop.
    result = lower!(b, s, ex)
    result isa Symbol && (never(b, result) || b.types[result] === Nothing) ? result : nothing
end

# What the compiler knows about a step. A dotted one makes a new array and else does
# what its function does with the entries.
effects(b::Builder, s::Statement) = Base.infer_effects(s.f,
    Tuple{(s.dotted && is_array(T) ? eltype(T) : T for T in (atom_type(b, a) for a in s.args))...})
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
        result = value ? lower!(arm, inside, ex) : lower_statement!(arm, inside, ex)
        (; b = arm, names = inside.names, result)
    end
    foreach(arm -> only_computes(arm.b.steps), arms)
    # What the arms give, one pair of atoms for each name of the branch.
    names, pairs = Symbol[], Any[]
    foreach(arm -> remember_sizes!(b, arm.b), arms)
    function give(base, atoms)
        if any(a -> a isa Parts, atoms)
            # Each part of a tuple is a result of its own.
            any(a -> never(b, a), atoms) || same_parts(atoms...) ||
                refuse("a branch that gives a tuple written there or one that was made elsewhere")
            whole = atoms[1] isa Parts ? atoms[1] : atoms[2]
            of(a, k) = a isa Parts ? a.atoms[k] : a
            return like(whole, Any[give(name, map(a -> of(a, k), atoms)) for (k, name) in enumerate(part_names(base, whole))])
        end
        # In the cell of a plate, one arm can give the same in every cell.
        cells = findfirst(a -> a isa Each, atoms)
        every = cells === nothing ? nothing : size_name(b, atoms[cells].name)
        every === nothing || (atoms = map((arm, a) -> never(b, a) ? a : in_all_cells!(arm.b, a, every), arms, atoms))
        types = Type[atom_type(b, a) for a in atoms]
        T = types[1] === Union{} ? types[2] : types[1]
        name = fresh!(b, base)
        b.types[name] = T
        b.forward && carries(T) && any(a -> is_active(b, a), atoms) && push!(b.active, name)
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

function hand_back!(w::Sweep, s::Choice)
    b = w.b
    results = findall(n -> has_cotangent(w, n), s.names)
    if w.inside === nothing && length(results) == 1 && is_number(b.types[s.names[only(results)]])
        partials_beside!(w, s, only(results)) && return
    end
    cotangents = Any[k in results ? total!(w, s.names[k]) : nothing for k in eachindex(s.names)]
    arms = map(block -> arm_backwards(w, s, block, cotangents), (s.yes, s.no))
    reached = sort!(unique(Symbol[x for arm in arms for d in (arm.sweep.whole, arm.sweep.entries)
                                  for x in keys(d) if !(x in arm.made)]))
    # An arm that only adds to the shadow of an array gives nothing, and still has to run.
    isempty(reached) && all(arm -> isempty(stored_arrays(arm.sweep.b.steps)), arms) && return
    blocks = map(arms, (s.yes, s.no)) do arm, block
        inside = arm.sweep.b
        Block(inside.steps, Any[arm.throws !== nothing ? arm.throws :
            sized!(inside, of_type!(inside, x, total!(arm.sweep, x)), block.sizes) for x in reached])
    end
    names = Symbol[fresh!(b, string(x, "_bar")) for x in reached]
    for (x, n) in zip(reached, names)
        b.types[n] = b.types[x]
        is_array(b.types[x]) && (b.parent[n] = size_name(b, x))
    end
    push!(b.steps, Choice(names, s.condition, blocks...))
    foreach((x, n) -> give!(w, x, n), reached, names)
end

# One arm run again and then backwards. An arm that throws has no way back.
function arm_backwards(w::Sweep, s::Choice, block::Block, cotangents)
    b = w.b
    inside = nested(b)
    append!(inside.steps, block.steps)
    sweep = Sweep(inside, inside_arm(w, s, block))
    k = findfirst(a -> never(b, a), block.results)
    if k === nothing
        foreach((a, c) -> give!(sweep, a, c), block.results, cotangents)
        backwards!(sweep, block.steps)
    end
    (; sweep, throws = k === nothing ? nothing : block.results[k],
       made = Set{Symbol}(n for step in block.steps for n in results_of(step)))
end

"""
The branch gives one number, and only numbers reach it: then its arms can give the
derivatives beside the value, and the way back is a product. Neither the condition
nor the arm runs twice. `false` where that is not so, with nothing changed.
"""
function partials_beside!(w::Sweep, s::Choice, k::Int)
    b = w.b
    place = findfirst(step -> step === s, b.steps)
    place === nothing && return false
    T = b.types[s.names[k]]
    seed = Any[j == k ? 1 : nothing for j in eachindex(s.names)]
    arms = map(block -> arm_backwards(w, s, block, seed), (s.yes, s.no))
    # A number, or an entry of an array at a place that is known outside and that
    # is read whichever arm runs.
    reached = Any[]
    for arm in arms
        for x in keys(arm.sweep.whole)
            x in arm.made && continue
            is_number(b.types[x]) || return false
            push!(reached, (x, nothing))
        end
        for (x, entries) in arm.sweep.entries
            x in arm.made && continue
            for (c, index) in entries
                is_number(atom_type(b, c)) && all(i -> is_number(atom_type(b, i)) && !(i in arm.made), index) || return false
                push!(reached, (x, index))
            end
        end
    end
    unique!(reached)
    # An entry that one arm alone reads may not be there when the other one runs.
    for (x, index) in reached, arm in arms
        index === nothing || arm.throws !== nothing ||
            any(((_, read),) -> read == index, get(arm.sweep.entries, x, ())) || return false
    end
    sort!(reached; by = string)
    blocks = map(arms, (s.yes, s.no)) do arm, block
        inside = arm.sweep.b
        partials = map(reached) do (x, index)
            X = eltype(b.types[x])
            arm.throws === nothing || return arm.throws
            parts = index === nothing ? get(arm.sweep.whole, x, Any[]) :
                Any[c for (c, i) in get(arm.sweep.entries, x, ()) if i == index]
            isempty(parts) && return zero(X)
            p = foldl((a, c) -> plus!(inside, X, a, c), parts)
            p isa Number ? X(p) : of_number!(inside, X, p)
        end
        Block(inside.steps, Any[block.results; partials], block.sizes)
    end
    names = Symbol[fresh!(b, string("d_", s.names[k], "_", x)) for (x, _) in reached]
    foreach(((x, _), n) -> b.types[n] = eltype(b.types[x]), reached, names)
    b.steps[place] = Choice(Symbol[s.names; names], s.condition, blocks...)
    c = total!(w, s.names[k])
    for ((x, index), n) in zip(reached, names)
        c_x = times!(b, T, c, n)
        index === nothing ? give!(w, x, c_x) : give_entry!(w, x, c_x, index)
    end
    true
end
of_number!(b::Builder, T::Type, p) = atom_type(b, p) === T ? p :
    write!(b, convert, GlobalRef(parentmodule(T), nameof(T)), p)
