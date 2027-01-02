# A call with a dot whose derivative takes several steps: the steps of one entry,
# each of them over all entries.

"""
    each_entry!(body, builder, ref, args, entries) -> the result's atom

`f.(args...)`, where `body(cell, operands)` writes the steps of `f` for one entry
into the builder `cell`, and `entries` are the operands' types there. The
derivatives of one entry are written first. Where the body has a branch, it then
chooses between finished derivatives, as only that of the arm that is taken has
to be a number.
"""
function each_entry!(body, b::Builder, ref, args, entries)
    # Julia takes a tuple or a `Ref` under a dot apart in its own way. This check stays the
    # first: `for_each_entry!` tries a loop only for what has passed it.
    all(a -> (T = atom_type(b, a); is_array(T) || is_number(T) || T <: Union{Type,Function}), args) ||
        refuse(show_call(ref, true), " runs over something that is neither a number nor an array")
    args = Any[named_array!(b, a) for a in args]
    cell = Builder(b.mod, b.types, copy(b.active), b.bindings, Dict{Symbol,Any}(), Set{Symbol}(),
        b.used, b.held, Calls(), Dict{Symbol,Symbol}(), Dict{Symbol,Symbol}(), Tuple{Symbol,Symbol}[], Any[], true, b.apart, b.in_cells)
    meaning = Dict{Symbol,Any}()
    operands = Any[]
    for (a, T) in zip(args, entries)
        if a isa Symbol && is_array(b.types[a])
            x = fresh!(b, string(a, "_entry"))
            cell.types[x] = T
            is_active(b, a) && push!(cell.active, x)
            meaning[x] = a
            push!(operands, x)
        else
            push!(operands, a)
        end
    end
    result = body(cell, operands)
    result isa Parts && refuse("a function that gives several values for every entry")
    never(cell, result) && refuse("a function that always throws")
    any(s -> s isa Region, cell.steps) && refuse("a loop inside a function that runs over entries")
    here(a) = a isa Symbol ? get(meaning, a, a) : a
    if all(s -> s isa Statement, cell.steps)
        # Without a branch each step over all entries has its own derivative.
        lifted!(b, cell, live(Block(cell.steps, Any[result])), meaning, args)
        return over_all!(b, here(result), args)
    end
    partials = Any[nothing for _ in args]
    if is_active(cell, result)
        cell.forward = false
        w = Sweep(cell)
        give!(w, result, 1)
        backwards!(w, copy(cell.steps))
        for (k, x) in enumerate(operands)
            is_active(cell, x) && !(x in operands[1:k-1]) || continue
            p = total!(w, x)
            partials[k] = p === nothing ? 0 : p
        end
    end
    q, before = quiet(b), length(b.steps)
    lifted!(q, cell, live(Block(cell.steps, Any[result; filter(!isnothing, partials)])), meaning, args)
    value = over_all!(q, here(result), args)
    known!(b, own_name!(b, value, before), ref, args, Any[here(p) for p in partials])
end

# An array that is a constant of a module, or stands in the source itself, has entries and a size as
# others do. For that it needs a name.
named_array!(::Builder, a) = a
named_array!(b::Builder, a::AbstractArray) = bound!(b, :array, a)
named_array!(b::Builder, a::QuoteNode) = a.value isa AbstractArray ? bound!(b, :array, a.value) : a
function named_array!(b::Builder, a::GlobalRef)
    is_array(atom_type(b, a)) || return a
    isconst(a.mod, a.name) || refuse("`", a.name, "`, an array that is a global variable and no constant; hand it in as an input")
    bound!(b, a.name, getglobal(a.mod, a.name))
end

# The value of `f.(x, y)` has an entry for each of `x` and `y`, also where `f` does not read them.
function over_all!(b::Builder, value, args)
    for a in args
        a isa Symbol && is_array(atom_type(b, a)) || continue
        value isa Symbol && is_array(b.types[value]) && size_name(b, value) === size_name(b, a) && continue
        # Where a gradient flows, the step also has the sizes compared.
        value isa Symbol && !is_active(b, value) && runs_over(b, value, a) && continue
        value = over_entries!(b, after, value, a)
    end
    no_range!(b, value)
end

# Whether `value` comes from dotted calls over `a`, so that it has an entry for each of `a`.
function runs_over(b::Builder, value::Symbol, a::Symbol)
    open, seen = Symbol[value], Set{Symbol}()
    while !isempty(open)
        x = pop!(open)
        x === a && return true
        x in seen && continue
        push!(seen, x)
        s = get(b.definitions, x, nothing)
        s isa Statement && s.dotted && append!(open, (y for y in s.args if y isa Symbol))
    end
    false
end

# Whether one call can stand for a call at every entry, and for none.
function runs_once(b::Builder, s::Statement)
    e = effects(b, s)
    s.f in ALWAYS_THE_SAME && !can_throw(b, s) || all(ok -> ok(e), (Core.Compiler.is_consistent,
        Core.Compiler.is_effect_free, Core.Compiler.is_nothrow, Core.Compiler.is_terminates))
end
# A call of numbers alone gives the same for every entry, as `log(s)` with one `s` for all of
# them does. If it can throw, it may run only where there is an entry: a branch before the
# entries runs it once. `nothing` where it is not known to be the same each time.
function once_for_all!(b::Builder, cell::Builder, s::Statement, operands, args)
    T, e = cell.types[s.name], effects(cell, s)
    same_each_time = all(ok -> ok(e), (Core.Compiler.is_consistent, Core.Compiler.is_effect_free, Core.Compiler.is_terminates))
    arrays = Symbol[a for a in args if a isa Symbol && is_array(b.types[a])]
    # `Union{}`, the type of a call that always throws, is a number type to Julia too.
    !b.in_cells && same_each_time && !isempty(arrays) && T !== Union{} && is_number(T) && one(T) isa T || return nothing
    some = nested(b)
    value = call!(some, s.f, s.ref, operands)
    name = fresh!(b, s.name)
    b.types[name] = atom_type(b, value)
    is_active(b, value) && push!(b.active, name)
    # An entry beside none is no entry.
    none = foldl((c, a) -> write!(b, ifelse, c, true, write!(b, isempty, a)), arrays[2:end]; init = write!(b, isempty, arrays[1]))
    push!(b.steps, Choice(Symbol[name], none, Block(Any[], Any[one(T)]), Block(some.steps, Any[value], some.sizes)))
    name
end
function for_every_entry!(b::Builder, s::Statement, operands, args)
    k = findfirst(a -> is_number(atom_type(b, a)), operands)
    k === nothing && refuse("a function that runs over entries, where ", show_call(s.ref, false), " reads none of them")
    Any[operands[1:k-1]..., over_all!(b, operands[k], args), operands[k+1:end]...]
end

"""
A call that gives a tuple for every entry. Not every target has arrays of tuples:
one loop over vectors fills an array for each part. For other arrays, and in the
cell of a plate, the call is written where a part is read, and runs again there.
"""
function several!(b::Builder, s::Statement, operands, T::Type, args)
    arrays = Symbol[a for a in operands if a isa Symbol && is_array(b.types[a])]
    isempty(arrays) && return call!(b, s.f, s.ref, operands)
    !b.in_cells && all(a -> b.types[a] <: AbstractVector, arrays) && isconcretetype(T) && all(is_number, fieldtypes(T)) ||
        return (refuse_dots_of_the_authors(b, s.f, Any[atom_type(b, a) for a in operands]); Statement(s.name, s.f, s.ref, operands, true))
    # A loop reads by place, so the sizes are compared in front of it.
    sizes = Tuple{Symbol,Symbol}[(size_name(b, arrays[1]), size_name(b, a)) for a in arrays[2:end]]
    n = sized!(b, write!(b, length, arrays[1]; base = :n), filter!(((x, y),) -> x !== y, sizes))
    bases = Symbol[Symbol(s.name, "_", k) for k in 1:fieldcount(T)]
    parts = filled!(b, bases, fieldtypes(T), n) do body, k
        both = call!(body, s.f, s.ref, Any[a in arrays ? write!(body, getindex, a, k) : a for a in operands])
        Any[write!(body, getindex, both, j) for j in 1:fieldcount(T)]
    end
    foreach(a -> shaped_like!(b, a, arrays[1]), parts.atoms)
    parts
end

# Whether both arms only work out answers of yes or no, and cannot throw. An array of them for
# each arm would be made anew in each call, and an answer has no slope.
only_asks(cell::Builder, s::Choice) = all(n -> cell.types[n] === Bool, s.names) &&
    all(block -> all(step -> step isa Statement && !can_throw(cell, step), live(block)), (s.yes, s.no))

"The steps of one entry, each over all entries. `meaning` says what a name of the entry's steps is here."
function lifted!(b::Builder, cell::Builder, steps, meaning, args; chosen::Bool = false)
    here(a) = a isa Symbol ? there(get(meaning, a, a)) : a
    there(a) = a
    there(s::Statement) = over_all(s, s.args)
    function over_all(s, operands)
        is_literal(s.f, operands) && refuse_dots_of_the_authors(b, by_julia(s.f, operands, Any[atom_type(b, a) for a in operands])...)
        call!(b, s.f, s.ref, operands; dotted = true, by_entry = true)
    end
    for s in steps
        # What asks for the type that stands there. In a loop it is asked for the entries that Julia would run.
        s isa Written && refuse_without_loop("a field without a full type, read inside a function that runs over entries")
        if s isa Statement
            any(a -> is_array(atom_type(cell, a)), s.args) && refuse("an array inside a function that runs over entries")
            chosen && can_throw(cell, s) &&
                refuse_without_loop("a branch inside a function that runs over entries, where ", show_call(s.ref, false), " can throw")
            operands = Any[here(a) for a in s.args]
            if s.f === getindex && operands[1] isa Parts
                meaning[s.name] = part(operands...)
                continue
            end
            # Julia calls nothing for arrays without entries.
            if !(any(a -> is_array(atom_type(b, a)), operands) || runs_once(cell, s))
                once = once_for_all!(b, cell, s, operands, args)
                once === nothing || (meaning[s.name] = once; continue)
                operands = for_every_entry!(b, s, operands, args)
            end
            meaning[s.name] = cell.types[s.name] <: Tuple ? several!(b, s, operands, cell.types[s.name], args) :
                over_all(s, operands)
        elseif is_number(atom_type(b, here(s.condition))) && !only_asks(cell, s)
            # One arm for all entries.
            blocks = map((s.yes, s.no)) do block
                arm = nested(b)
                lifted!(arm, cell, live(block), meaning, args; chosen)
                Block(arm.steps, Any[over_all!(arm, here(a), args) for a in block.results], arm.sizes)
            end
            names = Symbol[fresh!(b, n) for n in s.names]
            for (k, n) in enumerate(names)
                b.types[n] = atom_type(b, blocks[1].results[k])
                b.types[n] === atom_type(b, blocks[2].results[k]) || refuse("a branch that gives arrays of two types")
                like = findfirst(a -> a isa Symbol && is_array(b.types[a]), args)
                b.parent[n] = size_name(b, args[like])
                note_axes!(b, n, Any[block.results[k] for block in blocks])
                meaning[s.names[k]] = n
            end
            push!(b.steps, Choice(names, here(s.condition), blocks...))
        else
            # Both arms run for every entry.
            foreach(block -> lifted!(b, cell, live(block), meaning, args; chosen = true), (s.yes, s.no))
            for (k, name) in enumerate(s.names)
                meaning[name] = over_entries!(b, ifelse, here(s.condition), here(s.yes.results[k]), here(s.no.results[k]))
            end
        end
    end
end
