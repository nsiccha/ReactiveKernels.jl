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
    cell = Builder(b.mod, copy(b.types), copy(b.active), b.bindings, Dict{Symbol,Any}(), Set{Symbol}(),
        b.used, Calls(), Dict{Symbol,Symbol}(), Dict{Symbol,Symbol}(), Tuple{Symbol,Symbol}[], Any[], true)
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
    here(a) = a isa Symbol ? get(meaning, a, a) : a
    q = quiet(b)
    lifted!(q, cell, live(Block(cell.steps, Any[result; filter(!isnothing, partials)])), meaning, args)
    value = over_all!(q, here(result), args)
    value isa Symbol && !(value in args) || (value = over_entries!(q, identity, value))
    known!(b, value, ref, args, Any[here(p) for p in partials])
end

# The value of `f.(x, y)` has an entry for each of `x` and `y`, also where `f` does not read them.
function over_all!(b::Builder, value, args)
    for a in args
        a isa Symbol && is_array(atom_type(b, a)) || continue
        value isa Symbol && is_array(b.types[value]) && size_name(b, value) === size_name(b, a) && continue
        value = over_entries!(b, after, value, a)
    end
    value
end

"The steps of one entry, each over all entries. `meaning` says what a name of the entry's steps is here."
function lifted!(b::Builder, cell::Builder, steps, meaning, args; chosen::Bool = false)
    # Not every target has arrays of tuples. A call that gives several values is
    # written where one of them is read, so that it runs inside that loop.
    here(a) = a isa Symbol ? there(get(meaning, a, a)) : a
    there(a) = a
    there(s::Statement) = call!(b, s.f, s.ref, s.args; dotted = true)
    for s in steps
        if s isa Statement
            any(a -> is_array(atom_type(cell, a)), s.args) && refuse("an array inside a function that runs over entries")
            chosen && can_throw(cell, s) &&
                refuse("a branch inside a function that runs over entries, where ", show_call(s.ref, false), " can throw")
            operands = Any[here(a) for a in s.args]
            meaning[s.name] = cell.types[s.name] <: Tuple ? Statement(s.name, s.f, s.ref, operands, true) :
                call!(b, s.f, s.ref, operands; dotted = true)
        elseif is_number(atom_type(b, here(s.condition)))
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
