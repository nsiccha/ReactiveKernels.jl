# Plates whose cells elementwise steps cannot express: a branch that each cell
# decides for itself, an entry of a matrix, a plate inside the plate, rows of
# several lengths. The cell is the body of a loop over the cells (`loops.jl`), which
# has the reverse.

"""
The cells of the plate `r` as one loop, which runs `recipes` in every pass. `values`
says what a cell starts from: an `Each` is read anew for each cell.
"""
function cells_in_a_loop!(b::Builder, r::Recipe, cell, values, recipes)
    id(v) = canon_id(cell.graph, v.id)
    each = [id(v) for v in cell.have if values[id(v)] isa Union{Each,Column}]
    array_of(a) = a isa Column ? a.each : a.name
    arrays = unique(Symbol[array_of(values[i]) for i in each])
    for x in arrays
        b.types[x] <: AbstractVector || refuse("a plate over a ", b.types[x], " whose cells take more than elementwise steps")
    end
    in_one_loop!(b, arrays, only_name(r)) do body, entry
        inside = copy(values)
        foreach(i -> inside[i] = entry[array_of(values[i])], each)
        foreach(q -> cell_recipe!(body, cell, inside, q), recipes)
        inside[id(only(cell.want))]
    end
end

"""
    in_one_loop!(value, builder, arrays, base) -> the name of an array made here

One loop over the entries of `arrays`, which have one length. `value(body, entry)`
writes the steps of one pass and gives what the new array holds there; `entry` has
the entry of each array. The builder has to be that of a region.
"""
function in_one_loop!(value, b::Builder, arrays, base)
    b.apart = b.in_cells = true
    parts = Dict{Symbol,Any}(x => entries!(b, x) for x in arrays[1:1])
    passes = first(parts[first(arrays)])
    for x in arrays[2:end]
        parts[x] = entries!(b, x)
        passes = write!(b, common_length, passes, columns_in(b, x) === nothing ? x : first(parts[x]); base = :n)
    end
    array = Ref{Any}(nothing)
    loop!(b, passes, Symbol[], Any[]) do body, k, _
        a = value(body, Dict{Symbol,Any}(x => last(parts[x])(body, k, :entry) for x in arrays))
        T = atom_type(body, a)
        T <: AbstractFloat && isconcretetype(T) || refuse("a plate whose cells give a ", T)
        # The array is made before the loop, by the time its entries' type is known.
        array[] = write!(b, zeros, type_name(T), passes; base)
        store!(body, array[], a, Any[k])
        Any[]
    end
    any_order!(b, last(b.steps))
    array[]
end

# A plate in the cell is a loop in the loop, in the same region: the gradient of what
# its cells read then adds to one array for all passes. Elementwise steps there would
# make arrays in every pass.
function cell_recipe!(b::Builder, cell, values, q::Recipe)
    recipe_kind(q) === :plate || return recipe!(b, cell, values, q)
    inputs = Any[values[canon_id(cell.graph, v.id)] for v in q.inputs]
    before = mark(b)
    try
        inner, start, like = cell_inputs(b, q, inputs)
        like === nothing && return recipe!(b, cell, values, q)
        cells, T = cells_in_a_loop!(b, q, inner, start, inner.recipes), valtype(only(q.outputs))
        values[canon_id(cell.graph, only(q.outputs).id)] =
            !isconcretetype(T) || atom_type(b, cells) === T ? cells : refuse("a ", atom_type(b, cells), " as a ", T)
    catch e
        # Without a gradient it can be any plate, and is called whole.
        e isa GradientError && !any(a -> is_active(b, a), inputs) || rethrow()
        take_back!(b, before)
        recipe!(b, cell, values, q)
    end
end

"The steps of `f.(args...)`, where `body` writes those of one entry: for all entries at once if that can be, else as a loop."
function for_each_entry!(body, b::Builder, ref, args, entries)
    before = mark(b)
    try
        each_entry!(body, b, ref, args, entries)
    catch e
        # In a plate the whole cell becomes the loop, and a loop holds no other statement.
        e isa GradientError && e.try_a_loop && !b.in_cells && !b.apart || rethrow()
        take_back!(b, before)
        try
            called_in_a_loop!(body, b, args)
        catch second
            second isa GradientError || rethrow()
            throw(e)
        end
    end
end

"""
`f.(args...)` over vectors, where `f` has steps that cannot run for all entries at
once, such as the side of a branch that throws for some: one loop, as for a plate.
`body` writes the steps of one entry.
"""
function called_in_a_loop!(body, b::Builder, args)
    # An array that is a constant of the module has no name whose entries could be read.
    all(a -> a isa Symbol || !is_array(atom_type(b, a)), args) || refuse("a loop over an array without a name")
    arrays = unique(Symbol[a for a in args if is_array(atom_type(b, a))])
    all(x -> b.types[x] <: AbstractVector, arrays) || refuse("a loop over the entries of matrices")
    name = region_of!(b, Any[:v]) do inner
        in_one_loop!(inner, arrays, :v) do pass, entry
            body(pass, Any[a isa Symbol ? get(entry, a, a) : a for a in args])
        end
    end
    shaped_like!(b, name, first(arrays))
end

# Rows, of one length or of several, are data: nothing but their entries is read.
function entries!(b::Builder, x::Symbol)
    (eltype(b.types[x]) <: Number || columns_in(b, x) !== nothing) && return each_entry!(b, x)
    write!(b, length, x; base = :n), (body, k, base) -> write!(body, getindex, x, k; base)
end
