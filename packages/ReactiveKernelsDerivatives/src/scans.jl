# A `scan` is a loop whose step is a kernel of its own: from the carried value and
# one entry of each sequence it makes the next carried value and an output. It is
# taken apart into the `Loop` of `loops.jl`, so it has no reverse of its own.

"""
    scan!(builder, recipe, inputs) -> output

The steps of the scan `recipe`. Its sequences must have the same axes, as in the
scan itself. The array of outputs is as long as they are, and one longer with the
initial value first when the scan was written with `include_init = true`.
"""
function scan!(b::Builder, r::Recipe, inputs)
    scan = scan_parts(r)
    scan.history && refuse("a scan that reads all of its earlier outputs")
    for q in scan.plan.recipes
        statement = recipe_statement(q)
        recipe_kind(q) === :ordinary && (statement === nothing || !has_loop(statement.source) && !has_sum_from(statement.source)) ||
            refuse("a scan with a loop in its step")
    end
    seed, each, shared = first(inputs), inputs[scan.each], inputs[scan.shared]
    all(a -> atom_type(b, a) <: Union{Number,AbstractVector{<:Number},Matrix{<:Number}}, leaves(seed)) || refuse("a scan that carries a ", atom_type(b, seed))
    scan.includes_init && is_array(atom_type(b, seed)) && refuse("a scan with `include_init` that carries a vector")
    scan.includes_init && seed isa Parts && refuse("a scan with `include_init` that carries a tuple")
    refuse_own_positions(b, each)
    gives_vectors = Ref(false)
    outputs = region_of!(b, Any[only_name(r)]) do inner
        parts = [each_entry!(inner, x) for x in each]
        passes = first(first(parts))
        # The rows of a matrix are counted by the matrix: JavaScript has no `eachrow`.
        for (x, (n, _)) in zip(each[2:end], parts[2:end])
            passes = write!(inner, common_length, passes, columns_in(inner, x) === nothing ? x : n; base = :n)
        end
        out, first_type = Ref{Any}(nothing), Ref{Any}(nothing)
        loop!(inner, passes, leaf_names(:carry, seed), leaves(seed)) do body, k, inside
            values = Dict{Any,Any}(zip(scan.have, Any[with_leaves(seed, inside); [entry(body, k, :x) for (_, entry) in parts]; shared]))
            foreach(q -> recipe!(body, scan.plan, values, q), scan.plan.recipes)
            next, output = values[scan.want[1]], values[scan.want[2]]
            T = atom_type(b, output)
            # The first time, the carry has the type of `init`. The scan makes its array for what the step gives then.
            first_type[] === nothing && (first_type[] = T)
            first_type[] === T || refuse("a scan whose first output is a ", first_type[], " and the next one a ", T, "; give `init` the type of the carry")
            if T <: AbstractVector{<:Number} && isbitstype(eltype(T)) && output isa Symbol
                # Side by side in one matrix, as the vectors that it carries.
                scan.includes_init && refuse("a scan with `include_init` whose output is a vector")
                # The columns hold the entries of a range or a sparse vector, which computes in another way.
                copies_plainly(b, T) || refuse("a scan whose output is a ", T, "; `collect` makes a vector of it")
                gives_vectors[] = true
                n = length_of!(inner, body, output, Any[leaves(seed); shared])
                array = out[] = write!(inner, columns, type_name(eltype(T)), n, passes; base = only_name(r))
                put_where_made!(body, array, output, k) || put_column!(body, array, output, k)
                same_parts(next, seed) || refuse("a scan that carries a ", atom_type(b, seed), " and then a ", atom_type(b, next))
                return leaves(next)
            end
            is_number(T) || refuse("a scan whose output is a ", T)
            scan.includes_init && (T = promote_type(T, atom_type(b, seed)))
            # The array is made before the loop, by the time its entries' type is known.
            size = scan.includes_init ? write!(inner, +, passes, 1) : passes
            array = out[] = write!(inner, zeros, type_name(T), size; base = only_name(r))
            scan.includes_init && store!(inner, array, seed, Any[1])
            store!(body, array, output, Any[scan.includes_init ? write!(body, +, k, 1) : k])
            same_parts(next, seed) || refuse("a scan that carries a ", atom_type(b, seed), " and then a ", atom_type(b, next))
            leaves(next)
        end
        out[]
    end
    # The scan gives a list of vectors. What reads them reads the columns of the matrix.
    gives_vectors[] ? columns!(b, eachcol, outputs) : outputs
end

"""
The length of the vector `x` of the pass `body`, written by `b` in front of the loop: that of one of
the arrays `outside`, or how many columns or rows a matrix has.
"""
function length_of!(b::Builder, body::Builder, x::Symbol, outside)
    root = size_name(body, x)
    for a in outside
        a isa Symbol && atom_type(b, a) <: AbstractVector && size_name(body, a) === root && return write!(b, length, a; base = :n)
    end
    d = get(body.definitions, root, nothing)
    if d isa Statement && d.f === view && length(d.args) == 3 && atom_type(b, d.args[1]) <: Matrix && !(d.args[1] in names_made(body.steps))
        axis = findfirst(i -> atom_type(b, i) === Colon, d.args[2:3])
        axis === nothing || return write!(b, size, d.args[1], axis; base = :n)
    end
    refuse("a scan whose output is a vector with a length that is only known in its step")
end

"A scan runs over the positions `eachindex(each...)`, which are counted here. A method of the author's can give them in another order."
function refuse_own_positions(b::Builder, each)
    isempty(own_ways(b)) && return
    for types in Iterators.product((Base.uniontypes(julias_type(b, x)) for x in each)...)
        refuse_an_own_way(b, eachindex, typeof(identity), collect(Any, types))
        foreach(T -> steps_through(b, T), Base.uniontypes(Base.promote_op(eachindex, types...)))
    end
end
