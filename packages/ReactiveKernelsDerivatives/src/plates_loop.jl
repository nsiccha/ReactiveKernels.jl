# Plates whose cells elementwise steps cannot express: a branch that each cell
# decides for itself, an entry of a matrix, a plate inside the plate, rows of
# several lengths. The cell is the body of a loop over the cells (`loops.jl`), which
# has the reverse.

"""
The cells of the plate `r` as one loop, which runs `recipes` in every pass. `values`
says what a cell starts from: an `Each` is read anew for each cell, or computed there if its
array is one of `in_pass`.
"""
function cells_in_a_loop!(b::Builder, r::Recipe, cell, values, recipes; in_pass = Symbol[])
    id(v) = canon_id(cell.graph, v.id)
    each = [id(v) for v in cell.have if values[id(v)] isa Union{Each,Column}]
    array_of(a) = a isa Column ? a.each : a.name
    arrays = unique(Symbol[array_of(values[i]) for i in each])
    for x in arrays
        b.types[x] <: AbstractVector || refuse("a plate over a ", b.types[x], " whose cells take more than elementwise steps")
    end
    in_one_loop!(b, arrays, only_name(r); in_pass) do body, entry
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
the entry of each array. The builder has to be that of a region. The arrays `in_pass` are not
read: each pass computes their entries from those of the arrays behind them.
"""
function in_one_loop!(value, b::Builder, arrays, base; in_pass = Symbol[])
    b.apart = b.in_cells = true
    computed = filter(in(in_pass), arrays)
    read = Symbol[]
    for x in arrays, y in (x in computed ? arrays_behind(b, x) : Symbol[x])
        y in read || push!(read, y)
    end
    parts = Dict{Symbol,Any}(x => entries!(b, x) for x in read[1:1])
    passes = first(parts[first(read)])
    for x in read[2:end]
        parts[x] = entries!(b, x)
        passes = write!(b, common_length, passes, columns_in(b, x) === nothing ? x : first(parts[x]); base = :n)
    end
    array = Ref{Any}(nothing)
    loop!(b, passes, Symbol[], Any[]) do body, k, _
        body.definitions[k] = AnyOrder(read; computes = !isempty(computed))
        entry = Dict{Symbol,Any}(x => last(parts[x])(body, k, :entry) for x in read)
        foreach(x -> entry[x] = entry_behind!(body, x, entry), computed)
        a = value(body, entry)
        isempty(computed) || is_arithmetic_alone(body.steps) || refuse("a mean that is computed beside a call of a function")
        T = atom_type(body, a)
        T <: AbstractFloat && isconcretetype(T) || refuse("a plate whose cells give a ", T)
        # The array is made before the loop, by the time its entries' type is known.
        array[] = write!(b, zeros, type_name(T), passes; base)
        store!(body, array[], a, Any[k])
        Any[]
    end
    array[]
end

# --- an array that only the loop reads ------------------------------------------------------

# With `mean = a .+ b .* x`, a loop over the entries of `mean` writes a slope for each of them
# into an array, and those of `a` and `b` are sums over it: several passes over the rows, where
# the density makes one. If the pass computes its entry of `mean` itself, the gradient flows
# into numbers alone, and the loop adds up their slopes as it goes.
# This pays where a row is arithmetic alone. Where it calls a function the array stays. Timed in turns on a
# loaded Zen 5 with Julia 1.12, six copies of each program, at 1,000 and at 10,000 rows, one loop took 0.64 and 0.47
# times as long for a normal law, but 1.07 and 1.17 times for a Poisson law (`loggamma`), with three columns 1.24 and
# 1.23 times. With a scale for each row (`log`) it took 1.06 and 1.09 times, with an `exp` in a branch 1.09 and 1.06,
# and with three columns there 0.82 and 0.81. A student t law (`log1p`) took 0.38 and 0.42 times: its program with the
# array computes `exp` of the log scale in every row, a gap in the core (row `180olkp`).

"""
Whether the `steps` of a pass are arithmetic alone, also in their branches. What is not known here counts as a call
of a function, and so do `exp`, `sqrt` and `logistic`.
"""
function is_arithmetic_alone(steps)
    alone = true
    each_step(steps) do s
        s isa Statement || return
        alone &= is_arithmetic(s.f) && !is_one_of(s.f, (exp, sqrt, logistic)) || s.f === getindex || s.f === (^) && last(s.args) isa Integer
    end
    alone
end

"How many times the steps of `b` read `x`."
reads_of(b::Builder, x::Symbol) = (uses = Dict{Symbol,Int}(); foreach(s -> count_names!(uses, s), b.steps); get(uses, x, 0))

"""
The arrays among the `inputs` of the plate `r` whose entries its loop may compute itself. They
are made of sums, differences, products and quotients of data and of numbers that the gradient
flows through, and nothing but this plate reads them. The loop takes them only if its cells are
arithmetic alone (`is_arithmetic_alone`). In 32 bits the array stays: a running sum
of the slopes has fewer digits than the `sum` over an array of them. Behind them are at most
`COLUMNS_IN_A_PASS` arrays of data.
"""
function made_in_a_pass(b::Builder, p, values, r::Recipe, inputs)
    outputs = [v for q in p.recipes for v in q.outputs]
    # Another value of the plan can have the same steps behind it, also one that is read later.
    alone(x) = all(v -> get(values, canon_id(p.graph, v.id), nothing) !== x || read_by_one(p, values, v), outputs)
    made = Symbol[x for (v, x) in zip(r.inputs, inputs) if x isa Symbol && is_active(b, x) && is_array(b.types[x]) &&
        read_by_one(p, values, v) && from_numbers(alone, b, x, 0)]
    length(unique(Symbol[y for x in made for y in arrays_behind(b, x)])) <= COLUMNS_IN_A_PASS ? made : Symbol[]
end
# Instructions for a row, counted on a Zen 3 for a normal density over 4,340 rows, on Julia 1.10 and 1.12. The passes
# with an array in between are counted with their long dotted lines split, so that Julia runs several entries at a time:
# at four columns one loop takes no more than they do (8.4 to 8.5, 8.1 to 9.6), at five it takes more (10.5 to 9.3, 12.2
# to 11.4). While the core does not split these lines, the passes over five to nine columns take 28 to 57.
const COLUMNS_IN_A_PASS = 4
function from_numbers(alone, b::Builder, x::Symbol, reads::Int)
    s = get(b.definitions, x, nothing)
    s isa Statement && s.dotted && is_one_of(s.f, (+, -, *, /)) && b.types[x] === Vector{Float64} || return false
    any(step -> step === s, b.steps) && reads_of(b, x) == reads && alone(x) || return false
    all(s.args) do a
        T = atom_type(b, a)
        # Data stays as it is, also what is computed from it: an array of one entry can stand beside others there.
        is_active(b, a) || return is_number(T) || a isa Symbol && T <: AbstractVector{<:Number}
        T === Float64 || is_array(T) && from_numbers(alone, b, a, 1)
    end
end
is_made_of_more(b::Builder, a) = is_active(b, a) && is_array(b.types[a])
"The arrays of data that the entries of `x` are computed from."
arrays_behind(b::Builder, x::Symbol) = Symbol[y for a in (b.definitions[x]::Statement).args if is_array(atom_type(b, a))
    for y in (is_made_of_more(b, a) ? arrays_behind(b, a) : Symbol[a])]
"The steps that give the entry of `x` in this pass, from the `entry` of each array behind it."
function entry_behind!(body::Builder, x::Symbol, entry)
    s = body.definitions[x]
    args = Any[!(a isa Symbol) || !is_array(body.types[a]) ? a : is_made_of_more(body, a) ? entry_behind!(body, a, entry) : entry[a] for a in s.args]
    call!(body, s.f, s.ref, args; base = x, as_written = true)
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

# Whether one loop with running sums does better for a sum than the steps from `before` on,
# which take a pass each with an array in between: a branch that all entries share is among
# them, and the gradient flows into numbers alone. The slope of an array would be written in
# the loop, which Julia then does not run several entries at a time.
sums_in_one_loop(b::Builder, args, before) = !b.in_cells && !b.apart &&
    !any(a -> is_active(b, a) && is_array(atom_type(b, a)), args) &&
    any(@view b.steps[length(before.steps)+1:end]) do s
        s isa Choice ? any(n -> is_array(b.types[n]), s.names) :
            s isa Statement && s.f === ifelse && s.dotted && is_number(atom_type(b, s.args[1]))
    end

# Whether `x` is a dotted call, or a name for one, that nothing but this place reads.
dotted_for_this(s::Scope, x) = false
function dotted_for_this(s::Scope, x::Expr)
    Meta.isexpr(x, :., 2) && return Meta.isexpr(x.args[2], :tuple)
    # As Julia's lowering writes it.
    Meta.isexpr(x, :call) && (x.args[1] === Base.broadcasted || x.args[1] === Base.materialize && dotted_for_this(s, x.args[2]))
end
function dotted_for_this(s::Scope, x::Symbol)
    s.body === nothing && return false
    x in s.only_here && return mentions(s.body, x) == 1
    given = assigned_to(s.body, x)
    length(given) == 1 && mentions(s.body, x) == 2 && dotted_for_this(s, only(given))
end
mentions(ex, x::Symbol) = ex isa Expr ? sum(Int[mentions(a, x) for a in ex.args]) : ex === x ? 1 : 0
# What the statements of blocks assign to `x`. The value of any other assignment, as in
# `a = x = f.(y)` or at the end of a block, can be read without the name.
function assigned_to(ex, x::Symbol)
    ex isa Expr || return Any[]
    args = filter(a -> !(a isa LineNumberNode), ex.args)
    Any[a for (k, e) in enumerate(args) for a in (ex.head === :block && k < length(args) && Meta.isexpr(e, :(=), 2) && e.args[1] === x ?
        Any[e.args[2]] : assigned_to(e, x))]
end

# Whether one recipe alone reads the value `v`, which another one gives, and under one name.
function read_by_one(p, values, v)
    id = canon_id(p.graph, v.id)
    same(u) = canon_id(p.graph, u.id) == id
    !any(same, p.have) && !any(same, p.want) && count(same, (u for q in p.recipes for u in q.inputs)) == 1 &&
        count(==(values[id]), Base.values(values)) == 1
end

"""
    for_a_sum!(builder, value) -> the array whose sum is taken

`value`, or the same array from one loop, if `value` is what the last dotted call gave and
a loop does better in a sum. Nothing else may read `value`: its steps are gone then.
"""
function for_a_sum!(b::Builder, value)
    loop, b.as_a_loop = b.as_a_loop, nothing
    # The whole branch would be refused for a loop in one of its arms.
    !b.in_an_arm && loop !== nothing && loop.value === value && loop.last == length(b.steps) || return value
    in_steps = mark(b)
    take_back!(b, loop.before)
    try
        called_in_a_loop!(loop.body, b, loop.args)
    catch e
        e isa GradientError || rethrow()
        # Such as one over the entries of a matrix.
        take_back!(b, in_steps)
        value
    end
end

"The steps of `f.(args...)`, where `body` writes those of one entry: for all entries at once if that can be, else as a loop."
function for_each_entry!(body, b::Builder, ref, args, entries)
    before = mark(b)
    b.as_a_loop = nothing
    try
        value = each_entry!(body, b, ref, args, entries)
        is_active(b, value) && sums_in_one_loop(b, args, before) &&
            (b.as_a_loop = (; value, before, last = length(b.steps), body, args))
        value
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
