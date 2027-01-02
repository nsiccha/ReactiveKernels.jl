# Plates. Inside a cell a value is either shared, the same in every cell, or has
# an entry for each cell. A cell that works on numbers is written as elementwise
# steps over those entries, as if its author had dotted it: the reverse, the
# simplifications and the printers then take it like any other step.

"""
What a name holds inside a cell: the cell's own entry of the array `name`. Where the cell
has added up its own `exp.(column)`, `log_of` is the matrix of those columns.
"""
struct Each
    name::Symbol
    log_of::Union{Nothing,Symbol}
end
Each(name::Symbol) = Each(name, nothing)
atom_type(b::Builder, a::Each) = eltype(b.types[a.name])
is_active(b::Builder, a::Each) = a.name in b.active
whole(a::Each) = a.name
whole(a) = a

"""
A plate that no gradient flows through stays the plate it is: the gradient calls it
as a kernel of its own. `false` where `r` is something else.
"""
function kept_plate!(b::Builder, spec::KernelSpec, p, values, r::Recipe)
    recipe_kind(r) === :plate && length(r.outputs) == 1 || return false
    inputs = Any[values[canon_id(p.graph, v.id)] for v in r.inputs]
    any(a -> is_active(b, a) || tells_of_moving(b, a), inputs) && return false
    # The kernel converts its result to the type that `r` declares.
    T = valtype(only(r.outputs))
    isconcretetype(T) || (T = result_type(r, Type[atom_type(b, a) for a in inputs]))
    kernel = isconcretetype(T) ? kernel_of_recipe(spec, r) : nothing
    kernel === nothing && return false
    why = why_it_writes(r, Type[atom_type(b, a) for a in inputs], code_around(b))
    why === nothing || refuse("`", only_name(r), "`", why)
    name = values[canon_id(p.graph, only(r.outputs).id)] = fresh!(b, only_name(r))
    b.types[name] = T
    # A tuple beside an array has a say in the number of cells too.
    over = Any[a for (k, a) in enumerate(inputs) if !(k in plate_parts(r).shared) && !is_number(atom_type(b, a))]
    length(over) == 1 && is_array(atom_type(b, only(over))) && shaped_like!(b, name, only(over))
    inputs = Any[whole!(b, a) for a in inputs]
    looks = look_inside!(b, r, inputs)
    push!(b.steps, Written(name, Expr(:call, bound!(b, string("plate_of_", name), kernel), inputs...), false))
    made_as_a_whole!(b, r, inputs, name)
    values[canon_id(p.graph, only(r.outputs).id)] = checked!(b, name, looks)
    push!(b.held.asked, GivenTo(r, GlobalRef(b.mod, only_name(r)), inputs, false))
    true
end

"What a cell of the plate `r` starts from, and the first of the plate's arrays, or `nothing`."
function cell_inputs(b::Builder, r::Recipe, inputs)
    (; cell, shared, checks) = plate_parts(r)
    length(cell.want) == 1 || refuse("a plate whose cell has several results")
    isempty(checks) || refuse("a plate that compares the axes of its arrays")
    any(a -> a isa Union{Each,Column}, inputs) && refuse_without_loop("a plate inside the cell of a plate")
    id(v) = canon_id(cell.graph, v.id)
    values, like = Dict{Any,Any}(), nothing
    moving = any(a -> moving_columns(b, a), inputs)
    for (k, (v, a)) in enumerate(zip(cell.have, inputs))
        T = atom_type(b, a)
        if !(k in shared) && !is_number(T)
            entries = entries_of_tuple!(b, a)
            entries === nothing || ((a, T) = (entries, b.types[entries]))
            column = moving ? column_of_cell(b, a) : nothing
            if column !== nothing
                like === nothing && (like = column.cells)
                values[id(v)] = column
                continue
            end
            # Rows, such as those of a `Vector{Vector{Float64}}`, are data.
            is_array(T) && isconcretetype(eltype(T)) && a isa Symbol && (is_number(eltype(T)) ||
                T <: AbstractVector && eltype(T) <: AbstractArray{<:Number} && !is_active(b, a) && !moving) || refuse("a plate over a ", T, moving ? " and columns of a matrix that the gradient flows through" : "")
            own = read_by_own_methods(T)
            own === nothing || refuse("a plate", by_own_methods(own))
            like === nothing && (like = a)
            a = Each(a)
        end
        values[id(v)] = a
    end
    cell, values, like
end

"""
An array with the entries of the tuple `a`, or `nothing` where it is no tuple of numbers of
one type. Julia runs a plate over either one in the same way. An array of numbers of several
types would have one type for all of them, and the cells of the author's plate see each its own.
"""
function entries_of_tuple!(b::Builder, a)
    T = atom_type(b, a)
    T <: Tuple && isconcretetype(T) && fieldcount(T) > 0 && allequal(fieldtypes(T)) && is_number(fieldtype(T, 1)) || return nothing
    # How long a tuple of the data is does not show in the text.
    a isa Parts || return is_active(b, a) ? nothing : write_instead!(b, collect, a)
    any(x -> x isa Union{Each,Column}, a.atoms) && refuse_without_loop("a plate over a tuple with a value of its own for each cell of a plate")
    write_instead!(b, Base.vect, a.atoms...)
end

"""
The steps of a plate. Its result is an array with an entry for each cell. Where they become a
loop, it computes the entries of the arrays `in_pass` itself (`made_in_a_pass`).
"""
function plate!(b::Builder, r::Recipe, inputs, in_pass = Symbol[])
    cell, values, like = cell_inputs(b, r, inputs)
    id(v) = canon_id(cell.graph, v.id)
    foreach(v -> (a = values[id(v)]; a isa Union{Each,Column} && same_cells!(b, like, a isa Each ? a.name : a.cells)), cell.have)
    if like === nothing
        # Without an array there is one cell, and the plate is its value.
        foreach(q -> recipe!(b, cell, values, q), cell.recipes)
        return values[id(only(cell.want))]
    end
    atoms = Any[values[id(v)] for v in cell.have]
    once, each = split_cell(cell, Type[atom_type(b, a) for a in atoms], Bool[!(a isa Union{Each,Column}) for a in atoms])
    waiting, waited_for = Recipe[], Set{Any}()
    for q in once
        any(v -> id(v) in waited_for, q.inputs) || !without_a_cell!(b, cell, values, q, like) || continue
        push!(waiting, q)
        foreach(v -> push!(waited_for, id(v)), q.outputs)
    end
    if_there_is_a_cell!(b, cell, values, waiting, like)
    before = mark(b)
    # A dot would run over the rows, not over what is in them.
    if !any(v -> values[id(v)] isa Each && has_rows(b, values[id(v)]), cell.have)
        try
            return cells_by_entries!(b, cell, copy(values), each, like)
        catch e
            e isa GradientError && e.try_a_loop || rethrow()
            take_back!(b, before)
        end
    end
    in_a_loop(in_pass) = region_of!(inner -> cells_in_a_loop!(inner, r, cell, values, each; in_pass), b, Any[only_name(r)])
    # What the cells share may have asked an array for its size, and then it is made in any case.
    in_pass = filter(x -> reads_of(b, x) == 0, in_pass)
    name = isempty(in_pass) ? nothing : try
        in_a_loop(in_pass)
    catch e
        # What this alone cannot do, the loop over the finished array may.
        e isa GradientError || rethrow()
        take_back!(b, before)
        nothing
    end
    name === nothing && (name = in_a_loop(Symbol[]))
    shaped_like!(b, name, like)
end
has_rows(b::Builder, a::Each) = eltype(b.types[a.name]) <: AbstractArray

"The cells of a plate as elementwise steps. The core joins these, and no index needs a check."
function cells_by_entries!(b::Builder, cell, values, recipes, like::Symbol)
    for q in recipes
        without_a_cell!(b, cell, values, q, like) || if_there_is_a_cell!(b, cell, values, [q], like)
    end
    value = values[canon_id(cell.graph, only(cell.want).id)]
    # `in_each.(like, w)` would take the entries of `w` apart, one for each cell.
    value isa Each || !(value isa Column) && is_number(atom_type(b, value)) || refuse("a plate whose cells give a ", atom_type(b, value))
    in_all_cells!(b, value, size_name(b, like))
end

# Every array of a plate has an entry for each cell, also one that meets no other
# in any step of the cell.
function same_cells!(b::Builder, a::Symbol, other::Symbol)
    ndims(b.types[a]) == ndims(b.types[other]) || refuse("a plate over arrays with different numbers of axes")
    axes_of(b, a) === axes_of(b, other) || refuse("a plate over a matrix and one number per row or column of it")
    x, y = size_name(b, a), size_name(b, other)
    x === y && return
    push!(b.sizes, (x, y))
    b.parent[y] = x
    nothing
end

# --- a plate without cells ---------------------------------------------------------------

# Without a cell Julia runs nothing of the cell's code, also not what all cells
# share. Elementwise steps do nothing then either. What the cells share stands
# before them, so what may throw there, or hand back `0 * Inf`, stands in a branch.

"Lower `q` here, or leave nothing of it and return `false`: it may run only where there is a cell."
function without_a_cell!(b::Builder, cell, values, q::Recipe, like::Symbol)
    before = mark(b)
    recipe!(b, cell, values, q)
    new = @view b.steps[length(before.steps)+1:end]
    foreach(s -> sized_like_cells!(b, s, like), new)
    over = over_all_cells(values)
    any(s -> !over_all_cells!(over, b, s) && needs_a_cell(b, s, like), new) || return true
    take_back!(b, before)
    false
end
# An elementwise step over arrays with an entry for each cell gives such an array.
# The steps of an owned rule do not say so themselves.
sized_like_cells!(b::Builder, s, like) = nothing
sized_like_cells!(b::Builder, s::Choice, like) =
    foreach(block -> foreach(step -> sized_like_cells!(b, step, like), block.steps), (s.yes, s.no))
function sized_like_cells!(b::Builder, s::Statement, like)
    s.dotted && size_name(b, s.name) !== size_name(b, like) || return
    arrays = arrays_read(b, s)
    isempty(arrays) || any(a -> size_name(b, a) !== size_name(b, like), arrays) || (b.parent[s.name] = size_name(b, like))
    nothing
end
# A step can stand in another's operands, where it gives several values at once.
arrays_read(b::Builder, a) = a isa Symbol && is_array(b.types[a]) ? Symbol[a] : Symbol[]
arrays_read(b::Builder, s::Statement) = reduce(vcat, (arrays_read(b, a) for a in s.args); init = Symbol[])
# Such a statement would have to run in a branch of its own.
needs_a_cell(b::Builder, s::Region, like) = refuse("a loop in the cell of a plate")
needs_a_cell(b::Builder, s::Choice, like) =
    any(block -> any(step -> needs_a_cell(b, step, like), block.steps), (s.yes, s.no))
# An array with an entry for each cell has none without a cell.
needs_a_cell(b::Builder, s, like) = size_name(b, s.name) !== size_name(b, like) &&
    (is_active(b, s.name) || is_array(b.types[s.name]) && !(b.types[s.name] <: AbstractRange) || !cannot_fail(b, s))

"Whether a call, or one entry of a dotted one, is proven to do nothing but give its value."
cannot_fail(b::Builder, s) = false
cannot_fail(b::Builder, s::Statement) = is_one_of(s.f, SIZES) && (!can_throw(b, s) || has_axis(b, s.args)) || pure_nothrow(run_in(b, s)...)
# The compiler does not count these as pure: a vector can grow.
const SIZES = (length, size, axes, eachindex, firstindex, lastindex)
# `size(A, 1)`: it throws for an axis of 0 or less.
has_axis(b::Builder, args) = length(args) == 2 && is_array(atom_type(b, args[1])) && args[2] isa Int && args[2] > 0

"Lower `recipes` into one branch that runs only where there is a cell."
function if_there_is_a_cell!(b::Builder, cell, values, recipes, like::Symbol)
    some, none = nested(b), nested(b)
    foreach(q -> recipe!(some, cell, values, q), recipes)
    # Also one that all cells share, if it reads what waits for a cell.
    any(s -> s isa Region, some.steps) && refuse("a loop in the cell of a plate")
    remember_sizes!(b, some)
    made = Set{Symbol}(n for s in some.steps for n in results_of(s))
    # What the branch gives: the names inside it, those outside, and what stands
    # for them without a cell.
    given, names, instead = Any[], Symbol[], Any[]
    is_made(a) = a isa Symbol && a in made
    # Beside columns, a vector that the cells share has an entry for each row.
    function through(a, columns = matrix_of_columns(values))
        k = findfirst(x -> x === a, given)
        k === nothing || return names[k]
        T = atom_type(b, a)
        name = fresh!(b, a isa Symbol ? a : :shared)
        b.types[name] = T
        keep_maker!(b, name, a)
        is_active(b, a) && push!(b.active, name)
        push!(instead, without_entries!(none, T, like, columns))
        push!(given, a)
        push!(names, name)
        name
    end
    ids = [canon_id(cell.graph, v.id) for q in recipes for v in q.outputs]
    # The core multiplies instead of dividing by `exp(t)` if it sees the `exp`. This
    # may follow the branch: it never throws. `t` always comes through the branch, also
    # from outside the plate: without a cell it is 1 there, and `exp(t)` is not infinite.
    powers = Dict{Any,Any}()
    for id in ids
        s = get(b.definitions, whole(values[id]), nothing)
        s isa Statement && s.f === exp && s.name in made && is_number(b.types[s.name]) || continue
        powers[id] = (s, through(only(s.args)))
    end
    for id in ids
        haskey(powers, id) && continue
        # A tuple comes through part by part.
        values[id] = with_leaves(values[id], map(leaves(values[id])) do a
            is_made(whole(a)) || return a
            a isa Column && refuse_without_loop("a column that a cell of a plate makes from what all cells share")
            a isa Each || return through(a)
            Each(shaped_like!(b, through(a.name, nothing), like))
        end)
    end
    if !isempty(names)
        results = Any[is_active(b, a) ? sized!(some, a, some.sizes) : a for a in given]
        condition = write!(b, isempty, like)
        push!(b.steps, Choice(names, condition, Block(none.steps, instead), Block(some.steps, results, some.sizes)))
    end
    for id in ids
        haskey(powers, id) || continue
        s, t = powers[id]
        values[id] = call!(b, exp, s.ref, Any[t]; base = s.name)
    end
end

# What stands for a value of type `T` where `like` is empty: 1 for a number. The way
# back divides a sum of no entries by it, and 0 / 0 would be the gradient.
function without_entries!(b::Builder, T::Type, like::Symbol, A = nothing)
    T === Union{} && refuse("work that the cells of a plate share and that always throws")
    is_number(T) && one(T) isa T && return one(T)
    # Beside the columns of `A`, of which there is none, it has an entry for each row.
    A !== nothing && T <: Vector && is_number(eltype(T)) && return write!(b, zeros, type_name(eltype(T)), write!(b, size, A, 1))
    if is_array(T) && is_number(eltype(T))
        name = in_all_cells!(b, zero(eltype(T)), like)
        b.types[name] === T && return name
    end
    refuse("a ", T, " that the cells of a plate share")
end

# --- calls in a cell ----------------------------------------------------------------------

# `value` for the cell that has `entry`: what is the same in every cell, as an
# array with an entry for each.
@inline in_each(entry, value) = value
is_cheap(::typeof(in_each)) = true
in_all_cells!(b::Builder, a::Each, like::Symbol) = no_range!(b, a.name)
in_all_cells!(b::Builder, a, like::Symbol) = write!(b, in_each, like, a; dotted = true)

"A call in a cell with an operand that has an entry for each cell."
function call_in_cells!(b::Builder, f, ref, args::Vector{Any}; base = :v)
    f === getindex && return read_in_cells!(b, ref, args; base)
    is_input_check(f) && return checked_in_cells!(b, f, args)
    f === after && refuse_without_loop("a check that all cells of a plate share")
    f === log && (total = log_of_column_sums!(b, args)) !== nothing && return total
    if f === convert
        T = type_named(b, args[1])
        T === atom_type(b, args[2]) && return args[2]
        # The table of derivatives knows `Float64(x)`.
        T <: AbstractFloat && ((f, ref, args) = (T, args[1], args[2:2]))
    end
    only_numbers(b, ref, args)
    # The author's own way to run the dots is not that of the plate.
    why = why_its_dots_write(b, f, Any[whole(a) for a in args])
    why === nothing || refuse(show_call(ref, true), why)
    one_per_cell!(b, call!(b, f, ref, Any[whole(a) for a in args]; dotted = true, by_entry = true, base), args)
end
# The check of an input gives nothing and carries no gradient. One that these types
# always pass has nothing to do. Another stays where it is written, in a loop.
checked_in_cells!(b::Builder, f, args) = pure_nothrow(f, Type[atom_type(b, a) for a in args]) ? nothing :
    refuse_without_loop("a check that can fail in the cell of a plate")
# With a dot a call would take the entries of a shared array apart, one for each cell.
only_numbers(b::Builder, ref, args) = for a in args
    T = atom_type(b, a)
    is_number(T) || T <: Type || refuse(show_call(ref, false), " of a ", T, " in the cell of a plate")
end
type_named(::Builder, a::GlobalRef) = getglobal(a.mod, a.name)
type_named(b::Builder, a::Symbol) = b.bindings[a]
type_named(::Builder, a) = a

function one_per_cell!(b::Builder, name::Symbol, args)
    Each(shaped_like!(b, name, args[findfirst(a -> a isa Each, args)].name))
end

"`x[i]` in a cell, where the cell has an index of its own."
function read_in_cells!(b::Builder, ref, args::Vector{Any}; base = :v)
    T = atom_type(b, args[1])
    at_integers = all(a -> (I = atom_type(b, a); I <: Integer && I !== Bool), args[2:end])
    args[1] isa Each && refuse("a read of one entry of a ", T)
    is_array(T) && is_number(eltype(T)) || refuse("a read of a ", T, " in the cell of a plate")
    length(args) == 2 && ndims(T) == 1 && at_integers ||
        (at_integers ? refuse_without_loop : refuse)("a read of a ", T, " at ", join((atom_type(b, a) for a in args[2:end]), ", "), " in the cell of a plate")
    atoms = Any[whole(a) for a in args]
    # A range read at a range is a new range too (`entries_of_ranges!`).
    T <: AbstractRange && (atoms[end] = no_range!(b, last(atoms)))
    one_per_cell!(b, call!(b, getindex, ref, atoms; base), args)
end

# Something of the cell that no gradient flows through and that is not taken
# apart: called once for each cell.
function whole_in_cells!(b::Builder, r::Recipe, inputs)
    length(r.outputs) == 1 || refuse("`", only_name(r), "` and others come from one call in the cell of a plate")
    T = Base.promote_op(r.op, (atom_type(b, a) for a in inputs)...)
    is_number(T) && isconcretetype(T) || refuse("`", only_name(r), "` is a ", T, " in the cell of a plate")
    op = bound!(b, string("whole_", only_name(r)), r.op)
    shared(a) = !(a isa Each) && !is_number(atom_type(b, a))
    args = Any[shared(a) ? Expr(:call, GlobalRef(Base, :Ref), a) : whole(a) for a in inputs]
    types = Type[shared(a) ? Base.RefValue{atom_type(b, a)} : atom_type(b, whole(a)) for a in inputs]
    args = entries_of_ranges!(b, r.op, args, types)
    types = Type[a isa Symbol ? atom_type(b, a) : T for (a, T) in zip(args, types)]
    refuse_dots_of_the_authors(b, r.op, types)
    looks = look_inside!(b, r, inputs)
    name = fresh!(b, only_name(r))
    b.types[name] = Base.promote_op(with_dots, Core.Typeof(r.op), types...)
    push!(b.steps, Written(name, Expr(:., op, Expr(:tuple, args...)), true))
    name = checked!(b, name, looks)
    push!(b.held.asked, GivenTo(r, GlobalRef(b.mod, only_name(r)), inputs, false))
    Any[one_per_cell!(b, name, inputs)]
end

# --- branches in a cell --------------------------------------------------------------

"A branch that each cell decides for itself."
function choice_in_cells!(b::Builder, s::Scope, condition::Each, yes, no; value::Bool)
    here = "an `if` that each cell of a plate decides for itself"
    value || refuse_without_loop(here)
    before = length(b.steps)
    assigned = Set{Symbol}()
    results = map((yes, no)) do ex
        inside = copy(s)
        result = lower!(b, inside, ex)
        union!(assigned::Set{Symbol}, n for (n, a) in inside.names if get(s.names, n, NOT_SET) !== a)
        result
    end
    # Both sides run for every cell. For a value that carries no gradient that is
    # the same; else what the side not taken does to the gradient would count.
    any(a -> is_active(b, a), results) && refuse_without_loop(here)
    all(step -> cannot_fail(b, step), @view b.steps[before+1:end]) || refuse_without_loop(here, ", with a side that may throw")
    foreach(n -> s.names[n] = Unreadable(string("is set in ", here)), assigned)
    call_in_cells!(b, ifelse, GlobalRef(Base, :ifelse), Any[condition, results...])
end
