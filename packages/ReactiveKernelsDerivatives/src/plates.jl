# Plates. Inside a cell a value is either shared, the same in every cell, or has
# an entry for each cell. A cell that works on numbers is written as elementwise
# steps over those entries, as if its author had dotted it: the reverse, the
# simplifications and the printers then take it like any other step.

"What a name holds inside a cell: the cell's own entry of the array `name`."
struct Each
    name::Symbol
end
atom_type(b::Builder, a::Each) = eltype(b.types[a.name])
is_active(b::Builder, a::Each) = a.name in b.active
whole(a::Each) = a.name
whole(a) = a

"The steps of a plate. Its result is an array with an entry for each cell."
function plate!(b::Builder, r::Recipe, inputs)
    (; cell, shared) = plate_parts(r)
    length(cell.want) == 1 || refuse("a plate whose cell has several results")
    any(a -> a isa Each, inputs) && refuse("a plate inside the cell of a plate")
    values, first_array = Dict{Any,Any}(), nothing
    for (k, (v, a)) in enumerate(zip(cell.have, inputs))
        T = atom_type(b, a)
        if !(k in shared) && !is_number(T)
            is_array(T) && is_number(eltype(T)) && isconcretetype(eltype(T)) && a isa Symbol ||
                refuse("a plate over a ", T)
            first_array === nothing ? (first_array = a) : same_cells!(b, first_array, a)
            a = Each(a)
        end
        values[canon_id(cell.graph, v.id)] = a
    end
    for q in cell.recipes
        before = length(b.steps)
        for_each_cell = any(v -> values[canon_id(cell.graph, v.id)] isa Each, q.inputs)
        recipe!(b, cell, values, q)
        first_array === nothing || for_each_cell || only_with_cells!(b, cell, values, q, before, first_array)
    end
    result = values[canon_id(cell.graph, only(cell.want).id)]
    # Without an array there is one cell, and its value is a number.
    first_array === nothing ? result : in_all_cells!(b, result, size_name(b, first_array))
end

# Every array of a plate has an entry for each cell, also one that meets no other
# in any step of the cell.
function same_cells!(b::Builder, a::Symbol, other::Symbol)
    ndims(b.types[a]) == ndims(b.types[other]) || refuse("a plate over arrays with different numbers of axes")
    x, y = size_name(b, a), size_name(b, other)
    x === y && return
    push!(b.sizes, (x, y))
    b.parent[y] = x
    nothing
end

# `value` for the cell that has `entry`: what is the same in every cell, as an
# array with an entry for each.
@inline in_each(entry, value) = value
in_all_cells!(b::Builder, a::Each, like::Symbol) = a.name
in_all_cells!(b::Builder, a, like::Symbol) = write!(b, in_each, like, a; dotted = true)

"A call in a cell with an operand that has an entry for each cell."
function call_in_cells!(b::Builder, f, ref, args::Vector{Any}; base = :v)
    f === getindex && return read_in_cells!(b, ref, args; base)
    if f === convert
        T = type_named(b, args[1])
        T === atom_type(b, args[2]) && return args[2]
        # The table of derivatives knows `Float64(x)`.
        T <: AbstractFloat && ((f, ref, args) = (T, args[1], args[2:2]))
    end
    for a in args
        T = atom_type(b, a)
        is_number(T) || T <: Type ||
            refuse(show_call(ref, false), " of a ", T, " in the cell of a plate")
    end
    one_per_cell!(b, call!(b, f, ref, Any[whole(a) for a in args]; dotted = true, base), args)
end
type_named(::Builder, a::GlobalRef) = getglobal(a.mod, a.name)
type_named(b::Builder, a::Symbol) = b.bindings[a]
type_named(::Builder, a) = a

function one_per_cell!(b::Builder, name::Symbol, args)
    b.parent[name] = size_name(b, args[findfirst(a -> a isa Each, args)].name)
    Each(name)
end

"`x[i]` in a cell, where the cell has an index of its own."
function read_in_cells!(b::Builder, ref, args::Vector{Any}; base = :v)
    T = atom_type(b, args[1])
    args[1] isa Each && refuse("a read of one entry of a ", T)
    is_array(T) && is_number(eltype(T)) || refuse("a read of a ", T, " in the cell of a plate")
    I = atom_type(b, args[2])
    length(args) == 2 && ndims(T) == 1 && I <: Integer && I !== Bool ||
        refuse("a read of a ", T, " at ", join((atom_type(b, a) for a in args[2:end]), ", "), " in the cell of a plate")
    one_per_cell!(b, call!(b, getindex, ref, Any[whole(a) for a in args]; base), args)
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
    name = fresh!(b, only_name(r))
    b.types[name] = Base.promote_op(broadcast, Core.Typeof(r.op), types...)
    push!(b.steps, Written(name, Expr(:., op, Expr(:tuple, args...)), true))
    Any[one_per_cell!(b, name, inputs)]
end

# --- a plate without cells ---------------------------------------------------------------

# Without a cell Julia runs nothing of the cell's code, also not what all cells
# share. Here such work stands before the cells. What it hands back is then
# nothing, whatever its derivative is (`0 * Inf` is `NaN`), and what may throw
# runs only where there is a cell.
function only_with_cells!(b::Builder, cell, values, r::Recipe, before::Int, like::Symbol)
    steps = b.steps[before+1:end]
    for s in steps, name in results_of(s)
        b.shared[name] = like
    end
    first_one = findfirst(s -> !never_throws(b, s, like), steps)
    first_one !== nothing && length(r.outputs) == 1 || return
    guarded = steps[first_one:end]
    id = canon_id(cell.graph, only(r.outputs).id)
    result = values[id]
    any(s -> result in results_of(s), guarded) || return
    is_number(b.types[result]) ||
        refuse("`", only_name(r), "`, a ", b.types[result], " that all cells of a plate share and that may throw")
    resize!(b.steps, before + first_one - 1)
    forget!(b.calls)
    foreach(s -> foreach(name -> delete!(b.shared, name), results_of(s)), guarded)
    none = write!(b, isempty, like)
    name = values[id] = fresh!(b, result)
    b.types[name] = b.types[result]
    result in b.active && push!(b.active, name)
    push!(b.steps, Choice([name], none, Block(Any[], Any[zero(b.types[result])]), Block(guarded, Any[result])))
    nothing
end
never_throws(b::Builder, s, like) = false
function never_throws(b::Builder, s::Statement, like)
    s.f in SAFE_IN_ALL_CELLS || s.f === exp && return true
    s.f === getindex && return s.args[1] isa Symbol && size_name(b, s.args[1]) !== size_name(b, like)
    # A negative number has whole powers.
    s.f === (^) && atom_type(b, s.args[1]) <: AbstractFloat && atom_type(b, s.args[2]) <: Integer
end

"Hand back what a step shared by the cells of a plate gets, if there is a cell."
function hand_back_shared!(w::Sweep, s)
    b = w.b
    like = b.shared[first(results_of(s))]
    inner = Sweep(b)
    for name in results_of(s), (from, to) in ((w.whole, inner.whole), (w.entries, inner.entries))
        haskey(from, name) && (to[name] = from[name])
    end
    isempty(inner.whole) && isempty(inner.entries) && return
    s isa Choice ? hand_back!(inner, s) : hand_back!(inner, s, total!(inner, s.name))
    keep(x, c) = get(b.shared, x, nothing) === like ? c : if_cells!(b, eltype(b.types[x]), like, c)
    outside(d) = sort!([x for x in keys(d) if !(x in results_of(s))])
    foreach(x -> foreach(c -> give!(w, x, keep(x, c)), inner.whole[x]), outside(inner.whole))
    foreach(x -> foreach(((c, index),) -> give_entry!(w, x, keep(x, c), index), inner.entries[x]), outside(inner.entries))
end
if_cells!(b::Builder, T::Type, like, c::Number) = iszero(c) ? c : write!(b, if_cells, like, T(c))
if_cells!(b::Builder, T::Type, like, c) =
    is_number(atom_type(b, c)) ? write!(b, if_cells, like, c) : over_entries!(b, ifelse, write!(b, isempty, like), zero(T), c)
@inline if_cells(like, c) = isempty(like) ? zero(c) : c

# --- branches in a cell --------------------------------------------------------------

# What can be computed for every cell, whichever side it takes: numbers in, a
# number out, and no error.
const SAFE_IN_ALL_CELLS = Set{Any}(Any[+, -, *, /, abs, <, <=, >, >=, ==, !=, !, &, |, min, max, ifelse,
    isnan, isinf, isfinite, iszero, isone, in_each])

"A branch that each cell decides for itself."
function choice_in_cells!(b::Builder, s::Scope, condition::Each, yes, no; value::Bool)
    here = "an `if` that each cell of a plate decides for itself"
    value || refuse(here)
    before = length(b.steps)
    assigned = Set{Symbol}()
    results = map((yes, no)) do ex
        inside = copy(s)
        result = lower!(b, inside, ex)
        union!(assigned, n for (n, a) in inside.names if get(s.names, n, NOT_SET) !== a)
        result
    end
    # Both sides run for every cell. For a value that carries no gradient that is
    # the same; else what the side not taken does to the gradient would count.
    any(a -> is_active(b, a), results) && refuse(here)
    all(s -> s isa Statement && s.f in SAFE_IN_ALL_CELLS, @view b.steps[before+1:end]) ||
        refuse(here, ", with a side that may throw")
    foreach(n -> s.names[n] = Unreadable(string("is set in ", here)), assigned)
    call_in_cells!(b, ifelse, GlobalRef(Base, :ifelse), Any[condition, results...])
end
