# The columns and rows of a matrix, `eachcol(A)` and `eachrow(A)`. A loop, a `scan` and a
# plate read one through `each_column!`, as a `view`, and nothing may write into it.

matrix_call!(b::Builder, f::Union{typeof(eachcol),typeof(eachrow)}, args) =
    length(args) == 1 && is_active(b, only(args)) && atom_type(b, only(args)) <: Matrix ? columns!(b, f, only(args)) : nothing
function columns!(b::Builder, f, A::Symbol)
    # No step hands these on as a value, so that their type is no obstacle.
    name = write!(quiet(b), f, A; base = :columns)
    is_active(b, A) && push!(b.active, name)
    name
end
# `reduce(hcat, eachcol(A))`, as after a scan that gives vectors: the matrix that they stand in.
function joined_columns!(b::Builder, args)
    length(args) == 2 || return nothing
    d, joins = columns_in(b, args[2]), args[1] isa GlobalRef ? getglobal(args[1].mod, args[1].name) : args[1]
    d !== nothing && d.f === eachcol && joins === hcat || return nothing
    refuse_an_own_way(b, reduce, typeof(hcat), Any[atom_type(b, args[2])])
    write!(b, side_by_side, only(d.args))
end
"The columns of `A` as one matrix. Without a column there is nothing to join, as for `reduce`."
@inline side_by_side(A) = size(A, 2) == 0 ? throw(ArgumentError("reducing over an empty collection is not allowed")) : A
array_rule!(w::Sweep, ::typeof(side_by_side), s::Statement, c) = give!(w, only(s.args), c)
push!(SIZED_BY_ARRAYS, side_by_side)
# How many there are says nothing about their entries, and comes from the matrix.
append!(SIZED_BY_ARRAYS, Any[eachcol, eachrow])
matrix_call!(b::Builder, ::typeof(length), args) =
    length(args) == 1 && columns_in(b, only(args)) !== nothing ? how_many!(b, only(args)) : nothing
how_many!(b::Builder, each) = (d = columns_in(b, each); write!(b, size, only(d.args), d.f === eachcol ? 2 : 1; base = :n))

"The columns or rows of which matrix `a` holds, as a statement, or `nothing`."
function columns_in(b::Builder, a)
    d = a isa Symbol ? get(b.definitions, a, nothing) : nothing
    d isa Statement && !d.dotted && d.f in (eachcol, eachrow) && atom_type(b, only(d.args)) <: Matrix ? d : nothing
end

"Refuse a call that takes all columns or rows of a matrix at once, where the gradient flows through them."
only_read_one_at_a_time(b::Builder, ref, dotted, args) = any(a -> columns_in(b, a) !== nothing && is_active(b, a), args) &&
    refuse(show_call(ref, dotted), " of all columns or rows of a matrix that the gradient flows through; ",
        "a loop, a `scan` or a plate can read them one at a time")

"""
    each_column!(builder, each) -> how many, entry

`each_entry!` of `each = eachcol(A)` or `eachrow(A)`: a loop, a `scan` and the loop over a
plate's cells read them through this. `entry(builder, k, base)` writes `view(A, :, k)` or
`view(A, k, :)`. What goes back to it is added to that column or row of `A`'s gradient, by
`add_at!(out, c, :, k)`.
"""
function each_column!(b::Builder, each)
    d = columns_in(b, each)
    A, every = only(d.args), GlobalRef(Base, :(:))
    refuse_own_columns(b, each)
    how_many!(b, each), function (inner, k, base)
        at = Any[A; d.f === eachcol ? Any[every, k] : Any[k, every]]
        x = write!(inner, view, at...; base)
        has_another_type(b, A) && (inner.julias[x] = type_in_julia(view, at, Any[julias_type(inner, a) for a in at], false))
        x
    end
end

"""
Refuse `each = eachcol(A)` or `eachrow(A)` where the author has a method for what Julia runs to count them, by their `axes`, or to
take one, by `getindex`, which comes to a `view` of `A`. No column is taken by an `iterate`: a loop asks for that itself.
"""
function refuse_own_columns(b::Builder, each)
    A = only(columns_in(b, each).args)
    for E in Base.uniontypes(julias_type(b, each)), X in Base.uniontypes(julias_type(b, A))
        way = own_way(b, getindex, typeof(identity), Any[E, X, Int]; apart = (iterate,))
        way === nothing || refuse("a column or row is taken by a method of yours for `", name_of(way), "`, which the gradient does not take")
    end
end

# `array[index...]`, in the source or as what a loop runs over.
function read_at!(b::Builder, array, index...; base = :v)
    # A method of the author's runs for the array itself, and not for the matrix that a column is one of.
    step = runs_an_own_call(b, getindex, (array, index...)) ? nothing : matrix_call!(b, getindex, Any[array, index...])
    step === nothing ? write!(b, getindex, array, index...; base) : step
end
# `eachcol(A)[k]`, and an entry of such a column, which is one of `A`: the way back then
# needs no array for the column.
function matrix_call!(b::Builder, ::typeof(getindex), args)
    single(a) = (T = atom_type(b, a); T <: Integer && T !== Bool)
    length(args) == 2 && args[1] isa Symbol && single(args[2]) || return nothing
    # In the cell of a plate, `args[2]` may be a number of each cell.
    if columns_in(b, args[1]) !== nothing
        args[2] isa Each && refuse_without_loop("a read of a column or row that each cell of a plate chooses")
        return last(each_column!(b, args[1]))(b, args[2], :v)
    end
    args[2] isa Each && return nothing
    d = get(b.definitions, args[1], nothing)
    d isa Statement && !d.dotted && d.f === view && length(d.args) == 3 && atom_type(b, d.args[1]) <: Matrix || return nothing
    A, i, j = d.args
    atom_type(b, i) === Colon && single(j) ? write!(b, getindex, A, args[2], j) :
        single(i) && atom_type(b, j) === Colon ? write!(b, getindex, A, i, args[2]) : nothing
end
