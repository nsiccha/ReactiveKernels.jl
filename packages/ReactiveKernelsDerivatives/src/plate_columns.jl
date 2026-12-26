# Plates over `eachcol(A)` or `eachrow(A)`, where the gradient flows through `A`. A cell
# has a column. A step with it runs over the whole matrix, as a step with a number of the
# cell runs over all of them (`plates.jl`), and what makes a number of a column makes one of
# each with `dims = 1`. The reverse is that of the matrix.

"""
What a name holds inside a cell: the cell's own column, of type `T`, of the matrix `name`.
`cells` is the range of the numbers of the cells, and `each` what the plate runs over. Where
the cell has made it by `exp.(column)`, `log_of` is the matrix of those columns.
"""
struct Column
    name::Symbol
    T::Type
    cells::Symbol
    each::Symbol
    log_of::Union{Nothing,Symbol}
end
Column(name, T, cells, each) = Column(name, T, cells, each, nothing)
atom_type(::Builder, a::Column) = a.T
is_active(b::Builder, a::Column) = a.name in b.active
whole(a::Column) = a.name

moving_columns(b::Builder, a) = columns_in(b, a) !== nothing && is_active(b, a)
"The column that a cell of a plate over `a` has, or `nothing`."
function column_of_cell(b::Builder, a)
    d = columns_in(b, a)
    d === nothing && return nothing
    refuse_own_columns(b, a)
    A = only(d.args)
    cells = write!(b, (:), 1, how_many!(b, a); base = :cells)
    Column(d.f === eachcol ? A : write!(b, permutedims, A), eltype(b.types[a]), cells, a)
end

"The matrix whose columns the cells have, or `nothing`."
function matrix_of_columns(values)
    for a in Base.values(values)
        a isa Column && return a.name
    end
    nothing
end
the_column(args) = args[findfirst(a -> a isa Column, args)]
column_like(b::Builder, A::Symbol, args) = (a = the_column(args); Column(A, Vector{eltype(b.types[A])}, a.cells, a.each))
# What stands for the operands of a dotted call: a number of the cell stands beside its
# column, and a vector that all cells share beside each.
beside_columns!(b::Builder, ref, args) = Any[
    a isa Each ? write!(b, eltype(b.types[a.name]) <: Real ? adjoint : transpose, a.name) :
    a isa Column || is_number(atom_type(b, a)) || atom_type(b, a) <: Union{Type,AbstractVector{<:Number}} ? whole(a) :
    refuse_without_loop(show_call(ref, true), " of a ", atom_type(b, a), " and a column in the cell of a plate") for a in args]

# `log(sum(exp.(column)))` is finite where the `exp` of an entry is not: the core computes a
# cell so. It does not where the `exp` or the sum was taken outside the plate.
function log_of_column_sums!(b::Builder, args)
    length(args) == 1 && args[1] isa Each && args[1].log_of !== nothing || return nothing
    Each(shaped_like!(b, write!(b, vec, write!(b, logsumexp_of_columns, args[1].log_of)), args[1].name))
end

"""
Whether the step `s` gives an array with a column or an entry for each cell: it reads one of
`over`, and joins them. Without a cell it gives none, and needs no branch around it.
"""
over_all_cells!(over::Set{Symbol}, b::Builder, s) = false
over_all_cells!(over::Set{Symbol}, b::Builder, s::Statement) =
    is_array(b.types[s.name]) && any(a -> a isa Symbol && a in over, s.args) && (push!(over, s.name); true)
# It stands behind the step that gives the value.
over_all_cells!(over::Set{Symbol}, ::Builder, s::Known) = s.name in over
over_all_cells(values) = any(a -> a isa Column, Base.values(values)) ?
    Set{Symbol}(whole(a) for a in Base.values(values) if a isa Union{Each,Column}) : Set{Symbol}()

"A call in a cell with a column of its own among its operands."
function call_with_columns!(b::Builder, f, ref, args::Vector{Any}, dotted::Bool; base = :v)
    like = the_column(args).cells
    number(name) = Each(shaped_like!(b, name, like))
    if dotted
        made = column_like(b, call!(b, f, ref, beside_columns!(b, ref, args); dotted = true, base), args)
        return f === exp ? Column(made.name, made.T, made.cells, made.each, only(args).name) : made
    end
    a = args[1]
    if f === convert && length(args) == 2 && args[2] isa Column && (T = type_named(b, a); T <: AbstractVector && eltype(T) === eltype(args[2].T))
        return Column(args[2].name, T, like, args[2].each, args[2].log_of)
    elseif length(args) == 1 && f in (sum, maximum, minimum, largest_from_zero, logsumexp, shifted_logsumexp)
        along = OVER_AN_AXIS[f === shifted_logsumexp ? logsumexp : f][1]
        total = number(write!(b, vec, write!(b, along, a.name); base))
        return f === sum ? Each(total.name, a.log_of) : total
    elseif length(args) == 1 && f === length
        # The matrix answers, and not the column, for which Julia would run it.
        own = findfirst(g -> runs_an_own_method(b, g, Any[a.T]), (length, size))
        own === nothing || refuse("`length` of a column in the cell of a plate runs a method of yours for `", (length, size)[own], "`, which the gradient does not take")
        return write!(b, size, a.name, 1; base)
    elseif length(args) == 2 && f === getindex && a isa Column && (I = atom_type(b, args[2])) <: Integer && I !== Bool
        # An entry of the matrix is read here, and not one of the column.
        runs_an_own_call(b, f, args) && refuse("an entry of a column in the cell of a plate is read by a method of yours for `getindex`, which the gradient does not take")
        return number(write!(b, column_entries, a.name, whole(args[2]); base))
    elseif length(args) == 2 && f === LinearAlgebra.dot && all(x -> atom_type(b, x) <: AbstractVector, args) && adds_products(b, args...)
        total = call_with_columns!(b, sum, GlobalRef(Base, :sum), Any[call_with_columns!(b, *, GlobalRef(Base, :*), args, true)], false)
        # The product repeats an axis of length 1, and `dot` does not.
        return number(write!(b, with_rows_of, total.name, whole(args[1]), whole(args[2]); base))
    end
    refuse_without_loop(show_call(ref, false), " of a column in the cell of a plate, where the gradient flows through the matrix")
end

# Whether `dot(x, y)` is `sum(x .* y)`: `dot` takes the conjugate of `x`, and it stays in the type of small whole
# numbers, which their sum leaves.
function adds_products(b::Builder, x, y)
    X, Y = eltype(atom_type(b, x)), eltype(atom_type(b, y))
    P = Base.promote_op(*, X, Y)
    X <: Real && Base.promote_op(+, P, P) === Base.promote_op(Base.add_sum, P, P)
end

# `A[i, k]` for each column `k`, with one row `i` for all or one for each.
ReactiveKernels.@traceable column_entries(A, i) = read_column_entries!(zeros(eltype(A), size(A, 2)), A, i)
function read_column_entries!(out, A, i)
    for k in 1:length(out)
        out[k] = A[i isa Number ? i : i[k], k]
    end
    out
end
function add_at_column_entries!(out, i, c)
    for k in 1:size(out, 2)
        out[i isa Number ? i : i[k], k] += c isa Number ? c : c[k]
    end
    out
end
writes_first!(read_column_entries!, add_at_column_entries!)
array_rule!(w::Sweep, ::typeof(column_entries), s::Statement, c) = give_update!(w, s.args[1], add_at_column_entries!, s.args[2], c)
