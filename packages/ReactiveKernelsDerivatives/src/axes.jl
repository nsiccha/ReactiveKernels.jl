# Arrays with different axes in one step: a dot over a matrix and a vector, a sum
# or a `logsumexp` over one axis, `reshape` and `vec`.

# --- what a generated kernel calls ---------------------------------------------------

# One number per row, as a matrix with one column, and one number per column, as a
# matrix with one row: what Julia gives for `dims = 2` and for `dims = 1`.
ReactiveKernels.@traceable totals_of_rows(A) = sum(A; dims = 2)
ReactiveKernels.@traceable totals_of_columns(A) = sum(A; dims = 1)
ReactiveKernels.@traceable logsumexp_of_rows(A) = logsumexp(A; dims = 2)
ReactiveKernels.@traceable logsumexp_of_columns(A) = logsumexp(A; dims = 1)
# What `logsumexp` hands on to one of its entries `x`.
@inline share_of(x, total, c) = c * exp(x - total)
# The same totals as vectors.
ReactiveKernels.@traceable row_sums(A) = add_row_sums!(zeros(eltype(A), size(A, 1)), A)
ReactiveKernels.@traceable column_sums(A) = add_column_sums!(zeros(eltype(A), size(A, 2)), A)
function add_row_sums!(out, A)
    for j in 1:size(A, 2), i in 1:length(out)
        out[i] += A[i, j]
    end
    out
end
function add_column_sums!(out, A)
    for j in 1:length(out)
        total = zero(eltype(A))
        for i in 1:size(A, 1)
            total += A[i, j]
        end
        out[j] += total
    end
    out
end
# The entries of `c` in their order, whatever the axes of the two are.
function add_in_order!(out, c)
    length(out) == length(c) || sizes_differ(out, c)
    for k in 1:length(out)
        out[k] += c[k]
    end
    out
end
function add_in_order!(out::AbstractMatrix, c)
    length(out) == length(c) || sizes_differ(out, c)
    k = 0
    for j in 1:size(out, 2), i in 1:size(out, 1)
        out[i, j] += c[k+=1]
    end
    out
end
# `value`, once `x` is known to have one number per row, or per column, of `A`.
@inline with_rows_of(value, A, x) = (size(A, 1) == size(x, 1) || sizes_differ(A, x); value)
@inline with_columns_of(value, A, x) = (size(A, 2) == size(x, 2) || sizes_differ(A, x); value)

# --- which axes an array has -------------------------------------------------------------

const TOTALS = IdDict{Any,Symbol}(totals_of_rows => :column, logsumexp_of_rows => :column,
    totals_of_columns => :row, logsumexp_of_columns => :row)

"""
The axes that `a` has of a matrix: `:full`, or `:column` or `:row` for one number
per row or per column, or `:none` for a number.
"""
function axes_of(b::Builder, a)
    T = atom_type(b, a)
    is_array(T) || return :none
    ndims(T) == 1 ? :column : T <: RowVector ? :row : a isa Symbol ? get(b.axes, a, :full) : :full
end
# Elementwise calls keep the axes that all of their arrays have.
function note_axes!(b::Builder, s::Statement)
    b.types[s.name] <: AbstractMatrix || return
    kinds = haskey(TOTALS, s.f) ? Symbol[TOTALS[s.f]] : s.dotted ?
        unique!(Symbol[axes_of(b, x) for x in s.args if is_array(atom_type(b, x))]) : Symbol[]
    length(kinds) == 1 && only(kinds) !== :full && (b.axes[s.name] = only(kinds))
    nothing
end

"`name` stands for `like` or for its cotangent: it has the same size and the same axes."
function shaped_like!(b::Builder, name::Symbol, like::Symbol)
    b.parent[name] = size_name(b, like)
    haskey(b.axes, like) && (b.axes[name] = b.axes[like])
    name
end
"What a branch gives has the axes that both arms give."
function note_axes!(b::Builder, name::Symbol, atoms)
    is_array(b.types[name]) || return
    kinds = unique!(Symbol[axes_of(b, a) for a in atoms if !never(b, a)])
    length(kinds) == 1 && b.types[name] <: AbstractMatrix && only(kinds) !== :full && (b.axes[name] = only(kinds))
    nothing
end

# The arrays of an elementwise call whose result is a matrix may have other axes
# than it. Those with the same axes must have one size, and each must fit the
# matrices among them. `false` where all have the same axes.
function several_axes!(b::Builder, name, arrays)
    ndims(b.types[name]) == 2 || return false
    kinds = Symbol[axes_of(b, a) for a in arrays]
    allequal(kinds) && return false
    # Vectors apart from matrices with one column, which have another size.
    firsts = Dict{Tuple{Symbol,Int},Symbol}()
    for (a, kind) in zip(arrays, kinds)
        key = (kind, ndims(b.types[a]))
        haskey(firsts, key) ? same_size!(b, firsts[key], size_name(b, a)) : (firsts[key] = size_name(b, a))
    end
    full = get(firsts, (:full, 2), nothing)
    full === nothing && return allunique(first.(keys(firsts))) ||
        refuse("a dot over a vector, a sum over one axis and no matrix")
    b.parent[name] = full
    foreach(((key, thin),) -> key[1] === :full || push!(b.sizes, (full, thin)), sort!(collect(firsts)))
    true
end
function same_size!(b::Builder, x, y)
    x === y && return
    push!(b.sizes, (x, y))
    b.parent[y] = x
    nothing
end
# What checks a pair of sizes.
function size_check(b::Builder, x, y)
    kind = axes_of(b, y)
    axes_of(b, x) === :full && kind !== :full ? (kind === :column ? with_rows_of : with_columns_of) : with_one_size
end

# The cotangent `c` of each entry of the result of `s`, added up over the axes that
# the operand `x` does not have.
function over_axes!(w::Sweep, s, x, c)
    b = w.b
    result = axes_of(b, s.name)
    # Each entry of the result has its own part, also where they are all alike.
    axes_of(b, c) in (:none, result) || (c = over_entries!(b, of_kind, s.name, c))
    kind = axes_of(b, x)
    kind in (:none, result) && return c
    is_number(atom_type(b, c)) &&
        return let T = eltype(b.types[x]), count = write!(b, size, s.name, kind === :column ? 2 : 1)
            counted!(b, T, times!(b, T, c, count), count)
        end
    if b.types[x] <: AbstractVector
        solved = solved_row_sums!(b, eltype(b.types[x]), c)
        return solved === nothing ? write!(b, row_sums, c) : first(solved)
    end
    b.types[x] <: RowVector ? write!(b, column_sums, c) :
        write!(b, kind === :column ? totals_of_rows : totals_of_columns, c)
end
# Without a dot a row stays one: `2 * y'` is `(2 * y)'`, and `y' + z'` is `(y + z)'`. Of
# `y' + transpose(z)` Julia makes a matrix with one row.
function row_call!(b::Builder, f, ref, args)
    arrays = findall(a -> is_array(atom_type(b, a)), args)
    below = copy(args)
    for k in arrays
        row = atom_type(b, args[k]) <: RowVector ? get(b.definitions, args[k], nothing) : nothing
        row isa Statement && row.f in (adjoint, transpose) || return nothing
        row.f === b.definitions[args[first(arrays)]].f || return nothing
        below[k] = only(row.args)
    end
    refuse_an_own_method(b, f, Any[atom_type(b, a) for a in below])
    write!(b, b.definitions[args[first(arrays)]].f, apply!(b, f, ref, below, false))
end
# The cotangent of the row `x`, which is that of the vector it lies over.
function give_row!(w::Sweep, x, c)
    d = get(w.b.definitions, x, nothing)
    d isa Statement && d.f in (adjoint, transpose) || refuse("a row that is not written as `x'`")
    v, T = only(d.args), atom_type(w.b, c)
    is_number(T) || T <: AbstractVector ? give!(w, v, c) : give_update!(w, v, add_in_order!, c)
end

# --- the author's calls ---------------------------------------------------------------------

refuse_an_own_sum(b::Builder, f, types) =
    runs_an_own_method(b, f, types) && refuse("`", nameof(f), "` over an axis runs a method of yours here, which the gradient does not take")
"The axis in `f(x; dims = 1)` or `f(x; dims = 2)`, and the call without it, or `nothing`."
function taken_axis(args)
    keywords = Any[]
    rest = Any[]
    for a in args
        Meta.isexpr(a, :parameters) ? append!(keywords, a.args) : Meta.isexpr(a, :kw) ? push!(keywords, a) : push!(rest, a)
    end
    length(keywords) == 1 && Meta.isexpr(only(keywords), :kw, 2) || return nothing
    name, axis = only(keywords).args
    name === :dims && axis isa Int && axis in (1, 2) ? (axis, rest) : nothing
end

"`sum(x; dims)`, `sum(f, x; dims)` or `logsumexp(x; dims)` of a matrix, or `nothing`."
function over_one_axis!(b::Builder, s::Scope, head, args)
    taken = taken_axis(args)
    taken === nothing && return nothing
    axis, rest = taken
    f, _ = callee(b, s, head)
    if f === sum && length(rest) == 2
        g, gref = callee(b, s, rest[1])
        x = lower!(b, s, rest[2])
        refuse_an_own_sum(b, f, Any[Core.Typeof(g), atom_type(b, x)])
        x = apply!(b, g, gref, Any[x], true)
    elseif f in (sum, logsumexp) && length(rest) == 1
        x = lower!(b, s, only(rest))
        # Over data the author's method runs as it stands.
        is_active(b, x) && refuse_an_own_sum(b, f, Any[atom_type(b, x)])
    else
        return nothing
    end
    atom_type(b, x) <: AbstractMatrix || refuse("`", nameof(f), "` over an axis of a ", atom_type(b, x))
    is_structured(atom_type(b, x)) && (x = write!(b, dense, x))
    write!(b, f === sum ? (axis == 2 ? totals_of_rows : totals_of_columns) :
        axis == 2 ? logsumexp_of_rows : logsumexp_of_columns, x)
end

# --- the reverse --------------------------------------------------------------------------------

array_rule!(w::Sweep, ::Union{typeof(with_rows_of),typeof(with_columns_of)}, s::Statement, c) = give!(w, s.args[1], c)
array_rule!(w::Sweep, ::Union{typeof(totals_of_rows),typeof(totals_of_columns)}, s::Statement, c) =
    give!(w, only(s.args), is_number(atom_type(w.b, c)) ? c : over_entries!(w.b, of_kind, only(s.args), c))
array_rule!(w::Sweep, ::Union{typeof(logsumexp_of_rows),typeof(logsumexp_of_columns)}, s::Statement, c) =
    give!(w, only(s.args), over_entries!(w.b, share_of, only(s.args), s.name, c))
array_rule!(w::Sweep, ::Union{typeof(reshape),typeof(vec)}, s::Statement, c) =
    is_number(atom_type(w.b, c)) ? give!(w, first(s.args), c) : give_update!(w, first(s.args), add_in_order!, c)
