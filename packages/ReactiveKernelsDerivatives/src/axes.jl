# Arrays with different axes in one step: a dot over a matrix and a vector, a sum
# or a `logsumexp` over one axis, `reshape` and `vec`.

# --- what a generated kernel calls ---------------------------------------------------

# One number per row, as a matrix with one column, and one number per column, as a
# matrix with one row: what Julia gives for `dims = 2` and for `dims = 1`.
ReactiveKernels.@traceable totals_of_rows(A) = sum(A; dims = 2)
ReactiveKernels.@traceable totals_of_columns(A) = sum(A; dims = 1)
ReactiveKernels.@traceable logsumexp_of_rows(A) = logsumexp(A; dims = 2)
ReactiveKernels.@traceable logsumexp_of_columns(A) = logsumexp(A; dims = 1)
# What `logsumexp` hands on to one of its entries `x`. Where all of them are `-Inf`, none has a share,
# as with Enzyme, and an entry of `Inf` is all of the total: `x - total` alone is `NaN` at both.
@inline function share_of(x, total, c)
    t = ifelse(total == typemin(total), zero(total), total)
    c * exp(ifelse(x == t, zero(x - t), x - t))
end
ReactiveKernels.@traceable maximum_of_rows(A) = maximum(A; dims = 2)
ReactiveKernels.@traceable maximum_of_columns(A) = maximum(A; dims = 1)
ReactiveKernels.@traceable minimum_of_rows(A) = minimum(A; dims = 2)
ReactiveKernels.@traceable minimum_of_columns(A) = minimum(A; dims = 1)
# `maximum(abs, x)` is 0 where `x` has no entries, and so is that of a row without entries.
ReactiveKernels.@traceable largest_from_zero(x) = isempty(x) ? zero(eltype(x)) : maximum(x)
ReactiveKernels.@traceable largest_from_zero_of_rows(A) = maximum(A; dims = 2, init = zero(eltype(A)))
ReactiveKernels.@traceable largest_from_zero_of_columns(A) = maximum(A; dims = 1, init = zero(eltype(A)))
"What `maximum(f, x)` is of `f.(x)`; `extremum` is `maximum` or another function."
largest_of(extremum, f) = extremum === maximum && is_one_of(f, (abs, abs2)) ? largest_from_zero : extremum
# `c` at the entry of `x` that is the extremum `m`. Of several equal ones it is the first for
# `maximum` and the last for `minimum`, as with Enzyme.
add_at_maximum!(out, x, m, c) = add_at_extremum!(out, x, m, c, false)
add_at_minimum!(out, x, m, c) = add_at_extremum!(out, x, m, c, true)
function add_at_extremum!(out, x, m, c, last)
    isnan(m) && return out .+= c * m
    n = length(x)
    n == 0 && return out
    k = last ? n : 1
    # `0.0` and `-0.0` are two: only one of them is the extremum.
    while 1 <= k <= n && !(x[k] === m)
        k += last ? -1 : 1
    end
    # One of them is it. Were it not, this would throw.
    add_at_position!(out, k, c)
    out
end
add_at_position!(out, k, c) = out[k] += c
# By row and column, for the JavaScript printer.
function add_at_position!(out::AbstractMatrix, k, c)
    before = div(k - 1, size(out, 1))
    out[k - before * size(out, 1), before + 1] += c
end
# The same in each row or in each column of `A`, with an extremum and a cotangent for each.
add_at_maximum_of_rows!(out, A, m, c) = add_at_extremum_along!(out, A, m, c, false, 2)
add_at_minimum_of_rows!(out, A, m, c) = add_at_extremum_along!(out, A, m, c, true, 2)
add_at_maximum_of_columns!(out, A, m, c) = add_at_extremum_along!(out, A, m, c, false, 1)
add_at_minimum_of_columns!(out, A, m, c) = add_at_extremum_along!(out, A, m, c, true, 1)
function add_at_extremum_along!(out, A, m, c, last, axis)
    n = axis == 2 ? size(A, 2) : size(A, 1)
    n == 0 && return out
    for one in 1:length(m)
        value = c isa Number ? c : c[one]
        if isnan(m[one])
            for k in 1:n
                axis == 2 ? (out[one, k] += value * m[one]) : (out[k, one] += value * m[one])
            end
            continue
        end
        k = last ? n : 1
        while 1 <= k <= n && !((axis == 2 ? A[one, k] : A[k, one]) === m[one])
            k += last ? -1 : 1
        end
        axis == 2 ? (out[one, k] += value) : (out[k, one] += value)
    end
    out
end
# Without this, `maximum(q[2:end])` in a loop makes both arrays anew in each pass.
keep_nothing!(add_at_maximum!, add_at_minimum!)
writes_first!(add_at_maximum!, add_at_minimum!, add_at_maximum_of_rows!, add_at_minimum_of_rows!,
    add_at_maximum_of_columns!, add_at_minimum_of_columns!)
ReactiveKernels.@traceable running_down(A) = cumsum(A; dims = 1)
ReactiveKernels.@traceable running_across(A) = cumsum(A; dims = 2)
# What `cumsum` hands back: an entry is in every total from its own place on.
function add_running!(out, c)
    n, total = length(out), zero(eltype(out))
    for back in 1:n
        k = n + 1 - back
        total += c isa Number ? c : c[k]
        out[k] += total
    end
    out
end
function add_running_down!(out, c)
    n = size(out, 1)
    for j in 1:size(out, 2)
        total = zero(eltype(out))
        for back in 1:n
            k = n + 1 - back
            total += c isa Number ? c : c[k, j]
            out[k, j] += total
        end
    end
    out
end
function add_running_across!(out, c)
    n = size(out, 2)
    for i in 1:size(out, 1)
        total = zero(eltype(out))
        for back in 1:n
            k = n + 1 - back
            total += c isa Number ? c : c[i, k]
            out[i, k] += total
        end
    end
    out
end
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
writes_first!(add_running!, add_running_down!, add_running_across!, add_row_sums!, add_column_sums!, add_in_order!)
# `value`, once `x` is known to have one number per row, or per column, of `A`.
@inline with_rows_of(value, A, x) = (size(A, 1) == size(x, 1) || sizes_differ(A, x); value)
@inline with_columns_of(value, A, x) = (size(A, 2) == size(x, 2) || sizes_differ(A, x); value)

# --- which axes an array has -------------------------------------------------------------

const TOTALS = IdDict{Any,Symbol}(totals_of_rows => :column, logsumexp_of_rows => :column,
    maximum_of_rows => :column, largest_from_zero_of_rows => :column, minimum_of_rows => :column,
    totals_of_columns => :row, logsumexp_of_columns => :row,
    maximum_of_columns => :row, largest_from_zero_of_columns => :row, minimum_of_columns => :row)

"""
The axes that `a` has of a matrix: `:full`, or `:column` or `:row` for one number
per row or per column, or `:none` for a number.
"""
function axes_of(b::Builder, a)
    T = atom_type(b, a)
    is_array(T) || return :none
    ndims(T) == 1 ? :column : T <: RowVector ? :row : a isa Symbol ? get(b.axes, a, :full) : :full
end
# A dot runs over the parts of a tuple as well, so `sum(X; dims = 1) .* (1.0, 2.0)` has two rows.
one_in_a_dot(T) = is_number(T) || under_a_dot(T) <: Ref
# Elementwise calls keep the axes that all of their arrays have.
function note_axes!(b::Builder, s::Statement)
    b.types[s.name] <: AbstractMatrix || return
    kinds = haskey(TOTALS, s.f) ? Symbol[TOTALS[s.f]] :
        s.f === permutedims && length(s.args) == 1 && atom_type(b, only(s.args)) <: AbstractVector ? Symbol[:row] :
        s.dotted && all(a -> (T = atom_type(b, a); is_array(T) || one_in_a_dot(T)), s.args) ?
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
    c = with_bits!(b, eltype(b.types[x]), c)
    if b.types[x] <: AbstractVector
        solved = solved_row_sums!(b, eltype(b.types[x]), c)
        solved === nothing || return first(solved)
        # The core gives no buffer to an array that another function than `sum` turns into the
        # result of a statement with a loop: `row_sums` might hand it back.
        return w.inside === nothing ? write!(b, row_sums, c) : write!(b, vec, write!(b, totals_of_rows, c))
    end
    b.types[x] <: RowVector ? w.inside === nothing ? write!(b, column_sums, c) : write!(b, vec, write!(b, totals_of_columns, c)) :
        write!(b, kind === :column ? totals_of_rows : totals_of_columns, c)
end
# Without a dot a row stays one: `2 * y'` is `(2 * y)'`, and `y' + z'` is `(y + z)'`. Of
# `y' + transpose(z)` Julia makes a matrix with one row.
function row_call!(b::Builder, f, ref, args)
    arrays = findall(a -> is_array(atom_type(b, a)), args)
    rows = Type[atom_type(b, args[k]) for k in arrays]
    turn = first(rows) <: Adjoint ? adjoint : transpose
    all(T -> T <: RowVector && (T <: Adjoint) === (turn === adjoint), rows) || return nothing
    below = copy(args)
    for k in arrays
        row = get(b.definitions, args[k], nothing)
        # A row of data such as `y' * A` is turned back.
        below[k] = row isa Statement && row.f === turn ? only(row.args) :
            is_active(b, args[k]) ? (return nothing) : write!(b, turn, args[k])
    end
    refuse_an_own_method(b, f, Any[atom_type(b, a) for a in below])
    write!(b, turn, apply!(b, f, ref, below, false))
end
# The cotangent of the row `x`, which is that of the vector it lies over.
function give_row!(w::Sweep, x, c)
    d = get(w.b.definitions, x, nothing)
    d isa Statement && is_one_of(d.f, (adjoint, transpose)) || refuse("a row that is not written as `x'`")
    v, T = only(d.args), atom_type(w.b, c)
    is_number(T) || T <: AbstractVector ? give!(w, v, c) : give_update!(w, v, add_in_order!, c)
end

# --- the author's calls ---------------------------------------------------------------------

"Whether a method of the author's runs for `f(xs...)` or `f(xs...; by = 1)`. One with keywords has one without them beside it, unless it is written for `kwcall`."
runs_an_own_form(b::Builder, f, types) = runs_an_own_method(b, f, types) || runs_an_own_method(b, Core.kwcall, Any[NamedTuple, Core.Typeof(f), types...], f)
refuse_an_own_sum(b::Builder, f, types) =
    runs_an_own_form(b, f, types) && refuse("`", nameof(f), "` over an axis runs a method of yours here, which the gradient does not take")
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

"The call `f(x; dims = axis)` or `f(g, x; dims = axis)` as the author wrote it, for the type that Julia has for it."
struct OverAnAxis{axis,F,G}
    f::F
    g::G
end
OverAnAxis{axis}(f::F, g::G) where {axis,F,G} = OverAnAxis{axis,F,G}(f, g)
(over::OverAnAxis{axis})(x) where {axis} = over.g === nothing ? over.f(x; dims = axis) : over.f(over.g, x; dims = axis)

"`sum(x; dims)`, `sum(f, x; dims)` or `logsumexp(x; dims)` of a matrix, or `nothing`."
function over_one_axis!(b::Builder, s::Scope, head, args)
    taken = taken_axis(args)
    taken === nothing && return nothing
    axis, rest = taken
    f, _ = callee(b, s, head)
    g = nothing
    if is_one_of(f, (sum, maximum, minimum)) && length(rest) == 2
        g, gref = callee(b, s, rest[1])
        x = lower!(b, s, rest[2])
        of = x
        refuse_an_own_sum(b, f, Any[Core.Typeof(g), atom_type(b, x)])
        refuse_an_own_sum(b, mapreduce, Any[Core.Typeof(g), typeof(reduces_with(f)), atom_type(b, x)])
        refuse_an_own_way(b, f, Core.Typeof(g), Any[atom_type(b, x)])
        x = apply!(b, g, gref, Any[x], true)
        any(T -> runs_an_own_reduction(b, f, T), added_up(b, x)) && refuse_an_own_reduction(f, atom_type(b, x))
    elseif haskey(OVER_AN_AXIS, f) && length(rest) == 1
        x = lower!(b, s, only(rest))
        of = x
        # Of data, these below are the author's calls as they stand, and run their method.
        if is_active(b, x)
            refuse_an_own_sum(b, f, Any[atom_type(b, x)])
            f in (sum, maximum, minimum) && refuse_an_own_sum(b, mapreduce, Any[typeof(identity), typeof(reduces_with(f)), atom_type(b, x)])
            refuse_an_own_way(b, f, typeof(identity), Any[atom_type(b, x)])
        end
    else
        return nothing
    end
    whole_call(value) = (keep_maker!(b, value, MadeBy(OverAnAxis{axis}(f, g), Any[of], false)); value)
    f === cumsum && axis == 1 && atom_type(b, x) <: AbstractVector && return whole_call(write!(b, cumsum, x))
    atom_type(b, x) <: AbstractMatrix || refuse("`", nameof(f), "` over an axis of a ", atom_type(b, x))
    f === cumsum && !has_running_sums(atom_type(b, x), axis) &&
        refuse("`cumsum` with `dims = ", axis, "` of a ", atom_type(b, x), ", for which Julia has none")
    # The plain matrix of a triangle or a `Symmetric`, unless a method of the author's runs for one of the two. Then data is added up as Julia does.
    if is_structured(atom_type(b, x))
        own = any(T -> runs_an_own_reduction(b, f, T), added_up(b, x))
        own && is_active(b, x) && refuse_an_own_reduction(f, total_type(atom_type(b, x)))
        own || (x = write!(b, dense, x))
    end
    whole_call(write!(b, OVER_AN_AXIS[largest_of(f, g)][axis], x))
end
"""
`sum(abs2, X .- m; dims)` or `sum(abs2, X; dims)` for the sum `s`, or `nothing`.

ReactiveKernels adds up these squares in one loop. As the sum of `abs2.(X .- m)` they take an
array as large as `X` first. Only where the author wrote this sum: a target that compiles the
kernel has it then, and the gradient's total is the kernel's, to the last digit.
"""
function sum_of_squares(b::Builder, s::Statement, args)
    axis = s.f === totals_of_rows ? 2 : 1
    squares, of = only(s.args), only(args)
    # As a name the squares have an array already, which something else reads too.
    squares isa Symbol && Meta.isexpr(of, :., 2) || return nothing
    any(m -> m isa MadeBy && m.f isa OverAnAxis{axis,typeof(sum),typeof(abs2)}, get(Vector{Any}, b.held.makers, s.name)) || return nothing
    made = get(b.definitions, squares, nothing)
    made isa Statement && made.dotted && made.f === abs2 || return nothing
    X = only(of.args[2].args)
    if X isa Symbol
        atom_type(b, X) <: Matrix{<:Base.IEEEFloat} || return nothing
    else
        # The differences that the core has this loop for.
        Meta.isexpr(X, :call, 3) && X.args[1] === :.- && all(a -> a isa Symbol, X.args[2:3]) || return nothing
        atom_type(b, X.args[2]) === Matrix{Float64} && atom_type(b, X.args[3]) <: Union{Vector{Float64},Matrix{Float64}} || return nothing
    end
    Expr(:call, GlobalRef(Base, :sum), Expr(:parameters, Expr(:kw, :dims, axis)), spelled(b, GlobalRef(Base, :abs2)), X)
end
# The types that the author's array `x` has where it is added up: its own, and that of the plain matrix the gradient makes of it.
added_up(b::Builder, x) = unique(Any[atom_type(b, x), total_type(atom_type(b, x))])
"Whether a method of the author's runs where Julia computes `f(x)` or `f(x; dims)` for an `x` of type `T`. One for `maximum` is none for a `sum`; both come to `mapreduce`."
runs_an_own_reduction(b::Builder, f, T) = runs_an_own_form(b, f, Any[T]) ||
    f in (sum, maximum, minimum) && runs_an_own_form(b, mapreduce, Any[typeof(identity), typeof(reduces_with(f)), T]) ||
    own_way(b, f, typeof(identity), Any[T]; alone = true) !== nothing
refuse_an_own_reduction(f, T) = refuse("the gradient writes this with the `", nameof(f), "` over an axis of a ", T, ", for which a method of yours runs. Julia need not run that here")
# Julia writes the running sums into a matrix of the same kind, and throws where that does not hold them.
has_running_sums(T::Type, axis) = !(T <: Union{Symmetric,Hermitian,Diagonal,
    axis == 1 ? Union{UpperTriangular,UnitUpperTriangular} : Union{LowerTriangular,UnitLowerTriangular}})
# What stands for each with `dims = 1` and with `dims = 2`.
const OVER_AN_AXIS = IdDict{Any,Tuple{Function,Function}}(sum => (totals_of_columns, totals_of_rows),
    logsumexp => (logsumexp_of_columns, logsumexp_of_rows), maximum => (maximum_of_columns, maximum_of_rows),
    largest_from_zero => (largest_from_zero_of_columns, largest_from_zero_of_rows),
    minimum => (minimum_of_columns, minimum_of_rows), cumsum => (running_down, running_across))

# --- the reverse --------------------------------------------------------------------------------

array_rule!(w::Sweep, ::Union{typeof(with_rows_of),typeof(with_columns_of)}, s::Statement, c) = give!(w, s.args[1], c)
array_rule!(w::Sweep, ::Union{typeof(totals_of_rows),typeof(totals_of_columns)}, s::Statement, c) =
    give!(w, only(s.args), is_number(atom_type(w.b, c)) ? c : over_entries!(w.b, of_kind, unsquared(w.b, only(s.args)), c))
# `D` for `abs2.(D)` of a plain matrix: the slope needs the kind and the axes of its entries only,
# and those of `D` are the same. Then nothing but the sum reads the squares (`sum_of_squares`).
function unsquared(b::Builder, A)
    made = A isa Symbol ? get(b.definitions, A, nothing) : nothing
    made isa Statement && made.dotted && made.f === abs2 || return A
    D = only(made.args)
    atom_type(b, D) === atom_type(b, A) && atom_type(b, A) <: Matrix{<:AbstractFloat} ? D : A
end
array_rule!(w::Sweep, ::Union{typeof(logsumexp_of_rows),typeof(logsumexp_of_columns)}, s::Statement, c) =
    give!(w, only(s.args), over_entries!(w.b, share_of, only(s.args), s.name, c))
array_rule!(w::Sweep, ::Union{typeof(reshape),typeof(vec)}, s::Statement, c) =
    is_number(atom_type(w.b, c)) ? give!(w, first(s.args), c) : give_update!(w, first(s.args), add_in_order!, c)

for (f, add!) in ((:maximum, :add_at_maximum!), (:minimum, :add_at_minimum!), (:maximum_of_rows, :add_at_maximum_of_rows!),
        (:minimum_of_rows, :add_at_minimum_of_rows!), (:maximum_of_columns, :add_at_maximum_of_columns!),
        (:minimum_of_columns, :add_at_minimum_of_columns!), (:largest_from_zero, :add_at_maximum!),
        (:largest_from_zero_of_rows, :add_at_maximum_of_rows!), (:largest_from_zero_of_columns, :add_at_maximum_of_columns!))
    @eval array_rule!(w::Sweep, ::typeof($f), s::Statement, c) =
        give_update!(w, only(s.args), $add!, only(s.args), s.name, c)
end

array_rule!(w::Sweep, ::typeof(cumsum), s::Statement, c) = give_update!(w, only(s.args), add_running!, c)
array_rule!(w::Sweep, ::typeof(running_down), s::Statement, c) = give_update!(w, only(s.args), add_running_down!, c)
array_rule!(w::Sweep, ::typeof(running_across), s::Statement, c) = give_update!(w, only(s.args), add_running_across!, c)

# --- arrays beside and below each other ----------------------------------------------------

const PLAIN_PARTS = Union{Number,AbstractVector,Matrix,RowVector}
const Beside = Union{typeof(hcat),typeof(vcat)}
# Of the cotangent of `hcat` each array gets its own columns, and of that of `vcat` its own rows.
function array_rule!(w::Sweep, f::Beside, s::Statement, c)
    b, axis = w.b, f === hcat ? 2 : 1
    # A part of `c'` would be made anew each time.
    d = atom_type(b, c) <: Union{Adjoint,Transpose} ? get(b.definitions, c, nothing) : nothing
    d isa Statement && is_one_of(d.f, (adjoint, transpose)) && atom_type(b, only(d.args)) <: Matrix && (c = write!(b, permutedims, only(d.args)))
    plus(m, n) = m === 0 ? n : m isa Int && n isa Int ? m + n : write!(b, +, m, n)
    before = 0
    for x in s.args
        T = atom_type(b, x)
        # One column or row, or as many as the array has when the gradient runs. A matrix with one
        # row, such as `permutedims(v)`, is not asked: a loop would have to keep it for that.
        single = T <: Union{Number,axis == 2 ? AbstractVector : RowVector}
        count = single || T <: AbstractMatrix && axes_of(b, x) === (axis == 2 ? :column : :row) ? 1 :
            T <: AbstractVector ? write!(b, length, x) : write!(b, size, x, axis)
        upto = plus(before, count)
        if is_active(b, x)
            place = single ? upto : write!(b, (:), plus(before, 1), upto)
            across = T <: Union{Number,axis == 2 ? RowVector : AbstractVector} ? 1 : GlobalRef(Base, :(:))
            part = is_number(atom_type(b, c)) ? c :
                write!(b, getindex, c, (b.types[s.name] <: AbstractVector ? (place,) : axis == 2 ? (across, place) : (place, across))...)
            T <: RowVector ? give_row!(w, x, part) : give!(w, x, part)
        end
        before = upto
    end
end
array_rule!(w::Sweep, ::typeof(permutedims), s::Statement, c) = is_number(atom_type(w.b, c)) ? give!(w, only(s.args), c) :
    atom_type(w.b, only(s.args)) <: AbstractVector ? give_update!(w, only(s.args), add_in_order!, c) :
    give!(w, only(s.args), write!(w.b, transpose, c))

# Each makes an array of its own. `permutedims` does not: of a vector it shows the vector's memory.
append!(OWN_MEMORY, Any[hcat, vcat, cumsum, running_down, running_across])
# The size of what these give follows from those of their operands.
append!(SIZED_BY_ARRAYS, Any[hcat, vcat, permutedims, cumsum, running_down, running_across, keys(TOTALS)...])

# These keep their call, which has a reverse above.
function matrix_call!(b::Builder, f::Beside, args)
    any(a -> is_active(b, a), args) || return nothing
    args = plain!(b, args)
    # `hcat(x', y')` is the row `vcat(x, y)'`.
    if f === hcat && any(a -> atom_type(b, a) <: RowVector, args) && all(a -> atom_type(b, a) <: Union{Number,RowVector}, args)
        row = row_call!(b, vcat, GlobalRef(Base, :vcat), args)
        row === nothing || return row
    end
    # Beside a sparse vector it is a sparse array, for one.
    T = Base.promote_op(f, (atom_type(b, a) for a in args)...)
    T <: Union{Vector,Matrix} || refuse("`", nameof(f), "` that gives a ", T)
    all(a -> atom_type(b, a) <: PLAIN_PARTS, args) ? write!(b, f, args...) : nothing
end
matrix_call!(b::Builder, f::Union{typeof(maximum),typeof(minimum),typeof(permutedims),typeof(cumsum)}, args) =
    length(args) == 1 && is_active(b, only(args)) && atom_type(b, only(args)) <: Union{AbstractVector,Matrix} ?
        write!(b, f, only(args)) : nothing
