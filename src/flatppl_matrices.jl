# Matrix operands of a broadcast, a product or a plate. Every size in the
# emitted text comes from an operand's shape; the bound sizes only check it.

# Emit a shared helper on its first use and reuse it by name afterwards.
function once!(define, ctx, key)
    get!(ctx.emitted, key) do
        id = "$(ctx.name)_$key"
        # `define` can emit helpers of its own, which must come first.
        definition = define(id)
        push!(ctx.definitions, definition)
        id
    end
end

# Julia broadcasts a vector as one column and repeats an axis of length
# one. FlatPPL repeats such an axis of a rectangular array the same way.
grid_axes(x::Union{MatrixTerm,DiscreteMatrix}) = (x.rows, x.cols)
grid_axes(x::Term) = (something(x.n, 1), 1)
grid_code(x::Union{MatrixTerm,DiscreteMatrix}) = x.code
grid_code(x::Term) = x.n === nothing ? x.code : "colstack([$x])"
is_numeric_grid(x) = x isa Union{MatrixTerm,DiscreteMatrix} || x isa Term && !x.mapped && x.element in (Float64, Int)
# The entries of an operand, repeated over a grid of n entries. Integers keep
# their type and range, so an operation promotes them as Julia does.
grid_entries(x::MatrixTerm, n, mapped) = Term(x.code, Float64, n, nothing, mapped)
grid_entries(x::DiscreteMatrix, n, mapped) = Term(x.code, x.values.element, n, x.values.bounds, mapped)
grid_entries(x::Term, n, mapped) = Term(grid_code(x), x.element, n, x.bounds, mapped)
function grid_axis(sizes)
    long = unique(filter(!=(1), sizes))
    length(long) <= 1 || unsupported("unequal matrix plate axes")
    isempty(long) ? 1 : only(long)
end
grid_shape(args) = (grid_axis([grid_axes(x)[1] for x in args]),
                    grid_axis([grid_axes(x)[2] for x in args]))

function matrix_broadcast!(ctx, f, args)
    all(is_numeric_grid, args) || unsupported("matrix broadcast requires real or integer operands")
    mats = filter(x -> x isa Union{MatrixTerm,DiscreteMatrix}, args)
    m = first(mats)
    # Packed matrices of one shape keep their column-major sequence.
    packed = all(x -> x isa MatrixTerm && x.packed !== nothing && grid_axes(x) == grid_axes(m), mats) &&
             all(x -> x isa MatrixTerm || x.n === nothing, args)
    rows, cols = packed ? grid_axes(m) : grid_shape(args)
    cell = map(args) do x
        x isa Term && x.n === nothing && return x
        packed ? x.packed.values : grid_entries(x, rows * cols, false)
    end
    y = scalar!(ctx, f, cell; broadcast=true)
    y.element === Bool && return DiscreteMatrix(y.code, rows, cols, BitMatrix, mapped(y, false))
    y.element === Float64 || unsupported("integer matrix broadcast result")
    packed && return stack_columns(y, m.packed.rows, rows, cols, Matrix{Float64})
    MatrixTerm(y.code, rows, cols, Matrix{Float64}, nothing)
end

# Julia multiplies the transpose of a vector by a vector to a scalar, but a
# matrix of one row, such as permutedims(v), to a vector of one entry.
is_row_vector(x) = x isa MatrixTerm && x.rows == 1 && Base.promote_op(*, x.julia_type, Vector{Float64}) === Float64
function row_vector(f, x)
    x.element in (Float64, Int) || unsupported("$f requires real or integer entries")
    stack_columns(x, Term("1", Int, nothing, (1, 1)), 1, x.n, Base.promote_op(f, argument_type(x)))
end

function matrix_product(a, b)
    a isa MatrixTerm || unsupported("expected a matrix on the left of a product")
    if b isa MatrixTerm
        a.cols == b.rows || unsupported("incompatible matrix dimensions")
        T = is_row_vector(a) ? Base.promote_op(*, a.julia_type, b.julia_type) : Matrix{Float64}
        return MatrixTerm("($a * $b)", a.rows, b.cols, T, nothing)
    end
    b isa Term && b.element === Float64 && b.n !== nothing && !b.mapped ||
        unsupported("expected matrix times a real vector or matrix")
    a.cols == b.n || unsupported("incompatible matrix and vector dimensions")
    is_row_vector(a) ? Term("($a * $b)[1]", Float64) : Term("($a * $b)", Float64, a.rows)
end

# Read a matrix column by column, which is Julia's storage order.
function column_major!(ctx, x::MatrixTerm)
    x.packed === nothing || return x.packed.values
    column = once!(id -> "$id(m, j) = m[:, j]", ctx, :column)
    join = once!(id -> "$id(m) = joinblocks($column.([m], indicesof(m[1, :])))", ctx, :vec)
    Term("$join($x)", Float64, x.rows * x.cols)
end

# One vector per row or per column of a matrix, for a plate over them.
function slices!(ctx, f, args)
    length(args) == 1 && only(args) isa MatrixTerm || unsupported("$f requires a real matrix")
    x = only(args)
    S = eltype(Base.promote_op(f, x.julia_type))
    if f === eachcol
        column = once!(id -> "$id(m, j) = m[:, j]", ctx, :column)
        columns = once!(id -> "$id(m) = $column.([m], indicesof(m[1, :]))", ctx, :columns)
        return MatrixSlices("$columns($x)", x.cols, x.rows, S)
    end
    row = once!(id -> "$id(m, i) = m[i, :]", ctx, :row)
    rows = once!(id -> "$id(m) = $row.([m], indicesof(m[:, 1]))", ctx, :rows)
    MatrixSlices("$rows($x)", x.rows, x.cols, S)
end

# A vector whose entries are all the same scalar. The array sizes or bound
# integers of its length keep the length out of the text.
function filled!(ctx, args)
    length(args) == 2 || unsupported("expected a value and one length for fill")
    x, n = args
    layout = n isa Term && n.mapped ? get(ctx.layouts, n, nothing) : nothing
    if layout !== nothing && x isa Term && x.element === Float64 && (x.n === nothing || x.mapped)
        return CellValues(x.n === nothing ? "fill($x, lengthof($(layout.record).starts))" :
                          cell_entries(ctx, layout, x), layout)
    end
    x isa Term && x.n === nothing && x.element in (Float64, Int) ||
        unsupported("fill requires one real or integer value")
    # A length such as n - ifelse(drop, 1, 0) follows from bound values too.
    m = n isa Term && n.element === Int && n.n === nothing ? known(ctx, n) : nothing
    m isa Int && m > 0 || unsupported("fill requires one positive length")
    Term("fill($x, $n)", x.element, m, x.bounds)
end

# Vectors and matrices side by side. Their column-major sequences follow
# one another in the result.
function hcat_columns!(ctx, args)
    !isempty(args) && all(x -> x isa MatrixTerm ||
        x isa Term && !x.mapped && x.element === Float64 && x.n !== nothing, args) ||
        unsupported("hcat requires real vectors or matrices")
    m, _ = grid_axes(first(args))
    all(x -> grid_axes(x)[1] == m, args) || unsupported("unequal hcat row counts")
    k = sum(x -> grid_axes(x)[2], args)
    parts = map(x -> x isa Term ? x : column_major!(ctx, x), args)
    code = length(parts) == 1 ? only(parts).code : "cat($(join(parts, ", ")))"
    x = first(args)
    rows = Term(x isa Term ? "lengthof($x)" : "sizeof($x)[1]", Int, nothing, (m, m))
    stack_columns(Term(code, Float64, m * k), rows, m, k, Matrix{Float64})
end

# `reshape(x, m, :)` and `reshape(x, :, k)` leave one length to the vector's.
# Two methods, because Julia 1.10 can take the wrong branch of a choice by
# `rows === (:)` in compiled code.
function open_reshape(x, rows, ::Colon)
    m, k, T = open_lengths(x, rows, (Int, Colon))
    stack_columns(x, rows, m, k, T)
end
function open_reshape(x, ::Colon, cols)
    k, m, T = open_lengths(x, cols, (Colon, Int))
    stack_columns(x, Term("div(lengthof($x), $cols)", Int, nothing, (m, m)), m, k, T)
end
# The given length, the remaining one and the type of Julia's result.
function open_lengths(x, given, dims)
    x isa Term && x.element in (Float64, Int) && x.n !== nothing && !x.mapped ||
        unsupported("reshape requires a real or integer vector")
    given isa Term && given.element === Int && given.n === nothing &&
        given.bounds !== nothing && first(given.bounds) == last(given.bounds) &&
        first(given.bounds) > 0 || unsupported("invalid reshape dimensions")
    d = first(given.bounds)
    q, r = divrem(x.n, d)
    r == 0 || unsupported("incompatible reshape dimensions")
    T = Base.promote_op(reshape, argument_type(x), dims...)
    isconcretetype(T) && T <: AbstractMatrix{x.element} || unsupported("unknown reshape type")
    d, q, T
end

# Operands of a plate over two axes that differ in shape. An expression
# reading only one of them has just that operand's shape, so repeat the
# result over the axes of all of them.
function grid_plate!(ctx, r, args, shared)
    iterated = [x for (j, x) in enumerate(args) if !(j in shared || x isa Function)]
    all(is_numeric_grid, iterated) || unsupported("matrix plate requires real or integer vectors or matrices")
    rows, cols = grid_shape(iterated)
    n = rows * cols
    cell = map(enumerate(args)) do (j, x)
        (j in shared || x isa Function || x isa Term && x.n === nothing) && return x
        grid_entries(x, n, true)
    end
    y = only(body!(ctx, RK.plate_body(r), cell))
    y isa Term && y.mapped && y.n == n && y.element === Float64 ||
        unsupported("non-real matrix plate result")
    codes = unique(grid_code(x) for x in iterated if !(x isa Term && x.n === nothing))
    fill = "$(ctx.name)_fill$(length(ctx.definitions)+1)"
    formals = join(("a$j" for j in eachindex(codes)), ", ")
    push!(ctx.definitions, "$fill(value, $formals) = value")
    MatrixTerm("$fill.($y, $(join(codes, ", ")))", rows, cols, Matrix{Float64}, nothing)
end
