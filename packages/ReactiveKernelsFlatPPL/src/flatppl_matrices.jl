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
row_sums(x::MatrixTerm) = Term("($x * ones(sizeof($x)[2]))", Float64, x.rows)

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
    packed && return stack_columns(ctx, y, m.packed.rows, rows, cols, Matrix{Float64})
    MatrixTerm(y.code, rows, cols, Matrix{Float64}, nothing)
end

# A matrix formed in the function of one cell. FlatPPL cannot run splitblocks
# for many cells at once, so each column gathers its own block of the vector.
function gathered_columns!(ctx, x, rows)
    block = once!(id -> "$id(x, i, j) = x[(j - 1) * lengthof(i) .+ i]", ctx, :block)
    stack = once!(ctx, :stack) do id
        "$id(x, i) = colstack($block.([x], [i], indicesof(zeros(div(lengthof(x), lengthof(i))))))"
    end
    "$stack($x, $(row_numbers!(ctx, rows)))"
end
# FlatPPL fixes array sizes when it compiles. The number that a plate passes to
# its cells is not fixed, but the length of an array is. So a shared row count
# reaches the cell as the vector 1:rows, built outside the plate.
function row_numbers!(ctx, rows)
    if standalone_step(ctx) && !step_size(ctx, rows)
        return step_range!(ctx, Term("1", Int, nothing, (1, 1)), rows).code
    end
    (!haskey(ctx, :cell) || is_size(ctx, rows)) && return "indicesof(zeros($rows))"
    count = outside_cell(ctx, rows)
    count === nothing && unsupported("an array formed in a cell needs its length from an array size, " *
        "a literal or an integer that all cells share")
    actual = "[$(row_numbers!(ctx.cell.parent, count))]"
    slot = findfirst(==(actual), ctx.cell.actual)
    slot === nothing && (slot = length(push!(ctx.cell.actual, actual)))
    "arg$slot"
end
function fixed_length!(ctx, n)
    needs_axis = standalone_step(ctx) ? !step_size(ctx, n) : haskey(ctx, :cell) && !is_size(ctx, n)
    needs_axis || return check_size(ctx, n)
    Term("lengthof($(row_numbers!(ctx, n)))", Int, nothing, n.bounds)
end
# Rebuild an integer in the caller's scope using only shared operands.
outside_cell(ctx, n) = outside(ctx, ctx.cell, n)
function outside(ctx, scope, n)
    haskey(scope.shared, n) && return scope.shared[n]
    occursin(r"^\d+\z", n.code) && return n
    source = get(ctx.values, n, nothing)
    source isa Deferred || return nothing
    if source.f === prod
        x = get(scope.shared, only(source.args), nothing)
        return x === nothing ? nothing : prod!(scope.parent, x)
    end
    any(f -> f === source.f, (+, -, *, div, min, max)) || return nothing
    args = map(x -> outside(ctx, scope, x), source.args)
    any(isnothing, args) ? nothing : scalar!(scope.parent, source.f, args)
end

# Julia multiplies the transpose of a vector by a vector to a scalar, but a
# matrix of one row, such as permutedims(v), to a vector of one entry.
is_row_vector(x) = x isa MatrixTerm && x.rows == 1 && Base.promote_op(*, x.julia_type, Vector{Float64}) === Float64
function row_vector(ctx, f, x)
    x.element in (Float64, Int) || unsupported("$f requires real or integer entries")
    stack_columns(ctx, x, Term("1", Int, nothing, (1, 1)), 1, x.n, Base.promote_op(f, argument_type(x)))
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
function column_major_code!(ctx, x)
    column = once!(id -> "$id(m, j) = m[:, j]", ctx, :column)
    join = once!(id -> "$id(m) = joinblocks($column.([m], indicesof(m[1, :])))", ctx, :vec)
    "$join($x)"
end
function column_major!(ctx, x::MatrixTerm)
    x.packed === nothing || return x.packed.values
    Term(column_major_code!(ctx, x), Float64, x.rows * x.cols)
end
function column_major!(ctx, x::DiscreteMatrix)
    x.values.code == x.code || return x.values
    # Keep the binding's index values under the expression a gather will see.
    formal_arg(ctx, ctx, x.values, column_major_code!(ctx, x))
end

# Julia keeps the axis that logsumexp reduces, with length one, until a caller
# uses vec.
function logsumexp_axis!(ctx, x, d)
    x isa MatrixTerm || unsupported("logsumexp over dims requires a real matrix")
    slice, count, key, n = d == 1 ? ("m[:, i]", "m[1, :]", :logsumexp_column, x.cols) :
                                    ("m[i, :]", "m[:, 1]", :logsumexp_row, x.rows)
    entry = once!(id -> "$id(m, i) = logsumexp($slice)", ctx, key)
    each = once!(id -> "$id(m) = $entry.([m], indicesof($count))", ctx, Symbol(key, :s))
    rows = d == 1 ? Term("1", Int, nothing, (1, 1)) : Term("sizeof($x)[1]", Int, nothing, (n, n))
    stack_columns(ctx, Term("$each($x)", Float64, n), rows, d == 1 ? 1 : n, d == 1 ? n : 1, Matrix{Float64})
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
    Term("fill($x, $(fixed_length!(ctx, n)))", x.element, m, x.bounds)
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
    stack_columns(ctx, Term(code, Float64, m * k), rows, m, k, Matrix{Float64})
end

# `reshape(x, m, :)` and `reshape(x, :, k)` leave one length to the vector's.
# Two methods, because Julia 1.10 can take the wrong branch of a choice by
# `rows === (:)` in compiled code.
function open_reshape(ctx, x, rows, ::Colon)
    m, k, T = open_lengths(x, rows, (Int, Colon))
    stack_columns(ctx, x, rows, m, k, T)
end
function open_reshape(ctx, x, ::Colon, cols)
    k, m, T = open_lengths(x, cols, (Colon, Int))
    count, cols = Term("lengthof($x)", Int, nothing, (x.n, x.n)), fixed_length!(ctx, cols)
    rows = defer!(ctx, Term("div($count, $cols)", Int, nothing, (m, m)), div, (count, cols))
    stack_columns(ctx, x, rows, m, k, T)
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
    # A value that ignores the entries fills the matrix like any other.
    y isa Term && (y.mapped ? y.n == n : y.n === nothing) && y.element === Float64 ||
        unsupported("non-real matrix plate result")
    codes = unique(grid_code(x) for x in iterated if !(x isa Term && x.n === nothing))
    fill = "$(ctx.name)_fill$(length(ctx.definitions)+1)"
    formals = join(("a$j" for j in eachindex(codes)), ", ")
    push!(ctx.definitions, "$fill(value, $formals) = value")
    MatrixTerm("$fill.($y, $(join(codes, ", ")))", rows, cols, Matrix{Float64}, nothing)
end

# Factorizations that return a flag. FlatPPL averages the two triangles of a
# matrix and has no flag, and its solve stops the whole run at a singular
# matrix. So each helper first decides whether Julia succeeds, and then works
# on an identity where it does not. The derivative there is zero, as in JAX.
column_numbers!(ctx) = once!(id -> "$id(m) = rowstack([indicesof(m[1, :])])", ctx, :column_numbers)
function in_triangle!(ctx, lower)
    j = column_numbers!(ctx)
    lower ? "transpose($j(m)) .>= $j(m)" : "transpose($j(m)) .<= $j(m)"
end
or_identity!(ctx) = once!(ctx, :or_identity) do id
    j = column_numbers!(ctx)
    "$id(m, ok) = ifelse.(ok, m, ifelse.(transpose($j(m)) .== $j(m), 1.0, 0.0))"
end
is_square(x) = x isa MatrixTerm && x.rows == x.cols

# Follow the operands of a cell function back to the inputs of the program.
# A constant or fixed covariance cannot improve on another trial.
function reads_trial(ctx, code)
    # A matrix can take its dimensions from a sample without reading
    # any of its entries. Skip the operands of shape queries.
    nodes, root = text_nodes(code)
    values = String[]
    function visit(parts)
        occursin(r"^(lengthof|sizeof|indicesof)\(", first(parts)) && return
        for part in parts
            part isa Int ? visit(nodes[part]) : push!(values, part)
        end
    end
    visit(root)
    text = (join(values, " "),)
    haskey(ctx, :cell) || return any(name -> reads(text, name), ctx.trial_ports)
    cell = ctx.cell
    any(j -> reads(text, "arg$j") && reads_trial(cell.parent, cell.actual[j]), eachindex(cell.actual))
end

function trial_check!(ctx, code)
    ctx.trial_checks === nothing && unsupported("a numerical rejection inside a local function")
    push!(ctx.trial_checks, code)
end

function checked_cholesky!(ctx, args)
    length(args) == 2 && last(args) isa Constant && last(args).value isa RK.FactorizationFailure ||
        unsupported("rk_cholesky_lower throws where a matrix has no " *
            "factor, and FlatPPL has no exceptions. rk_try_cholesky_lower returns a flag instead")
    x = first(args)
    is_square(x) || unsupported("rk_cholesky_lower requires a square real matrix")
    ctx.trial_checks === nothing && unsupported("a numerical rejection inside a local function")
    reads_trial(ctx, x.code) || unsupported("rk_cholesky_lower of a fixed matrix cannot reject a trial")
    factor, ok = try_cholesky!(ctx, (x,); reject=true)
    # NaNs in the lower triangle alone would let a read above it return
    # zero, or a comparison turn the failure into a finite answer.
    trial_check!(ctx, ok.code)
    factor
end

function try_cholesky!(ctx, args; reject=false)
    length(args) == 1 && is_square(only(args)) || unsupported("rk_try_cholesky_lower requires a square real matrix")
    x = only(args)
    lower = in_triangle!(ctx, true)
    mirrored = once!(id -> "$id(m) = ifelse.($lower, m, transpose(m))", ctx, :mirrored)
    factored = once!(id -> "$id(m) = lall(0.0 .< diag(lower_cholesky($mirrored(m)), 0))", ctx, :factored)
    # In the rejecting form the caller masks the final result. Keep the
    # identity here so a later product's reverse pass never sees a NaN factor.
    factor = once!(ctx, reject ? :trial_factor : :factor) do id
        safe = "lower_cholesky($(or_identity!(ctx))($mirrored(m), ok))"
        result = reject ? safe : "ifelse.(ok, $safe, ifelse.($lower, $NOT_A_NUMBER, 0.0))"
        "$id(m, ok) = $result"
    end
    ok = Term("$factored($x)", Bool)
    T = fieldtype(Base.promote_op(RK.rk_try_cholesky_lower, x.julia_type), 1)
    (MatrixTerm("$factor($x, $ok)", x.rows, x.cols, T, nothing), ok)
end

# Julia solves with a matrix or right-hand side that is not finite too, and
# the entries it can compute are finite. The target answers NaN for all.
function try_solve!(ctx, args)
    length(args) == 2 && is_square(args[1]) && args[1].julia_type <:
        Union{LinearAlgebra.LowerTriangular,LinearAlgebra.UpperTriangular} ||
        unsupported("rk_try_triangular_solve requires a LowerTriangular or UpperTriangular matrix")
    t, b = args
    vector = b isa Term && b.element === Float64 && b.n !== nothing && !b.mapped
    vector || b isa MatrixTerm || unsupported("rk_try_triangular_solve requires a real vector or matrix")
    grid_axes(b)[1] == t.rows || unsupported("incompatible matrix and right-hand side")
    regular = once!(id -> "$id(m) = lall(0.0 .< abs.(diag(m, 0)))", ctx, :regular)
    solvable = once!(ctx, :solvable) do id
        "$id(m, b) = ($regular(m) && isfinite(sum(0.0 .* m))) && isfinite(sum(0.0 .* b))"
    end
    solve = once!(ctx, vector ? :solve : :solve_columns) do id
        m, rhs = "$(or_identity!(ctx))(m, ok)", "ifelse.(ok, b, 0.0)"
        "$id(m, b, ok) = ifelse.(ok, $(vector ? "linsolve($m, $rhs)" : "inv($m) * $rhs"), $NOT_A_NUMBER)"
    end
    code = "$solve($t, $b, $solvable($t, $b))"
    (vector ? Term(code, Float64, b.n) : MatrixTerm(code, b.rows, b.cols, Matrix{Float64}, nothing),
     Term("$regular($t)", Bool))
end

function diagonal(args)
    length(args) == 1 && is_square(only(args)) || unsupported("diag requires a square real matrix")
    Term("diag($(only(args)), 0)", Float64, only(args).rows)
end

# Julia reads only this triangle of the matrix, so its other entries are zero.
function triangle!(ctx, f, args)
    length(args) == 1 && is_square(only(args)) || unsupported("$f requires a square real matrix")
    x = only(args)
    inside = in_triangle!(ctx, f === LinearAlgebra.LowerTriangular)
    name = once!(id -> "$id(m) = ifelse.($inside, m, 0.0)", ctx,
                 f === LinearAlgebra.LowerTriangular ? :lower : :upper)
    MatrixTerm("$name($x)", x.rows, x.cols, Base.promote_op(f, x.julia_type), nothing)
end
