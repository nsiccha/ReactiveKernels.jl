# JAX array operations and loops

Companion to [JAX helpers](jax-helpers.md): independent copies and array
reductions in emitted device code.

Independent contiguous copies can become array operations. In particular,
`q = zeros(size(X, 2)); for i in 1:size(X, 2); q[i] = X[b, i]; end`
copies a dense matrix row with one slice and array update. The analogous
column copy works too. The emitter proves that the destination is fresh and
cannot alias the source. It recognizes an allocation with no uses before the
copy, including one consumed afterwards or allocated afresh in an enclosing
loop. It also retains the existing proof for arrays kept private throughout
their function. The selected row or column is checked when the loop is
nonempty. Unproven ownership, dependent stores, and effectful index expressions
keep the sequential translation. This optimization does not apply to padded
ragged rows.

For other elementwise work, broadcasts and `map` express array parallelism;
`sum(x)` and `LinearAlgebra.dot(x, y)` express array reductions. A scalar
accumulator updated in an ordinary `for` loop currently retains its ordered
carry. Replacing such a floating-point fold with an array reduction can
change rounding, so choose the authored form that matches the algorithm.
Inspect the emitted source and measure the actual workload: eliminating a
copy loop alone does not establish a speedup for an entire sampler.

## Stacking vectors inside a plate

For a group of vectors, `stack(rows; dims = 1)` puts each vector in a
row. `stack(rows; dims = 2)` and `reduce(hcat, rows)` put each vector in a
column. Groups can contain different numbers of vectors. As in Julia, the
vectors of one group must have one length, and vectors of different lengths
raise the stack's `DimensionMismatch` message. The check skips padding
beyond the group's last vector.

Since 0.2.2 that length can differ between the cells of a plate, such as
`k = 3` basis functions for one record and `k = 4` for the next. The
storage of every cell is as wide as the longest vector, so the matrix
keeps both of its sizes alongside its entries in column-major order, the
[packed matrix](jax.md) representation. `size`, sums, entries, columns,
broadcasts with a scalar or an equally shaped matrix, and a product with
a vector read only the cell's own entries. Other operations, such as
`sum(M; dims = 2)`, `M[:, idx]`, `transpose(M)`, a conditional between two
such matrices or returning the matrix from the cell, read the stored
layout. As before 0.2.2, every cell's vectors must then fill the stored
width. Otherwise the module raises `stack: the vectors are shorter than
those of another plate cell`. Vectors that fill their storage in every
cell, such as rows of one fixed length, give an ordinary matrix. Outside a
plate cell, every vector must fill the stored width.

Julia requires a nonempty collection for these operations. A cell can use
`matrix = isempty(rows) ? zeros(0, length(w)) : stack(rows; dims = 1)`
before computing `matrix * w`. The empty matrix has zero rows and
`length(w)` columns. When the branches
carry different padded axes, the emitted conditional packs the selected
matrix in column-major order and keeps both dimensions. The product checks
the column count against the length of `w` and returns one value per row.

## Independent writes over a padded range

Inside a plate over ragged vectors, a helper can allocate
`out = zeros(length(x), 2)` and write `out[i, 1] = x[i]` and
`out[i, 2] = scale * x[i]` in a loop over `eachindex(x)`.

For a padded `1:n` or `eachindex(x)`, the emitter can use one `jax.vmap`
over positions. Each iteration must write only its own row of fresh
`Float64` vectors or matrices whose first dimension matches the loop.
The helper can leave entries at their initial values. Empty rows take no
steps, and padding repeats the last valid result when one exists.

The emitter keeps the loop in order if it cannot prove independence.
Reading an output inside the loop, sharing its storage before the loop,
or carrying a running total prevents this transformation.

## Row gathers from a cell's matrix

Inside a plate over matrices with differing row counts, a cell can read its
matrix at an integer vector of row indices, often the cell's own:
`B[idx, k]` is column `k` at those rows and `B[idx, :]` the rows themselves,
as in Julia (0.1.699 and later). The result has the length of `idx`, padded
as `idx` is, so a later reduction reads only its valid entries. Each index
is checked against the cell's row count and raises Julia's `BoundsError`
when it falls outside; a column outside the matrix raises it too. Cells
whose matrices have no rows take part, also when every cell's matrix is
empty. Data matrices keep their packed storage for `B[idx, k]`, so their
column counts may differ by cell; `B[idx, :]` needs a common column count.
Several index vectors in one read, such as `B[idx, cols]`, are refused.

## Matrix products inside a plate

In `B = Z * transpose(scales .* L)`, the rows of `Z` determine the row
count of `B`. The rows of the scaled factor determine its column count.
For example, with a 2 × 2 factor in each cell, a 3 × 2 design gives a
3 × 2 result and a 2 × 2 design gives a 2 × 2 result. Padding in the
second cell contributes nothing to sums or gradients.

Since 0.1.701, when the two output axes have separate padding lengths,
the product keeps both sizes alongside its entries in Julia's column-major
order. A later plate can read `size(B, 2)`, sum the matrix or select
`B[idx, k]` even when the number of columns varies too. This uses the
[packed matrix](jax.md) representation for the result. The inner
dimensions must agree in each cell.

## Broadcasts and products of a reshaped block

A cell's block `z = reshape(block, (rows, cols))` has its own two sizes.
Since 0.2.5 it broadcasts with vectors, rows and matrices: `sqrt.(w) .* z`
scales each row and `z .* transpose(s)` each column. Work grows with the
block's entries, not with the largest row count times the largest column
count. Each size must be one or the block's, else the module raises
`DimensionMismatch`. So does a one-row or one-column `z` beside a longer
array, which Julia would repeat: the block has no room for that result.

`z * B` multiplies by a vector or matrix `B`, such as `transpose(tau .* L)`,
also when column counts differ between cells. `A * z`, the product of two
blocks and `transpose(z)` are refused when the module is emitted.

## Joining arrays inside a plate

Since 0.2.6, `vcat(x, y)` or `[x; t; y]` joins a cell's ragged rows, numbers
and fixed vectors in any order. The result holds the valid entries in
Julia's order, also in a later plate and in `reduce(vcat, cells)`. Matrices
padded along their rows join likewise. Ragged rows of records before other
values are refused.

Since 0.2.1, `hcat` of a cell's columns keeps the cell's row count when
those columns are padded along their rows: ragged vectors, products such as
`W1 * beta` with a matrix of differing row counts, or such matrices
themselves. For example, `hcat(W1 * beta, W2 * beta)` over cells with 3 and
2 rows gives a 3 × 2 and a 2 × 2 matrix, so sums, `size(L, 1)` and a later
plate over the results read only the valid rows. Columns with different row
counts in one cell raise Julia's `DimensionMismatch` at run time. A row
padded along its columns, such as `x'`, can only be the last argument, after
unpadded values (`hcat(a, x')`). Elsewhere it is refused when the module is
emitted.

## Comprehensions over several iterators

A comprehension over several iterators, `[f(i, j) for i in a, j in b]`, is
Julia's product of the iterators: an array with one axis per iterator, entry
`[i, j]` the element at both, as Julia gives it (0.1.656 and later). An
iterator is a range (`1:n`, `eachindex(x)`, `axes(A, d)`) or a vector,
`enumerate` or `zip`. The emitted code maps the element once per axis,
`jax.vmap(jax.vmap(f, in_axes=(None, 0)), in_axes=(0, None))(r, s)`, so every
entry is computed in one batched operation, not one loop step per row. Typed
comprehensions (`T[f(i, j) for i in a, j in b]`) and reductions over the same
generator (`sum`, `prod`, `maximum`, `minimum`, `any`, `all`, with a filter or
`init`) take the same form. Julia evaluates every iterator before any element,
so a later range cannot read an earlier target.

A range that ends at data (a padded row's length, or entries of the prepared
data) masks its own axis in a reduction. A comprehension over such a range
raises `JAXEmissionError`: a padded array carries one length, not one per
axis. Nested `for` clauses, `[f(i, j) for i in a for j in b]`, which give a
flat vector, are not translated in device code.

`collect` of a generator, `collect(f(x) for x in xs)`, is the comprehension
`[f(x) for x in xs]` and is translated as one (0.2.3 and later).
