# JAX matrices of varying size

The cells of a plate can each have a matrix of their own size: an entry of a
list of data matrices, a reshaped block or a product. The emitted module
stores both sizes beside the entries, as described under
[varying dimensions](jax.md). This page covers what a cell can do with them.
[JAX array operations and loops](jax-array-loops.md) covers stacking and
joining vectors.

## Packed results

A packed matrix result is a pair of JAX arrays, `values, shapes`. For one
matrix, `values` is a vector and `shapes` holds `(rows, cols)`. For a plate
of `N` matrices, `values` has one padded row per member and `shapes` has
size `(N, 2)`, even for an empty plate. This preserves the difference between `(0, 2)` and `(3, 0)`.
The pair occupies one tuple slot or one dictionary key, so a named request
can unpack `values, shapes = result["matrices"]`.

Outside JIT, read `m, n = map(int, shapes[i])` and reconstruct member `i`
with `values[i, :m*n].reshape((m, n), order="F")`. Inside JIT, keep the
fixed capacity and mask padding before a reduction. The valid positions are
`jnp.arange(values.shape[1]) < jnp.prod(shapes, axis=1)[:, None]`.

For instance, a row starting with `[4, 5, 6, 7]` and shape `(2, 2)` gives
columns `[4, 5]` and `[6, 7]`. Ignore entries past the first `m*n` in each
row. The storage layout determines their values. If the member count itself
is padded, returning the collection would also require its valid count.
This case remains unsupported.

## Row and column sums

For a cell with an `m` × `n` matrix `M`, `sum(M; dims = 2)` returns an
`m` × 1 column of row sums. `vec(sum(M; dims = 2))` therefore has length
`m`. Use `sum(M; dims = 1)` for a 1 × `n` row of column sums. Since 0.2.47
both counts may differ between cells. Padding contributes neither values
nor derivatives.

Summing over an empty axis gives zeros. For example, a 3 × 0 matrix has
three row sums and no column sums. The module needs storage for those
three zeros even though the input has no entries. Lists of matrices and
reshapes with sizes from prepared integer vectors provide that bound.
Without a bound, the result must fit in the stored block.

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
scales each row and `z .* transpose(s)` each column. Since 0.2.56 a
one-row or one-column `z` also broadcasts against a larger array, another
such block included, and the result has that array's shape: in
`z .* table[g, :]` a one-row `z` is repeated for each gathered row. The same
holds for an entry of a list of data matrices. Work grows with the widest
operand's storage, not with the largest row count times the largest column
count. A size that is neither one nor the result's raises
`DimensionMismatch`. A broadcast in which no operand has the result's shape,
such as a one-row `z` against a column of another length, raises an error at
run time: its result has more entries than any operand stores.

`z * B` multiplies by a vector or matrix `B`, such as `transpose(tau .* L)`,
also when column counts differ between cells. Since 0.2.7 `B` can be another
such matrix, including an entry `L[i]` of a list of data matrices, and
`A * z`, `v' * z`, `transpose(z)` and `z'` are translated too.

Since 0.2.67 a cell reads rows of such a block with all their columns:
`z[idx, :]` for an integer vector `idx`, and `z[i, :]` for one row. A
coefficient table with one row per group, read at each observation's group
and summed against a basis, `vec(sum(PHI .* z[idx, :]; dims = 2))`, is one
such read. Each index is checked against the cell's row count and raises
Julia's `BoundsError`. The rows take the storage of `idx` times a bound on
the columns, which `prepare_data` takes as for a product (below). A read from
data alone is still computed by `prepare_data`, and rows of a list of data
matrices still need a common column count.

## Products with a Bool matrix

A `Bool` matrix selects rows or columns (RK 0.2.331): `B * X` and `X * B` leave out
the infinite and NaN entries of `X` that meet only `false`, for matrices of any size.
A vector of flags does not: Julia converts it to floats, so `X * b` is NaN where
`false` meets an infinite entry. Julia 1.11 and 1.12 give NaN for some of the products
of two matrices too; a module gives the result of Julia 1.10 and 1.13.

## Memory of a product

The storage of a product is a rectangle, so it needs a bound on each size.
`prepare_data` takes the largest sizes in the data if they are entries of an
integer vector, such as `m[i]` in `reshape(block, (m[i], n[i]))`, or sizes of
listed matrices. Any other size, such as one computed in the model, is
bounded only by the number of stored entries, which can cost much more
memory and time. Blocks that fill at least a quarter of their rectangles are
multiplied as dense matrices, others entry by entry.

## Operations that need one column count

Some operations have no translation for matrices of varying width, for
example `prod(M; dims = 1)`. A module that contains one reads every list of
matrices with a common column count. If the widths in a list differ,
`prepare_data` raises an error that names the list and the operation.
