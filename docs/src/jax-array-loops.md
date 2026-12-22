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

Since 0.2.177, a field name in a named tuple does not add a variable to
the loop carry. For example, with `f = abs` outside the loop, a step can
build `r = (f = x[i],)` and call `f(r.f)`. Only the field value comes from
`x[i]`. The function stays outside the carry.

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
broadcasts with a scalar or an equally shaped matrix, and (since 0.2.7)
transposes and all products read only the cell's own entries. This includes
[row and column sums](jax-matrices.md#Row-and-column-sums) since 0.2.47.
Other operations, such as `M[:, idx]`, a conditional between
two such matrices or returning the matrix from the cell, read the stored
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

## Loops with independent steps

A `for` loop that only fills its own entries of new arrays becomes one
`jax.vmap` over its steps, so a GPU computes them in parallel. Since 0.2.247
this holds for a loop over an array's length as well as for a padded row's:

```julia
function draws(seed, n, m)
    normals = zeros(m, n)
    heads = fill(false, m, n)
    for j in 1:n
        key = random_fold(seed, j)
        for i in 1:m
            normals[i, j] = random_normal(key, i - 1)
            heads[i, j] = random_bool(key, m + i)
        end
    end
    normals, heads
end
```

Here both loops are mapped, the inner ones within a step of the outer one. The
emitted module is the same for every length.

The emitter maps a loop when it can prove all of the following:

- The loop runs over `1:n`, `eachindex(x)` or `enumerate(x)`, from the first
  entry to the last of the axis it writes. The array's allocation must show
  that length: `n`, `length(x)` or `size(out, 2)`, for example.
- Every array it writes is a new vector or matrix of numbers or `Bool`, from
  `zeros`, `ones`, `fill`, `similar` or `Array{T}(undef, ...)`. Nothing has
  read or shared the array before the loop.
- Each write has the loop variable in the same position of that array, such
  as `out[i]`, `out[i, 2]` or `out[k, i]`. Several writes and writes under an
  `if` are fine. Entries that no step writes keep their initial values.
- The loop does not read those arrays, except for their size. It carries no
  other variable from one step to the next, and has no `break` or `return`.

Any other loop keeps its order, one step after another. That includes a
running total, a recurrence such as `out[i] = out[i - 1] + x[i]`, a write
through an index vector, and an array that a caller passes in.

A step may fail a runtime check, such as `sqrt` of a negative number. The
module still reports the failure that the loop would meet first. If the steps
have several different checks of values, and one of them is inside a branch or
a helper function, a loop over an array's length keeps its order. One example
is a loop that calls `random_gamma`. Use `random_gammas` there. A loop over a
padded row is mapped even so, because its plate checks all cells together.

On a CPU, the steps of a mapped loop over an array's length run one after
another if a step contains a mapped loop or a loop whose number of steps
depends on data, such as a `while` loop or an ODE solve. The inner loops stay
mapped. The module decides this from `jax.default_backend()` when JAX traces
it. Side by side, such a `while` loop would repeat for every step until the
last one has finished, which took up to 11 times as long on one core. On a GPU
these loops are mapped too, and all measured cases ran at least 10 times
faster than in order.

Inside a plate over ragged vectors, padding repeats the last valid step
without writing, and an empty row takes no steps.

## Random fills

`random_uniforms`, `random_normals` and `random_gammas` are comprehensions
over their counters, so since 0.2.244 the emitted fill is one `jax.vmap` and
a GPU computes the draws together. Earlier versions ran one loop step per
draw. A gamma fill repeats its rejection step until the last draw is
accepted. For a large batch on a single CPU core that can take longer than
drawing one after another.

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
iterator is a range (`1:n`, `eachindex(x)`, `axes(A, d)`, `Base.OneTo(n)` from
0.2.158) or a vector,
`enumerate` or `zip`. The emitted code maps the element once per axis,
`jax.vmap(jax.vmap(f, in_axes=(None, 0)), in_axes=(0, None))(r, s)`, so every
entry is computed in one batched operation, not one loop step per row. Typed
comprehensions (`T[f(i, j) for i in a, j in b]`) and reductions over the same
generator (`sum`, `prod`, `maximum`, `minimum`, `any`, `all`, with a filter or
`init`) take the same form. Julia evaluates every iterator before any element,
so a later range cannot read an earlier target.

A filter is applied as in Julia: the element is computed only where the filter
holds. The batched code still maps every element, so each one is the
conditional `c(j) ? f(j) : 0`. A check in an element the filter skips then
raises nothing. One example is the index before the first dose in
`sum(a[j] * x[t - q[j]] for j in eachindex(q) if t > q[j]; init = 0.0)`. A
skipped element also adds nothing to the gradient, even where its derivative
would be infinite (0.2.86 and later). The filter's own checks, and those of
the elements it keeps, still raise.

A range that ends at data (a padded row's length, or entries of the prepared
data) masks its own axis in a reduction. A comprehension over such a range
raises `JAXEmissionError`: a padded array carries one length, not one per
axis. Nested `for` clauses, `[f(i, j) for i in a for j in b]`, which give a
flat vector, are not translated in device code.

`collect` of a generator, `collect(f(x) for x in xs)`, is the comprehension
`[f(x) for x in xs]` and is translated as one (0.2.3 and later).
