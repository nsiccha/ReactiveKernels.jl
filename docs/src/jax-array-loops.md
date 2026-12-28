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

## Lengths that depend on an input

An array needs a length that JAX knows while it traces. `static = :n` names an
integer input that is fixed then:

```@example lengths
using ReactiveKernels, ReactiveKernelsJAX
@kernel padded(x::Vector{Float64}, n::Int) = begin
    y = vcat(x, zeros(n - length(x)))
end
source = jax_source(padded; static = :n)
@assert occursin("n: int", string(source))
```

Pass `n` to `jax.jit` as one of its `static_argnames`, or close over it. A traced
value for it is refused with its name.

## Reductions with runtime bounds

Since 0.2.361, both `n` and `lag` here can vary at runtime.

```@example lagged
using ReactiveKernels, ReactiveKernelsJAX
@kernel pairsum(x::Vector{Float64}, n::Int, lag::Int) = begin
    total = sum(x[i] * x[i + lag] for i in 1:n-lag; init = 0.0)
end
source = jax_source(pairsum; have = (:x, :n, :lag), want = :total)
@assert occursin("jax.vmap(", string(source))
```

For `sum`, `prod`, `maximum` and `minimum` (including `init`), a required
read of consecutive entries like `x[i]` or `x[(k-1)*n + i]` can bound
the range. With a filter, the read must occur in the filter itself.
Without a provable bound, emission raises `JAXEmissionError`.

JAX maps the storage length plus one position and masks positions past
`n - lag`. The extra position catches overlong ranges. Empty ranges
return `init` when supplied. For short ranges, compare the cost with
an ordered loop.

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

## Vectors that change their length

An `if` or loop can give a vector another length, as in
`if c; v = v[v .> 1]; end` or `v = if c; x[x .> 1]; else; x; end`. It returns that
length beside the entries. The vector can be in a tuple or list. JAX has the gradient,
except of a `while`. A list of lists, a matrix then padded along another axis, or a vector
of tuples or records raises `JAXEmissionError`, except `c ? rows[mask] : rows` for records
of numbers.

## Loops with independent steps

A `for` loop that only fills its own entries of new arrays becomes one
`jax.vmap` over its steps. [Loops with independent steps](jax-independent-loops.md)
lists what the emitter has to prove, and where such loops still run in order.

## Random fills

`random_uniforms`, `random_normals` and `random_gammas` are comprehensions
over their counters, so since 0.2.244 the emitted fill is one `jax.vmap` and
a GPU computes the draws together. Earlier versions ran one loop step per
draw. A gamma fill repeats its rejection step until the last draw is
accepted. For a large batch on a single CPU core that can take longer than
drawing one after another.

## Joining arrays inside a plate

Since 0.2.6, `vcat(x, y)` or `[x; t; y]` joins a cell's ragged rows, numbers
and fixed or computed (`v .* t`) vectors in any order. The result holds the
valid entries in Julia's order, also in a later plate and in
`reduce(vcat, cells)`. Matrices padded along their rows join likewise. Ragged
rows of records before other values are refused.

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

Since 0.1.656, `[f(i, j) for i in a, j in b]` has one axis per iterator,
as in Julia. Iterators include ranges (`1:n`, `eachindex(x)`, `axes(A, d)`,
`Base.OneTo(n)` from 0.2.158), vectors, `enumerate` and `zip`. Julia
evaluates all iterators before any element, so later ranges cannot read
earlier targets.

One map per axis batches all entries together, as in
`jax.vmap(jax.vmap(f, in_axes=(None, 0)), in_axes=(0, None))(r, s)`.
Typed comprehensions (`T[f(i, j) for i in a, j in b]`) and generator
reductions (`sum`, `prod`, `maximum`, `minimum`, `any`, `all`) use the same maps.

A filter guards each mapped element as `c(j) ? f(j) : 0`. In
`sum(a[j] * x[t - q[j]] for j in eachindex(q) if t > q[j]; init = 0.0)`,
a skipped dose cannot trigger a bounds error. Skipped terms contribute
no gradient even at infinite derivatives (since 0.2.86). Checks in the
filter and kept terms still raise.

A runtime end such as a padded row's length masks its axis in a reduction.
Comprehensions with such ends raise `JAXEmissionError` because padded
arrays carry only one length. Device code cannot translate nested
`for` clauses giving a flat vector (`[f(i, j) for i in a for j in b]`).

`collect` of a generator, `collect(f(x) for x in xs)`, is the comprehension
`[f(x) for x in xs]` and is translated as one (0.2.3 and later).

The elements of a comprehension may be vectors, or tuples and named tuples of
numbers, arrays and further such records: `terms = [pair(x) for x in xs]` for a
kernel `pair` with several results. They are held as one array per field, so a
field has the same size in every element. A generator can read them, with the
axes they have: after `terms = [f(i, j) for i in a, j in b]`,
`[t.value for t in terms]` is a matrix and `stack(t.slope for t in terms)` has
the axis of `slope` first. No range of such a comprehension can end at data
(0.2.261 and later).

The elements may also be matrices or larger arrays: with
`pages = [(x * x') .* c for c in factors]`, `stack(pages)` is the array of
three axes and `pages[k]` one matrix (0.2.261 and later).
