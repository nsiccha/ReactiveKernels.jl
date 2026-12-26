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
using ReactiveKernels
@kernel padded(x::Vector{Float64}, n::Int) = begin
    y = vcat(x, zeros(n - length(x)))
end
source = jax_source(padded; static = :n)
@assert occursin("n: int", string(source))
```

Pass `n` to `jax.jit` as one of its `static_argnames`, or close over it. A traced
value for it is refused with its name.

## Reductions with runtime bounds

Since 0.2.352 a generator reduction can get its bound from an array it
reads. Here both `n` and `lag` can change between calls to the compiled
function.

```@example lagged
using ReactiveKernels
@kernel pairsum(x::Vector{Float64}, n::Int, lag::Int) = begin
    total = sum(x[i] * x[i + lag] for i in 1:n-lag; init = 0.0)
end
source = jax_source(pairsum; have = (:x, :n, :lag), want = :total)
@assert occursin("jax.vmap(", string(source))
```

Each step must read a distinct entry of `x`. JAX maps the element over
the storage length plus one position and masks positions past `n - lag`.
The extra position lets an overlong range raise a bounds error. A shifted
read can also fail earlier. When `lag == n`, the result is `0.0` even for
an empty vector.

This works for `sum`, `prod`, `maximum` and `minimum`, including
`maximum(x[i] for i in 1:n; init = -Inf)`. The emitter looks for an
unconditional read along a dense array axis at `i` or at a fixed integer
offset from `i` or `-i` during that reduction, such as `x[(k-1)*n + i]`.
With a filter, the read must occur in the filter itself. A skipped read
or a repeated index cannot establish a bound. If the range has no other
bound, emission then raises `JAXEmissionError`.

The map uses space and work proportional to the storage it spans, even
for short ranges. Measure against an ordered loop when many entries are
inactive. The two forms can round a floating-point sum differently.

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

An `if` or a loop can give a vector another length, as in
`if c; v = v[v .> 1]; end` or `v = if c; x[x .> 1]; else; x; end`. It then returns that
length beside the entries. The vector can be in a tuple or a list. JAX has the gradient,
except of a `while`. A vector of tuples or records, a list of lists, or a matrix that is
then padded along another axis raises `JAXEmissionError`.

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
