# JAX host preparation

[JAX source](jax.md)'s `prepare_data` runs data-only Julia once per dataset.

## Data-only functions

`unique` accepts real/string vectors including `Missing` (`None` in Python;
RK 0.1.547). It retains first-occurrence `isequal` classes: one missing, one
NaN, distinct signed zeros. `Base.nonmissingtype` of a type runs while
emitting, so traceable helpers can deduplicate, filter into
`Vector{Base.nonmissingtype(eltype(source))}()`, then sort. Callers supply raw
columns, including empty/all-missing columns.

`Char` inputs accept single-character Python strings or `np.uint32` packed
UTF-8 (`reinterpret(UInt32,c)`); arrays accept lists. Prepared/device values
use `uint32`, preserving malformed characters and Julia comparisons.

`findfirst(predicate, vector)` returns the first matching one-based index or `nothing`. Captured predicates (`isequal(label)`, `Base.Fix1`, `Base.Fix2`) also work in positional kernels: `plate(values) do value; Int(findfirst(isequal(value), levels)); end`. Labels and lengths remain runtime inputs.

RK 0.1.286 adds `findall(vector)`/`findall(predicate, vector)`: every matching one-based position, possibly empty. Predicates run in order and return `Bool`. `Dict(zip(keys, values))`, including `eachindex(rows)` values, supports indexing, `get` and `haskey` in host plates. Zip is reusable and stops at its shortest input. Repeated keys keep their last value; equality follows `isequal` (NaNs, signed zero). These operations also translate in data-only `definitions`.

Host preparation orders number, string or tuple vectors by Julia's `isless`
(-0.0 before 0.0, NaNs last): `sort`, `sortperm`, and `sort!` on local lists.
`sortperm` returns stable one-based positions. `unique` and local `unique!`
retain first occurrences. `searchsortedfirst`/`searchsortedlast` return
one-based boundaries for numbers or strings. `invperm` inverts integer
permutations, preserving Julia's `ArgumentError: argument is not a permutation`.
These operations also run in data-only definitions.
`sort`, `sort!` and `sortperm` accept tuple-field projections
(`by = r -> (r[2], r[1])`); other `by`, `rev` and `lt` have no translation.
Parameter-dependent ordering (`theta[sortperm(rows)]`) raises `JAXEmissionError`;
give the permutation its own data-only definition.

`collect(zip(a, b))` is a vector of tuples whose fields keep their types: an integer label beside a float stays an integer. Tuples are dictionary keys, also in a generator (`Dict(key => i for (i, key) in enumerate(keys))`) and a broadcast lookup (`getindex.(Ref(lookup), keys)`); a `Set` takes a generator too. `all(predicate, values)` and `any(predicate, values)` call a `Bool` predicate in order and stop at the first element that decides the result. `==` and `!=` of two numerical arrays compare their shapes and values, integers exactly.

Host preparation preserves data-only Julia (RK 0.1.278). Typed comprehensions convert each element as `convert` does, so `Int[findfirst(==(k), levels) for k in keys]` raises when a key is absent; nested generators keep Julia's clause order. `push!` and `append!` grow any local vector, which becomes a fresh Python list, so an input is never written. `sizehint!`, `view`, `@view` and `@views` read as Julia's. An index that is `findfirst`'s result raises `ArgumentError: invalid index: nothing of type Nothing` when it is `nothing`. `issorted` and a scalar `isless` follow the `isless` order of `sort`. A `Set` holds `isequal` keys and is never iterated (Julia's hash order). `(; a, b) = nt` binds fields by name; anonymous functions and `do` blocks (capturing outer values or shadowing outer names, with body locals) translate where host code, `@kernel`s or helpers call them (e.g. `filter!`, `@kernel` and `@traceable` helpers), lifting captures into helper parameters and refusing destructuring, `return`, default/keyword/vararg parameters, outer writes, or returning/storing a lambda.

`repeat(A, counts...)` tiles `A` `counts[d]` times along axis `d` (as `repeat(A; outer = counts)`), and `repeat(A; inner, outer)` first repeats each entry `inner[d]` times; counts may be integers or tuples, and counts past `A`'s rank add trailing axes (`repeat(v, 1, k)` gives a `k`-column matrix). JAX functions need static counts; data-only counts run in `prepare_data` (e.g. `repeat([intercept_scale, slope_scale], 1, k)` serves every category count with one module). Negative counts or short `inner` lists raise `ArgumentError`; traced counts or padded values raise `JAXEmissionError`.

A `Bool` array index (a `BitVector` or `Vector{Bool}`, such as `table[table[:, 2] .!= 1, 4]` or `values[present]`) selects the entries where it is true, as Julia's logical indexing does; it is not shifted as one-based positions. A mask of the array's whole shape (`A[A .> 0]`) selects in column-major order. `prepare_data` and other host code use a NumPy boolean mask, which fails on a mask of another length as Julia's `BoundsError` does; a list built with `push!` keeps the entries whose mask entry is true. In device code the count of selected entries depends on data, so the gather is padded to the mask's length: the selected entries come first, padding repeats the last of them, and reductions, `length` and broadcasts mask the padding as they do for a ragged row. A write through a mask writes only the selected entries. A leading device mask also selects matrix rows (`A[mask, :]`). A column mask beside a kept axis and a mask of the groups of a ragged value raise `JAXEmissionError`, as does a single `Bool` index into an array, which Julia refuses.

A data-only vector of records whose fields include vectors of a different length in each record, such as a per-subject design a data-only plate builds, crosses to the functions with each vector field padded as a ragged input is, and `<name>_lengths`: the tuple of those fields' lengths, `None` for a number field (RK 0.1.310). Pass both from `prepare_data` to the functions with `**prepared`.

## Groups of ragged rows

For `x::Vector{Vector{Vector{Int}}}` and other numerical vectors nested
three deep, `values, lengths = pad_ragged(x, nested=True)` pads both inner
axes. Pass `values, lengths` to the direct function. Unpacking
`group_lengths, row_lengths = lengths` gives the number of rows in each
group and the number of entries in each row. For example, `[[], [[]]]` has
group lengths `[0, 1]`. The second group contains one empty row.
With bound data, `prepare_data(x=x)` supplies the pair under `x_lengths`.
A plate can return a group of rows in a tuple or named tuple. For example,
if a cell returns `(weights, rows)`, a subsequent plate can read
`length(cell[2])` for the row count and `sum(cell[2][1])` for the sum of
the first row. An existing empty first row sums to zero.
A group can concatenate its rows with `reduce(vcat, rows)`. When a traced
index selects a group, the selected vector's length can vary within one
compiled function. Use a named WANT such as `(; flat = :flat)` to get
`flat` and `flat_lengths` under JIT. A plain vector is trimmed in eager
execution and requires its logical length to fill its storage under JIT.

## Local helpers

A local named helper with plain positional arguments (`add!(i, value) = push!(out, i * value)`) reads the locals of the code that defines it and writes their collections. It reads their values at each call, so a local reassigned before the call is read as reassigned. A helper that rebinds a captured local, has typed arguments or several methods, or is passed to a recorded helper while it captures locals, raises `JAXEmissionError`. Helpers that write their arguments in place are described in [JAX helpers and submodels](jax-helpers.md).

## Ragged row sums

An outer numerical plate that sums inner plates can group entries by
bound-data branches. `prepare_data` records row and column positions;
compiled functions evaluate selected arms and sum in the original rows.
Shared scalars and unresolved comparisons stay live.

Ragged vectors can mix with scalar columns: one value per outer row, reused
across its entries. Scalar columns broadcast over outer axes, including
singleton and empty axes, without constraining inner lengths.

JAX batches nested elementwise conditions within a group, including unary
rules with supported primal and first-derivative arithmetic. Other cells
batch a straight-line arm only when every visit and mapped chain selects it;
otherwise they use a scalar map.

One emitted module serves changed row lengths and branch decisions.
Changed group sizes can trigger JAX recompilation.
A prepared integer or `Bool` read only in arithmetic is traced; any other use (a size, range, index, branch) makes it a `StaticInt`, through dotted arithmetic too (`n .- 1`, RK 0.1.604).
An integer field of a prepared record, at any depth, is classified the same way by its own uses, wherever the record goes (a `@traceable` helper, a nested kernel call, a record built from it): `prepare_data` returns the record with that field a `StaticInt`, which `jax.jit` treats as static inside the record (RK 0.1.627).

## Checks decided in prepare_data

GPU runtime checks copy predicates to the host, leaving the device idle,
longer under load. `prepare_data` decides these data-only checks and returns
static verdicts:

- the row lengths a ragged row sum reads, including a location's rows
  selected by a prepared row index; passing data also skip its layout branch.
  Rows an earlier plate computed count too when their lengths are the
  broadcast of prepared rows, such as a prediction on each subject's own time
  grid (`w .* t[s] .+ base[s]`), read whole or selected by a prepared row
  index; for selected rows `prepare_data` also returns their layout;
- in a padded export, a subject scan's reads of table rows at a padded index
  (`table[j]`, possibly only where a padded tag equals a literal): each
  requested index must lie within its subject's table rows;
- in a padded plate's cells (also the cells of plate-body locals), the checks
  whose operands are prepared data: the indices of a row a prepared row index
  selects (`t[rows[i]]`), possibly gathered through a prepared index vector or
  offset by a prepared number, must lie within the array they read; the rows
  of array arithmetic (`x[i] + z[i]`) must have equal lengths; a data row's
  `sqrt` operand must not be negative. When the array an index reads has a
  length known while tracing (a parameter vector), `prepare_data` returns the
  largest index and the cell compares it with that length while tracing.

Data that fail keep the check, so invalid data still raise when the function
runs, in program order. Datasets with different verdicts trace separately,
as do datasets whose largest such index differs.
