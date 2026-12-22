# FlatPPL source

`ReactiveKernels.flatppl_source` translates one deterministic result into
functions for a core FlatPPL program. It accepts a kernel specification
with optional `have` and `want` selections, or an existing `Plan`. The host
program supplies the distributions, observations and queries.

## Emit an indexed predictor

Here three rows refer to two group effects. The first and last rows use
the same effect. Supply a named tuple or dictionary of example inputs
keyed by their Julia names.

```@example flatppl
using ReactiveKernels
@kernel lookup(x, group) = y = x[group]
inputs = (x=[0.1, 0.2], group=[2, 1, 2])
src = ReactiveKernels.flatppl_source(lookup, inputs; name=:predict)
@assert src.dims == (3,)
print(src)
```

Insert `src.text` once. Reserve `predict` and the `predict_` prefix.
Pass trusted FlatPPL expressions as strings. RK orders them by `src.inputs`.

Give RK all original Julia inputs, including labels used only in checks.
RK verifies declared argument types even for intermediate results.
Other checks require actual values. Incorrect label types fail and
live string operations remain unsupported. Bind only the inputs in
`src.inputs`. If this list is empty, `src((;))` names a value binding.

```@example flatppl
call = src((group="bound.group", x="point.x"))
@assert call == "predict(point.x, bound.group)"
println(call)
```

## Rebind the inputs

Supply `Float64` or `Int` scalars and nonempty vectors of those types.
For eager `ifelse(flag, x, y)`, use a Boolean literal or bind a scalar
`Bool` as `booleans`.
Pass the actual index data so the emitter can check one-based bounds.
For real-valued draws it needs their types and shapes. Emit again on
each new binding. Changing the number of rows leaves this function
definition unchanged.

```@example flatppl
other = (x=[0.2, 0.4, 0.6], group=[1, 2, 3, 1, 2])
again = ReactiveKernels.flatppl_source(plan(lookup), other; name=:predict)
@assert again.text == src.text
again.dims
```

Supply a nonempty `Matrix{Float64}`, nested by row in JSON. RK retains
matrix-vector products with a `Vector{Float64}` of matching length.
Use `sum(A; dims=2)` with a literal axis for a
one-column matrix of row sums or `vec(sum(A; dims=2))` for a vector.

Read a matrix dimension with `size(A, d)`, where `d` is 1 or 2.
For example, `(b * sqrt(2pi)) ^ (size(A, 2) / 2)` uses the current
column count. Use a strictly positive base for a real exponent.
For Julia’s constant, `2pi` and `2π` supply the same entry in `src.constants`.
A local real `pi` stays an input.

Select a row with `tau[r, :]`. A plate returning `tau[group[i], :]`
produces a matrix with one row per cell, including repeats. Resolve
labels against the declared axis and supply one-based positions.
Within a plate, `A[i, :] .* B[j, :]` uses independent indices. The
matrices must have equal widths but may have different row counts.
RK checks the declared matrix dimensions against the plate length
and row width. The result's `dims` gives both sizes.
Select one column with `tau[:, k]`, `getindex(tau, :, k)` or
`view(tau, :, k)`. RK distinguishes copies from views for helper
dispatch. Use `tau[rows, k]` for selected positions in a column,
including repeats. Both indices are one-based.

Use `view(x, (offset + 1):(offset + n))` to select packed coordinates.
Supply integers that determine a result length as program dimensions
known to the FlatPPL compiler, for example `external(posintegers)`
for `n`. A scalar loaded from JSON need not be known when the compiler
checks the output shape. A tuple of scalars formed in a kernel can be
read at literal positions such as `pair[2]`.

For `(offset + 1):(offset + n)` and `start:(start + (n - 1))`, RK
uses `n` as the length. The offset or start can come from the data.
RK still validates both endpoints and the one-based index range.
If the endpoints use different offsets, supply every input to the
length expression as a program dimension.

Use `reshape(v, rows, cols)` to form a matrix from a real vector or
packed view. For each binding, supply two positive integer dimensions
whose product equals the vector length. The first `rows` values form
the first column. Pass the row count as a program dimension when
querying the matrix itself.

Scale a matrix with `A .* s` or `s .* A` for a `Float64` scalar `s`.
For a vector of scales, select the scalar explicitly, for example
`A .* tau[1]`. You can supply `A` directly as a `Matrix{Float64}` at
the plan's input boundary or form it with `reshape` in the kernel.

An elementwise plate can mix input and reshaped matrices. Both axes
must match, including singleton dimensions. A vector of equal length
has a different axis and cannot be paired directly.

RK selects the Julia helper method for the whole array in a call
and for its elements in a broadcast. For `Float64`, `float(x)` preserves
the value. Use `x^2` for scalar squares and `x .^ 2` for vectors.
In `sqrt.(se .^ 2 .+ sigma .^ 2)`, supply equal-length vectors or
one vector and a scalar. The derivative is undefined at simultaneous zeros.

Build a vector from computed `Float64` scalars with `[a, sqrt(b)]`
or `Float64[a, sqrt(b)]`. Use `vcat(intercept, slopes)` to combine
scalars and vectors in design matrix column order. Include all
`src.constants` in the program's `bound` record, including real
captures from `compile_helper`.

## Iteration and reductions

A prepared kernel needs a retained plan and one output. RK translates
scalar arithmetic, broadcasts, vector sums, elementwise plates and scans.
Unary `+` preserves a real scalar.
A scalar sum or product of an `Int` and a `Float64` is real, as in `0.01 * n`.
Several real addends or factors keep their order. A scalar expression
can use `<=`, Boolean `&` and eager `ifelse` on real values.
For example, a guard inside an exponential must still select a valid
argument before the exponential is evaluated.

A scan reads equal-length sequences at a shared index. Start at two
to read `x[t - 1]`. A scalar scan returns its new state. For several
`Float64` fields, keep the same names in the seed and next state.
Return one new field or a named tuple of new fields. For example,
after `((u=h, v=g), (height=h, total=g))`, select `row.total` in a plate.

A plate or scan can call a typed kernel. RK checks the declared types
of its arguments, including unused ones. Each mapped column supplies
one element to the call. A child inlined in a `let` block retains
its argument checks and local names. Every typed local, there or in the
kernel itself, must already have a compatible value. Implicit conversions
are unsupported: `y::Float64 = n` of an integer `n` is refused.

An expression such as `(x - m) / (s == 0 && x == m ? 1.0 : s)`
selects the denominator before division. Here both alternatives are
available values. The supported comparisons are `==` and `!=` on
real values, including comparison to zero. A branch that needs to
defer a calculation or an array access remains unsupported. Supply
valid arguments to mathematical functions, including positive values
for a finite logarithm. Recursive helpers and empty scans are unsupported.

For a plate that sums one vector per cell, pass the original column of
vectors to `flatppl_source`. Use `flatppl_segments` to pack that same
column into three arrays for the model. The first array contains the
values. The others mark each cell's start and give its last position.

```@example flatppl
@kernel totals(x) = begin
    y = plate(x) do xs
        sum(xs)
    end
end
groups = [[0.25, 0.75], Float64[], [-0.3]]
tot = ReactiveKernels.flatppl_source(totals, (x=groups,))
packed = ReactiveKernels.flatppl_segments(groups)
@assert packed.ends == [2, 3, 4]
tot((x="record(values = bound.v, starts = bound.s, ends = bound.e)",))
```

Here `bound.v`, `bound.s` and `bound.e` hold `packed.values`,
`packed.starts` and `packed.ends`. Declare them as vectors of reals,
nonnegative integers and positive integers, respectively. A single scan
restarts the sum at each cell. The empty middle cell contributes zero.
The same record works for `sum(xs .* xs)`. A cell can combine values
from the same vector with `.+`, `.-` or `.*` before summing. Each of
these operations preserves the zero used to pad an empty cell. An
operation such as `exp.(xs)` would turn that zero into one, so RK
rejects it.

## Gather positions from shared or packed vectors

Pass the original integer vectors to `flatppl_source` and pack them
with `flatppl_segments`. Each cell can read `z[g]` with its index vector
`g` into a shared real vector `z`, or index its own contiguous block.
The result is one vector in cell order and preserves repeated positions.

```@example flatppl
indices = ReactiveKernels.flatppl_segments([[2, 1, 2], [1]])
@assert indices.values == [2, 1, 2, 1]
@assert indices.cells == [1, 1, 1, 2]
@assert indices.ends == [3, 4]
```

In addition to `starts` and `ends`, this record contains integer
`values` and positive integer `cells`. Each index cell needs at least
one row. Bind a vector of one-element shape tuples as the integer
column `first.(shapes)`. Keep offsets and block selectors as integer
columns. Offsets start at zero and end at the packed vector length.

For applications that expose their block operations through RK's
callable hooks, the expression for a local gather is
`z[offsets[pick[g.cells]] .+ g.values]`. Here `pick` selects the block
for each cell and `g` is the index record. RK checks each local position
against that block's length. Rebind to check each new data set.

Use `a .+ w .* z[g]` inside a cell with shared or per-cell real
scalars. RK reads each per-cell value at `g.cells`. A ragged
column must match each cell's length. A pointwise plate can also
sum the entries within each cell.

For scalar blocks, supply the original `Vector{Tuple{}}` to RK. Bind
`length.(shapes)` as a column of nonnegative integers in the target.
These zeros describe the ranks. Each selected block must hold one
value. An application whose callable returns the first element for
`Tuple{}` and the vector for `Tuple{Int}` can use
`ReactiveKernels._FlatPPL.cell_block` in its callable hook.

Within a cell, `a .* exp.(b)` can precede a local gather. The selected
vectors must have the same length within that cell. Their block numbers
and offsets can differ. The result uses the same local positions in
each vector and preserves repeated positions. When indexing whole cells
of this result, keep every cell in order.
