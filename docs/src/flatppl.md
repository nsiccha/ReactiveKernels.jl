# FlatPPL source

`ReactiveKernels.flatppl_source` translates one deterministic result into
functions for a core FlatPPL program. It accepts a kernel specification
with optional `have` and `want` selections, or an existing `Plan`. The host
program supplies the distributions, observations and queries.

## Emit an indexed predictor

Rows one and three share a group effect. Supply a named tuple or
dictionary keyed by Julia input names.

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
For real draws, types and shapes suffice. Emit again for each binding.
The same function handles different row counts.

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

Read vector lengths with `length(v)` or `size(v, 1)` and matrix dimensions
with `size(A, d)` for `d` equal to 1 or 2. Generated helpers can embed
the `Base` module directly in `Base.size`.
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
dispatch. Both `tau[rows, k]` and `tau[r, cols]` preserve order and repeats
in the one-based indices.

Use `view(x, (offset + 1):(offset + n))` for packed coordinates.
Both this range and `start:(start + (n - 1))` use `n` as length.
Offsets can come from data. RK checks both endpoints.
Supply sizes such as `n` as compiler dimensions (`external(posintegers)`).
A JSON scalar may leave the output shape unknown.
For different offsets, supply every length operand as a dimension.
Read tuples at literal positions such as `pair[2]`.

Use `reshape(v, rows, cols)` to form a matrix from a real vector or
packed view. For each binding, supply two positive integer dimensions
whose product equals the vector length. Values fill columns in order.
Pass the row count as a program dimension when querying the matrix.

Scale an input or reshaped matrix with `A .* s` or `s .* A` for a
`Float64` scalar `s`. Select vector entries explicitly, as in `A .* tau[1]`.

An elementwise plate can mix input and reshaped matrices. Both axes
must match, including singleton dimensions. A vector of equal length
cannot be paired directly.

For a vector `x`, `f(x)` selects the whole-vector method and `f.(x)` the
scalar method, including package translations through `_flatppl_function_call`.
For `Float64`, `float(x)` preserves the value. Square scalars with `x^2`
and vectors with `x .^ 2`.
In `sqrt.(se .^ 2 .+ sigma .^ 2)`, supply equal-length vectors or
one vector and a scalar. The derivative is undefined at simultaneous zeros.

Build a `Float64` vector with `[a, sqrt(b)]`, `Float64[a, sqrt(b)]` or
`Base.vect(a, sqrt(b))`. Use `vcat(intercept, slopes)` to combine scalars
and vectors and `cumsum(x)` for cumulative sums. Include all `src.constants`
in `bound`, including real captures from `compile_helper`.

## Iteration and reductions

Retain the plan for prepared kernels. Unary `+` preserves reals.
Combining `Int` and `Float64` with `+`, `*` or `Int / Float64` yields a real.
Real sums and products keep their order. Binary `min` takes two
`Int` or two `Float64` operands. On equal reals it selects the second
argument, except that negative zero wins over positive zero.
Use `div(a,b)` on two `Int` operands.
It truncates toward zero, so `div(-7,3) == -2`. RK rejects possible
zero divisors and integer overflow.

A real sum over `1:n` with a real initializer retains its accumulation order.
For weights `w`, use this moving sum with `h=length(past)` and
`m=length(w)`. Without history, use `x[t-d]` over `0:min(m-1,t-1)`.

```@example flatppl
@kernel delayed(w, x, past) = begin
    h = length(past)
    m = length(w)
    y = plate(eachindex(x)) do t
        sum(w[d+1] * (t-d >= 1 ? x[t-d] : past[h+(t-d)])
            for d in 0:min(m-1,h+t-1); init=0.0)
    end
end
data = (w=[0.25, 0.5, 0.25], x=[1.0, 2.0], past=[0.5])
delayed_src = ReactiveKernels.flatppl_source(delayed, data; want=:y)
@assert delayed_src.dims == (2,)
print(delayed_src)
```

Scans zip equal-length sequences. Start at two for `x[t - 1]`.
Return the updated scalar. With multiple `Float64` fields, keep seed
names and output one updated field or a named tuple of them.
After `((u=h, v=g), (height=h, total=g))`,
select `row.total` in a plate.

Standalone scans accept a nonempty `Float64` prefix, scalar carry and one
real output. Read `earlier[h+t-k]` for `1 ≤ k ≤ h`, or weight available
lags. Slicing omits the prefix.

```@example flatppl
@kernel renewal(w, x, past) = begin
    h = length(past)
    g = length(w)
    path = scan(x, eachindex(x); init=0, history=past) do carry, rate, t, earlier
        force = sum(w[s] * earlier[h+t-s] for s in 1:min(g, h+t-1); init=0.0)
        z = rate * force
        y = z < 0.0 ? 0.0 : (z > 5.0 ? 5.0 : z)
        (carry, y)
    end
    y = path[h+1:end]
end
series = (w=[0.1, 0.2, 0.3, 0.4], x=[1.0, 1.3, 1.2, 0.9], past=[1.3, 2.4])
trajectory = ReactiveKernels.flatppl_source(renewal, series; want=:y)
@assert trajectory.dims == (4,)
print(trajectory)
```

Both limits select `z`. Steps capture scalars or vectors. Each plate cell
can have its own seed.

```@example flatppl
@kernel paths(starts, increments) = begin
    y = plate(starts) do a
        scan(increments; init=a) do s, x
            h = s + x
            (h, h)
        end
    end
end
data = (starts=[1.0, 3.0], increments=[0.5, 1.0])
paths_src = ReactiveKernels.flatppl_source(paths, data; want=:y)
@assert paths_src.dims == (4,)
print(paths_src)
```

A later plate can select columns or call `last` per path.
FlatPPL concatenates paths in cell order, here `[1.5, 2.5, 3.5, 4.5]`.
Companion `flatppl_segments` columns require equal nonempty cells.

Typed calls check even unused arguments. Mapped columns supply elements.
Inlined `let` blocks retain checks and local names. Typed locals disallow
implicit conversions.

## Guard a density

Keep support checks in the kernel, as in this exponential log density.

```@example flatppl
@kernel exponential_score(x, scale) = begin
    log_scale = log(scale)
    score = x < 0 ? -Inf : -log_scale - x / scale
end
score = ReactiveKernels.flatppl_source(exponential_score, (x=0.0, scale=2.0))
print(score)
```

In scalar code and plate cells, nest branches and combine flags or
real comparisons (`<`, `<=`, `>`, `>=`, `==`, `!=`) with `&&`, `||`, `&` or `|`.
Arms support real arithmetic (`+`, `-`, `*`, `/`, `^2`), `log`, `sqrt`, `exp`,
`expm1`, `tanh`, `sin`, `cos`, `abs` and binary `min`.

FlatPPL evaluates both alternatives of `ifelse`. For `x <= 0 ? -Inf : log(x)`,
RK gives the unused logarithm a positive input, keeping its derivative
finite at zero. Supply valid arguments on the selected path.

An arm can call a kernel or Julia helper and assign locals first. Assign
each once and read it only there. RK protects every operation.

```@example flatppl
@kernel gaussian(x::Float64, mean::Float64, sd::Float64) = begin
    z::Float64 = (x - mean) / sd
    value::Float64 = -0.5 * log(2π) - log(sd) - 0.5 * z^2
    return value
end
@kernel pointwise(x, mean, sd) = begin
    value = plate(x, mean) do xi, mi
        sd > 0 ? gaussian(xi, mi, sd) : -Inf
    end
end
data = (x=[0.1, 0.2], mean=[0.0, 0.5], sd=0.7)
guarded = ReactiveKernels.flatppl_source(pointwise, data; name=:guarded)
@assert guarded.dims == (2,)
print(guarded)
```

RK checks the called kernel's argument types for either selection.
Only the moving sum above recognizes guarded array reads. Recursion and
empty scans remain unsupported.

## Sum a vector per cell

For per-cell sums and lengths, pass the original vectors to
`flatppl_source`. Pack them with `flatppl_segments` for the model.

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
@assert packed.starts == [1, 0, 2, 1]
tot((x="record(values = bound.v, starts = bound.s, ends = bound.e)",))
```

Here `bound.v`, `bound.s` and `bound.e` hold `packed.values`,
`packed.starts` and `packed.ends`. Declare them as vectors of reals,
nonnegative integers and positive integers, respectively. Start marker
2 identifies padding. For an empty cell, `sum(xs)` and `length(xs)` both return zero.
Regenerate source and packed data together.

The same record works for `sum(xs .* xs)`. A cell can combine values
from the same vector with `.+`, `.-` or `.*` before summing. These preserve
the zero that pads an empty cell. RK rejects `exp.(xs)`, which would turn
it into one.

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
