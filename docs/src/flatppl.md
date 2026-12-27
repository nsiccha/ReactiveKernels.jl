# FlatPPL source

`ReactiveKernels.flatppl_source` translates one deterministic result into
functions for a core FlatPPL program. It accepts a kernel specification
with optional `have` and `want` selections, or an existing `Plan`. The host
program supplies the distributions, observations and queries.

The generator is the package `ReactiveKernelsFlatPPL` in the repository's
`packages/` (0.2.335 and later). Add it to your project and load it beside
ReactiveKernels, as the examples do.

## Emit an indexed predictor

Rows one and three share a group effect. Supply a named tuple or
dictionary keyed by Julia input names.

```@example flatppl
using ReactiveKernels, ReactiveKernelsFlatPPL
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
`Bool` as `booleans`. A `Vector{Bool}` or `BitVector` supplies one flag per cell.
An input such as `Val(:exp)`, whose type has one value, selects a method
during translation and does not appear in `src.inputs`.
The same applies to a tag constructed in a recorded helper. For example,
in `Scope{MyModule, false}()` both the module and the flag select the method.
Pass the actual index data so the emitter can check one-based bounds.
For real draws, types and shapes suffice. Emit again for each binding.
The same function handles different row counts.

```@example flatppl
other = (x=[0.2, 0.4, 0.6], group=[1, 2, 3, 1, 2])
again = ReactiveKernels.flatppl_source(plan(lookup), other; name=:predict)
@assert again.text == src.text
again.dims
```

An input can also be a [named tuple or struct](flatppl-records.md).
Supply a nonempty `Matrix{Float64}`, nested by row in JSON. RK retains
products `X * b` with a `Vector{Float64}` and `X * B` with a matrix.
Use `sum(A; dims=2)` with a literal axis for a
one-column matrix of row sums or `vec(sum(A; dims=2))` for a vector.
`dims=1` sums the columns, and `logsumexp` takes the same axes.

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
Read tuples at literal positions such as `pair[2]`. A plate over a tuple of
reals or integers has one cell per entry.

Use `reshape(v, rows, cols)` to form a matrix from a real vector or
packed view. For each binding, supply two positive integer dimensions
whose product equals the vector length. Values fill columns in order.
Pass the row count as a program dimension when querying the matrix.
A colon takes the remaining length, so `reshape(x, 1, :)` is one row.

Broadcasts and elementwise plates follow Julia's axes. A vector is one
column, and an axis of length one repeats. `sd .* L` scales row `i` of
`L` by `sd[i]`. A plate over `x` and `reshape(x, 1, :)` visits every pair.

```@example flatppl
@kernel similarity(sd, x) = begin
    K = plate(x, reshape(x, 1, :)) do a, b
        exp(-(a - b)^2) + ifelse(a == b, 0.1, 0.0)
    end
    y = sd .* K
end
pairs_src = ReactiveKernels.flatppl_source(similarity,
    (sd=[0.5, 1.0, 2.0], x=[0.1, 0.4, 0.9]); want=:y)
@assert pairs_src.dims == (3, 3)
print(pairs_src)
```

`hcat(ones(n), x)` puts vectors and matrices side by side, and `vec(A)`
reads any matrix in column order. [Factorizations that report failure](dense-linear-algebra.md)
translate, but `rk_cholesky_lower` does not, because it throws.
A plate can [form a matrix in each cell](flatppl-cells.md#Form-a-matrix-in-each-cell).

For a vector `x`, `f(x)` selects the whole-vector method and `f.(x)` the
scalar method, including package translations through `ReactiveKernelsFlatPPL.translate_call`.
Helpers can also [define functions](flatppl-records.md#Helpers-that-check-sizes-or-define-functions).

For `Float64`, `float(x)` preserves the value. Square scalars with `x^2`
and vectors with `x .^ 2`.
In `sqrt.(se .^ 2 .+ sigma .^ 2)`, supply equal-length vectors or
one vector and a scalar. The derivative is undefined at simultaneous zeros.

Build a `Float64` vector with `[a, sqrt(b)]`, `Float64[a, sqrt(b)]` or
`Base.vect(a, sqrt(b))`. Use `vcat(intercept, slopes)` to combine scalars
and vectors and `cumsum(x)` for cumulative sums. `prod(x)` multiplies the entries of
a vector or matrix. For a vector `n` of integers it can be a size, as in `1:prod(n)`.
FlatPPL needs a whole input for that, so write the product of some entries as
`n[1] * n[2]`. `copy(x)` has the values of `x`,
and a helper that receives it is selected as in Julia: the copy of a view is a
`Vector`. Include all `src.constants`
in `bound`, including real captures from `compile_helper`.
If an input is a scalar integer, such as `J` in `u[1:J]`, the text holds the
constants itself and `src.constants` is empty.

## Iteration and reductions

Retain the plan for prepared kernels. Unary `+` preserves reals.
Combining `Int` and `Float64` with `+`, `-`, `*` or `Int / Float64` yields a real.
Real sums and products keep their order. `min` and `max` take operands
of one type, `Int` or `Float64`. On equal reals `min` selects the second
argument and `max` the first, with negative zero below positive zero.
Array sizes are positive, so `min(1, n)` becomes 1 and `max(1, n)` becomes `n`
for a size `n`. Other `min` or `max` sizes, as in `x[1:min(2, n)]`, fail to compile.
`ifelse(class == 2, a, b)` selects by an integer class in a plate.
Integer division truncates toward zero. A nonzero remainder takes the
dividend’s sign. For example, `div(-7,3) == -2` and `-7 % 3 == -1`.
RK checks for zero divisors and overflow.

For a shared integer vector `n = [2, 3, 4]`, `prod(n[1:j-1])`
over `1:length(n)` gives `[1, 2, 6]`.
Stack equal-length real vectors from a plate with `stack(v; dims=1)`
for rows or `stack(v; dims=2)` for columns.

`fill(s, length(y))` repeats one scalar and takes its length from the inputs.
`sum(f, x)` sums `f.(x)`, and `prod(f, x)` multiplies them. A helper can keep whole vectors in a tuple.

A plate can read `m[:, b]` over `axes(m, 2)` or iterate `eachrow(m)` or `eachcol(m)`. Matrices and
vectors take `transpose`, `adjoint` and `permutedims`. A matrix combines with
integers as in `1 .- m`, and `i .== transpose(i)` marks its diagonal. An index
vector can be reshaped to a row, which gives a plate over `eachindex(x)` and
`reshape(eachindex(x), 1, :)` both indices of an entry.

FlatPPL has no local names, so RK writes a Julia local at each use. In a long
kernel it writes a repeated part once, as an argument of a further function
named `<name>_shared<n>`.

Helpers can start from `zero(eltype(x))`. A helper can also fill a fresh
real vector one entry at a time. Here the first entry starts a recurrence.
The text contains one scan even for a single entry.

```@example flatppl
function smooth_series(x, a)
    y = Vector{Float64}(undef, length(x))
    y[1] = a * x[1]
    for i in 2:length(x)
        y[i] = y[i-1] * a + x[i]
    end
    y
end
@kernel smooth(x, a) = y = smooth_series(x, a)
src = flatppl_source(smooth, (x=[0.1, 0.3, 0.5], a=0.8))
print(src)
```

For a full loop over `1:n`, each arm must write `y[i]` exactly once.
Independent entries translate like a comprehension. An inner loop over
`1:m` can accumulate a real number in order. A guarded read of `y[i-j]`
for inner index `j` uses a window of `m` entries. The guard must exclude
positions before the first entry. The lengths must be positive. RK refuses
unproved writes and reads, and general `while` loops.

When an inner sum reads earlier entries, the text contains a scan
inside a scan. Older FlatPPL compilers can confuse the two scans'
arguments and report `record has no field` during StableHLO compilation.
The [FlatPPL Rust scope fix](https://github.com/nsiccha/flatppl-rust/commit/30eea4520b2c41e042f8dc354e6c4a773cb4f4ba)
keeps the two argument lists separate.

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
select `row.total` in a plate. A scan outside a plate can also output another
number and [carry a vector](flatppl-branches.md#Carry-a-vector-through-a-scan).

Standalone scans accept a nonempty `Float64` prefix, scalar carry and one
real output. Read `earlier[h+t-k]` for `1 ≤ k ≤ h`, or weight available
lags. Slicing omits the prefix. Other proven positions are described in
[several series in one history](flatppl-branches.md#Several-series-in-one-history).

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

## Branches

Branches can guard a density or an array read.
See [FlatPPL branches and guarded reads](flatppl-branches.md).

## Vectors within a cell

A plate can also compute with one vector per cell, of different lengths.
See [FlatPPL vectors per cell](flatppl-cells.md).
