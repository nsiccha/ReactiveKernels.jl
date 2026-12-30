# FlatPPL vectors per cell

A plate over a vector of real vectors gives each cell its own vector, and
the lengths may differ. This page continues the
[FlatPPL source guide](flatppl.md).

## Sum a vector per cell

For per-cell sums and lengths, pass the original vectors to
`flatppl_source`. Pack them with `flatppl_segments` for the model.

```@example flatppl_cells
using ReactiveKernels, ReactiveKernelsFlatPPL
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

The same record works for pointwise operations on a cell's vectors with
shared scalars or one scalar per cell, such as `phi .^ gaps[i]`. Vectors
of one cell need equal lengths. The sum leaves out the padding zero.

```@example flatppl_cells
@kernel decay(dose, rate, t) = begin
    c = plate(dose, rate, t) do d, k, times
        d .* exp.(-exp(k) .* times)
    end
end
doses = (dose=[1.0, 2.0], rate=[0.1, -0.4], t=[[0.5, 1.0], [0.2, 0.4, 0.9]])
conc = ReactiveKernels.flatppl_source(decay, doses; want=:c)
@assert conc.dims == (5,)
print(conc)
```

## Counts per cell

A cell can also read integers, for example the counts of a group beside one
predictor for each of its rows:

```@example flatppl_cells
ReactiveKernels.@traceable count_term(eta, n) = eta * n - exp(eta)
@kernel group_counts(z, t, y) = begin
    predictors = plate(z, t) do a, ti
        a .+ ti
    end
    logp = plate(predictors, y) do etas, yi
        terms = plate(yi, etas) do n, eta
            count_term(eta, n)
        end
        sum(terms)
    end
end
groups = (z=[0.2, -0.3, 0.1], t=[[0.1, 0.5], Float64[], [0.4]], y=[[1, 0], Int[], [3]])
counted = ReactiveKernels.flatppl_source(group_counts, groups; want=:logp)
@assert counted.dims == (3,)
ReactiveKernels.flatppl_segments(groups.y)
```

Pack them with `flatppl_segments` too. The record holds integer `values`, and
an empty group has the start marker 2 as above. The real and the integer
vectors of one cell need equal lengths.

## Results per entry

A result like this, with one value per entry, is one vector in cell order.
Its length must follow from the shapes of the inputs, so RK refuses it if a
cell is empty. The same holds for `vcat(a, a .* xs)` within a cell, which
joins scalars and vectors. Per-cell sums of the other operations accept
empty cells beside nonempty ones.

## Give each cell a small vector

A dotted call that returns a vector makes one for each row, such as the weights
of a mixture that differ by row. A plate then takes one of them per cell. All rows
need the same number of entries.

```@example flatppl_cells
@kernel mixture_rows(y::Vector{Float64}, w::Vector{Float64}, m::Vector{Float64}) = begin
    weights = vcat.(1 .- w, w)
    logp = plate(y, weights) do v, r
        log(r[1] * exp(-0.5 * (v - m[1])^2) + r[2] * exp(-0.5 * (v - m[2])^2))
    end
end
rows = (y=[0.4, -1.0, 2.0], w=[0.2, 0.7, 0.5], m=[-1.0, 1.5])
mixed = ReactiveKernels.flatppl_source(mixture_rows, rows)
@assert mixed.dims == (3,)
print(mixed)
```

`vcat(1 - p, p)` or `[1 - p, p]` within the cell works too, as does a helper
that returns such a vector. In the cell, the row is a vector: read its entries,
sum it or combine it with other vectors of its length.

## Form a matrix in each cell

A cell can use a local matrix or combine a shared matrix with a local
value. Here each cell factors a correlation matrix built from one row of distances.

```@example flatppl_cells
using LinearAlgebra: diag
@kernel local_fields(D::Matrix{Float64}, Y::Matrix{Float64}, len::Float64) = begin
    m = size(Y, 2)
    logp = plate(axes(Y, 1)) do p
        K = exp.(reshape(D[p, :], m, m) ./ (-len))
        (L, factored) = ReactiveKernels.rk_try_cholesky_lower(K)
        (z, ok) = ReactiveKernels.rk_try_triangular_solve(L, Y[p, :])
        half = sum(log.(diag(L)))
        ok ? -0.5 * sum(abs2.(z)) - half : -Inf
    end
end
near = [0.0 1.0; 1.0 0.0]
fields = (D=[vec(near)'; vec(2near)'], Y=[0.3 -0.2; 0.6 -0.4], len=1.0)
blocks = ReactiveKernels.flatppl_source(local_fields, fields)
@assert blocks.dims == (2,)
print(blocks)
```

FlatPPL broadcasts one function over any number of cells. A failed
factorization affects only that cell's flag. Scalar results or vectors
join in cell order.

Supply matrices as rows of one matrix. Pad smaller matrices with identity
rows. FlatPPL fixes their common size at compile time from an array, a
literal or a shared integer. A scalar in `plate(axes(Y, 1), len)` is shared.

A cell can also read a matrix of flags or integers that the kernel computes once,
such as `same = rows .== transpose(rows)` in `sum(ifelse.(same, 1.0, exp.(-s .* D)))`.

## Read a cell's vector in an inner plate

An inner plate can read its cell's vector by position. The vector can be data or
computed in the cell, and the cells can have vectors of different lengths:

```@example flatppl_cells
@kernel first_errors(a::Float64, y::Vector{Vector{Float64}}) = begin
    out = plate(y) do v
        c = v .- a
        s = plate(1:2) do e
            c[e]^2 + v[e]
        end
        sum(s)
    end
end
groups = (a=0.5, y=[[0.3, -0.5, 0.2], [0.1, 0.4]])
positions = ReactiveKernels.flatppl_source(first_errors, groups)
@assert positions.dims == (2,)
print(positions)
```

Iterate a shared range or local vectors. RK checks each read within its
cell, only where selected in `e > 1 ? c[e-1] : 0.0`. Using a whole
vector, as in `sum(c)`, requires equal lengths.

## Step through each cell's vector

An inner plate can also iterate the positions of its own cell's vector, with
`1:length(v)`, `eachindex(v)` or a later start such as `2:length(v)`. The cells
can have vectors of different lengths:

```@example flatppl_cells
@kernel autoregression(a::Float64, y::Vector{Vector{Float64}}) = begin
    out = plate(y) do v
        s = plate(2:length(v)) do t
            -0.5 * (v[t] - a * v[t-1])^2
        end
        sum(s)
    end
end
series = (a=0.5, y=[[0.3, -0.5], [0.2, 0.1, 0.4]])
steps = ReactiveKernels.flatppl_source(autoregression, series)
@assert steps.dims == (2,)
print(steps)
```

The text is the same for every number of series and steps. With `1:length(v)` a
series can be empty. With `2:length(v)` every series needs at least two entries:
FlatPPL fixes array sizes when it compiles, and otherwise the number of all steps
would depend on the lengths of the series.

Such a range is also an index of the cell's own vector, or of a vector that all cells
share. The end can be a fixed number less than the length:

```@example flatppl_cells
@kernel roughness(a::Float64, y::Vector{Vector{Float64}}) = begin
    out = plate(y) do v
        n = length(v)
        d = v[2:n] .- v[1:(n - 1)]
        sum(a .* d .^ 2)
    end
end
changes = ReactiveKernels.flatppl_source(roughness, series)
@assert changes.dims == (2,)
print(changes)
```

A scan in cell `i` can use `2:length(column[i])` when the shared column
contains vectors of equal length with at least two entries each.
The index selects a vector whose length fixes the step count for all cells.
Using positions as an array, as in `v .* (1:length(v))`, also requires
equal lengths.

### One count per cell

Load integer endpoints in cell order as data. Start at a positive integer
literal and return the new `Float64` carry at each step.

```@example flatppl_cells
@kernel event_totals(y, counts) = begin
    out = plate(eachindex(y), y) do i, v
        path = scan(2:counts[i]; init=0.0) do carry, j
            next = carry + v[j - 1]
            (next, next)
        end
        sum(path)
    end
end
events = (; y=[Float64[], [10.0, 20.0], [100.0]], counts=[1, 3, 2])
src = ReactiveKernels.flatppl_source(event_totals, events; want=:out)
@assert src.dims == (3,)
src((y="bound.y", counts="bound.counts"))
```

Pack only `y` with `flatppl_segments`. The sums are `[0.0, 40.0, 100.0]`.
With `include_init=true` each path includes its seed, even with no steps.
Emit and load again to check changed counts. RK rejects `[2, 2, 2]`
here because it would read the empty first vector.

## Reorder and join vectors of vectors

`c[i]` takes whole vectors in the order of the integers `i`, and `vcat(c, d)`
puts the vectors of `d` after those of `c`. Both work for data and for the results
of a plate:

```@example flatppl_cells
@kernel arranged(a::Vector{Float64}, y::Vector{Vector{Float64}}, i::Vector{Int}) = begin
    c = plate(y) do v
        a[1] .* v
    end
    d = plate(y) do v
        a[2] .* v
    end
    e = vcat(c, d)
    f = e[i]
    out = plate(f) do v
        sum(abs2.(v))
    end
end
parts = (a=[0.5, 2.0], y=[[0.3, -0.5], [0.2, 0.1, 0.4]], i=[3, 1, 4, 2])
arranged_src = ReactiveKernels.flatppl_source(arranged, parts)
@assert arranged_src.dims == (4,)
print(arranged_src)
```

The order must take every vector exactly once, for the same reason as above. A plate
can iterate the order too, as in `plate(i) do j; sum(y[j]); end`. One text serves
every order. `vcat` joins vectors of vectors of one element type.

`vcat(vcat.(a), d)` puts each real in `a` in its own vector before the
vectors of `d`. For pairs use `vcat.(a, 1 .- a)` in place of `vcat.(a)`.

## Gather positions from shared or packed vectors

Pass the original integer vectors to `flatppl_source` and pack them
with `flatppl_segments`. Each cell can read `z[g]` with its index vector
`g` into a shared real vector `z`, or index its own contiguous block.
The result is one vector in cell order and preserves repeated positions.

```@example flatppl_cells
indices = ReactiveKernels.flatppl_segments([[2, 1, 2], [1]])
@assert indices.values == [2, 1, 2, 1]
@assert indices.cells == [1, 1, 1, 2]
@assert indices.ends == [3, 4]
```

In addition to `starts` and `ends`, this record contains integer
`values` and positive integer `cells`. A cell of positions needs at least
one row. Bind a vector of one-element shape tuples as the integer
column `first.(shapes)`. Keep offsets and block selectors as integer
columns. Offsets start at zero and end at the packed vector length.

A scan cell `i` can read `weights[positions[i]]` from a shared vector of
integer vectors. `vec(positions)[i]` selects the same vector. Pass the
original vectors to `flatppl_source` and use `flatppl_segments(positions)` in
the target. Each vector of positions must have the same positive length.
It can differ from the length of the series. RK checks every position
against the length of `weights`, including entries the scan never reads.

For applications that expose their block operations through RK's
callable hooks, the expression for a local gather is
`z[offsets[pick[g.cells]] .+ g.values]`. Here `pick` selects the block
for each cell and `g` is the index record. RK checks each local position
against that block's length. Rebind to check each new data set.

Use `a .+ w .* z[g]` inside a cell with shared or per-cell real
scalars. RK reads each per-cell value at `g.cells`. A ragged
column must match each cell's length. A pointwise plate can also
sum the entries within each cell. Its body can read scalars that all
cells share, such as one `sigma` for every series.

For scalar blocks, supply the original `Vector{Tuple{}}` to RK. Bind
`length.(shapes)` as a column of nonnegative integers in the target.
These zeros describe the ranks. Each selected block must hold one
value. An application whose callable returns the first element for
`Tuple{}` and the vector for `Tuple{Int}` can use
`ReactiveKernelsFlatPPL.cell_block` in its callable hook.

Within a cell, `a .* exp.(b)` can precede a local gather. The selected
vectors must have the same length within that cell. Their block numbers
and offsets can differ. The result uses the same local positions in
each vector and preserves repeated positions. When indexing whole cells
of this result, take every cell once, in any order. Whole blocks that no gather
has read can also be repeated or left out, as in the selection itself.

A cell can also sum its block, combine it with scalars and with vectors of
the same length, return it, or scan over it. A scan needs blocks of one
length. FlatPPL fixes array sizes when it compiles, before it sees which
blocks a cell selects, so the number of entries of all cells must follow
from an array size. One of these is enough:

- All blocks have the same length. Cells can then select them in any order and repeat them.
- Every block is selected exactly once.
- The cell combines the block with a data vector of the same length.
