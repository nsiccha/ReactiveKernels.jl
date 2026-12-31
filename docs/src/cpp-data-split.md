# C++ data entries

This guide continues [C++ gradient entries](cpp-gradient.md). A sampler calls
a density many times with one data set. `cpp_data_split` (ReactiveKernels
0.2.20 and later) splits a kernel around its data inputs, so that a compiled
program computes what depends on the data alone once, in an entry of its own,
and the density takes the results as inputs. For the same split of a JAX
module see [JAX host preparation](jax-host.md), and of a native kernel
[Bound data](bound-data.md). [The same split without C++](#The-same-split-without-C) is at
the end.

## Two entries from one kernel

```@example cppdatasplit
using ReactiveKernels, ReactiveKernelsCpp

@kernel trend(x::Vector{Float64}, degree::Int64) = begin
    centre = sum(x) / length(x)
    basis = [(v - centre)^k for v in x, k in 1:degree]
    return basis
end

@kernel model(q::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
    f = trend(x, 2)
    offset = 1.0 / length(x)
    squares = sum(abs2, y)
    mu = f * q
    lp = sum(y .* mu) - 0.5 * sum(abs2, mu) - 0.5 * squares + offset
end

types = (; q = Vector{Float64}, x = Vector{Float64}, y = Vector{Float64})
split = cpp_data_split(model; data = (:x, :y), want = :lp, types)
split.prepared
```

`data` names the inputs that stay fixed. The result holds two kernels:

- `split.data` computes the values `split.prepared` from the data inputs.
  It is `nothing` when there is nothing to prepare.
- `split.varying` computes `want` from the original inputs followed by
  `split.prepared`.

`split.types` has the input types of both. Emit each kernel as any other:

```@example cppdatasplit
prepare_data = cpp_entry(split.data; types = split.types, name = :model_data)
density = cpp_entry(split.varying; types = split.types, name = :model,
    gradient = :q)
print(cpp_header(density))
```

The caller runs `model_data` once per data set, keeps its output and passes it
to every `model` or `model_gradient` call beside the inputs. A matrix among
the prepared values makes the density's inputs an
[aggregate record](cpp-aggregate.md).

Both kernels also run natively, which checks a split without a compiler:

```@example cppdatasplit
q, x, y = [0.3, -0.2], [0.0, 1.0, 2.5], [1.0, 0.5, -1.0]
prepared = prepare(split.data)(x, y)
prepare(split.varying)(q, x, y, prepared...) ≈ prepare(model; want = :lp)(q, x, y)
```

## Repeated rows

From ReactiveKernels 0.2.407 and ReactiveKernelsCpp 0.1.17, both splits
prepare eligible rows once per distinct input. In the example above, the
centre still uses **all** observations. The powers use just the distinct
values of `x`. The varying kernel multiplies that smaller matrix by `q`
and then gathers one prediction per observation.

```@example cppdatasplit
x = [2.0, 0.5, 2.0]
prepared = prepare(split.data)(x, y)
fields = NamedTuple{Tuple(split.prepared)}(prepared)
prediction = extract(split.varying; want = :mu)
mu = prepare(prediction)(q, x, y, prepared...)
full = prepare(model; want = :f)(q, x, y)
@assert mu ≈ full * q
(size(fields.f_compact), fields.f_index, size(full))
```

The same split accepts a new data set with all distinct values. The index
then adds storage without saving rows. The comparison preserves signed
zeros and NaN payloads. Compaction also applies to a matrix built by
`stack(rows; dims = 1)` when a plate uses the position only to read data
rows, including inside nested plates. A row that depends on the position
itself or on a varying input stays as written.

From ReactiveKernels 0.2.506 and ReactiveKernelsCpp 0.1.34, the matrix may
also take steps between that table and the product, as long as each row
follows from the same row of the table and from data:

- a broadcast such as `table .- transpose(centre)` or `mask .* table`,
- `hcat` of such values, and
- a branch between them, `centred ? table .- transpose(centre) : table`.

Data with one entry per row, such as `mask`, also decides which rows are
equal: a row that is masked in one place and not in another is prepared
twice. The steps run on the distinct rows only. A table written as
`x .* transpose(v)` counts too. A step that reads all rows, such as
`table .- sum(table)`, keeps every row. So does a table whose size a called
kernel checks with `input_check!`.

For `vec(sum(f .* weights[groups, :]; dims = 2))` with fixed group indices,
the split prepares distinct pairs of row and group. The varying kernel
uses a matrix product for a complete grid and otherwise computes the
requested dot products. The result still has one entry per observation.

Call the split **before** `plan` or `extract` on its two kernels. Planning
the original kernel alone does not declare which inputs stay fixed.
Include `f` in `want` or `keep` for the full matrix. When updating a caller
that relies on a particular list of prepared fields, regenerate both
entries and their bindings together or pass `compact_rows = false` for
the earlier layout.

## What is prepared

A value is prepared when the varying kernel reads it, it depends on a data
input, the portable C ABI carries its type, and it is

- an array in storage of its own, such as the basis above, or
- any other value whose computation runs a loop, such as a sum over the data.

Everything else stays in the varying kernel: a scalar of a few operations
(`offset` above), a range, a value of literals alone, and an array that only
borrows an input, such as a view or a check that returns its argument. If such
a value reads prepared data, that data is prepared instead: for
`size(basis, 2)` the basis is. A prepared value is an input of the varying
kernel too, so an array that only passes one on is computed from it rather
than prepared a second time: a check that returns the basis, or the basis as a
called kernel reads it where that kernel declares a type of its own
(`Matrix{Float64}` for a caller's `AbstractMatrix{Float64}`).

Values computed inside called kernels count too. A kernel's result has the name
the caller gives it (`f` above), and any other value its path, such as
`Symbol("f.weights")`.

The names and their order follow from the program and the input types, never
from a data set's values or sizes. One pair of entries therefore serves every
data set, and a rebuilt program gets the same C signatures.

The split works on whole statements. In `lp = q * sum(log.(w))` the sum over
data is part of a statement that reads `q`, so the varying kernel computes it.
Give the sum a name of its own, `total = sum(log.(w))`, and write
`lp = q * total` to prepare it. A plate's cell and a scan's step are parts of
such a statement as well.

A kernel made by [`plate_partition`](@ref) sums the rows that belong to one
label. If its key is data, the table that lists the rows of every label is
prepared, and the varying kernel only looks its label up.

## Keeping chosen values

`keep` names values the data determine that should be prepared whether or not
they qualify, such as a definition the caller wants to read:

```@example cppdatasplit
cpp_data_split(model; data = (:x, :y), want = :lp, types, keep = :offset).prepared
```

They come first, in the order given.

The split's kernels are ordinary kernels, so `extract` narrows
`split.varying` to other outputs, and `ReactiveKernels.record_input` turns the
data inputs of either into one record. The record can hold the prepared values
too, and the kernel then reads them from it instead of computing them. The table
of a partition is one of them, for C++ and for JAX. A cut of `split.varying` to another
output may compute data-only values that the original `want` did not read. Pass
every output the entries will serve as `want`, a tuple, to prepare what any of
them needs.

## The same split without C++

`ReactiveKernels.data_split` takes the same arguments and returns the same
result, and asks no back end. It judges a value by the Julia code that computes
it: whether that code runs a loop, and whether the array it returns is a new
one. Use it for kernels that run natively, or that another back end emits:

```@example cppdatasplit
ReactiveKernels.data_split(model; data = (:x, :y), want = :lp, types).prepared
```

The two may differ in a few values, because C++ computes some of them in another
way than Julia does.

```@docs
ReactiveKernels.data_split
ReactiveKernels.DataSplit
```
