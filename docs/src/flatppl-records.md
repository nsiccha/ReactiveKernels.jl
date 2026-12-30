# FlatPPL inputs with fields

An input of [`flatppl_source`](flatppl.md) can be a `NamedTuple` or an immutable
struct of your own (0.2.273 and later). FlatPPL reads it as a record. Fields can
be numbers, vectors, matrices and further records.

```@example flatpplrecords
using ReactiveKernels, ReactiveKernelsFlatPPL

struct Table
    x::Vector{Float64}
    index::Vector{Int}
    rows::Int
end
@kernel weighted(table, b) = begin
    y = sum(plate(table.index) do i
        b * table.x[i]
    end)
end
table = Table([0.5, 1.5, 2.5], [3, 1, 3], 3)
weighted_src = ReactiveKernels.flatppl_source(weighted, (; table, b=2.0); want=:y)
@assert weighted_src((table="bound.table", b="point.b")) == "kernel(bound.table, point.b)"
print(weighted_src)
```

Declare the record as `cartprod(x = ..., index = ...)` in the data of your
program. The entries of a tuple, and of a vector of structs, are the fields
`v1`, `v2` and so on. The kernel reads them at literal positions.

FlatPPL needs array sizes when it compiles. If the kernel uses an integer field
as a size, as in `reshape(v, table.rows, 2)`, build the record in the program and
supply that field as a dimension:
`kernel(record(x = bound.table.x, index = bound.table.index, rows = n_rows), point.b)`
with `n_rows = external(posintegers)`.

A call with a record runs the method that Julia selects for the original type,
also your own method of a Julia function such as `*`. A field without a FlatPPL
form, such as a `Dict`, stops the translation only if the kernel reads it. RK
refuses a plate over a vector of structs, a mutable struct, and a field of a type
that defines `getproperty`.

## Choose the form that a program reads

A package can store its data in another form than a program should read. It then
adds a method of `ReactiveKernelsFlatPPL.translate_input` for its own type:

```@example flatpplrecords
struct Neighbours
    lists::Dict{Int,Vector{Int}}
    weight::Float64
end
function ReactiveKernelsFlatPPL.translate_input(g::Neighbours)
    own = sort!(collect(keys(g.lists)))
    (; own, nearest=[first(g.lists[k]) for k in own], g.weight)
end
nothing # hide
```

`flatppl_source` calls it on each input and on each field below one. Write the
value that it returns to the data of the program. If the original has a property
of the same name, its value must be the same. An array must keep the size and
the element type of the array it stands for. Julia, JAX and C++ do not use this
method.

## Read a shared column in a comprehension

When you build a kernel from an expression with `KernelSpec`, a comprehension
inside a plate can use both the outer position `i` and its own index `j`.
Here every cell uses the same vector of weights. The first cell computes
`0.3 * 1.0 + 0.8 * (-0.5)`. The second doubles that sum.

```@example flatpplrecords
scaled = KernelSpec(:(function scale(values, y, weights, n)
    out = plate(eachindex(y)) do i
        selected = [values[j] * i for j in 1:n]
        sum(weights .* selected)
    end
end); mod=@__MODULE__)
data = (; values=[1.0, -0.5], y=zeros(3), weights=[0.3, 0.8], n=2)
scaled_src = ReactiveKernels.flatppl_source(scaled, data; want=:out)
@assert scaled_src.dims == (3,)
print(scaled_src)
```

Use one nonempty integer axis shared by the cells. Supply `n` as a dimension
when compiling the program. Each entry must return one real number. To read a
vector of vectors, use `values[j][i]` where each selected vector has enough
entries. If a length-one vector supplies every observation, select index
`1` for it before the read. Pass the original vectors to `flatppl_source`
and bind `flatppl_segments(values)` in FlatPPL.

## Helpers that check sizes or define functions

A dotted call in a helper shares a number or a constant between its calls with
`Ref`, as in `pick.(Ref(Val(:exp)), x)`. A helper can define a function itself,
`(v -> a * v).(x)`. With a dot the function can capture numbers and constants,
but no arrays.

A helper can take any number of arguments and check them before it uses them.
RK settles a check of the sizes from the bound inputs. It leaves no text, and
inputs whose sizes differ are refused.

```@example flatpplrecords
same_size(x, y) = size(x) == size(y) || throw(DimensionMismatch("sizes differ"))
first_array(first, x) = first
first_array(::Nothing, x::AbstractArray) = x
first_array(first::AbstractArray, x::AbstractArray) = (same_size(first, x); first)
apply(::Val{f}, args...) where {f} = f(args...)
function each_entry(tag, args...)
    Base.afoldl((first, x) -> first_array(first, x), nothing, args...)
    apply.(Ref(tag), args...)
end
decay(x, rate) = exp(-rate * x)
@kernel decays(x, rate) = y = each_entry(Val(decay), x, rate)
decays_src = ReactiveKernels.flatppl_source(decays, (x=[0.1, 0.4], rate=2.0); want=:y)
@assert decays_src.dims == (2,)
print(decays_src)
```

## Translate a function as one of your graphs

The function that reads such data can loop over the original form, which FlatPPL
cannot do. Give RK a prepared kernel for it with `register_source_provider!`.
RK then translates the kernel wherever FlatPPL calls the function. Julia still
runs the function.

```@example flatpplrecords
function density(g::Neighbours, x, b)
    total = 0.0
    for (own, list) in g.lists
        total -= g.weight * (x[own] - b * x[first(list)])^2
    end
    total
end
@kernel density_graph(g, x, b) = begin
    y = -sum(plate(g.own, g.nearest) do i, j
        g.weight * (x[i] - b * x[j])^2
    end)
end
const density_kernel = prepare(density_graph; want=:y)
register_source_provider!() do f, types
    f === density || return nothing
    TraceableSource((:g, :x, :b), :(density_kernel(g, x, b)), @__MODULE__)
end

@kernel model(g, x, b) = y = density(g, x, b)
g = Neighbours(Dict(1 => [2], 3 => [1]), 0.7)
model_src = ReactiveKernels.flatppl_source(model, (; g, x=[1.0, 2.0, 4.0], b=0.5))
@assert occursin("port1.nearest", model_src.text)
print(model_src)
```

The graph and the function must agree, so test one against the other. In a
package, register the provider in `__init__`. FlatPPL asks the providers before
it reads any other source. JAX and C++ use the same providers, but prefer an
`@traceable` source and do not call `translate_input`. Return `nothing` for
argument types that the graph does not fit.

## Fill a vector in a helper

A helper can fill a fresh real vector one entry at a time. Here the first
entry starts a recurrence. The text contains one scan even for a single entry.

```@example flatpplrecords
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

To start the recurrence anew for each series, call the helper inside a
plate. The series must have the same positive length. The result contains
the first series followed by the second, in cell order.

```@example flatpplrecords
@kernel smooth_each(series, a) = begin
    y = plate(series) do x
        smooth_series(x, a)
    end
end
series = [[0.1, 0.3], [0.5, -0.2]]
print(flatppl_source(smooth_each, (; series, a=0.8)))
```

Before the loop, a helper can call a function that checks input sizes and
returns `nothing` on success. For example, StanBlocks checks that two
`vector[n]` arguments have the same length. RK checks the bound inputs
when it translates the helper. If the lengths differ or RK cannot decide
whether the check passes, translation stops. Bind again for new sizes.

For a full loop over `1:n`, each arm must write `y[i]` exactly once.
Independent entries translate like a comprehension. An inner loop over
`1:m` can accumulate a real number in order, and can hold another such
loop with a sum of its own. A guarded read of `y[i-j]`
for inner index `j` uses a window of `m` entries. The guard must exclude
positions before the first entry. The lengths must be positive. RK refuses
unproved writes and reads, and general `while` loops.

When an inner sum reads earlier entries, the text contains a scan
inside a scan. Older FlatPPL compilers can confuse the two scans'
arguments and report `record has no field` during StableHLO compilation.
The [FlatPPL Rust scope fix](https://github.com/nsiccha/flatppl-rust/commit/30eea4520b2c41e042f8dc354e6c4a773cb4f4ba)
keeps the two argument lists separate.

### Sum over a range of its own for each entry

The range of an inner loop can differ between the entries. Here each record
adds up the days `first[i]:last[i]` of a delayed series.

```@example flatpplrecords
function interval_totals(x, w, first, last)
    y = Vector{Float64}(undef, length(first))
    for i in 1:length(first)
        total = 0.0
        for t in first[i]:last[i]
            delayed = 0.0
            for lag in 1:length(w)
                if t - lag >= 0
                    delayed += w[lag] * x[t - lag + 1]
                end
            end
            total += delayed
        end
        y[i] = total
    end
    y
end
@kernel totals(x, w, first, last) = y = interval_totals(x, w, first, last)
data = (x=[1.0, 2.0, 4.0], w=[0.5, 0.25], first=[1, 2, 3], last=[1, 3, 2])
@assert interval_totals(data...) == [0.5, 3.75, 0.0]
print(flatppl_source(totals, data))
```

One scan takes the steps of all records in order and starts afresh at each
record. Ranges can overlap, repeat or be empty, as `3:2` is here. FlatPPL needs
the number of steps before it runs, so give each end as an integer vector with
one entry per record, read as `first[i]`, or as one number for all records. To
use a computed end, compute that vector first and pass it to the kernel.
An empty range must stop right before it starts, such as `3:2` or `0:-1`.
It can stop anywhere below only if the helper itself starts it at a positive
number, as in `2:last[i]`.

RK checks the reads of the steps that Julia runs, so translate again for new
ranges. For more than 1048576 steps in total it knows only the first and last
position, and refuses a read that needs its guard. FlatPPL Rust compiles up to
65535 steps in total.

RK refuses such a loop inside a conditional arm or another inner loop, and
beside a read of an earlier entry. Nested loops and such a read cannot share
a helper either.

## Copy matrix rows in a helper

Two nested loops can fill a fresh `Matrix{Float64}` by copying whole
rows. Here the last row comes first and appears twice.

```@example flatpplrecords
function copy_rows(x, rows)
    y = Matrix{Float64}(undef, length(rows), size(x, 2))
    for i in 1:length(rows)
        for j in 1:size(x, 2)
            y[i, j] = x[rows[i], j]
        end
    end
    y
end
@kernel selected(x, rows) = y = copy_rows(x, rows)
data = (x=[1.0 2.0; 3.0 4.0], rows=[2, 1, 2])
@assert copy_rows(data.x, data.rows) == [3.0 4.0; 1.0 2.0; 3.0 4.0]
print(flatppl_source(selected, data))
```

The program selects `x[rows, :]` once. The row count must come from
`length(rows)` or `size(rows, 1)` and the width from `size(x, 2)`.
Use the same sizes for the allocation and the loops. RK checks the
one-based integer indices when it translates. Translate again for new data.
