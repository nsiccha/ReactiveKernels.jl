# Position batching

Use `vectorize` to evaluate one scalar graph at several parameter positions while sharing its data. The trailing axis identifies positions; a batched scalar becomes a vector, and a batched vector becomes a matrix with one position per column.

## Shared data

The following graph computes a response from a position-specific scale and a shared schedule. Only `position` is named as batched. The schedule therefore reaches every position unchanged.

```@example batching
using ReactiveKernels

@kernel response(position, schedule, amount) = begin
    grid = schedule.times .^ 2
    units = position.scale .* grid
    trajectory = units .* amount
    result = (; trajectory, total=sum(trajectory))
    return result
end

positions = (; scale=[1.0, 2.0, 4.0])
schedule = (; times=[0.0, 0.5, 1.0, 2.0])
batch = vectorize(response; batched=:position)
result = batch(positions, schedule, 0.5)
(; trajectories=result.trajectory, totals=result.total)
```

Tuple and named-tuple inputs keep their field structure. Each batched numeric leaf carries the same trailing length. Requested outputs are stacked in the corresponding way. This operation materializes the batch outputs; it is not a reducing likelihood plate.

## Scalar agreement

Compare each column with a call to the original scalar graph. The output displays whether every position agrees.

```@example batching
scalar = prepare(response)
agreement = [
    result.trajectory[:, i] == scalar((; scale=s), schedule, 0.5).trajectory
    for (i, s) in enumerate(positions.scale)
]
@assert all(agreement)
agreement
```

Several ports can be batched together when their positions advance in lockstep. Their trailing lengths must agree. Shared arguments have no added batch axis. A scalar type annotation fixes the expected rank; an untyped numeric port derives its layout from the supplied value. A port declared as a concrete array type other than `Array` that a slice of the stack is not, such as a static vector, receives each slice through `convert`; element types are never converted, so an integer stack for a `Float64` declaration is refused as the scalar kernel would refuse it.

## Prepared boundaries

Prepare a graph selection before lifting it when only an intermediate result is needed. Here the build stage computes units for the positions once, and a second stage applies a changing amount.

```@example batching
build_units = vectorize(prepare(response;
    have=(:position, :schedule), want=:units, bound=(; schedule));
    batched=:position)
units = build_units(positions)

apply_amount = vectorize(prepare(response;
    have=(:units, :amount), want=:result); batched=:units)
staged = apply_amount(units, 0.5)
@assert staged == result
(; units, agrees=staged == result)
```

The caller owns the stage values and refreshes them when the positions or schedule change. Keep the stacked positions as runtime inputs to the lifted graph; binding them to its scalar source would give the port the wrong layout.

## Object outputs

Native Julia readers keep a custom struct together as one value per position.
For example, the following query returns a vector of readings beside a vector
of numbers. A tuple or named tuple keeps its structure.

```@example batching
struct Reading{T}
    value::T
end

@kernel measurements(x) = begin
    entry = Reading(x)
    twice = 2 * x
    return entry, twice
end

readings = vectorize(prepare(measurements); batched=:x)
entries, twice = readings([0.25, 0.75])
@assert entries == [Reading(0.25), Reading(0.75)]
@assert twice == [0.5, 1.5]
(; entries, twice)
```

The first position determines the concrete element type. For an empty batch,
declare the output type, for example `entry::Reading{Float64}`. Objects with
mutable fields are deep-copied at each position so that their arrays survive
input and scratch buffer reuse. The cost depends on all data reachable from
the object, including the parent of a stored view. With `reuse=true` the outer
vector is borrowed.

## Array-valued members

An array whose elements are arrays keeps its outer axes and gains one trailing
position axis. Each element keeps its own shape, including empty members.
Inner shapes may differ between members and positions; the outer shape and
element type must agree across positions, as for numeric array outputs.

```@example batching
@kernel members(position, lengths) = begin
    effects = plate(lengths, Ref(position)) do n, p
        fill(p, n, 1)
    end
    total = sum(sum, effects)
    return effects
end

build_members = vectorize(members; batched=:position, want=:effects)
effects = build_members([1.0, 2.0], [2, 0, 3])
read_members = vectorize(prepare(members; have=:effects, want=:total);
    batched=:effects)
totals = read_members(effects)
@assert size(effects) == (3, 2)
@assert totals == [5.0, 10.0]
(; member_shapes=size.(effects), totals)
```

Storing each position copies its nested arrays, so changing an output member
does not change another position or an input. An owning reader's results survive
later calls. With `reuse=true`, the outer output buffers remain borrowed;
use `deepcopy` to retain an entire nested result across calls. Scheduled readers
use the same layout. Empty position batches still require declared output
types and produce zero-sized original axes.

Batching requires pure recipes. Hidden mutation or state carried from one position to another changes the semantics and is rejected. Empty batches require enough declared output information to establish a layout without a first result.

The [bound-regression example](bound-regression.md) develops the same input and output selection without a batch axis.

## Writing into a result matrix

`prepare_into(batch)` accepts the same inputs as `batch`, with the destination
as its first argument. Here each trajectory occupies a column and each total
occupies the last row. The two views share a matrix and address disjoint rows.

```@example batching
n, width = size(result.trajectory)
bank = zeros(n + 1, width)
dst = (; trajectory=view(bank, 1:n, :), total=view(bank, n + 1, :))
write_batch! = prepare_into(batch)
@assert write_batch!(dst, positions, schedule, 0.5) === dst
@assert dst == result
bank
```

Give each output leaf a writable array with the stacked result's axes. Its
storage must be disjoint from inputs and other leaves. The writer can fill
matching dense leaves directly. Element conversions or recipes that inspect
a column's container can require staging. A failed call can leave partial writes.

For sequential reads with kernel-owned storage, use `vectorize(...; reuse=true)`.
After warming both a full chunk and a short tail, the reader can reuse dense
outputs at either width. Copy any result that must survive later reads.

## Scheduling and inspecting a reader

A scheduled reader computes the shared part of the graph once, then evaluates
each chunk with the same worker. A batch that fits in one chunk runs on the
calling task. With `workers=1`, that task runs every chunk in order. Switching
batch sizes reuses the compiled worker for the same input types.

`code_expr(reader)` returns a named tuple for a scheduled reader. Its
`.prefix` field holds the generated expression for the shared computation,
or `nothing` when there is none. Its `.worker` field holds the generated
expression that evaluates each chunk.

## Reusing code compiled by a package

Julia saves compiled code for a package in a cache called a *package image*.
Loading the package makes that code available to later builds, including
builds with new input data.

Suppose two packages precompile different readers that both use the same
calculation inside a loop. By default, ReactiveKernels takes the first
usable copy of each function in package load order. Picking the inner
function from the first package can make Julia compile the second reader
again because each package's copy has a different Julia type.

If `MyPackage` defines `response` and precompiled the reader you want,
call `build_reader(MyPackage)` below with the loaded package module.
Here `response` belongs to this page's module, which has no saved code.
The same build then falls back to the usual search.

```@example batching
function build_reader(mod)
    ReactiveKernels.with_image_programs(mod) do
        vectorize(mod.response; batched=:position)
    end
end

reader = build_reader(@__MODULE__)
@assert reader(positions, schedule, 0.5) == result
reader(positions, schedule, 0.5).total
```

If a function builds the graph, call it inside the block too, so it
finds the package's functions before `prepare` or `vectorize` runs.
The preference applies to the current Julia task. Use a block in each task
that builds a reader. A nested block replaces the outer preference until it
returns or throws. When a package has no matching compiled function, the
usual search continues. You can call the reader outside the block.

### Warming scheduled reads in a package image

Call the scheduled reader with representative inputs in the consuming package's
precompile workload. For example, a read with two positions and
`NativeScheduling(; chunk_size=8)` runs the shared prefix and gives one
position to each of two worker tasks, even on a single-threaded image builder.
After loading, a one-chunk batch uses the same worker inline. An explicit
`workers=1` warms the inline call. Empty batches construct their results
from the declared output types.
