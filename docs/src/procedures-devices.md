# Methods for many items at once

`ReactiveKernels.ProceduresDevice` runs a [method](procedures.md) for many items, such as the chains of a sampler, in storage set aside first. The device path for GPU kernels avoids heap allocations and reports failures through status codes. Ordinary Julia stays the default.

## Set the storage aside, then launch

This random walk is pulled towards a target. Each step draws its noise from a key and the number of the step.

```@example devices
using ReactiveKernels, ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice

@kernel pulled(q::Vector{Float64}, target::Vector{Float64}, key::Int64, step::Int64, h::Float64) = begin
    noise = random_normals(random_fold(key, step), 0, length(q))
    q_new = q .+ h .* (target .- q) .+ sqrt(2h) .* noise
    energy = sum(abs2, q_new .- target) / 2
end

V = Vector{Float64}
walk = Procedure(:walk;
    inputs = [:q => V, :energy => Float64, :target => V, :key => Int, :h => Float64, :steps => Int],
    outputs = (:q, :energy),
    body = [Repeat(:steps, [
        Call((:q, :energy), KernelCallee(pulled; want = (:q_new, :energy)), (:q, :target, :key, :k, :h))]; index = :k)])
```

`storage_needed` runs the method once and measures how many entries one item takes. `prepare_device` sets that aside for every item, here four. `launch!` runs them all.

```@example devices
items, target = 4, [1.0, -1.0]
qs, energies, keys = zeros(2, items), zeros(items), [11, 12, 13, 14]
storage = storage_needed(walk, qs[:, 1], 0.0, target, 11, 0.1, 5)
many = prepare_device(walk, items; storage)
failures = zeros(Int, items)
results = (zeros(2, items), zeros(items))
launch!(many, failures, results, (qs, energies, Shared(target), keys, 0.1, [5, 1, 0, 9]))
@assert all(iszero, failures)
@assert results[1][:, 1] ≈ interpret(walk, qs[:, 1], 0.0, target, 11, 0.1, 5).q
results[1]
```

- An array's last axis indexes items. Here each column holds a position and each item has its own step count.
- All items share plain numbers and arrays marked `Shared`, even inside tuples. An item copies a shared array only if a branch or loop reassigns its name or a step writes to it.
- Pass tuples as tuples of arrays, preserving any field names.

`failures` records 0 for success, a position in `error_sites(walk)` for a failure the method states, or a negative number for a failed array operation. Running out of storage gives -1 or the call's position in `error_sites` if it has one.

On a graphics card, an exception ends only that item with -9. CUDA also prints the error. This can happen when `x[r]` is out of range, even if storage ran out first. Use results only for items with 0. Which functions throw depends on the device. For example, `sqrt(-1.0)` throws on an NVIDIA card and gives `NaN` on `CPU()` with KernelAbstractions 0.10. Without a backend, an uncaught error ends `launch!` unless the item already failed.

## Arrays inside a kernel

Kernels use item storage for comprehensions, broadcasts, `vcat`, `hcat`, `[a b; c d]`, `zeros(n)`, `stack(f(x) for x in xs)`, matrix and vector products, `sort`, `sortperm` and, with Statistics loaded, `median` and `quantile`. Sorts release temporary storage immediately. Comprehensions and `stack` can release it after each entry, except for arrays retained by records and the first entry that determines the size of a `stack`.

Array failure codes include -2 for an out-of-range index or probability, -3 for incompatible shapes, -4 for a median or quantile of empty data and -8 for a quantile with a NaN entry.

On the CPU without a backend, `rows::Vector{@NamedTuple{a::Float64, b::Vector{Float64}}}` can use item storage. Records can share a vector. Remeasure with `storage_needed` on the largest input. Besides the arrays themselves, each array field per record takes one `Int` for its position and one per dimension. Empty arrays and Boolean masks in records may allocate Julia arrays to preserve identity and conversions.

On the CPU without a backend, a kernel's `catch` can handle an out-of-range index in the item's storage. Even when a helper makes the access, the handler gets a `BoundsError` with the array and the indices. Execution continues from the handler. Throwing can allocate.

## Code that compares arrays

A method copies each ordinary input. Code that it calls can still ask whether two arrays are one (`a === b`) or share memory (`Base.mightalias(a, b)`): it gets Julia's answer, or the call fails before its first step.

- One array given for two inputs stays one array, unless a step writes to it or a branch or loop reassigns its name.
- Two `Shared` inputs are compared as they are. One given as `Shared` and once more as an ordinary input is refused.
- A call is refused if the code would get another answer: for an ordinary input that the code also captures, names as a global or has in its data, for a list with one array twice, and for the array that a `DeviceGradient` differentiates. Two arrays in the same memory, as an array and its `reshape`, are refused only if the code asks about memory.
- Code that captures or names an array and also gets it as `Shared` compares the two on Julia's own arrays. So the method allocates, and a graphics card refuses it.
- A `Shared` input that a branch or loop can give another name is copied for each slot, if the code could compare the two.
- A `cut_at` method keeps each array that it assigns in a place of its own between its calls. If code compares two such arrays, as after `y = x`, and they are one array when a slot stops for a call, that slot fails. Use `Copy`, or do not cut the method.
- To avoid a refusal, pass a separate `copy`, pass both constants as `Shared`, or let the code get the array only as an argument.
- Code that compares no arrays takes any of these. Its source and that of your functions which it calls are searched for `===`, `!==`, `objectid`, `IdDict`, `mightalias`, `dataids` and `pointer`, in every branch. A question inside a Julia function that gets the arrays is not seen.
- Two empty arrays can count as one. So can an array and what a step makes of it with `vec(reshape(a, :, 1))`.

## How much storage

An item needs room for what one pass of a loop makes and for what later passes read, not for all passes. That holds for the loops of a method and for a `for` or `while` in the code of a kernel. So measure with a few passes, at least two, and run any number of them. A loop in a kernel keeps everything where its code does not show what is read later: with a list or a `Ref` of arrays, with a name that only some passes give a value and a later one reads, or with a `try` or a function that has a name, as `f = v -> v / i`, in the same statement as the loop. So does a loop inside of a `@traceable` function, until the function returns. Then measure with the most passes. A function that the loop calls must not put its arrays into a global variable for a later pass: the code of the loop does not show that.

`storage_needed` measures one run, so it sees only the branches that run takes. `storage_bound` takes the same arguments and works from the steps: it covers every branch of the method and any number of passes, for arrays of these sizes and with these integers.

```@example devices
@assert last.(storage_bound(walk, qs[:, 1], 0.0, target, 11, 0.1, 1)) >= last.(storage)
storage_bound(walk, qs[:, 1], 0.0, target, 11, 0.1, 1)
```

Each function that the method calls is tried with several sets of numbers. If what it takes changes with them, `storage_bound` refuses the method and names the step. So it does if results or storage depend on two arguments being one array on one path only. Then measure with the inputs that need most. A branch inside such a function can escape these tries, so write one that needs more storage as a step of the method, with `If`. An item that finds no storage always reports it.

## State that stays between launches

A sampler launches the same method again and again on its own state. Name that state in `keep`, with an example for one item, and it stays in the items' storage.

```@example devices
keep = (; q = zeros(2), energy = 0.0)
arguments = (qs[:, 1], 0.0, target, 11, 0.1, 5)
staying = prepare_device(walk, items; keep, storage = storage_needed(walk, arguments...; keep))
keep!(staying, :q, qs)
keep!(staying, :energy, 0.0)
state = staying.kept
for launch in 1:3
    launch!(staying, failures, (state.q, state.energy), (state.q, state.energy, Shared(target), keys .+ 100launch, 0.1, 5))
end
@assert all(iszero, failures)
kept(staying, :q)
```

`staying.kept.q` stands for the value among the inputs and the results. As an input it is read where it is. As a result it is written only if the method changed it, so a state that no step touches costs nothing. `keep!` sets a value for all items and `kept` reads it. After a failure, the kept values that an item was to return mean nothing.

## On a GPU, or on a backend you name

Load KernelAbstractions and the device package. For CUDA, pass `to = CuArray` to `storage_needed`, `storage_bound` and `prepare_device`, and give `launch!` device arrays. Without `to`, the storage can be too small.

With ordinary arrays, `launch!(CPU(), many, failures, results, inputs)` runs Julia on KernelAbstractions 0.9. On 0.10 it compiles an OpenCL kernel and runs it on the CPU with PoCL. Check GPU support separately.

If a method replaces slices in a loop, prepare `update_in_place(procedure)`: for 40,000 chains on an RTX 5060 Ti, a NUTS subtree of up to 32 leaves then took 10 ms instead of 35 ms.

## Gradients inside the method

A kernel of the method can call an [`ad_value_and_gradient_kernel`](derivative-kernels.md) with the backend `AutoEnzyme()`, as in ordinary Julia. Enzyme then takes the gradient inside the kernel, for every item in its own storage, which `prepare_device` sets aside. The call can stand in a loop or a plate, and inputs that are not active can differ between the items or be `Shared`.

```@example devices
using DifferentiationInterface
import Enzyme

@kernel posterior(position::Vector{Float64}, control::Vector{Float64}, data::Vector{Float64}) = begin
    logdensity = -sum(abs2, position .* exp.(control) .- data) / 2
end
const slope = ad_value_and_gradient_kernel(posterior, AutoEnzyme(); active=:position, want=:logdensity)
@kernel ascent(position::Vector{Float64}, control::Vector{Float64}, data::Vector{Float64}) = begin
    logdensity, gradient = slope(position, control, data)
    next = position .+ 0.1 .* gradient
end

climb = Procedure(:climb; inputs=[:q => Vector{Float64}, :control => Vector{Float64}, :data => Vector{Float64}],
    outputs=(:q, :logdensity), body=[Call((:q, :logdensity), KernelCallee(ascent; want=(:next, :logdensity)), (:q, :control, :data))])
positions, controls = [1.0 2.0 3.0; 4.0 5.0 6.0], [0.0 0.1 0.2; 0.3 0.2 0.1]
climbing = prepare_device(climb, 3; storage=storage_needed(climb, positions[:, 1], controls[:, 1], target))
climbed = (zeros(2, 3), zeros(3))
launch!(climbing, zeros(Int, 3), climbed, (positions, controls, Shared(target)))
climbed
```

An open call takes such a gradient kernel from `externals` as it is, `externals = (; slope)`. Every other derivative runs as ordinary Julia, which allocates, and a device refuses the method: a pushforward, Jacobian or pullback kernel, a gradient that a function calls, one with another backend or a mode of its own, and one of a kernel that takes a derivative itself or has a `plate_partition`. So does one that gets an array of the method inside another value, such as `Problem(data)`. Pass the array itself, or a tuple or named tuple of arrays.

`DeviceGradient(density, data...)` supplies the value and gradient of a function or kernel to an open call. All items share the arrays in `data`. In `slope(q, step, control)`, Enzyme differentiates only `q`. Other arguments (numbers, arrays and plain or named tuples) can vary by item or be shared, as with `Shared(array)`. A density that writes to them is refused.

Elementwise expressions are computed where they are read. Saving intermediate arrays for the reverse pass can be expensive. For 10,000 chains on an RTX 5060 Ti, a gradient with a product of a 2×3 matrix took 1.1 ms, and one without it 0.03 ms.

On the PoCL CPU, `launch!(CPU(), …)` matched ordinary `DeviceGradient` values and gradients through `exp.(control)`, `sin(q[1])`, `exp(q[1])`, a matrix product and joined branches over bound data in a plate.

Both package load orders passed on patched Julia 1.10.12-kb32 with KernelAbstractions 0.10.10, GPUCompiler 2.33.3 and [Enzyme `dogfood` at `91706e56`](https://github.com/nsiccha/Enzyme.jl/blob/91706e56ceb72961391eb76c8c5816cfba0b1c19/deps/dogfood-libenzyme/README.md#consumer-setup), its EnzymeCore and matching libEnzyme.

On Julia 1.10.12-kb30, loading Enzyme first failed at `GPUCompiler.runtime_module`. With KernelAbstractions first, registered Enzyme 0.13.242 rejected the product during storage measurement and the other four during OpenCL compilation.

When an OpenCL derivative saves values, Enzyme `dogfood` reserves 16 KiB by default per differentiated call on each work-item's stack. If they do not fit, the call fails. Increasing Enzyme's `opencl_tape_bytes` preference can reduce the number of work-items allowed per group.

## Gradients between the kernels

A gradient can also be made for all items at once, by a function that takes and fills arrays: `prepare_device(cut_at(procedure, :slope), items, supply, inputs...)` measures one run with `supply`, and `launch!` then takes a function that fills the gradients of every waiting item. Of the arrays, only the positions and the gradients leave the items' storage. All items stop and start again for each gradient, so use it when the gradient cannot be taken inside. For 40,000 chains with 10 parameters and a simple density on an RTX 5060 Ti, an HMC transition of up to 20 steps took 4 ms this way.

The [reference page](procedures-api.md) lists every function.
