# Methods whose code compares arrays

A prepared [method](procedures.md) copies each ordinary array input. A function or kernel that it calls can still ask whether two arrays are the same one (`a === b`) or share memory (`Base.mightalias(a, b)`). It gets the answer that it would get in Julia, or the call fails.

## One array for two inputs

This function counts the pairs of entries within one array, or between two.

```@example comparing
using ReactiveKernels, ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice

pairs(x, y) = x === y ? length(x) * (length(x) - 1) / 2 : 1.0 * length(x) * length(y)

V = Vector{Float64}
counted = prepare_nonallocating(Procedure(:counted;
    inputs = [:x => V, :y => V], outputs = :n, types = (; n = Float64),
    body = [Call(:n, FunctionCallee(:pairs, pairs), (:x, :y))]))

x = [0.5, 1.0, 1.5, 2.0]
@assert counted(x, x) == pairs(x, x) == 6
@assert counted(x, copy(x)) == pairs(x, copy(x)) == 16
```

One array given for two inputs stays one array, unless a step writes to it or a branch or loop reassigns its name. Two inputs marked `Shared` are compared as they are.

## Calls that fail

If the code could get another answer than in Julia, the call fails with an error before its first step. That happens for

- an ordinary input that the code also captures, names as a global or has in its data
- one array given once as `Shared` and once as an ordinary input
- a list that holds one array twice, or an array that is also an input of its own
- the array that a [`DeviceGradient`](procedures-devices.md) differentiates, if the density also gets it as a constant
- two arrays in the same memory, such as an array and its `reshape`, but only if the code asks about memory.

Pass a separate `copy`. For two constants that are no lists, `Shared` for both works as well. An array that the code captures can also become an argument.

Code that compares no arrays takes all of these calls. Of code that does, the method knows that it compares arrays, but not which ones. So such a call also fails if the code only compares two others.

## What takes more memory

- If code captures or names an array and also gets it as `Shared`, the method runs on Julia's own arrays. It then allocates, and a graphics card refuses it.
- A `Shared` input is copied for each item if a branch or loop can give it another name and the code could compare the two.

## Cut methods

A method cut with [`cut_at`](procedure-drivers.md) keeps each array that it assigns in a place of its own between two calls. After a step such as `y = x`, one array has two names. If it still has both when an item stops for a call, and the code compares the two, that item fails. Assign a `Copy` instead, or do not cut the method.

## What the search finds

The source of the code, and of your functions that it calls, is searched for `===`, `!==`, `objectid`, `IdDict`, `mightalias`, `dataids` and `pointer`, in every branch. A question inside one of Julia's own functions that gets the arrays is not found.

Two empty arrays can count as one. So can an array and the result of `vec(reshape(a, :, 1))` in a step.
