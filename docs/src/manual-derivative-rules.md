# Derivative graphs

Use a derivative graph to define an owned primitive's value and derivatives together. ReactiveKernels selects the relevant graph outputs and generates backend adapters from that mathematical authority.

## Scalar partials

This graph offers a value-only recipe and a joint value-and-partial recipe. A value query can use `sin`; a query that needs both results can use `sincos`. The joint recipe is a second producer of `y`, so it is declared with `@recipe`: a plain second assignment would read as Julia's rebinding and is refused.

```@example rules
using ReactiveKernels

@kernel sine_graph(x::Float64) = begin
    y::Float64 = sin(x)
    @recipe (y, dy::Float64) = sincos(x)
    return y, dy
end

sine = scalar_derivative_rule(sine_graph; primal=:y, partials=(x=:dy,))
x = 0.4
(; value=sine(x), reference=sin(x))
```

The rule owns a callable. It does not attach a method to somebody else's primitive or replace a foreign backend rule. `gradient_kernel` takes the derivative from the rule and does not read the function in it. So a function that it refuses, for a `while` loop, a `try` or a call of C, can stay as it is inside a rule, unless it may write into an array it is given. A call of C that gets the array counts as such a write, also if it only reads. An active-input selection determines which partials the adapter needs.

A rule's graph may call a prepared kernel, for instance as its primal: `y = child(x)`. That kernel may hold bound values natively. `jax_source` and `cpp_source` translate the call when the kernel has none, and refuse bound values as they do in any kernel.

For a value alone, `wgsl_source` and `prepare_device` translate the rule's primal like any other kernel.

## Rules in a DeviceGradient

On CPU, `DeviceGradient` of a kernel or function uses the graph's derivative, even for an array built by comprehension. Use `prepare_nonallocating` or [`launch!` without a backend](procedures-devices.md). Compiled launches refuse these gradients because Enzyme can silently differentiate the formula. Preparation searches the density, user functions and their captures, constants and data, including containers and `Ref`s. Name the rule up front. Inserting one later can bypass the check.

Declare numeric inputs to keep scalar rules in the method's storage. Otherwise preparation checks inferred types. An array argument needs in-place derivative accumulation, so the density allocates Julia arrays per call. Unknown types count as possible arrays.

**Writes.** On this path, if the density or rule calls a user function or holds one in its data, calls copy inputs and bound data. A changed size or value raises an error, even if the call throws. This check misses restored or unchanged values, writes to local, captured or global arrays, and writes by constructors or callable objects. It excludes plain calls outside `DeviceGradient` and calls on bound data alone, which run on the originals at preparation.

**Sharing.** The copies preserve views and reshapes as they reach the density. Partial overlap from `unsafe_wrap` or sharing with a capture or global can be rejected. Pass arrays only as arguments.

- Repeated arrays stay shared in bound data, `DeviceGradient` data and read-only `Shared` inputs.
- The method copies ordinary inputs separately. If two that can reach the gradient share memory, or one shares it with an array that the density holds or names, the call fails before its first step. If a step reshapes an array and the density gets both, it fails at the gradient. Pass constants as `Shared`, or a separate `copy`. The differentiated input always needs separate memory.
- The check counts every branch and every array passed to a call, so it can refuse too much. If a step reads a `Shared` array on the way to the differentiated argument and the density also holds it, pass the step a separate `copy`.
- The check uses the arrays that captures, globals and `Ref`s hold at preparation. Prepare again after replacing one.

## Vector directions

A general derivative graph names forward directions, the output tangent, the output covector and input cotangents. Fixed data is marked with `nothing` in both derivative mappings.

```@example rules
struct Geometry
    scale::Float64
end

@kernel scaled_graph(x::Float64, geometry::Geometry,
                     x_dot::Float64, y_bar::Float64) = begin
    y::Float64 = x * geometry.scale
    y_dot::Float64 = x_dot * geometry.scale
    x_bar::Float64 = y_bar * geometry.scale
    return y, y_dot, x_bar
end

scaled = derivative_rule(scaled_graph; primal=:y,
    directions=(x=:x_dot, geometry=nothing), tangent=:y_dot,
    covector=:y_bar, cotangents=(x=:x_bar, geometry=nothing))
geometry = Geometry(3.0)
forward = forward_cut(scaled, 2.0, geometry, 1.0)
reverse = reverse_cut(scaled, Val(1), 2.0, geometry, 1.0)
@assert forward == (6.0, 3.0)
@assert reverse == (3.0,)
(; forward, reverse)
```

The reverse mask uses original input positions. A bit for a data-only input is invalid. Data remains available to the primal and any derivative that reads it, but has no authored derivative port. A C++ gradient entry returns status 1 where Enzyme does not see that the array passed as data is constant, which can happen for one the program computes itself (`ones(length(q))`); pass it to the program as an input. A rule with a scalar result computes every cotangent it has, so the entry also returns the error of one that the gradient does not need.

Under Enzyme reverse mode, the adapter keeps what the reverse branch reads between the two passes. It reads an input in place when Enzyme proves that nothing writes it before the reverse pass and the result cannot expose it: the result is a plain-bits value such as a number, or an array of numbers whose memory does not overlap the input's. Otherwise it copies the input once per call. Enzyme proves this for an array passed directly, unless the caller writes, after the call, to memory Enzyme cannot show is apart from it, such as an output array it also received. For arrays held inside a value such as a struct, tuple or view, Enzyme dogfood with the `overwritten_reachable_data` repair is required (`Enzyme.has_dogfood_repair(:overwritten_reachable_data)`). Without that repair, such arrays are copied on every reverse call, so the cost grows with their length.

A prepared program writes after the rule's call: a plate stores each result in its cells, and a prepared pullback keeps the port's value. Two further dogfood repairs let Enzyme show that those writes miss the input. With `unexposed_storage_barriers`, a plate reads the input in place on Julia 1.10. With `later_store_targets`, a prepared pullback reads it in place on Julia 1.10, 1.12 and 1.13, also when the input holds a `Dict`. A plate on Julia 1.12 and 1.13 still copies the input on each call. `benchmark/repro_prepared_rule_overwritten.jl` prints the bytes per call for each case.

`jax_source` generates `custom_jvp` adapters for scalar rules from these same
activity-selected graph cuts. Joint value/partials recipes are shared across
calls and activity patterns. General rules generate their forward and staged
reverse adapters from the authored branches too. Host data preparation uses
the primal cut. See
[JAX runtime and derivatives](jax-runtime.md).

`cpp_source` emits the primal and registers generated augmented-forward and
reverse functions with static Enzyme. Scalar rules retain their joint cut's
partials; general rules retain the residuals of their staged reverse cut.
The augmented forward returns them to Enzyme as its tape. A rule whose
reverse reads no residual has no tape. One that reads only `Float64` or
`Float32` scalars returns them by value: a single scalar as itself, several
as a struct with one field per scalar. Enzyme keeps a value tape without an
allocation of the rule's own. Other residuals use one heap block per call,
which the reverse frees. Arrays allocated during the call are copied into
that block: later code can mutate or release them. The portable runtime
retains a pointer and extents for immutable caller arrays instead, whose
lifetime includes the entry's reverse pass. This applies to views into caller
storage too; views into call-owned allocations are copied. The exception
runtime copies every retained array. The reverse accumulates into the active
input shadows. A scalar result that only decides a branch has no cotangent, and
the reverse then adds nothing.
A struct tape needs static libEnzyme `d446e665` (the native `dogfood` line) or
later; earlier builds stop `opt` on it (Enzyme snag
`static-c-custom-1a9b45fd`). In a [gradient entry](cpp-gradient.md) that also
allocates an array, a struct tape that the C ABI returns through memory needs
libEnzyme `105f4496` or later. On x86-64 that is a tape of more than 16 bytes,
such as three `Float64` partials; on wasm32 it is every struct tape. Earlier
builds can stop with `Mismatched activity` where the entry stores its
workspace.
Both C++ runtimes support a `Float64` or `Float32` scalar result or a vector
of `Float64`, `Float32`, `ComplexF64` or `ComplexF32`, numerical scalar inputs,
and vectors of those element types or `Int64`/`Int32`. The portable runtime
also accepts matrices as inputs and residuals. A complex cotangent is
`∂L/∂re + i ∂L/∂im`, the layout of a complex shadow; the graph returns a real
input's cotangent as a real vector. A vector result is computed by a
registered stage function into a block, then copied by a registered emit
function into storage the caller allocates, where Enzyme sees the allocation
and makes the result's shadow (Enzyme drops a `free` of memory it did not see
allocated). The emit's reverse moves the result's cotangent into the stage's
tape, and the stage's reverse adds the cotangents to the inputs. Vector-result
stages release their own temporary arrays after copying the result and retained
residuals. The caller owns the published result; reverse owns the retained tape.
These rules select their staged graph cut from the active input shadows, so inactive
inputs require no cotangent computation or residuals used only by it. Scalar-result
rules still run their full differentiable cut. All
operations in the selected cuts must have a C++ translation. Rules without a
reverse branch are refused. Forward AD uses ordinary differentiation of the
primal; it has no generated registration yet.

With an explicit LLVM `opt` pipeline, run `preserve-nvvm,enzyme,preserve-nvvm-end`
to consume the registrations and keep the registered functions internal. Without Enzyme, the emitted function runs its primal.
See [C++ source](cpp.md) for compilation dependencies and the portable ABI.

For adapter and stage APIs, see the [core reference](api.md). The [bound-regression example](bound-regression.md) illustrates the same graph-selection principle for primal outputs.
