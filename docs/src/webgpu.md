# WebGPU shaders

`wgsl_source` turns a Julia kernel into a WebGPU compute shader in WGSL and the JavaScript that runs it. The shader takes arrays and returns arrays, like a CUDA kernel. A browser can simulate many subjects, draws or settings at once on the viewer's graphics card.

WebGPU uses 32-bit numbers. For 64 bits in a browser, or for a few items, use [WebAssembly](cpp-bindings.md). On your own GPU, [JAX](jax.md) and the [device form](procedures.md) support 64 bits.
To export a gradient from `ReactiveKernelsDerivatives`, use `wgsl_source(gradient_kernel(density; active = :q), q, data)`.

## A kernel

One compartment with absorption, read at several times:

```@example webgpu
using ReactiveKernels, ReactiveKernelsWGSL

@kernel concentration(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    curve = ka / (v * (ka - ke)) .* (exp.(-ke .* times) .- exp.(-ka .* times))
    top = maximum(curve)
end

times = collect(0.0:0.5:24.0)
source = wgsl_source(concentration, 1.0, 0.1, 10.0, times;
                     want = (:curve, :top), shared = (:v, :times))
write(joinpath(mktempdir(), "concentration.mjs"), string(source))
println(first(split(source.shader, "@group")))
```

Give one subject's inputs at the largest sizes you expect. They set the types
and memory per subject. Their values stay out of the shader.

`shared` names inputs common to all subjects. Volume `v` can still change
between runs. Pass changing values as inputs because a shader cannot read
Julia globals after export. `wgsl_source` refuses reads of nonconstant globals.

A method in the [structured form](procedures.md) goes in the same way: `wgsl_source(procedure, inputs...)`.

## In the browser

`string(source)` is a JavaScript module with one function, `prepare`. A page uses it like this:

```@example webgpu
print(read(joinpath(pkgdir(ReactiveKernels), "..", "..", "docs", "src", "assets", "webgpu-curves.mjs"), String))
```

It returns `curve`, `top` and `failures`. `ka` and `ke` hold one number per item. An array input holds the items one after the other, each in Julia's column order, and the results come back in the same way: `curve` has 49 numbers for the first subject, then 49 for the second. A record is an object, `{ rates: { ka, ke } }`, and a tuple is a JavaScript array. A vector of records is an object too, with one array for each field: `Vector{@NamedTuple{time::Float64, dose::Float64}}` is `{ doses: { time, dose } }`. A shared input that is a single number is a plain number. Typed arrays (`Float32Array`, `Int32Array`) are used as they are.

- **Other sizes than in the example:** the length of a vector input is read off the data. Give the others in `sizes`: `sizes: { curve: [25] }` when there are 25 times. When any input has another size, also a shared one, `sizes` must name every result that is an array.
- **Many items:** what does not fit into one buffer of the device runs in several parts. Request a device with larger `requiredLimits` to run more at once.
- **Failures:** `failures` holds 0 for each item that succeeded. An error that Julia would throw, such as `log(-1.0)`, a position outside an array or a division of whole numbers by 0, gives another number, and the other items go on. -1 means that the item needed more memory than the example.
- **Errors of the whole run:** `run` throws when an input is missing or has the wrong length, and when the device refuses the memory.

`prepare` compiles the shader. That took 0.1 seconds for a shader of 500 lines and 0.3 seconds for one of 1,800, on an NVIDIA RTX 5060 Ti. Call it when the page opens, not when the reader first asks for a result.

### A page with sliders

A page that runs the same shader again sends only what has changed, and reads back only what it shows:

```@example webgpu
print(read(joinpath(pkgdir(ReactiveKernels), "..", "..", "docs", "src", "assets", "webgpu-slider.mjs"), String))
```

- **`keep`** names the inputs that stay on the device. A run takes from there what it is not given. `runner.keep({ times })` replaces one of them, and an input given to `run` counts for that run only.
- **`results`** names the results to read back. `failures` always comes. Reading is often the longest part of a run.
- **`signal`** stops a run that a newer one replaces. It ends with an `AbortError` before its next portion.
- **Portions:** a browser may stop a shader that computes for seconds, and the display stands still meanwhile. So a run measures how long its first items take and hands the rest over in portions of about 50 milliseconds. `milliseconds: 16` makes them shorter. The first portions can take longer, and so can one whose items cost much more than those before them or in the last run. One item is never split, and a graphics card computes many at once: where one item alone takes more than half of `milliseconds`, a portion can take up to twice as long as that item.
- **Memory:** the runner keeps its buffers for the next run. `await runner.release()` gives them back to the device, and the next run makes new ones.
- **A lost device:** a browser can take the device away, for example when a laptop sleeps. `run` then throws an error with the name `DeviceLostError`. Request an adapter and a device again, and call `prepare` and `keep` as at the start.

Several calls of `run` at once are safe: they take turns.

[One shader after another](webgpu-chained.md) shows how a second shader reads what the first one computed without a way through JavaScript. [Populations, lists and records](webgpu-populations.md) shows items that draw random numbers for a whole population, inputs of different lengths, and arrays of records.

## Numbers have 32 bits

WGSL has no 64-bit numbers, so `Float64` and `Int` are computed with 32 bits. Constants that 32 bits cannot hold are refused.

- **One operation** has a relative error of about 1e-7. So have `sin`, `cos`, `tan`, `atan`, `log`, `expm1`, `log1p` and what is made of them: ReactiveKernels prints its own, because WGSL's may be off by 1e-4. `exp(x)` and `x^y` are WGSL's, and lose more the larger the exponent is: about 1e-5 at `exp(80.0)`.
- **Sums and powers add these errors up.** `1.0001^10000` is off by 2e-4, because 32 bits hold 1.0001 to seven digits only.
- **A loop that stops at a tolerance** must not ask for more than that: with `1e-10` it runs to its last pass.
- **Whole numbers** go up to 2,147,483,647. Beyond that they wrap around, and `failures` does not tell. A `Float64` that is too large for an `Int` does fail, as `trunc(Int, 1e30)` does in Julia.
- **Infinities and NaN** are kept by most drivers, but WGSL lets a driver ignore them.

**A difference of nearly equal numbers loses more, and rewriting it is up to the author of the kernel.** The curve above divides by `ka - ke`: where the two rates nearly meet, few correct digits remain. [Digits of a WebGPU shader](webgpu-precision.md) shows how to find such a step before a reader does, and how to compute with 14 digits instead. ReactiveKernels does not rewrite formulas. This form of the same curve has no such difference:

```@example webgpu
phi(x) = x == 0 ? one(x) : -expm1(-x) / x

@kernel steady(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    curve = [ka / v * t * exp(-min(ka, ke) * t) * phi(abs(ka - ke) * t) for t in times]
end

curve = prepare(concentration; want = :curve)(1.0, 0.1, 10.0, times)
@assert steady(1.0, 0.1, 10.0, times) ≈ curve
wgsl_source(steady, 1.0, 0.1, 10.0, times; shared = (:v, :times)) isa WGSLSource
```

With two compartments, seven doses and 481 times, a kernel in this form had a largest relative error of 8e-6 against 64 bits, also where the rates are equal. For 4,000 subjects, sending the inputs, computing and reading the results back took 8 to 10 ms on an NVIDIA RTX 5060 Ti. With the other inputs kept, a new dose took 3 ms until the area and the maximum of every curve were back. The same kernel as WebAssembly took 77 ms with four workers. [Time it on your own device](webgpu-timing.md).

## What is refused

The shader comes from Julia's compiled code for one item. `WGSLEmissionError` identifies calls that need runtime method lookup, calls to C, recursion, 8- or 16-bit integers, 64-bit keys outside draws, items that always throw, dictionaries, text and automatic differentiation.

Loops, branches, comprehensions, plates, scans, broadcasts, reductions (nested, or with `dims`) and running sums translate, also over tuples and records. So do products of matrices and vectors, `LowerTriangular` and `UpperTriangular` included, `sort`, `sortperm`, `median` and `quantile`, `stack(f(x) for x in xs)`, and a function chosen by a number, as in `(sin, cos)[k](x)`.

For a named positional call such as [`twice(x)`](webgpu-populations.md#Functions-of-your-own) with a vector and concrete argument types, `wgsl_source` can translate the method Julia selects. If dispatch still needs Julia's own array, the refusal names the function and argument types even when the example takes the other branch.

The kernel can test `x isa AbstractVector`. Testing `x isa Vector` is refused, because an item's array is none. So is storing it in `Vector{Float64}[x]`, which would copy it.

`vcat`, `hcat` and `[a b; c d]` join matrices and vectors, also one that all items share with one that an item calculates. A number beside a matrix, as in `hcat(1.0, m)`, is refused: write `fill(1.0, 1, 1)`.

Loading SparseArrays can change the Julia method that joins two dense matrices
with `vcat`. The shader still treats the arrays in its own storage as dense.
This does not add support for sparse matrix inputs.

`wgsl_source` stops at the first refusal. With the same inputs, `wgsl_refusals` lists all refused steps.

```@example webgpu
@kernel labelled(x::Vector{Float64}) = begin
    label = length(string(x[1]))
    place = Dict(k => v for (k, v) in enumerate(x))
    doubled = 2.0 .* x
    total = sum(doubled) + place[1] + label
end

wgsl_refusals(labelled, [0.3, 0.1])
```

It uses values from a Julia run to check even steps like `total` that depend
on a refused step. It checks a view together with its reader. Each `plate`
or `scan` counts as one step and reports its first unsupported operation.
