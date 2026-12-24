# WebGPU shaders

`wgsl_source` prints a kernel as a WebGPU compute shader, so that a browser runs it on the viewer's graphics card for many subjects, draws or settings at once. You write the kernel as usual. ReactiveKernels generates the shader, in WGSL, and the JavaScript that runs it.

The word *shader* is older than this use. A WebGPU *compute shader* draws nothing: it takes arrays and returns arrays, like a CUDA kernel. It is how a web page calculates on the graphics card.

Use it to simulate many items at once in a browser. It has no gradients and only 32-bit numbers. For 64 bits in a browser, or for a few items, generate [WebAssembly](cpp-bindings.md) instead. On your own machine use [JAX](jax.md) or the [device form](procedures.md), which run on a graphics card with 64 bits.

## A kernel

One compartment with absorption, read at several times:

```@example webgpu
using ReactiveKernels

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

The arguments are the inputs of one item, here one subject. They give the types, and they measure the memory that an item needs, so take the largest sizes you will use. No number of the example becomes part of the shader. `shared` names the inputs that are the same for all items.

A method in the [structured form](procedures.md) goes in the same way: `wgsl_source(procedure, inputs...)`.

## In the browser

`string(source)` is a JavaScript module with one function, `prepare`. A page uses it like this:

```@example webgpu
print(read(joinpath(pkgdir(ReactiveKernels), "docs", "src", "assets", "webgpu-curves.mjs"), String))
```

It returns `curve`, `top` and `failures`. `ka` and `ke` hold one number per item. An array input holds the items one after the other, each in Julia's column order, and the results come back in the same way: `curve` has 49 numbers for the first subject, then 49 for the second. A record is an object, `{ rates: { ka, ke } }`, and a tuple is a JavaScript array. A vector of records is an object too, with one array for each field: `Vector{@NamedTuple{time::Float64, dose::Float64}}` is `{ doses: { time, dose } }`. A shared input that is a single number is a plain number. Typed arrays (`Float32Array`, `Int32Array`) are used as they are.

- **Other sizes than in the example:** the length of a vector input is read off the data. Give the others in `sizes`: `sizes: { curve: [25] }` when there are 25 times.
- **Many items:** what does not fit into one buffer of the device runs in several parts. Request a device with larger `requiredLimits` to run more at once.
- **Failures:** `failures` holds 0 for each item that succeeded. An error that Julia would throw, such as `log(-1.0)`, a position outside an array or a division of whole numbers by 0, gives another number, and the other items go on. -1 means that the item needed more memory than the example.
- **Errors of the whole run:** `run` throws when an input is missing or has the wrong length, and when the device refuses the memory.

`prepare` compiles the shader. That took 0.1 seconds for a shader of 500 lines and 0.3 seconds for one of 1,800, on an NVIDIA RTX 5060 Ti. Call it when the page opens, not when the reader first asks for a result.

### A page with sliders

A page that runs the same shader again sends only what has changed, and reads back only what it shows:

```@example webgpu
print(read(joinpath(pkgdir(ReactiveKernels), "docs", "src", "assets", "webgpu-slider.mjs"), String))
```

- **`keep`** names the inputs that stay on the device. A run takes from there what it is not given. `runner.keep({ times })` replaces one of them, and an input given to `run` counts for that run only.
- **`results`** names the results to read back. `failures` always comes. Reading is often the longest part of a run.
- **`signal`** stops a run that a newer one replaces. It ends with an `AbortError` before its next portion.
- **Portions:** a browser may stop a shader that computes for seconds, and the display stands still meanwhile. So a run measures how long its first items take and hands the rest over in portions of about 50 milliseconds. `milliseconds: 16` makes them shorter. The first portions can take longer, and so can one whose items cost much more than those before them or in the last run. One item is never split, and a graphics card computes many at once: where one item alone takes more than half of `milliseconds`, a portion can take up to twice as long as that item.
- **Memory:** the runner keeps its buffers for the next run. `await runner.release()` gives them back to the device, and the next run makes new ones.
- **A lost device:** a browser can take the device away, for example when a laptop sleeps. `run` then throws an error with the name `DeviceLostError`. Request an adapter and a device again, and call `prepare` and `keep` as at the start.

Several calls of `run` at once are safe: they take turns.

### One shader after another

A second shader can read what the first one computed, without a way through JavaScript. This helps when the numbers are many, because moving them can take longer than computing them. Its items may be others than those of the first. Here the first shader has one item per subject, as above, and the second one per time:

```@example webgpu
using Statistics

@kernel percentiles(curves::Matrix{Float64}, k::Int) = begin
    band = quantile(curves[k, :], [0.05, 0.5, 0.95])
end

source = wgsl_source(percentiles, rand(length(times), 1000), 1; shared = (:curves,))
write(joinpath(mktempdir(), "bands.mjs"), string(source))
print(read(joinpath(pkgdir(ReactiveKernels), "docs", "src", "assets", "webgpu-bands.mjs"), String))
```

For 100,000 curves of 367 numbers, 147 MB, and three percentiles at every time of 1,000 draws, the two shaders took 183 ms this way on an NVIDIA RTX 5060 Ti, and 396 ms through JavaScript. The numbers were the same. Handing them over took 4 ms of it, and most of the rest was the second shader's computation.

- **`leave`** names the results that stay on the device. `run` returns each of them as an object in place of a typed array. Give it to `run` or `keep` of any module that was prepared on the same device, like an array. The other results are read back as usual, or only those in `results`.
- **The order** is that of a Julia array with the items as its last axis. `curve` has 49 numbers per subject, so it is a matrix of 49 rows with a column per subject. If the items go through the subjects of one draw, then through those of the next, the second kernel can also read an array of three axes, `(times, subjects, draws)`. Give that size in `sizes`, and those of the results if it is not the size in the example.
- **Shared or not:** each item may read all of it, as here with `shared = (:curves,)`. Without `shared`, each item gets its own part, as from an array.
- **Failures:** an item that failed left zeros, so look at the `failures` of the first run before you use the second.
- **Memory:** what a run leaves is yours. It stays the same when the first shader runs again or is released, and `curve.destroy()` gives its memory back. Do that after the last run that reads it: a run that finds it destroyed throws an error. A run that is stopped or fails leaves nothing. The second runner makes a copy on the device, so the numbers need their memory twice until `curve.destroy()`.
- **Large results:** the first run still goes in portions, and what it leaves is whole. Without `requiredLimits` a device allows 256 MB (2^28 bytes) in one buffer, and a shader can read 128 MB (2^27 bytes) of it, or 33 million numbers. Ask for `maxBufferSize` to leave more, and for `maxStorageBufferBindingSize` as well to read more in the second shader. `adapter.limits` has the most that a device can give. Where that is not enough, `run` throws an error that names the limit: run fewer items at a time.
- **A lost device** takes what was left with it. Run the first shader again on the new device.

[Populations, lists and records](webgpu-populations.md) shows items that draw random numbers for a whole population, inputs of different lengths, and arrays of records.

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

The shader is made from the code that Julia's compiler leaves for one item, once every function in it is known. `WGSLEmissionError` names what WGSL cannot do: a call whose method Julia would look up while it runs, a function that calls C or itself, whole numbers of 8 or 16 bits, a key of 64 bits outside a draw, an item that throws whatever its inputs are, dictionaries, text, and gradients.

Loops, branches, comprehensions, plates, scans, broadcasts, reductions and running sums translate, also with tuples and records in an array. So do products of matrices and vectors, also with `LowerTriangular` and `UpperTriangular`, `sort`, `sortperm`, `median` and `quantile`, `stack(f(x) for x in xs)`, and a function chosen by a number where it is called at once, as in `(sin, cos)[k](x)`.

`wgsl_source` stops at the first refusal. `wgsl_refusals` takes the same inputs and lists every step of the kernel that is refused:

```@example webgpu
@kernel labelled(x::Vector{Float64}) = begin
    label = length(string(x[1]))
    place = Dict(k => v for (k, v) in enumerate(x))
    doubled = 2.0 .* x
    total = sum(doubled) + place[1] + label
end

wgsl_refusals(labelled, [0.3, 0.1])
```

It runs the kernel in Julia and tries each step with the values that it gets there. So a step is tried also when one before it is refused, as `total` is here. A step that reads a view is tried together with the step that makes it. A `plate` or a `scan` is one step, and its message names the first thing in it that a shader cannot do.
