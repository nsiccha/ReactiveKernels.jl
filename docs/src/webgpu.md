# WebGPU shaders

`wgsl_source` prints a kernel as a WebGPU compute shader, so that a browser runs it on the viewer's graphics card for many subjects, draws or settings at once. You write the kernel as usual. ReactiveKernels generates the shader, in WGSL, and the JavaScript that runs it.

The word *shader* is older than this use. A WebGPU *compute shader* draws nothing: it takes arrays and returns arrays, like a CUDA kernel. It is how a web page calculates on the graphics card.

Use it to simulate many items at once in a browser. It has no gradients, and its numbers have 32 bits, or [pairs of them](#Numbers-have-32-bits). For 64 bits in a browser, or for a few items, generate [WebAssembly](cpp-bindings.md) instead. On your own machine use [JAX](jax.md) or the [device form](procedures.md), which run on a graphics card with 64 bits.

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

It returns `curve`, `top` and `failures`. `ka` and `ke` hold one number per item. An array input holds the items one after the other, each in Julia's column order, and the results come back in the same way: `curve` has 49 numbers for the first subject, then 49 for the second. A record is an object, `{ rates: { ka, ke } }`, and a tuple is a JavaScript array. A shared input that is a single number is a plain number. Typed arrays (`Float32Array`, `Int32Array`) are used as they are.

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
- **Portions:** a browser may stop a shader that computes for seconds, and the display stands still meanwhile. So a run measures how long its first items take and hands the rest over in portions of about 50 milliseconds. `milliseconds: 16` makes them shorter. The first portions can take longer, and so can one whose items cost much more than those before them. One item is never split: where one item takes longer than `milliseconds`, a portion can take up to twice as long as that item.
- **Memory:** the runner keeps its buffers for the next run. `await runner.release()` gives them back to the device, and the next run makes new ones.
- **A lost device:** a browser can take the device away, for example when a laptop sleeps. `run` then throws an error with the name `DeviceLostError`. Request an adapter and a device again, and call `prepare` and `keep` as at the start.

Several calls of `run` at once are safe: they take turns.

## Numbers have 32 bits

WGSL has no 64-bit numbers, so `Float64` and `Int` are computed with 32 bits. Constants that 32 bits cannot hold are refused.

- **One operation** has a relative error of about 1e-7. So have `sin`, `cos`, `tan`, `atan`, `log`, `expm1`, `log1p` and what is made of them: ReactiveKernels prints its own, because WGSL's may be off by 1e-4. `exp(x)` and `x^y` are WGSL's, and lose more the larger the exponent is: about 1e-5 at `exp(80.0)`.
- **Sums and powers add these errors up.** `1.0001^10000` is off by 2e-4, because 32 bits hold 1.0001 to seven digits only.
- **A loop that stops at a tolerance** must not ask for more than that: with `1e-10` it runs to its last pass.
- **Whole numbers** go up to 2,147,483,647. Beyond that they wrap around, and `failures` does not tell. A `Float64` that is too large for an `Int` does fail, as `trunc(Int, 1e30)` does in Julia.
- **Infinities and NaN** are kept by most drivers, but WGSL lets a driver ignore them.

**A difference of nearly equal numbers loses more.** The curve above divides by `ka - ke`: where the two rates nearly meet, few correct digits remain. `wgsl_precision` finds such a step before a reader sees a wrong curve. Give it the inputs of one item, or a vector of several, as extreme as they will be:

```@example webgpu
report = wgsl_precision(concentration, [(1.0, ke, 10.0, times) for ke in (0.1, 0.9, 0.9999)];
                        want = (:curve, :top))
```

It runs the statements of the shader with 32-bit numbers, and beside each one with 64. It needs no browser and no graphics card. A step is named when it multiplies the error of the numbers it works on: here the two rates are right to 6e-8, and `ka - ke` is not. `report.results` and `report.steps` hold the numbers, for example for a test: `all(r -> r.relative < 1e-5, report.results)`.

Rewriting such a formula is up to the author of the kernel. This form of the same curve has no such difference:

```@example webgpu
phi(x) = x == 0 ? one(x) : -expm1(-x) / x

@kernel steady(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    curve = [ka / v * t * exp(-min(ka, ke) * t) * phi(abs(ka - ke) * t) for t in times]
end

curve = prepare(concentration; want = :curve)(1.0, 0.1, 10.0, times)
@assert steady(1.0, 0.1, 10.0, times) ≈ curve
wgsl_precision(steady, [(1.0, ke, 10.0, times) for ke in (0.1, 0.9, 0.9999, 1.0)])
```

On six kernels, the errors that the check gives were at most 1.8 times off from those measured in Chrome on its software device, for errors above 3e-7. The check follows the code as it is written. A driver may do better: the two measured here (Chrome's software device and an NVIDIA card) cancel the constant in `(400.0 + x) - 400.0` themselves.

**More digits, for a formula that stays as it is.** With `pairs = true`, every number of the shader is the sum of two 32-bit numbers. That gives about 14 digits for numbers between 1e-24 and 1e38, and fewer below:

```@example webgpu
precise = wgsl_source(concentration, 1.0, 0.1, 10.0, times;
                      want = (:curve, :top), shared = (:v, :times), pairs = true)
wgsl_precision(concentration, [(1.0, ke, 10.0, times) for ke in (0.1, 0.9, 0.9999)];
               want = (:curve, :top), pairs = true)
```

- **The page calls the module as before.** Inputs bring their 64 bits as a `Float64Array` or an ordinary array; a `Float32Array` has only seven digits to give. Results have 32 bits, as before, and whole numbers too.
- **The functions keep up:** `exp`, `log`, `sin`, `x^y` and the others were right to 13 digits in tests on both devices below. Near a zero of the sine, and for a small remainder of a large number, the digits of the input are the limit. The sign of a zero can be lost.
- **It costs time.** The model with two compartments that is described below took 1.6 times as long on an NVIDIA RTX 5060 Ti, for 4,000 subjects. Its largest relative error went from 8e-6 to 6e-8, which is the rounding of the results. A reader's first `prepare` took 2 s in place of 0.1 s, as the driver has more to compile. Later ones took less than 0.1 s, because it keeps what it has compiled.
- **It depends on the driver.** A pair needs the exact rounding error of each sum, and a compiler may simplify that to 0. The shader hides these steps from it. This was tested in Chrome on Linux only, on its software device and on the NVIDIA card: not on a Mac, an iPhone, Windows or Android, nor on cards of AMD and Intel. Where a driver simplifies the steps all the same, the results are about as good as without pairs.

With two compartments, seven doses and 481 times, a kernel in this form had a largest relative error of 8e-6 against 64 bits, also where the rates are equal. For 4,000 subjects, sending the inputs, computing and reading the results back took 10 ms on an NVIDIA RTX 5060 Ti. With the other inputs kept, a new dose took 3 ms until the area and the maximum of every curve were back. The same kernel as WebAssembly took 110 ms on four processor cores.

## What is refused

The shader is made from the code that Julia's compiler leaves for one item, once every function in it is known. `WGSLEmissionError` names what WGSL cannot do: a call whose method Julia would look up while it runs, a function that calls C or itself, a function chosen by a number, whole numbers of 8 or 16 bits, the product of two matrices, text, and gradients. Loops, branches, comprehensions, broadcasts, reductions and the product of a matrix and a vector translate.
