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

It returns `curve`, `top` and `failures`. `ka` and `ke` hold one number per item. An array input holds the items one after the other, each in Julia's column order, and the results come back in the same way: `curve` has 49 numbers for the first subject, then 49 for the second. A record is an object, `{ rates: { ka, ke } }`, and a tuple is a JavaScript array. A shared input that is a single number is a plain number. Typed arrays (`Float32Array`, `Int32Array`) are used as they are.

- **Other sizes than in the example:** the length of a vector input is read off the data. Give the others in `sizes`: `sizes: { curve: [25] }` when there are 25 times.
- **Many items:** what does not fit into one buffer of the device runs in several parts. Request a device with larger `requiredLimits` to run more at once.
- **Failures:** `failures` holds 0 for each item that succeeded. An error that Julia would throw, such as `log(-1.0)`, a position outside an array or a division of whole numbers by 0, gives another number, and the other items go on. -1 means that the item needed more memory than the example.
- **Errors of the whole run:** `run` throws when an input is missing or has the wrong length, and when the device refuses the memory.

## A population in one item

An item can simulate a whole population: draw the random effects, compute each subject's curve and give percentiles across the subjects. With one item per posterior draw, a page gets the uncertainty of those percentiles:

```@example webgpu
using Statistics

absorbed(dose, ka, ke, v, t) = dose * ka / v * t * exp(-min(ka, ke) * t) * phi(abs(ka - ke) * t)
phi(x) = x == 0 ? one(x) : -expm1(-x) / x

@kernel population(key::Int, typical::Vector{Float64}, L::Matrix{Float64},
                   dose::Float64, times::Vector{Float64}, n::Int) = begin
    effects = L * reshape(random_normals(key, 0, 3n), 3, n)
    cl = exp.(typical[1] .+ effects[1, :])
    v = exp.(typical[2] .+ effects[2, :])
    ka = exp.(typical[3] .+ effects[3, :])
    bands = stack(quantile([absorbed(dose, ka[i], cl[i] / v[i], v[i], t) for i in 1:n],
                           (0.05, 0.5, 0.95)) for t in times)
end

L = [0.3 0.0 0.0; 0.05 0.2 0.0; 0.1 0.0 0.4]
source = wgsl_source(population, 1, log.([5.0, 30.0, 1.1]), L, 100.0, times, 100;
                     want = :bands, shared = (:dose, :times, :n))
source isa WGSLSource
```

`bands` has a row for each percentile and a column for each time. Taking one time after the other keeps the memory of an item small: it holds one number per subject, not all curves.

For 1,000 draws of 100 subjects at 481 times, this took 160 ms on an NVIDIA RTX 5060 Ti, from the inputs in JavaScript to the results in JavaScript. The same kernel as WebAssembly took 490 ms with four workers. The largest relative difference between the two was 1.2e-5.

A graphics card runs thousands of items at once, so more and smaller items are faster. Two shaders one after the other took 75 ms for the same numbers: the first gives the rates of each draw's subjects, and the second takes them as a shared matrix, with one item per draw and time.

[Random draws](random.md) are those of Julia for the same key, rounded to 32 bits: `random_uniform`, `random_normal`, `random_gamma`, `random_index`, `random_bool` and the functions that draw several. A key that `random_fold` gives has 64 bits. It can be the key of a draw or of another `random_fold`, be chosen by a branch, or be kept by a loop, but it cannot be a result or an entry of an array.

## Numbers have 32 bits

WGSL has no 64-bit numbers, so `Float64` and `Int` are computed with 32 bits. Constants that 32 bits cannot hold are refused.

- **One operation** has a relative error of about 1e-7. So have `sin`, `cos`, `tan`, `atan`, `log`, `expm1`, `log1p` and what is made of them: ReactiveKernels prints its own, because WGSL's may be off by 1e-4. `exp(x)` and `x^y` are WGSL's, and lose more the larger the exponent is: about 1e-5 at `exp(80.0)`.
- **Sums and powers add these errors up.** `1.0001^10000` is off by 2e-4, because 32 bits hold 1.0001 to seven digits only.
- **A loop that stops at a tolerance** must not ask for more than that: with `1e-10` it runs to its last pass.
- **Whole numbers** go up to 2,147,483,647. Beyond that they wrap around, and `failures` does not tell. A `Float64` that is too large for an `Int` does fail, as `trunc(Int, 1e30)` does in Julia.
- **Infinities and NaN** are kept by most drivers, but WGSL lets a driver ignore them.

**A difference of nearly equal numbers loses more, and rewriting it is up to the author of the kernel.** The curve above divides by `ka - ke`: where the two rates nearly meet, few correct digits remain. ReactiveKernels does not rewrite formulas. This form of the same curve has no such difference:

```@example webgpu
@kernel steady(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    curve = [ka / v * t * exp(-min(ka, ke) * t) * phi(abs(ka - ke) * t) for t in times]
end

curve = prepare(concentration; want = :curve)(1.0, 0.1, 10.0, times)
@assert steady(1.0, 0.1, 10.0, times) ≈ curve
wgsl_source(steady, 1.0, 0.1, 10.0, times; shared = (:v, :times)) isa WGSLSource
```

With two compartments, seven doses and 481 times, a kernel in this form had a largest relative error of 8e-6 against 64 bits, also where the rates are equal. For 4,000 subjects, sending the inputs, computing and reading the results back took 14 ms on an NVIDIA RTX 5060 Ti. The same kernel as WebAssembly took 110 ms on four processor cores.

## What is refused

The shader is made from the code that Julia's compiler leaves for one item, once every function in it is known. `WGSLEmissionError` names what WGSL cannot do: a call whose method Julia would look up while it runs, a function that calls C or itself, whole numbers of 8 or 16 bits, a key of 64 bits outside a draw, an item that throws whatever its inputs are, text, and gradients.

Loops, branches, comprehensions, broadcasts and reductions translate. So do products of matrices and vectors, also with `LowerTriangular` and `UpperTriangular`, `sort`, `sortperm`, `median` and `quantile`, `stack(f(x) for x in xs)`, and a function chosen by a number where it is called at once, as in `(sin, cos)[k](x)`.
