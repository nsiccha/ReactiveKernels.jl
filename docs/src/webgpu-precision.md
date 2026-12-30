# WebGPU: digits of a shader

[WebGPU shaders](webgpu.md) compute with 32-bit numbers, which have about seven digits. Most kernels keep nearly all of them. A few steps lose many at once, and the curve on the page is then wrong without any failure. This page shows how to find such a step, and two ways to repair it.

## Which step loses digits

This curve divides by `ka - ke`. Where the two rates nearly meet, few correct digits remain:

```@example precision
using ReactiveKernels, ReactiveKernelsWGSL

@kernel concentration(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    curve = ka / (v * (ka - ke)) .* (exp.(-ke .* times) .- exp.(-ka .* times))
    top = maximum(curve)
end

times = collect(range(0.0, 48.0; length = 97))
report = wgsl_precision(concentration, [(1.0, ke, 10.0, times) for ke in (0.1, 0.9, 0.9999)];
                        want = (:curve, :top))
```

Give `wgsl_precision` the inputs of one item, or a vector of several, as extreme as they will be. It runs the statements of the shader with 32-bit numbers, and beside each one with 64. It needs no browser and no graphics card.

A step is named when it multiplies the error of the numbers it works on. Here the two rates are right to 6e-8, and `ka - ke` is not. A kernel's test can use the numbers of the report:

```@example precision
worst = maximum(r -> r.relative, report.results)
@assert 1e-4 < worst < 1e-2
```

On Julia 1.14.0-rc2, use ReactiveKernels 0.2.478 or later with
ReactiveKernelsWGSL 0.1.10 to see which value a step computes.
For example, the report names `curve` beside `ka - ke`. With older
versions of ReactiveKernels the name can be missing, and a difference
such as `total - fast` can expand into the arithmetic behind each value.
For each `r` in `report.results`, use `r.name`, `r.relative_at.item` and
`r.relative` to find the affected output, the worst item and its error.

- **An item that fails only in 32 bits** has no result, and counts as an error of `Inf`. `report.failures` says where its way parts from that of 64 bits.
- **The estimate is close, not exact.** On six kernels, it was within a factor of 1.7 of the errors measured in Chrome on its software device, for errors above 3e-7.
- **It follows the code as it is written.** A driver may do better: the two measured here (Chrome's software device and an NVIDIA card) cancel the constant in `(400.0 + x) - 400.0` themselves.

## Rewrite the formula

A formula without the difference costs nothing. This is the same curve:

```@example precision
phi(x) = x == 0 ? one(x) : -expm1(-x) / x

@kernel steady(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    curve = [ka / v * t * exp(-min(ka, ke) * t) * phi(abs(ka - ke) * t) for t in times]
end

rewritten = wgsl_precision(steady, [(1.0, ke, 10.0, times) for ke in (0.1, 0.9, 0.9999, 1.0)])
@assert all(r -> r.relative < 1e-5, rewritten.results)
rewritten
```

`ka - ke` still loses digits there, but `phi` is nearly 1 for such a small number, and the curve does not show it.

## Compute with more digits

Where a formula has to stay as it is, `pairs = true` makes every number of the shader the sum of two 32-bit numbers. That gives about 14 digits for numbers between 1e-24 and 1e38, and fewer below:

```@example precision
precise = wgsl_source(concentration, 1.0, 0.1, 10.0, times;
                      want = (:curve, :top), shared = (:v, :times), pairs = true)
wgsl_precision(concentration, [(1.0, ke, 10.0, times) for ke in (0.1, 0.9, 0.9999)];
               want = (:curve, :top), pairs = true)
```

- **The page calls the module as before.** Inputs bring their 64 bits as a `Float64Array` or an ordinary array. A `Float32Array` has only seven digits to give. Results have 32 bits, as before, and whole numbers too.
- **The functions keep up:** `exp`, `log`, `sin`, `x^y` and the others were right to 13 digits in tests on both devices below. Fewer remain near a zero of a function, such as `sin(x)` near π or `log(x)` near 1, for the sine of a large angle, and for a small remainder of a large number. The sine of an angle beyond 1e13 can be NaN. The sign of a zero can be lost.
- **`Float32` stays `Float32`.** Give a kernel's input that type where seven digits are enough, and its arithmetic takes one number.
- **Random draws** have all the digits of Julia's draws for the same key.

**It costs time.** The model with two compartments in the first guide, for 4,000 subjects, took 18 ms in place of 10 ms on an NVIDIA RTX 5060 Ti with every result read back, and 11 ms in place of 4 ms with the maximum of each curve alone. Its largest relative error went from 8e-6 to 6e-8, which is the rounding of the results. A reader's first `prepare` took 2 s in place of 0.1 s, as the driver has more to compile. Later ones took less than 0.1 s, because it keeps what it has compiled.

**It depends on the driver.** A pair needs the exact rounding error of each sum, and a compiler may simplify that to 0. The shader hides these steps from it. This was tested in Chrome on Linux only, on its software device and on the NVIDIA card: not on a Mac, an iPhone, Windows or Android, nor on cards of AMD and Intel. Where a driver simplifies the steps all the same, the results are about as good as without pairs.

## Which one to choose

1. Run `wgsl_precision` with the most extreme inputs that the page allows.
2. If a step is named and the formula can do without it, rewrite the formula.
3. If not, set `pairs = true` and run `wgsl_precision` with it.
4. If the page then is too slow, compute in 64 bits with [WebAssembly](cpp-bindings.md).
