# WebGPU: one shader after another

A [WebGPU shader](webgpu.md) can read what another one computed, without a way through JavaScript. This helps when the numbers are many, because moving them can take longer than computing them. Its items may be others than those of the first.

## Two shaders

The first shader has one item per subject and gives each one's curve:

```@example webgpu
using ReactiveKernels, ReactiveKernelsWGSL, Statistics

@kernel concentration(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    curve = ka / (v * (ka - ke)) .* (exp.(-ke .* times) .- exp.(-ka .* times))
end

times = collect(0.0:0.5:24.0)
folder = mktempdir()
first_source = wgsl_source(concentration, 1.0, 0.1, 10.0, times; want = :curve, shared = (:v, :times))
write(joinpath(folder, "concentration.mjs"), string(first_source))
nothing # hide
```

The second one has one item per time, and gives three percentiles across the subjects:

```@example webgpu
@kernel percentiles(curves::Matrix{Float64}, k::Int) = begin
    band = quantile(curves[k, :], [0.05, 0.5, 0.95])
end

second_source = wgsl_source(percentiles, rand(length(times), 1000), 1; shared = (:curves,))
write(joinpath(folder, "bands.mjs"), string(second_source))
nothing # hide
```

The page runs both on one device:

```@example webgpu
print(read(joinpath(pkgdir(ReactiveKernels), "..", "..", "docs", "src", "assets", "webgpu-bands.mjs"), String))
```

For 100,000 curves of 367 numbers, 147 MB, and three percentiles at every time of 1,000 draws, the two shaders took 35 ms this way on an NVIDIA RTX 5060 Ti, and 350 ms through JavaScript. The numbers were the same.

## What to know

- **`leave`** names the results that stay on the device. `run` returns each of them as an object in place of a typed array. Give it to `run` or `keep` of any module that was prepared on the same device, like an array. The other results are read back as usual, or only those in `results`.
- **The order** is that of a Julia array with the items as its last axis. `curve` has 49 numbers per subject, so it is a matrix of 49 rows with a column per subject. If the items go through the subjects of one draw, then through those of the next, the second kernel can also read an array of three axes, `(times, subjects, draws)`. Give that size in `sizes`, and those of the results if it is not the size in the example.
- **A smaller example:** the example measures the memory of one item. If each item reads one draw of `(times, subjects, draws)`, print the shader with two draws and run it with a thousand. The subjects need their full number there, because an item copies all of them. The size goes into `sizes`, together with those of all results that are arrays.
- **Shared or not:** each item may read all of it, as here with `shared = (:curves,)`. A shared input is read where it is and takes no memory per item. Without `shared`, each item gets its own part, as from an array.
- **Failures:** an item that failed left zeros, so look at the `failures` of the first run before you use the second.
- **Memory:** what a run leaves is yours. It stays the same when the first shader runs again or is released, and `curve.destroy()` gives its memory back. Do that after the last run that reads it: a run that finds it destroyed throws an error. A run that is stopped or fails leaves nothing. The second runner makes a copy on the device, so the numbers need their memory twice until `curve.destroy()`.
- **Large results:** the first run still goes in portions, and what it leaves is whole. Without `requiredLimits` a device allows 256 MB (2^28 bytes) in one buffer, and a shader can read 128 MB (2^27 bytes) of it, or 33 million numbers. Ask for `maxBufferSize` to leave more, and for `maxStorageBufferBindingSize` as well to read more in the second shader. `adapter.limits` has the most that a device can give. Where that is not enough, `run` throws an error that names the limit: run fewer items at a time.
- **A lost device** takes what was left with it. Run the first shader again on the new device.
