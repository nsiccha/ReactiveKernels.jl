# WebGPU on your device

How fast is a simulation on the graphics unit of your phone or laptop? This page runs the same kernel there twice: as a [WebGPU shader](webgpu.md), and as [WebAssembly](cpp-bindings.md) on the processor. Both simulate 4,000 subjects and read each curve at 481 times.

Nothing runs before you press the button, and nothing is sent anywhere. It takes about ten seconds, more on a slow device.

```@raw html
<script setup>
import { reactive, ref } from 'vue'
import { withBase } from 'vitepress'
import { VPButton } from 'vitepress/theme'
// On the window, so that a measurement goes on when the reader leaves the page and comes back.
const { busy, found } = (globalThis.rkTiming ??= { busy: ref(false), found: reactive({}) })
async function start() {
  busy.value = true
  for (const key of Object.keys(found)) delete found[key]
  try {
    const { measure } = await import(/* @vite-ignore */ withBase('/page-files/webgpu-timing/timing.mjs'))
    await measure((news) => Object.assign(found, news))
    found.done = true
  } catch (e) {
    found.error = String(e?.message ?? e)
  }
  busy.value = false
}
const ms = (x) => x === undefined ? '–' : `${x < 100 ? x.toFixed(1) : x.toFixed(0)}\u00a0ms`
const ratio = (x) => x >= 10 ? x.toFixed(0) : x.toFixed(1)
const against = (x, y) => y >= x ? `${ratio(y / x)} times as fast as` : `${ratio(x / y)} times as slow as`
</script>
<div class="rk-timing">
<VPButton tag="button" theme="brand" :text="busy ? 'Measuring …' : found.done || found.error ? 'Measure again' : 'Measure this device'" :disabled="busy" @click="start" />
<p v-if="busy" role="status">{{ found.now ?? 'Loading' }} …</p>
<p v-if="found.missing"><strong>{{ found.missing }}</strong> The table shows WebAssembly alone.</p>
<p v-if="found.error" role="alert"><strong>The measurement stopped:</strong> {{ found.error }}</p>
<p v-if="found.done && found.shader"><strong>On this device the shader is {{ against(found.shader, found.single) }} WebAssembly with one worker<template v-if="found.cores > 1">, and {{ against(found.shader, found.all) }} with {{ found.cores }}</template>.</strong></p>
<table>
<thead><tr><th></th><th>This device</th><th>A server, measured once</th></tr></thead>
<tbody>
<tr><th>Graphics unit</th><td>{{ found.graphics ?? '–' }}</td><td>NVIDIA RTX 5060 Ti</td></tr>
<tr><th>Processor cores</th><td>{{ found.cores ?? '–' }}</td><td>4 threads of an AMD Ryzen 9 9950X</td></tr>
<tr><th>WebGPU shader</th><td>{{ ms(found.shader) }}</td><td>8.0&nbsp;ms</td></tr>
<tr><th>Its first run, with compiling</th><td>{{ ms(found.first) }}</td><td>127&nbsp;ms</td></tr>
<tr><th>WebAssembly, 1 worker</th><td>{{ ms(found.single) }}</td><td>253&nbsp;ms</td></tr>
<tr><th>WebAssembly, {{ found.cores > 1 ? `${found.cores} workers` : 'a worker per core' }}</th><td>{{ ms(found.all) }}</td><td>76.7&nbsp;ms, with 4</td></tr>
<tr><th>Julia, 4 threads</th><td>–</td><td>83.5&nbsp;ms</td></tr>
<tr><th>Largest relative difference</th><td>{{ found.difference?.toExponential(1) ?? '–' }}</td><td>8.5e-6</td></tr>
</tbody>
</table>
</div>

<style>
.vp-doc .rk-timing table { display: table; table-layout: fixed; width: 100%; }
.vp-doc .rk-timing thead th:first-child { width: 38%; }
.vp-doc .rk-timing th, .vp-doc .rk-timing td { text-align: left; overflow-wrap: break-word; }
.vp-doc .rk-timing tbody th { font-weight: 500; }
.vp-doc .rk-timing button:disabled { opacity: 0.6; cursor: default; }
@media (max-width: 480px) { .vp-doc .rk-timing th, .vp-doc .rk-timing td { padding: 6px 8px; font-size: 13px; } }
</style>
```

**The server's numbers are fixed.** They were measured once, on 24 December 2026, while the server was busy with other work. Those of the shader and of WebAssembly come from Chrome with this page's script, as medians of three starts of the browser. The Julia time is the median of 21 runs of the same kernel, without a browser. The button measures nothing on a server.

Every time in the browser goes from arrays in JavaScript to arrays in JavaScript, so the shader's includes sending the inputs to the graphics unit and reading 1.9 million numbers back. It is the median of at least three runs. The first run is timed apart, because it compiles the shader; the browser and the driver may keep the result, and then the next first run is faster. The name of the graphics unit and the number of cores are the browser's: some name only the maker, and some report fewer cores than there are. A laptop with two graphics units is measured on the one that the browser picks. Close other tabs and connect the charger for the best times.

The shader computes with 32 bits and WebAssembly with 64. The last row is the largest difference between their results, over all curves, areas and peaks.

## The kernel

Two compartments with absorption and seven daily doses. For each subject it gives the concentrations, the area under them and their peak:

```@example timing
using ReactiveKernels, ReactiveKernelsWGSL, ReactiveKernelsCpp

phi(x) = x == 0 ? one(x) : -expm1(-x) / x

@kernel subject(cl::Float64, v1::Float64, q::Float64, v2::Float64, ka::Float64, dose::Float64,
                given::Vector{Float64}, times::Vector{Float64}) = begin
    k10 = cl / v1
    k12 = q / v1
    k21 = q / v2
    total = k10 + k12 + k21
    fast = (total + sqrt(total * total - 4 * k10 * k21)) / 2
    slow = k10 * k21 / fast
    share = (fast - k21) / (fast - slow)
    curve = [sum(let s = max(t - d, 0.0)
                 (share * exp(-min(fast, ka) * s) * s * phi(abs(ka - fast) * s) +
                  (1 - share) * exp(-min(slow, ka) * s) * s * phi(abs(ka - slow) * s))
             end for d in given) * dose * ka / v1 for t in times]
    auc = sum((curve[k] + curve[k+1]) / 2 * (times[k+1] - times[k]) for k in 1:length(times)-1)
    top = maximum(curve)
end
nothing # hide
```

## The shader and the WebAssembly

The build of this page generates both from that kernel:

```@example timing
want = (:curve, :auc, :top)
given, times = collect(0.0:24.0:144.0), collect(0.0:0.4:192.0)
example = (5.0, 30.0, 8.0, 60.0, 1.1, 100.0, given, times)

shader = wgsl_source(subject, example...; want, shared = (:dose, :given, :times))
entry = cpp_entry(subject; want, name = :subject)
bindings = cpp_wasm_bindings(entry)

folder = Main.Tutorials.page_files("webgpu-timing")
write(joinpath(folder, "shader.mjs"), string(shader))
write(joinpath(folder, "bindings.mjs"), bindings.js)
Main.WebAssembly.compile(joinpath(folder, "subject.wasm"), entry.source, bindings.c)
nothing # hide
```

`page_files` and `compile` belong to this site: the one makes a folder of files for a page, and the other calls clang for `wasm32-wasip1` with SIMD. The page's script gives each worker a part of the subjects, and the next part when it is done.
