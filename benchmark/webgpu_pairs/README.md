# Pairs of 32-bit numbers in WebGPU

Two probes, written by hand to decide whether `wgsl_source` should offer numbers with
more digits. It does since: `pairs = true`, whose arithmetic is generated
(`packages/ReactiveKernelsWGSL/src/pairs.jl`). Nothing in the package uses the probes.

- `arithmetic.mjs`: how far a device's `exp`, `exp2`, `log`, `x^y`, division and root
  are from 64 bits, and whether the correction of a sum or product survives its compiler.
- `cost.mjs`: the inner sum of a two-compartment model with absorption, 4,000 subjects ×
  481 times × 7 doses, in 32 bits and in pairs.

Each exports a function that returns text. On Chrome's software device:

    python3 packages/ReactiveKernelsWGSL/test/wgsl_chrome.py "$(which google-chrome)" benchmark/webgpu_pairs/cost.mjs 100

For a graphics card under Linux, start Chrome with `--use-angle=vulkan
--enable-features=Vulkan,VulkanFromANGLE --disable-vulkan-surface` in place of
`--use-webgpu-adapter=swiftshader`.

## Results of 23 December 2026

NVIDIA RTX 5060 Ti, driver 595.99.02, no other process on the card, median of 15 runs.
"Hidden" passes each rounded step through an exclusive or with a zero that the compiler
does not know.

| | compute | with reading back | worst relative error |
| --- | --- | --- | --- |
| 32 bits | 3.2 ms | 8.2 ms | 8.8e-6 |
| pairs, hidden | 6.9 ms | 11.1 ms | 1.3e-7 |
| pairs, plain | 2.4 ms | 5.9 ms | 6.3e-7 |

The results are rounded to 32 bits, which alone gives up to 6e-8. A plain sum lost its
correction in 3,368 of 4,096 cases on this card and in none on the software device;
hidden, in none on either. `fma` is exact on the card and not on the software device.

Not tested: Metal, Direct3D, and cards of AMD, Intel and phones.
