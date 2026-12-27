# The Fourier rules against static Enzyme's reverse through pocketfft

`cpp_source` translates AbstractFFTs' transforms as calls of their derivative
rules (`packages/ReactiveKernels/ext/ReactiveKernelsAbstractFFTsExt.jl`), whose generated reverse runs
the adjoint transform (`packages/ReactiveKernelsCpp/src/cpp_rules.jl`, "Vector results"). Before, a
gradient entry's reverse was static Enzyme's own through pocketfft's code
(snag `cpp-fft-enzyme-c-7218cfd4`). This record compares the two on the unit
that snag reported, measured on gordito on 2026-12-10.

## The unit

EpiNow2's Bluestein chirp-z evaluation of a Hilbert-space Gaussian-process
basis times its coefficients: per evaluation one `fft` and one `bfft` of a
complex vector of length P, plus O(n + M) loops around them. The unit holds
the plan entry, `bluestein_loss_vg` (value and `gradient = :c`, portable
runtime) and a dense comparison entry, emitted by EpiNow2's probe
(`probe.jl`, sha256 `35578f4b21b6e5c1…`).

Both variants were emitted in one Julia session from this branch, on
ReactiveKernels 0.1.621 (`8955100bb`): once as it is, and once with the six transforms' `_cpp_external_call` methods redefined
to call `_cpp_fft` directly, which is the emission before the rules. Each
unit went through `benchmark/cpp_export/export.py` (clang and opt 21.1,
`preserve-nvvm,enzyme,preserve-nvvm-end` with the libEnzyme `49e1ca7a` plugin,
then `default<O2>`). On 0.1.621 export.py refused both units' `optimized.ll` for
the `long double` in pocketfft's `sincos_2pibyn` (fixed in 0.1.622, snag
`cpp-fft-cbe-long-312f9ae7`), so llvm-cbe (`llvm-cbe-twelve-58fe5999`) was run
on it directly.

## Size

| | before | with the rules |
| --- | ---: | ---: |
| `combined.cpp` | 372,230 B | 402,983 B |
| `optimized.ll` | 40,277,915 B | 1,608,780 B |
| lines in its function bodies | 140,221 | 25,957 |
| functions Enzyme made from pocketfft's | 36 | 0 |
| C (`kernel.c`) | 12,773,301 B | 1,581,956 B |
| C, `gzip -9` | 1,089,771 B | 166,896 B |
| C, `xz -9` | 524,688 B | 103,388 B |

sha256 prefixes: `combined.cpp` `ffe1a4342d0b37da` / `058a39321c83daf1`,
`optimized.ll` `bae52ceb15bdaf5b` / `1f4d0162eecf09b0`, `kernel.c`
`fb2b862048ce04b4` / `26011d16b5a5a44f`.

## Time

EpiNow2's `bench_real.c` (sha256 `f7a491dec300f468…`) linked against each
`optimized.ll` (clang++ -O2), with its timing loop changed to report, per case,
the fastest of 15 block means of the value entry and of the gradient entry.
Two runs of each variant, interleaved, at a 1-minute load of 33 on 32 CPUs.
Microseconds per call; the gradient entry returns the value too.

| n | M | P | value before | value with rules | gradient before | gradient with rules | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 46 | 45 | 128 | 1.9, 2.2 | 2.0, 2.7 | 13.0, 12.6 | 7.9, 9.9 | 0.61–0.79 |
| 50 | 50 | 128 | 1.9, 2.2 | 2.1, 2.7 | 11.4, 13.5 | 7.4, 9.7 | 0.65–0.72 |
| 200 | 200 | 512 | 5.9, 6.3 | 6.5, 6.2 | 28.3, 33.7 | 25.1, 24.6 | 0.73–0.89 |
| 800 | 800 | 2048 | 22.7, 25.5 | 24.9, 25.4 | 100.8, 123.0 | 83.2, 80.4 | 0.65–0.83 |
| 3200 | 3200 | 8192 | 105.7, 105.6 | 106.2, 105.2 | 541.4, 584.4 | 380.4, 340.5 | 0.58–0.70 |
| 50 | 25 | 128 | 1.9, 1.8 | 2.1, 1.9 | 12.4, 12.0 | 7.2, 6.7 | 0.56–0.58 |
| 200 | 50 | 256 | 3.4, 3.2 | 3.5, 3.4 | 19.8, 18.1 | 12.4, 12.4 | 0.63–0.69 |
| 800 | 100 | 1024 | 11.5, 11.1 | 11.7, 11.4 | 48.6, 49.2 | 38.5, 38.2 | 0.78–0.79 |

The gradient entry took 4.2 to 6.9 times the value's time before and 3.2 to
4.0 times with the rules. Every gradient agrees with the dense entry's to a
relative 6.4e-11 or better in both variants.
