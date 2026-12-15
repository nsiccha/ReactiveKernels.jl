# FourierTools CZT integration checks

Acceptance checks and backend reproducers behind
[Uniform Fourier sums](../../docs/src/fourier-sums.md). They need FourierTools
0.5.2 from [nsiccha/FourierTools.jl](https://github.com/nsiccha/FourierTools.jl)
(`dogfood`); registered 0.5.1 has neither the read-only vector plan nor its
source metadata.

The public spelling for the uniform sum is:

```julia
using FourierTools
p = plan_czt(c, (1.0,), (1,), (n,);
             a=cis(-phase), w=cis(step), src_center=(1,), dst_center=(1,))
y = p * c
```

For `k=1:length(c)` and `j=1:n`, this computes
`sum(c[k] * cis((k-1) * (phase + (j-1)*step)))`. Put both preparation and
application inside the kernel. Native `prepare(...; bound=...)` and JAX
`prepare_data` can retain data-only preparation. When phase or step is active,
keep it as a kernel input so that its chirp-factor computation remains in the
differentiated program. Each application owns its workspace and result;
retained numerical factors and FFT plans are read-only.

`check_integration.jl` compares complete real and imaginary output vectors
with an independent direct sum and exercises native frozen/rebound plans.
It also emits the Python modules used by `check_jax.py`. That driver checks
coefficient, phase and step derivatives, retained preparation and recursive
trace sizes at two data lengths. `check_complex.jl` checks the compiler's
complex primitives separately, including scalar ordinary static reverse.
`check_js.jl` runs `js_source` modules of the same transforms in Node.js
against the direct sum: `czt` of complex coefficients built from two real
vectors, a plan applied to complex coefficients, a plan built in one branch of
a helper, and a plan prepared from bound data, at sizes including empty and
singleton coefficients and outputs and a zero step.
`check_threads.jl` requires at least two Julia threads and checks simultaneous
reuse of both a FourierTools plan and an RK prepared call. It measures no
multicore speedup. `check_cpp_ad.jl` checks the complete portable reverse.

`check_c_boundary.jl` emits preparation and application cuts, then compiles
`czt_boundary_host.c` as C11 to check retained factors, independent direct sums,
concurrent applications and atomic output publication. Complex vectors cross
as separate real and imaginary arrays; FFT provider handles carry no numerical
state across this boundary. Application converts the retained components into
call-owned complex storage, an O(n+M) copy; it does not recompute the chirps or
their prepared kernel spectrum.

Fresh candidate validation on 2026-12-10 passed native frozen reuse (6 checks),
C++ full vectors (320), JAX values and first derivatives (1152), complex primitive
values (384) and ordinary scalar C++ reverse (72). JAX retained preparation and
rebinding pass; reachable primal/reverse trace counts remain 170/330 at both
tested sizes. Two Julia threads pass simultaneous native FT/RK reuse. The
C11 host passes 65 shape/phase/step cases, including empty and singleton cases,
concurrent applications, unchanged factors/inputs and atomic error publication.
Generic complex/range C ABI checks pass 57 assertions and aggregate ABI checks
49. All affected regression files pass; the FFT reference file runs in its
specified FFTA process, separately from FourierTools' FFTW provider. Five
optional binding/export checks were skipped for unavailable toolchains.

After rebasing onto canonical `a484079a6`, the same groups passed again on
clean RK `a0731d750` and FourierTools `88464d6` on 2026-12-11. The complex
primitive reverse then used the repaired static plugin below. Eighteen affected
regression files passed in one fresh session, plus the separate FFTA process
(457 passed, 2 optional skips).

On 2026-12-13 the CZT groups passed again after rebasing onto RK 0.2.4
(`5b79b5088`), the static C++ reverse below included, and the JAX and C++
value checks again on RK 0.2.5 (`e8c13cfde`).

## Native reverse

`check_native_ad.jl` checks ordinary native derivatives of direct FourierTools
calls, RK-prepared calls and retained plans. Its independent references
differentiate the direct Fourier sum. No runtime activity, activity annotation,
custom rule or alternative AD backend is used.

Measured on gordito on 2026-12-13, Julia 1.10.12 (`54cdd93`), FFTW 1.10.0,
Enzyme/EnzymeCore `dogfood` `f046f59a15cd1ed859da0462cfca59a658232421` and its
declared libEnzyme build `9d03586dff1979f4da3a1f28f617763e4838e460` (LLVM 15),
on RK `e8c13cfde` and FourierTools `88464d6`:

| Check | Passed |
| --- | --- |
| First derivatives in the coefficients, phase and step, including empty and one-element sizes and zero step | 1188 of 1188 |
| Reverse through a retained plan, with its factors unchanged | 120 of 120 |
| `fftw_reverse.jl` | 10 of 10 |
| `complex_power_reverse.jl` | 12 of 12 |

It needs two Enzyme repairs, which
`Enzyme.require_dogfood_repairs(:fftw_complex_transforms, :complex_power_derivatives)`
checks by name. The two reproducers below contain no RK code and isolate them.

`fftw_reverse.jl` isolates the native FFT provider used by FourierTools. It
contains no ReactiveKernels code. Parseval's identity supplies independent
references for the primal and gradient; differentiating a complex norm is the
positive control. The second transform case creates its FFT plan before AD.

Run with FFTW, Enzyme, Test and matching EnzymeCore installed:

```sh
julia --project=<environment> benchmark/czt/fftw_reverse.jl
```

Before the repairs, measured on gordito on 2026-12-10, Julia 1.10.12
(`54cdd93`), FFTW 1.10.0, Enzyme/EnzymeCore dogfood `6ff5cd523e9f26f6db55324a64d2f79573a851a2`, and its
matching libEnzyme build `9dcddc174710568d70fc65d9d7668ac60137795b` (LLVM 15):
6 checks passed and 4 errored. Both real and complex norms and transform values
passed. Ordinary reverse through `fft` failed with `EnzymeNoDerivativeError`
for `fftw_plan_guru64_dft`. Applying an already-created plan failed for
`fftw_alignment_of`. Neither failure aborted the Julia process.

`complex_power_reverse.jl` isolates a second prerequisite, without any FFT or
RK call. For a real phase `h` and fixed real exponent `k`, the derivative of
`imag(cis(h)^k)` at zero is `k`. On the same verified Julia/Enzyme build above,
the ordinary gradient returned `1` for exponents `2`, `3`, `0.5`, and `4.5`.
Exponents `0` and `1` and all six primal values passed: 8 checks passed and
4 failed. This affects the CZT at a zero step.

## Static C++ reverse

For both gradient checks, build the LLVM 21 plugin from
[native Enzyme `5d642acc`](https://github.com/nsiccha/Enzyme/commit/5d642acc01e58036dec1b52d443ae9683f95b1af)
on `dogfood` or a revision containing its repair. The x86-64 Linux plugin
tested with Clang and LLVM 21.1.8 had SHA-256
`a7a91c1785270ea8b9c36ab2e62dff3cd75373fd51df4b0dab477a30c72d96ee`.
With ReactiveKernels 0.2.26, FourierTools 0.5.2 and Julia 1.10.12, it
passed all 768 single-transform checks and all 1,024 shared-builder
checks. The standalone C++ test passed all 13 derivatives.

### Single transform

The single-transform check also passes with native Enzyme
`aab4671e8fe8eb7fa4b25d3f7b1f7bfea904f796`, whose published LLVM 21.1.8
plugin has SHA-256
`84bc958afe0fa9ba3222b58e93805f303cfcf5d4d94fa0c3beb092d0bba0e8ba`.
`check_cpp_ad.jl` ran unchanged with clang/opt 21.1.8 on 2026-12-11. All
768 checks passed: status, value, real and imaginary coefficient gradients,
phase and step derivatives. They cover 128 cases, including empty and
singleton sizes and zero step. The run used ordinary static reverse
without activity annotations or a consumer adjoint.

The earlier native build `9dcddc174710568d70fc65d9d7668ac60137795b` failed
this check. Its LLVM 21 plugin, SHA-256
`2cc17799c1dc493508d58e9a30fb3f2d2d3ffb8d4b6f12dfa4f52527ce962908`,
reported `Cannot deduce type of phi` for a `<2 x double>` value in
`preprocess_czt_loss_ws`. The report `Enzyme/static-reverse-o-88b998b4`
retains that source, LLVM input and diagnostic. The repair preserves common
type facts where a phi or select joins vector values.

### A plan returned by a helper

When Clang leaves the plan builder as a separate function, the caller
supplies storage for the returned tuple (`sret` in LLVM). On x86-64 Linux
with libstdc++, Clang 21.1.8 zeroes the first 32 bytes of a successful
result with one `memset`. Two empty plan handles and the complex pad value occupy
those bytes. Error exits clear the whole 112-byte tuple.

With the `aab4671e` plugin, static reverse stops at the 32-byte clear
with `Cannot deduce type of memset`. Enzyme's type information for the
record starts at byte 32. Computing the address of a later field before
the clear made Enzyme treat the result as already written. The repair
checks whether an earlier write could overlap the cleared bytes.

`check_shared` compiles two portable gradient entries together. Both
call the same plan builder. Clang 21.1.8 keeps the two calls at `-O2`
without any inlining attributes. On the same LLVM inputs, `aab4671e`
compiled the single transform and failed on the shared builder. Inlining
can hide the failure. For example, opposite signs in the phase expressions
produced different builders that Clang inlined on ReactiveKernels 0.2.23.

Run both checks from the repository root with `PLUGIN` set to the path
of the LLVM 21 Enzyme plugin. The instantiated `docs` environment uses
the local ReactiveKernels checkout and FourierTools 0.5.2.

```sh
julia --startup-file=no --project=docs -O0 --compiled-modules=no -e '
include("benchmark/czt/check_integration.jl")
include("benchmark/czt/check_cpp_ad.jl")
dir = mktempdir(; cleanup=false)
println(dir)
CZTCppDerivativeChecks.check(dir, ENV["PLUGIN"])
CZTCppDerivativeChecks.check_shared(dir, ENV["PLUGIN"])
'
```

The printed directory retains the generated C++, LLVM input and compiler
log. For each of 128 cases per entry, the shared check verifies the return
status and unchanged input, then compares the loss and coefficient gradient
with a direct sine sum and its derivative.

`sret_memset.cpp` isolates the failure without Julia, a transform or an
error path. It keeps the helper separate, reads only the final field
and checks the derivative of `x * x` against `2 * x`. Run it from the
repository root with the same plugin.

```sh
out=$(mktemp -d)
clang++-21 -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm \
    benchmark/czt/sret_memset.cpp -o "$out/record.ll" &&
opt-21 -load-pass-plugin="$PLUGIN" -passes=preserve-nvvm,enzyme,preserve-nvvm-end \
    -S "$out/record.ll" -o "$out/reverse.ll" &&
clang++-21 -O2 "$out/reverse.ll" -o "$out/check" &&
"$out/check"
```
