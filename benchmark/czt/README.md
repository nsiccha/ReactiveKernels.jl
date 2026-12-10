# FourierTools CZT integration probes

This directory records an integration candidate, not a released consumer
contract. It requires the repaired FourierTools 0.5.2 candidate; registered
FourierTools 0.5.1 does not provide its read-only vector plan/source metadata.

The selected public spelling for the uniform sum is:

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
`check_threads.jl` requires at least two Julia threads and checks simultaneous
reuse of both a FourierTools plan and an RK prepared call. It measures no
multicore speedup. `check_cpp_ad.jl` attempts the complete portable reverse.

The candidate is not yet accepted: native ordinary reverse has the two
blockers below, and the complete C++ reverse has the additional failure at
the end of this file. Exporting a retained complex plan across the portable
C record boundary passed its acceptance on clean RK commit `3e2593332`.
`check_c_boundary.jl` emits preparation and application cuts, then compiles
`czt_boundary_host.c` as C11 to check retained factors, independent direct sums,
concurrent applications and atomic output publication. Complex vectors cross
as separate real and imaginary arrays; FFT provider handles carry no numerical
state across this boundary. Application converts the retained components into
call-owned complex storage, an O(n+M) copy; it does not recompute the chirps or
their prepared kernel spectrum. No landing or publication has been requested.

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
optional binding/export checks were skipped for unavailable toolchains. This
does not establish the full native or C++ reverse cases described below.

`check_native_ad.jl` provides the pending ordinary native derivative matrix
for direct FourierTools calls, RK-prepared calls and retained plans. Its
independent references differentiate the direct Fourier sum. The primal
oracle checks pass; the reverse matrix must run after the upstream repairs.

`fftw_reverse.jl` isolates the native FFT provider used by FourierTools. It
contains no ReactiveKernels code. Parseval's identity supplies independent
references for the primal and gradient; differentiating a complex norm is the
positive control. The second transform case creates its FFT plan before AD.

Run with FFTW, Enzyme, Test and matching EnzymeCore installed:

```sh
julia --project=<environment> benchmark/czt/fftw_reverse.jl
```

Measured on gordito on 2026-12-10, Julia 1.10.12 (`54cdd93`), FFTW 1.10.0,
Enzyme/EnzymeCore dogfood `6ff5cd523e9f26f6db55324a64d2f79573a851a2`, and its
matching libEnzyme build `9dcddc174710568d70fc65d9d7668ac60137795b` (LLVM 15):
6 checks passed and 4 errored. Both real and complex norms and transform values
passed. Ordinary reverse through `fft` failed with `EnzymeNoDerivativeError`
for `fftw_plan_guru64_dft`. Applying an already-created plan failed for
`fftw_alignment_of`. Neither failure aborted the Julia process.

These are backend limitations, not failing CZT mathematics. They currently
prevent claiming native ordinary-Enzyme acceptance for FourierTools' FFTW
path. No runtime activity, activity annotations, custom rules, or alternative
AD backend are enabled by this probe.

`complex_power_reverse.jl` isolates a second prerequisite, without any FFT or
RK call. For a real phase `h` and fixed real exponent `k`, the derivative of
`imag(cis(h)^k)` at zero is `k`. On the same verified Julia/Enzyme build above,
the ordinary gradient returned `1` for exponents `2`, `3`, `0.5`, and `4.5`.
Exponents `0` and `1` and all six primal values passed: 8 checks passed and
4 failed. This affects the CZT's zero-step acceptance. The independent
references and ordinary calls remain in the reproducer; no consumer rule is
used to replace the result. Tracked upstream as `Enzyme/ordinary-complex-263e2395`.

The complete portable C++ reverse also fails on native Enzyme
`9dcddc174710568d70fc65d9d7668ac60137795b`, using its LLVM21 plugin
SHA-256 `2cc17799c1dc493508d58e9a30fb3f2d2d3ffb8d4b6f12dfa4f52527ce962908`
with clang/opt21. The command
`opt-21 -load-pass-plugin=PLUGIN -passes=preserve-nvvm,enzyme -S czt_ad.ll`
reports `Cannot deduce type of phi` for a `<2 x double>` value in
`preprocess_czt_loss_ws`. The standalone generated source, exact LLVM input
and diagnostic are retained in the report
`Enzyme/static-reverse-o-88b998b4`. The same plugin accepts the smaller scalar
complex-power derivative probe. No compiler flag, activity annotation or
consumer adjoint suppresses the complete-transform failure.
