# FourierTools CZT integration probes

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
