# Native Fourier rule comparison

Run `julia --project=<root-test-environment> benchmark/native_fft/run.jl` with
ReactiveKernels, AbstractFFTs, FFTA, Enzyme and DifferentiationInterface.
Use a dogfood Enzyme with `derivative_report` for the diagnostic count.

`bluestein.jl` retains the first 181 lines of the reporter's
`EpiNow2-rk/gp-fft/probe.jl`: the same Bluestein HSGP plan, noise kernel and
weighted loss used by the C++ rule comparison. Full reporter file SHA-256:
`35578f4b21b6e5c1aba6d68074d8bb034c7676d802b498903819022d759da272`.
Retained prefix SHA-256:
`171d9b31df0a4226817e2017d8f5fa40fa731efa130e39c09d05087b33b04023`.
The driver substitutes the equivalent AutoEnzyme import from
DifferentiationInterface so it uses the root test environment.

The ordinary baseline calls AbstractFFTs through plain Julia helpers, outside
RK source substitution. The candidate uses the original AbstractFFTs calls,
which native lowering selects for the owned Fourier graphs. Both differentiate
the same program, with the same data and FFT backend. Each gradient is checked
against the dense analytical basis transpose times the output weights.
Preparation time includes compilation and is reported separately from steady
state; in a warm session it is not a cold-start measurement. Timing uses nine
blocks of 30 value-and-gradient evaluations and three
alternating-order passes. These are unit-kernel measurements, not whole-model
speedups; ordinary and rule-assisted results are labeled separately.

## Observed results

On 2026-12-10, `gordito`, Julia 1.10.12, FFTA 0.3.3, AbstractFFTs 1.5.0,
DifferentiationInterface 0.7.22, Enzyme.jl `6ff5cd523e9f26f6db55324a64d2f79573a851a2`
and dogfood libEnzyme `9dcddc174710568d70fc65d9d7668ac60137795b` (LLVM 15):

| n / M | Ordinary median (µs) | Rule median (µs) | Ratio | Ordinary bytes | Rule bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 46 / 45 | 89.15 | 15.52 | 5.74× | 36,640 | 25,504 |
| 200 / 200 | 354.73 | 35.22 | 10.07× | 137,664 | 89,664 |
| 800 / 800 | 1,713.99 | 120.94 | 14.17× | 539,680 | 344,064 |
| 3200 / 3200 | 9,438.97 | 738.86 | 12.78× | 2,150,784 | 1,365,344 |

Each time is the median of the three pass medians; the rule won all twelve
paired passes (ratios 4.85–14.95×). This was a shared host with one-minute
load averages 47.38–49.46, not an exclusive timing reservation. Allocation
counts were constant across passes. Both variants passed the analytical
gradient check; the largest scaled error was 1.49e-11. The ordinary derivative
report had four Enzyme runtime fallbacks at every size; the rule had zero.
Both still had four primal FFT-plan type-instability findings.

First-size preparation took 18.32 s ordinary and 13.49 s with the rule, in
that order in an already warm process. These times do not establish a
cold-compilation improvement. Raw benchmark and exact reporter replay logs
are retained under
`/home/niko/scratch/kb-agent-artifacts/ReactiveKernels-native-fft/` on `gordito`.
The exact `inst/dev/rk/reuse/check.jl` replay passed all five gated points
(maximum scaled gradient error 2.61e-12) and both additional probes, with no
`runtime_generic_*` warning. Its 304 s check time includes compilation and
has no paired whole-model timing baseline.
