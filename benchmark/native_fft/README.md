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
