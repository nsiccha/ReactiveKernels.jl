# Deterministic RK expressions in core FlatPPL

This experiment translates the predictor of a bound model. It takes the
constrained parameters and data as inputs to a ReactiveKernels (RK) plan.
The stochastic statements, including the original priors, are still the
ones in the model. The test bridge calls the external BRM research exporter
for their distributions, domains, conditioning data and coordinate map.

## Where to connect a model

The C++ emitter resolves source recipes in `_cpp_source_recipe` in
[`cpp.jl`](../../packages/ReactiveKernelsCpp/src/cpp.jl) and enters the plate and scan bodies in
[`cpp_loops.jl`](../../packages/ReactiveKernelsCpp/src/cpp_loops.jl). JavaScript walks canonical
value IDs in `_js_plan_body!` and enters the bodies with `_js_plate!` and
`_js_scan!` in [`js.jl`](../../packages/ReactiveKernelsJS/src/js.jl).
[`flatppl.jl`](../../packages/ReactiveKernelsFlatPPL/src/flatppl.jl) reads the same plan, including the
generated operation body and the recorded source of a compiled helper.
The package provides `ReactiveKernels.flatppl_source`. Only the model
bridge and numerical experiment depend on the external exporter.

1. Select the deterministic output on `P.export_spec(built, plan)` with
   `RK.plan(spec; have, want=:mu)`. Here `P` is ReactiveKernelsPPL.
   The test bridge supplies a packed vector only when the affine recipe
   needs one and all layout entries have identity transforms.
2. Provide example inputs by RK port name. Use the actual index arrays.
   The test bridge supplies zeros of the right shape for the real draws.
3. Call `k = RK.flatppl_source(cut, inputs; name=:predict)`. Reserve that
   identifier and its prefix, add `k.constants` as real fields of `bound`
   and insert `k.text` before the calls. Pass named FlatPPL expressions
   to `k(ports)` for the observation and `k(query)` for the point query.
   Revalidate on each binding. The bounds check on a gather uses that
   binding's integer data.

[`export.jl`](export.jl) demonstrates this for one predictor between the
priors and a vector observation. It uses the original exporter for the
draws. Its local adapter replaces the final length in the exporter's
vector domains and IID draw with matching external sizes. The external
exporter and its ordinary fixed-size bundles are unchanged.

## Reproduce

Use the BRM research module and FlatPPL tools pinned below. Set
`RKPPL_FLATPPL` to the absolute path of the original
`research/flatppl/RKPPLFlatPPL.jl`, `FLATPPL` to the Rust CLI, and
`PYTHON` to the Python interpreter with FlatPPL installed. Neither BRM
itself nor a BRM formula is required. Set `RK_ENV` to a Julia environment
with this checkout, ReactiveKernelsPPL, Enzyme, MutatingFunctions,
DifferentiationInterface and JSON.

```sh
set -eu
out=$(mktemp -d)
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
julia --startup-file=no --project="$RK_ENV" benchmark/flatppl/export.jl "$out"
julia --startup-file=no --project="$RK_ENV" benchmark/flatppl/native.jl "$out"
"$PYTHON" benchmark/flatppl/verify.py "$out"
```

- The [external exporter and setup instructions](https://github.com/nsiccha/BayesianRegressionModels.jl/tree/e78b4ee274a64c9c49c0faace68edbf27201553a/research/flatppl)
  give the compiler build and Python installation commands. Use FlatPPL
  Rust `b612d635e3f959e597957533e6338197ae93cf57` and Python
  `548ace310ad1384c7b98f30c8f2d0b861ec7c308`, JAX and jaxlib 0.12.0.1.
- The Julia run uses Julia 1.10.12, RK 0.2.201, ReactiveKernelsPPL
  `eec7a1dd46d57ab28fb8b22b91ed4755ac905c6e`, MutatingFunctions
  `7f029c3e7e7bae54c2cda8ff41c3b0d20bc359da`, Enzyme
  `0b3ea488aff5d863f752ad6e0d846ae7f30b2850` with its matching EnzymeCore
  and libEnzyme, DifferentiationInterface 0.7.22 and JSON 1.14.0.

## What the checks exercise

Each synthetic case uses the same model for both paths. The exporter
compares source across two bindings before running Rust inference. The
Python process copies each saved model into a new directory and loads it
from disk. These examples keep lengths in `map.json` as FlatPPL externals.
Call `Context().load(path).set(**meta["sizes"])` before compiling. This
allows changing lengths without changing the model source. The compiled
executable still has fixed shapes.

The `expected` query calls the same predictor as the observation law.
For each native position the check orders coordinates by the saved RK labels,
evaluates the predictor in constrained coordinates and compares the log
density and full gradient in free coordinates with the Jacobian included.
The native reference is independent of the saved model. It uses
`prepare_query` and `prepare_sampler` with Enzyme reverse mode. These are
finite-point comparisons with Float64 on CPU.

## Results

All three [fixtures](fixtures.jl) bound in RKPPL, emitted core source,
passed Rust inference, reloaded and compiled in Python. The table gives
maximum absolute errors over both sizes and three positions per size.

| Predictor | Rows | Free dimensions | Predicted mean | Log density | Gradient component |
|---|---|---|---|---|---|
| Broadcast helper with captured offset and positive slope | 1, 23 | 2, 2 | 2.78e-16 | 7.11e-15 | 7.11e-15 |
| Plate with repeated one-based group indices | 3, 23 | 3, 6 | 1.11e-16 | 0 | 7.11e-15 |
| Scalar recurrence with the seed in the output | 2, 23 | 2, 2 | 5.55e-17 | 7.11e-15 | 7.11e-15 |

This covers 18 log densities and 51 gradient components. The checker
requires a nonidentity permutation of the native coordinates and uses
`atol=1e-10`, `rtol=1e-12`. JAX's `checkify` carries FlatPPL's runtime
index checks through JIT compilation of the differentiated scan.

Source and inferred FlatPPL IR were byte-identical across sizes within
each class. The plate uses array arithmetic and a gather. The scan has
one step definition and one `scan` call. The longer runs also vary prior
scale, the helper's offset or the number of groups.

## Limits

The emitter handles pure scalar and vector expressions with one output.
It supports a scalar scan with one sequence, shared parameters and a
carry that is also the output, including a one-field named carry. A
zero-step scan needs an empty sequence, which the pinned FlatPPL build
cannot construct here. The bridge tests that refusal. Empty vectors,
out-of-range gathers and lazy branches outside the subset are rejected
in the [package tests](../../packages/ReactiveKernelsFlatPPL/test/test_flatppl_source.jl). The package also
supports [per-cell sums](../../docs/src/flatppl-cells.md) of unequal-length vectors.
General ragged plates, arbitrary history, multiple carry fields and stochastic
scan statements are outside this experiment.
