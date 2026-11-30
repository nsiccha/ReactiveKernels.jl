# Generic portable recurrence acceptance

This reproducer generates two numerical programs with the committed
`cpp_source(...; runtime=:portable)` API: an owned-array recurrence and an
authored scan. Both sum the trajectory `y[i] = a*y[i-1] + x[i]`, starting at
zero. Their lengths remain runtime inputs. No domain model, handwritten
derivative override, or derivative adapter is included.

Run from this checkout using a consumer environment that resolves
ReactiveKernels here, matching Clang/opt/Enzyme versions, and llvm-cbe with the
adjacent compatibility patch:

```sh
python3 benchmark/cpp_export/check_generic.py /scratch/new-generic-check \
  --project /path/to/rk-consumer-env \
  --clang /usr/lib/llvm-21/bin/clang++ \
  --opt /usr/lib/llvm-21/bin/opt \
  --enzyme /path/to/LLVMEnzyme-21.so \
  --cbe /path/to/patched/llvm-cbe \
  --cc gcc --cc clang-21
```

Use the site's compute-token wrapper where required. The output directory
must be new. Python 3.11 or later supplies `tomllib`; no Python packages are
needed. This script currently builds and loads Unix shared libraries.

`generic_recurrence.jl` emits the actual C++ source once per graph and records
native `prepare` values at lengths 0, 1, 3 and 30, with three coefficient
values each. An independently evaluated finite geometric expansion supplies
the gradient oracle, checked against central differences of native Julia.
Those reference calculations do not enter the emitted numerical program.

`generic_enzyme.cpp` selects only `a` as active through ordinary
`__enzyme_autodiff` with ordinary static activity. Use the native dogfood
libEnzyme build `952fea4f5fd736bd1093cd3781d4f393fc1012b6` or a later build
carrying both the recurrence-cache and constant-argument-slot repairs. It
contains no numerical derivative definition. The check invokes the shared
`export.py` driver, compiles the differentiated LLVM IR, then compiles the
unmodified exported C independently with each requested C compiler. Every
case checks values, gradients and exact input-byte preservation immediately
after each call. Three repetitions reuse the same input buffer and require
bit-identical values and gradients, including the empty-input cases.

The output retains the generation recipe, emitter and input hashes, native
reference cases, tool versions and binary hashes, all commands/logs, LLVM IR,
generated C, and `acceptance.json`. The recorded run in
`generic_acceptance.json` is the historical runtime-activity run. It passed
72 kernel/backend/input combinations: native
LLVM plus GCC and Clang C rebuilds, two graphs, and twelve inputs. Primal error
against native Julia was zero; the maximum gradient error against the
independent expansion was `3.1086244689504383e-15`.

Static-activity acceptance is recorded separately in
`generic_static_acceptance.json`: 72 kernel/backend/input combinations pass
with three repeated gradients each. Native LLVM and GCC/Clang C rebuilds
match the native Julia values exactly, and the maximum gradient error is
`3.1086244689504383e-15`. The historical receipt is unchanged.

This establishes the tested Linux numerical and ownership behavior. It does
not establish other platforms, arbitrary Julia source, active special-function
rules, or allocation-failure behavior of Enzyme's own storage. Enzyme's
`freeing without malloc` diagnostics remain in the retained log; they were not
suppressed. Escaping-error and allocator sanitizer checks are separate from
this valid-input AD regression.
