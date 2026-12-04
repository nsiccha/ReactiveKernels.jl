# Aggregate ABI acceptance, 2026-12-04

Candidate source is the aggregate implementation rebased onto RK
`6769e7a9d11bd4df4e151fc2b753ab22569d8db5` (0.1.521), at source commit
`d6c2b0c3e2b8a7d28faa184b6d2e94f221996db4`. The commit containing this record
changes only prose and evidence after it. All checks ran on gordito, Linux
x86-64, Julia 1.10.12. This records focused compiler acceptance; it is not a
full package-suite or cross-platform certification.

## Compiled ordinary reverse

`aggregate.jl` (default mode) passed with an LLVM 21 Enzyme plugin built in
Release mode from a clean checkout of native dogfood
`8778f07bdf3e94f47ef167362e21b0902c23b0fd`, which contains the type-analysis
repair `2d4e613229ef801933359774d0666eefd9972911`. Plugin SHA256:
`84f793c1ebbeee2b82de01610f0714b5ab370cb7a81a0bcaf669b9fb194c0409`.
The Julia environment used Enzyme.jl dogfood
`4170773f1445703960046395a39960a72b67ca76` with its declared native build
`8778f07b` (LLVM 15).

| Check | Passed |
| --- | ---: |
| Native ordinary reverse, seven cases | 7 / 7 |
| C ABI assertions of the linked exported program | all |
| Ordinary C reverse rows, compared with native and analytic values | 15 / 15 |

The seven cases are theta = 2 at n = 0, 1, 7, 32 on the inactive branch
(derivative 5) and n = 1, 7, 32 on the active branch (derivative 8.5). The
exported C reverse returned exactly these values (`c-checks.txt`). The
derivative request keeps every generated destination and overlap guard; it
uses no activity annotation, runtime activity or custom rule. `opt` printed
four `freeing without malloc` diagnostics for call-storage release inside the
differentiated runtime; the derivatives above were computed after them.

The maintained C++ → LLVM → Enzyme → LLVM-CBE export compiled the generated
header's caller and implementation as separate C11 units with GCC 15.2.0.
Tools: clang/opt 21.1.8; LLVM-CBE build reporting LLVM 22.1.2, binary SHA256
`0ed9e6792a409a3b772dbc06ba1d6caf9dfef833938bb967916f36e45ebc0b98`.
Generated `kernel.c` SHA256:
`e98e1e5a5c54f9c0e68d13d27838149e3df92e786e18ae57b537a7eb03596f54`.
Generated `kernel.h` SHA256:
`44aadcc7062f11454c18a7b7c63ea11f3ca502a51e2f10f0858c3dd833e0e884`, identical to
the header of the pre-rebase primal-only export.

The backend-only [reproduction](../repro_cpp_aggregate_pointer.md) passes with
the same plugin. With native `fb66e8f3` it had stopped in type analysis at the
output record's `ptrtoint` (Enzyme snag `static-reverse-r-75d2d73e`).

## Focused emitter tests

Each file ran once, in its own module, on `d6c2b0c3e`, with the LLVM 21
plugin enabled (`RK_CPP_ENZYME_PLUGIN`) and Boost headers for the ODE file.
No test was skipped.

| Test file (`test/`) | Passed |
| --- | ---: |
| `test_cpp_aggregate.jl` | 49 |
| `test_cpp_authored_errors.jl` (includes `test_cpp_authored_errors_ad.jl`) | 369 |
| `test_cpp_besselix.jl` | 1897 |
| `test_cpp_branch_arm_calls.jl` | 1152 |
| `test_cpp_broadcast.jl` | 268 |
| `test_cpp_declarations.jl` | 92 |
| `test_cpp_digamma.jl` | 73 |
| `test_cpp_error_functions.jl` | 182 |
| `test_cpp_gamma_inc.jl` | 843 |
| `test_cpp_ifelse.jl` | 190 |
| `test_cpp_log1mexp.jl` | 86 |
| `test_cpp_ode.jl` | 289 |
| `test_cpp_portable.jl` | 87 |
| `test_cpp_rule_adapters.jl` | 36 |
| `test_cpp_scalar_rule_adapters.jl` | 38 |
| `test_cpp_semantics.jl` | 179 |
| `test_cpp_source.jl` | 112 |
| `test_cpp_stable_names.jl` | 10 |
| `test_cpp_type_constants.jl` | 104 |
| `test_alias_runtime_emission.jl` | 58 |
| `test_structured_child_calls.jl` | 375 |
| `test_traceable_endpoints.jl` | 208 |
| **Total** | **6697** |

The special-function, alias and traceable-endpoint files ran in an
environment that also declares RK's test-only dependencies, including the
pinned SpecialFunctions fork. The ODE file used Boost's installed headers;
its native SciML bridge was not loaded. Both `cpp-aggregate.md` examples
executed and the repository's documentation lint passed.

The aggregate C host asserts nested tuple and named-tuple layout, mixed scalar
types, multiple WANTs, column-major matrix allocation/copy/writes, independent
borrowed and owned fields, and runtime lengths 0, 1, 7 and 32. It also checks
ragged lengths, repeated caller-owned checkpoints, exchanged input buffers,
individual size queries, destination overlap, and unchanged outputs on capacity,
shape, bounds and domain failures. Inactive invalid operations are not evaluated.
Emitting the same input types obtained at different extents gives identical
source bytes; emitted recurrence and array work retain runtime loops.

## Not covered

Other operating systems, architectures and C compilers; macOS and aarch64
Enzyme builds; the native SciML ODE bridge; the full package suite and the
hosted documentation build.

The run's artifacts, logs, environment manifests and runner scripts are in
the KB upload `0bc6e1b79ec4c0fe63987b3747507b489ec0b7cc69b0df2ee72d81ac4eb06678.zip`
(SHA256 of the archive).
