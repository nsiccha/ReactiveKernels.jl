# Aggregate ABI acceptance, 2026-12-03

Candidate source was based on RK `20b9a5cfc3a14482eadad4dcc1c4d7fae70c3a00`,
with the aggregate implementation in the commit containing this record.
All checks below ran on gordito, Linux x86-64, Julia 1.10.12. This records
focused compiler acceptance; it is not a full package-suite or cross-platform
certification. Compiled aggregate reverse is blocked on the backend defect below.

| Test file (`test/`) | Passed |
| --- | ---: |
| `test_cpp_source.jl` | 112 |
| `test_cpp_portable.jl` | 87 |
| `test_cpp_semantics.jl` | 179 |
| `test_cpp_declarations.jl` | 92 |
| `test_cpp_stable_names.jl` | 10 |
| `test_cpp_type_constants.jl` | 104 |
| `test_cpp_ifelse.jl` | 190 |
| `test_cpp_branch_arm_calls.jl` | 1152 |
| `test_cpp_rule_adapters.jl` | 36 |
| `test_cpp_scalar_rule_adapters.jl` | 38 |
| `test_cpp_ode.jl` | 289 |
| `test_cpp_aggregate.jl` | 49 |
| **Total** | **2338** |

The final rule-adapter runs enabled the LLVM 21 Enzyme plugin and had no
skips. The ODE run used Boost's installed headers; its native SciML bridge
was not loaded. Both aggregate docs examples executed, and the repository's
declared docs lint passed. The matching consumer-guide change passed its seven
selected fixtures after the compiled-AD limitation was added.

The aggregate C host asserts nested tuple and named-tuple layout, mixed scalar
types, multiple WANTs, column-major matrix allocation/copy/writes, independent
borrowed and owned fields, and runtime lengths 0, 1, 7 and 32. It also checks
ragged lengths, repeated caller-owned checkpoints, exchanged input buffers,
individual size queries, destination overlap, and unchanged outputs on capacity,
shape, bounds and domain failures. Inactive invalid operations are not evaluated.
Emitting the same input types obtained at different extents gives identical
source bytes; emitted recurrence and array work retain runtime loops.

`aggregate.jl --primal-only` completed the maintained C++ → LLVM → LLVM-CBE
export, then compiled the generated header's caller and implementation as
separate C11 units with GCC 15.2.0. The linked program printed:

```text
aggregate C ABI checks passed
```

Tools: clang/opt 21.1.8; maintained LLVM-CBE build reporting LLVM 22.1.2,
binary SHA256 `0ed9e6792a409a3b772dbc06ba1d6caf9dfef833938bb967916f36e45ebc0b98`.
The export manifest records every command, tool hash and artifact hash.
Generated `kernel.c` SHA256:
`a57c101827f535a8eeb821786e82a6a75847cb020ae3b9d79227d712e620edaa`.
Generated `kernel.h` SHA256:
`44aadcc7062f11454c18a7b7c63ea11f3ca502a51e2f10f0858c3dd833e0e884`.

Native Enzyme ordinary reverse passed seven cases at theta=2: derivative 5
on the inactive branch at n=0,1,7,32, and 8.5 on the active branch at n=1,7,32.
Enzyme.jl was `0e8cd7b8a8715356187c1fe13138c8fce29083fd` (0.13.222), using
its declared native dogfood build. Compiled reverse with native dogfood
`fb66e8f3d71e82eebdf7c1a918cf1975a0cf775d` for LLVM 21 fails before CBE,
in type analysis of the record pointer's `ptrtoint`. No compiled derivative
result is claimed. See [the backend-only reproduction](../repro_cpp_aggregate_pointer.md)
and Enzyme snag `static-reverse-r-75d2d73e`; the full harness remains a required
acceptance check after the backend repair.

Retained producer-host artifacts are under
`gordito:/home/niko/scratch/kb-agent-tmp/rk-portable-aggregate/`:
`ordinary-c-primal-20261203/` contains the successful export and C host output;
`ordinary-c-20261203/` contains the failed full reverse export;
`ptrtoint-evidence.zip` contains the reduced source, IR, error and replay commands
alongside the unreduced failing source and IR.
