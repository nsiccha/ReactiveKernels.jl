# Static Enzyme and RK's generated C++ rule adapters

`cpp_source` translates a call of an owned `derivative_rule` into a generated
function and registers its augmented forward and reverse passes with static
Enzyme (`src/cpp_rules.jl`). This folder records the static-Enzyme ABI
findings behind that design and the adapter's measured cost.

The historical results below used clang++-21, opt-21 and static libEnzyme `6290f193` for LLVM 21
(`LLVMEnzyme-21.so`, sha256
`2a4a40ec604f6915e372b75ba57f66e93debb215c0c7ede74b997b1ada60d05b`).
`run.sh <case.cpp> <LLVMEnzyme-21.so>` builds and runs one reproducer.

## ABI

- Static Enzyme reads `void* __enzyme_register_gradient_<f>[3]` only when the
  `preserve-nvvm` pass runs before `enzyme`. A plain `-passes=enzyme` pipeline
  ignores the registration and differentiates the primal.
- The pointer form works: pointer and `int64_t` arguments, a `void` result
  written through a pointer, and a heap tape (`arr.cpp`). A constant pointer
  argument gets the primal pointer as its shadow, so the reverse adds a
  cotangent only where the shadow is a different address. RK's adapters use
  this form, passing a floating-point scalar input by pointer to a copy.
- Floating-point arguments by value fail in three cases (Enzyme snag
  `static-enzyme-c-80a1b07f`):
  - a constant argument (`case_two_const.cpp`): the module fails verification;
  - three or more inputs (`three_active.cpp`): the reverse returns through
    sret, which is rejected;
  - two `float` inputs (`f32_two.cpp`): the `<2 x float>` return asserts.
- A registered rule called inside a function that Enzyme differentiates in
  split mode, with a constant argument, aborts
  (`AdjointGenerator.h` `argsInverted[i] == DUP_NONEED`; `arr_status.cpp`;
  without the registration, `arr_status_noreg.cpp` differentiates correctly).
  RK's portable export has this shape. This failure was repaired in libEnzyme
  `1150858c`; the current adapter test checks the portable gradient normally.
  The gamma acceptance record in `../gamma_rule_acceptance/record.txt` uses
  `640ddd66`, which includes that repair, and covers scalar rules as well.

## Cost against ordinary static Enzyme

`adapter_timing.sh` times one gradient of each test program with the rule's
registration and without it, where static Enzyme differentiates the rule's
primal instead. Median of 15 repetitions on gordito, one CPU, host load about
40 on 32 CPUs (1 December 2026).

| Program | n | Adapter (ns) | Ordinary Enzyme (ns) | Ratio |
| --- | ---: | ---: | ---: | ---: |
| `adapter_wss` | 16 | 48.7 | 29.9 | 1.63 |
| `adapter_wss` | 128 | 246.1 | 181.9 | 1.35 |
| `adapter_wss` | 1024 | 1807.3 | 1355.0 | 1.33 |
| `adapter_wss` | 8192 | 28182.9 | 10693.6 | 2.64 |
| `adapter_plate` | 16 | 67.3 | 45.0 | 1.50 |
| `adapter_plate` | 128 | 290.6 | 221.6 | 1.31 |
| `adapter_plate` | 1024 | 2164.7 | 1767.9 | 1.22 |
| `adapter_plate` | 8192 | 18925.9 | 28065.5 | 0.67 |

Neither test rule's reverse is cheaper than the reverse Enzyme derives from
its primal. The adapter adds a noinline call, one heap tape, and a copy of
every residual the reverse reads, input arrays included, because Enzyme does
not protect memory a custom rule's pointer arguments reach. At n = 8192 the
`adapter_wss` tape is 128 KiB, at glibc's default mmap threshold. The adapter
pays where a rule's reverse is algorithmically cheaper than differentiating
its primal, such as an implicit-function derivative in place of a recorded
iterative solve.
