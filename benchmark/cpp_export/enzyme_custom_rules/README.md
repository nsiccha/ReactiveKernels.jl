# Static Enzyme and RK's generated C++ rule adapters

`cpp_source` translates a call of an owned `derivative_rule` into a generated
function and registers its augmented forward and reverse passes with static
Enzyme (`packages/ReactiveKernelsCpp/src/cpp_rules.jl`). This folder records the static-Enzyme ABI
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
- The tape is whatever the augmented forward returns; Enzyme caches it and
  passes it to the reverse as its last argument. One `double` returned by
  value works (`scalar_tape.cpp`), and a `void` augmented forward has no tape.
  A struct of scalars returned by value works from libEnzyme `d446e665`
  (native `dogfood` line; Enzyme snag `static-c-custom-1a9b45fd`) in every
  C-ABI form: two doubles split into two registers (`struct_tape_two.cpp`),
  three returned through sret and passed to the reverse `byval`
  (`struct_tape_three.cpp`), and two floats packed into one register. Earlier
  builds stop opt: with `9b12ed29`, two doubles are read as {tape, primal}
  and opt traps, and three break the constant-argument wrapper
  (`Attribute 'readonly' applied to incompatible type!`). RK's adapters
  return no tape, one scalar residual by value, a struct of several scalar
  residuals by value, or a heap block for any other residuals (a vector or
  an integer among them).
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
its primal. The adapter adds a noinline call, one heap tape (both rules read
several residuals), and a copy of every residual the reverse reads, input
arrays included, because Enzyme does not protect memory a custom rule's
pointer arguments reach. At n = 8192 the
`adapter_wss` tape is 128 KiB, at glibc's default mmap threshold. The adapter
pays where a rule's reverse is algorithmically cheaper than differentiating
its primal, such as an implicit-function derivative in place of a recorded
iterative solve.

## Scalar tape by value

`tape_timing.jl` writes `l1pe.cpp`, a sum of `rk_log1pexp` over a vector: one
registered call per element, whose reverse reads one scalar residual.
`tape_timing.sh <dir> <plugin> l1pe` times one gradient with the registration
and without it and counts its mallocs (`malloc_counter.cpp`). Before RK 0.1.532 the adapter
copied that scalar into a heap tape; since, it returns it by value. Median of
the medians of three runs of 21 rounds of 2000 gradients, gordito, one CPU,
host load about 31 on 32 CPUs (5 December 2026), libEnzyme `9b12ed29`
(sha256 `360900657d2c25db1cc295f260c37b40f8c8544d02fc06fc43d82c3efa7ef565`).
Ordinary Enzyme pools the unregistered builds of both emissions.

| n | Heap tape (ns) | Scalar tape (ns) | Ordinary Enzyme (ns) | Mallocs per gradient |
| ---: | ---: | ---: | ---: | --- |
| 10 | 319.5 | 188.7 | 196 | 22, 12, 12 |
| 100 | 5523 | 2582 | 2774 | 202, 102, 102 |
| 1000 | 54318 | 25382 | 30040 | 2002, 1002, 1002 |

The heap tape added one malloc/free pair per call and made the rule 1.6 to 2
times as slow as ordinary Enzyme; the scalar tape allocates nothing of its
own and is as fast as ordinary Enzyme within this host's noise. The remaining
n + 2 mallocs are ordinary Enzyme's, the same with and without the rule.
Gradients match the logistic function to 2.2e-16 in every build.

## Struct tape by value

`tape_timing.jl` also writes `affl.cpp`, a sum of
`rk_affine_logistic(-1, 2, q[i])`: one registered call per element, whose
reverse reads three scalar residuals (the partials in `lo`, `hi` and `u`).
`tape_timing.sh <dir> <plugin> affl` times it. Before RK 0.1.538 the adapter
copied the three partials into a heap tape; since, it returns them as a
struct by value. The heap emission is RK 0.1.535's, and every build uses
libEnzyme `d446e665` for LLVM 21. Median of the medians of three runs of 21
rounds of 2000 gradients, gordito, one CPU, host load about 25 to 30 on 32
CPUs (5 December 2026). Ordinary Enzyme pools the unregistered builds of both
emissions.

| n | Heap tape (ns) | Struct tape (ns) | Ordinary Enzyme (ns) | Mallocs per gradient |
| ---: | ---: | ---: | ---: | --- |
| 10 | 71.7 | 42.5 | 89.3 | 11, 1, 1 |
| 100 | 1494 | 398 | 869 | 101, 1, 1 |
| 1000 | 15749 | 4085 | 7850 | 1001, 1, 1 |

The struct tape allocates nothing of its own: the remaining malloc is
ordinary Enzyme's, the same with and without the rule. It is 1.7 to 3.9 times
as fast as the heap tape, about 11.7 ns less per call at n = 1000, and about
twice as fast as ordinary Enzyme, which differentiates the rule's primal.
Gradients match the exact partial to 2.2e-16 in every build.

## Result slot in split mode

A rule's generated primal writes its result through a pointer, and static
Enzyme hands that pointer to the reverse pass. Where Enzyme differentiates
the calling function in split mode (an augmented forward and a separate
reverse, as for a portable export whose caller reads the status), every
stack slot the reverse receives is kept on the heap until the reverse: one
`malloc` and `free` per gradient for each slot, although the reverse never
reads the result's primal. Before RK 0.1.541 each rule call had a slot of
its own; since, the calls in one function share one slot per result
type (`packages/ReactiveKernelsCpp/src/cpp_rules.jl`, "Result slot"). `test_cpp_scalar_rule_adapters.jl`
checks that an export with three calls keeps one slot on the heap, where it
kept three before.

EpiNow2's count-normaliser layout (snag `registered-rules-b741a924`) has 178
rule calls in nine generated functions, 28 of them in its split-mode density
`gp_staged`. Its emission with a slot per call (RK `93191f52`), rebuilt
with every slot shared (the same text transformation, checked against the
emitter on its test sources), libEnzyme `d446e665`, gordito, host load about
6 on 32 CPUs (5 December 2026):

| Fixture | Mallocs, slot per call | Shared slot | No registrations | Time, shared / per call |
| --- | ---: | ---: | ---: | ---: |
| `rep3_poisson_gp_off` | 158 | 133 | 135 | 0.946 (0.943–0.957) |
| `gt2_rep2_nb2_matern32` | 171 | 146 | 148 | 0.972 (0.969–0.979) |
| `all_composed_SE_length100_basis16` | 234 | 209 | 211 | 0.993 (0.989–0.996) |
| `all_accumulated_SE_length100_basis16` | 276 | 251 | 253 | 0.993 (0.990–1.001) |

The time is the median paired per-round ratio over six interleaved repeats
of five rounds, with its 95% interval; one gradient takes 8 to 25 µs. The
promoted slots in `augmented_gp_staged` fall from 30 to 5, and its 354
developer-point values and gradients are bit-identical to the slot-per-call
build's. The shared slot is written by data-only calls as well, which ran
their augmented forward and reverse before too, so it adds no rule calls.
