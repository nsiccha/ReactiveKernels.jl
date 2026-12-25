# Enzyme gives a registered rule an undefined shadow in split mode

`repro_enzyme_rule_undefined_shadow.cpp` is a backend-only reproduction: it
needs neither Julia nor ReactiveKernels. Its gradient is silently zero.

A rule registered through `__enzyme_register_gradient_<f>` serves every
combination of active arguments. Enzyme passes a constant pointer argument its
own primal pointer as the shadow, so the augmented forward finds the active
arguments by comparing each shadow with its primal. The rule here is called
from a function that is not inlined, which Enzyme differentiates in split mode,
and its argument and result are local slots of floats. Enzyme makes the shadows
of such slots only in the reverse pass (`computeForwardingProperties` in
`GradientUtils.cpp`) and calls the augmented forward with

```llvm
call ptr @scaled_augment(ptr %4, ptr undef, ptr %5, ptr undef)
```

Clang declares these parameters `noundef`, so the call is undefined behavior
whatever the rule does with the address. After inlining, LLVM folds
`zext (icmp ne ptr undef, %s)` to 0 and the rule takes its inactive case.

On 2026-12-24, clang/opt 21.1.8 (Ubuntu) printed

```
0 0 (exact 900 360) WRONG
```

at `-O1` and `-O2` before Enzyme, with LLVM 21 plugins built from native Enzyme
dogfood `514576d1` (SHA256
`08941c9e66ed4b12df90cb4ffb1ce65ec9e34378499b4827e12089188ec26cc2`) and from
upstream `main` `2096b78b`. At `-O0` and `-O3` no undefined shadow is emitted
for this program and the result is right.

`cpp_source`'s adapters for rules with a vector result choose their derivative
case by this comparison (`_cpp_rule_vector_functions!` in `packages/ReactiveKernelsCpp/src/cpp_rules.jl`),
so exported gradients can be wrong. LLVM folds the bit of the rule's first
input to 0 (inactive) and the bit of a second input to 2 (active). With a rule
`r(s, x)` and its result `s .* x`, ReactiveKernels 0.2.290 and
`y = sum(r(q[1] * q[2], w) .* w) + q[2]` at `q = (2, 5)`, `w = (1, 2)`, the
portable export gave the gradient `(0, 1)` instead of `(25, 11)`. The same
model with the rule's inputs in the order `(x, s)` was exact, by luck. In the
exceptions runtime the same loss needs a caller that uses the value again,
such as its square. Replacing the comparison in the emitted text by its true
value made every failing build exact.

Tracking: Enzyme snag `registered-c-rul-cb06356e`. Keep the comparison in the
rule: replacing it routes around the defect (CONTRIBUTING, "Derivative
authority").

Run from a fresh artifact directory, setting `SOURCE` to the absolute path of
this directory's `.cpp` file and `ENZYME_PLUGIN` to the LLVM 21 plugin:

```sh
clang++-21 -std=c++17 -O2 -S -emit-llvm "$SOURCE" -o primal.ll
opt-21 -load-pass-plugin="$ENZYME_PLUGIN" -passes=preserve-nvvm,enzyme,preserve-nvvm-end \
  -S primal.ll -o derivative.ll
opt-21 '-passes=default<O2>' derivative.ll -o optimized.bc
clang++-21 optimized.bc -o derivative
./derivative
```
