# Enzyme reverse through a frozen {data, length} pair

`repro_enzyme_frozen_owned_pair.ll` is a backend-only reproduction with no RK
dependency. A function returns a fresh heap array as a `{ptr, i64}` pair. The
caller freezes the pair, stores the active `x` into the array in a later block
and returns the square of the stored value, so the derivative at 1.5 is 3.
Its `main` returns 0 exactly when that derivative is 3.

Clang `-O2` leaves such a freeze in RK's portable C++. A kernel allocates an
array with `rk_cpp::filled`, which returns `{nullptr, 0}` on an error path,
and a later loop writes into it, for example `out = zeros(length(c))` written
from another array the kernel owns. When the call to `rk_cpp::filled` stays
out of line, as it does in a large kernel, the loop vectorizer compares the
data pointer with the other array's at run time. The InstCombine run after it
then freezes the whole returned pair (`freeze { ptr, i64 }`), and the loop's
stores reach the data through that freeze. With `-fno-vectorize` clang leaves
no such freeze. `packages/ReactiveKernels/test/test_value_and_gradient.jl` compiles an
`ad_value_and_gradient_kernel` sub-kernel of this shape at `-O2`, with
`-mllvm -inline-threshold=25` so that its small kernel keeps the call out of
line too, and checks that the freeze is there. With clang 21.1.8 that kernel
keeps the call out of line, and freezes the pair, at thresholds up to 90 since
RK 0.1.565 made `rk_cpp::filled` a single allocation, and up to 150 before.

On 2026-12-06, `opt-21` (Ubuntu LLVM 21.1.8) with a Release LLVM 21 plugin
built from native Enzyme dogfood `d446e66557f6cdb37fce2f3e4f5267a171b77884`
(SHA256 `5ee5821efb043d421ee4bc6ab15e15d6c2b2b04ceceb16c2545cf88734be5004`)
aborted:

```
GradientUtils.cpp:7947: llvm::Value* GradientUtils::invertPointerM(llvm::Value*, llvm::IRBuilder<>&, TypeTree): Assertion `0 && "cannot find deal with ptr that isnt arg"' failed.
oval=  %a = call { ptr, i64 } @filled(i64 %n) #6 icv=0
```

The use analysis answered the shadow query for the freeze from the generated
`Freeze` derivative rule, which describes only a floating-point derivative.
So it dropped the call's shadow return, which the reverse pass of the store
then needed. With the freeze and the store in one block, the same build
reports `Shadow of instruction is not phi` instead.
Tracking: Enzyme snag `differentiate-re-175fe554`.

Run from a fresh artifact directory, setting `SOURCE` to the absolute path of
this directory's `.ll` file and `ENZYME_PLUGIN` to the LLVM 21 plugin:

```sh
opt-21 -load-pass-plugin="$ENZYME_PLUGIN" -passes=preserve-nvvm,enzyme \
  -S "$SOURCE" -o derivative.ll
printf 'int enzyme_const;\n' > enzyme_const.c
clang-21 derivative.ll enzyme_const.c -o derivative
./derivative
```

Native Enzyme `cb5597b1` repairs both gaps, in `DifferentialUseAnalysis.cpp`
and in the generated reverse rules. On 2026-12-06 the same commands with an
LLVM 21 plugin built from `a17a6bea`, whose code is identical to `5cc55d77`
(SHA256 `b6f9acf9423f934264cea769707008d7447595d2ef0701f5f3c747cd3c0d5a3b`),
differentiated the file and `./derivative` exited 0. Keep the freeze and the
ordinary differentiation request intact.
