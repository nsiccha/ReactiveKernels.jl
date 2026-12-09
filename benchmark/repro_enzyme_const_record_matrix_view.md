# Enzyme reverse wrote into a constant matrix of a sub-kernel's record (before libEnzyme 8a4cb8fc)

`repro_enzyme_const_record_matrix_view.cpp` is a backend-only reproduction:
it needs neither Julia nor ReactiveKernels. It is the portable C++ that
ReactiveKernels 0.1.581 (`f584ac4e`) emits with `cpp_entry` for a kernel that
calls an `ad_value_and_gradient_kernel` sub-kernel twice on the same
`(x, data)`, followed by a driver. `data` is a record of constant toy data
whose last field is a 4×3 `Float64` matrix `M`; the sub-kernel's value is
`|M u|²` after two steps `u ← u + 0.1 M u` from `u = x`. Its `main` calls
the entry once and exits 0 exactly when both values equal the native one and
`M` is unchanged.

The sub-kernel's static Enzyme entry passes the record as one `enzyme_const`
pointer, `const std::tuple<…, rk_cpp::matrix_view<double>>*`, beside the
`enzyme_dup` workspace and active vector. That request has ordinary static
activity and no derivative written by RK. At `-O1` or `-O2`, clang copies the
matrix view out of the record with `llvm.memcpy` into a stack slot and passes
the slot as `const matrix_view&` to the out-of-line
`rk_cpp::matrix_vector(context&, const M&, const V&)`. Before libEnzyme
`8a4cb8fc`, Enzyme's activity analysis could not separate that slot from the
context's list of blocks that `release` returns to the active workspace, so
it held the slot active. The reverse pass then gave the slot a shadow and
filled it with `memcpy(shadow, <the enzyme_const record pointer>, 24)`: the
shadow view's data pointer was the caller's matrix, and the product's
reverse added `∂L/∂M` into it. `opt` printed no `Mismatched activity`
diagnostic.

On 2026-12-08, clang/opt 21.1.8 (Ubuntu) with LLVM 21 plugins built from
native Enzyme dogfood `71aa0424a5d613ca6910ad115e634f34b69de673` (SHA256
`b8255b37f0476f0ea407e2acf06e5fb37e0a0f6e53a5b6a3cc5a8f54ccd5114d`) and from
`ee46b407`, which is `8d0630fb` plus an allocation-pool change (SHA256
`ab68d95565bf6e5cbd972ffc7b2f8d62675e804dc5d775d1cbdc402c78dd0d4e`), printed

```
rc=0 v1=1.7922079491738281 v2=38.644242444934207 (native value 1.792207949173828) max|M_after-M_orig|=15.341681791230879
WRONG
```

The dogfood commits after `8d0630fb` (`71aa0424`, `04014321`, `3935fd78`)
do not change activity analysis of constant data. libEnzyme `8a4cb8fc`
(`2433105d` plus the repair) proves the copied slot constant and gives its
shadow a null pointer; where that proof does not reach, `opt` stops with
`Mismatched activity … This pointer leads to data of an enzyme_const
argument`. On 2026-12-09 a plugin built from it (SHA256
`567891552f0a2e2f255f5952eb04a8b4ad3ee540ec7bb239bd06259eec75cd12`) printed,
at `-O2` and at `-O1`,

```
rc=0 v1=1.7922079491738281 v2=1.7922079491738281 (native value 1.792207949173828) max|M_after-M_orig|=0
ok
```

and the `ee46b407` plugin still printed `WRONG` as above. Before the repair,
the same happened in EpiNow2's `@rkppl` model called through PreWarmupHMC's
four-chain start: the first chain's gradient was right and changed the
model's basis matrix, and the next chains returned `-Inf` and `NaN`. In that
larger program the corrupting copy sat inside a `.constplaces` retry, so
libEnzyme's constant-places proof ran and still did not cover the copied
slot.
Tracking: Enzyme snag `static-reverse-s-ca12c41c`; RK snag
`ad-vg-record-mat-eb39ffd0`.

Run from a fresh artifact directory, setting `SOURCE` to the absolute path of
this directory's `.cpp` file and `ENZYME_PLUGIN` to the LLVM 21 plugin (the
flags are `export.py`'s):

```sh
clang++-21 -std=c++17 -O2 -fno-vectorize -fno-slp-vectorize -fno-unroll-loops \
  -fno-builtin-fmax -fno-builtin-fmin -fno-exceptions -ffp-contract=off \
  -S -emit-llvm "$SOURCE" -o primal.ll
opt-21 -load-pass-plugin="$ENZYME_PLUGIN" -passes=preserve-nvvm,enzyme,preserve-nvvm-end \
  -S primal.ll -o derivative.ll
opt-21 '-passes=default<O2>' derivative.ll -o optimized.bc
clang++-21 optimized.bc -o derivative -lm
./derivative
```

`opt-21 … -enzyme-print-activity` shows the reason in its first screens:
`potential active store via pointer in memcpy` for the copy into the view's
slot. Keep the record pointer constant and the ordinary differentiation
request intact: flattening the record into separate arguments, or turning on
runtime activity, routes around the defect rather than repairing it
(CONTRIBUTING, "Derivative authority").
