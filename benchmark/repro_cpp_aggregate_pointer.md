# Enzyme reverse through output-record overlap checks

`repro_cpp_aggregate_pointer.cpp` is a backend-only reproduction with no RK
dependency. A C record holds a scalar and caller-owned array storage. Its
entry point checks that the destinations do not overlap before publishing
`theta^2` and `theta`. The caller sums them, so the value at 2 is 6 and the
ordinary reverse derivative is 5.

On 2026-12-03, clang/opt 21.1.8 with native Enzyme dogfood
`fb66e8f3d71e82eebdf7c1a918cf1975a0cf775d` compiled and ran the primal, but
Enzyme exited 1 with `Illegal updateAnalysis prev:{[-1]:Integer}` followed
by a pointer type tree at `%4 = ptrtoint ptr %1 to i64`.
Tracking: Enzyme snag `static-reverse-r-75d2d73e`.

Run from a fresh artifact directory, setting `SOURCE` to the absolute path
of this directory's `.cpp` file and `ENZYME_PLUGIN` to the LLVM 21 plugin:

```sh
clang++-21 -std=c++17 -O2 -DPRIMAL_ONLY "$SOURCE" -o primal
./primal
clang++-21 -std=c++17 -O2 -fno-vectorize -fno-slp-vectorize -fno-unroll-loops \
  -S -emit-llvm "$SOURCE" -o primal.ll
opt-21 -load-pass-plugin="$ENZYME_PLUGIN" -passes=preserve-nvvm,enzyme \
  -S primal.ll -o derivative.ll
clang++-21 derivative.ll -o derivative
./derivative
```

The last two commands were not reached with the failing build. The plugin's
SHA256 was `c74083082029bfcf7c1d81f5af387b444e2d08fe24b9a50a4cdf8dede9911687`.

Native Enzyme `2d4e6132` repairs this (enzyme-use, "C and C++ static Reverse:
`Illegal updateAnalysis` at an output-address check"). On 2026-12-04 the same
commands with a Release LLVM 21 plugin built from native dogfood
`8778f07bdf3e94f47ef167362e21b0902c23b0fd`, which contains it (SHA256
`84f793c1ebbeee2b82de01610f0714b5ab370cb7a81a0bcaf669b9fb194c0409`), compiled,
ran and passed both assertions: loss 6 and derivative 5 at 2. The full
aggregate harness then passed too ([aggregate_acceptance.md](cpp_export/aggregate_acceptance.md)).
Keep the address guards and ordinary differentiation request intact.
