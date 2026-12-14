# BRM random-walk C++ acceptance

`check.jl` retains the reported `rw(week)` model declarations: a dense response
with a Normal scale prior, and a range-valued response with the explicit
restricted Normal prior. The observation law is spelled as BRM 0.3.0
requires, one law per entry (`y .~ Normal.(mu, sigma)`). It compares
compiled values and unconstrained gradients with ordinary native Enzyme
reverse.

Each declaration runs with 25 observations across four weeks, 10 observations
in one week, 61 observations across nine weeks, and one observation in one
week. The one-week cases have no random-walk innovations. Each compiled
library is reused across those sizes; emitted source and C headers must stay
identical. Three unconstrained positions, repeated gradients and input
preservation are checked at each size. The test-only serializer packs recursive
C descriptors and materializes range values at the foreign-call boundary;
the bound Julia model retains its original inputs.

Resolve the consumer environment with the canonical ecosystem resolver and
clean, exact RK, RKPPL, BRM and Enzyme snapshots. The accepted run uses BRM
0.3.0 (`90eb261ed865e1aaf6a6177853ea8981d97fbdaf`) in BRM's own test
environment (`julia --project=test test/setup_env.jl` in that checkout): RK
0.1.704 (`fbc66da9a453bd4165f08b5c5890e937013fa340`), RKPPL 0.1.411
(`3ab017e69e899b2ec08d5d3f9f1621325dfbe725`) and Enzyme.jl dogfood
`0b1958ee91c595a01e94d7d53bb948f3726fc9ba`, whose declared native library is
`53a4fcd81ca376541eefbefbdab3ee4e3a13fd47` (LLVM 15). BRM 0.3.0 does not admit
RK 0.2, so this check runs on RK 0.1.704 until a BRM release does.

Set `RK_CPP_ENZYME_PLUGIN` to an LLVM 21 static Enzyme plugin of libEnzyme
`f9225657e64b02071fd140272d7f8631feee9e44` or later and use `clang++-21` and
`opt-21` (or set `RK_CPP_ENZYME_CLANG` and `RK_CPP_ENZYME_OPT`). The accepted
plugin has SHA-256
`f7d81922f983180e42eac23f885d09133b48cedebca9d14ebe301107977c57c2`.
Eigen headers come from `Eigen_jll`; set `RK_CPP_BOOST_INCLUDE` if Boost is
outside the compiler's normal search path.

Run from the resolved consumer environment:

```sh
julia --startup-file=no --project=benchmark/cpp_rw \
  benchmark/cpp_rw/check.jl /path/to/retained-output
```

The output directory retains generated C++, C headers, LLVM IR, shared
libraries and static Enzyme diagnostics. The Julia output reports loaded
package paths and versions, the native Enzyme build, plugin hash, source
sizes and observed value/gradient differences. No runtime activity or
handwritten derivative rule is used. This does not test exported C or Wasm.

With the pins above all 284 checks pass. The largest value difference from
native Enzyme reverse is `2.8e-14` (61 observations) and the largest gradient
difference `8.9e-16`. The two declarations give the same values: the range
response reaches C++ as the same contiguous vector, and the restricted prior
on the positive scale lowers to the same density.

## Static reverse reproducer

`static_reverse.cpp` freezes the emitted dense-response unit from RK
`a5173a7a6b969ae699275c909686d571da058e19`. It is a standalone backend
reproducer requiring only C++17 standard headers, without Julia or RK:

```sh
clang++-21 -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm \
  benchmark/cpp_rw/static_reverse.cpp -o /tmp/rw.ll
opt-21 -load-pass-plugin="$RK_CPP_ENZYME_PLUGIN" \
  -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S /tmp/rw.ll -o /tmp/rw.e.ll
```

The unit stores a constant integer-row pointer into a call-owned handle
array. Plugins of libEnzyme `49e1ca7a` and
`8c0a239e41bf6d54b7042c6f85a19bfe58911cae` refuse that store with
`Mismatched activity`; `f9225657` differentiates it.
