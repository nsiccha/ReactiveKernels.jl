# BRM random-walk C++ acceptance

`check.jl` retains the reported `rw(week)` model declarations: a dense response
with a Normal scale prior, and a range-valued response with the explicit
restricted Normal prior. It compares compiled values and unconstrained
gradients with ordinary native Enzyme reverse.

Each declaration runs with 25 observations across four weeks, 10 observations
in one week, 61 observations across nine weeks, and one observation in one
week. The one-week cases have no random-walk innovations. Each compiled
library is reused across those sizes; emitted source and C headers must stay
identical. Three unconstrained positions, repeated gradients and input
preservation are checked at each size. The test-only serializer packs recursive
C descriptors and materializes range values at the foreign-call boundary;
the bound Julia model retains its original inputs.

Resolve the consumer environment with the canonical ecosystem resolver and
clean, exact RK, BRM and Enzyme snapshots. The resumed acceptance uses BRM
`064aa95a0f6288ae52c3b1f8c0f4f3069d63cf8e` and Enzyme.jl dogfood
`3f3e70f47ba7aaa26b7ad78c28ae74422ac510a9`. Enzyme's declared native
library is `67292cb8ffc9d720016e3a71ea35890855a74f12` (LLVM 15).

Set `RK_CPP_ENZYME_PLUGIN` to a matching LLVM 21 static Enzyme plugin and use
`clang++-21` and `opt-21` (or set `RK_CPP_ENZYME_CLANG` and
`RK_CPP_ENZYME_OPT`). The acceptance plugin is published native Enzyme
`49e1ca7aadc0ae1ec11e0b536b268ce069f7681b`, SHA-256
`483ff6e5a236ba466897ab69b5fe4c0c36e1ce27e7388e24c06e76a25962d9e8`.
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
