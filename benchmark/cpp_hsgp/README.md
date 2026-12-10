# BRM HSGP C++ acceptance

`check.jl` compiles the existing BRM HSGP graphs and compares their values
and unconstrained gradients with native `AutoEnzyme(mode=Enzyme.Reverse)`.
It uses the ordinary static Enzyme pass, without runtime activity or a
derivative override. This is a consumer check outside the RK unit-test
environment; the compiler's small nested-array regressions live in
`test/test_cpp_nested_arrays.jl`.

The eight nonperiodic cases combine `:exp_quad`, `:matern12`, `:matern32`
and `:matern52` with fitted `c=` and fixed `domain=`. Each compiled library
is reused at three observation/basis sizes and changed numerical settings.
Two unconstrained vectors are checked at each size, including repeated
gradient calls and unchanged inputs. Emitted source and the test bridge
must be identical across these inputs. `models.jl` also retains the three
original reporter model blocks, including the periodic positive control.

Resolve this consumer project with the ecosystem's canonical resolver and
exact clean RK, RKPPL, BRM and Enzyme snapshots. The local acceptance setup
uses BRM `1b9f7fa193e5b04ad49efddf01f99c7124489d0c` and Enzyme.jl
`6ff5cd523e9f26f6db55324a64d2f79573a851a2`. Enzyme's declared native
library is `9dcddc174710568d70fc65d9d7668ac60137795b` (LLVM 15).

The C++ tools are `clang++-21` and `opt-21`. Set `RK_CPP_ENZYME_PLUGIN` to
the LLVM 21 plugin and, when Boost is outside the compiler's include path,
`RK_CPP_BOOST_INCLUDE` to its include directory. Eigen comes from
`Eigen_jll`. The acceptance plugin is native Enzyme
`49e1ca7aadc0ae1ec11e0b536b268ce069f7681b`, SHA-256
`483ff6e5a236ba466897ab69b5fe4c0c36e1ce27e7388e24c06e76a25962d9e8`.

Run with the resolved consumer environment:

```sh
julia --startup-file=no --project=benchmark/cpp_hsgp \
  benchmark/cpp_hsgp/check.jl /path/to/retained-output
```

The output directory retains the generated C++ and C headers, LLVM IR,
shared libraries and each static Enzyme compiler log. The Julia output
reports the loaded native Enzyme identity, plugin hash, source sizes and
maximum gradient errors. The test-only C bridge packs ABI fields from
`CppEntry` metadata; array contents, sizes and numerical settings are passed
at each call.
