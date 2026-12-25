# BRM HSGP C++ acceptance

`check.jl` compiles the existing BRM HSGP graphs and compares their values
and unconstrained gradients with native `AutoEnzyme(mode=Enzyme.Reverse)`.
It uses the ordinary static Enzyme pass, without runtime activity or a
derivative override. This is a consumer check outside the RK unit-test
environment; the compiler's small nested-array regressions live in
`packages/ReactiveKernelsCpp/test/test_cpp_nested_arrays.jl`.

The eight nonperiodic cases combine `:exp_quad`, `:matern12`, `:matern32`
and `:matern52` with fitted `c=` and fixed `domain=`. Each compiled library
is reused at three observation/basis sizes and changed numerical settings.
Two unconstrained vectors are checked at each size, including repeated
gradient calls and unchanged inputs. Emitted source and the test bridge
must be identical across these inputs. `models.jl` also retains the three
original reporter model blocks, including the periodic positive control.
Their observation law is spelled as BRM 0.3.0 requires, one law per entry
(`y .~ Normal.(mu, sigma)`).

Resolve this consumer project with the ecosystem's canonical resolver and
exact clean RK, RKPPL, BRM and Enzyme snapshots. The accepted run uses the
environment and the LLVM 21 plugin named in
[`../cpp_rw/README.md`](../cpp_rw/README.md): BRM 0.3.0 with RK 0.1.704,
because BRM 0.3.0 does not admit RK 0.2.

The C++ tools are `clang++-21` and `opt-21`. Set `RK_CPP_ENZYME_PLUGIN` to
the LLVM 21 plugin and, when Boost is outside the compiler's include path,
`RK_CPP_BOOST_INCLUDE` to its include directory. Eigen comes from
`Eigen_jll`.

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
