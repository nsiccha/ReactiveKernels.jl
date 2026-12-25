# Static Enzyme through Eigen's Cholesky factorization (before libEnzyme a3d684b9)

`cpp_source(...; runtime = :portable)` translates `rk_cholesky_lower` to
Eigen's in-place `LLT<Ref<MatrixXd>, Lower>` (`packages/ReactiveKernelsCpp/src/cpp_linalg.jl`). Static
Enzyme differentiates that factorization from libEnzyme `a3d684b9` on.
`llt_inplace.cpp` is the backend-only reproducer: it differentiates half the
log-determinant of a 3 × 3 matrix through the same in-place `LLT` over a copy
of the lower triangle, and checks the result against `inv(A) / 2`. It uses
only Eigen and Enzyme.

```sh
benchmark/cpp_eigen_enzyme/run.sh benchmark/cpp_eigen_enzyme/llt_inplace.cpp \
  /path/to/eigen3 /path/to/LLVMEnzyme-21.so
```

With Eigen 5.0.1 (Eigen_jll 5.0.1+0), clang and opt 21.1.8 and the dogfood
libEnzyme `8d0630fb` plugin, the Enzyme pass stops (exit 1) in Eigen's
`llt_inplace<double, Lower>::unblocked`:

```
Enzyme: Cannot deduce type of integer   %22 = getelementptr inbounds nuw i8, ptr %4, i64 40
```

The same pass differentiated Eigen's triangular solves exactly. Enzyme snag
`static-enzyme-ei-246a6a7a` reported the failure. libEnzyme `a3d684b9`
replays a store of zero into the shadow of an object the reverse remakes
in each loop iteration without asking its type, differentiates the sign-bit
mask of Eigen's packet `abs` as `fabs`, and keeps the stores into such an
object where the replay of a split reverse reads it. On 2026-12-09 its LLVM
21 plugin (SHA256
`13762a90625af861702369a77038beb6971e695750e97b3eabdda3871c7af73e`) printed,
with the same Eigen, clang and opt,

```
static Enzyme pass exit=0
max |gradient - reference| = 0.000e+00
```

and the `8d0630fb` plugin still stopped as above. The test `la_cholesky_loss`
in `packages/ReactiveKernelsCpp/test/test_cpp_linear_algebra.jl` compares both C++ gradients of a kernel
that calls `rk_cholesky_lower` with native Julia's.
