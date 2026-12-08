# Static Enzyme through Eigen's Cholesky factorization

`cpp_source(...; runtime = :portable)` translates `rk_cholesky_lower` to
Eigen's in-place `LLT<Ref<MatrixXd>, Lower>` (`src/cpp_linalg.jl`). Static
Enzyme cannot yet differentiate that factorization. `llt_inplace.cpp` is the
backend-only reproducer: it differentiates half the log-determinant of a 3 × 3
matrix through the same in-place `LLT` over a copy of the lower triangle, and
checks the result against `inv(A) / 2`. It uses only Eigen and Enzyme.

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

The same pass differentiates Eigen's triangular solves exactly. Enzyme snag
`static-enzyme-ei-246a6a7a` reports the failure. Until it is fixed, the C++
gradient of a kernel that calls `rk_cholesky_lower` does not build. The test
`la_cholesky_loss` in `test/test_cpp_linear_algebra.jl` is marked broken until
then.
