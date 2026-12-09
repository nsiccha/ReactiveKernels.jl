# C++ linear algebra

This guide continues [C++ translations](cpp-translations.md): matrix
products, Cholesky factors, triangular solves, QR factorizations and
symmetric eigendecompositions in emitted C++ (ReactiveKernels 0.1.583 and
later). They are the linear-algebra calls [JAX translations](jax-translations.md)
covers, with Julia's results and errors.

## Products

`M * N`, `transpose(M) * v`, `transpose(M) * N`, `M * transpose(N)` and
`Matrix(transpose(M))` of real matrices and vectors emit loops; `adjoint` and
postfix `M'` are the same for real matrices. Matrices, and so these products,
need the portable runtime (`runtime = :portable`). Each entry sums
its products in index order from zero, as LinearAlgebra's generic methods do;
native Julia calls BLAS, so values agree to rounding. A triangular operand's
zero half is skipped, as in Julia's triangular products, so an infinite or
NaN entry of the other operand that only meets those zeros adds no NaN.
Mismatched sizes are a `DimensionMismatch`. A transposed matrix is read in
place as an operand of `*` and `\`; to keep one in a local, copy it with
`Matrix(transpose(M))`. A product of two transposed matrices raises
`CppEmissionError`.

## Factorizations and solves through Eigen

The portable runtime translates these calls with
[Eigen](https://eigen.tuxfamily.org), a header-only C++ library. Statuses
name the exception Julia 1.10 raises natively:

- `rk_cholesky_lower(A)`: the lower Cholesky factor, reading only the lower
  triangle of `A`, as natively. A matrix that is not square is status 1
  (`ArgumentError`). A pivot that is not positive, NaN included, is status 4
  (`PosDefException`).
- `LowerTriangular(A)` and `UpperTriangular(A)`, and their solves
  `L \ b` and `L \ B` with a vector or matrix right-hand side. A transposed
  factor solves in place: `transpose(L) \ (L \ b)` solves with
  `L * transpose(L)` without copying `L`. A right-hand side with other rows
  is status 1 (`DimensionMismatch`), a zero on the diagonal status 4
  (`LAPACKException`). The solution has the element type Julia promotes to,
  `Float64` or `Float32`.
- `Symmetric(A)` and `Symmetric(A, :L)`: the upper (default) or lower
  triangle and its mirror image.
- `F = qr(A)` of a real matrix, read as `F.R` and `Matrix(F.Q)`, or
  destructured as `(Q, R) = qr(A)`. For an `m × n` matrix, `Matrix(F.Q)` has
  `min(m, n)` orthonormal columns and `F.R` is `min(m, n) × n`; the signs are
  LAPACK's, so they match native Julia to rounding. Julia's `F.Q` is an
  implicit square operator: it is translated only through `Matrix(F.Q)`. A
  matrix with columns and no rows is status 1, as natively. Pivoted `qr` is
  not translated.
- `eigen(Symmetric(A))`, with `F.values` ascending and orthonormal columns
  in `F.vectors`, and `eigvals(Symmetric(A))`. An eigenvector's sign, and the
  basis within a repeated eigenvalue's eigenspace, are Eigen's choice, as
  they are LAPACK's natively: compare reconstructed matrices or eigenspace
  projectors. A non-finite entry is status 1 (`ArgumentError`), and an
  eigensolver that does not converge status 4.

PPL's covariance factor `_cholesky_lower(A, failure)` is translated too: a
failed pivot gives the status of its `failure` exception.

A triangular or symmetric value is fresh storage holding the matrix it
represents: zeros in a triangle's other half, a symmetric matrix's mirrored
entries. Julia's wrappers share their parent's memory, so writing an entry of
one raises `CppEmissionError`. As a WANT it crosses the C ABI as that dense
matrix. A dense `A \ b`, `eigen` of a matrix not wrapped as `Symmetric` and
`F.Q` used other than through `Matrix(F.Q)` raise `CppEmissionError`.

## Building with Eigen

A source with one of these calls includes `<Eigen/Cholesky>`, `<Eigen/QR>`
and `<Eigen/Eigenvalues>`, so compiling it needs Eigen's headers, for example
`c++ -std=c++17 -fno-exceptions -isystem /path/to/eigen3 -c kernel.cpp`
(tested with Eigen 5.0.1, the Eigen_jll artifact's `include/eigen3`). The
emitted source keeps Eigen's Mozilla Public License 2.0 notice. Keep it when
distributing the source.

The [exporter's](cpp-bindings.md) WebAssembly object
(`export.py --target wasm32-wasip1 --isystem /path/to/eigen3`) builds with
Eigen, which has no WebAssembly SIMD code, so the module uses scalar
arithmetic there. Its C output does not build yet: for the cache prefetches
in Eigen's matrix kernels llvm-cbe writes calls of an `LLVM_PREFETCH` it never
defines, so `kernel.c` does not compile, and it stops at the x86 SIMD
intrinsics of a QR or eigendecomposition unless they are turned off with
`--define EIGEN_DONT_VECTORIZE`. Code that compiles the emitted C++ itself,
such as an R package with the [R bindings](cpp-bindings.md), needs only
Eigen's headers on its include path.

Eigen allocates its own working storage. When such an allocation fails, Eigen
calls C++'s `operator new` for an impossible size, which ends the process: the
portable runtime returns status 5 only for its own allocations. A WebAssembly
module therefore links the C++ ABI library that defines `operator new`, after
libc: `--link-input .../lib/wasm32-wasip1/noeh/libc++abi.a` with the
[exporter](cpp-bindings.md).

## Gradients

Static Enzyme differentiates the products, the triangular solves and the
Cholesky factorization, matrices included: a [C++ gradient entry](cpp-gradient.md)
of a kernel that calls them builds, and its gradient agrees with native
Julia's to rounding. The Cholesky factorization needs libEnzyme `a3d684b9` or
later. Earlier builds stop the Enzyme pass in Eigen's
`llt_inplace<double, Lower>::unblocked` with `Cannot deduce type of integer`,
even when the factored matrix is constant (Enzyme snag
`static-enzyme-ei-246a6a7a`); `benchmark/cpp_eigen_enzyme/` reproduces it
without Julia. QR and eigendecompositions have no native ordinary derivative
to check a C++ gradient against; use them in code that is not differentiated.
