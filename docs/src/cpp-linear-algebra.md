# C++ linear algebra

This guide continues [C++ translations](cpp-translations.md): matrix
products, Cholesky factors, triangular solves, QR factorizations and
symmetric eigendecompositions in emitted C++ (ReactiveKernels 0.1.583 and
later). They are the linear-algebra calls [JAX translations](jax-translations.md)
covers, with Julia's results and errors.

## Products

Products of dense arrays of the same `Float64` or `Float32` element type call
Eigen: `M * v`, `transpose(M) * v`, `transpose(v) * M`, `M * N`,
`transpose(M) * N`, `M * transpose(N)`, and `LowerTriangular(M) * v`,
`UpperTriangular(M) * v` and their transposes. They read column-major
storage directly and return fresh storage. Native Julia keeps its BLAS
product; reductions can round differently. Other element types, a triangle
times a matrix and `Matrix(transpose(M))` emit runtime loops. `adjoint` and postfix
`M'` are the same for real matrices. Matrices need the portable runtime
(`runtime = :portable`). A triangular operand's
zero half is skipped, as in Julia's triangular products, so an infinite or
NaN entry of the other operand that only meets those zeros adds no NaN.
Mismatched sizes are a `DimensionMismatch`. A product of two transposed
matrices raises `CppEmissionError`.

### Transposed arrays as values

`transpose(x)` or `x'` of a real vector or matrix `x` shares `x`'s storage, as
Julia's wrapper does, and is read in place. From 0.2.80 on it can be named by a
statement or a local, passed to a kernel, an `@traceable` helper or a
function, and returned by one that is called. `size`, `axes`, `length`,
indexing (`row[1, j]`, `X[i, j]`, `X[end]`), slices, `copy`, `collect` and the
reductions `sum`, `prod`, `maximum`, `minimum`, `all` and `any` read it with
Julia's results and bounds errors, and [`vcat` and `hcat`](cpp-arrays.md) join
it to other arrays:

```@example cpp-linear-algebra
using ReactiveKernels, ReactiveKernelsCpp, LinearAlgebra
@kernel basis(X, modes) = begin
    rows = plate(1:size(X, 1)) do i
        plate(1:length(modes)) do j
            sin(modes[j] * X[i, j])
        end
    end
    B = stack(rows; dims = 1)
end
@kernel at_point(point::Vector{Float64}, modes::Vector{Int64}) = begin
    B = basis(transpose(point), modes)
end
source = cpp_source(at_point; runtime = :portable)
prepare(at_point)([0.5, 1.0], [1, 2])
```

It has no C++ storage of its own, so a transposed array that is an output, a
tuple's element or the value of a conditional raises `CppEmissionError`, as
does writing its entries. Copy it there, with `permutedims(x)` or
`Matrix(transpose(M))`. A local keeps one transposed array. In the exception
runtime a local cannot name the transpose of an array the source may still
write, because that runtime's arrays do not share storage.

These products have three build choices. The default is
Eigen, with `<Eigen/Core>` on the include path. Defining
`RK_CPP_MATVEC_BLAS` selects native CBLAS (`gemv`, `gemm`, `trmv`); compile
with the CBLAS headers and link an LP64 BLAS library with `-lblas`. Define the
macro when compiling the primal to LLVM; for a gradient entry, run the usual
Enzyme step before linking the resulting object. The application
controls the library's thread count. Defining `RK_CPP_MATVEC_LOOP` selects
runtime loops without Eigen headers or BLAS. Do not define both options.

The [maintained exporter](cpp-bindings.md) selects the loop path for plain C
and Eigen for WebAssembly. `--matvec loop`, `--matvec eigen` or
`--matvec blas` makes the choice explicit; BLAS requires a native target.
This keeps C export of products available while Eigen's C-export
limitations below remain. The options also cover products in derivative
branches; factorizations still require Eigen.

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
  (`LAPACKException`). `b` may be an
  [identity matrix](dense-linear-algebra.md#Identity-matrices). The solution
  has the element type Julia promotes to,
  `Float64` or `Float32`.
- `rk_try_cholesky_lower(A)` and `rk_try_triangular_solve(L, b)`, whose
  [failure is a value](dense-linear-algebra.md) and sets no status.
- `rk_try_least_squares(A, b)`, and
  `rk_try_symmetric_eigen(A)`, `rk_try_svd(A)` and `rk_try_qr(A)` with
  [one order and sign](dense-linear-algebra.md#Factors-with-stated-signs)
  on every target and failure as a value.
- `Symmetric(A)` and `Symmetric(A, :L)`: the upper (default) or lower
  triangle and its mirror image.
- `F = qr(A)` of a real matrix, read as `F.R` and `Matrix(F.Q)`, or
  destructured as `(Q, R) = qr(A)`. For an `m × n` matrix, `Matrix(F.Q)` has
  `min(m, n)` orthonormal columns and `F.R` is `min(m, n) × n`; the signs are
  LAPACK's, so they match native Julia to rounding. Julia's `F.Q` is an
  implicit square operator: it is translated only through `Matrix(F.Q)`. A
  matrix with columns and no rows is status 1, as natively. Pivoted `qr` is
  not translated.
- `F = svd(A)`, read as `F.U`, `F.S` and `F.Vt`, with Eigen's signs.
- `eigen(Symmetric(A))`, with `F.values` ascending and orthonormal columns
  in `F.vectors`, and `eigvals(Symmetric(A))`. An eigenvector's sign, and the
  basis within a repeated eigenvalue's eigenspace, are Eigen's choice, as
  they are LAPACK's natively: compare reconstructed matrices or eigenspace
  projectors. A non-finite entry is status 1 (`ArgumentError`), and an
  eigensolver that does not converge status 4.

In [`rk_cholesky_lower(A, failure)`](dense-linear-algebra.md#Let-a-sampler-reject-the-point)
a failed pivot gives the status of the `failure` exception.

A triangular or symmetric value is fresh storage holding the matrix it
represents: zeros in a triangle's other half, a symmetric matrix's mirrored
entries. Julia's wrappers share their parent's memory, so writing an entry of
one raises `CppEmissionError`. As a WANT it crosses the C ABI as that dense
matrix, and a HAVE of such a type takes one (ReactiveKernels 0.2.20 and later),
so a [data entry](cpp-data-split.md) can factor a matrix for another entry to
solve with. The caller passes both halves, as a WANT returns them.

A dense `A \ b`, `eigen` of a matrix not wrapped as `Symmetric` and
`F.Q` used other than through `Matrix(F.Q)` raise `CppEmissionError`.

## Building with Eigen

A source with a factorization or solve includes `<Eigen/Cholesky>`, `<Eigen/QR>`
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

Eigen allocates its own working storage. In WebAssembly, a panel for
matrix multiplication can exceed the default 64 KiB stack. From
ReactiveKernelsCpp 0.1.17, generated code sets
`EIGEN_STACK_ALLOCATION_LIMIT` to zero before including Eigen on that target
unless the build already defines it. Eigen then allocates dynamic work
buffers on the heap. When such an allocation fails, Eigen
calls C++'s `operator new` for an impossible size, which ends the process: the
portable runtime returns status 5 only for its own allocations. Eigen also
checks its arguments with assertions; the portable runtime checks every size
it passes Eigen first and returns the status of Julia's error, so these cannot
fail on its calls.

In WebAssembly both failure paths write to standard error by default: an
assertion through the C library's `__assert_fail`, and the C++ ABI library's
`operator new` (`noeh/libc++abi.a`) before it aborts. A module that links
either imports WASI's `fd_write`, `fd_seek`, `fd_close` and `clock_time_get`,
and a page cannot instantiate it with `{}`. From ReactiveKernels 0.2.92 the
[exporter](cpp-bindings.md) compiles WebAssembly with `EIGEN_NO_DEBUG`, Eigen's
switch for its assertions, and links its own `operator new`, which traps where
an allocation fails. A module of its matrix-vector products and libc therefore
imports nothing, as one built with `--matvec loop` does, and needs no
libc++abi; the export manifest lists a linked module's imports as
`link.imports`. A build that compiles the emitted C++ itself defines
`EIGEN_NO_DEBUG` (or `NDEBUG`) and an `operator new` of its own, such as the
exporter's `operator-new.cpp`, for the same result.

## Gradients

Dense real `Float64`/`Float32` matrix-vector products use generated adapters
from an RK-owned mathematical graph: for `y = A * x`, the reverse computes
`x̄ = transpose(A) * ȳ` and, when `A` is active, `Ā = ȳ * transpose(x)`.
The transposed product has the corresponding graph. The selected activity
cut retains only the residuals its derivatives need. Immutable entry inputs
can be read again during reverse; temporary arrays are snapshotted before
later mutation or release. A constant basis matrix therefore needs no
matrix cotangent or residual copy. Eigen, CBLAS and the loop path use the
same generated mathematical derivative.

Static Enzyme differentiates the other products, triangular solves and
Cholesky factorization, matrices included: a [C++ gradient entry](cpp-gradient.md)
of a kernel that calls them builds, and its gradient agrees with native
Julia's to rounding. The Cholesky factorization needs libEnzyme `a3d684b9` or
later. Earlier builds stop the Enzyme pass in Eigen's
`llt_inplace<double, Lower>::unblocked` with `Cannot deduce type of integer`,
even when the factored matrix is constant (Enzyme snag
`static-enzyme-ei-246a6a7a`); `benchmark/cpp_eigen_enzyme/` reproduces it
without Julia. QR and eigendecompositions have no native ordinary derivative
to check a C++ gradient against; use them in code that is not differentiated.
