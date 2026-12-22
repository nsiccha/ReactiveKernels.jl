# Factorizations that report failure

`rk_cholesky_lower(A)` and `L \ b` stop the program when the matrix has no
factor or the triangle is singular. A method that wants to ask whether the
factorization worked, and go on if it did not, uses the forms that return
success beside the result (ReactiveKernels 0.2.248 and later):

- `(L, ok) = rk_try_cholesky_lower(A)`
- `(x, ok) = rk_try_triangular_solve(T, b)`, with a `LowerTriangular` or
  `UpperTriangular` matrix `T` or its transpose, and a vector or matrix `b`

This kernel keeps its previous factor when the new matrix has none:

```@example dense
using ReactiveKernels, LinearAlgebra

@kernel update_factor(A::Matrix{Float64}, previous::Matrix{Float64}) = begin
    (L, ok) = rk_try_cholesky_lower(A)
    factor = ok ? Matrix(L) : previous
end

update = prepare(update_factor; want = (:factor, :ok))
previous = [1.0 0.0; 0.0 1.0]
update([4.0 2.0; 2.0 5.0], previous), update([1.0 2.0; 2.0 1.0], previous)
```

The result is the same natively, in [`jax_source`](jax.md), in the portable
runtime of [`cpp_source`](cpp-linear-algebra.md) and in WebAssembly:

- **Success** of the factorization means that every pivot is positive, and of
  the solve that no diagonal entry is zero or NaN. Then the result is that of
  `rk_cholesky_lower(A)` or `T \ b`, to the rounding of each target's library.
- **After a failure** every entry of `L`'s lower triangle, or of `x`, is NaN.
  The strict upper triangle of `L` stays zero. No partial factor is returned.
- **A chain** needs only its last `ok`: a solve with a failed factor fails too.
- **Shapes** that do not match are still an error, or a status in C++.
- **In a batch** `ok` is one Boolean per matrix. Under `jax.vmap` a matrix that
  fails raises nothing and changes no other lane.
- **Derivatives** natively and in JAX are the ordinary ones where the call
  succeeds. A failed result is constant, so it passes a zero derivative to its
  arguments. For that every evaluation in JAX factors the matrix twice, once to
  decide `ok`. Native Julia has one exception: with Enzyme 0.13.228 a failed
  factor whose pivot is zero or NaN passes NaN to `A`, a defect of Enzyme's
  Cholesky reverse.
- **Reused buffers**: [`prepare_nonallocating`](nonallocating.md) takes no
  statement with two results. Write `factored = rk_try_cholesky_lower(A)`,
  then `L = factored[1]` and `ok = factored[2]`.

## Eigenvectors and QR with stated signs

A library may return an eigenvector or a column of `Q` with either sign. These
forms (ReactiveKernels 0.2.255 and later) fix the order and the sign, so that
every target returns the same factors, to rounding:

- `(values, vectors, ok) = rk_try_symmetric_eigen(A)` reads the upper triangle
  of `A`. The eigenvalues ascend. In each eigenvector the first entry whose
  magnitude is within one part in a million of the largest is positive.
- `(Q, R, ok) = rk_try_qr(A)` is the thin factorization without pivoting. No
  diagonal entry of `R` is negative.

```@example dense
@kernel principal_axis(A::Matrix{Float64}) = begin
    (values, vectors, ok) = rk_try_symmetric_eigen(A)
    axis = ok ? vectors[:, end] : zeros(size(A, 1))
end

axis = prepare(principal_axis; want = (:axis, :ok))
axis([2.0 1.0; 1.0 2.0]), axis([2.0 NaN; NaN 2.0])
```

- **Failure** means that an entry that is read is infinite or NaN. Every entry
  of the factors is then NaN, except the zeros below the diagonal of `R`.
  Batches and shapes behave as above.
- **What the rule cannot decide:** the eigenvectors of a repeated eigenvalue,
  or of eigenvalues that differ by little more than rounding, and the column of
  `Q` beside a zero on `R`'s diagonal. Compare projectors or `Q * R` there.
  Linearly dependent columns are not a failure.
- **Derivatives** in JAX need distinct eigenvalues, and for `Q` and `R` full
  column rank with at least as many rows as columns. In native Julia Enzyme has
  no rule for either LAPACK routine and raises an error;
  [`rk_symmetric_eigvals` and `rk_symmetric_eigvecs`](jax-translations.md) have
  derivatives there.

## Targets without these calls

`js_source`, `flatppl_source` and the C++ exception runtime do not translate
the calls on this page.
