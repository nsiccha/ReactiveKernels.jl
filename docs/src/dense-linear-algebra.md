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

`js_source`, `flatppl_source` and the C++ exception runtime do not translate
these calls.
