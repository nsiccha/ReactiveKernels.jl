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
  decide `ok`. In native Julia a failed factor whose pivot is zero or NaN needs
  Enzyme's `dogfood` line at `4f4f8d68` or later, with the libEnzyme build it
  declares. Without this repair (`failed_potrf_zero_adjoint`) it passes NaN to `A`.
- **FlatPPL**: [`flatppl_source`](flatppl.md) translates both, with `diag(L)`,
  `L'`, `Matrix(L)`, `LowerTriangular(A)` and `UpperTriangular(A)`. A plate can
  factor [one matrix per cell](flatppl-cells.md#Form-a-matrix-in-each-cell). The flag is
  that of Julia, except for an infinite entry on the diagonal of `A`: there the
  factorization fails in FlatPPL, and Julia's can succeed. A solve with an
  infinite or NaN entry in `T` or `b` keeps its flag and answers NaN throughout.
  Use the result in the branch that `ok` selects. A matrix cannot be read in a
  branch, so reduce it before. As in JAX, a reduction such as `sum(L * y)` of a
  failed factor then passes a NaN derivative to `y`.
- **Reused buffers**: [`prepare_nonallocating`](nonallocating.md) takes no
  statement with two results. Write `factored = rk_try_cholesky_lower(A)`,
  then `L = factored[1]` and `ok = factored[2]`.

## Let a sampler reject the point

A covariance computed from parameters can lose its factor to rounding at a trial
point. `rk_cholesky_lower(A)` then throws a `PosDefException`, which stops the
fit. Since 0.2.308 it takes the exception to throw instead, and a
`ReactiveKernels.FactorizationFailure` marks the point as one to reject:

```@example dense
@kernel gp_density(y::Vector{Float64}, K::Matrix{Float64}) = begin
    L = rk_cholesky_lower(K, ReactiveKernels.FactorizationFailure("K has no factor"))
    z = L \ y
    lp = -0.5 * sum(abs2, z) - sum(log.(diag(L)))
end
```

ReactiveKernelsPPL's sampler targets answer `-Inf` there, the functions that
`rejecting` names in [`jax_source`](jax-runtime-checks.md) answer `-inf`, and the
portable C++ runtime returns [status 11](cpp.md). A matrix that is not square is
still an `ArgumentError`.

## Factors with stated signs

A library may return an eigenvector, a singular vector or a column of `Q` with
either sign. These forms (ReactiveKernels 0.2.255 and later, `rk_try_svd` 0.2.258)
fix the order and the sign, so that every target returns the same factors, to
rounding:

- `(values, vectors, ok) = rk_try_symmetric_eigen(A)` reads the upper triangle
  of `A`. The eigenvalues ascend. In each eigenvector the first entry whose
  magnitude is within one part in a million of the largest is positive.
- `(U, S, V, ok) = rk_try_svd(A)` is the thin decomposition
  `A ≈ U * Diagonal(S) * V'`. The singular values descend. The rule for
  eigenvectors gives the sign of each column of `U`, and the column of `V`
  follows. The leading `r` left singular vectors are `U[:, 1:r]`.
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
- **What the rule cannot decide:** the vectors of a repeated eigenvalue or
  singular value, or of values that differ by little more than rounding, the
  sign of `V`'s column for a zero singular value, and the column of `Q` beside a
  zero on `R`'s diagonal. Compare projectors or products there. Linearly
  dependent columns are not a failure.
- **Derivatives** in JAX need distinct eigenvalues, distinct singular values
  that are not zero, and for `Q` and `R` full column rank with at least as many
  rows as columns. In native Julia Enzyme has no rule for these LAPACK routines
  and raises an error;
  [`rk_symmetric_eigvals` and `rk_symmetric_eigvecs`](jax-translations.md) have
  derivatives there.

## Estimate the largest eigenvalue from vector products

When a symmetric positive operator is too large to store, give
`rk_try_largest_eigenvalue` a function that computes its product with one
vector. For example, a diagonal matrix plus a rank-one update acts on `x` as
`d .* x + v * dot(v, x)`. This takes two vectors to store.

```@example dense
@traceable diagonal_update(x, d, v) = d .* x + v * dot(v, x)

@kernel leading(start::Vector{Float64}, d::Vector{Float64},
                v::Vector{Float64}, rtol::Float64) = begin
    (estimate, ok) = rk_try_largest_eigenvalue(diagonal_update, start, rtol, d, v)
end

largest = prepare(leading; want = (:estimate, :ok))
d, v = ones(4), [1.0, 0.0, 0.0, 2.0]
largest(ones(4), d, v, 1e-8), largest(zeros(4), d, v, 1e-8)
```

The largest eigenvalue here is `1 + dot(v, v)`, or 6. The zero start fails.
Supply a reproducible start with a component along the leading direction.
For a candidate value `λ`, direction `u` and product `y = apply(u, args...)`,
`ok` means the relative residual `norm(y - λ*u) / norm(y)` is at most `rtol`.
**A smaller eigenvalue can pass too** if the start misses the leading direction.
A zero or nonfinite start or product, negative or nonfinite tolerance,
unusable estimate or missed tolerance gives `(NaN, false)` for that chain.

Use a pure product that preserves vector length and element type. Julia
uses KrylovKit's Lanczos solver with a basis of at most 16 vectors and
up to 10 cycles. [JAX](jax.md) uses `lobpcg_standard` for up to 100 steps,
padding vectors shorter than six with zeros internally. Both check the
original product. The solvers can converge to different values or take
different numbers of steps. Storage grows linearly with the vector length
for a product like the one above. These calls have no derivative support.

## Least squares

`(x, ok) = rk_try_least_squares(A, b)` (ReactiveKernels 0.2.258 and later) solves
`A * x ≈ b` for a matrix with few columns, as `A \ b` does:

```@example dense
@kernel fit_line(t::Vector{Float64}, y::Vector{Float64}) = begin
    A = hcat(ones(length(t)), t)
    (coefficients, ok) = rk_try_least_squares(A, y)
end

fit = prepare(fit_line; want = (:coefficients, :ok))
fit([0.0, 1.0, 2.0], [1.0, 3.0, 5.0]), fit([1.0, 1.0, 1.0], [1.0, 3.0, 5.0])
```

`ok` is false, and `x` is NaN, where the solution is not determined: an entry is
infinite or NaN, there are fewer rows than columns, or a column depends on the
ones before it. A column counts as dependent if the part of it outside their
span is at most `100 * m * eps()` of its size, for `m` rows. The units of the
columns do not matter. JAX differentiates the solution; native Enzyme raises an
error, as for `rk_try_qr`.

## Products in a plate

In a kernel prepared with `exemplars`, a `plate` of 16 or more cells that
multiplies a shared matrix by a vector of each cell, as in `A * x`, computes up
to 256 cells with one matrix product. The results agree with Julia's to rounding
while the cells' vectors are finite.

If a vector holds `NaN` or `Inf`, other entries of that cell can differ from
Julia's, unless `A` is a `Matrix` of `Float64` or `Float32`, its transpose, or a
view of one. With integers, for example, a zero in `A` can drop the `NaN`, and a
triangular matrix can return `NaN` in rows that do not read it. Where that
matters, put the product in a function of your own. RK calls it once per cell,
which is slower:

```@example dense
cell_product(A, x) = A * x
@kernel products(xs, A) = begin
    out = plate(xs) do x
        cell_product(A, x)
    end
end
xs = [[1.0, i == 5 ? NaN : 2.0] for i in 1:32]
A = LowerTriangular([1.0 0.0; 1.0 1.0])
prepare(products; want = :out, exemplars = (xs, A))(xs, A)[5] # [1.0, NaN]
```

## Targets without these calls

`js_source` and the C++ exception runtime do not translate the calls above.
`flatppl_source` translates `rk_try_cholesky_lower` and
`rk_try_triangular_solve` only.

## Identity matrices

Two spellings of an identity matrix give Julia's matrix in `jax_source` and in
both runtimes of `cpp_source` (ReactiveKernels 0.2.268 and later):

- `one(A)`: the identity of a square matrix `A`'s size and element type. Any
  other matrix is Julia's `DimensionMismatch`, status 1 in C++.
- `Matrix{Float64}(I, m, n)`: ones on the diagonal of an `m × n` matrix. The
  sizes can be one tuple, such as `size(A)`. `Matrix(I, m, n)` holds Booleans,
  as in Julia.

A JAX plate over data matrices of different sizes cannot call `one` on them:
it needs [one column count](jax-matrices.md#Operations-that-need-one-column-count).

A solve against one inverts a triangular factor:

```@example dense
@kernel inverse_factor(A::Matrix{Float64}) = begin
    L = rk_cholesky_lower(A)
    inverse = transpose(L) \ one(A)
end
prepare(inverse_factor; want = :inverse)([4.0 2.0; 2.0 5.0])
```
