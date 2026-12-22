# Factorizations with one stated order and sign on every target, and failure
# as a value. Each is written once, over the library factorization a target
# already translates (LAPACK, `jnp.linalg`, Eigen): the library computes the
# factors, and the rule here fixes the signs it leaves free.

"""
    rk_try_symmetric_eigen(A::AbstractMatrix{Float64}) -> (values, vectors, ok)

The eigendecomposition of the symmetric matrix that the upper triangle of `A`
represents, as `eigen(Symmetric(A))` computes it, with a stated order and sign
and with its failure returned as a value.

- `values` ascend, and column `j` of `vectors` belongs to `values[j]`.
- In each column, the first entry whose magnitude is within one part in a
  million of the column's largest is positive. Entries that tie, as in the
  eigenvectors of `[2 1; 1 2]`, therefore give the same sign everywhere.
- Where that triangle holds an infinite or NaN entry, `ok` is `false`, nothing
  is thrown, and every entry of `values` and `vectors` is NaN.

    values, vectors, ok = rk_try_symmetric_eigen(A)

Native Julia, `jax_source` and the portable `cpp_source` runtime return the
same factors to the rounding of their libraries. The rule cannot decide the
basis of the eigenvectors of a repeated eigenvalue, or of eigenvalues that
differ by little more than rounding: compare projectors there. A matrix that is
not square is still an error.

JAX differentiates it where the eigenvalues are distinct. Native Enzyme has no
rule for LAPACK's `syevr` and raises an error: [`rk_symmetric_eigvals`](@ref)
and [`rk_symmetric_eigvecs`](@ref) have derivatives there.
"""
@traceable function rk_try_symmetric_eigen(A::AbstractMatrix{Float64})
    n = size(A, 1)
    S = Symmetric(A)
    if all(isfinite, S)
        E = eigen(S)
        V = E.vectors
        signs = [_leading_sign(V[:, j]) for j in 1:n]
        (E.values, V .* transpose(signs), true)
    else
        (fill(NaN, n), fill(NaN, n, n), false)
    end
end

# The sign of the first entry that ties with the largest to one part in a
# million. Without that margin the rounding of each library would choose between
# entries of equal magnitude.
@traceable function _leading_sign(v)
    threshold = (1 - 1e-6) * maximum(abs, v)
    s = 0.0
    for x in v
        s = s == 0 && abs(x) >= threshold ? (x < 0 ? -1.0 : 1.0) : s
    end
    s
end

"""
    rk_try_qr(A::AbstractMatrix{Float64}) -> (Q, R, ok)

The thin QR factorization of `A`, as `qr(A)` computes it without pivoting, with
stated signs and with its failure returned as a value. For an `m × n` matrix
and `k = min(m, n)`, `Q` is `m × k` with orthonormal columns and `R` is `k × n`
and upper triangular.

- No diagonal entry of `R` is negative. Where the leading `k` columns of `A`
  are linearly independent, that determines both factors.
- Where `A` holds an infinite or NaN entry, `ok` is `false`, nothing is thrown,
  and every entry of `Q` and of `R`'s upper triangle is NaN.

    Q, R, ok = rk_try_qr(A)

Linearly dependent columns are not a failure: `R` then has a diagonal entry
that is zero to rounding, and the column of `Q` beside it is each library's
choice. Native Julia, `jax_source` and the portable `cpp_source` runtime
otherwise return the same factors to the rounding of their libraries. A matrix
with columns and no rows is still an error, as in `qr`.

JAX differentiates it where `A` has at least as many rows as columns and full
column rank. Native Enzyme has no rule for LAPACK's `geqrt` and raises an error.
"""
@traceable function rk_try_qr(A::AbstractMatrix{Float64})
    m = size(A, 1)
    n = size(A, 2)
    k = min(m, n)
    if all(isfinite, A)
        F = qr(A)
        R = F.R
        signs = [R[i, i] < 0 ? -1.0 : 1.0 for i in 1:k]
        (Matrix(F.Q) .* transpose(signs), R .* signs, true)
    else
        (fill(NaN, m, k), [i <= j ? NaN : 0.0 for i in 1:k, j in 1:n], false)
    end
end
