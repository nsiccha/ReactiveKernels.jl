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

"""
    rk_try_svd(A::AbstractMatrix{Float64}) -> (U, S, V, ok)

The thin singular value decomposition `A ≈ U * Diagonal(S) * V'`, as `svd(A)`
computes it, with a stated order and sign and with its failure returned as a
value. For an `m × n` matrix and `k = min(m, n)`, `U` is `m × k`, `S` has `k`
entries and `V` is `n × k`.

- `S` descends, and column `j` of `U` and of `V` belongs to `S[j]`.
- In each column of `U`, the first entry whose magnitude is within one part in
  a million of the column's largest is positive. The column of `V` has the sign
  that goes with it.
- Where `A` holds an infinite or NaN entry, `ok` is `false`, nothing is thrown,
  and every entry of `U`, `S` and `V` is NaN.

    U, S, V, ok = rk_try_svd(A)

The leading `r` left singular vectors are `U[:, 1:r]`. The cost is linear in the
larger dimension of `A`, and no matrix of that size squared is formed.

Native Julia, `jax_source` and the portable `cpp_source` runtime return the
same factors to the rounding of their libraries. The rule cannot decide the
basis of the vectors of a repeated singular value, or of values that differ by
little more than rounding, and the two columns of a zero singular value have
unrelated signs: compare projectors there. A matrix with columns and no rows is
an error, as in [`rk_try_qr`](@ref).

JAX differentiates it where the singular values are distinct and not zero.
Native Enzyme has no rule for LAPACK's `gesdd` and raises an error.
"""
@traceable function rk_try_svd(A::AbstractMatrix{Float64})
    m = size(A, 1)
    n = size(A, 2)
    k = min(m, n)
    m > 0 || n == 0 || throw(ArgumentError("rk_try_svd needs a row for nonempty columns"))
    if all(isfinite, A)
        F = svd(A)
        U = F.U
        signs = [_leading_sign(U[:, j]) for j in 1:k]
        (U .* transpose(signs), F.S, permutedims(F.Vt .* signs), true)
    else
        (fill(NaN, m, k), fill(NaN, k), fill(NaN, n, k), false)
    end
end

"""
    rk_try_least_squares(A::AbstractMatrix{Float64}, b::AbstractVector{Float64}) -> (x, ok)

The least-squares solution of `A * x ≈ b`, from the QR factorization of `A`, with
its failure returned as a value: `x == A \\ b` to rounding where the columns of
`A` are linearly independent.

`ok` is `false`, nothing is thrown, and every entry of `x` is NaN where the
solution is not determined:

- `A` or `b` holds an infinite or NaN entry.
- `A` has fewer rows than columns.
- A column of `A` depends on the columns before it to rounding: for `m` rows, the
  part of it outside their span is at most `100 * m * eps()` of its size. This
  does not depend on the units of the columns.

    x, ok = rk_try_least_squares(A, b)

Native Julia, `jax_source` and the portable `cpp_source` runtime agree to the
rounding of their libraries. A `b` of another length than `A` has rows is still
an error. JAX differentiates it. Native Enzyme has no rule for LAPACK's `geqrt`
and raises an error.
"""
@traceable function rk_try_least_squares(A::AbstractMatrix{Float64}, b::AbstractVector{Float64})
    m = size(A, 1)
    n = size(A, 2)
    length(b) == m || throw(DimensionMismatch(
        "rk_try_least_squares: the matrix and the right-hand side differ in rows"))
    m < n && return (fill(NaN, n), false)
    if all(isfinite, A) && all(isfinite, b)
        F = qr(A)
        R = F.R
        # The largest entry of a column of R stands for the column's length.
        ok = all([abs(R[i, i]) > 100 * m * eps() * maximum(abs, R[:, i]) for i in 1:n])
        if ok
            (UpperTriangular(R) \ (transpose(Matrix(F.Q)) * b), true)
        else
            (fill(NaN, n), false)
        end
    else
        (fill(NaN, n), false)
    end
end
