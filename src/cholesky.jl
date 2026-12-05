"""
    rk_cholesky_lower(A::AbstractMatrix) -> LowerTriangular{Float64}

Compute the lower Cholesky factor of the symmetric matrix represented by
the lower triangle of `A`, using `LinearAlgebra.cholesky!` on owned storage.
The arithmetic uses `Float64`. The result wraps a fresh
matrix whose strict upper triangle is zero; `A` is never mutated, and its
upper triangle does not participate in the factorization.

`A` must be square (`ArgumentError` otherwise). A non-positive or NaN pivot
throws `LinearAlgebra.PosDefException`, whose `info` identifies the pivot.
An empty square matrix has an empty factor. `jax_source` translates the
factorization with the same lower-triangle convention and runtime validity
checks. Both native and JAX execution use ordinary backend differentiation;
this callable has no custom AD rule.
"""
function rk_cholesky_lower(A::AbstractMatrix)
    n = size(A, 1)
    size(A, 2) == n || throw(ArgumentError(
        "rk_cholesky_lower needs a square matrix, got $(size(A))"))
    _rk_cholesky_lower!(zeros(Float64, n, n), A)
end

# L is a disjoint square workspace.
function _rk_cholesky_lower!(L::Matrix{Float64}, A::AbstractMatrix)
    n = size(A, 1)
    factor = _copy_cholesky!(L, A)
    # LAPACK may report success for a NaN pivot. Check the selected factor
    # as well as its status, keeping the first invalid pivot in the exception.
    for j in 1:n
        factor.info == j || !(L[j, j] > 0) || continue
        throw(PosDefException(j))
    end
    return LowerTriangular(L)
end

# Numerical storage adapter shared by the Float64 facade and PPL's
# element-preserving matrix result. The caller owns F and checks the status.
# The lower triangle is copied entry by entry: copying through a
# `LowerTriangular` wrapper of a constant `A` (data or a literal covariance
# beside a sampled mean) makes native Enzyme reverse refuse the call with
# `EnzymeRuntimeActivityError`.
function _copy_cholesky!(F::Matrix, A::AbstractMatrix)
    @inbounds for j in axes(F, 2), i in axes(F, 1)
        F[i, j] = i >= j ? A[i, j] : zero(eltype(F))
    end
    cholesky!(Symmetric(F, :L); check=false)
end

# The caller supplies its error vocabulary and validates its declared shape.
function _cholesky_lower(A::AbstractMatrix, failure::Exception)
    _cholesky_lower!(zeros(eltype(A), size(A)), A, failure)
end

function _cholesky_lower!(F::Matrix, A::AbstractMatrix, failure::Exception)
    factor = _copy_cholesky!(F, A)
    _runtime_check(isposdef(factor), failure)
    for i in axes(F, 1)
        _runtime_check(F[i, i] > 0, failure)
    end
    F
end
