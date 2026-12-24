"""
    rk_cholesky_lower(A::AbstractMatrix) -> LowerTriangular{Float64}
    rk_cholesky_lower(A::AbstractMatrix, failure::Exception) -> LowerTriangular{Float64}

Compute the lower Cholesky factor of the symmetric matrix represented by
the lower triangle of `A`, using `LinearAlgebra.cholesky!` on owned storage.
The arithmetic uses `Float64`. The result wraps a fresh
matrix whose strict upper triangle is zero; `A` is never mutated, and its
upper triangle does not participate in the factorization.

`A` must be square (`ArgumentError` otherwise). A non-positive or NaN pivot
throws `LinearAlgebra.PosDefException`, whose `info` identifies the pivot, or
`failure` where one is given. An empty square matrix has an empty factor. `jax_source` translates the
factorization with the same lower-triangle convention and runtime validity
checks. Both native and JAX execution use ordinary backend differentiation;
this callable has no custom AD rule.

A matrix computed from parameters can lose its factor to rounding at a trial
point. Pass a [`ReactiveKernels.FactorizationFailure`](@ref) there, and a
log-density target can reject the point instead of stopping:

    L = rk_cholesky_lower(K, ReactiveKernels.FactorizationFailure("K has no factor"))
"""
rk_cholesky_lower(A::AbstractMatrix) = _checked_cholesky_lower(A, _pivot_failure)
rk_cholesky_lower(A::AbstractMatrix, failure::Exception) = _checked_cholesky_lower(A, Returns(failure))

_pivot_failure(pivot) = PosDefException(pivot)

function _checked_cholesky_lower(A, failure::F) where {F}
    n = size(A, 1)
    size(A, 2) == n || throw(ArgumentError(
        "rk_cholesky_lower needs a square matrix, got $(size(A))"))
    _rk_cholesky_lower!(zeros(Float64, n, n), A, failure)
end

"""
    rk_try_cholesky_lower(A::AbstractMatrix) -> (L, ok)

[`rk_cholesky_lower`](@ref) with its failure returned as a value. Where the
factorization succeeds, `ok` is `true` and `L` is `rk_cholesky_lower(A)`.
Where a pivot is not positive, or is NaN, `ok` is `false`, nothing is thrown,
and every entry of `L`'s lower triangle is NaN; its strict upper triangle
stays zero. A partial factor is never returned.

    L, ok = rk_try_cholesky_lower(A)
    factor = ok ? L : previous

Native Julia, `jax_source` and the portable `cpp_source` runtime return the
same `ok` and the same entries after a failure. Under `jax.vmap` each lane
has its own `ok`, and a failed lane changes no other. A matrix that is not
square is still an `ArgumentError`.

Ordinary reverse differentiation applies where the factorization succeeds.
After a failure `L` is constant, so it passes a zero derivative to `A`. For
that, every evaluation in JAX factors `A` twice. In native Julia, Enzyme
0.13.228 gives NaN instead where the failed pivot is zero or NaN
(`benchmark/enzyme_failed_potrf_mwe.jl`).
"""
function rk_try_cholesky_lower(A::AbstractMatrix)
    n = size(A, 1)
    size(A, 2) == n || throw(ArgumentError(
        "rk_try_cholesky_lower needs a square matrix, got $(size(A))"))
    _rk_try_cholesky_lower!(zeros(Float64, n, n), A)
end

# L is a disjoint square workspace.
function _rk_try_cholesky_lower!(L::Matrix{Float64}, A::AbstractMatrix)
    ok = _cholesky_pivots_positive(L, _copy_cholesky!(L, A))
    ok || _fill_failed_lower!(L)
    return LowerTriangular(L), ok
end

# LAPACK may report success for a NaN pivot, so the diagonal is read too.
function _cholesky_pivots_positive(L::Matrix, factor)
    ok = factor.info == 0
    for j in axes(L, 1)
        ok &= L[j, j] > 0
    end
    ok
end

function _fill_failed_lower!(L::Matrix)
    @inbounds for j in axes(L, 2), i in j:size(L, 1)
        L[i, j] = NaN
    end
    L
end

"""
    rk_try_triangular_solve(T, b) -> (x, ok)

`T \\ b` for a `LowerTriangular` or `UpperTriangular` matrix `T` and a vector
or matrix `b`, with its failure returned as a value. Where every diagonal
entry of `T` is nonzero and not NaN, `ok` is `true` and `x` is `T \\ b`.
Otherwise `ok` is `false`, nothing is thrown, and every entry of `x` is NaN.

The factor [`rk_try_cholesky_lower`](@ref) returns after a failure has a NaN
diagonal, so a solve with it reports `false` too and a chain of the two needs
only the last `ok`:

    L, _ = rk_try_cholesky_lower(A)
    z, ok = rk_try_triangular_solve(L, b)

Rows of `T` and `b` that differ are still a `DimensionMismatch`. The targets,
batches and derivatives are as for `rk_try_cholesky_lower`.
"""
function rk_try_triangular_solve(T::Union{LowerTriangular,UpperTriangular}, b::AbstractVecOrMat)
    size(T, 1) == size(b, 1) || throw(DimensionMismatch(
        "rk_try_triangular_solve: the matrix has $(size(T, 1)) rows, the right-hand side $(size(b, 1))"))
    _triangular_regular(T) && return T \ b, true
    E = typeof(oneunit(eltype(T)) \ oneunit(eltype(b)))
    return fill(E(NaN), size(b)), false
end

function _triangular_regular(T)
    ok = true
    for i in axes(T, 1)
        ok &= abs(T[i, i]) > 0
    end
    ok
end

# L is a disjoint square workspace, and `failure(j)` the exception of a failed
# pivot `j`.
function _rk_cholesky_lower!(L::Matrix{Float64}, A::AbstractMatrix, failure::F = _pivot_failure) where {F}
    n = size(A, 1)
    factor = _copy_cholesky!(L, A)
    # LAPACK may report success for a NaN pivot. Check the selected factor
    # as well as its status, keeping the first invalid pivot in the exception.
    for j in 1:n
        factor.info == j || !(L[j, j] > 0) || continue
        throw(failure(j))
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
