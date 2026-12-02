# Multivariate slice priors on declared arrays: `eachrow(B[a, b]) .~ D`,
# `eachcol(B[a, b]) .~ D` (every row / column of the two-axis array `B` one
# draw of the multivariate `D`) and `b[1:K] ~ D` (the vector `b` one draw).
# Julia's `eachrow` / `eachcol` make the slices the broadcast elements, and
# a distribution broadcasts as a scalar (Distributions.jl), so `D` is drawn
# once per slice. A dotted `D.(args...)` pairs slice `g` with slice `g` of a
# per-slice argument `eachrow(M)` / `eachcol(M)`; `Ref(x)` and the
# arguments of an undotted `D(args...)` are shared by every slice.
#
# This file holds the runtime half shared by the generated kernel and the
# host layout: slice orientation, per-slice arguments, the constrained
# transforms of simplex / ordered slices, and the slice densities. Every
# function here runs the same arithmetic in the graph and on the host.

# ── orientation ──────────────────────────────────────────────────────

"""Rows of a two-axis array are the slices (`eachrow`)."""
struct _SliceRows end
"""Columns of a two-axis array are the slices (`eachcol`)."""
struct _SliceCols end
"""A one-axis array is the one slice (`b[1:K] ~ D`)."""
struct _SliceWhole end

_slice_orientation(s::Symbol) = _slice_orientation(Val(s))
_slice_orientation(::Val{:rows}) = _SliceRows()
_slice_orientation(::Val{:cols}) = _SliceCols()
_slice_orientation(::Val{:vector}) = _SliceWhole()

_slice_count(::_SliceRows, B) = size(B, 1)
_slice_count(::_SliceCols, B) = size(B, 2)
_slice_count(::_SliceWhole, b) = 1
_slice_length(::_SliceRows, B) = size(B, 2)
_slice_length(::_SliceCols, B) = size(B, 1)
_slice_length(::_SliceWhole, b) = length(b)
@inline _slice_entry(::_SliceRows, B, g, i) = B[g, i]
@inline _slice_entry(::_SliceCols, B, g, i) = B[i, g]
@inline _slice_entry(::_SliceWhole, b, g, i) = b[i]

# The slices as the rows of a matrix (one slice per row) — the layout the
# vectorized densities below reduce over. Fresh for columns. One vector is a
# 1×K row over its own storage: a reshaped view, which, unlike `reshape` of a
# `Vector`, builds no array object. The row and column methods are
# `@traceable`, so a non-allocating kernel reads their source, as it reads
# the densities that call them, and keeps a buffer for the transpose.
@traceable _slice_rows(o::_SliceRows, B) = B
@traceable _slice_rows(o::_SliceCols, B) = permutedims(B)
_slice_rows(::_SliceWhole, b) = _row_of(b)
_row_of(v::AbstractVector) = reshape(view(v, :), 1, length(v))

# ── per-slice arguments ──────────────────────────────────────────────

"""
    _PerSlice(orientation, value)

A per-slice argument of a dotted slice prior: `eachrow(M)` / `eachcol(M)`
pairs slice `g` of the declared array with slice `g` of `M`.
"""
struct _PerSlice{O,A}
    orientation::O
    value::A
end

# The elements of an ordinary broadcast argument. Ref-marked arguments
# remain unwrapped, and eachrow/eachcol retain _PerSlice's orientation.
struct _SliceElements{A}
    value::A
end
_slice_vector(::_SliceRows, B, g) = B[g, :]
_slice_vector(::_SliceCols, B, g) = B[:, g]
_slice_vector(::_SliceWhole, B, g) = B
_slice_argument(a, g, n) = a
_slice_argument(a::_PerSlice, g, n) =
    _slice_vector(a.orientation, a.value, _arg_count(a) == 1 ? 1 : g)
_slice_argument(a::_SliceElements{<:Number}, g, n) = a.value
function _slice_argument(a::_SliceElements, g, n)
    values = a.value
    Base.Broadcast.check_broadcast_axes((Base.OneTo(n),), values)
    return values[length(values) == 1 ? firstindex(values) : g]
end
_slice_scalar_type(::Type{T}) where {T<:Number} = T
_slice_scalar_type(::Type{<:AbstractArray{T}}) where {T} = _slice_scalar_type(T)
_slice_scalar_type(::Type{_SliceElements{A}}) where {A} = _slice_scalar_type(A)
_slice_scalar_type(::Type{_PerSlice{O,A}}) where {O,A} = _slice_scalar_type(A)

# Each varying law is the existing one-vector law in a retained runtime loop.
# This is a fixed family expansion, independent of all model dimensions.
for (stem, args) in ((:mvnormal_cholesky, (:mu, :F)), (:mvnormal, (:mu, :Sigma)),
        (:mvt_cholesky, (:nu, :mu, :F)), (:mvt, (:nu, :mu, :Sigma)),
        (:dirichlet, (:alpha,)))
    pointwise = Symbol(:_, stem, :_varying_slices_pointwise)
    total = Symbol(:_, stem, :_varying_slices_logpdf)
    density = Symbol(:_, stem, :_slices_logpdf)
    selected = [:( _slice_argument($a, g, n) ) for a in args]
    types = [:( _slice_scalar_type(typeof($a)) ) for a in args]
    @eval begin
        @traceable function $pointwise(o, B, $(args...))
            n = _slice_count(o, B)
            T = promote_type(Float64, eltype(B), $(types...))
            out = Vector{T}(undef, n)
            for g in 1:n
                out[g] = $density(_SliceWhole(), _slice_vector(o, B, g), $(selected...))
            end
            return out
        end
        @traceable function $total(o, B, $(args...))
            return sum($pointwise(o, B, $(args...)))
        end
    end
end

@inline _arg_entry(v::AbstractVector, g, i) = v[i]
@inline _arg_entry(a::_PerSlice, g, i) =
    _slice_entry(a.orientation, a.value, _arg_count(a) == 1 ? 1 : g, i)

# Slice length and count of an argument (`nothing`: shared by every slice).
_arg_length(v::AbstractVector) = length(v)
_arg_length(a::_PerSlice) = _slice_length(a.orientation, a.value)
_arg_count(::AbstractVector) = nothing
_arg_count(a::_PerSlice) = _slice_count(a.orientation, a.value)

# A vector argument as a 1×K row (shared: broadcasts over the slices) or
# a G×K matrix (per slice).
_arg_rows(v::AbstractVector) = _row_of(v)
_arg_rows(a::_PerSlice) = _slice_rows(a.orientation, a.value)

@traceable function _check_slice_vector_arg(what, a, groups, k)
    _arg_length(a) == k || throw(DimensionMismatch("$what has slices of " *
        "length $(_arg_length(a)), but the declared slices have length $k"))
    n = _arg_count(a)
    n === nothing || n == 1 || n == groups || throw(DimensionMismatch("$what has $n " *
        "slices, but the declared array has $groups"))
    return nothing
end

# ── ICAR fields ──────────────────────────────────────────────────────

# One unit-scale ICAR density per field (row / column) of `B` over the shared
# edge list: field `g` is `-1/2 Σ_e (B_g[node1[e]] - B_g[node2[e]])²`, the
# law `icar_logdensity` of that field alone. The per-slice values of a
# conditioned field array; the summed density is the graph law
# `icar_rows_logdensity` / `icar_cols_logdensity`.
function _icar_slices_pointwise(o, B, node1, node2)
    length(node2) == length(node1) || throw(DimensionMismatch(
        "node1 and node2 must list the same number of edges"))
    out = zeros(float(eltype(B)), _slice_count(o, B))
    for g in eachindex(out)
        total = zero(eltype(out))
        for e in eachindex(node1, node2)
            d = _slice_entry(o, B, g, node1[e]) - _slice_entry(o, B, g, node2[e])
            total += d * d
        end
        out[g] = -0.5 * total
    end
    return out
end

# ── multivariate normal slices ───────────────────────────────────────

# Forward substitution across every slice at once, with the margin axis
# leading: `Z[:, g]` solves `F z = x_g`. Unsolved rows of Z are zero; the full
# row product therefore sums exactly the already solved margins. No body is
# duplicated for either data axis. X and F remain read-only; Z is fresh and
# local until construction finishes.
@traceable function _lower_solve_rows(X, F)
    input = permutedims(X)
    Z = zero(input)
    for i in 1:size(X, 2)
        residual = input[i, :] - vec(F[i, :]' * Z)
        Z[i, :] = residual ./ F[i, i]
    end
    Z
end

# The density of the slices from their solved margins `Z`.
@traceable function _solved_rows_logpdf(Z, logdet)
    k, groups = size(Z)
    if groups == 0
        0.0
    else
        -0.5sum(abs2, Z) - groups*(0.5k*log(2pi)+logdet)
    end
end

@traceable _lower_solve_rows_logpdf(X, F, logdet) =
    _solved_rows_logpdf(_lower_solve_rows(X, F), logdet)

# Forward substitution over `Float64` storage. The generic row form above
# allocates five temporaries per margin. Here every slice solves into one
# buffer of its own, `Z[i, g] = (X[g, i] - Σ_{j<i} F[i, j] Z[j, g]) / F[i, i]`,
# each entry written once, so native reverse records no overwritten storage.
# A non-allocating kernel passes its previous result as that buffer
# (`src/mutating.jl`).
#
# The fresh buffer is zeroed although the solve writes every entry. When
# `Matrix{Float64}(undef, …)` goes to the non-inlined `_lower_solve_rows!` and
# comes back, Enzyme (dogfood and stock libEnzyme alike) returns a wrong
# Reverse gradient in larger kernels, a `@plate` beside the slices among them,
# often uninitialized shadow memory. Zeroed storage gives the right gradient
# (snag `ran-packages-rea-d8d16659`; Enzyme snag `rkppl-mvnormal-s-1df3d9b3`;
# `test_mv_slices_reverse.jl`).
function _lower_solve_rows(X::AbstractMatrix{Float64}, F::AbstractMatrix{Float64})
    groups, k = size(X)
    return _lower_solve_rows!(zeros(Float64, k, groups), X, F)
end

function _lower_solve_rows!(Z::Matrix{Float64}, X::AbstractMatrix{Float64},
        F::AbstractMatrix{Float64})
    groups, k = size(X)
    groups == 0 && return Z
    size(F) == (k, k) || throw(DimensionMismatch("slices have length $k, " *
        "but the factor has size $(size(F))"))
    @inbounds for g in 1:groups, i in 1:k
        s = X[g, i]
        for j in 1:(i - 1)
            s -= F[i, j] * Z[j, g]
        end
        Z[i, g] = s / F[i, i]
    end
    return Z
end

# Σ z² in the order the solve writes the margins.
function _solved_rows_logpdf(Z::AbstractMatrix{Float64}, logdet::Float64)
    k, groups = size(Z)
    groups == 0 && return 0.0
    squares = 0.0
    @inbounds for g in 1:groups, i in 1:k
        z = Z[i, g]
        squares += z * z
    end
    return -0.5squares - groups * (0.5k * log(2pi) + logdet)
end

# Σ log F[i, i] of a K×K lower-triangular Cholesky factor, checking the
# positive diagonal and the zero upper triangle.
@traceable function _cholesky_factor_logdet(F, k)
    size(F) == (k, k) || throw(DimensionMismatch("MvNormalCholesky or " *
        "MvTDistCholesky slices have length $k, but the factor has size " *
        "$(size(F))"))
    logdet = 0.0
    for i in 1:k
        ReactiveKernels._runtime_check(F[i, i] > 0,
            ArgumentError("MvNormalCholesky or MvTDistCholesky factor has a nonpositive diagonal entry"))
        for j in 1:k
            if j > i
                ReactiveKernels._runtime_check(iszero(F[i, j]),
                    ArgumentError("MvNormalCholesky or MvTDistCholesky factor is not lower triangular"))
            end
        end
        logdet += log(F[i, i])
    end
    return logdet
end

# The lower Cholesky factor of a K×K covariance (Cholesky–Banachiewicz) in
# a fresh local buffer. Reads the lower triangle; the upper must agree to
# Stan's symmetry tolerance (1e-8).
@traceable function _covariance_cholesky_entry(Sigma, F, i, j)
    s = Sigma[i, j]
    for p in 1:size(Sigma, 1)
        s = if p < j
            s - F[i, p] * F[j, p]
        else
            s
        end
    end
    if i == j
        ReactiveKernels._runtime_check(s > 0,
            ArgumentError("MvNormal covariance or MvTDist scale matrix is not positive definite"))
        sqrt(s)
    else
        s / F[j, j]
    end
end

@traceable function _covariance_cholesky(Sigma, k)
    size(Sigma) == (k, k) || throw(DimensionMismatch("MvNormal or MvTDist " *
        "slices have length $k, but the covariance or scale matrix has size " *
        "$(size(Sigma))"))
    F = zeros(eltype(Sigma), k, k)
    factor_entry = zero(eltype(Sigma))
    for i in 1:k
        for j in 1:k
            if j < i
                ReactiveKernels._runtime_check(abs(Sigma[i, j] - Sigma[j, i]) <= 1e-8,
                    ArgumentError("MvNormal covariance or MvTDist scale matrix is not symmetric"))
            end
        end
        for j in 1:k
            factor_entry = if j <= i
                _covariance_cholesky_entry(Sigma, F, i, j)
            else
                F[i, j]
            end
            F[i, j] = factor_entry
        end
    end
    return F
end

# The same factor over `Float64` storage, column by column (Cholesky–Crout),
# with the triangular bounds the generic form above replaces by guarded
# full-length loops: `k³/3` multiply-adds instead of `k³` branches, each
# entry written once. Checks and messages are the generic form's. A
# non-allocating kernel passes its previous factor as `F`
# (`src/mutating.jl`). The fresh factor is zeroed for
# the reason `_lower_solve_rows` gives: with `undef` storage an active
# covariance's Reverse gradient is wrong.
_covariance_cholesky(Sigma::AbstractMatrix{Float64}, k) =
    _covariance_cholesky!(zeros(Float64, k, k), Sigma, k)

function _covariance_cholesky!(F::Matrix{Float64}, Sigma::AbstractMatrix{Float64}, k)
    size(Sigma) == (k, k) || throw(DimensionMismatch("MvNormal or MvTDist " *
        "slices have length $k, but the covariance or scale matrix has size " *
        "$(size(Sigma))"))
    for j in 1:k, i in (j + 1):k
        ReactiveKernels._runtime_check(abs(Sigma[i, j] - Sigma[j, i]) <= 1e-8,
            ArgumentError("MvNormal covariance or MvTDist scale matrix is not symmetric"))
    end
    # The upper triangle is zeroed before the factor loop, not inside it:
    # stores to `F` between the loop's reads of `F` make native Enzyme reverse
    # record those reads on its tape (704 B per gradient at k = 20).
    for j in 2:k, i in 1:(j - 1)
        F[i, j] = 0.0
    end
    @inbounds for j in 1:k
        d = Sigma[j, j]
        for p in 1:(j - 1)
            d -= F[j, p] * F[j, p]
        end
        ReactiveKernels._runtime_check(d > 0,
            ArgumentError("MvNormal covariance or MvTDist scale matrix is not positive definite"))
        pivot = sqrt(d)
        F[j, j] = pivot
        for i in (j + 1):k
            s = Sigma[i, j]
            for p in 1:(j - 1)
                s -= F[i, p] * F[j, p]
            end
            F[i, j] = s / pivot
        end
    end
    return F
end

@traceable function _mvnormal_slices_core(o, B, mu, F, logdet)
    return _lower_solve_rows_logpdf(
        _slice_rows(o, B) .- _arg_rows(mu), F, logdet)
end

@traceable function _mvnormal_cholesky_slices_logpdf(o, B, mu, F)
    groups, k = _slice_count(o, B), _slice_length(o, B)
    _check_slice_vector_arg("the MvNormalCholesky mean", mu, groups, k)
    return _mvnormal_slices_core(o, B, mu, F, _cholesky_factor_logdet(F, k))
end

@doc """
    _mvnormal_cholesky_slices_logpdf(o, B, mu, F)

Σ over the slices `x_g` of `B` (orientation `o`) of
`logpdf(MvNormal(mu_g, F * F'), x_g)`, `F` the lower-triangular Cholesky
factor of the covariance (Stan's `multi_normal_cholesky`). `mu` is a
shared K-vector or a [`_PerSlice`](@ref) argument. Native and compiled
execution both check the factor at runtime.
""" _mvnormal_cholesky_slices_logpdf

@traceable function _mvnormal_slices_logpdf(o, B, mu, Sigma)
    groups, k = _slice_count(o, B), _slice_length(o, B)
    _check_slice_vector_arg("the MvNormal mean", mu, groups, k)
    F = _covariance_cholesky(Sigma, k)
    return _mvnormal_slices_core(o, B, mu, F, _factor_diagonal_logdet(F, k))
end

# Σ log F[i, i] of the factor `_covariance_cholesky` built, which checked it.
@traceable function _factor_diagonal_logdet(F, k)
    logdet = 0.0
    for i in 1:k
        logdet += log(F[i, i])
    end
    return logdet
end

@doc """
    _mvnormal_slices_logpdf(o, B, mu, Sigma)

Σ over the slices `x_g` of `B` of `logpdf(MvNormal(mu_g, Sigma), x_g)`
for a symmetric positive-definite covariance `Sigma`, through its lower
Cholesky factor. Native and compiled execution both check the covariance
at runtime.
""" _mvnormal_slices_logpdf

# ── multivariate Student-t slices ────────────────────────────────────

# The degrees of freedom `nu` of a multivariate t, shared by every slice:
# positive and finite (an infinite `nu` is the multivariate normal, which is
# its own family).
@traceable function _check_mvt_dof(nu)
    ReactiveKernels._runtime_check((nu > 0) & (nu < Inf),
        ArgumentError("MvTDist or MvTDistCholesky degrees of freedom nu must be positive and finite"))
    return nothing
end

# The density of the slices from their solved margins `Z` (`F z = x - mu`):
# per slice, `loggamma((nu + k)/2) - loggamma(nu/2) - k/2 log(nu pi) - logdet
# - (nu + k)/2 log1p(z'z / nu)`, `logdet` the factor's `Σ log F[i, i]`
# (Stan's `multi_student_t_cholesky`). One squared norm per slice, the
# normalizing terms once for all slices.
@traceable function _solved_rows_mvt_logpdf(Z, nu, logdet)
    k, groups = size(Z)
    if groups == 0
        0.0
    else
        tail = sum(log1p.(vec(sum(Z .^ 2; dims = 1)) ./ nu))
        groups * (DistributionKernelSources.loggamma((nu + k) / 2) -
            DistributionKernelSources.loggamma(nu / 2) -
            0.5k * log(nu * pi) - logdet) - 0.5(nu + k) * tail
    end
end

# The same density over `Float64` solved margins, in the order the solve
# writes them, with no temporaries.
function _solved_rows_mvt_logpdf(Z::AbstractMatrix{Float64}, nu::Float64,
        logdet::Float64)
    k, groups = size(Z)
    groups == 0 && return 0.0
    tail = 0.0
    @inbounds for g in 1:groups
        squares = 0.0
        for i in 1:k
            z = Z[i, g]
            squares += z * z
        end
        tail += log1p(squares / nu)
    end
    return groups * (DistributionKernelSources.loggamma((nu + k) / 2) -
        DistributionKernelSources.loggamma(nu / 2) -
        0.5k * log(nu * pi) - logdet) - 0.5(nu + k) * tail
end

@traceable _lower_solve_rows_mvt_logpdf(X, F, nu, logdet) =
    _solved_rows_mvt_logpdf(_lower_solve_rows(X, F), nu, logdet)

@traceable function _mvt_slices_core(o, B, nu, mu, F, logdet)
    return _lower_solve_rows_mvt_logpdf(
        _slice_rows(o, B) .- _arg_rows(mu), F, nu, logdet)
end

@traceable function _mvt_cholesky_slices_logpdf(o, B, nu, mu, F)
    groups, k = _slice_count(o, B), _slice_length(o, B)
    _check_slice_vector_arg("the MvTDistCholesky location", mu, groups, k)
    _check_mvt_dof(nu)
    return _mvt_slices_core(o, B, nu, mu, F, _cholesky_factor_logdet(F, k))
end

@doc """
    _mvt_cholesky_slices_logpdf(o, B, nu, mu, F)

Σ over the slices `x_g` of `B` (orientation `o`) of
`logpdf(MvTDist(nu, mu_g, F * F'), x_g)`: the multivariate Student-t with
`nu` degrees of freedom, location `mu_g` and scale matrix `F * F'`, `F` its
lower-triangular Cholesky factor (Stan's `multi_student_t_cholesky`). `nu`
is a shared positive scalar, `mu` a shared K-vector or a
[`_PerSlice`](@ref) argument. Shares the multivariate normal slices' solve
and factor checks; `nu` and the factor are checked at runtime.
""" _mvt_cholesky_slices_logpdf

@traceable function _mvt_slices_logpdf(o, B, nu, mu, Sigma)
    groups, k = _slice_count(o, B), _slice_length(o, B)
    _check_slice_vector_arg("the MvTDist location", mu, groups, k)
    _check_mvt_dof(nu)
    F = _covariance_cholesky(Sigma, k)
    return _mvt_slices_core(o, B, nu, mu, F, _factor_diagonal_logdet(F, k))
end

@doc """
    _mvt_slices_logpdf(o, B, nu, mu, Sigma)

Σ over the slices `x_g` of `B` of `logpdf(MvTDist(nu, mu_g, Sigma), x_g)`
for a symmetric positive-definite scale matrix `Sigma`, through its lower
Cholesky factor (the `MvNormal` slices' factorization and checks).
""" _mvt_slices_logpdf

# ── one observed vector per plate cell ───────────────────────────────

# `y[i] ~ MvNormal(mu, Sigma)` in a `@plate` cell observes index `i`'s
# vector jointly (`_mvnormal_plate_cell` routes it here as a `LogDensity`
# law): the density of the one-vector declaration `b[1:K] ~ MvNormal(mu,
# Sigma)`. An empty vector has density zero, as Distributions.jl gives.
function _ppl_mvnormal_logdensity(x::AbstractVector, mu::AbstractVector,
        Sigma::AbstractMatrix)
    _check_observed_mvnormal("MvNormal", "covariance", x, mu, Sigma)
    return _mvnormal_slices_logpdf(_SliceWhole(), x, mu, Sigma)
end
_ppl_mvnormal_logdensity(x, mu, Sigma) =
    _observed_mvnormal_error("MvNormal", "covariance matrix", x, mu, Sigma)

# `y[i] ~ MvNormalCholesky(mu, L)`: `L` the lower Cholesky factor of the
# covariance (Stan's `multi_normal_cholesky`).
function _ppl_mvnormal_cholesky_logdensity(x::AbstractVector, mu::AbstractVector,
        F::AbstractMatrix)
    _check_observed_mvnormal("MvNormalCholesky", "factor", x, mu, F)
    return _mvnormal_cholesky_slices_logpdf(_SliceWhole(), x, mu, F)
end
_ppl_mvnormal_cholesky_logdensity(x, mu, F) =
    _observed_mvnormal_error("MvNormalCholesky", "lower Cholesky factor", x, mu, F)

function _check_observed_mvnormal(family, matrix, x, mu, S)
    k = length(x)
    length(mu) == k || throw(DimensionMismatch("$family observes a vector of " *
        "length $k, but its mean has length $(length(mu))"))
    size(S) == (k, k) || throw(DimensionMismatch("$family observes a vector of " *
        "length $k, but its $matrix has size $(size(S))"))
    return nothing
end

@noinline _observed_mvnormal_error(family, matrix, x, mu, S) =
    throw(ArgumentError("$family observes one vector per cell from a mean " *
        "vector and a $matrix; got an observation of type $(typeof(x)), a " *
        "mean of type $(typeof(mu)) and a $matrix of type $(typeof(S)) " *
        "(bind the response as one vector per index)"))

# ── simplex and ordered slices (vectorized) ──────────────────────────

@traceable function _dirichlet_slices_logpdf(o, B, alpha)
    groups, k = _slice_count(o, B), _slice_length(o, B)
    _check_slice_vector_arg("the Dirichlet concentration", alpha, groups, k)
    X = _slice_rows(o, B)
    A = _arg_rows(alpha)
    # Invalid live concentrations have zero density. The loggamma branch
    # stays inactive, including its derivative work.
    if all(isfinite.(A) .& (A .> 0))
        normalizer = DistributionKernelSources.loggamma.(sum(A; dims = 2)) .-
            sum(DistributionKernelSources.loggamma.(A); dims = 2)
        sum(normalizer .+ sum((A .- 1.0) .* log.(X); dims = 2))
    else
        -Inf
    end
end

@doc """
    _dirichlet_slices_logpdf(o, B, alpha)

Σ over the slices `x_g` of `B` of `logpdf(Dirichlet(alpha_g), x_g)`:
`loggamma(Σ α) − Σ loggamma(α) + Σ (α − 1) log x` per slice. `alpha` is a
shared K-vector or a per-slice argument. Whole-array broadcasts and
reductions, no loop over the slices.
""" _dirichlet_slices_logpdf

"""
    _ordered_normal_slices_logpdf(o, B, m, s)

Σ over every entry of the ordered slices of `B` of `logpdf(Normal(m, s), x)`
— the `Ordered(Normal(m, s), K)` convention (no `log(K!)` term), applied
per slice.
"""
@traceable function _ordered_normal_slices_logpdf(o, B, m, s)
    n = _slice_count(o, B) * _slice_length(o, B)
    return -0.5 * sum(((B .- m) ./ s) .^ 2) - n * (log(s) + 0.5 * log(2pi))
end

# Querying a broadcast of joint slice draws keeps one log density per
# slice. Whole-vector draws remain scalar in the query emitter.
function _mvnormal_cholesky_slices_pointwise(o, B, mu, F)
    groups, k = _slice_count(o, B), _slice_length(o, B)
    _check_slice_vector_arg("the MvNormalCholesky mean", mu, groups, k)
    logdet = _cholesky_factor_logdet(F, k)
    X = _slice_rows(o, B) .- _arg_rows(mu)
    out = zeros(promote_type(eltype(X), eltype(F)), groups)
    for g in 1:groups
        # Each slice is the shared core's one-row case.
        out[g] = _lower_solve_rows_logpdf(X[g:g, :], F, logdet)
    end
    return out
end

function _mvnormal_slices_pointwise(o, B, mu, Sigma)
    return _mvnormal_cholesky_slices_pointwise(o, B, mu,
        _covariance_cholesky(Sigma, _slice_length(o, B)))
end

function _mvt_cholesky_slices_pointwise(o, B, nu, mu, F)
    groups, k = _slice_count(o, B), _slice_length(o, B)
    _check_slice_vector_arg("the MvTDistCholesky location", mu, groups, k)
    _check_mvt_dof(nu)
    logdet = _cholesky_factor_logdet(F, k)
    X = _slice_rows(o, B) .- _arg_rows(mu)
    out = zeros(promote_type(eltype(X), eltype(F), typeof(float(nu))), groups)
    for g in 1:groups
        # Each slice is the shared core's one-row case.
        out[g] = _lower_solve_rows_mvt_logpdf(X[g:g, :], F, nu, logdet)
    end
    return out
end

function _mvt_slices_pointwise(o, B, nu, mu, Sigma)
    return _mvt_cholesky_slices_pointwise(o, B, nu, mu,
        _covariance_cholesky(Sigma, _slice_length(o, B)))
end

@traceable function _dirichlet_slices_pointwise(o, B, alpha)
    groups, k = _slice_count(o, B), _slice_length(o, B)
    _check_slice_vector_arg("the Dirichlet concentration", alpha, groups, k)
    X, A = _slice_rows(o, B), _arg_rows(alpha)
    if all(isfinite.(A) .& (A .> 0))
        normalizer = DistributionKernelSources.loggamma.(sum(A; dims = 2)) .-
            sum(DistributionKernelSources.loggamma.(A); dims = 2)
        vec(normalizer .+ sum((A .- 1.0) .* log.(X); dims = 2))
    else
        fill(-Inf, groups)
    end
end

function _ordered_normal_slices_pointwise(o, B, m, s)
    X = _slice_rows(o, B)
    k = _slice_length(o, B)
    return vec(-0.5 .* sum(((X .- m) ./ s) .^ 2; dims = 2) .-
        k * (log(s) + 0.5 * log(2pi)))
end

# Ordered slices: the first entry, then cumulative exp-increments along
# each slice (the vector `ordered_constrain`, per slice). The ordered and
# simplex slice transforms are `@traceable`: `jax_source` translates their
# keyword `cumsum` from the authored body.
@traceable _ordered_slices_constrain(o::_SliceRows, U) =
    cumsum(hcat(U[:, 1:1], exp.(U[:, 2:end])); dims = 2)
@traceable _ordered_slices_constrain(o::_SliceCols, U) =
    cumsum(vcat(U[1:1, :], exp.(U[2:end, :])); dims = 1)
@traceable function _ordered_slices_logjac(o::_SliceRows, U)
    increments = 2:size(U, 2)
    return sum(U[:, increments])
end
@traceable function _ordered_slices_logjac(o::_SliceCols, U)
    increments = 2:size(U, 1)
    return sum(U[increments, :])
end
_ordered_slices_unconstrain(::_SliceRows, X) =
    hcat(X[:, 1:1], log.(diff(X; dims = 2)))
_ordered_slices_unconstrain(::_SliceCols, X) =
    vcat(X[1:1, :], log.(diff(X; dims = 1)))

# Use one column per simplex so the running sum follows the leading axis.
@traceable _simplex_columns(::_SliceCols, U) = U
@traceable _simplex_columns(::_SliceRows, U) = transpose(U)
@traceable _simplex_from_columns(::_SliceCols, P) = P
@traceable _simplex_from_columns(::_SliceRows, P) = permutedims(P)

# Both projections read the same break fractions and log remaining fractions.
@traceable function _simplex_slices_breaks(o, U)
    coordinates = _simplex_columns(o, U)
    n = size(coordinates, 1)
    remaining = n:-1:1
    offsets = log.(remaining)
    z = 1.0 ./ (1.0 .+ exp.(.-(coordinates .+ offsets)))
    return z, log1p.(.-z), remaining
end

@traceable function _simplex_value_from_breaks(o, breaks)
    z, log_remaining, _ = breaks
    groups = size(z, 2)
    # A zero-width packed simplex has just the initial stick, of mass one.
    log_stick = cumsum(vcat(zeros(1, groups), log_remaining); dims = 1)
    p = exp.(log_stick) .* vcat(z, ones(1, groups))
    return _simplex_from_columns(o, p)
end

@traceable function _simplex_logjac_from_breaks(breaks)
    z, log_remaining, remaining = breaks
    # Break j's log remaining fraction occurs in its own Jacobian term
    # and once in each later log stick length, for n + 1 - j copies.
    return sum(log.(z) .+ remaining .* log_remaining)
end

@traceable _simplex_slices_constrain(o, U) =
    _simplex_value_from_breaks(o, _simplex_slices_breaks(o, U))
@traceable _simplex_slices_logjac(o, U) =
    _simplex_logjac_from_breaks(_simplex_slices_breaks(o, U))

# Host inverse: per slice, the vector `simplex_unconstrain`.
_simplex_slices_unconstrain(::_SliceRows, X) =
    permutedims(reduce(hcat, [simplex_unconstrain(X[g, :])
        for g in 1:size(X, 1)]))
_simplex_slices_unconstrain(::_SliceCols, X) =
    reduce(hcat, [simplex_unconstrain(X[:, g]) for g in 1:size(X, 2)])
