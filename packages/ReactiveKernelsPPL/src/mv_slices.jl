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
_slice_scalar_type(::Type{<:Base.RefValue{T}}) where {T} = _slice_scalar_type(T)
_slice_scalar_type(::Type{_SliceElements{A}}) where {A} = _slice_scalar_type(A)
_slice_scalar_type(::Type{_PerSlice{O,A}}) where {O,A} = _slice_scalar_type(A)
_slice_scalar_type(::Type) = Float64

@inline function _mv_acc_type(::Type{A}, ::Type{B}, ::Type{C}) where {A,B,C}
    T = promote_type(Float64, A, B, C)
    return isconcretetype(T) ? T : Float64
end
@inline _mv_acc_type(::Type{A}, ::Type{B}) where {A,B} = _mv_acc_type(A, B, Float64)
@inline _mv_acc_type(::Type{A}) where {A} = _mv_acc_type(A, Float64, Float64)

# Lower-triangular inverse `G = F⁻¹` of a checked `K × K` lower Cholesky factor
# `F` (positive diagonal, zero upper triangle). Written once per entry into a
# zeroed `K × K` matrix so Enzyme reverse reads no uninitialized storage
# (snag `rkppl-mvnormal-s-1df3d9b3`). Computing `G` once per evaluation turns
# per-row Mahalanobis norms into `O(K²)` zero-allocation dot products.
function _lower_triangular_inverse(F::AbstractMatrix)
    k = size(F, 1)
    T = _mv_acc_type(eltype(F))
    G = zeros(T, k, k)
    @inbounds for j in 1:k
        G[j, j] = inv(F[j, j])
        for i in (j + 1):k
            s = zero(T)
            for m in j:(i - 1)
                s += F[i, m] * G[m, j]
            end
            G[i, j] = -s / F[i, i]
        end
    end
    return G
end

# Structural joint MvNormalCholesky runtime helpers for matrix-mean models
# (`eachrow(Y) .~ MvNormalCholesky.(eachrow(M), Ref(L))` with data-sized K).
# One program serves every K; `mutating.jl` registers `MutatingFunctions.apply!!`
# for each `inv` helper so non-allocating samplers keep one K×K buffer (0 B).
function _ppl_mvn_cholesky_inv_row!(G::Matrix{T}, scales::AbstractVector,
        corr::AbstractMatrix) where {T}
    k = length(scales)
    fill!(G, zero(T))
    @inbounds for j in 1:k
        G[j, j] = inv(scales[j] * corr[j, j])
        for i in (j + 1):k
            s = zero(T)
            for l in j:(i - 1)
                s += corr[i, l] * G[l, j]
            end
            G[i, j] = -s / corr[i, i]
        end
    end
    return G
end
function _ppl_mvn_cholesky_inv_row(scales::AbstractVector, corr::AbstractMatrix)
    k = length(scales)
    T = _mv_acc_type(eltype(scales), eltype(corr))
    return _ppl_mvn_cholesky_inv_row!(zeros(T, k, k), scales, corr)
end

function _ppl_mvn_cholesky_inv_col!(G::Matrix{T}, scales::AbstractVector,
        corr::AbstractMatrix) where {T}
    k = length(scales)
    fill!(G, zero(T))
    @inbounds for j in 1:k
        G[j, j] = inv(corr[j, j] * scales[j])
        for i in (j + 1):k
            s = zero(T)
            for l in j:(i - 1)
                s += (corr[i, l] * scales[l]) * G[l, j]
            end
            G[i, j] = -s / (corr[i, i] * scales[i])
        end
    end
    return G
end
function _ppl_mvn_cholesky_inv_col(scales::AbstractVector, corr::AbstractMatrix)
    k = length(scales)
    T = _mv_acc_type(eltype(scales), eltype(corr))
    return _ppl_mvn_cholesky_inv_col!(zeros(T, k, k), scales, corr)
end

function _ppl_mvn_cholesky_inv_scalar!(G::Matrix{T}, scale::Real,
        corr::AbstractMatrix) where {T}
    k = size(corr, 1)
    fill!(G, zero(T))
    @inbounds for j in 1:k
        G[j, j] = inv(scale * corr[j, j])
        for i in (j + 1):k
            s = zero(T)
            for l in j:(i - 1)
                s += corr[i, l] * G[l, j]
            end
            G[i, j] = -s / corr[i, i]
        end
    end
    return G
end
function _ppl_mvn_cholesky_inv_scalar(scale::Real, corr::AbstractMatrix)
    k = size(corr, 1)
    T = _mv_acc_type(typeof(scale), eltype(corr))
    return _ppl_mvn_cholesky_inv_scalar!(zeros(T, k, k), scale, corr)
end

function _ppl_mvn_cholesky_inv_unit!(G::Matrix{T}, corr::AbstractMatrix) where {T}
    k = size(corr, 1)
    fill!(G, zero(T))
    @inbounds for j in 1:k
        G[j, j] = inv(corr[j, j])
        for i in (j + 1):k
            s = zero(T)
            for l in j:(i - 1)
                s += corr[i, l] * G[l, j]
            end
            G[i, j] = -s / corr[i, i]
        end
    end
    return G
end
function _ppl_mvn_cholesky_inv_unit(corr::AbstractMatrix)
    k = size(corr, 1)
    T = _mv_acc_type(eltype(corr))
    return _ppl_mvn_cholesky_inv_unit!(zeros(T, k, k), corr)
end

function _ppl_mvn_cholesky_logdet_vec(scales::AbstractVector, corr::AbstractMatrix)
    T = _mv_acc_type(eltype(scales), eltype(corr))
    s = zero(T)
    @inbounds for i in eachindex(scales)
        s += log(scales[i] * corr[i, i])
    end
    return s
end

function _ppl_mvn_cholesky_logdet_scalar(scale::Real, corr::AbstractMatrix)
    k = size(corr, 1)
    T = _mv_acc_type(typeof(scale), eltype(corr))
    s = zero(T)
    @inbounds for i in 1:k
        s += log(scale * corr[i, i])
    end
    return s
end

function _ppl_mvn_cholesky_logdet_unit(corr::AbstractMatrix)
    k = size(corr, 1)
    T = _mv_acc_type(eltype(corr))
    s = zero(T)
    @inbounds for i in 1:k
        s += log(corr[i, i])
    end
    return s
end

function _ppl_mvn_matrix_sum(Y::AbstractMatrix{<:Real}, M::AbstractMatrix{<:Real},
        G::AbstractMatrix{<:Real}, logdet_val::Real)
    n, K = size(Y)
    nm, Km = size(M)
    (Km == K && (nm == n || nm == 1)) || throw(DimensionMismatch(
        "MvNormalCholesky observes $(n)×$(K) outcomes, but its mean matrix has size $(nm)×$(Km)"))
    size(G) == (K, K) || throw(DimensionMismatch(
        "MvNormalCholesky observes $(K)-wide outcomes, but its factor has size $(size(G))"))
    T = _mv_acc_type(eltype(Y), eltype(M), promote_type(eltype(G), typeof(logdet_val)))
    n == 0 && return zero(T)
    single_row = nm == 1
    quad = zero(T)
    @inbounds for j in 1:K
        for i in 1:n
            mi = single_row ? 1 : i
            z = zero(T)
            for l in 1:j
                z += G[j, l] * (Y[i, l] - M[mi, l])
            end
            quad += z * z
        end
    end
    return n * (-0.5 * K * log(2 * pi) - logdet_val) - 0.5 * quad
end
_ppl_mvn_matrix_sum(Y, M, G, logdet_val) = throw(ArgumentError(
    "MvNormalCholesky matrix observation requires numeric outcome and mean matrices"))

function _ppl_mvn_matrix_pointwise(Y::AbstractMatrix{<:Real}, M::AbstractMatrix{<:Real},
        G::AbstractMatrix{<:Real}, logdet_val::Real)
    n, K = size(Y)
    nm, Km = size(M)
    (Km == K && (nm == n || nm == 1)) || throw(DimensionMismatch(
        "MvNormalCholesky observes $(n)×$(K) outcomes, but its mean matrix has size $(nm)×$(Km)"))
    size(G) == (K, K) || throw(DimensionMismatch(
        "MvNormalCholesky observes $(K)-wide outcomes, but its factor has size $(size(G))"))
    T = _mv_acc_type(eltype(Y), eltype(M), promote_type(eltype(G), typeof(logdet_val)))
    out = Vector{T}(undef, n)
    n == 0 && return out
    single_row = nm == 1
    base = -0.5 * K * log(2 * pi) - logdet_val
    @inbounds for i in 1:n
        mi = single_row ? 1 : i
        sq = zero(T)
        for j in 1:K
            z = zero(T)
            for l in 1:j
                z += G[j, l] * (Y[i, l] - M[mi, l])
            end
            sq += z * z
        end
        out[i] = base - 0.5 * sq
    end
    return out
end
_ppl_mvn_matrix_pointwise(Y, M, G, logdet_val) = throw(ArgumentError(
    "MvNormalCholesky matrix observation requires numeric outcome and mean matrices"))

# `‖G (x - mu)‖₂²` for a lower-triangular `K × K` matrix `G = F⁻¹`, with no
# heap allocations in either primal or Enzyme reverse execution.
@inline function _lower_inv_vector_quad(x::AbstractVector, mu::AbstractVector,
        G::AbstractMatrix)
    k = size(G, 1)
    T = _mv_acc_type(eltype(x), eltype(mu), eltype(G))
    sq = zero(T)
    ox = firstindex(x) - 1
    om = firstindex(mu) - 1
    @inbounds for i in 1:k
        zi = zero(T)
        for j in 1:i
            zi += G[i, j] * (x[ox + j] - mu[om + j])
        end
        sq += zi * zi
    end
    return sq
end

# `‖F⁻¹ (x - mu)‖₂²` for one row and a checked `K × K` lower Cholesky factor `F`,
# solving directly into one zeroed `K`-vector (instead of 1×K and K×1 matrices).
function _lower_solve_vector_quad(x::AbstractVector, mu::AbstractVector,
        F::AbstractMatrix)
    k = size(F, 1)
    T = _mv_acc_type(eltype(x), eltype(mu), eltype(F))
    z = zeros(T, k)
    ox = firstindex(x) - 1
    om = firstindex(mu) - 1
    sq = zero(T)
    @inbounds for i in 1:k
        s = x[ox + i] - mu[om + i]
        for j in 1:(i - 1)
            s -= F[i, j] * z[j]
        end
        zi = s / F[i, i]
        z[i] = zi
        sq += zi * zi
    end
    return sq
end

# Pre-factored and pre-inverted shared lower Cholesky factor (`G = F⁻¹` and
# `logdet = Σ log F[i, i]`), built once per evaluation outside the row loop
# so every row pays only `O(K²)` work and zero heap allocations. `ready == false`
# marks an empty domain or row-varying covariance lane (no shared factor).
struct _PreparedMvNormalFactor{M<:AbstractMatrix,T<:Real}
    G::M
    logdet::T
    ready::Bool
end

function _prepare_mvnormal_factor(Sigma, k::Int)
    F = _covariance_cholesky(Sigma, k)
    T = _mv_acc_type(eltype(F))
    logdet = convert(T, _factor_diagonal_logdet(F, k))
    G = _lower_triangular_inverse(F)
    return _PreparedMvNormalFactor(G, logdet, true)
end

function _prepare_mvnormal_cholesky_factor(F, k::Int)
    logdet_raw = _cholesky_factor_logdet(F, k)
    T = _mv_acc_type(eltype(F))
    logdet = convert(T, logdet_raw)
    G = _lower_triangular_inverse(F)
    return _PreparedMvNormalFactor(G, logdet, true)
end

function _empty_prepared_mvnormal_factor(::Type{E}) where {E}
    T = _mv_acc_type(E)
    return _PreparedMvNormalFactor(zeros(T, 0, 0), zero(T), false)
end

@inline _slice_arg_shared(a) = true
@inline _slice_arg_shared(a::_PerSlice) = _arg_count(a) == 1
@inline _slice_arg_shared(a::_SliceElements{<:Number}) = true
@inline _slice_arg_shared(a::_SliceElements) = length(a.value) == 1

@inline _slice_shared_value(a) = a
@inline _slice_shared_value(a::_SliceElements{<:Number}) = a.value
@inline _slice_shared_value(a::_SliceElements) = first(a.value)

@inline _slice_arg_check_axes(a, n::Int) = nothing
@inline function _slice_arg_check_axes(a::_PerSlice, n::Int)
    c = _arg_count(a)
    c == 1 || c == n || throw(DimensionMismatch(
        "per-slice argument has $c slices, but the declared array has $n"))
    return nothing
end
@inline _slice_arg_check_axes(a::_SliceElements{<:Number}, n::Int) = nothing
@inline function _slice_arg_check_axes(a::_SliceElements, n::Int)
    Base.Broadcast.check_broadcast_axes((Base.OneTo(n),), a.value)
    return nothing
end

@inline _slice_mu_vector(mu::AbstractVector, g::Int) = mu
@inline _slice_mu_vector(mu::_SliceElements, g::Int) =
    mu.value[length(mu.value) == 1 ? firstindex(mu.value) : g]

@inline _slice_scalar_at(a::Number, g::Int) = a
@inline _slice_scalar_at(a::_SliceElements{<:Number}, g::Int) = a.value
@inline _slice_scalar_at(a::_SliceElements, g::Int) =
    a.value[length(a.value) == 1 ? firstindex(a.value) : g]

@inline function _check_varying_slice_mu(what, mu::AbstractVector, k::Int)
    length(mu) == k || throw(DimensionMismatch("$what has slices of " *
        "length $(length(mu)), but the declared slices have length $k"))
    return nothing
end
@inline function _check_varying_slice_mu(what, mu::_PerSlice, k::Int)
    _arg_length(mu) == k || throw(DimensionMismatch("$what has slices of " *
        "length $(_arg_length(mu)), but the declared slices have length $k"))
    return nothing
end
@inline function _check_varying_slice_mu_at(what, mu::_SliceElements, g::Int, k::Int)
    v = _slice_mu_vector(mu, g)
    length(v) == k || throw(DimensionMismatch("$what has slices of " *
        "length $(length(v)), but the declared slices have length $k"))
    return nothing
end
@inline _check_varying_slice_mu_at(what, mu, g::Int, k::Int) = nothing

@inline function _lower_inv_slice_quad(o, B, g::Int, mu::AbstractVector,
        G::AbstractMatrix)
    k = size(G, 1)
    T = _mv_acc_type(eltype(B), eltype(mu), eltype(G))
    sq = zero(T)
    om = firstindex(mu) - 1
    @inbounds for i in 1:k
        zi = zero(T)
        for j in 1:i
            zi += G[i, j] * (_slice_entry(o, B, g, j) - mu[om + j])
        end
        sq += zi * zi
    end
    return sq
end
@inline function _lower_inv_slice_quad(o, B, g::Int, mu::_PerSlice,
        G::AbstractMatrix)
    k = size(G, 1)
    T = _mv_acc_type(eltype(B), eltype(mu.value), eltype(G))
    sq = zero(T)
    @inbounds for i in 1:k
        zi = zero(T)
        for j in 1:i
            zi += G[i, j] * (_slice_entry(o, B, g, j) - _arg_entry(mu, g, j))
        end
        sq += zi * zi
    end
    return sq
end
@inline function _lower_inv_slice_quad(o, B, g::Int, mu::_SliceElements,
        G::AbstractMatrix)
    return _lower_inv_slice_quad(o, B, g, _slice_mu_vector(mu, g), G)
end

function _lower_solve_slice_quad(o, B, g::Int, mu::AbstractVector,
        F::AbstractMatrix)
    k = size(F, 1)
    T = _mv_acc_type(eltype(B), eltype(mu), eltype(F))
    z = zeros(T, k)
    om = firstindex(mu) - 1
    sq = zero(T)
    @inbounds for i in 1:k
        s = _slice_entry(o, B, g, i) - mu[om + i]
        for j in 1:(i - 1)
            s -= F[i, j] * z[j]
        end
        zi = s / F[i, i]
        z[i] = zi
        sq += zi * zi
    end
    return sq
end
function _lower_solve_slice_quad(o, B, g::Int, mu::_PerSlice,
        F::AbstractMatrix)
    k = size(F, 1)
    T = _mv_acc_type(eltype(B), eltype(mu.value), eltype(F))
    z = zeros(T, k)
    sq = zero(T)
    @inbounds for i in 1:k
        s = _slice_entry(o, B, g, i) - _arg_entry(mu, g, i)
        for j in 1:(i - 1)
            s -= F[i, j] * z[j]
        end
        zi = s / F[i, i]
        z[i] = zi
        sq += zi * zi
    end
    return sq
end
@inline function _lower_solve_slice_quad(o, B, g::Int, mu::_SliceElements,
        F::AbstractMatrix)
    return _lower_solve_slice_quad(o, B, g, _slice_mu_vector(mu, g), F)
end

# Varying-slice multivariate normal and Student-t densities hoist shared
# covariance factorization / Cholesky validation (and shared `nu` normalizers)
# once per evaluation so per-slice means (`mus`, `eachrow(M)`) with a shared
# covariance (`Ref(S)`, `[S]`) run in `O(n K²)` with zero per-slice allocations.
# Row-varying covariances (`Ss`) still factor per slice.
for (stem, cholesky, what) in (
        (:mvnormal_cholesky, true, "the MvNormalCholesky mean"),
        (:mvnormal, false, "the MvNormal mean"))
    pointwise = Symbol(:_, stem, :_varying_slices_pointwise)
    total = Symbol(:_, stem, :_varying_slices_logpdf)
    prep_fn = cholesky ? :_prepare_mvnormal_cholesky_factor : :_prepare_mvnormal_factor
    @eval begin
        function $total(o, B, mu, S_arg)
            n, k = _slice_count(o, B), _slice_length(o, B)
            T = _mv_acc_type(eltype(B), _slice_scalar_type(typeof(mu)),
                _slice_scalar_type(typeof(S_arg)))
            n == 0 && return zero(T)
            _slice_arg_check_axes(mu, n)
            _slice_arg_check_axes(S_arg, n)
            mu isa _SliceElements ?
                _check_varying_slice_mu_at($what, mu, 1, k) :
                _check_varying_slice_mu($what, mu, k)
            if _slice_arg_shared(S_arg)
                prep = $prep_fn(_slice_shared_value(S_arg), k)
                k == 0 && return zero(T)
                sq_total = zero(T)
                for g in 1:n
                    _check_varying_slice_mu_at($what, mu, g, k)
                    sq_total += _lower_inv_slice_quad(o, B, g, mu, prep.G)
                end
                return -0.5 * sq_total - n * (0.5 * k * log(2pi) + prep.logdet)
            end
            acc = zero(T)
            for g in 1:n
                _check_varying_slice_mu_at($what, mu, g, k)
                Sg = _slice_argument(S_arg, g, n)
                $(cholesky ? quote
                    logdet = _cholesky_factor_logdet(Sg, k)
                    if k > 0
                        sq = _lower_solve_slice_quad(o, B, g, mu, Sg)
                        acc += -0.5 * sq - (0.5 * k * log(2pi) + logdet)
                    end
                end : quote
                    F = _covariance_cholesky(Sg, k)
                    if k > 0
                        logdet = _factor_diagonal_logdet(F, k)
                        sq = _lower_solve_slice_quad(o, B, g, mu, F)
                        acc += -0.5 * sq - (0.5 * k * log(2pi) + logdet)
                    end
                end)
            end
            return acc
        end
        function $pointwise(o, B, mu, S_arg)
            n, k = _slice_count(o, B), _slice_length(o, B)
            T = _mv_acc_type(eltype(B), _slice_scalar_type(typeof(mu)),
                _slice_scalar_type(typeof(S_arg)))
            out = zeros(T, n)
            n == 0 && return out
            _slice_arg_check_axes(mu, n)
            _slice_arg_check_axes(S_arg, n)
            mu isa _SliceElements ?
                _check_varying_slice_mu_at($what, mu, 1, k) :
                _check_varying_slice_mu($what, mu, k)
            if _slice_arg_shared(S_arg)
                prep = $prep_fn(_slice_shared_value(S_arg), k)
                k == 0 && return out
                norm_c = 0.5 * k * log(2pi) + prep.logdet
                for g in 1:n
                    _check_varying_slice_mu_at($what, mu, g, k)
                    sq = _lower_inv_slice_quad(o, B, g, mu, prep.G)
                    out[g] = -0.5 * sq - norm_c
                end
                return out
            end
            for g in 1:n
                _check_varying_slice_mu_at($what, mu, g, k)
                Sg = _slice_argument(S_arg, g, n)
                $(cholesky ? quote
                    logdet = _cholesky_factor_logdet(Sg, k)
                    if k > 0
                        sq = _lower_solve_slice_quad(o, B, g, mu, Sg)
                        out[g] = -0.5 * sq - (0.5 * k * log(2pi) + logdet)
                    end
                end : quote
                    F = _covariance_cholesky(Sg, k)
                    if k > 0
                        logdet = _factor_diagonal_logdet(F, k)
                        sq = _lower_solve_slice_quad(o, B, g, mu, F)
                        out[g] = -0.5 * sq - (0.5 * k * log(2pi) + logdet)
                    end
                end)
            end
            return out
        end
    end
end

@inline function _mvt_slice_normalizer(nu, k::Int, logdet)
    return DistributionKernelSources.loggamma((nu + k) / 2) -
        DistributionKernelSources.loggamma(nu / 2) -
        0.5 * k * log(nu * pi) - logdet
end

for (stem, cholesky, what) in (
        (:mvt_cholesky, true, "the MvTDistCholesky location"),
        (:mvt, false, "the MvTDist location"))
    pointwise = Symbol(:_, stem, :_varying_slices_pointwise)
    total = Symbol(:_, stem, :_varying_slices_logpdf)
    prep_fn = cholesky ? :_prepare_mvnormal_cholesky_factor : :_prepare_mvnormal_factor
    @eval begin
        function $total(o, B, nu_arg, mu, S_arg)
            n, k = _slice_count(o, B), _slice_length(o, B)
            T = _mv_acc_type(eltype(B),
                promote_type(_slice_scalar_type(typeof(nu_arg)),
                    _slice_scalar_type(typeof(mu))),
                _slice_scalar_type(typeof(S_arg)))
            n == 0 && return zero(T)
            _slice_arg_check_axes(nu_arg, n)
            _slice_arg_check_axes(mu, n)
            _slice_arg_check_axes(S_arg, n)
            mu isa _SliceElements ?
                _check_varying_slice_mu_at($what, mu, 1, k) :
                _check_varying_slice_mu($what, mu, k)
            if _slice_arg_shared(S_arg)
                if _slice_arg_shared(nu_arg)
                    nu = _slice_shared_value(nu_arg)
                    _check_mvt_dof(nu)
                    prep = $prep_fn(_slice_shared_value(S_arg), k)
                    k == 0 && return zero(T)
                    tail = zero(T)
                    for g in 1:n
                        _check_varying_slice_mu_at($what, mu, g, k)
                        sq = _lower_inv_slice_quad(o, B, g, mu, prep.G)
                        tail += log1p(sq / nu)
                    end
                    return n * _mvt_slice_normalizer(nu, k, prep.logdet) -
                        0.5 * (nu + k) * tail
                end
                _check_mvt_dof(_slice_scalar_at(nu_arg, 1))
                prep = $prep_fn(_slice_shared_value(S_arg), k)
                acc = zero(T)
                for g in 1:n
                    _check_varying_slice_mu_at($what, mu, g, k)
                    nu = _slice_scalar_at(nu_arg, g)
                    _check_mvt_dof(nu)
                    if k > 0
                        sq = _lower_inv_slice_quad(o, B, g, mu, prep.G)
                        acc += _mvt_slice_normalizer(nu, k, prep.logdet) -
                            0.5 * (nu + k) * log1p(sq / nu)
                    end
                end
                return acc
            end
            acc = zero(T)
            for g in 1:n
                _check_varying_slice_mu_at($what, mu, g, k)
                nu = _slice_scalar_at(nu_arg, g)
                _check_mvt_dof(nu)
                Sg = _slice_argument(S_arg, g, n)
                $(cholesky ? quote
                    logdet = _cholesky_factor_logdet(Sg, k)
                    if k > 0
                        sq = _lower_solve_slice_quad(o, B, g, mu, Sg)
                        acc += _mvt_slice_normalizer(nu, k, logdet) -
                            0.5 * (nu + k) * log1p(sq / nu)
                    end
                end : quote
                    F = _covariance_cholesky(Sg, k)
                    if k > 0
                        logdet = _factor_diagonal_logdet(F, k)
                        sq = _lower_solve_slice_quad(o, B, g, mu, F)
                        acc += _mvt_slice_normalizer(nu, k, logdet) -
                            0.5 * (nu + k) * log1p(sq / nu)
                    end
                end)
            end
            return acc
        end
        function $pointwise(o, B, nu_arg, mu, S_arg)
            n, k = _slice_count(o, B), _slice_length(o, B)
            T = _mv_acc_type(eltype(B),
                promote_type(_slice_scalar_type(typeof(nu_arg)),
                    _slice_scalar_type(typeof(mu))),
                _slice_scalar_type(typeof(S_arg)))
            out = zeros(T, n)
            n == 0 && return out
            _slice_arg_check_axes(nu_arg, n)
            _slice_arg_check_axes(mu, n)
            _slice_arg_check_axes(S_arg, n)
            mu isa _SliceElements ?
                _check_varying_slice_mu_at($what, mu, 1, k) :
                _check_varying_slice_mu($what, mu, k)
            if _slice_arg_shared(S_arg)
                if _slice_arg_shared(nu_arg)
                    nu = _slice_shared_value(nu_arg)
                    _check_mvt_dof(nu)
                    prep = $prep_fn(_slice_shared_value(S_arg), k)
                    k == 0 && return out
                    norm_c = _mvt_slice_normalizer(nu, k, prep.logdet)
                    half_df = 0.5 * (nu + k)
                    for g in 1:n
                        _check_varying_slice_mu_at($what, mu, g, k)
                        sq = _lower_inv_slice_quad(o, B, g, mu, prep.G)
                        out[g] = norm_c - half_df * log1p(sq / nu)
                    end
                    return out
                end
                _check_mvt_dof(_slice_scalar_at(nu_arg, 1))
                prep = $prep_fn(_slice_shared_value(S_arg), k)
                for g in 1:n
                    _check_varying_slice_mu_at($what, mu, g, k)
                    nu = _slice_scalar_at(nu_arg, g)
                    _check_mvt_dof(nu)
                    if k > 0
                        sq = _lower_inv_slice_quad(o, B, g, mu, prep.G)
                        out[g] = _mvt_slice_normalizer(nu, k, prep.logdet) -
                            0.5 * (nu + k) * log1p(sq / nu)
                    end
                end
                return out
            end
            for g in 1:n
                _check_varying_slice_mu_at($what, mu, g, k)
                nu = _slice_scalar_at(nu_arg, g)
                _check_mvt_dof(nu)
                Sg = _slice_argument(S_arg, g, n)
                $(cholesky ? quote
                    logdet = _cholesky_factor_logdet(Sg, k)
                    if k > 0
                        sq = _lower_solve_slice_quad(o, B, g, mu, Sg)
                        out[g] = _mvt_slice_normalizer(nu, k, logdet) -
                            0.5 * (nu + k) * log1p(sq / nu)
                    end
                end : quote
                    F = _covariance_cholesky(Sg, k)
                    if k > 0
                        logdet = _factor_diagonal_logdet(F, k)
                        sq = _lower_solve_slice_quad(o, B, g, mu, F)
                        out[g] = _mvt_slice_normalizer(nu, k, logdet) -
                            0.5 * (nu + k) * log1p(sq / nu)
                    end
                end)
            end
            return out
        end
    end
end

# Varying Dirichlet slices stay on the existing per-slice loop (no covariance
# matrix to factor).
@traceable function _dirichlet_varying_slices_pointwise(o, B, alpha)
    n = _slice_count(o, B)
    T = promote_type(Float64, eltype(B), _slice_scalar_type(typeof(alpha)))
    out = Vector{T}(undef, n)
    for g in 1:n
        out[g] = _dirichlet_slices_logpdf(_SliceWhole(), _slice_vector(o, B, g),
            _slice_argument(alpha, g, n))
    end
    return out
end
@traceable function _dirichlet_varying_slices_logpdf(o, B, alpha)
    return sum(_dirichlet_varying_slices_pointwise(o, B, alpha))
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

# Covariance validation belongs to the distribution; RK supplies the numerical
# storage adapter around LinearAlgebra. The upper triangle must agree with the
# authoritative lower triangle to Stan's symmetry tolerance (1e-8).
@traceable function _check_covariance(Sigma, k)
    size(Sigma) == (k, k) || throw(DimensionMismatch("MvNormal or MvTDist " *
        "slices have length $k, but the covariance or scale matrix has size " *
        "$(size(Sigma))"))
    for i in 1:k
        for j in 1:k
            if j < i
                ReactiveKernels._runtime_check(abs(Sigma[i, j] - Sigma[j, i]) <= 1e-8,
                    ArgumentError("MvNormal covariance or MvTDist scale matrix is not symmetric"))
            end
        end
    end
    return nothing
end

@traceable function _covariance_cholesky(Sigma, k)
    _check_covariance(Sigma, k)
    return ReactiveKernels._cholesky_lower(Sigma,
        ArgumentError("MvNormal covariance or MvTDist scale matrix is not positive definite"))
end

function _covariance_cholesky!(F::Matrix{Float64}, Sigma::AbstractMatrix{Float64}, k)
    _check_covariance(Sigma, k)
    return ReactiveKernels._cholesky_lower!(F, Sigma,
        ArgumentError("MvNormal covariance or MvTDist scale matrix is not positive definite"))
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
# When the covariance or Cholesky factor is shared across rows, it arrives as
# a `_PreparedMvNormalFactor` (or `_PreparedMvNormalArg` with `shared == true`),
# avoiding per-row Cholesky factorization and heap allocations.
@inline function _ppl_mvnormal_prepared_logdensity(family::String, matrix::String,
        x::AbstractVector, mu::AbstractVector, prep::_PreparedMvNormalFactor)
    k = length(x)
    length(mu) == k || throw(DimensionMismatch("$family observes a vector of " *
        "length $k, but its mean has length $(length(mu))"))
    size(prep.G, 1) == k || throw(DimensionMismatch("$family observes a vector of " *
        "length $k, but its $matrix has size $(size(prep.G))"))
    k == 0 && return zero(_mv_acc_type(eltype(x), eltype(mu), eltype(prep.G)))
    sq = _lower_inv_vector_quad(x, mu, prep.G)
    return -0.5 * sq - (0.5 * k * log(2pi) + prep.logdet)
end

@inline function _ppl_mvnormal_logdensity(x::AbstractVector, mu::AbstractVector,
        prep::_PreparedMvNormalFactor)
    return _ppl_mvnormal_prepared_logdensity("MvNormal", "covariance", x, mu, prep)
end
_ppl_mvnormal_logdensity(x, mu, prep::_PreparedMvNormalFactor) =
    _observed_mvnormal_error("MvNormal", "covariance matrix", x, mu, prep.G)
@inline function _ppl_mvnormal_logdensity(x::AbstractVector, mu::AbstractVector,
        raw::AbstractMatrix, prep::_PreparedMvNormalFactor)
    return prep.ready ?
        _ppl_mvnormal_prepared_logdensity("MvNormal", "covariance", x, mu, prep) :
        _ppl_mvnormal_logdensity(x, mu, raw)
end
@inline _ppl_mvnormal_logdensity(x, mu, raw, prep::_PreparedMvNormalFactor) =
    _ppl_mvnormal_logdensity(x, mu, raw)
function _ppl_mvnormal_logdensity(x::AbstractVector, mu::AbstractVector,
        Sigma::AbstractMatrix)
    _check_observed_mvnormal("MvNormal", "covariance", x, mu, Sigma)
    k = length(x)
    F = _covariance_cholesky(Sigma, k)
    k == 0 && return zero(_mv_acc_type(eltype(x), eltype(mu), eltype(F)))
    logdet = _factor_diagonal_logdet(F, k)
    sq = _lower_solve_vector_quad(x, mu, F)
    return -0.5 * sq - (0.5 * k * log(2pi) + logdet)
end
_ppl_mvnormal_logdensity(x, mu, Sigma) =
    _observed_mvnormal_error("MvNormal", "covariance matrix", x, mu, Sigma)

# `y[i] ~ MvNormalCholesky(mu, L)`: `L` the lower Cholesky factor of the
# covariance (Stan's `multi_normal_cholesky`).
@inline function _ppl_mvnormal_cholesky_logdensity(x::AbstractVector, mu::AbstractVector,
        prep::_PreparedMvNormalFactor)
    return _ppl_mvnormal_prepared_logdensity("MvNormalCholesky", "factor", x, mu, prep)
end
_ppl_mvnormal_cholesky_logdensity(x, mu, prep::_PreparedMvNormalFactor) =
    _observed_mvnormal_error("MvNormalCholesky", "lower Cholesky factor", x, mu, prep.G)
@inline function _ppl_mvnormal_cholesky_logdensity(x::AbstractVector, mu::AbstractVector,
        raw::AbstractMatrix, prep::_PreparedMvNormalFactor)
    return prep.ready ?
        _ppl_mvnormal_prepared_logdensity("MvNormalCholesky", "factor", x, mu, prep) :
        _ppl_mvnormal_cholesky_logdensity(x, mu, raw)
end
@inline _ppl_mvnormal_cholesky_logdensity(x, mu, raw, prep::_PreparedMvNormalFactor) =
    _ppl_mvnormal_cholesky_logdensity(x, mu, raw)
function _ppl_mvnormal_cholesky_logdensity(x::AbstractVector, mu::AbstractVector,
        F::AbstractMatrix)
    _check_observed_mvnormal("MvNormalCholesky", "factor", x, mu, F)
    k = length(x)
    logdet = _cholesky_factor_logdet(F, k)
    k == 0 && return zero(_mv_acc_type(eltype(x), eltype(mu), eltype(F)))
    sq = _lower_solve_vector_quad(x, mu, F)
    return -0.5 * sq - (0.5 * k * log(2pi) + logdet)
end
_ppl_mvnormal_cholesky_logdensity(x, mu, F) =
    _observed_mvnormal_error("MvNormalCholesky", "lower Cholesky factor", x, mu, F)

# Broadcast sum for non-`Ref` covariance lanes (`[S]`, `fill(S)`, or row-varying
# `Ss`). Branching once on `prep.ready` outside the loop keeps the shared path
# strictly zero-allocation per row under reverse-mode Enzyme while row-varying
# lanes factor per row. Inlined so bound `RowSlices` never escape into a
# non-inlined call beside active means.
@inline function _ppl_mvnormal_broadcast_sum_impl(obs, mu, cov,
        prep::_PreparedMvNormalFactor, present, ::Val{cholesky}) where {cholesky}
    p_obs = Base.Broadcast.preprocess(nothing, Base.broadcastable(obs))
    p_mu = Base.Broadcast.preprocess(nothing, Base.broadcastable(mu))
    p_cov = Base.Broadcast.preprocess(nothing, Base.broadcastable(cov))
    T = _mv_acc_type(_slice_scalar_type(typeof(obs)),
        _slice_scalar_type(typeof(mu)),
        promote_type(eltype(prep.G), _slice_scalar_type(typeof(cov))))
    if present === nothing
        bshape = Base.Broadcast.broadcast_shape(axes(p_obs), axes(p_mu), axes(p_cov))
        tot = zero(T)
        if prep.ready
            for I in CartesianIndices(bshape)
                x = @inbounds Base.Broadcast._broadcast_getindex(p_obs, I)
                m = @inbounds Base.Broadcast._broadcast_getindex(p_mu, I)
                tot += cholesky ? _ppl_mvnormal_cholesky_logdensity(x, m, prep) :
                    _ppl_mvnormal_logdensity(x, m, prep)
            end
            return tot
        end
        for I in CartesianIndices(bshape)
            x = @inbounds Base.Broadcast._broadcast_getindex(p_obs, I)
            m = @inbounds Base.Broadcast._broadcast_getindex(p_mu, I)
            s = @inbounds Base.Broadcast._broadcast_getindex(p_cov, I)
            tot += cholesky ? _ppl_mvnormal_cholesky_logdensity(x, m, s) :
                _ppl_mvnormal_logdensity(x, m, s)
        end
        return tot
    end
    p_pres = Base.Broadcast.preprocess(nothing, Base.broadcastable(present))
    bshape = Base.Broadcast.broadcast_shape(axes(p_obs), axes(p_mu), axes(p_cov), axes(p_pres))
    tot = zero(T)
    if prep.ready
        for I in CartesianIndices(bshape)
            (@inbounds Base.Broadcast._broadcast_getindex(p_pres, I)) || continue
            x = @inbounds Base.Broadcast._broadcast_getindex(p_obs, I)
            m = @inbounds Base.Broadcast._broadcast_getindex(p_mu, I)
            tot += cholesky ? _ppl_mvnormal_cholesky_logdensity(x, m, prep) :
                _ppl_mvnormal_logdensity(x, m, prep)
        end
        return tot
    end
    for I in CartesianIndices(bshape)
        (@inbounds Base.Broadcast._broadcast_getindex(p_pres, I)) || continue
        x = @inbounds Base.Broadcast._broadcast_getindex(p_obs, I)
        m = @inbounds Base.Broadcast._broadcast_getindex(p_mu, I)
        s = @inbounds Base.Broadcast._broadcast_getindex(p_cov, I)
        tot += cholesky ? _ppl_mvnormal_cholesky_logdensity(x, m, s) :
            _ppl_mvnormal_logdensity(x, m, s)
    end
    return tot
end

@inline _ppl_mvnormal_broadcast_sum(obs, mu, cov, prep::_PreparedMvNormalFactor,
        present = nothing) =
    _ppl_mvnormal_broadcast_sum_impl(obs, mu, cov, prep, present, Val(false))
@inline _ppl_mvnormal_cholesky_broadcast_sum(obs, mu, cov, prep::_PreparedMvNormalFactor,
        present = nothing) =
    _ppl_mvnormal_broadcast_sum_impl(obs, mu, cov, prep, present, Val(true))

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

# Both projections read the same log simplex columns: Stan's transform, as
# `simplex_constrain` computes it for one vector, with its square roots in the
# coordinates' number type, as there. A zero-width packed simplex is the
# one-entry simplex `[1.0]` of every column.
@traceable function _simplex_slices_log(o, U)
    coordinates = _simplex_columns(o, U)
    j = 1:size(coordinates, 1)
    w = coordinates ./ sqrt.(j .* (j .+ one(eltype(coordinates))))
    z = vcat(zeros(1, size(coordinates, 2)), .-(cumsum(w; dims = 1) .+ j .* w))
    return z .- logsumexp(z; dims = 1)
end

@traceable _simplex_value_from_log(o, L) = _simplex_from_columns(o, exp.(L))

# Each simplex of K entries adds `Σ log(s) + log(K) / 2`.
@traceable _simplex_logjac_from_log(L) =
    sum(L) + size(L, 2) * log(size(L, 1) * one(eltype(L))) / 2

@traceable _simplex_slices_constrain(o, U) =
    _simplex_value_from_log(o, _simplex_slices_log(o, U))
@traceable _simplex_slices_logjac(o, U) =
    _simplex_logjac_from_log(_simplex_slices_log(o, U))

# Host inverse: per slice, the vector `simplex_unconstrain`.
_simplex_slices_unconstrain(::_SliceRows, X) =
    permutedims(reduce(hcat, [simplex_unconstrain(X[g, :])
        for g in 1:size(X, 1)]))
_simplex_slices_unconstrain(::_SliceCols, X) =
    reduce(hcat, [simplex_unconstrain(X[:, g]) for g in 1:size(X, 2)])
