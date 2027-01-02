# Least-squares statistics of bound data for a summed squared residual (snag
# `bound-data-suffi-7c8369bd`; user decision
# `ReactiveKernels:snag.bound-data-suffi-7c8369bd/decisions/2026-11-12T12-04-45-460-1gq53h7`,
# option 1: on by default).
#
# A summed plate whose cells add `(b[i] - a[i]' * θ)^2`, with the response `b`
# and the coefficients `a` bound data and `θ` live values, adds a quadratic
# polynomial in `θ` whose coefficients are sums over the bound rows alone. Its
# sum is, for any least-squares solution `θ̂` of `A * θ ≈ b`,
#
#     sum_i (b[i] - a[i]' * θ)^2 = rss₀ + ‖R * (θ - θ̂)‖²,     R' * R = A' * A,
#
# with `rss₀` the minimum residual sum of squares. Binding computes `R`, `θ̂` and
# `rss₀` once; an evaluation then costs O(k²) per block instead of O(rows * k),
# in the value and in its ordinary reverse.
#
# Precision. Expanding the sum as `b'b - 2θ'A'b + θ'A'Aθ` subtracts large,
# nearly equal numbers. The form above does not, but `θ - θ̂` does, so `θ̂` is
# carried as an unevaluated sum of two doubles (`hi + lo`), refined against the
# residual in compensated arithmetic, and `θ - θ̂` is evaluated as
# `(θ - hi) - lo`. Measured against a 256-bit row-wise sum (decision `1gq53h7`,
# precision table), the tested full-rank cases keep value and gradient at
# least as accurate as the row-wise plate, with improvements for shifted
# responses. This is not a guarantee over arbitrary conditioning or live
# parameter magnitudes; deficient factors need the row fallback below.
#
# Blocks. A location read through a bound matrix (`X * beta`, plus live scalars
# with bound per-row coefficients) is one block over every row. A location
# whose live values are gathered through one bound index (`alpha[g] .+ f .*
# beta[g]`) is one block per index value present in the data: `θ` of a block
# is the gathered entries at that value. Rows need not be sorted or contiguous.
#
# Admission. The statistics are usable only when every bound entry is finite
# and pass a row-count cost heuristic (`_LS_MINIMUM_ROWS_PER_PARAMETER`). A
# block without numerically independent columns is not factored: roundoff in
# its QR factor can turn a null-space direction into a nonzero residual, and
# refinement can amplify an unstable fitted centre. The one block of a dense
# location then keeps the authored rows. A grouped block keeps its own rows
# instead, merged where they are equal (`_ls_distinct_rows!`): a group whose
# column is zero or constant, or that has a single row, is one row, weighted by
# its row count, at the mean of its responses. The other blocks keep their
# factors. Only array-backed designs may be copied entry by entry. For a
# single product, a sparse or explicitly supported lazy design can supply
# temporary columns through its own products (`_ls_bind_product`). Other
# designs keep the authored product. An unusable binding stores
# `usable = false` and `rss₀ = NaN`, with a
# zero factor, so an evaluation returns NaN with finite intermediate values: a
# caller that falls back to its own loop on a non-finite result differentiates
# a zero adjoint through finite values only. Whether to use them is decided by
# the data at binding; the compiled program is the same for every binding.

# --- compensated arithmetic --------------------------------------------------

@inline function _ls_two_sum(a::Float64, b::Float64)
    s = a + b
    v = s - a
    (s, (a - (s - v)) + (b - v))
end
@inline _ls_two_prod(a::Float64, b::Float64) = (p = a * b; (p, fma(a, b, -p)))
@inline function _ls_dd_add(ah::Float64, al::Float64, bh::Float64, bl::Float64)
    s, e = _ls_two_sum(ah, bh)
    e += al + bl
    _ls_two_sum(s, e)
end

# `b[i] - A[i, :]' * (hi + lo)` as a double-double.
@inline function _ls_residual(A::AbstractMatrix{Float64}, b::AbstractVector{Float64},
                              hi::AbstractVector{Float64}, lo::AbstractVector{Float64}, i::Int)
    rh, rl = b[i], 0.0
    @inbounds for j in eachindex(hi)
        ph, pl = _ls_two_prod(A[i, j], hi[j])
        pl += A[i, j] * lo[j]
        rh, rl = _ls_dd_add(rh, rl, -ph, -pl)
    end
    (rh, rl)
end

# --- statistics --------------------------------------------------------------

# Mean rows per block parameter below which a binding keeps its rows: the
# statistics cost about k²/2 multiply-adds per block, the rows about k per row.
const _LS_MINIMUM_ROWS_PER_PARAMETER = 2
# Refinement passes of θ̂ against its compensated residual.
const _LS_REFINEMENTS = 3

# --- whether a fit is close enough -------------------------------------------
#
# A caller divides the sum of squares by the square of a scale that binding
# does not know, so an error too small to matter at an ordinary scale is a wrong
# density at a small one (todo `0xr7nr0`). What has to be small is the error
# relative to the sum itself.
#
# Let `c = hi + lo` be the kept centre, `r = b - A * c` its residual and
# `d = A * (θ - c)` (rows divided by their scales). A call returns
# `F = ‖r‖² + ‖d‖²`; the sum of squares at `θ` is `S = ‖r - d‖² = F - 2⟨r, d⟩`.
# `d` lies in the span of the columns, so `|F - S| ≤ 2 e ‖d‖` with `e` the norm
# of the part of `r` in that span, which is 0 at the least-squares solution.
# Hence `|F - S| / F` is at most `e / ‖r‖` (`2‖r‖‖d‖ ≤ F`), and at most `2 e / L`
# where every call has `‖d‖ ≥ L` (`_ls_nearest`): for every `θ`, and after a
# division by any scale. `r` itself is computed, with an error of at most `η`
# (`_ls_residual_error`): that moves `e` by at most `η` and `‖r‖²` by at most
# `2‖r‖η + η²`, in all by `3η / ‖r‖` or `3η / L` of `F` and a square of it, for
# which `4η` stands below. A fit has to meet this limit, or be exact
# (`_ls_meets_row`); otherwise the binding keeps its rows. The limit is on the
# sum of squares. It says nothing about the rounding of a call.
const _LS_CENTRE_TOLERANCE = 2.0^-40
# The squares of a small residual and of its errors can fall below the range of
# `Float64`. A fit that is not proven exact therefore starts its `η²` at this,
# far above what all of its rows can lose there, so that nothing counts as 0
# only because its square is too small.
const _LS_SMALLEST_SQUARE = floatmin(Float64)
# `nearest()` is a bound of `L`, computed only where the residual is too small.
function _ls_centred(nearest, e2, η2, rss0)
    e, η = sqrt(e2), sqrt(η2)
    e + 4η <= _LS_CENTRE_TOLERANCE * sqrt(rss0) ||
        2e + 4η <= _LS_CENTRE_TOLERANCE * nearest()
end
# A bound of `L`, for a triangle `R` and the low parts of the centre in its
# order. `hi` is the `Float64` nearest to `hi + lo`, so a `Float64` coefficient
# misses entry `j` of the centre by at least `|lo[j]|`. With `u = R * x`, entry
# `j` of `x` is `⟨R' \ eⱼ, u⟩`, so `‖u‖ ≥ |lo[j]| / ‖R' \ eⱼ‖` (Cauchy-Schwarz).
function _ls_nearest(R, lo)
    L = 0.0
    for j in eachindex(lo)
        iszero(lo[j]) && continue
        unit = [i == j ? 1.0 : 0.0 for i in eachindex(lo)]
        L = max(L, abs(lo[j]) / norm(UpperTriangular(R)' \ unit))
    end
    L
end
# The error of a residual of `k` products summed as pairs (`_ls_dd_add`). With
# `u = 2^-53` and `size` the sum of the terms' magnitudes, one step rounds its
# low parts by at most `7u² * size` and its product's by `3u²` of the product:
# `(7k + 3)u² * size` in all, below `(k + 1) * 2^-103 * size`. What a step
# loses below the range of `Float64` is a few times `2^-1074`.
_ls_residual_error(k, size) = (k + 1) * (2.0^-103 * size + 2.0^-1070)

# Whether `b == Σ x * θ` exactly over the pairs `terms`, for finite numbers.
# Sums and products whose error terms are all zero are exact (`TwoSum` and
# `TwoProduct`: Ogita, Rump and Oishi, "Accurate Sum and Dot Product", SIAM J.
# Sci. Comput. 26 (2005)); an error term below the range of `Float64` cannot be
# read, so a tiny product does not count. What they leave open is decided in
# exact fractions.
function _ls_meets_row(b::Float64, terms)
    rest = b
    for (x, θ) in terms
        p, ep = _ls_two_prod(x, θ)
        rest, es = _ls_two_sum(rest, -p)
        iszero(ep) && iszero(es) && (abs(p) > 2.0^-900 || iszero(x) || iszero(θ)) ||
            return Rational{BigInt}(b) ==
                sum(((x, θ),) -> Rational{BigInt}(x) * Rational{BigInt}(θ), terms)
    end
    iszero(rest)
end
# `b - Σ x * (hi + lo)` over the triples `terms`, and a bound of its error: the
# products as pairs, summed as in threefold precision (Ogita, Rump and Oishi, as
# above: Algorithm 4.8 with `K = 3`, Proposition 4.10). About ten times the work of
# a residual in pairs, so only for a fit that `η` alone keeps from the limit: one
# that leaves only the last digits of its terms. Such a fit is right only where its
# columns and response are the author's own numbers (`given`): one rounding of
# theirs is as large as what it leaves. `p` is a buffer.
function _ls_threefold_residual!(p::Vector{Float64}, b::Float64, terms)
    push!(empty!(p), b)
    for (x, hi, lo) in terms
        push!(p, _ls_two_prod(x, -hi)..., _ls_two_prod(x, -lo)...)
    end
    n, size = length(p), sum(abs, p)
    for _ in 1:2, i in 2:n
        p[i], p[i-1] = _ls_two_sum(p[i], p[i-1])
    end
    rest = foldl(+, p)
    rest, 2.0^-52 * abs(rest) + 2 * (2.0^-52 * (2n - 2))^3 * size + n * 2.0^-1070
end
_ls_not_given() = false

# The coefficients to try as an exact fit: the centre rounded, and 0 for one that
# no row can tell from 0 (refinement leaves about 1e-60 there). `entry` and
# `largest` are the largest magnitudes of its column and of the response.
_ls_candidate(x, entry, largest) = abs(x) * entry <= eps(Float64) * largest ? 0.0 : x

"""
    _LSStatistics

Bound-data least-squares statistics of `blocks` factored blocks of `k`
parameters, stored block first, so that one entry of every block is
contiguous. Block `j`'s factor is `factor[j, :, :]` (upper triangular `R_p` of
a column-pivoted QR, `A[:, perm] = Q * R_p`), its pivot `perm[j, :]`, its
solution `hi[j, :] + lo[j, :]`. `groups[j]` is the index value block `j`
gathers its parameters at (empty for one dense block); a grouped block's
factor is triangular in the order of its sources, with `perm[j, :] == 1:k`
(`_ls_block!`), and `consecutive` says that `groups` is the range of its first
and last value.

A grouped block whose columns are not independent is kept as its distinct rows
(`_ls_distinct_rows!`): row `j` gathers at `rowgroups[j]`, has the coefficients
`rowcoef[j, :]`, the weight `rowweight[j]` (its count of equal rows, or the sum
of their inverse squared scales) and the weighted mean response
`rowhi[j] + rowlo[j]`. `first_group` and `last_group` bound every index value
read, of blocks and rows (`last_group < first_group` when none is). `rss0` is
the minimum residual sum of squares over every block and row, `rows` the bound
row count. A finite `reach` says that the solution meets every row of the author's
own numbers in exact arithmetic (`_ls_proven`), and that the magnitudes of no row's
coefficients sum to more than it (`_ls_reach`).
"""
struct _LSStatistics
    k::Int
    blocks::Int
    factor::Array{Float64,3}
    perm::Matrix{Int}
    hi::Matrix{Float64}
    lo::Matrix{Float64}
    groups::Vector{Int}
    consecutive::Bool
    first_group::Int
    last_group::Int
    rowgroups::Vector{Int}
    rowcoef::Matrix{Float64}
    rowweight::Vector{Float64}
    rowhi::Vector{Float64}
    rowlo::Vector{Float64}
    rss0::Float64
    rows::Int
    usable::Bool
    reach::Float64
end

# Statistics without kept rows: one dense block (`groups` empty) or factored
# groups only.
function _LSStatistics(k::Int, blocks::Int, factor::Array{Float64,3}, perm::Matrix{Int},
                       hi::Matrix{Float64}, lo::Matrix{Float64}, groups::Vector{Int},
                       rss0::Float64, rows::Int, usable::Bool)
    _LSStatistics(k, blocks, factor, perm, hi, lo, groups, Int[], zeros(0, k),
                  Float64[], Float64[], Float64[], rss0, rows, usable)
end
function _LSStatistics(k::Int, blocks::Int, factor::Array{Float64,3}, perm::Matrix{Int},
                       hi::Matrix{Float64}, lo::Matrix{Float64}, groups::Vector{Int},
                       rowgroups::Vector{Int}, rowcoef::Matrix{Float64},
                       rowweight::Vector{Float64}, rowhi::Vector{Float64},
                       rowlo::Vector{Float64}, rss0::Float64, rows::Int, usable::Bool)
    consecutive = !isempty(groups) && widen(last(groups)) - first(groups) == length(groups) - 1
    read = isempty(rowgroups) ? groups : vcat(groups, rowgroups)
    first_group, last_group = isempty(read) ? (1, 0) : extrema(read)
    _LSStatistics(k, blocks, factor, perm, hi, lo, groups, consecutive, first_group,
                  last_group, rowgroups, rowcoef, rowweight, rowhi, rowlo, rss0, rows, usable, Inf)
end

function _ls_unusable(k::Int, blocks::Int, groups::Vector{Int}, rows::Int)
    perm = Int[c for _ in 1:blocks, c in 1:k]
    _LSStatistics(k, blocks, zeros(blocks, k, k), perm, zeros(blocks, k),
        zeros(blocks, k), groups, NaN, rows, false)
end

# Refine a weighted QR solution against the original, unscaled rows.
function _ls_refined_solution(F, A, b, response, scales)
    n, k = size(A)
    θh = F \ response
    θl = zeros(k)
    r = Vector{Float64}(undef, n)
    for _ in 1:_LS_REFINEMENTS
        for i in 1:n
            rh, rl = _ls_residual(A, b, θh, θl, i)
            r[i] = scales === nothing ? rh + rl : (rh + rl) / scales[i]
        end
        δ = F \ r
        for c in 1:k
            θh[c], θl[c] = _ls_dd_add(θh[c], θl[c], δ[c], 0.0)
        end
    end
    return θh, θl
end

# The `Float64` coefficients that meet every row exactly, or `nothing`. Data
# with a residual leave at the first row that `(hi, lo)` does not meet to
# rounding. A row of zeros has no size of its own to round by, so the largest
# response counts too.
function _ls_exact_solution(A, b, hi, lo)
    largest = maximum(abs, b)
    for i in eachindex(b)
        abs(first(_ls_residual(A, b, hi, lo, i))) <=
            eps(Float64) * max(largest, _ls_row_size(A, b, hi, i)) || return nothing
    end
    θ = Float64[_ls_candidate(hi[c], maximum(abs, view(A, :, c)), largest) for c in eachindex(hi)]
    meets(i) = _ls_meets_row(b[i], ((A[i, c], θ[c]) for c in eachindex(θ)))
    all(meets, eachindex(b)) ? θ : nothing
end
function _ls_row_size(A, b, θ, i)
    size = abs(b[i])
    @inbounds for c in eachindex(θ)
        size += abs(A[i, c] * θ[c])
    end
    size
end

function _ls_independent_factor(R, rows, min_rcond = 0.0)
    # Even a finite design can have a column norm larger than floatmax().
    # LAPACK's singular-value calculation needs a finite triangular factor.
    all(isfinite, R) || return false
    # Test the small factor, reusing the QR already needed for preparation.
    # Include the original row count in the tolerance: accumulated QR roundoff
    # can otherwise make exactly repeated columns appear independent when n≫k.
    # The rank-deficient counterexample in statistics_alternatives.jl has exact
    # RSS zero but the unguarded statistic returns 15.6 and gradient [120,120].
    k = size(R, 2)
    rank(R; rtol = max(min_rcond, max(rows, k) * eps(Float64))) == k
end

# One block: fill block `j` from the rows of `A` and `b`; return its rss₀ as a
# double-double (hi, lo) pair and the squares of `e` and `η`
# (`_LS_CENTRE_TOLERANCE`), `:deficient` when the factor cannot safely
# represent independent parameter directions (`_ls_independent_factor`), or
# `nothing` when a scaled entry is not finite. With `original_order`, the
# factor stored is triangular in the columns' own order: `R_p * P'`, the
# pivoted factor with its columns put back, is factored once more,
# `R_p * P' = Q₀ * R₀`, so `‖R₀ * d‖ = ‖R_p * (P' * d)‖` for every `d` and the
# evaluation reads no pivot. `threefold` measures the residual a second time
# (`_ls_threefold_residual!`).
function _ls_block!(factor::Array{Float64,3}, perm::Matrix{Int}, hi::Matrix{Float64},
                    lo::Matrix{Float64}, j::Int, A::Matrix{Float64}, b::Vector{Float64}, scales;
                    original_order::Bool = false, min_rcond = 0.0, threefold::Bool = false)
    n, k = size(A)
    design = scales === nothing ? A : A ./ scales
    response = scales === nothing ? b : b ./ scales
    all(isfinite, design) && all(isfinite, response) || return nothing
    F = qr(design, ColumnNorm())
    R = F.R
    _ls_independent_factor(R, n, min_rcond) || return :deficient
    if original_order
        unpivoted = zeros(k, k)
        @inbounds for c in 1:k, r in 1:c
            unpivoted[r, F.p[c]] = R[r, c]
        end
        R0 = qr(unpivoted).R
        @inbounds for c in 1:k, r in 1:c
            factor[j, r, c] = R0[r, c]
        end
        perm[j, :] .= 1:k
    else
        @inbounds for c in 1:k, r in 1:min(n, k, c)
            factor[j, r, c] = R[r, c]
        end
        perm[j, :] .= F.p
    end
    θh, θl = _ls_refined_solution(F, A, b, response, scales)
    exact = _ls_exact_solution(A, b, θh, θl)
    if exact !== nothing
        hi[j, :] .= exact
        lo[j, :] .= 0.0
        return (0.0, 0.0, 0.0, 0.0)
    end
    hi[j, :] .= θh
    lo[j, :] .= θl
    # Σ (rh + rl)², compensated.
    sh, sl = 0.0, 0.0
    left, η2, parts = Vector{Float64}(undef, n), _LS_SMALLEST_SQUARE, Float64[]
    for i in 1:n
        if threefold
            rh, η = _ls_threefold_residual!(parts, b[i], ((A[i, c], θh[c], θl[c]) for c in 1:k))
            rl = 0.0
        else
            rh, rl = _ls_residual(A, b, θh, θl, i)
            η = _ls_residual_error(k, _ls_row_size(A, b, θh, i))
        end
        if scales !== nothing
            rh, rl, η = rh / scales[i], rl / scales[i], η / scales[i]
        end
        left[i] = rh + rl
        η2 += η * η
        ph, pl = _ls_two_prod(rh, rh)
        pl += 2 * rh * rl
        sh, sl = _ls_dd_add(sh, sl, ph, pl)
    end
    # The part of the residual in the span of the columns, by the same QR.
    lmul!(F.Q', left)
    (sh, sl, sum(abs2, view(left, 1:min(n, k))), η2)
end

_ls_finite(xs) = all(isfinite, xs)

"""
    _ls_statistics_dense(A, b)

Statistics of one block over every row: `A` is the bound design (one column
per live scalar or vector entry, in the order the evaluation reads them), `b`
the bound response.
"""
function _ls_statistics_dense(A::AbstractMatrix{<:Real}, b::AbstractVector{<:Real}, scales = nothing;
                              given = _ls_not_given, limit::Bool = true)
    n, k = size(A)
    length(b) == n || throw(DimensionMismatch(
        "least-squares statistics: $(n) design rows, $(length(b)) responses"))
    _ls_dense_fit(Matrix{Float64}(A), Vector{Float64}(b), scales, 0.0; given, limit)
end

# Accept an owned matrix so a design assembled from products does not need
# another n × k copy before the QR. `given()` says whether `Af` and `bf` are the
# author's own numbers; `limit = false` leaves the limit to a caller that
# measures the fit against other rows (`_ls_mixed_settled`).
function _ls_dense_fit(Af::Matrix{Float64}, bf::Vector{Float64}, scales, min_rcond;
                       given = _ls_not_given, limit::Bool = true, threefold::Bool = false)
    n, k = size(Af)
    usable = k >= 1 && n >= _LS_MINIMUM_ROWS_PER_PARAMETER * k &&
        _ls_finite(Af) && _ls_finite(bf)
    usable || return _ls_unusable(k, 1, Int[], n)
    factor = zeros(1, k, k)
    perm = Matrix{Int}(undef, 1, k)
    hi = zeros(1, k)
    lo = zeros(1, k)
    result = _ls_block!(factor, perm, hi, lo, 1, Af, bf, scales; min_rcond, threefold)
    result isa Tuple || return _ls_unusable(k, 1, Int[], n)
    sh, sl, e2, η2 = result
    nearest() = _ls_nearest(factor[1, :, :], lo[1, perm[1, :]])
    if limit && !_ls_centred(nearest, e2, η2, sh + sl)
        !threefold && _ls_centred(nearest, e2, 0.0, sh + sl) && given() ||
            return _ls_unusable(k, 1, Int[], n)
        return _ls_dense_fit(Af, bf, scales, min_rcond; threefold = true)
    end
    _LSStatistics(k, 1, factor, perm, hi, lo, Int[], sh + sl, n, true)
end

# The rows of a grouped block without independent columns, as entries of the
# kept rows (`_LSStatistics`): rows with equal coefficients are one entry, of
# weight `W = Σ wᵢ⁻²` (`wᵢ = 1` without scales) at the weighted mean `ȳ` of
# their responses. Then `Σ wᵢ⁻² (bᵢ - s)² = W (s - ȳ)² + Σ wᵢ⁻² (bᵢ - ȳ)²` for
# every value `s` of their common location, exactly: the first term is what an
# evaluation adds, the second is returned as this block's part of rss₀, a
# double-double (hi, lo) pair. `ȳ` is carried as a double-double, so the term
# reads `(s - hi) - lo` as a fitted block does. A single row has `W = 1` and
# `ȳ = bᵢ` without scales: its term is the authored square. `nothing` where a
# weight or mean is not finite.
function _ls_distinct_rows!(rowgroups::Vector{Int}, rowcoef::Vector{Vector{Float64}},
                            rowweight::Vector{Float64}, rowhi::Vector{Float64},
                            rowlo::Vector{Float64}, group::Int, A::Matrix{Float64},
                            b::Vector{Float64}, scales)
    slot = Dict{Vector{Float64},Int}()
    members = Vector{Int}[]
    for i in axes(A, 1)
        j = get!(slot, A[i, :]) do
            push!(members, Int[])
            length(members)
        end
        push!(members[j], i)
    end
    sh, sl, η2 = 0.0, 0.0, 0.0
    for rows in members
        # Σ wᵢ⁻² and Σ wᵢ⁻² bᵢ, compensated.
        wh, wl, th, tl = 0.0, 0.0, 0.0, 0.0
        for i in rows
            u = scales === nothing ? 1.0 : inv(scales[i])^2
            wh, wl = _ls_dd_add(wh, wl, u, 0.0)
            ph, pl = _ls_two_prod(u, b[i])
            th, tl = _ls_dd_add(th, tl, ph, pl)
        end
        weight = wh + wl
        isfinite(weight) && weight > 0 || return nothing
        # Equal responses are their own mean, without a rounding of the ratio.
        equal = all(i -> b[i] == b[first(rows)], rows)
        mh, ml = equal ? (b[first(rows)], 0.0) : _ls_ratio(th, tl, wh, wl)
        isfinite(mh) && isfinite(ml) || return nothing
        equal || (η2 += _LS_SMALLEST_SQUARE)
        for i in rows
            rh, rl = _ls_dd_add(b[i], 0.0, -mh, -ml)
            if scales !== nothing
                rh, rl = rh / scales[i], rl / scales[i]
            end
            ph, pl = _ls_two_prod(rh, rh)
            pl += 2 * rh * rl
            sh, sl = _ls_dd_add(sh, sl, ph, pl)
            # The mean is a ratio of two sums over the rows, right to a few
            # `2^-104` for each of them.
            equal || (η2 += _ls_residual_error(length(rows) + 1, 2 * abs(b[i]) + abs(mh))^2 /
                (scales === nothing ? 1.0 : scales[i]^2))
        end
        push!(rowgroups, group)
        push!(rowcoef, A[first(rows), :])
        push!(rowweight, weight)
        push!(rowhi, mh)
        push!(rowlo, ml)
    end
    isfinite(sh) && isfinite(sl) || return nothing
    (sh, sl, 0.0, η2)
end

"""
    _ls_statistics_grouped(index, columns, b, scales = nothing, derived = false)

Statistics of one block per value of the bound `index` present in the data.
`columns` holds one bound per-row coefficient vector per gathered live source
(`ones` for a source added as is), `b` the bound response. `derived` says that
a coefficient is computed from bound data by more than a product
(`_ls_product_coefficient`): such a location needs the rows per value of
`_ls_blocks_pay` as well.
"""
function _ls_statistics_grouped(index::AbstractVector{<:Integer},
                                columns::Tuple{Vararg{AbstractVector{<:Real}}},
                                b::AbstractVector{<:Real}, scales = nothing,
                                derived::Bool = false; given = _ls_not_given)
    n = length(b)
    k = length(columns)
    length(index) == n && all(c -> length(c) == n, columns) || throw(DimensionMismatch(
        "least-squares statistics: index, coefficient columns and responses differ in length"))
    partition = _bound_row_groups((index,))
    labels = index[partition.lanes]
    all(g -> typemin(Int) <= g <= typemax(Int), labels) || return _ls_unusable(k, 0, Int[], n)
    # The statistic exposes blocks in ascending index order. Only the groups
    # need ordering; their rows already have a stable bind-time partition.
    block_order = issorted(labels) ? eachindex(labels) : sortperm(labels)
    row_order = isempty(partition.order) ? Base.OneTo(n) : partition.order
    _ls_bind_grouped_blocks(partition, labels, block_order, row_order, columns, b, scales,
                            derived; given)
end

# The block loop specializes on both orderings. Contiguous groups use a
# range of physical rows, and shuffled groups use a view of their permutation.
function _ls_bind_grouped_blocks(partition, labels, block_order, row_order, columns, b,
                                 scales, derived::Bool; given = _ls_not_given,
                                 threefold::Bool = false)
    n, k = length(b), length(columns)
    groups = Int[labels[g] for g in block_order]
    blocks = length(groups)
    usable = k >= 1 && n >= _LS_MINIMUM_ROWS_PER_PARAMETER * k * blocks &&
        (!derived || _ls_blocks_pay(n, k, blocks)) && all(_ls_finite, columns) && _ls_finite(b)
    usable || return _ls_unusable(k, blocks, groups, n)
    factor = zeros(blocks, k, k)
    perm = Matrix{Int}(undef, blocks, k)
    hi = zeros(blocks, k)
    lo = zeros(blocks, k)
    factored = falses(blocks)
    rowgroups, rowcoef, rowweight, rowhi, rowlo = Int[], Vector{Float64}[], Float64[], Float64[], Float64[]
    sh, sl, e2, η2 = 0.0, 0.0, 0.0, 0.0
    for j in 1:blocks
        g = block_order[j]
        start = partition.starts[g]
        rows = view(row_order, start:start + partition.counts[g] - 1)
        A = Matrix{Float64}(undef, length(rows), k)
        for (c, column) in enumerate(columns), (r, i) in enumerate(rows)
            A[r, c] = column[i]
        end
        bj = Float64[b[i] for i in rows]
        sj = scales === nothing ? nothing : view(scales, rows)
        result = _ls_block!(factor, perm, hi, lo, j, A, bj, sj; original_order = true, threefold)
        if result === :deficient
            # This group keeps its own rows; the other blocks keep their factors.
            result = _ls_distinct_rows!(rowgroups, rowcoef, rowweight, rowhi, rowlo,
                groups[j], A, bj, sj)
        else
            factored[j] = true
        end
        result === nothing && return _ls_unusable(k, blocks, groups, n)
        bh, bl, be2, bη2 = result
        sh, sl = _ls_dd_add(sh, sl, bh, bl)
        e2 += be2
        η2 += bη2
    end
    keep = findall(factored)
    # Each block has coefficients of its own, so the squares of their least
    # distances add.
    nearest() = norm(Float64[_ls_nearest(factor[j, :, :], lo[j, perm[j, :]]) for j in keep])
    if !_ls_centred(nearest, e2, η2, sh + sl)
        !threefold && isempty(rowgroups) && _ls_centred(nearest, e2, 0.0, sh + sl) && given() ||
            return _ls_unusable(k, blocks, groups, n)
        return _ls_bind_grouped_blocks(partition, labels, block_order, row_order, columns, b,
                                       scales, derived; threefold = true)
    end
    coef = isempty(rowcoef) ? zeros(0, k) : permutedims(reduce(hcat, rowcoef))
    _LSStatistics(k, length(keep), factor[keep, :, :], perm[keep, :], hi[keep, :], lo[keep, :],
        groups[keep], rowgroups, coef, rowweight, rowhi, rowlo, sh + sl, n, true)
end

include("mixed_least_squares.jl")

# --- evaluation --------------------------------------------------------------

# The live values of one dense block, `θ` the concatenation of `sources`: a
# number is one entry, a vector its entries in order.
@inline _ls_source_length(x::Number) = 1
@inline _ls_source_length(x::AbstractVector) = length(x)
@inline _ls_source_entry(x::Number, j) = x
@inline _ls_source_entry(x::AbstractVector, j) = x[firstindex(x) + j - 1]
# Above 32 entries Base.tail leaves a call to argtail dispatched at run
# time. A tuple of Float64 coefficients has exactly one entry per column.
@inline _ls_long_scalars(xs::Tuple) = length(xs) > 32 && xs isa Tuple{Vararg{Float64}}
@inline _ls_dense_entry(s::Tuple{Any}, j) = _ls_source_entry(first(s), j)
@inline function _ls_dense_entry(s::Tuple, j)
    _ls_long_scalars(s) && return s[j]
    n = _ls_source_length(first(s))
    j <= n ? _ls_source_entry(first(s), j) : _ls_dense_entry(Base.tail(s), j - n)
end
@inline _ls_sources_length(::Tuple{}) = 0
@inline _ls_sources_length(s::Tuple) = _ls_source_length(first(s)) + _ls_sources_length(Base.tail(s))

# ‖R_p * (θ[perm] - θ̂[perm])‖² of block `b`, `θ` read by `entry(c)`. Only the
# statistics' own arrays are read in bounds: a live source keeps its bounds
# check, so an index value beyond it raises as the row-wise gather does.
@inline _ls_block_norm(s::_LSStatistics, b::Int, entry::F) where {F} =
    _ls_distance_norm(s, b, p -> (entry(p) - @inbounds(s.hi[b, p])) - @inbounds(s.lo[b, p]))
# The same with the distance `θ[p] - θ̂[p]` given by `distance(p)`.
@inline function _ls_distance_norm(s::_LSStatistics, b::Int, distance::F) where {F}
    k = s.k
    total = 0.0
    for r in 1:k
        u = 0.0
        for c in r:k
            u += @inbounds(s.factor[b, r, c]) * distance(@inbounds s.perm[b, c])
        end
        total += u * u
    end
    total
end

"""
    _ls_rss_dense(s, sources)

The residual sum of squares at `θ`, the concatenation of `sources` (numbers
and vectors, in the order of the design's columns).
"""
function _ls_rss_dense(s::_LSStatistics, sources::Tuple)
    _ls_sources_length(sources) == s.k || throw(DimensionMismatch(
        "least-squares statistics of $(s.k) parameters read $(_ls_sources_length(sources))"))
    if sources isa Tuple{Vararg{Number}}
        return s.rss0 + _ls_dense_norm(s, _ls_distances(s, sources))
    end
    s.rss0 + _ls_block_norm(s, 1, j -> _ls_dense_entry(sources, j))
end
# The extension checks the loaded Enzyme once. In repro_enzyme_permuted_squares.jl
# a permutation of 64 Float64 distances already loses two slopes. Float32
# coefficients give Float64 distances too (Enzyme snag julia-1-12-rever-29197a99).
const _LS_PERMUTATION_LOST = Ref(false)
@inline function _ls_check_permutation(d::Tuple)
    if length(d) >= 64 && EnzymeCore.within_autodiff() && _LS_PERMUTATION_LOST[]
        throw(ArgumentError("Enzyme on Julia 1.12 can silently return zero slopes when " *
            "reordering 64 or more fit coefficients (seen with Enzyme 0.13.240). " *
            "Use Enzyme dogfood with the float_stack_slot repair."))
    end
    nothing
end
@inline function _ls_dense_norm(s::_LSStatistics, d::Tuple{T,Vararg{T}}) where {T}
    _ls_check_permutation(d)
    foldl((total, u) -> total + u * u, _ls_triangle(s, d); init = 0.0)
end
# Distances of different types, as a dual number beside a `Float64`: which of them the
# fit's order asks for is known only in the call, and indexing them there would box it.
@inline _ls_dense_norm(s::_LSStatistics, d::Tuple) =
    _ls_distance_norm(s, 1, p -> _ls_dense_entry(d, p))

# `θ - (hi + lo)` of a dense block of numbers, in the author's order.
@inline _ls_distances(s::_LSStatistics, sources::Tuple{Vararg{Number,K}}) where {K} =
    ntuple(j -> (sources[j] - @inbounds(s.hi[1, j])) - @inbounds(s.lo[1, j]), Val(K))
# `R d[perm]`, one number for each row of the triangle. Up to `_LS_WRITTEN_OUT` columns
# its k(k + 1)/2 products are written out, above that they are a loop.
const _LS_WRITTEN_OUT = 16
@inline function _ls_triangle(s::_LSStatistics, d::NTuple{K,Any}) where {K}
    sorted = ntuple(c -> @inbounds(d[s.perm[1, c]]), Val(K))
    K <= _LS_WRITTEN_OUT ? _ls_rows_written_out(s, sorted) : _ls_rows_looped(s, sorted)
end
# For two scalar coefficients, select between the two distances directly.
# Read both positions independently, even when they name the same coefficient.
@inline function _ls_triangle(s::_LSStatistics, d::NTuple{2,Number})
    a, b = d
    first = Core.ifelse(@inbounds(s.perm[1, 1]) == 1, a, b)
    second = Core.ifelse(@inbounds(s.perm[1, 2]) == 1, a, b)
    _ls_rows_written_out(s, (first, second))
end
# With four distances a dynamic tuple index can store the whole tuple
# on the stack and reload each entry. Select from two pairs instead.
@inline function _ls_triangle(s::_LSStatistics, d::NTuple{4,Number})
    d1, d2, d3, d4 = d
    sorted = ntuple(Val(4)) do j
        p = @inbounds s.perm[1, j]
        Core.ifelse(p <= 2, Core.ifelse(p == 1, d1, d2), Core.ifelse(p == 3, d3, d4))
    end
    _ls_rows_written_out(s, sorted)
end
@inline @generated function _ls_rows_written_out(s::_LSStatistics, d::NTuple{K,Any}) where {K}
    row(r) = foldl((u, c) -> :($u + @inbounds(s.factor[1, $r, $c]) * d[$c]), r:K; init = 0.0)
    Expr(:tuple, (row(r) for r in 1:K)...)
end
# Up to `_LS_LOOP_EACH_ROW` columns each row has a loop of its own, the fastest form for a
# repeated call. Compiling a loop for each of 200 rows takes seconds, so above that one
# function computes `_LS_ROW_GROUP` rows at a time, their sums side by side in one loop.
# Each row adds its products in the same order either way.
const _LS_LOOP_EACH_ROW = 40
const _LS_ROW_GROUP = 8
@inline _ls_rows_looped(s::_LSStatistics, d::NTuple{K,Any}) where {K} =
    K > _LS_LOOP_EACH_ROW ? _ls_rows_in_groups(s, d) : ntuple(Val(K)) do r
        u = 0.0
        for c in r:K
            u += @inbounds(s.factor[1, r, c]) * d[c]
        end
        u
    end
@inline @generated function _ls_rows_in_groups(s::_LSStatistics, d::NTuple{K,Any}) where {K}
    G = _LS_ROW_GROUP
    groups = [:($(Symbol(:group, g)) = _ls_row_group(s, d, $(G * (g - 1) + 1))) for g in 1:cld(K, G)]
    row(r) = :($(Symbol(:group, cld(r, G)))[$(mod1(r, G))])
    Expr(:block, groups..., Expr(:tuple, (row(r) for r in 1:K)...))
end
# Rows `r` to `r + _LS_ROW_GROUP - 1`, 0 for those behind the last one. A call of its own,
# so that it is compiled once for all groups.
@noinline @generated function _ls_row_group(s::_LSStatistics, d::NTuple{K,Any}, r::Int) where {K}
    G = _LS_ROW_GROUP
    u = [Symbol(:u, i) for i in 1:G]
    add(rows) = Expr(:block, (:($(u[i]) += @inbounds(s.factor[1, r + $(i - 1), c]) * d[c]) for i in rows)...)
    # The columns in which not every row of the group has begun.
    corner = [:(c = r + $(j - 1); c > K && return $(Expr(:tuple, u...)); $(add(1:j))) for j in 1:G-1]
    quote
        $((:($x = 0.0) for x in u)...)
        $(corner...)
        for c in r+$(G - 1):K
            $(add(1:G))
        end
        $(Expr(:tuple, u...))
    end
end

"""
    _ls_rss_grouped(s, sources)

The residual sum of squares when block `j` reads `source[s.groups[j]]` of each
gathered source, and kept row `j` reads `source[s.rowgroups[j]]`, in the order
the statistics' columns were given.
"""
function _ls_rss_grouped(s::_LSStatistics, sources::NTuple{K,Any}) where {K}
    K == s.k || throw(DimensionMismatch(
        "least-squares statistics of $(s.k) gathered sources read $K"))
    # Every index value read lies between these two, so each source raises for
    # an index value beyond it, as the row-wise gather does, before any read.
    s.first_group <= s.last_group &&
        _ls_check_gathers(sources, s.first_group, s.last_group)
    total = s.rss0
    if s.blocks > 0
        total += s.consecutive ?
            _ls_grouped_blocks(s, sources, first(s.groups) - 1) :
            _ls_grouped_blocks(s, sources, s.groups)
    end
    isempty(s.rowgroups) || (total += _ls_grouped_rows(s, sources))
    total
end

@inline _ls_check_gathers(::Tuple{}, lo::Int, hi::Int) = nothing
@inline function _ls_check_gathers(sources::Tuple, lo::Int, hi::Int)
    checkbounds(first(sources), lo)
    checkbounds(first(sources), hi)
    _ls_check_gathers(Base.tail(sources), lo, hi)
end

# Block `b`'s ‖R (θ - θ̂)‖², `θ` the entries at index value `g` of the `K`
# sources and `R` triangular in their order (`_ls_block!` with
# `original_order`). `K`, the location's gathered terms, is fixed by its
# spelling, so the block's products are written out; the blocks remain a loop
# over the bound index values.
@generated function _ls_grouped_block(factor::Array{Float64,3}, hi::Matrix{Float64},
                                      lo::Matrix{Float64}, sources::NTuple{K,Any},
                                      b::Int, g::Int) where {K}
    d = [Symbol(:d, j) for j in 1:K]
    body = Any[:(Base.@_inline_meta)]
    for j in 1:K
        push!(body, :($(d[j]) = (@inbounds(sources[$j][g]) - @inbounds(hi[b, $j])) -
                                @inbounds(lo[b, $j])))
    end
    push!(body, :(total = 0.0))
    for r in 1:K
        u = :(@inbounds(factor[b, $r, $r]) * $(d[r]))
        for c in r+1:K
            u = :($u + @inbounds(factor[b, $r, $c]) * $(d[c]))
        end
        push!(body, :(u = $u), :(total += u * u))
    end
    push!(body, :total)
    Expr(:block, body...)
end

# `offset + b` for consecutive index values, else `groups[b]`.
@inline _ls_block_group(offset::Int, b::Int) = offset + b
@inline _ls_block_group(groups::Vector{Int}, b::Int) = @inbounds groups[b]

function _ls_grouped_blocks(s::_LSStatistics, sources::Tuple, groups::G) where {G}
    factor, hi, lo = s.factor, s.hi, s.lo
    total = 0.0
    @simd for b in 1:s.blocks
        total += _ls_grouped_block(factor, hi, lo, sources, b, _ls_block_group(groups, b))
    end
    total
end

# A kept row's location: its coefficients times the entries at its index value.
@generated function _ls_grouped_row(coef::Matrix{Float64}, sources::NTuple{K,Any},
                                    j::Int, g::Int) where {K}
    v = :(@inbounds(coef[j, 1]) * @inbounds(sources[1][g]))
    for c in 2:K
        v = :($v + @inbounds(coef[j, $c]) * @inbounds(sources[$c][g]))
    end
    Expr(:block, :(Base.@_inline_meta), v)
end

function _ls_grouped_rows(s::_LSStatistics, sources::Tuple)
    groups, coef, weight, hi, lo = s.rowgroups, s.rowcoef, s.rowweight, s.rowhi, s.rowlo
    total = 0.0
    @simd for j in eachindex(groups)
        g = @inbounds groups[j]
        e = (_ls_grouped_row(coef, sources, j, g) - @inbounds(hi[j])) - @inbounds(lo[j])
        total += @inbounds(weight[j]) * (e * e)
    end
    total
end

# --- a location linear in live values ------------------------------------------
#
# The plan rewrite (below) recognises a plate's location as a sum of terms, each
# a live value times a coefficient of bound data, plus bound offsets. Its
# structure `S` records the operations and argument positions:
#
#     S = (gathered_slots, index::Int, terms, offsets[, integer_checks[, inside_slots]])
#     term = (coefficient, live slot or (slot, literal index), matrix::Int)
#     coefficient = literal | (:data, position) | (operation, coefficients...)
#
# `live` and `matrix` are positions among the operation's live and data
# arguments. A coefficient reads a number or one bound entry per row. A dense location
# (empty `gathered_slots`) reads a live number as is (`matrix = 0`) or a live vector
# through a data matrix (`(X * v)[i]`); a grouped one reads each live vector at
# the data index `index` (`v[index[i]]`). A mixed location reads one grouped
# term and its other terms directly or through shared data matrices.

_ls_mixed(S) = 0 < length(first(S)) < length(_ls_terms(S))
function _ls_fit_type(S)
    _ls_mixed(S) || return _LSStatistics
    length(first(S)) == 1 ? _LSMixedStatistics : _LSMixedBlockStatistics
end
_ls_missing_fit(S) = :(_ls_unusable_fit($(_ls_fit_type(S)), n))
_ls_unusable_fit(::Type{_LSStatistics}, n) = _ls_unusable(0, 0, Int[], n)
_ls_unusable_fit(::Type{_LSMixedStatistics}, n) = _ls_mixed_unusable(n)
_ls_grouped(S) = !isempty(first(S))
_ls_index(S) = S[2]
_ls_terms(S) = S[3]
_ls_offsets(S) = S[4]
_ls_integer_checks(S) = length(S) >= 5 ? S[5] : ()
_ls_inside_slots(S) = length(S) == 6 ? S[6] : ()
_ls_floating(T) = T !== Union{} && T <: Union{AbstractFloat,AbstractVector{<:AbstractFloat}}

# A coefficient that is the same number on every row: a literal, or an
# operation over such coefficients. A bound column is data, whatever it holds.
_ls_constant_coefficient(c::Real) = true
_ls_constant_coefficient(c::Tuple) = first(c) !== :data &&
    all(_ls_constant_coefficient, Base.tail(c))
_ls_constant_coefficient(c) = false

# Whether a location's design has dependent columns in every binding: two
# terms, each a live value times its coefficient with no data matrix, whose
# coefficients are both constant or are the same expression of bound data.
# Their columns are then proportional on the rows of every block, whether the
# live value is read as is or gathered through the index:
#
#     a .+ z[group]              a global intercept beside group intercepts
#     b .* x .+ w[group] .* x    a slope beside the groups' slopes on one column
#
# The statistics of such a design are refused at every binding
# (`_ls_statistics_mixed`, `_ls_block!`), and by a numerical rank test that
# roundoff can mislead, so the plan does not try them: the plate stays an
# ordinary plate. A term read through a data matrix, and columns that only
# some data make dependent, are decided by the binding as before.
function _ls_never_independent(S)
    direct = Any[coefficient for (coefficient, _, matrix) in _ls_terms(S) if matrix == 0]
    any(i -> any(j -> _ls_proportional(direct[i], direct[j]), 1:i-1), eachindex(direct))
end
_ls_proportional(a, b) =
    (_ls_constant_coefficient(a) && _ls_constant_coefficient(b)) || a == b

# A coefficient's value at row `i`: a number is the same on every row.
@inline _ls_at(x::Number, i) = x
@inline _ls_at(x::AbstractVector, i) = x[i]

# Row `i` of `X * v`, summed in column order as `_native_mul`'s own loop does.
# The loop runs over a finite axis. Julia proves no loop terminates by itself,
# and the guard of a plate's first cell, whose work reads a row here, is dropped
# only where that work is proven to (`_plate_hoist_needs_guard`). A guard that
# stays computes the plate's shared work twice and passes the location, bound
# data beside live values, to a call of its own, whose gradient Enzyme refuses
# on Julia 1.13. The element type comes from `_promote_op`, since Julia 1.10
# does not prove that `Base.promote_op` terminates.
Base.@assume_effects :terminates_locally @inline function _ls_row_product(
        X::AbstractMatrix, v::AbstractVector, i)
    # An isolated read must respect the same product as the plate. A whole
    # fallback loop obtains its vector once in _ls_product_loop.
    _native_mul_operand(X) || return (X * v)[i]
    total = zero(_promote_op(LinearAlgebra.matprod, eltype(X), eltype(v)))
    for j in axes(X, 2)
        total += X[i, j] * v[j]
    end
    total
end

# The expressions of structure `S` at row `i` over `data` and `live`: generated,
# so every position is a literal and every read concretely typed.
# Coefficients contain only literals, data slots and admitted scalar arithmetic.
# The same expression evaluates a bound design column and reads a literal row.
_ls_coefficient_expr(x::Real) = x
function _ls_coefficient_expr(x::Tuple)
    # `op, args... = x` collects the rest through `ntuple`.
    op, args = first(x), Base.tail(x)
    op === :data && return :(_ls_at(data[$(only(args))], i))
    op === :live_product && return Expr(:call, GlobalRef(@__MODULE__, :_ls_bound_product),
        _tuple(_ls_coefficient_expr(arg) for arg in args)...)
    Expr(:call, GlobalRef(Base, op), _tuple(_ls_coefficient_expr(arg) for arg in args)...)
end
_ls_coefficient_expr(c, x) = c == 1 ? x : :($(_ls_coefficient_expr(c)) * $x)
_ls_live_expr(slot::Int) = :(live[$slot])
_ls_live_expr((slot, index)) = :(live[$slot][$index])

function _ls_row_expr(S)
    grouped, index, terms, offsets = S
    parts = Any[]
    for (j, (coefficient, l, m)) in enumerate(terms)
        gather = j in grouped
        x = gather ? :(live[$l][data[$index][i]]) :
            m == 0 ? _ls_live_expr(l) : :(_ls_row_product(data[$m], live[$l], i))
        push!(parts, _ls_coefficient_expr(coefficient, x))
    end
    for coefficient in offsets
        push!(parts, _ls_coefficient_expr(coefficient))
    end
    foldl((a, b) -> :($a + $b), parts)
end

"""
    _LSLocation{S}(stats, data, live, rows)

The location a plate reads, `rows` entries computed where they are read from
the bound `data` and the `live` values (structure `S`), together with the
least-squares statistics of its plate's response (`_ls_rss`). It holds no
array of its own: the plate's own loop, which runs only where the collapsed
residual is not used, reads it row by row.
"""
struct _LSLocation{S,T,D<:Tuple,L<:Tuple,F} <: AbstractVector{T}
    stats::F
    data::D
    live::L
    rows::Int
end
Base.size(x::_LSLocation) = (x.rows,)
Base.IndexStyle(::Type{<:_LSLocation}) = IndexLinear()
@inline @generated function Base.getindex(x::_LSLocation{S}, i::Int) where {S}
    quote
        @boundscheck checkbounds(x, i)
        data, live = x.data, x.live
        $(_ls_row_expr(S))
    end
end

# The live values of a mixed location's gathered terms, and those of the others.
function _ls_mixed_sources(grouped, sources::Expr)
    gathered = Any[sources.args[j] for j in grouped]
    (length(grouped) == 1 ? only(gathered) : Expr(:tuple, gathered...),
     Expr(:tuple, (v for (j, v) in enumerate(sources.args) if j ∉ grouped)...))
end
# Only here are the types of live values produced inside the region
# known. A literal sign can leave the partial sum unchecked, so decide
# before computing the sum, for both literal and variable factors.
@generated function _ls_inside_floating(::_LSLocation{S,T,D,L}) where {S,T,D,L}
    all(slot -> _ls_floating(fieldtype(L, slot)), _ls_inside_slots(S))
end

# The residual sum of squares of the plate's response against the location.
@generated function _ls_rss(x::_LSLocation{S}) where {S}
    grouped, _, terms, _ = S
    sources = Expr(:tuple, (_ls_live_expr(l) for (_, l, _) in terms)...)
    # `X * v` requires `v` to be a vector with one entry per column of `X`.
    checks = Any[:(_ls_check_product(data[$m], live[$l])) for (_, l, m) in terms if m != 0]
    norm = if _ls_mixed(S)
        gathered, shared = _ls_mixed_sources(grouped, sources)
        :(_ls_rss_mixed(x.stats, $gathered, $shared))
    elseif _ls_grouped(S)
        :(_ls_rss_grouped(x.stats, $sources))
    else
        :(_ls_rss_dense(x.stats, $sources))
    end
    quote
        data, live = x.data, x.live
        $(checks...)
        $norm
    end
end
# Whether `Float64` holds a live value: its distance from the centre is formed in it.
_ls_held(x::Number) = _ls_float64_holds(typeof(x)) ||
    x isa Base.BitInteger && -Int64(2)^53 <= x <= Int64(2)^53
_ls_held(x::AbstractArray) = _ls_float64_holds(eltype(x)) || all(_ls_held, x)
_ls_held(x) = false
# The largest change of a coefficient from the centre of a proven fit, `Inf` where
# it is not computed without a loss.
@generated function _ls_farthest(x::_LSLocation{S}) where {S}
    grouped, _, terms, _ = S
    sources = Expr(:tuple, (_ls_live_expr(l) for (_, l, _) in terms)...)
    farthest = if _ls_mixed(S)
        gathered, shared = _ls_mixed_sources(grouped, sources)
        :(_ls_farthest_mixed(x.stats, $gathered, $shared))
    elseif _ls_grouped(S)
        :(_ls_farthest_grouped(x.stats, $sources))
    else
        :(_ls_farthest_dense(x.stats, $sources))
    end
    quote
        live = x.live
        all(_ls_held, live) ? $farthest : Inf
    end
end
function _ls_farthest_dense(s::_LSStatistics, sources::Tuple)
    D = 0.0
    for c in 1:s.k
        D = max(D, abs(_ls_dense_entry(sources, c) - s.hi[1, c]))
    end
    D
end
function _ls_farthest_grouped(s::_LSStatistics, sources::Tuple)
    D = 0.0
    for j in eachindex(s.groups)
        values = _ls_group_entries(sources, s.groups[j])
        for c in 1:s.k
            D = max(D, abs(_ls_tuple_entry(values, c) - s.hi[j, c]))
        end
    end
    D
end
_ls_check_product(X::AbstractMatrix, v::AbstractVector) = size(X, 2) == length(v) ||
    throw(DimensionMismatch("matrix has $(size(X, 2)) columns, vector has length $(length(v))"))
_ls_check_product(X, v) = throw(ArgumentError(
    "a bound least-squares location reads a $(typeof(v)) through a $(typeof(X)); expected a vector through a matrix"))

"""
    _LSLocationCall{S,ND,NL,DROP}()

The operation `(stats, response, data..., live..., rest...) -> _LSLocation`:
the location of structure `S` over `ND` data and `NL` live arguments. Trailing
arguments are not read: the plan passes the authored location there before
forming runtime eligibility regions. `DROP` names the recipes that compute
only that location, which the eligible arm drops (`_ls_class_residual`).
"""
struct _LSLocationCall{S,ND,NL,DROP} end
_LSLocationCall(S, ndata::Int, nlive::Int, drop::Tuple) = _LSLocationCall{S,ndata,nlive,drop}()
@inline (f::_LSLocationCall)(stats, response, args::Vararg{Any,N}) where {N} =
    _ls_location_from_args(f, stats, response, args)
# A weighted total already has the tuple. Splatting it into another call can
# leave runtime dispatch even with only 31 data and 31 live arguments.
@inline function _ls_location_from_args(::_LSLocationCall{S,ND,NL}, stats, response,
                                        args::Tuple) where {S,ND,NL}
    data = ntuple(k -> args[k], Val(ND))
    live = ntuple(k -> args[ND + k], Val(NL))
    T = _ls_location_eltype(data, live)
    _LSLocation{S,T,typeof(data),typeof(live),typeof(stats)}(stats, data, live, length(response))
end
_ls_drop(::_LSLocationCall{S,ND,NL,DROP}) where {S,ND,NL,DROP} = DROP
_ls_eltype(x::Number) = typeof(x)
_ls_eltype(x::AbstractArray) = eltype(x)
# Tuple map uses Any from 32 arguments on. Even with shorter tuples the
# splat inside promote_type can lose the result type. Read the types in
# argument order, then combine them in the order of Base.promote_type
# (right to left on Julia 1.10, left to right since Julia 1.11).
@inline @generated function _ls_location_eltype(data::Tuple, live::Tuple)
    types = Expr(:tuple, :Float64,
                 (:(_ls_eltype(data[$i])) for i in 1:fieldcount(data))...,
                 (:(_ls_eltype(live[$i])) for i in 1:fieldcount(live))...)
    entries = [:(t[$i]) for i in eachindex(types.args)]
    combine(a, b) = :(promote_type($a, $b))
    result = VERSION < v"1.11.0-" ? foldr(combine, entries) : foldl(combine, entries)
    quote
        t = $types
        $result
    end
end

# The type the plan gives a location's value before any call: always a vector,
# with the entries `_ls_location_eltype` finds where the declared types of its
# parts decide them. A plate that reads a value of unknown type checks its shape
# in every cell, and keeps shared work that may throw (a scale's logarithm)
# inside its loop, because the cell's own work ahead of it is not proven to
# return (`_split_plate_invariants`). Such a loop is not factored, and the
# statistics then replace nothing.
function _ls_location_type(data::Vector{Value}, live::Vector{Value})
    entries = Any[_ls_entry_type(valtype(v)) for values in (data, live) for v in values]
    all(isconcretetype, entries) || return AbstractVector
    AbstractVector{foldl(promote_type, entries; init = Float64)}
end
_ls_entry_type(@nospecialize(T)) = T <: Number ? T : T <: AbstractArray ? eltype(T) : Any

# The lazy location computes its rows in Float64 or wider
# (`_ls_location_eltype`). Where the entries of the authored location are
# narrower, as with 32-bit data beside 32-bit parameters, the statistics would
# change their type, and with it the type of everything that reads them. Such
# a location keeps its rows.
#
# The rule keeps the type and nothing else. Where one part alone makes the
# authored entries Float64, as a 64-bit `a` beside 32-bit `b .* x`, the
# authored rows round `b .* x` in 32 bits and the statistics do not. The
# statistics are then the more exact of the two, as they were before this
# rule, and the two values differ by that rounding.
#
# `T` is the type that the entries of the location's parts promote to. One
# that is not concrete (a part held in a `Vector{Real}`) says nothing about
# the rows, and the location keeps them.
@inline _ls_keeps_rows(::Type{T}) where {T} = isconcretetype(T) && promote_type(Float64, T) === T
# From the declared types of the location's data and live values: `nothing`
# where they do not decide it, and the region then reads the types at entry
# (`_ls_region_program`).
function _ls_rows_narrower(values)
    entries = Any[_ls_entry_type(valtype(v)) for v in values]
    _all_of(isconcretetype, entries) || return nothing
    !isempty(entries) && !_ls_keeps_rows(_fold_left(promote_type, entries))
end
# The same before a rewrite, where the plan is at hand: the type that the plan
# proves for the authored location decides, where it is concrete. It counts
# what the parts do not show, a literal above all: `a .+ 0.5 .* x` with 32-bit
# `a` and `x` has Float64 rows as written. `proof` holds the proven types of
# the plan, read once for all candidates of a pass.
function _ls_rows_narrower(p::Plan, proof::Base.RefValue{Any}, location::Value, parts)
    proof[] === nothing && (proof[] = _plate_contract_value_types(p))
    T = get(proof[], canon_id(p.graph, location.id), Any)
    E = T isa Type ? _ls_entry_type(T) : Any
    isconcretetype(E) ? !_ls_keeps_rows(E) : _ls_rows_narrower(parts)
end
# Beside a part of the location that is computed inside the region and whose
# type nothing proves, the other parts decide where they can. Parts that make
# the rows Float64 or wider do so whatever that part is. Parts that show
# 32-bit numbers, or an element type that is not concrete, keep the rows.
# Parts that show no floating-point number at all (indices, or none) leave it
# open, and the statistics apply as they did before this rule.
@inline _ls_keeps_rows_beside_unproven(::Type{T}) where {T} =
    _ls_keeps_rows(T) || T === Union{} || isconcretetype(T) && T <: Integer
# The check at a region's entry is one call of `_ls_row_type` per part whose
# type the declarations leave open, each with two arguments, so that the
# compiler decides it for any number of parts (measured with 64 parts on Julia
# 1.10 and 1.12: no bytes, and the compiled check is a constant).
@inline _ls_row_type(::Type{T}, x::Number) where {T} = promote_type(T, typeof(x))
@inline _ls_row_type(::Type{T}, x::AbstractArray) where {T} = promote_type(T, eltype(x))
@inline _ls_row_type(::Type, x) = Any

# --- binding -----------------------------------------------------------------

"""
    _LSStatisticsOp{S}()

The data-only operation `(response, data...) -> _LSStatistics` of a location
of structure `S`: the statistics of `response - offsets` against the design
the terms read. A binding whose data do not have the shapes the rows need
(one entry per row of the response, a supported design, an integer index) is
`usable = false`, and the plate keeps its own location (`_ls_class_residual`).
"""
struct _LSStatisticsOp{S} end
(::_LSStatisticsOp{S})(response, data...) where {S} = _ls_bind(Val(S), response, data)

_ls_row_data(x::Real, n) = true
_ls_row_data(x::AbstractVector{<:Real}, n) = length(x) == n && firstindex(x) == 1
_ls_row_data(x, n) = false

# A coefficient over data `ds` as one Float64 per row, or `nothing` where its
# data do not fit.
function _ls_coefficient_rows(f, ds::Tuple, n::Int)
    all(d -> _ls_row_data(d, n), ds) || return nothing
    try
        Float64[f(i) for i in 1:n]
    catch err
        err isa DomainError || rethrow()
        nothing
    end
end

function _ls_coefficient_slots!(slots, tree)
    tree isa Tuple || return slots
    if first(tree) === :data
        push!(slots, tree[2])
    else
        foreach(a -> _ls_coefficient_slots!(slots, a), Base.tail(tree))
    end
    slots
end
function _ls_column_expr(tree)
    slots = unique!(_ls_coefficient_slots!(Int[], tree))
    # A generator in a generated method must call a named function, rather
    # than introduce a closure into its returned expression.
    :(_ls_coefficient_rows(_LSCoefficientAt{$(QuoteNode(tree)),typeof(data)}(data),
        ($((:(data[$i]) for i in slots)...),), n))
end
struct _LSCoefficientAt{C,D}
    data::D
end
@generated function (f::_LSCoefficientAt{C})(i) where {C}
    :(let data = f.data
        $(_ls_coefficient_expr(C))
    end)
end

# `hcat(parts...)` of dense vectors and matrices with `n` rows each. SparseArrays
# has a method of `hcat` for dense arrays too, so code that calls it is discarded
# and compiled again when SparseArrays loads after RK.
function _ls_columns(n::Int, parts...)
    columns = Matrix{promote_type(map(eltype, parts)...)}(undef, n,
        _sum_of(part -> size(part, 2)::Int, parts))
    done = 0
    for part in parts
        # Dispatched at run time, so it is only ever compiled for known types.
        done = Base.inferencebarrier(_ls_copy_columns!)(columns, done, part)::Int
    end
    columns
end
function _ls_copy_columns!(columns, done::Int, part)
    size(part, 1) == size(columns, 1) || throw(DimensionMismatch(
        "$(size(part, 1)) rows beside columns of $(size(columns, 1)) rows"))
    for j in axes(part, 2), i in axes(part, 1)
        columns[i, done + j] = part[i, j]
    end
    done + size(part, 2)
end

# A design the binding may copy entry by entry: its entries are stored in an
# `Array`, directly or through a view, reshape, adjoint or transpose
# (`_native_mul_operand`, the operands RK's own product loop reads the same
# way). Generic matrix multiplication may itself read entries, so only an
# explicit product method below can admit another representation.
_ls_design_matrix(X::AbstractMatrix{<:Real}, n) = _native_mul_operand(X) &&
    size(X, 1) == n && firstindex(X, 1) == 1 && firstindex(X, 2) == 1
_ls_design_matrix(X, n) = false

"""
    ReactiveKernels.bound_design_product!(out, X, v)

Opt a design into bound least-squares statistics for `X * beta`. Define this
method for the concrete design type and `out`, `v` of type `Vector{Float64}`.
Write the entire product `X * v` into `out` without reading individual entries
of `X`. An operator with a suitable `mul!` can delegate to it.

The product must be pure and linear, support every coordinate vector, and
return a one-based Float64 vector for Float64 vector inputs. RK reuses both
buffers. Do not retain them or modify `v`. Each orientation opts in separately.
"""
function bound_design_product! end

const _LS_DIRECT_PRODUCT = ((), 0, ((1.0, 1, 1),), ())
const _LS_PRODUCT_MAX_COLUMNS = 64
const _LS_PRODUCT_WORKSPACE = 128 * 1024^2

# A zero scale changes the cell law itself. Its ordinary derivative must see
# the entire original computation, including the shared terms before the
# reduction. Preserve the wider coefficient types of array-backed products.
@inline function _ls_product_eligible(X, v, shared...)
    _native_mul_operand(X) && return !any(x -> x isa Float64 && iszero(x), shared)
    v isa Vector{Float64} && length(v) == size(X, 2) && all(isfinite, v) &&
        all(x -> x isa Float64 && isfinite(x) && !iszero(x), shared)
end

function _ls_bind_product(X, response, n)
    X isa AbstractMatrix{Float64} && response isa AbstractVector{Float64} &&
        size(X, 1) == n && firstindex(X, 1) == firstindex(X, 2) == 1 &&
        hasmethod(bound_design_product!, Tuple{Vector{Float64}, typeof(X), Vector{Float64}}) ||
        return _ls_unusable_fit(_LSStatistics, n)
    k = size(X, 2)
    # Bound probe count, require two rows per triangular entry, and budget
    # the columns, QR copy and row-sized work vectors before the first probe.
    1 <= k <= _LS_PRODUCT_MAX_COLUMNS && n >= k * (k + 1) &&
        n <= _LS_PRODUCT_WORKSPACE ÷ (sizeof(Float64) * (2k + 8)) ||
        return _ls_unusable_fit(_LSStatistics, n)
    b = Vector{Float64}(response)
    all(isfinite, b) || return _ls_unusable_fit(_LSStatistics, n)
    A = Matrix{Float64}(undef, n, k)
    column = Vector{Float64}(undef, n)
    e = zeros(k)
    for j in 1:k
        e[j] = 1.0
        bound_design_product!(column, X, e)
        copyto!(view(A, :, j), column)
        e[j] = 0.0
    end
    # Probing and applying an operator can round differently. Limit the
    # amplification of those differences in the fitted coefficients.
    given() = _ls_probes_exact(X)
    fit = _ls_dense_fit(A, b, nothing, 1e-3; given)
    isfinite(fit.rss0) && all(isfinite, fit.hi) && all(isfinite, fit.lo) ||
        return _ls_unusable_fit(_LSStatistics, n)
    _ls_meets_columns(fit) && given() ? _ls_with_proof(fit, _ls_reach((A,))) : fit
end
# Whether the product of `X` with a unit vector is that column of `X`, unrounded.
# An operator's own product can round, so its columns are not the author's numbers.
_ls_probes_exact(X) = false

_ls_index_data(x::AbstractVector{<:Integer}, n) =
    !(eltype(x) <: Bool) && length(x) == n && firstindex(x) == 1
_ls_index_data(x, n) = false

# A coefficient that is a number, a bound column or a product of those: the
# form a location had before derived coefficients such as `x .- xbar` were read.
_ls_product_coefficient(x::Real) = true
_ls_product_coefficient(x::Tuple) = first(x) === :data ||
    (first(x) === :* && all(_ls_product_coefficient, Base.tail(x)))

# The generator for _ls_bind calls this predicate while choosing how to
# multiply a design matrix, so both methods must be defined before it.
_ls_has_live_product(tree) = false
_ls_has_live_product(tree::Tuple) = first(tree) === :live_product ||
    any(_ls_has_live_product, Base.tail(tree))

# --- data met exactly --------------------------------------------------------
#
# A usable fit with `rss0 == 0` whose solution has no low part met every row of
# its columns in exact arithmetic (`_ls_exact_solution`, `_ls_mixed_settled`; any
# other has a positive floor of its error, `_ls_centred`). It met the author's
# rows where its columns and response are the author's numbers. Those can have
# been rounded: `x .- m`, `y .- offset`, an `Int` above 2^53. Rows that a group
# keeps are read in rounded arithmetic and prove nothing.
_ls_proven(s) = isfinite(_ls_reach(s))
_ls_reach(s::_LSStatistics) = s.reach
_ls_meets_columns(s::_LSStatistics) = s.usable && iszero(s.rss0) && all(iszero, s.lo) &&
    isempty(s.rowgroups)
_ls_with_proof(s::_LSStatistics, reach) = _LSStatistics(s.k, s.blocks, s.factor, s.perm, s.hi, s.lo,
    s.groups, s.consecutive, s.first_group, s.last_group, s.rowgroups, s.rowcoef, s.rowweight,
    s.rowhi, s.rowlo, s.rss0, s.rows, s.usable, reach)
# Twice the sum of the columns' largest magnitudes: above what any row's
# magnitudes sum to, whatever the sum here rounds.
_ls_reach(columns::Tuple) = 2 * sum(column -> size(column, 2) * Float64(maximum(abs, column)), columns)

# The author's numbers as exact fractions; `nothing` for one that is none.
const _LS_FRACTION = Union{Base.IEEEFloat,BigFloat,Bool,Base.BitInteger,BigInt,
                           Rational{<:Union{Base.BitInteger,BigInt}}}
_ls_fraction(x::_LS_FRACTION) = isfinite(x) ? Rational{BigInt}(x) : nothing
_ls_fraction(x) = nothing
_ls_fraction(f, xs...) =
    any(isnothing, xs) || f === (/) && iszero(last(xs)) ? nothing : f(xs...)
_ls_fraction_expr(x::Real) = :(_ls_fraction($x))
function _ls_fraction_expr(x::Tuple)
    op, args = first(x), Base.tail(x)
    op === :data && return :(_ls_fraction(_ls_at(data[$(only(args))], i)))
    op === :live_product && (op = :*)
    parts = Any[_ls_fraction_expr(arg) for arg in args]
    _symbol_in(op, (:+, :-, :*, :/)) && !any(isnothing, parts) || return nothing      # a root
    Expr(:call, :_ls_fraction, GlobalRef(Base, op), parts...)
end
# Numbers that `Float64` holds, whatever their values.
_ls_float64_holds(T) = T <: Union{Base.IEEEFloat,Bool,Int8,Int16,Int32,UInt8,UInt16,UInt32}
# Whether the type of the data alone shows that no entry of a column was rounded:
# 1, bound data or the design, up to the sign.
# A machine integer sign can change promotion or wrap in a product.
_ls_is_sign(c) = c isa Float64 && abs(c) == 1
function _ls_unrounded(c, D, X)
    X === Nothing || return _ls_is_sign(c) && _ls_float64_holds(eltype(X))
    c isa Tuple || return _ls_is_sign(c)
    first(c) === :data && return _ls_float64_holds(eltype(D.parameters[c[2]]))
    first(c) === :* && length(c) == 3 && (_ls_is_sign(c[2]) && _ls_unrounded(c[3], D, X) ||
                                          _ls_is_sign(c[3]) && _ls_unrounded(c[2], D, X))
end
# Whether each entry of `column` is the author's coefficient `C`, times the
# entry of the design `X` where there is one.
@generated function _ls_column_exact(::Val{C}, data, X, column) where {C}
    _ls_unrounded(C, data, X) && return true
    value = _ls_fraction_expr(C)
    value === nothing && return false
    X === Nothing || (value = :(_ls_fraction(*, $value, _ls_fraction(X[i, j]))))
    quote
        for j in axes(column, 2), i in axes(column, 1)
            exact = $value
            exact !== nothing && exact == _ls_fraction(column[i, j]) || return false
        end
        true
    end
end
# Whether each entry of `b` is the author's response less its offsets.
@generated function _ls_response_exact(::Val{offsets}, response, data, b) where {offsets}
    isempty(offsets) && _ls_float64_holds(eltype(response)) && return true
    parts = Any[_ls_fraction_expr(c) for c in offsets]
    any(isnothing, parts) && return false
    value = foldl((a, x) -> :(_ls_fraction(-, $a, $x)), parts; init = :(_ls_fraction(response[i])))
    quote
        for i in eachindex(b)
            exact = $value
            exact !== nothing && exact == _ls_fraction(b[i]) || return false
        end
        true
    end
end

# Whether the columns and the response of a fit are the author's own numbers.
struct _LSGiven{S,R,D<:Tuple,C<:Tuple}
    response::R
    data::D
    b::Vector{Float64}
    columns::C
end
_LSGiven{S}(response::R, data::D, b, columns::C) where {S,R,D,C} =
    _LSGiven{S,R,D,C}(response, data, b, columns)
@generated function (x::_LSGiven{S})() where {S}
    _, _, terms, offsets = S
    checks = Any[:(_ls_column_exact(Val($(QuoteNode(c))), data, $(m == 0 ? nothing : :(data[$m])),
                                    x.columns[$k])) for (k, (c, _, m)) in enumerate(terms)]
    quote
        data = x.data
        _ls_response_exact(Val($(QuoteNode(offsets))), x.response, data, x.b) || return false
        $((:($check || return false) for check in checks)...)
        true
    end
end

# Generated from `S`, so each data read is concretely typed.
@generated function _ls_bind(::Val{S}, response, data::Tuple, scales = nothing) where {S}
    grouped, index, terms, offsets = S
    unusable = _ls_missing_fit(S)
    body = Any[]
    for c in offsets
        push!(body, quote
            rows = $(_ls_column_expr(c))
            rows === nothing && return $unusable
            b .-= rows
        end)
    end
    columns = Symbol[Symbol(:column_, k) for k in eachindex(terms)]
    for ((c, _, m), column) in _zip(terms, columns)
        push!(body, :($column = $(_ls_column_expr(c))), :($column === nothing && return $unusable))
        if m != 0
            push!(body, _ls_has_live_product(c) ?
                      :($column = _ls_bound_product.($column, data[$m])) :
                      :($column = $column .* data[$m]))
        end
    end
    # Every design is decided before the response or a column is copied, so a
    # design the binding does not read costs nothing that grows with the rows.
    designs = Expr[:(_ls_design_matrix(data[$m], n) || return $unusable)
                   for m in unique(Int[m for (_, _, m) in terms if m != 0])]
    if S == _LS_DIRECT_PRODUCT
        pushfirst!(designs, :(if scales === nothing && !_native_mul_operand(data[1])
            return _ls_bind_product(data[1], response, n)
        end))
    end
    result = if _ls_mixed(S)
        gathered = length(grouped) == 1 ? columns[only(grouped)] :
            Expr(:tuple, (columns[j] for j in grouped)...)
        shared = Symbol[v for (i, v) in enumerate(columns) if i ∉ grouped]
        quote
            _ls_index_data(data[$index], n) || return $unusable
            _ls_statistics_mixed(data[$index], $gathered, _ls_columns(n, $(shared...)), b, scales; given)
        end
    elseif _ls_grouped(S)
        quote
            _ls_index_data(data[$index], n) || return $unusable
            _ls_statistics_grouped(data[$index], ($(columns...),), b, scales,
                $(!_all_of(term -> _ls_product_coefficient(first(term)), terms)); given)
        end
    else
        :(_ls_statistics_dense(_ls_columns(n, $(columns...)), b, scales; given))
    end
    quote
        n = response isa AbstractVector ? length(response) : 0
        response isa AbstractVector{<:Real} && firstindex(response) == 1 ||
            return $unusable
        $(designs...)
        b = Vector{Float64}(response)
        $(body...)
        columns = ($(columns...),)
        given = _LSGiven{$(QuoteNode(S))}(response, data, b, columns)
        fit = $result
        # A weighted block also tests an exact solution against the original
        # columns and response, before division by its row scales. Its reach
        # bounds the unscaled rows. A weighted call uses only the exact centre.
        _ls_meets_columns(fit) && given() ?
            _ls_with_proof(fit, _ls_reach(columns)) : fit
    end
end

# --- the plan rewrite ----------------------------------------------------------
#
# Per bound port set (`_partial_bound_statistics`, before the index runs): a
# total-only summed plate whose factored loop (summed_plate_factors.jl) sums
# `(y - mu)^2`, `y` a bound argument, and whose location argument `mu` is
# linear in live values with bound coefficients, gets
#
#     stats = _LSStatisticsOp{S}()(y, data...)                 # data-only: frozen at binding
#     loc = _LSLocationCall{S}()(stats, y, data..., live..., mu)
#     plate(..., y, ..., loc, ...)                             # was mu
#
# Runtime regions (`_ls_class_residual`) retain both arms. When `stats.usable`,
# the arm omits `mu` and its exclusive producers, and the lowering sums squared
# residuals from `stats` (`_lower_bound_statistics_native`). Otherwise, and
# where a call cannot use that sum (`_ls_refusable`), the plate reads its
# authored `mu`: no program adds up rows formed from the fit's terms, whose
# order of addition is not the author's. Numerical eligibility never changes
# the program's type.

# A recipe's parameter names and authored source, its called names resolved:
# a source operation's in its module, and a bare call's (`log(scale)`, whose
# operation is the function itself) as that function. `nothing` for anything
# else.
function _ls_recipe_source(r::Recipe)
    r.source isa Expr || return nothing
    names = _recipe_source_names(r)
    if r.op isa _KernelSourceOp
        return names, _ls_resolved_source(r.source, getfield(r.op, :mod), Set(names))
    elseif r.op isa Function && Meta.isexpr(r.source, :call) &&
            _all_of(a -> a isa Symbol, r.source.args[2:end]) && r.source.args[2:end] == names
        return names, Expr(:call, r.op, names...)
    end
    nothing
end

# An authored source with each called name resolved where it was written, so
# the terms identify `+`, `*`, `^` there rather than in this module.
function _ls_resolved_source(ex, mod, params::Set{Symbol})
    mod isa Module || return ex
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    args = Any[_ls_resolved_source(a, mod, params) for a in ex.args]
    if ex.head in (:call, :.) && ex.args[1] isa Symbol && !_symbol_in(ex.args[1], params)
        name = ex.args[1]
        dotted = String(name)
        if ex.head === :call && startswith(dotted, ".") && length(dotted) > 1
            op = Symbol(dotted[2:end])
            callee = _symbol_in(op, params) ? op : GlobalRef(mod, op)
            return Expr(:., callee, Expr(:tuple, args[2:end]...))
        end
        args[1] = GlobalRef(mod, name)
    end
    Expr(ex.head, args...)
end

_ls_is_call(x, f, n) = x isa Expr && x.head === :call && length(x.args) == n + 1 &&
    _rw_resolve(x.args[1], @__MODULE__) === f

# --- the location ----------------------------------------------------------------

# Cold polynomial analysis. Data-only expressions are coefficients. Only a
# product with at most one live operand remains degree one.
struct _LSCoefficient
    tree::Union{Float64,Base.BitInteger,ValueId,Tuple}
end
_ls_one() = _LSCoefficient(1.0)
# The data a coefficient reads, as written. A tree's type repeats the tree, so
# its walks do not specialize on it.
_ls_data_ids(c::_LSCoefficient) = _ls_data_ids!(ValueId[], c.tree)
function _ls_data_ids!(ids::Vector{ValueId}, @nospecialize(x))
    if x isa ValueId
        push!(ids, x)
    elseif x isa Tuple
        for k in 2:nfields(x)
            _ls_data_ids!(ids, getfield(x, k))
        end
    end
    ids
end
# The most operands a coefficient may have. A plate cell's own definitions are
# no graph values, so a coefficient writes one out at each read: a chain of n
# data-only ones that each read the one before twice has 2^n operands, all of
# them in the location's structure, a type parameter, and in its program. Past
# this bound the plate keeps its rows.
const _LS_MAX_OPERANDS = 256
_ls_operand_count(@nospecialize(x)) = x isa Tuple ?
    sum(k -> _ls_operand_count(getfield(x, k)), 2:nfields(x); init = 0) : 1
_ls_bounded(c::_LSCoefficient) = _ls_operand_count(c.tree) <= _LS_MAX_OPERANDS
_ls_bounded(x) = true

# A location linear in live values: terms `(coefficient, live, matrix, index)`
# (`matrix`/`index` `nothing` where absent) and data offsets.
const _LSLiveRead = Union{ValueId,Tuple{ValueId,Int}}
_ls_read_owner(id::ValueId) = id
_ls_read_owner((id, _)) = id
struct _LSLinearForm
    terms::Vector{Tuple{_LSCoefficient,_LSLiveRead,Union{Nothing,ValueId},Union{Nothing,ValueId}}}
    offsets::Vector{_LSCoefficient}
    # For each possible live integer, the operations that precede promotion
    # to floating point. These do not change the design or its rank.
    checks::Vector{Tuple{ValueId,Tuple}}
    _LSLinearForm(terms, offsets, checks = Tuple{ValueId,Tuple}[]) =
        new(_field(Vector{Tuple{_LSCoefficient,_LSLiveRead,Union{Nothing,ValueId},Union{Nothing,ValueId}}}, terms),
            _field(Vector{_LSCoefficient}, offsets), _field(Vector{Tuple{ValueId,Tuple}}, checks))
end
# A location linear in live values whose terms no binding's blocks hold
# (`_ls_consistent`): no later sum or multiple of it has usable terms either,
# so it keeps none. A chain of definitions that each read the one before twice
# (`a2 = a1 .+ 0.5 .* a1`) would otherwise carry 2^n terms to their refusal.
struct _LSInconsistentForm end
_ls_bounded(x::_LSLinearForm) = all(t -> _ls_bounded(first(t)), x.terms) && all(_ls_bounded, x.offsets) &&
    all(t -> _ls_operand_count(last(t)) <= _LS_MAX_OPERANDS, x.checks)
_ls_scale(c::_LSCoefficient, d::_LSCoefficient) = c.tree == 1 ? d : d.tree == 1 ? c :
    _LSCoefficient((:*, c.tree, d.tree))
# Combining successive multipliers of a live value changes their evaluation
# order. Keep this distinction from a product authored wholly over bound data.
# Pure sign flips (`-1.0`) preserve IEEE-754 magnitudes exactly.
_ls_scale_live(c, d) = c.tree == 1 ? d : d.tree == 1 ? c :
    c.tree == -1 || d.tree == -1 ? _ls_scale(c, d) :
    _LSCoefficient((:live_product, c.tree, d.tree))
_ls_scale_term(c, d, m) = m === nothing ? _ls_scale_live(c, d) :
    d.tree == 1 ? c : d.tree == -1 ? _ls_scale(c, d) :
    _LSCoefficient((:live_product, c.tree, d.tree))
@inline _ls_product_range(x::Float64) = iszero(x) ||
    sqrt(floatmin(Float64)) <= abs(x) <= sqrt(floatmax(Float64))
@inline _ls_product_argument(x) = false
@inline _ls_product_argument(x::Float64) = _ls_product_range(x)
@inline function _ls_product_argument(x::AbstractVector{Float64})
    for v in x
        _ls_product_range(v) || return false
    end
    true
end
function _ls_bound_product(a, b)
    x, y = Float64(a), Float64(b)
    xy = x*y
    # The intermediate, its next multiplier, and the full coefficient must
    # remain representable when multiplied by any admitted live value.
    _ls_product_range(x) && _ls_product_range(y) && _ls_product_range(xy) ? xy : NaN
end
# In (b + c) * d with floating b, the distributed offset c * d must
# multiply in floating point. No live factor remains to check for range.
_ls_scale_offset(c, d) = c.tree == 1 ? d : d.tree == 1 ? c :
    _LSCoefficient((:*, 1.0, c.tree, d.tree))
_ls_scale(x::_LSLinearForm, d::_LSCoefficient) = _LSLinearForm(
    _runtime_collect((_ls_scale_term(c, d, m), l, m, i) for (c, l, m, i) in x.terms),
    _runtime_collect(_ls_scale_offset(c, d) for c in x.offsets), x.checks)
_ls_scale(x::_LSInconsistentForm, d::_LSCoefficient) = x
function _ls_add(forms::Vector{Any})
    any(x -> x isa _LSInconsistentForm, forms) && return _LSInconsistentForm()
    x = _LSLinearForm(_runtime_call(reduce, vcat, _runtime_collect(x.terms for x in forms)),
        _runtime_call(reduce, vcat, _runtime_collect(x.offsets for x in forms)),
        _runtime_call(reduce, vcat, _runtime_collect(x.checks for x in forms)))
    _ls_consistent(x) ? x : _LSInconsistentForm()
end

# An operand of a location's arithmetic: a data coefficient, a live value the
# terms read whole (a number, or a vector a data matrix or index reads), or an
# affine location.
struct _LSLive
    id::ValueId
    value::Value
end

# The operands one walk has read, by what decides one: the value's identity and
# type, and the depth. A value read twice is walked once, where a chain of n
# definitions that each read the one before twice would be walked 2^n times.
const _LSOperands = Dict{Tuple{ValueId,Type,Int},Any}

# The affine form of value `v` in plan `p` where a binding's blocks can hold
# its terms (`_ls_consistent`), else `nothing`. `dataonly` holds the data-only
# values. A weighted region can also guard a projected scalar at runtime.
function _ls_location(p::Plan, v::Value, dataonly::Set{ValueId}, guarded::Bool)
    x = _ls_affine_of(_ls_operand(p, v, dataonly, guarded, _LSOperands(), 0), p)
    x isa _LSLinearForm && !isempty(x.terms) ? x : nothing
end

const _LS_MAX_DEPTH = 32

_ls_operand(p::Plan, v::Value, dataonly, guarded, seen::_LSOperands, depth) =
    get!(() -> _ls_read_operand(p, v, dataonly, guarded, seen, depth), seen,
         (v.id, valtype(v), depth))

function _ls_read_operand(p::Plan, v::Value, dataonly, guarded, seen, depth)
    g = p.graph
    id = canon_id(g, v.id)
    id in dataonly && return _LSCoefficient(id)
    depth > _LS_MAX_DEPTH && return nothing
    r = get(p.producer, id, nothing)
    r === nothing && return _LSLive(id, v)
    # Reading through a declared local also reads through its conversion.
    # Only a proved identity conversion is affine in the producer's inputs.
    declared = valtype(v)
    declared === Any || _promote_op(r.op, map(valtype, r.inputs)...) <: declared ||
        return _LSLive(id, v)
    # A gather of a live source by a data index.
    if length(r.inputs) == 2 && length(r.outputs) == 1 && !r.effectful &&
            (_index_run_gather(r.op) || r.op === _readonly_gather_runs)
        src, index = r.inputs
        canon_id(g, index.id) in dataonly && !(canon_id(g, src.id) in dataonly) || return _LSLive(id, v)
        return _LSLinearForm([(_ls_one(), canon_id(g, src.id), nothing, canon_id(g, index.id))],
                         _LSCoefficient[])
    end
    length(r.outputs) == 1 && !r.effectful || return _LSLive(id, v)
    r.op isa _AuthoredPlateOp && return _ls_plate_operand(p, r, id, v, dataonly, guarded, seen, depth)
    source = _ls_recipe_source(r)
    source === nothing && return _LSLive(id, v)
    names, source = source
    length(names) == length(r.inputs) || return _LSLive(id, v)
    env = _named_values(names, r.inputs)
    # A named projection of a live vector (`beta1 = beta[1]`) is a live number
    # of its own. Read as a position of its owner (`_ls_expr`) its recipe would
    # be a producer of the location, which the statistics arm drops, and the
    # guard of a scale defined after it could no longer start before that
    # recipe (`_ls_weighted_rewrite`): the plate would keep its rows.
    if Meta.isexpr(source, :ref, 2) && source.args[1] isa Symbol && source.args[2] isa Int
        container = get(env, source.args[1], nothing)
        if container isa Value && !(canon_id(g, container.id) in dataonly)
            T = valtype(container)
            if T !== Union{} && T <: AbstractVector{<:Real}
                entry = declared === Any ? _promote_op(getindex, T, Int) : declared
                entry !== Union{} && entry <: Number &&
                    return _LSLive(id, Value{entry}(v.id, v.name, v.declaration))
            end
        end
    end
    x = _ls_expr(p, source, env, dataonly, guarded, seen, depth + 1, false)
    if x === nothing && declared === Any && Meta.isexpr(source, :ref, 2)
        owner, slot = source.args
        if slot isa Int && owner isa Symbol && haskey(env, owner)
            container = env[owner]
            T = valtype(container)
            if T === Any
                builder = get(p.producer, canon_id(g, container.id), nothing)
                if builder !== nothing && length(builder.outputs) == 1
                    T = _promote_op(builder.op, map(valtype, builder.inputs)...)
                end
            end
            # Keep the actual projection as a live input. A written tuple can
            # contain arithmetic; its construction and every sibling still run.
            entry = if isconcretetype(T) && T <: Tuple && 1 <= slot <= fieldcount(T)
                fieldtype(T, slot)
            elseif T !== Union{} && T <: AbstractVector
                _promote_op(getindex, T, Int)
            else
                Any
            end
            if entry !== Union{} && entry <: Number
                return _LSLive(id, Value{entry}(v.id, v.name, v.declaration))
            elseif guarded && T !== Union{} && T <: AbstractVector
                # The weighted guard checks the projected value at evaluation.
                return _LSLive(id, Value{Float64}(v.id, v.name, v.declaration))
            end
        end
    end
    x === nothing || !_ls_bounded(x) ? _LSLive(id, v) : x
end

# An array-valued plate read as the elementwise expression its cell computes
# (`plate(x, b) do x, v; x * v end` is `x .* b`): RKPPL builds a location from
# such plates. Each cell recipe is read from its source, over the operands of
# the plate's arguments.
function _ls_plate_operand(p::Plan, r::Recipe, id::ValueId, v::Value, dataonly, guarded, seen, depth)
    inner = getfield(r.op.kernel, :plan)
    isempty(r.op.axis_checks) && isempty(inner.checks) && isempty(typeof(r.op).parameters[2]) ||
        return _LSLive(id, v)
    length(inner.have) == length(r.inputs) && length(inner.want) == 1 || return _LSLive(id, v)
    ig = inner.graph
    env = Dict{ValueId,Any}()
    read = _push_each!(Set{ValueId}(), (canon_id(ig, h.id) for q in inner.recipes for h in q.inputs))
    push!(read, canon_id(ig, only(inner.want).id))
    for (k, h) in enumerate(inner.have)
        # An unused array still sets the axes of the authored broadcast.
        canon_id(ig, h.id) in read || valtype(r.inputs[k]) <: Number || return _LSLive(id, v)
        x = _ls_operand(p, r.inputs[k], dataonly, guarded, seen, depth + 1)
        x === nothing && return _LSLive(id, v)
        env[canon_id(ig, h.id)] = x
    end
    for q in inner.recipes
        length(q.outputs) == 1 && !q.effectful || return _LSLive(id, v)
        declared = valtype(only(q.outputs))
        declared === Any || _promote_op(q.op, map(valtype, q.inputs)...) <: declared ||
            return _LSLive(id, v)
        source = _ls_recipe_source(q)
        source === nothing && return _LSLive(id, v)
        names, source = source
        length(names) == length(q.inputs) || return _LSLive(id, v)
        local_env = Dict{Symbol,Any}()
        for (name, input) in zip(names, q.inputs)
            haskey(env, canon_id(ig, input.id)) || return _LSLive(id, v)
            local_env[name] = env[canon_id(ig, input.id)]
        end
        x = _ls_expr(p, source, local_env, dataonly, guarded, seen, depth + 1, true)
        (x === nothing || !_ls_bounded(x)) && return _LSLive(id, v)
        env[canon_id(ig, only(q.outputs).id)] = x
    end
    x = get(env, canon_id(ig, only(inner.want).id), nothing)
    x === nothing && return _LSLive(id, v)
    x
end

_ls_affine_of(x::Union{_LSLinearForm,_LSInconsistentForm}, p) = x
# Keep a literal's integer type inside data arithmetic. At the boundary
# with a live expression it becomes a multiplier or offset of the fit.
# Distributing 4 over (a .+ d) must not introduce an integer d * 4.
_ls_fit_literal(c::_LSCoefficient) = c.tree isa Base.BitInteger ? _LSCoefficient(Float64(c.tree)) : c
_ls_affine_of(x::_LSCoefficient, p) = _LSLinearForm([], [_ls_fit_literal(x)])
function _ls_live_type(p, id, v = p.graph.values[id])
    T = valtype(v)
    T === Any || return T
    r = get(p.producer, id, nothing)
    r === nothing ? Any : _promote_op(r.op, map(valtype, r.inputs)...)
end
# A live value read whole: a live number; anything else has no known reading.
function _ls_affine_of(x::_LSLive, p)
    T = _ls_live_type(p, x.id, x.value)
    T !== Union{} && T <: Number || return nothing
    _LSLinearForm([(_ls_one(), x.id, nothing, nothing)], _LSCoefficient[])
end
_ls_affine_of(::Nothing, p) = nothing

# A literal projection through tuple construction reads the corresponding
# input. This preserves scalar information when the projection port has type Any.
function _ls_tuple_entry(p, v, i, dataonly, guarded, seen, depth)
    r = get(p.producer, canon_id(p.graph, v.id), nothing)
    r === nothing && return nothing
    length(r.outputs) == 1 && !r.effectful || return nothing
    declared = valtype(v)
    declared === Any || _promote_op(r.op, map(valtype, r.inputs)...) <: declared || return nothing
    source = _ls_recipe_source(r)
    source === nothing && return nothing
    names, rhs = source
    Meta.isexpr(rhs, :tuple) && all(x -> x isa Symbol && x in names, rhs.args) || return nothing
    1 <= i <= length(rhs.args) || return nothing
    _ls_operand(p, r.inputs[findfirst(n -> n === rhs.args[i], names)], dataonly, guarded, seen, depth + 1)
end

# Only an integer prefix can wrap before Julia adds the first floating
# operand. Keep the tree when the declaration leaves the entry type open.
_ls_may_wrap(p, x::Real) = x isa Integer
_ls_may_wrap(p, id::ValueId) =
    typeintersect(_ls_entry_type(valtype(p.graph.values[id])), Integer) !== Union{}
_ls_may_wrap(p, x::Tuple) = _symbol_in(first(x), (:+, :-, :*, :muladd)) &&
    all(a -> _ls_may_wrap(p, a), Base.tail(x))
_ls_may_wrap(p, c::_LSCoefficient) = _ls_may_wrap(p, c.tree)

# Retain the written operation, before distributing products and converting
# offsets. A data-only subtree is evaluated in Julia's arithmetic (including
# any wrap). Only the steps involving the live input need overflow checks.
_ls_integer_form(p, x::_LSInconsistentForm, op, operands) = x
function _ls_integer_form(p, x::_LSLinearForm, op, operands)
    possible(l) = typeintersect(_ls_entry_type(_ls_live_type(p, _ls_read_owner(l))), Integer) !== Union{}
    if !(op === :- && length(operands) == 1) &&
            !_any_of(o -> o isa _LSCoefficient && _ls_may_wrap(p, o), operands)
        # In a + b*d the product may fit but the sum can still wrap.
        # An enclosing sum with only floating terms beside b*d keeps
        # the check of the product alone.
        isempty(x.checks) && return x
        op in (:+, :-) && count(t -> possible(t[2]), x.terms) >= 2 || return x
    end
    checks = Tuple{ValueId,Tuple}[]
    for (c, l, m, i) in x.terms
        id = _ls_read_owner(l)
        possible(l) || continue
        # A rearranged product already requires a Float64 argument.
        _ls_has_live_product(c.tree) && continue
        if length(x.terms) != 1 || m !== nothing || i !== nothing || l isa Tuple
            push!(checks, (id, (:rows,)))
            continue
        end
        prior = isempty(x.checks) ? (:live,) : last(only(x.checks))
        args = _tuple(o isa _LSCoefficient ? (:bound, o.tree) : prior for o in operands)
        # One operation with one integer column is monotone in that
        # column. Its two endpoints suffice, including for negative b.
        tree = _symbol_in(first(prior), (:column, :rows)) ? (:rows,) : (op, args...)
        if length(args) == 2 && prior === (:live,)
            for o in operands
                o isa _LSCoefficient && o.tree isa ValueId || continue
                D = valtype(p.graph.values[o.tree])
                if D <: Vector{<:Union{Base.BitInteger,Bool}} && isconcretetype(D)
                    tree = (:column, tree)
                end
            end
        end
        push!(checks, (id, tree))
    end
    _LSLinearForm(x.terms, x.offsets, checks)
end

# `elementwise`: the expression is a plate cell's, whose arithmetic is per
# element of its batched arguments.
function _ls_expr(p::Plan, ex, env::Dict{Symbol,Any}, dataonly, guarded, seen, depth, elementwise::Bool)
    if ex isa Symbol
        haskey(env, ex) || return nothing
        x = env[ex]
        return x isa Value ? _ls_operand(p, x, dataonly, guarded, seen, depth) : x
    end
    ex isa Base.BitInteger && return _LSCoefficient(ex)
    ex isa Real && !(ex isa Bool) && return _LSCoefficient(Float64(ex))
    ex isa Expr || return nothing
    if ex.head === :block
        statements = Any[a for a in ex.args if !(a isa LineNumberNode)]
        length(statements) == 1 || return nothing
        return _ls_expr(p, only(statements), env, dataonly, guarded, seen, depth, elementwise)
    end
    # Dotted calls `a .+ b` and calls `+(a, b)` read alike here: the plate
    # reads the result row by row in either case.
    ex.head in (:call, :.) && first(ex.args) isa Symbol && _symbol_haskey(env, first(ex.args)) &&
        return nothing
    f, args = if ex.head === :call && ex.args[1] isa Union{Symbol,GlobalRef}
        name = ex.args[1] isa GlobalRef ? ex.args[1].name : ex.args[1]
        s = String(name)
        if startswith(s, ".") && length(s) > 1
            mod = ex.args[1] isa GlobalRef ? ex.args[1].mod : @__MODULE__
            (_rw_resolve(Symbol(s[2:end]), mod), ex.args[2:end])
        else
            (_rw_resolve(ex.args[1], @__MODULE__), ex.args[2:end])
        end
    elseif ex.head === :call && ex.args[1] isa Function
        # A bare call's operation (`_ls_recipe_source`).
        (ex.args[1], ex.args[2:end])
    elseif ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
        (_rw_resolve(ex.args[1], @__MODULE__), ex.args[2].args)
    elseif ex.head === :ref && length(ex.args) == 2
        # `src[index]`: a gather of a live source by a data index.
        src, index = ex.args
        if index isa Int && src isa Symbol && get(env, src, nothing) isa Value
            v = env[src]
            projected = _ls_tuple_entry(p, v, index, dataonly, guarded, seen, depth)
            projected === nothing || return projected
            id = canon_id(p.graph, v.id)
            T = valtype(v)
            T !== Union{} && T <: AbstractVector{<:Real} && !(id in dataonly) || return nothing
            return _LSLinearForm([(_ls_one(), (id, index), nothing, nothing)], _LSCoefficient[])
        end
        src isa Symbol && index isa Symbol && haskey(env, src) && haskey(env, index) &&
            env[src] isa Value && env[index] isa Value || return nothing
        g = p.graph
        sid, iid = canon_id(g, env[src].id), canon_id(g, env[index].id)
        iid in dataonly && !(sid in dataonly) || return nothing
        return _LSLinearForm([(_ls_one(), sid, nothing, iid)], _LSCoefficient[])
    else
        return nothing
    end
    dotted = elementwise || ex.head === :. || (ex.head === :call && ex.args[1] isa Union{Symbol,GlobalRef} &&
        startswith(String(ex.args[1] isa GlobalRef ? ex.args[1].name : ex.args[1]), "."))
    operands = Any[_ls_expr(p, a, env, dataonly, guarded, seen, depth, elementwise) for a in args]
    _any_of(o -> o === nothing, operands) && return nothing
    if f === Base.:+
        if _all_of(o -> o isa _LSCoefficient, operands)
            return _LSCoefficient((:+, (o.tree for o in operands)...))
        end
        # +(d, e, b) adds d and e before b. Separate floating offsets
        # stay separate, as required by the proof in _ls_response_exact.
        if length(operands) > 2
            n = 0
            for o in operands
                o isa _LSCoefficient && _ls_may_wrap(p, o) || break
                n += 1
            end
            if n > 1
                prefix = _LSCoefficient((:+, (operands[i].tree for i in 1:n)...))
                splice!(operands, 1:n, Any[prefix])
            end
        end
        forms = Any[_ls_affine_of(o, p) for o in operands]
        _any_of(isnothing, forms) && return nothing
        return _ls_integer_form(p, _ls_add(forms), :+, operands)
    elseif f === Base.:- && length(operands) in (1, 2)
        if _all_of(o -> o isa _LSCoefficient, operands)
            return _LSCoefficient((:-, (o.tree for o in operands)...))
        end
        x = _ls_affine_of(last(operands), p)
        x === nothing && return nothing
        negative = _ls_scale(x, _LSCoefficient(-1.0))
        length(operands) == 1 && return _ls_integer_form(p, negative, :-, operands)
        firstform = _ls_affine_of(first(operands), p)
        return firstform === nothing ? nothing : _ls_integer_form(p, _ls_add(Any[firstform, negative]), :-, operands)
    elseif f === Base.:* && length(operands) >= 2
        return _fold_left((a,b) -> _ls_product(a, b, p, dotted), operands)
    elseif f === Base.muladd && length(operands) == 3 && dotted
        a, b, c = operands
        # muladd promotes all three operands before multiplying. Splitting
        # it into an integer product and a floating addend can invent a wrap.
        if a isa _LSCoefficient && b isa _LSCoefficient && _ls_may_wrap(p, a) && _ls_may_wrap(p, b)
            c isa _LSCoefficient && return _LSCoefficient((:muladd, a.tree, b.tree, c.tree))
            addend = _ls_affine_of(c, p)
            addend === nothing && return nothing
            product = _ls_affine_of(_ls_scale_offset(_ls_fit_literal(a), _ls_fit_literal(b)), p)
        else
            product = _ls_affine_of(_ls_product(a, b, p, true; check = false), p)
            addend = _ls_affine_of(c, p)
        end
        (product === nothing || addend === nothing) && return nothing
        return _ls_integer_form(p, _ls_add(Any[product, addend]), :muladd, operands)
    elseif f === Base.:/ && length(operands) == 2 && operands[2] isa _LSCoefficient
        a, b = operands
        (dotted || (b.tree isa Real ? b.tree != 0 : _ls_scalar_coefficient(p, b.tree))) || return nothing
        reciprocal = _LSCoefficient((:/, 1.0, b.tree))
        return _ls_product(reciprocal, a, p, true)
    elseif f === sqrt && length(operands) == 1 && only(operands) isa _LSCoefficient && dotted
        return _LSCoefficient((:sqrt, only(operands).tree))
    elseif f === identity && length(operands) == 1
        return operands[1]
    end
    nothing
end

_ls_scalar_coefficient(p::Plan, x::Real) = true
function _ls_scalar_coefficient(p::Plan, id::ValueId)
    T = valtype(p.graph.values[id])
    T !== Union{} && T <: Real
end
_ls_scalar_coefficient(p::Plan, x::Tuple) =
    first(x) !== :data && all(a -> _ls_scalar_coefficient(p, a), Base.tail(x))

function _ls_product(a, b, p, dotted; check = true)
    (a === nothing || b === nothing) && return nothing
    if !dotted && a isa _LSCoefficient && a.tree isa ValueId && b isa _LSLive &&
            !(valtype(b.value) <: Number)
        return _LSLinearForm([(_ls_one(), b.id, a.tree, nothing)], _LSCoefficient[])
    end
    a isa _LSCoefficient || b isa _LSCoefficient || return nothing
    c, other = a isa _LSCoefficient ? (a, b) : (b, a)
    if other isa _LSCoefficient
        # Keep a design matrix visible in (1.0 * X) * beta. With integer
        # inputs, (d * 1) * e can widen d before the second product.
        c.tree == 1 && !_ls_may_wrap(p, other) && return other
        other.tree == 1 && !_ls_may_wrap(p, c) && return c
        return dotted || _ls_scalar_coefficient(p, c.tree) || _ls_scalar_coefficient(p, other.tree) ?
            _LSCoefficient((:*, c.tree, other.tree)) : nothing
    end
    (dotted || _ls_scalar_coefficient(p, c.tree) ||
        (other isa _LSLive && (T = valtype(other.value); T !== Union{} && T <: Real))) || return nothing
    x = _ls_affine_of(other, p)
    x === nothing && return nothing
    product = _ls_scale(x, _ls_fit_literal(c))
    check ? _ls_integer_form(p, product, :*, (a, b)) : product
end

_ls_slots(x::Real, data) = x
_ls_slots(id::ValueId, data) = (:data, something(findfirst(==(id), data)))
_ls_slots(x::Tuple, data) = (first(x), (_ls_slots(a, data) for a in Base.tail(x))...)

# --- the plan pass -----------------------------------------------------------------

# The structure `S` of an affine location over `data` and `live` (positions).
function _ls_structure(x::_LSLinearForm, data::Vector{ValueId}, live::Vector{ValueId})
    coef(c) = _ls_slots(c.tree, data)
    local_terms = findall(t -> t[4] !== nothing, x.terms)
    index = isempty(local_terms) ? 0 : findfirst(==(x.terms[first(local_terms)][4]), data)
    slot(id::ValueId) = something(findfirst(==(id), live))
    slot((id, i)) = (slot(id), i)
    terms = _tuple((coef(c), slot(l),
                   m === nothing ? 0 : findfirst(==(m), data)) for (c, l, m, _) in x.terms)
    design = (_tuple(local_terms), index, terms, _tuple(coef(c) for c in x.offsets))
    isempty(x.checks) && return design
    function check(id, tree)
        ids = unique!(_ls_data_ids!(ValueId[], tree))
        slots = _tuple(something(findfirst(==(i), data)) for i in ids)
        (slot(id), _ls_slots(tree, ids), slots)
    end
    (design..., _tuple(check(id, tree) for (id, tree) in x.checks))
end

# A single +, - or * with a column need only be checked at its endpoints.
# Read those once per binding, never in the loop over groups or per call.
_ls_integer_columns(S) = Int[only(slots)
    for (_, tree, slots) in _ls_integer_checks(S) if first(tree) === :column]
_ls_endpoints(x) = isempty(x) ? (zero(eltype(x)), zero(eltype(x))) : extrema(x)
_ls_column_bounds(xs...) = map(_ls_endpoints, xs)
function _ls_integer_bounds!(recipes, g, stem, S, data, fresh)
    slots = _ls_integer_columns(S)
    isempty(slots) && return ()
    xs = _tuple(data[i] for i in slots)
    types = _tuple(NTuple{2,eltype(valtype(v))} for v in xs)
    bounds = value!(g, Symbol(stem, :_integer_bounds), Tuple{types...})
    push!(recipes, Recipe(fresh, xs, (bounds,), _ls_column_bounds, 0.0, nothing, false))
    (bounds,)
end

# Each step returns its value and whether the written integer arithmetic
# still agrees with arithmetic without wrap. Conversion to a promoted
# unsigned type can already change a negative operand before the operation.
@inline function _ls_checked_integer(f, (a, ok), (b, valid))
    T = promote_type(typeof(a), typeof(b))
    # After a floating literal no later integer operand can wrap.
    T <: AbstractFloat && return (zero(T), ok && valid)
    x, y = a % T, b % T
    z, wrapped = f(x, y)
    (z, ok && valid && x == a && y == b && !wrapped)
end
@inline _ls_checked_minus(x) = _ls_checked_integer(Base.Checked.sub_with_overflow, (zero(first(x)), true), x)
@inline function _ls_checked_muladd((a, ok), (b, valid), (c, kept))
    T = promote_type(typeof(a), typeof(b), typeof(c))
    T <: AbstractFloat && return (zero(T), ok && valid && kept)
    x, y, z = a % T, b % T, c % T
    prod, mul = Base.Checked.mul_with_overflow(x, y)
    sum, add = Base.Checked.add_with_overflow(prod, z)
    (sum, ok && valid && kept && x == a && y == b && z == c && !mul && !add)
end

# Only the type of a floating operand matters to an overflow check.
# Do not read a row of a floating column, which can even be empty.
function _ls_integer_expr(tree, D)
    op = first(tree)
    op === :live && return :((b, true))
    if op === :bound
        slots = _ls_coefficient_slots!(Int[], tree)
        any(k -> _ls_floating(fieldtype(D, k)), slots) && return :((0.0, true))
        return :(($(_ls_coefficient_expr(tree[2])), true))
    end
    args = map(arg -> _ls_integer_expr(arg, D), Base.tail(tree))
    op === :muladd && return :(_ls_checked_muladd($(args...)))
    if op === :- && length(args) == 1
        return :(_ls_checked_minus($(only(args))))
    end
    f = op === :+ ? :add_with_overflow : op === :- ? :sub_with_overflow : :mul_with_overflow
    foldl((x, y) -> :(_ls_checked_integer($(GlobalRef(Base.Checked, f)), $x, $y)), args)
end

# No integer arithmetic, and no data reads, for a floating-point input.
@inline _ls_integer_safe(::Val, b, data) = _ls_floating(typeof(b))
@inline @generated function _ls_integer_safe(::Val{tree}, b::Base.BitInteger, data::Tuple) where {tree}
    first(tree) === :rows && return false
    if first(tree) === :column
        return :(_ls_integer_safe(Val($(QuoteNode(tree[2]))), b, (data[1],)) &&
                 _ls_integer_safe(Val($(QuoteNode(tree[2]))), b, (data[2],)))
    end
    all(T -> T <: Union{Base.BitInteger,Bool} || _ls_floating(T), fieldtypes(data)) || return false
    quote
        i = 1
        last($(_ls_integer_expr(tree, data)))
    end
end

function _ls_check_integers!(checks, r, S, nd, nlive, names, g)
    name(i) = names[canon_id(g, r.inputs[i].id)]
    column = 0
    for (slot, tree, slots) in _ls_integer_checks(S)
        first(tree) === :column && (column += 1)
        slot in _ls_inside_slots(S) && continue
        args = if first(tree) === :column
            bounds = name(2 + nd + nlive + 1)
            Expr(:call, GlobalRef(Core, :getfield), bounds, column)
        else
            Expr(:tuple, (name(2 + k) for k in slots)...)
        end
        push!(checks, Expr(:call, GlobalRef(@__MODULE__, :_ls_integer_safe),
            QuoteNode(Val(tree)), name(2 + nd + slot), args))
    end
end

# One bound index supplies the disjoint blocks of the gathered columns, and no
# live value is read by two terms. `_ls_add` asks it of every sum: a form that
# fails it fails it in every sum and multiple that holds it.
function _ls_consistent(x::_LSLinearForm)
    local_terms = Any[t for t in x.terms if t[4] !== nothing]
    all(t -> t[3] === nothing, local_terms) || return false
    length(_runtime_call(unique, (t[4] for t in local_terms))::Vector) <= 1 || return false
    reads = Any[l for (_, l, _, _) in x.terms]
    _runtime_call(allunique, reads)::Bool && _runtime_call(isdisjoint,
        (l for l in reads if l isa ValueId), (first(l) for l in reads if l isa Tuple))::Bool
end

# Whether this preparation rewrites: the setting, and the lowering that sums
# the factored residuals (summed_plate_factors.jl) runs.
_ls_enabled() = _bound_statistics() && _simplify() && !_footprint_recording()

# A plate that did not qualify for a fit can still have a fused
# reduction. In p, q, sum(p), sum(q), a region from q to sum(q)
# would take sum(p) inside and force p to materialize outside.
function _ls_plate_folds(p::Plan, at)
    folds = Tuple{Int,Int}[]
    for (i, r) in enumerate(p.recipes)
        r.op isa _AuthoredPlateOp || continue
        total = _authored_plate_total_recipe(p, r)
        total === nothing || push!(folds, (i, at[total.id]))
    end
    folds
end
_ls_splits_fold(span, folds) = any((i in span) != (j in span) for (i, j) in folds)

# A batched argument as the vector a usable binding passes: a bound response
# narrowed to its class, or the location the statistics compute, an
# `_LSLocation` (`_ls_location_eltype`). Its rows are the element type a
# native vector declares, or `Float64`. A type that gives the plate's cells no
# type (an abstract vector, or none) is read as the native vector of those
# rows: without a cell type no row statement is proven pure and nonthrowing,
# so the plate lowering keeps the shared work after them in its loop
# (`late_shared`, plate_invariants.jl) and emits no summed factors to read.
function _ls_vector_value(v::Value)
    T = typeintersect(valtype(v), AbstractVector)
    T === Union{} && return v
    if _plate_contract_argument_type(T, false) === Any
        E = eltype(T)
        rows = Vector{_plate_guard_primitive(E) ? E : Float64}
        typeintersect(T, rows) === Union{} || (T = rows)
    end
    Value{T}(v.id, v.name, v.declaration)
end

# The positions `(a, b)` of a plate's arguments whose squared difference its
# factored loop sums, `(read(a) - read(b))^2`, or `nothing`. The plate and its
# total are lowered alone, over their arguments, and read as the lowering pass
# below reads them: the summed plate factors (summed_plate_factors.jl) decide
# what a cell adds, whatever the spelling of its law (a source per term, or a
# composed source with a guard the plate lowering takes outside its loop).
function _ls_squared_ports(p::Plan, r::Recipe, total::Recipe)
    g = p.graph
    # The batched arguments as the vectors a usable binding has (a bound
    # response narrowed to its class, `_partial_narrow_plate_inputs`; the
    # location an `_LSLocation`): an argument of unknown type would take the
    # plate's generic loop, which the summed plate factors do not read.
    atomic = typeof(r.op).parameters[2]
    inputs = Value[k in atomic ? v : _ls_vector_value(v) for (k, v) in enumerate(r.inputs)]
    plate = Recipe(r.id, Tuple(inputs), r.outputs, r.op, r.cost, r.cse_key, r.effectful, r.source)
    have = unique(v -> canon_id(g, v.id), inputs)
    alone = _partial_subplan(p, have, Value[only(total.outputs)], Recipe[plate, total])
    # The isolated cut's computed inputs keep the full parent's proved types.
    # Narrowed vector metadata above is only a pattern-analysis hint and must
    # not serve as evidence that an authored call check always passes.
    proof = _plate_contract_value_types(p)
    # A batched argument whose proved type gives its cells no type
    # (`_plate_contract_argument_type`) proves no cell check, and as `Any` it
    # still proves none. Unproved, it leaves the plate lowering to take its
    # cells from the vector above only where it decides which shared work runs
    # ahead of the rows (`all_types`, `_lower_authored_plate_loop_native!`).
    for (k, v) in enumerate(r.inputs)
        k in atomic && continue
        id = canon_id(g, v.id)
        _plate_contract_argument_type(get(proof, id, Any), false) === Any && (proof[id] = Any)
    end
    ast = first(_lower_with_ops(alone; contract_have_types = proof))
    signature = ast.args[1]
    params = Any[a isa Expr && a.head === :(::) ? a.args[1] : a for a in signature.args[3:end]]
    length(params) == length(have) || return nothing
    position = Dict{Symbol,Int}()
    for (k, name) in enumerate(params)
        name isa Symbol || return nothing
        h = canon_id(g, have[k].id)
        position[name] = findfirst(v -> canon_id(g, v.id) == h, inputs)
    end
    roots = _ls_roots(ast)
    root(x) = get(roots, x, x)
    found = nothing
    _ls_factored_blocks(ast) do partial, index, cellbody
        found === nothing || return
        pair = _ls_factored_pair(cellbody, index, partial, root)
        pair === nothing && return
        a, b = pair
        haskey(position, a) && haskey(position, b) && position[a] != position[b] &&
            (found = (position[a], position[b]))
    end
    found
end

# A design product is linear in the vector it reads whole, even if computing
# that vector is nonlinear in the live inputs. Give it the same value as a
# named local before reading the location. The strict split boundaries keep
# the operand's fused broadcasts intact and never cross a lazy branch.
function _ls_outline_products(p, candidates, bound)
    _, residual, dataonly = _partial_split(p, bound)
    id(v) = canon_id(p.graph, v.id)
    design(@nospecialize(v)) = canon_id(p.graph, getfield(v, :id)) in dataonly &&
        typeintersect(valtype(v), AbstractMatrix) !== Union{}
    needed = Set(id(v) for r in candidates for v in r.inputs)
    outlines = Dict{Int,Any}()
    for r in Iterators.reverse(residual)
        length(r.outputs) == 1 && !r.effectful && id(only(r.outputs)) in needed || continue
        union!(needed, _operand_ids(p.graph, r.inputs))
        # By position: `_any_of` over the operands is compiled per operand tuple.
        designed = false
        operands = r.inputs::Tuple
        for position in 1:length(operands)
            designed |= design(operands[position])
        end
        designed || continue
        parts = _partial_split_parts(r; factors = true)
        parts === nothing && continue
        ports = first(_kernel_split_spec(parts.native))
        mod = _kernel_endpoint_source_module(r.op)
        nodes = parts.split.nodes
        marked = fill(false, length(nodes))
        for part in Iterators.flatten(((parts.split.root,), nodes))
            ex = part.body
            Meta.isexpr(ex, :call, 3) && _cell_base_product(ex.args[1], mod, ports) || continue
            left = findfirst(name -> name === ex.args[2], ports)
            left !== nothing && design(r.inputs[left]) || continue
            for i in part.kids
                ex.args[3] === _kernel_split_placeholder(i) || continue
                _any_of(j -> !(id(r.inputs[j]) in dataonly), nodes[i].own) || continue
                types = (valtype(r.inputs[j]) for j in nodes[i].own)
                T = _promote_op(parts.native.wholes[i], types...)
                typeintersect(T, AbstractVector) === Union{} && continue
                marked[i] = true
            end
        end
        any(marked) && (outlines[r.id] = (; parts, marked))
    end
    isempty(outlines) && return p, dataonly
    q, _ = _cell_outline(p, outlines)
    # Splitting around the vector can also expose data-only siblings.
    q, last(_partial_split(q, bound))
end

# Native lowering streams a plate's unique reduction at the plate, even
# when its cells are wanted. A marker can hide the reduction at either
# edge of a region. Make the lowering's order explicit before the split.
# The reduction reads just the plate.
function _ls_before_regions(p::Plan, starts)
    recipes = p.recipes
    isempty(starts) && return recipes
    count(r -> r.op isa _AuthoredPlateOp, recipes) > 1 || return recipes
    at = Dict(r.id => i for (i, r) in enumerate(recipes))
    folds = _ls_plate_folds(p, at)
    after = Dict{Int,Int}()
    for (id, prefix) in starts
        marker = last(prefix)
        start = at[id]
        stop = findnext(r -> _ls_pending_closes(p.graph, marker, r), recipes, start)
        stop === nothing && continue
        for fold in folds
            i, j = fold
            # Only a plain sum moves. A `logsumexp`, alone or beside a sum of
            # the same plate, is faster over stored cells: streamed beside a
            # region, its gradient took 1.2 to 1.5 times as long (1,000 rows).
            recipes[j].op === sum || continue
            # The opening plate already has its own reduction in the region.
            i != start && _ls_splits_fold(start:stop, (fold,)) || continue
            after[i] = j
        end
    end
    isempty(after) && return recipes
    moved = Set(values(after))
    ordered = Recipe[]
    for (i, r) in enumerate(recipes)
        i in moved && continue
        push!(ordered, r)
        haskey(after, i) && push!(ordered, recipes[after[i]])
    end
    ordered
end

function _partial_bound_statistics(p::Plan, bound_values::Vector{Value})
    isempty(bound_values) && return p
    _ls_enabled() || return p
    g = p.graph
    wanted = Set(canon_id(g, w.id) for w in p.want)
    bound = Set(canon_id(g, v.id) for v in bound_values)
    # The QR residual replaces a sum of squared terms. A pointwise reader
    # needs each original residual, and logarithmic addition has no such QR identity.
    candidates = Recipe[]
    for r in p.recipes
        r.op isa _AuthoredPlateOp || continue
        total = _authored_plate_sum_recipe(p, r)
        total === nothing && continue
        id = canon_id(g, only(r.outputs).id)
        id in wanted && continue
        _any_of(q -> q !== total && id in _operand_ids(g, q.inputs), p.recipes) && continue
        push!(candidates, r)
    end
    isempty(candidates) && return p
    original = p
    p, dataonly = _ls_outline_products(original, candidates, bound)
    weighted = Dict{Int,Any}()
    deferred = Dict{Int,Any}()
    rewrites = Dict{Int,Any}()
    next_start = 1
    # The types the plan proves, read at most once (`_ls_rows_narrower`).
    proof = Ref{Any}(nothing)
    for r in candidates
        total = _authored_plate_sum_recipe(p, r)
        rewrite = _ls_plate_rewrite(p, r, total, dataonly, wanted, proof)
        # No binding of such a design has usable statistics: no region, no
        # fit at binding, and the rows keep what a plate without statistics
        # has (their grouping by repeated rows among it).
        rewrite !== nothing && _ls_never_independent(rewrite.S) && continue
        # A location that reads a matrix product or a gather keeps the lazy
        # location: its rows pay for that product or gather on every call.
        # One whose terms are live numbers times bound columns is a loop over
        # bound vectors, which the duplicate-row grouping can shorten, so only
        # a binding can tell which arm costs less (`_LSPendingStatistics`).
        if rewrite !== nothing && !rewrite.columns
            rewrites[r.id] = rewrite
        else
            candidate = _ls_weighted_rewrite(p, r, total, dataonly, wanted, next_start, proof)
            if candidate !== nothing
                weighted[r.id] = candidate
            elseif rewrite !== nothing
                # The scale-guarded form does not express this plate (its
                # cell already holds the location). The lazy location is the
                # statistics arm; where that arm cannot be placed, the plate
                # keeps its rows.
                deferred[r.id] = (r, total, rewrite, next_start)
            else
                continue
            end
        end
        # Each guarded region owns its reduction. Producers for the next
        # plate can precede this total and arrive as ordinary region outputs.
        next_start = max(next_start, findfirst(==(total), p.recipes) + 1)
    end
    isempty(rewrites) && isempty(weighted) && isempty(deferred) && return original
    graph = p.graph
    copied = _graph_copy(graph)
    recipes = Recipe[]
    fresh = _first_fresh_id(p.recipes)
    # A binding-chosen candidate keeps its recipes; its fit and marker precede
    # the first of them (`_LSPendingStatistics`). Reserve ids for the fit,
    # marker, statistics arm and any integer column bounds.
    starts = Dict{Int,Any}()
    for r in candidates
        if haskey(weighted, r.id)
            w = weighted[r.id]
            starts[first(w.selected).id] = _ls_weighted_recipes(copied, w, fresh)
        elseif haskey(deferred, r.id)
            pending = _ls_location_pending(p, copied, deferred[r.id]..., fresh)
            pending === nothing && continue
            starts[pending.first.id] = pending.recipes
        else
            continue
        end
        fresh -= 4
    end
    for r in _ls_before_regions(p, starts)
        append!(recipes, get(starts, r.id, ()))
        rewrite = get(rewrites, r.id, nothing)
        if rewrite === nothing
            push!(recipes, r)
            continue
        end
        (; S, response, location, position, data, live, drop) = rewrite
        stem = Symbol(location.name)
        # Named from the location, never a fresh gensym: a name that changes
        # between preparations changes the prepared program's identity.
        stats = value!(copied, Symbol(stem, :_least_squares), _ls_fit_type(S))
        datavalues = Value[copied.values[id] for id in data]
        livevalues = Value[copied.values[id] for id in live]
        loc = value!(copied, Symbol(stem, :_least_squares_location),
            _ls_location_type(datavalues, livevalues))
        push!(recipes, Recipe(fresh, (response, datavalues...), (stats,),
            _LSStatisticsOp{S}(), 0.0, nothing, false))
        bounds = _ls_integer_bounds!(recipes, copied, stem, S, datavalues, fresh - 2)
        push!(recipes, Recipe(fresh - 1, (stats, response, datavalues..., livevalues..., bounds..., location),
            (loc,), _LSLocationCall(S, length(data), length(live), drop), 0.0, nothing, false))
        fresh -= 2 + length(bounds)
        inputs = collect(Value, r.inputs)
        inputs[position] = loc
        push!(recipes, Recipe(r.id, Tuple(inputs), r.outputs, r.op, r.cost, r.cse_key,
                              r.effectful, r.source))
    end
    template = Plan(copied, p.have, p.want, p.recipes, p.producer, p.cost, p.candidates)
    _partial_subplan(template, p.have, p.want, recipes)
end

# The rewrite of one total-only plate, or `nothing`.
function _ls_plate_rewrite(p::Plan, r::Recipe, total::Recipe, dataonly::Set{ValueId},
                           wanted::Set{ValueId}, proof::Base.RefValue{Any})
    g = p.graph
    any(v -> canon_id(g, v.id) in dataonly && typeintersect(valtype(v), AbstractVector) !== Union{}, r.inputs) || return nothing
    pair = _ls_squared_ports(p, r, total)
    pair === nothing && return nothing
    a, b = pair
    ida, idb = canon_id(g, r.inputs[a].id), canon_id(g, r.inputs[b].id)
    # The response is bound data, the location is not.
    position, response, location = ida in dataonly && !(idb in dataonly) ? (b, r.inputs[a], r.inputs[b]) :
        idb in dataonly && !(ida in dataonly) ? (a, r.inputs[b], r.inputs[a]) : (0, nothing, nothing)
    position == 0 && return nothing
    x = _ls_location(p, location, dataonly, false)
    x === nothing && return nothing
    data, live = _ls_inputs(x)
    _ls_rows_narrower(p, proof, location,
        (g.values[i] for i in Iterators.flatten((data, live)))) === true && return nothing
    S = _ls_structure(x, data, live)
    slot(l) = something(findfirst(==(_ls_read_owner(l)), live))
    products = Tuple(unique!(Int[slot(t[2]) for t in x.terms if _ls_has_live_product(t[1].tree)]))
    # The location operation reads the live values and the data itself.
    kept = union(wanted, Set(live), Set(data))
    drop = _ls_exclusive(p, canon_id(g, location.id), r, kept, dataonly)
    # Whether every term is a live number times bound per-row data.
    columns = all(t -> t[3] === nothing && t[4] === nothing, x.terms)
    (; S, response, location, position, data, live, drop, columns, products)
end

function _ls_inputs(x)
    data = ValueId[]
    for (c, _, m, i) in x.terms
        _ls_data_ids!(data, c.tree)
        m === nothing || push!(data, m)
        i === nothing || push!(data, i)
    end
    for c in x.offsets
        _ls_data_ids!(data, c.tree)
    end
    for (_, tree) in x.checks
        _ls_data_ids!(data, tree)
    end
    unique!(data)
    live = unique!(ValueId[_ls_read_owner(l) for (_, l, _, _) in x.terms])
    data, live
end

# The recipes that compute only the authored location for this plate: none
# of their outputs is `kept` (wanted, or read by the location operation) or
# read by anything else. The eligible arm drops them (`_ls_class_residual`).
function _ls_exclusive(p::Plan, location::ValueId, plate::Recipe, kept, dataonly)
    g = p.graph
    readers = Dict{ValueId,Vector{Int}}()
    for q in p.recipes, v in q.inputs
        push!(get!(readers, canon_id(g, v.id), Int[]), q.id)
    end
    drop = Set{Int}()
    pending = [location]
    while !isempty(pending)
        id = pop!(pending)
        (id in kept || id in dataonly) && continue
        r = get(p.producer, id, nothing)
        r === nothing && continue
        r.effectful && continue
        r.id in drop && continue
        all(o -> !(canon_id(g, o.id) in kept) &&
            all(q -> q == plate.id || q in drop, get(readers, canon_id(g, o.id), Int[])),
            r.outputs) || continue
        push!(drop, r.id)
        append!(pending, _operand_ids(g, r.inputs))
    end
    Tuple(sort!(collect(drop)))
end

# --- runtime eligibility ----------------------------------------------------------

# Keep both plans until lowering chooses declarations and storage. The callable
# kernel is the ordinary native interpretation used by plan/type consumers.
struct _LSRegion{K}
    fast::Plan
    literal::Plan
    statistics::Vector{Value}
    guarded::Vector{Value}
    kernel::K
end
_LSRegion(fast::Plan, literal::Plan, statistics::Vector{Value}, kernel::K) where {K} =
    _LSRegion{K}(fast, literal, statistics, Value[], kernel)
(r::_LSRegion)(args...) = r.kernel(args...)
_embedded_kernel(r::_LSRegion) = r.kernel

# The region of recipe `r` with the plates of its kept arm prepared at binding
# (`_partial_plate_recipe`, as the inner-plate pass prepares a plate outside a
# region): each reads its bound-only cell values from caches, which become
# inputs of the region, bound in front of it by the caller. Without this the
# kept arm ran every cell as written, checks included, while the same plate
# outside a region had them decided at binding. Both arms take the caches, so
# the region stays one program for a usable and a refused binding; the arm
# with the statistics does not read them. The rebuilt region follows from the
# plates' keys, never from the cached data, and is kept with them
# (`_PlateRewrites`), as a closed marker's region is (`_ls_pending_close!`).
# `nothing` when no plate of the kept arm has anything bound to prepare.
function _ls_region_prepared(g::Graph, r::Recipe, known, rewrites, one_object::Set{ValueId})
    region = r.op::_LSRegion
    kept = Recipe[]
    cache_values, cache_data, keys = Value[], Any[], Any[]
    for q in region.literal.recipes
        if q.op isa _AuthoredPlateOp
            specialized = _partial_plate_recipe(g, q, known, q.op, rewrites, one_object)
            # A plate whose whole result is a bind-time value stays as it is.
            if specialized !== nothing && specialized.recipe !== nothing
                push!(kept, specialized.recipe)
                append!(cache_values, specialized.cache_values)
                append!(cache_data, specialized.cache_data)
                push!(keys, specialized.key)
                continue
            end
        end
        push!(kept, q)
    end
    isempty(keys) && return nothing
    key = (:least_squares_region, r.id, Tuple(keys))
    recipe = rewrites === nothing ? nothing : _plate_rewrite(rewrites, key)
    if recipe === nothing
        arm(q, recipes) = _partial_subplan(
            Plan(g, q.have, q.want, q.recipes, q.producer, q.cost, q.candidates),
            vcat(q.have, cache_values), q.want, recipes)
        recipe = _ls_make_region(r.id, arm(region.fast, region.fast.recipes),
            arm(region.literal, kept), region.statistics, r.cost, r.effectful;
            guarded = region.guarded)
        rewrites === nothing || (recipe = _plate_rewrite!(rewrites, key, recipe))
    end
    (; recipe, cache_values, cache_data, key)
end

# Build one arm: usable locations replace their exclusive authored producers;
# the literal arm drops the statistics calls and restores authored locations.
function _ls_select_residual(g::Graph, residual::Vector{Recipe}, usable::Bool)
    any(r -> r.op isa _LSLocationCall, residual) || return residual
    drop = Set{Int}()
    restore = Dict{ValueId,Value}()   # an unusable location => the authored one
    replaced = Dict{Int,Recipe}()
    for r in residual
        r.op isa _LSLocationCall || continue
        if usable
            # Only the innermost region keeping this location decides
            # which live values cannot yet be read at its entry.
            op = r.op
            S, nd, nl, ids = typeof(op).parameters
            if !isempty(_ls_integer_checks(S))
                produced = _output_ids(g, residual)
                inside = _tuple(i for (i, _, _) in _ls_integer_checks(S)
                    if canon_id(g, r.inputs[2 + nd + i].id) in produced)
                isempty(inside) || (op = _LSLocationCall((S..., inside), nd, nl, ids))
            end
            replaced[r.id] = Recipe(r.id, _slice(r.inputs, 1:length(r.inputs)-1), r.outputs, op, r.cost,
                                    r.cse_key, r.effectful, r.source)
            union!(drop, _ls_drop(r.op))
        else
            push!(drop, r.id)
            restore[canon_id(g, only(r.outputs).id)] = last(r.inputs)
        end
    end
    out = Recipe[]
    for r in residual
        r.id in drop && continue
        r = get(replaced, r.id, r)
        if !isempty(restore) && any(v -> haskey(restore, canon_id(g, v.id)), r.inputs)
            inputs = Tuple(_input_list(v -> get(restore, canon_id(g, v.id), v), r.inputs))
            r = Recipe(r.id, inputs, r.outputs, r.op, r.cost, r.cse_key, r.effectful, r.source)
        end
        push!(out, r)
    end
    out
end

# Contiguous regions from a location's exclusive producers through its scalar
# total. Overlapping regions share a guard; disjoint regions decide separately.
# Keeping intervening recipes inside the region preserves evaluation order.
function _ls_regions(p::Plan, residual::Vector{Recipe})
    g = p.graph
    positions = Dict(r.id => i for (i, r) in enumerate(residual))
    regions = UnitRange{Int}[]
    for (i, r) in enumerate(residual)
        r.op isa _LSLocationCall || continue
        output = canon_id(g, only(r.outputs).id)
        plate = findfirst(q -> q.op isa _AuthoredPlateOp &&
            any(v -> canon_id(g, v.id) == output, q.inputs), residual)
        plate === nothing && return nothing
        total = _authored_plate_sum_recipe(p, residual[plate])
        total === nothing && return nothing
        stop = get(positions, total.id, 0)::Int
        stop >= i || return nothing
        start = minimum((get(positions, id, i) for id in _ls_drop(r.op)); init = i)::Int
        push!(regions, start:stop)
    end
    sort!(regions; by = first)
    merged = UnitRange{Int}[]
    for region in regions
        if !isempty(merged) && first(region) <= last(merged[end])
            merged[end] = first(merged[end]):max(last(merged[end]), last(region))
        else
            push!(merged, region)
        end
    end
    # A check that becomes ready inside a region must retain that exact point
    # in the recipe order. Keep the authored plan until such checks can be
    # represented inside both arms without moving them past a calculation.
    checked = Set(canon_id(g, a.id) for c in p.checks for a in c.args if a isa Value)
    any(region -> any(r -> any(v -> canon_id(g, v.id) in checked, r.outputs),
                      residual[region]), merged) && return nothing
    # Every live value whose rearranged product must be magnitude-checked at
    # region entry must already be available in front of the region.
    for region in merged
        produced = _output_ids(g, residual[region])
        any(r -> r.op isa _LSLocationCall &&
            any(v -> canon_id(g, v.id) in produced, _ls_location_product_values(r)),
            residual[region]) && return nothing
    end
    merged
end

function _ls_product_slots(S)
    slots = Int[]
    for (c, l, _) in _ls_terms(S)
        _ls_has_live_product(c) || continue
        slot = l isa Tuple ? first(l) : l
        slot in slots || push!(slots, slot)
    end
    Tuple(slots)
end
function _ls_location_product_values(r::Recipe)
    S, ND = typeof(r.op).parameters[1], typeof(r.op).parameters[2]
    Value[r.inputs[2 + ND + slot] for slot in _ls_product_slots(S)]
end

function _ls_class_residual(p::Plan, residual::Vector{Recipe})
    any(r -> r.op isa _LSLocationCall, residual) || return residual
    regions = _ls_regions(p, residual)
    regions === nothing && return _ls_select_residual(p.graph, residual, false)
    out = Recipe[]
    start = 1
    fresh = _first_fresh_id(residual)
    for region in regions
        append!(out, residual[start:first(region)-1])
        push!(out, _ls_region_recipe(p, residual, region, fresh))
        fresh -= 1 + length(region)
        start = last(region) + 1
    end
    append!(out, residual[start:end])
    out
end

# `residual` with the parts of each plate of a region that reads a kept fit next
# to each other: the recipes only its location needs, that location, the plate
# and its total. And where those parts are, one range per plate. Regions overlap
# where the locations of several plates are computed in front of the first plate.
# Nothing else reads a part before the plate is done, so each can move there.
function _ls_region_parts(p::Plan, residual::Vector{Recipe}, region::UnitRange{Int})
    g = p.graph
    parts = Dict{Int,Vector{Recipe}}()      # a plate's id => its parts
    owner = Dict{Int,Int}()                 # a part's id => that plate's
    for r in residual[region]
        r.op isa _LSLocationCall || continue
        output = canon_id(g, only(r.outputs).id)
        plate = residual[findfirst(q -> q.op isa _AuthoredPlateOp &&
            any(v -> canon_id(g, v.id) == output, q.inputs), residual)::Int]
        total = _authored_plate_sum_recipe(p, plate)::Recipe
        get!(parts, plate.id, Recipe[])
        for id in (_ls_drop(r.op)..., r.id, plate.id, total.id)
            owner[id] = plate.id
        end
    end
    length(parts) > 1 || return residual, UnitRange{Int}[]
    for r in residual[region]
        haskey(owner, r.id) && push!(parts[owner[r.id]], r)
    end
    ordered, ranges = residual[1:first(region)-1], UnitRange{Int}[]
    for r in residual[region]
        at = get(owner, r.id, nothing)
        if at === nothing
            push!(ordered, r)
        elseif at == r.id
            push!(ranges, length(ordered)+1:length(ordered)+length(parts[at]))
            append!(ordered, parts[at])
        end
    end
    append!(ordered, residual[last(region)+1:end]), ranges
end

function _ls_region_recipe(p::Plan, residual::Vector{Recipe}, region::UnitRange{Int}, id::Int)
    g = p.graph
    # The inner-plate pass closes a scale-guarded marker only at top level.
    # One this region encloses is dropped: its plate keeps its rows in both arms.
    selected = Recipe[r for r in residual[region] if !(r.op isa _LSPendingStatistics)]
    locations = Recipe[r for r in selected if r.op isa _LSLocationCall]
    literal = _ls_select_residual(g, selected, false)
    # With several plates each is a region of its own inside the statistics' arm:
    # one that cannot use its sum in a call runs its own rows, and the others keep
    # their sums. The literal arm keeps the author's order of evaluation.
    ordered, parts = _ls_region_parts(p, residual, region)
    fast = if isempty(parts)
        _ls_select_residual(g, selected, true)
    else
        inner = Dict(first(part) => _ls_region_recipe(p, ordered, part, id - k)
                     for (k, part) in enumerate(parts))
        Recipe[get(inner, i, ordered[i]) for i in region
               if !(ordered[i].op isa _LSPendingStatistics) &&
                  (haskey(inner, i) || !any(part -> i in part, parts))]
    end
    produced = _output_ids(g, selected)
    have = unique(v -> canon_id(g, v.id), Value[v for r in selected for v in r.inputs
                                               if !(canon_id(g, v.id) in produced)])
    outside = Set(canon_id(g, v.id) for (i, r) in enumerate(residual)
                   if !(i in region) for v in r.inputs)
    union!(outside, (canon_id(g, v.id) for v in p.want))
    union!(outside, (canon_id(g, a.id) for c in p.checks for a in c.args if a isa Value))
    want = unique(v -> canon_id(g, v.id), Value[v for r in selected for v in r.outputs
                                               if canon_id(g, v.id) in outside])
    fast_plan = _partial_subplan(p, have, want, fast)
    literal_plan = _partial_subplan(p, have, want, literal)
    fast_plan, literal_plan = _lowering_plan(fast_plan), _lowering_plan(literal_plan)
    statistics = Value[first(r.inputs) for r in locations]
    guarded = unique(v -> canon_id(g, v.id),
        Value[v for r in locations for v in _ls_location_product_values(r)])
    _ls_make_region(id, fast_plan, literal_plan, statistics,
        sum(r.cost for r in selected; init = 0.0), any(r -> r.effectful, selected); guarded)
end

function _ls_make_region(id, fast_plan, literal_plan, statistics, cost, effectful;
                         guarded::Vector{Value} = Value[])
    have, want = literal_plan.have, literal_plan.want
    ast, constants, ops, recipes = _ls_region_program(fast_plan, literal_plan, statistics, guarded)
    kernel = _prepared_kernel(_ArrayFunction(compile(ast)), constants, _native_table(ast, ops),
        Tuple(have), Tuple(want), literal_plan, ast, recipes)
    Recipe(id, Tuple(have), Tuple(want), _LSRegion(fast_plan, literal_plan, statistics, guarded, kernel),
           cost, nothing, effectful)
end

# The exemplar types of a region's arms, in the order of their HAVE ports,
# from the types the enclosing lowering inferred for its values; `nothing`
# without exemplars.
_ls_region_exemplar_types(g::Graph, region::_LSRegion, ::Nothing) = nothing
_ls_region_exemplar_types(g::Graph, region::_LSRegion, types::AbstractDict) =
    _tuple(get(types, canon_id(g, v.id), valtype(v)) for v in region.literal.have)

function _ls_region_program(fast::Plan, literal::Plan, statistics,
                            guarded::Vector{Value} = Value[];
                            recycle = Pair{ValueId,Symbol}[], value_ids = nothing,
                            native_passes::Bool = true, kwargs...)
    # The containing plan runs the checks. Remove them at target lowering,
    # after plate fusion or storage preparation may have rebuilt either plan.
    # A region is compiler structure, not another checked call boundary.
    without_checks(q) = Plan(q.graph, q.have, q.want, q.recipes, q.producer,
                            q.cost, q.candidates, InputCheck[])
    fast, literal = without_checks(fast), without_checks(literal)
    fast_ids = value_ids === nothing ? nothing : Dict{Symbol,ValueId}()
    literal_ids = value_ids === nothing ? nothing : Dict{Symbol,ValueId}()
    fast_ast, fast_constants, fast_ops, fast_recipes =
        _lower_with_ops(fast; recycle, value_ids = fast_ids, native_passes = false, kwargs...)
    literal_ast, literal_constants, literal_ops, literal_recipes =
        _lower_with_ops(literal; recycle, value_ids = literal_ids, native_passes = false, kwargs...)
    g = literal.graph
    names = _varnames(literal)
    args = Any[names[canon_id(g, v.id)] for v in literal.have]
    lanes = last.(recycle)
    result = gensym(:least_squares_result)
    checks = Any[valtype(v) === Bool ? names[canon_id(g, v.id)] :
        Expr(:call, GlobalRef(Core, :getfield), names[canon_id(g, v.id)], QuoteNode(:usable))
        for v in statistics]
    for v in guarded
        push!(checks, Expr(:call, GlobalRef(@__MODULE__, :_ls_product_argument),
            names[canon_id(g, v.id)]))
    end
    # A product with a computed right operand can also scale a matrix or
    # multiply two matrices. Only a vector supplies one coefficient per
    # design column. Check its rank at entry, or require proof if the value
    # is produced inside an overlapping region.
    # What the enclosing lowering has proven for the region's inputs: without
    # it an input that has no declaration of its own counts as `Any` here, and
    # so does everything the region computes from it.
    evidence = get(kwargs, :contract_have_types, nothing)
    proof = nothing
    for r in fast.recipes
        r.op isa Union{_LSLocationCall, _LSWeightedTotal} || continue
        S, nd = typeof(r.op).parameters
        offset = (r.op isa _LSLocationCall ? 2 : 3) + nd
        for (_, slot, matrix) in _ls_terms(S)
            matrix == 0 && continue
            v = r.inputs[offset + slot]
            valtype(v) <: AbstractVector && continue
            id = canon_id(g, v.id)
            if any(a -> canon_id(g, a.id) == id, fast.have)
                push!(checks, Expr(:call, GlobalRef(Core, :isa), names[id],
                                   GlobalRef(Base, :AbstractVector)))
            else
                proof === nothing &&
                    (proof = _plate_contract_value_types(fast; have_types = evidence))
                T = get(proof, id, Any)
                push!(checks, T !== Union{} && T <: AbstractVector)
            end
        end
        r.op isa _LSLocationCall || continue
        # The rows keep their type (`_ls_rows_narrower`). Where the declared
        # types of the location's data and live values leave that open, the
        # region reads the open ones as they arrive. What the declarations
        # give is promoted here, and a part computed inside the region counts
        # by its proven type; one that nothing proves leaves the decision to
        # the other parts (`_ls_keeps_rows_beside_unproven`).
        #
        # Parts that are all declared need no check: a location that is
        # rewritten although they are narrow has Float64 rows as written, by
        # the type the plan proves for it. A weighted total needs none
        # either: its guard takes Float64 live values only (`_LSScaleGuard`),
        # or its cells are proven to be Float64.
        nlive = typeof(r.op).parameters[3]
        _ls_check_integers!(checks, r, S, nd, nlive, names, g)
        parts = r.inputs[offset - nd + 1:offset + nlive]
        if _ls_rows_narrower(parts) === nothing
            known, arriving, unproven = Union{}, Any[], false
            for v in parts
                T, id = _ls_entry_type(valtype(v)), canon_id(g, v.id)
                if !isconcretetype(T)
                    if any(a -> canon_id(g, a.id) == id, fast.have)
                        push!(arriving, names[id])
                        continue
                    end
                    proof === nothing &&
                        (proof = _plate_contract_value_types(fast; have_types = evidence))
                    P = get(proof, id, Any)
                    T = P isa Type ? _ls_entry_type(P) : Any
                end
                isconcretetype(T) ? (known = promote_type(known, T)) : (unproven = true)
            end
            keeps = unproven ? _ls_keeps_rows_beside_unproven : _ls_keeps_rows
            push!(checks, isempty(arriving) ? keeps(known) :
                Expr(:call, GlobalRef(@__MODULE__, nameof(keeps)),
                    foldl((T, x) -> Expr(:call, GlobalRef(@__MODULE__, :_ls_row_type), T, x),
                          arriving; init = QuoteNode(known))))
        end
        r.op isa _LSLocationCall{_LS_DIRECT_PRODUCT} || continue
        push!(checks, _ls_product_guard(fast, r, names))
    end
    condition = _fold_left((a, c) -> Expr(:&&, a, c), checks)
    hot = _embedded_statements(fast_ast, [args; lanes], result, 0;
        source_ids = fast_ids, value_ids)
    rows(tag) = _embedded_statements(literal_ast, [args; lanes], result, length(fast_ops);
        source_ids = literal_ids, value_ids, inline_tag = tag)
    # A weighted total may refuse its result after evaluating the fit. Run
    # that arm once, only after the entry checks, then test just its total:
    # other producers in the region can have outputs of their own. There is at
    # most one such total here. Two are two regions, because the rewrite takes
    # no range with a second summed plate (`_ls_weighted_rewrite`) and a region
    # takes in no other marker or region (`_ls_pending_admits`).
    weighted = findfirst(r -> r.op isa _LSWeightedTotal, fast.recipes)
    kept = if weighted === nothing
        Expr(:block, hot...)
    else
        id = canon_id(g, only(fast.recipes[weighted].outputs).id)
        i = findfirst(v -> canon_id(g, v.id) == id, fast.want)::Int
        value = length(fast.want) == 1 ? result : Expr(:call, GlobalRef(Core, :getfield), result, i)
        # Only a refused total needs the original cell arithmetic. A call
        # refused on entry can still take shared factors out of the sum.
        # Both copies read the same operation table. Tag both sets of inline
        # locals so even an authored name ending in "#refused" stays distinct.
        # Plate extraction would treat a shared local as an output of the loop.
        refused = Expr(:call, GlobalRef(Base, :!), Expr(:call, GlobalRef(Base, :isfinite), value))
        _ls_region_block(Any[hot...,
            Expr(:if, refused, _ls_arm_block(Any[_LS_WEIGHTED_ROWS; rows("#refused")]), Expr(:block))])
    end
    entry = rows(weighted === nothing ? "" : "#entry")
    body = Expr(:if, condition, kept, _ls_arm_block(entry))
    ast = Expr(:function, Expr(:tuple, _CONSTANTS_ARG, _CALLABLES_ARG,
        (Expr(:(::), a, valtype(v)) for (a, v) in zip(args, literal.have))..., lanes...),
        Expr(:block, body, Expr(:return, result)))
    constants, ops = (fast_constants..., literal_constants...), (fast_ops..., literal_ops...)
    recipes = (fast_recipes..., literal_recipes...)
    # Over both arms: the statistics' arm can leave for the row arm
    # (`_ls_refusable`). A containing body runs the passes after embedding. No index
    # schedule of the rows is in the key of a kept program, so the loop asks for it.
    native_passes && (ast = Expr(:function, ast.args[1], _lower_body_native(ast.args[2],
        _table_ops(constants, ops, recipes), Any[recipes...], ast.args[1].args, Set{Symbol}())))
    ast, constants, ops, recipes
end

# Guard the coefficients and any shared inputs of the plate that consumes
# this location. The response and design were checked at binding.
function _ls_product_guard(fast, r, names)
    id(v) = canon_id(fast.graph, v.id)
    X = names[id(r.inputs[3])]
    dense = Expr(:call, GlobalRef(@__MODULE__, :_native_mul_operand), X)
    isempty(_ls_drop(r.op)) && return dense
    loc, response = id(only(r.outputs)), id(r.inputs[2])
    at = findfirst(q -> q.op isa _AuthoredPlateOp && any(v -> id(v) == loc, q.inputs),
                   fast.recipes)
    at === nothing && return dense
    inputs = ValueId[id(r.inputs[4])]
    for v in fast.recipes[at].inputs
        id(v) in (loc, response) || push!(inputs, id(v))
    end
    all(i -> any(v -> id(v) == i, fast.have), inputs) || return dense
    Expr(:call, GlobalRef(@__MODULE__, :_ls_product_eligible), X, (names[i] for i in inputs)...)
end

# --- lowering ----------------------------------------------------------------------
#
# After the summed plate factors (summed_plate_factors.jl), a plate that reads a
# usable `_LSLocation` sums `(y - loc)^2` in its factored loop. That loop
# becomes one call, `partial = _plate_total_add(partial, _ls_rss(loc))`: the
# statistics answer the sum without visiting a row. The rest of the factored
# block (its finiteness checks, `count * a + c * partial`) stays. Where it does
# not keep the factored total, the program leaves the statistics' arm for the
# arm with the authored rows (`_ls_refusable`).

_ls_location_callee(f, ops) = (slot = _callable_slot(f);
    slot !== nothing && slot <= length(ops) && ops[slot] isa _LSLocationCall)

# A read's array: `name = begin @inbounds local v = read(arg, index); v end`.
function _ls_read_arg(rhs, index::Symbol)
    parts = _rw_read_parts(rhs)
    parts === nothing && return nothing
    call = parts[2]
    _identical_in(_rw_resolve(call.args[1], @__MODULE__), (Base.Broadcast._broadcast_getindex, _plate_read)) &&
        length(call.args) == 3 && call.args[3] === index && call.args[2] isa Symbol || return nothing
    call.args[2]
end

# Every name that reads an array as another does (`Base.broadcastable`,
# `Broadcast.preprocess`), to the name it reads.
function _ls_roots(body::Expr)
    roots = Dict{Symbol,Symbol}()
    _index_run_visit(body) do ex
        ex.head === :(=) && length(ex.args) == 2 && ex.args[1] isa Symbol || return
        lhs, rhs = ex.args
        if _index_run_call(rhs, GlobalRef(Base, :broadcastable), 1) && rhs.args[2] isa Symbol
            roots[lhs] = get(roots, rhs.args[2], rhs.args[2])
        elseif _index_run_call(rhs, GlobalRef(Base.Broadcast, :preprocess), 2) &&
                rhs.args[3] isa Symbol
            roots[lhs] = get(roots, rhs.args[3], rhs.args[3])
        end
    end
    roots
end

# Each name bound as another name's `Base.broadcastable` (`true`) or
# `Broadcast.preprocess` (`false`), to that name: one step of `_ls_roots`.
function _ls_wraps(body::Expr)
    wraps = Dict{Symbol,Tuple{Symbol,Bool}}()
    _index_run_visit(body) do ex
        ex.head === :(=) && length(ex.args) == 2 && ex.args[1] isa Symbol || return
        lhs, rhs = ex.args
        if _index_run_call(rhs, GlobalRef(Base, :broadcastable), 1) && rhs.args[2] isa Symbol
            wraps[lhs] = (rhs.args[2], true)
        elseif _index_run_call(rhs, GlobalRef(Base.Broadcast, :preprocess), 2) &&
                rhs.args[3] isa Symbol
            wraps[lhs] = (rhs.args[3], false)
        end
    end
    wraps
end

# The name the statistics read `location` by: the plate's own argument, the
# `Base.broadcastable(location)` the replaced loop read through, where it
# reads through one. A location is an `AbstractVector`, so that argument is
# the location itself. The plate's program (`_extract_plate_programs`,
# codegen.jl) then receives the location once, as the argument its fallback
# loop reads, rather than a second time under the location's own name: a
# location holds its statistics by value, and the caller copies each operand.
function _ls_location_operand(cellbody::Expr, index::Symbol, location::Symbol, wraps)
    for s in cellbody.args
        Meta.isexpr(s, :(=), 2) || continue
        x = _ls_read_arg(s.args[2], index)
        seen = Set{Symbol}()
        while x isa Symbol && haskey(wraps, x) && !(x in seen)
            push!(seen, x)
            source, broadcastable = wraps[x]
            source === location && broadcastable && return x
            x = source
        end
    end
    location
end

# `(partial, index, cellbody, block, at)` of each factored block of `ex`: the
# summed plate factors' `if fast; partial = seed; <loop>; ... end`, whose loop
# is statement `at` of `block`; `nothing` for anything else.
function _ls_factored_block(ex)
    ex isa Expr && ex.head === :if && length(ex.args) == 2 && ex.args[1] isa Symbol &&
        endswith(String(ex.args[1]::Symbol), _spf_mark()) && Meta.isexpr(ex.args[2], :block) ||
        return nothing
    block = ex.args[2]
    positions = [k for (k, a) in enumerate(block.args) if !(a isa LineNumberNode)]
    length(positions) >= 2 || return nothing
    seed, loop = block.args[positions[1]], block.args[positions[2]]
    Meta.isexpr(seed, :(=), 2) && seed.args[1] isa Symbol &&
        _index_run_call(seed.args[2], GlobalRef(@__MODULE__, :_plate_run_seed), 1) || return nothing
    plate = _index_run_simd_plate(loop)
    plate === nothing && return nothing
    _, index, cellbody = plate
    (seed.args[1], index, cellbody, block, positions[2])
end
_ls_factored_blocks(f, body::Expr) = _index_run_visit(body) do ex
    found = _ls_factored_block(ex)
    found === nothing || f(found[1], found[2], found[3])
end

# Whether `ex` reads a cell of one of the `locations`. A plate asks for the types
# of its cells in functions of their own, outside its loops, that never run
# (`_plate_moves_no_whole`): `functions = false` leaves those out.
function _ls_reads_rows(ex, locations, root; functions::Bool = true)
    ex isa Expr || return false
    ex.head in (:quote, :inert) && return false
    !functions && ex.head in (:function, :->) && return false
    _index_run_read(ex) && ex.args[2] isa Symbol && _symbol_in(root(ex.args[2]), locations) && return true
    any(a -> _ls_reads_rows(a, locations, root; functions), ex.args)
end
_ls_row_loop(ex::Expr) = ex.head === :for ?
    Meta.isexpr(ex.args[1], :(=), 2) &&
        _index_run_call(ex.args[1].args[2], GlobalRef(@__MODULE__, :_plate_cells), 1) :
    _index_run_simd_plate(ex) !== nothing

# Whether a call may use its kept sum. A sum of 0, or one too small for its
# squares to be right, says nothing by itself. It counts where
# - binding proved that the coefficients of the centre meet every row of the
#   author's numbers (`_ls_proven`), so what a row leaves in a call is the sum of
#   its coefficients times the call's changes from the centre: at most
#   `reach * D`, with `D` the largest of those changes (`_ls_farthest`);
# - that is at most 2^-320, and the factor at most 2^512. A row then adds less
#   than 2^-128 to the density, and what the kept sum adds is as small: its
#   triangles multiply the same changes.
# The rows as written can be farther from the exact value: `X * q` with the
# columns `[z 1 x]` adds `(z + 1) - x`, which loses a small `z`.
const _LS_PROVEN_FACTOR = 2.0^512
const _LS_PROVEN_ROW = 2.0^-320
@inline _ls_sum_usable(x, partial::T, count, term::T, factor::T) where {T<:AbstractFloat} =
    _plate_square_sum_usable(partial, count, term, factor) ||
    _ls_proven(x.stats) && isfinite(partial) && abs(factor) <= _LS_PROVEN_FACTOR &&
        _ls_reach(x.stats) * _ls_farthest(x) <= _LS_PROVEN_ROW
@inline _ls_sum_usable(x, partial, count, term, factor) = false

# A region (`_ls_region_program`) whose statistics' arm can refuse its sum in a
# call: a factor of the sum is no normal number, the sum is 0 or below the range
# of a square (`_ls_sum_usable`), or the total is not finite. A loop over rows formed
# from the fit's terms would add in another order than the author:
# `t * z + (q + r * x)` loses a small `t * z` as `(t * z + q) + r * x`. Such a
# loop sets a flag instead, and the row arm, which computes the authored
# location, answers the call:
#
#     refused = false
#     if eligible; <up to the plate>; else; refused = true; end
#     if !refused; <up to the next such loop>; end
#     if refused; <row arm>; else; <the rest>; end
#
# Nothing that follows a refused plate runs before the row arm does. The row arm
# computes again what the region holds in front of the plate; the recipes of a
# stateless plan are pure. Of several plates in one region each is a region of its
# own (`_ls_region_parts`), so one that refuses leaves the others their sums.
function _ls_refusable(ex::Expr, locations, root)
    eligible, statistics, rows = ex.args
    inner = _ls_refusable_regions(statistics, locations, root)
    inner === statistics || return Expr(:if, eligible, inner, rows)
    own = nothing
    _index_run_visit(statistics) do s
        own === nothing && s.head === :(=) && s.args[1] isa Symbol && _symbol_in(s.args[1], locations) &&
            (own = s.args[1])
    end
    own === nothing && return ex
    refused = Symbol(own, "#refused")
    refuse = Expr(:(=), refused, true)
    steps = Vector{Any}[Any[]]
    for statement in statistics.args
        kept = _index_run_replace(statement, (:quote, :inert, :function, :->)) do s
            # The factored block with its loop: the checks after it read what
            # the loop assigns.
            (_ls_factored_block(s) !== nothing || _ls_row_loop(s)) &&
                _ls_reads_rows(s, locations, root) ? refuse : s
        end
        # Nothing in this arm reads a row in another way than a loop.
        _ls_reads_rows(kept, locations, root; functions = false) &&
            error("internal: a kept least-squares fit reads a row outside a loop")
        push!(last(steps), kept)
        kept === statement || push!(steps, Any[])
    end
    length(steps) == 1 && return ex
    unless(statements) = Expr(:if, Expr(:call, GlobalRef(Base, :!), refused), Expr(:block, statements...))
    _ls_region_block(Any[Expr(:(=), refused, false),
        Expr(:if, eligible, Expr(:block, first(steps)...), Expr(:block, refuse)),
        (unless(statements) for statements in steps[2:end-1])...,
        Expr(:if, refused, rows, Expr(:block, last(steps)...))])
end

_ls_refusable_regions(body, locations, root) = _index_run_replace(body) do ex
    ex.head === :if && length(ex.args) == 3 && _is_ls_arm_block(ex.args[3]) ?
        _ls_refusable(ex, locations, root) : ex
end

function _lower_bound_statistics_native(body::Expr, ops)
    any(op -> op isa _LSLocationCall, ops) || return body
    # Each location's response.
    responses = Dict{Symbol,Any}()
    inside = Set{Symbol}()
    _index_run_visit(body) do ex
        ex.head === :(=) && length(ex.args) == 2 && ex.args[1] isa Symbol || return
        lhs, rhs = ex.args
        rhs isa Expr && rhs.head === :call && _ls_location_callee(rhs.args[1], ops) &&
            length(rhs.args) >= 3 || return
        responses[lhs] = rhs.args[3]
        op = ops[_callable_slot(rhs.args[1])]
        isempty(_ls_inside_slots(first(typeof(op).parameters))) || push!(inside, lhs)
    end
    isempty(responses) && return body
    roots = _ls_roots(body)
    root(x) = get(roots, x, x)
    wraps = _ls_wraps(body)
    body = _index_run_replace(body) do ex
        found = _ls_factored_block(ex)
        found === nothing && return ex
        partial, index, cellbody, block, at = found
        pair = _ls_factored_pair(cellbody, index, partial, root)
        pair === nothing && return ex
        location = nothing
        for (loc, y) in (pair, reverse(pair))
            haskey(responses, loc) || continue
            response = responses[loc]
            response isa Symbol && root(response) === y && (location = loc; break)
        end
        location === nothing && return ex
        operand = _ls_location_operand(cellbody, index, location, wraps)
        args = copy(block.args)
        # The factoring guard also reads the cell term's type. Keep that
        # binding when the statistics replace its loop.
        term = Any[s for s in cellbody.args if !(s isa LineNumberNode)][end-1].args[1]
        args[at] = Expr(:block,
            Expr(:(=), term, Expr(:call, GlobalRef(@__MODULE__, :_ls_rss), operand)),
            Expr(:(=), partial, Expr(:call, GlobalRef(@__MODULE__, :_plate_total_add), partial, term)))
        for k in at+1:length(args)
            args[k] = _index_run_replace(args[k]) do s
                _index_run_call(s, GlobalRef(@__MODULE__, :_plate_square_sum_usable), 4) ?
                    Expr(:call, GlobalRef(@__MODULE__, :_ls_sum_usable), operand, s.args[2:end]...) : s
            end
        end
        fast = ex.args[1]
        kept = Expr(:if, fast, Expr(:block, args...))
        location in inside || return kept
        # The following if !fast sends a refusal to the author's rows.
        test = Expr(:call, GlobalRef(@__MODULE__, :_ls_inside_floating), operand)
        Expr(:block, Expr(:(=), fast, Expr(:&&, fast, test)), kept)
    end
    locations = keys(responses)
    body = _ls_refusable_regions(body, locations, root)
    _ls_reads_rows(body, locations, root; functions = false) &&
        error("internal: a loop over the rows of a kept least-squares fit is left")
    body
end

# The roots of the arrays a factored cell body sums the squared difference of,
# `(read(a) - read(b))^2`, or `nothing`.
function _ls_factored_pair(cellbody::Expr, index::Symbol, partial::Symbol, root)
    statements = Any[s for s in cellbody.args if !(s isa LineNumberNode)]
    length(statements) >= 2 || return nothing
    add, term = statements[end], statements[end-1]
    Meta.isexpr(add, :(=), 2) && add.args[1] === partial &&
        _index_run_call(add.args[2], GlobalRef(@__MODULE__, :_plate_total_add), 2) &&
        Meta.isexpr(term, :(=), 2) && add.args[2].args[3] === term.args[1] || return nothing
    reads = Dict{Symbol,Symbol}()     # a cell name => the root of the array it reads
    defs = Dict{Symbol,Any}()         # any other cell name => its value
    for s in statements[1:end-2]
        Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol || return nothing
        arg = _ls_read_arg(s.args[2], index)
        if arg !== nothing
            reads[s.args[1]] = root(arg)
        elseif s.args[2] isa Symbol && _symbol_haskey(reads, s.args[2])
            reads[s.args[1]] = reads[s.args[2]::Symbol]
        else
            defs[s.args[1]] = s.args[2]
        end
    end
    # A name the factored cell binds stands for its value.
    function value(x)
        for _ in 1:64
            x isa Symbol && haskey(defs, x) || return x
            x = defs[x]
        end
        x
    end
    t = value(term.args[2])
    base = _ls_factored_square_base(t, value)
    base === nothing && return nothing
    d = value(base)
    # `a - b`, or the same difference as two signed reads with unit
    # coefficients, `1.0 * a + -1.0 * b` (RKPPL's `Float64` port adapters,
    # `_float64_port`): each product by 1.0 or -1.0 and each `a + (-b)` is
    # exact, so the square is `(a - b)^2` bit for bit.
    terms = _ls_is_call(d, Base.:-, 2) ? ((d.args[2], 1), (d.args[3], -1)) :
            _ls_is_call(d, Base.:+, 2) ? ((d.args[2], 1), (d.args[3], 1)) : nothing
    terms === nothing && return nothing
    signed = map(terms) do (x, s)
        y, u = _ls_unit_signed(value(x), value)
        (y isa Symbol ? get(reads, y, nothing) : nothing, s * u)
    end
    (a, sa), (b, sb) = signed
    a === nothing || b === nothing || a === b || sa == sb ? nothing :
        sa > 0 ? (a, b) : (b, a)
end

function _ls_factored_square_base(t, value)
    _ls_is_call(t, Base.:^, 2) && t.args[3] == 2 && return t.args[2]
    _ls_is_call(t, Base.abs2, 1) && return t.args[2]
    _ls_is_call(t, Base.literal_pow, 3) &&
        _rw_resolve(t.args[2], @__MODULE__) === Base.:^ &&
        _spf_val_int(t.args[4]) === 2 && return t.args[3]
    (_ls_is_call(t, Base.:*, 2) || _ls_is_call(t, _native_mul, 2)) &&
        value(t.args[2]) == value(t.args[3]) && return t.args[2]
    nothing
end

# `x` with the sign of a unit coefficient: `-x`, `c * x` or `x * c` with `c`
# a literal 1 or -1 (or its negation) give `(x, ±1)`; anything else `(x, 1)`.
function _ls_unit_signed(x, value)
    _ls_is_call(x, Base.:-, 1) && return (value(x.args[2]), -1)
    if _ls_is_call(x, Base.:*, 2)
        for (c, y) in ((x.args[2], x.args[3]), (x.args[3], x.args[2]))
            u = _ls_unit_sign(c)
            u === nothing || return (value(y), u)
        end
    end
    (x, 1)
end
_ls_unit_sign(c::Real) = isone(c) ? 1 : isone(-c) ? -1 : nothing
_ls_unit_sign(c) = _ls_is_call(c, Base.:-, 1) ?
    (u = _ls_unit_sign(c.args[2]); u === nothing ? nothing : -u) : nothing

# The residual recipes without the constants that only a rewritten location
# read: statistics an unusable binding's residual does not read, and the index
# runs (index_runs.jl) of a gather a usable binding dropped. An unusable
# binding's residual is then the plan without the rewrite.
_ls_dropped_constant(r::Recipe) =
    r.op isa Union{_BoundConstant{_LSStatistics},_BoundConstant{_IndexRunData},
                   _BoundConstant{<:_LSWeightedStatistics}}
function _ls_unread_statistics(g::Graph, recipes::Vector{Recipe})
    any(_ls_dropped_constant, recipes) || return recipes
    read = Set{ValueId}()
    for r in recipes
        union!(read, _operand_ids(g, r.inputs))
    end
    filter(r -> !_ls_dropped_constant(r) || canon_id(g, only(r.outputs).id) in read, recipes)
end

include("weighted_least_squares.jl")

# A bound location is RK's own lazy vector, so the plate guards
# (`_plate_guard_argument_type`, codegen.jl) may read its row type: the `T`
# its `getindex` infers for every row. Without it a guard reads `Any`, and a
# cell whose law declares `location::Float64` runs the checked loop over every
# row instead of the collapsed residual (`_ls_rss`).
function _plate_guard_argument_type(::Type{L}, atomic::Bool = false) where {S,T,L<:_LSLocation{S,T}}
    atomic && return L
    isconcretetype(L) && _promote_op(getindex, L, Int) === T && _plate_guard_primitive(T) ? T : Any
end
