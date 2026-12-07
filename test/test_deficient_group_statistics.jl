# Bound least-squares statistics of grouped designs with deficient groups: a
# group whose column is zero or constant, or that has a single row, no longer
# refuses the statistics of every group. Values and gradients are checked
# against a 256-bit row-wise reference (the precision of decision 1gq53h7) and
# against the authored rows under ordinary Enzyme Reverse. Toy data only.
module DeficientGroupStatisticsTests
using ReactiveKernels, LinearAlgebra, Random, Test
import Enzyme
using Enzyme: Const, Active, Duplicated
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
include("type_stability_audit.jl")
using .TypeStabilityAudit: findings
const RK = ReactiveKernels
const RNG = Xoshiro(20261206)

relerr(a, ref) = Float64(abs(big(a) - ref) / abs(ref))
big256(f) = setprecision(f, BigFloat, 256)

# Index values 1:J with, in this order, a group whose column is zero on every
# row, one whose column is constant, one with a single row, and `J - 3` groups
# whose column varies. Index values J+1 and J+2 have no rows. Rows are
# shuffled, so no group is contiguous.
function deficient_design(J; per = 6, shift = 0.0)
    idx, f = Int[], Float64[]
    for g in 1:J
        rows = g == 3 ? 1 : per
        column = g == 1 ? zeros(rows) : g == 2 ? fill(0.5, rows) :
            Float64.(rand(RNG, 0:1, rows)) .+ 0.1 .* randn(RNG, rows)
        append!(idx, fill(g, rows))
        append!(f, column)
    end
    order = randperm(RNG, length(idx))
    idx, f = idx[order], f[order]
    y = 1.3 .+ 0.5 .* f .+ randn(RNG, length(idx)) .+ shift
    (; idx, f, y)
end

# Σ ((y - (alpha[idx] .+ f .* beta[idx])) ./ w)² and its gradient, 256 bits.
function grouped_reference(idx, f, y, alpha, beta, w = ones(length(y)))
    big256() do
        r = (big.(y) .- (big.(alpha[idx]) .+ big.(f) .* big.(beta[idx]))) ./ big.(w)
        da, db = zeros(BigFloat, length(alpha)), zeros(BigFloat, length(beta))
        for i in eachindex(y)
            da[idx[i]] -= 2r[i] / w[i]
            db[idx[i]] -= 2r[i] * f[i] / w[i]
        end
        (sum(abs2, r), da, db)
    end
end
rowwise(idx, f, y, alpha, beta, w = ones(length(y))) =
    sum(abs2, (y .- (alpha[idx] .+ f .* beta[idx])) ./ w)

@testset "deficient groups keep their rows, the others their factors" begin
    @testset "$(label)" for (label, shift, scaled) in (
            ("unshifted", 0.0, false), ("shifted response", 1e4, false),
            ("row scales", 0.0, true))
        J = 16
        (; idx, f, y) = deficient_design(J; shift)
        w = scaled ? 0.5 .+ rand(RNG, length(y)) : ones(length(y))
        s = RK._ls_statistics_grouped(idx, (ones(length(y)), f), y, scaled ? w : nothing)
        @test s.usable
        # Three groups have no independent columns; each is one distinct row.
        @test s.blocks == J - 3
        @test sort(s.rowgroups) == [1, 2, 3]
        @test sort(vcat(s.groups, s.rowgroups)) == collect(1:J)
        for offset in (1.0, 0.1, 0.0)
            alpha = 1.3 .+ shift .+ offset .* randn(RNG, J + 2)
            beta = 0.5 .+ offset .* randn(RNG, J + 2)
            ref, da_ref, db_ref = grouped_reference(idx, f, y, alpha, beta, w)
            v = RK._ls_rss_grouped(s, (alpha, beta))
            @test relerr(v, ref) <= max(4 * relerr(rowwise(idx, f, y, alpha, beta, w), ref), 1e-15)
            da, db = zero(alpha), zero(beta)
            Enzyme.autodiff(Enzyme.Reverse, Const(RK._ls_rss_grouped), Active, Const(s),
                Duplicated((alpha, beta), (da, db)))
            # Index values without rows have a zero gradient.
            @test iszero(da[J+1:end]) && iszero(db[J+1:end])
            # A zero column leaves its slope out of every row.
            @test iszero(db[1])
            g, g_ref = vcat(da, db), vcat(da_ref, db_ref)
            r = (y .- (alpha[idx] .+ f .* beta[idx])) ./ w
            g_row = vcat([-2sum((r ./ w)[idx .== j]) for j in 1:J+2],
                         [-2sum((r .* f ./ w)[idx .== j]) for j in 1:J+2])
            @test Float64(norm(big.(g) .- g_ref) / norm(g_ref)) <=
                max(4 * Float64(norm(big.(g_row) .- g_ref) / norm(g_ref)), 1e-14)
        end
        # A source too short for an index value raises before any read.
        @test_throws BoundsError RK._ls_rss_grouped(s, (zeros(J - 1), zeros(J + 2)))
    end

    @testset "every group deficient" begin
        idx = repeat(1:5, inner = 4)
        f = repeat([0.0, 1.0, 2.0, 0.0, 3.0], inner = 4)
        y = randn(RNG, 20)
        s = RK._ls_statistics_grouped(idx, (ones(20), f), y)
        @test s.usable && s.blocks == 0 && length(s.rowgroups) == 5
        alpha, beta = randn(RNG, 5), randn(RNG, 5)
        ref = first(grouped_reference(idx, f, y, alpha, beta))
        @test relerr(RK._ls_rss_grouped(s, (alpha, beta)), ref) <=
            max(4 * relerr(rowwise(idx, f, y, alpha, beta), ref), 1e-15)
    end

    @testset "a deficient design without equal rows keeps each row" begin
        # Three columns, the third the sum of the others in group 1 only.
        n = 40
        idx = repeat(1:4, inner = 10)
        x, z = randn(RNG, n), randn(RNG, n)
        z[idx .== 1] .= 1 .+ x[idx .== 1]
        y = randn(RNG, n)
        s = RK._ls_statistics_grouped(idx, (ones(n), x, z), y)
        @test s.usable && s.blocks == 3 && count(==(1), s.rowgroups) == 10
        a, b, c = randn(RNG, 4), randn(RNG, 4), randn(RNG, 4)
        ref = big256() do
            sum(abs2, big.(y) .- (big.(a[idx]) .+ big.(x) .* big.(b[idx]) .+ big.(z) .* big.(c[idx])))
        end
        row = sum(abs2, y .- (a[idx] .+ x .* b[idx] .+ z .* c[idx]))
        @test relerr(RK._ls_rss_grouped(s, (a, b, c)), ref) <= max(4 * relerr(row, ref), 1e-15)
    end

    @testset "a dense design is still refused when deficient" begin
        Z = randn(RNG, 60, 2)
        @test !RK._ls_statistics_dense([Z Z[:, 1]], randn(RNG, 60)).usable
    end
end

@testset "a shared scalar beside a grouped slope with zero columns" begin
    J = 16
    (; idx, f, y) = deficient_design(J)
    for scaled in (false, true)
        w = scaled ? 0.5 .+ rand(RNG, length(y)) : ones(length(y))
        s = RK._ls_statistics_mixed(idx, f, ones(length(y), 1), y, scaled ? w : nothing)
        @test s.usable
        @test s.norms[findfirst(==(1), s.groups)] == 0
        alpha, beta = 1.3 + 0.1randn(RNG), 0.5 .+ randn(RNG, J + 2)
        ref, da_ref, db_ref = grouped_reference(idx, f, y, fill(alpha, J + 2), beta, w)
        rss(b, a) = RK._ls_rss_mixed(s, b, (a,))
        v = rss(beta, alpha)
        @test relerr(v, ref) <= max(4 * relerr(rowwise(idx, f, y, fill(alpha, J + 2), beta, w), ref), 1e-15)
        db = zero(beta)
        da = Enzyme.autodiff(Enzyme.Reverse, Const(rss), Active, Duplicated(beta, db), Active(alpha))[1][2]
        @test iszero(db[1]) && iszero(db[J+1:end])
        @test db ≈ Float64.(db_ref) rtol = 1e-10
        @test da ≈ Float64(sum(da_ref)) rtol = 1e-10
    end
end

@testset "a group-level shared column beside group intercepts" begin
    # `u` is constant within each group, so `alpha[g] .+ b[1] .* u` has no
    # direction of its own for `b[1]`; `f` does.
    J = 16
    (; idx, f, y) = deficient_design(J)
    n = length(y)
    u = (2 .+ randn(RNG, J))[idx]
    for scaled in (false, true), shift in (0.0, 1e4)
        w = scaled ? 0.5 .+ rand(RNG, n) : ones(n)
        ys = y .+ shift
        s = RK._ls_statistics_mixed(idx, ones(n), [u f], ys, scaled ? w : nothing)
        @test s.usable
        # Without the group-level column the shared fit is that of `f` alone.
        alpha = 1.3 .+ shift .+ randn(RNG, J)
        b = [0.4, 0.5] .+ 0.1 .* randn(RNG, 2)
        ref, da_ref, db_ref = big256() do
            r = (big.(ys) .- (big.(alpha[idx]) .+ big(b[1]) .* big.(u) .+ big(b[2]) .* big.(f))) ./ big.(w)
            da = zeros(BigFloat, J)
            for i in 1:n
                da[idx[i]] -= 2r[i] / w[i]
            end
            (sum(abs2, r), da, [-2sum(r .* u ./ w), -2sum(r .* f ./ w)])
        end
        row = sum(abs2, (ys .- (alpha[idx] .+ b[1] .* u .+ b[2] .* f)) ./ w)
        rss(a, b) = RK._ls_rss_mixed(s, a, (b,))
        @test relerr(rss(alpha, b), ref) <= max(4 * relerr(row, ref), 1e-15)
        da, db = zero(alpha), zero(b)
        Enzyme.autodiff(Enzyme.Reverse, Const(rss), Active, Duplicated(alpha, da), Duplicated(b, db))
        g, g_ref = vcat(da, db), vcat(da_ref, db_ref)
        @test Float64(norm(big.(g) .- g_ref) / norm(g_ref)) <= 1e-10
    end
    # Every shared column group-level: no shared fit, the statistics refuse.
    @test !RK._ls_statistics_mixed(idx, ones(n), reshape(u, n, 1), y, nothing).usable
end

@testset "folded shared columns preserve exact null directions" begin
    for per in (6, 8, 10), groups in (1:4, [1, 3, 7, 9]),
            scaled in (false, true), reversed in (false, true)
        idx = repeat(collect(groups); inner = per)
        n = length(idx)
        f = repeat([-1.0, 1.0], n ÷ 2)
        u = repeat([1.0, 2.0, -1.0, 0.5]; inner = per)
        y = ones(n)
        w = scaled ? repeat([0.5, 1.0], n ÷ 2) : ones(n)
        design = reversed ? [f u] : [u f]
        s = RK._ls_statistics_mixed(idx, ones(n), design, y, scaled ? w : nothing)
        @test s.usable
        alpha = zeros(maximum(groups) + 1)
        alpha[collect(groups)] .= 1.0 .- 1e14 .* [1.0, 2.0, -1.0, 0.5]
        b = reversed ? [0.0, 1e14] : [1e14, 0.0]
        # The local and folded shared terms cancel before centring/scaling.
        @test iszero(sum(abs2, (y .- (alpha[idx] .+ 1e14 .* u)) ./ w))
        rss(a, b) = RK._ls_rss_mixed(s, a, (b,))
        @test iszero(rss(alpha, b))
        da, db = zero(alpha), zero(b)
        Enzyme.autodiff(Enzyme.Reverse, Const(rss), Active,
            Duplicated(alpha, da), Duplicated(b, db))
        @test all(iszero, da)
        @test all(iszero, db)
    end
end

# --- prepared kernels ------------------------------------------------------------

@kernel dg_slope(idx::Vector{Int}, f::Vector{Float64}, y::Vector{Float64},
                 alpha::Float64, beta::Vector{Float64}, sigma::Float64) = begin
    mu = alpha .+ beta[idx] .* f
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel dg_intercept_slope(idx::Vector{Int}, f::Vector{Float64}, y::Vector{Float64},
                           alpha::Vector{Float64}, beta::Vector{Float64}, sigma::Float64) = begin
    mu = alpha[idx] .+ f .* beta[idx]
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

# Group intercepts beside a group-level column `u` and a row-level column `f`.
@kernel dg_group_level(idx::Vector{Int}, u::Vector{Float64}, f::Vector{Float64},
                       y::Vector{Float64}, alpha::Vector{Float64}, b1::Float64, b2::Float64,
                       sigma::Float64) = begin
    mu = alpha[idx] .+ b1 .* u .+ b2 .* f
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

_code(k) = string(code_expr(k))
_shape(k) = replace(_code(k), r"#\d+" => "#")
_collapsed(k) = occursin("_ls_rss", _code(k))
function _value_gradient(k, args...)
    shadows = map(a -> a isa AbstractArray ? zero(a) : nothing, args)
    annotated = map((a, s) -> s === nothing ? Active(a) : Duplicated(copy(a), s), args, shadows)
    result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Const(k), Active, annotated...)
    grads = map((a, s, g) -> s === nothing ? g : s, args, shadows, result[1])
    (result[2], grads)
end
_agree(a, b; rtol) = all(isapprox.(a, b; rtol, atol = rtol * maximum(abs, b; init = 0.0)))
_fits(k) = [v for v in k.constants if v isa Union{RK._LSStatistics,RK._LSMixedStatistics}]

@testset "prepared programs of deficient designs read their statistics" begin
    J = 16
    for (model, live) in ((dg_slope, (J, d) -> (1.2, 0.5 .+ randn(RNG, J + 2))),
                          (dg_intercept_slope, (J, d) -> (1.3 .+ randn(RNG, J + 2), 0.5 .+ randn(RNG, J + 2))))
        kernels = Any[]
        for per in (6, 60)
            data = deficient_design(J; per)
            k = prepare(model; bound = data)
            literal = prepare(model; bound = data, bound_statistics = false)
            push!(kernels, k)
            @test _collapsed(k)
            @test all(s -> s.usable, _fits(k))
            @test !isempty(_fits(k))
            args = live(J, data)
            @test isempty(findings(k, map(typeof, (args..., 0.7))))
            for sigma in (0.7, 3.0)
                v, g = _value_gradient(k, args..., sigma)
                vl, gl = _value_gradient(literal, args..., sigma)
                @test v ≈ vl rtol = 1e-12
                for (a, b) in zip(g, gl)
                    @test _agree(a, b; rtol = 1e-10)
                end
                # Index values without rows, and a slope on a zero column.
                @test iszero(g[2][J+1:end]) && iszero(g[2][1])
            end
            @test_throws BoundsError k(args[1:end-1]..., args[end][1:J-1], 0.7)
        end
        # The same program for every binding: the data size and the groups'
        # ranks are decided at binding.
        @test allequal(typeof.(kernels))
        @test allequal(_shape.(kernels))
    end
end

@testset "a prepared program with a group-level column reads its statistics" begin
    J = 16
    kernels = Any[]
    for per in (6, 60)
        data = deficient_design(J; per)
        u = (2 .+ randn(RNG, J))[data.idx]
        bound = (; data.idx, u, data.f, data.y)
        k = prepare(dg_group_level; bound)
        literal = prepare(dg_group_level; bound, bound_statistics = false)
        push!(kernels, k)
        @test _collapsed(k)
        @test !isempty(_fits(k)) && all(s -> s.usable, _fits(k))
        args = (1.3 .+ randn(RNG, J), 0.4, 0.5)
        for sigma in (0.7, 3.0)
            v, g = _value_gradient(k, args..., sigma)
            vl, gl = _value_gradient(literal, args..., sigma)
            @test v ≈ vl rtol = 1e-12
            for (a, b) in zip(g, gl)
                @test _agree(a, b; rtol = 1e-10)
            end
        end
        @test_throws BoundsError k(args[1][1:J-1], args[2:end]..., 0.7)
    end
    @test allequal(typeof.(kernels))
    @test allequal(_shape.(kernels))
end

@testset "an empty binding" begin
    data = (; idx = Int[], f = Float64[], y = Float64[])
    k = prepare(dg_intercept_slope; bound = data)
    literal = prepare(dg_intercept_slope; bound = data, bound_statistics = false)
    @test k(zeros(3), zeros(3), 0.7) == literal(zeros(3), zeros(3), 0.7) == 0
    v, g = _value_gradient(k, zeros(3), zeros(3), 0.7)
    @test v == 0 && all(iszero, g[1]) && all(iszero, g[2])
end

end
