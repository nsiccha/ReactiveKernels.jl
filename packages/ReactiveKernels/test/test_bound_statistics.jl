# Bound-data least-squares statistics (snag bound-data-suffi-7c8369bd, decision
# 1gq53h7): the collapsed residual sum of squares against a 256-bit row-wise
# reference, on toy data only.
module BoundStatisticsTests
using ReactiveKernels, LinearAlgebra, Random, Test
import ReactiveKernelsJS
import Enzyme
using Enzyme: Const, Active, Duplicated
using DifferentiationInterface: AutoEnzyme
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal, student_t
include("type_stability_audit.jl")
using .TypeStabilityAudit: findings, ad_call_findings
const RK = ReactiveKernels

relerr(a, ref) = Float64(abs(big(a) - ref) / abs(ref))
rss_ref(A, y, t) = setprecision(BigFloat, 256) do
    sum((big.(y) .- big.(A) * big.(t)) .^ 2)
end
rowwise(A, y, t) = sum(abs2, y .- A * t)

@testset "stable partitions of bound coordinates" begin
    for keys in (([typemax(UInt128), 0, typemax(UInt128)],),
                 (big(2)^150 .+ [3, 0, 3],),
                 (Int32[2, 1, 2, 1, 2], Int8[1, 2, 1, 1, 2]))
        RK._with_row_groups() do
            p = RK._bound_row_groups(keys)
            @test p === RK._bound_row_groups(keys)
            tuples = collect(zip(keys...))
            @test tuples[p.lanes] == unique(tuples)
            for (j, row) in enumerate(p.lanes)
                @test RK._group_rows(p, j) == findall(isequal(tuples[row]), tuples)
            end
        end
    end
end

@testset "bound-data least-squares statistics" begin
    rng = Xoshiro(20261112)

    @testset "one block over every row: $(label)" for (label, N, K, shift) in (
            ("unshifted", 400, 3, 0.0), ("shifted response", 400, 3, 1e4))
        # An uncentred covariate: an ill-conditioned design, as a raw height is.
        X = [ones(N) randn(rng, N, K - 1) .+ 60]
        y = X * randn(rng, K) .+ 0.8 .* randn(rng, N) .+ shift
        s = RK._ls_statistics_dense(X, y)
        @test s.usable && s.blocks == 1 && s.k == K && s.rows == N
        fit = X \ y
        sd = 0.8 .* sqrt.(diag(inv(X' * X)))
        for offset in (1.0, 0.1, 0.0)
            t = fit .+ offset .* sd .* randn(rng, K)
            ref = rss_ref(X, y, t)
            v = RK._ls_rss_dense(s, (t,))
            # At least as accurate as the row-wise sum, within a small factor.
            @test relerr(v, ref) <= max(4 * relerr(rowwise(X, y, t), ref), 1e-15)
            # Live scalars come first: the intercept read as a scalar.
            @test RK._ls_rss_dense(s, (t[1], t[2:end])) == v
        end
    end

    @testset "a rank-deficient design keeps its rows" begin
        N = 60
        Z = randn(rng, N, 2)
        A = [Z Z[:, 1]]
        y = randn(rng, N) .+ 3
        s = RK._ls_statistics_dense(A, y)
        @test !s.usable
        @test isnan(RK._ls_rss_dense(s, (randn(rng, 3),)))
    end

    @testset "one block per index value: $(label)" for (label, shift) in (
            ("unshifted", 0.0), ("shifted response", 1e4))
        J, N = 30, 600
        g = rand(rng, 1:J, N)          # unsorted, not contiguous
        f = Float64.(rand(rng, 0:1, N)) .+ 0.1 .* randn(rng, N)
        y = randn(rng, N) .+ 1.3 .+ 0.5 .* f .+ shift
        alpha = randn(rng, J + 2) .+ 1.3 .+ shift
        beta = randn(rng, J + 2)
        s = RK._ls_statistics_grouped(g, (ones(N), f), y)
        @test s.usable && s.groups == sort(unique(g)) && s.blocks == length(unique(g))
        A = zeros(N, 2 * (J + 2))
        for i in 1:N
            A[i, g[i]] = 1.0
            A[i, J + 2 + g[i]] = f[i]
        end
        t = vcat(alpha, beta)
        ref = rss_ref(A, y, t)
        v = RK._ls_rss_grouped(s, (alpha, beta))
        @test relerr(v, ref) <= max(4 * relerr(rowwise(A, y, t), ref), 1e-15)
        # A gathered source too short for an index value raises, as the gather does.
        @test_throws BoundsError RK._ls_rss_grouped(s, (alpha[1:J-1], beta))
    end

    @testset "unusable bindings return NaN" begin
        s = RK._ls_statistics_dense([1.0 2.0; 3.0 Inf; 1.0 1.0; 2.0 2.0; 5.0 1.0], ones(5))
        @test !s.usable && isnan(RK._ls_rss_dense(s, ([1.0, 2.0],)))
        # Fewer rows than the statistics would cost: kept as rows.
        s = RK._ls_statistics_grouped(collect(1:10), (ones(10),), randn(rng, 10))
        @test !s.usable && isnan(RK._ls_rss_grouped(s, (zeros(10),)))
        s = RK._ls_statistics_dense(randn(rng, 3, 2), randn(rng, 3))
        @test !s.usable
    end

    @testset "ordinary Enzyme Reverse differentiates the collapsed sum" begin
        N, K = 300, 3
        X = [ones(N) randn(rng, N, K - 1) .+ 60]
        y = X * randn(rng, K) .+ 0.8 .* randn(rng, N) .+ 100
        s = RK._ls_statistics_dense(X, y)
        t = (X \ y) .+ 0.01 .* randn(rng, K)
        ref = setprecision(BigFloat, 256) do
            -2 .* (big.(X)' * (big.(y) .- big.(X) * big.(t)))
        end
        dv = zeros(K - 1)
        rss(a, v) = RK._ls_rss_dense(s, (a, v))
        da = Enzyme.autodiff(Enzyme.Reverse, Const(rss), Active,
            Active(t[1]), Duplicated(t[2:end], dv))[1][1]
        g = vcat(da, dv)
        @test Float64(norm(big.(g) .- ref) / norm(ref)) <=
            max(4 * Float64(norm(big.(-2 .* (X' * (y .- X * t))) .- ref) / norm(ref)), 1e-14)

        J, n = 12, 240
        idx = rand(rng, 1:J, n)
        f = randn(rng, n)
        yy = randn(rng, n) .+ 2
        sg = RK._ls_statistics_grouped(idx, (ones(n), f), yy)
        alpha, beta = randn(rng, J), randn(rng, J)
        dalpha, dbeta = zeros(J), zeros(J)
        Enzyme.autodiff(Enzyme.Reverse, Const(RK._ls_rss_grouped), Active, Const(sg),
            Duplicated((alpha, beta), (dalpha, dbeta)))
        r = yy .- (alpha[idx] .+ f .* beta[idx])
        @test dalpha ≈ [-2 * sum(r[idx .== j]) for j in 1:J] rtol = 1e-12
        @test dbeta ≈ [-2 * sum((r .* f)[idx .== j]) for j in 1:J] rtol = 1e-12
    end

    @testset "parameter counts are checked" begin
        X = randn(rng, 20, 2)
        s = RK._ls_statistics_dense(X, randn(rng, 20))
        @test_throws DimensionMismatch RK._ls_rss_dense(s, (zeros(3),))
        @test_throws DimensionMismatch RK._ls_statistics_dense(X, zeros(19))
    end
end

# --- the rewrite in a bound preparation ------------------------------------------

@kernel ls_dense(X::Matrix{Float64}, y::Vector{Float64}, beta::Vector{Float64},
                 sigma::Float64) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
# A live intercept and a bound offset beside the product.
@kernel ls_intercept(X::Matrix{Float64}, offset::Vector{Float64}, y::Vector{Float64},
                     alpha::Float64, beta::Vector{Float64}, sigma::Float64) = begin
    mu = alpha .+ X * beta .+ offset
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
# Varying intercepts and slopes gathered through one bound index.
@kernel ls_gathered(idx::Vector{Int}, f::Vector{Float64}, y::Vector{Float64},
                    alpha::Vector{Float64}, beta::Vector{Float64}, sigma::Float64) = begin
    mu = alpha[idx] .+ f .* beta[idx]
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel ls_keyed(idx, y::Vector{Float64}, a::Vector{Float64}) = begin
    mu = ReactiveKernels._readonly_gather(a, idx)
    terms = plate(y, mu) do yi, mi
        normal(mi, 1.0).logpdf(yi)
    end
    total::Float64 = sum(terms)
    return total
end
# The live vector is computed for the location alone: its producer stays.
@kernel ls_derived(X::Matrix{Float64}, y::Vector{Float64}, theta::Vector{Float64}) = begin
    beta = theta[1:3]
    sigma = exp(theta[4])
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
# Ports without declared types.
@kernel ls_untyped(X, y, beta, sigma) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total = sum(lp)
    return total
end
# Not a squared residual: the plate keeps its location.
@kernel ls_student(X::Matrix{Float64}, y::Vector{Float64}, beta::Vector{Float64},
                   sigma::Float64) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        student_t(4.0, mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

_code(k) = string(code_expr(k))
# The program up to its gensym numbering.
_shape(k) = replace(_code(k), r"#\d+" => "#")
_collapsed(k) = occursin("_ls_rss", _code(k))
_reads_usable(x) = false
_reads_usable(x::QuoteNode) = x.value === :usable
_reads_usable(x::Expr) = any(_reads_usable, x.args)
function _statistics_arms(ex)
    ex isa Expr || return Tuple{Any,Any}[]
    # A statistics arm that can leave for the row arm in a call: its steps, and the rows
    # in front of what follows them (`_ls_refusable`).
    if RK._is_ls_region_block(ex)
        _, rows, rest = last(ex.args).args
        return [(Expr(:block, ex.args[2:end-1]..., rest), rows)]
    end
    Meta.isexpr(ex, :if, 3) && _reads_usable(ex.args[1]) &&
        return [(ex.args[2], ex.args[3])]
    reduce(vcat, (_statistics_arms(a) for a in ex.args); init = Tuple{Any,Any}[])
end
function _loops(ex)
    ex isa Expr || return 0
    (ex.head === :while) + sum(_loops, ex.args; init = 0)
end
# The density and its ordinary reverse gradient in every live argument.
function _value_gradient(k, args...)
    shadows = map(a -> a isa AbstractArray ? zero(a) : nothing, args)
    annotated = map((a, s) -> s === nothing ? Active(a) : Duplicated(copy(a), s), args, shadows)
    result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Const(k), Active, annotated...)
    actives = result[1]
    grads = map((a, s, g) -> s === nothing ? g : s, args, shadows, actives)
    (result[2], grads)
end
_agree(a, b; rtol) = all(isapprox.(a, b; rtol, atol = rtol * maximum(abs, b; init = 0.0)))

const RNG = Xoshiro(20261113)
dense_data(n, k; shift = 0.0) = (X = [ones(n) randn(RNG, n, k - 1) .+ 2],
                                 y = randn(RNG, n) .+ shift)

@testset "dense locations read frozen statistics" begin
    n = 200
    (; X, y) = dense_data(n, 3; shift = 50.0)
    offset = 0.1 .* randn(RNG, n)
    beta = X \ y .+ 0.05 .* randn(RNG, 3)
    for (kernel, bound, live) in (
            (ls_dense, (; X, y), (beta,)),
            (ls_intercept, (; X, offset, y), (0.3, beta)))
        k = prepare(kernel; bound)
        literal = prepare(kernel; bound, bound_statistics = false)
        @test _collapsed(k)
        @test !_collapsed(literal)
        # Eligibility is a runtime choice. Only its selected statistics arm
        # computes the collapsed sum; the other retains authored row work.
        arms = _statistics_arms(code_expr(k))
        @test length(arms) == 1
        @test occursin("_ls_rss", string(only(arms)[1]))
        @test !occursin("_ls_rss", string(only(arms)[2]))
        # Rows are added up in the other arm only, as they are written.
        @test !occursin("simd_index", string(only(arms)[1]))
        @test occursin("simd_index", string(only(arms)[2]))
        for sigma in (0.7, 3.0, 1e-3)
            v, g = _value_gradient(k, live..., sigma)
            vl, gl = _value_gradient(literal, live..., sigma)
            @test v ≈ vl rtol = 1e-12
            for (a, b) in zip(g, gl)
                @test _agree(a, b; rtol = 1e-10)
            end
        end
        # Where the factored total is not kept, the rows as written decide.
        for sigma in (0.0, 1e-160, Inf)
            v, vl = k(live..., sigma), literal(live..., sigma)
            @test isequal(v, vl) || isapprox(v, vl; rtol = 1e-12)
        end
    end
end

@testset "ports without declared types" begin
    (; X, y) = dense_data(60, 2)
    k = prepare(ls_untyped; bound = (; X, y))
    literal = prepare(ls_untyped; bound = (; X, y), bound_statistics = false)
    @test _collapsed(k)
    @test k([0.1, 0.2], 0.8) ≈ literal([0.1, 0.2], 0.8) rtol = 1e-12
end

@testset "a live vector computed for the location alone" begin
    (; X, y) = dense_data(80, 3)
    theta = [X \ y; -0.2]
    k = prepare(ls_derived; bound = (; X, y))
    literal = prepare(ls_derived; bound = (; X, y), bound_statistics = false)
    @test _collapsed(k)
    v, g = _value_gradient(k, theta)
    vl, gl = _value_gradient(literal, theta)
    @test v ≈ vl rtol = 1e-12
    @test _agree(g[1], gl[1]; rtol = 1e-10)
end

@testset "gathered locations: one block per index value" begin
    J, n = 12, 300
    idx = rand(RNG, 1:J, n)
    f = Float64.(rand(RNG, 0:1, n)) .+ 0.1 .* randn(RNG, n)
    y = randn(RNG, n) .+ 1.3
    alpha, beta = randn(RNG, J) .+ 1.3, randn(RNG, J)
    k = prepare(ls_gathered; bound = (; idx, f, y))
    literal = prepare(ls_gathered; bound = (; idx, f, y), bound_statistics = false)
    @test _collapsed(k)
    # The optimized arm does not gather or group authored rows. Their source
    # remains in the lazy fallback for bindings where statistics cannot apply.
    arms = _statistics_arms(code_expr(k))
    @test length(arms) == 1
    fast = string(only(arms)[1])
    @test !occursin("_readonly_gather", fast) && !occursin("index_runs", fast)
    for sigma in (0.5, 2.0)
        v, g = _value_gradient(k, alpha, beta, sigma)
        vl, gl = _value_gradient(literal, alpha, beta, sigma)
        @test v ≈ vl rtol = 1e-12
        for (a, b) in zip(g, gl)
            @test _agree(a, b; rtol = 1e-10)
        end
    end
    # A source too short for an index value raises, as the gather does.
    @test_throws BoundsError k(alpha[1:J-1], beta, 0.5)
end

@testset "rank-deficient gathered blocks keep their own rows" begin
    cache = PreparationCache()
    kernels = []
    # Include a full-rank control, a constant column, and a singleton group.
    for kind in (:independent, :constant, :singleton)
        idx = repeat(collect(1:3), 40)
        f = collect(range(-1.0, 1.0; length = length(idx)))
        kind === :constant && (f[idx .== 3] .= 0.0)
        kind === :singleton && (idx[1] = 4)
        y = 1.3 .+ 0.5 .* f
        alpha, beta = fill(1.1, 4), fill(0.4, 4)
        original = deepcopy((idx, f, y))
        k = prepare!(cache, ls_gathered; bound = (; idx, f, y))
        push!(kernels, k)
        s = only(filter(x -> x isa RK._LSStatistics, k.constants))
        # The deficient group is one kept row; the others keep their factors.
        @test s.usable
        @test s.rowgroups == (kind === :independent ? Int[] : kind === :constant ? [3] : [4])
        @test s.groups == (kind === :singleton ? [1, 2, 3] : kind === :constant ? [1, 2] : [1, 2, 3])
        literal = prepare(ls_gathered; bound = (; idx, f, y), bound_statistics = false)
        v, g = _value_gradient(k, alpha, beta, 0.7)
        vl, gl = _value_gradient(literal, alpha, beta, 0.7)
        @test v ≈ vl rtol = 1e-12
        for (a, b) in zip(g, gl)
            @test a ≈ b rtol = 1e-12 atol = 1e-12
        end
        @test (idx, f, y) == original
        @test_throws BoundsError k(alpha[1:2], beta, 0.7)
    end
    @test allequal(typeof.(kernels))
    @test allequal(_shape.(kernels))
end

@testset "with_bound_statistics scopes the setting" begin
    (; X, y) = dense_data(60, 2)
    @test !_collapsed(with_bound_statistics(() -> prepare(ls_dense; bound = (; X, y)), false))
    @test _collapsed(with_bound_statistics(() -> prepare(ls_dense; bound = (; X, y))))
    # A keyword inside the scope decides for its own preparation.
    @test _collapsed(with_bound_statistics(false) do
        prepare(ls_dense; bound = (; X, y), bound_statistics = true)
    end)
end

@testset "rebinding recomputes the statistics" begin
    cache = PreparationCache()
    for shift in (0.0, 10.0)
        (; X, y) = dense_data(150, 3; shift)
        beta = X \ y
        k = prepare!(cache, ls_dense; bound = (; X, y))
        literal = prepare(ls_dense; bound = (; X, y), bound_statistics = false)
        @test _collapsed(k)
        @test k(beta, 0.9) ≈ literal(beta, 0.9) rtol = 1e-12
    end
end

@testset "grouped statistics use the binding's current coordinates" begin
    cache = PreparationCache()
    a = [0.8, -0.5, 0.3]
    index = Int32[1, 2]
    cols = (ones(2), ones(2))
    args = (index, cols, ones(2), ones(2))
    @test isempty(findings(RK._ls_statistics_grouped, map(typeof, args); recurse = _ -> false))
    partition = RK._bound_row_groups((index,))
    for order in (Base.OneTo(2), [2, 1])
        args = (partition, index, order, order, cols, ones(2), ones(2), false)
        @test hasmethod(RK._ls_bind_grouped_blocks, map(typeof, args))
        @test isempty(findings(RK._ls_bind_grouped_blocks, map(typeof, args); recurse = _ -> false))
    end
    for idx in (repeat(Int32[1, 3], 8), fill(UInt8(2), 12), 1:3, 1:0,
                -3:-1, fill(big(typemax(Int)) + 100, 12))
        y = cos.(eachindex(idx))
        k = prepare!(cache, ls_keyed; bound = (; idx, y))
        s = only(filter(x -> x isa RK._LSStatistics, k.constants))
        if all(i -> typemin(Int) <= i <= typemax(Int), idx)
            # The established machine-Int binding is the statistics reference.
            ref = RK._ls_statistics_grouped(Int.(idx), (ones(length(y)),), y)
            @test all(name -> name === :reach || isequal(getfield(s, name), getfield(ref, name)),
                      fieldnames(typeof(s)))
            # Binding adds the proof that a fit meets every row: with no rows it does.
            @test ref.reach == Inf && s.reach == (isempty(idx) ? 0.0 : Inf)
        else
            @test !s.usable # the statistic cannot represent this level
        end
        if all(i -> 1 <= i <= length(a), idx)
            grad = zero(a)
            for (i, z) in zip(idx, y)
                grad[i] += z - a[i]
            end
            v, (g,) = _value_gradient(k, a)
            @test v ≈ sum(z -> -0.5 * (log(2π) + z^2), y .- a[idx]; init = 0.0)
            @test g ≈ grad
        else
            @test_throws BoundsError k(a)
        end
    end

    idx = repeat(Int32[1, 3], inner = 8)
    y = sin.(eachindex(idx))
    before = prepare!(cache, ls_keyed; bound = (; idx, y))
    v1, (g1,) = _value_gradient(before, a)
    perm = vec(permutedims(reshape(1:length(idx), 8, 2)))
    idx .= idx[perm]
    y .= y[perm]
    after = prepare!(cache, ls_keyed; bound = (; idx, y))
    v2, (g2,) = _value_gradient(after, a)
    @test after.f === before.f
    @test v2 ≈ v1
    @test g2 ≈ g1
end

@testset "an unusable binding selects authored arithmetic at runtime" begin
    template = prepare(ls_dense; bound = dense_data(20, 3))
    # Fewer rows than the statistics would cost, and data that are not finite.
    for (X, y) in ((randn(RNG, 4, 3), randn(RNG, 4)),
                   ([ones(20) [NaN; randn(RNG, 19)]], randn(RNG, 20)))
        k = prepare(ls_dense; bound = (; X, y))
        literal = prepare(ls_dense; bound = (; X, y), bound_statistics = false)
        @test _collapsed(k)
        @test typeof(k) === typeof(template)
        @test _shape(k) == _shape(template)
        beta = zeros(size(X, 2))
        @test isequal(k(beta, 0.8), literal(beta, 0.8))
    end
end

@testset "other laws keep their location" begin
    (; X, y) = dense_data(100, 3)
    k = prepare(ls_student; bound = (; X, y))
    @test !_collapsed(k)
    @test _shape(k) == _shape(prepare(ls_student; bound = (; X, y), bound_statistics = false))
end

@testset "data length does not grow the program" begin
    sizes = map((20, 2000)) do n
        (; X, y) = dense_data(n, 3)
        k = prepare(ls_dense; bound = (; X, y))
        @test _collapsed(k)
        _loops(k.ast)
    end
    @test sizes[1] == sizes[2]
end

@testset "concrete program and ordinary reverse" begin
    (; X, y) = dense_data(100, 3)
    k = prepare(ls_dense; bound = (; X, y))
    @test isempty(findings(k, (Vector{Float64}, Float64)))
    beta = zeros(3)
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), beta, 0.7;
        active = (:beta, :sigma), native_forward_batch = false)
    @test isempty(ad_call_findings(ad, beta, 0.7))
end

@kernel ls_weighted(x::Vector{Float64}, w::Vector{Float64}, y::Vector{Float64},
                    a::Float64, b::Float64, sigma::Float64) = begin
    mu = muladd.(b, x, a)
    scales = sigma .* w
    lp = plate(y, mu, scales) do yi, mi, si
        cell::Float64 = si > 0 ? normal(mi, si).logpdf(yi) : -Inf
        cell
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_precision(x::Vector{Float64}, w::Vector{Float64}, y::Vector{Float64},
                     a::Float64, b::Float64, sigma::Float64) = begin
    mu = plate(a, b, x) do a, b, x
        a + *(b, x, x)
    end
    scales = plate(sigma, w) do s, n
        s / sqrt(n)
    end
    lp = plate(y, mu, scales) do yi, mi, si
        1.25 + 0.75 * ((yi - mi) / si)^2 - 2.0 * log(si)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_bounded_scale(w::Vector{Float64}, y::Vector{Float64}, a::Float64, sigma::Float64) = begin
    scales = sigma .* w
    lp = plate(y, a, scales) do yi, mi, si
        si > 1.0 ? -((yi - mi) / si)^2 : 0.0
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_interleaved(w::Vector{Float64}, y::Vector{Float64}, v::Vector{Float64},
                       z::Vector{Float64}, a::Float64, b::Float64, sigma::Float64) = begin
    scales = w .* sigma
    first_cells = plate(y, a, scales) do yy, m, s
        s > 0 ? -log(s) - 0.5 * ((yy-m)/s)^2 : -Inf
    end
    other = v .* sigma
    first_sum = sum(first_cells)
    second_cells = plate(z, b, other) do yy, m, s
        s > 0 ? -log(s) - 0.5 * ((yy-m)/s)^2 : -Inf
    end
    second_sum = sum(second_cells)
    total = first_sum + second_sum
    return total
end

# The fits of scale-guarded plates a binding chose to run from its statistics.
_weighted_fits(k) = [s for s in k.constants if s isa RK._LSWeightedStatistics]

@testset "interleaved weighted sums own their reductions" begin
    y = sin.(1:48)
    z = cos.(1:48)
    weights = 2 .+ y
    for (w, v) in ((weights, reverse(weights)), ([0.0; weights[2:end]], weights),
                   (weights, [0.0; weights[2:end]]))
        bound = (; w, y, v, z)
        k = prepare(ls_interleaved; bound)
        literal = prepare(ls_interleaved; bound, bound_statistics = false)
        # Each sum decides alone. A fit the guard could never accept is not
        # bound: that sum is the authored plate, outside any region.
        fits = _weighted_fits(k)
        @test all(s -> s.fit.usable, fits)
        @test length(fits) == count((all(>(0), w), all(>(0), v)))
        @test count(r -> r.op isa RK._LSRegion, k.plan.recipes) == length(fits)
        actual, gradient = _value_gradient(k, 0.1, -0.3, 0.8)
        expected, reference = _value_gradient(literal, 0.1, -0.3, 0.8)
        @test actual ≈ expected
        @test collect(gradient) ≈ collect(reference)
    end
end

@testset "separable row scales bind a weighted design" begin
    for (model, precision) in ((ls_weighted, false), (ls_precision, true))
        kernels = Any[]
        for n in (0, 1, 40, 400)
            x = randn(RNG, n)
            y = randn(RNG, n)
            w = [isodd(i) ? 0.75 : 1.5 for i in 1:n]
            k = prepare(model; bound = (; x, w, y))
            # A binding whose rows cost less than the statistics, or whose fit
            # is unusable, is the plan without the rewrite.
            fits = _weighted_fits(k)
            @test length(fits) == (n >= 40)
            if n >= 40
                @test only(fits).fit.usable
                push!(kernels, k)
            else
                literal = prepare(model; bound = (; x, w, y), bound_statistics = false)
                @test _shape(k) == _shape(literal)
            end
            a, b = 0.2, -0.5
            if n == 40
                @test isempty(findings(k, (Float64, Float64, Float64)))
                ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), a, b, 1.1;
                    active = (:a, :b, :sigma), native_forward_batch = false)
                @test isempty(ad_call_findings(ad, a, b, 1.1))
            end
            for sigma in (1e-6, 1.1, 500.0)
                value, gradient = _value_gradient(k, a, b, sigma)
                ref, da, db, ds = 0.0, 0.0, 0.0, 0.0
                for i in eachindex(x)
                    feature = precision ? x[i]^2 : x[i]
                    s = precision ? sigma/sqrt(w[i]) : sigma*w[i]
                    residual = y[i] - (a + b*feature)
                    c, l, q = precision ? (1.25, -2.0, 0.75) : (-log(2pi)/2, -1.0, -0.5)
                    ref += c + l*log(s) + q*(residual/s)^2
                    slope = -2q*residual/s^2
                    da += slope
                    db += slope*feature
                    ds += (l - 2q*(residual/s)^2)/sigma
                end
                @test value ≈ ref rtol=1e-12
                @test collect(gradient) ≈ [da, db, ds] rtol=1e-12
            end
        end
        @test allequal(typeof.(kernels))
        @test allequal(_shape.(kernels))
    end
    x = randn(RNG, 35)
    y = randn(RNG, 35)
    for w in (fill(0.7,35), [0.0; ones(34)], [-1.0; ones(34)], [Inf; ones(34)])
        k = prepare(ls_weighted; bound=(; x,w,y))
        original = prepare(ls_weighted; bound=(; x,w,y), bound_statistics=false)
        for s in (-1.0, 0.0, 1e-160, 0.8, Inf)
            v, ref = k(0.1, 0.3, s), original(0.1, 0.3, s)
            @test isequal(v,ref) || isapprox(v,ref)
        end
    end
    # This guard changes truth within the positive-scale domain. The plate
    # must still test it on each row, in both the primal and reverse.
    w = [isodd(i) ? 0.5 : 2.0 for i in eachindex(y)]
    bounded = prepare(ls_bounded_scale; bound = (; w, y))
    @test !any(s -> s isa RK._LSWeightedStatistics, bounded.constants)
    value, gradient = _value_gradient(bounded, 0.2, 1.0)
    active = findall(>(1), w)
    residual = y[active] .- 0.2
    @test value ≈ -sum(abs2, residual ./ w[active])
    @test collect(gradient) ≈ [2sum(residual ./ w[active].^2), -2value]

    cache = PreparationCache()
    bindings = ((; x, w, y), (; x, w = [0.0; w[2:end]], y), (; x = 2x, w, y = -y))
    rebound = map(data -> prepare!(cache, ls_weighted; bound = data), bindings)
    # Bindings that choose alike share one compiled program. The binding with
    # a zero scale has no usable fit and runs the authored plate.
    @test map(k -> length(_weighted_fits(k)), rebound) == (1, 0, 1)
    @test typeof(rebound[1]) === typeof(rebound[3]) && _shape(rebound[1]) == _shape(rebound[3])
    @test rebound[1].f === rebound[3].f
    @test _shape(rebound[2]) ==
        _shape(prepare(ls_weighted; bound = bindings[2], bound_statistics = false))
    for (k, data) in zip(rebound, bindings)
        literal = prepare(ls_weighted; bound = data, bound_statistics = false)
        value, grad = _value_gradient(k, 0.2, -0.3, 0.8)
        ref, dref = _value_gradient(literal, 0.2, -0.3, 0.8)
        @test value ≈ ref
        @test collect(grad) ≈ collect(dref)
    end
end

# One and four vectors gathered through one bound index, beside `ls_gathered`.
@kernel ls_gathered_one(idx::Vector{Int}, y::Vector{Float64}, alpha::Vector{Float64},
                        sigma::Float64) = begin
    mu = alpha[idx]
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel ls_gathered_four(idx::Vector{Int}, f::Vector{Float64}, g::Vector{Float64}, h::Vector{Float64},
                         y::Vector{Float64}, alpha::Vector{Float64}, beta::Vector{Float64},
                         gamma::Vector{Float64}, delta::Vector{Float64}, sigma::Float64) = begin
    mu = alpha[idx] .+ f .* beta[idx] .+ g .* gamma[idx] .+ h .* delta[idx]
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@testset "gathered blocks run from the admission minimum" begin
    # Coefficients that are bound columns: two rows per coefficient and index
    # value admit the blocks, whatever the count of coefficients. The binding
    # decides; the program is the same either way.
    levels = 30
    shapes = (
        (ls_gathered_one, 0, ((1, false), (2, true), (3, true), (40, true))),
        (ls_gathered, 1, ((2, false), (4, true), (5, true), (200, true))),
        (ls_gathered_four, 3, ((4, false), (8, true), (32, true), (64, true))),
    )
    for (kernel, columns, cases) in shapes
        kernels = Any[]
        for (per, usable) in cases
            n = levels * per
            idx = repeat(1:levels; inner = per)
            data = ntuple(_ -> randn(RNG, n), columns)
            y = randn(RNG, n)
            bound = columns == 0 ? (; idx, y) : columns == 1 ? (; idx, f = data[1], y) :
                (; idx, f = data[1], g = data[2], h = data[3], y)
            k = prepare(kernel; bound)
            literal = prepare(kernel; bound, bound_statistics = false)
            push!(kernels, k)
            @test only(v for v in k.constants if v isa RK._LSStatistics).usable == usable
            live = ntuple(_ -> randn(RNG, levels), columns + 1)
            value, gradient = _value_gradient(k, live..., 0.9)
            expected, reference = _value_gradient(literal, live..., 0.9)
            @test value ≈ expected rtol = 1e-12
            for i in eachindex(gradient)
                @test gradient[i] ≈ reference[i] rtol = 1e-10
            end
        end
        @test allequal(typeof.(kernels))
        @test allequal(_shape.(kernels))
    end
end

@kernel ls_columns(x::Vector{Float64}, y::Vector{Float64}, a::Float64, b::Float64,
                   sigma::Float64) = begin
    # A plate of its own, so the location is composed into the cell and the
    # cell reads the bound columns, as a PPL's broadcast location does.
    mu = plate(a, b, x) do a, b, x
        a + b * x
    end
    lp = plate(y, mu, sigma) do yi, mi, si
        normal(mi, si).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

# The Normal log density of `y` at `a .+ b .* x`, scale `sigma .* w`, and its
# gradient in `(a, b, sigma)`, row by row.
function _columns_reference(x, y, a, b, sigma; w = ones(length(y)))
    value, da, db, ds = 0.0, 0.0, 0.0, 0.0
    for i in eachindex(y)
        s = sigma * w[i]
        r = y[i] - (a + b * x[i])
        value += -log(2pi) / 2 - log(s) - (r / s)^2 / 2
        da += r / s^2
        db += r * x[i] / s^2
        ds += ((r / s)^2 - 1) / sigma
    end
    value, [da, db, ds]
end

@testset "a binding runs the arm that costs less" begin
    region(k) = count(r -> r.op isa RK._LSRegion, k.plan.recipes)
    multiplicities(k) = [length(c) for c in k.constants if c isa Vector{Int}]
    a, b, sigma = 0.3, -0.7, 0.9
    check(k, x, y; w = ones(length(y))) = begin
        value, gradient = _value_gradient(k, a, b, sigma)
        reference, expected = _columns_reference(x, y, a, b, sigma; w)
        @test value ≈ reference rtol = 1e-12
        @test collect(gradient) ≈ expected rtol = 1e-11
    end
    # Rows that differ: a few cost less than the statistics, many cost more.
    for (n, statistics) in ((8, false), (40, false), (400, true), (4000, true))
        x, y = randn(RNG, n), randn(RNG, n)
        k = prepare(ls_columns; bound = (; x, y))
        literal = prepare(ls_columns; bound = (; x, y), bound_statistics = false)
        @test length(_weighted_fits(k)) == statistics
        @test region(k) == statistics
        # Without the statistics the plan is the one without the rewrite.
        statistics || @test _shape(k) == _shape(literal)
        check(k, x, y)
    end
    # Rows that repeat: a plate without statistics visits one row per distinct
    # row, so the distinct rows decide. Where they cost less than the
    # statistics, the binding keeps them, grouped. Where the statistics cost
    # less than the rows as written and than the distinct rows alike, the
    # plate runs only where the fit is refused and stays as written: it binds
    # no compacted column and no row count, which every call would be handed
    # without reading them.
    columns(k) = count(c -> c isa Vector{Float64}, k.constants)
    for (distinct, repeats, statistics) in ((4, 100, false), (16, 25, false), (200, 2, true),
                                            (400, 10, true))
        rows = repeat(1:distinct, repeats)[randperm(RNG, distinct * repeats)]
        x, y = randn(RNG, distinct)[rows], randn(RNG, distinct)[rows]
        k = prepare(ls_columns; bound = (; x, y))
        literal = prepare(ls_columns; bound = (; x, y), bound_statistics = false)
        @test multiplicities(literal) == [distinct]
        @test multiplicities(k) == (statistics ? Int[] : [distinct])
        @test columns(k) == 2
        @test length(_weighted_fits(k)) == statistics
        statistics || @test _shape(k) == _shape(literal)
        check(k, x, y)
        statistics || continue
        # The guard refuses these scales: the rows as written answer. They
        # are the cells the grouped plan weights, added in the authored order.
        for s in (0.0, 1e-170, 1e170, Inf)
            v, ref = k(a, b, s), literal(a, b, s)
            @test isequal(v, ref) || isapprox(v, ref; rtol = 1e-12)
        end
        value, gradient = _value_gradient(k, a, b, 1e-170)
        expected, reference = _value_gradient(literal, a, b, 1e-170)
        @test isequal(value, expected)
        @test all(isequal.(collect(gradient), collect(reference)))
    end
    # A design without independent columns has no usable fit however many
    # rows it has.
    x, y = fill(0.5, 600), randn(RNG, 600)
    k = prepare(ls_columns; bound = (; x, y))
    @test isempty(_weighted_fits(k)) && region(k) == 0
    @test _shape(k) == _shape(prepare(ls_columns; bound = (; x, y), bound_statistics = false))
    check(k, x, y)
    # A per-row scale is no vectorized loop: each row takes a logarithm and
    # a division, so its statistics cost less from the first usable fit on.
    for n in (4, 24)
        x, y, w = randn(RNG, n), randn(RNG, n), 0.5 .+ rand(RNG, n)
        k = prepare(ls_weighted; bound = (; x, w, y))
        @test length(_weighted_fits(k)) == 1
        check(k, x, y; w)
    end
    # Rebinding: bindings that choose alike share one compiled program.
    cache = PreparationCache()
    sizes = (400, 8, 1000, 12, 400)
    rebound = map(sizes) do n
        x, y = randn(RNG, n), randn(RNG, n)
        k = prepare!(cache, ls_columns; bound = (; x, y))
        check(k, x, y)
        k
    end
    @test map(k -> length(_weighted_fits(k)), rebound) == (1, 0, 1, 0, 1)
    @test rebound[1].f === rebound[3].f === rebound[5].f
    @test rebound[2].f === rebound[4].f
    @test rebound[1].f !== rebound[2].f
end

@kernel ls_mixed(X::Matrix{Float64}, idx::Vector{Int}, y::Vector{Float64},
                 alpha::Vector{Float64}, beta::Vector{Float64}, sigma::Float64) = begin
    mu = alpha[idx] .+ X * beta
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_mixed_weighted(X::Matrix{Float64}, idx::Vector{Int}, w::Vector{Float64}, y::Vector{Float64},
                         alpha::Vector{Float64}, beta::Vector{Float64}, sigma::Float64) = begin
    mu = alpha[idx] .+ X * beta
    scales = sigma .* w
    lp = plate(y, mu, scales) do yi, mi, si
        si > 0 ? normal(mi, si).logpdf(yi) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_positions(idx::Vector{Int}, u::Vector{Float64}, f::Vector{Float64},
                    y::Vector{Float64}, alpha::Vector{Float64}, beta::Vector{Float64},
                    sigma::Float64) = begin
    mu = alpha[idx] .+ beta[1] .* u .+ beta[2] .* f
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_two_gathered(idx::Vector{Int}, u::Vector{Float64}, f::Vector{Float64},
                       y::Vector{Float64}, alpha::Vector{Float64}, beta::Vector{Float64},
                       gamma::Float64, sigma::Float64) = begin
    mu = alpha[idx] .+ f .* beta[idx] .+ u .* gamma
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_rkppl_tuple(idx::Vector{Int}, u::Vector{Float64}, f::Vector{Float64},
                      y::Vector{Float64}, raw::Vector{Float64}, centre::Float64,
                      spread::Float64, beta::Float64, gamma::Float64, sigma::Float64) = begin
    alpha = plate(centre, spread, raw) do centre, spread, raw
        centre + spread * raw
    end
    gathered = ReactiveKernels._readonly_gather(alpha, idx)
    coefficients = (beta, -gamma)
    mu = plate(gathered, coefficients[1], f, coefficients[2], u) do gathered, slope, f, other, u
        gathered + slope * f + other * u
    end
    lp = plate(y, mu, sigma) do yi, mi, sigma
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_rkppl_position(idx::Vector{Int}, f::Vector{Float64}, y::Vector{Float64},
                         theta::Vector{Float64}, raw::Vector{Float64}, sigma::Float64) = begin
    intercept::AbstractVector{Float64} = view(theta, 1:1)
    slopes = plate(f, ReactiveKernels._readonly_gather(raw, idx)) do f, value
        f * value
    end
    mu = plate(intercept[1], slopes) do intercept, slopes
        intercept + slopes
    end
    lp = plate(y, mu, sigma) do yi, mi, sigma
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@testset "gathered coefficients with shared scalar projections" begin
    # Two intercept and slope columns in every observed group, in shuffled order.
    idx = shuffle(RNG, repeat([2, 4, 7], 100))
    n = length(idx)
    subset_rows = idx .!= 4
    u, f, y = randn(RNG, n), randn(RNG, n), randn(RNG, n)
    alpha, beta = randn(RNG, 7), randn(RNG, 7)
    sigma = 0.7
    for (kernel, bound, live, fit_type) in (
            (ls_positions, (; idx, u, f, y), (alpha, [0.1, -0.3], sigma), RK._LSMixedStatistics),
            (ls_two_gathered, (; idx, u, f, y), (alpha, beta, 0.2, sigma), RK._LSMixedBlockStatistics),
            (ls_rkppl_tuple, (; idx, u, f, y), (alpha, 1.3, 0.5, 0.2, 0.4, sigma), RK._LSMixedStatistics),
            (ls_rkppl_position, (; idx, f, y), ([1.3], beta, sigma), RK._LSMixedStatistics))
        cache = PreparationCache()
        prepared = prepare!(cache, kernel; bound)
        rows = prepare(kernel; bound, bound_statistics = false)
        fit = only(v for v in prepared.constants if v isa fit_type)
        @test fit.usable
        @test _collapsed(prepared)
        # Removing one group changes both the row count and the factor sizes.
        # The same compiled callable accepts the new binding.
        subset = map(column -> column[subset_rows], bound)
        rebound = prepare!(cache, kernel; bound = subset)
        @test rebound.f === prepared.f
        @test rebound(live...) ≈ prepare(kernel; bound = subset, bound_statistics = false)(live...)
        empty_kernel = prepare!(cache, kernel; bound = map(empty, bound))
        empty_value, empty_gradient = _value_gradient(empty_kernel, live...)
        @test iszero(empty_value)
        @test all(iszero, empty_gradient)
        value, grad = _value_gradient(prepared, live...)
        reference, dref = _value_gradient(rows, live...)
        @test value ≈ reference rtol = 1e-12
        @test all(isapprox(a, b; rtol = 1e-10, atol = 1e-12) for (a, b) in zip(grad, dref))
    end
    for optimized in (false, true)
        k = prepare(ls_positions; bound = (; idx, u, f, y), bound_statistics = optimized)
        @test_throws BoundsError k(alpha, [0.1], sigma)
    end

    # Check the weighted multi-column projection near a large fitted centre.
    # The 256-bit reference reads the original rows in their shuffled order.
    w = 0.5 .+ rand(RNG, n)
    alpha_shifted = alpha .+ 1e6
    response = alpha_shifted[idx] .+ f .* beta[idx] .+ 0.2 .* u .+ y
    fit = RK._ls_statistics_mixed(idx, (ones(n), f), reshape(u, :, 1), response, w)
    @test fit.usable
    residual = RK._ls_rss_mixed(fit, (alpha_shifted, beta), (0.2,))
    reference = setprecision(256) do
        sum(eachindex(response)) do i
            mu = big(alpha_shifted[idx[i]]) + big(f[i])*beta[idx[i]] + big(u[i])*0.2
            ((big(response[i]) - mu) / w[i])^2
        end
    end
    @test residual ≈ reference rtol = 1e-13

    # A finite design can overflow during QR. Binding must still succeed,
    # including at zero live slopes where every native row is finite.
    extreme = (; idx, f = fill(floatmax(), n), u, y)
    k = prepare(ls_two_gathered; bound = extreme)
    rows = prepare(ls_two_gathered; bound = extreme, bound_statistics = false)
    @test !only(v for v in k.constants if v isa RK._LSMixedBlockStatistics).usable
    @test k(alpha, zero(beta), 0.2, sigma) ≈ rows(alpha, zero(beta), 0.2, sigma)

    # A missing within-group slope and a shared column in the span of the
    # gathered intercepts both require the row evaluation at this binding.
    for (x, z) in ((ifelse.(idx .== 4, 0.0, f), u), (f, Float64.(idx)))
        bound = (; idx, f = x, u = z, y)
        k = prepare(ls_two_gathered; bound)
        @test !only(v for v in k.constants if v isa RK._LSMixedBlockStatistics).usable
        rows = prepare(ls_two_gathered; bound, bound_statistics = false)
        args = (alpha, beta, -2.0, sigma)
        v, g = _value_gradient(k, args...)
        vr, gr = _value_gradient(rows, args...)
        @test v ≈ vr
        @test all(isapprox.(g, gr))
    end
end

@testset "one grouped coefficient and a shared design" begin
    for weighted in (false, true)
        model = weighted ? ls_mixed_weighted : ls_mixed
        kernels = Any[]
        for (n, levels) in ((0, 5), (1, 1), (60, 15), (400, 100))
            X = randn(RNG, n, 3)
            y = randn(RNG, n)
            idx = shuffle(RNG, repeat(1:levels, cld(n, levels))[1:n])
            # Exercise both the indexed levels and the final partial block.
            n == 60 && (idx .*= 2)
            w = [isodd(i) ? 0.75 : 1.5 for i in 1:n]
            data = weighted ? (; X, idx, w, y) : (; X, idx, y)
            k = prepare(model; bound = data)
            # The scale-guarded fit is bound only where the binding runs it.
            if weighted
                @test length(_weighted_fits(k)) == (n >= 60)
                n >= 60 && push!(kernels, k)
            else
                push!(kernels, k)
            end
            stats = !weighted ? only(v for v in k.constants if v isa RK._LSMixedStatistics) :
                n >= 60 ? only(_weighted_fits(k)).fit : RK._ls_mixed_unusable(n)
            @test stats.usable == (n >= 60)
            if stats.usable
                @test size(stats.cross) == (levels, 3)
                @test n > 100 || isempty(findings(k, (Vector{Float64}, Vector{Float64}, Float64)))
            end
            alpha = randn(RNG, maximum(idx; init = levels))
            beta, sigma = randn(RNG, 3), 0.8
            value, grad = _value_gradient(k, alpha, beta, sigma)
            expected, da, db, ds = 0.0, zero(alpha), zero(beta), 0.0
            for i in eachindex(y)
                sd = weighted ? sigma*w[i] : sigma
                r = y[i] - (alpha[idx[i]] + dot(view(X, i, :), beta))
                expected += -0.5 * log(2pi) - log(sd) - 0.5 * (r/sd)^2
                da[idx[i]] += r/sd^2
                db .+= (r/sd^2) .* view(X,i,:)
                ds += ((r/sd)^2 - 1) / sigma
            end
            @test value ≈ expected
            @test grad[1] ≈ da
            @test grad[2] ≈ db
            @test grad[3] ≈ ds
        end
        @test allequal(typeof.(kernels))
        @test allequal(_shape.(kernels))
    end

    # A shared intercept belongs to the span of the grouped intercepts.
    # For these large opposite coefficients the literal rows cancel exactly.
    idx, X, y = repeat(1:4, 20), ones(80, 1), zeros(80)
    k = prepare(ls_mixed; bound = (; idx, X, y))
    @test !only(v for v in k.constants if v isa RK._LSMixedStatistics).usable
    value, grad = _value_gradient(k, fill(1e14, 4), [-1e14], 0.8)
    @test value ≈ length(y) * (-log(2pi)/2 - log(0.8))
    @test iszero(grad[1]) && iszero(grad[2])

    # A large coordinate can have a moderate contribution through a tiny
    # local column. Scale the residual by its column norm before squaring.
    local_column = fill(1e-80, length(idx))
    tiny = RK._ls_statistics_mixed(idx, local_column, 1e-80 .* randn(RNG, length(idx), 1),
                                   y, nothing)
    @test tiny.usable
    @test RK._ls_rss_mixed(tiny, fill(1e180, 4), (0.0,)) ≈ length(y) * 1e200
end

@kernel ls_product_scale(x::Vector{Int}, z::Vector{Int}, w::Vector{Float64},
                         v::Vector{Float64}, y::Vector{Float64}, b::Float64, sigma::Float64) = begin
    mu = plate(b, x, z) do b, x, z
        *(b, x, z)
    end
    scales = plate(sigma, w, v) do s, w, v
        *(s, w, v)
    end
    lp = plate(y, mu, scales) do yi, mi, si
        si > 0 ? normal(mi, si).logpdf(yi) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end

@testset "moving data multipliers across a live value" begin
    n = 40
    # The authored multiplication promotes to Float64 before x*z can wrap.
    x = fill(isqrt(typemax(Int)) + 1, n)
    # Distinct rows: equal rows are one grouped cell, which costs less than
    # any statistics.
    y = collect(1 .+ (1:n) ./ n)
    b = 0.1 / Float64(first(x))^2
    for (w, v, sigma, usable) in ((2.0, 0.5, 0.8, true), (1e200, 1e-200, 1e120, false))
        data = (; x, z=x, w=fill(w,n), v=fill(v,n), y)
        k = prepare(ls_product_scale; bound = data)
        literal = prepare(ls_product_scale; bound = data, bound_statistics = false)
        @test !isempty(_weighted_fits(k)) == usable
        @test all(s -> s.fit.usable, _weighted_fits(k))
        @test k(b, sigma) ≈ literal(b, sigma)
        if usable
            _, grad = _value_gradient(k, b, sigma)
            _, ref = _value_gradient(literal, b, sigma)
            @test collect(grad) ≈ collect(ref)
        end
    end
end

# The hand-written regressions of the examples package: each coefficient is a
# named position of one live vector, the location a plate over those names,
# and the scale is defined after them (`earn_height.jl`).
@kernel ls_named_positions(unconstrained::Vector{Float64}, x::Vector{Float64},
                           y::Vector{Float64}) = begin
    beta1::Float64 = unconstrained[1]
    beta2::Float64 = unconstrained[2]
    log_sigma::Float64 = unconstrained[3]
    sigma::Float64 = exp(log_sigma)
    mu = plate(x, beta1, beta2) do xi, b1, b2
        b1 + b2 * xi
    end
    lp = plate(y, mu, sigma) do yi, mi, s
        normal(mi, s).logpdf(yi)
    end
    total::Float64 = sum(lp) + log_sigma
    return total
end
# The same with untyped names and the log scale as an input of its own.
@kernel ls_untyped_positions(beta::Vector{Float64}, log_sigma::Float64, x::Vector{Float64},
                             y::Vector{Float64}) = begin
    beta1 = beta[1]
    beta2 = beta[2]
    sigma::Float64 = exp(log_sigma)
    mu = plate(x, beta1, beta2) do xi, b1, b2
        b1 + b2 * xi
    end
    lp = plate(y, mu, sigma) do yi, mi, s
        normal(mi, s).logpdf(yi)
    end
    total::Float64 = sum(lp) + log_sigma
    return total
end

@testset "a named position of a live vector is a live coefficient" begin
    rng = Xoshiro(20261123)
    n = 300
    # Distinct rows, so no grouping of equal rows costs less than the fit.
    x = 60 .+ 10 .* rand(rng, n)
    y = 3 .+ 0.5 .* x .+ 0.8 .* randn(rng, n)
    for (kernel, point) in ((ls_named_positions, ([0.3, 0.45, -0.2],)),
                            (ls_untyped_positions, ([0.3, 0.45], -0.2)))
        k = prepare(kernel; bound = (; x, y))
        literal = prepare(kernel; bound = (; x, y), bound_statistics = false)
        # The plate reads the fit: read as positions of the vector, the names
        # were producers of the location, the guard of the later scale could
        # not start before them, and the plate kept its rows.
        @test length(_weighted_fits(k)) == 1
        @test all(s -> s.fit.usable, _weighted_fits(k))
        @test isempty(_weighted_fits(literal))
        @test k(point...) ≈ literal(point...) rtol = 1e-12
        _, grad = _value_gradient(k, point...)
        _, ref = _value_gradient(literal, point...)
        for (g, r) in zip(grad, ref)
            @test collect(g) ≈ collect(r) rtol = 1e-10
        end
    end
end

# A bound least-squares plate reads its location (`_LSLocation`, which holds
# its statistics by value, about 300 bytes) as the plate argument its replaced
# fallback loop reads. The plate's program must receive that location once:
# passing it a second time under its own name for `_ls_rss` copied it twice
# per call and cost the C-group Normal rows 8-9 % of their density time
# (todo 1ddkh82, `_ls_location_operand`).
@kernel ls_once_dense(X::Matrix{Float64}, y::Vector{Float64}, beta::Vector{Float64}, sigma::Float64) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel ls_once_grouped(g::Vector{Int}, x::Vector{Float64}, y::Vector{Float64},
                        alpha::Vector{Float64}, b::Float64, sigma::Float64) = begin
    mu = alpha[g] .+ b .* x
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

# Each name a body binds as `Base.broadcastable(name)` or
# `Broadcast.preprocess(nothing, name)`, to that name.
function ls_once_wraps(ast)
    wraps = Dict{Symbol,Symbol}()
    visit(x) = x isa Expr && (if Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol &&
                                  Meta.isexpr(x.args[2], :call)
                                  f, args = x.args[2].args[1], x.args[2].args[2:end]
                                  if f == GlobalRef(Base, :broadcastable) && length(args) == 1 && args[1] isa Symbol
                                      wraps[x.args[1]] = args[1]
                                  elseif f == GlobalRef(Base.Broadcast, :preprocess) && length(args) == 2 &&
                                          args[2] isa Symbol
                                      wraps[x.args[1]] = args[2]
                                  end
                              end; foreach(visit, x.args))
    visit(ast)
    wraps
end
function ls_once_root(wraps, x)
    seen = Set{Symbol}()
    while haskey(wraps, x) && !(x in seen)
        push!(seen, x)
        x = wraps[x]
    end
    x
end
ls_once_reads_rss(x) = x isa Expr && (x.head === :call && x.args[1] == GlobalRef(RK, :_ls_rss) ||
                                      any(ls_once_reads_rss, x.args))
# The operands of each plate program that reads bound statistics, each named
# by what it wraps.
function ls_once_operands(k)
    ast = code_expr(k)
    wraps = ls_once_wraps(ast)
    found = Vector{Vector{Symbol}}()
    visit(x) = x isa Expr && (if x.head === :call && first(x.args) isa RK._PlateProgram &&
                                  ls_once_reads_rss(first(x.args).ast)
                                  push!(found, [ls_once_root(wraps, a) for a in x.args[2:end] if a isa Symbol])
                              end; foreach(visit, x.args))
    visit(ast)
    found
end

@kernel ls_once_grouped_guarded(g::Vector{Int}, x::Vector{Float64}, y::Vector{Float64},
                                alpha::Vector{Float64}, b::Float64, sigma::Float64) = begin
    prior = plate(alpha) do a
        -0.5 * a * a
    end
    mu = alpha[g] .+ b .* x
    lp = plate(y, mu) do yi, mi
        if sigma > 0.0
            normal(mi, sigma).logpdf(yi)
        else
            -Inf
        end
    end
    total::Float64 = sum(prior) + sum(lp)
    return total
end

@testset "a least-squares plate program receives its location once" begin
    n = 200
    X = hcat(ones(n), collect(1.0:n) ./ n)
    y = 0.3 .+ 0.7 .* X[:, 2] .+ 0.1 .* sin.(1:n)
    g = repeat(1:5, inner = n ÷ 5)
    x = X[:, 2]
    lpdf(m, s, v) = -0.5 * ((v - m) / s)^2 - log(s) - 0.5 * log(2pi)
    for (k, args, reference) in (
            (prepare(ls_once_dense; bound = (; X, y)), ([0.2, 0.5], 0.8),
             (beta, s) -> sum(lpdf(m, s, v) for (m, v) in zip(X * beta, y))),
            (prepare(ls_once_grouped; bound = (; g, x, y)), ([0.1, 0.2, 0.3, 0.4, 0.5], 0.6, 0.8),
             (a, b, s) -> sum(lpdf(a[gi] + b * xi, s, v) for (gi, xi, v) in zip(g, x, y))))
        operands = ls_once_operands(k)
        @test !isempty(operands)
        @test all(allunique, operands)
        @test k(args...) ≈ reference(args...) rtol = 1e-12
    end

    # When a shared branch selects a constant fallback (`sigma <= 0 => -Inf`),
    # that arm's plate program does not receive the least-squares location or y.
    kg = prepare(ls_once_grouped_guarded; bound = (; g, x, y))
    ast = code_expr(kg)
    wraps = ls_once_wraps(ast)
    ls_names = Set{Symbol}()
    function find_ls_names(node)
        node isa Expr || return
        if Meta.isexpr(node, :call) && first(node.args) isa RK._PlateProgram &&
                ls_once_reads_rss(first(node.args).ast)
            for a in node.args[2:end]
                a isa Symbol && occursin("least_squares_location", string(ls_once_root(wraps, a))) &&
                    push!(ls_names, ls_once_root(wraps, a))
            end
        end
        foreach(find_ls_names, node.args)
    end
    find_ls_names(ast)
    @test !isempty(ls_names)
    const_inf_arms = 0
    non_rss_ls = 0
    function check_non_rss(node)
        node isa Expr || return
        if Meta.isexpr(node, :call) && first(node.args) isa RK._PlateProgram &&
                !ls_once_reads_rss(first(node.args).ast)
            body_str = string(first(node.args).ast)
            if occursin("Inf", body_str) && !occursin("logpdf", body_str) &&
                    !occursin("standardized", body_str)
                const_inf_arms += 1
                for a in node.args[2:end]
                    a isa Symbol && ls_once_root(wraps, a) in ls_names && (non_rss_ls += 1)
                end
            end
        end
        foreach(check_non_rss, node.args)
    end
    check_non_rss(ast)
    @test const_inf_arms >= 1
    @test non_rss_ls == 0
    a0 = [0.1, 0.2, 0.3, 0.4, 0.5]
    @test kg(a0, 0.6, 0.8) ≈ sum(v -> -0.5 * v * v, a0) +
        sum(lpdf(a0[gi] + 0.6 * xi, 0.8, vi) for (gi, xi, vi) in zip(g, x, y)) rtol = 1e-12
    @test kg(a0, 0.6, -0.1) == -Inf
end

@kernel ls_dense_abs2(X::Matrix{Float64}, y::Vector{Float64}, beta::Vector{Float64}, sigma::Float64) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        -0.5 * abs2((yi - mi) / sigma) - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_dense_prod(X::Matrix{Float64}, y::Vector{Float64}, beta::Vector{Float64}, sigma::Float64) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        z = (yi - mi) / sigma
        -0.5 * z * z - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_dense_inline_prod(X::Matrix{Float64}, y::Vector{Float64}, beta::Vector{Float64}, sigma::Float64) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        -0.5 * (((yi - mi) / sigma) * ((yi - mi) / sigma)) - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_grouped_abs2(g::Vector{Int}, y::Vector{Float64}, alpha::Vector{Float64}, sigma::Float64) = begin
    mu = alpha[g]
    lp = plate(y, mu) do yi, mi
        -0.5 * abs2((yi - mi) / sigma) - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_grouped_prod(g::Vector{Int}, y::Vector{Float64}, alpha::Vector{Float64}, sigma::Float64) = begin
    mu = alpha[g]
    lp = plate(y, mu) do yi, mi
        z = (yi - mi) / sigma
        -0.5 * z * z - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_weighted_abs2(x::Vector{Float64}, w::Vector{Float64}, y::Vector{Float64},
                         a::Float64, b::Float64, sigma::Float64) = begin
    mu = muladd.(b, x, a)
    scales = sigma .* w
    lp = plate(y, mu, scales) do yi, mi, si
        si > 0 ? -0.5 * abs2((yi - mi) / si) - log(si) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_weighted_prod(x::Vector{Float64}, w::Vector{Float64}, y::Vector{Float64},
                         a::Float64, b::Float64, sigma::Float64) = begin
    mu = muladd.(b, x, a)
    scales = sigma .* w
    lp = plate(y, mu, scales) do yi, mi, si
        z = (yi - mi) / si
        si > 0 ? -0.5 * z * z - log(si) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_weighted_left_prod(x::Vector{Float64}, w::Vector{Float64}, y::Vector{Float64},
                              a::Float64, b::Float64, sigma::Float64) = begin
    mu = muladd.(b, x, a)
    scales = sigma .* w
    lp = plate(y, mu, scales) do yi, mi, si
        z = (yi - mi) / si
        si > 0 ? (-0.5 * z) * z - log(si) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end

@testset "the first cell of a bound product needs no guard" begin
    rng = Xoshiro(20261217)
    X, y = randn(rng, 40, 3), randn(rng, 40)
    k = prepare(ls_dense_prod; bound = (; X, y))
    @test occursin("_plate_hoist_guard", string(code_expr(k)))
    typed = string(only(code_typed(k, Tuple{Vector{Float64},Float64}; optimize = true)))
    @test !occursin("_plate_hoist_guarded", typed)
    # The order the guard keeps where it is needed: an error of the shared work.
    @test_throws DomainError k([0.1, 0.2, 0.3], -0.7)
end

@testset "bound statistics accept abs2 and equal-factor squares" begin
    rng = Xoshiro(20261210)
    n = 300
    X = [ones(n) randn(rng, n, 2)]
    beta = [0.3, -0.5, 0.7]
    y = X * beta .+ 0.6 .* randn(rng, n)
    for spec in (ls_dense_abs2, ls_dense_prod, ls_dense_inline_prod)
        k = prepare(spec; bound = (; X, y))
        literal = prepare(spec; bound = (; X, y), simplify = false)
        @test occursin("_ls_rss", string(code_expr(k)))
        @test isempty(findings(k, (Vector{Float64}, Float64)))
        for sigma in (0.7, 1e-160, 1e160)
            @test k(beta, sigma) ≈ literal(beta, sigma) rtol = 1e-12
            db, dbl = zero(beta), zero(beta)
            ds = Enzyme.autodiff(Enzyme.Reverse, Const(k), Active,
                Duplicated(copy(beta), db), Active(sigma))[1][2]
            dsl = Enzyme.autodiff(Enzyme.Reverse, Const(literal), Active,
                Duplicated(copy(beta), dbl), Active(sigma))[1][2]
            if isfinite(literal(beta, sigma))
                # At sigma = 1e160 each row's derivative term is a Float64
                # subnormal (~1e-320), so summing n rows in the literal loop
                # accumulates O(n * nextfloat(0.0)) rounding error while
                # remaining ~100x below norm(db) and negligible at normal scales.
                @test db ≈ dbl rtol = 1e-11 atol = n * nextfloat(0.0)
                @test ds ≈ dsl rtol = 1e-11 atol = n * nextfloat(0.0)
            end
        end
        ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), beta, 0.7;
            active = (:beta, :sigma), native_forward_batch = false)
        @test isempty(ad_call_findings(ad, beta, 0.7))
    end
    g = rand(rng, 1:8, n)
    alpha = randn(rng, 8)
    yg = alpha[g] .+ 0.5 .* randn(rng, n)
    for spec in (ls_grouped_abs2, ls_grouped_prod)
        k = prepare(spec; bound = (; g, y = yg))
        literal = prepare(spec; bound = (; g, y = yg), simplify = false)
        @test occursin("_ls_rss", string(code_expr(k)))
        @test k(alpha, 0.8) ≈ literal(alpha, 0.8) rtol = 1e-12
        da, dal = zero(alpha), zero(alpha)
        ds = Enzyme.autodiff(Enzyme.Reverse, Const(k), Active,
            Duplicated(copy(alpha), da), Active(0.8))[1][2]
        dsl = Enzyme.autodiff(Enzyme.Reverse, Const(literal), Active,
            Duplicated(copy(alpha), dal), Active(0.8))[1][2]
        @test da ≈ dal rtol = 1e-11
        @test ds ≈ dsl rtol = 1e-11
    end
    x = randn(rng, n)
    w = [isodd(i) ? 0.75 : 1.5 for i in 1:n]
    yw = 0.2 .- 0.5 .* x .+ 0.8 .* w .* randn(rng, n)
    for spec in (ls_weighted_abs2, ls_weighted_prod, ls_weighted_left_prod)
        k = prepare(spec; bound = (; x, w, y = yw))
        literal = prepare(spec; bound = (; x, w, y = yw), simplify = false)
        fits = _weighted_fits(k)
        @test length(fits) == 1 && only(fits).fit.usable
        for sigma in (0.9, 1e-6, 500.0)
            v, g1 = _value_gradient(k, 0.2, -0.5, sigma)
            vl, g2 = _value_gradient(literal, 0.2, -0.5, sigma)
            @test v ≈ vl rtol = 1e-12
            @test collect(g1) ≈ collect(g2) rtol = 1e-12
        end
    end
end

@kernel ls_unit_div_after(x::Vector{Float64}, y::Vector{Float64}, b::Float64, sigma::Float64) = begin
    mu = b .* x ./ 1000
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_unit_mul_after(x::Vector{Float64}, y::Vector{Float64}, b::Float64, sigma::Float64) = begin
    mu = b .* x .* 0.001
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_unit_div_data_scalar(x::Vector{Float64}, s::Float64, y::Vector{Float64},
                                b::Float64, sigma::Float64) = begin
    mu = (b .* x) ./ s
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_unit_div_data_scalar_nondot(x::Vector{Float64}, s::Float64, y::Vector{Float64},
                                       b::Float64, sigma::Float64) = begin
    mu = (b .* x) / s
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_unit_div_data_vec(x::Vector{Float64}, sv::Vector{Float64}, y::Vector{Float64},
                             b::Float64, sigma::Float64) = begin
    mu = (b .* x) ./ sv
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_unit_chained(x::Vector{Float64}, w::Vector{Float64}, y::Vector{Float64},
                        b::Float64, sigma::Float64) = begin
    mu = (b .* x ./ 1000) .* w
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_unit_sub_term(x::Vector{Float64}, y::Vector{Float64},
                         a::Float64, b::Float64, sigma::Float64) = begin
    mu = a .- b .* x
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_unit_tuple_elem(x::Vector{Float64}, y::Vector{Float64},
                           beta::Vector{Float64}, sigma::Float64) = begin
    mu = beta[1] .+ beta[2] .* x ./ 1000
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_unit_mixed(x::Vector{Float64}, g::Vector{Int}, y::Vector{Float64},
                      b::Float64, z::Vector{Float64}, sigma::Float64) = begin
    mu = b .* x ./ 1000 .+ z[g]
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_unit_grouped(x::Vector{Float64}, g::Vector{Int}, y::Vector{Float64},
                        z::Vector{Float64}, sigma::Float64) = begin
    mu = z[g] .* x ./ 1000
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_unit_matrix_scalar(X::Matrix{Float64}, s::Float64, y::Vector{Float64},
                              beta::Vector{Float64}, sigma::Float64) = begin
    mu = (X * beta) ./ s
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_unit_intervening(x::Vector{Float64}, w::Vector{Float64}, g::Vector{Int},
                            y::Vector{Float64}, b1::Float64, lb2::Float64,
                            z::Vector{Float64}, sigma::Float64) = begin
    t1 = b1 .* x ./ 1000
    b2 = exp(lb2)
    t2 = b2 .* w ./ 1000
    mu = t1 .+ t2 .+ z[g]
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ls_unit_untyped(x::Vector{Float64}, y::Vector{Float64}, b::Real, sigma::Float64) = begin
    mu = b .* x ./ 1000
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@inline function _unit_call_bytes(f::F, args::Vararg{Any,N}) where {F,N}
    f(args...)
    @allocated f(args...)
end

@testset "unweighted bound statistics guard rearranged data products" begin
    rng = Xoshiro(202612101)
    n = 300
    x = 1000.0 .* randn(rng, n)
    w = 0.5 .+ rand(rng, n)
    sv = 500.0 .+ 500.0 .* rand(rng, n)
    g = [mod1(i, 12) for i in 1:n]
    X = [ones(n) randn(rng, n, 2)]
    a, b, sigma = 0.3, 0.7, 0.8
    z = 0.2 .* randn(rng, 12)
    beta = [0.3, 0.7, -0.2]
    y = a .+ b .* (x ./ 1000) .+ 0.5 .* randn(rng, n)

    for (label, spec, bound, args, active) in (
        ("b .* x ./ 1000", ls_unit_div_after, (; x, y), (b, sigma), (:b, :sigma)),
        ("b .* x .* 0.001", ls_unit_mul_after, (; x, y), (b, sigma), (:b, :sigma)),
        ("(b .* x) ./ s", ls_unit_div_data_scalar, (; x, s = 1000.0, y), (b, sigma), (:b, :sigma)),
        ("(b .* x) / s", ls_unit_div_data_scalar_nondot, (; x, s = 1000.0, y), (b, sigma), (:b, :sigma)),
        ("(b .* x) ./ sv", ls_unit_div_data_vec, (; x, sv, y), (b, sigma), (:b, :sigma)),
        ("(b .* x ./ 1000) .* w", ls_unit_chained, (; x, w, y), (b, sigma), (:b, :sigma)),
        ("a .- b .* x", ls_unit_sub_term, (; x, y), (a, b, sigma), (:a, :b, :sigma)),
        ("beta[1] .+ beta[2] .* x ./ 1000", ls_unit_tuple_elem, (; x, y), ([a, b], sigma), (:beta, :sigma)),
        ("b .* x ./ 1000 .+ z[g]", ls_unit_mixed, (; x, g, y), (b, z, sigma), (:b, :z, :sigma)),
        ("z[g] .* x ./ 1000", ls_unit_grouped, (; x, g, y), (z, sigma), (:z, :sigma)),
        ("(X * beta) ./ s", ls_unit_matrix_scalar, (; X, s = 1000.0, y), (beta, sigma), (:beta, :sigma)),
    )
        @testset "$label" begin
            k = prepare(spec; bound)
            literal = prepare(spec; bound, bound_statistics = false)
            @test occursin("_ls_rss", string(code_expr(k)))
            @test isempty(findings(k, typeof(args)))
            @test _unit_call_bytes(k, args...) == 0
            v, grad = _value_gradient(k, args...)
            vl, gradl = _value_gradient(literal, args...)
            @test v ≈ vl rtol = 1e-12
            for (gi, gil) in zip(grad, gradl)
                @test _agree(gi, gil; rtol = 1e-10)
            end
            ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), args...;
                active, native_forward_batch = false)
            @test isempty(ad_call_findings(ad, args...))
            @test !isempty(RK.js_source(k))
        end
    end

    # Pure sign flip keeps statistics without a magnitude guard, even at b = 1e-200.
    let k = prepare(ls_unit_sub_term; bound = (; x, y)),
        literal = prepare(ls_unit_sub_term; bound = (; x, y), bound_statistics = false)
        region = only(r.op for r in k.plan.recipes if r.op isa RK._LSRegion)
        @test isempty(region.guarded)
        @test k(a, 1e-200, sigma) ≈ literal(a, 1e-200, sigma) rtol = 1e-12
    end

    # A guarded live value produced inside a region's range declines the region cleanly.
    let k = prepare(ls_unit_intervening; bound = (; x, w, g, y)),
        literal = prepare(ls_unit_intervening; bound = (; x, w, g, y), bound_statistics = false)
        @test !occursin("_ls_rss", string(code_expr(k)))
        @test k(0.7, -0.3, z, sigma) ≈ literal(0.7, -0.3, z, sigma) rtol = 1e-12
    end

    # Runtime overflow/underflow/special-value guards preserve the authored order.
    let n_edge = 200
        x_big = fill(1e100, n_edge) .+ collect(1.0:n_edge) .* 1e90
        y_edge = ones(n_edge)
        k = prepare(ls_unit_div_after; bound = (; x = x_big, y = y_edge))
        lit = prepare(ls_unit_div_after; bound = (; x = x_big, y = y_edge), bound_statistics = false)
        @test occursin("_ls_rss", string(code_expr(k)))
        # (1e210 * 1e100) / 1000 overflows to Inf in authored order, whereas 1e210 * 1e97 stays finite.
        @test isequal(k(1e210, 0.8), lit(1e210, 0.8))
        @test k(1e210, 0.8) === -Inf
        @test k(1e-100, 0.8) ≈ lit(1e-100, 0.8) rtol = 1e-12
        for b_edge in (0.0, -0.0)
            @test k(b_edge, 0.8) ≈ lit(b_edge, 0.8) rtol = 1e-12
        end
        for b_edge in (Inf, -Inf, NaN)
            @test isequal(k(b_edge, 0.8), lit(b_edge, 0.8))
        end

        # Underflow in authored (b * x) / s while regrouped b * (x / s) would remain nonzero.
        x_tiny = fill(1e-100, n_edge) .+ collect(1.0:n_edge) .* 1e-105
        ks = prepare(ls_unit_div_data_scalar; bound = (; x = x_tiny, s = 1e-100, y = y_edge))
        ls = prepare(ls_unit_div_data_scalar; bound = (; x = x_tiny, s = 1e-100, y = y_edge), bound_statistics = false)
        @test occursin("_ls_rss", string(code_expr(ks)))
        @test isequal(ks(1e-220, 0.8), ls(1e-220, 0.8))
        @test ks(0.7, 0.8) ≈ ls(0.7, 0.8) rtol = 1e-12

        # Bind-time out-of-range data product (s = 0.0, or x = 1e200 and s = 1e200) keeps rows.
        for (xd, sd, bd) in ((x_big, 0.0, 0.7), (fill(1e200, n_edge), 1e200, 1e110))
            kd = prepare(ls_unit_div_data_scalar; bound = (; x = xd, s = sd, y = y_edge))
            ld = prepare(ls_unit_div_data_scalar; bound = (; x = xd, s = sd, y = y_edge), bound_statistics = false)
            @test isequal(kd(bd, 0.8), ld(bd, 0.8))
        end

        # Matrix product followed by division: bind-time and runtime guards prevent silent cancellation.
        X_big = hcat(fill(1e200, n_edge), collect(1.0:n_edge) .* 1e198)
        km = prepare(ls_unit_matrix_scalar; bound = (; X = X_big, s = 1e200, y = y_edge))
        lm = prepare(ls_unit_matrix_scalar; bound = (; X = X_big, s = 1e200, y = y_edge), bound_statistics = false)
        @test isequal(km([1e110, 1e110], 0.8), lm([1e110, 1e110], 0.8))
        @test km([1e110, 1e110], 0.8) === -Inf

        X_mid = hcat(fill(1e100, n_edge), collect(1.0:n_edge) .* 1e98)
        km2 = prepare(ls_unit_matrix_scalar; bound = (; X = X_mid, s = 1000.0, y = y_edge))
        lm2 = prepare(ls_unit_matrix_scalar; bound = (; X = X_mid, s = 1000.0, y = y_edge), bound_statistics = false)
        @test occursin("_ls_rss", string(code_expr(km2)))
        @test isequal(km2([1e210, 1e210], 0.8), lm2([1e210, 1e210], 0.8))
        @test km2([1e210, 1e210], 0.8) === -Inf
        @test km2([1e-100, -1e-100], 0.8) ≈ lm2([1e-100, -1e-100], 0.8) rtol = 1e-12

        # Grouped live vector with one out-of-range entry falls back to authored rows.
        gg = [mod1(i, 4) for i in 1:n_edge]
        kg = prepare(ls_unit_grouped; bound = (; x = x_big, g = gg, y = y_edge))
        lg = prepare(ls_unit_grouped; bound = (; x = x_big, g = gg, y = y_edge), bound_statistics = false)
        @test occursin("_ls_rss", string(code_expr(kg)))
        z_over = [1e210, 1e-100, 1e-100, 1e-100]
        @test isequal(kg(z_over, 0.8), lg(z_over, 0.8))
        @test kg(z_over, 0.8) === -Inf

        # Abstract Real live scalar: Float64 uses statistics, Int/Float32 fall back cleanly.
        ku = prepare(ls_unit_untyped; bound = (; x, y))
        lu = prepare(ls_unit_untyped; bound = (; x, y), bound_statistics = false)
        @test occursin("_ls_rss", string(code_expr(ku)))
        for bu in (0.7, 2, 0.7f0)
            @test ku(bu, 0.8) ≈ lu(bu, 0.8) rtol = 1e-6
        end
    end
end

# A law's arguments as ReactiveKernelsPPL writes them: each passes through a
# `1.0 * v` adapter, so the cell computes before the law takes the scale's
# logarithm, which may throw. `log` leaves the loop, and the sum is factored,
# only where the cell's work ahead of it is proven to return, which needs the
# type of the location it reads.
@kernel ls_ports_gathered(g::Vector{Int}, u::Vector{Float64}, f::Vector{Float64}, y::Vector{Float64},
                          alpha::Vector{Float64}, b::Float64, c::Float64, sigma::Float64) = begin
    mu = alpha[g] .+ b .* u .+ c .* f
    lp = plate(y, mu) do yi, mi
        normal(1.0 * mi, 1.0 * sigma).logpdf(1.0 * yi)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel ls_ports_guarded(g::Vector{Int}, u::Vector{Float64}, f::Vector{Float64}, y::Vector{Float64},
                         alpha::Vector{Float64}, b::Float64, c::Float64, sigma::Float64) = begin
    mu = alpha[g] .+ b .* u .+ c .* f
    lp = plate(y, mu) do yi, mi
        sigma > 0 ? normal(1.0 * mi, 1.0 * sigma).logpdf(1.0 * yi) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end
@kernel ls_ports_dense(X::Matrix{Float64}, y::Vector{Float64}, beta::Vector{Float64},
                       sigma::Float64) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        sigma > 0 ? normal(1.0 * mi, 1.0 * sigma).logpdf(1.0 * yi) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end

# The same with data declared by its abstract type, as ReactiveKernelsPPL
# declares it: a row's type is then known only to the guard in front of the
# loop, and the copy of the loop behind that guard has to read it there.
@kernel ls_ports_abstract_gathered(g::AbstractVector{Int}, u::AbstractVector{Float64},
                                   f::AbstractVector{Float64}, y::AbstractVector{Float64},
                                   alpha::AbstractVector{Float64}, b::Float64, c::Float64,
                                   sigma::Float64) = begin
    mu = alpha[g] .+ b .* u .+ c .* f
    lp = plate(y, mu) do yi, mi
        sigma > 0 ? normal(1.0 * mi, 1.0 * sigma).logpdf(1.0 * yi) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end
@kernel ls_ports_abstract_dense(X::AbstractMatrix{Float64}, y::AbstractVector{Float64},
                                beta::AbstractVector{Float64}, sigma::Float64) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        sigma > 0 ? normal(1.0 * mi, 1.0 * sigma).logpdf(1.0 * yi) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end

@testset "a law behind unit-coefficient adapters reads the statistics" begin
    rng = Xoshiro(20261217)
    n, J = 600, 20
    g = repeat(1:J, inner = n ÷ J)
    u, f, alpha = randn(rng, J)[g], randn(rng, n), randn(rng, J)
    y = alpha[g] .+ 0.4 .* u .- 0.3 .* f .+ 0.5 .* randn(rng, n)
    X = [ones(n) randn(rng, n, 2)]
    beta = [0.3, 0.7, -0.2]
    for (spec, bound, args) in (
            (ls_ports_gathered, (; g, u, f, y), (alpha, 0.4, -0.3, 0.5)),
            (ls_ports_guarded, (; g, u, f, y), (alpha, 0.4, -0.3, 0.5)),
            (ls_ports_dense, (; X, y = X * beta .+ 0.5 .* randn(rng, n)), (beta, 0.5)),
            (ls_ports_abstract_gathered, (; g, u, f, y), (alpha, 0.4, -0.3, 0.5)),
            (ls_ports_abstract_dense, (; X, y = X * beta .+ 0.5 .* randn(rng, n)), (beta, 0.5)))
        k = prepare(spec; bound)
        rows = prepare(spec; bound, bound_statistics = false)
        arm = first(only(_statistics_arms(code_expr(k))))
        @test occursin("_ls_rss", string(arm))
        # The lazy location has a declared type, so no cell checks its shape.
        @test !occursin("_plate_unconditional_root", string(arm))
        @test isempty(findings(k, typeof(args)))
        @test _unit_call_bytes(k, args...) == 0
        for sigma in (0.5, 1e-6, 500.0)
            at = (Base.front(args)..., sigma)
            v, grad = _value_gradient(k, at...)
            vr, gradr = _value_gradient(rows, at...)
            @test v ≈ vr rtol = 1e-12
            @test all(splat((a, b) -> _agree(a, b; rtol = 1e-10)), zip(grad, gradr))
        end
    end
end

@kernel ls_weighted_grouped(q::Vector{Float64}, s::Float64, g::Vector{Int}, y::Vector{Float64},
                            w::Vector{Float64}) = begin
    mu = q[g]
    scales = s .* w
    total::Float64 = sum(plate(y, mu, scales) do yi, m, si
        ((yi - m) / si)^2
    end)
end
@kernel ls_weighted_mixed(q::Vector{Float64}, s::Float64, b::Float64, g::Vector{Int}, y::Vector{Float64},
                          w::Vector{Float64}, x::Vector{Float64}) = begin
    mu = q[g] .+ b .* x
    scales = s .* w
    total::Float64 = sum(plate(y, mu, scales) do yi, m, si
        ((yi - m) / si)^2
    end)
end

@testset "weighted grouped and mixed fits" begin
    n = 1024
    # Distinct scales keep the grouped rows from collapsing to four cells
    # and make the mixed fit use the weighted reduction too.
    levels = (; g = repeat(1:4, n ÷ 4), y = zeros(n), w = collect(1 .+ (1:n) ./ n))
    weights = inv.(levels.w).^2
    by_level = [sum(weights[j:4:end]) for j in 1:4]
    for (spec, bound, shared) in ((ls_weighted_grouped, levels, ()),
            (ls_weighted_mixed, (; levels..., x = Float64.(1:n)), (Active(0.0),)))
        f = prepare(spec; bound)
        fit = only(v for v in f.constants if v isa RK._LSWeightedStatistics).fit
        @test fit.usable
        @test fit isa (spec === ls_weighted_grouped ? RK._LSStatistics : RK._LSMixedStatistics)
        for z in (0.25, 0.0)
            q, dq = fill(z, 4), zeros(4)
            grad, value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Const(f), Active,
                Duplicated(q, dq), Active(1.0), shared...)
            @test value ≈ sum(weights) * z^2 rtol = 2.0^-40
            @test dq ≈ by_level .* 2z rtol = 2.0^-40
            @test grad[2] ≈ -sum(weights) * 2z^2 rtol = 2.0^-40
            spec === ls_weighted_mixed &&
                @test grad[3] ≈ sum(bound.x .* weights) * 2z rtol = 2.0^-40
        end
    end
end

@kernel ls_small_offset(b::Float64, t::Float64, q::Vector{Float64}, s::Float64, y::Vector{Float64},
                        x::Vector{Float64}, g::Vector{Int}, f::Vector{Float64}) = begin
    mu = q[g] .+ (b .+ f) ./ 2 .+ t .* x
    total::Float64 = sum(plate(y, mu) do yi, m
        normal(m, s).logpdf(yi)
    end)
end
@kernel ls_scaled_design(beta::Vector{Float64}, s::Float64, y::Vector{Float64}, X::Matrix{Float64}) = begin
    mu = (1.0 * X) * beta
    total::Float64 = sum(plate(y, mu) do yi, m
        normal(m, s).logpdf(yi)
    end)
end
@kernel ls_whole_number_data(a::Float64, b::Float64, s::Float64, y::Vector{Float64},
                             d::Vector{Int32}, h::Vector{Int32}) = begin
    mu = (1.0 .* h .+ h) .+ a .+ b .* (1.0 .* d .* d)
    total::Float64 = sum(plate(y, mu) do yi, m
        normal(m, s).logpdf(yi)
    end)
end
@kernel ls_columns32(x::Vector{Float32}, y::Vector{Float32}, a::Float32, b::Float32, s::Float32) = begin
    mu = a .+ b .* x
    total = sum(plate(y, mu) do yi, m
        -0.5f0 * ((yi - m) / s)^2 - log(s)
    end)
end

# The same with parameters whose declared type leaves the rows' type open: the
# program holds the fit, and a call with Float32 parameters must not use it.
@kernel ls_columns_open(x::Vector{Float32}, y::Vector{Float32}, a::Real, b::Real, s::Real) = begin
    mu = a .+ b .* x
    total = sum(plate(y, mu) do yi, m
        -((yi - m) / s)^2 / 2 - log(s)
    end)
end

@testset "small offsets, scaled designs and whole-number data" begin
    n = 448
    g, j = mod1.(1:n, 4), cld.(1:n, 4)
    y, x = [1., -1., -1., 1.][mod1.(j, 4)], Float64.(j)
    # The rows compute the products and sums of `d` and `h` as Float64. In Int32 they wrap.
    d, h = Int32.(200 .* (1:n)), Int32.(4_000_000 .* (1:n))
    @test any(d .* d .!= 1.0 .* d .* d) && any(h .+ h .!= 1.0 .* h .+ h)
    for (spec, bound, args) in (
            (ls_small_offset, (; y, x, g, f = fill(exp(-450.0), n)), (1.0, 0.0, fill(-0.5, 4), 1.0)),
            (ls_scaled_design, (; y, X = reshape(x, n, 1)), ([0.25], 1.0)),
            (ls_whole_number_data, (; y, d, h), (0.3, 0.1, 1e9)))
        k = prepare(spec; bound)
        @test occursin("_ls_rss", string(code_expr(k)))
        @test any(c -> RK._ls_fit(c) !== nothing && RK._ls_fit(c).usable, k.constants)
        @test k(args...) ≈ prepare(spec; bound, bound_statistics = false)(args...) rtol = 1e-12
    end
end

@testset "a Float32 model reads its rows" begin
    x, y = Float32.(1:20), Float32.(sin.(1:20))
    for (spec, holds_fit) in ((ls_columns32, false), (ls_columns_open, true))
        k = prepare(spec; bound = (; x, y))
        rows = prepare(spec; bound = (; x, y), bound_statistics = false)
        @test occursin("_ls_rss", string(code_expr(k))) == holds_fit
        @test k(0.3f0, 0.1f0, 0.7f0) isa Float32
        @test k(0.3f0, 0.1f0, 0.7f0) ≈ rows(0.3f0, 0.1f0, 0.7f0)
    end
end

end
