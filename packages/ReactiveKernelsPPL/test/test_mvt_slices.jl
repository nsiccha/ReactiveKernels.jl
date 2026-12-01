using DifferentiationInterface
using Distributions
using Enzyme
using LinearAlgebra
using Random
using ReactiveKernels
using ReactiveKernelsPPL
using Test

# Multivariate Student-t slice priors: `eachrow(B[a, b]) .~ D`,
# `eachcol(B[a, b]) .~ D` and `b[1:K] ~ D` for `D` one of
# `MvTDistCholesky(nu, mu, F)` (scale matrix `F * F'`, Stan's
# `multi_student_t_cholesky`) and `MvTDist(nu, mu, Sigma)`. Densities are
# checked against Distributions.jl's `MvTDist`, gradients (native Enzyme
# Reverse) against central differences. Helpers come from test_generator.jl,
# test_array_values.jl and test_array_slices.jl (included earlier).

_mvt(nu, mu, F) = MvTDist(nu, mu, Matrix(Symmetric(F * F')))
_mvt_rows(B, nu, mu, F) = sum(logpdf(_mvt(nu, mu, F), B[j, :]) for j in axes(B, 1); init = 0.0)

@testset "multivariate t slices: densities against Distributions" begin
    P = ReactiveKernelsPPL
    rows, cols, whole = P._SliceRows(), P._SliceCols(), P._SliceWhole()
    B = [0.1 0.2 -0.3; 0.3 -0.4 1.2; -2.5 0.7 0.05; 4.0 -3.0 0.4]
    F = [1.0 0.0 0.0; 0.5 0.8 0.0; -0.3 0.2 1.4]
    mu = [0.2, -0.1, 0.3]
    for nu in (0.7, 3.0, 25.0)
        ref = _mvt_rows(B, nu, mu, F)
        @test P._mvt_cholesky_slices_logpdf(rows, B, nu, mu, F) ≈ ref
        @test P._mvt_slices_logpdf(rows, B, nu, mu, F * F') ≈ ref
        @test P._mvt_cholesky_slices_logpdf(cols, permutedims(B), nu, mu, F) ≈ ref
        @test P._mvt_cholesky_slices_logpdf(whole, B[2, :], nu, mu, F) ≈
            logpdf(_mvt(nu, mu, F), B[2, :])
        # The generic (traced) form agrees with the Float64 one.
        Z = P._lower_solve_rows(B .- permutedims(mu), F)
        @test invoke(P._solved_rows_mvt_logpdf, Tuple{Any,Any,Any}, Z, nu,
            sum(log, diag(F))) ≈ ref
        # One density per slice.
        @test P._mvt_cholesky_slices_pointwise(rows, B, nu, mu, F) ≈
            [logpdf(_mvt(nu, mu, F), B[j, :]) for j in axes(B, 1)]
        @test P._mvt_slices_pointwise(cols, permutedims(B), nu, mu, F * F') ≈
            [logpdf(_mvt(nu, mu, F), B[j, :]) for j in axes(B, 1)]
    end
    # Per-slice locations: row g of M is slice g's location.
    M = 0.1 .* reshape(1.0:12.0, 4, 3)
    @test P._mvt_cholesky_slices_logpdf(rows, B, 4.0, P._PerSlice(rows, M), F) ≈
        sum(logpdf(_mvt(4.0, M[j, :], F), B[j, :]) for j in 1:4)
    # One margin is the location-scale Student-t.
    @test P._mvt_cholesky_slices_logpdf(rows, B[:, 1:1], 5.0, [0.3], fill(2.0, 1, 1)) ≈
        sum(logpdf(TDist(5.0), (x - 0.3) / 2) - log(2) for x in B[:, 1])
    # No slices, or empty slices, have density zero.
    @test P._mvt_cholesky_slices_logpdf(rows, zeros(0, 3), 4.0, mu, F) == 0.0
    @test P._mvt_cholesky_slices_logpdf(rows, zeros(3, 0), 4.0, Float64[],
        zeros(0, 0)) ≈ 0.0
    # refused: nu is a positive finite number of degrees of freedom (distribution domain)
    for nu in (0.0, -1.0, Inf)
        @test_throws ArgumentError P._mvt_cholesky_slices_logpdf(rows, B, nu, mu, F)
    end
    # refused: the scale factor is lower triangular with a positive diagonal (distribution domain)
    err = try
        P._mvt_cholesky_slices_logpdf(rows, B, 3.0, mu, -F)
    catch e
        e
    end
    @test err isa ArgumentError && occursin("MvTDistCholesky", err.msg)
    @test_throws ArgumentError P._mvt_cholesky_slices_logpdf(rows, B, 3.0, mu, F')
    # refused: a scale matrix is symmetric positive definite (distribution domain)
    @test_throws ArgumentError P._mvt_slices_logpdf(rows, B, 3.0, mu, [1.0 0.5 0; 0 1 0; 0 0 1])
end

# Every slice-prior spelling below lowers through `_sl_check`: constrain and
# unconstrain round-trip, the prior and log-Jacobian match the oracle, and the
# native Enzyme Reverse gradient matches central differences.
_mvt_tau_L(nt) = logpdf(LKJCholesky(3, 2.0), Cholesky(LowerTriangular(nt.L))) +
    sum(logpdf.(Exponential(1), nt.tau)) + logpdf(Exponential(1), nt.s)

@testset "multivariate t slices: the correlated Student-t block" begin
    # BRM's law for a correlated Student-t group-level block: rows by level
    # position, a sampled degrees of freedom, scale `tau .* L`.
    r = _sl_check(:(begin
        tau[1:3] .~ Exponential.(1)
        L ~ LKJCholesky(3, 2.0)
        nu ~ Gamma(2.0, 10.0)
        eachrow(b[1:length(levels(k)), 1:3]) .~ MvTDistCholesky(nu, zeros(3), tau .* L)
        s ~ Exponential(1)
        v = rowsums(b)
        y .~ Normal.(v[k], s)
    end), nt -> _mvt_tau_L(nt) + logpdf(Gamma(2.0, 10.0), nt.nu) +
        _mvt_rows(nt.b, nt.nu, zeros(3), nt.tau .* nt.L))
    p = only(q for q in r.bound.array_parameters if q.name === :b)
    @test p.family === :mvt_cholesky_rows
    @test size(r.nt.b) == (3, 3)
    # Centered: the entries are the coordinates (column-major).
    names = coordinate_names(r.built.layout)
    i = findfirst(==(Symbol("b.1.1")), names)
    @test r.u[i:i + 8] == vec(r.nt.b)
end

@testset "multivariate t slices: columns, a scale matrix, a literal nu" begin
    r = _sl_check(:(begin
        tau[1:3] .~ Exponential.(1)
        L ~ LKJCholesky(3, 2.0)
        S = (tau .* L) * (tau .* L)'
        eachcol(B[1:3, levels(k)]) .~ MvTDist(4, [0.5, 0.0, -0.5], S)
        s ~ Exponential(1)
        v = colsums(B)
        y .~ Normal.(v[k], s)
    end), nt -> _mvt_tau_L(nt) +
        _mvt_rows(permutedims(nt.B), 4.0, [0.5, 0.0, -0.5], nt.tau .* nt.L))
    @test only(q for q in r.bound.array_parameters if q.name === :B).family ===
        :mvt_cols
end

@testset "multivariate t slices: per-slice locations and one vector" begin
    # `eachrow(M)` pairs row g of B with row g of M; `Ref` shares nu and F.
    _sl_check(:(begin
        tau[1:3] .~ Exponential.(1)
        L ~ LKJCholesky(3, 2.0)
        nu ~ Exponential(5)
        M[levels(k), 1:3] .~ Normal.(0, 1)
        eachrow(B[levels(k), 1:3]) .~ MvTDistCholesky.(Ref(nu), eachrow(M), Ref(tau .* L))
        s ~ Exponential(1)
        v = rowsums(B)
        y .~ Normal.(v[k], s)
    end), nt -> _mvt_tau_L(nt) + logpdf(Exponential(5), nt.nu) +
        sum(logpdf.(Normal(0, 1), nt.M)) +
        sum(logpdf(_mvt(nt.nu, nt.M[j, :], nt.tau .* nt.L), nt.B[j, :]) for j in 1:3))
    # One vector draws once (`~`).
    _sl_check(:(begin
        tau[1:3] .~ Exponential.(1)
        L ~ LKJCholesky(3, 2.0)
        nu ~ Exponential(5)
        b[1:3] ~ MvTDistCholesky(nu, [0.1, 0.2, 0.3], tau .* L)
        s ~ Exponential(1)
        y .~ Normal.(b[k], s)
    end), nt -> _mvt_tau_L(nt) + logpdf(Exponential(5), nt.nu) +
        logpdf(_mvt(nt.nu, [0.1, 0.2, 0.3], nt.tau .* nt.L), nt.b))
end

@testset "multivariate t slices: degrees of freedom as data" begin
    m = @rkppl begin
        tau[1:2] .~ Exponential.(1)
        L ~ LKJCholesky(2, 2.0)
        eachrow(b[1:length(levels(g)), 1:2]) .~ MvTDistCholesky(nu, zeros(2), tau .* L)
        s ~ Exponential(1)
        y .~ Normal.(b[g, 1] .+ b[g, 2] .* x, s)
    end
    g, x, y = [1, 2, 3, 1, 2], [0.1, -0.4, 0.8, 0.3, -1.0], [0.5, -0.2, 1.1, 0.0, 0.4]
    for nu in (1.5, 7.0)
        plan = m(; g, x, nu) | (; y)
        built = build_kernel(plan)
        u = _av_point(built.layout.total)
        nt = constrain(built.layout, u)
        prior = sum(logpdf.(Exponential(1), nt.tau)) +
            logpdf(LKJCholesky(2, 2.0), Cholesky(LowerTriangular(nt.L))) +
            logpdf(Exponential(1), nt.s) + _mvt_rows(nt.b, nu, zeros(2), nt.tau .* nt.L)
        @test _av_node(built, plan, :prior, u) ≈ prior
        _check_gradient(built.spec, plan, u)
    end
    # refused at runtime: data degrees of freedom must be positive (distribution domain)
    plan = m(; g, x, nu = -1.0) | (; y)
    built = build_kernel(plan)
    @test_throws ArgumentError _av_node(built, plan, :prior, _av_point(built.layout.total))
end

@testset "multivariate t slices: observed rows, per-slice densities and factors" begin
    Y = [0.3 -1.2; 2.1 0.7; -0.4 1.5; 0.2 -0.8]
    m = @rkppl begin
        tau[1:2] .~ Exponential.(1)
        L ~ LKJCholesky(2, 2.0)
        nu ~ Exponential(5)
        eachrow(Y[1:4, 1:2]) .~ MvTDistCholesky(nu, zeros(2), tau .* L)
    end
    plan = m() | (; Y)
    built = build_kernel(plan)
    u = _av_point(built.layout.total)
    nt = constrain(built.layout, u)
    rows = [logpdf(_mvt(nt.nu, zeros(2), nt.tau .* nt.L), Y[j, :]) for j in 1:4]
    @test _av_node(built, plan, :likelihood, u) ≈ sum(rows)
    pw = Base.invokelatest(prepare_query(built, plan, :pointwise), u)
    @test pw.Y ≈ rows
    _check_gradient(built.spec, plan, u)

    # A slice prior's density factors: one per slice, summing to its prior.
    m = @rkppl begin
        tau[1:2] .~ Exponential.(1)
        L ~ LKJCholesky(2, 2.0)
        nu ~ Exponential(5)
        eachrow(b[1:3, 1:2]) .~ MvTDistCholesky(nu, zeros(2), tau .* L)
    end
    plan = bind_data(m())
    built = build_kernel(plan)
    u = _av_point(built.layout.total)
    nt = constrain(built.layout, u)
    c = density_factors(built, plan)
    slices = select_factors(c; kind = :prior, site = :b)
    @test length(slices) == 3
    @test Base.invokelatest(prepare_query(built, plan, slices), u) ≈
        _mvt_rows(nt.b, nt.nu, zeros(2), nt.tau .* nt.L)

    # A joint density factor on a vector definition.
    m = @rkppl begin
        a ~ Normal(0, 1)
        nu ~ Exponential(5)
        d = [a, 2a, -a] .+ shift
        d ~ MvTDistCholesky(nu, zeros(3), F)
    end
    F = [1.0 0.0 0.0; 0.5 0.8 0.0; -0.3 0.2 1.4]
    plan = bind_data(m(; shift = [0.1, -0.2, 0.3], F))
    built = build_kernel(plan)
    u = _av_point(built.layout.total)
    nt = constrain(built.layout, u)
    d = [nt.a, 2nt.a, -nt.a] .+ [0.1, -0.2, 0.3]
    @test _av_node(built, plan, :prior, u) ≈ logpdf(Normal(0, 1), nt.a) +
        logpdf(Exponential(5), nt.nu) + logpdf(_mvt(nt.nu, zeros(3), F), d)
    _check_gradient(built.spec, plan, u)
end

@testset "multivariate t slices: prior draws" begin
    m = @rkppl begin
        L ~ LKJCholesky(2, 1.5)
        tau[1:2] .~ HalfNormal.(0.7)
        nu ~ Gamma(2.0, 10.0)
        eachrow(B[levels(group), 1:2]) .~ MvTDistCholesky(nu, zeros(2), tau .* L)
        eachcol(C[1:2, 1:3]) .~ MvTDist(3, [1.0, -1.0], [1.0 0.2; 0.2 0.5])
    end
    fit = m(; group = [2, 1, 1, 3])
    d = prepare_prior(fit)(Xoshiro(9))
    @test size(d.B) == (3, 2) && size(d.C) == (2, 3)
    @test d.nu > 0 && all(isfinite, d.B) && all(isfinite, d.C)
    p = bind_data(fit)
    @test constrain(assign_layout(p), unconstrain(assign_layout(p), d)).B ≈ d.B
end

@testset "multivariate t slices: fail closed" begin
    lowerm(ast) = lower_rkppl(ast, (:y, :k); mod = SliceModels, conditioned = (:y, :k))
    bindm(ast) = bind_data(lowerm(ast), Dict{Symbol,ColumnData}(
        :y => _av_y(), :k => _SL_K))
    prog(decl) = :(begin
        N[levels(k), 1:1] .~ Exponential.(1)
        $decl
        y .~ Normal.(B[k, 1], 1)
    end)
    I2 = :([1.0 0.0; 0.0 1.0])
    # The base program lowers and binds.
    @test bindm(prog(:(eachrow(B[levels(k), 1:2]) .~ MvTDistCholesky(3, zeros(2),
        $I2)))) isa StructuralPlan
    # refused: degrees of freedom are positive (distribution domain).
    _sl_refuses(ContractValidationError, () -> bindm(prog(:(eachrow(B[levels(k),
        1:2]) .~ MvTDistCholesky(0, zeros(2), $I2)))),
        "degrees of freedom are positive")
    # refused: degrees of freedom are finite; an infinite nu is the
    # multivariate normal, its own family (distribution domain).
    _sl_refuses(SurfaceLoweringError, () -> lowerm(prog(:(eachrow(B[levels(k),
        1:2]) .~ MvTDist($(Inf), zeros(2), $I2)))), "must be finite")
    # refused: one degrees of freedom shared by every slice; only the
    # location varies per slice (not built: a per-slice nu).
    _sl_refuses(ContractValidationError, () -> bindm(prog(:(eachrow(B[levels(k),
        1:2]) .~ MvTDistCholesky.(eachrow(N), Ref(zeros(2)), Ref($I2))))),
        "is shared by every slice")
    # refused: a statically known location of the wrong length (shape contract).
    _sl_refuses(ContractValidationError, () -> bindm(prog(:(eachrow(B[levels(k),
        1:2]) .~ MvTDist(3, zeros(3), $I2)))), "slice(s) of length 2")
    # refused: the multivariate t takes (nu, location, scale) (surface grammar).
    _sl_refuses(SurfaceLoweringError, () -> lowerm(prog(:(eachrow(B[levels(k),
        1:2]) .~ MvTDistCholesky(zeros(2), $I2)))),
        "takes (degrees of freedom, location vector, scale Cholesky factor)")
    # refused: one vector is one draw, `~` not `.~` (surface grammar).
    _sl_refuses(SurfaceLoweringError, () -> lowerm(:(begin
        b[1:2] .~ MvTDistCholesky(3, zeros(2), [1.0 0.0; 0.0 1.0])
        y .~ Normal.(b[k], 1)
    end)), "is one draw of the multivariate `MvTDistCholesky`")
end

@testset "multivariate t slices: degrees of freedom as a definition" begin
    _sl_check(:(begin
        tau[1:3] .~ Exponential.(1)
        L ~ LKJCholesky(3, 2.0)
        nu0 ~ Exponential(5)
        nu = nu0 + 2
        eachrow(b[levels(k), 1:3]) .~ MvTDistCholesky(nu, zeros(3), tau .* L)
        s ~ Exponential(1)
        v = rowsums(b)
        y .~ Normal.(v[k], s)
    end), nt -> _mvt_tau_L(nt) + logpdf(Exponential(5), nt.nu0) +
        _mvt_rows(nt.b, nt.nu0 + 2, zeros(3), nt.tau .* nt.L))
end

@testset "multivariate t slices: one row per level in a @plate" begin
    # `b[j, :] ~ D` and `b[j, 1:3] ~ D` in a level plate are the row
    # statement `eachrow(b[levels(k), 1:3]) .~ D` (`_canon`: test_corpus.jl).
    canon(ex) = sprint(_canon, lower_rkppl(ex, (:y, :k); mod = SliceModels,
        conditioned = (:y, :k)))
    whole(scale, D) = quote
        tau[1:3] .~ Exponential.(1)
        L ~ LKJCholesky(3, 2.0)
        $scale
        nu ~ Gamma(2.0, 10.0)
        eachrow(b[levels(k), 1:3]) .~ $D
        s ~ Exponential(1)
        v = rowsums(b)
        y .~ Normal.(v[k], s)
    end
    plated(scale, D, row) = quote
        tau[1:3] .~ Exponential.(1)
        L ~ LKJCholesky(3, 2.0)
        $scale
        nu ~ Gamma(2.0, 10.0)
        @plate for j in levels(k)
            $row ~ $D
        end
        s ~ Exponential(1)
        v = rowsums(b)
        y .~ Normal.(v[k], s)
    end
    for (scale, D) in ((:(F = tau .* L), :(MvTDistCholesky(nu, zeros(3), F))),
            (:(S = (tau .* L) * (tau .* L)'), :(MvTDist(nu, zeros(3), S))))
        reference = canon(whole(scale, D))
        @test canon(plated(scale, D, :(b[j, :]))) == reference
        @test canon(plated(scale, D, :(b[j, 1:3]))) == reference
    end
end

@testset "multivariate t slices: computed arguments are named definitions" begin
    # A computed argument binds to a definition named after the declaration
    # and the argument's role (`_hoist_prior_args!`).
    canon(D) = sprint(_canon, lower_rkppl(:(begin
        tau[1:2] .~ Exponential.(1)
        L ~ LKJCholesky(2, 2.0)
        nu0 ~ Exponential(5)
        c ~ Normal(0, 1)
        eachrow(b[levels(k), 1:2]) .~ $D
        s ~ Exponential(1)
        y .~ Normal.(b[k, 1], s)
    end), (:y, :k); mod = SliceModels, conditioned = (:y, :k)))
    factor = canon(:(MvTDistCholesky(nu0 + 2, c .* [1.0, 2.0], tau .* L)))
    @test all(n -> occursin(n, factor), (":b_nu", ":b_location", ":b_factor"))
    scale = canon(:(MvTDist(nu0 + 2, c .* [1.0, 2.0], (tau .* L) * (tau .* L)')))
    @test all(n -> occursin(n, scale), (":b_nu", ":b_location", ":b_scale"))
end
