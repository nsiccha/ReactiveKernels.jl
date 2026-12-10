using DifferentiationInterface
using Enzyme
using ReactiveKernels
using Test

isdefined(@__MODULE__, :GuardedNormalizers) || include("fixtures/guarded_normalizers.jl")

@testset "data-only work inside parameter-support endpoint arms" begin
    G = GuardedNormalizers
    for family in (:NB2, :NB1, :Gamma, :Beta, :StudentT, :ZIP, :Hurdle, :BetaBinomial)
        @testset "$family, $n observations" for n in (3, 17)
            f = G.fixture(family, n)
            original = deepcopy(f.data)
            k = G.build(f)
            y = f.data.y
            lg = G.loggamma
            if family === :NB2
                # The count-only plate sum folds to a single log normalizer.
                normalizer = -sum(lg, y .+ 1.0)
                @test any(k.plan.recipes) do r
                    r.op isa ReactiveKernels._BoundConstant &&
                        r.op.value isa Real && isapprox(r.op.value, normalizer)
                end
            else
                caches = [r.op.value for r in k.plan.recipes if
                    r.op isa ReactiveKernels._BoundConstant &&
                    startswith(String(only(r.outputs).name), "bound_plate_")]
                terms = family === :Gamma ? (log.(y),) :
                    family === :Beta ? (log.(y), log1p.(-y)) :
                    family === :StudentT ?
                        (lg.((f.data.df .+ 1) ./ 2) .- lg.(f.data.df ./ 2) .-
                         0.5 .* log.(f.data.df .* pi),) :
                    family === :BetaBinomial ?
                        (lg.(f.data.trials .+ 1.0) .- lg.(y .+ 1.0) .-
                         lg.(f.data.trials .- y .+ 1.0),) : (lg.(y .+ 1.0),)
                for term in terms
                    @test any(v -> v isa AbstractVector && length(v) == n &&
                              (isapprox(v, term) || isapprox(v, -term)), caches)
                end
            end
            uninferred = Base.invokelatest(ReactiveKernels._uninferred_values,
                                           k, (Vector{Float64},))
            @test length(uninferred) == 0
            for u in ([0.3, -0.2, 0.7], [-0.4, 0.5, -0.3])
                @test Base.invokelatest(k, u) ≈ f.oracle(u) rtol=2e-12
                ad = Base.invokelatest(prepare_ad, k,
                    AutoEnzyme(; mode = Enzyme.Reverse), u; active = :unconstrained)
                value, gradient = Base.invokelatest(ad_value_and_gradient!, ad, similar(u), u)
                @test value ≈ f.oracle(u) rtol=2e-12
                @test gradient ≈ G.findiff(f.oracle, u) rtol=2e-5 atol=2e-7
            end
            @test f.data == original
        end
        @testset "$family support guard" begin
            f = G.fixture(family, 3; raw_nuisance = true)
            k = G.build(f)
            valid = [0.3, -0.2, 0.7]
            invalid = [0.3, -0.2, -0.2]
            @test Base.invokelatest(k, valid) ≈ f.oracle(valid) rtol=2e-12
            @test Base.invokelatest(k, invalid) == -Inf
            ad = Base.invokelatest(prepare_ad, k,
                AutoEnzyme(; mode = Enzyme.Reverse), valid; active = :unconstrained)
            value, gradient = Base.invokelatest(ad_value_and_gradient!, ad,
                                               similar(invalid), invalid)
            @test value == -Inf
            @test gradient ≈ -invalid
        end
    end
end

function _loop_ast_summary(k)
    per_cell = Dict{String,Int}()
    simd_per_cell = Dict{String,Int}()
    once_init = Dict{String,Int}()
    per_cell_lhs = String[]
    has_arm_ready = Ref(false)
    function bump!(d, f)
        s = string(f)
        for kw in ("logbeta", "loggamma", "_input_check")
            if endswith(s, kw) || endswith(s, "." * kw)
                d[kw] = get(d, kw, 0) + 1
            end
        end
    end
    function walk(node, in_loop::Bool, in_simd::Bool, in_once::Bool)
        node isa Expr || return
        if Meta.isexpr(node, :call) && !isempty(node.args) &&
                node.args[1] isa ReactiveKernels._PlateProgram
            walk(node.args[1].ast, false, false, false)
            return
        end
        if Meta.isexpr(node, :if, 2)
            cond = node.args[1]
            if Meta.isexpr(cond, :call, 2) && cond.args[1] == GlobalRef(Base, :!) &&
                    cond.args[2] isa Symbol && startswith(String(cond.args[2]), "##arm_ready#")
                has_arm_ready[] = true
                walk(node.args[2], in_loop, in_simd, true)
                return
            end
        end
        is_for = node.head === :for
        now_loop = in_loop || is_for || node.head === :while
        now_simd = in_simd || (is_for && occursin("simd_outer_range", string(node.args[1])))
        if now_loop && !in_once && Meta.isexpr(node, :(=), 2) && node.args[1] isa Symbol
            push!(per_cell_lhs, String(node.args[1]))
        end
        if now_loop && Meta.isexpr(node, :call) && !isempty(node.args)
            bump!(in_once ? once_init : per_cell, node.args[1])
            now_simd && !in_once && bump!(simd_per_cell, node.args[1])
        end
        for a in node.args
            walk(a, now_loop, now_simd, in_once)
        end
    end
    walk(code_expr(k), false, false, false)
    (; per_cell, simd_per_cell, once_init, per_cell_lhs, has_arm_ready = has_arm_ready[])
end

@testset "shared parameter-only normalizers hoist for StudentT, Gamma, and Weibull" begin
    G = GuardedNormalizers
    D = G.Distributions
    RKPPL = G.ReactiveKernelsPPL
    n = 23
    x = [0.2 * mod(i, 7) - 0.6 for i in 1:n]
    g = [mod1(i, 4) for i in 1:n]
    y_real = [0.5 * sin(0.3 * i) + 0.1 * i - 1.0 for i in 1:n]
    y_pos = [0.3 + 0.4 * mod(i, 5) + 0.05 * i for i in 1:n]

    function build_posterior(ast, data)
        values = Dict{Symbol,Any}(pairs(data))
        plan = RKPPL.bind_data(RKPPL.lower_rkppl(ast, values; conditioned = (:y,)), values)
        built = RKPPL.build_kernel(plan)
        (; plan, built, sampler = RKPPL.prepare_query(built, plan, :sampler),
         posterior = RKPPL._prepare_wants(built, plan, (:posterior,)))
    end

    function check_primal_and_grad(k, oracle, u)
        @test Base.invokelatest(k, u) ≈ oracle(u) rtol = 1e-12
        ad = Base.invokelatest(prepare_ad, k,
            AutoEnzyme(; mode = Enzyme.Reverse), u; active = :unconstrained)
        val, grad = Base.invokelatest(ad_value_and_gradient!, ad, similar(u), u)
        @test val ≈ oracle(u) rtol = 1e-12
        @test grad ≈ G.findiff(oracle, u) rtol = 2e-5 atol = 2e-7
    end

    # Shared-nu StudentT (linear A8, hierarchical gather C3, exp-location D1)
    # hoists logbeta / log(nu) / log(sigma) out of the row loop.
    st_linear = quote
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        sigma ~ Exponential(1.0)
        nu ~ Gamma(2, 0.1)
        y .~ StudentT.(nu, a .+ b .* x, sigma)
    end
    st_hier = quote
        m ~ Normal(0, 5)
        t ~ Exponential(1.0)
        b ~ Normal(0, 2)
        sigma ~ Exponential(1.0)
        nu ~ Gamma(2, 0.1)
        alpha[levels(g)] .~ Normal.(m, t)
        y .~ StudentT.(nu, alpha[g] .+ b .* x, sigma)
    end
    st_exp = quote
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        sigma ~ Exponential(1.0)
        nu ~ Gamma(2, 0.1)
        y .~ StudentT.(nu, exp.(a .+ b .* x), sigma)
    end
    st_raw = quote
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        sigma ~ Normal(0, 1)
        nu ~ Normal(0, 1)
        y .~ StudentT.(nu, a .+ b .* x, sigma)
    end
    st_per_row = quote
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        sigma ~ Exponential(1.0)
        nu = exp.(1.0 .+ 0.2 .* x .+ 0.1 .* a)
        y .~ StudentT.(nu, a .+ b .* x, sigma)
    end
    gamma_shared = quote
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        shape ~ Exponential(1.0)
        y .~ Gamma.(shape, exp.(a .+ b .* x) ./ shape)
    end
    weibull_shared = quote
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        k ~ LogNormal(0.0, 0.3)
        y .~ Weibull.(k, exp.(a .+ b .* x))
    end

    for (label, ast, mu_fn) in (
        ("StudentT linear", st_linear, u -> u[1] .+ u[2] .* x),
        ("StudentT exp-location", st_exp, u -> exp.(u[1] .+ u[2] .* x)),
    )
        @testset "$label" begin
            res = build_posterior(ast, (; x, y = y_real))
            summary = _loop_ast_summary(res.posterior)
            @test get(summary.per_cell, "logbeta", 0) == 0
            @test get(summary.simd_per_cell, "_input_check", 0) == 0
            @test !any(s -> occursin("log_beta", s), summary.per_cell_lhs)
            oracle = u -> begin
                mu = mu_fn(u)
                sigma, nu = exp(u[3]), exp(u[4])
                sum(D.logpdf.(D.LocationScale.(mu, sigma, D.TDist(nu)), y_real)) +
                    D.logpdf(D.Normal(0, 5), u[1]) + D.logpdf(D.Normal(0, 2), u[2]) +
                    D.logpdf(D.Exponential(1.0), sigma) + u[3] +
                    D.logpdf(D.Gamma(2, 0.1), nu) + u[4]
            end
            check_primal_and_grad(res.sampler, oracle, [0.2, -0.3, 0.1, 1.4])
        end
    end

    @testset "StudentT hierarchical gather (alpha[g])" begin
        res = build_posterior(st_hier, (; x, g, y = y_real))
        summary = _loop_ast_summary(res.posterior)
        @test get(summary.simd_per_cell, "logbeta", 0) == 0
        @test get(summary.simd_per_cell, "_input_check", 0) == 0
        oracle = u -> begin
            m, log_t, b, log_sigma, log_nu = u[1], u[2], u[3], u[4], u[5]
            alpha = u[6:9]
            t, sigma, nu = exp(log_t), exp(log_sigma), exp(log_nu)
            mu = alpha[g] .+ b .* x
            sum(D.logpdf.(D.LocationScale.(mu, sigma, D.TDist(nu)), y_real)) +
                sum(D.logpdf.(D.Normal(m, t), alpha)) +
                D.logpdf(D.Normal(0, 5), m) +
                D.logpdf(D.Exponential(1.0), t) + log_t +
                D.logpdf(D.Normal(0, 2), b) +
                D.logpdf(D.Exponential(1.0), sigma) + log_sigma +
                D.logpdf(D.Gamma(2, 0.1), nu) + log_nu
        end
        check_primal_and_grad(res.sampler, oracle, [0.1, -0.2, 0.3, 0.15, 1.2, -0.4, 0.2, 0.5, -0.1])
    end

    # Raw nuisance StudentT: invalid nu <= 0, sigma <= 0, and empty y.
    @testset "StudentT raw support guards and empty plate" begin
        res = build_posterior(st_raw, (; x, y = y_real))
        oracle = u -> sum(D.logpdf.(D.LocationScale.(u[1] .+ u[2] .* x, u[3], D.TDist(u[4])),
                                    y_real)) +
            D.logpdf(D.Normal(0, 5), u[1]) + D.logpdf(D.Normal(0, 2), u[2]) +
            D.logpdf(D.Normal(0, 1), u[3]) + D.logpdf(D.Normal(0, 1), u[4])
        u_ok = [0.2, -0.3, 1.2, 4.5]
        check_primal_and_grad(res.sampler, oracle, u_ok)
        ad = Base.invokelatest(prepare_ad, res.sampler,
            AutoEnzyme(; mode = Enzyme.Reverse), u_ok; active = :unconstrained)
        for u_bad in ([0.2, -0.3, -0.5, 4.5], [0.2, -0.3, 1.2, -0.5], [0.2, -0.3, 0.0, 0.0])
            val, grad = Base.invokelatest(ad_value_and_gradient!, ad, similar(u_bad), u_bad)
            @test val == -Inf
            @test grad ≈ [-u_bad[1] / 25, -u_bad[2] / 4, -u_bad[3], -u_bad[4]]
        end
        res_empty = build_posterior(st_raw, (; x = Float64[], y = Float64[]))
        for u_bad in ([0.2, -0.3, -0.5, 4.5], [0.2, -0.3, 1.2, -0.5])
            expected_prior = D.logpdf(D.Normal(0, 5), u_bad[1]) +
                D.logpdf(D.Normal(0, 2), u_bad[2]) +
                D.logpdf(D.Normal(0, 1), u_bad[3]) + D.logpdf(D.Normal(0, 1), u_bad[4])
            @test Base.invokelatest(res_empty.sampler, u_bad) ≈ expected_prior rtol = 1e-12
        end
    end

    # Per-row nu StudentT keeps its per-row normalizer and exact primal+grad.
    @testset "StudentT per-row nu keeps per-row normalizer" begin
        res = build_posterior(st_per_row, (; x, y = y_real))
        summary = _loop_ast_summary(res.posterior)
        @test any(s -> occursin("log_beta", s), summary.per_cell_lhs)
        oracle = u -> begin
            nu = exp.(1.0 .+ 0.2 .* x .+ 0.1 .* u[1])
            sigma = exp(u[3])
            sum(D.logpdf.(D.LocationScale.(u[1] .+ u[2] .* x, sigma, D.TDist.(nu)), y_real)) +
                D.logpdf(D.Normal(0, 5), u[1]) + D.logpdf(D.Normal(0, 2), u[2]) +
                D.logpdf(D.Exponential(1.0), sigma) + u[3]
        end
        check_primal_and_grad(res.sampler, oracle, [0.2, -0.3, 0.1])
    end

    # Gamma and Weibull with shared shape hoist normalizers via arm_ready.
    @testset "Gamma shared shape hoists loggamma and log(shape)" begin
        res = build_posterior(gamma_shared, (; x, y = y_pos))
        summary = _loop_ast_summary(res.posterior)
        @test summary.has_arm_ready
        @test get(summary.per_cell, "loggamma", 0) == 0
        @test get(summary.per_cell, "_input_check", 0) == 0
        @test !any(s -> occursin("log_shape_gamma", s), summary.per_cell_lhs)
        oracle = u -> begin
            shape = exp(u[3])
            sum(D.logpdf.(D.Gamma.(shape, exp.(u[1] .+ u[2] .* x) ./ shape), y_pos)) +
                D.logpdf(D.Normal(0, 5), u[1]) + D.logpdf(D.Normal(0, 2), u[2]) +
                D.logpdf(D.Exponential(1.0), shape) + u[3]
        end
        check_primal_and_grad(res.sampler, oracle, [0.2, -0.15, 0.8])
    end

    @testset "Weibull shared shape hoists log(k) and density_k" begin
        res = build_posterior(weibull_shared, (; x, y = y_pos))
        summary = _loop_ast_summary(res.posterior)
        @test summary.has_arm_ready
        @test get(summary.per_cell, "_input_check", 0) == 0
        @test !any(s -> occursin("density_k", s), summary.per_cell_lhs)
        oracle = u -> begin
            k = exp(u[3])
            sum(D.logpdf.(D.Weibull.(k, exp.(u[1] .+ u[2] .* x)), y_pos)) +
                D.logpdf(D.Normal(0, 5), u[1]) + D.logpdf(D.Normal(0, 2), u[2]) +
                D.logpdf(D.LogNormal(0.0, 0.3), k) + u[3]
        end
        check_primal_and_grad(res.sampler, oracle, [0.2, -0.15, 0.6])
    end
end
