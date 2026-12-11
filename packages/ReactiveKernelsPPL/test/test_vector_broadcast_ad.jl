module VectorBroadcastADChecks
using Test, ReactiveKernels, ReactiveKernelsPPL, LinearAlgebra, Enzyme
using DifferentiationInterface: AutoEnzyme
import Distributions as D

recipe_count(spec::KernelSpec) = recipe_count(spec.graph)
recipe_count(graph) = sum(graph.recipes; init=0) do recipe
    1 + (recipe_kind(recipe) === :plate ? recipe_count(plate_body(recipe)) : 0)
end
expression_count(ex) = ex isa Expr ? 1 + sum(expression_count, ex.args; init=0) : 0

@testset "vector observation ordinary reverse derivatives" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        mu1 = a .+ x
        eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(
            eachrow(hcat(mu1, mu2)), Ref(L))
    end
    S = [1.4 0.2; 0.2 0.8]
    L = Matrix(cholesky(S).L)
    u = [0.3]
    for nonallocating in (false, true)
        body_sizes = Tuple{Int,Int}[]
        for n in (0, 1, 3, 17)
            x, mu2 = fill(0.1, n), fill(-0.2, n)
            y1, y2 = fill(0.5, n), fill(0.7, n)
            plan = model(;x, mu2, L) | (;y1, y2)
            built = build_kernel(plan)
            sampler = prepare_sampler(built, plan, u;
                backend=AutoEnzyme(;mode=Enzyme.Reverse), nonallocating)
            push!(body_sizes, (recipe_count(built.spec),
                expression_count(ReactiveKernels.code_expr(sampler.kernel))))
            value, gradient = sampler_value_and_gradient!(sampler, zeros(1), u)
            residual = [0.5 - (u[1] + 0.1), 0.7 - (-0.2)]
            @test value ≈ D.logpdf(D.Normal(), u[1]) +
                n * D.logpdf(D.MvNormal([u[1]+0.1, -0.2], S), [0.5, 0.7])
            @test only(gradient) ≈ -u[1] + n * first(S \ residual)
        end
        # The graph and native emitted program retain one observation body as
        # the data domain grows. Backend machine-code optimization is separate.
        @test all(==(body_sizes[2]), body_sizes[3:end])
    end

    categorical = @rkppl begin
        a ~ Normal(0, 1)
        p = [exp(a) / (1 + exp(a)), 1 / (1 + exp(a))]
        y .~ Categorical.(Ref(p))
    end
    categorical_scalars = @rkppl begin
        a ~ Normal(0, 1)
        p1 = exp(a) / (1 + exp(a))
        p2 = 1 / (1 + exp(a))
        y .~ Categorical.(p1, p2)
    end
    for nonallocating in (false, true),
            model in (categorical, categorical_scalars), y in (Int[], [1, 2, 1, 1])
        plan = model() | (;y)
        built = build_kernel(plan)
        sampler = prepare_sampler(built, plan, u;
            backend=AutoEnzyme(;mode=Enzyme.Reverse), nonallocating)
        value, gradient = sampler_value_and_gradient!(sampler, zeros(1), u)
        p = exp(u[1]) / (1 + exp(u[1]))
        n1, n2 = count(==(1), y), count(==(2), y)
        @test value ≈ D.logpdf(D.Normal(), u[1]) + n1*log(p) + n2*log1p(-p)
        @test only(gradient) ≈ -u[1] + n1 - length(y) * p
    end

    correlated = @rkppl begin
        a ~ Normal(0, 1)
        sd[1:2] .~ Exponential.(1)
        C ~ LKJCholesky(2, 2)
        F = sd .* C
        mu1 = a .+ x
        mu2 = zero.(x)
        eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(
            eachrow(hcat(mu1, mu2)), Ref(F))
    end
    x, y1, y2 = [0.1, -0.2], [0.4, -0.1], [0.2, 0.5]
    plan = correlated(;x) | (;y1, y2)
    built = build_kernel(plan)
    q = (;a=0.3, sd=[1.1, 0.9], C=[1.0 0.0; 0.2 sqrt(0.96)])
    u = unconstrain(built.layout, q)
    F = q.sd .* q.C
    likelihood = prepare_query(built, plan, :likelihood)
    @test Base.invokelatest(likelihood, u) ≈
        sum(D.logpdf(D.MvNormal([q.a+x[i], 0.0], F*F'), [y1[i], y2[i]])
            for i in eachindex(x))
    primal = prepare_query(built, plan, :sampler)
    h = cbrt(eps(Float64))
    fd = [(Base.invokelatest(primal, u+h*e)-Base.invokelatest(primal, u-h*e))/(2h)
        for e in eachcol(Matrix{Float64}(I, length(u), length(u)))]
    for nonallocating in (false, true)
        sampler = prepare_sampler(built, plan, u;
            backend=AutoEnzyme(;mode=Enzyme.Reverse), nonallocating)
        value, gradient = sampler_value_and_gradient!(sampler, zero(u), u)
        @test value ≈ Base.invokelatest(primal, u)
        @test gradient ≈ fd rtol=5e-6 atol=5e-6
    end
end

@testset "shared covariance reverse AD allocates nothing per row and preserves row-varying AD" begin
    backend = AutoEnzyme(;mode=Enzyme.Reverse)
    h = cbrt(eps(Float64))

    correlated_cov = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        sd[1:2] .~ Exponential.(1)
        C ~ LKJCholesky(2, 2)
        F = sd .* C
        S = F * F'
        mu1 = a .+ x
        mu2 = b .* x
        eachrow(hcat(y1, y2)) .~ MvNormal.(eachrow(hcat(mu1, mu2)), Ref(S))
    end
    correlated_chol = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        sd[1:2] .~ Exponential.(1)
        C ~ LKJCholesky(2, 2)
        F = sd .* C
        mu1 = a .+ x
        mu2 = b .* x
        eachrow(Y) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(F))
    end
    data_cov_ref = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        mu1 = a .+ x
        mu2 = b .* x
        eachrow(hcat(y1, y2)) .~ MvNormal.(eachrow(hcat(mu1, mu2)), Ref(S))
    end
    data_chol_ref = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        mu1 = a .+ x
        mu2 = b .* x
        eachrow(Y) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
    end
    data_cov_count1 = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        mu1 = a .+ x
        mu2 = b .* x
        eachrow(Y) .~ MvNormal.(eachrow(hcat(mu1, mu2)), Ss)
    end
    undotted_cov = @rkppl begin
        a ~ Normal(0, 1)
        sd[1:2] .~ Exponential.(1)
        C ~ LKJCholesky(2, 2)
        F = sd .* C
        S = F * F'
        eachrow(Y) .~ MvNormal([a, -0.2], S)
    end

    S_fixed = [1.4 0.2; 0.2 0.8]
    L_fixed = Matrix(cholesky(S_fixed).L)
    for (label, m, make_plan, check_nonalloc_true) in (
            ("shared_cov", correlated_cov,
                (mod, n) -> let x = collect(range(-1.0, 1.0, length=n))
                    mod(; x) | (; y1 = 0.4 .* x .+ 0.1, y2 = -0.2 .* x .+ 0.3)
                end, true),
            ("shared_data_cov", data_cov_ref,
                (mod, n) -> let x = collect(range(-1.0, 1.0, length=n))
                    mod(; x, S = S_fixed) | (; y1 = 0.4 .* x .+ 0.1, y2 = -0.2 .* x .+ 0.3)
                end, true),
            ("shared_data_chol", data_chol_ref,
                (mod, n) -> let x = collect(range(-1.0, 1.0, length=n))
                    mod(; x, L = L_fixed) | (; Y = hcat(0.4 .* x .+ 0.1, -0.2 .* x .+ 0.3))
                end, true),
            ("shared_chol", correlated_chol,
                (mod, n) -> let x = collect(range(-1.0, 1.0, length=n))
                    mod(; x) | (; Y = hcat(0.4 .* x .+ 0.1, -0.2 .* x .+ 0.3))
                end, true),
            ("count1_cov", data_cov_count1,
                (mod, n) -> let x = collect(range(-1.0, 1.0, length=n))
                    mod(; x, Ss = [S_fixed]) | (; Y = hcat(0.4 .* x .+ 0.1, -0.2 .* x .+ 0.3))
                end, true),
            ("undotted_cov", undotted_cov,
                (mod, n) -> let x = collect(range(-1.0, 1.0, length=n))
                    mod() | (; Y = hcat(0.4 .* x .+ 0.1, -0.2 .* x .+ 0.3))
                end, true))
        plan40 = make_plan(m, 40)
        plan400 = make_plan(m, 400)
        built = build_kernel(plan40)
        u = fill(0.15, built.layout.total)
        primal = prepare_query(built, plan40, :sampler)
        fd = [(Base.invokelatest(primal, u + h * e) -
               Base.invokelatest(primal, u - h * e)) / (2h)
            for e in eachcol(Matrix{Float64}(I, length(u), length(u)))]
        allocs = Int[]
        for nonallocating in (check_nonalloc_true ? (false, true) : (false,))
            sampler = prepare_sampler(built, plan40, u; backend, nonallocating)
            g = zero(u)
            val, _ = sampler_value_and_gradient!(sampler, g, u)
            sampler_value_and_gradient!(sampler, g, u)
            @test val ≈ Base.invokelatest(primal, u)
            @test g ≈ fd rtol=5e-6 atol=5e-6
            if nonallocating
                push!(allocs, @allocated sampler_value_and_gradient!(sampler, g, u))
            end
        end
        if check_nonalloc_true
            sampler400 = prepare_sampler(built, plan400, u; backend, nonallocating=true)
            g400 = zero(u)
            sampler_value_and_gradient!(sampler400, g400, u)
            sampler_value_and_gradient!(sampler400, g400, u)
            push!(allocs, @allocated sampler_value_and_gradient!(sampler400, g400, u))
        end
        # Strictly zero bytes per row in the non-allocating gradient: total
        # allocations are identical at n = 40 and n = 400.
        @test allocs[2] == allocs[1]
    end

    # Row-varying covariances still differentiate accurately.
    Ss = [[1.4 0.2; 0.2 0.8], [2.0 -0.3; -0.3 1.1], [0.9 0.1; 0.1 1.6]]
    x3 = [-0.4, 0.1, 0.6]
    Y3 = [0.2 -0.1; 0.5 0.3; -0.2 0.4]
    plan_v = data_cov_count1(; x = x3, Ss) | (; Y = Y3)
    built_v = build_kernel(plan_v)
    u_v = [0.25, -0.35]
    primal_v = prepare_query(built_v, plan_v, :sampler)
    fd_v = [(Base.invokelatest(primal_v, u_v + h * e) -
             Base.invokelatest(primal_v, u_v - h * e)) / (2h)
        for e in eachcol(Matrix{Float64}(I, length(u_v), length(u_v)))]
    for nonallocating in (false, true)
        sampler_v = prepare_sampler(built_v, plan_v, u_v; backend, nonallocating)
        g_v = zero(u_v)
        val_v, _ = sampler_value_and_gradient!(sampler_v, g_v, u_v)
        @test val_v ≈ D.logpdf(D.Normal(), u_v[1]) + D.logpdf(D.Normal(), u_v[2]) +
            sum(D.logpdf(D.MvNormal([u_v[1] + x3[i], u_v[2] * x3[i]], Ss[i]), Y3[i, :]) for i in 1:3)
        @test g_v ≈ fd_v rtol=5e-6 atol=5e-6
    end
end
end
