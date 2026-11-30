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
    body_sizes = Tuple{Int,Int}[]
    for n in (0, 1, 3, 17)
        x, mu2 = fill(0.1, n), fill(-0.2, n)
        y1, y2 = fill(0.5, n), fill(0.7, n)
        plan = model(;x, mu2, L) | (;y1, y2)
        built = build_kernel(plan)
        sampler = prepare_sampler(built, plan, u;
            backend=AutoEnzyme(;mode=Enzyme.Reverse), nonallocating=false)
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
    for model in (categorical, categorical_scalars), y in (Int[], [1, 2, 1, 1])
        plan = model() | (;y)
        built = build_kernel(plan)
        sampler = prepare_sampler(built, plan, u;
            backend=AutoEnzyme(;mode=Enzyme.Reverse), nonallocating=false)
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
    sampler = prepare_sampler(built, plan, u;
        backend=AutoEnzyme(;mode=Enzyme.Reverse), nonallocating=false)
    value, gradient = sampler_value_and_gradient!(sampler, zero(u), u)
    primal = prepare_query(built, plan, :sampler)
    h = cbrt(eps(Float64))
    fd = [(Base.invokelatest(primal, u+h*e)-Base.invokelatest(primal, u-h*e))/(2h)
        for e in eachcol(Matrix{Float64}(I, length(u), length(u)))]
    @test value ≈ Base.invokelatest(primal, u)
    @test gradient ≈ fd rtol=5e-6 atol=5e-6
end
end
