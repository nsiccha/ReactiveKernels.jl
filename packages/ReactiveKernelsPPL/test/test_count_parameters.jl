module CountParameterTests
# Poisson and NegativeBinomial declarations hold integer state of unbounded
# support. Their values travel beside the real vector like those of the finite
# integer laws (`test_integer_parameters.jl`); summing one out or drawing it
# from its exact conditional enumerates its support and needs a finite one.
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme
using DifferentiationInterface: AutoEnzyme

exprnodes(x) = 1
exprnodes(x::Expr) = 1 + sum(exprnodes, x.args; init=0)
central(f, u; h = 1e-6) = [(f(u .+ h .* (1:length(u) .== i)) -
    f(u .- h .* (1:length(u) .== i))) / 2h for i in eachindex(u)]
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

const POISSON = @rkppl begin
    lam ~ Gamma(2, 1)
    k ~ Poisson(lam)
    y .~ Normal.(k, 1.0)
end

@testset "a Poisson count is integer state" begin
    plan = POISSON() | (; y = [1.2, 2.1])
    built = build_kernel(plan)
    @test built.layout.total == 1
    q = prepare_query(built, plan, :sampler)
    u = [0.4]
    lam = exp(only(u))
    for k in (0, 3, 40, -1)
        expected = logpdf(Gamma(2, 1), lam) + logpdf(Poisson(lam), k) +
            sum(logpdf.(Normal(k, 1), [1.2, 2.1])) + only(u)
        @test q(u, (; k)) ≈ expected
    end
    @test q(u, (; k = -1)) == -Inf
    @test_throws ArgumentError q(u, (; k = 1.5))
    @test constrain(built.layout, u, (; k = 3)).k === 3
    @test unconstrain(built.layout, (; lam, k = 3)) ≈ u
    @test restore_draws(built.layout, hcat(u, u); discrete = [(; k = 1), (; k = 7)]).k == [1, 7]
    # The observation's law given the count.
    @test mean.(predictive_laws(prepare_predictive(built, plan), u, (; k = 4)).y) == [4.0, 4.0]
    # Ordinary reverse derivative with respect to the real coordinates.
    sampler = prepare_sampler(built, plan, u; backend = BACKEND, discrete = (; k = 3))
    value, gradient = sampler_value_and_gradient!(sampler, zeros(1), u)
    @test value ≈ q(u, (; k = 3))
    @test only(gradient) ≈ 2 + 3 - 2lam
    sampler.discrete = (; k = 9)
    @test only(last(sampler_value_and_gradient!(sampler, zeros(1), u))) ≈ 2 + 9 - 2lam
end

@testset "a NegativeBinomial count is integer state" begin
    model = @rkppl begin
        p ~ Beta(2, 3)
        k ~ NegativeBinomial(r, p)
        y ~ Normal(k, 1.0)
    end
    plan = model(; r = 2.5) | (; y = 3.4)
    built = build_kernel(plan)
    q = prepare_query(built, plan, :sampler)
    u = [-0.3]
    p = 1 / (1 + exp(-only(u)))
    for k in (0, 4, 25)
        @test q(u, (; k)) ≈ logpdf(Beta(2, 3), p) + logpdf(NegativeBinomial(2.5, p), k) +
            logpdf(Normal(k, 1), 3.4) + log(p) + log1p(-p)
    end
    derivative = prepare_query_ad(prepare_ad, built, plan, :sampler, BACKEND, u;
        discrete = (; k = 4))
    @test only(ad_gradient(derivative, u)) ≈ p * (1 - p) * (3.5 / p - 6 / (1 - p)) + 1 - 2p
end

@testset "count arrays keep runtime lengths" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        c[axes(x, 1)] .~ Poisson.(exp.(a .+ b .* x))
        y .~ Normal.(c, 0.5)
    end
    reference(u, c, x, y) = logpdf(Normal(), u[1]) + logpdf(Normal(), u[2]) +
        sum(logpdf.(Poisson.(exp.(u[1] .+ u[2] .* x)), c); init = 0.0) +
        sum(logpdf.(Normal.(c, 0.5), y); init = 0.0)
    x, y = [-0.5, 0.0, 0.7], [0.8, 2.1, 3.9]
    plan = model(; x) | (; y)
    built = build_kernel(plan)
    q = prepare_query(built, plan, :sampler)
    u, c = [0.2, 0.6], [1, 2, 4]
    @test q(u, (; c)) ≈ reference(u, c, x, y)
    derivative = prepare_query_ad(prepare_ad, built, plan, :sampler, BACKEND, u;
        discrete = (; c))
    @test ad_gradient(derivative, u) ≈ central(v -> reference(v, c, x, y), u) rtol = 1e-6
    # Other lengths, the empty one included, rebind the same program.
    emitted = Int[]
    for n in (0, 2, 40)
        xn = collect(range(-1, 1; length = n))
        cn = collect(0:n-1) .% 5
        yn = cn .+ 0.25
        rebound = model(; x = xn) | (; y = yn)
        reused = prepare_query(built, rebound, :sampler)
        @test reused(u, (; c = cn)) ≈ reference(u, cn, xn, yn)
        push!(emitted, exprnodes(code_expr(reused)))
    end
    @test maximum(emitted) < 2minimum(emitted)
    @test_throws ArgumentError q(u, (; c = [1, 2]))
end

@testset "counts in a plate are the same parameter" begin
    looped = @rkppl begin
        lam ~ Gamma(2, 1)
        @plate for i in eachindex(y)
            c[i] ~ Poisson(lam)
            y[i] ~ Normal(c[i], 0.5)
        end
    end
    declared = @rkppl begin
        lam ~ Gamma(2, 1)
        c[axes(y, 1)] .~ Poisson(lam)
        y .~ Normal.(c, 0.5)
    end
    y = [0.9, 3.2, 1.8]
    a, b = looped() | (; y), declared() | (; y)
    qa = prepare_query(build_kernel(a), a, :sampler)
    qb = prepare_query(build_kernel(b), b, :sampler)
    u, c = [0.3], [1, 3, 2]
    @test qa(u, (; c)) ≈ qb(u, (; c))
    @test qa(u, (; c)) ≈ logpdf(Gamma(2, 1), exp(0.3)) + sum(logpdf.(Poisson(exp(0.3)), c)) +
        sum(logpdf.(Normal.(c, 0.5), y)) + 0.3
end

# An abundance model at one site: a latent count is the trial count of the
# observed detections.
@testset "a latent count as observation trials" begin
    model = @rkppl begin
        lam ~ Gamma(2, 2)
        p ~ Beta(2, 2)
        N ~ Poisson(lam)
        detected ~ Binomial(N, p)
    end
    plan = model() | (; detected = 4)
    built = build_kernel(plan)
    q = prepare_query(built, plan, :sampler)
    u = [log(6.0), 0.2]
    lam, p = 6.0, 1 / (1 + exp(-0.2))
    jacobian = log(lam) + log(p) + log1p(-p)
    for N in (5, 8)
        @test q(u, (; N)) ≈ logpdf(Gamma(2, 2), lam) + logpdf(Beta(2, 2), p) +
            logpdf(Poisson(lam), N) + logpdf(Binomial(N, p), 4) + jacobian
    end
    @test q(u, (; N = 3)) == -Inf
end

@testset "summing out or drawing an unbounded count needs a finite support" begin
    message(f) = try
        f()
        ""
    catch e
        e isa ArgumentError ? sprint(showerror, e) : rethrow()
    end
    summed = marginalize(POISSON, :k)() | (; y = [1.2, 2.1])
    text = message(() -> prepare_query(build_kernel(summed), summed, :sampler))
    @test occursin("marginalize", text) && occursin("`k`", text) &&
        occursin("Poisson count has no upper bound", text)
    plan = POISSON() | (; y = [1.2, 2.1])
    built = build_kernel(plan)
    text = message(() -> prepare_gibbs(built, plan, [0.4]; discrete = (; k = 2), backend = BACKEND))
    @test occursin("prepare_gibbs", text) && occursin("no upper bound", text)
    # A data-bounded restriction is a finite support, summed exactly.
    restricted_model = @rkppl begin
        lam ~ Gamma(2, 1)
        k ~ restricted(Poisson(lam), 0, K)
        y .~ Normal.(k, 1.0)
    end
    summed = marginalize(restricted_model, :k)(; K = 6) | (; y = [1.2, 2.1])
    built = build_kernel(summed)
    u = [0.4]
    lam = exp(only(u))
    weights = [logpdf(Poisson(lam), k) + sum(logpdf.(Normal(k, 1), [1.2, 2.1])) for k in 0:6]
    @test prepare_query(built, summed, :sampler)(u) ≈
        ReactiveKernelsPPL.logsumexp(weights) + logpdf(Gamma(2, 1), lam) + only(u)
end

include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

@testset "counts in emitted JAX" begin
    negative_binomial = @rkppl begin
        p ~ Beta(2, 3)
        k ~ NegativeBinomial(r, p)
        y ~ Normal(k, 1.0)
    end
    arrays = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        c[axes(x, 1)] .~ Poisson.(exp.(a .+ b .* x))
        y .~ Normal.(c, 0.5)
    end
    mktempdir() do dir
        for (name, plan) in (("scalar", POISSON() | (; y = [1.2, 2.1])),
                ("negative_binomial", negative_binomial(; r = 2.5) | (; y = 3.4)),
                ("arrays", arrays(; x = [-0.5, 0.0, 0.7]) | (; y = [0.8, 2.1, 3.9])))
            source = jax_source(build_kernel(plan), plan)
            @test occursin("def log_density", source.text)
            write(joinpath(dir, name * ".py"), source)
        end
        if rk_jax_available()
            driver = joinpath(@__DIR__, "count_jax.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
end

@testset "an observed scalar count is unchanged" begin
    model = @rkppl begin
        lam ~ Gamma(2, 1)
        k ~ Poisson(lam)
    end
    plan = model() | (; k = 3)
    built = build_kernel(plan)
    @test prepare_query(built, plan, :sampler)([0.4]) ≈
        logpdf(Gamma(2, 1), exp(0.4)) + logpdf(Poisson(exp(0.4)), 3) + 0.4
end
end
