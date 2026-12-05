module LatentTrialsTests
# Observed counts whose Binomial trials are integer model state: the repeated
# detections of an abundance (N-mixture) model, `detections .~ Binomial.(N, p)`
# with a latent `N ~ Poisson(lam)`, in its shared, declared, per-observation and
# `@plate` spellings. The references are independent `Distributions` laws plus
# the log-Jacobians of `lam = exp(u[1])` and `p = logistic(u[2])`.
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme
using DifferentiationInterface: AutoEnzyme

exprnodes(x) = 1
exprnodes(x::Expr) = 1 + sum(exprnodes, x.args; init=0)
central(f, u; h = 1e-6) = [(f(u .+ h .* (1:length(u) .== i)) -
    f(u .- h .* (1:length(u) .== i))) / 2h for i in eachindex(u)]
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
logistic(x) = 1 / (1 + exp(-x))
message(f) = try
    f()
    ""
catch e
    sprint(showerror, e)
end

const ABUNDANCE = @rkppl begin
    lam ~ Gamma(2, 2)
    p ~ Beta(2, 2)
    N ~ Poisson(lam)
    detections .~ Binomial.(N, p)
end

function prior(u)
    lam, p = exp(u[1]), logistic(u[2])
    return logpdf(Gamma(2, 2), lam) + logpdf(Beta(2, 2), p) + u[1] + log(p) + log1p(-p)
end
detections_term(u, N, d) = sum(logpdf.(Binomial.(N, logistic(u[2])), d); init = 0.0)
reference(u, N, d) = prior(u) + sum(logpdf.(Poisson(exp(u[1])), N)) + detections_term(u, N, d)

const U = [log(6.0), 0.2]
const D = [3, 4, 2, 5]

@testset "repeated detections read a latent count" begin
    plan = ABUNDANCE() | (; detections = D)
    built = build_kernel(plan)
    @test built.layout.total == 2
    q = prepare_query(built, plan, :sampler)
    for N in (5, 6, 9, 20)
        @test q(U, (; N)) ≈ reference(U, N, D)
    end
    # Fewer animals than one visit detected: impossible, as in Distributions.
    for N in (0, 2, 4)
        @test reference(U, N, D) == -Inf
        @test q(U, (; N)) == -Inf
    end
    # The prior and the observations stay separate terms.
    @test prepare_query(built, plan, :prior)(U, (; N = 7)) ≈
        logpdf(Gamma(2, 2), 6.0) + logpdf(Beta(2, 2), logistic(0.2)) + logpdf(Poisson(6.0), 7)
    @test prepare_query(built, plan, :likelihood)(U, (; N = 7)) ≈ detections_term(U, 7, D)
    @test collect(prepare_query(built, plan, :pointwise)(U, (; N = 7)).detections) ≈
        logpdf.(Binomial(7, logistic(0.2)), D)
    # The law of a new visit given the count.
    laws = predictive_laws(prepare_predictive(built, plan), U, (; N = 7)).detections
    @test all(l -> ntrials(l) == 7 && succprob(l) ≈ logistic(0.2), laws)
    # The other spellings of the same statement are the same density.
    shared = @rkppl begin
        lam ~ Gamma(2, 2)
        p ~ Beta(2, 2)
        N ~ Poisson(lam)
        detections .~ Binomial(N, p)
    end
    declared = @rkppl begin
        lam ~ Gamma(2, 2)
        p ~ Beta(2, 2)
        N ~ Poisson(lam)
        detections[1:J] .~ Binomial.(N, p)
    end
    looped = @rkppl begin
        lam ~ Gamma(2, 2)
        p ~ Beta(2, 2)
        N ~ Poisson(lam)
        @plate for j in eachindex(detections)
            detections[j] ~ Binomial(N, p)
        end
    end
    for other in (shared() | (; detections = D), declared(; J = 4) | (; detections = D),
            looped() | (; detections = D))
        qo = prepare_query(build_kernel(other), other, :sampler)
        @test qo(U, (; N = 9)) ≈ reference(U, 9, D)
        @test qo(U, (; N = 4)) == -Inf
    end
end

@testset "changed lengths, an empty detection array and the derivative" begin
    plan = ABUNDANCE() | (; detections = D)
    built = build_kernel(plan)
    emitted = Int[]
    for n in (0, 2, 40)
        d = collect(0:n-1) .% 5
        rebound = ABUNDANCE() | (; detections = d)
        q = prepare_query(built, rebound, :sampler)
        for N in (4, 11)
            @test q(U, (; N)) ≈ reference(U, N, d)
        end
        n == 0 && @test q(U, (; N = 0)) ≈ prior(U) + logpdf(Poisson(6.0), 0)
        n > 0 && @test q(U, (; N = maximum(d) - 1)) == -Inf
        push!(emitted, exprnodes(code_expr(q)))
        # Ordinary reverse derivative with respect to the real coordinates.
        sampler = prepare_sampler(built, rebound, U; backend = BACKEND, discrete = (; N = 7))
        value, gradient = sampler_value_and_gradient!(sampler, zeros(2), U)
        @test value ≈ reference(U, 7, d)
        @test gradient ≈ central(v -> reference(v, 7, d), U) rtol = 1e-6
        sampler.discrete = (; N = 12)
        @test last(sampler_value_and_gradient!(sampler, zeros(2), U)) ≈
            central(v -> reference(v, 12, d), U) rtol = 1e-6
    end
    @test maximum(emitted) < 2minimum(emitted)
end

# One count per site, each observed once: a `@plate` cell's own count, or a
# declared array with one entry per observation.
@testset "a count per site" begin
    looped = @rkppl begin
        lam ~ Gamma(2, 2)
        p ~ Beta(2, 2)
        @plate for i in eachindex(detections)
            N[i] ~ Poisson(lam)
            detections[i] ~ Binomial(N[i], p)
        end
    end
    declared = @rkppl begin
        lam ~ Gamma(2, 2)
        p ~ Beta(2, 2)
        N[axes(detections, 1)] .~ Poisson.(lam)
        detections .~ Binomial.(N, p)
    end
    for (name, model) in (("@plate cell", looped), ("declared array", declared))
        @testset "$name" begin
        plan = model() | (; detections = D)
        built = build_kernel(plan)
        @test built.layout.total == 2
        q = prepare_query(built, plan, :sampler)
        counts = [5, 4, 9, 6]
        @test q(U, (; N = counts)) ≈ reference(U, counts, D)
        @test q(U, (; N = [5, 3, 9, 6])) == -Inf
        # A count array of the wrong length is refused. The declared array's
        # extent is an observation's, which the program checks by rank only, so
        # there broadcasting refuses it (todo `1aguyzl`).
        @test_throws Union{ArgumentError,DimensionMismatch} q(U, (; N = [5, 4]))
        emitted = Int[]
        for n in (0, 3, 40)
            d = collect(0:n-1) .% 4
            c = d .+ collect(0:n-1) .% 3
            rebound = model() | (; detections = d)
            qn = prepare_query(built, rebound, :sampler)
            @test qn(U, (; N = c)) ≈ reference(U, c, d)
            push!(emitted, exprnodes(code_expr(qn)))
            @testset "gradient, $n detections" begin
                sampler = prepare_sampler(built, rebound, U; backend = BACKEND,
                    discrete = (; N = c))
                value, gradient = sampler_value_and_gradient!(sampler, zeros(2), U)
                @test value ≈ reference(U, c, d)
                @test gradient ≈ central(v -> reference(v, c, d), U) rtol = 1e-6
            end
        end
        @test maximum(emitted) < 2minimum(emitted)
        end
    end
end

@testset "detection probability from covariates" begin
    model = @rkppl begin
        lam ~ Gamma(2, 2)
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        N ~ Poisson(lam)
        detections .~ Binomial.(N, logistic.(a .+ b .* effort))
    end
    effort = [-0.5, 0.0, 0.4, 1.2]
    plan = model(; effort) | (; detections = D)
    built = build_kernel(plan)
    q = prepare_query(built, plan, :sampler)
    ref(u, N) = logpdf(Gamma(2, 2), exp(u[1])) + u[1] + logpdf(Normal(), u[2]) +
        logpdf(Normal(), u[3]) + logpdf(Poisson(exp(u[1])), N) +
        sum(logpdf.(Binomial.(N, logistic.(u[2] .+ u[3] .* effort)), D))
    u = [log(6.0), 0.3, -0.4]
    for N in (5, 8)
        @test q(u, (; N)) ≈ ref(u, N)
    end
    @test q(u, (; N = 4)) == -Inf
    sampler = prepare_sampler(built, plan, u; backend = BACKEND, discrete = (; N = 8))
    @test last(sampler_value_and_gradient!(sampler, zeros(3), u)) ≈
        central(v -> ref(v, 8), u) rtol = 1e-6
end

# Overdispersed and zero-inflated detections read the count the same way.
@testset "beta-binomial and zero-inflated detections" begin
    overdispersed = @rkppl begin
        lam ~ Gamma(2, 2)
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        phi ~ Gamma(2, 2)
        N ~ Poisson(lam)
        detections .~ BetaBinomial2.(N, logistic.(a .+ b .* effort), phi)
    end
    inflated = @rkppl begin
        lam ~ Gamma(2, 2)
        p ~ Beta(2, 2)
        zi ~ Beta(1, 3)
        N ~ Poisson(lam)
        detections .~ ZeroInflatedBinomial.(N, p, zi)
    end
    d = [0, 3, 0, 5]
    effort = [-0.5, 0.0, 0.4, 1.2]
    plan = overdispersed(; effort) | (; detections = d)
    q = prepare_query(build_kernel(plan), plan, :sampler)
    u = [log(6.0), 0.3, -0.4, log(4.0)]
    mu, phi = logistic.(0.3 .- 0.4 .* effort), 4.0
    base = logpdf(Gamma(2, 2), 6.0) + log(6.0) + logpdf(Normal(), 0.3) +
        logpdf(Normal(), -0.4) + logpdf(Gamma(2, 2), phi) + log(phi)
    for N in (5, 9)
        @test q(u, (; N)) ≈ base + logpdf(Poisson(6.0), N) +
            sum(logpdf.(BetaBinomial.(N, mu .* phi, (1 .- mu) .* phi), d))
    end
    @test q(u, (; N = 4)) == -Inf
    plan = inflated() | (; detections = d)
    q = prepare_query(build_kernel(plan), plan, :sampler)
    u = [log(6.0), 0.2, -1.0]
    p, z = logistic(0.2), logistic(-1.0)
    zib(N, y) = y == 0 ? log(z + (1 - z) * (1 - p)^N) : log1p(-z) + logpdf(Binomial(N, p), y)
    base = logpdf(Gamma(2, 2), 6.0) + log(6.0) + logpdf(Beta(2, 2), p) + log(p) + log1p(-p) +
        logpdf(Beta(1, 3), z) + log(z) + log1p(-z)
    for N in (5, 9)
        @test q(u, (; N)) ≈ base + logpdf(Poisson(6.0), N) + sum(zib.(N, d))
    end
    @test q(u, (; N = 4)) == -Inf
end

# Two kinds of observer, unknown per visit, detect the same animals.
@testset "a mixture of detection probabilities" begin
    observers = @rkppl begin
        lam ~ Gamma(2, 2)
        p ~ Beta(2, 2)
        N ~ Poisson(lam)
        detections .~ MixtureModel.(vcat.(Binomial.(N, p), Binomial.(N, 0.2)), Ref([0.7, 0.3]))
    end
    plan = observers() | (; detections = D)
    q = prepare_query(build_kernel(plan), plan, :sampler)
    for N in (5, 9)
        mixed = MixtureModel([Binomial(N, logistic(U[2])), Binomial(N, 0.2)], [0.7, 0.3])
        @test q(U, (; N)) ≈ prior(U) + logpdf(Poisson(6.0), N) + sum(logpdf.(mixed, D))
    end
    @test q(U, (; N = 4)) == -Inf
end

# The classic N-mixture likelihood sums the count out over a finite range.
@testset "a finite count, summed out" begin
    finite = @rkppl begin
        p ~ Beta(2, 2)
        N ~ Binomial(K, 0.5)
        detections .~ Binomial.(N, p)
    end
    plan = finite(; K = 10) | (; detections = D)
    built = build_kernel(plan)
    q = prepare_query(built, plan, :sampler)
    u = [0.2]
    pr = logpdf(Beta(2, 2), logistic(0.2)) + log(logistic(0.2)) + log1p(-logistic(0.2))
    for N in (5, 10, 4)
        @test q(u, (; N)) ≈ pr + logpdf(Binomial(10, 0.5), N) + detections_term([0.0, 0.2], N, D)
    end
    restricted_model = @rkppl begin
        lam ~ Gamma(2, 2)
        p ~ Beta(2, 2)
        N ~ restricted(Poisson(lam), 0, K)
        detections .~ Binomial.(N, p)
    end
    summed = marginalize(restricted_model, :N)(; K = 30) | (; detections = D)
    weights = [logpdf(Poisson(6.0), N) + detections_term(U, N, D) for N in 0:30]
    @test prepare_query(build_kernel(summed), summed, :sampler)(U) ≈
        prior(U) + ReactiveKernelsPPL.logsumexp(weights)
end

@testset "trials must hold integers" begin
    continuous = @rkppl begin
        p ~ Beta(2, 2)
        M ~ Gamma(2, 2)
        detections .~ Binomial.(M, p)
    end
    text = message(() -> build_kernel(continuous() | (; detections = D)))
    @test occursin("trials M must hold integers", text)
    # A definition is a trial count when it reads integer state and data.
    shifted = @rkppl begin
        p ~ Beta(2, 2)
        M ~ Gamma(2, 2)
        N = M + 1
        detections .~ Binomial.(N, p)
    end
    text = message(() -> build_kernel(shifted() | (; detections = D)))
    @test occursin("trials N must hold integers: it reads a real-valued parameter", text)
    # Two kinds of animal, one detection probability: the trials are their sum.
    pooled = @rkppl begin
        lam ~ Gamma(2, 2)
        p ~ Beta(2, 2)
        adults ~ Poisson(lam)
        young ~ Poisson(lam / 2)
        N = adults + young
        detections .~ Binomial.(N, p)
    end
    plan = pooled() | (; detections = D)
    q = prepare_query(build_kernel(plan), plan, :sampler)
    for (a, y) in ((3, 4), (6, 1), (5, 2))
        @test q(U, (; adults = a, young = y)) ≈ prior(U) + logpdf(Poisson(6.0), a) +
            logpdf(Poisson(3.0), y) + detections_term(U, a + y, D)
    end
    @test q(U, (; adults = 2, young = 2)) == -Inf
    # The counts of a multinomial row sum to its trials, which the data fix.
    multinomial = @rkppl begin
        s ~ Dirichlet(ones(3))
        lam ~ Gamma(2, 2)
        N ~ Poisson(lam)
        eachrow(hcat(c1, c2, c3)) .~ Multinomial.(N, Ref(s))
    end
    text = message(() -> build_kernel(multinomial() | (; c1 = [1, 2], c2 = [0, 1], c3 = [2, 0])))
    @test occursin("trials :N must be data", text)
end

include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

@testset "latent-count trials in emitted JAX" begin
    sites = @rkppl begin
        lam ~ Gamma(2, 2)
        p ~ Beta(2, 2)
        @plate for i in eachindex(detections)
            N[i] ~ Poisson(lam)
            detections[i] ~ Binomial(N[i], p)
        end
    end
    mktempdir() do dir
        for (name, plan) in (("abundance", ABUNDANCE() | (; detections = D)),
                ("sites", sites() | (; detections = D)))
            source = jax_source(build_kernel(plan), plan)
            @test occursin("def log_density", source.text)
            write(joinpath(dir, name * ".py"), source)
        end
        if rk_jax_available()
            driver = joinpath(@__DIR__, "latent_trials_jax.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
end
end
