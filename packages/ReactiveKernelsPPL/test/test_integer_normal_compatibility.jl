module IntegerNormalCompatibilityTests

using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme
using WarmupHMC, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
using ReactiveKernelsPPL: logsumexp
using Random: Xoshiro

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

# Keep the guide's original integer-valued location, including its integer
# Beta arguments. The caller must not need to insert float(k) to use Normal.
const COUNT = @rkppl begin
    p ~ Beta(2, 3)
    k ~ Binomial(n, p)
    y .~ Normal.(k, 1.0)
end

const ARRAY_COUNT = @rkppl begin
    k[axes(trials, 1)] .~ Binomial.(trials, 0.35)
    y .~ Normal.(k, 0.7)
end

const CELL_COUNT = @rkppl begin
    @plate for i in eachindex(y)
        k[i] ~ Binomial(trials[i], 0.35)
        y[i] ~ Normal(k[i], 0.7)
    end
end

const NUMERIC_NORMAL = @rkppl begin
    y .~ Normal.(location, scale)
end

const OwnedNormalAlias = ReactiveKernelsPPL.DistributionKernelSources.normal
const ALIASED_NORMAL = @rkppl begin
    y .~ OwnedNormalAlias.(location, scale)
end

# A caller owns these argument types. Only its body chooses to convert scale;
# adapting an owned builtin law must not cast this caller's inputs first.
@kernel integer_location(location::Int, scale::Float32) = begin
    logpdf(y::Int)::Float64 =
        -0.5 * log(2pi) - log(Float64(scale)) -
        0.5 * ((y - location) / Float64(scale))^2
end

const CALLER_NORMAL = @rkppl begin
    y .~ integer_location.(location, scale)
end

const CALLER_LITERAL_NORMAL = @rkppl begin
    y .~ integer_location.(location, 0.5f0)
end

normal_terms(k, y) = sum(logpdf(Normal(k, 1.0), yi) for yi in y; init = 0.0)
joint(n, p, k, y) = logpdf(Beta(2, 3), p) + logpdf(Binomial(n, p), k) +
    normal_terms(k, y) + log(p) + log1p(-p)
probabilities(logweights) = exp.(logweights .- logsumexp(logweights))
expression_nodes(x) = 1
expression_nodes(x::Expr) = 1 + sum(expression_nodes, x.args; init = 0)
expression_nodes(x::ReactiveKernels._PlateProgram) = expression_nodes(x.ast)
loop_count(x) = 0
loop_count(x::Expr) = (x.head === :for ? 1 : 0) + sum(loop_count, x.args; init = 0)
loop_count(x::ReactiveKernels._PlateProgram) = loop_count(x.ast)

@testset "owned Normal numeric adaptation leaves caller law types intact" begin
    for (location, scale, y) in (
            (2, 1, [0, 2, 3]),
            (Float32[0.25, 1.5], Float32[0.5, 1.0], Float32[-0.1, 2.0]),
            ([0, 2], 0.5f0, [1, 3]))
        original = deepcopy((location, scale, y))
        plan = NUMERIC_NORMAL(; location, scale) | (; y)
        density = prepare_query(build_kernel(plan), plan, :sampler)
        reference = sum(logpdf.(Normal.(location, scale), y))
        @test density(Float64[]) ≈ reference rtol = 2e-6
        @test isequal((location, scale, y), original)
    end
    location, scale, y = [1, 2], Float32[0.5, 1.0], [2, 4]
    original = deepcopy((location, scale, y))
    plan = CALLER_NORMAL(; location, scale) | (; y)
    density = prepare_query(build_kernel(plan), plan, :sampler)
    reference = sum(logpdf(Normal(location[i], Float64(scale[i])), y[i])
        for i in eachindex(y))
    @test density(Float64[]) ≈ reference
    @test isequal((location, scale, y), original)
    alias_plan = ALIASED_NORMAL(; location, scale) | (; y)
    @test prepare_query(build_kernel(alias_plan), alias_plan, :sampler)(Float64[]) ≈ reference
    literal_plan = CALLER_LITERAL_NORMAL(; location) | (; y)
    literal_built = build_kernel(literal_plan)
    @test prepare_query(literal_built, literal_plan, :sampler)(Float64[]) ≈
        sum(logpdf.(Normal.(location, 0.5), y))
    @test prepare_query(literal_built, literal_plan, :observations)(Float64[]).y.scale === 0.5f0
    @test_throws MethodError begin
        wrong = CALLER_NORMAL(; location = Float64.(location), scale) | (; y)
        prepare_query(build_kernel(wrong), wrong, :sampler)(Float64[])
    end
end

@testset "guide Normal broadcast accepts a scalar integer state" begin
    n, y, p = 5, [1.2, 2.1], 0.4
    plan = COUNT(; n) | (; y)
    built = build_kernel(plan)
    discrete = (; k = 2)
    u = unconstrain(built.layout, (; p, k = discrete.k))
    original_u, original_y = copy(u), copy(y)
    density = prepare_query(built, plan, :sampler)

    @test built.layout.total == 1
    for k in (0, 2, 5, -1, 6)
        @test density(u, (; k)) ≈ joint(n, p, k, y)
    end
    constrained = constrain(built.layout, u, discrete)
    @test constrained.p ≈ p
    @test constrained.k === discrete.k
    @test u == original_u && y == original_y && discrete === (; k = 2)

    @testset "ordinary reverse uses only the continuous coordinate" begin
        sampler = prepare_sampler(built, plan, u; backend = BACKEND, discrete)
        value, gradient = sampler_value_and_gradient!(sampler, zeros(1), u)
        @test value ≈ joint(n, p, discrete.k, y)
        @test gradient ≈ [2 + discrete.k - (n + 5) * p] atol = 1e-12
        changed_u = [0.3]
        changed_p = 1 / (1 + exp(-only(changed_u)))
        value, gradient = sampler_value_and_gradient!(sampler, zeros(1), changed_u)
        @test value ≈ joint(n, changed_p, discrete.k, y)
        @test gradient ≈ [2 + discrete.k - (n + 5) * changed_p]
        @test u == original_u && discrete === (; k = 2)
    end

    @testset "marginalization retains the original integer Normal means" begin
        marginal_plan = marginalize(COUNT, :k)(; n) | (; y)
        marginal_built = build_kernel(marginal_plan)
        marginal_density = prepare_query(marginal_built, marginal_plan, :sampler)
        weights = [logpdf(Binomial(n, p), k) + normal_terms(k, y) for k in 0:n]
        reference = logpdf(Beta(2, 3), p) + logsumexp(weights) + log(p) + log1p(-p)
        @test marginal_density(u) ≈ reference
        latents = prepare_discrete_latents(marginal_built, marginal_plan)
        record = latents(u).parameters
        @test vec(record.values.k) == 0:n
        @test eltype(record.values.k) === Int
        @test vec(record.probabilities) ≈ probabilities(weights)
        @test discrete_latent_draws(latents, u, Xoshiro(1)).parameters.k isa Int
        # On Enzyme 0.13.221, ordinary Reverse of the marginalized score
        # records also fails in a native Julia cached-record loop.
        # Keep its independent value/gradient acceptance runnable in
        # benchmark/repro_enzyme_integer_normal_marginal.jl, with the backend-only
        # cause isolated in benchmark/repro_enzyme_constant_record_array.jl.
        # The same build also reads a different runtime support and empty data.
        rebound = marginalize(COUNT, :k)(; n = 0) | (; y = Float64[])
        @test prepare_query(marginal_built, rebound, :sampler)(u) ≈
            logpdf(Beta(2, 3), p) + log(p) + log1p(-p)
        emitted = Int[]
        for (trials, responses) in ((4, [-0.2, 0.7]), (40, collect(range(0.1, 1.3; length = 9))))
            rebound = marginalize(COUNT, :k)(; n = trials) | (; y = responses)
            reused = prepare_query(marginal_built, rebound, :sampler)
            reference = logsumexp([joint(trials, p, k, responses) for k in 0:trials])
            @test reused(u) ≈ reference
            ast = code_expr(reused)
            @test loop_count(ast) > 0
            push!(emitted, expression_nodes(ast))
        end
        # Increasing the support tenfold must not replicate its emitted cell
        # body. This compares two bindings of this same marginalized program.
        @test maximum(emitted) < 2minimum(emitted)
        @test u == original_u && y == original_y
    end

    @testset "Gibbs initialization accepts the original guide model" begin
        problem = prepare_gibbs(built, plan, u; discrete, backend = BACKEND)
        conditional = only(problem.integers).kernel(u, discrete)
        weights = [logpdf(Binomial(n, p), k) + normal_terms(k, y) for k in 0:n]
        @test probabilities(vec(conditional.logweights)) ≈ probabilities(weights)
        state = initialize_gibbs(Xoshiro(42), problem, u; discrete,
            stepsize = 0.15, max_tree_depth = 2)
        @test state.warmup.sweeps == 0
        @test state.position == u && state.position !== u
        @test state.discrete.k === discrete.k
        @test problem.joint(state.position, state.discrete) ≈ joint(n, p, discrete.k, y)
        @test u == original_u && y == original_y && discrete === (; k = 2)
    end
end

@testset "integer Normal locations in $label" for (label, model) in
        (("declared arrays", ARRAY_COUNT), ("plate cells", CELL_COUNT))
    trials, y = [2, 5, 1], [1.2, 3.9, 0.1]
    original_trials, original_y = copy(trials), copy(y)
    plan = model(; trials) | (; y)
    built = build_kernel(plan)
    density = prepare_query(built, plan, :sampler)
    @test built.layout.total == 0
    for k in ([0, 3, 1], [2, 1, 0])
        discrete, saved = (; k), copy(k)
        reference = sum(logpdf(Binomial(trials[i], 0.35), k[i]) +
            logpdf(Normal(k[i], 0.7), y[i]) for i in eachindex(y))
        @test density(Float64[], discrete) ≈ reference
        restored = constrain(built.layout, Float64[], discrete)
        @test restored.k == k && restored.k !== k && eltype(restored.k) === Int
        @test k == saved && eltype(k) === Int
    end

    discrete = (; k = [0, 3, 1])
    saved = copy(discrete.k)
    problem = prepare_gibbs(built, plan, Float64[]; discrete)
    state = initialize_gibbs(Xoshiro(3), problem, Float64[]; discrete)
    @test state.discrete.k == saved && state.discrete.k !== discrete.k
    @test state.warmup.sweeps == 0
    @test problem.joint(state.position, state.discrete) ≈ density(Float64[], discrete)
    gibbs_step!(state)
    @test all(0 .<= state.discrete.k .<= trials)
    @test state.discrete.k isa Vector{Int}
    @test discrete.k == saved && eltype(discrete.k) === Int

    marginal_plan = marginalize(model(; trials), :k) | (; y)
    marginal_built = build_kernel(marginal_plan)
    weights = [logpdf(Binomial(trials[i], 0.35), k) + logpdf(Normal(k, 0.7), y[i])
               for i in eachindex(y), k in 0:maximum(trials)]
    reference = sum(logsumexp(row) for row in eachrow(weights))
    @test prepare_query(marginal_built, marginal_plan, :sampler)(Float64[]) ≈ reference
    record = prepare_discrete_latents(marginal_built, marginal_plan)(Float64[]).parameters.elements.k
    @test record.values == 0:maximum(trials)
    @test eltype(record.values) === Int
    for i in eachindex(y)
        @test record.probabilities[i, :] ≈ probabilities(weights[i, :])
    end
    @test trials == original_trials && y == original_y && discrete.k == saved
end

end # module
