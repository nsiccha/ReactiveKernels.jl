module MixtureLogSumExpTests
# From three components a mixture cell is one max-shifted log-sum-exp of its
# K terms (`_logsumexp_terms`, generator.jl), not a chain of K - 1
# `logaddexp` calls; two components stay one `logaddexp`, one is its own
# term. The value is the chain's to rounding, also with a component at -Inf,
# with every component at -Inf, at ties and with one component; the gradient
# is the ordinary derivative of that primal; and the observation loop is not
# unrolled over the data.
using ReactiveKernels, ReactiveKernelsPPL, Test
using ReactiveKernelsPPL: build_kernel, prepare_sampler, sampler_value_and_gradient!
using DifferentiationInterface: AutoEnzyme
import Enzyme

const NORMAL3 = """begin
    m1 ~ Flat(); m2 ~ Flat(); m3 ~ Flat()
    s1 ~ restricted(Flat(), 0, Inf)
    s2 ~ restricted(Flat(), 0, Inf)
    s3 ~ restricted(Flat(), 0, Inf)
    y .~ MixtureModel.(vcat.(Normal.(m1, s1), Normal.(m2, s2), Normal.(m3, s3)), Ref(WEIGHTS))
end"""
const NORMAL1 = :(begin
    m1 ~ Flat()
    s1 ~ restricted(Flat(), 0, Inf)
    y .~ MixtureModel.(vcat.(Normal.(m1, s1)), Ref([1.0]))
end)
const NORMAL2 = :(begin
    m1 ~ Flat(); m2 ~ Flat()
    y .~ MixtureModel.(vcat.(Normal.(m1, 1.0), Normal.(m2, 1.0)), Ref([0.3, 0.7]))
end)
# Every component gives y = 1 probability zero: every term of such a row is
# -Inf, and the density with it.
const BERNOULLI2 = :(begin
    p ~ Uniform(0, 1)
    y .~ MixtureModel.(vcat.(Bernoulli.(0.0), Bernoulli.(0.0)), Ref([p, 1 - p]))
end)
const BERNOULLI3 = :(begin
    p ~ Uniform(0, 1)
    y .~ MixtureModel.(vcat.(Bernoulli.(0.0), Bernoulli.(0.0), Bernoulli.(0.0)),
        Ref([p / 2, p / 2, 1 - p]))
end)

normal_logpdf(y, m, s) = -0.5 * log(2π) - log(s) - 0.5 * abs2((y - m) / s)

# The cell before this change: the `logaddexp` chain.
chained(terms) = foldl(ReactiveKernels._tie_exact_logaddexp, terms)
# The max-shifted primal written as plain Julia, for its ordinary derivative.
function shifted(terms)
    shift = max(terms...)
    finite = isfinite(shift)
    shift + log(sum(t -> exp(ifelse(finite, t - shift, zero(shift))), terms))
end

# Posterior of NORMAL3 at its unconstrained position u = (m, log s): flat
# priors, the log Jacobian of each scale's exponential.
function normal3(cell, u, y, weights)
    m, s = u[1:3], exp.(u[4:6])
    total = sum(u[4:6])
    for yi in y
        total += cell(ntuple(k -> log(weights[k]) + normal_logpdf(yi, m[k], s[k]), 3))
    end
    total
end

# The posterior of BERNOULLI2 (K = 2) or BERNOULLI3 (K = 3) at u = logit(p).
function bernoulli(cell, K, u, y)
    p = inv(1 + exp(-u[1]))
    total = log(p) + log1p(-p)
    for yi in y
        lp = yi == 1 ? -Inf : 0.0
        total += cell(K == 2 ? (log(p) + lp, log1p(-p) + lp) :
                      (log(p / 2) + lp, log(p / 2) + lp, log1p(-p) + lp))
    end
    total
end

function prepared(program, cols)
    plan = lower_rkppl(program, keys(cols); conditioned = keys(cols))
    bound = bind_data(plan, cols)
    built = build_kernel(bound)
    u = zeros(built.layout.total)
    q = prepare_sampler(built, bound, u; backend = AutoEnzyme(mode = Enzyme.Reverse),
        warm = true, native_forward_batch = false)
    return q, built.layout
end

function value_and_gradient(q, u)
    g = similar(u)
    value, _ = Base.invokelatest(sampler_value_and_gradient!, q, g, u)
    return value, g
end

ordinary_gradient(f, u) = only(Enzyme.gradient(Enzyme.Reverse, f, u))

nodes(ex) = ex isa Expr ? 1 + sum(nodes, ex.args; init = 0) : 1
nodes(program::ReactiveKernels._PlateProgram) = nodes(program.ast)
program_text(q) = sprint(show, Base.remove_linenums!(deepcopy(code_expr(q.kernel))))

@testset "a K-component mixture cell is one max-shifted log-sum-exp" begin
    y = [-2.1, -0.4, 0.3, 1.7, 2.6, 0.9, -1.2]
    cases = (
        # Distinct components, finite terms.
        ("distinct", [0.2, 0.3, 0.5], [-1.0, 0.5, 2.0, log(0.7), log(1.1), log(0.9)]),
        # Identical components with equal weights: a three-way finite tie.
        ("tie", [1 / 3, 1 / 3, 1 / 3], [0.4, 0.4, 0.4, log(0.8), log(0.8), log(0.8)]),
        # A zero weight: that component's term is -Inf in every row.
        ("zero weight", [0.0, 0.4, 0.6], [-1.0, 0.5, 2.0, log(0.7), log(1.1), log(0.9)]),
    )
    for (label, weights, u) in cases
        @testset "$label" begin
            program = Meta.parse(replace(NORMAL3, "WEIGHTS" => repr(weights)))
            q, layout = prepared(program, Dict{Symbol,AbstractVector}(:y => y))
            @test occursin("_log_exp_sum", program_text(q)) == (ReactiveKernels._vector_doubles() >= 2)
            @test unconstrain(layout, (; m1 = u[1], m2 = u[2], m3 = u[3],
                s1 = exp(u[4]), s2 = exp(u[5]), s3 = exp(u[6]))) ≈ u
            value, g = value_and_gradient(q, u)
            # The chain's value to rounding: 7 rows of values near -10.
            @test value ≈ normal3(chained, u, y, weights) rtol = 0 atol = 1e-12
            # The density kernel's logarithm may be the vector one.
            @test Base.invokelatest(q, u) ≈ value rtol = 0 atol = 1e-12
            @test g ≈ ordinary_gradient(v -> normal3(shifted, v, y, weights), u) rtol = 1e-12 atol = 1e-12
            @test g ≈ ordinary_gradient(v -> normal3(chained, v, y, weights), u) rtol = 1e-10 atol = 1e-12
        end
    end
    @testset "tie gradient is the softmax" begin
        # Every row's three terms are equal, so each component takes a third
        # of the single-component gradient.
        program = Meta.parse(replace(NORMAL3, "WEIGHTS" => repr([1 / 3, 1 / 3, 1 / 3])))
        q, _ = prepared(program, Dict{Symbol,AbstractVector}(:y => y))
        u = [0.4, 0.4, 0.4, 0.0, 0.0, 0.0]
        _, g = value_and_gradient(q, u)
        @test g[1:3] ≈ fill(sum(y .- 0.4) / 3, 3) atol = 1e-12
        @test g[4:6] ≈ fill(1 + (sum(abs2, y .- 0.4) - length(y)) / 3, 3) atol = 1e-12
    end
    for (K, program, cell) in ((3, BERNOULLI3, shifted), (2, BERNOULLI2, chained))
    @testset "every component at -Inf, K = $K" begin
        for y in ([0, 1, 0], [1, 1])
            q, _ = prepared(program, Dict{Symbol,AbstractVector}(:y => y))
            u = [0.3]
            value, g = value_and_gradient(q, u)
            @test value === -Inf
            @test Base.invokelatest(q, u) === -Inf
            @test all(isfinite, g)
            @test g ≈ ordinary_gradient(v -> bernoulli(cell, K, v, y), u) atol = 1e-12
        end
        # Without such a row the density is finite and the chain's.
        q, _ = prepared(program, Dict{Symbol,AbstractVector}(:y => [0, 0]))
        value, g = value_and_gradient(q, [0.3])
        @test value ≈ bernoulli(chained, K, [0.3], [0, 0]) atol = 1e-14
        @test g ≈ ordinary_gradient(v -> bernoulli(chained, K, v, [0, 0]), [0.3]) atol = 1e-12
    end
    end
    @testset "one component is its own term" begin
        q, _ = prepared(NORMAL1, Dict{Symbol,AbstractVector}(:y => y))
        u = [0.3, log(1.4)]
        value, g = value_and_gradient(q, u)
        reference(v) = v[2] + sum(yi -> normal_logpdf(yi, v[1], exp(v[2])), y)
        @test value ≈ reference(u) atol = 1e-12
        @test g ≈ ordinary_gradient(reference, u) atol = 1e-12
        @test !occursin("_ppl_lse_max", program_text(q))
    end
    @testset "two components stay one logaddexp" begin
        q, _ = prepared(NORMAL2, Dict{Symbol,AbstractVector}(:y => y))
        u = [-0.4, 0.2]
        reference(v) = sum(yi -> chained((log(0.3) + normal_logpdf(yi, v[1], 1.0),
                                         log(0.7) + normal_logpdf(yi, v[2], 1.0))), y)
        value, g = value_and_gradient(q, u)
        @test value ≈ reference(u) rtol = 0 atol = 1e-12
        @test g ≈ ordinary_gradient(reference, u) atol = 1e-12
        text = program_text(q)
        @test occursin("logaddexp", text)
        @test !occursin("_ppl_lse_max", text)
    end
    @testset "the observation loop is not unrolled over the data" begin
        program = Meta.parse(replace(NORMAL3, "WEIGHTS" => repr([0.2, 0.3, 0.5])))
        sizes = Int[]
        u = [-1.0, 0.5, 2.0, log(0.7), log(1.1), log(0.9)]
        for n in (0, 3, 103)
            yn = [0.4cos(i) + 0.2sin(0.7i) for i in 1:n]
            q, _ = prepared(program, Dict{Symbol,AbstractVector}(:y => yn))
            value, g = value_and_gradient(q, u)
            @test value ≈ normal3(chained, u, yn, [0.2, 0.3, 0.5]) atol = 1e-11
            @test g ≈ ordinary_gradient(v -> normal3(shifted, v, yn, [0.2, 0.3, 0.5]), u) atol = 1e-11
            code = Base.remove_linenums!(deepcopy(code_expr(q.kernel)))
            push!(sizes, nodes(code))
            text = program_text(q)
            # One maximum per cell, and no logaddexp chain.
            @test count("_ppl_lse_max", text) >= 1
            @test !occursin("logaddexp", text)
        end
        @test all(==(first(sizes)), sizes)
    end
end
end
