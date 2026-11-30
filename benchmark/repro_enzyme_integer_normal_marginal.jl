# Explicit ordinary-AD acceptance for docs/src/integer-parameters.md's original
# integer-state Normal model. Enzyme 0.13.221 on Julia 1.10.12 raises a runtime
# activity error when constant pointwise arrays enter active score records;
# repro_enzyme_constant_record_array.jl isolates that operation without RK.
# Run this unchanged against a candidate Enzyme version. Both native products,
# two data bindings and independent value/gradient oracles must pass.
module IntegerNormalMarginalReverseReproducer
using ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme, Test
using DifferentiationInterface: AutoEnzyme
using ReactiveKernelsPPL: logsumexp

const COUNT = @rkppl begin
    p ~ Beta(2, 3)
    k ~ Binomial(n, p)
    y .~ Normal.(k, 1.0)
end
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
const model = marginalize(COUNT, :k)
const initial = model(; n = 5) | (; y = [1.2, 2.1])
const built = build_kernel(initial)

@testset "integer Normal marginal ordinary Reverse" begin
    for (n, p, y) in ((5, 0.4, [1.2, 2.1]), (4, 0.65, [-0.3, 0.8, 1.5]))
        plan = model(; n) | (; y)
        u = [log(p / (1 - p))]
        original_u, original_y = copy(u), copy(y)
        weights = [logpdf(Binomial(n, p), k) +
            sum(logpdf(Normal(k, 1.0), yi) for yi in y) for k in 0:n]
        probabilities = exp.(weights .- logsumexp(weights))
        reference = logpdf(Beta(2, 3), p) + logsumexp(weights) + log(p) + log1p(-p)
        reference_gradient = [2 + sum((0:n) .* probabilities) - (n + 5) * p]
        @test prepare_query(built, plan, :sampler)(u) ≈ reference
        for nonallocating in (false, true)
            @testset "n=$n observations=$(length(y)) nonallocating=$nonallocating" begin
                sampler = prepare_sampler(built, plan, u; backend = BACKEND, nonallocating)
                value, gradient = sampler_value_and_gradient!(sampler, zeros(1), u)
                @test value ≈ reference
                @test gradient ≈ reference_gradient atol = 1e-12
                @test u == original_u && y == original_y
            end
        end
    end
end
end
