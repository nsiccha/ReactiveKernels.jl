module TestJSLogSumExp

using ReactiveKernels, ReactiveKernelsJS, Test
using LogExpFunctions: logsumexp
using ReactiveKernelsDistributionKernels.DistributionKernelSources: categorical_logit, categorical_logit_ref

@kernel normalizer(logits::Vector{Float64}) = begin
    value = logsumexp(logits)
end
@kernel cat_law(logits::AbstractVector{Float64}, y::Int) = begin
    value = categorical_logit(logits).logpdf(y)
end
@kernel ref_law(logits::AbstractVector{Float64}, y::Int) = begin
    value = categorical_logit_ref(logits).logpdf(y)
end

@testset "js_source logsumexp and categorical log probabilities" begin
    # log1p must retain the small term in either order. The zero reference
    # class remains valid even when no nonreference logits are supplied.
    inputs = ([2.0, -1.0, 3.0], [1e4, 1e4], [-1e4, -1e4], [0.0, -40.0],
              [-40.0, 0.0], [0.0], [-Inf, 1.0], [-Inf, -Inf], [Inf, 1.0],
              [Inf, Inf], [Inf, NaN], [NaN, Inf], Float64[], collect(-600.0:600.0))
    laws = [(x, y) for x in inputs for y in unique((1, 2, length(x), length(x) + 1))]
    @testset "$name" for (name, spec, calls) in (
            (:logsumexp, normalizer, [(x,) for x in inputs]),
            (:categorical_logit, cat_law, laws), (:categorical_logit_ref, ref_law, laws))
        source = js_source(spec)
        @test source == js_source(spec; types = (; logits = Vector{Float64}))
        if ReactiveKernelsJS.default_node() === nothing
            @test_skip "no node on the PATH"
            continue
        end
        native = prepare(spec)
        outcomes = js_run(source, :kernel, calls)
        @test length(outcomes) == length(calls)
        for (call, result) in zip(calls, outcomes)
            expected = try
                native(call...)
            catch e
                e isa BoundsError || rethrow()
                e
            end
            if expected isa BoundsError
                @test result.error == "BoundsError"
            else
                @test result.error === nothing
                @test isapprox(result.value, expected; rtol = 2e-13, atol = 0, nans = true)
            end
        end
    end
end

end
