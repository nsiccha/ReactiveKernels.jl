module SumToZeroExample

using ReactiveKernels
using ..ReactiveKernelsPPLExamples: _evaluate_ppl_source
using ..EightSchoolsExample: EIGHT_SCHOOLS_Y, EIGHT_SCHOOLS_SIGMA

export SUM_TO_ZERO_SOURCE, build_sum_to_zero_graph
export evaluate_sum_to_zero_source, demo

const SUM_TO_ZERO_SOURCE = raw"""
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal, cauchy

@kernel model(unconstrained::Vector{Float64},
              observations::Vector{Float64},
              observation_scales::Vector{Float64},
              α_prior_sd::Float64,
              reconstruction_innovation::Float64) = begin
    # q = (α_s2z, log(τ), K - 1 free effect coordinates). Match the packed
    # scalar extraction used by Eight Schools so this boundary is traceable as
    # a tensor program without changing its ordinary Julia meaning.
    α_s2z::Float64 = unconstrained[1]
    log_τ::Float64 = unconstrained[2]
    effects_free::AbstractVector{Float64} =
        view(unconstrained, 3:length(unconstrained))

    # Positive support for the population effects scale. Either τ or log_τ may
    # be an authoritative HAVE value, as in the Eight Schools graph.
    τ::Float64 = exp(log_τ)
    @recipe log_τ::Float64 = log(τ)

    # Stan's O(K) pivot-coordinate transform, inlined because it is new to this
    # example. It maps K - 1 free coordinates to K effects with zero sum.
    # Each weight shifts the preceding effects by w and its own effect by
    # -i*w. Work backwards so a large prefix cannot hide a small suffix.
    effects_s2z::AbstractVector{Float64} = let
        nfree = length(effects_free)
        constrained = zeros(nfree + 1)
        running = 0.0
        correction = 0.0
        for i in nfree:-1:1
            w = effects_free[i] / sqrt(i * (i + 1))
            constrained[i + 1] = (running - i * w) + correction

            # TwoSum recovers the rounding error when adding this weight.
            # Keep it separate until after the next subtraction, where two
            # large terms can cancel and leave just the correction.
            total = running + w
            increment = total - running
            correction += (running - (total - increment)) + (w - increment)
            running = total
        end
        constrained[1] = running + correction
        constrained
    end

    # Orthonormality makes the intrinsic volume adjustment exactly zero. Keep
    # this distinct from the lower-dimensional Normal normalization below.
    sum_to_zero_log_jacobian::Float64 = 0.0
    log_jacobian::Float64 = log_τ + sum_to_zero_log_jacobian

    # Parameters are also an authoritative constrained HAVE boundary. The
    # joint producer shares the constrained values when both they and the total
    # sampler-space Jacobian are requested.
    parameters = (; α_s2z, τ, effects_s2z)
    @recipe (parameters, log_jacobian::Float64) =
        ((; α_s2z, τ, effects_s2z),
         log_τ + sum_to_zero_log_jacobian)

    K::Int = length(effects_s2z)

    # α_s2z = α_bayes + mean(a_bayes), with
    # Var(mean(a_bayes) | τ) = τ² / K.
    α_s2z_prior_scale::Float64 = sqrt(α_prior_sd^2 + τ^2 / K)
    α_s2z_prior::Float64 =
        normal(0.0, α_s2z_prior_scale).logpdf(α_s2z)

    # τ ~ HalfCauchy(0, 5). Keep the reusable endpoint call on its own
    # assignment before applying the truncation constant.
    τ_cauchy::Float64 = cauchy(0.0, 5.0).logpdf(τ)
    τ_prior::Float64 = log(2.0) + τ_cauchy

    effects_pointwise = plate(effects_s2z, τ, log_τ) do effect, effect_τ, effect_log_τ
        normal(;
            location = 0.0,
            scale = effect_τ,
            log_scale = effect_log_τ,
        ).logpdf(effect)
    end
    effects_prior_sum::Float64 = sum(effects_pointwise)

    # The vectorized density supplies K scale normalizers on a K - 1
    # dimensional subspace. This +log(τ) repairs that prior normalization; it
    # is not a transform Jacobian.
    subspace_normalization::Float64 = log_τ
    effects_prior::Float64 = effects_prior_sum + subspace_normalization
    prior::Float64 = α_s2z_prior + τ_prior + effects_prior

    pointwise = plate(observations, effects_s2z, observation_scales, α_s2z) do observed, effect, observation_scale, intercept
        normal(intercept + effect, observation_scale).logpdf(observed)
    end
    likelihood::Float64 = sum(pointwise)

    constrained_logdensity::Float64 = prior + likelihood
    unconstrained_prior::Float64 = prior + log_jacobian
    posterior::Float64 = constrained_logdensity + log_jacobian

    # Stochastically restore the common-shift direction removed by the
    # constraint. The caller supplies a standard-Normal innovation so the graph
    # stays pure and the reconstruction is replayable.
    mean_effect_variance::Float64 = τ^2 / K
    intercept_variance::Float64 = α_prior_sd^2
    reconstruction_weight::Float64 =
        mean_effect_variance / (intercept_variance + mean_effect_variance)
    reconstruction_sd::Float64 = sqrt(
        intercept_variance * mean_effect_variance /
        (intercept_variance + mean_effect_variance),
    )
    mean_effect_bayes::Float64 =
        reconstruction_weight * α_s2z +
        reconstruction_sd * reconstruction_innovation
    α_bayes::Float64 = α_s2z - mean_effect_bayes
    effects_bayes::AbstractVector{Float64} =
        effects_s2z .+ mean_effect_bayes
    superpopulation = (;
        α_bayes,
        effects_bayes,
        realized_effect_mean = mean_effect_bayes,
    )

    return posterior
end

unconstrained = [0.5, log(2.0), 0.25 .* collect(1:7)...]
observations = EIGHT_SCHOOLS_Y
observation_scales = EIGHT_SCHOOLS_SIGMA
α_prior_sd = 5.0
reconstruction_innovation = -0.25

requested_nodes = (:parameters, :prior, :likelihood)
evaluation_kernel = prepare(model;
    have = (:unconstrained, :observations, :observation_scales, :α_prior_sd),
    want = requested_nodes)
output = evaluation_kernel(
    unconstrained, observations, observation_scales, α_prior_sd,
)
parameters, prior, likelihood = output

# Reconstruction is a second cut through the same model graph. It starts from
# the constrained parameters produced above, so none of the transform or
# probability calculations enter this prepared function.
recovery_kernel = prepare(model;
    have = (:parameters, :α_prior_sd, :reconstruction_innovation),
    want = :superpopulation)
recovered = recovery_kernel(
    parameters, α_prior_sd, reconstruction_innovation,
)
@assert sum(recovered.effects_bayes) / length(recovered.effects_bayes) ≈
        recovered.realized_effect_mean
@assert recovered.α_bayes .+ recovered.effects_bayes ≈
        parameters.α_s2z .+ parameters.effects_s2z

docs_example = (;
    name = :sum_to_zero_logdensity,
    origin = "Inline sum-to-zero model with requested-only recovery",
    inputs = (;
        unconstrained,
        observations,
        observation_scales,
        α_prior_sd,
    ),
    model,
    kernel = evaluation_kernel,
    output,
    requested_nodes,
    recovery_inputs = (;
        parameters,
        α_prior_sd,
        reconstruction_innovation,
    ),
    recovery_kernel,
    recovered,
    normal_object = normal,
    cauchy_object = cauchy,
)
"""

function evaluate_sum_to_zero_source(; model_only::Bool = false)
    _evaluate_ppl_source(SUM_TO_ZERO_SOURCE, @__MODULE__; bindings = (
        :EIGHT_SCHOOLS_Y, :EIGHT_SCHOOLS_SIGMA,
    ), model_only)
end

const _SUM_TO_ZERO_GRAPH_TEMPLATE = Ref{KernelSpec}()

function __init__()
    _SUM_TO_ZERO_GRAPH_TEMPLATE[] = evaluate_sum_to_zero_source(; model_only = true).model
    nothing
end

"""
    build_sum_to_zero_graph()

Build the Eight-Schools-shaped sum-to-zero model and stochastic
super-population reconstruction as one declarative `KernelSpec`. The Stan
pivot transform and recovery equations are authored inline; Normal and Cauchy
are reused from `ReactiveKernelsDistributionKernels`.
"""
function build_sum_to_zero_graph()
    compose(_SUM_TO_ZERO_GRAPH_TEMPLATE[])
end

function demo()
    artifact = evaluate_sum_to_zero_source()
    parameters, prior, likelihood, superpopulation = artifact.output
    println("sum-to-zero parameters = ", parameters)
    println("log prior = ", prior, ", log likelihood = ", likelihood)
    println("recovered super-population draw = ", superpopulation)
    nothing
end

end # module SumToZeroExample

if abspath(PROGRAM_FILE) == @__FILE__
    SumToZeroExample.demo()
end
