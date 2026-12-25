module ProbitInputTests

using Test, ReactiveKernels
import ReactiveKernels as RK
using DifferentiationInterface: AutoEnzyme
import Enzyme
using Distributions: Normal, logccdf, logcdf, logpdf
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    _normal_cdf, bernoulli, binomial

# `_normal_cdf(eta)` rounds to 1 above eta = 8.3 and to 0 below -38.5. A law
# scored from that probability gives an observed failure (success) the log
# density -Inf there, with a gradient of -Inf or NaN.
const ETAS = (-40.0, -9.0, -3.7, -0.4, 0.0, 0.4, 3.7, 9.0, 40.0)

log_success(eta) = logcdf(Normal(), eta)
log_failure(eta) = logccdf(Normal(), eta)
success_slope(eta) = exp(logpdf(Normal(), eta) - log_success(eta))
failure_slope(eta) = -exp(logpdf(Normal(), eta) - log_failure(eta))

@kernel bernoulli_rows(observed::Vector{Bool}, eta::Vector{Float64}) = begin
    terms = plate(observed, eta) do y, t
        bernoulli(; probit = t).logpdf(y)
    end
    total = sum(terms)
end
@kernel binomial_rows(observed::Vector{Int}, n::Vector{Int}, eta::Vector{Float64}) = begin
    terms = plate(observed, n, eta) do y, trials, t
        binomial(; n = trials, probit = t).logpdf(y)
    end
    total = sum(terms)
end

@testset "bernoulli and binomial take the probit's predictor" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)

    @testset "the link names the input" begin
        @test RK.kernel_input_port(bernoulli, :p, _normal_cdf) === :probit
        @test RK.kernel_input_port(binomial, :p, _normal_cdf) === :probit
        for p in (1e-12, 0.2, 0.5, 0.9)
            probit = prepare(extract(bernoulli; have = (:p,), want = :probit))(p)
            @test _normal_cdf(probit) ≈ p rtol = 1e-12
        end
    end

    @testset "bernoulli keeps both tails" begin
        kernel = prepare(bernoulli.logpdf; have = (:observed, :probit), want = :logpdf)
        ad = prepare_ad(kernel, backend, true, 0.3; active = :probit)
        for eta in ETAS
            @test kernel(true, eta) ≈ log_success(eta) rtol = 1e-13
            @test kernel(false, eta) ≈ log_failure(eta) rtol = 1e-13
            @test ad_gradient(ad, true, eta) ≈ success_slope(eta) rtol = 1e-12
            @test ad_gradient(ad, false, eta) ≈ failure_slope(eta) rtol = 1e-12
        end
        # The predictor is read directly: the plan forms no probability.
        chosen = first(split(explain(plan(bernoulli.logpdf;
            have = (:observed, :probit), want = :logpdf)), "Alternatives not selected:"))
        @test occursin("(observed, probit)", chosen)
        @test !occursin("(observed, p)", chosen)
    end

    @testset "binomial keeps both tails" begin
        kernel = prepare(binomial.logpdf; have = (:observed, :n, :probit), want = :logpdf)
        ad = prepare_ad(kernel, backend, 2, 5, 0.3; active = :probit)
        for eta in ETAS, (y, coefficient) in ((0, 0.0), (2, log(10.0)), (5, 0.0))
            @test kernel(y, 5, eta) ≈
                coefficient + y * log_success(eta) + (5 - y) * log_failure(eta) rtol = 1e-13
            @test ad_gradient(ad, y, 5, eta) ≈
                y * success_slope(eta) + (5 - y) * failure_slope(eta) rtol = 1e-12
        end
        @test kernel(-1, 5, 0.3) == -Inf
        @test kernel(6, 5, 0.3) == -Inf
        @test kernel(0, 0, 40.0) == 0
        # Without the terms that read only data, as an observation plate sums it.
        part = prepare(binomial.logkernel; have = (:observed, :n, :probit), want = :logkernel)
        slope = prepare_ad(part, backend, 2, 5, 0.3; active = :probit)
        for eta in ETAS, y in (0, 2, 5)
            @test part(y, 5, eta) ≈ y * log_success(eta) + (5 - y) * log_failure(eta) rtol = 1e-13
            @test ad_gradient(slope, y, 5, eta) ≈
                y * success_slope(eta) + (5 - y) * failure_slope(eta) rtol = 1e-12
        end
    end

    @testset "rows of a plate" begin
        eta = collect(ETAS)
        observed = Vector{Bool}(isodd.(eachindex(eta)))
        rows = prepare(bernoulli_rows; want = :total)
        @test rows(observed, eta) ≈
            sum(ifelse.(observed, log_success.(eta), log_failure.(eta))) rtol = 1e-13
        @test ad_gradient(prepare_ad(rows, backend, observed, eta; active = :eta), observed, eta) ≈
            ifelse.(observed, success_slope.(eta), failure_slope.(eta)) rtol = 1e-12
        counts, trials = mod.(eachindex(eta), 4), fill(3, length(eta))
        rows = prepare(binomial_rows; want = :total)
        @test rows(counts, trials, eta) ≈ sum(log.(Base.binomial.(trials, counts)) .+
            counts .* log_success.(eta) .+ (trials .- counts) .* log_failure.(eta)) rtol = 1e-13
        @test ad_gradient(prepare_ad(rows, backend, counts, trials, eta; active = :eta),
            counts, trials, eta) ≈
            counts .* success_slope.(eta) .+ (trials .- counts) .* failure_slope.(eta) rtol = 1e-12
    end
end

end
