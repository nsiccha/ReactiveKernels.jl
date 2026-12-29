# The gradient of the log density of `beta` at the ends of the interval: by `x`, `a` and `b` the limits of the slopes inside, as the docstring of
# `beta` says, here and in what is printed of the gradient. The form by log odds promises no slopes there; what it gives is recorded.
module BetaEnds
using Test, ReactiveKernels
using ReactiveKernels: js_run, js_source, jax_source
using ReactiveKernelsDerivatives
using ReactiveKernelsDistributionKernels.DistributionKernelSources: beta
import ReactiveKernelsCpp, ReactiveKernelsJAX, ReactiveKernelsJS
include("../../ReactiveKernelsDistributionKernels/test/beta_end_slopes.jl")
include("../../ReactiveKernels/test/cpp_test_helpers.jl")
isdefined(@__MODULE__, :rk_jax_evaluate_cases) || include("../../ReactiveKernelsJAX/test/jax_python.jl")

@kernel by_shapes(x::Float64, a::Float64, b::Float64) = begin
    lp::Float64 = beta(a, b).logpdf(x)
end
@kernel by_log_odds(x::Float64, t::Float64, p::Float64) = begin
    lp::Float64 = beta(; logit_mu = t, precision = p).logpdf(x)
end

@testset "the slopes of `beta` at the ends of its interval, $name" for (name, density, active, points, limits, known) in (
        ("by the shapes", by_shapes, (:x, :a, :b), BETA_END_POINTS, beta_end_slopes, Dict()),
        ("by the log odds", by_log_odds, (:x, :t, :p), BETA_ODDS_END_POINTS, beta_odds_end_slopes, BETA_ODDS_KNOWN))
    gradient = gradient_kernel(density; active, want = :lp)
    slopes = map(name -> Symbol(name, :_bar), active)
    native = prepare(gradient; want = slopes)
    test_beta_slopes([native(point...) for point in points], points, limits, known)
    @testset "in JavaScript" begin
        if ReactiveKernelsJS.default_node() === nothing
            @test_skip "Node is needed"
        else
            there = js_run(js_source(gradient; want = slopes, name = :slopes), :slopes, points)
            @test all(answer -> answer.error === nothing, there)
            test_beta_slopes([Tuple(answer.value) for answer in there], points, limits, known)
        end
    end
    @testset "in C++" begin
        flags, boost = cpp_boost("boost/math/special_functions/digamma.hpp")
        if !boost
            @test_skip cpp_boost_skip("boost/math/special_functions/digamma.hpp")
        else
            cases = [NamedTuple{active}(point) for point in points]
            there = cpp_outcomes([slope => extract(gradient; want = slope) for slope in slopes], cases; runtime = :portable, want = identity, flags = [cpp_sanitizers(); flags])
            @test all(outcome -> outcome[1] == 0, Iterators.flatten(there[slope] for slope in slopes))
            test_beta_slopes([map(slope -> there[slope][i][2], slopes) for i in eachindex(cases)], points, limits, known)
        end
    end
    @testset "in JAX" begin
        if rk_jax_available()
            src = jax_source(gradient; want = slopes)
            there = rk_jax_evaluate_cases([(; src, args = point, grad = false, prepare = false) for point in points])
            test_beta_slopes([Tuple(answer.value) for answer in there], points, limits, known)
        else
            @test_skip "JAX is needed (RK_JAX_PYTHON)"
        end
    end
end
end
