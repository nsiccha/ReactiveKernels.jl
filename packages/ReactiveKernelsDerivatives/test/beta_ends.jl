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
@kernel rows_by_log_odds(x::Vector{Float64}, t::Float64, p::Float64) = begin
    rows = plate(x) do xi
        beta(; logit_mu = t, precision = p).logpdf(xi)
    end
    lp::Float64 = sum(rows)
end
@kernel below_zero(x::Float64) = begin
    lp::Float64 = ifelse(x < 0.0, 1.0, 0.0)
end

# Far from 0 each row's slope by the log odds is -1 above and 1 below, and the slope by the precision the logarithm of `x` or of `1 - x` plus `1 / p`.
@testset "slopes of eight rows at the log odds $t" for t in (667.0, 668.0, 709.5, -709.5)
    slopes = prepare(gradient_kernel(rows_by_log_odds; active = (:t, :p), want = :lp); want = (:t_bar, :p_bar))
    by_t, by_p = slopes(fill(0.5, 8), t, 8.0)
    @test by_t ≈ -8 * sign(t) && by_p ≈ 8 * (log(0.5) + 1 / 8)
end

@testset "the slopes of `beta` at the ends of its interval, $name" for (name, density, active, points, limits, known) in (
        ("by the shapes", by_shapes, (:x, :a, :b), [BETA_END_POINTS; BETA_LARGE_POINTS], beta_end_slopes, Dict()),
        ("by the log odds", by_log_odds, (:x, :t, :p), BETA_ODDS_END_POINTS, beta_odds_end_slopes, BETA_ODDS_KNOWN))
    gradient = gradient_kernel(density; active, want = :lp)
    slopes = map(name -> Symbol(name, :_bar), active)
    native = prepare(gradient; want = slopes)
    test_beta_slopes([native(point...) for point in points], points, limits, known)
    # Outside the interval every slope is 0, also where the normalization has an infinite slope or none.
    odd = (NaN, Inf, -Inf, 0.0, 5.0e-324, 1.0e-310, 0.5, 1.0e306, 1.7e308, -1.0)
    @testset "outside the interval at $x, with the parameters $u and $w" for x in (-0.3, 1.5, -Inf, Inf, NaN), u in (odd..., 700.0, 710.0, -745.0), w in (odd..., 8.0)
        @test native(x, u, w) == (0.0, 0.0, 0.0)
    end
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
            # Just below 0 Julia has slopes of 0. JAX 0.12.2.dev20261226 on a CPU takes such an `x` for 0 where the law compares it, and then gives the
            # slopes of the end by `a` and `b`. By `x` that is the slope of the end for (1, 2), but `-Inf` for (2, 3), where it is `Inf` at 0. A small
            # program asks JAX which it does. For (2, 3) at -1e-310 the log density stays `-Inf`, and only the slopes are others.
            outside = density === by_shapes ? [((-nextfloat(0.0), 1.0, 2.0), -1.0), ((-1.0e-310, 2.0, 3.0), -Inf)] : []
            below = jax_source(below_zero; want = :lp)
            asked = [(; src, args) for (args, _) in outside for src in (src, below) for args in (src === below ? args[1:1] : args,)]
            answers = isempty(outside) ? [] : rk_jax_evaluate_cases([(; case..., grad = false, prepare = false) for case in asked])
            @test length(answers) == 2length(outside)
            @testset "a subnormal x below 0: $point" for (i, (point, by_x)) in enumerate(outside)
                theirs, below_0 = Tuple(answers[2i-1].value), only(answers[2i].value)
                @test length(theirs) == 3 && below_0 in (0.0, 1.0)
                @test Tuple(native(point...)) == (0.0, 0.0, 0.0)
                right = below_0 == 0 ? (by_x, Tuple(native(0.0, point[2], point[3]))[2:3]...) : (0.0, 0.0, 0.0)
                @test all(((a, b),) -> a ≈ b, zip(theirs, right))
            end
        else
            @test_skip "JAX is needed (RK_JAX_PYTHON)"
        end
    end
end
end
