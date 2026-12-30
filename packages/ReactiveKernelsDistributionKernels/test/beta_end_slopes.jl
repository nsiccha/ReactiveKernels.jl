# The slopes of the log density of `beta` at the ends of the interval, for the
# tests of this package and of ReactiveKernelsDerivatives. By `x`, `a` and `b`
# they are the limits of the slopes inside, as the docstring states.
import SpecialFunctions

const BETA_END_POINTS = [(x, a, b) for (a, b) in ((1.0, 1.0), (1.0, 2.0), (2.0, 1.0), (2.0, 3.0), (0.5, 1.0), (1.0, 0.5), (0.5, 0.5), (0.5, 2.0)) for x in (0.0, 1.0)]

# Two shapes for which `logbeta` of SpecialFunctions 2.9.2 overflows, so that
# `_subtract_large_logbeta` stands in for it. The sum of the last two overflows.
const BETA_LARGE_SHAPES = ((2.555e305, 2.555e305), (1.0e306, 1.0e306), (2.555e305, 1.0e308), (1.0e308, 2.555e305), (1.0e308, 1.7e308))
const BETA_LARGE_POINTS = [(x, a, b) for (a, b) in BETA_LARGE_SHAPES for x in (0.0, 1.0)]

function beta_end_slopes(x, a, b)
    # `near` is the shape on the side of this end. Its power decides.
    sign, near, far = x == 0 ? (1, a, b) : (-1, b, a)
    by_x = near == 1 ? -sign * (far - 1) : sign * (near > 1 ? Inf : -Inf)
    by_far = isfinite(a + b) ? SpecialFunctions.digamma(a + b) - SpecialFunctions.digamma(far) : log1p(near / far)
    x == 0 ? (by_x, -Inf, by_far) : (by_x, by_far, -Inf)
end

# The form by log odds promises no slopes at the ends. At log odds of zero both
# shapes are half the precision, and these are the limits by `x`, `logit_mu` and
# `precision`.
const BETA_ODDS_END_POINTS = [(x, 0.0, precision) for precision in (1.0, 2.0, 4.0) for x in (0.0, 1.0)]

function beta_odds_end_slopes(x, logit_mu, precision)
    by_x, by_a, by_b = beta_end_slopes(x, precision / 2, precision / 2)
    (by_x, precision / 4 * (by_a - by_b), (by_a + by_b) / 2)
end

# What the generated gradient and `jax.grad` return there today, where that is
# not the limit: two infinite parts of a shape's slope cancel at `x = 0`.
const BETA_ODDS_KNOWN = Dict(((0.0, 0.0, precision), 2) => NaN for precision in (1.0, 2.0, 4.0))

beta_slope_agrees(got, limit) = isequal(got, limit) || isapprox(got, limit; atol = 1e-10, rtol = 1e-10)

# Each slope is its limit, but for those in `known`, which maps a point and the
# number of the slope to what is returned there today. Those in `or_right` may also be
# their limit: a release of Enzyme can repair them at any time.
function test_beta_slopes(got, points, limits, known = Dict(); or_right = Dict())
    @test length(got) == length(points) && issubset(first.([keys(known)...; keys(or_right)...]), points)
    @testset "at $point" for (slopes, point) in zip(got, points)
        @test length(slopes) == 3
        for (i, (slope, limit)) in enumerate(zip(slopes, limits(point...)))
            at = (point, i)
            if haskey(known, at) || haskey(or_right, at) && !beta_slope_agrees(slope, limit)
                @test_broken beta_slope_agrees(slope, limit)
                @test isequal(slope, haskey(known, at) ? known[at] : or_right[at])   # the very number that was read
            else
                @test beta_slope_agrees(slope, limit)
            end
        end
    end
end
