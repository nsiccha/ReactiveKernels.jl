# The slopes of the log density of `beta` at the ends of the interval, for the
# tests of this package and of ReactiveKernelsDerivatives. By `x`, `a` and `b`
# they are the limits of the slopes inside, as the docstring states.
import SpecialFunctions

const BETA_END_POINTS = [(x, a, b) for (a, b) in ((1.0, 1.0), (1.0, 2.0), (2.0, 1.0), (2.0, 3.0), (0.5, 1.0), (1.0, 0.5), (0.5, 0.5), (0.5, 2.0)) for x in (0.0, 1.0)]

function beta_end_slopes(x, a, b)
    # `near` is the shape on the side of this end. Its power decides.
    sign, near, far = x == 0 ? (1, a, b) : (-1, b, a)
    by_x = near == 1 ? -sign * (far - 1) : sign * (near > 1 ? Inf : -Inf)
    by_far = SpecialFunctions.digamma(a + b) - SpecialFunctions.digamma(far)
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
# number of the slope to what is returned there today.
function test_beta_slopes(got, points, limits, known = Dict())
    @test length(got) == length(points) && issubset(first.(keys(known)), points)
    @testset "at $point" for (slopes, point) in zip(got, points)
        @test length(slopes) == 3
        for (i, (slope, limit)) in enumerate(zip(slopes, limits(point...)))
            if haskey(known, (point, i))
                @test_broken beta_slope_agrees(slope, limit)
                @test beta_slope_agrees(slope, known[(point, i)])
            else
                @test beta_slope_agrees(slope, limit)
            end
        end
    end
end
