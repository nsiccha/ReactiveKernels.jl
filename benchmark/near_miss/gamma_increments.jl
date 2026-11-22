# Compare the product and gamma difference independently of a distribution.
# Run in the near-miss environment with one Julia and BLAS thread.
using Chairmarks, Printf, Random, ReactiveKernels, ReactiveKernelsDistributionKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma
import Enzyme

const RK = ReactiveKernels

function measure_rows(f, shapes, counts)
    result = 0.0
    for (i, m) in enumerate(counts)
        value, slope = f(shapes[mod1(i, length(shapes))], m)
        result += value + slope
    end
    return result
end

product(a, m) = (first(RK._logrising_product(a, m, false)), 0.0)
gamma_diff(a, m) = (RK._logrising_gamma_value(a, m), 0.0)
product_and_slope(a, m) = RK._logrising_product(a, m, true)

function compare_shapes(shapes, maxima)
    rng = Xoshiro(75)
    println(eltype(shapes), " shapes ", shapes)
    println("max count | product and gamma difference, ns/row | with shape partial, ns/row")
    for m in maxima
        counts = rand(rng, max(0, m - 4):m, 2048)
        times = map((product, gamma_diff, product_and_slope, RK._logrising_gamma_difference)) do f
            (@b measure_rows($f, $shapes, $counts) seconds=0.3).time * 1e9 / length(counts)
        end
        @printf("%9d | %8.2f  %8.2f | %8.2f  %8.2f\n", m, times...)
    end
end

compare_shapes([0.13, 0.94, 8.12, 39.03], (1, 2, 4, 8, 16, 24, 32, 48, 64, 80, 96, 128))
compare_shapes(Float32[0.13, 0.94, 8.12, 39.03], (2, 4, 8, 16, 24, 32))
compare_shapes(Float32[1e6, 3e6, 8e6, 1e7], (2, 4, 8, 16, 24, 32))

# The Float64 value crossover in the first sweep was between maxima 32
# and 48, and the joint shape partial crossed between 48 and 64. Time the
# ordinary reverse call as well, including the owned graph's domain check.
literal_increment(a, m) = loggamma(a + m) - loggamma(a)

function shifted_sum(f, shapes, counts, shift)
    total = zero(shift)
    for i in eachindex(counts, shapes)
        total += f(shapes[i] + shift, counts[i])
    end
    return total
end

function reverse_sum(f, shapes, counts)
    Enzyme.autodiff(Enzyme.ReverseWithPrimal, shifted_sum, Enzyme.Active,
        Enzyme.Const(f), Enzyme.Const(shapes), Enzyme.Const(counts),
        Enzyme.Active(zero(eltype(shapes))))
end

function compare_reverse(levels, maxima)
    shapes = repeat(levels, 512)
    rng = Xoshiro(75)
    println(eltype(shapes), " shapes ", levels, ", value and ordinary value-and-gradient")
    println("max count | rising and gamma, ns/row | rising and gamma with reverse, ns/row")
    for m in maxima
        counts = rand(rng, max(0, m - 4):m, length(shapes))
        d = zero(eltype(shapes))
        times = map((RK._rk_logrising, literal_increment)) do f
            value = (@b shifted_sum($f, $shapes, $counts, $d) seconds=0.3).time
            joint = (@b reverse_sum($f, $shapes, $counts) seconds=0.3).time
            (value, joint) .* (1e9 / length(shapes))
        end
        @printf("%9d | %8.2f  %8.2f | %8.2f  %8.2f\n",
                m, times[1][1], times[2][1], times[1][2], times[2][2])
        flush(stdout)
    end
end

compare_reverse([0.13, 0.94, 8.12, 39.03], (8, 16, 32, 48, 64))
compare_reverse(Float32[0.13, 0.94, 8.12, 39.03], (8, 16, 24))
compare_reverse(Float32[1e6, 3e6, 8e6, 1e7], (4, 8, 16))
compare_reverse([0.13, 0.94, 8.12, 39.03], (69, 200))
compare_reverse([256.0, 2048.0, 1e7, exp(40.0)], (64, 69, 200))

# Absolute error against log of the finite product in extended precision.
# At sufficiently large shapes, adding a positive count rounds back to a.
println("Float64 shape | count | absolute error, two gammas and bounded rising factorial")
for e in (20, 24, 30, 32, 40, 48, 52, 54, 60), m in (1, 3, 32)
    a = 2.0^e
    reference = sum(j -> log(big(a) + j), 0:m-1)
    literal = literal_increment(a, m)
    stable = RK._rk_logrising(a, m)
    @printf("2^%2d | %2d | %.3g  %.3g\n", e, m, Float64(abs(literal - reference)),
            Float64(abs(stable - reference)))
end
