# Compare the product and gamma difference independently of a distribution.
# Run in the near-miss environment with one Julia and BLAS thread.
using Chairmarks, Printf, Random, ReactiveKernels, ReactiveKernelsDistributionKernels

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
