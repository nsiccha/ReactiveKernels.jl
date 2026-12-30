# Plain-Enzyme reproducer; no ReactiveKernels dependency.
# The slope of `b / a` by `a` is `-(b / a) / a`. In Reverse registered Enzyme divides by
# `a * a`, which overflows from about 1.3e154 on, and that slope comes out as 0. In
# `a * log1p(b / a) + b * log1p(a / b)` the numerator overflows too. At `a = b` both
# slopes are then NaN, where `log(2)` is right. Forward is right.
# `beta(a, b).logpdf(x)` has these two terms for two extremely large shapes.
# Read with Julia 1.10.12 and Enzyme 0.13.235 (registered). Enzyme's `dogfood` line with
# the library f534cd912 is right.
# Run in an environment with Enzyme:
#     julia --project=<environment> benchmark/enzyme_quotient_of_large_numbers.jl

using Enzyme

quotient(a, b) = b / a
weighted(a, b) = a * log1p(b / a) + b * log1p(a / b)

let wrong = 0
    println("QUOTIENT Enzyme ", pkgversion(Enzyme), ", ", Enzyme.API.libEnzyme, ", Julia ", VERSION)
    for (f, slopes) in ((quotient, a -> (-1 / a, 1 / a)), (weighted, a -> (log(2), log(2)))), a in (1e150, 1e200, 1e306)
        reverse = Enzyme.autodiff(Reverse, Const(f), Active, Active(a), Active(a))[1]
        forward = (Enzyme.autodiff(Forward, Const(f), Duplicated(a, 1.0), Duplicated(a, 0.0))[1],
            Enzyme.autodiff(Forward, Const(f), Duplicated(a, 0.0), Duplicated(a, 1.0))[1])
        right = slopes(a)
        ok = all(isapprox.(reverse, right; rtol = 1e-12)) && all(isapprox.(forward, right; rtol = 1e-12))
        wrong += !ok
        println("QUOTIENT ", f, " by a and b at a = b = ", a, ": reverse ", reverse, ", forward ", forward, ", right ", right, ok ? "" : "  WRONG")
    end
    println("QUOTIENT ", wrong, " of 6 wrong")
end
