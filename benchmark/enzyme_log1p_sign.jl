# Plain-Enzyme reproducer; no ReactiveKernels dependency.
# The slope of `c * log1p(-x)` by `x` at `x = 1` is infinite, `-Inf` for a positive
# `c` and `Inf` for a negative one. Enzyme gives the other sign, in Reverse and in
# Forward. `c * log(1 - x)` is right.
# `beta(a, b).logpdf(x)` has the term `(b - 1) * log1p(-x)`, so its slope by `x` has
# the wrong sign at `x = 1` where it is infinite.
# Read with Julia 1.10.12, Enzyme 0.13.235 (registered) and 0.13.234 (dogfood
# f534cd912): wrong in both. Reported as Enzyme/snags/log1p-neg-x-slop-ff7b0d95, and
# repaired on the `dogfood` line of Enzyme by `0bbe93fc7` (`signed_zero_divisors`).
# Run in an environment with Enzyme:
#     julia --project=<environment> benchmark/enzyme_log1p_sign.jl

using Enzyme

by_log1p(x, c) = c * log1p(-x)
by_log(x, c) = c * log(1 - x)

let wrong = 0
    println("LOG1P Enzyme ", pkgversion(Enzyme), ", ", Enzyme.API.libEnzyme, ", Julia ", VERSION)
    for f in (by_log1p, by_log), c in (1.0, -0.5)
        reverse = Enzyme.autodiff(Reverse, Const(f), Active, Active(1.0), Const(c))[1][1]
        forward = Enzyme.autodiff(Forward, Const(f), Duplicated(1.0, 1.0), Const(c))[1]
        right = -c * Inf
        ok = reverse == forward == right
        wrong += !ok
        println("LOG1P ", f, " at x = 1, c = ", c, ": reverse ", reverse, ", forward ", forward, ", right ", right, ok ? "" : "  WRONG")
    end
    println("LOG1P ", wrong, " of 4 wrong")
end
