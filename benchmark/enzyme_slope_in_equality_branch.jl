# Plain-Enzyme reproducer; no ReactiveKernels dependency.
# In a branch entered by `a == 1` the compiler may put the number 1 for `a` before
# Enzyme differentiates. The slope of a call on `a` in that branch is then 0.
# `beta(; logit_mu, precision).logpdf(x)` has such a branch at the ends of its
# interval, where a shape is exactly one. Its slope by the precision is `-Inf`
# there and came out as 1.
# Run in an environment with Enzyme and LogExpFunctions:
#     julia --project=<environment> benchmark/enzyme_slope_in_equality_branch.jl

using Enzyme, LogExpFunctions

# Each function is the same formula on both sides of its branch, written in two ways.
equality(a) = a == 1 ? xlogy(a - 1, 0.5) : (a - 1) * log(0.5)
equality_of_sine(a) = a == 1 ? 2 * sin(a) : sin(a) + sin(a)
two_orders(a) = !(a < 1 || a > 1) ? xlogy(a - 1, 0.5) : (a - 1) * log(0.5)
no_branch(a) = xlogy(a - 1, 0.5)

let wrong = 0
    println("EQUALITY Enzyme ", pkgversion(Enzyme), ", LogExpFunctions ", pkgversion(LogExpFunctions), ", Julia ", VERSION)
    for (f, right) in ((equality, log(0.5)), (equality_of_sine, 2 * cos(1.0)), (two_orders, log(0.5)), (no_branch, log(0.5)))
        reverse = Enzyme.autodiff(Reverse, Const(f), Active, Active(1.0))[1][1]
        forward = Enzyme.autodiff(Forward, Const(f), Duplicated(1.0, 1.0))[1]
        ok = reverse ≈ forward ≈ right
        wrong += !ok
        println("EQUALITY ", f, " at 1: reverse ", reverse, ", forward ", forward, ", right ", right, ok ? "" : "  WRONG")
    end
    println("EQUALITY ", wrong, " of 4 wrong")
end
