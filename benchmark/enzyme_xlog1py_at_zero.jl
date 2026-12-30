# Plain-Enzyme reproducer; no ReactiveKernels dependency.
# Reverse mode gives 0 for the slope of `xlog1py(x, y) = x * log1p(y)` by `x` at
# `x = 0`, where `log1p(y)` is right. `xlogy` is right: Enzyme's extension for
# LogExpFunctions has a rule for it. It has none for `xlog1py`, whose source
# returns a zero where `x` is zero.
# Distributions writes the Beta log density with `xlog1py(b - 1, -x)`. With `b = 1`
# its slope by `b` was wrong in the three cases tested at `x = 0.25` and at `x = 1`.
# At `x = 0` it was right, since the missing term `log1p(-x)` is zero there.
# Julia 1.10.12, Enzyme 0.13.234 (dogfood 450d6d986), LogExpFunctions 1.0.6.
# Reported as Enzyme/snags/xlog1py-slope-ze-8903df1b, and repaired on the `dogfood` line of
# Enzyme by `049fc4d39`. Enzyme 0.13.235, which is registered, has the fault.
# Run in an environment with Enzyme and LogExpFunctions:
#     julia --project=<environment> benchmark/enzyme_xlog1py_at_zero.jl

using Enzyme, LogExpFunctions

let wrong = 0
    for (f, slope, y) in ((xlogy, log, 0.25), (xlog1py, log1p, -0.25), (xlog1py, log1p, 0.5)),
        x in (0.0, 1e-3)

        got = Enzyme.autodiff(Reverse, f, Active, Active(x), Active(y))[1][1]
        ok = isapprox(got, slope(y); rtol = 1e-12)
        wrong += !ok
        println("XLOG1PY ", f, "(", x, ", ", y, ") by x: ", got, ", right ", slope(y),
                ok ? "" : "  WRONG")
    end
    println("XLOG1PY ", wrong, " of 6 wrong")
end
