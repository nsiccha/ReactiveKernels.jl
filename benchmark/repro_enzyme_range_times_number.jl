# Standalone CPU reproducer: only Enzyme is required.
#
# Each function makes the four numbers `a`, `2a`, `3a` and `4a` and returns the
# first plus two times the last, so its slope in `a` is 9. In the first three the
# numbers are a range, in the last one a vector.
#
# Registered Enzyme 0.13.244 on Julia 1.12.7 gives 0 for the three ranges, in
# reverse and in forward mode, without an error. Enzyme's `dogfood` line gives 9
# for all four (`e990d16e` with library `22b9389b`, Julia 1.12.7).
#
#   julia --project=<environment with Enzyme> repro_enzyme_range_times_number.jl
using Enzyme

read_ends(E) = E[1] + 2.0 * E[4]
dotted(a) = read_ends(a .* (1:4))
product(a) = read_ends(a * (1:4))
with_step(a) = read_ends(range(a; step = a, length = 4))
in_a_vector(a) = read_ends(a .* [1, 2, 3, 4])

println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), " from ", pathof(Enzyme))
for f in (dotted, product, with_step, in_a_vector)
    slope(call) = try
        got = call()
        (got ≈ 9.0 ? "right  " : "WRONG  ") * string(got)
    catch err
        "stops  " * string(nameof(typeof(err)))
    end
    println(rpad(nameof(f), 12),
        "  reverse ", rpad(slope(() -> autodiff(Reverse, Const(f), Active, Active(0.4))[1][1]), 12),
        "  forward ", slope(() -> autodiff(Forward, Const(f), Duplicated(0.4, 1.0))[1]))
end
