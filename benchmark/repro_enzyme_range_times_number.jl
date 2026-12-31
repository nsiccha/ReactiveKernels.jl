# Standalone CPU reproducer: only Enzyme is required.
#
# Each function makes the four numbers `a`, `2a`, `3a` and `4a` and returns the
# first plus two times the last, so its slope in `a` is 9 for every `a`. In the
# first three the numbers are a range, in the last one a vector.
#
# Registered Enzyme 0.13.244 gives 0 for the three ranges, without an error, at
# 0.0, 0.4, 1/3 and 1.234567, and 9 at pi/10. The vector is right everywhere. That
# holds in reverse and in forward mode, on Julia 1.10.12 and 1.12.7. Enzyme's
# `dogfood` line gives 9 in all cases (`e990d16e` with library `22b9389b`).
#
#   julia --project=<environment with Enzyme> repro_enzyme_range_times_number.jl
using Enzyme

read_ends(E) = E[1] + 2.0 * E[4]
dotted(a) = read_ends(a .* (1:4))
product(a) = read_ends(a * (1:4))
with_step(a) = read_ends(range(a; step = a, length = 4))
in_a_vector(a) = read_ends(a .* collect(1:4))

println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), " from ", pathof(Enzyme))
# Julia makes the range from whole numbers where `a` equals a fraction of whole numbers up to
# 2^24, as the first four do (1.234567 is 1234567/1000000), and from `a` itself otherwise.
for a in (0.0, 0.4, 1 / 3, 1.234567, pi / 10), f in (dotted, product, with_step, in_a_vector)
    slope(call) = try
        got = call()
        (got ≈ 9.0 ? "right  " : "WRONG  ") * string(got)
    catch err
        "stops  " * string(nameof(typeof(err)))
    end
    println("a = ", rpad(a, 20), rpad(nameof(f), 12),
        "  reverse ", rpad(slope(() -> autodiff(Reverse, Const(f), Active, Active(a))[1][1]), 28),
        "  forward ", slope(() -> autodiff(Forward, Const(f), Duplicated(a, 1.0))[1]))
end
