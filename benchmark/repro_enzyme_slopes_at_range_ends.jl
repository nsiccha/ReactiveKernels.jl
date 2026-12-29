# Backend-only reproducer: slopes that are NaN, infinite or zero where the value and the
# exact slope are finite. No RK code is loaded.
#
# Each function sums a term per entry, and the slope in the shared divisor `s` is compared
# with the exact one. All of them are normal numbers but that of `y / s / c`, which is
# subnormal, `-2.0^-1040`.
#
# `guarded` and `taken_out` have the shape that RK's summed-plate pass writes: the shared
# factor is computed once, checked, and multiplied by the sum, and the loop as written
# runs where a check fails.
#
# Registered Enzyme 0.13.234 (EnzymeCore 0.8.31) gets 17 of the 22 slopes wrong on Julia 1.12.7, and 16 on 1.10.12.
# The `dogfood` line with its declared libEnzyme build gets all of them right, on 1.12.7 (`4bd0df98`,
# build `3b3f43a9`) and on 1.10.12 (`450d6d98`, build `f534cd91`). Not known is which instruction loses
# them, and which part of that line repairs it. A possible cause is `fast` on the derivative's arithmetic:
# it allows another order of the products, and `y * y` overflows where `(y / s) * (y / s)` does not. Another
# is the zero adjoint of the part that a check discards, times an infinite number.
#
# Run with an environment containing Enzyme; the exit code is 1 if a slope is wrong:
# julia --project=<env> benchmark/repro_enzyme_slopes_at_range_ends.jl
using Enzyme

isnormal(x) = isfinite(x) && abs(x) >= floatmin(x)
square(y, s, c) = (z = y / s; z * z)
twice(y, s, c) = y / s / s * c
both(y, s, c) = y / s / c

@noinline function rows(term, y, s, c)
    total = 0.0
    @inbounds @simd for i in eachindex(y)
        total += term(y[i], s, c)
    end
    total
end
one_row(term, y, s, c) = term(@inbounds(y[1]), s, c)

@noinline function guarded(term, y, s, c)          # `inv(s)^2 * sum(y^2)`
    n = length(y); fast = n > 0; total = 0.0
    if fast
        factor = inv(s)^2; fast = isnormal(factor)
        if fast
            partial = 0.0
            @inbounds @simd for i in eachindex(y)
                partial += y[i]^2
            end
            fast = isfinite(partial) && partial >= n * floatmin(partial)
            if fast
                t = factor * partial; fast = isfinite(t)
                fast && (total += t)
            end
        end
    end
    fast ? total : rows(term, y, s, c)
end

@noinline function taken_out(term, y, s, c)        # `inv(s) * inv(c) * sum(y)`
    total, fast = 0.0, false
    u = inv(s)
    if isnormal(u)
        v = inv(c)
        if isnormal(v)
            factor = u * v
            if isnormal(factor)
                partial = 0.0
                @inbounds @simd for i in eachindex(y)
                    partial += y[i]
                end
                fast = isfinite(partial) && isfinite(factor * partial)
                fast && (total = factor * partial)
            end
        end
    end
    fast ? total : rows(term, y, s, c)
end

const SQUARES = [(1e-170, 1e-150, 1.0), (1e-160, 1e-150, 1.0), (1e-150, 1e-150, 1.0), (1e160, 1e10, 1.0), (2.0, 1.3, 1.0)]
const CASES = [
    (square, (rows, one_row, guarded), SQUARES, (y, s, c) -> -2 * y^2 / s^3),
    (twice, (rows, one_row), [(3 * 2.0^535, 3 * 2.0^535, 2.0^535), (3 * 2.0^-535, 3 * 2.0^-535, 2.0^-535)], (y, s, c) -> -2 * y / s^3 * c),
    (both, (rows, one_row, taken_out), [(2.0^-520, 2.0^520, 2.0^-520)], (y, s, c) -> -y / s^2 / c),
]

function check()
    wrong = 0
    for (term, shapes, points, exact) in CASES, (y, s, c) in points, shape in shapes
        found = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(shape), Enzyme.Active, Enzyme.Const(term),
            Enzyme.Const([y]), Enzyme.Active(s), Enzyme.Active(c))[1][3]
        right = Float64(exact(big(y), big(s), big(c)))
        # A slope below the normal numbers has fewer digits.
        good = isapprox(found, right; rtol = 1e-12, atol = 4 * nextfloat(0.0))
        wrong += !good
        println(good ? "right  " : "WRONG  ", rpad(term, 7), rpad(shape, 10), " y ", y, " s ", s, " c ", c, ": ", found, good ? "" : " for $right")
    end
    wrong
end

println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), " ", pkgdir(Enzyme), ", EnzymeCore ", pkgversion(Enzyme.EnzymeCore), " ", pkgdir(Enzyme.EnzymeCore))
println("libEnzyme ", Enzyme.Compiler.Enzyme_jll.libEnzyme_path)
isdefined(Enzyme, :dogfood_libenzyme) && println("dogfood_libenzyme() ", Enzyme.dogfood_libenzyme())
const WRONG = check()
println(WRONG, " slopes wrong")
exit(WRONG > 0)
