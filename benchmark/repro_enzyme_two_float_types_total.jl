# Standalone CPU reproducer: only Enzyme is required.
#
# Reverse mode (static activity analysis, the default) stops at a sum of values
# that can each be a `Float32` or a `Float64`:
#   no_loop      EnzymeNoDerivativeError, or EnzymeNoTypeError for the second x
#   the others   IllegalTypeAnalysisException: Enzyme compilation failed due to
#                illegal type analysis
# Both inputs stay away from the jump at 0.5. No case gives a wrong number. One
# such value alone (`one_cell`) differentiates. A summed plate whose cells are
# `Float32` in one arm and `Float64` in the other has this total; its value is
# right, and its gradient stops here.
# Reported to the Enzyme tree: snag `reverse-stops-at-73b4b014`.
# Recorded on a Linux fleet host, 2026-12-28, Julia 1.10.12, Enzyme 0.13.234 on
# the dogfood line (94ead06784811d2b09f35db913427baf9b652a82), EnzymeCore 0.8.32.
using Enzyme

cell(a, s) = a > 0.5 ? Float32(a * s) : a * a * s

one_cell(x, s) = Float64(cell(x[1], s))
no_loop(x, s) = Float64(cell(x[1], s) + cell(x[2], s))
function loop(x, s)
    total = 0.0f0
    for a in x
        total = total + cell(a, s)
    end
    Float64(total)
end
# The total starts from its first value.
struct First end
add(total, value) = total + value
add(::First, value) = value
function from_first(x, s)
    total = First()
    for a in x
        total = add(total, cell(a, s))
    end
    Float64(total)
end
base_sum(x, s) = Float64(sum(Union{Float32,Float64}[cell(a, s) for a in x]))

for m in (Enzyme, Enzyme.EnzymeCore)
    println(nameof(m), " ", pkgversion(m), " ", pkgdir(m))
end
println("Julia ", VERSION)
for (f, cells) in ((one_cell, 1), (no_loop, 2), (loop, typemax(Int)),
                    (from_first, typemax(Int)), (base_sum, typemax(Int))),
        x in ([0.1, 0.7, 0.3], [0.7, 0.2])
    s = 1.5
    expected = [i > cells ? 0.0 : a > 0.5 ? s : 2a * s for (i, a) in enumerate(x)]
    result = try
        gradient = zero(x)
        autodiff(ReverseWithPrimal, f, Active, Duplicated(copy(x), gradient), Const(s))
        isapprox(gradient, expected; rtol = 1e-6) ? "ok" : "WRONG $gradient for $expected"
    catch err
        "STOPS " * first(split(sprint(showerror, err), '\n'))
    end
    println(rpad(string(f), 10), " ", x, " ", result)
end
