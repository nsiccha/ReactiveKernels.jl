# Enzyme alone: `Base.mightalias` of one view that is given twice can turn false in a derivative.
#
#   julia --startup-file=no --project=<environment with Enzyme> benchmark/repro_enzyme_repeated_view.jl
#
# The two passive arguments are separate `Const` annotations of the same view. The active
# vector and its derivative have their own storage. Repaired when all 12 comparisons match.
# Without the repair the value and the gradient are those of the branch for `false`, without
# an error. `d === y` on the same views, and one dense array given twice, are right.
#
# Recorded on a Linux fleet host (x86_64), Julia 1.10.12, 2026-12-31:
#   registered Enzyme 0.13.242                    10 of 12, wrong for `by_overlap` of the view
#   Enzyme `dogfood` b931aa46, libEnzyme 22b9389b 12 of 12
# The repair is `view_aliasing` on the `dogfood` line, reported as `mightalias-of-tw-93e570b0`.
using Enzyme

by_overlap(q, d, y) = (Base.mightalias(d, y) ? 2.0 : 3.0) * sum(0.5 .* q)
by_identity(q, d, y) = (d === y ? 2.0 : 3.0) * sum(0.5 .* q)

function compare_view(f, q, d, y)
    same = d === y
    overlap = Base.mightalias(d, y)
    together = f === by_overlap ? overlap : same
    weight = together ? 2.0 : 3.0
    expected = weight * sum(0.5 .* q)
    slope = fill(0.5 * weight, length(q))
    x, dx = copy(q), zero(q)
    @assert !Base.mightalias(x, dx) && all(a -> !Base.mightalias(a, d) && !Base.mightalias(a, y), (x, dx))
    direct = f(x, d, y)
    @assert direct == expected && x == q && iszero(dx)
    _, value = autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(x, dx), Const(d), Const(y))
    @assert x == q && (d === y) == same && Base.mightalias(d, y) == overlap
    println("  ", f, " q=", q, " identical=", same, " mightalias=", overlap,
            " direct=", direct, " reverse_value=", value, " dq=", dx, " expected_dq=", slope,
            " value_ok=", value == direct, " gradient_ok=", dx == slope)
    flush(stdout)
    value == direct && dx == slope
end

function check_repeated_view()
    matrix = [1.0 2.0 3.0; 0.5 1.0 1.5; 2.0 4.0 6.0]
    saved = copy(matrix)
    col = view(matrix, :, 3)
    dense = copy(col)
    matches = Bool[]
    for (name, d, y) in (("view", col, col), ("dense", dense, dense), ("disjoint", col, view(matrix, :, 2)))
        println(name, " ", typeof((d, y)), " d=", d, " y=", y)
        for q in ([1.0, 0.5, 2.0], [2.0, 1.0, 4.0]), f in (by_overlap, by_identity)
            push!(matches, compare_view(f, q, d, y))
            @assert matrix == saved && dense == col
        end
    end
    println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), ", matched ", count(matches), "/", length(matches))
    all(matches)
end

if abspath(PROGRAM_FILE) == @__FILE__
    @assert check_repeated_view()
end
