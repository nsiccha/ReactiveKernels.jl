# Standalone CPU reproducer: only Enzyme is required.
#
# On Julia 1.12.7, Enzyme 0.13.235 failed to differentiate a view when the
# function computed both the data and the index vector:
#   IllegalTypeAnalysisException: Enzyme compilation failed due to illegal type analysis.
#   ... memmove, myunsafe_copyto!, copy, unaliascopy, unalias, view
# Base checks whether the indices alias the parent before taking the view.
# The copy on the aliasing branch can fail type analysis even when the
# arrays have separate storage.  The old dogfood build 450d6d986 also
# failed on the joined vector.  The dogfood repair is `view_index_copy`
# (86bc3520).  Compare the checked lane view in partial_evaluation.jl.
using Enzyme

const V = [0.1, 0.2]
const LANES = [1, 1, 2]
cases = (
    "view(s .* V, [1, 1, 2])" => s -> sum(view(s .* V, [1, 1, 2])),
    "view(vcat([s], Float64[]), ones(Int, 3))" =>
        s -> sum(view(vcat([s], Vector{Float64}(undef, 0)), ones(Int, 3))),
    "control: lanes from outside" => s -> sum(view(s .* V, LANES)),
    "control: (s .* V)[[1, 1, 2]]" => s -> sum((s .* V)[[1, 1, 2]]),
    "control: unsafe_view" => s -> sum(Base.unsafe_view(s .* V, [1, 1, 2])),
)
println("Enzyme ", pkgversion(Enzyme), ", Julia ", VERSION)
for (label, f) in cases
    expected = f(1.0)   # every case is linear in `s`
    result = try
        slope = only(only(autodiff(Reverse, f, Active, Active(0.3))))
        isapprox(slope, expected) ? "OK  d/ds = $slope" : "WRONG  d/ds = $slope, not $expected"
    catch e
        string(nameof(typeof(e)))
    end
    println(rpad(label, 44), result)
end
