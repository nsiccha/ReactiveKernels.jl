# Plain-Enzyme reproducer; no ReactiveKernels dependency (Enzyme snag
# `enzyme-jl-revers-8d9f08c6`).
# Julia 1.10.12, Enzyme 0.13.225: the ordinary reverse gradient of a merge of
# sorted copies between two swapped buffers is silently [0, 0, 0]; central
# differences and runtime activity give [1, 3, -0.5]. One merged vector, or an
# input that is already sorted, gives the right gradient.
# `test/test_cpp_vararg_sources.jl` checks the C++ gradient of this shape
# against central differences until the backend is fixed.
# Run with: julia --project=<Enzyme environment> benchmark/enzyme_swapped_merge_activity.jl

module EnzymeSwappedMergeActivity
using Enzyme
function merge_sorted!(rv, a, b)
    i, j = 1, 1
    for k in 1:(length(a) + length(b))
        if j > length(b) || (i <= length(a) && !isless(b[j], a[i]))
            rv[k] = a[i]; i += 1
        else
            rv[k] = b[j]; j += 1
        end
    end
    rv
end
function combine(vectors)
    total = sum(length, vectors; init = 0)
    sorted, scratch = Vector{Float64}(undef, total), Vector{Float64}(undef, total)
    n = 0
    for a in vectors
        b = issorted(a) ? a : sort(a)
        merge_sorted!(scratch, view(sorted, 1:n), b)
        n += length(b)
        sorted, scratch = scratch, sorted
    end
    sorted
end
x = [0.5, 1.5, -0.25]
for (label, f) in (("two vectors", x -> sum(abs2, combine((x, [0.5])))),
                   ("one vector", x -> sum(abs2, combine((x,)))))
    ordinary = Enzyme.gradient(Enzyme.Reverse, f, x)[1]
    runtime = Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), f, x)[1]
    central = [(f(x .+ 1e-6 .* (eachindex(x) .== i)) - f(x .- 1e-6 .* (eachindex(x) .== i))) / 2e-6 for i in eachindex(x)]
    println("SWAPPED_MERGE ", label, " ordinary=", ordinary, " runtime_activity=", runtime,
            " central=", round.(central; digits = 6))
end
end
nothing
