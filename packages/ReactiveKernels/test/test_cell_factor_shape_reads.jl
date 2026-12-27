module CellFactorShapeReadsTests
using ReactiveKernels, Test
const RK = ReactiveKernels

# A shape read of a gather, `length(x[I])` or `size(x[I])` with `I` an array of
# integers, reads `I` in a cell factor graph: indexing by an array gives one
# entry per index. A factor term then evaluates an observed scan's bound
# `length(time)`, `time = t[rows[g]]`, without gathering the series' times
# (snag per-entry-scan-t-6139072c). A Boolean mask selects by value: its length
# is the count of `true`s, so that read keeps the gather.
@kernel shape_reads(q::Vector{Float64}, x::Vector{Float64}, I::Vector{Int},
                    mask::Vector{Bool}) = begin
    gathered = x[I]
    masked = x[mask]
    n = length(gathered)
    d = size(gathered)
    m = length(masked)
    total = q[1] * n + q[2] * d[1] + q[3] * m
    return total
end

# The recipe producing `name` in `spec`'s graph.
producer(spec, name) = only(r for r in spec.graph.recipes
                            if any(v -> v.name === name, r.outputs))

@testset "a cell factor reads the length of a gather from its index" begin
    f = RK._cell_factor_graph(shape_reads, :total)
    spec = f.spec
    @test only(producer(spec, :n).inputs).name === :I
    @test only(producer(spec, :d).inputs).name === :I
    @test only(producer(spec, :m).inputs).name === :masked
    q, x, I, mask = [1.0, 10.0, 100.0], [0.5, 1.5, 2.5], [3, 1, 3, 2], [true, false, true]
    expected = 1.0 * 4 + 10.0 * 4 + 100.0 * 2
    @test prepare(spec)(q, x, I, mask) == expected
    @test shape_reads(q, x, I, mask) == expected
    # The gather is not evaluated for its shape: a query of the length alone
    # does not compute it.
    p = RK.plan(spec; want = :n)
    @test !any(r -> any(v -> v.name === :gathered, r.outputs), p.recipes)
end

end
