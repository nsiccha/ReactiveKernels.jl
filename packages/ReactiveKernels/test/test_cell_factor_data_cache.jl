module CellFactorDataCacheTests
using ReactiveKernels, Test
const RK = ReactiveKernels

# A frontend that keeps a data store per binding (`_data_cache`, as RKPPL's
# `prepare_cell_factors` does) evaluates the factor graph's bound data prefix
# through that store. `w` reads bound data alone, so it is that prefix; the sum
# also reads the live `q`, so it is a factor. The call into the store once
# lost its arguments when the prefix runner gained two (snag
# cell-factor-grap-4db55360): every such query threw a MethodError.
@kernel cached_factor(q::Vector{Float64}, x::Vector{Float64}, rows::Vector{Int}) = begin
    w = exp.(x)
    result = sum(q[rows] .* w)
    return result
end

@testset "a cell factor graph evaluates its bound data prefix through a data store" begin
    q, x, rows = [1.0, -2.0, 0.5], [0.1, 0.2, -0.3, 0.4], [3, 1, 2, 3]
    bound = (; x, rows)
    plain = RK._cell_factor_graph(cached_factor, :result; bound)
    store = RK._DataValues(cached_factor.graph)
    cached = RK._cell_factor_graph(cached_factor, :result; bound, _data_cache = store)
    # The store ran the prefix and keeps its result for later queries.
    @test any(v -> v isa Vector{Float64} && v == exp.(x), values(store.values))
    # Either way the factors are the same.
    @test length(cached.sums) == length(plain.sums) == 1
    @test cached.lost_rows == plain.lost_rows
    expected = sum(q[rows] .* exp.(x))
    @test prepare(plain.spec)(q, x, rows) ≈ expected
    @test prepare(cached.spec)(q, x, rows) ≈ expected
    # Another binding through the same store reads its own data.
    y = [0.3, -0.1, 0.0, 0.2]
    again = RK._cell_factor_graph(cached_factor, :result; bound = (; x = y, rows),
                                  _data_cache = store)
    @test any(v -> v isa Vector{Float64} && v == exp.(y), values(store.values))
    @test prepare(again.spec)(q, y, rows) ≈ sum(q[rows] .* exp.(y))
end

end
