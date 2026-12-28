module JaxPositionsTests
# `any`, `all`, `argmin`, `argmax`, `findmin` and `findmax` along a dimension in JAX.
using ReactiveKernels, Test
include("jax_python.jl")
include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "fixtures", "reductions_along_dimension.jl"))

@kernel along_position(x::Matrix{Float64}, i::Int) = begin
    at = argmin(x; dims = 2)[i]
    out = x[at] + at[2]
end
@kernel along_written(x::Matrix{Float64}) = begin
    out = let a = copy(x)
        a[argmin(x; dims = 2)] .= 0.0
        sum(a)
    end
end
@kernel along_slope(x::Matrix{Float64}) = begin
    out = sum(abs2, findmin(x; dims = 2)[1])
end

@testset "reductions along a dimension in JAX" begin
    @test prepare(along_truth; want = :out)(ALONG_X, 1.5)[1:5] == ALONG_ABOVE
    @test prepare(along_positions; want = :out)(ALONG_X)[6:10] == ALONG_LOWEST
    if rk_jax_available()
        sources = Dict(name => jax_source(kernel; want = :out) for (name, kernel, _) in ALONG_CASES)
        for (name, kernel, given) in ALONG_CASES
            @test isequal(rk_jax_evaluate(sources[name], :kernel, given).value,
                          prepare(kernel; want = :out)(given...))
        end
        x = [3.0 1.0; 2.0 5.0]
        @test rk_jax_evaluate(jax_source(along_position; want = :out), :kernel, (x, 2)).value == 3.0
        @test rk_jax_evaluate(jax_source(along_slope; want = :out), :kernel, (x,); grad = true).grad ==
            [[0.0, 2.0], [4.0, 0.0]]    # row by row
    end
    @test_throws "writing at a `Matrix{CartesianIndex{2}}`" jax_source(along_written; want = :out)
end
end
