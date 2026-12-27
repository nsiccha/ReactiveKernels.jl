using Test

# `docs/lint.jl` checks the pages as it is loaded, and throws an error that lists every problem.
@testset "documentation source contracts" begin
    @test include(joinpath(@__DIR__, "..", "..", "..", "docs", "lint.jl")) === nothing
end
