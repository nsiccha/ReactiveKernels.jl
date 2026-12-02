using Test
using LinearAlgebra

# Exercise constructor parameterizations and density calls, without timing loops.
include(joinpath(@__DIR__, "..", "distributions_comparison.jl"))
include(joinpath(@__DIR__, "..", "scalar_distribution_gallery_comparison.jl"))
include(joinpath(@__DIR__, "..", "structured_distributions_comparison.jl"))

@testset "current distribution consumers" begin
    normal = DistributionComparison
    xs = [-1.0, 0.2, 1.7]
    reference = normal.distributions_reduce(0.3, 1.2, xs)
    @test normal.wren_dists_reduce(0.3, 1.2, xs) ≈ reference
    @test normal.wren_dists_loop(0.3, 1.2, xs) ≈ reference
    @test normal.RK_DIRECT_REDUCE(xs, 0.3, 1.2) ≈ reference

    gallery = ScalarDistributionGalleryComparison
    for family in gallery.FAMILIES
        @testset "$family" begin
            case = gallery._family_case(family, 3)
            expected = case.distributions(case.native...)
            @test case.rk(case.native...) ≈ expected
            @test case.wren_dists(case.native...) ≈ expected
        end
    end

    structured = StructuredDistributionComparison
    mvn = structured.mvn_inputs(3)
    dist = structured.Distributions.MvNormal(
        mvn.μ, Symmetric(mvn.chol * mvn.chol'))
    expected = structured._distributions_logpdf(dist, mvn.x)
    @test structured._wren_logdensity(
        structured._wren_mvn(mvn.μ, mvn.chol), mvn.x) ≈ expected
    @test structured.MVN_EXAMPLE.kernel(mvn.x, mvn.μ, mvn.chol) ≈ expected
end
