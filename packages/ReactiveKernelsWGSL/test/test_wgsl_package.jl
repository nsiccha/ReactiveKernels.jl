module TestWGSLPackage
# The package itself, and what a request says without it.
using ReactiveKernels, ReactiveKernelsWGSL, Test
using ReactiveKernels: Emission

@kernel doubled(x::Float64) = begin
    y = 2.0 * x
end

@testset "ReactiveKernelsWGSL" begin
    source = wgsl_source(doubled, 1.5)
    @test source isa WGSLSource && occursin("fn ", source.shader)
    @test occursin("export async function prepare", string(source))
    @test isempty(wgsl_refusals(doubled, 1.5))
    # Without the package a request names it.
    target = pop!(Emission.TARGETS, :wgsl)
    try
        @test_throws "using ReactiveKernelsWGSL" wgsl_source(doubled, 1.5)
        @test_throws Emission.MissingTargetError(:wgsl, :wgsl_precision) wgsl_precision(doubled, (1.5,))
    finally
        Emission.register_target!(:wgsl, target)
    end
end
end
