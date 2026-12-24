using ReactiveKernels, ReactiveKernelsJS, Test

@kernel doubled(x::Float64) = begin
    y = 2 * x
end

@testset "ReactiveKernelsJS" begin
    @test occursin("export", js_source(doubled))
    @test ReactiveKernelsJS.translate_call isa Function
end
