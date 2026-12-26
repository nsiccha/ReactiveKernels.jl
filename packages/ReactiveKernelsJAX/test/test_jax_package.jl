module DeclaredNames

using ReactiveKernels, ReactiveKernelsJAX, Test
import ReactiveKernelsJAX as J

twice(x) = error("no Julia source to read")
squash(x) = x / (1 + abs(x))
J.translate_call(ctx::J.Context, f::typeof(twice), args::Vector{J.Operand}) =
    J.Operand(J.infix("*", ["2", only(args).code]), only(args).T)
J.elementwise(::typeof(squash)) = "jax.nn.soft_sign"

@kernel doubled(x::Float64) = begin
    y = twice(x)
end
@kernel squashed(x::Vector{Float64}) = begin
    y = squash.(x)
end

@testset "ReactiveKernelsJAX" begin
    @test occursin("2 * x", jax_source(doubled).text)
    @test occursin("jax.nn.soft_sign(x)", jax_source(squashed).text)
    @test J.with_float_type(() -> J.float_type(), Float32) === Float32
    @test_throws JAXEmissionError J.refuse("no")
end

end
