module DeclaredNames

using ReactiveKernels, ReactiveKernelsJAX, Test
import ReactiveKernelsJAX as J
include("jax_python.jl")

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

@traceable function ramp(n, offset)
    weights = zeros(n)
    for i in 1:n
        weights[i] = offset + i
    end
    weights
end
function J.translate_call(ctx::J.Context, f::typeof(ramp), args::Vector{J.Operand})
    w = J.host_call(ctx, f, args)
    @test J.is_known(ctx, w)
    J.Operand("jnp.asarray(" * w.code * ")", w.T)
end
@kernel weighted(x::Vector{Float64}, y::Vector{Float64}) = begin
    weights = ramp(length(x), length(y))
    total = sum(x .* weights)
    return total
end
@kernel dynamic_offset(x::Vector{Float64}, offset::Float64) = begin
    weights = ramp(length(x), offset)
end

@testset "ReactiveKernelsJAX" begin
    @test occursin("2 * x", jax_source(doubled).text)
    @test occursin("jax.nn.soft_sign(x)", jax_source(squashed).text)
    @test J.with_float_type(() -> J.float_type(), Float32) === Float32
    @test_throws JAXEmissionError J.refuse("no")

    @testset "a host helper called while tracing" begin
        src = jax_source(weighted; have = (:x, :y), want = :total)
        @test occursin("ramp_np(", src.text)
        @test occursin("for i in range(", src.text)
        # A runtime offset is a JAX tracer. Python cannot store it in the NumPy array.
        @test_throws "needs arguments known while tracing" jax_source(dynamic_offset)
        if rk_jax_available()
            for n in (0, 3, 8)
                x, y = collect(1.0:n), zeros(n + 2)
                result = rk_jax_evaluate(src, "kernel", (x, y); grad = true)
                weights = ramp(length(x), length(y))
                @test result.value == sum(x .* weights)
                @test result.grad == weights
            end
        end
    end
end

end
