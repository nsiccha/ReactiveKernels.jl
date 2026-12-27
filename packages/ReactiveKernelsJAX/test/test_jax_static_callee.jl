module JAXStaticCalleeTests
using ReactiveKernels, Test
using Bessels: besselk0, besselk1
using SpecialFunctions: besselk
include("jax_python.jl")

# A type parameter in call position, independent of how Bessels implements K₀.
shift(x::T) where {T<:AbstractFloat} = x + T(0.25)
@kernel shifted(x::Float64) = begin
    result = shift(x)
    return result
end

@kernel function pair(x)
    result = (x * besselk1(x), -x * besselk0(x))
    return result
end

@kernel function guarded(x::Vector{Float64})
    values = map(t -> t > 0 ? t * besselk1(t) : 1.0, x)
    slopes = map(t -> t > 0 ? -t * besselk0(t) : 0.0, x)
    total = sum(values)
    return values, slopes, total
end

@testset "JAX calls a bound static parameter in lowered Julia code" begin
    simple = jax_source(shifted; have=(:x,), want=:result)
    scalar = jax_source(pair; have=(:x,), functions=(evaluate=:result,), types=(; x=Float64))
    batch = jax_source(guarded; have=(:x,), functions=(both=(:values, :slopes), total=:total))
    @test only(scalar.functions).name == "evaluate"
    if rk_jax_available()
        @test rk_jax_evaluate(simple, :kernel, (2.0,)).value == shift(2.0)
        got = rk_jax_evaluate(scalar, :evaluate, (1.0,)).value
        @test all(isapprox.(got, prepare(pair)(1.0); rtol=2e-14))

        # Compare each tail relatively so a zero cannot pass. The explicit
        # slope avoids cancellation in the product rule close to zero.
        x = [0.0, 1e-150, 1e-10, 0.25, prevfloat(1.0), 1.0, nextfloat(1.0), 10.0, 100.0, 690.0]
        values, slopes = rk_jax_evaluate(batch, :both, (x,)).value
        @test (first(values), first(slopes)) == (1.0, 0.0)
        t = x[2:end]
        @test all(isapprox.(values[2:end], t .* besselk.(1, t); rtol=2e-13, atol=0))
        @test all(isapprox.(slopes[2:end], -t .* besselk.(0, t); rtol=2e-13, atol=0))

        # Ordinary reverse mode on both sides of the branch in Bessels, with
        # a zero whose two Bessel calls must stay inactive.
        indices = [1, 4, 6, 8, 9]
        result = rk_jax_evaluate(batch, :total, (x[indices],); grad=true)
        @test all(isapprox.(result.grad, slopes[indices]; rtol=2e-13, atol=0))
        empty = rk_jax_evaluate(batch, :total, (Float64[],); grad=true)
        @test empty.value == 0.0 && isempty(empty.grad)
    else
        @test_skip false
    end
end
end
