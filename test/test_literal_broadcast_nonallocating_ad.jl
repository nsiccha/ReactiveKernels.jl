module LiteralBroadcastNonallocatingADTests
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme
const power = ^

@traceable function inverse_update(x)
    result = copy(x)
    for i in eachindex(result)
        result[i] = power(result[i], -1)
    end
    result
end
@kernel objective(x) = begin
    updated = inverse_update(x)
    total = sum(updated)
end
native(x) = sum(inverse_update(x))

@kernel residual(a::Float64, x::Vector{Float64}, y::Vector{Float64}) = begin
    total::Float64 = sum((y .- a .* x) .^ 2)
end

@testset "ordinary reverse through nonliteral private update powers" begin
    k = prepare_nonallocating(objective, [2.0, 4.0])
    source = code_expr(k)
    ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), [2.0, 4.0]; active=:x)
    for n in (0, 3, 17)
        x = fill(2.0, n)
        dx = zero(x)
        Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active, Enzyme.Duplicated(x, dx))
        value, derivative = ad_value_and_gradient(ad, x)
        @test value == native(x)
        @test derivative ≈ dx
        @test x == fill(2.0, n)
        @test code_expr(k) == source
    end
end

@testset "ordinary reverse through typed literal-power caches" begin
    for bound_data in (false, true), n in (0, 8, 129)
        x = collect(range(0.5, 2.0; length=n))
        y = 1.3 .* x .+ 0.1
        original = (copy(x), copy(y))
        args = bound_data ? (0.7,) : (0.7, x, y)
        bound = bound_data ? (; x, y) : (;)
        k = prepare_nonallocating(residual, args...; bound)
        ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), args...; active=:a,
                        type_stability=:error, type_stability_level=:all)
        for a in (0.7, 1.1)
            callargs = bound_data ? (a,) : (a, x, y)
            value, derivative = ad_value_and_gradient(ad, callargs...)
            @test value ≈ sum((y .- a .* x) .^ 2)
            @test derivative ≈ 2 * sum((a .* x .- y) .* x)
            @test k(callargs...) ≈ value
            @test (x, y) == original
        end
    end
end
end
