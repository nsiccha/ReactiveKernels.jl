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
end
