module LiteralBroadcastADTests
using ReactiveKernels, DifferentiationInterface, Test
import Enzyme

@kernel objective(x, active) = begin
    y = active ? sum(2 .* ((x .+ 1) .^ -2)) : 0.0
end
native(x, active) = active ? sum(2 .* ((x .+ 1) .^ -2)) : 0.0

@testset "ordinary reverse preserves fused literal powers" begin
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    for simplify in (true, false)
        k = prepare(objective; simplify)
        source = code_expr(k)
        ad = prepare_ad(k, backend, [0.5, 2.0], true; active=:x)
        for n in (0, 1, 7, 129), active in (true, false)
            x = fill(0.5, n)
            saved = copy(x)
            dx = zero(x)
            Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                           Enzyme.Duplicated(x, dx), Enzyme.Const(active))
            value, gradient = ad_value_and_gradient(ad, x, active)
            @test value ≈ native(x, active)
            @test gradient ≈ dx
            @test x == saved
            @test code_expr(k) == source
        end
        @test ad_value_and_gradient(ad, [-1.0], false) == (0.0, [0.0])
    end
end
end
