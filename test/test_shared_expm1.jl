module SharedExpm1Tests
using ReactiveKernels, Enzyme, Test

@testset "expm1 value and ordinary reverse derivative" begin
    boundary = -log(2.0)
    for x in (-Inf, -740.0, -40.0, prevfloat(boundary), boundary,
            nextfloat(boundary), -1e-16, -0.0, 1e-16, 1.0, 700.0)
        @test rk_expm1(x) ≈ expm1(x) rtol = 2eps()
        dx = only(only(Enzyme.autodiff(Enzyme.Reverse, rk_expm1,
            Enzyme.Active, Enzyme.Active(x))))
        @test dx ≈ exp(x) rtol = 2eps()
    end
end
end
