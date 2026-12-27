module LogrisingTests

using Test, ReactiveKernels
import Enzyme, SpecialFunctions

const rising = ReactiveKernels._rk_logrising
shape_cut(a, m) = derivative_cut(rising, (true, false), a, m)
both_cut(a, m) = derivative_cut(rising, (true, true), a, m)

function reference(a, m)
    setprecision(BigFloat, 512) do
        x, n = BigFloat(a), BigFloat(m)
        Float64(SpecialFunctions.loggamma(x + n) - SpecialFunctions.loggamma(x)),
        Float64(SpecialFunctions.digamma(x + n) - SpecialFunctions.digamma(x))
    end
end

@testset "logrising real arguments preserve owned arithmetic" begin
    for a in (0.7, 2.5, 240.0, 256.0, 1e12),
            m in (0, 1, 16, 17, 32, 33, 64, 65, 3.5)
        value, slope = @inferred shape_cut(a, m)
        expected, expected_slope = reference(a, m)
        @test (@inferred rising(a, m)) === value
        @test value isa Float64 && slope isa Float64
        @test value ≈ expected rtol = 2e-13 atol = 2e-13
        @test slope ≈ expected_slope rtol = 2e-13 atol = 2e-15
    end
    for (a, m) in ((10f0, 32), (4f0, 64), (1f5, 9), (240f0, 16),
            (240f0, 17), (2f0^30, 64), (256f0, 65), (2.5f0, 3.5f0))
        value, slope = @inferred shape_cut(a, m)
        expected, expected_slope = reference(a, m)
        @test (@inferred rising(a, m)) === value
        @test value === Float64(ReactiveKernels._logrising_value(a, m))
        @test (value, slope) === Float64.(ReactiveKernels._logrising_joint(a, m))
        @test value ≈ expected rtol = 2e-6
        @test slope ≈ expected_slope rtol = 2e-6
    end
    for (a, m) in ((2.5, 3.0), (2.5, 3.5), (2.5f0, 3f0), (3e9, 0))
        value, da, dm = @inferred both_cut(a, m)
        @test (value, da) === derivative_cut(rising, (true, false), a, m)
        @test dm === Float64(SpecialFunctions.digamma(a + m))
        @test derivative_cut(rising, (false, true), a, m) === (value, dm)
    end
end

@testset "integer observations with ordinary continuous reverse AD" begin
    for (a, m) in ((2.5, 0), (2.5, 17), (2.5, 65), (256.0, 65), (1e12, 33))
        reverse = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(rising),
            Enzyme.Active, Enzyme.Active(a), Enzyme.Const(m))
        @test reverse[2] === rising(a, m)
        @test reverse[1][1] ≈ reference(a, m)[2] rtol = 2e-13 atol = 2e-15
    end
    # Also differentiate the value recipe itself on its product and Stirling
    # paths, independently of the callable's generated derivative adapter.
    for (a, m) in ((2.5, 0), (2.5, 17), (256.0, 65), (1e12, 33))
        reverse = Enzyme.autodiff(Enzyme.ReverseWithPrimal,
            Enzyme.Const(ReactiveKernels._logrising_value), Enzyme.Active,
            Enzyme.Active(a), Enzyme.Const(m))
        @test reverse[2] === rising(a, m)
        @test reverse[1][1] ≈ reference(a, m)[2] rtol = 2e-13 atol = 2e-15
    end
    # Negative-binomial log mass, omitting the data-only factorial. Both the
    # real shape and logistic probability vary with a continuous parameter.
    nb(theta, observed) = begin
        a = exp(theta)
        p = inv(1 + exp(-theta))
        rising(a, observed) + a * log(p) + observed * log1p(-p)
    end
    for theta in (-1.0, 0.0, 0.7), observed in (0, 1, 17, 65)
        a = exp(theta)
        p = inv(1 + exp(-theta))
        expected = a * (reference(a, observed)[2] + log(p) + 1 - p) - observed * p
        reverse = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(nb),
            Enzyme.Active, Enzyme.Active(theta), Enzyme.Const(observed))
        @test reverse[2] === nb(theta, observed)
        @test reverse[1][1] ≈ expected rtol = 2e-12 atol = 2e-13
    end
    reverse = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(rising),
        Enzyme.Active, Enzyme.Active(2.5), Enzyme.Active(3.0))
    @test all(isapprox.(reverse[1],
        (reference(2.5, 3.0)[2], SpecialFunctions.digamma(5.5))))
end

@testset "a Float32 shape has a Float32 cotangent of the Float64 partial" begin
    # The graph declares its value and partials Float64 for every real input;
    # the cotangent of an active Float32 shape is that partial in Float32.
    for (a, m) in ((2.5f0, 3), (2.5f0, 17), (256f0, 65), (2.5f0, 3.5f0))
        reverse = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(rising),
            Enzyme.Active, Enzyme.Active(a), Enzyme.Const(m))
        @test reverse[2] === rising(a, m)
        @test reverse[1][1] === Float32(shape_cut(a, m)[2])
        @test reverse[1][1] ≈ reference(a, m)[2] rtol = 2e-6
    end
    reverse = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(rising),
        Enzyme.Active, Enzyme.Active(2.5f0), Enzyme.Active(3f0))
    @test reverse[1] === Float32.(Base.tail(both_cut(2.5f0, 3f0)))
    # A Float32 shape beside a Float64 count keeps each cotangent's own type.
    reverse = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(rising),
        Enzyme.Active, Enzyme.Active(2.5f0), Enzyme.Active(3.0))
    @test reverse[1] === (Float32(both_cut(2.5f0, 3.0)[2]), both_cut(2.5f0, 3.0)[3])
end

end
