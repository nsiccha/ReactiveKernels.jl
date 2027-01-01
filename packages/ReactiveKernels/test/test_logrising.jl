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

@testset "Float32 increments near the Stirling cutoff" begin
    for (a, m) in ((8f0, 0.5f0), (8.5f0, -0.5f0), (16f0, -8),
            (200f0, -0.5f0), (200f0, -40.5f0), (200f0, 40.5f0),
            (prevfloat(256f0), 1f-5), (256f0, -1f-5))
        value, slope = @inferred shape_cut(a, m)
        expected, expected_slope = reference(a, m)
        @test value === rising(a, m)
        @test value ≈ expected rtol = 4eps(Float32)
        @test slope ≈ expected_slope rtol = 4eps(Float32)
    end
    # Check both endpoints, the half-shape guard and a wider count.
    for (a, m) in ((prevfloat(8f0), 0.5f0), (prevfloat(8.5f0), -0.5f0),
            (32f0, -17f0), (200f0, -0.5))
        @test !ReactiveKernels._logrising_stirling_domain(a, m)
    end
end

# Below the first shape of the series, 11 in Float64 and 8 in Float32, the recurrence of
# the gamma function moves both arguments up. The difference of the two log-gammas lost
# the increment: at a = 200 and m = 2^-24 it was 5.8e-7 off, and in Float32 8.8 % just
# above 8 with m = -1e-5.
@testset "a small count keeps its increment at every shape" begin
    for T in (Float64, Float32), a in T[1e-30, 1e-3, 0.3, 1, 1.5, 2, 2.5, 7, prevfloat(T(8)),
                8, 8.5, prevfloat(T(11)), 11, 11.5, 33.25, 200, prevfloat(T(256)), 256, 300],
            size in (2.0^-40, 2.0^-24, 1e-5, 1e-2, 0.24), sign in (-1, 1)
        m = T(sign * size * min(a, 1))
        m = sign < 0 ? max(m, -a / 2) : m
        @test ReactiveKernels._logrising_stirling_domain(a, m)
        value, slope = @inferred shape_cut(a, m)
        expected, expected_slope = reference(a, m)
        @test value === rising(a, m)
        # The value passes zero near a = 1.46, so its error is measured against its changes
        # with the shape and with the count.
        in_count = Float64(SpecialFunctions.digamma(big(a) + big(m)))
        scale = max(abs(expected), abs(expected_slope) * a, abs(in_count * m))
        @test abs(value - expected) <= 10eps(T) * scale
        @test slope ≈ expected_slope rtol = 4eps(T)
    end
    # Two small arguments whose logarithms are large against their difference, and the
    # bounds of the range: a larger one above twice and above the root of the smaller.
    for (a, m) in ((1e-287, 1.2e-287), (2.1339748556087505e-287, -1.1688352649479302e-287),
            (1e-30, 1e-20), (1e-20, -9.9e-21), (1e-30, 9e-16), (0.01, 0.08), (0.09, -0.08))
        @test ReactiveKernels._logrising_stirling_domain(a, m)
        value, slope = shape_cut(a, m)
        expected, expected_slope = reference(a, m)
        @test value ≈ expected rtol = 4eps()
        @test slope ≈ expected_slope rtol = 4eps()
    end
    for (a, m) in ((1e-30, 1.1e-15), (0.01, 0.1), (0.5, 0.6), (5e-324, 1.0), (0.0, 0.5), (2.5, -2.5),
            (7.0, 0.25), (7.0, -0.25), (10.5, 0.5))
        @test !ReactiveKernels._logrising_stirling_domain(a, m)
    end
    # The written difference in a kernel, at a shape of 64 bits.
    step = ReactiveKernels._rk_gamma_increment
    f = SpecialFunctions.loggamma
    for (a, m) in ((200.0, 2.0^-24), (7.0, -1e-9), (0.3, 1e-12)), count_first in (false, true)
        expected = reference(a, m)[1]
        @test step(f, a, m, count_first, false) ≈ expected rtol = 4eps()
        @test step(f, a, m, count_first, true) ≈ -expected rtol = 4eps()
        @test !isapprox(f(a + m) - f(a), expected; rtol = 1e-9)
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
    for (a, m) in ((2.5, 0), (2.5, 17), (256.0, 65), (1e12, 33),
            (2.5, 0.125), (7.0, -1e-9), (40.0, 65))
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
    for (a, m) in ((2.5f0, 3), (2.5f0, 17), (256f0, 65), (2.5f0, 3.5f0),
            (8.5f0, -0.5f0), (200f0, 40.5f0))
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

@kernel gamma_steps(a::Float64, m::Vector{Float64}) = begin
    lp::Float64 = begin
        total = 0.0
        for i in eachindex(m)
            k = m[i]
            total += SpecialFunctions.loggamma(a + k) - SpecialFunctions.loggamma(a)
        end
        total
    end
end

@testset "the authored difference of two log-gammas keeps a fractional count's increment" begin
    # `loggamma(a + m) - loggamma(a)` in a kernel becomes `_rk_gamma_increment`. Above 32
    # a fractional count took the plain difference, which loses the increment at a large
    # shape: at a = 1e16 and m = 40.5 it gave 1408 where 1492.08 is right.
    step = ReactiveKernels._rk_gamma_increment
    f = SpecialFunctions.loggamma
    for a in (256.0, 1e3, 1e6, 1e9, 1e12, 1e16), m in (32.5, 33.25, 40.5, 64.5, 1000.75)
        expected = reference(a, m)[1]
        for count_first in (false, true)
            @test step(f, a, m, count_first, false) ≈ expected rtol = 2e-14
            @test step(f, a, m, count_first, true) ≈ -expected rtol = 2e-14
        end
        # The same value as a whole count's path gives beside it.
        @test step(f, a, m, false, false) === rising(a, m)
        # The partials are the graph's, as for a whole count.
        value, da, dm = derivative_cut(rising, (true, true), a, m)
        # No absolute tolerance: at a = 1e16 the slope itself is of that size.
        @test da ≈ reference(a, m)[2] rtol = 2e-13
        @test dm === Float64(SpecialFunctions.digamma(a + m))
    end
    # The plain difference is what loses it.
    @test !isapprox(f(1e16 + 40.5) - f(1e16), reference(1e16, 40.5)[1]; rtol = 1e-2)
    # Below the expansion's first shape the plain difference stands, and it is accurate there.
    for a in (0.7, 2.5, 10.5), m in (32.5, 40.5, 1000.75)
        @test step(f, a, m, false, false) === f(a + m) - f(a)
        @test step(f, a, m, true, false) === f(m + a) - f(a)
        @test step(f, a, m, false, true) === f(a) - f(a + m)
        @test step(f, a, m, false, false) ≈ reference(a, m)[1] rtol = 2e-13
    end
    # A count that is no number, a shape below zero and a shape of another number type keep
    # the authored difference with its errors and its type.
    @test isnan(step(f, 1e6, NaN, false, false))
    @test step(f, 1f6, 40.5f0, false, false) === f(1f6 + 40.5f0) - f(1f6)
    @test step(f, big"1e6", 40.5, false, false) == f(big"1e6" + 40.5) - f(big"1e6")
    @test step(f, -1.5, 40.5, false, false) === f(-1.5 + 40.5) - f(-1.5)
    @test_throws DomainError step(f, -2.5, 40.5, false, false)
    # In a kernel, through the rewrite; without it the plain difference stands.
    counts = [32.5, 40.5, 64.5, 3.0, 40.0]
    @test occursin("_rk_gamma_increment", string(code_expr(prepare(gamma_steps))))
    @test !occursin("_rk_gamma_increment", string(code_expr(prepare(gamma_steps; simplify = false))))
    for a in (1e3, 1e12, 1e16)
        expected = sum(reference(a, m)[1] for m in counts)
        @test prepare(gamma_steps)(a, counts) ≈ expected rtol = 2e-13
    end
    @test !isapprox(prepare(gamma_steps; simplify = false)(1e16, counts),
        sum(reference(1e16, m)[1] for m in counts); rtol = 1e-2)
end

@testset "a count below zero keeps the increment at a large shape" begin
    # `loggamma(a + m) - loggamma(a)` with m < 0 took the plain difference at every
    # shape. At a = 1e16 that is 2.9 % off for m = -40.5, and wholly wrong for -0.5.
    # From a shape of 256 on, with a + m at least 256 and at least half the shape, it
    # takes the differenced expansion.
    step = ReactiveKernels._rk_gamma_increment
    f = SpecialFunctions.loggamma
    for a in (1e3, 1e6, 1e9, 1e12, 1e16), m in (-0.5, -3, -40.5, -70, -200.25)
        expected, expected_slope = reference(a, m)
        @test rising(a, m) ≈ expected rtol = 2e-14
        for count_first in (false, true)
            @test step(f, a, m, count_first, false) ≈ expected rtol = 2e-14
            @test step(f, a, m, count_first, true) ≈ -expected rtol = 2e-14
        end
        value, da, dm = derivative_cut(rising, (true, true), a, m)
        @test value === rising(a, m)
        @test da ≈ expected_slope rtol = 2e-13
        @test dm ≈ Float64(SpecialFunctions.digamma(big(a) + big(m))) rtol = 2e-13
    end
    @test !isapprox(f(1e16 - 40.5) - f(1e16), reference(1e16, -40.5)[1]; rtol = 1e-2)
    # Where a + m is below half the shape the plain difference stands, and it is
    # accurate there.
    for (a, m) in ((600.0, -400.0), (1000.0, -600.0), (20.0, -10.5), (2.5, -1))
        @test rising(a, m) === f(a + m) - f(a)
        @test step(f, a, m, false, false) === f(a + m) - f(a)
        @test rising(a, m) ≈ reference(a, m)[1] rtol = 2e-13
    end
    # Below half the shape the expansion would lose the slope (1.4e-9 off here), so
    # the two digammas stand, which are accurate there.
    let (a, m) = (1e12, -999_999_999_000.0)
        value, da, dm = derivative_cut(rising, (true, true), a, m)
        @test !ReactiveKernels._logrising_stirling_domain(a, m)
        @test da ≈ reference(a, m)[2] rtol = 2e-13
    end
    # A count from zero on: every finite one from a shape of 11 on, below that only one
    # under 1/4.
    for a in (0.7, 7.0, prevfloat(11.0), 11.0, 240.0, 256.0, 1e12), m in (0, 1, 33, 3.5, 40.5, Inf, NaN)
        expected = isfinite(m) & ((a >= 11) | (m < 1 / 4))
        @test ReactiveKernels._logrising_stirling_domain(a, m) === expected
    end
    @test !ReactiveKernels._logrising_stirling_domain(1e6, -Inf)
    @test !ReactiveKernels._logrising_stirling_domain(Inf, -1.0)
end

@testset "a shape that is a whole number" begin
    # A product of the factors, or `a + m`, does not fit into the shape's own type.
    for (a, m) in ((1000, 20), (1000, 32), (12, 30), (100000, 33), (Int8(100), Int8(30)), (Int16(200), Int16(32700)),
            (Int16(30000), Int16(5000)), (Int32(2_000_000_000), Int32(200_000_000)), (UInt32(10), 20),
            (UInt64(1000), -3), (3000//1, -5//2), (3000//1, 5), (true, 3))
        value, slope, in_count = @inferred both_cut(a, m)
        @test (value, slope, in_count) === both_cut(Float64(a), m)
        expected, expected_slope = reference(a, m)
        @test (@inferred rising(a, m)) === value
        @test value ≈ expected rtol = 2e-13
        @test slope ≈ expected_slope rtol = 2e-12
        @test in_count ≈ Float64(SpecialFunctions.digamma(big(a) + big(m))) rtol = 2e-13
    end
    @test ReactiveKernels._logrising_value(big(1000), 32) isa BigFloat
end

end
