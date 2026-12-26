module CauchyTailTests
# The log density of `cauchy` far out. `log1p(z^2)` squares `z`, and the square
# overflows from about `|z|` = 1.3e154, where the density is still finite: the
# law gave `-Inf` there. It now takes `2log|z|` for the term where the square
# overflows. Checked here: the value and its slopes against a
# reference with 512 bits, the Student law at the same points, the half-Cauchy
# prior, the ordinary range bit for bit as it was written before, and the
# JavaScript printer.
using Test, ReactiveKernels
import ReactiveKernelsJS
import Enzyme
import DifferentiationInterface as DI
using ReactiveKernelsDistributionKernels.DistributionKernelSources: cauchy, student_t,
    standard_cauchy, CAUCHY_LOGDENSITY
import ReactiveKernelsDistributionKernels.DistributionKernelSources as Sources

@kernel cauchy_at(z::Float64, s::Float64) = begin
    lp::Float64 = cauchy(0.0, s).logpdf(z)
end
@kernel student_at(z::Float64, s::Float64) = begin
    lp::Float64 = student_t(1.0, 0.0, s).logpdf(z)
end
@kernel cauchy_at_exp(x::Float64, s::Float64) = begin
    lp::Float64 = cauchy(0.0, s).logpdf(exp(x))
end
@kernel student_at_exp(x::Float64, s::Float64) = begin
    lp::Float64 = student_t(1.0, 0.0, s).logpdf(exp(x))
end
# The standard law's density as it was written before.
@kernel written_before(z::Float64) = begin
    lp::Float64 = -log(π) - log1p(z^2)
end

# The reference, with 512 bits: `z = (x - location) / scale`.
precise(f) = setprecision(f, BigFloat, 512)
standardized(x, location, scale) = (big(x) - big(location)) / big(scale)
exact_value(x, location, scale) = precise() do
    z = standardized(x, location, scale)
    Float64(-log(big(pi)) - log(big(scale)) - log1p(z^2))
end
exact_slope_location(x, location, scale) = precise() do
    z = standardized(x, location, scale)
    Float64(2z / ((1 + z^2) * big(scale)))
end
exact_slope_scale(x, location, scale) = precise() do
    z = standardized(x, location, scale)
    Float64((z^2 - 1) / ((1 + z^2) * big(scale)))
end
# The same at `exp(x)`, from `x`.
exact_at_exp(x, scale) = precise() do
    z = exp(big(x)) / big(scale)
    Float64(-log(big(pi)) - log(big(scale)) - log1p(z^2))
end
within(got, want, units) = abs(got - want) <= units * eps(abs(want))

# On both sides of where the square overflows (1.34e154).
const FAR = (1e150, 1.3e154, 1.4e154, 1e155, 1e200, 1e300, -1e155, -1e300)
const SCALES = (1.0, 2.5, 1e-3)

@testset "cauchy: the log density far out is finite and right" begin
    for prepared in (prepare(CAUCHY_LOGDENSITY), prepare(CAUCHY_LOGDENSITY; simplify = false))
        for z in FAR, scale in SCALES, location in (0.0, 0.3)
            x = z * scale + location
            want = exact_value(x, location, scale)
            got = prepared(x, location, scale)
            @test isfinite(want) && isfinite(got)
            @test within(got, want, 8)
        end
    end
end

@testset "cauchy agrees with the Student law of one degree of freedom" begin
    c, t = prepare(cauchy_at), prepare(student_at)
    for z in (-3.0, 0.0, 0.3, 1e10, FAR...), scale in SCALES
        x = z * scale
        @test isfinite(t(x, scale)) && isfinite(c(x, scale))
        @test isapprox(c(x, scale), t(x, scale); rtol = 8eps(), atol = 8eps())
    end
end

@testset "cauchy at exp(x): finite up to where exp(x) itself overflows" begin
    c, t = prepare(cauchy_at_exp), prepare(student_at_exp)
    for x in (1.0, 300.0, 354.0, 356.0, 500.0, 700.0), scale in (1.0, 2.5)
        got = c(x, scale)
        @test isfinite(got)
        @test within(got, exact_at_exp(x, scale), 8)
        @test isapprox(got, t(x, scale); rtol = 8eps(), atol = 8eps())
    end
end

@testset "cauchy: the slopes in the location and the scale far out" begin
    prepared = prepare(CAUCHY_LOGDENSITY)
    ad = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    for z in FAR, scale in SCALES
        location = 0.3
        x = z * scale + location
        in_location = DI.derivative(m -> prepared(x, m, scale), ad, location)
        in_scale = DI.derivative(s -> prepared(x, location, s), ad, scale)
        @test isapprox(in_location, exact_slope_location(x, location, scale); rtol = 32eps(), atol = 0)
        @test isapprox(in_scale, exact_slope_scale(x, location, scale); rtol = 32eps(), atol = 0)
    end
end

@testset "the half-Cauchy prior on a scale far out" begin
    for x in (1e155, 1e200, 1e300), scale in (1.0, 2.5)
        got = Sources._half_cauchy_logpdf_on_support(x, scale)
        @test isfinite(got)
        @test within(got, exact_value(x, 0.0, scale) + log(2), 8)
    end
end

@testset "cauchy: the ordinary range is bit for bit what was written before" begin
    now, before = prepare(standard_cauchy.logpdf), prepare(written_before)
    for z in (range(-50.0, 50.0; length = 2001)..., 0.0, -0.0, 1e-300, 1e-160, 1e-8, 1e8, -1e8,
              1e100, 1e150, 1.3e154, -1.3e154)
        @test now(z) === before(z)
    end
    @test now(Inf) === -Inf && now(-Inf) === -Inf && isnan(now(NaN))
end

@testset "cauchy far out through the JavaScript printer" begin
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
    else
        source = ReactiveKernels.js_source(cauchy_at; have = (:z, :s), want = :lp,
            types = (; z = Float64, s = Float64), name = :law)
        native = prepare(cauchy_at; have = (:z, :s), want = :lp)
        cases = [(z, s) for z in (0.3, 1e10, 1.3e154, 1.4e154, 1e200, 1e300, -1e300) for s in (1.0, 2.5)]
        for (case, result) in zip(cases, ReactiveKernels.js_run(source, :law, cases))
            @test result.error === nothing
            @test isfinite(result.value)
            @test isapprox(result.value, native(case...); rtol = 1e-12)
        end
    end
end
end
