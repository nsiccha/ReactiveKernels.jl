using ReactiveKernels, ReactiveKernelsWGSL, SpecialFunctions, Test

isdefined(@__MODULE__, :rk_wgsl_available) || include("wgsl_chrome.jl")

@kernel wgsl_loggamma(x::Float64) = begin
    y::Float64 = loggamma(x)
end

# Results have 32 bits even with pairs. Measure the error before writing them.
@kernel wgsl_loggamma_error(x::Float64, reference::Float64) = begin
    distance = (loggamma(x) - reference) / max(1.0, abs(reference))
end

@kernel wgsl_logbesselix(order::Float64, x::Float64) = begin
    y::Float64 = rk_logbesselix(order, x)
end

@kernel wgsl_bessel_weights(orders::Vector{Float64}, x::Float64) = begin
    weights = plate(orders) do order
        weight::Float64 = exp(rk_logbesselix(order, x))
    end
end

@testset "WebGPU: loggamma and the series of rk_logbesselix" begin
    @test Base.get_extension(ReactiveKernelsWGSL, :ReactiveKernelsWGSLSpecialFunctionsExt) !== nothing
    xs = [1e-28, 0.125, 0.5, 0.9, 1.0, 1.5, 2.0, 2.5, 7.5, 8.0, 1e4, 1e20, -1.5, -3.25]
    source = wgsl_source(wgsl_loggamma, 2.5)
    @test isempty(wgsl_refusals(wgsl_loggamma, 2.5))
    report = wgsl_precision(wgsl_loggamma, tuple.(xs))
    @test isempty(report.failures)
    @test only(report.results).relative < 5e-6
    if rk_wgsl_available(source)
        # Poles have infinite values. Only a negative gamma throws.
        inputs = [xs; 0.0; -0.0; -2.0; Inf; -Inf; NaN; -0.5]
        got = rk_wgsl_evaluate(source, (; x = inputs), length(inputs))
        @test all(iszero, got["failures"][1:end-1])
        @test last(got["failures"]) == ReactiveKernels.ProceduresDevice.THREW
        @test all(isapprox.(got["y"][1:end-1], loggamma.(inputs[1:end-1]); rtol = 5e-6, nans = true))
    end

    # The low part distinguishes the last input from a pole.
    near = [xs; 2 - 0x1p-30; 8 - 0x1p-30; -2 + 0x1p-30]
    reference = loggamma.(near)
    paired = wgsl_source(wgsl_loggamma_error, 2.5, loggamma(2.5); pairs = true)
    report = wgsl_precision(wgsl_loggamma_error, collect(zip(near, reference)); pairs = true)
    @test isempty(report.failures)
    @test only(report.results).absolute < 2e-12
    if rk_wgsl_available(paired)
        got = rk_wgsl_evaluate(paired, (; x = near, reference), length(near))
        @test all(iszero, got["failures"])
        @test maximum(abs, got["distance"]) < 2e-12
    end

    # The series calls loggamma. Also run the other two branches in the same shader.
    order = [3., 0., 0.5, 26., 3., 71.]
    x = [2., 0., 1.25, 2., 40., 1 / 400]
    bessel = wgsl_source(wgsl_logbesselix, first(order), first(x))
    if rk_wgsl_available(bessel)
        got = rk_wgsl_evaluate(bessel, (; order, x), length(order))
        @test all(iszero, got["failures"])
        @test all(isapprox.(got["y"], rk_logbesselix.(order, x); rtol = 5e-6))
    end

    orders = [1., 2., 3.]
    weights = wgsl_source(wgsl_bessel_weights, orders, 2.0)
    @test weights.shader == wgsl_source(wgsl_bessel_weights, collect(0.:15.), 4.0).shader
    for pairs in (false, true)
        report = wgsl_precision(wgsl_bessel_weights, [(orders, 2.0), (Float64[], 4.0)]; pairs)
        @test isempty(report.failures)
        @test only(report.results).relative < (pairs ? 2e-7 : 5e-6)
    end
    if rk_wgsl_available(weights)
        got = rk_wgsl_evaluate(weights, (; orders, x = [2.0]), 1; sizes = "{ weights: [3] }")
        @test only(got["failures"]) == 0
        @test got["weights"] ≈ prepare(wgsl_bessel_weights)(orders, 2.0) rtol = 5e-6
    end
end
