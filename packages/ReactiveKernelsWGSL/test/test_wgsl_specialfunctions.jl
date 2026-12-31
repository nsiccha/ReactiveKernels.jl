using ReactiveKernels, ReactiveKernelsWGSL, SpecialFunctions, Test

isdefined(@__MODULE__, :rk_wgsl_available) || include("wgsl_chrome.jl")

@kernel wgsl_loggamma(x::Float64) = begin
    y::Float64 = loggamma(x)
end

# Results have 32 bits even with pairs. Measure the error before writing them.
@kernel wgsl_loggamma_error(x::Float64, reference::Float64) = begin
    distance = (loggamma(x) - reference) / max(1.0, abs(reference))
end

@kernel wgsl_loggamma_increment_error(a::Float64, m::Float64, reference::Float64) = begin
    increment = loggamma(a + m) - loggamma(a)
    distance = (increment - reference) / reference
end

@testset "WebGPU: a loggamma difference below 256" begin
    a = [8.0, 8.5, 200.0, 200.0, 200.0, Float64(prevfloat(256f0)), 256.0, 256.5]
    m = [0.5, -0.5, -0.5, -40.5, 40.5, -0.5, -0.5, -0.5]
    reference = Float64.(loggamma.(big.(a) .+ m) .- loggamma.(big.(a)))
    # At 8 the series is accurate in singles but loses digits in pairs.
    # Measure inside the shader, before its result rounds to Float32.
    for pairs in (false, true)
        source = wgsl_source(wgsl_loggamma_increment_error, first(a), first(m), first(reference); pairs)
        if rk_wgsl_available(source)
            got = rk_wgsl_evaluate(source, (; a, m, reference), length(a))
            @test all(iszero, got["failures"])
            @test maximum(abs, got["distance"]) < (pairs ? 1e-10 : 4eps(Float32))
        end
    end
end

@kernel wgsl_logbesselix(order::Float64, x::Float64) = begin
    y::Float64 = rk_logbesselix(order, x)
end

@kernel wgsl_bessel_weights(orders::Vector{Float64}, x::Float64) = begin
    weights = plate(orders) do order
        weight::Float64 = exp(rk_logbesselix(order, x))
    end
end

# Functions that call C or themselves, called by the kernel and by functions of the author's.
wgsl_halved_besselk(x) = besselk(2.0, x) / 2
wgsl_moved_besselk(x) = 1 + wgsl_halved_besselk(x)
wgsl_vectors_only(x::Vector{Float64}) = 2 .* x
wgsl_scaled_only(x::Vector{Float64}; by) = by .* x
wgsl_masks_only(x, keep::BitVector) = sum(x[keep])
wgsl_a_matrix_only(m::Matrix{Float64}) = 2 .* m
wgsl_matrices_only(x::Matrix{Float64}) = 2 .* x
# These two return where the first entry is at most 1. A kernel that can only throw is refused before its shader is made.
wgsl_no_method_above_1(x) = x[1] > 1 ? wgsl_matrices_only(x) : 2 .* x
wgsl_refuses(x::AbstractVector) = x[1] > 1 ? throw(MethodError(wgsl_refuses, (x,))) : 2 .* x
# Helpers of an author whose file lies beside the sources of the core, or has a word of ours in its name.
for (name, file) in ((:wgsl_in_an_example, joinpath(pkgdir(ReactiveKernels), "examples", "mine.jl")),
                     (:wgsl_in_a_file, joinpath(tempdir(), "usesRuntimeGeneratedFunctions.jl")))
    include_string(@__MODULE__, "$name(x) = besselk(2.0, x) / 2", file)
end
@kernel wgsl_not_in_shaders(x::Vector{Float64}) = begin
    direct::Float64 = besselk(2.0, x[1])
    scaled::Float64 = besselix(0.0, x[1])
    of_zeta::Float64 = zeta(2.0, x[1])
    dotted::Float64 = sum(besselk.(2.0, x))
    in_a_function::Float64 = sum(v -> besselk(2.0, v), x)
    by_helpers::Float64 = wgsl_moved_besselk(x[1])
    of_vectors::Float64 = sum(wgsl_vectors_only(2 .* x))
    with_keyword::Float64 = sum(wgsl_scaled_only(2 .* x; by = 2.0))
    of_tests::Float64 = wgsl_masks_only(x, x .> 0.2)
    of_a_matrix::Float64 = sum(wgsl_a_matrix_only(x .* x'))
    of_matrices::Float64 = sum(wgsl_no_method_above_1(2 .* x))
    refused::Float64 = sum(wgsl_refuses(2 .* x))
    in_an_example::Float64 = wgsl_in_an_example(x[1])
    in_a_file::Float64 = wgsl_in_a_file(x[1])
end
const wgsl_needs_julias = "one of Julia's own arrays"
@testset "WebGPU: a refusal names the call that stands in the kernel: $want" for (want, words) in (
        :direct => ("in `besselk`", "C function"), :scaled => ("in `besselix`", "C function"), :of_zeta => ("`zeta`",),
        :dotted => ("in `besselk`", "C function"), :in_a_function => ("in `besselk`", "C function"),
        :by_helpers => ("in `wgsl_moved_besselk`, which calls `wgsl_halved_besselk`, which calls `besselk`", "C function"),
        :of_vectors => (wgsl_needs_julias, "`wgsl_vectors_only` takes no others, and is called with arguments of the types Vector{Float64}"),
        :with_keyword => (wgsl_needs_julias, "`wgsl_scaled_only` takes no others, and is called with arguments of the types Vector{Float64}"),
        :of_tests => (wgsl_needs_julias, "`wgsl_masks_only` takes no others, and is called with arguments of the types Vector{Float64}, BitVector"),
        :of_a_matrix => (wgsl_needs_julias, "`wgsl_a_matrix_only` takes no others, and is called with arguments of the types Matrix{Float64}", "an `AbstractArray` and no `Array`"),
        :in_an_example => ("in `wgsl_in_an_example`, which calls `besselk`", "C function"),
        :in_a_file => ("in `wgsl_in_a_file`, which calls `besselk`", "C function"))
    # The storage that an item needs is measured by a run, or given.
    for storage in (nothing, [Float64 => 60, Int => 40, Bool => 0])
        message = try
            wgsl_source(wgsl_not_in_shaders, [1.5, 0.5]; want, storage)
            "a shader"
        catch e
            e isa WGSLEmissionError || rethrow()
            e.message
        end
        @test all(word -> occursin(word, message), words)
        # A function that would not take Julia's own arrays either does not ask for them.
        @test occursin(wgsl_needs_julias, message) == (wgsl_needs_julias in words)
    end
end
@testset "WebGPU: a function without a method for Julia's own arrays either, and one that throws a `MethodError` itself" begin
    x = [1.5, 0.5]
    for f in (wgsl_no_method_above_1, wgsl_refuses)
        @test f([0.5, 1.0]) == [1.0, 2.0]
        @test_throws MethodError f(2 .* x)
    end
    said(want, storage) = try wgsl_source(wgsl_not_in_shaders, x; want, storage) catch e; e end
    # The run that measures the storage comes to the call.
    lacking = said(:of_matrices, nothing)
    words = "`wgsl_matrices_only` has no method for arguments of the types Vector{Float64}"
    @test lacking isa WGSLEmissionError && lacking.message == words
    @test ReactiveKernelsWGSL._why_no_method(wgsl_matrices_only, Any[Vector{Float64}]) == words
    refused = said(:refused, nothing)
    @test refused isa MethodError && refused.f === wgsl_refuses
    # With the storage given nothing runs. Neither failure comes from a need for Julia's own arrays.
    for want in (:of_matrices, :refused)
        given = said(want, [Float64 => 60, Int => 40, Bool => 0])
        @test !(given isa Exception) || given isa WGSLEmissionError && !occursin(wgsl_needs_julias, given.message)
    end
end

# The difference becomes a call that is given `loggamma` as a value, as `sum` and `map` are.
@kernel wgsl_loggamma_as_a_value(a::Float64, m::Float64, q::Vector{Float64}) = begin
    difference::Float64 = loggamma(a + m) - loggamma(a)
    summed::Float64 = sum(loggamma, q)
    mapped::Float64 = sum(map(loggamma, q))
    parts = plate(q) do x
        part::Float64 = loggamma(x + m) - loggamma(x)
    end
end
@testset "WebGPU: a function of numbers as a value is no question about an array: $want, pairs = $pairs" for
        want in (:difference, :summed, :mapped, :parts), pairs in (false, true)
    args = (8.5, 0.5, [2.0, 3.5, 4.0])
    @test occursin("@compute", wgsl_source(wgsl_loggamma_as_a_value, args...; want, pairs).shader)
end
@testset "WebGPU: the difference of two loggamma" begin
    # Both arguments reach 8, so singles take the series. Two values of `loggamma` cancel here:
    # their difference was off by up to 2.9e-5. With pairs a device was off by up to 3.3e-12.
    points = [(8.5, 0.5), (33.25, 2.5), (100.0, -0.5), (200.0, -0.5), (300.0, -0.5), (1000.0, 0.25)]
    a, m, q = first.(points), last.(points), repeat(first.(points); inner = 3)
    difference = loggamma.(a .+ m) .- loggamma.(a)
    for (want, expected, sizes) in ((:difference, difference, "{}"), (:parts, repeat(difference; inner = 3), "{ parts: [3] }"))
        source = wgsl_source(wgsl_loggamma_as_a_value, 8.5, 0.5, [2.0, 3.5, 4.0]; want)
        rk_wgsl_available(source) || continue
        got = rk_wgsl_evaluate(source, (; a, m, q), length(a); sizes)
        @test all(iszero, got["failures"])
        @test all(isapprox.(got[string(want)], expected; rtol = 4eps(Float32)))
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
