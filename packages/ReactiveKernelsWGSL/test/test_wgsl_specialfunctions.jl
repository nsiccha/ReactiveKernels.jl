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
    # Small counts. They are numbers of 32 bits, so the device gets the ones of the
    # reference.
    append!(a, [11.0, 33.25, 200.0])
    append!(m, [2.0^-17, -2.0^-17, 2.0^-17])
    reference = Float64.(loggamma.(big.(a) .+ m) .- loggamma.(big.(a)))
    # Singles and pairs take the series from different cutoffs, 8 and 11.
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
wgsl_arm_vectors(x) = x[1] > 1 ? wgsl_vectors_only(x) : 2 .* x
wgsl_other_arm(x) = x[1] > 1 ? 3 .* x : wgsl_vectors_only(x)
# Exception handlers have no translation from lowered Julia code.
function wgsl_first_or_zero(x::Array{Float64})
    try
        x[1]
    catch e
        e isa BoundsError || rethrow()
        0.0
    end
end
wgsl_arm_first(x) = x[1] > 1 ? wgsl_first_or_zero(x) : sum(x)
Base.@noinline wgsl_get_first(x) = wgsl_first_or_zero(x)
wgsl_arm_indirect(x) = x[1] > 1 ? sum(x) : wgsl_get_first(x)
wgsl_view_sum(x::AbstractVector) = -41.0
wgsl_view_sum(x::SubArray{Float64,1}) = sum(x)
# Each of these returns where the first entry is at most 1.
wgsl_no_method_above_1(x) = x[1] > 1 ? wgsl_matrices_only(x) : 2 .* x
wgsl_refuses(x::AbstractVector) = x[1] > 1 ? throw(MethodError(wgsl_refuses, (x,))) : 2 .* x
wgsl_reject_vector(x::Vector{Float64}) = throw(ArgumentError("selected error"))
wgsl_guard(x) = x[1] > 1 ? wgsl_reject_vector(x) : 2 .* x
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
    in_arm::Float64 = sum(wgsl_arm_vectors(2 .* x))
    other_arm::Float64 = sum(wgsl_other_arm(2 .* x))
    first_in_arm::Float64 = wgsl_arm_first(2 .* x)
    indirect::Float64 = wgsl_arm_indirect(2 .* x)
    same_view::Float64 = wgsl_view_sum(view(2 .* x, 1:2))
    first_vector::Float64 = wgsl_first_or_zero(2 .* x)
    first_matrix::Float64 = wgsl_first_or_zero(x .* x')
    with_keyword::Float64 = sum(wgsl_scaled_only(2 .* x; by = 2.0))
    of_tests::Float64 = wgsl_masks_only(x, x .> 0.2)
    of_a_matrix::Float64 = sum(wgsl_a_matrix_only(x .* x'))
    of_matrices::Float64 = sum(wgsl_no_method_above_1(2 .* x))
    refused::Float64 = sum(wgsl_refuses(2 .* x))
    guarded::Float64 = sum(wgsl_guard(2 .* x))
    in_an_example::Float64 = wgsl_in_an_example(x[1])
    in_a_file::Float64 = wgsl_in_a_file(x[1])
end
const wgsl_needs_julias = "one of Julia's own arrays"
@testset "WebGPU: a refusal names the call that stands in the kernel: $want" for (want, words) in (
        :direct => ("in `besselk`", "C function"), :scaled => ("in `besselix`", "C function"), :of_zeta => ("`zeta`",),
        :dotted => ("in `besselk`", "C function"), :in_a_function => ("in `besselk`", "C function"),
        :by_helpers => ("in `wgsl_moved_besselk`, which calls `wgsl_halved_besselk`, which calls `besselk`", "C function"),
        :first_vector => (wgsl_needs_julias, "`wgsl_first_or_zero` takes no others, and is called with arguments of the types Vector{Float64}"),
        :with_keyword => (wgsl_needs_julias, "`wgsl_scaled_only` takes no others, and is called with arguments of the types Vector{Float64}"),
        :of_tests => (wgsl_needs_julias, "`wgsl_masks_only` takes no others, and is called with arguments of the types Vector{Float64}, BitVector"),
        :first_matrix => (wgsl_needs_julias, "`wgsl_first_or_zero` takes no others, and is called with arguments of the types Matrix{Float64}", "an `AbstractArray` and no `Array`"),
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
        @debug "WebGPU refusal" want storage message
        for word in words
            @test occursin(word, message)
        end
        @test !occursin("the branch that calls", message)
        # A function that would not take Julia's own arrays either does not ask for them.
        @test occursin(wgsl_needs_julias, message) == (wgsl_needs_julias in words)
    end
end
@testset "WebGPU: a helper that takes an Array in one branch" begin
    k = wgsl_not_in_shaders
    below, above = [0.25, 0.5], [1.5, 0.5]
    storage = [Float64 => 60, Int => 40, Bool => 0]
    for (want, expected) in (:in_arm => [3., 8.], :other_arm => [3., 12.],
                             :of_vectors => [3., 8.], :of_a_matrix => [1.125, 8.])
        native = prepare(k; want)
        @test [native(below), native(above)] == expected
        source = wgsl_source(k, above; want, storage)
        @test source.shader == wgsl_source(k, below; want).shader == wgsl_source(k, above; want).shader
        @test source.shader == wgsl_source(k, [below; zeros(30)]; want).shader
        @test occursin("loop {", source.shader)
        report = wgsl_precision(k, [(below,), (above,)]; want)
        @test isempty(report.failures) && only(report.results).absolute == 0
        if rk_wgsl_available(source)
            got = rk_wgsl_evaluate(source, (; x = [below; above]), 2)
            @test all(iszero, got["failures"])
            @test got[string(want)] == expected
        end
    end
    @test isempty(wgsl_refusals(k, below; want = :in_arm))
    paired = wgsl_precision(k, [(below,), (above,)]; want = :other_arm, pairs = true)
    @test isempty(paired.failures) && only(paired.results).absolute == 0

    # A missing method only for the item's arrays is a translation error,
    # including when the example used to measure storage takes the other arm.
    want = :first_in_arm
    native = prepare(k; want)
    @test [native(below), native(above)] == [1.5, 3.0]
    for (x, space) in ((below, nothing), (above, nothing), (above, storage))
        message = try
            wgsl_source(k, x; want, storage = space)
            "a shader"
        catch e
            e isa WGSLEmissionError || rethrow()
            e.message
        end
        @debug "WebGPU refusal" want x space message
        @test occursin("the branch that calls `wgsl_first_or_zero`", message)
    end
    @test_throws WGSLEmissionError wgsl_precision(k, [(below,), (above,)]; want)
    @test only(wgsl_refusals(k, below; want)).step == "first_in_arm"
    @test_throws "the branch that calls `wgsl_first_or_zero`" wgsl_source(k, above; want = :indirect)

    # Without a result store, the precision check and the per-step report
    # must still identify the missing method before a shader is printed.
    want = :first_vector
    words = "`wgsl_first_or_zero` takes no others"
    @test_throws words wgsl_precision(k, [(below,), (above,)]; want)
    refused = only(wgsl_refusals(k, below; want))
    @test refused.step == "first_vector"
    @test occursin(words, refused.message)
end
@testset "WebGPU: a method for a view takes the view of an item" begin
    below, above = [0.25, 0.5], [1.5, 0.5]
    source = wgsl_source(wgsl_not_in_shaders, above; want = :same_view)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x = [below; above]), 2)
        @test all(iszero, got["failures"])
        @test got["same_view"] == [1.5, 4.0]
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
    # With storage given, only items that take the throwing branch should fail.
    for (want, exception) in (:of_matrices => MethodError, :refused => MethodError, :guarded => ArgumentError)
        below = [0.25, 0.5]
        native = prepare(wgsl_not_in_shaders; want)
        @test native(below) == 3
        @test_throws exception native(x)
        given = wgsl_source(wgsl_not_in_shaders, x; want, storage = [Float64 => 60, Int => 40, Bool => 0])
        @test given.shader == wgsl_source(wgsl_not_in_shaders, below; want).shader
        if rk_wgsl_available(given)
            got = rk_wgsl_evaluate(given, (; x = [below; x]), 2)
            @test got["failures"] == [0, ReactiveKernels.ProceduresDevice.THREW]
            @test first(got[string(want)]) == 3
        end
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
