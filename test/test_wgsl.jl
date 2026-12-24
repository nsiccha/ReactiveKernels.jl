using ReactiveKernels, ReactiveKernels.Procedures, Test

isdefined(@__MODULE__, :rk_wgsl_available) || include("wgsl_chrome.jl")

# A kernel or method as a WebGPU compute shader: `src/procedure_backends/wgsl`.
# WGSL computes with 32 bits, so results are compared to some 1e-6.
@kernel wgsl_curve(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    y = ka / (v * (ka - ke)) .* (exp.(-ke .* times) .- exp.(-ka .* times))
    top = maximum(y)
end
@kernel wgsl_forms(a::Float64, xs::Vector{Float64}, m::Matrix{Float64}, n::Int) = begin
    y = [a * x + sum(exp.(-x .* xs)) for x in xs]
    table = [a * x + k for x in xs, k in 1:2]
    turned = m' * xs
    first_big = let k = 1
        while k < length(xs) && xs[k] < a
            k += 1
        end
        k
    end
    counted = count(>(a), xs) + (n % 3) * div(n, 2)
    signs = a > 1 ? (isnan(log(a - 1)) ? 1.0 : 2.0) : -1.0
end
wgsl_guarded(x, limit) = x > limit ? throw(DomainError(x, "too large")) : sqrt(limit - x)
wgsl_record(p, x) = (; total = p.scale * sum(x), parts = (p.scale, 2 .* x))

@testset "wgsl_source: a kernel's curves, for other sizes too" begin
    # The example is the longest input: it measures the storage of an item.
    times, fewer = collect(range(0.0, 48.0; length = 19)), collect(range(0.0, 24.0; length = 7))
    want = (:y, :top)
    source = wgsl_source(wgsl_curve, 1.0, 0.1, 10.0, times; want, shared = (:v, :times))
    @test source isa WGSLSource
    @test occursin("@compute @workgroup_size(64)", source.shader)
    @test !occursin("f64", source.shader)
    @test occursin("export async function prepare(device)", string(source))
    # The example gives types, and no number stands in the shader.
    other = wgsl_source(wgsl_curve, 2.0, 0.3, 11.0, fewer; want, shared = (:v, :times))
    @test other.shader == source.shader
    if rk_wgsl_available(source)
        items = 150
        ka, ke = [0.5 + 0.01k for k in 1:items], [0.05 + 0.001k for k in 1:items]
        kernel = prepare(wgsl_curve; want)
        for reads in (times, fewer)
            native = [kernel(ka[i], ke[i], 10.0, reads) for i in 1:items]
            n = length(reads)
            got = rk_wgsl_evaluate(source, (; ka, ke, v = 10.0, times = reads), items; sizes = "{ y: [$n] }")
            @test all(iszero, got["failures"])
            @test isapprox(reshape(got["y"], n, :), reduce(hcat, first.(native)); rtol = 2e-6)
            @test isapprox(got["top"], last.(native); rtol = 2e-6)
        end
        # More items than a buffer holds go in parts.
        small = """{ limits: { maxStorageBufferBindingSize: 4096, maxBufferSize: 4096 }, queue: device.queue,
            ...Object.fromEntries(["pushErrorScope", "popErrorScope", "createShaderModule", "createBindGroupLayout",
              "createPipelineLayout", "createComputePipelineAsync", "createBuffer", "createBindGroup",
              "createCommandEncoder"].map((f) => [f, (...a) => device[f](...a)])) }"""
        whole = rk_wgsl_evaluate(source, (; ka, ke, v = 10.0, times), items)
        @test rk_wgsl_evaluate(source, (; ka, ke, v = 10.0, times), items; device = small) == whole
    end
end

@testset "wgsl_source: loops, branches, matrices, integers" begin
    want = (:y, :table, :turned, :first_big, :counted, :signs)
    xs, m = [0.5, 1.0, 2.0], [1.0 2.0; 3.0 4.0; 5.0 6.0]
    source = wgsl_source(wgsl_forms, 1.5, xs, m, 7; want)
    kernel = prepare(wgsl_forms; want)
    given = [(0.7, xs, m, 7), (1.5, 2 .* xs, -m, 5), (9.0, xs .- 1, m ./ 3, -4)]
    natives = [kernel(g...) for g in given]
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; a = getindex.(given, 1), xs = reduce(vcat, getindex.(given, 2)),
            m = reduce(vcat, vec.(getindex.(given, 3))), n = getindex.(given, 4)), 3)
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            @test isapprox(got[string(name)], reduce(vcat, (vec(collect(Float64, w[k])) for w in natives)); rtol = 2e-6)
        end
    end
end

@testset "wgsl_source: a method, records, an item that fails" begin
    guarded = Procedure(:guarded; inputs = [:x => Float64, :limit => Float64], outputs = (:y,), types = (; y = Float64),
        body = [Call(:y, FunctionCallee(:guarded, wgsl_guarded), (:x, :limit))])
    source = wgsl_source(guarded, 1.0, 4.0; shared = (:limit,))
    record = Procedure(:record; inputs = [:p => @NamedTuple{scale::Float64}, :x => Vector{Float64}], outputs = (:r,),
        types = (; r = @NamedTuple{total::Float64, parts::Tuple{Float64,Vector{Float64}}}),
        body = [Call(:r, FunctionCallee(:record, wgsl_record), (:p, :x))])
    nested = wgsl_source(record, (; scale = 2.0), [1.0, 2.0])
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x = [0.0, 3.0, 5.0], limit = 4.0), 3)
        @test iszero.(got["failures"]) == [true, true, false]
        @test isapprox(got["y"][1:2], [2.0, 1.0]; rtol = 1e-6)
        got = rk_wgsl_evaluate(nested, (; p = (; scale = [2.0, 3.0]), x = [1.0, 2.0, 5.0, 6.0]), 2)
        @test isapprox(got["r.total"], [6.0, 33.0]; rtol = 1e-6)
        @test isapprox(got["r.parts.1"], [2.0, 4.0, 10.0, 12.0]; rtol = 1e-6)
    end
end

# Values that a loop keeps from the pass before, also in a tuple and in a `while`.
@kernel wgsl_loops(rate::Float64, times::Vector{Float64}, range::Tuple{Float64,Float64}, on::Bool) = begin
    area = let total = 0.0, before = nothing
        for t in times
            c = exp(-rate * t)
            if before !== nothing
                total += (t - before[1]) * (before[2] + c) / 2
            end
            before = (t, c)
        end
        total
    end
    products = let total = 0.0, last = 0.0, i = 1
        while i <= length(times)
            now = times[i] + rate
            total += last * now
            last = now
            i += 1
        end
        total
    end
    ends = extrema(times)
    width = on ? range[2] - range[1] : 0.0
    # NaN as a number of the source, and a list over pairs.
    root = rate > 1 ? sqrt(rate) : NaN
    paired = [t * k for (k, t) in enumerate(times)]
end
# The same difference twice in a loop and read after it, with other statements
# before: which of two equal variables comes first is not a question of names.
function wgsl_twice(x, n)
    a, s, k = x, 0.0, 0
    while k < n
        d = a - x / 2
        e = a - x / 2
        s += d * e
        a = a / 2 + d
        k += 1
    end
    s + a
end
wgsl_errors(kind, n, x) = kind == 1 ? 1.0 * div(7, n) : kind == 2 ? 1.0 * mod(7, n) : kind == 3 ? (x, 2x, 3x)[n] : 1.0 * trunc(Int, x)
wgsl_numbers(x, y, n) = (sin(x), cos(x), tan(x), atan(x), atan(x, y), asin(x / 40), acos(x / 40), sinh(x / 2), cosh(x / 2), tanh(x),
    asinh(x), acosh(1 + abs(x)), atanh(x / 40), expm1(x / 9), log(abs(y)), log1p(abs(x)), log10(abs(y)), cbrt(x), hypot(x, y),
    mod(x, abs(y)), rem(x, y), abs(y)^1.5, x^n, 1.0 * n^3, 1.0 * abs(n), 1.0 * (n >> 1), sinpi(x), 1.0 * isequal(x, -0.0))
@testset "wgsl_source: values of an earlier pass, functions, errors, inputs" begin
    rounded(x) = Float64(Float32(x))
    want = (:area, :products, :ends, :width, :root, :paired)
    times = [0.0, 1.0, 3.0, 6.0]
    loops = wgsl_source(wgsl_loops, 0.1, times, (1.0, 4.0), true; want, shared = (:range, :on))
    of(name, f, types, example...; outputs = Float64) = wgsl_source(Procedure(name; inputs = [Symbol(:x, k) => T for (k, T) in enumerate(types)],
        outputs = (:r,), types = (; r = outputs), body = [Call(:r, FunctionCallee(name, f), Tuple(Symbol(:x, k) for k in eachindex(types)))]), example...)
    twice = of(:twice, wgsl_twice, (Float64, Int), 1.0, 3)
    errors = of(:errors, wgsl_errors, (Int, Int, Float64), 1, 1, 1.0)
    K = length(wgsl_numbers(1.0, 1.0, 1))
    numbers = of(:numbers, wgsl_numbers, (Float64, Float64, Int), 1.0, 1.0, 1; outputs = NTuple{K,Float64})
    # A name that is a word of WGSL, or has letters that WGSL has not.
    word = wgsl_source(Procedure(:word; inputs = [:target => Float64, Symbol("k₁") => Float64], outputs = (:r,),
        types = (; r = Float64), body = [Call(:r, FunctionCallee(:less, -), (:target, Symbol("k₁")))]), 1.0, 2.0; shared = (:target,))
    if rk_wgsl_available(loops)
        kernel, rates = prepare(wgsl_loops; want), [0.1, 2.0]
        got = rk_wgsl_evaluate(loops, (; rate = rates, times = [times; 2 .* times], range = (1.0, 4.0), on = true), 2)
        native = [kernel(rates[1], times, (1.0, 4.0), true), kernel(rates[2], 2 .* times, (1.0, 4.0), true)]
        @test all(iszero, got["failures"])
        for name in (:area, :products, :width)
            @test isapprox(got[string(name)], getindex.(native, findfirst(==(name), want)); rtol = 2e-6)
        end
        @test isequal(got["root"] .> 1, [false, true]) && isnan(got["root"][1])
        @test (got["ends.0"], got["ends.1"]) == ([0.0, 0.0], [6.0, 12.0])
        @test isapprox(got["paired"], [native[1][6]; native[2][6]]; rtol = 1e-6)
        xs, ns = [1.0, 0.3, -2.0], [3, 5, 0]
        @test isapprox(rk_wgsl_evaluate(twice, (; x1 = xs, x2 = ns), 3)["r"], wgsl_twice.(xs, ns); rtol = 2e-6)
        got = rk_wgsl_evaluate(errors, (; x1 = [1, 1, 2, 3, 3, 4, 4], x2 = [2, 0, 0, 2, 4, 1, 1], x3 = [1.0, 1.0, 1.0, 1.5, 1.0, 2.5, 3e9]), 7)
        @test iszero.(got["failures"]) == [true, false, false, true, false, true, false]
        @test got["r"][[1, 4, 6]] == [3.0, 3.0, 2.0]
        given = [(1.0, 2.0, 3), (-0.001, -3.0, -2), (12.5, 0.9, 5), (-30.0, 7.0, 4), (0.4, 0.05, 1), (39.0, -1e5, -1)]
        got = rk_wgsl_evaluate(numbers, (; x1 = first.(given), x2 = getindex.(given, 2), x3 = last.(given)), length(given))
        for (i, (x, y, n)) in enumerate(given), (k, w) in enumerate(wgsl_numbers(rounded(x), rounded(y), n))
            # Near a zero of a function the rounding of its argument counts.
            @test got["r.$(k - 1)"][i] ≈ w rtol = 3e-6 atol = 3e-7
        end
        @test rk_wgsl_evaluate(word, (; target = 5.0, var"k₁" = [1.0, 2.0]), 2)["r"] == [4.0, 3.0]
        # What the caller gave wrongly, and a device out of memory, is an error of the run.
        @test_throws "is one number for all items" rk_wgsl_evaluate(word, (; target = [5.0, 6.0], var"k₁" = [1.0, 2.0]), 2)
        refusing = """new Proxy(device, { get: (d, f) => f === "createBuffer" ? (b) => d.createBuffer(b.usage & GPUBufferUsage.STORAGE ?
            { size: b.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.MAP_READ } : b) : typeof d[f] === "function" ? d[f].bind(d) : d[f] })"""
        @test_throws "the device did not run 2 items" rk_wgsl_evaluate(word, (; target = 5.0, var"k₁" = [1.0, 2.0]), 2; device = refusing)
    end
end

# The kernel and the JavaScript of the guide "WebGPU shaders".
@kernel wgsl_concentration(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    curve = ka / (v * (ka - ke)) .* (exp.(-ke .* times) .- exp.(-ka .* times))
    top = maximum(curve)
end
@testset "wgsl_source: the page of the guide" begin
    times = collect(0.0:0.5:24.0)
    source = wgsl_source(wgsl_concentration, 1.0, 0.1, 10.0, times; want = (:curve, :top), shared = (:v, :times))
    page = read(joinpath(@__DIR__, "..", "docs", "src", "assets", "webgpu-curves.mjs"), String)
    if rk_wgsl_available(source)
        answer = rk_wgsl_script(source, """
            const { curves } = await import("./webgpu-curves.mjs");
            const r = await curves([1.0, 2.0], [0.1, 0.2], $(rk_wgsl_literal(times)));
            return [...r.failures, ...r.top, r.curve.length].join(" ");""";
            files = ("webgpu-curves.mjs" => page, "concentration.mjs" => string(source)))
        numbers = parse.(Float64, split(answer))
        native = prepare(wgsl_concentration; want = :top)
        @test numbers ≈ [0, 0, native(1.0, 0.1, 10.0, times), native(2.0, 0.2, 10.0, times), 2 * length(times)] rtol = 1e-6
    end
end

@kernel wgsl_text(x::Float64) = begin
    y = length(string(x))
end
@kernel wgsl_chosen(x::Float64, n::Int) = begin
    y = (sin, cos)[n](x)
end
@kernel wgsl_small(x::Int) = begin
    y = 1.0 * Int8(x)
end
@testset "wgsl_source: what it refuses" begin
    @test_throws "chosen from several of different types by a number" wgsl_source(wgsl_chosen, 1.0, 1)
    @test_throws "a number of the type `Int8`" wgsl_source(wgsl_small, 1)
    @test_throws WGSLEmissionError wgsl_source(wgsl_text, 1.0)
    @test_throws "the kernel takes 4 inputs" wgsl_source(wgsl_curve, 1.0, 0.1)
    @test_throws "has no input `speed`" wgsl_source(wgsl_curve, 1.0, 0.1, 10.0, [1.0]; shared = (:speed,))
end
