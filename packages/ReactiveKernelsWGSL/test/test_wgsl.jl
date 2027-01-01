using ReactiveKernels, ReactiveKernels.Procedures, ReactiveKernelsWGSL, LinearAlgebra, Statistics, Test

isdefined(@__MODULE__, :rk_wgsl_available) || include("wgsl_chrome.jl")

# A kernel or method as a WebGPU compute shader: this package's `src`.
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

# Julia 1.10 left a dynamic call in the return type query at 31 inputs,
# allocated an array of types at 32 and left the call itself dynamic at 33.
@testset "wgsl_source with $n vector inputs" for n in (31, 32, 33)
    names = [Symbol(:x, i) for i in 1:n]
    inputs = [:($x::Vector{Float64}) for x in names]
    added = foldl((a, b) -> :($a .+ $b), names)
    kernel = KernelSpec(:(wide_sum($(inputs...)) = begin
        total::Vector{Float64} = $added
        return total
    end); mod = @__MODULE__)
    given = [Float64[i, 2i] for i in 1:n]
    shared = Tuple(names[2:end])
    source = wgsl_source(kernel, given...; want = (:total,), shared)
    @test source isa WGSLSource

    if n == 33
        shorter = [Float64[-i] for i in 1:n]
        @test wgsl_source(kernel, shorter...; want = (:total,), shared).shader == source.shader
        if rk_wgsl_available(source)
            native = prepare(kernel)
            other = [-3.0, 7.0]
            batch = NamedTuple{Tuple(names)}((hcat(given[1], other), given[2:end]...))
            got = rk_wgsl_evaluate(source, batch, 2)
            @test all(iszero, got["failures"])
            @test got["total"] == vcat(native(given...), native(other, given[2:end]...))
        end
    end
end

wgsl_difference(xs...) = xs[1] - xs[end]

@testset "wgsl_source with a call of 33 arguments to a Julia function" begin
    names = ntuple(i -> Symbol(:x, i), 33)
    step = Call(:y, FunctionCallee(:difference, wgsl_difference), names)
    p = Procedure(:difference; inputs = [x => Float64 for x in names], outputs = (:y,),
        types = (; y = Float64), body = [step])
    given = Float64.(1:33)
    source = wgsl_source(p, given...)
    @test source isa WGSLSource
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, NamedTuple{names}(Tuple([[x] for x in given])), 1)
        @test got["failures"] == [0]
        @test got["y"] == [wgsl_difference(given...)]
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
# A shader with the present scale in its text would silently keep that value
# after the author changed it. Only a constant can stand in for an input.
global wgsl_scale::Float64 = 2.5
wgsl_using_scale(x) = wgsl_scale * x
const wgsl_no_scale = nothing
# An input that is also a result, and one with the name that the codes of the items have.
@kernel wgsl_through(x::Float64, failures::Float64) = begin
    z = x / 2 + failures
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
    @test_throws "a global whose value is not constant" of(:scale, wgsl_using_scale, (Float64,), 1.0)
    @test ReactiveKernelsWGSL._operand(GlobalRef(@__MODULE__, :wgsl_no_scale)) === nothing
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
        # `x` stands first among the inputs and second among the results, and the items go
        # in several portions.
        xs, fs = Float64.(1:1500), Float64.(mod.(1:1500, 7))
        got = rk_wgsl_evaluate(wgsl_source(wgsl_through, 1.0, 2.0; want = (:z, :x)), (; x = xs, failures = fs), 1500)
        @test all(iszero, got["failures"]) && got["x"] == xs && got["z"] == xs ./ 2 .+ fs
        # An assignment to an input, whose name then stands for both.
        halved = wgsl_source(Procedure(:halved; inputs = [:x => Float64, :y => Float64], outputs = (:x,),
            body = [Call(:x, FunctionCallee(:halve, (x, y) -> x / 2 + y), (:x, :y))]), 1.0, 2.0)
        @test rk_wgsl_evaluate(halved, (; x = xs, y = fs), 1500)["x"] == xs ./ 2 .+ fs
        # What the caller gave wrongly, and a device out of memory, is an error of the run.
        @test_throws "is one number for all items" rk_wgsl_evaluate(word, (; target = [5.0, 6.0], var"k₁" = [1.0, 2.0]), 2)
        refusing = """new Proxy(device, { get: (d, f) => f === "createBuffer" ? (b) => d.createBuffer(b.usage & GPUBufferUsage.STORAGE ?
            { size: b.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.MAP_READ } : b) : typeof d[f] === "function" ? d[f].bind(d) : d[f] })"""
        @test_throws "the device did not run 2 items" rk_wgsl_evaluate(word, (; target = 5.0, var"k₁" = [1.0, 2.0]), 2; device = refusing)
    end
end

# A key that `random_fold` gives has 64 bits: made in a branch, and kept by a loop
# as a number of its own and in a tuple.
@kernel wgsl_draws(key::Int, n::Int, shape::Float64, again::Bool) = begin
    folded = random_fold(key, n)
    uniform = random_uniform(key, n)
    normals = random_normals(folded, -2, 6)
    uniforms = random_uniforms(again ? random_fold(folded, 1) : key, 0, 3)
    gammas = random_gammas(folded, 0, 4, shape)
    picks = [random_index(folded, i, n) for i in 1:5]
    coin = random_bool(folded, 3)
    either = random_uniform(ifelse(again, folded, key), 1) + (folded == key ? 1.0 : 0.0) + random_uniform(folded % UInt64, 2)
    chained = let k = key, state = (key, 0.0)
        for i in 1:n
            k = random_fold(k, i)
            state = (i == 2 ? key : random_fold(state[1], k == state[1] ? 0 : i), state[2] + random_uniform(k, i))
        end
        random_uniform(state[1], 0) + state[2]
    end
end
@kernel wgsl_fold(key::Int) = begin
    y = random_fold(key, 1)
end
@kernel wgsl_unsigned(key::Int) = begin
    y = random_uniform(key % UInt64, 0)
end
@kernel wgsl_fold_sum(key::Int) = begin
    y = random_uniform(random_fold(key, 1) + 1, 0)
end
@testset "wgsl_source: random draws" begin
    want = (:uniform, :normals, :uniforms, :gammas, :picks, :coin, :chained, :either)
    # The ends of the 32-bit words of a block, where rounding would reach 0, 1/2 or 1.
    unit(high, low) = ReactiveKernelsWGSL._unit32(high, low)
    signed(high, low) = ReactiveKernelsWGSL._signed(unit, (high, low))
    for high in (0x00000000, 0x00000001, 0x000000ff, 0x00000100, 0x7fffffff, 0x80000000, 0xffffffff), low in (0x00000000, 0x00000fff, 0x00001000, 0xffffffff)
        u = ReactiveKernels._random_unit((UInt64(high) << 32) | low)
        @test unit(high, low) == Float32(u, RoundToZero) && 0 < unit(high, low) < 1
        @test signed(high, low) == Float32(u < 0.5 ? u : u - 1.0, RoundToZero)
    end
    index(word, n) = ReactiveKernelsWGSL._index32((word >> 32) % UInt32, word % UInt32, n % UInt32) % Int
    @test all(index(w, n) == ReactiveKernels._random_index_candidate(w % Int64, n) for n in (1, 2, 3, 1000, 2^31 - 1)
              for w in (UInt64(0), UInt64(1), UInt64(3), UInt64(615), UInt64(616), typemax(UInt64), 0x0000000100000000, 0x123456789abcdef0))
    source = wgsl_source(wgsl_draws, 1, 3, 2.5, true; want)
    @test occursin("Copyright (c) 2021: JuliaRandom", source.shader)
    # Keys and counters of either sign, up to the ends of 32 bits.
    given = [(7, 3, 2.5, true), (0, 1, 0.3, false), (-1, 5, 1.0, true), (2^31 - 1, 1000, 40.0, false), (-2^31, 2, 0.9, true), (12345, 7, 3.0, false)]
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; key = getindex.(given, 1), n = getindex.(given, 2), shape = getindex.(given, 3), again = getindex.(given, 4)), length(given))
        native = map(g -> prepare(wgsl_draws; want)(g...), given)
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            expected = reduce(vcat, (vec(collect(Float64, w[k])) for w in native))
            # A normal near 0 is right to the last digit that a uniform near 1/2 has.
            @test isapprox(got[string(name)], expected; rtol = 1e-6, atol = 3e-7)
        end
        @test got["picks"] == reduce(vcat, getindex.(native, 5)) && got["coin"] == getindex.(native, 6)
    end
    @test_throws "a key of 64 bits, which `random_fold` gives, in an array or a result" wgsl_source(wgsl_fold, 1)
    @test_throws "a key of the type `UInt64`" wgsl_source(wgsl_unsigned, 1)
    @test_throws "a key of 64 bits, which `random_fold` gives, in `add_int`" wgsl_source(wgsl_fold_sum, 1)
end

@kernel wgsl_ordered(x::Vector{Float64}, p::Vector{Float64}, m::Matrix{Float64}, k::Int) = begin
    up = sort(x)
    down = sort(x; rev = true)
    places = sortperm(x; by = abs)
    half = median(x)
    several = quantile(x, p)
    three = quantile(x, (0.05, 0.5, 0.95))
    square = m * m'
    lower = LowerTriangular(m[1:2, 1:2]) * m
    moved = LowerTriangular(m[1:2, 1:2]) * m[:, 3]
    picked::Float64 = (sin, cos, exp, sqrt, v -> v / 3)[k](x[1])
end
@testset "wgsl_source: sorting, products of matrices, a function by its position" begin
    want = (:up, :down, :places, :half, :several, :three, :square, :lower, :moved, :picked)
    p, m = [0.0, 0.3, 1.0], [0.5 -1.0 2.0; 3.0 0.25 7.0]
    source = wgsl_source(wgsl_ordered, ones(9), p, m, 1; want, shared = (:p,))
    if rk_wgsl_available(source)
        given = [([mod(7k * j, 11) / 2 + 0.125 for k in 1:9], j .* m, j) for j in 1:5]
        got = rk_wgsl_evaluate(source, (; x = reduce(vcat, first.(given)), p, m = reduce(vcat, vec.(getindex.(given, 2))), k = last.(given)), 5)
        native = [prepare(wgsl_ordered; want)(x, p, m, k) for (x, m, k) in given]
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            values = name === :three ? [got["three.$j"][i] for j in 0:2, i in 1:5] : got[string(name)]
            @test isapprox(vec(values), reduce(vcat, (vec(collect(Float64, w[k])) for w in native)); rtol = 2e-6)
        end
        # Only the items fail for which Julia throws: a NaN has no place in a quantile, and there is no function 6.
        x = [ones(9); NaN; ones(8); ones(9)]
        got = rk_wgsl_evaluate(source, (; x, p, m = repeat(vec(m), 3), k = [1, 1, 6]), 3)
        @test iszero.(got["failures"]) == [true, false, false]
    end
end

# Views, reshaped arrays and `m'` around each other as factors.
@kernel wgsl_wrapped(x::Vector{Float64}, m::Matrix{Float64}, k::Int) = begin
    b = reshape(view(x, 1:4), 2, 2)
    out::Matrix{Float64} = m * b
    turned::Matrix{Float64} = b' * view(m, :, 1:2)
    part = view(reshape(view(x, 1:6), 3, 2), k:k+1, :)
    within::Matrix{Float64} = part * m
    again::Matrix{Float64} = m * reshape(part, 2, 2)
    column::Vector{Float64} = reshape(view(x, 3:6), 2, 2)' * view(m, 1, :)
    lower::Matrix{Float64} = LowerTriangular(b) * m'
    summed = b .+ part
end
@testset "wgsl_source: products of views and reshaped arrays" begin
    want = (:out, :turned, :within, :again, :column, :lower, :summed)
    m = [1.0 0.5; 0.25 2.0]
    source = wgsl_source(wgsl_wrapped, ones(6), m, 1; want, shared = (:m,))
    if rk_wgsl_available(source)
        given = [([0.3, 0.1, 0.2, 0.4, -1.5, 2.5], 1), ([1.5, -2.0, 0.25, 3.0, 0.125, 4.0], 2)]
        got = rk_wgsl_evaluate(source, (; x = reduce(vcat, first.(given)), m, k = last.(given)), 2)
        native = [prepare(wgsl_wrapped; want)(x, m, k) for (x, k) in given]
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            @test isapprox(got[string(name)], reduce(vcat, (vec(collect(w[k])) for w in native)); rtol = 2e-6)
        end
    end
end

# A whole population in one item: random effects from a Cholesky factor, a curve for
# each subject, and percentiles across subjects at every time.
wgsl_phi(x) = x == 0 ? one(x) : -expm1(-x) / x
wgsl_absorbed(dose, ka, ke, v, t) = dose * ka / v * t * exp(-min(ka, ke) * t) * wgsl_phi(abs(ka - ke) * t)
@kernel wgsl_population(key::Int, typical::Vector{Float64}, L::Matrix{Float64}, dose::Float64, times::Vector{Float64}, n::Int) = begin
    effects = L * reshape(random_normals(key, 0, 3n), 3, n)
    cl = exp.(typical[1] .+ effects[1, :])
    v = exp.(typical[2] .+ effects[2, :])
    ka = exp.(typical[3] .+ effects[3, :])
    curves = [wgsl_absorbed(dose, ka[i], cl[i] / v[i], v[i], t) for i in 1:n, t in times]
    bands = stack(quantile(curves[:, k], (0.05, 0.5, 0.95)) for k in eachindex(times))
end
@testset "wgsl_source: a population with percentiles across its subjects" begin
    times, L, n, items = collect(0.0:4.0:48.0), [0.3 0.0 0.0; 0.05 0.2 0.0; 0.1 0.0 0.4], 30, 4
    typical = [[log(5.0) + 0.1i, log(30.0), log(1.1) - 0.2i] for i in 1:items]
    source = wgsl_source(wgsl_population, 1, typical[1], L, 100.0, times, n; want = :bands, shared = (:L, :dose, :times, :n))
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; key = collect(1:items), typical = reduce(vcat, typical), L, dose = 100.0, times, n), items)
        native = prepare(wgsl_population; want = :bands)
        @test all(iszero, got["failures"])
        @test got["bands"] ≈ reduce(vcat, (vec(native(i, typical[i], L, 100.0, times, n)) for i in 1:items)) rtol = 2e-6
    end
end

# What a page does that runs the same shader again and again. `seen` counts what
# reaches the device: buffers made, writes, submissions, bytes to read back.
@testset "wgsl_source: a page with sliders" begin
    times = collect(range(0.0, 48.0; length = 19))
    source = wgsl_source(wgsl_curve, 1.0, 0.1, 10.0, times; want = (:y, :top), shared = (:v, :times))
    if rk_wgsl_available(source)
        items = 700
        ka, ke = [0.5 + 0.001k for k in 1:items], [0.05 + 0.0001k for k in 1:items]
        answer = rk_wgsl_script(source, """
            const seen = {}, count = (what, n = 1) => { seen[what] = (seen[what] ?? 0) + n; };
            // With `slow`, a portion takes that many milliseconds longer, for few items as for many.
            const watched = (device, { limits = device.limits, slow } = {}) => {
              let marks = 0;
              const bound = (o, f) => typeof o[f] === "function" ? o[f].bind(o) : o[f];
              const queue = new Proxy(device.queue, { get: (q, f) => f === "writeBuffer" ? (...a) => { count("writes"); q.writeBuffer(...a); } :
                f === "submit" ? (x) => { count("submits"); q.submit(x); } :
                slow && f === "onSubmittedWorkDone" ? () => q.onSubmittedWorkDone().then(marks++ % 2 ? () => new Promise((ok) => setTimeout(ok, slow)) : () => {}) : bound(q, f) });
              return new Proxy(device, { get: (d, f) => f === "queue" ? queue : f === "limits" ? limits : f === "createBuffer" ?
                (b) => { count("buffers"); if (b.usage & GPUBufferUsage.MAP_READ) count("read", b.size); return d.createBuffer(b); } : bound(d, f) });
            };
            const lines = [], say = (what, x) => lines.push(what + " = " + x);
            const did = (what, ...names) => { say(what, names.map((n) => seen[n] ?? 0)); for (const k in seen) delete seen[k]; };
            const same = (a, b) => ["failures", "y", "top"].every((k) => a[k].length === b[k].length && a[k].every((x, i) => x === b[k][i]));
            const error = (f) => (async () => f())().then(() => "none", (e) => e.name + ": " + e.message);
            const items = $items, times = $(rk_wgsl_literal(times)), all = { ka: $(rk_wgsl_literal(ka)), ke: $(rk_wgsl_literal(ke)), times };
            const plain = await prepare(device), runner = await prepare(watched(device));
            const want = await plain.run({ items, inputs: { ...all, v: 10 } }), other = await plain.run({ items, inputs: { ...all, v: 20 } });
            say("top", want.top.join(" "));
            say("top of twice v", other.top.join(" "));
            say("y", want.y.join(" "));

            // Runs in one portion, once the first run has shown how long the items take.
            const long = { items, milliseconds: 1e6 };
            runner.keep(all);
            say("kept", same(await runner.run({ ...long, inputs: { v: 10 } }), want));
            await runner.run({ ...long, inputs: { v: 10 } });
            did("before", "none");
            say("only v changes", same(await runner.run({ ...long, inputs: { v: 20 } }), other));
            did("made, written, submitted", "buffers", "writes", "submits");
            const ka = all.ke.map((k) => 7 * k), changed = await plain.run({ items, inputs: { ...all, ka, v: 10 } });
            runner.keep({ ka });
            say("one is replaced", same(await runner.run({ ...long, inputs: { v: 10 } }), changed));
            did("made and written", "buffers", "writes");
            say("one for this run", same(await runner.run({ items, inputs: { ka: all.ka, v: 10 } }), want) && same(await runner.run({ items, inputs: { v: 10 } }), changed));
            const few = times.slice(0, 7), short = await plain.run({ items, inputs: { ...all, times: few, v: 10 }, sizes: { y: [7] } });
            runner.keep({ ka: all.ka, times: few });
            say("fewer times", same(await runner.run({ items, inputs: { v: 10 }, sizes: { y: [7] } }), short));
            runner.keep(all);

            await runner.release();
            did("before", "none");
            const some = await runner.run({ ...long, inputs: { v: 10 }, results: ["top"] });
            say("one result", Object.keys(some) + " " + some.top.every((x, i) => x === want.top[i]));
            did("bytes to read", "read");
            say("no result", Object.keys(await runner.run({ items, inputs: { v: 10 }, results: [] })));

            did("before", "none");
            say("portions", same(await runner.run({ items, inputs: { v: 10 }, milliseconds: 0 }), want));
            say("more than one", seen.submits > 2);
            const small = await prepare(watched(device, { limits: { maxStorageBufferBindingSize: 4096, maxBufferSize: 4096 } }));
            small.keep(all);
            say("small buffers", same(await small.run({ items, inputs: { v: 10 } }), want) && same(await small.run({ items, inputs: { v: 20 } }), other));

            // One item takes 30 ms, and so do all: small portions would only take longer.
            const one = await prepare(watched(device, { slow: 30 })), many = 20 * items, times20 = (a) => Array.from({ length: many }, (_, i) => a[i % items]);
            const wide = { ka: times20(all.ka), ke: times20(all.ke), times, v: 10 };
            did("before", "none");
            const first = await one.run({ items: many, inputs: wide, results: ["top"] });
            did("portions of a slow kernel", "submits");
            // A busy computer can hold up one run, so the best of three counts.
            let second, next = Infinity;
            for (let k = 0; k < 3; k++) {
              seen.submits = 0;
              second = await one.run({ items: many, inputs: wide, results: ["top"] });
              next = Math.min(next, seen.submits);
            }
            say("and of its next run", next);
            // A run of a few items says little about how long many take.
            await one.run({ items: 40, inputs: { ...wide, ka: wide.ka.slice(0, 40), ke: wide.ke.slice(0, 40) }, results: ["top"] });
            did("before", "none");
            const third = await one.run({ items: many, inputs: wide, results: ["top"] });
            did("and of one after a small run", "submits");
            say("a slow kernel", [first, second, third].every((r) => r.top.every((x, i) => x === want.top[i % items])));

            // The first run with these `milliseconds`, which has a portion of 512 items and more.
            const stop = new AbortController(), old = error(() => runner.run({ items, inputs: { v: 10 }, milliseconds: 0.001, signal: stop.signal }));
            const newer = runner.run({ items, inputs: { v: 20 } });
            const complete = async () => { const late = new AbortController(), r = runner.run({ ...long, inputs: { v: 10 }, signal: late.signal }); await undefined; late.abort(); return r; };
            stop.abort();
            say("stopped", (await old).split(":")[0]);
            say("the newer one", same(await newer, other));
            await runner.run({ ...long, inputs: { v: 10 } });
            say("complete before it is stopped", same(await complete(), want));
            say("stopped before", (await error(() => runner.run({ items, inputs: { v: 10 }, signal: stop.signal }))).split(":")[0]);
            const dose = Float32Array.of(...all.ka), two = [runner.run({ items, inputs: { ka: dose, v: 10 } }), runner.run({ items, inputs: { ka: dose, v: 20 } })];
            dose.fill(1);
            say("changed after the call", same(await two[0], want) && same(await two[1], other));

            say("no such input", await error(() => runner.keep({ kb: [1] })));
            say("no such result", await error(() => runner.run({ items, inputs: { v: 10 }, results: ["tops"] })));
            say("missing", await error(() => runner.run({ items })));
            say("other items", await error(() => runner.run({ items: 3, inputs: { v: 10 } })));

            const last = error(() => runner.run({ items, inputs: { v: 10 } }));
            device.destroy();
            say("lost", (await last).split(" (")[0]);
            say("still lost", (await error(() => runner.run({ items, inputs: { v: 10 } }))).split(" (")[0]);
            const again = await prepare(await (await navigator.gpu.requestAdapter()).requestDevice());
            say("prepared again", same(await again.run({ items, inputs: { ...all, v: 10 } }), want));
            return lines.join("\\n");""")
        got = Dict(String.(split(line, " = "; limit = 2)) for line in split(answer, '\n'))
        kernel = prepare(wgsl_curve; want = (:y, :top))
        native = [kernel(ka[i], ke[i], 10.0, times) for i in 1:items]
        numbers(name) = parse.(Float64, split(got[name]))
        @test isapprox(numbers("y"), reduce(vcat, first.(native)); rtol = 2e-6)
        @test isapprox(numbers("top"), last.(native); rtol = 2e-6)
        @test isapprox(numbers("top of twice v"), last.(native) ./ 2; rtol = 2e-6)
        for what in ("kept", "only v changes", "one is replaced", "one for this run", "fewer times", "portions", "more than one",
                     "small buffers", "a slow kernel", "the newer one", "complete before it is stopped", "changed after the call", "prepared again")
            @test (what, got[what]) == (what, "true")
        end
        # The shared numbers are the one write; a kept input that is replaced is another.
        @test got["made, written, submitted"] == "0,1,2"
        @test got["made and written"] == "0,2"
        @test got["one result"] == "failures,top true"
        # The curves, of four bytes a number, are not among them.
        @test 2 * 4 * items <= parse(Int, got["bytes to read"]) < 4 * items * length(times)
        @test got["no result"] == "failures"
        # Two submissions a portion. With 64 items in each there would be 438.
        @test parse(Int, got["portions of a slow kernel"]) <= 24
        @test parse(Int, got["and of its next run"]) <= 12
        @test parse(Int, got["and of one after a small run"]) <= 30
        @test got["stopped"] == got["stopped before"] == "AbortError"
        @test got["no such input"] == "Error: there is no input \"kb\""
        @test got["no such result"] == "Error: there is no result \"tops\": there are \"y\", \"top\""
        @test got["missing"] == "Error: the input \"v\" is missing"
        @test got["other items"] == "Error: \"ka\" has 700 entries, and 3 are needed"
        @test got["lost"] == got["still lost"] == "DeviceLostError: the device was lost"
    end
end

# A shader reads what another one left on the device. The first has an item for each
# subject of each draw, the second one for each time of each draw.
@kernel wgsl_subject(ka::Float64, ke::Float64, times::Vector{Float64}) = begin
    y = exp.(-ke .* times) .- exp.(-ka .* times)
    high = [v > 0.5 ? 1 : 0 for v in y]
    top = maximum(y)
end
@kernel wgsl_across(y::Array{Float64,3}, high::Array{Int,3}, time::Int, draw::Int) = begin
    band = quantile(y[time, :, draw], [0.1, 0.5, 0.9])
    many = sum(high[time, :, draw])
end
@kernel wgsl_own_sum(y::Vector{Float64}) = begin
    total = sum(y)
end
@testset "wgsl_source: a shader reads the results of another one" begin
    times, subjects, draws = collect(range(0.0, 48.0; length = 19)), 30, 25
    items = subjects * draws
    ka, ke = [0.5 + 0.013 * mod(7k, 101) for k in 1:items], [0.02 + 0.0011 * mod(11k, 97) for k in 1:items]
    first_shader = wgsl_source(wgsl_subject, 1.0, 0.1, times; want = (:y, :high, :top), shared = (:times,))
    across = wgsl_source(wgsl_across, zeros(19, subjects, draws), zeros(Int, 19, subjects, draws), 1, 1; want = (:band, :many), shared = (:y, :high))
    own = wgsl_source(wgsl_own_sum, zeros(19))
    # What all items share takes no storage of an item, however large it is.
    item_storage(s) = match(r"storage: \[.*?\]", s.layout).match
    fewer_draws = wgsl_source(wgsl_across, zeros(19, subjects, 2), zeros(Int, 19, subjects, 2), 1, 1; want = (:band, :many), shared = (:y, :high))
    @test item_storage(across) == item_storage(fewer_draws)
    @test parse(Int, match(r"Float64\", class: \"f32\", entries: (\d+)", across.layout)[1]) < 19 * subjects
    if rk_wgsl_available(first_shader)
        answer = rk_wgsl_script(first_shader, """
            const { prepare: prepareAcross } = await import("./across.mjs"), { prepare: prepareOwn } = await import("./own.mjs"), { prepare: preparePairs } = await import("./pairs.mjs");
            const lines = [], say = (what, x) => lines.push(what + " = " + x), error = (f) => (async () => f())().then(() => "none", (e) => e.name + ": " + e.message);
            const alike = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
            // The buffers of results that stay, and which of them have been given back.
            const made = [], bound = (o, f) => typeof o[f] === "function" ? o[f].bind(o) : o[f];
            const watched = (limits = device.limits) => new Proxy(device, { get: (d, f) => f === "limits" ? limits : f !== "createBuffer" ? bound(d, f) : (b) => {
              const buffer = d.createBuffer(b), one = { free: false };
              if (b.usage === (GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)) made.push(one);
              buffer.destroy = () => { one.free = true; GPUBuffer.prototype.destroy.call(buffer); };
              return buffer;
            } });
            const numbers = async ({ buffer, type, length }) => {
              const to = device.createBuffer({ size: 4 * length, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), encoder = device.createCommandEncoder();
              encoder.copyBufferToBuffer(buffer, 0, to, 0, 4 * length);
              device.queue.submit([encoder.finish()]);
              await to.mapAsync(GPUMapMode.READ);
              return new (type === "f32" ? Float32Array : Int32Array)(to.getMappedRange());
            };
            const items = $items, inputs = { ka: $(rk_wgsl_literal(ka)), ke: $(rk_wgsl_literal(ke)), times: $(rk_wgsl_literal(times)) };
            const first = await prepare(device), want = await first.run({ items, inputs }), leave = ["y", "high"];
            const other = { ...inputs, ka: inputs.ke, ke: inputs.ka }, wantOther = await first.run({ items, inputs: other });

            // Portions of 512 items and of 64.
            const left = await first.run({ items, inputs, leave, milliseconds: 0 });
            say("names", Object.keys(left));
            say("left", alike(await numbers(left.y), want.y) && alike(await numbers(left.high), want.high) && alike(left.top, want.top));
            say("only what stays", Object.keys(await first.run({ items, inputs, results: [], leave: ["y"] })));

            const second = await prepareAcross(device), of = $(19 * draws), size = [19, $subjects, $draws];
            const many = { items: of, sizes: { y: size, high: size } }, count = (f) => Array.from({ length: of }, (_, k) => f(k));
            const where = { time: count((k) => k % 19 + 1), draw: count((k) => Math.floor(k / 19) + 1) };
            second.keep(where);
            const by = ({ y, high }) => second.run({ ...many, inputs: { y, high } });
            const across = await by(want), acrossOther = await by(wantOther);
            const as = (a, b) => ["failures", "band", "many"].every((k) => alike(a[k], b[k]));
            const got = await by(left);
            say("failures", got.failures.some((x) => x !== 0));
            say("band", got.band.join(" "));
            say("many", got.many.join(" "));
            say("as from arrays", as(got, across));

            // What a run left stays as it is, whatever comes after it.
            second.keep({ y: left.y, high: left.high });
            const next = await first.run({ items, inputs: other, leave });
            say("after another run", as(await second.run(many), across) && alike(await numbers(left.y), want.y));
            await first.release();
            await second.release();
            say("after release", as(await second.run(many), across));
            say("the next one", as(await by(next), acrossOther) && as(await second.run(many), across));
            second.keep({ y: next.y, high: next.high });
            say("kept instead", as(await second.run(many), acrossOther));

            // Each item its own numbers, with fewer of them in a buffer than there are.
            const small = watched({ maxStorageBufferBindingSize: 4096, maxBufferSize: 2 ** 20 }), parts = await prepare(small);
            const y = (await parts.run({ items, inputs, leave: ["y"] })).y, sums = await prepareOwn(small);
            const total = (await sums.run({ items, inputs: { y: want.y } })).total;
            say("in parts", alike(await numbers(y), want.y) && alike((await sums.run({ items, inputs: { y } })).total, total));
            sums.keep({ y });
            say("in parts and kept", alike((await sums.run({ items })).total, total) && alike((await sums.run({ items })).total, total));
            // Pairs: the second numbers of what stood there before are gone.
            const pairs = await preparePairs(small), exact = Float64Array.from(want.y, (x) => x + 1e-8);
            const plain = (await pairs.run({ items, inputs: { y: want.y } })).total;
            say("pairs differ", !alike((await pairs.run({ items, inputs: { y: exact } })).total, plain));
            say("pairs", alike((await pairs.run({ items, inputs: { y } })).total, plain));

            const none = await first.run({ items: 0, inputs: { ...inputs, ka: [], ke: [] }, leave: ["y"] });
            say("no items", [none.y.length, (await sums.run({ items: 0, inputs: { y: { ...none.y, device: small } } })).total.length]);
            const before = made.length, stop = new AbortController(), stopped = error(() => parts.run({ items, inputs, leave: ["y"], signal: stop.signal }));
            stop.abort();
            say("stopped", (await stopped).split(":")[0] + " " + made.slice(before).map((m) => m.free));

            say("no such result", await error(() => first.run({ items, inputs, leave: ["z"] })));
            say("another type", await error(() => by({ y: left.high, high: left.high })));
            say("another device", await error(() => by({ y, high: next.high })));
            say("too large to stay", await error(async () => (await prepare(watched({ maxStorageBufferBindingSize: 4096, maxBufferSize: 4096 }))).run({ items, inputs, leave })));
            say("too large to read", await error(async () => (await prepareAcross(small)).run({ ...many, inputs: { ...where, y, high: want.high } })));
            next.y.destroy();
            next.y.destroy();
            say("given back", await error(() => second.run(many)));
            say("given back before", await error(() => by({ ...next, high: left.high })));
            say("goes on", as(await by(left), across));
            return lines.join("\\n");""";
            files = ("across.mjs" => string(across), "own.mjs" => string(own), "pairs.mjs" => string(wgsl_source(wgsl_own_sum, zeros(19); pairs = true))))
        got = Dict(String.(split(line, " = "; limit = 2)) for line in split(answer, '\n'))
        kernel, reads = prepare(wgsl_subject; want = (:y, :high)), prepare(wgsl_across; want = (:band, :many))
        natives = [kernel(ka[i], ke[i], times) for i in 1:items]
        y, high = (reshape(reduce(vcat, getindex.(natives, k)), 19, subjects, draws) for k in 1:2)
        native = [reads(y, high, t, d) for t in 1:19, d in 1:draws]
        numbers(name) = parse.(Float64, split(got[name]))
        @test maximum(abs, numbers("band") - reduce(vcat, vec(first.(native)))) < 1e-6
        @test numbers("many") == vec(last.(native))
        @test got["failures"] == "false"
        for what in ("left", "as from arrays", "after another run", "after release", "the next one", "kept instead", "in parts", "in parts and kept",
                     "pairs differ", "pairs", "goes on")
            @test (what, got[what]) == (what, "true")
        end
        @test got["names"] == "failures,top,y,high"
        @test got["only what stays"] == "failures,y"
        @test got["no items"] == "0,0"
        @test got["stopped"] == "AbortError true"
        @test got["no such result"] == "Error: there is no result \"z\": there are \"y\", \"high\", \"top\""
        @test got["another type"] == "Error: \"y\" has the type f32, and the result that a run left on the device has the type i32"
        @test got["another device"] == "Error: \"y\" is a result on another device: both shaders need the same one"
        @test startswith(got["too large to stay"], "Error: the result \"y\" of all items needs $(4 * 19 * items) bytes in one buffer, and a buffer of this device holds 4096")
        @test startswith(got["too large to read"], "Error: what all items share, with the lists of vectors of all items, needs $(19 * items) entries in one buffer, and a buffer of this device holds 1024: request a device")
        @test got["given back"] == got["given back before"] == "Error: \"y\" is a result whose memory \"destroy\" has given back"
    end
end

# Lists of vectors of different lengths, for all items and one for each, also in a
# record, and vectors that a kernel makes and joins.
@kernel wgsl_ragged(x::Vector{Float64}, rows::Vector{Vector{Int64}}) = begin
    total::Vector{Float64} = [sum(x[r]) for r in rows]
end
@kernel wgsl_joined_cells(x::Vector{Float64}, n::Int64) = begin
    cells::Vector{Vector{Float64}} = [[x[s] * k for k in 1:n] for s in eachindex(x)]
    joined::Vector{Float64} = reduce(vcat, cells)
end
@kernel wgsl_lists(x::Vector{Float64}, rows::Vector{Vector{Int64}}, r::@NamedTuple{w::Vector{Vector{Float64}}, scale::Float64}) = begin
    cells::Vector{Vector{Float64}} = [[x[i] * r.scale + k for (k, i) in enumerate(row)] for row in rows]
    joined::Vector{Float64} = reduce(vcat, cells)
    weighted = sum(sum, r.w) + sum(length.(r.w)) + length(rows)
    ends = [isempty(v) ? -1.0 : v[end] for v in r.w]
    longest = maximum(length, rows)
end
# Every vector is made after another array, so it moves to where the one before ends.
@kernel wgsl_shares(x::Vector{Float64}, rows::Vector{Vector{Int64}}) = begin
    total::Vector{Float64} = [sum(x[r]) for r in rows]
    shares::Vector{Vector{Float64}} = [x[r] ./ sum(x[r]) for r in rows]
    joined::Vector{Float64} = reduce(vcat, shares)
end
@kernel wgsl_arrays_in_cells(x::Vector{Float64}, rows::Vector{Vector{Int64}}) = begin
    groups = [[x[r] .* k for r in rows] for k in 1:2]
    pairs = [(x[r], sum(x[r])) for r in rows]
    nested::Float64 = sum(sum, groups[1])
    paired::Float64 = sum(pairs[1][1])
end
# A vector for each cell of a plate, with steps, a condition and a plate in the cell.
@kernel wgsl_plated(x::Vector{Float64}, rows::AbstractVector{Vector{Int64}}) = begin
    shares::Vector{Vector{Float64}} = plate(eachindex(rows)) do s
        w = x .* 2
        seen = w[rows[s]]
        part = seen .* exp(-x[1]) .+ length(w)
        part ./ sum(part)
    end
    nested::Vector{Vector{Float64}} = plate(rows) do r
        squares = plate(r) do i
            x[i] * x[i]
        end
        length(r) > 1 ? squares ./ (1 + sum(squares)) : x[r]
    end
    # An array that only some cells make, and that later ones read.
    once::Vector{Vector{Float64}} = plate(eachindex(rows)) do s
        if length(rows[s]) > 1
            w = x .* 2
            w[rows[s]]
        else
            x[rows[s]]
        end
    end
    joined::Vector{Float64} = reduce(vcat, shares)
    nested_joined::Vector{Float64} = reduce(vcat, nested)
    once_joined::Vector{Float64} = reduce(vcat, once)
end
@kernel wgsl_loose_rows(x::Vector{Float64}, rows::AbstractVector{Vector{Int64}}) = begin
    total::Vector{Float64} = [sum(x[r]) for r in rows]
end
@kernel wgsl_looser_rows(x::AbstractVector{Float64}, rows::AbstractVector{<:AbstractVector{Int64}}) = begin
    total::Vector{Float64} = [sum(x[r]) for r in rows]
end
# A variable without a value for some numbers, where Julia throws.
function given_above(x)
    if x > 1.0
        value = 2.0 * x
    end
    value + 1.0
end
@kernel wgsl_undefined(x::Float64) = begin
    y::Float64 = given_above(x)
end
@testset "wgsl_source: a variable that has no value" begin
    source = wgsl_source(wgsl_undefined, 2.0)
    @test_throws UndefVarError prepare(wgsl_undefined)(0.5)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x = [2.0, 0.5, 3.0]), 3)
        @test iszero.(got["failures"]) == [true, false, true] && got["y"][[1, 3]] == [5.0, 7.0]
    end
end

@testset "wgsl_source: a vector for each cell of a plate" begin
    x, items, want = [0.3, 0.1, 0.2, 0.4], 3, (:joined, :nested_joined, :once_joined)
    xs = [x .+ i for i in 1:items]
    shared, own = [wgsl_source(wgsl_plated, x, [[1, 2, 4], [3], [2, 3]]; shared, want) for shared in ((:rows,), ())]
    # Declared with abstract types.
    for (kernel, inputs) in ((wgsl_loose_rows, (x, [[1, 2], [3], [4, 1]])), (wgsl_looser_rows, (x, [[1, 2], [3], [4, 1]])))
        source = wgsl_source(kernel, inputs...; shared = (:rows,))
        rk_wgsl_available(source) || continue
        @test rk_wgsl_evaluate(source, (; x, rows = inputs[2]), 1)["total"] ≈ prepare(kernel)(inputs...) rtol = 1e-6
    end
    if rk_wgsl_available(shared)
        rows_of = [[[4], [1, 2, 3], Int[]], [[2, 2, 1, 1]], [[1], [2], [3], [4]]]
        for (source, rows, at) in ((shared, rows_of[1], i -> rows_of[1]), (own, rows_of, i -> rows_of[i]))
            got = rk_wgsl_evaluate(source, (; x = reduce(vcat, xs), rows), items; sizes = "{ joined: [4], nested_joined: [4], once_joined: [4] }, storage: { Float64: 80, Int64: 80 }")
            native = [prepare(wgsl_plated; want)(xs[i], at(i)) for i in 1:items]
            @test all(iszero, got["failures"])
            for (k, name) in enumerate(want)
                @test got[string(name)] ≈ reduce(vcat, (v[k] for v in native)) rtol = 1e-6
            end
        end
    end
end

@kernel wgsl_ways(w::Vector{Float64}, a::Float64, x::Vector{Float64}, rows::Vector{Vector{Int64}}) = begin
    nested::Vector{Float64} = plate(w) do v
        v > 2 ? sum([v * i for i in 1:3]) : v > 1 ? maximum([v - i for i in 1:2]) * 3 : (u = zeros(2) .+ v; sum(u))
    end
    asked::Vector{Float64} = plate(w) do v
        sum([v * i for i in 1:3]) > 6 ? v : -v
    end
    shared::Vector{Float64} = plate(w) do v
        a > 2 ? sum([v * i for i in 1:3]) : v * a
    end
    chosen::Vector{Vector{Float64}} = plate(rows) do r
        length(r) > 1 ? [x[i] * 2 for i in r] : x[r]
    end
    joined::Vector{Float64} = reduce(vcat, chosen)
end
@testset "wgsl_source: a branch in a cell whose way makes an array" begin
    w, x, rows, as = [0.5, 1.5, 2.5], [0.3, 0.1, 0.2, 0.4], [[1, 2, 4], Int[], [3]], [2.5, 1.0, 3.0]
    ws, want = [w .+ i for i in 0:2], (:nested, :asked, :shared, :joined)
    source = wgsl_source(wgsl_ways, w, 2.5, x, rows; shared = (:x, :rows), want)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; w = reduce(vcat, ws), a = as, x, rows), 3; sizes = "{ nested: [3], asked: [3], shared: [3], joined: [4] }")
        native = [prepare(wgsl_ways; want)(ws[i], as[i], x, rows) for i in 1:3]
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            @test got[string(name)] ≈ reduce(vcat, (v[k] for v in native)) rtol = 1e-6
        end
    end
end

# A child kernel with a scan or a plate, or with several results, that an arm, a loop, a
# function or a comprehension calls: it is prepared for that place, and is a part of the shader.
@kernel wgsl_steps(x, a) = begin
    y = scan(x, Ref(a); init = 0.0) do carry, v, a
        n = carry + a * v
        (n, n)
    end
end
@kernel wgsl_cells(x, a) = begin
    y = plate(x, Ref(a)) do v, a
        a * v + 1.0
    end
end
@kernel wgsl_two(a) = begin
    double = 2a
    square = a * a
end
@kernel wgsl_steps_or_none(x, a) = begin
    y::Vector{Float64} = a > 1.0 ? wgsl_steps(x, a) : a .* x
end
@kernel wgsl_plated_steps(x, as) = begin
    u = plate(as, Ref(x)) do a, x
        wgsl_steps_or_none(x, a)
    end
    y = reduce(vcat, u)
end
@kernel wgsl_children(x, as) = begin
    either = plate(as, Ref(x)) do a, x
        a > 1.0 ? sum(wgsl_steps(x, a)) : sum(wgsl_cells(x, a))
    end
    looped = begin
        total = 0.0
        for a in as
            total += sum(wgsl_steps_or_none(x, a))
        end
        total
    end
    mapped = map(a -> sum(wgsl_steps(x, a)), as)
    listed = [sum(wgsl_steps_or_none(x, a)) + (a > 1.0 ? wgsl_two(a).square : 0.0) for a in as]
    # A choice that is no whole statement, and one that an arm calls.
    doubled = 2 .* (as[1] > 1.0 ? wgsl_steps(x, as[1]) : wgsl_cells(x, as[1]))
    given = wgsl_cells(as[1] > 1.0 ? wgsl_steps(x, as[1]) : wgsl_cells(x, as[1]), as[2])
    deeper = as[1] > 1.0 ? wgsl_steps_or_none(x, as[2]) : wgsl_cells(x, 2.0)
end
@testset "wgsl_source: a child kernel in an arm, a loop, a function or a comprehension" begin
    x = [1.0, 2.0, 3.0]
    @test prepare(wgsl_plated_steps)(x, [0.5, 1.5]) == [0.5, 1.0, 1.5, 1.5, 4.5, 9.0]
    source = wgsl_source(wgsl_plated_steps, x, [0.5, 1.5]; shared = (:x,))
    items = [[0.5, 1.5], [2.0, 0.25], [1.25, 3.0]]
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x, as = reduce(hcat, items)), 3)
        @test all(iszero, got["failures"])
        @test got["y"] ≈ reduce(vcat, (prepare(wgsl_plated_steps)(x, as) for as in items)) rtol = 1e-6
    end
    want = (:either, :looped, :mapped, :listed, :doubled, :given, :deeper)
    source = wgsl_source(wgsl_children, x, items[3]; shared = (:x,), want)
    # Longer data give the same code.
    @test wgsl_source(wgsl_children, repeat(x, 20), repeat(items[3], 20); shared = (:x,), want).shader == source.shader
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x, as = reduce(hcat, items)), 3)
        native = [prepare(wgsl_children; want)(x, as) for as in items]
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            @test got[string(name)] ≈ reduce(vcat, (v[k] for v in native)) rtol = 1e-6
        end
    end
end

# A child kernel with neither, in an arm, that calls a kernel itself. The arm that is not
# taken does not run: an index outside the table is no failure of the item then.
@kernel wgsl_child_rows(table, index::AbstractVector{Int64}) = begin
    rows = table[index, :]
    return rows
end
@kernel wgsl_child_row_sums(x, table, index) = begin
    rows = wgsl_child_rows(table, index)
    y = vec(sum(x .* rows; dims = 2))
end
@kernel wgsl_row_sums_or_none(use, x, table, index) = begin
    y = use ? wgsl_child_row_sums(x, table, index) : vec(sum(x; dims = 2))
end
@testset "wgsl_source: a child kernel in an arm that is not taken does not run" begin
    x = [1.0 2.0; 3.0 4.0; 5.0 6.0; 7.0 8.0]
    tables = [[1.0 0.5; 2.0 0.25], [3.0 1.0; 4.0 2.0], [0.5 0.5; 1.5 1.0]]
    indices = [[1, 2, 2, 1], [1, 99, 2, 1], [2, 2, 1, 1]]
    source = wgsl_source(wgsl_row_sums_or_none, true, x, tables[1], indices[1]; shared = (:x,))
    @test wgsl_source(wgsl_row_sums_or_none, true, repeat(x, 20), tables[1], repeat(indices[1], 20);
                      shared = (:x,)).shader == source.shader
    if rk_wgsl_available(source)
        given = (; x, table = reduce(vcat, vec.(tables)), index = reduce(vcat, indices))
        use = [true, false, true]
        got = rk_wgsl_evaluate(source, (; use, given...), 3)
        @test all(iszero, got["failures"])
        @test got["y"] ≈ reduce(vcat, prepare(wgsl_row_sums_or_none).(use, Ref(x), tables, indices)) rtol = 1e-6
        taken = rk_wgsl_evaluate(source, (; use = [true, true, true], given...), 3)
        @test iszero.(taken["failures"]) == [true, false, true]
    end
end

# Arms that give a vector, one of them by `vec`, and a matrix, one of them by `reshape`.
@kernel wgsl_reshaped_arms(use, x) = begin
    y = use ? 2 .* x[:, 1] : vec(sum(x; dims = 2))
    z = use ? reshape(3 .* x, 2, :) : x' .+ 1
end
@testset "wgsl_source: an array and a reshaped one in the arms of a choice" begin
    x = [1.0 2.0; 3.0 4.0; 5.0 6.0; 7.0 8.0]
    source = wgsl_source(wgsl_reshaped_arms, true, x; shared = (:x,), want = (:y, :z))
    @test wgsl_source(wgsl_reshaped_arms, true, repeat(x, 20); shared = (:x,), want = (:y, :z)).shader == source.shader
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; use = [true, false], x), 2)
        native = prepare(wgsl_reshaped_arms; want = (:y, :z)).([true, false], Ref(x))
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(("y", "z"))
            @test got[name] ≈ reduce(vcat, (vec(v[k]) for v in native)) rtol = 1e-6
        end
    end
end

@testset "wgsl_source: lists of vectors" begin
    x, items = [0.3, 0.1, 0.2, 0.4], 3
    xs = [x .+ i for i in 1:items]
    given = reduce(vcat, xs)
    lists = ([[1, 2], [3, 4]], [[1, 2, 4], Int[], [3]], [[2]], Vector{Int}[])
    # Longer lists than in the example need more storage than it.
    storage = [Float64 => 12, Int => 12, Bool => 0]
    shared, own = [wgsl_source(wgsl_ragged, x, [[1, 2], [3, 4]]; shared, storage) for shared in ((:rows,), ())]
    # No number and no length of the example stands in the shader.
    @test wgsl_source(wgsl_ragged, x, [[1, 2, 3], Int[], [4]]; shared = (:rows,)).shader == shared.shader
    cells = wgsl_source(wgsl_joined_cells, x, 3; shared = (:n,), want = :joined)
    want = (:joined, :weighted, :ends, :longest)
    w = [[[1.0], [2.0, 3.0], Float64[]], [Float64[], [0.5], [7.0, 1.0]], [[1.0, 1.0, 1.0], Float64[], [4.0]]]
    rows = [[[1, 2], [3], [4, 1]], [[1], Int[], [4, 3, 2, 1]], [[2, 2, 2, 2, 2]]]
    several = wgsl_source(wgsl_lists, x, rows[1], (; w = w[1], scale = 2.0); want, storage = [Float64 => 60, Int => 40, Bool => 0])
    if rk_wgsl_available(shared)
        kernel = prepare(wgsl_ragged)
        for rows in lists
            got = rk_wgsl_evaluate(shared, (; x = given, rows), items; sizes = "{ total: [$(length(rows))] }")
            @test all(iszero, got["failures"])
            @test got["total"] ≈ reduce(vcat, (kernel(x, rows) for x in xs)) rtol = 1e-6
        end
        # The size of the result is that of the example where the lists are as there.
        for (source, rows) in ((shared, lists[1]), (own, fill(lists[1], items)))
            @test rk_wgsl_evaluate(source, (; x = given, rows), items)["total"] ≈ reduce(vcat, (kernel(x, lists[1]) for x in xs)) rtol = 1e-6
        end
        rows_of = [[[4], [1, 2, 3]], [Int[], [3, 3, 3]], [[1, 1], [2]]]
        @test_throws "\"sizes\" lacks \"total\"" rk_wgsl_evaluate(own, (; x = given, rows = rows_of), items)
        got = rk_wgsl_evaluate(own, (; x = given, rows = rows_of), items; sizes = "{ total: [2] }")
        @test all(iszero, got["failures"])
        @test got["total"] ≈ reduce(vcat, map(kernel, xs, rows_of)) rtol = 1e-6
        # With the storage of the example, the items fail that need more.
        got = rk_wgsl_evaluate(wgsl_source(wgsl_ragged, x, [[1, 2], [3, 4]]), (; x = given, rows = rows_of), items; sizes = "{ total: [2] }")
        @test got["failures"] == [-1, -1, 0]
        # A position outside of the vector, and another number of rows than the result has.
        got = rk_wgsl_evaluate(own, (; x = given, rows = [[[4], [1]], [[5], [1]], [[1]]]), items; sizes = "{ total: [2] }")
        @test iszero.(got["failures"]) == [true, false, false]
        @test_throws "\"rows\" is an array with one array for each item, each of arrays of numbers" rk_wgsl_evaluate(own, (; x = given, rows = lists[1]), items)
        @test_throws "\"rows\" is one array of arrays of numbers" rk_wgsl_evaluate(shared, (; x = given, rows = rows_of), items)
        # Its inputs find storage and its vectors do not, and then with enough of it.
        long, want_of = [[1, 2, 3, 4], [4, 3, 2, 1], [1, 1, 1]], (:total, :joined)
        shares = wgsl_source(wgsl_shares, x, [[1, 2, 4], [3]]; want = want_of, shared = (:rows,))
        sizes = "{ total: [3], joined: [11] }"
        @test rk_wgsl_evaluate(shares, (; x = given, rows = long), items; sizes)["failures"] == fill(-1, items)
        got = rk_wgsl_evaluate(shares, (; x = given, rows = long), items; sizes = sizes * ", storage: { Float64: 60, Int64: 20 }")
        native = [prepare(wgsl_shares; want = want_of)(x, long) for x in xs]
        @test all(iszero, got["failures"])
        @test got["total"] ≈ reduce(vcat, first.(native)) rtol = 1e-6
        @test got["joined"] ≈ reduce(vcat, last.(native)) rtol = 1e-6
        for n in (3, 1, 2)
            got = rk_wgsl_evaluate(cells, (; x = given, n), items; sizes = "{ joined: [$(4n)] }")
            @test all(iszero, got["failures"])
            @test got["joined"] ≈ reduce(vcat, (prepare(wgsl_joined_cells; want = :joined)(x, n) for x in xs)) rtol = 1e-6
        end
        got = rk_wgsl_evaluate(several, (; x = given, rows, r = (; w, scale = [2.0, 3.0, 0.5])), items; sizes = "{ joined: [5], ends: [3] }")
        native = [prepare(wgsl_lists; want)(xs[i], rows[i], (; w = w[i], scale = [2.0, 3.0, 0.5][i])) for i in 1:items]
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            @test got[string(name)] ≈ reduce(vcat, (vec(collect(Float64, v[k])) for v in native)) rtol = 1e-6
        end
    end
    # Arrays in the cells of a list, which the shader has no place for, are not taken for plain numbers.
    for want in (:nested, :paired)
        @test_throws WGSLEmissionError wgsl_source(wgsl_arrays_in_cells, x, [[1, 2], [3]]; want)
    end
    @test_throws "the result `cells` is a list of vectors" wgsl_source(wgsl_joined_cells, x, 3; want = (:cells, :joined))
end
@kernel wgsl_grouped_rows(x::Vector{Float64}, rows::Vector{Vector{Vector{Int64}}}, k::Int64) = begin
    y = plate(eachindex(rows[k])) do i
        cell::Float64 = x[rows[k][i][1]]
    end
end
@kernel wgsl_blocks(z::Vector{Float64}, blocks::Vector{UnitRange{Int64}}, k::Int64) = begin
    y::Vector{Float64} = 2.0 .* z[blocks[k]]
end
@kernel wgsl_deep(rows::Vector{Vector{Vector{Vector{Float64}}}}, k::Int) = begin
    y = k == 0 ? 0.0 : rows[k][1][1][1]
end
@testset "wgsl_source: nested input lists and ranges" begin
    x = collect(1.0:6.0)
    rows, blocks = [[[1, 2], [3]], [[4]]], [1:2, 3:6]
    nested = wgsl_source(wgsl_grouped_rows, x, rows, 1; shared = (:rows, :k))
    ranges = wgsl_source(wgsl_blocks, x, blocks, 2; shared = (:blocks, :k))
    # More groups, empty groups and different lengths have the same shader.
    more = [[Int[]], Vector{Int}[], [[6], [2, 3]], rows...]
    @test wgsl_source(wgsl_grouped_rows, x, more, 3; shared = (:rows, :k)).shader == nested.shader
    @test wgsl_source(wgsl_blocks, x, [2:1, 1:6, 4:5], 3; shared = (:blocks, :k)).shader == ranges.shader
    deep = [[[[1.25]]], [[[0.5]]]]
    guarded = wgsl_source(wgsl_deep, empty(deep), 0; shared = (:rows,), pairs = true)
    @test guarded.shader == wgsl_source(wgsl_deep, deep, 2; shared = (:rows,), pairs = true).shader
    for (spec, data, k) in ((wgsl_grouped_rows, more, 3), (wgsl_blocks, blocks, 2))
        @test isempty(wgsl_refusals(spec, x, data, k))
        report = wgsl_precision(spec, (x, data, k))
        @test isempty(report.failures) && only(report.results).absolute == 0
    end
    if rk_wgsl_available(nested)
        xs = (x, reverse(x))
        given = vcat(xs...)
        @test_throws "\"sizes\" lacks \"y\"" rk_wgsl_evaluate(nested, (; x = given, rows = [[[1], [3, 4]], [[4]]], k = 1), 2)
        for (r, k) in ((rows, 1), (more, 3), (more, 2))
            got = rk_wgsl_evaluate(nested, (; x = given, rows = r, k), 2; sizes = "{ y: [$(length(r[k]))] }")
            @test all(iszero, got["failures"])
            @test got["y"] == vcat([prepare(wgsl_grouped_rows)(v, r, k) for v in xs]...)
        end
        # A different number of rows before the second item. An empty first row
        # fails only the item that reads it.
        own = wgsl_source(wgsl_grouped_rows, x, rows, 1)
        got = rk_wgsl_evaluate(own, (; x = given, rows = [rows, more], k = [1, 3]), 2; sizes = "{ y: [2] }")
        @test all(iszero, got["failures"])
        @test got["y"] == [1, 3, 1, 5]
        got = rk_wgsl_evaluate(own, (; x = given, rows = [more, rows], k = [1, 2]), 2; sizes = "{ y: [1] }")
        @test iszero.(got["failures"]) == [false, true]
        @test last(got["y"]) == 3
        got = rk_wgsl_evaluate(guarded, (; rows = empty(deep), k = [0, 1]), 2)
        @test iszero.(got["failures"]) == [true, false]
        got = rk_wgsl_evaluate(guarded, (; rows = deep, k = [0, 2]), 2)
        @test all(iszero, got["failures"]) && got["y"] == [0, 0.5]
        for (b, k) in ((blocks, 2), ([2:3, 4:3], 1), ([2:3, 4:3], 2))
            fields = (; start = first.(b), stop = last.(b))
            got = rk_wgsl_evaluate(ranges, (; z = given, blocks = fields, k), 2; sizes = "{ y: [$(length(b[k]))] }")
            @test all(iszero, got["failures"])
            @test got["y"] == vcat([prepare(wgsl_blocks)(v, b, k) for v in xs]...)
        end
        per_item = wgsl_source(wgsl_blocks, x, blocks, 2)
        fields = (; start = [1, 3, 2, 2], stop = [2, 6, 5, 3])
        got = rk_wgsl_evaluate(per_item, (; z = given, blocks = fields, k = [2, 1]), 2)
        @test all(iszero, got["failures"])
        @test got["y"] == vcat(2 .* x[3:6], 2 .* reverse(x)[2:5])
    end
end
@kernel wgsl_other_input(x::Float64, r) = begin
    y = 2x
end
@testset "wgsl_source: an input of another type is named" begin
    for other in (["a"], "a", Dict(1 => 2), [[[Int8(1)]]], [ones(2, 2)], Int8[1], [1 => "a"])
        for shared in ((), (:r,))
            @test_throws "the input `r` is a `$(typeof(other))`" wgsl_source(wgsl_other_input, 1.0, other; shared)
        end
    end
    @test_throws "the input `r` is a `ComplexF64`" wgsl_source(wgsl_other_input, 1.0, 1.0 + 2im)
    @test_throws "the input `r.b` is a `$(typeof([:a]))`" wgsl_source(wgsl_other_input, 1.0, (; a = 1.0, b = [:a]))
end

# Plates: one number per cell, one that reads another's result, a plate in a cell, a
# table over two axes, records between two plates, and arrays that a cell makes.
@kernel wgsl_plates(x::Vector{Float64}, m::Matrix{Float64}) = begin
    doubled = plate(eachindex(x)) do s
        cell::Float64 = 2.0 * x[s]
    end
    shifted = plate(eachindex(x)) do s
        moved::Float64 = doubled[s] + s
    end
    inner = plate(eachindex(x)) do s
        rows = plate(1:size(m, 1)) do i
            entry::Float64 = m[i, s] * x[s]
        end
        total::Float64 = sum(rows)
    end
    table = plate(x, reshape(x, 1, :)) do a, b
        difference::Float64 = a - 2.0 * b
    end
    paired = plate(x) do v
        (v - 1.0, v + 1.0)
    end
    product = plate(paired) do p
        p[1] * p[2]
    end
    listed = plate(eachindex(x)) do s
        made::Float64 = sum([v * x[s] for v in x])
    end
end
@testset "wgsl_source: plates" begin
    want = (:doubled, :shifted, :inner, :table, :product, :listed)
    x, m = [0.3, 0.1, 0.2, 0.4], [1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0]
    source = wgsl_source(wgsl_plates, x, m; want)
    kernel = prepare(wgsl_plates; want)
    if rk_wgsl_available(source)
        for n in (4, 3, 0)
            given = [(scale .* x[1:n], m[:, 1:n] ./ scale) for scale in (1.0, -2.5)]
            got = rk_wgsl_evaluate(source, (; x = reduce(vcat, first.(given)), m = reduce(vcat, vec.(last.(given)))), 2;
                sizes = "{ x: [$n], m: [2, $n], doubled: [$n], shifted: [$n], inner: [$n], table: [$n, $n], product: [$n], listed: [$n] }")
            @test all(iszero, got["failures"])
            natives = [kernel(g...) for g in given]
            for (k, name) in enumerate(want)
                @test isapprox(get(got, string(name), Float64[]), reduce(vcat, (vec(w[k]) for w in natives)); rtol = 2e-6)
            end
        end
    end
end

# The smallest normal number and the largest are those of 32 bits on the device. The
# lowering puts a guard with the first in front of a factor that the cells of a summed
# plate share (`total`), also where the plate stands in another plate's cell (`inner` of
# `wgsl_plates`); a kernel may ask for both itself (`kept`).
@kernel wgsl_limits(x::Vector{Float64}, c::Float64) = begin
    cells = plate(eachindex(x)) do s
        scaled::Float64 = x[s] * c
    end
    total::Float64 = sum(cells)
    kept::Vector{Float64} = [floatmin(v) <= abs(v) <= floatmax(v) ? v : 0.0 for v in x]
end
@testset "wgsl_source: the smallest normal number and the largest are those of 32 bits" begin
    x = [0.3, -2.0, 0.0, 4.5]
    # The largest is written with one digit less than Julia's text for it, which lies
    # above the number and which Chrome refuses (`_digits` in `print.jl`).
    smallest, largest = string(floatmin(Float32), "f"), "3.4028234e38f"
    @test parse(Float32, "3.4028234e38") === floatmax(Float32)
    @test parse(Float64, "3.4028234e38") < floatmax(Float32) < parse(Float64, string(floatmax(Float32)))
    for want in ((:total,), (:kept,), (:total, :kept)), pairs in (false, true)
        source = wgsl_source(wgsl_limits, x, 0.5; want, pairs)
        @test occursin(smallest, source.shader)
        @test occursin(largest, source.shader) == (:kept in want)
        @test !occursin(string(floatmax(Float32)), source.shader)
        # No number that only 64 bits hold.
        @test !occursin(r"e-30[0-9]|e30[0-9]", source.shader)
        # The device compiles the shader and keeps every entry that Julia keeps.
        if rk_wgsl_available(source)
            got = rk_wgsl_evaluate(source, (; x, c = [0.5]), 1; sizes = "{ kept: [$(length(x))] }")
            @test all(iszero, got["failures"])
            :kept in want && @test got["kept"] == Float32.(x)
            :total in want && @test isapprox(only(got["total"]), sum(x .* 0.5); rtol = 1e-6)
        end
    end
    # The largest number and its negative, as numbers of a shader.
    @test ReactiveKernelsWGSL._number(floatmax(Float32), :f32) == "3.4028234e38f"
    @test ReactiveKernelsWGSL._number(-Float64(floatmax(Float32)), :f32) == "(-3.4028234e38f)"
    @test ReactiveKernelsWGSL._number(prevfloat(floatmax(Float32)), :f32) == "3.4028233e38f"
    kernel = prepare(wgsl_limits; want = (:total, :kept))
    @test kernel(x, 0.5) == (sum(x .* 0.5), x)
end
# The cells share the scale, so Julia may add up the squares of `r` alone and divide once,
# where their sum is a normal number. A device takes a square below 2^-126 for 0, so there
# the sum has to be larger for that (`_plate_square_sum_usable` in `storage.jl`).
@kernel wgsl_square_sum(r::Vector{Float64}, s::Float64) = begin
    cells = plate(eachindex(r)) do i
        z::Float64 = (r[i] / s)^2
    end
    total::Float64 = sum(cells)
end
@testset "wgsl_precision: a square that a device takes for 0 is not lost from a plate's sum" begin
    # The first square is 1e-38, below the smallest normal number of 32 bits, and the sum is 3.56.
    for pairs in (false, true), (r, s) in (([1.0e-19, 1.6e-19], 1.0e-19), ([0.3, -1.2], 0.7))
        report = wgsl_precision(wgsl_square_sum, (r, s); want = :total, pairs)
        @test only(report.results).relative < 1e-5
    end
    @test prepare(wgsl_square_sum; want = :total)([1.0e-19, 1.6e-19], 1.0e-19) ≈ 3.56
end
# With another part beside the power, Julia looks at the bits of each row's power, which are 64. A shader
# has those of 32 bits (`_plate_key` in `storage.jl`), and it was refused for the largest number of 64 bits.
@kernel wgsl_power_beside(y::Vector{Float64}, x::Vector{Float64}, b::Float64, c::Float64) = begin
    cells = plate(y, x) do yi, xi
        ((yi / b)^2 - xi) * c
    end
    total::Float64 = sum(cells)
end
@kernel wgsl_power_beside_32(y::Vector{Float32}, x::Vector{Float32}, b::Float32, c::Float32) = begin
    cells = plate(y, x) do yi, xi
        ((yi / b)^2 - xi) * c
    end
    total::Float32 = sum(cells)
end
@testset "wgsl_source: a power beside another part, with a factor that the rows share" begin
    # In the second the first square of `y` is below the smallest normal number of 32 bits, and in the third both are
    # above the largest. The last has a row of zero, which is no reason to compute each row by itself.
    for (y, x, b, c) in (([0.3, -1.2], [0.5, 0.1], 0.7, 1.3), ([1.0e-19, 1.6e-19], [0.5, 0.0], 1.0e-19, 1.3),
                         ([1.0e20, 2.0e20], [1.0, 1.0], 1.0e20, 0.5), ([0.0, -1.2], [0.5, 0.1], 0.7, 1.3)),
            (kernel, T, pairs) in ((wgsl_power_beside, Float64, false), (wgsl_power_beside, Float64, true), (wgsl_power_beside_32, Float32, false))
        given = (; y = T.(y), x = T.(x), b = T(b), c = T(c))
        right = sum((big(yi) / big(b))^2 * big(c) - big(xi) * big(c) for (yi, xi) in zip(y, x))
        source = wgsl_source(kernel, given...; pairs)
        @test !occursin("18446744073709551615", source.shader)
        if rk_wgsl_available(source)
            got = rk_wgsl_evaluate(source, (; given.y, given.x, b = [given.b], c = [given.c]), 1)
            @test all(iszero, got["failures"])
            @test isapprox(only(got["total"]), right; rtol = 1e-5)
        end
        @test isapprox(prepare(kernel)(given...), right; rtol = 4 * eps(T))
    end
end
# Julia's `inv` of a complex number takes a short way from 7.67e-20 on, with the smallest
# normal number of 32 bits, and squares the larger part there. The square of 8e-20 is below
# that number. A device has Julia's long way alone: with the first part the larger one, with
# the second, and below 1.06e-22, where both are scaled first.
# The device's `inv` beside Julia's, in Julia: the same signs, zeros and infinities, and the same
# number but for the last digit, where the short way rounds differently.
function wgsl_inverse_as_julia(a, b)
    x, y = inv(complex(a, b)), ReactiveKernelsWGSL._device_inverse(complex(a, b))
    signbit.(reim(x)) == signbit.(reim(y)) && (isequal(x, y) || isapprox(x, y; rtol = 4eps()))
end
@kernel wgsl_inverse(a::Float64, b::Float64) = begin
    first_part::Float64 = real(inv(complex(a, b)))
    second_part::Float64 = imag(inv(complex(a, b)))
end
@testset "wgsl_precision: `inv` of a complex number whose square a device takes for 0" begin
    for pairs in (false, true), (a, b) in ((8.0e-20, 0.0), (8.0e-20, 3.0e-20), (3.0e-20, 8.0e-20), (5.0e-23, 2.0e-23), (3.0, -4.0))
        report = wgsl_precision(wgsl_inverse, (a, b); pairs)
        @test length(report.results) == 2 && all(r -> r.relative < 1e-5, report.results)
    end
    for w in ((2.0, 0.0), (2.0, -0.0), (-2.0, 0.0), (0.0, 2.0), (-0.0, -2.0), (0.5, 0.0), (Inf, 0.0), (0.0, -Inf), (-Inf, Inf),
              (0.0, 0.0), (3.0, -4.0), (1.0e-25, 1.0e-30), (1.0e300, -1.0e300), (5.0e-324, 0.0))
        @test wgsl_inverse_as_julia(w...)
    end
end

# `logrising.jl` asks `floatmax(a) > floatmax(Float32)` whether a number has a wider range than
# 32 bits, and multiplies up to 32 factors where it has. No number of a device has, a pair
# neither. Julia's own number has, so Julia takes the first arm here and a device the second:
# the two differ by 2 where the device's answer is the right one.
@kernel wgsl_wide(a::Float64) = begin
    r::Float64 = floatmax(a) > floatmax(Float32) ? 3.0 * a : 5.0 * a
end
@testset "wgsl_precision: no number of a device has a wider range than 32 bits" begin
    for pairs in (false, true)
        @test only(wgsl_precision(wgsl_wide, (1.0,); pairs).results).absolute == 2.0
    end
end

# Records and tuples per cell, that stand in the item's storage: of a comprehension and of
# a plate, read by a scan at a place, the steps of a scan, one record in another, with
# fields of different types, and as an input and a result of the shader.
@traceable function wgsl_four(r)
    a = exp(-r)
    b = (1 - a) / 2
    (a, b, 0.0, 1 - b)
end
@kernel wgsl_cells(x::Vector{Float64}, at::Vector{Int}, given::Vector{@NamedTuple{low::Float64, n::Int}}) = begin
    cells::Vector{@NamedTuple{low::Float64, high::Float64}} = [(low = v - 1.0, high = v + 1.0) for v in x]
    tops::Vector{Float64} = [c.high * c.low for c in cells]
    table = plate(x) do v
        wgsl_four(0.7 * v)
    end
    walk = scan(at; init = (0.0, 1.0)) do carry, i
        p = table[i]
        next = (p[1] * carry[1] + p[3] * carry[2] + 1.0, p[2] * carry[1] + p[4] * carry[2])
        (next, (next[2], next[1] / 2.0))
    end
    ends = [w[1] - w[2] for w in walk]
    mixed = [(at = k, big = v > 0.2, pair = (v, (half = v / 2, none = nothing))) for (k, v) in enumerate(x)]
    sums = [c.big ? c.pair[1] + c.pair[2].half : 1.0 * c.at for c in mixed]
    read = [g.low * g.n for g in given]
end
@testset "wgsl_source: records per cell" begin
    want = (:cells, :tops, :walk, :ends, :sums, :read)
    x, at, given = [0.3, 0.1, 0.2, 0.4], [1, 2, 4, 4, 1], [(low = 0.5, n = 2), (low = -1.5, n = 3)]
    source = wgsl_source(wgsl_cells, x, at, given; want)
    if rk_wgsl_available(source)
        kernel = prepare(wgsl_cells; want)
        items = [(x, at, given), (2 .* x, reverse(at), reverse(given))]
        natives = [kernel(i...) for i in items]
        got = rk_wgsl_evaluate(source, (; x = reduce(vcat, getindex.(items, 1)), at = reduce(vcat, getindex.(items, 2)),
            given = (low = [g.low for i in items for g in i[3]], n = [g.n for i in items for g in i[3]])), 2)
        @test all(iszero, got["failures"])
        for (k, name) in ((2, "tops"), (4, "ends"), (5, "sums"), (6, "read"))
            @test isapprox(got[name], reduce(vcat, getindex.(natives, k)); rtol = 2e-6)
        end
        @test isapprox(got["cells.low"], [c.low for w in natives for c in w[1]]; rtol = 2e-6)
        @test isapprox(got["cells.high"], [c.high for w in natives for c in w[1]]; rtol = 2e-6)
        @test isapprox(got["walk.0"], [c[1] for w in natives for c in w[3]]; rtol = 2e-6)
        @test isapprox(got["walk.1"], [c[2] for w in natives for c in w[3]]; rtol = 2e-6)
        # An index out of the table fails its own item.
        got = rk_wgsl_evaluate(source, (; x = [x; x], at = [at; 1; 2; 5; 1; 1], given = (low = zeros(4), n = zeros(Int, 4))), 2)
        @test iszero.(got["failures"]) == [true, false]
    end
end

# Cells that make arrays, whose storage the next cell takes again. `kept` holds `v` along
# the first axis, so that Julia checks whether it has a value yet, as in a branch.
@kernel wgsl_storing(x::Vector{Float64}, z::Vector{Float64}) = begin
    kept = plate(eachindex(x), reshape(z, 1, :)) do i, b
        v = x .* b
        w = [a + v[i] for a in x]
        entry::Float64 = v[i] + sum(w)
    end
    within = plate(eachindex(x)) do s
        shifted = x .+ x[s]
        inner = plate(eachindex(shifted)) do i
            v = shifted .* i
            c::Float64 = v[i] + sum(v)
        end
        lowest::Float64 = minimum(inner)
    end
    either = plate(eachindex(x)) do s
        v = x[s] > z[1] ? x .* 2.0 : x .+ 1.0
        e::Float64 = z[2] > 0.0 ? sum(v) : v[s]
    end
end
@testset "wgsl_source: cells that make arrays" begin
    want = (:kept, :within, :either)
    items = [([0.3, 1.1, 0.2, 0.9], [0.5, 2.0]), ([1.0, 0.7, 0.1, 0.4], [0.6, -1.0])]
    source = wgsl_source(wgsl_storing, first(items)...; want)
    if rk_wgsl_available(source)
        natives = [prepare(wgsl_storing; want)(i...) for i in items]
        got = rk_wgsl_evaluate(source, (; x = reduce(vcat, first.(items)), z = reduce(vcat, last.(items))), 2)
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            @test isapprox(got[string(name)], reduce(vcat, vec.(getindex.(natives, k))); rtol = 2e-6)
        end
    end
end

# Arrays that a function with a source makes, called once, in a plate, in a comprehension and
# by another such function; and quantiles whose level the number of the cell gives.
@traceable function wgsl_largest(x, a, b)
    y = zeros(b - a + 1)
    for k in 1:length(y)
        y[k] = x[a+k-1]
    end
    m = y[1]
    for k in 2:length(y)
        m = max(m, y[k])
    end
    m
end
@traceable wgsl_squares(x, n) = [x[k]^2 for k in 1:n]
@traceable wgsl_squared(x, n) = sum(wgsl_squares(x, n)) + sum(x .* 2)
@traceable function wgsl_picked(x::AbstractVector{T}, at::Int...)::Vector{Float64} where {T}
    y::Vector{T} = zeros(T, length(at))
    for k in 1:length(at)
        y[k] = x[at[k]]
    end
    y
end
# A comprehension in a loop, beside a write into an array.
@traceable wgsl_applies(f, x) = sum([f(v) for v in x])
@traceable function wgsl_moving(x, n)
    w = [2v for v in x]
    @inbounds for k in 1:n
        w[k] += sum([v * k for v in w])
    end
    w
end
@kernel wgsl_calls_makers(x::Vector{Float64}, a::Vector{Int64}, b::Vector{Int64}, levels::Vector{Float64}) = begin
    out::Float64 = wgsl_largest(x, a[1], b[1])
    in_cells = plate(a, b) do i, j
        c::Float64 = wgsl_largest(x, i, j) - wgsl_squared(x, j)
    end
    in_entries::Vector{Float64} = [wgsl_squared(x, n) for n in b]
    picked::Vector{Float64} = wgsl_picked(x, a[1], b[1], 2)
    inside = plate(1:(length(a) * length(levels))) do j
        k = div(j - 1, length(levels)) + 1
        c::Float64 = quantile(x[a[k]:b[k]], levels[j - (k - 1) * length(levels)])
    end
    arms = plate(1:(length(levels) + 1)) do k
        c::Float64 = k == 1 ? median(x) : quantile(x, levels[k - 1])
    end
    applied::Float64 = let s = x[2]
        wgsl_applies(x) do v
            v * s
        end
    end
    moved::Vector{Float64} = wgsl_moving(x, 3)
    dotted::Vector{Float64} = wgsl_squared.(Ref(x), b)
end
wgsl_plain(x, n) = sum([x[k] for k in 1:n])
@traceable wgsl_only_vectors(x::AbstractVector) = sum([v for v in x])
wgsl_only_vectors(x::Vector{Float64}) = -sum(x)
@kernel wgsl_calls_only_vectors(x::Vector{Float64}) = begin
    out::Float64 = wgsl_only_vectors(2 .* x)
end
@kernel wgsl_calls_plain(x::Vector{Float64}) = begin
    out::Float64 = wgsl_plain(x, 2)
end
@testset "wgsl_source: arrays made in a function" begin
    want = (:out, :in_cells, :in_entries, :picked, :inside, :arms, :applied, :moved, :dotted)
    x, a, b, levels = [0.3, 0.1, 0.2, 0.4], [1, 3], [2, 4], [0.1, 0.9]
    source = wgsl_source(wgsl_calls_makers, x, a, b, levels; shared = (:a, :b, :levels), want)
    if rk_wgsl_available(source)
        items = [x, [1.5, -0.5, 2.5, 0.25]]
        natives = [prepare(wgsl_calls_makers; want)(y, a, b, levels) for y in items]
        got = rk_wgsl_evaluate(source, (; x = reduce(vcat, items), a, b, levels), 2)
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            @test isapprox(got[string(name)], reduce(vcat, getindex.(natives, k)); rtol = 2e-6)
        end
    end
    @test_throws "mark that function `@traceable`" wgsl_source(wgsl_calls_plain, x)
    # Julia selects the unmarked Vector method over the marked AbstractVector method.
    selected = wgsl_source(wgsl_calls_only_vectors, x)
    native = prepare(wgsl_calls_only_vectors)(x)
    @test native == -sum(2 .* x)
    if rk_wgsl_available(selected)
        got = rk_wgsl_evaluate(selected, (; x), 1)
        @test only(got["failures"]) == 0
        @test isapprox(only(got["out"]), native; rtol = 2e-6)
    end
end

# `[a, b]` and `Float64[a, b]` as the calls that Julia makes of them, which generated code
# may write: in a kernel, in a plate and in a function. The shader is the same.
@traceable wgsl_pair_listed(x) = [x[1], x[2]] .* Float64[x[2], 3]
@traceable wgsl_pair_called(x) = Base.vect(x[1], x[2]) .* getindex(Float64, x[2], 3)
@kernel wgsl_list_literals(x::Vector{Float64}) = begin
    out = [x[1], 2]
    typed = Float64[x[1], 2]
    cells = plate(1:2) do i
        [x[i]]
    end
    joined = reduce(vcat, cells)
    made = wgsl_pair_listed(x)
end
@kernel wgsl_list_calls(x::Vector{Float64}) = begin
    out = Base.vect(x[1], 2)
    typed = getindex(Float64, x[1], 2)
    cells = plate(1:2) do i
        Base.vect(x[i])
    end
    joined = reduce(vcat, cells)
    made = wgsl_pair_called(x)
end
@testset "wgsl_source: a list of numbers written as a call" begin
    x, want = [1.5, -2.0, 0.5], (:out, :typed, :joined, :made)
    @test prepare(wgsl_list_calls; want)(x) == prepare(wgsl_list_literals; want)(x)
    @test wgsl_source(wgsl_list_calls, x; want).shader == wgsl_source(wgsl_list_literals, x; want).shader
end

# Julia's own reductions with one of an expression inside.
@traceable wgsl_three(x) = sum(v -> sum(w -> sum(x .* (v * w)), x), x)
@traceable wgsl_inner(v) = sum([v, 2v])
@traceable wgsl_outer(v) = sum(wgsl_inner, [v, 3v])
@kernel wgsl_nested(x::Vector{Float64}) = begin
    summed::Float64 = sum(v -> sum(x .* v), x)
    with_do::Float64 = sum(x) do v
        sum(x .* v)
    end
    largest::Float64 = maximum(v -> sum(x .* v), x)
    three::Float64 = sum(v -> sum(w -> maximum(x .* (v * w)), x), x)
    traced::Float64 = wgsl_three(2 .* x)
    means::Float64 = mean(v -> mean(x .* v), x)
    by_name::Float64 = sum(wgsl_outer, x)
    along = sum(v -> sum(x .* v), reshape(x, 1, :); dims = 1)
    along_from = sum(v -> sum(x .* v), reshape(x, 1, :); dims = 2, init = 1.0)
end
@testset "wgsl_source: reductions inside of reductions" begin
    want, x = (:summed, :with_do, :largest, :three, :traced, :means, :by_name), [0.3, 0.1, 0.25, -0.5, 1.5, 2.0]
    source = wgsl_source(wgsl_nested, x[1:3]; want)
    if rk_wgsl_available(source)
        natives = [prepare(wgsl_nested; want)(x[r]) for r in (1:3, 4:6)]
        got = rk_wgsl_evaluate(source, (; x), 2)
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            @test isapprox(got[string(name)], getindex.(natives, k); rtol = 2e-6)
        end
    end
    # The same along an axis, which gives an array.
    along = wgsl_source(wgsl_nested, x[1:3]; want = (:along, :along_from))
    if rk_wgsl_available(along)
        natives = [prepare(wgsl_nested; want = (:along, :along_from))(x[r]) for r in (1:3, 4:6)]
        got = rk_wgsl_evaluate(along, (; x), 2)
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(("along", "along_from"))
            @test isapprox(got[name], reduce(vcat, vec.(getindex.(natives, k))); rtol = 2e-6)
        end
    end
end

# An array of numbers whose type the code asks for, `eltype(x)[]`, is one of `Float64[]`: the
# shader is the same. So is the join of a plate's cells that generated code writes, where
# only a run tells how many there are.
@kernel wgsl_entries_named(x::Vector{Float64}) = begin
    y = isempty(x) ? Float64[] : 2 .* x
    pair = Float64[x[1], 2]
end
@kernel wgsl_entries_asked(x::Vector{Float64}) = begin
    y = isempty(x) ? eltype(x)[] : 2 .* x
    pair = eltype(x)[x[1], 2]
end
@kernel wgsl_flat_cells(cells) = begin
    values = eltype(cells) <: Number ? cells : (isempty(cells) ? eltype(eltype(cells))[] : reduce(vcat, cells))
    return values
end
@traceable wgsl_entries_where(x::AbstractVector{T}) where {T} = isempty(x) ? T[] : T[x[1], 2]
@kernel wgsl_joined_plates(x::Vector{Float64}, n::Int) = begin
    cells = plate(1:n) do i
        x .* i
    end
    joined = wgsl_flat_cells(cells)
    again = plate(1:n) do i
        i > 1 ? cells[i] .+ 1 : eltype(x)[]
    end
    nested = wgsl_flat_cells(again)
    made = wgsl_entries_where(x)
end
@kernel wgsl_lists_asked(x::Vector{Float64}) = begin
    cells = plate(1:2) do i
        x .* i
    end
    y = reduce(vcat, isempty(cells) ? eltype(cells)[] : cells)
end
@testset "wgsl_source: an array of a type that the code asks for" begin
    x, want = [1.5, -2.0, 0.5], (:y, :pair)
    @test wgsl_source(wgsl_entries_asked, x; want).shader == wgsl_source(wgsl_entries_named, x; want).shader
    # An empty list of lists is one of Julia's own.
    @test_throws "in a branch or a loop" wgsl_source(wgsl_lists_asked, x)
    want = (:joined, :nested, :made)
    source, kernel = wgsl_source(wgsl_joined_plates, x, 2; want), prepare(wgsl_joined_plates; want)
    if rk_wgsl_available(source)
        for n in (2, 1)
            items = [x, [0.25, 3.0, -1.0]]
            got = rk_wgsl_evaluate(source, (; x = reduce(vcat, items), n = [n, n]), 2; sizes = "{ joined: [$(3n)], nested: [$(3n - 3)], made: [2] }")
            @test all(iszero, got["failures"])
            for (k, name) in enumerate(want)
                @test isapprox(get(got, string(name), Float64[]), reduce(vcat, [kernel(y, n)[k] for y in items]); rtol = 2e-6)
            end
        end
    end
end

# A plate of vectors that is both kept and summed, and a reduction of no entries.
@kernel wgsl_both_ways(x::Vector{Float64}, k::Vector{Float64}) = begin
    cells::Vector{Vector{Float64}} = plate(k) do a
        part = x .* a
        part .+ 1
    end
    total::Vector{Float64} = sum(cells)
    joined::Vector{Float64} = reduce(vcat, cells)
    furthest::Int = maximum(abs, Int[])
    distance::Float64 = maximum(abs, x)
end
@testset "wgsl_source: a plate that is kept and summed" begin
    want = (:total, :joined, :furthest, :distance)
    items = [([0.3, -0.7, 0.2], [0.5, 0.7]), ([1.5, -0.5, 0.25], [2.0, -1.0])]
    source = wgsl_source(wgsl_both_ways, first(items)...; want)
    if rk_wgsl_available(source)
        natives = [prepare(wgsl_both_ways; want)(i...) for i in items]
        got = rk_wgsl_evaluate(source, (; x = reduce(vcat, first.(items)), k = reduce(vcat, last.(items))), 2)
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            @test isapprox(got[string(name)], reduce(vcat, getindex.(natives, k)); rtol = 2e-6)
        end
    end
end

# A loop of the method that keeps its arrays from pass to pass: they move in the storage.
@kernel wgsl_moved(x::Vector{Float64}, v::Vector{Float64}, h::Float64) = begin
    y::Vector{Float64} = x .+ h .* v
end
@testset "wgsl_source: a loop that keeps arrays" begin
    V, move = Vector{Float64}, FunctionCallee(:moved, prepare(wgsl_moved))
    walk = Procedure(:walk; inputs = [:q => V, :p => V, :h => Float64, :n => Int], outputs = (:q, :p), types = (; q = V, p = V),
        body = [Repeat(:n, [Call(:q, move, (:q, :p, :h)), Call(:p, move, (:p, :q, :h))])])
    q, p = [0.3, 0.1], [1.0, -0.5]
    source = wgsl_source(walk, q, p, 0.1, 3)
    if rk_wgsl_available(source)
        native = ReactiveKernels.Procedures.interpret(walk, q, p, 0.1, 3)
        got = rk_wgsl_evaluate(source, (; q, p, h = [0.1], n = [3]), 1)
        @test all(iszero, got["failures"])
        @test isapprox(got["q"], native.q; rtol = 2e-6) && isapprox(got["p"], native.p; rtol = 2e-6)
    end
end

# A loop in a kernel's code gives back what a pass made. So a shader made from an example with
# few steps has the storage for any number of them.
@kernel wgsl_stepped(x::Vector{Float64}, rate::Float64, steps::Int) = begin
    last_x = let y = x
        for i in 1:steps
            y = y .- (rate / 100) .* y
        end
        y
    end
    pair = let s = (q = x, v = 2 .* x), i = 0
        while true
            i += 1
            i > steps && break
            q = s.q .+ 0.01 .* s.v
            i % 7 == 3 && continue
            s = (; q, v = s.v .- 0.01 .* q)
        end
        s.q .+ s.v
    end
end
@testset "wgsl_source: a loop in a kernel, for more steps than its example" begin
    want, x = (:last_x, :pair), [1.0, -2.0, 0.5]
    source = wgsl_source(wgsl_stepped, x, 0.5, 10; want)
    if rk_wgsl_available(source)
        steps, native = [1000, 3, 0], prepare(wgsl_stepped; want)
        got = rk_wgsl_evaluate(source, (; x = repeat(x, 3), rate = [0.5, 0.2, 0.1], steps), 3)
        @test all(iszero, got["failures"])
        expected = [native(x, rate, n) for (rate, n) in zip([0.5, 0.2, 0.1], steps)]
        for (k, name) in enumerate(want)
            @test isapprox(got[string(name)], reduce(vcat, getindex.(expected, k)); rtol = 1e-4)
        end
    end
end

# A plate over many arrays, some of length one along an axis, and arrays that do not fit.
@kernel wgsl_together(a::Vector{Float64}, b::Vector{Float64}, m::Matrix{Float64}, k::Float64) = begin
    three = plate(a, b, a) do x, y, z
        r::Float64 = x * y + z
    end
    across = plate(a, reshape(b, 1, :), m, k, eachindex(a)) do x, y, z, w, i
        r::Float64 = x * y + z * w + i
    end
end
@kernel wgsl_zipped(x::Vector{Float64}, v::Vector{Float64}) = begin
    pairs = [a * b for (a, b) in zip(x, v)]
    numbered = [i * a + b for (i, (a, b)) in enumerate(zip(x, v))]
end
@testset "wgsl_source: comprehensions over zip" begin
    want, x, v = (:pairs, :numbered), [0.5, 2.0, -1.0], [1.0, 3.0]
    source = wgsl_source(wgsl_zipped, x, v; want)
    if rk_wgsl_available(source)
        native, got = prepare(wgsl_zipped; want)(x, v), rk_wgsl_evaluate(source, (; x, v), 1)
        @test all(iszero, got["failures"])
        @test isapprox(got["pairs"], native[1]; rtol = 2e-6) && isapprox(got["numbered"], native[2]; rtol = 2e-6)
    end
end
@testset "wgsl_source: a plate over many arrays" begin
    want, a, b = (:three, :across), [0.5, 2.0, -1.0], [1.0, 3.0, 0.25]
    m = [i / j for i in 1:3, j in 1:3]
    source = wgsl_source(wgsl_together, a, b, m, 0.5; want)
    if rk_wgsl_available(source)
        native = prepare(wgsl_together; want)(a, b, m, 0.5)
        got = rk_wgsl_evaluate(source, (; a, b, m = vec(m), k = [0.5]), 1)
        @test all(iszero, got["failures"])
        @test isapprox(got["three"], native[1]; rtol = 2e-6) && isapprox(got["across"], vec(native[2]); rtol = 2e-6)
        # Arrays that do not fit fail the item.
        source = wgsl_source(wgsl_together, a, b, m, 0.5; want = :three)
        @test !iszero(only(rk_wgsl_evaluate(source, (; a, b = b[1:2], m = vec(m), k = [0.5]), 1; sizes = "{ three: [3] }")["failures"]))
    end
end

# Sums over the cells of a plate that read arrays of different types: a `plate`, a loop
# whose check of the indices goes over these arrays, and one with a factor for all cells,
# which the lowering takes out of the sum.
@kernel wgsl_gathered(q::Vector{Float32}, group::Vector{Int}, x::Vector{Float32}) = begin
    cells = plate(group, x) do g, xi
        q[g] * xi
    end
    lp::Float32 = sum(cells)
end
@kernel wgsl_gathered_loop(q::Vector{Float32}, group::Vector{Int}, x::Vector{Float32}) = begin
    @plate for i in eachindex(x)
        cells[i] = q[group[i]] * x[i]
    end
    lp::Float32 = sum(cells)
end
@kernel wgsl_one_factor(q::Vector{Float32}, x::Vector{Float32}) = begin
    @plate for i in eachindex(x)
        cells[i] = q[1] * x[i]
    end
    lp::Float32 = sum(cells)
end
@testset "wgsl_source: a summed plate over arrays of 32 bits" begin
    q, group, x = Float32[0.5, -2], [1, 2, 1, 2], Float32[1, 2, 3, 0.25]
    for kernel in (wgsl_gathered, wgsl_gathered_loop, wgsl_one_factor)
        gathers = kernel !== wgsl_one_factor
        of(n, m = n) = gathers ? (; q, group = group[1:n], x = x[1:m]) : (; q, x = x[1:m])
        source, native = wgsl_source(kernel, of(4)...), prepare(kernel)
        if gathers
            @test_throws DimensionMismatch native(of(3, 4)...)
            @test_throws DimensionMismatch native(of(4, 3)...)
        end
        rk_wgsl_available(source) || continue
        for n in (4, 1, 0)
            got = rk_wgsl_evaluate(source, of(n), 1)
            @test iszero(only(got["failures"])) && only(got["lp"]) ≈ native(of(n)...)
        end
        # Arrays that do not fit fail the item.
        gathers && @test !iszero(only(rk_wgsl_evaluate(source, of(3, 4), 1)["failures"]))
        gathers && @test !iszero(only(rk_wgsl_evaluate(source, of(4, 3), 1)["failures"]))
    end
end

@kernel wgsl_running(x::Vector{Float64}, counts::Vector{Int}) = begin
    sums = cumsum(x)
    seen = cumsum(counts)
    across = cumsum(reshape(x, 2, :); dims = 2)
    highest = accumulate(max, x)
    products = cumprod(x)
end
@testset "wgsl_source: running sums" begin
    want = (:sums, :seen, :across, :highest, :products)
    x, counts = [1.0 + sin(k) / 100 for k in 1:600], [k % 5 for k in 1:600]
    source = wgsl_source(wgsl_running, x[1:300], counts[1:300]; want)
    if rk_wgsl_available(source)
        natives = [prepare(wgsl_running; want)(x[r], counts[r]) for r in (1:300, 301:600)]
        got = rk_wgsl_evaluate(source, (; x, counts), 2)
        @test all(iszero, got["failures"])
        @test isapprox(got["sums"], reduce(vcat, first.(natives)); rtol = 2e-6)
        @test got["seen"] == reduce(vcat, getindex.(natives, 2))
        @test isapprox(got["across"], reduce(vcat, vec.(getindex.(natives, 3))); rtol = 2e-5)
        @test isapprox(got["highest"], reduce(vcat, getindex.(natives, 4)); rtol = 2e-6)
        @test isapprox(got["products"], reduce(vcat, last.(natives)); rtol = 2e-5)
    end
end

# The kernel and the JavaScript of the guide "WebGPU shaders".
@kernel wgsl_concentration(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    curve = ka / (v * (ka - ke)) .* (exp.(-ke .* times) .- exp.(-ka .* times))
    top = maximum(curve)
end
@kernel wgsl_percentiles(curves::Matrix{Float64}, k::Int) = begin
    band = quantile(curves[k, :], [0.05, 0.5, 0.95])
end
@testset "wgsl_source: the page of the guide" begin
    times = collect(0.0:0.5:24.0)
    source = wgsl_source(wgsl_concentration, 1.0, 0.1, 10.0, times; want = (:curve, :top), shared = (:v, :times))
    page = read(joinpath(@__DIR__, "..", "..", "..", "docs", "src", "assets", "webgpu-curves.mjs"), String)
    if rk_wgsl_available(source)
        answer = rk_wgsl_script(source, """
            const { curves } = await import("./webgpu-curves.mjs");
            const r = await curves([1.0, 2.0], [0.1, 0.2], $(rk_wgsl_literal(times)));
            return [...r.failures, ...r.top, r.curve.length].join(" ");""";
            files = ("webgpu-curves.mjs" => page, "concentration.mjs" => string(source)))
        numbers = parse.(Float64, split(answer))
        native = prepare(wgsl_concentration; want = :top)
        @test numbers ≈ [0, 0, native(1.0, 0.1, 10.0, times), native(2.0, 0.2, 10.0, times), 2 * length(times)] rtol = 1e-6
        slider = read(joinpath(@__DIR__, "..", "..", "..", "docs", "src", "assets", "webgpu-slider.mjs"), String)
        answer = rk_wgsl_script(source, """
            const { follow } = await import("./webgpu-slider.mjs");
            const slider = Object.assign(document.createElement("input"), { type: "range", min: 1, max: 40, value: 10 }), drawn = [];
            let last; const ended = new Promise((ok) => { last = ok; });
            const draw = (top) => { drawn.push(top); if (slider.value === "40" && Math.abs(top[0] / drawn[0][0] - 0.25) < 1e-3) last(); };
            await follow(slider, draw, [1.0, 2.0], [0.1, 0.2], $(rk_wgsl_literal(times)));
            for (const value of [20, 30, 40]) { slider.value = value; slider.dispatchEvent(new Event("input")); }
            await ended;
            return [...drawn[0], ...drawn.at(-1)].join(" ");""";
            files = ("webgpu-slider.mjs" => slider, "concentration.mjs" => string(source)))
        tops = [native(1.0, 0.1, 10.0, times), native(2.0, 0.2, 10.0, times)]
        @test parse.(Float64, split(answer)) ≈ [tops; tops ./ 4] rtol = 1e-6
        percentiles = wgsl_source(wgsl_percentiles, rand(length(times), 50), 1; shared = (:curves,))
        answer = rk_wgsl_script(source, """
            const { bands } = await import("./webgpu-bands.mjs"), ka = Array.from({ length: 40 }, (_, i) => 1 + i / 20);
            return (await bands(ka, ka.map((k, i) => 0.1 + (7 * i % 40) / 200), $(rk_wgsl_literal(times)))).join(" ");""";
            files = ("webgpu-bands.mjs" => read(joinpath(@__DIR__, "..", "..", "..", "docs", "src", "assets", "webgpu-bands.mjs"), String),
                     "concentration.mjs" => string(source), "bands.mjs" => string(percentiles)))
        curves = reduce(hcat, prepare(wgsl_concentration; want = :curve)(1 + i / 20, 0.1 + (7i % 40) / 200, 10.0, times) for i in 0:39)
        @test parse.(Float64, split(answer)) ≈ reduce(vcat, quantile(curves[k, :], [0.05, 0.5, 0.95]) for k in eachindex(times)) rtol = 1e-6
    end
end

@kernel wgsl_text(x::Float64) = begin
    y = length(string(x))
end
wgsl_choose(x, n) = (f = (sin, cos)[n]; f(x))
@kernel wgsl_chosen(x::Float64, n::Int) = begin
    y = wgsl_choose(x, n)
end
@kernel wgsl_small(x::Int) = begin
    y = 1.0 * Int8(x)
end
# One entry of an array that is not filled, so that a very large one takes no time.
wgsl_first_of(x, sizes...) = (a = similar(x, sizes...); a[1] = x[1]; a[1])
@kernel wgsl_roomy(x::Vector{Float64}, n::Int, m::Int) = begin
    a = wgsl_first_of(x, n)
    b = wgsl_first_of(x, m, m)
end
@testset "wgsl_source: an array far too large" begin
    source = wgsl_source(wgsl_roomy, [0.5], 4, 2)
    if rk_wgsl_available(source)
        # With 32 bits the entries of all items are negative for the first, those of the
        # square are 0, and with what stands before it the last array ends below 0.
        n, m = fill(4, 1000), fill(2, 1000)
        n[7], m[11], n[13] = 3_000_000, 65536, typemax(Int32)
        got = rk_wgsl_evaluate(source, (; x = collect(1.0:1000)', n, m), 1000)
        @test findall(!iszero, got["failures"]) == [7, 11, 13] && all(==(-1), got["failures"][[7, 11, 13]])
        right = setdiff(1:1000, (7, 11, 13))
        @test got["a"][right] == got["b"][right] == right
    end
end
@kernel wgsl_power(x::Float64, y::Float64) = begin
    p = x^y
end
@testset "wgsl_source: NaN to a power" begin
    x, y = [NaN, 2.0, NaN, 1.0, 1.0, 2.0, -2.0, 0.0], [1.5, NaN, 0.0, NaN, 7.5, 3.5, 3.0, NaN]
    for pairs in (false, true)
        source = wgsl_source(wgsl_power, 1.0, 1.0; pairs)
        rk_wgsl_available(source) || continue
        got = rk_wgsl_evaluate(source, (; x, y), length(x))
        @test all(iszero, got["failures"])
        @test all(((a, b),) -> isequal(a, b) || isapprox(a, b; rtol = 1e-6), zip(got["p"], x .^ y))
    end
end
wgsl_own_array(x) = (v = Float64[]; push!(v, x); v[1])
@kernel wgsl_allocates(x::Float64) = begin
    y = wgsl_own_array(x)
end
wgsl_bounded(x; low = 0.0, high = 1.0) = min(max(x, low), high)
@kernel wgsl_named(x::Float64) = begin
    y = wgsl_bounded(x; high = 0.5) + wgsl_bounded(x; high = 2.0, low = 1.0)
end
@testset "wgsl_source: a call with keywords" begin
    # Julia compares their names in an array, which an item does not have.
    source = wgsl_source(wgsl_named, 1.0)
    @test source isa WGSLSource
    if rk_wgsl_available(source)
        x = [-1.0, 0.25, 0.75, 1.5, 3.0]
        @test rk_wgsl_evaluate(source, (; x), length(x))["y"] ≈ prepare(wgsl_named).(x)
    end
end
wgsl_only_vectors(x::Vector) = 1.0
@kernel wgsl_applicable(x::Vector{Float64}) = begin
    in_sum::Float64 = sum(v -> applicable(sin, v) ? v : 2v, x)
    number::Float64 = applicable(sin, x[1]) ? x[1] : 0.0
    no_method::Float64 = applicable(sin, "a") ? x[1] : 0.0
    array::Float64 = applicable(sum, x) ? sum(x) : 0.0
    made::Float64 = applicable(wgsl_only_vectors, 2 .* x) ? 1.0 : 2.0
    two::Float64 = applicable(+, x, x[1]) ? 1.0 : 2.0
end
@testset "wgsl_source: a question for a method: $want" for want in (:in_sum, :number, :no_method, :array, :made, :two)
    # The answer is certain when the code is compiled, for numbers as for arrays.
    x = [0.3, 0.1, 0.25]
    source = wgsl_source(wgsl_applicable, x; want)
    @test source isa WGSLSource
    if rk_wgsl_available(source)
        xs = [x 2 .* x]
        @test rk_wgsl_evaluate(source, (; x = vec(xs)), 2)[string(want)] ≈ map(v -> prepare(wgsl_applicable; want)(collect(v)), eachcol(xs)) rtol = 1e-6
    end
end
wgsl_hides(r) = (l = Vector{Vector{Float64}}(undef, 1); l[1] = r; r[1] = 7.0; l[1][1])
@kernel wgsl_needs_arrays(x::Vector{Float64}) = begin
    r = 2 .* x
    asked = r isa Vector{Float64}
    kept = Vector{Float64}[r][1][1]
    hidden = wgsl_hides(r)
end
@testset "wgsl_source: what it refuses" begin
    # A question for the type of an array has Julia's answer. The others need such an array.
    source = wgsl_source(wgsl_needs_arrays, [0.3, 0.1]; want = :asked)
    @test source isa WGSLSource && prepare(wgsl_needs_arrays; want = :asked)([0.3, 0.1])
    rk_wgsl_available(source) && @test rk_wgsl_evaluate(source, (; x = [0.3, 0.1, 0.2, 0.4]), 2)["asked"] == [true, true]
    @test_throws "something for a `Vector{Float64}`" wgsl_source(wgsl_needs_arrays, [0.3, 0.1]; want = :kept)
    @test_throws "something for a `Vector{Float64}`" wgsl_source(wgsl_needs_arrays, [0.3, 0.1]; want = :hidden)
    @test_throws "a new array of `Float64` that Julia allocates" wgsl_source(wgsl_allocates, 1.0)
    @test_throws "chosen from several of different types by a number" wgsl_source(wgsl_chosen, 1.0, 1)
    @test_throws "a number of the type `Int8`" wgsl_source(wgsl_small, 1)
    @test_throws WGSLEmissionError wgsl_source(wgsl_text, 1.0)
    @test_throws "the kernel takes 4 inputs" wgsl_source(wgsl_curve, 1.0, 0.1)
    @test_throws "has no input `speed`" wgsl_source(wgsl_curve, 1.0, 0.1, 10.0, [1.0]; shared = (:speed,))
end

# Everything that is refused, at once: steps that print stand between those that do not.
@kernel wgsl_scaled(v::Vector{Float64}, k) = begin
    made = [k * a for a in v]
    top = maximum(made)
end
@kernel wgsl_mixed(x::Vector{Float64}, n::Int) = begin
    text = length(string(x[1]))
    names = Dict(k => v for (k, v) in enumerate(x))
    top = wgsl_scaled(2.0 .* x, 2.0)
    records = [(at = k, value = 2.0 * v, none = nothing) for (k, v) in enumerate(x)]
    span = 1:n
    half = plate(eachindex(x)) do s
        cell::Float64 = x[s] / 2 + length(span)
    end
    named = plate(eachindex(x)) do s
        other::Float64 = x[s] * names[s]
    end
    chosen = (sin, cos)[n](x[1])
    total = sum(named) + top + text + sum(r -> r.value, records) + sum(half) + chosen
end
# Views, a reshaped one and lists are no obstacle, and neither is what reads them. The
# last step is one, so that the steps are tried.
@kernel wgsl_viewing(x::Vector{Float64}) = begin
    a = view(x, 2:4)
    out::Vector{Float64} = a .* 2.0
    table = reshape(view(x, 1:4), 2, 2)
    sums::Vector{Float64} = vec(sum(table; dims = 1))
    twice = view(a, 1:2)
    both = twice[1] + maximum(a)
    parts::Vector{Vector{Float64}} = [x[1:k] for k in 1:3]
    lengths::Vector{Int} = [length(p) for p in parts]
    text = length(string(both))
end
@kernel wgsl_parted(x::Vector{Float64}) = begin
    part = (head = view(x, 1:2), n = 2)
    total::Float64 = sum(part.head) * part.n
end
# A step written with `@.` that reads what no shader takes.
@kernel wgsl_dotted(x::Vector{Float64}) = begin
    names = Dict(k => v for (k, v) in enumerate(x))
    out::Vector{Float64} = @. exp(x) + names[1]
end
@testset "wgsl_refusals: every refused step of a kernel" begin
    x = [0.3, 0.1, 0.2]
    refused = wgsl_refusals(wgsl_mixed, x, 2)
    # `named` gets the refused `names`, and is tried nevertheless.
    @test [r.step for r in refused] == ["text", "names", "named"]
    @test refused.steps > length(refused)
    @test occursin("Dict{Int64, Float64}", refused[2].message)
    @test occursin("its input `names`", refused[3].message)
    @test refused[3].line isa LineNumberNode && occursin("x[s] * names[s]", refused[3].source)
    @test !any(r -> occursin("could not be translated", r.message), refused)
    text = sprint(show, MIME"text/plain"(), refused)
    @test occursin("3 refused", text) && all(r -> occursin(r.message, text), refused)
    # Only the part that is asked for counts, and what prints is not listed.
    @test isempty(wgsl_refusals(wgsl_mixed, x, 2; want = (:records, :half, :top)))
    @test isempty(wgsl_refusals(wgsl_cells, x, [1, 2], [(low = 0.5, n = 2)]))
    @test_throws "the kernel takes 2 inputs" wgsl_refusals(wgsl_mixed, x)
    x = [0.3, 0.1, 0.2, 0.7]
    refused = wgsl_refusals(wgsl_viewing, x)
    @test [r.step for r in refused] == ["text"] && refused.steps >= 9
    # A list and a view print as steps, but a kernel cannot return them.
    refused = wgsl_refusals(wgsl_viewing, x; want = (:a, :parts, :text))
    @test Set(r.step for r in refused) == Set(["a", "parts", "text"])
    # What reads a result that cannot be returned is no obstacle.
    @test [r.step for r in wgsl_refusals(wgsl_parted, x; want = (:part, :total))] == ["part"]
    # A statement written with `@.` shows as dotted operators, not as the calls it is recorded as.
    dotted = only(r for r in wgsl_refusals(wgsl_dotted, x) if r.step == "out")
    @test occursin("exp.(x) .+ names[1]", dotted.source) && !occursin("(+)", dotted.source)
end

# Reductions along an axis whose running value is no number. `logsumexp` has a pair, the
# largest entry so far and a sum beside it, which the storage holds in two arrays.
using ReactiveKernels.LogExpFunctions: logsumexp
@traceable wgsl_less(U) = U .- logsumexp(U; dims = 1)
# Apply the PPL simplex transform to each column and return log probabilities.
@traceable function wgsl_log_simplexes(U)
    j = 1:size(U, 1)
    w = U ./ sqrt.(j .* (j .+ one(eltype(U))))
    z = vcat(zeros(1, size(U, 2)), .-(cumsum(w; dims = 1) .+ j .* w))
    z .- logsumexp(z; dims = 1)
end
@kernel wgsl_logsumexp(q::Float64, X::Matrix{Float64}) = begin
    columns::Vector{Float64} = vec(logsumexp(X .* q; dims = 1))
    rows::Vector{Float64} = vec(logsumexp(X .* q; dims = 2))
    both::Float64 = sum(logsumexp(X .* q; dims = (1, 2)))
    whole::Float64 = logsumexp(X .* q)
    given::Float64 = sum(logsumexp(X; dims = 1))
    part::Vector{Float64} = vec(logsumexp(view(X, 1:2, 2:3); dims = 1))
    turned::Vector{Float64} = vec(logsumexp(X'; dims = 1))
    less::Matrix{Float64} = wgsl_less(X)
    simplexes::Matrix{Float64} = wgsl_log_simplexes(X)
end
@kernel wgsl_logsumexp32(q::Vector{Float32}, X::Matrix{Float32}) = begin
    lp::Float32 = sum(logsumexp(X .* q[1]; dims = 1))
end
# Exercise the issparse check that SparseArrays adds to vcat in wgsl_log_simplexes.
import SparseArrays
@testset "wgsl_source: logsumexp along an axis" begin
    @test Base.get_extension(ReactiveKernelsWGSL, :ReactiveKernelsWGSLSparseArraysExt) !== nothing
    want = (:columns, :rows, :both, :whole, :given, :part, :turned, :less, :simplexes)
    X = [1.0 2.0 -3.0; 3.0 4.0 0.5]
    source = wgsl_source(wgsl_logsumexp, 0.3, X; want)
    kernel = prepare(wgsl_logsumexp; want)
    narrow = wgsl_source(wgsl_logsumexp32, Float32[0.3], Float32[1 2; 3 4])
    @test !occursin("f64", source.shader) && !occursin("f64", narrow.shader)
    if rk_wgsl_available(source)
        # Entries whose exponential overflows 32 bits, and entries far below the largest.
        given = [(0.3, X), (60.0, X), (1.0, [200.0 -200.0 0.0; 199.0 -500.0 0.0]), (-1.0, 2 .* X)]
        native = [kernel(q, m) for (q, m) in given]
        got = rk_wgsl_evaluate(source, (; q = first.(given), X = reduce(vcat, vec.(last.(given)))), length(given))
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            @test isapprox(got[string(name)], reduce(vcat, (vec(collect(Float64, v[k])) for v in native)); rtol = 2e-6)
        end
        got = rk_wgsl_evaluate(narrow, (; q = Float32[0.3], X = Float32[1, 3, 2, 4]), 1)
        @test all(iszero, got["failures"])
        @test isapprox(got["lp"], [prepare(wgsl_logsumexp32)(Float32[0.3], Float32[1 2; 3 4])]; rtol = 2e-6)
    end
end
# `mapreduce` and `reduce` along an axis, and functions that hand on keywords of several types.
wgsl_keywords(x; by = 1, shift = 0.0, pair = (0.0, 0.0)) = x * by + shift + pair[2]
wgsl_hands_on(x; kw...) = wgsl_keywords(x; kw...)
@kernel wgsl_reduced(X::Matrix{Float64}) = begin
    squares::Vector{Float64} = vec(mapreduce(abs2, +, X; dims = 1))
    tops::Vector{Float64} = vec(reduce(max, X; dims = 2, init = 0.75))
    above::Vector{Int} = vec(count(>(0.5), X; dims = 1))
    spans::Vector{Float64} = [high - low for (low, high) in vec(extrema(X; dims = 2))]
    moments::Vector{Float64} = [b - a^2 for (a, b) in vec(mapreduce(x -> (x, x^2), (p, r) -> (p[1] + r[1], p[2] + r[2]), X; dims = 1, init = (0.0, 0.0)))]
    # The order of the entries counts, and none takes two running values.
    noted::Vector{Float64} = [a + n for (a, n) in vec(reduce((p, x) -> (p[1] / 2 + x, p[2] + 1), X; dims = (1, 2), init = (0.25, 0)))]
    # Two axes with a number to start at, and without one.
    both::Vector{Float64} = [sum(X; dims = (1, 2))[1], maximum(X; dims = (2, 1), init = 3.5)[1], reduce(max, X; dims = (1, 2))[1]]
    handed::Float64 = wgsl_hands_on(X[1]; by = 2, shift = 0.5) + wgsl_hands_on(X[2]; by = 3, pair = (1.0, 2.0))
end
@testset "wgsl_source: mapreduce along an axis, and keywords handed on" begin
    want = (:squares, :tops, :above, :spans, :moments, :noted, :both, :handed)
    given = [[1.0 2.0 -3.0; 3.0 4.0 0.5], [0.1 0.2 0.3; -0.4 0.6 0.9]]
    source = wgsl_source(wgsl_reduced, given[1]; want)
    native = map(prepare(wgsl_reduced; want), given)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; X = reduce(vcat, vec.(given))), length(given))
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            @test isapprox(got[string(name)], reduce(vcat, (vec(collect(Float64, v[k])) for v in native)); rtol = 2e-6)
        end
    end
end
# Matrices of all items below and beside an item's own, in both orders. Each has a type of
# its own in a shader. `wgsl_join_below` and `wgsl_join_blocks` are functions that call Base's.
wgsl_join_below(a, b) = vcat(a, b)
wgsl_join_blocks(a, b) = [a b; b a]
@kernel wgsl_joined_matrices(u::Vector{Float64}, z::Matrix{Float64}, w::Matrix{Float64}) = begin
    m = exp.(reshape(u, 3, 2))
    below::Matrix{Float64} = vcat(z, m)
    above::Matrix{Float64} = vcat(m, z)
    before::Matrix{Float64} = hcat(w, m)
    after::Matrix{Float64} = hcat(m, w)
    blocks::Matrix{Float64} = [m w; z z[:, 1:2]; m m]
    typed::Matrix{Float64} = Float64[z; m; z .+ u[1]]
    running::Matrix{Float64} = cumsum(vcat(z[1:1, :], m); dims = 1) .* u[1:2]'
    turned::Matrix{Float64} = vcat(w', m', reshape(view(u, 1:6), 2, 3), transpose(u[1:3]))
    columns::Matrix{Float64} = hcat(w[:, 1], u[1:3], 1:3, m)
    halves::Matrix{Float64} = hcat(LowerTriangular(m' * m), UnitUpperTriangular(z), w'[:, 1:1])
    product::Float64 = hcat(1.0, w[1, :]', u[1:2]') * vcat(u[1], z[1, :], u[5:6])
    stacked::Matrix{Float64} = wgsl_join_below(z, m)
    called::Matrix{Float64} = wgsl_join_blocks(z, m[1:2, :])
    list::Vector{Float64} = vcat(w[:, 1], u, 0.5, 1:2)
end
@testset "wgsl_source: matrices of all items joined with an item's own" begin
    want = (:below, :above, :before, :after, :blocks, :typed, :running, :turned, :columns, :halves, :product, :stacked, :called, :list)
    z, w = [0.5 -1.0; 2.0 0.25], [1.5 0.5; -0.75 3.0; 0.0 1.25]
    given = [[0.1, 0.2, 0.3, -0.4, 0.5, 0.6], [1.0, -2.0, 0.5, 0.25, 0.0, 0.75]]
    native = [prepare(wgsl_joined_matrices; want)(u, z, w) for u in given]
    source = wgsl_source(wgsl_joined_matrices, given[1], z, w; want, shared = (:z, :w))
    pairs = wgsl_source(wgsl_joined_matrices, given[1], z, w; want, shared = (:z, :w), pairs = true)
    # Pairs hold more, and deliver 32 bits.
    for (s, rtol) in ((source, 2e-6), (pairs, 1.3e-7))
        rk_wgsl_available(s) || continue
        got = rk_wgsl_evaluate(s, (; u = reduce(vcat, given), z, w), length(given))
        @test all(iszero, got["failures"])
        for (k, name) in enumerate(want)
            @test isapprox(got[string(name)], reduce(vcat, (vec(collect(v[k])) for v in native)); rtol)
        end
    end
end
# The copies are written out for the arrays, not for their entries, and one shader serves all
# sizes. A size that does not fit fails its item alone.
@kernel wgsl_join_sizes(u::Vector{Float64}, z::Matrix{Float64}, n::Int) = begin
    out::Matrix{Float64} = vcat(z[:, 1:n], exp.(reshape(u, :, 2)))
end
# More than 32, which Julia no longer splats without a lookup while it runs.
@eval @kernel wgsl_many_joined(u::Vector{Float64}, z::Matrix{Float64}) = begin
    m = exp.(reshape(u, 2, 2))
    out::Matrix{Float64} = hcat($((isodd(k) ? :m : :z for k in 1:35)...))
end
@testset "wgsl_source: sizes and numbers of joined matrices" begin
    short, long = [0.5 -1.0], [0.5 -1.0; 2.0 0.25; 1.0 3.0]
    u = [0.1, 0.2, 0.3, -0.4]
    source = wgsl_source(wgsl_join_sizes, u, long, 2; want = :out, shared = (:z,))
    @test wgsl_source(wgsl_join_sizes, u, short, 2; want = :out, shared = (:z,)).shader == source.shader
    @test_throws "arrays of different sizes meet" wgsl_source(wgsl_join_sizes, u, long, 1; want = :out, shared = (:z,))
    if rk_wgsl_available(source)
        for z in (short, long)
            rows = size(z, 1) + 2
            got = rk_wgsl_evaluate(source, (; u = [u; 2u], z, n = [2, 2]), 2; sizes = "{ z: [$(rows - 2), 2], out: [$rows, 2] }")
            @test all(iszero, got["failures"])
            @test isapprox(got["out"], reduce(vcat, (vec(prepare(wgsl_join_sizes; want = :out)(v, z, 2)) for v in (u, 2u))); rtol = 2e-6)
        end
        got = rk_wgsl_evaluate(source, (; u = [u; u], z = long, n = [2, 1]), 2)
        @test iszero.(got["failures"]) == [true, false]
    end
    z = [1.0 2.0; 3.0 4.0]
    many = wgsl_source(wgsl_many_joined, u, z; want = :out, shared = (:z,))
    if rk_wgsl_available(many)
        got = rk_wgsl_evaluate(many, (; u, z), 1)
        @test all(iszero, got["failures"])
        @test isapprox(got["out"], vec(prepare(wgsl_many_joined; want = :out)(u, z)); rtol = 2e-6)
    end
end
