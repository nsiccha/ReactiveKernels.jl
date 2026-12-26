module Float32RandomDrawTests

# The counter-based draws of a `float_type = Float32` module (snag
# random-draws-flo-17013561): the native draws, computed on 32-bit words with
# JAX's 64-bit mode off. Each expected value comes from native Julia.

using ReactiveKernels, Test
using ReactiveKernels: JAXEmissionError, _random_index_candidate
isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

@kernel float32_draw(key::Int64, counter::Int64) = begin
    u = random_uniform(key, counter)
    z = random_normal(key, counter)
    b = random_bool(key, counter)
    folded = random_fold(key, counter)
end
@kernel float32_index(key::Int64, counter::Int64, n::Int64) = begin
    index = random_index(key, counter, n)
end
@kernel float32_broadcast(key::Int64, counters::Vector{Int64}) = begin
    z = random_normal.(key, counters)
end
# The fills under folded keys, sized by an input.
@kernel float32_fills(seed::Int64, start::Int64, x::Vector{Float64}, shape::Float64) = begin
    normals = random_normals(random_fold(seed, 1), start, length(x))
    uniforms = random_uniforms(random_fold(seed, 2), start, length(x))
    gammas = random_gammas(random_fold(seed, 3), start, length(x), shape)
end
# Folded keys through the program's structure: a scan's carry, a loop's
# carried record, a branch, a plate and a vector.
@traceable function float32_stream(key, x)
    rng = (; key, counter = 0)
    total = 0.0
    for i in eachindex(x)
        total += x[i] * random_uniform(rng.key, rng.counter)
        rng = (; key = random_fold(rng.key, i), counter = rng.counter + 1)
    end
    return total
end
@kernel float32_keys(seed::Int64, x::Vector{Float64}) = begin
    first_key = random_fold(seed, 7)
    walked = scan(1:length(x); init = first_key) do key, i
        (random_fold(key, i), random_uniform(key, 0))
    end
    streamed = float32_stream(first_key, x)
    chosen = x[1] > 0 ? random_fold(seed, 1) : random_fold(seed, 2)
    branched = random_uniform(chosen, 5)
    plated = plate(1:length(x)) do i
        x[i] * random_uniform(random_fold(first_key, i), 0)
    end
    keys = [random_fold(seed, i) for i in 1:length(x)]
    mapped = random_uniform.(keys, 3)
end
@kernel float32_reparameterized(mu::Float64, sigma::Float64, seed::Int64, x::Vector{Float64}) = begin
    draws = mu .+ sigma .* random_normals(random_fold(seed, 1), 0, length(x))
    total = sum(draws .* x)
end
# Keys through a kernel that draws nothing (snag a-float32-jax-mo-0b93b846), as
# a step between those that draw: a stream's record, a branch, a loop, a scan's
# carry, a plate and a vector.
const Float32Stream = @NamedTuple{key::Int64, counter::Int64}
@traceable function float32_kept(key, spare, n)
    kept, i = spare, 0
    while i < n
        kept = i > 1 ? key : kept
        i += 1
    end
    return kept
end
@kernel float32_handed_on(rng::Float32Stream, spare::Int64, keys::Vector{Int64}, x::Vector{Float64}) = begin
    key = rng.key
    rejoined = (; key = spare, counter = rng.counter + 1)
    chosen = x[1] > 0 ? key : spare
    kept = float32_kept(key, spare, length(x))
    walked = scan(1:length(x); init = key) do carried, i
        (carried, carried)
    end
    plated = plate(1:length(x)) do i
        x[i] > 0.9 ? key : spare
    end
    listed = keys
end
@kernel float32_untyped(key, counter) = begin
    u = random_uniform(key, counter)
end

const FLOAT32_DRAW_WANT = (:u, :z, :b, :folded)
const FLOAT32_KEYS_WANT = (:walked, :streamed, :branched, :plated, :mapped)
const FLOAT32_HANDED_WANT = (:key, :rejoined, :chosen, :kept, :walked, :plated, :listed)
float32_module(spec; kwargs...) = jax_source(spec; float_type = Float32, kwargs...)

@testset "a Float32 module draws without 64-bit mode" begin
    for (spec, want) in ((float32_draw, FLOAT32_DRAW_WANT), (float32_index, :index), (float32_broadcast, :z),
                         (float32_fills, (:normals, :uniforms, :gammas)), (float32_keys, FLOAT32_KEYS_WANT))
        text = string(float32_module(spec; want))
        @test occursin("threefry_2x32", text)
        @test !occursin("jax_enable_x64", text) && !occursin("float64", text)
    end
    # Integer inputs reach the draw as integers, declared by the port or by `types`.
    for T in (Int64, Int32)
        text = string(float32_module(float32_untyped; want = :u, types = (key = T, counter = T)))
        @test occursin("_rk_random_uniform(key, counter)", text)
    end
    # A key that is a float is still refused, by its own type.
    @test_throws "got Any[Float64, Int64]" float32_module(float32_untyped; want = :u,
        types = (key = Float64, counter = Int64))
    # Typed keys are part of a Float32 module only.
    @test !occursin("prng_key", string(jax_source(float32_draw; want = FLOAT32_DRAW_WANT)))
    # One that draws nothing takes them too.
    text = string(float32_module(float32_handed_on; want = FLOAT32_HANDED_WANT))
    @test !occursin("threefry", text) && occursin("prng_key", text)
end

# A 64-bit integer as its high and low words, for the driver.
float32_words(x::Integer) = (Int64((x % UInt64) >> 32), Int64((x % UInt64) & 0xffffffff))
float32_words(xs::AbstractVector) = [collect(first.(float32_words.(xs))) collect(last.(float32_words.(xs)))]
truncated(x::Float64) = Float32(x, RoundToZero)

# The counters of `key` with the smallest and the largest uniforms among the
# first two million, where a Float32 normal needs the digits of `1 - u`.
function float32_tail_counters(key)
    draws = [random_uniform(key, c) for c in 0:2_000_000]
    order = sortperm(draws)
    [order[1:20]; order[end-19:end]] .- 1
end

function float32_expected()
    as_key(x::UInt64) = reinterpret(Int64, x)
    wide = Int64[0, 1, -1, 42, typemin(Int64), typemax(Int64), as_key(0x13198a2e03707344)]
    counters = Int64[0, 1, -1, 2^32 - 1, 2^32, typemax(Int64), -123456789, as_key(0x243f6a8885a308d3)]
    tail_key = random_fold(3, 0)
    tails = float32_tail_counters(tail_key)
    keys = [repeat(wide; inner = length(counters)); fill(tail_key, length(tails) + 2000)]
    counts = [repeat(counters; outer = length(wide)); tails; 0:1999]
    sizes = Int64[1, 2, 3, 6, 100, 65537, 2^30 + 1, typemax(Int32)]
    # A word below `2^64 mod n` is skipped: none of the draws meets one, as
    # `n < 2^31` skips fewer than one word in 2^33.
    words = Int64[0, 1, 15, 16, 17, 2^20, 2^31, 2^32 - 1, 2^32, -1, typemin(Int64), tail_key]
    x = collect(range(0.5, 1.5; length = 200))
    structure = prepare(float32_keys; want = FLOAT32_KEYS_WANT)
    handed_on = prepare(float32_handed_on; want = FLOAT32_HANDED_WANT)
    handed(key, spare, x) = collect(Any, handed_on((; key, counter = 3), spare, [key, spare], x))
    fold = random_fold
    entries = [
        "KEYS" => float32_words(keys), "COUNTERS" => float32_words(counts),
        "UNIFORMS" => truncated.(random_uniform.(keys, counts)),
        "NORMALS" => random_normal.(keys, counts), "BOOLS" => random_bool.(keys, counts),
        "FOLDED" => float32_words(random_fold.(keys, counts)),
        "TAILS" => tails, "TAIL_NORMALS" => random_normal.(tail_key, tails),
        "SIZES" => sizes,
        "INDICES" => [random_index(tail_key, c, n) for n in sizes, c in 0:49],
        "WORDS" => float32_words(words),
        "CANDIDATES" => [_random_index_candidate(w, n) for n in sizes, w in words],
        "X" => x,
        "FILLED_NORMALS" => random_normals(fold(5, 1), -100, 200),
        "FILLED_UNIFORMS" => truncated.(random_uniforms(fold(5, 2), -100, 200)),
        "FILLED_GAMMAS" => [random_gammas(fold(5, 3), -100, 200, a) for a in (0.3, 1.0, 2.5, 1e4)],
        "TAIL_KEY" => collect(float32_words(tail_key)),
    ]
    text = "import numpy as np\n" *
        join((name * " = " * _rk_py(value) for (name, value) in entries), "\n")
    for (name, input) in (("POSITIVE", x), ("NEGATIVE", -x)), seed in (5, -42)
        values = structure(seed, input)
        text *= "\nSTRUCTURE_$(name)_$(seed < 0 ? "M" : "P") = " *
            _rk_py_input(Tuple(v isa AbstractVector ? collect(Float64, v) : v for v in values))
    end
    # The keys of each port: as `[high, low]` rows, and as the integers they are.
    keys_of(v) = v isa NamedTuple ? v.key : v
    rows(v) = v isa AbstractVector ? rows.(v) : collect(float32_words(v))
    spare, input = typemin(Int64) + 5, x[1:7:end]
    for (name, sign) in (("POSITIVE", 1), ("NEGATIVE", -1))
        text *= "\nHANDED_WORDS_$name = " * _rk_py(rows.(keys_of.(handed(tail_key, spare, sign * input)))) *
            "\nHANDED_INTEGERS_$name = " * _rk_py(keys_of.(handed(5, -42, sign * input)))
    end
    text * "\nHANDED_X = " * _rk_py(input) * "\nHANDED_SPARE = " * _rk_py(rows(spare)) * "\n"
end

rk_jax_available() && @testset "a Float32 module draws the native numbers" begin
    mktempdir() do dir
        for (name, source) in (
                "draw" => float32_module(float32_draw; want = FLOAT32_DRAW_WANT),
                "index" => float32_module(float32_index; want = :index),
                "broadcast" => float32_module(float32_broadcast; want = :z),
                "fills" => float32_module(float32_fills; want = (:normals, :uniforms, :gammas)),
                "keys" => float32_module(float32_keys; want = FLOAT32_KEYS_WANT),
                "handed_on" => float32_module(float32_handed_on; want = FLOAT32_HANDED_WANT),
                "reparameterized" => float32_module(float32_reparameterized; want = :total))
            write(joinpath(dir, "draws_$name.py"), string(source))
        end
        write(joinpath(dir, "expected.py"), float32_expected())
        driver = joinpath(@__DIR__, "jax_random_float32.py")
        # Alone, and beside a program that turned JAX's 64-bit mode on.
        runs = map(("off", "on")) do x64
            log = joinpath(dir, "x64_$x64.log")
            command = pipeline(ignorestatus(`$RK_JAX_PYTHON $driver $dir $x64`); stdout = log, stderr = log)
            (; x64, log, process = run(command; wait = false))
        end
        for (; x64, log, process) in runs
            wait(process)
            success(process) || println(stderr, "64-bit mode ", x64, ":\n", read(log, String))
            @test success(process)
        end
    end
end

end
