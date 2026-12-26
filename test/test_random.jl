module RandomDrawTests

# Counter-based random draws (`src/random.jl`; snag portable-cpp-rng-bcd9879c,
# user decision 1f5aydo; JS support snag planned-a-browse-624479bf):
# Threefry2x32-20 gives the same bits natively, in emitted C++ (both
# runtimes), in `jax_source`, and in `js_source`.

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl, SpecialFunctions, Statistics
import ReactiveKernelsJS
using ReactiveKernels: cpp_source, cpp_header, JAXEmissionError, JSEmissionError, js_source, js_run
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

# Random123's known-answer vectors for Threefry2x32 with 20 rounds
# (`tests/kat_vectors`: all-zero, all-one, and digits of pi), with the key's,
# counter's and output's two 32-bit words each packed high word first.
const KNOWN_ANSWERS = (
    (key = 0x0000000000000000, counter = 0x0000000000000000, bits = 0x6b20015999ba4efe),
    (key = 0xffffffffffffffff, counter = 0xffffffffffffffff, bits = 0x1cb996fcbb002be7),
    (key = 0x13198a2e03707344, counter = 0x243f6a8885a308d3, bits = 0xc4923a9c483df7a0),
)
as_key(x::UInt64) = reinterpret(Int64, x)

# Keys and counters that cross the sign bit and both 32-bit words.
const KEYS = Int64[0, 1, -1, 42, typemin(Int64), typemax(Int64), as_key(0x13198a2e03707344)]
const COUNTERS = Int64[0, 1, -1, 2^32 - 1, 2^32, typemax(Int64), -123456789]

# The normal quantile's two regions: AS 241's central rational function uses
# only products, sums and one division; its tails also call `log` and `sqrt`.
central(u) = abs(u - 0.5) <= 0.425

@kernel random_fold_kernel(key::Int64, data::Int64) = begin
    folded = random_fold(key, data)
end

@kernel random_draw_kernel(key::Int64, counter::Int64) = begin
    u = random_uniform(key, counter)
    z = random_normal(key, counter)
    b = random_bool(key, counter)
end

@kernel index_draw(key::Int64, counter::Int64, n::Int64) = begin
    index = random_index(key, counter, n)
end
@kernel index_draws(key::Int64, n::Int64, count::Int64) = begin
    indices = [random_index(key, i, n) for i in 1:count]
end
@kernel index_tape(key::Int64, n::Int64, counters::Vector{Int64}) = begin
    indices = [random_index(key, i, n) for i in counters]
end
@kernel index_reads(key::Int64, x::Vector{Float64}, count::Int64) = begin
    indices = [random_index(key, i, length(x)) for i in 1:count]
    values = x[indices]
    first_draw = x[random_index(key, 1, length(x))]
end

# Just above 2^64 / 3, nearly a third of all words need a retry.
const RETRY_N = Int64((UInt128(1) << 64) ÷ 3 + 1)
const INDEX_SIZES = (1, 2, 3, 10, 2^32, 2^53 + 1, RETRY_N, typemax(Int64))
const BAD_SIZES = (0, -1, typemin(Int64))

function documented_index(key, counter, n)
    stream = random_fold(key, counter)
    threshold = (UInt128(1) << 64) % n
    for j in 0:Int64(threshold)
        word = reinterpret(UInt64, random_fold(stream, j))
        word >= threshold && return Int64(word % n + 1), j
    end
    error("no accepted word")
end

@testset "Uniform one-based indices" begin
    # Exhaust the actual reduction at reduced word width. Bucket zero
    # counts rejections, and all other buckets must have the same size.
    for n in 1:255
        counts = zeros(Int, n + 1)
        for w in 0:255
            i = ReactiveKernels._random_index_reduce(UInt8(w), UInt8(n))
            counts[1 + Int(i)] += 1
        end
        @test counts == [256 % n; fill(256 ÷ n, n)]
    end
    scalar = prepare(index_draw; want = :index)
    draws = prepare(index_draws; want = :indices)
    tape = prepare(index_tape; want = :indices)
    for n in INDEX_SIZES
        for k in KEYS, c in [COUNTERS; typemin(Int64)]
            expected, _ = documented_index(k, c, n)
            @test 1 <= expected <= n
            @test scalar(k, c, n) === expected
        end
        expected = [first(documented_index(-4, i, n)) for i in 1:64]
        @test draws(-4, n, 64) == expected
        @test draws(-4, n, 7) == expected[1:7]
        @test [tape(-4, n, collect(1:7)); tape(-4, n, collect(8:64))] == expected
        @test draws(-4, n, 64) == expected
    end
    @test maximum(last(documented_index(-4, i, RETRY_N)) for i in 1:64) >= 2
    @test (@inferred random_index(7, -1, RETRY_N)) isa Int64
    for n in BAD_SIZES
        @test_throws DomainError scalar(0, 1, n)
        @test_throws DomainError draws(0, n, 1)
        @test isempty(draws(0, n, 0))
    end
end

# Unsigned keys and counters read as their bits, natively and in C++.
@kernel random_unsigned_kernel(key::UInt64, counter::UInt32) = begin
    folded = random_fold(key, counter)
    u = random_uniform(key, counter)
end
const UNSIGNED_KEYS = UInt64[0, 1, 0x9e3779b97f4a7c15, typemax(UInt64)]
const UNSIGNED_COUNTERS = UInt32[0, 7, 0x80000000, typemax(UInt32)]

# Four variate tapes from one seed, a range of transitions [start, start + count):
# each tape folds its own label into the seed.
@kernel random_tapes(seed::Int64, start::Int64, count::Int64) = begin
    normals_a = random_normals(random_fold(seed, 1), start, count)
    uniforms_a = random_uniforms(random_fold(seed, 2), start, count)
    uniforms_b = random_uniforms(random_fold(seed, 3), start, count)
    normals_b = random_normals(random_fold(seed, 4), start, count)
end

# The same fills with a length JAX knows when it traces: an input's length.
@kernel random_shaped_tapes(seed::Int64, start::Int64, x::Vector{Float64}) = begin
    normals = random_normals(random_fold(seed, 1), start, length(x))
    uniforms = random_uniforms(random_fold(seed, 2), start, length(x))
end

# Gamma draws (snag drawing-a-gamma-ccdff33f): one draw, a fill counted by a
# runtime integer, and a fill whose length JAX knows when it traces.
@kernel random_gamma_kernel(key::Int64, counter::Int64, shape::Float64) = begin
    g = random_gamma(key, counter, shape)
end
@kernel random_gamma_count(seed::Int64, start::Int64, count::Int64, shape::Float64) = begin
    gammas = random_gammas(random_fold(seed, 6), start, count, shape)
end
@kernel random_gamma_tape(seed::Int64, start::Int64, shape::Float64, x::Vector{Float64}) = begin
    gammas = random_gammas(random_fold(seed, 6), start, length(x), shape)
end
const GAMMA_SHAPES = (0.05, 0.5, 1.0, 2.5, 30.0, 1e4)

# Fills inside a plate over ragged rows: each cell's length is data.
@kernel random_ragged_tapes(seed::Int64, rows::Vector{Vector{Float64}}) = begin
    totals = plate(rows, eachindex(rows)) do row, i
        z = random_normals(random_fold(seed, i), 3, length(row))
        u = random_uniforms(random_fold(seed, -i), 3, length(row))
        sum(row .* z) + sum(u)
    end
end

# The documented schedule written out: attempt j reads its normal at counter
# 2j and its uniform at 2j + 1 of `random_fold(key, counter)`, and a shape
# below 1 multiplies Gamma(shape + 1) by the uniform at counter -1 raised to
# 1 / shape.
function documented_gamma(key, counter, shape)
    stream = random_fold(key, counter)
    a = shape < 1 ? shape + 1 : shape
    d = a - 1 / 3
    c = 1 / sqrt(9 * d)
    j = 0
    while true
        z = random_normal(stream, 2j)
        v = 1 + c * z
        if v > 0
            v = v * v * v
            u = random_uniform(stream, 2j + 1)
            zz = z * z
            if u < 1 - 0.0331 * (zz * zz) || log(u) < 0.5 * zz + d * (1 - v + log(v))
                g = d * v
                return shape < 1 ? g * exp(log(random_uniform(stream, -1)) / shape) : g
            end
        end
        j += 1
    end
end

@testset "Threefry2x32-20 known answers and the uniform's bits" begin
    for kat in KNOWN_ANSWERS
        @test random_fold(as_key(kat.key), as_key(kat.counter)) == as_key(kat.bits)
        @test random_uniform(as_key(kat.key), as_key(kat.counter)) ==
            (Float64(kat.bits >> 12) + 0.5) * 0x1p-52
        @test random_bool(as_key(kat.key), as_key(kat.counter)) == (kat.bits >> 63 == 1)
    end
    # Unsigned integers are read modulo 2^64, as their Int64 bit patterns are.
    @test random_fold(0x13198a2e03707344, 0x243f6a8885a308d3) == as_key(0xc4923a9c483df7a0)
    @test random_uniform(Int32(-1), 3) == random_uniform(-1, 3)
    # The extreme blocks give the extreme uniforms, exactly and inside (0, 1).
    unit = ReactiveKernels._random_unit
    @test unit(0x0000000000000000) == 0x1p-53
    @test unit(0xffffffffffffffff) == 1 - 0x1p-53
    @test unit(0xffffffffffffffff) < 1.0
    @test unit(0x7fffffffffffffff) < 0.5 <= unit(0x8000000000000000)
end

@testset "Normal quantile, Bool and vector fills" begin
    # The quantile reads a uniform by its nearer end of (0, 1), as
    # `_random_signed_uniform` returns it.
    quantile(u) = ReactiveKernels._random_normal_quantile(u < 0.5 ? u : u - 1.0)
    # SpecialFunctions' inverse complementary error function as the reference,
    # across both regions, their boundary (0.075, 0.925) and the extreme draws.
    reference(p) = -sqrt(2.0) * erfcinv(2.0 * p)
    for p in (0x1p-53, 0x1p-52, 1e-12, 1e-6, 0.01, 0.075, 0.0751, 0.3, 0.5,
              0.5 + 0x1p-53, 0.7, 0.925, 0.99, 1 - 1e-6, 1 - 0x1p-52, 1 - 0x1p-53)
        @test quantile(p) ≈ reference(p) rtol = 1e-14 atol = 1e-15
    end
    @test quantile(0.5) == 0.0
    @test quantile(0x1p-53) < -8.2 && quantile(1 - 0x1p-53) > 8.2

    key = random_fold(20261205, 0)
    u = [random_uniform(key, c) for c in 0:99_999]
    z = [random_normal(key, c) for c in 0:99_999]
    b = [random_bool(key, c) for c in 0:99_999]
    @test z == quantile.(u)
    @test b == (u .>= 0.5)
    @test all(x -> 0 < x < 1, u)
    # Fixed draws: these bounds are about five standard errors (and the
    # Kolmogorov-Smirnov bound the 0.1% critical value), so they hold for any
    # generator without a gross defect and never fail by chance here.
    n = length(u)
    @test abs(mean(u) - 0.5) < 5 * sqrt(1 / 12 / n)
    @test abs(mean(z)) < 5 / sqrt(n)
    @test abs(var(z) - 1) < 5 * sqrt(2 / n)
    @test abs(mean(b) - 0.5) < 5 * 0.5 / sqrt(n)
    @test abs(cor(z[1:end-1], z[2:end])) < 5 / sqrt(n)
    sorted = sort(u)
    ks = maximum(max.((1:n) ./ n .- sorted, sorted .- (0:n-1) ./ n))
    @test ks < 1.95 / sqrt(n)
    # Different keys are independent streams.
    other = [random_normal(random_fold(20261205, 1), c) for c in 0:99_999]
    @test abs(cor(z, other)) < 5 / sqrt(n)

    @test random_uniforms(key, 5, 4) == [random_uniform(key, c) for c in 5:8]
    @test random_normals(key, -2, 5) == [random_normal(key, c) for c in -2:2]
    @test random_normals(key, 0, 0) == Float64[]
    for fill in (random_uniforms, random_normals, (k, c, n) -> random_gammas(k, c, n, 2.5))
        @test_throws ArgumentError fill(key, 0, -1)
        @test (@inferred fill(key, 0, 3)) isa Vector{Float64}
    end

    tapes = prepare(random_tapes; want = :normals_b)
    @test tapes(7, 100, 3) == random_normals(random_fold(7, 4), 100, 3)
    draw = prepare(random_draw_kernel; want = :z)
    @test draw(-1, 5) == random_normal(-1, 5)
end

@testset "Gamma draws" begin
    key = random_fold(20261218, 0)
    n = 20_000
    for shape in GAMMA_SHAPES
        g = [random_gamma(key, c, shape) for c in 0:n-1]
        @test g == [documented_gamma(key, c, shape) for c in 0:n-1]
        @test all(x -> 0 < x < Inf, g)
        # Fixed draws against Gamma(shape, 1): the mean within five standard
        # errors and the Kolmogorov-Smirnov distance below its 0.1% critical
        # value, as for the normals above.
        @test abs(mean(g) - shape) < 5 * sqrt(shape / n)
        cdf = [first(gamma_inc(shape, x)) for x in sort(g)]
        @test maximum(max.((1:n) ./ n .- cdf, cdf .- (0:n-1) ./ n)) < 1.95 / sqrt(n)
    end
    g = [random_gamma(key, c, 2.5) for c in 0:n-1]
    @test abs(cor(g[1:end-1], g[2:end])) < 5 / sqrt(n)
    other = [random_gamma(random_fold(20261218, 1), c, 2.5) for c in 0:n-1]
    @test abs(cor(g, other)) < 5 / sqrt(n)

    @test random_gammas(key, 7, 5, 2.5) == [random_gamma(key, c, 2.5) for c in 7:11]
    @test random_gammas(key, -2, 3, 0.3) == [random_gamma(key, c, 0.3) for c in -2:0]
    @test random_gammas(key, 0, 0, 2.5) == Float64[]
    # An integer shape is its float; a NaN shape gives NaN without drawing.
    @test random_gamma(key, 3, 2) == random_gamma(key, 3, 2.0)
    @test isnan(random_gamma(key, 3, NaN))
    for shape in (0.0, -1.0, Inf, -Inf)
        @test_throws DomainError random_gamma(key, 3, shape)
    end
    draw = prepare(random_gamma_kernel; want = :g)
    @test draw(-1, 5, 0.7) == random_gamma(-1, 5, 0.7)
    tape = prepare(random_gamma_count; want = :gammas)
    @test tape(3, 10, 4, 1.5) == random_gammas(random_fold(3, 6), 10, 4, 1.5)
end

# Compile emitted entries with the host's C++17 compiler; `flags` adds flags.
# GCC and Clang fuse multiply-adds by default in C++ on targets that have them
# (arm64, x86-64 with FMA enabled), which changes the normals' last bits;
# `-ffp-contract=off` is the documented condition for bit-for-bit normals.
function compile_cpp(f, sources, flags)
    compiler = Sys.which("c++")
    compiler === nothing && return @test_skip "a C++17 compiler is needed to check emitted draws"
    mktempdir() do dir
        file, library = joinpath(dir, "random.cpp"), joinpath(dir, "random." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O2 -ffp-contract=off -fPIC -shared $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(handle)
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "C++ one-based indices" begin
    for runtime in (:exceptions, :portable)
        portable = runtime === :portable
        sources = [cpp_source(index_draw; want = :index, name = :draw_index, runtime),
                   cpp_source(index_draws; want = :indices, name = :draw_indices, runtime)]
        # One loop over the positions, however many there are, with one draw in it.
        @test occursin("for (int64_t rk_comprehension_position = 1; rk_comprehension_position <= rk_comprehension_length; ", sources[2])
        @test occursin("while (", sources[2])
        @test count("rk_cpp::random_index_candidate(", sources[2]) == 1
        compile_cpp(sources, portable ? ["-fno-exceptions"] : String[]) do handle
            scalar = Libdl.dlsym(handle, :draw_index)
            tape = Libdl.dlsym(handle, :draw_indices)
            function call(k, c, n)
                portable || return (0, ccall(scalar, Int64, (Int64, Int64, Int64), k, c, n))
                out = Ref(Int64(-1))
                status = ccall(scalar, Cint, (Int64, Int64, Int64, Ref{Int64}), k, c, n, out)
                status, out[]
            end
            for n in INDEX_SIZES
                @test all(call(k, c, n) == (0, random_index(k, c, n)) for k in KEYS, c in COUNTERS)
                for len in (0, 7, 64)
                    out = zeros(Int64, len)
                    if portable
                        written = Ref(Int64(-1))
                        @test ccall(tape, Cint, (Int64, Int64, Int64, Ptr{Int64}, Int64, Ref{Int64}),
                                    -4, n, len, out, len, written) == 0
                        @test written[] == len
                    else
                        @test ccall(tape, Int64, (Int64, Int64, Int64, Ptr{Int64}, Int64),
                                    -4, n, len, out, len) == len
                    end
                    @test out == [random_index(-4, i, n) for i in 1:len]
                end
            end
            if portable
                @test all(call(0, 1, n) == (4, -1) for n in BAD_SIZES)
            end
        end
    end
end

# A normal from emitted code: bit for bit where the quantile uses only
# arithmetic, within rounding where it calls the math library's log and sqrt.
function same_normal(emitted, key, counter)
    expected = random_normal(key, counter)
    central(random_uniform(key, counter)) ? emitted == expected : isapprox(emitted, expected; rtol = 1e-14)
end

@testset "Emitted C++ draws the native numbers" begin
    entries(runtime) = [
        cpp_source(random_fold_kernel; want = :folded, name = Symbol(:fold_, runtime), runtime),
        cpp_source(random_draw_kernel; want = :u, name = Symbol(:uniform_, runtime), runtime),
        cpp_source(random_draw_kernel; want = :z, name = Symbol(:normal_, runtime), runtime),
        cpp_source(random_draw_kernel; want = :b, name = Symbol(:bool_, runtime), runtime),
        cpp_source(random_tapes; want = :normals_a, name = Symbol(:tape_, runtime), runtime),
        cpp_source(random_unsigned_kernel; want = :folded, name = Symbol(:ufold_, runtime), runtime),
        cpp_source(random_unsigned_kernel; want = :u, name = Symbol(:uuniform_, runtime), runtime),
    ]
    default, portable = entries(:exceptions), entries(:portable)
    # The Threefry block is emitted once per translation unit, with Random123's notice.
    @test all(s -> occursin("RK_CPP_THIRD_PARTY_NOTICE", s) && occursin("D. E. Shaw Research", s), default)
    # The tape entry calls both primitives; the block is defined once.
    @test count("inline void threefry2x32_20", default[5]) == 1
    tail_counters = Int64[]
    let key = random_fold(3, 0)
        for c in 0:10_000
            central(random_uniform(key, c)) || push!(tail_counters, c)
            length(tail_counters) == 20 && break
        end
    end

    compile_cpp(default, String[]) do handle
        fold = Libdl.dlsym(handle, :fold_exceptions)
        uniform = Libdl.dlsym(handle, :uniform_exceptions)
        normal = Libdl.dlsym(handle, :normal_exceptions)
        bool = Libdl.dlsym(handle, :bool_exceptions)
        tape = Libdl.dlsym(handle, :tape_exceptions)
        for kat in KNOWN_ANSWERS
            @test ccall(fold, Int64, (Int64, Int64), as_key(kat.key), as_key(kat.counter)) == as_key(kat.bits)
        end
        for key in KEYS, counter in COUNTERS
            @test ccall(fold, Int64, (Int64, Int64), key, counter) == random_fold(key, counter)
            @test ccall(uniform, Cdouble, (Int64, Int64), key, counter) == random_uniform(key, counter)
            @test same_normal(ccall(normal, Cdouble, (Int64, Int64), key, counter), key, counter)
            @test ccall(bool, Bool, (Int64, Int64), key, counter) == random_bool(key, counter)
        end
        key = random_fold(3, 0)
        for counter in [0:200; tail_counters]
            @test same_normal(ccall(normal, Cdouble, (Int64, Int64), key, counter), key, counter)
        end
        for (seed, start, n) in ((7, 100, 0), (7, 100, 1), (-5, typemax(Int64) - 40, 40))
            values = fill(NaN, n)
            @test ccall(tape, Int64, (Int64, Int64, Int64, Ptr{Cdouble}, Int64), seed, start, n, values, n) == n
            @test all(same_normal(values[i], random_fold(seed, 1), start + i - 1) for i in 1:n)
        end
        ufold = Libdl.dlsym(handle, :ufold_exceptions)
        uuniform = Libdl.dlsym(handle, :uuniform_exceptions)
        for key in UNSIGNED_KEYS, counter in UNSIGNED_COUNTERS
            @test ccall(ufold, Int64, (UInt64, UInt32), key, counter) == random_fold(key, counter)
            @test ccall(uuniform, Cdouble, (UInt64, UInt32), key, counter) == random_uniform(key, counter)
        end
    end

    @test all(s -> !occursin("throw ", s), portable)
    compile_cpp(portable, ["-fno-exceptions"]) do handle
        fold = Libdl.dlsym(handle, :fold_portable)
        uniform = Libdl.dlsym(handle, :uniform_portable)
        tape = Libdl.dlsym(handle, :tape_portable)
        folded, u = Ref(Int64(0)), Ref(NaN)
        for key in KEYS, counter in COUNTERS
            @test ccall(fold, Cint, (Int64, Int64, Ref{Int64}), key, counter, folded) == 0
            @test folded[] == random_fold(key, counter)
            @test ccall(uniform, Cint, (Int64, Int64, Ref{Cdouble}), key, counter, u) == 0
            @test u[] == random_uniform(key, counter)
        end
        values, written = fill(NaN, 64), Ref(Int64(-1))
        @test ccall(tape, Cint, (Int64, Int64, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
            11, 0, 64, values, 64, written) == 0
        @test written[] == 64
        @test all(same_normal(values[i], random_fold(11, 1), i - 1) for i in 1:64)
        # A negative count is an authored ArgumentError, status 1 (docs/src/cpp.md).
        written[] = -1
        @test ccall(tape, Cint, (Int64, Int64, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
            11, 0, -1, values, 64, written) == 1
        @test written[] == -1
        ufold = Libdl.dlsym(handle, :ufold_portable)
        uuniform = Libdl.dlsym(handle, :uuniform_portable)
        for key in UNSIGNED_KEYS, counter in UNSIGNED_COUNTERS
            @test ccall(ufold, Cint, (UInt64, UInt32, Ref{Int64}), key, counter, folded) == 0
            @test folded[] == random_fold(key, counter)
            @test ccall(uuniform, Cint, (UInt64, UInt32, Ref{Cdouble}), key, counter, u) == 0
            @test u[] == random_uniform(key, counter)
        end
    end

    # All four tapes from one call, through the portable aggregate records.
    multi = cpp_source(random_tapes; want = (:normals_a, :uniforms_a, :uniforms_b, :normals_b),
                       name = :random_tapes_entry, runtime = :portable)
    header = cpp_header(multi)
    @test occursin("random_tapes_entry_inputs", header) && occursin("rk_normals_b", header)
    compile_cpp([multi], ["-fno-exceptions"]) do handle
        entry = Libdl.dlsym(handle, :random_tapes_entry)
        n = 50
        buffers = [fill(NaN, n) for _ in 1:4]
        inputs = Ref((Int64(99), Int64(1000), Int64(n)))
        outputs = Ref(Tuple(Iterators.flatten(((pointer(b), Int64(n), Int64(-1)) for b in buffers))))
        GC.@preserve buffers begin
            @test ccall(entry, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), inputs, outputs) == 0
        end
        @test all(i -> outputs[][3i] == n, 1:4)
        @test buffers[2] == random_uniforms(random_fold(99, 2), 1000, n)
        @test buffers[3] == random_uniforms(random_fold(99, 3), 1000, n)
        for (tape, label) in ((buffers[1], 1), (buffers[4], 4))
            @test all(same_normal(tape[i], random_fold(99, label), 1000 + i - 1) for i in 1:n)
        end
    end
end

# A gamma draw from emitted code: its value uses the math library's `log`
# and `exp` only through a tail normal or a shape below 1, so it agrees with
# native Julia to rounding.
same_gamma(emitted, expected) = emitted == expected || isapprox(emitted, expected; rtol = 1e-14)

@testset "Emitted C++ gamma draws" begin
    for runtime in (:exceptions, :portable)
        portable = runtime === :portable
        sources = [cpp_source(random_gamma_kernel; want = :g, name = Symbol(:gamma_, runtime), runtime),
                   cpp_source(random_gamma_count; want = :gammas, name = Symbol(:gammas_, runtime), runtime)]
        portable && @test all(s -> !occursin("throw ", s), sources)
        compile_cpp(sources, portable ? ["-fno-exceptions"] : String[]) do handle
            scalar = Libdl.dlsym(handle, Symbol(:gamma_, runtime))
            tape = Libdl.dlsym(handle, Symbol(:gammas_, runtime))
            function call(key, counter, shape)
                portable || return Cint(0), ccall(scalar, Cdouble, (Int64, Int64, Cdouble), key, counter, shape)
                out = Ref(-7.0)
                ccall(scalar, Cint, (Int64, Int64, Cdouble, Ref{Cdouble}), key, counter, shape, out), out[]
            end
            for shape in GAMMA_SHAPES
                results = [(call(key, counter, shape), random_gamma(key, counter, shape))
                           for key in KEYS, counter in 0:49]
                @test all(results) do ((status, value), expected)
                    status == 0 && same_gamma(value, expected)
                end
            end
            status, value = call(1, 2, NaN)
            @test status == 0 && isnan(value)
            if portable
                # A shape that is not positive, or is infinite, is a math
                # domain error (status 4); the output is left.
                for shape in (0.0, -1.0, Inf)
                    @test call(1, 2, shape) == (4, -7.0)
                end
            end
            n = 64
            values = fill(NaN, n)
            if portable
                written = Ref(Int64(-1))
                @test ccall(tape, Cint, (Int64, Int64, Int64, Cdouble, Ptr{Cdouble}, Int64, Ref{Int64}),
                            11, -3, n, 0.3, values, n, written) == 0
                @test written[] == n
            else
                @test ccall(tape, Int64, (Int64, Int64, Int64, Cdouble, Ptr{Cdouble}, Int64),
                            11, -3, n, 0.3, values, n) == n
            end
            @test all(same_gamma.(values, random_gammas(random_fold(11, 6), -3, n, 0.3)))
        end
    end
end

# XLA contracts a multiply and an add into one fused multiply-add where the
# processor has one, so a `jax_source` normal agrees with native Julia to
# rounding, not bit for bit, even where AS 241 uses only arithmetic.
close_normal(emitted, key, counter) = isapprox(emitted, random_normal(key, counter); rtol = 1e-14, atol = 1e-15)

@testset "jax_source draws the native numbers" begin
    fold_src = jax_source(random_fold_kernel; have = (:key, :data), want = :folded)
    @test occursin("threefry_2x32", string(fold_src))
    # A JAX array's length is static: a fill counted by a runtime integer has none.
    @test_throws JAXEmissionError jax_source(random_tapes; have = (:seed, :start, :count), want = :normals_a)
    @test_throws JAXEmissionError jax_source(random_gamma_count; have = (:seed, :start, :count, :shape),
                                             want = :gammas)
    rk_jax_available() || @test_skip "RK_JAX_PYTHON names no Python with jax"
end

# Generic sequential forward simulation (scan inside plate): each step draws
# a Bernoulli event and a 3-level ordinal value from keyed uniforms, feeding
# the streak back into the next step's probability.
@kernel seq_ensemble(seed::Int64, n_paths::Int64, n_steps::Int64, base_p::Float64) = begin
    paths = plate(1:n_paths) do path_idx
        path_key = random_fold(seed, path_idx)
        scan(1:n_steps; init = 0) do streak, step_idx
            step_key = random_fold(path_key, step_idx)
            p = min(0.95, base_p + 0.05 * streak)
            event = random_uniform(step_key, 0) < p
            u_ord = random_uniform(step_key, 1)
            level = event ? (u_ord < 0.5 ? 1 : (u_ord < 0.85 ? 2 : 3)) : 0
            next_streak = event ? streak + 1 : 0
            (next_streak, level)
        end
    end
end

@kernel plain_js_kernel(x::Float64) = begin
    y = x + 1.0
end
@kernel random_gamma_int_shape(key::Int64, counter::Int64, shape::Int64) = begin
    g = random_gamma(key, counter, shape)
end

@kernel random_js_extras(seed::Int64, n::Int64) = begin
    # Chained folds, literal keys, static Int32/UInt32/UInt64 literals,
    # comparisons, Float64 conversion, and broadcast over folded keys.
    k1 = random_fold(seed, 1)
    k2 = random_fold(k1, 2)
    u_chain = random_uniform(k2, 0)
    u_lit = random_uniform(random_fold(2026, 1), Int32(-1))
    u_u32 = random_uniform(k1, UInt32(7))
    u_u64 = random_uniform(0x13198a2e03707344, 0x243f6a8885a308d3)
    same_k = k1 == random_fold(seed, 1)
    zero_k = k1 == 0
    kf = Float64(k1)
    ks = random_fold.(seed, 1:n)
    us = random_uniform.(ks, 0)
end

@kernel random_js_bad_arith(seed::Int64) = begin
    x = random_fold(seed, 1) + 1
end
@kernel random_js_bad_len(seed::Int64) = begin
    v = zeros(random_fold(seed, 1))
end
@kernel random_js_folded_idx(seed::Int64, v::Vector{Float64}) = begin
    x = v[random_fold(seed, 1)]
end
@kernel random_js_bad_bc(seed::Int64, n::Int64) = begin
    ys = random_fold.(seed, 1:n) .+ 1
end
@kernel random_js_bad_type(x::Float64) = begin
    u = random_uniform(x, 0)
end
@kernel random_js_bad_scan(seed::Int64, n::Int64) = begin
    out = scan(1:n; init = seed) do carry, i
        bad = carry + 1
        (random_fold(carry, i), bad)
    end
end

js_arg(x::Int64) = -(Int64(1) << 53) <= x <= (Int64(1) << 53) ? x : BigInt(x)

@testset "js_source draws the native numbers" begin
    fold_src = js_source(random_fold_kernel; have = (:key, :data), want = :folded, name = :fold)
    draw_src = js_source(random_draw_kernel; have = (:key, :counter), want = (:u, :z, :b), name = :draw)
    tapes_src = js_source(random_tapes; have = (:seed, :start, :count),
                          want = (:normals_a, :uniforms_a, :uniforms_b, :normals_b), name = :tapes)
    gamma_src = js_source(random_gamma_kernel; have = (:key, :counter, :shape), want = :g, name = :gamma)
    gammas_src = js_source(random_gamma_count; have = (:seed, :start, :count, :shape), want = :gammas, name = :gammas)

    # Random123's BSD notice is emitted once per module that draws, never in modules without draws.
    for s in (fold_src, draw_src, tapes_src, gamma_src, gammas_src)
        @test occursin("RK_JS_THIRD_PARTY_NOTICE", s) && occursin("D. E. Shaw Research", s)
        @test count("function _rk_threefry2x32", s) == 1
    end
    plain_src = js_source(plain_js_kernel; have = (:x,), want = :y)
    @test !occursin("RK_JS_THIRD_PARTY_NOTICE", plain_src) && !occursin("_rk_threefry2x32", plain_src)

    # Number-only operations on BigInt keys and unsupported argument types raise JSEmissionError.
    @test_throws JSEmissionError js_source(random_js_bad_arith; have = (:seed,), want = :x)
    @test_throws JSEmissionError js_source(random_js_bad_len; have = (:seed,), want = :v)
    @test_throws JSEmissionError js_source(random_js_bad_bc; have = (:seed, :n), want = :ys)
    @test_throws JSEmissionError js_source(random_js_bad_type; have = (:x,), want = :u)
    @test_throws JSEmissionError js_source(random_js_bad_scan; have = (:seed, :n), want = :out)

    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
    else
        scalar = js_source(index_draw; want = :index, name = :draw_index)
        draws = js_source(index_draws; want = :indices, name = :draw_indices)
        reads = js_source(index_reads; want = (:values, :first_draw), name = :read_indices)
        @test count("function _rk_random_index(", draws) == 1
        @test occursin(r"for \(let i = 0;[^{}]+\{\s+const \w+ = _rk_random_index\(", draws)
        cases = [(js_arg(k), js_arg(c), js_arg(n)) for n in INDEX_SIZES for k in KEYS for c in COUNTERS]
        results = js_run(scalar, :draw_index, cases)
        @test length(results) == length(cases)
        @test all(o.error === nothing && o.value === random_index(Int64.(a)...) for (o, a) in zip(results, cases))
        for n in BAD_SIZES
            o = only(js_run(scalar, :draw_index, [(1, 0, js_arg(n))]))
            @test o.julia_error && o.error == "DomainError"
        end
        for n in (3, RETRY_N), len in (0, 7, 64)
            o = only(js_run(draws, :draw_indices, [(-4, js_arg(n), len)]))
            @test o.error === nothing && o.value == [random_index(-4, i, n) for i in 1:len]
        end
        @test only(js_run(draws, :draw_indices, [(7, 0, 0)])).value == Int64[]
        x = [4.5, 1.2, -3.0]
        selected = only(js_run(reads, :read_indices, [(7, x, 12)]))
        expected_reads = prepare(index_reads; want = (:values, :first_draw))(7, x, 12)
        @test selected.error === nothing && selected.value == expected_reads
        # A BigInt index is checked at full width before any conversion.
        folded = js_source(random_js_folded_idx; want = :x, name = :folded_read)
        @test only(js_run(folded, :folded_read, [(1, x)])).error == "BoundsError"

        # Random123 known-answer vectors (including the 64-bit digits-of-pi vector via BigInt).
        kat_cases = [(js_arg(as_key(kat.key)), js_arg(as_key(kat.counter))) for kat in KNOWN_ANSWERS]
        for (kat, fo, dr) in zip(KNOWN_ANSWERS, js_run(fold_src, :fold, kat_cases), js_run(draw_src, :draw, kat_cases))
            @test fo.error === nothing && fo.value === as_key(kat.bits)
            @test dr.error === nothing
            u, z, b = dr.value
            @test u === random_uniform(as_key(kat.key), as_key(kat.counter))
            @test same_normal(z, as_key(kat.key), as_key(kat.counter))
            @test b === random_bool(as_key(kat.key), as_key(kat.counter))
        end

        # Full KEYS × COUNTERS grid (crossing sign bit, 2^32, typemin/typemax).
        grid = [(key, counter) for key in KEYS for counter in COUNTERS]
        grid_cases = [(js_arg(k), js_arg(c)) for (k, c) in grid]
        for ((key, counter), fo, dr) in zip(grid, js_run(fold_src, :fold, grid_cases), js_run(draw_src, :draw, grid_cases))
            @test fo.error === nothing && fo.value === random_fold(key, counter)
            @test dr.error === nothing
            u, z, b = dr.value
            @test u === random_uniform(key, counter)
            @test same_normal(z, key, counter)
            @test b === random_bool(key, counter)
        end

        # Central and tail normals.
        tail_counters = Int64[]
        let key = random_fold(3, 0)
            for c in 0:10_000
                central(random_uniform(key, c)) || push!(tail_counters, c)
                length(tail_counters) == 20 && break
            end
        end
        norm_key = random_fold(3, 0)
        norm_counters = [0:200; tail_counters]
        norm_cases = [(js_arg(norm_key), c) for c in norm_counters]
        for (c, dr) in zip(norm_counters, js_run(draw_src, :draw, norm_cases))
            @test dr.error === nothing
            @test dr.value[1] === random_uniform(norm_key, c)
            @test same_normal(dr.value[2], norm_key, c)
            @test dr.value[3] === random_bool(norm_key, c)
        end

        # Vector fills with dynamic lengths, negative starts, and both Number and BigInt seeds.
        tape_cases = [(7, 100, 0), (7, 100, 1), (99, -10, 50), (BigInt(typemin(Int64)), 0, 32)]
        for (c, o) in zip(tape_cases, js_run(tapes_src, :tapes, tape_cases))
            seed = Int64(c[1])
            start, n = c[2], c[3]
            @test o.error === nothing
            na, ua, ub, nb = o.value
            @test ua == random_uniforms(random_fold(seed, 2), start, n)
            @test ub == random_uniforms(random_fold(seed, 3), start, n)
            @test all(same_normal(na[i], random_fold(seed, 1), start + i - 1) for i in 1:n)
            @test all(same_normal(nb[i], random_fold(seed, 4), start + i - 1) for i in 1:n)
        end

        # Gamma draws across all shapes, NaN, DomainError, and vector fills.
        # For shape < 1, `exp(log(u) / shape)` amplifies a 1-ULP difference between
        # V8's `Math.log` and Julia's `Base.log` by `1 / shape`, matching the `1e-13`
        # tolerance used for `jax_source` below.
        same_js_gamma(emitted, expected, shape) =
            emitted == expected || isapprox(emitted, expected; rtol = shape < 1 ? 1e-13 : 1e-14)
        gamma_grid = [(key, counter, shape) for shape in GAMMA_SHAPES for key in KEYS[1:4] for counter in 0:19]
        gamma_cases = [(js_arg(k), c, a) for (k, c, a) in gamma_grid]
        for ((k, c, a), o) in zip(gamma_grid, js_run(gamma_src, :gamma, gamma_cases))
            @test o.error === nothing && same_js_gamma(o.value, random_gamma(k, c, a), a)
        end
        @test isnan(only(js_run(gamma_src, :gamma, [(1, 2, NaN)])).value)
        for bad_shape in (0.0, -1.0, Inf, -Inf)
            o = only(js_run(gamma_src, :gamma, [(1, 2, bad_shape)]))
            @test o.julia_error && o.error == "DomainError" && occursin("needs a finite shape > 0", o.message)
        end
        for n in (0, 1, 64)
            o = only(js_run(gammas_src, :gammas, [(11, -3, n, 0.3)]))
            @test o.error === nothing
            @test all(same_gamma.(o.value, random_gammas(random_fold(11, 6), -3, n, 0.3)))
        end
        # Integer shape translates too.
        int_gamma_src = js_source(random_gamma_int_shape; have = (:key, :counter, :shape), want = :g, name = :igamma)
        o_ig = only(js_run(int_gamma_src, :igamma, [(5, 3, 2)]))
        @test o_ig.error === nothing && same_gamma(o_ig.value, random_gamma(5, 3, 2))

        # Chained folds, literals, comparisons, Float64 conversion, and folded-key broadcasts.
        extras_want = (:u_chain, :u_lit, :u_u32, :u_u64, :same_k, :zero_k, :kf, :ks, :us)
        extras_src = js_source(random_js_extras; have = (:seed, :n), want = extras_want, name = :extras)
        extras_native = prepare(random_js_extras; have = (:seed, :n), want = extras_want)
        for (seed, n) in ((2026, 0), (2026, 6), (-42, 4))
            o = only(js_run(extras_src, :extras, [(seed, n)]))
            @test o.error === nothing
            @test o.value == extras_native(seed, n)
        end

        # Bound seeds (both safe Number and 64-bit folded key) through prepared kernel export.
        for bkey in (2026, random_fold(2026, 1))
            bound_k = prepare(random_draw_kernel; have = (:key, :counter), want = (:u, :b),
                              bound = (; key = bkey))
            bound_src = js_source(bound_k; name = :bound_draw)
            for c in (0, 1, -7, 42)
                o = only(js_run(bound_src, :bound_draw, [(c,)]))
                @test o.error === nothing && o.value === bound_k(c)
            end
        end

        # Sequential day-by-day forward simulation (scan inside plate) matches native bit for bit.
        ens_src = js_source(seq_ensemble; have = (:seed, :n_paths, :n_steps, :base_p),
                            want = :paths, name = :simulate)
        ens_native = prepare(seq_ensemble; have = (:seed, :n_paths, :n_steps, :base_p), want = :paths)
        # Sizes stay runtime loops (never statically unrolled).
        @test count("for (let ", ens_src) >= 2
        for args in ((1, 1, 0, 0.2), (1, 3, 14, 0.15), (2, 4, 30, 0.25), (-99, 2, 20, 0.4))
            o = only(js_run(ens_src, :simulate, [args]))
            @test o.error === nothing && o.value == ens_native(args...)
        end
        # Changing the seed ("roll again") changes the simulated paths without changing code.
        @test only(js_run(ens_src, :simulate, [(1, 3, 30, 0.25)])).value !=
              only(js_run(ens_src, :simulate, [(2, 3, 30, 0.25)])).value

        # Boundary checks: unsafe Number (> 2^53) or out-of-Int64 BigInt refused at _rk_key,
        # and BigInt refused on non-key Int64 inputs (start/count).
        bad_unsafe = only(js_run(fold_src, :fold, [(Float64(2)^60, 0)]))
        @test bad_unsafe.julia_error && bad_unsafe.error == "ArgumentError"
        bad_wide = only(js_run(fold_src, :fold, [(BigInt(2)^63, 0)]))
        @test bad_wide.julia_error && bad_wide.error == "ArgumentError"
        bad_count = only(js_run(tapes_src, :tapes, [(7, BigInt(0), 4)]))
        @test bad_count.julia_error && bad_count.error == "ArgumentError"
    end
end

rk_jax_available() && @testset "jax_source draws: Python parity" begin
    scalar = jax_source(index_draw; want = :index)
    indices = jax_source(index_tape; want = :indices)
    @test occursin("jax.lax.while_loop", string(indices))
    for n in (1, 3, RETRY_N, typemax(Int64))
        k, c = typemin(Int64), typemax(Int64)
        @test rk_jax_evaluate(scalar, :kernel, (k, c, n)).value === random_index(k, c, n)
    end
    for n in BAD_SIZES
        @test_throws "random_index needs a positive count" rk_jax_evaluate(scalar, :kernel, (7, 1, n))
    end
    for count in (0, 7, 64)
        values = rk_jax_evaluate(indices, :kernel, (-4, RETRY_N, collect(1:count))).value
        @test values isa Vector{Int64}
        @test values == [random_index(-4, i, RETRY_N) for i in 1:count]
    end

    fold_src = jax_source(random_fold_kernel; have = (:key, :data), want = :folded)
    for kat in KNOWN_ANSWERS
        @test rk_jax_evaluate(fold_src, :kernel, (as_key(kat.key), as_key(kat.counter))).value == as_key(kat.bits)
    end
    # `random_fold(key, data)` is JAX's `fold_in` of the raw Threefry key with
    # the same two words, for data below 2^32.
    key, data = as_key(0x13198a2e03707344), 123456
    script = """
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
k = jax.random.wrap_key_data(jnp.array([$((key >>> 32) % UInt32), $(key % UInt32)], dtype=jnp.uint32), impl="threefry2x32")
d = jax.random.key_data(jax.random.fold_in(k, $data))
print((int(d[0]) << 32) | int(d[1]))
"""
    folded_in = parse(UInt64, readchomp(`$RK_JAX_PYTHON -c $script`))
    @test as_key(folded_in) == random_fold(key, data)

    for want in (:u, :z, :b)
        src = jax_source(random_draw_kernel; have = (:key, :counter), want)
        for (k, c) in ((-1, 5), (typemin(Int64), typemax(Int64)), (42, 2^32))
            value = rk_jax_evaluate(src, :kernel, (k, c)).value
            want === :z ? (@test close_normal(value, k, c)) :
                @test value == (want === :u ? random_uniform(k, c) : random_bool(k, c))
        end
    end
    for want in (:normals, :uniforms)
        src = jax_source(random_shaped_tapes; have = (:seed, :start, :x), want)
        values = rk_jax_evaluate(src, :kernel, (5, -100, zeros(500))).value
        if want === :uniforms
            @test values == random_uniforms(random_fold(5, 2), -100, 500)
        else
            @test all(close_normal(values[i], random_fold(5, 1), -100 + i - 1) for i in 1:500)
        end
    end

    # A fill is one mapped draw, not one loop step per entry: each entry
    # depends only on its own counter (snag jax-random-fills-0bb8b2f6). The
    # traced program is the same for every length.
    fills = jax_source(random_shaped_tapes; have = (:seed, :start, :x), want = (:normals, :uniforms))
    @test !occursin("fori_loop(", string(fills)) && !occursin("while_loop(", string(fills))
    # A gamma fill keeps only the draw's own rejection loop, mapped.
    gamma_fill = string(jax_source(random_gamma_tape; have = (:seed, :start, :shape, :x), want = :gammas))
    @test !occursin("fori_loop(", gamma_fill) && count("while_loop(", gamma_fill) == 1
    mktempdir() do dir
        write(joinpath(dir, "fills.py"), string(fills))
        write(joinpath(dir, "check.py"), """
import collections, re
import jax, jax.numpy as jnp
import fills
def inventory(n):
    text = str(jax.make_jaxpr(fills.kernel)(5, -100, jnp.zeros(n)))
    return collections.Counter(re.findall(r"= ([a-z_0-9]+)", text))
counts = [inventory(n) for n in (3, 50, 700)]
assert counts[0] == counts[1] == counts[2], counts
assert not {"while", "scan"} & set(counts[0]), counts[0]
print("FILL_TRACE_OK", sum(counts[0].values()))
""")
        output = read(Cmd(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`; dir), String)
        @test occursin("FILL_TRACE_OK", output)
    end
    for n in (0, 1)
        z, u = rk_jax_evaluate(fills, :kernel, (5, -100, zeros(n))).value
        @test length(z) == length(u) == n
        @test u == random_uniforms(random_fold(5, 2), -100, n)
        @test all(close_normal(z[i], random_fold(5, 1), -100 + i - 1) for i in 1:n)
    end
    # In a plate over ragged rows a fill has its own row's length.
    ragged = jax_source(random_ragged_tapes; have = (:seed, :rows), want = :totals)
    @test !occursin("fori(", string(ragged)) && !occursin("fori_loop(", string(ragged))
    for rows in ([[0.5, 1.0, -2.0], Float64[], [3.0]], [Float64[], Float64[]])
        native = prepare(random_ragged_tapes; have = (:seed, :rows), want = :totals)(9, rows)
        @test rk_jax_evaluate(ragged, :kernel, (9, rows)).value ≈ native rtol = 1e-13
    end

    # Gamma draws: the same counters, so the native draw to rounding.
    gamma = jax_source(random_gamma_kernel; have = (:key, :counter, :shape), want = :g)
    for (k, c, a) in ((-1, 5, 0.3), (typemin(Int64), typemax(Int64), 2.5), (42, 2^32, 1.0), (7, 0, 1e4))
        @test isapprox(rk_jax_evaluate(gamma, :kernel, (k, c, a)).value, random_gamma(k, c, a); rtol = 1e-13)
    end
    @test isnan(rk_jax_evaluate(gamma, :kernel, (1, 2, NaN)).value)
    for a in (0.0, -1.0, Inf)
        @test_throws "needs a finite shape > 0" rk_jax_evaluate(gamma, :kernel, (1, 2, a))
    end
    tape = jax_source(random_gamma_tape; have = (:seed, :start, :shape, :x), want = :gammas)
    for a in GAMMA_SHAPES
        values = rk_jax_evaluate(tape, :kernel, (5, -100, a, zeros(500))).value
        @test all(isapprox.(values, random_gammas(random_fold(5, 6), -100, 500, a); rtol = 1e-13))
    end
end

end
