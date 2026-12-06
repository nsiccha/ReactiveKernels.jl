module RandomDrawTests

# Counter-based random draws (`src/random.jl`; snag portable-cpp-rng-bcd9879c,
# user decision 1f5aydo): one Threefry2x32-20 block per draw, the same bits
# natively, in emitted C++ (both runtimes) and in `jax_source`.

using ReactiveKernels, Test, Libdl, SpecialFunctions, Statistics
using ReactiveKernels: cpp_source, cpp_header, JAXEmissionError
include(joinpath(@__DIR__, "jax_python.jl"))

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
    quantile = ReactiveKernels._random_normal_quantile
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

    tapes = prepare(random_tapes; want = :normals_b)
    @test tapes(7, 100, 3) == random_normals(random_fold(7, 4), 100, 3)
    draw = prepare(random_draw_kernel; want = :z)
    @test draw(-1, 5) == random_normal(-1, 5)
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
        @test ccall(tape, Cint, (Int64, Int64, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
            11, 0, -1, values, 64, written) == 2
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

# XLA contracts a multiply and an add into one fused multiply-add where the
# processor has one, so a `jax_source` normal agrees with native Julia to
# rounding, not bit for bit, even where AS 241 uses only arithmetic.
close_normal(emitted, key, counter) = isapprox(emitted, random_normal(key, counter); rtol = 1e-14, atol = 1e-15)

@testset "jax_source draws the native numbers" begin
    fold_src = jax_source(random_fold_kernel; have = (:key, :data), want = :folded)
    @test occursin("threefry_2x32", string(fold_src))
    # 64-bit keys need JAX's x64 mode, which a Float32 module leaves off.
    @test_throws JAXEmissionError jax_source(random_draw_kernel; have = (:key, :counter), want = :u,
                                             float_type = Float32)
    # A JAX array's length is static: a fill counted by a runtime integer has none.
    @test_throws JAXEmissionError jax_source(random_tapes; have = (:seed, :start, :count), want = :normals_a)
    # Not translated yet; the refusal names the draw, not the native internals.
    js_error = try
        ReactiveKernels.js_source(random_draw_kernel; have = (:key, :counter), want = :z)
        nothing
    catch e
        e
    end
    @test js_error isa ReactiveKernels.JSEmissionError
    @test occursin("`random_uniform` and the other random draws have no JavaScript translation", sprint(showerror, js_error))
    rk_jax_available() || @test_skip "RK_JAX_PYTHON names no Python with jax"
end

rk_jax_available() && @testset "jax_source draws: Python parity" begin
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
end

end
