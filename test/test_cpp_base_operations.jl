module CppBaseOperationsTests
# Base operations an `@traceable` helper writes in plain Julia, translated by
# `cpp_source` (both runtimes) and `jax_source` as Julia computes them (snag
# cpp-source-jax-s-3b9a0201): `maximum(f, x)`, `all(f, x)`, `repeat`,
# `collect`, `sum(A; dims)`, `Matrix{T}(undef, ...) .= x`, `for j in a, i in b`,
# `eps`, `floatmin`, `signbit`, `copysign`, `hypot`, `isequal`, `===`, a type written
# `T{P...}`, an interpolated exception message, a helper that returns
# `nothing`, `x in v` and `x ∉ v` of a vector, and `any`, `all`, `sum` and
# `prod` of a function over a vector of text. Each compiled entry is compared with the native kernel on the
# same inputs, its errors by status (portable) and message (exceptions).
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

@traceable g_interp(x) = x > 0 ? x : throw(ArgumentError("need positive, got $x"))
@traceable g_repeat(n) = sum(repeat(1:n, 2) .* (1:(2n)))
@traceable g_collect(n) = sum(collect(1:n) .* 3) + sum(collect([1.5, 2.5]))
@traceable g_maximum(v) = maximum(abs, v) + 10 * minimum(v) + 100 * maximum(v)
# Julia's maximum of `abs` or `abs2` over no entries is zero; of `identity`
# or another function it is an ArgumentError.
@traceable g_maxabs(v) = maximum(abs, v) + maximum(abs2, v)
@traceable function g_sumdims(n)
    A = [i + 10.0 * j for i in 1:n, j in 1:3]
    rows = sum(A; dims = 2)
    cols = sum(A; dims = 1)
    p = prod(A; dims = 1)
    s = 0.0
    for i in 1:n
        s += i * rows[i, 1]
    end
    s + cols[1, 1] + 2 * cols[1, 3] + p[1, 2] + size(rows, 2) + 10 * size(cols, 1)
end
@traceable g_undef(n) = sum(Matrix{Float64}(undef, n, 2) .= 1.5) + sum(Vector{Float64}(undef, n) .= 2)
@traceable function g_multiloop(n)
    s = 0.0
    for j in 1:3, i in 1:n
        if i > 2j
            break
        end
        s += i * j
    end
    s
end
@traceable g_eps(x) = x * eps(Float64) + eps() + eps(x) + Float64(eps(Float32(x)))
@traceable g_floatmin(x) = x * floatmin(Float64) / floatmin(Float32)
@traceable g_egal(x, d) = (d === nothing ? x : 2x) + (isnothing(d) ? 1.0 : 0.0)
# Numbers of one type are `===` when their bits are equal (C++ only: JAX
# decides `===` while tracing).
@traceable g_bits(x) = (x === 0.0 ? 4.0 : 0.0) + (x !== -0.0 ? 8.0 : 0.0) + (x === 1 ? 16.0 : 0.0)
@traceable g_tupletype(x, d) = d isa Tuple{Real,Real} ? x : 2x
@traceable g_allf(v) = (all(isfinite, v) ? 1.0 : 0.0) + (any(isnan, v) ? 2.0 : 0.0) +
                       (all(!isinf, v) ? 4.0 : 0.0) + (any(signbit, v) ? 8.0 : 0.0)
@traceable g_isequal(v) = (isequal(v[1], v[2]) ? 1.0 : 0.0) + (isequal(v[1], 0) ? 2.0 : 0.0) +
                          (isequal(Float32(v[2]), v[2]) ? 4.0 : 0.0)
@traceable g_signbit(x) = (signbit(x) ? 1.0 : 0.0) + (signbit(-3) ? 2.0 : 0.0)
@traceable g_copysign(x) = copysign(1.0, x) + 3 * copysign(2, x) + copysign(x, -1)
# In the operands' float type: Float64 for an integer, Float32 beside one.
@traceable g_hypot(x) = hypot(x, 2.0) + 3 * hypot(4, x) + 5 * hypot(3, 4) + 7 * hypot(Float32(x), 1)
@traceable g_sumf(v) = sum(abs2, v) + prod(cos, v)
# `in` compares each entry with `==`, entry first, as Julia's does: a NaN is in
# no vector, `0.0` is in `[-0.0]`, and an integer is in a vector of floats.
@traceable g_in(v) = (2.0 in v ? 1.0 : 0.0) + (0.0 in v ? 2.0 : 0.0) + (NaN in v ? 4.0 : 0.0) +
                     (3 ∉ v ? 8.0 : 0.0) + (Inf in v ? 16.0 : 0.0) + (-0.0 ∈ v ? 32.0 : 0.0)
# The first `n` of four words, none for `n = 0`: Julia's `sum` and `prod` of a
# function over no words are the MethodError of an empty reduction.
@traceable function g_text(n)
    words = ["a", "bb", "", "ccc"]
    some = [words[i] for i in 1:min(n, 4)]
    ("bb" in some ? 1.0 : 0.0) + ("zz" ∉ some ? 2.0 : 0.0) + (any(isequal("ccc"), some) ? 4.0 : 0.0) +
        (all(!isempty, some) ? 8.0 : 0.0) + 16.0 * sum(isempty, some) +
        100.0 * prod(w -> w == "bb" ? 3 : 2, some)
end
# Julia's `length` of a string counts its characters, which its bytes do not give.
@traceable g_text_length(n) = sum(length, [["a", "bb"][i] for i in 1:n])
@traceable function g_checks(v)
    length(v) > 0 || error("empty")
    nothing
end
@traceable g_bounded(x) = (x < 100 || throw(ArgumentError("too large: $x")); nothing)
# A `nothing` result bound to a local, or in a conditional's arm, still runs
# the helper's checks, and only on the path Julia takes.
@traceable function g_use_checks(v)
    g_checks(v)
    r = g_checks(v)
    if length(v) > 1
        g_bounded(v[2])
    end
    s = v[1] >= 100 ? nothing : g_bounded(v[1] + 50)
    (isnothing(r) ? sum(v) : 0.0) + (s === nothing ? 1.0 : 0.0)
end
# `u[end]` is read once, before `.=` stores any entry, as Julia reads it.
@traceable function g_broadcast_into(v)
    w = copy(v)
    w .= w .* 2 .+ 1
    w .+= v
    u = copy(v)
    u .= u[end] .* 2 .+ 1
    sum(w .* (1:length(w))) + sum(u .* (1:length(u)))
end

@kernel b_interp(x::Float64) = begin
    y = g_interp(x)
end
@kernel b_eps(x::Float64) = begin
    y = g_eps(x)
end
@kernel b_floatmin(x::Float64) = begin
    y = g_floatmin(x)
end
@kernel b_egal(x::Float64) = begin
    y = g_egal(x, (1.0, 2.0)) + g_tupletype(x, (1.0, 2)) + g_bits(x)
end
@kernel j_egal(x::Float64) = begin
    y = g_egal(x, (1.0, 2.0)) + g_tupletype(x, (1.0, 2))
end
@kernel b_signbit(x::Float64) = begin
    y = g_signbit(x) + g_copysign(x)
end
@kernel b_hypot(x::Float64) = begin
    y = g_hypot(x)
end
@kernel b_repeat(n::Int64) = begin
    y = 1.0 * g_repeat(n) + g_collect(n)
end
@kernel b_sumdims(n::Int64) = begin
    y = g_sumdims(n)
end
@kernel b_undef(n::Int64) = begin
    y = g_undef(n)
end
@kernel b_multiloop(n::Int64) = begin
    y = g_multiloop(n)
end
@kernel b_maximum(v::Vector{Float64}) = begin
    y = g_maximum(v)
end
@kernel b_maxabs(v::Vector{Float64}) = begin
    y = g_maxabs(v)
end
@kernel b_allf(v::Vector{Float64}) = begin
    y = g_allf(v)
end
@kernel b_isequal(v::Vector{Float64}) = begin
    y = g_isequal(v)
end
@kernel b_sumf(v::Vector{Float64}) = begin
    y = g_sumf(v)
end
@kernel b_in(v::Vector{Float64}) = begin
    y = g_in(v)
end
@kernel b_text(n::Int64) = begin
    y = g_text(n)
end
@kernel b_checks(v::Vector{Float64}) = begin
    y = g_use_checks(v)
end
@kernel b_broadcast_into(v::Vector{Float64}) = begin
    y = g_broadcast_into(v)
end

const SCALARS = (1.5, -2.25, 0.0, -0.0, 3.0e-310, -Inf, NaN)
const COUNTS = (0, 1, 2, 5, 20)
const VECTORS = ([1.0, -2.5, 3.0], [-0.0, 0.0], [0.0, -0.0], [NaN, NaN], [2.0, 2.0], [1.0, Inf],
                 [-3.0], Float64[], [0.1, NaN, -7.0], [150.0, 2.0], [1.0, 200.0], [60.0])
const CASES = (
    (:b_interp, :x), (:b_eps, :x), (:b_floatmin, :x), (:b_egal, :x), (:b_signbit, :x), (:b_hypot, :x),
    (:b_repeat, :n), (:b_sumdims, :n), (:b_undef, :n), (:b_multiloop, :n), (:b_text, :n),
    (:b_maximum, :v), (:b_maxabs, :v), (:b_allf, :v), (:b_isequal, :v), (:b_sumf, :v), (:b_checks, :v),
    (:b_broadcast_into, :v), (:b_in, :v),
)
inputs(kind) = kind === :x ? SCALARS : kind === :n ? COUNTS : VECTORS
argtypes(kind) = kind === :x ? (Float64,) : kind === :n ? (Int64,) : (Ptr{Float64}, Int64)
arguments(kind, a) = kind === :v ? (a, length(a)) : (a,)

# The native value, or the exception it throws.
native(f, a) = try f(a) catch err; err end
# Values agree to rounding (a sum's order may differ), and any NaN matches any
# NaN: arithmetic on a NaN leaves its sign bit unspecified.
same(a, b) = a === b || (a isa Float64 && b isa Float64 &&
                         (a == b || (isnan(a) && isnan(b)) || isapprox(a, b; rtol = 1e-13)))

@testset "cpp_source: Base operations in helpers" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the numerical checks"
        return
    end
    for runtime in (:exceptions, :portable)
        sources = [cpp_source(getfield(@__MODULE__, k); want = :y, name = k, runtime) for (k, _) in CASES]
        mktempdir() do dir
            source, library = joinpath(dir, "base.cpp"), joinpath(dir, "base." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            # The translations compile without warnings.
            log = joinpath(dir, "warnings.txt")
            run(pipeline(`$compiler -std=c++17 -O1 -Wall -Wextra -fPIC -shared $flags $source -o $library`;
                         stderr = log))
            @test read(log, String) == ""
            handle = Libdl.dlopen(library)
            try
                result = Ref(NaN)
                for (k, kind) in CASES
                    f = prepare(getfield(@__MODULE__, k); want = :y)
                    entry = Libdl.dlsym(handle, k)
                    T = argtypes(kind)
                    for a in inputs(kind)
                        expected = native(f, a)
                        args = arguments(kind, a)
                        if runtime === :portable
                            status = @eval ccall($entry, Cint, ($(T...), Ref{Float64}), $(args...), $result)
                            if expected isa Exception
                                # An ArgumentError is status 1, a BoundsError 3, a
                                # DomainError 4; an ErrorException, or the
                                # MethodError of an empty `maximum`, status 10.
                                code = expected isa ArgumentError ? 1 : expected isa BoundsError ? 3 :
                                       expected isa DomainError ? 4 : 10
                                @test (k, repr(a), status) == (k, repr(a), code)
                            else
                                @test (k, repr(a), status) == (k, repr(a), 0)
                                @test (k, repr(a), same(result[], expected)) == (k, repr(a), true)
                            end
                        elseif !(expected isa Exception)
                            actual = @eval ccall($entry, Float64, ($(T...),), $(args...))
                            @test (k, repr(a), same(actual, expected)) == (k, repr(a), true)
                        end
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# An interpolated message, as Julia prints each number: a float's shortest
# digits that read back as it, in fixed or exponent notation by Julia's rule.
@kernel b_message(x::Float64, n::Int64) = begin
    y = n > 0 ? throw(ArgumentError("x=$x f=$(Float32(x)) n=$n u=$(UInt32(n)) b=$(x > 0) s=$("t")!")) : x
end
const PRINTED = (1.0, -0.0, 0.0, 0.1, 1 / 3, 1.0e-5, 1.0e-4, 0.001, 123456.0, 1.234567e6, 1.0e6, 1.0e5,
                 100.0, 1.5e300, 5.0e-324, 2.2250738585072014e-308, -1.0e22, 1.0e15, 123.456, 2.5e-7,
                 1.0e16, 9.007199254740993e15, 12345.678, -Inf, Inf, NaN, 4.0e-5, 0.00012, 1.0e7,
                 1.7976931348623157e308)

@testset "cpp_source: an interpolated message prints numbers as Julia does" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the message checks"
        return
    end
    f = prepare(b_message; want = :y)
    mktempdir() do dir
        source = joinpath(dir, "message.cpp")
        driver = """
        #include <cstdio>
        #include <cstdint>
        #include <exception>
        extern "C" double b_message(double, int64_t);
        int main() {
          const double xs[] = {$(join(repr.(PRINTED), ", "))};
          for (double x : xs) {
            try { b_message(x, 7); } catch (const std::exception& e) { std::puts(e.what()); }
          }
        }
        """
        write(source, cpp_source(b_message; want = :y, name = :b_message) * "\n" *
                      replace(driver, "NaN" => "__builtin_nan(\"\")", "Inf" => "__builtin_inf()"))
        program = joinpath(dir, "message")
        run(`$compiler -std=c++17 -O1 $source -o $program`)
        printed = readlines(`$program`)
        expected = [let err = native(x -> f(x, 7), x); err.msg end for x in PRINTED]
        @test length(printed) == length(expected)
        for (x, a, b) in zip(PRINTED, printed, expected)
            @test (repr(x), a) == (repr(x), b)
        end
    end
end

# A message joined with `*` (snag cpp-source-strin-bd83b987, ReactiveKernelsPPL's
# messages split over lines): literals are joined while translating; an
# interpolation or a chosen string is joined at run time by the exception
# runtime and kept as authored text by the portable one, which reports the
# exception by its status. `*` of a string and a symbol, and `+` of strings,
# have no method in Julia and are refused.
@traceable function g_joined(x, n)
    x > 0 || throw(ArgumentError("a positive " * "value for $n entries"))
    return x
end
@traceable g_literals(x) = x > 0 ? 2x : throw(ArgumentError("one " * "two" * " three"))
@traceable g_chosen(x, n) = x > 0 ? 3x : throw(ArgumentError((n > 1 ? "entries" : "entry") * " need " * "x > 0, n=$n"))
@kernel b_joined(x::Float64, n::Int64) = begin
    y = g_joined(x, n)
end
@kernel b_literals(x::Float64, n::Int64) = begin
    y = g_literals(x) + n
end
@kernel b_chosen(x::Float64, n::Int64) = begin
    y = g_chosen(x, n)
end
@traceable g_symbol_join(x) = x > 0 ? x : throw(ArgumentError(:a * "b"))
@traceable g_string_sum(x) = x > 0 ? x : throw(ArgumentError("a" + "b"))
@kernel r_symbol_join(x::Float64) = begin
    y = g_symbol_join(x)
end
@kernel r_string_sum(x::Float64) = begin
    y = g_string_sum(x)
end

@testset "cpp_source: a message joined with `*`" begin
    joined = (:b_joined, :b_literals, :b_chosen)
    @test occursin("std::string(\"one two three\", 13)", cpp_source(b_literals; want = :y))
    for runtime in (:portable, :exceptions)
        @test all(k -> !occursin("multiply<void>", cpp_source(getfield(@__MODULE__, k); want = :y, runtime)), joined)
    end
    @test_throws r"`\*` of a string and a Symbol has no method in Julia" cpp_source(r_symbol_join; want = :y)
    @test_throws r"`\+` of String, String has no method in Julia" cpp_source(r_string_sum; want = :y)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the joined-message checks"
        return
    end
    natives = [prepare(getfield(@__MODULE__, k); want = :y) for k in joined]
    points = ((2.0, 1), (-1.0, 1), (-1.0, 2), (0.0, 7))
    mktempdir() do dir
        source = joinpath(dir, "joined.cpp")
        calls = join(("try { $k(x, n); std::puts(\"returned\"); } catch (const std::invalid_argument& e) { std::puts(e.what()); }"
                      for k in joined), "\n    ")
        write(source, join((cpp_source(getfield(@__MODULE__, k); want = :y, name = k) for k in joined), "\n") * """
            #include <cstdio>
            int main() {
              const double xs[] = {$(join((repr(p[1]) for p in points), ", "))};
              const int64_t ns[] = {$(join((p[2] for p in points), ", "))};
              for (int i = 0; i < $(length(points)); ++i) {
                const double x = xs[i];
                const int64_t n = ns[i];
                $calls
              }
            }
            """)
        program = joinpath(dir, "joined")
        run(`$compiler -std=c++17 -O1 $source -o $program`)
        printed = readlines(`$program`)
        expected = String[]
        for (x, n) in points, f in natives
            got = native(p -> f(p...), (x, n))
            push!(expected, got isa ArgumentError ? got.msg : "returned")
        end
        @test printed == expected
        @test "a positive value for 2 entries" in printed
        @test "entry need x > 0, n=1" in printed

        portable = joinpath(dir, "portable.cpp")
        library = joinpath(dir, "portable." * Libdl.dlext)
        write(portable, join((cpp_source(getfield(@__MODULE__, k); want = :y, name = k, runtime = :portable)
                              for k in joined), "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $portable -o $library`)
        handle = Libdl.dlopen(library)
        try
            for (k, f) in zip(joined, natives), (x, n) in points
                got = native(p -> f(p...), (x, n))
                out = Ref(-99.0)
                status = ccall(Libdl.dlsym(handle, k), Cint, (Cdouble, Int64, Ref{Cdouble}), x, n, out)
                want = got isa ArgumentError ? (1, -99.0) : (0, got)
                @test (k, x, n, status, out[]) == (k, x, n, want...)
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

# Translations that keep a stated refusal: a type parameter or a dimension
# known only at run time, and a broadcast into one indexed entry (a slice
# takes one: `test_cpp_slice_writes.jl`).
@traceable g_runtime_dims(A, d) = sum(sum(A; dims = d))
@traceable g_indexed_broadcast(v) = (w = copy(v); w[1] .= 0.0; sum(w))
@kernel r_dims(n::Int64) = begin
    y = g_runtime_dims(ones(n, 2), n)
end
@kernel r_indexed(v::Vector{Float64}) = begin
    y = g_indexed_broadcast(v)
end

@kernel r_text_length(n::Int64) = begin
    y = 1.0 * g_text_length(n)
end
@testset "cpp_source: stated refusals" begin
    @test_throws r"`length` of a `String` counts or steps through its characters" cpp_source(r_text_length; want = :y)
    @test_throws r"dims.*written as 1 or 2" cpp_source(r_dims; want = :y)
    @test_throws r"broadcast into one indexed entry" cpp_source(r_indexed; want = :y)
end

# JAX: the same helpers where JAX's static shapes allow them (`repeat`,
# `collect`, `sum(A; dims)` and an `undef` array of a data length have a
# data-dependent shape there, a stated JAX refusal).
const JAX_CASES = ((:j_egal, :x), (:b_signbit, :x), (:b_eps, :x), (:b_floatmin, :x),
                   (:b_multiloop, :n), (:b_maximum, :v), (:b_maxabs, :v), (:b_allf, :v), (:b_isequal, :v),
                   (:b_sumf, :v))
@kernel j_broadcast(v::Vector{Float64}) = begin
    y = begin
        w = 2 .* v
        w .= w .+ 1
        w .*= 3
        u = zeros(3, 2)
        u .= 1.5
        u .+= [1.0, 2.0, 3.0]
        z = sum(Matrix{Float64}(undef, 2, 3) .= 0.5)
        sum(w) + sum(u .* [1.0 2.0]) + z
    end
end

@testset "jax_source: Base operations in helpers" begin
    for (k, _) in JAX_CASES
        @test jax_source(getfield(@__MODULE__, k); want = :y) isa JAXSource
    end
    @test jax_source(j_broadcast; want = :y) isa JAXSource
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON is needed for the JAX parity checks"
        return
    end
    for (k, kind) in JAX_CASES
        f = prepare(getfield(@__MODULE__, k); want = :y)
        src = jax_source(getfield(@__MODULE__, k); want = :y)
        for a in inputs(kind)
            # XLA flushes subnormal floats to zero, so they are not compared.
            a isa Float64 && issubnormal(a) && continue
            kind === :v && isempty(a) && k === :b_maximum && continue
            kind === :v && length(a) < 2 && k === :b_isequal && continue
            expected = native(f, a)
            expected isa Exception && continue
            got = rk_jax_evaluate(src, "kernel", (a,)).value
            @test (k, repr(a), same(got, expected)) == (k, repr(a), true)
        end
    end
    f = prepare(j_broadcast; want = :y)
    src = jax_source(j_broadcast; want = :y)
    for v in ([1.0, -2.0, 0.5], [3.0])
        @test rk_jax_evaluate(src, "kernel", (v,)).value ≈ f(v)
    end
end

end
