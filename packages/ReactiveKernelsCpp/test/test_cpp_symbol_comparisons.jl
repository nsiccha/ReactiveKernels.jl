module CppSymbolComparisonTests
# C++ holds a `Symbol` that a kernel reads at run time as its name. A comparison of one with a
# literal such as `:plain`, which is known while translating, gives Julia's answer
# (snag `cpp-source-decid-9e0dbf1e`: `t.mode === :plain` was always false).
using ReactiveKernels, ReactiveKernelsCpp, Test
using ReactiveKernels: cpp_source
using ReactiveKernelsCpp: CppEmissionError

const MODE = :plain
const PAIR = (1, 2)

same(t) = t.mode === :plain ? 10.0 * t.n : 20.0 * t.n
differs(t) = t.mode !== :plain ? 20.0 * t.n : 10.0 * t.n
literal_first(t) = :plain === t.mode ? 10.0 * t.n : 20.0 * t.n
fields(t, u) = t.mode === u.mode ? 10.0 * t.n : 20.0 * t.n
given(m, n) = m === :plain ? 10.0 * n : 20.0 * n

@kernel in_function(n::Float64) = begin
    t = (; n, mode = :plain)
    r = same(t)
end
@kernel another_symbol(n::Float64) = begin
    t = (; n, mode = :other)
    r = same(t)
end
@kernel not_same(n::Float64) = begin
    t = (; n, mode = :plain)
    r = differs(t)
end
@kernel first_operand(n::Float64) = begin
    t = (; n, mode = :plain)
    r = literal_first(t)
end
@kernel in_kernel(n::Float64) = begin
    t = (; n, mode = :plain)
    r = t.mode === :plain ? 10.0 * t.n : 20.0 * t.n
end
@kernel named_constant(n::Float64) = begin
    t = (; n, mode = :plain)
    r = t.mode === MODE ? 10.0 * n : 20.0 * n
end
@kernel argument(n::Float64) = begin
    r = given(:plain, n)
end
@kernel two_fields(n::Float64) = begin
    t = (; n, mode = :plain)
    u = (; n, mode = :plain)
    v = (; n, mode = :other)
    r = fields(t, u) + 100.0 * fields(t, v)
end
# Symbols that only the run knows.
@kernel chosen(n::Float64) = begin
    m = n > 1.0 ? :big : :small
    r = (m === :big) * 1.0 + (m !== :big) * 2.0 + (m === :small) * 4.0 + (:medium === m) * 8.0
end
@kernel elements(n::Float64) = begin
    v = [:a, :b]
    w = (:a, :b)
    i = n > 1.0 ? 2 : 1
    r = (v[i] === :b) * 1.0 + (w[2] === :b) * 2.0 + (w[1] === :b) * 4.0
end
# A `Symbol` and a string of one text differ, by `===` and by `==`.
@kernel strings(n::Float64) = begin
    t = (; n, mode = :plain, text = "plain")
    r = (t.mode === "plain") * 1.0 + (t.mode == "plain") * 2.0 + (t.mode == t.text) * 4.0 +
        (t.text === :plain) * 8.0 + ("plain" != t.mode) * 16.0 + (t.text === "plain") * 32.0 +
        (t.mode == :plain) * 64.0 + (t.mode != :plain) * 128.0
end
# Values of two types: a number is no `Symbol`, no type and no function.
@kernel two_types(n::Float64) = begin
    t = (; n, mode = :plain)
    r = (n === :plain) * 1.0 + (n === Float64) * 2.0 + (t.mode === sin) * 4.0 + (t.mode !== 1.0) * 8.0
end
const KERNELS = (; in_function, another_symbol, not_same, first_operand, in_kernel, named_constant, argument,
                 two_fields, chosen, elements, strings, two_types)
const INPUTS = (0.5, 1.5)

# The comparison is decided while translating, and the element is still read.
@kernel read_egal(v::Vector{Float64}, i::Int64) = begin
    r = v[i] === :a ? 1.0 : 2.0
end

# The lines that `body` prints after `definitions`.
function printed(compiler, definitions, body)
    mktempdir() do dir
        source, binary = joinpath(dir, "unit.cpp"), joinpath(dir, "unit")
        write(source, definitions, "\n#include <cstdio>\nint main() {\n", body, "\n}\n")
        run(`$compiler -std=c++17 -O1 $source -o $binary`)
        readlines(`$binary`)
    end
end

@testset "Comparisons of a Symbol" begin
    expected = [prepare(plan(k; have = (:n,), want = :r))(n) for k in KERNELS for n in INPUTS]
    # What the kernels above say by themselves.
    @test expected[1:2] == [5.0, 15.0] && expected[3:4] == [10.0, 30.0]
    @test expected[(end - 3):end] == [112.0, 112.0, 8.0, 8.0]
    @testset "$runtime" for runtime in (:exceptions, :portable)
        sources = [cpp_source(k; have = (:n,), want = :r, name, runtime) for (name, k) in pairs(KERNELS)]
        compiler = Sys.which("c++")
        if compiler === nothing
            @test_skip "a C++17 compiler is needed to run the emitted functions"
            continue
        end
        call(name, n) = runtime === :portable ?
            "{ double out = -1; int status = $name($n, &out); std::printf(\"%.17g\\n\", status ? -2.0 : out); }" :
            "std::printf(\"%.17g\\n\", $name($n));"
        body = join((call(name, n) for name in keys(KERNELS) for n in INPUTS), "\n")
        @test parse.(Float64, printed(compiler, join(sources, "\n"), body)) == expected
    end
end

@testset "An operand of a decided comparison is still evaluated" begin
    native = prepare(plan(read_egal; have = (:v, :i), want = :r))
    @test native([1.0], 1) == 2.0
    @test_throws BoundsError native([1.0], 2)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to run the emitted function"
    else
        source = cpp_source(read_egal; have = (:v, :i), want = :r, name = :read_egal)
        body = """
        const double v[] = {1.0};
        for (int64_t i : {1, 2}) {
          try { std::printf("%g\\n", read_egal(v, 1, i)); }
          catch (const std::out_of_range&) { std::printf("bounds\\n"); }
        }"""
        @test printed(compiler, source, body) == ["2", "bounds"]
    end
end

# Julia gives `true` for both. C++ cannot tell, so the export stops and gives no number.
@testset "Comparisons that C++ cannot decide are refused" begin
    @kernel tuple_constant(n::Float64) = begin
        t = (1, 2)
        r = t === PAIR ? 1.0 : 2.0
    end
    @kernel irrational_field(n::Float64) = begin
        t = (; n, k = pi)
        r = t.k === pi ? 1.0 : 2.0
    end
    @testset "$runtime" for runtime in (:exceptions, :portable)
        @test_throws CppEmissionError cpp_source(tuple_constant; have = (:n,), want = :r, runtime)
        @test_throws CppEmissionError cpp_source(irrational_field; have = (:n,), want = :r, runtime)
    end
end

end
