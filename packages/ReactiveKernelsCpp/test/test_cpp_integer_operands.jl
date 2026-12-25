module CppIntegerOperandTests
# SpecialFunctions' and LogExpFunctions' scalar functions take any real
# operand and compute in `float(x)`: `loggamma(3)` is `loggamma(3.0)`. Their
# C++ translations convert an integer operand the same way instead of refusing
# it (snag cpp-source-porta-bb2478fd: `rk_logbesselix(h[j], a)` of integer
# harmonics `h` reaches `loggamma(nu + 1)` with an integer operand).

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
import SpecialFunctions, LogExpFunctions
include("../../../test/cpp_test_helpers.jl")

@kernel integer_special(n::Int, m::Int32, x::Float64) = begin
    result = [SpecialFunctions.loggamma(n), SpecialFunctions.loggamma(m + n),
              SpecialFunctions.erf(m), SpecialFunctions.erfc(n),
              LogExpFunctions.log1mexp(-n),
              first(SpecialFunctions.gamma_inc(n, x)), last(SpecialFunctions.gamma_inc(x, m + n))]
end
# Boost.Math's digamma needs its headers, so it compiles separately.
@kernel integer_digamma(n::Int) = begin
    result = SpecialFunctions.digamma(n)
end

function call_special(fn, n, m, x, portable)
    out = fill(-7.0, 7)
    if portable
        len = Ref{Int64}(0)
        status = ccall(fn, Cint, (Int64, Int32, Cdouble, Ptr{Cdouble}, Int64, Ref{Int64}), n, m, x, out, 7, len)
        return status, len[], out
    end
    return Cint(0), ccall(fn, Int64, (Int64, Int32, Cdouble, Ptr{Cdouble}, Int64), n, m, x, out, 7), out
end
function call_digamma(fn, n, portable)
    portable || return Cint(0), ccall(fn, Cdouble, (Int64,), n)
    out = Ref(-7.0)
    ccall(fn, Cint, (Int64, Ref{Cdouble}), n, out), out[]
end

# The C library and SpecialFunctions round independently; the incomplete gamma
# pair agrees to the rounding of its series (`test_cpp_gamma_inc.jl`).
close(actual, expected) = isequal(actual, expected) || isapprox(actual, expected; rtol = 5e-12, atol = 0)

function compiled(f, source, name, runtime; flags = String[])
    compiler = Sys.which("c++")
    mktempdir() do dir
        file = joinpath(dir, "$name.cpp"); library = joinpath(dir, "$name." * Libdl.dlext)
        write(file, source)
        runtime === :portable && (flags = [flags; "-fno-exceptions"])
        run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(Libdl.dlsym(handle, name))
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "C++ special functions of integer operands" begin
    for runtime in (:exceptions, :portable)
        source = cpp_source(integer_special; want = :result, name = :integer_special, runtime)
        # Each integer operand is converted, as the `float` translation does.
        @test occursin("static_cast<double>(", source)
        @test occursin("integer_digamma", cpp_source(integer_digamma; want = :result, name = :integer_digamma, runtime))
    end
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        native = prepare(integer_special; want = :result)
        native_digamma = prepare(integer_digamma; want = :result)
        digamma_header = "boost/math/special_functions/digamma.hpp"
        boost_flags, boost = cpp_boost(digamma_header)
        boost || @test_skip cpp_boost_skip(digamma_header)
        for runtime in (:exceptions, :portable)
            portable = runtime === :portable
            source = cpp_source(integer_special; want = :result, name = :integer_special, runtime)
            compiled(source, :integer_special, runtime) do fn
                for n in (1, 2, 3, 7, 30, 171), m in Int32.((0, 2, 5)), x in (0.5, 3.0, 40.0)
                    status, len, out = call_special(fn, n, m, x, portable)
                    @test status == 0 && len == 7
                    expected = native(n, m, x)
                    @test all(close(out[i], expected[i]) for i in 1:7)
                end
            end
            boost || continue
            source = cpp_source(integer_digamma; want = :result, name = :integer_digamma, runtime)
            compiled(source, :integer_digamma, runtime; flags = boost_flags) do fn
                for n in (1, 2, 3, 10, 1000)
                    status, value = call_digamma(fn, n, portable)
                    @test status == 0
                    @test close(value, native_digamma(n))
                end
            end
        end
    end
end

end
