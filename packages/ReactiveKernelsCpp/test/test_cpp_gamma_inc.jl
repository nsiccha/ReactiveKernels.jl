module CppGammaIncTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
import SpecialFunctions

@kernel incomplete(a::Float64, z::Float64) = begin
    result = begin
        pair = SpecialFunctions.gamma_inc(a, z)
        [first(pair), last(pair)]
    end
end

# The shapes include integers and half-integers, where a library routine takes
# a finite sum, and the arguments cross the series/continued-fraction switch.
const SHAPES = (1e-3, 0.05, 0.3, 0.5, 1.0, 1.38, 1.5, 2.0, 2.5, 7.0, 19.5, 25.0, 31.0, 60.4, 120.0, 1000.0)
const RATIOS = (1e-3, 0.05, 0.3, 0.7, 0.95, 1.0, 1.05, 1.5, 3.0, 8.0)
const EDGES = ((0.0, 1.0), (1.0, 0.0), (1.0, Inf), (Inf, 1.0), (Inf, Inf), (NaN, 1.0), (1.0, NaN))

# Each of the pair agrees with SpecialFunctions to rounding of the series and
# of the complement; a value below the normal range has no relative accuracy.
close_pair(actual, expected) = all(1:2) do i
    isequal(actual[i], expected[i]) || expected[i] < 1e-290 && abs(actual[i]) < 1e-280 ||
        isapprox(actual[i], expected[i]; rtol = 5e-12, atol = 0)
end

function call_pair(fn, a::Float64, z::Float64, portable::Bool)
    out = fill(-7.0, 2)
    if portable
        len = Ref{Int64}(0)
        status = ccall(fn, Cint, (Cdouble, Cdouble, Ptr{Cdouble}, Int64, Ref{Int64}), a, z, out, 2, len)
        return status, len[], out
    end
    return Cint(0), ccall(fn, Int64, (Cdouble, Cdouble, Ptr{Cdouble}, Int64), a, z, out, 2), out
end

@testset "Owned incomplete gamma pair and its C++ emission" begin
    for a in SHAPES, ratio in RATIOS
        @test close_pair(ReactiveKernels._gamma_inc_pair(a, ratio * a), SpecialFunctions.gamma_inc(a, ratio * a))
    end
    for (a, z) in EDGES
        @test all(isequal.(ReactiveKernels._gamma_inc_pair(a, z), SpecialFunctions.gamma_inc(a, z)))
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        for runtime in (:exceptions, :portable)
            source = cpp_source(incomplete; want = :result, name = :incomplete_gamma, runtime)
            # Both iterations stay runtime loops in the emitted source.
            @test count("while (", source) >= 2
            mktempdir() do dir
                file = joinpath(dir, "gamma.cpp"); library = joinpath(dir, "gamma." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    fn = Libdl.dlsym(handle, :incomplete_gamma)
                    portable = runtime === :portable
                    for a in SHAPES, ratio in RATIOS
                        status, n, out = call_pair(fn, a, ratio * a, portable)
                        @test status == 0 && n == 2
                        @test close_pair(out, SpecialFunctions.gamma_inc(a, ratio * a))
                    end
                    for (a, z) in EDGES
                        status, n, out = call_pair(fn, a, z, portable)
                        @test status == 0 && n == 2
                        @test all(isequal.(out, SpecialFunctions.gamma_inc(a, z)))
                    end
                    if portable
                        # SpecialFunctions throws DomainError for these; the
                        # portable runtime reports a math domain error (4) and
                        # leaves the caller's output untouched.
                        for (a, z) in ((-1.0, 1.0), (1.0, -1.0), (0.0, 0.0))
                            @test_throws DomainError SpecialFunctions.gamma_inc(a, z)
                            status, n, out = call_pair(fn, a, z, true)
                            @test status == 4 && n == 0 && out == [-7.0, -7.0]
                        end
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
