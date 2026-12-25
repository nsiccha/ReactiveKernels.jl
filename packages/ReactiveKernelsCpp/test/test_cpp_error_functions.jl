module CppErrorFunctionTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
import SpecialFunctions

@kernel error_functions64(x::Float64) = begin
    result = [SpecialFunctions.erf(x), SpecialFunctions.erfc(x)]
end
@kernel error_functions32(x::Float32) = begin
    result = [SpecialFunctions.erf(x), SpecialFunctions.erfc(x)]
end

# ccall types must be literal, so each element type gets its own method.
for T in (Float64, Float32)
    @eval function call_pair(fn, x::$T, portable::Bool)
        out = fill($T(-7), 2)
        if portable
            len = Ref{Int64}(0)
            status = ccall(fn, Cint, ($T, Ptr{$T}, Int64, Ref{Int64}), x, out, 2, len)
            return status, len[], out
        end
        return Cint(0), ccall(fn, Int64, ($T, Ptr{$T}, Int64), x, out, 2), out
    end
end

@testset "C++ erf and erfc from the standard library" begin
    for runtime in (:exceptions, :portable)
        source = cpp_source(error_functions64; want = :result, name = :errors64, runtime)
        @test occursin("std::erf(", source) && occursin("std::erfc(", source)
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        native64 = prepare(error_functions64; want = :result)
        native32 = prepare(error_functions32; want = :result)
        for runtime in (:exceptions, :portable)
            source = cpp_source(error_functions64; want = :result, name = :errors64, runtime) *
                cpp_source(error_functions32; want = :result, name = :errors32, runtime)
            mktempdir() do dir
                file = joinpath(dir, "errors.cpp"); library = joinpath(dir, "errors." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    for (T, name, native) in ((Float64, :errors64, native64), (Float32, :errors32, native32))
                        fn = Libdl.dlsym(handle, name)
                        for x in T[-Inf, -27, -6, -1.5, -1f-3, -0.0, 0, 1f-20, 0.3, 1, 2.5, 6, 27, Inf, NaN]
                            status, n, out = call_pair(fn, x, runtime === :portable)
                            @test status == 0 && n == 2
                            expected = native(x)
                            # The C library and SpecialFunctions round independently.
                            @test all(isequal(out[i], expected[i]) ||
                                      isapprox(out[i], expected[i]; rtol = 8eps(T), atol = 0) for i in 1:2)
                            @test signbit(out[1]) == signbit(expected[1])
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
