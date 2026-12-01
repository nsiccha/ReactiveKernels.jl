module CppLog1mexpTests

using ReactiveKernels, Test, Libdl
using LogExpFunctions: log1mexp

@kernel log1mexp64(x::Float64) = begin result = log1mexp(x) end
@kernel log1mexp32(x::Float32) = begin result = log1mexp(x) end

# Operands on both sides of the library's threshold log(1/2), at it, in both
# tails, at signed zero and outside the domain.
function operands(T)
    half = T(-log(big(2)))
    T[-Inf, -800, -40, -1, prevfloat(half), half, nextfloat(half), -0.1,
      -floatmin(T), -nextfloat(zero(T)), -zero(T), zero(T), NaN]
end

@testset "C++ log1mexp keeps LogExpFunctions' two accurate forms" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        for runtime in (:exceptions, :portable)
            sources = [cpp_source(spec; want = :result, name, runtime)
                       for (spec, name) in ((log1mexp64, :log1mexp64), (log1mexp32, :log1mexp32))]
            # The selection is a lazy conditional, not an eager select.
            @test all(s -> occursin("? rk_cpp::log1p(", s), sources)
            mktempdir() do dir
                source = joinpath(dir, "log1mexp.cpp")
                library = joinpath(dir, "log1mexp." * Libdl.dlext)
                wrappers = runtime === :portable ? "" : raw"""
                extern "C" int checked_log1mexp64(double x, double* out) {
                  try { *out = log1mexp64(x); return 0; }
                  catch (const std::domain_error&) { return 4; }
                }
                """
                write(source, join(sources, "\n") * wrappers)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $source -o $library`)
                handle = Libdl.dlopen(library)
                try
                    for T in (Float64, Float32)
                        fn = Libdl.dlsym(handle, T === Float64 ? :log1mexp64 : :log1mexp32)
                        out = Ref(zero(T))
                        for x in operands(T)
                            actual = if runtime === :portable
                                @test ccall(fn, Cint, (T, Ref{T}), x, out) == 0
                                out[]
                            else
                                ccall(fn, T, (T,), x)
                            end
                            expected = log1mexp(x)
                            if isfinite(expected) && !iszero(expected)
                                # The C library and Julia round independently.
                                @test actual ≈ expected rtol = 4eps(T)
                            else
                                @test isequal(actual, expected)
                            end
                        end
                    end
                    # A positive operand is outside log's domain, as in Julia.
                    @test_throws DomainError log1mexp(1.0)
                    fn = Libdl.dlsym(handle, runtime === :portable ? :log1mexp64 : :checked_log1mexp64)
                    out = Ref(123.0)
                    @test ccall(fn, Cint, (Cdouble, Ref{Cdouble}), 1.0, out) == 4
                    @test out[] == 123.0
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
