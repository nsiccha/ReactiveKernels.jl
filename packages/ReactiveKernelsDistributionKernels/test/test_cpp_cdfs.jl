module CppCdfTests

using Test, Libdl, ReactiveKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal, lognormal, weibull, gamma

@kernel cdfs(x::Float64, a::Float64, b::Float64) = begin
    normal_cdf = normal(a, b).cdf(x)
    lognormal_cdf = lognormal(a, b).cdf(x)
    lognormal_ccdf = lognormal(a, b).ccdf(x)
    weibull_cdf = weibull(a, b).cdf(x)
end
@kernel gamma_cdfs(x::Float64, a::Float64, b::Float64) = begin
    gamma_cdf = gamma(a, b).cdf(x)
    gamma_ccdf = gamma(a, b).ccdf(x)
    gamma_logcdf = gamma(a, b).logcdf(x)
    gamma_logccdf = gamma(a, b).logccdf(x)
end
# A law constructed and called inside a lazy arm. The guard keeps the arm, and
# with it the law's prepared `standardized` child, from running at x <= 0.
@kernel guarded_cdf(x::Float64, a::Float64, b::Float64) = begin
    result = x <= 0 ? 0.0 : normal(a, b).cdf(log(x))
end
@kernel discretised(edges::Vector{Float64}, a::Float64, b::Float64) = begin
    masses = plate(edges) do edge
        lognormal(a, b).cdf(edge + 1) - lognormal(a, b).cdf(edge)
    end
    result = sum(masses)
end

@testset "Normal, lognormal, Weibull and gamma CDFs through C++" begin
    wants = (:normal_cdf, :lognormal_cdf, :lognormal_ccdf, :weibull_cdf)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        native = Dict(want => prepare(cdfs; want) for want in wants)
        gamma_wants = (:gamma_cdf, :gamma_ccdf, :gamma_logcdf, :gamma_logccdf)
        gamma_native = Dict(want => prepare(gamma_cdfs; want) for want in gamma_wants)
        total = prepare(discretised; want = :result)
        for runtime in (:exceptions, :portable)
            source = join(cpp_source(cdfs; want, name = Symbol(:cdf_, want), runtime) for want in wants) *
                join(cpp_source(gamma_cdfs; want, name = Symbol(:cdf_, want), runtime) for want in gamma_wants) *
                cpp_source(guarded_cdf; want = :result, name = :cdf_guarded, runtime) *
                cpp_source(discretised; want = :result, name = :cdf_discretised, runtime)
            # The plate over a runtime vector stays one loop.
            @test occursin("for (", source)
            mktempdir() do dir
                file = joinpath(dir, "cdfs.cpp"); library = joinpath(dir, "cdfs." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    out = Ref(0.0)
                    for want in wants
                        fn = Libdl.dlsym(handle, Symbol(:cdf_, want))
                        scalar(x, a, b) = if runtime === :portable
                            @test ccall(fn, Cint, (Cdouble, Cdouble, Cdouble, Ref{Cdouble}), x, a, b, out) == 0
                            out[]
                        else
                            ccall(fn, Cdouble, (Cdouble, Cdouble, Cdouble), x, a, b)
                        end
                        for x in (1e-3, 0.1, 1.0, 2.5, 30.0, 400.0), a in (0.3, 1.6), b in (0.2, 0.8, 2.0)
                            # The C library and SpecialFunctions round independently.
                            @test scalar(x, a, b) ≈ native[want](x, a, b) rtol = 1e-14 atol = 0
                        end
                        # Exact values at and beyond each law's support boundary.
                        for x in (want === :normal_cdf ? (-Inf, Inf) : (0.0, -1.0, Inf))
                            @test isequal(scalar(x, 0.3, 0.8), native[want](x, 0.3, 0.8))
                        end
                    end
                    for want in gamma_wants
                        fn = Libdl.dlsym(handle, Symbol(:cdf_, want))
                        scalar(x, a, b) = if runtime === :portable
                            @test ccall(fn, Cint, (Cdouble, Cdouble, Cdouble, Ref{Cdouble}), x, a, b, out) == 0
                            out[]
                        else
                            ccall(fn, Cdouble, (Cdouble, Cdouble, Cdouble), x, a, b)
                        end
                        # Shape a (integers and half-integers included) and rate b;
                        # the emitted C++ computes the incomplete gamma function with
                        # RK's own loops, native Julia with SpecialFunctions.
                        for a in (0.5, 1.0, 1.38, 2.5, 7.0, 31.0), b in (0.39, 4.0), ratio in (0.05, 0.7, 1.0, 1.5, 8.0)
                            x = ratio * a / b
                            @test scalar(x, a, b) ≈ gamma_native[want](x, a, b) rtol = 1e-11 atol = 1e-11
                        end
                        for x in (0.0, -1.0, Inf)
                            @test isequal(scalar(x, 2.5, 0.39), gamma_native[want](x, 2.5, 0.39))
                        end
                    end
                    let fn = Libdl.dlsym(handle, :cdf_guarded), guarded = prepare(guarded_cdf; want = :result)
                        for x in (-1.0, 0.0, 1e-3, 1.0, 30.0), a in (0.3, 1.6), b in (0.2, 2.0)
                            actual = if runtime === :portable
                                @test ccall(fn, Cint, (Cdouble, Cdouble, Cdouble, Ref{Cdouble}), x, a, b, out) == 0
                                out[]
                            else
                                ccall(fn, Cdouble, (Cdouble, Cdouble, Cdouble), x, a, b)
                            end
                            @test actual ≈ guarded(x, a, b) rtol = 1e-14 atol = 0
                        end
                    end
                    fn = Libdl.dlsym(handle, :cdf_discretised)
                    for n in (0, 1, 16)
                        edges = Float64[i - 1 for i in 1:n]; saved = copy(edges)
                        actual = if runtime === :portable
                            @test ccall(fn, Cint, (Ptr{Cdouble}, Int64, Cdouble, Cdouble, Ref{Cdouble}),
                                        edges, n, 1.6, 0.4, out) == 0
                            out[]
                        else
                            ccall(fn, Cdouble, (Ptr{Cdouble}, Int64, Cdouble, Cdouble), edges, n, 1.6, 0.4)
                        end
                        @test actual ≈ total(edges, 1.6, 0.4) rtol = 1e-14 atol = 1e-15
                        @test edges == saved
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
