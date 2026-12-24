module CppCdfTests

using Test, Libdl, ReactiveKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal, lognormal, weibull, gamma
import SpecialFunctions
include("../../../test/cpp_test_helpers.jl")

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
# The log CDFs compute the normal's lower tail as log(erfcx(w)) - w^2 - log(2),
# so they reach `erfcx` in C++ (RK 0.1.665+).
@kernel logcdfs(x::Float64, a::Float64, b::Float64) = begin
    normal_logcdf = normal(a, b).logcdf(x)
    normal_logccdf = normal(a, b).logccdf(x)
    lognormal_logcdf = lognormal(a, b).logcdf(x)
    lognormal_logccdf = lognormal(a, b).logccdf(x)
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
        header = "boost/math/special_functions/digamma.hpp"
        boost_flags, boost = cpp_boost(header; compiler)
        boost || @test_skip cpp_boost_skip(header)
        for runtime in (:exceptions, :portable)
            gamma_sources = Dict(want => cpp_source(gamma_cdfs; want, name = Symbol(:cdf_, want), runtime) for want in gamma_wants)
            # Without Boost, the results whose C++ includes it are left out.
            gamma_here = filter(want -> boost || !occursin(header, gamma_sources[want]), gamma_wants)
            source = join(cpp_source(cdfs; want, name = Symbol(:cdf_, want), runtime) for want in wants) *
                join(gamma_sources[want] for want in gamma_here) *
                cpp_source(guarded_cdf; want = :result, name = :cdf_guarded, runtime) *
                cpp_source(discretised; want = :result, name = :cdf_discretised, runtime)
            # The plate over a runtime vector stays one loop.
            @test occursin("for (", source)
            mktempdir() do dir
                file = joinpath(dir, "cdfs.cpp"); library = joinpath(dir, "cdfs." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"; boost_flags] : boost_flags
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
                    for want in gamma_here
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


const LOG_WANTS = (:normal_logcdf, :normal_logccdf, :lognormal_logcdf, :lognormal_logccdf)

function log_scalar(fn, x, a, b, portable)
    portable || return ccall(fn, Cdouble, (Cdouble, Cdouble, Cdouble), x, a, b)
    out = Ref(-7.0)
    @test ccall(fn, Cint, (Cdouble, Cdouble, Cdouble, Ref{Cdouble}), x, a, b, out) == 0
    out[]
end

# Far into both tails of the normal, where its log CDFs read erfcx, and over
# the lognormal's support.
log_points(want) = startswith(String(want), "normal") ?
    (-400.0, -40.0, -5.0, -1.0, 0.0, 0.3, 1.0, 5.0, 40.0, 400.0) :
    (1e-300, 1e-3, 0.1, 1.0, 2.5, 30.0, 1e10)

const LOG_SCALE_INPUTS = (:x, :location, :log_scale)
const EDGE = log(floatmax(Float64))
const LOG_SCALE_POINTS = [
    (0.8, -0.1, 0.3), (1e-310, 0.0, -720.0), (-1e-310, 0.0, -720.0),
    (nextfloat(0.0), 0.0, -720.0), (-1.0, 0.0, 1500.0),
    ((0.25, 0.25, t) for t in (-1500.0, -800.0, 800.0, 1500.0))...,
    ((x, 0.0, t) for b in (prevfloat(EDGE), EDGE, nextfloat(EDGE))
        for t in (-b, b) for x in (0.0, t < 0 ? 1e-310 : 1e307))...,
]

@testset "Normal log density and normal and lognormal log CDFs through C++" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        native = Dict(want => prepare(logcdfs; want) for want in LOG_WANTS)
        density = prepare(normal.logpdf; have = LOG_SCALE_INPUTS, want = :logpdf)
        for runtime in (:exceptions, :portable)
            source = join(cpp_source(logcdfs; want, name = Symbol(:log_, want), runtime) for want in LOG_WANTS)
            source *= cpp_source(normal.logpdf; have = LOG_SCALE_INPUTS, want = :logpdf, name = :normal_lp, runtime)
            @test occursin("rk_cpp::faddeeva::erfcx(", source)
            mktempdir() do dir
                file = joinpath(dir, "logcdfs.cpp"); library = joinpath(dir, "logcdfs." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    lp = Libdl.dlsym(handle, :normal_lp)
                    for (x, a, t) in LOG_SCALE_POINTS
                        @test log_scalar(lp, x, a, t, runtime === :portable) ≈ density(x, a, t) rtol = 1e-14 atol = 0
                    end
                    for want in LOG_WANTS
                        fn = Libdl.dlsym(handle, Symbol(:log_, want))
                        portable = runtime === :portable
                        for x in log_points(want), a in (0.3, -1.6), b in (0.2, 2.0)
                            # The C library's erfc and SpecialFunctions' round
                            # independently; erfcx is the same function's code.
                            @test log_scalar(fn, x, a, b, portable) ≈ native[want](x, a, b) rtol = 1e-14 atol = 0
                        end
                        for x in (startswith(String(want), "normal") ? (-Inf, Inf) : (0.0, -1.0, Inf))
                            @test isequal(log_scalar(fn, x, 0.3, 0.8, portable), native[want](x, 0.3, 0.8))
                        end
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

# The normal log CDFs' partials in the location, scale and observation, from
# their rule's generated C++ adapter through static Enzyme, against the closed
# forms at 256 bits: d/dx log Phi(z) = phi(z) / (b Phi(z)) with z = (x - a)/b.
function normal_log_partials(want, x, a, b)
    setprecision(BigFloat, 256) do
        z = (big(x) - a) / b
        tail = want === :normal_logcdf ? SpecialFunctions.erfc(-z / sqrt(big(2))) / 2 :
            SpecialFunctions.erfc(z / sqrt(big(2))) / 2
        dx = exp(-z^2 / 2) / (sqrt(2 * big(π)) * b * tail) * (want === :normal_logcdf ? 1 : -1)
        Float64.((dx, -dx, -z * dx))
    end
end

# The reciprocal can overflow Float64 even when the log density and its
# log-scale partial are finite. Round each reference result independently.
function normal_log_scale_partials(x, a, t)
    setprecision(BigFloat, 256) do
        reciprocal = exp(-big(t))
        z = (big(x) - a) * reciprocal
        dx = -z * reciprocal
        Float64.((-log(2 * big(π)) / 2 - t - z^2 / 2, dx, -dx, z^2 - 1))
    end
end

function log_gradient(fn, x, a, b)
    value, dx, da, db = Ref(1.0), Ref(1.0), Ref(1.0), Ref(1.0)
    @test ccall(fn, Cint, (Cdouble, Cdouble, Cdouble, Ref{Cdouble}, Ref{Cdouble}, Ref{Cdouble},
                           Ref{Cdouble}), x, a, b, value, dx, da, db) == 0
    (value[], dx[], da[], db[])
end

@testset "Normal log density and log CDF partials through static Enzyme" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
    else
        wants = (:normal_logcdf, :normal_logccdf)
        mktempdir() do dir
            source = joinpath(dir, "partials.cpp")
            primal, reverse, library = source * ".ll", source * ".bc", source * "." * Libdl.dlext
            cdfs = join(cpp_source(logcdfs; want, name = Symbol(:log_, want), gradient = (:x, :a, :b),
                                   runtime = :portable) for want in wants)
            density = cpp_source(normal.logpdf; have = LOG_SCALE_INPUTS, want = :logpdf, name = :normal_lp,
                                 gradient = LOG_SCALE_INPUTS, runtime = :portable)
            write(source, cdfs, density)
            run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $source -o $primal`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end $primal -o $reverse`)
            run(`$clang -O2 -shared -fPIC $reverse -o $library`)
            handle = Libdl.dlopen(library)
            try
                lp = Libdl.dlsym(handle, :normal_lp_gradient)
                @testset "log density at ($x, $a, $t)" for (x, a, t) in LOG_SCALE_POINTS
                    actual = log_gradient(lp, x, a, t)
                    expected = normal_log_scale_partials(x, a, t)
                    for i in eachindex(actual)
                        @test actual[i] ≈ expected[i] rtol = 1e-13 atol = 0
                    end
                end
                for want in wants
                    fn = Libdl.dlsym(handle, Symbol(:log_, want, :_gradient))
                    native = prepare(logcdfs; want)
                    @testset "$want at $x" for x in (-400.0, -40.0, -5.0, -1.0, 0.0, 1.0, 5.0, 40.0, 400.0)
                        value, dx, da, db = log_gradient(fn, x, 0.3, 2.0)
                        @test value ≈ native(x, 0.3, 2.0) rtol = 1e-14 atol = 0
                        expected = normal_log_partials(want, x, 0.3, 2.0)
                        @test dx ≈ expected[1] rtol = 1e-13 atol = 0
                        @test da ≈ expected[2] rtol = 1e-13 atol = 0
                        @test db ≈ expected[3] rtol = 1e-13 atol = 1e-300
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
