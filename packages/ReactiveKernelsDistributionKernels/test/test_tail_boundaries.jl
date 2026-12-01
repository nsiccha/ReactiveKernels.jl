module TailBoundaryTests
# Where x is infinite or outside a law's support, its probability endpoints
# are constant in the parameters, so their ordinary reverse gradient is zero.
# Each endpoint returns that constant from a lazy arm before any arithmetic
# with an infinite slope (snag lognormal-cdf-sc-5f98e4a8: an infinite
# standardized value times a zero density gave a NaN scale gradient).
using Test, ReactiveKernels, Libdl
import Enzyme
import ReactiveKernelsDistributionKernels.DistributionKernelSources as S

# (name, HAVE names after x, parameter values, boundary points)
const LAWS = (
    (:normal, (:location, :scale), (0.3, 0.8), (-Inf, Inf)),
    (:cauchy, (:location, :scale), (0.3, 0.8), (-Inf, Inf)),
    (:laplace, (:location, :scale), (0.3, 0.8), (-Inf, Inf)),
    (:logistic, (:location, :scale), (0.3, 0.8), (-Inf, Inf)),
    (:lognormal, (:location, :scale), (0.3, 0.8), (-Inf, -1.0, 0.0, Inf)),
    (:exponential, (:scale,), (0.8,), (-Inf, -1.0, Inf)),
    (:weibull, (:k, :theta), (1.7, 0.8), (-Inf, -1.0, 0.0, Inf)),
)
const BOUNDARY = (cdf = (0.0, 1.0), ccdf = (1.0, 0.0),
                  logcdf = (-Inf, 0.0), logccdf = (0.0, -Inf))

@testset "tail endpoints at infinity and outside the support" begin
    for (name, haves, params, points) in LAWS, endpoint in keys(BOUNDARY)
        law = getproperty(S, name)
        f = prepare(getproperty(law, endpoint); have = (:x, haves...), want = endpoint)
        @testset "$name $endpoint at x = $x" for x in points
            below, above = BOUNDARY[endpoint]
            @test f(x, params...) === (x == Inf ? above : below)
            gradient = only(Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active,
                Enzyme.Active(x), Enzyme.Active.(params)...))
            @test all(iszero, gradient)
        end
    end
end

# `log(-expm1(-u))` rounds to zero once exp(-u) is below half an ulp of one;
# `log1mexp(-u)` keeps the relative accuracy of a log probability near zero.
const UPPER_TAILS = (
    (S.weibull, (:k, :theta), (1.0, 11.0), x -> big(x) / 11),
    (S.weibull, (:k, :theta), (2.3, 3.0), x -> (big(x) / 3)^big(2.3)),
    (S.exponential, (:scale,), (11.0,), x -> big(x) / 11),
)
const TAIL_POINTS = (1e-3, 0.5, 7.0, 30.0, 400.0, 700.0)
log_cdf_reference(u, x) = Float64(setprecision(() -> log(-expm1(-u(x))), BigFloat, 256))

@testset "upper-tail log CDF keeps its relative accuracy" begin
    for (law, haves, params, u) in UPPER_TAILS
        f = prepare(law.logcdf; have = (:x, haves...), want = :logcdf)
        for x in TAIL_POINTS
            @test f(x, params...) ≈ log_cdf_reference(u, x) rtol = 4eps()
        end
    end
end

# The same log CDFs through cpp_source, which writes log1mexp as the library's
# lazy choice of form.
@testset "upper-tail log CDF through C++" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        names = (:weibull_logcdf, :weibull_steep_logcdf, :exponential_logcdf)
        source = join((cpp_source(law.logcdf; have = (:x, haves...), want = :logcdf,
                                  name, runtime = :portable)
                       for ((law, haves), name) in zip(UPPER_TAILS, names)), "\n")
        mktempdir() do dir
            file = joinpath(dir, "tails.cpp"); library = joinpath(dir, "tails." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                for ((law, haves, params, u), name) in zip(UPPER_TAILS, names)
                    fn = Libdl.dlsym(handle, name)
                    out = Ref(0.0)
                    for x in (TAIL_POINTS..., 0.0, -1.0, Inf)
                        status = length(params) == 1 ?
                            ccall(fn, Cint, (Cdouble, Cdouble, Ref{Cdouble}), x, params..., out) :
                            ccall(fn, Cint, (Cdouble, Cdouble, Cdouble, Ref{Cdouble}), x, params..., out)
                        @test status == 0
                        if x <= 0
                            @test out[] === -Inf
                        elseif x == Inf
                            @test out[] === 0.0
                        else
                            @test out[] ≈ log_cdf_reference(u, x) rtol = 4eps()
                        end
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
