module TailBoundaryTests
# Where x is infinite or outside a law's support, its probability tails are
# constant in x and in every parameter, so their ordinary reverse gradient is
# zero. Each endpoint returns that constant from a lazy arm before any
# arithmetic with an infinite slope (snag lognormal-cdf-sc-5f98e4a8: an
# infinite standardized value times a zero density gave a NaN scale gradient).
using Test, ReactiveKernels, ReactiveKernelsCpp, Libdl
import Enzyme
import ReactiveKernelsDistributionKernels.DistributionKernelSources as S

const TAILS = (:cdf, :ccdf, :logcdf, :logccdf)
const PROBABILITIES = (:cdf, :ccdf)
const POSITIVE = ((-Inf, -1.0, 0.0), (Inf,))

# (law, HAVE names after x, parameters, (points below the support, points
# above it), endpoints)
const LAWS = (
    (:normal, (:location, :scale), (0.3, 0.8), ((-Inf,), (Inf,)), TAILS),
    (:cauchy, (:location, :scale), (0.3, 0.8), ((-Inf,), (Inf,)), TAILS),
    (:laplace, (:location, :scale), (0.3, 0.8), ((-Inf,), (Inf,)), TAILS),
    (:logistic, (:location, :scale), (0.3, 0.8), ((-Inf,), (Inf,)), TAILS),
    (:student_t, (:nu, :location, :scale), (3.5, 0.3, 0.8), ((-Inf,), (Inf,)), TAILS),
    (:gumbel, (:location, :scale), (0.3, 0.8), ((-Inf,), (Inf,)), TAILS),
    (:lognormal, (:location, :scale), (0.3, 0.8), POSITIVE, TAILS),
    # x = 0 is in the exponential's support, where the density is 1 / scale.
    (:exponential, (:scale,), (0.8,), ((-Inf, -1.0), (Inf,)), TAILS),
    (:weibull, (:k, :theta), (1.7, 0.8), POSITIVE, TAILS),
    (:gamma, (:shape, :rate), (1.7, 0.8), POSITIVE, TAILS),
    (:inverse_gamma, (:shape, :scale), (1.7, 0.8), POSITIVE, TAILS),
    (:rayleigh, (:scale,), (0.8,), POSITIVE, TAILS),
    (:chi, (:nu,), (2.5,), POSITIVE, TAILS),
    (:chi_squared, (:nu,), (2.5,), POSITIVE, TAILS),
    (:inverse_gaussian, (:mu, :lambda), (1.3, 0.8), POSITIVE, TAILS),
    (:beta_prime, (:alpha, :beta), (1.7, 2.3), POSITIVE, TAILS),
    (:f_dist, (:nu1, :nu2), (3.0, 5.0), POSITIVE, TAILS),
    (:beta, (:a, :b), (1.7, 2.3), ((-Inf, -1.0, 0.0), (1.0, 2.0, Inf)), PROBABILITIES),
    (:uniform, (:lower, :upper), (0.3, 1.8), ((-Inf, 0.0), (2.0, Inf)), PROBABILITIES),
)
const BOUNDARY = (cdf = (0.0, 1.0), ccdf = (1.0, 0.0),
                  logcdf = (-Inf, 0.0), logccdf = (0.0, -Inf))

@testset "tail endpoints at infinity and outside the support" begin
    for (name, haves, params, (below, above), endpoints) in LAWS, endpoint in endpoints
        law = getproperty(S, name)
        f = prepare(getproperty(law, endpoint); have = (:x, haves...), want = endpoint)
        @testset "$name $endpoint at x = $x" for x in (below..., above...)
            @test f(x, params...) == BOUNDARY[endpoint][x in above ? 2 : 1]
            gradient = only(Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active,
                Enzyme.Active(x), Enzyme.Active.(params)...))
            @test all(iszero, gradient)
        end
    end
end

# At a finite x outside a law's support its log density is the constant -Inf,
# so its ordinary reverse gradient is zero. A mixture weighs each component's
# slope by that component's weight, which is zero where the component's
# density is: an infinite slope gave 0 * Inf = NaN. The lognormal passed
# log(x) = -Inf to the normal law, whose standardized value has an infinite
# slope in the location and scale.
const OUTSIDE = (
    (:lognormal, (:location, :scale), (0.3, 0.8), (-1.0, -0.0, 0.0)),
    (:exponential, (:scale,), (0.8,), (-1.0,)),
    (:weibull, (:k, :theta), (1.7, 0.8), (-1.0,)),
    (:gamma, (:shape, :rate), (1.7, 0.8), (-1.0,)),
    (:inverse_gamma, (:shape, :scale), (1.7, 0.8), (-1.0, 0.0)),
    (:rayleigh, (:scale,), (0.8,), (-1.0,)),
    (:chi, (:nu,), (2.5,), (-1.0,)),
    (:chi_squared, (:nu,), (2.5,), (-1.0,)),
    (:inverse_gaussian, (:mu, :lambda), (1.3, 0.8), (-1.0, 0.0)),
    (:beta_prime, (:alpha, :beta), (1.7, 2.3), (-1.0,)),
    (:f_dist, (:nu1, :nu2), (3.0, 5.0), (-1.0,)),
    (:beta, (:a, :b), (1.7, 2.3), (-1.0, 2.0)),
    (:uniform, (:lower, :upper), (0.3, 1.8), (0.0, 2.0)),
)

@testset "log densities outside the support" begin
    for (name, haves, params, points) in OUTSIDE
        f = prepare(getproperty(S, name).logpdf; have = (:x, haves...), want = :logpdf)
        @testset "$name logpdf at x = $x" for x in points
            @test f(x, params...) == -Inf
            gradient = only(Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active,
                Enzyme.Active(x), Enzyme.Active.(params)...))
            @test all(iszero, gradient)
        end
    end
    # A zero-scale normal law is +Inf at its location, so the lognormal cannot
    # take its -Inf off the support from arithmetic on a placeholder log(x):
    # at location 0 that would be Inf - Inf. Its value there is -Inf as well.
    f = prepare(S.lognormal.logpdf; have = (:x, :location, :scale), want = :logpdf)
    @testset "lognormal(0, 0) logpdf at x = $x" for x in (-Inf, -1.0, -0.0, 0.0)
        @test f(x, 0.0, 0.0) == -Inf
    end
    @test f(1.0, 0.0, 0.0) == Inf
    @test f(2.0, 0.0, 0.0) == -Inf
end

# `log(-expm1(-u))` rounds to zero once exp(-u) is below half an ulp of one;
# `log1mexp(-u)` keeps the relative accuracy of a log probability near zero.
# Rounding u itself costs a relative error of about u * eps in exp(-u), so the
# tolerance grows with u; the former formula was off by up to 100%.
const UPPER_TAILS = (
    (S.weibull, (:k, :theta), (1.0, 11.0), x -> big(x) / 11),
    (S.weibull, (:k, :theta), (2.3, 3.0), x -> (big(x) / 3)^big(2.3)),
    (S.exponential, (:scale,), (11.0,), x -> big(x) / 11),
)
const TAIL_POINTS = (1e-3, 0.5, 7.0, 30.0, 400.0, 700.0)
log_cdf_reference(u) = Float64(setprecision(() -> log1p(-exp(-u)), BigFloat, 512))
tail_rtol(u) = 8eps() * max(1.0, Float64(u))

@testset "upper-tail log CDF keeps its relative accuracy" begin
    for (law, haves, params, u) in UPPER_TAILS
        f = prepare(law.logcdf; have = (:x, haves...), want = :logcdf)
        for x in TAIL_POINTS
            @test f(x, params...) ≈ log_cdf_reference(u(x)) rtol = tail_rtol(u(x))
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
                            ccall(fn, Cint, (Cdouble, Cdouble, Ref{Cdouble}), x, params[1], out) :
                            ccall(fn, Cint, (Cdouble, Cdouble, Cdouble, Ref{Cdouble}),
                                  x, params[1], params[2], out)
                        @test status == 0
                        if x <= 0
                            @test out[] === -Inf
                        elseif x == Inf
                            @test out[] === 0.0
                        else
                            @test out[] ≈ log_cdf_reference(u(x)) rtol = tail_rtol(u(x))
                        end
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "a certain success, and a 1 x 1 correlation factor" begin
    @test S.geometric(1.0).logpdf(0) == 0
    @test S.geometric(1.0).logpdf(1) == -Inf
    @test S.binomial(10, 1e-17).ccdf(0) ≈ 1e-16 rtol = 1e-14
    @test S.binomial(10, 1e-17).cdf(0) == 1 - 1e-16
    @test S.binomial(10, 0.3).cdf(3) ≈ sum(binomial(10, k) * 0.3^k * 0.7^(10 - k) for k in 0:3) rtol = 1e-14
    for p in (0.1, 0.5, 0.9)
        @test S.standard_student_t(Inf).quantile(p) == S.standard_normal.quantile(p)
        @test S.standard_student_t(4.0).cdf(S.standard_student_t(4.0).quantile(p)) ≈ p rtol = 1e-12
    end
    @test S.geometric(0.25).logpdf(3) ≈ log(0.25) + 3 * log(0.75)
    for eta in (0.3, 0.5, 1.0, 2.5)
        @test S.lkj_corr_cholesky(eta).logpdf([1.0;;]) == 0
    end
end
end
