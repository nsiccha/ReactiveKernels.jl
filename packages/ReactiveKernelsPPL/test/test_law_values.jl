using ReactiveKernels, ReactiveKernelsPPL, Test, Libdl
using ReactiveKernels: cpp_source, cpp_header
using Distributions: Distributions, Normal, LogNormal, Gamma, Weibull, logpdf, cdf
using DifferentiationInterface: AutoEnzyme
import Enzyme
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

# A distribution passed to a function in a definition is RK's own law (snag
# `rkppl-keyword-di-acd8dcb2`, decision `1h2jmlk`): BayesianRegressionModels'
# daily delay masses, `censored_pmf(LogNormal(mu, sigma); D = 15)`, written by
# hand in `@rkppl`. Natively, in `jax_source` and in `cpp_source` the function
# receives the law's value and reads it through its endpoints.

# A stand-in for the delay masses: day k's share of the first D days, called
# with a keyword as BRM's `censored_pmf` is.
@traceable function law_value_pmf(d; D::Int)
    p = fill(0.0, D)
    total = d.cdf(D + 0.5) - d.cdf(0.5)
    for k in 1:D
        p[k] = (d.cdf(k + 0.5) - d.cdf(k - 0.5)) / total
    end
    p
end

const LAW_VALUE_LOGNORMAL = @rkppl begin
    mu ~ Normal(1.5, 0.5)
    sigma ~ LogNormal(-0.9, 0.3)
    pmf = law_value_pmf(LogNormal(mu, sigma); D = 15)
    y .~ Normal.(pmf, 0.01)
end
const LAW_VALUE_GAMMA = @rkppl begin
    k ~ LogNormal(0.5, 0.3)
    theta ~ LogNormal(0.7, 0.3)
    pmf = law_value_pmf(Gamma(k, theta); D = 15)
    y .~ Normal.(pmf, 0.01)
end
const LAW_VALUE_WEIBULL = @rkppl begin
    k ~ LogNormal(0.5, 0.3)
    lambda ~ LogNormal(1.5, 0.3)
    pmf = law_value_pmf(Weibull(k, lambda); D = 15)
    y .~ Normal.(pmf, 0.01)
end
# A function of a law that is the law's endpoint: `normal(mu, 1.0).logpdf(x)`.
const LAW_VALUE_ENDPOINT = @rkppl begin
    mu ~ Normal(0, 1)
    lp = logpdf(LogNormal(mu, 0.5), 2.0) + cdf(Gamma(2.0, mu^2 + 1), 1.5) + logpdf(Normal(mu, 2.0), 0.3)
    y .~ Normal.(mu, 1)
end
# A definition holding a law: a function receives it, and Distributions'
# functions of it call its endpoints.
const LAW_VALUE_DEFINED = @rkppl begin
    mu ~ Normal(1.5, 0.5)
    d = LogNormal(mu, 0.5)
    pmf = law_value_pmf(d; D = 15)
    lp = logpdf(d, 2.0) + cdf(d, 1.5)
    y .~ Normal.(pmf, 0.01)
end
# A name holding a law as a sampling right side: its `logpdf` endpoint.
const LAW_VALUE_SAMPLED = @rkppl begin
    mu ~ Normal(1.5, 0.5)
    d = LogNormal(mu, 0.5)
    w ~ d
end
# A plate cell: a local holding a law, and a law passed to a function.
const LAW_VALUE_PLATE = @rkppl begin
    mu ~ Normal(1.5, 0.5)
    @plate for i in eachindex(y)
        d = LogNormal(mu + x[i], 0.5)
        m[i] = law_value_pmf(d; D = 4)[1] + law_value_pmf(Gamma(2.0, exp(mu)); D = 4)[2] + logpdf(d, 2.0)
        y[i] ~ Normal(m[i], 1)
    end
end
const LAW_VALUE_X = [0.0, 0.3, -0.2]
law_value_plate(mu, x, y) = logpdf(Normal(1.5, 0.5), mu) + sum(eachindex(y)) do i
    d = LogNormal(mu + x[i], 0.5)
    m = law_value_reference(d, 4)[1] + law_value_reference(Gamma(2.0, exp(mu)), 4)[2] + logpdf(d, 2.0)
    logpdf(Normal(m, 1), y[i])
end

law_value_reference(law, D) =
    [(cdf(law, k + 0.5) - cdf(law, k - 0.5)) / (cdf(law, D + 0.5) - cdf(law, 0.5)) for k in 1:D]

const LAW_VALUE_CASES = (
    (LAW_VALUE_LOGNORMAL, nt -> LogNormal(nt.mu, nt.sigma)),
    (LAW_VALUE_GAMMA, nt -> Gamma(nt.k, nt.theta)),
    (LAW_VALUE_WEIBULL, nt -> Weibull(nt.k, nt.lambda)),
)
const LAW_VALUE_Y = collect(range(0.01, 0.2; length = 15))
# An unconstrained point: one coordinate, or several spread over [-0.2, 0.3].
law_value_point(n) = n == 1 ? [0.3] : collect(range(-0.2, 0.3; length = n))
# Each model the emitters translate, with its inputs and observations.
const LAW_VALUE_EMITTED = (
    (LAW_VALUE_LOGNORMAL, (;), (; y = LAW_VALUE_Y)),
    (LAW_VALUE_GAMMA, (;), (; y = LAW_VALUE_Y)),
    (LAW_VALUE_WEIBULL, (;), (; y = LAW_VALUE_Y)),
    (LAW_VALUE_DEFINED, (;), (; y = LAW_VALUE_Y)),
    (LAW_VALUE_SAMPLED, (;), (; w = 2.0)),
    (LAW_VALUE_PLATE, (; x = LAW_VALUE_X), (; y = [0.1, 0.4, -0.3])),
)

@testset "a distribution passed to a function is RK's law: native" begin
    for (model, law) in LAW_VALUE_CASES
        bound = model() | (; y = LAW_VALUE_Y)
        built = build_kernel(bound)
        u = law_value_point(built.layout.total)
        nt = constrain(built.layout, u)
        @test prepare_query(built, bound, (:pmf,))(u) ≈ law_value_reference(law(nt), 15)
        # Native evaluation's ordinary Enzyme reverse gradient.
        sampler = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
        g = similar(u)
        value, _ = sampler_value_and_gradient!(sampler, g, u)
        native = prepare_query(built, bound, :sampler)
        @test value ≈ native(u)
        @test g ≈ [(native(u + 1e-6 .* (1:length(u) .== i)) -
                    native(u - 1e-6 .* (1:length(u) .== i))) / 2e-6 for i in eachindex(u)] rtol = 1e-5
    end
    bound = LAW_VALUE_ENDPOINT() | (; y = [0.3, -0.2])
    built = build_kernel(bound)
    for u in ([0.4], [-1.1])
        mu = only(u)
        @test prepare_query(built, bound, (:lp,))(u) ≈
            logpdf(LogNormal(mu, 0.5), 2.0) + cdf(Gamma(2.0, mu^2 + 1), 1.5) + logpdf(Normal(mu, 2.0), 0.3)
    end
    bound = LAW_VALUE_DEFINED() | (; y = LAW_VALUE_Y)
    built = build_kernel(bound)
    for u in ([0.4], [-1.1])
        law = LogNormal(only(u), 0.5)
        @test prepare_query(built, bound, (:pmf,))(u) ≈ law_value_reference(law, 15)
        @test prepare_query(built, bound, (:lp,))(u) ≈ logpdf(law, 2.0) + cdf(law, 1.5)
    end
    bound = LAW_VALUE_SAMPLED() | (; w = 2.0)
    built = build_kernel(bound)
    for u in ([0.4], [-1.1])
        mu = only(u)
        @test prepare_query(built, bound, :sampler)(u) ≈
            logpdf(Normal(1.5, 0.5), mu) + logpdf(LogNormal(mu, 0.5), 2.0)
    end
    y = [0.1, 0.4, -0.3]
    bound = LAW_VALUE_PLATE(; x = LAW_VALUE_X) | (; y)
    built = build_kernel(bound)
    for u in ([0.4], [-1.1])
        @test prepare_query(built, bound, :sampler)(u) ≈ law_value_plate(only(u), LAW_VALUE_X, y)
    end
end

@testset "a distribution passed to a function is RK's law: jax_source" begin
    for (model, inputs, observed) in LAW_VALUE_EMITTED
        bound = model(; inputs...) | observed
        built = build_kernel(bound)
        src = jax_source(built, bound)
        if !rk_jax_available()
            @test_skip false
            continue
        end
        names = first.(only(f for f in src.functions if f.name == "prepare_data").inputs)
        args = Tuple(getproperty((; inputs..., observed...), Symbol(name)) for name in names)
        u = law_value_point(built.layout.total)
        native = prepare_query(built, bound, :sampler)
        got = rk_jax_evaluate(src, :log_density, (u, args...); grad = true, prepare = :arguments)
        @test got.value ≈ native(u) rtol = 1e-10
        difference = [(native(u + 1e-6 .* (1:length(u) .== i)) -
                       native(u - 1e-6 .* (1:length(u) .== i))) / 2e-6 for i in eachindex(u)]
        @test got.grad ≈ difference rtol = 1e-5
    end
end

@testset "a distribution passed to a function is RK's law: cpp_source" begin
    sources = String[]
    models = (LAW_VALUE_LOGNORMAL, LAW_VALUE_GAMMA, LAW_VALUE_WEIBULL, LAW_VALUE_DEFINED)
    for (i, model) in enumerate(models)
        bound = model() | (; y = LAW_VALUE_Y)
        built = build_kernel(bound)
        name = Symbol(:law_value_lp_, i)
        @test occursin("int $name(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
                       "const double* rk_y_data, int64_t rk_y_size, double* rk_result_data);",
                       cpp_header(built, bound; name))
        push!(sources, cpp_source(built, bound; name))
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "laws.cpp"), joinpath(dir, "laws." * Libdl.dlext)
            write(file, join(sources, "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                for (i, model) in enumerate(models)
                    bound = model() | (; y = LAW_VALUE_Y)
                    built = build_kernel(bound)
                    u = law_value_point(built.layout.total)
                    value = Ref(NaN)
                    @test ccall(Libdl.dlsym(handle, Symbol(:law_value_lp_, i)), Cint,
                        (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                        u, length(u), LAW_VALUE_Y, length(LAW_VALUE_Y), value) == 0
                    @test value[] ≈ prepare_query(built, bound, :sampler)(u) rtol = 1e-12
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end
