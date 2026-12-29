module KernelObjectValuesTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source
using ReactiveKernelsDistributionKernels.DistributionKernelSources: lognormal, gamma, weibull, normal
import Distributions, Enzyme, MutatingFunctions
using DifferentiationInterface: AutoEnzyme

isdefined(@__MODULE__, :rk_jax_available) || include("../../ReactiveKernelsJAX/test/jax_python.jl")

# A law built in a function, and in the cells of a plate over the columns of a matrix.
law_in_a_function(a, b, x) = normal(a, b).logpdf(x)
law_with_dots(a, b, x) = sum(normal(a, b).logpdf.(x))
law_many_times(a, b, x) = (t = 0.0; for v in x; t += normal(a, b).logpdf(v); end; t)
law_bytes(a, b, x) = @allocated law_many_times(a, b, x)
@kernel law_of_columns(q::Vector{Float64}, X::Matrix{Float64}, y::Vector{Int}) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A), y) do column, k
        sum(normal(q[2] * k, 1.5).logpdf.(column))
    end)
end

# A distribution law passed to a function as a value (snag
# `rkppl-keyword-di-acd8dcb2`, decision `1h2jmlk`): BayesianRegressionModels'
# delay masses take the law of a delay and read it through its CDF.

# The probability of each day 1..n, from the law's CDF.
@traceable function law_day_masses(d, n::Int)
    y = fill(0.0, n)
    for k in 1:n
        y[k] = d.cdf(k + 0.5) - d.cdf(k - 0.5)
    end
    y
end
# A method per law, reading the parameters it is bound with: the log median.
@traceable law_log_median(d::KernelObjectValue{typeof(lognormal)}) = d.location
@traceable law_log_median(d::KernelObjectValue{typeof(weibull)}) = log(d.theta) + log(log(2.0)) / d.k

@kernel law_value_lognormal(mu::Float64, sigma::Float64, n::Int) = begin
    d = lognormal(mu, sigma)
    masses = law_day_masses(d, n)
    total = sum(masses) + law_log_median(d) * d.scale
    return total
end
@kernel law_value_weibull(k::Float64, theta::Float64, n::Int) = begin
    d = weibull(k, theta)
    total = sum(law_day_masses(d, n)) + law_log_median(d)
    return total
end
# A named binding: Gamma by its scale, where the authored parameter is the rate.
@kernel law_value_gamma(shape::Float64, scale::Float64, n::Int) = begin
    d = gamma(; shape = shape, scale = scale)
    total = sum(law_day_masses(d, n))
    return total
end

reference_total(law, n) = Distributions.cdf(law, n + 0.5) - Distributions.cdf(law, 0.5)
expected_lognormal(mu, sigma, n) = reference_total(Distributions.LogNormal(mu, sigma), n) + mu * sigma
expected_weibull(k, theta, n) =
    reference_total(Distributions.Weibull(k, theta), n) + log(theta) + log(log(2.0)) / k
expected_gamma(shape, scale, n) = reference_total(Distributions.Gamma(shape, scale), n)

const CASES = (
    (law_value_lognormal, expected_lognormal, (0.8, 0.6), (:mu, :sigma, :n)),
    (law_value_weibull, expected_weibull, (1.7, 3.0), (:k, :theta, :n)),
    (law_value_gamma, expected_gamma, (2.5, 1.5), (:shape, :scale, :n)),
)

@testset "a kernel object called with values is a value functions take" begin
    d = @inferred lognormal(1.0, 0.5)
    @test d isa KernelObjectValue{typeof(lognormal)}
    @test (d.location, d.scale) === (1.0, 0.5)
    @test d.parameters === (location = 1.0, scale = 0.5)
    # The value is the record of its parameters; the object is its type.
    @test isbits(d) && d.object === lognormal
    @test :location in propertynames(d) && :cdf in propertynames(d)
    # The endpoint compiles for the value's type: no kernel is looked up.
    @test @inferred(d.cdf(2.0)) ≈ Distributions.cdf(Distributions.LogNormal(1.0, 0.5), 2.0)
    @test @inferred(law_day_masses(d, 3)) isa Vector{Float64}
    @test d.logpdf(2.0) ≈ Distributions.logpdf(Distributions.LogNormal(1.0, 0.5), 2.0)
    @test d.quantile(0.3) ≈ Distributions.quantile(Distributions.LogNormal(1.0, 0.5), 0.3)
    g = gamma(; shape = 2.5, scale = 1.5)
    @test (g.shape, g.scale) === (2.5, 1.5)
    @test g.cdf(3.0) ≈ Distributions.cdf(Distributions.Gamma(2.5, 1.5), 3.0)
    @test gamma(2.5, 1 / 1.5).cdf(3.0) ≈ g.cdf(3.0)
    # A specialization (`normal = location_scale(standard_normal)`): its bound
    # kernel port is not a parameter, and its endpoints compile for its type.
    z = @inferred normal(0.5, 2.0)
    @test z.parameters === (location = 0.5, scale = 2.0)
    @test @inferred(z.logpdf(1.0)) ≈ Distributions.logpdf(Distributions.Normal(0.5, 2.0), 1.0)
    @test z.cdf(1.0) ≈ Distributions.cdf(Distributions.Normal(0.5, 2.0), 1.0)
    @test weibull(1.7, 3.0).ccdf(2.0) ≈ Distributions.ccdf(Distributions.Weibull(1.7, 3.0), 2.0)
    # The method of the law's type.
    @test law_log_median(d) == 1.0
    @test law_log_median(weibull(1.7, 3.0)) ≈ log(Distributions.median(Distributions.Weibull(1.7, 3.0)))
    @test_throws MethodError law_log_median(g)
    @test sprint(show, d) == "lognormal(; location = 1.0, scale = 0.5)"
    @test_throws ArgumentError lognormal(1.0)
    @test_throws ArgumentError d.nonsense(1.0)
    # A graph view stays a graph view.
    @test lognormal(; want = :cdf) isa KernelSpec

    # Reverse-mode Enzyme through the parameters, the endpoint and the method.
    f(mu) = sum(law_day_masses(lognormal(mu, 0.6), 6)) + law_log_median(lognormal(mu, 0.6))
    h = 1e-6
    @test only(Enzyme.gradient(Enzyme.Reverse, f, 0.8)) ≈ (f(0.8 + h) - f(0.8 - h)) / 2h rtol = 1e-6

    for (kernel, expected, params, _) in CASES, n in (1, 6)
        @test prepare(kernel; want = :total)(params..., n) ≈ expected(params..., n)
    end
end

@testset "a law built from values has a known type" begin
    x = [0.5, 1.0, 4.0]
    law = Distributions.Normal(0.5, 2.0)
    @test @inferred(law_in_a_function(0.5, 2.0, 1.0)) ≈ Distributions.logpdf(law, 1.0)
    @test @inferred(law_with_dots(0.5, 2.0, x)) ≈ sum(Distributions.logpdf.(law, x))
    @test law_with_dots(0.5, 2.0, Float64[]) === 0.0
    @test @inferred(law_many_times(0.5, 2.0, x)) ≈ sum(Distributions.logpdf.(law, x))
    @test iszero(law_bytes(0.5, 2.0, x)) || iszero(law_bytes(0.5, 2.0, x))
    f = @test_logs min_level = Base.CoreLogging.Warn prepare(extract(law_of_columns; want = :lp))
    g = ad_value_and_gradient_kernel(law_of_columns, AutoEnzyme(); active = :q, want = :lp)
    q = [0.3, -0.4]
    for (rows, columns) in ((5, 4), (3, 0), (2, 1), (70, 3))
        X = Float64[sin(i + 2j) for i in 1:rows, j in 1:columns]
        y = Int[1 + j % rows for j in 1:columns]
        right(q) = sum(Float64[sum(Distributions.logpdf.(Distributions.Normal(q[2] * y[j], 1.5), q[1] .* X[:, j])) for j in 1:columns])
        @test f(q, X, y) ≈ right(q)
        value, slope = g(q, X, y)
        h = 1e-5
        @test value ≈ right(q)
        @test slope ≈ [(right(q .+ h .* e) - right(q .- h .* e)) / 2h for e in ([1, 0], [0, 1])] rtol = 1e-7
    end
end

@testset "jax_source: a law passed to a function" begin
    for (kernel, expected, params, names) in CASES
        # The first parameter is differentiated; the second and `n` are data.
        source = jax_source(kernel; types = NamedTuple{names}((Float64, Float64, Int)),
                            data = NamedTuple{names[2:3]}((params[2], 6)), functions = (value = :total,))
        # The law is a record while translating: no Python object holds it.
        @test !occursin("KernelObjectValue", string(source))
        rk_jax_available() || (@test_skip false; continue)
        result = rk_jax_evaluate(source, :value, (params..., 6); grad = :joint, prepare = :arguments)
        @test result.value ≈ expected(params..., 6)
        h = 1e-6
        slope = (expected(params[1] + h, params[2], 6) - expected(params[1] - h, params[2], 6)) / 2h
        @test result.grad ≈ slope rtol = 1e-5
    end
end

# An endpoint, or a function that a record holds, called with dots.
@kernel law_value_of_points(x::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    d = lognormal(mu, sigma)
    o = (; twice = v -> 2v, by = 3.0)
    total = sum(d.cdf.(x)) + o.by * sum(o.twice.(x))
    return total
end
@testset "jax_source: an endpoint of a law called with dots" begin
    x, mu, sigma = [0.5, 1.0, 4.0], 0.8, 0.6
    f = prepare(law_value_of_points; want = :total)
    law = Distributions.LogNormal(mu, sigma)
    @test f(x, mu, sigma) ≈ sum(Distributions.cdf.(law, x)) + 6sum(x)
    source = jax_source(law_value_of_points; functions = (value = :total,))
    if rk_jax_available()
        result = rk_jax_evaluate(source, :value, (x, mu, sigma); grad = true)
        @test result.value ≈ f(x, mu, sigma)
        @test result.grad ≈ Distributions.pdf.(law, x) .+ 6 rtol = 1e-8
    else
        @test_skip false
    end
end

function compiled(f, sources)
    compiler = Sys.which("c++")
    mktempdir() do dir
        file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(handle)
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "cpp_source: a law passed to a function" begin
    sources = [cpp_source(kernel; types = (Float64, Float64, Int64), want = :total,
                          name = Symbol(:law_, i)) for (i, (kernel, _, _, _)) in enumerate(CASES)]
    @test all(s -> !occursin("KernelObjectValue", s), sources)
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed to call the emitted functions"
    else
        compiled(sources) do handle
            for (i, (_, expected, params, _)) in enumerate(CASES), n in (1, 6)
                f = Libdl.dlsym(handle, Symbol(:law_, i))
                value = @eval ccall($f, Cdouble, (Cdouble, Cdouble, Int64), $(params[1]), $(params[2]), $n)
                @test value ≈ expected(params..., n)
            end
        end
    end
end

end
