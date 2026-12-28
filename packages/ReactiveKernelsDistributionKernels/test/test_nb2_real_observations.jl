module NB2RealObservationTests

using Test, Libdl, ReactiveKernels, ReactiveKernelsCpp, ReactiveKernelsDistributionKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: negative_binomial2
using DifferentiationInterface: AutoEnzyme, gradient
import Distributions as D
import Enzyme, SpecialFunctions
include("../../ReactiveKernels/test/cpp_test_helpers.jl")

@kernel scalar_density(observed::Float64, mu::Float64, phi::Float64) =
    negative_binomial2(mu, phi).logpdf(observed)

@kernel total_density(theta::Vector{Float64}, observed::Vector{Float64}) = begin
    terms = plate(observed) do y
        negative_binomial2(theta[1], theta[2]).logpdf(y)
    end
    total = sum(terms)
    return total
end

@kernel log_mean_density(theta::Vector{Float64}, observed::Float64) =
    negative_binomial2(; log_mu = theta[1], phi = theta[2]).logpdf(observed)

same_value(a, b) = isequal(a, b) || isapprox(a, b; rtol = 2e-12, atol = 2e-12)

function reference_gradient(mu, phi, y)
    # Independent derivatives of logpdf(NegativeBinomial(phi, phi/(phi+mu)), y).
    [y / mu - (phi + y) / (phi + mu),
     SpecialFunctions.digamma(phi + y) - SpecialFunctions.digamma(phi) +
     log(phi / (phi + mu)) + 1 - (phi + y) / (phi + mu)]
end

@testset "NB2 real observations retain count support" begin
    score = prepare(negative_binomial2.logpdf)
    kernel = prepare(negative_binomial2.logkernel;
        have = (:observed, :mu, :phi), want = :logkernel)
    normalizer = prepare(negative_binomial2.lognormalizer;
        have = (:observed,), want = :lognormalizer)
    log_score = prepare(log_mean_density)
    counts = (false, true, Int32(3), 0, 1, 33, 65, 250,
        0.0, -0.0, 1.0, 33.0, 65.0, 250.0, 3.0f0, 3//1,
        0.5, -0.5, -1.0, Inf, -Inf, NaN)
    for (mu, phi) in ((1.2, 2.0), (0.25, 0.125), (12.0, 300.0)), y in counts
        expected = D.logpdf(D.NegativeBinomial(phi, phi / (phi + mu)), y)
        @test same_value(score(mu, phi, y), expected)
        @test same_value(kernel(y, mu, phi) + normalizer(y), expected)
        if y isa Float64
            @test same_value(log_score([log(mu), phi], y), expected)
        end
    end
    # No conversion to Int is needed even outside the machine integer range.
    y = 2.0^64
    @test same_value(score(1.2, 2.0, y),
        D.logpdf(D.NegativeBinomial(2.0, 2.0 / 3.2), y))
    # Invalid observations must not enter the rising factorial or loggamma.
    for y in (-10.0, -1.5, 0.5, Inf, -Inf, NaN)
        @test score(1.2, 2.0, y) === -Inf
        @test normalizer(y) === 0.0
    end
    @test score(0.0, 2.0, 0.0) == 0.0
    @test score(0.0, 2.0, 1.0) == -Inf
    @test log_score([-Inf, 2.0], 0.0) == 0.0
    @test log_score([-Inf, 2.0], 1.0) == -Inf
end

@testset "NB2 real CDF boundaries share the observation port" begin
    lower = prepare(negative_binomial2.cdf)
    upper = prepare(negative_binomial2.ccdf)
    for (mu, phi) in ((1.2, 2.0), (12.0, 0.125)),
            y in (-Inf, -1.0, -0.5, 0.0, 0.5, 1.0, 1.75, 12.5, Inf, NaN)
        law = D.NegativeBinomial(phi, phi / (phi + mu))
        @test same_value(lower(mu, phi, y), D.cdf(law, y))
        @test same_value(upper(mu, phi, y), D.ccdf(law, y))
    end
end

@testset "NB2 real counts in native and bound plates with ordinary reverse" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    total = prepare(total_density)
    log_score = prepare(log_mean_density)
    theta = [1.2, 2.0]
    for n in (0, 1, 7, 37)
        ys = Float64[mod(3i, 9) for i in 1:n]
        saved = copy(ys)
        bound = prepare(total_density; bound = (; observed = ys))
        expected = sum(y -> D.logpdf(D.NegativeBinomial(2.0, 2.0 / 3.2), y), ys; init = 0.0)
        expected_grad = sum((reference_gradient(theta..., y) for y in ys); init = zeros(2))
        @test total(theta, ys) ≈ expected atol = 2e-12
        @test bound(theta) ≈ expected atol = 2e-12
        @test gradient(t -> total(t, ys), backend, theta) ≈ expected_grad atol = 2e-12
        @test gradient(bound, backend, theta) ≈ expected_grad atol = 2e-12
        @test ys == saved
        @test theta == [1.2, 2.0]
    end
    for y in (0.0, 1.0, 33.0, 65.0)
        expected_grad = reference_gradient(theta..., y) .* [theta[1], 1.0]
        @test gradient(t -> log_score(t, y), backend, [log(theta[1]), theta[2]]) ≈
            expected_grad atol = 2e-12
    end
    for y in (-1.0, 0.5, Inf, NaN)
        @test gradient(t -> total(t, [y]), backend, theta) == zeros(2)
        @test gradient(t -> log_score(t, y), backend, [log(theta[1]), theta[2]]) == zeros(2)
    end
end

@testset "NB2 real observations in compiled C++" begin
    compiler = Sys.which("c++")
    boost_flags, boost = cpp_boost(DIGAMMA_HEADER; compiler)
    if !boost
        @test_skip cpp_boost_skip(DIGAMMA_HEADER)
    else
        for runtime in (:exceptions, :portable)
            source = cpp_source(scalar_density; name = :nb2_real, runtime)
            mktempdir() do dir
                file = joinpath(dir, "nb2.cpp")
                library = joinpath(dir, "nb2." * Libdl.dlext)
                write(file, source)
                flags = [boost_flags; runtime === :portable ? ["-fno-exceptions"] : String[]]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    fn = Libdl.dlsym(handle, :nb2_real)
                    out = Ref(0.0)
                    law = D.NegativeBinomial(2.0, 2.0 / 3.2)
                    for y in (0.0, 1.0, 33.0, 65.0, 2.0^64, -1.0, 0.5, Inf, -Inf, NaN)
                        actual = if runtime === :portable
                            @test ccall(fn, Cint, (Cdouble, Cdouble, Cdouble, Ref{Cdouble}),
                                y, 1.2, 2.0, out) == 0
                            out[]
                        else
                            ccall(fn, Cdouble, (Cdouble, Cdouble, Cdouble), y, 1.2, 2.0)
                        end
                        @test same_value(actual, D.logpdf(law, y))
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

include(joinpath(@__DIR__, "../../ReactiveKernelsJAX/test/jax_python.jl"))

@testset "NB2 real count plates in JAX" begin
    source = jax_source(total_density; want = :total)
    if rk_jax_available()
        # One emitted program accepts empty and changing-length observations.
        # Inspect the complete reachable primal and reverse traces as lengths
        # grow, rather than assuming a short outer wrapper proves bounded work.
        mktempdir() do dir
            write(joinpath(dir, "nb2.py"), source)
            write(joinpath(dir, "check.py"), raw"""
import jax
import numpy as np
import nb2
from scipy.stats import nbinom
from scipy.special import digamma

f = jax.jit(nb2.kernel)
g = jax.jit(jax.grad(nb2.kernel))
theta = np.array([1.2, 2.0])
def primitives(jaxpr):
    jaxpr = getattr(jaxpr, 'jaxpr', jaxpr)
    names = []
    for eqn in jaxpr.eqns:
        names.append(eqn.primitive.name)
        for value in eqn.params.values():
            for child in value if isinstance(value, (tuple, list)) else (value,):
                if hasattr(child, 'jaxpr') or hasattr(child, 'eqns'):
                    names += primitives(child)
    return names

inventories = []
for n in (0, 1, 7, 37):
    y = (3*np.arange(1, n+1) % 9).astype(float)
    expected = nbinom.logpmf(y, 2.0, 2.0/3.2).sum()
    expected_grad = np.array([(y/1.2 - (2+y)/3.2).sum(),
        (digamma(2+y)-digamma(2)+np.log(2/3.2)+1-(2+y)/3.2).sum()])
    np.testing.assert_allclose(f(theta, y), expected, atol=2e-11, rtol=2e-12)
    np.testing.assert_allclose(g(theta, y), expected_grad, atol=2e-11, rtol=2e-12)
    if n > 1:
        inventories.append([primitives(jax.make_jaxpr(fn)(theta, y))
                            for fn in (nb2.kernel, jax.grad(nb2.kernel))])
assert inventories[0] == inventories[1]
for value in (-1.0, 0.5, np.inf, -np.inf, np.nan):
    y = np.array([value])
    assert np.isneginf(f(theta, y))
    np.testing.assert_array_equal(g(theta, y), np.zeros(2))
print('NB2_REAL_JAX_OK')
""")
            output = read(Cmd(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`; dir), String)
            @test occursin("NB2_REAL_JAX_OK", output)
        end
    else
        @test_skip "RK_JAX_PYTHON is required for JAX execution"
    end
end

end
