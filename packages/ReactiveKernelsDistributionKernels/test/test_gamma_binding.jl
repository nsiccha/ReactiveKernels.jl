module GammaBindingTests
using Test, ReactiveKernels, ReactiveKernelsDistributionKernels
import ReactiveKernelsDistributionKernels.DistributionKernelSources as DKS
import Distributions, Enzyme, SpecialFunctions
import DifferentiationInterface as DI

@kernel gamma_events(xs::Vector{Float64},q::Vector{Float64}) = begin
    scores = plate(xs,Ref(q)) do x,q
        DKS.gamma(q[1],exp(q[2])).logpdf(x)
    end
    return sum(scores)
end
@kernel unit_shape_density(q::Vector{Float64}) = begin
    return DKS.gamma(1.0,exp(q[2])).logpdf(q[1])
end

@testset "Gamma observation logarithms bind independently of shape" begin
    density = prepare(extract(DKS.gamma;have=(:x,:shape,:rate),want=:logpdf))
    for shape in (0.3,1.0,3.0), x in (-Inf,-1.0,-0.0,0.0,1e-100,0.7,Inf,NaN)
        @test isapprox(density(x,shape,1.2),
            Distributions.logpdf(Distributions.Gamma(shape,1/1.2),x);nans=true)
    end
    for parameter in (:mu, :scale)
        from_value = prepare(extract(DKS.gamma; have = (:x, :shape, parameter), want = :logpdf))
        @test from_value(0.7, 2.0, -1.0) == -Inf
    end
    xs = [0.1,0.5,3.0]
    saved = copy(xs)
    f = prepare(gamma_events;bound=(;xs))
    # The actual evaluator reads a bound vector, with the shape normalizer
    # remaining active. Values and derivatives below validate that split.
    @test occursin("bound_plate_logpdf__log_x",string(code_expr(f)))
    backend = DI.AutoEnzyme(;mode=Enzyme.Reverse)
    for shape in (0.3,1.0,3.0)
        q = [shape,log(1.2)]
        @test f(q) ≈ sum(Distributions.logpdf.(Distributions.Gamma(shape,1/1.2),xs))
        @test DI.gradient(f,backend,q) ≈
            [length(xs)*(q[2]-SpecialFunctions.digamma(shape))+sum(log,xs),
             length(xs)*shape-1.2sum(xs)] rtol=1e-11
    end
    @test xs == saved
    unit = prepare(unit_shape_density)
    for x in (0.0,0.7)
        @test DI.gradient(unit,backend,[x,log(1.2)]) ≈ [-1.2,1-1.2x]
    end
end

# The guard as a model writes it for a log coordinate, and the same cell without a branch.
@kernel guarded_gamma(xs, a, c) = begin
    cells = plate(xs, a, c) do x, ai, ci
        ci > -Inf ? DKS.gamma(shape = ai, log_rate = ci).logpdf(x) : -Inf
    end
    total = sum(cells)
end
@kernel selected_gamma(xs, a, c) = begin
    cells = plate(xs, a, c) do x, ai, ci
        ifelse(ci > -Inf, DKS.gamma(shape = ai, log_rate = ci).logpdf(x), -Inf)
    end
    total = sum(cells)
end
# LLVM computes the discarded arm anyway, and at `c = -Inf` its slope in the shape is infinite.
# Registered Enzyme (0.13.245) reverses that as 0 * Inf = NaN, also for a plain Julia loop.
# Enzyme's dogfood line has the repairs, and RK does not route around a backend defect
# (CONTRIBUTING.md, "Derivative authority"). Without them that one NaN is recorded as broken.
const GUARD_REPAIRS = (:select_nonfinite_products, :conditional_use_adjoints)
const guard_repaired = isdefined(Enzyme, :has_dogfood_repair) &&
    all(Enzyme.has_dogfood_repair, GUARD_REPAIRS)
@testset "Gamma cells behind a guard have no slope where it is false" begin
    # At `c = -Inf` every cell is the constant `-Inf`. The slope in the shape was once NaN there.
    xs = [0.4, 1.1, 2.3]
    backend = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    for kernel in (guarded_gamma, selected_gamma), simplify in (true, false)
        k = prepare(kernel; have = (:xs, :a, :c), want = :total, simplify)
        prepared = prepare_ad(k, backend, xs, 2.0, 0.2; active = (:xs, :a, :c))
        value, slopes = ad_value_and_gradient(prepared, xs, 2.0, -Inf)
        @test value == -Inf
        @test all(iszero, slopes[1])
        if iszero(slopes[2]) || guard_repaired
            @test iszero(slopes[2])
        else
            @test_broken iszero(slopes[2])
        end
        @test iszero(slopes[3])
        for c in (0.2, -3.0)
            value, slopes = ad_value_and_gradient(prepared, xs, 2.0, c)
            @test value ≈ sum(Distributions.logpdf.(Distributions.Gamma(2.0, exp(-c)), xs)) rtol=1e-13
            @test slopes[1] ≈ 1 ./ xs .- exp(c) rtol=1e-12
            @test slopes[2] ≈ sum(log, xs) + 3 * (c - SpecialFunctions.digamma(2.0)) rtol=1e-12
            @test slopes[3] ≈ 6 - exp(c) * sum(xs) rtol=1e-12
        end
    end
end

@testset "Gamma's formula beyond a representable rate differentiates as its text" begin
    # The formula's partials are stated in its graph. At an ordinary point
    # they are what the backend's ordinary reverse pass reads off the text.
    text(x, shape, log_rate, log_shape_gamma) =
        shape * (log_rate + log(x)) - log(x) - log_shape_gamma - exp(log_rate + log(x))
    rule = DKS._gamma_beyond_logpdf
    for point in ((0.5, 2.0, 0.3, 0.1), (3.0, 0.5, -1.2, 0.7), (1e-3, 4.0, 5.0, 1.8))
        @test rule(point...) ≈ text(point...) rtol=1e-13
        for mask in 1:15
            arguments = ntuple(i -> (mask >> (i - 1)) & 1 == 1 ? Enzyme.Active(point[i]) :
                Enzyme.Const(point[i]), 4)
            stated = only(Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(rule), Enzyme.Active,
                arguments...))
            ordinary = only(Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(text), Enzyme.Active,
                arguments...))
            for i in 1:4
                if stated[i] === nothing
                    @test ordinary[i] === nothing
                else
                    @test stated[i] ≈ ordinary[i] rtol=1e-12
                end
            end
        end
    end
end

@testset "Unit-shape Gamma observation gradients across rate overflow" begin
    density = plate(DKS.gamma.logpdf; have = (:x, :shape, :log_rate),
        want = :logpdf, batched = (:x,))
    xs = [nextfloat(0.0), 1e-300]
    backend = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    prepared = prepare_ad(density, backend, xs, 1.0, 709.0; active = :x)
    for log_rate in (709.0, 710.0)
        # At shape one the log density is log_rate - rate*x. It stays finite
        # at these observations even where its slope overflows Float64.
        rate = exp(BigFloat(log_rate))
        expected = Float64(sum(x -> log_rate - rate * x, xs))
        @test density(xs, 1.0, log_rate) ≈ expected rtol=1e-12
        gradient = ad_gradient(prepared, xs, 1.0, log_rate)
        @test axes(gradient) == axes(xs)
        for slope in gradient
            @test slope ≈ Float64(-rate) rtol=1e-12
        end
    end
end

@testset "Gamma observation slopes when the two terms overflow before subtraction" begin
    density = plate(DKS.gamma.logpdf; have = (:x, :shape, :log_rate),
        want = :logpdf, batched = :x)
    tiny = nextfloat(0.0)
    observations = [tiny, 2tiny, 4tiny, 1e-300, 1.0]
    backend = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    slopes = prepare_ad(density, backend, observations, 1.0, 709.0; active = :x)
    for shape in (prevfloat(1.0), 1.0, 1 + 4eps(), 1 + 5eps()),
        log_rate in (0.0, 672.0, 673.0, 709.0, 710.0)
        rate = exp(BigFloat(log_rate))
        expected = [Float64((BigFloat(shape) - 1) / x - rate) for x in observations]
        actual = ad_gradient(slopes, observations, shape, log_rate)
        @test axes(actual) == axes(expected)
        @test all(isapprox.(actual, expected; rtol = 1e-12))
    end
    # The rate derivative stays finite across overflow for these tiny observations.
    xs = observations[1:3]
    shape = 1 + 5eps()
    rate_slope = prepare_ad(density, backend, xs, shape, 709.0; active = :log_rate)
    for log_rate in (709.0, 710.0)
        expected = sum(x -> BigFloat(shape) - exp(BigFloat(log_rate)) * x, xs)
        @test ad_gradient(rate_slope, xs, shape, log_rate) ≈ Float64(expected) rtol=1e-12
    end
end

@testset "Unit-shape Gamma observation gradients at subnormal rates" begin
    density = plate(DKS.gamma.logpdf; have = (:x, :shape, :log_rate),
        want = :logpdf, batched = :x)
    xs = [1e-300, 0.01, 1.0]
    prepared = prepare_ad(density, DI.AutoEnzyme(; mode = Enzyme.Reverse),
        xs, 1.0, -710.0; active = :x)
    for log_rate in (-710.0, -720.0, -740.0)
        # At unit shape the slope is the same at every positive observation,
        # even when multiplying the rate by the observation rounds to zero.
        expected = Float64(-exp(BigFloat(log_rate)))
        slopes = ad_gradient(prepared, xs, 1.0, log_rate)
        @test axes(slopes) == axes(xs)
        for slope in slopes
            @test slope ≈ expected rtol=1e-12 atol=eps(0.0)
        end
    end
end

@testset "Gamma log density and log-rate gradient near product overflow" begin
    density = plate(DKS.gamma.logpdf; have = (:x, :shape, :log_rate),
        want = :logpdf, batched = (:x,))
    log_rate = 971.7923471450433
    x = ldexp(1.0, -378)
    xs = [x]
    prepared = prepare_ad(density, DI.AutoEnzyme(; mode = Enzyme.Reverse),
        xs, 1.0, log_rate; active = :log_rate)
    # At shape one the rate itself overflows. Its product with x is just
    # below floatmax(), and its product with 2x genuinely overflows.
    for observation in (x / 2, x, 2x)
        xs[1] = observation
        product = exp(BigFloat(log_rate)) * observation
        @test density(xs, 1.0, log_rate) ≈ Float64(log_rate - product) rtol=1e-12
        @test ad_gradient(prepared, xs, 1.0, log_rate) ≈ Float64(1 - product) rtol=1e-12
    end
end
end
