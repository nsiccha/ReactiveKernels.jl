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
