isdefined(@__MODULE__, :WrenLikelihoodTermTests) || include("test_wren_likelihood_terms.jl")
isdefined(@__MODULE__, :RuntimeObservationRangeTests) || include("test_runtime_observation_ranges.jl")

module WrenFollowupADTests
using Test, ReactiveKernelsPPL, Enzyme, DifferentiationInterface
using ReactiveKernelsPPL: from_wren
using ..WrenLikelihoodTermTests
using ..RuntimeObservationRangeTests

@testset "Wren additive terms and runtime ranges through ordinary Reverse" begin
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    for n in (0, 1, 4)
        y = [0.4, -0.1, 0.8, 0.2][1:n]
        model = WrenLikelihoodTermTests.likelihood_terms(y, -0.7, 0.2)
        # Its additive terms read `x`, so they are density factors the
        # translation conditions: the result is already a bound plan.
        bound = from_wren(model)
        built = build_kernel(bound)
        u = [0.3]
        sampler = prepare_sampler(built, bound, u; backend)
        for x in (-0.3, 0.6)
            u[1] = x
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            expected = -0.5x^2 - 0.5log(2pi) - sum(abs2, x .- y) - 0.7 - abs2(x + 0.2)
            @test value ≈ expected rtol=1e-11
            @test only(gradient) ≈ -x - 2sum(x .- y) - 2(x + 0.2) rtol=1e-10
        end

        data = (; y=[y; 99.0], x=[[0.2, 0.7, -0.3, 0.4][1:n]; -99.0], lo=1, hi=n)
        plan = lower_rkppl(RuntimeObservationRangeTests.PROGRAM,
            (:y, :x, :lo, :hi); mod=RuntimeObservationRangeTests, conditioned=(:y,))
        range_bound = bind_data(plan, data)
        range_built = build_kernel(range_bound)
        range_sampler = prepare_sampler(range_built, range_bound, u; backend)
        for a in (-0.3, 0.5)
            u[1] = a
            value, gradient = sampler_value_and_gradient!(range_sampler, similar(u), u)
            expected = RuntimeObservationRangeTests.normal(a, 0, 1) +
                sum((RuntimeObservationRangeTests.normal(y[i], a + data.x[i], 1.2)
                    for i in 1:n); init=0.0)
            @test value ≈ expected rtol=1e-11
            @test only(gradient) ≈ -a + sum(y .- a .- data.x[1:n]) / 1.2^2 rtol=1e-10
        end
    end
end
end
