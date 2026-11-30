module TestMixtureBuiltinNumericPorts
using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
using DifferentiationInterface: AutoEnzyme
import Distributions as D

struct IntegerOffsetLaw end
@kernel integer_offset_density(value, offset::Int) = begin
    return normal(0.0 + offset, 1.0).logpdf(value)
end
ReactiveKernelsPPL.sampling_distribution_graph(::Type{IntegerOffsetLaw}, args::Tuple) = integer_offset_density

@testset "builtin mixture endpoints promote numeric ports without changing caller inputs" begin
    for family in (:Normal, :Cauchy, :StudentT)
        component = family === :StudentT ? :(StudentT.(df, a, scale)) :
            Expr(:., family, Expr(:tuple, :a, :scale))
        ast = quote
            a ~ Normal(0, 1)
            y .~ MixtureModel.(vcat.($component, IntegerOffsetLaw.(offset)), Ref([0.4, 0.6]))
        end
        data = (; y=[0.2, -0.3], scale=2, df=3, offset=1)
        plan = lower_rkppl(ast, data; conditioned=(:y,), mod=@__MODULE__)
        point = [0.23]
        for inputs in (data, merge(data, (; scale=Float32(1.4), df=5, offset=-2)))
            saved = deepcopy(inputs)
            bound = bind_data(plan, inputs)
            # Changing the numeric type changes the declared input signature;
            # each signature gets its own prepared graph.
            built = build_kernel(bound)
            law(a) = family === :Normal ? D.Normal(a, inputs.scale) :
                family === :Cauchy ? D.Cauchy(a, inputs.scale) :
                D.LocationScale(a, inputs.scale, D.TDist(inputs.df))
            oracle(v) = D.logpdf(D.Normal(), only(v)) + sum(D.logpdf.(
                Ref(D.MixtureModel([law(only(v)), D.Normal(inputs.offset, 1)], [0.4, 0.6])), inputs.y))
            sampler = prepare_sampler(built, bound, point;
                backend=AutoEnzyme(; mode=Enzyme.Reverse))
            value, gradient = Base.invokelatest(sampler_value_and_gradient!, sampler, similar(point), point)
            h = cbrt(eps(Float64))
            @test value ≈ oracle(point) rtol=1e-10
            @test only(gradient) ≈ (oracle(point .+ h) - oracle(point .- h)) / (2h) rtol=1e-5 atol=1e-7
            @test isequal(inputs, saved)
        end
    end
end
end
