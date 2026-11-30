module TestMixtureSelectedKeywords

using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
using DifferentiationInterface: AutoEnzyme
import Distributions as D

struct VectorKeywordLaw end
@kernel keyword_score(value, mu; cfg=[0.0]) = begin
    return normal(mu + sum(cfg), 1.0).logpdf(value)
end
ReactiveKernelsPPL.sampling_distribution_graph(::Type{VectorKeywordLaw}, args::Tuple) = keyword_score

function model(keyword)
    quote
        a ~ Normal(0, 1)
        @plate for i in 2:3
            y[i] ~ MixtureModel.(vcat.(Normal.(a, 1),
                VectorKeywordLaw.(a; cfg=$keyword)), Ref([0.5, 0.5]))
        end
    end
end

function check(built, plan, data, configuration; selected=2:3)
    saved = deepcopy(data)
    bound = bind_data(plan, data)
    point = [0.23]
    points(u) = [D.logpdf(D.MixtureModel([D.Normal(only(u), 1),
        D.Normal(only(u) + sum(configuration(data, i)), 1)], [0.5, 0.5]), data.y[i])
        for i in selected]
    oracle(u) = D.logpdf(D.Normal(), only(u)) + sum(points(u))
    sampler = prepare_sampler(built, bound, point;
        backend=AutoEnzyme(; mode=Enzyme.Reverse))
    value, gradient = Base.invokelatest(sampler_value_and_gradient!, sampler, similar(point), point)
    h = cbrt(eps(Float64))
    @test value ≈ oracle(point) rtol=1e-10
    @test only(gradient) ≈ (oracle(point .+ h) - oracle(point .- h)) / (2h) rtol=1e-5 atol=1e-7
    actual = Base.invokelatest(prepare_query(built, bound, :pointwise), point)
    @test keys(actual) == (:y,)
    @test actual.y ≈ points(point)
    @test isequal(data, saved)
    return (; value, gradient)
end

@testset "selected mixtures keep shared keyword values whole" begin
    for keyword in (:([1.0, 2.0, 4.0, 8.0]), :q, :(copy(q)))
        data = keyword in (:q, :(copy(q))) ?
            (; y=[NaN, 14.8, 15.4, Inf], q=[1.0, 2.0, 4.0, 8.0]) :
            (; y=[NaN, 14.8, 15.4, Inf])
        plan = lower_rkppl(model(keyword), data; mod=@__MODULE__, conditioned=(:y,))
        built = build_kernel(bind_data(plan, data))
        configuration = keyword in (:q, :(copy(q))) ? ((d, i) -> d.q) :
            ((d, i) -> [1.0, 2.0, 4.0, 8.0])
        baseline = check(built, plan, data, configuration)
        tail = merge(data, (; y=[Inf, 14.8, 15.4, NaN, -Inf]))
        changed = check(built, plan, tail, configuration)
        @test changed.value ≈ baseline.value
        @test changed.gradient ≈ baseline.gradient
        # Its own vector width is independent of the observation iterator.
        if keyword in (:q, :(copy(q)))
            for q in (Float64[], [0.7], [0.1, 0.3], [1.0, 2.0, 4.0, 8.0, 0.2, -0.4, 0.1])
                check(built, plan, merge(data, (; q)), configuration)
            end
        end
    end
end

@testset "top-level mixture keywords have independent axes" begin
    ast = quote
        a ~ Normal(0, 1)
        y .~ MixtureModel.(vcat.(Normal.(a, 1), VectorKeywordLaw.(a; cfg=q)), Ref([0.5, 0.5]))
    end
    data = (; y=[14.8, 15.4], q=[1.0, 2.0, 4.0, 8.0])
    plan = lower_rkppl(ast, data; mod=@__MODULE__, conditioned=(:y,))
    built = build_kernel(bind_data(plan, data))
    configuration(d, i) = d.q
    for q in (data.q, Float64[], [0.7], [0.1, 0.3], [1.0, 2.0, 4.0, 8.0, 0.2, -0.4, 0.1])
        check(built, plan, merge(data, (; q)), configuration; selected=eachindex(data.y))
    end
    # A second, ordinary broadcast use still owns its row alignment even
    # when the same value is also supplied through a shared keyword.
    aligned = quote
        a ~ Normal(0, 1)
        y .~ MixtureModel.(vcat.(Normal.(a .+ q, 1), VectorKeywordLaw.(a; cfg=q)), Ref([0.5, 0.5]))
    end
    @test_throws ContractValidationError begin
        aligned_plan = lower_rkppl(aligned, data; mod=@__MODULE__, conditioned=(:y,))
        bind_data(aligned_plan, data)
    end
end

@testset "selected mixtures retain explicitly indexed keyword values" begin
    data = (; y=[NaN, 1.1, 0.6, Inf], q=[[NaN], [0.2, 0.5], [0.3, -0.1, 0.4], [Inf]])
    plan = lower_rkppl(model(:(q[i])), data; mod=@__MODULE__, conditioned=(:y,))
    built = build_kernel(bind_data(plan, data))
    configuration(d, i) = d.q[i]
    baseline = check(built, plan, data, configuration)
    tail = merge(data, (; q=[[Inf, NaN], [0.2, 0.5], [0.3, -0.1, 0.4], [NaN, Inf], [99.0]],
        y=[Inf, 1.1, 0.6, NaN, -Inf]))
    changed = check(built, plan, tail, configuration)
    @test changed.value ≈ baseline.value
    @test changed.gradient ≈ baseline.gradient
    # An argument retained inside the cell may be indexed at evaluation.
    # Require Julia's bounds refusal without prescribing its earlier phase.
    @test_throws Union{BoundsError,ContractValidationError} begin
        invalid = bind_data(plan, merge(data, (; q=[[0.0], [0.2, 0.5]])))
        Base.invokelatest(prepare_query(built, invalid, :likelihood), [0.23])
    end
end

end
