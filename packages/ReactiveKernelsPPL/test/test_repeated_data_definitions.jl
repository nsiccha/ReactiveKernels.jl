using Test, ReactiveKernels, ReactiveKernelsPPL
using DifferentiationInterface
import Enzyme

module RepeatedDataDefinitions
using ReactiveKernels
@kernel transform(x) = begin
    result = 2 .* x
    return result
end
end

@testset "two computed data names bind one canonical value" begin
    src = quote
        left = transform(x)
        right = transform(x)
        a ~ Normal(0, 1)
        y .~ Normal.(a .* left, 1)
        z .~ Normal.(a .* right, 1)
    end
    for x in (Float64[], [0.2, 0.6], collect(1.0:17.0))
        data = (; x, y = x .+ 0.1, z = x .- 0.2)
        saved = deepcopy(data)
        bound = bind_data(lower_rkppl(src, data; mod = RepeatedDataDefinitions,
            conditioned = (:y, :z)), data)
        built = build_kernel(bound)
        g = built.spec.graph
        @test ReactiveKernels.canon_id(g, built.spec[:left].id) ==
            ReactiveKernels.canon_id(g, built.spec[:right].id)
        u = [0.3]
        q = prepare_query(built, bound, :sampler)
        expected = -(log(2pi) + u[1]^2) / 2 -
            sum((log(2pi) .+ (data.y .- 2u[1] .* x).^2) ./ 2) -
            sum((log(2pi) .+ (data.z .- 2u[1] .* x).^2) ./ 2)
        @test Base.invokelatest(q, u) ≈ expected
        ad = prepare_ad(q, AutoEnzyme(; mode = Enzyme.Reverse), u;
            active = :unconstrained)
        value, gradient = Base.invokelatest(ad_value_and_gradient!, ad, similar(u), u)
        @test value ≈ expected
        @test only(gradient) ≈ -u[1] +
            sum(2 .* x .* (data.y .- 2u[1] .* x)) +
            sum(2 .* x .* (data.z .- 2u[1] .* x))
        names = prepare_query(built, bound, (:left, :right))
        @test Base.invokelatest(names, u) == (2 .* x, 2 .* x)
        # Consumers can also bind named intermediate ports directly.
        k = prepare(built.spec; have = (:left, :right), want = (:left, :right),
            bound = (; left = bound.columns[:left], right = bound.columns[:right]))
        @test Base.invokelatest(k) == (2 .* x, 2 .* x)
        cached = prepare!(PreparationCache(), built.spec;
            have = (:left, :right), want = (:left, :right),
            bound = (; left = bound.columns[:left], right = copy(bound.columns[:right])))
        @test Base.invokelatest(cached) == Base.invokelatest(k)
        @test isequal(data, saved)
    end
end
