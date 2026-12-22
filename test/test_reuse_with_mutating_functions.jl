using ReactiveKernels, MutatingFunctions, Test

# A batch prepared with `reuse = true` keeps its result type and its buffers
# when MutatingFunctions is loaded. The package's extension adds methods to the
# functions that look up a buffer. The caches of these results have no concrete
# type, so one method too many there made each call infer `Any` and allocate in
# proportion to its input.
module ReuseWithMutatingFunctionsFixture
using ReactiveKernels
@kernel trajectory(position, xs) = begin
    response = position.response
    states = scan(xs; init=response.seed, include_init=true) do previous, x
        next = previous + response.rate * x
        (next, next)
    end
    return states
end
@kernel cells(units, weights, times) = begin
    total = plate(times) do t
        sum(weights[j] * get(units, t - j, 0.0) for j in eachindex(weights); init=0.0)
    end
    return total
end
end

@testset "reused batches with MutatingFunctions loaded" begin
    F = ReuseWithMutatingFunctionsFixture
    @test Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt) !== nothing
    native_type(batch, args...) = last(only(code_typed(
        ReactiveKernels.RuntimeGeneratedFunctions.generated_callfunc,
        Tuple{typeof(batch.native),typeof(batch.constants),typeof(batch.callables),
              typeof(batch.caches),map(typeof, args)...})))
    warm_bytes(batch, args...) = minimum(@allocated(batch(args...)) for _ in 1:3)
    xs = [0.001 * i for i in 1:8192]

    @testset "scan trajectory" begin
        position = (; response=(; seed=[1.0, 2.0, 3.0], rate=[0.5, -0.5, 2.0]))
        batch = vectorize(F.trajectory; batched=:position, reuse=true)
        scalar = prepare(F.trajectory)
        expected = stack(scalar((; response=(; seed=position.response.seed[l],
                                              rate=position.response.rate[l])), xs) for l in 1:3)
        @test batch(position, xs) == expected
        @test native_type(batch, position, xs) === Matrix{Float64}
        @test warm_bytes(batch, position, xs) <= 4096
    end

    @testset "plate over borrowed columns" begin
        n = 4096
        units = [0.001 * i + l for i in 1:n, l in 1:3]
        weights = [0.5 * j - 0.1 * l for j in 1:3, l in 1:3]
        batch = prepare_batched(F.cells; batched=(:units, :weights), reuse=true)
        scalar = prepare(F.cells)
        expected = stack(scalar(units[:, l], weights[:, l], 1:n) for l in 1:3)
        @test batch(units, weights, 1:n) == expected
        @test native_type(batch, units, weights, 1:n) === Matrix{Float64}
        @test warm_bytes(batch, units, weights, 1:n) <= 4096
    end
end
