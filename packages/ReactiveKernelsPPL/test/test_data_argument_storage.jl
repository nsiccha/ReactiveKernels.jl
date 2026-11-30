module DataArgumentStorageChecks
using Test, ReactiveKernels, ReactiveKernelsPPL

storage_logdensity(y, a) = -sum(abs2, y .- a)

@testset "generated array inputs accept view storage at each rank" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        y ~ LogDensity(storage_logdensity, a)
    end
    for dims in ((3,), (3, 2), (3, 2, 2))
        source = reshape(collect(0.1:0.1:0.1prod(dims)), dims)
        y = view(source, 1:2, ntuple(_ -> Colon(), length(dims) - 1)...)
        fit = model() | (;y)
        built, u = build_kernel(fit), [0.3]
        expected = storage_logdensity(y, only(u))
        @test Base.invokelatest(prepare_query(built, fit, :likelihood), u) ≈ expected
        # Exercise the emitted input declaration on a raw cut too.
        query = ReactiveKernels.prepare(built.spec; have=(:unconstrained, :y),
            want=(:likelihood,), bound=(;y))
        @test Base.invokelatest(query, u) ≈ expected
    end
end
end
