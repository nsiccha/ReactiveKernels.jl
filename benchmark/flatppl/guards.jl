# CONTRIBUTING.md requires valid indexing and lazy control flow. This
# subset cannot express a lazy branch, so it must never drop the guard.
using ReactiveKernels: @kernel

@kernel indexed(x, i) = value = x[i]
@kernel guarded(x, i, fallback) = value = i > 0 ? x[i] : fallback

@testset "Index and control flow boundaries" begin
    vector = FlatKernels.input("x", [0.2, 0.3])
    args = Dict(:x => vector, :i => FlatKernels.input("i", [2, 1, 2]))
    plan = RK.plan(indexed)
    @test FlatKernels.emit(plan, args).result.n == 3
    for i in ([0], [3])
        args[:i] = FlatKernels.input("i", i)
        @test_throws "index outside" FlatKernels.emit(plan, args)
    end
    @test RK.prepare(guarded)([0.2, 0.3], 0, 0.7) == 0.7
    args[:i] = FlatKernels.input("i", 0)
    args[:fallback] = FlatKernels.input("fallback", 0.7)
    @test_throws ArgumentError FlatKernels.emit(RK.plan(guarded), args)
    @test_throws "empty input" FlatKernels.input("x", Float64[])
end
