module LoweredLoopTests
# `_lowered_source(f, types; loops = true)` reads a `for` back as a `for`. A shape that a new Julia
# version writes differently is refused, and the first test set fails.
using ReactiveKernels, Test
using ReactiveKernels: _lowered_source
include("fixtures/lowered_loops.jl")

@testset "a loop read back runs as the loop it was read from" begin
    for (f, args, n) in LoopShapes.TAKEN
        read = read_back(f, args)
        @testset "$f" begin
            @test read isa NamedTuple
            read isa NamedTuple || continue
            # One pass is written once, however many passes there are.
            @test loops_in(read.body) == n
            right, ours = f(deepcopy(args)...), Base.invokelatest(read.call, deepcopy(args)...)
            @test isequal(ours, right) && typeof(ours) === typeof(right)
        end
    end
end

# What follows from another shape is not known, and as source these would be other programs.
@testset "every other jump back, and every handler, is refused in the same words" begin
    for (f, args) in LoopShapes.REFUSED
        @test read_back(f, args) == refusal(f)
    end
end
@testset "a name that only a pass sets and that is read later is refused by its name" begin
    for (f, args) in LoopShapes.KEPT
        @test read_back(f, args) == kept_refusal(f)
    end
end

@testset "no loop is read unless it is asked for" begin
    for (f, args) in Iterators.flatten((((f, args) for (f, args, _) in LoopShapes.TAKEN), LoopShapes.REFUSED, LoopShapes.KEPT))
        @test _lowered_source(f, map(typeof, args)) == refusal(f)
        @test _lowered_source(f, map(typeof, args); loops = false) == refusal(f)
    end
    @test _lowered_source(LoopShapes.halves, (Float64, Float64)) isa Tuple
    @test _lowered_source(LoopShapes.halves, (Float64, Float64)) ==
          _lowered_source(LoopShapes.halves, (Float64, Float64); loops = true)
end
end
