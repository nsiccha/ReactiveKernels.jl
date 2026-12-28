module ProcedureDeviceAlongTests

# Reductions along a dimension in the device form of a method: the values Julia
# gives for ordinary arrays, and no allocation.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using ReactiveKernels.LogExpFunctions: logsumexp
using Test

const D = ProceduresDevice
include("fixtures/reductions_along_dimension.jl")

@noinline bytes_of(f::F, x) where {F} = @allocated f(x)
@noinline bytes_with(f::F, inputs) where {F} = @allocated f(inputs...)
plain(x::Tuple) = map(plain, x)
plain(x::AbstractArray) = collect(x)
plain(x) = x

@testset "arrays in an arena" begin
    numbers = zeros(Int, 16)
    storage = (zeros(400), zeros(Int, 200), zeros(Bool, 100))
    arena = D.Arena(storage, D.OwnCounters{false}(pointer(numbers), 4), 1, 1)
    into(x) = D.store_all!(D.allocate(arena, eltype(x), size(x)), x)
    cube = reshape([mod(7k, 11) / 2 for k in 1:24], 2, 3, 4)
    for x in (ALONG_X, cube, [2.0, 0.0, -0.0, 7.0, 7.0]), d in 1:ndims(x)
        for f in (x -> sum(x; dims = d), x -> prod(x; dims = d), x -> maximum(abs, x; dims = d),
                x -> minimum(x; dims = d), x -> any(x .> 1.5; dims = d), x -> all(isfinite, x; dims = d),
                x -> argmin(x; dims = d), x -> argmax(x; dims = d), x -> findmin(x; dims = d), x -> findmax(x; dims = d),
                x -> x[argmin(x; dims = d)], x -> sum(abs2, x; dims = d, init = 1.0), x -> maximum(x; dims = d, init = 3.5),
                x -> mapreduce(abs2, +, x; dims = d), x -> reduce(max, x; dims = d), x -> count(>(1.5), x; dims = d),
                x -> extrema(x; dims = d), x -> logsumexp(x; dims = d))
            ndims(x) == 1 && f(x) isa Vector{Int} && continue
            y = into(x)
            found, expected = plain(f(y)), f(x)
            # A sum may be added up in another order.
            @test isequal(found, expected) || found ≈ expected
            bytes_of(f, y)
            @test bytes_of(f, y) == 0
            fill!(numbers, 0)
        end
    end
    # Along two axes, with a number to start at and without one.
    for x in (ALONG_X, cube), axes in ((1, 2), (2, 1), (1, 3), (3, 2)),
            f in (x -> sum(x; dims = axes), x -> sum(abs2, x; dims = axes, init = 1.0), x -> maximum(x; dims = axes),
                x -> mapreduce(abs2, +, x; dims = axes), x -> reduce(max, x; dims = axes, init = 3.5), x -> count(>(1.5), x; dims = axes),
                x -> extrema(x; dims = axes), x -> sum(view(x, :, 1:2, ntuple(_ -> :, ndims(x) - 2)...); dims = axes))
        maximum(axes) <= ndims(x) || continue
        y = into(x)
        found, expected = plain(f(y)), f(x)
        @test isequal(found, expected) || found ≈ expected
        @test bytes_of(f, y) == 0
        fill!(numbers, 0)
    end
    # A running value that is no number. The order of the entries counts for its first half, and
    # `noted` takes one with an entry only, so two of them are never joined.
    noted(seen, v) = (seen[1] / 2 + v, seen[2] + 1)
    for x in (ALONG_X, cube, zeros(2, 0, 3), zeros(0, 3)), axes in (1, 2, (1,), (1, 2), (2, 1), (1, 3), (2, 3), (3, 2), (2, 2))
        maximum(axes) <= ndims(x) || continue
        y = into(x)
        for f in (x -> reduce(noted, x; dims = axes, init = (0.25, 0)), x -> logsumexp(x; dims = axes))
            @test isequal(plain(f(y)), f(x))
        end
        @test status(arena) == 0
        fill!(numbers, 0)
    end
    # Of a whole array: an integer for a vector, a `CartesianIndex` for a matrix.
    for x in (ALONG_X, cube, [2.0, 0.0, -0.0, 7.0, 7.0]), f in (argmin, argmax, findmin, findmax, x -> x[argmin(x)],
            x -> count(>(1.5), x), x -> minimum(x; init = 0.5))
        y = into(x)
        @test isequal(f(y), f(x))
        @test bytes_of(f, y) == 0
        fill!(numbers, 0)
    end
    y = into(ALONG_X)
    at = argmin(y; dims = 2)
    @test getindex.(vec(at), 2) == ALONG_LOWEST && at[3] == at[3, 1] == CartesianIndex(3, 2)
    @test status(arena) == 0
    # A row without entries has no smallest one. The kept dimension may be empty.
    @test size(argmin(into(zeros(0, 3)); dims = 2)) == (0, 1) && status(arena) == 0
    argmin(into(zeros(3, 0)); dims = 2)
    @test status(arena) == D.EMPTY
end

@testset "kernels of a method: $name" for (name, kernel, given) in ALONG_CASES
    names = Tuple(Symbol(:x, k) for k in eachindex(given))
    p = Procedure(name; inputs = [n => typeof(x) for (n, x) in zip(names, given)], outputs = (:out,),
        body = [Call(:out, KernelCallee(kernel; want = :out), names)])
    held = prepare_nonallocating(p)
    @test isequal(held(given...), prepare(kernel; want = :out)(given...))
    @test bytes_with(held, given) == 0
end
end
