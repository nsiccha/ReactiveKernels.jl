module ZeroAxisPlateNonallocatingTests
using ReactiveKernels, MutatingFunctions, Test

@kernel addition(x, y) = begin
    cells = plate(x, y) do a, b
        a + b
    end
    return cells
end
@kernel vectors(x) = begin
    cells = plate(x) do a
        [a, 2a]
    end
    return cells
end
@kernel declared_vectors(x) = begin
    cells::Vector{Float64} = plate(x) do a
        [a, 2a]
    end
    return cells
end

@testset "nonallocating zero-axis plate values and ownership" begin
    for x in (2.0, fill(2.0), [2.0, 4.0], Float64[])
        original = deepcopy(x)
        k = prepare_nonallocating(addition, x, 3.0)
        expected = x .+ 3.0
        @test k(x, 3.0) == expected
        @test typeof(k(x, 3.0)) === typeof(expected)
        v = prepare_nonallocating(vectors, x)
        expected_vectors = (a -> [a, 2a]).(x)
        @test v(x) == expected_vectors
        @test typeof(v(x)) === typeof(expected_vectors)
        @test x == original
    end
    # Mutable nonallocating results are borrowed until the next call. A saved
    # copy survives; ordinary native calls own their separately allocated cell.
    k = prepare_nonallocating(vectors, 2.0)
    saved = copy(k(2.0))
    @test k(3.0) == [3.0, 6.0]
    @test saved == [2.0, 4.0]
    native = prepare(vectors)
    previous = native(2.0)
    @test native(3.0) == [3.0, 6.0]
    @test previous == [2.0, 4.0]
    declared = prepare_nonallocating(declared_vectors, 2.0)
    @test declared(2.0) == [2.0, 4.0]
    @test declared(3.0) == [3.0, 6.0]
    changing = prepare_nonallocating(addition)
    for x in (2.0, [2.0, 4.0], Float64[], 3.0)
        @test changing(x, 3.0) == x .+ 3.0
    end
end
end
