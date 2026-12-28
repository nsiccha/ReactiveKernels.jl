module FirstCellTotalsTest

using ReactiveKernels, Test

# A cell whose type inference cannot tell.
@noinline fct_hidden(x) = Base.inferencebarrier(x)

@kernel fct_unknown(x, T) = begin
    q = plate(x, Ref(T)) do a, T
        fct_hidden(convert(T, a))
    end
    total = sum(q)
end
@kernel fct_floats(x::Vector{Int}) = begin
    q = plate(x) do a
        a > 60 ? Float32(a) : a / 3
    end
    total = sum(q)
end
@kernel fct_small_or_float(x::Vector{Int}) = begin
    q = plate(x) do a
        a > 60 ? Int8(a) : Float32(a)
    end
    total = sum(q)
end
@kernel fct_real_or_complex(x::Vector{Int}) = begin
    q = plate(x) do a
        a > 60 ? Float64(a) : complex(1.0, a)
    end
    total = sum(q)
end
@kernel fct_small(x::Vector{Int}) = begin
    q = plate(x) do a
        a > 60 ? Int8(a) : Int16(a)
    end
    total = sum(q)
end
@kernel fct_whole_or_float(x::Vector{Int}) = begin
    q = plate(x) do a
        a > 60 ? a : Float64(a)
    end
    total = sum(q)
end

ways(k, x, rest...) = (prepare(k; want = :total)(x, rest...),
                       prepare(k; want = :total, bound = (; x))(rest...))

# The first cell was the total as it is: `Int8(100) + Int8(100)` is -56.
@testset "small whole numbers of a type not known before the call, $T" for (T, x) in (
        (Int8, [100, 50, 100]), (Int16, [30000, 30000, 5]), (UInt8, [200, 100]),
        (Bool, [1, 1, 0]), (Int, [100, 50]), (Float32, [100, 50]))
    expected = sum(Any[convert(T, a) for a in x])
    for total in ways(fct_unknown, x, T)
        @test total === expected
    end
end

# `zero(Union{Float32,Float64})` has no method, so such a total had no start.
@testset "cells of two number types, $k" for (k, cell) in (
        (fct_floats, a -> a > 60 ? Float32(a) : a / 3),
        (fct_small_or_float, a -> a > 60 ? Int8(a) : Float32(a)),
        (fct_real_or_complex, a -> a > 60 ? Float64(a) : complex(1.0, a)),
        (fct_small, a -> a > 60 ? Int8(a) : Int16(a)),
        (fct_whole_or_float, a -> a > 60 ? a : Float64(a)))
    @testset "x = $x" for x in ([100, 50, 100], [40, 50, 100], [70, 80], [10, 20], [100])
        expected = sum(Union{map(typeof ∘ cell, (100, 50))...}[cell(a) for a in x])
        for total in ways(k, x)
            @test total === expected
        end
    end
end

@testset "no cells" begin
    @test all(t -> t === 0, ways(fct_small, Int[]))
    @test all(t -> t === 0, ways(fct_whole_or_float, Int[]))
    # `sum(Union{Float32,Float64}[])` throws it too.
    @test_throws MethodError prepare(fct_floats; want = :total)(Int[])
end

end
