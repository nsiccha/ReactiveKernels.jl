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

@kernel fct_cells(x) = begin
    q = plate(x) do a
        fct_hidden(a)
    end
    total = sum(q)
end
@kernel fct_scanned(steps, x) = begin
    t = scan(steps; init = 0) do carry, step
        next = carry + step
        (next, next)
    end
    q = plate(t, Ref(x)) do i, x
        fct_hidden(x[i])
    end
    total = sum(q)
end
@kernel fct_rows(x, b::Vector{Float64}) = begin
    q = plate(x) do a
        fct_hidden(a .* b)
    end
    total = sum(q)
end

# Each twice: a kernel must not keep the cells of an earlier call.
function ways(k, x, rest...)
    unbound = prepare(k; want = :total)
    bound = prepare(k; want = :total, bound = (; x))
    (unbound(x, rest...), unbound(x, rest...), bound(rest...), bound(rest...))
end

# The first cell was the total as it is: `Int8(100) + Int8(100)` is -56.
@testset "small whole numbers of a type not known before the call, $T" for (T, x) in (
        (Int8, [100, 50, 100]), (Int16, [30000, 30000, 5]), (UInt8, [200, 100]),
        (Bool, [1, 1, 0]), (Int, [100, 50]), (Float32, [100, 50]))
    expected = sum(Any[convert(T, a) for a in x])
    for total in ways(fct_unknown, x, T)
        @test total === expected
    end
end

# `sum` adds the first two cells to each other, and halves more than 1,024 cells.
@testset "$(length(x)) cells of types not known before the call, $(first(x)) first" for x in (
        Any[UInt8(1), -2], Any[Int8(100), Int8(100)], Any[true, Int8(127)], Any[Int8(5)], Any[true],
        Any[1.5, 2, 0x03], Any[Int8(100), UInt8(200), 1f0],
        Any[fill(Int8(0), 513)...; UInt8(255); Int8(1); zeros(Int, 509)...],
        Any[fill(Int8(0), 513)...; UInt8(255); Int8(1); zeros(Int, 510)...],
        Any[fill(Int8(0), 513)...; true; Int8(127); zeros(Int, 510)...])
    for total in ways(fct_cells, x)
        @test total === sum(x)
    end
    scanned = prepare(fct_scanned; want = :total)
    @test scanned(fill(1, length(x)), x) === sum(x)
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

@testset "cells that hold arrays, of a type not known before the call" begin
    @test all(==([2.5, 5.0]), ways(fct_rows, Any[1.0, -3.0, 0.5, 4.0], [1.0, 2.0]))
    # Without an axis the one cell is what `sum` is given.
    @test prepare(fct_cells; want = :total)(Ref([1.0, 2.0, 4.0])) === 7.0
end

@testset "no cells" begin
    @test all(t -> t === 0, ways(fct_small, Int[]))
    @test all(t -> t === 0, ways(fct_whole_or_float, Int[]))
    # `sum(Union{Float32,Float64}[])` throws it too.
    @test_throws MethodError prepare(fct_floats; want = :total)(Int[])
    # The zero of the axis, where nothing is known of the cells.
    @test all(t -> t === 0.0, ways(fct_cells, Float64[]))
    @test_throws "Declare the cell's result type" prepare(fct_cells; want = :total)(Any[])
end

# The array of cells is for cells of an unknown type alone.
@testset "a known cell type starts from its zero, $T" for T in (Float64, Int8, Union{Int8,Int16}, Union{Int,Float64})
    @test ReactiveKernels._plate_total_seed(T, Int[]) === sum(T[])
end

end
