using ReactiveKernels, Test

# When Julia loads the module from source, each generator sees only the
# bindings that existed at its definition. A package image can hide a late one.
@testset "device broadcasts and list entries" begin
    D = ReactiveKernels.ProceduresDevice
    counters = zeros(Int, D._own_numbers(3))
    GC.@preserve counters begin
        arena = D.Arena((zeros(8), zeros(Int, 8)), D.OwnCounters{false}(pointer(counters), 3), 1, 1)
        x = D.SharedArray(arena, [0.25, 0.5])
        @test sum(2 .* x) == 1.5
        at = argmin(D.SharedArray(arena, [3 1; 0 2]); dims = 2)
        @test at isa D.Positions
        @test vec(getindex.(at, 2)) == [2, 1]

        part = view(x, 1:1)
        rows = D.ArrayList(x, D.SharedArray(arena, [1, 2]))
        for leaf in (x, part, at, rows)
            @test (@inferred D._arena_of(Base.Broadcast.broadcasted(identity, leaf))) === arena
        end
        @test (@inferred D._vectors_of(arena, typeof(rows[1]))) === Float64
        @test (@inferred D._cell_entry(arena, typeof(part))) === Float64
        @test (@inferred D._cell_entry(arena, Float64)) === nothing
        @test D.status(arena) == 0
    end
end
