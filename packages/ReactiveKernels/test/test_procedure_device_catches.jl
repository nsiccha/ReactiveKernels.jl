module ProcedureDeviceCatchTests

using ReactiveKernels, ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice
using Test

@traceable read_at(q, i) = q[i]
const visits = zeros(Int, 2)
@noinline function counted_index(i, slot)
    visits[Int(slot)] += 1
    Int(i)
end
@kernel reads(q::Vector{Float64}) = begin
    out = try
        q[Int(q[1])]
    catch e
        e isa BoundsError ? -1.0 : 0.0
    end
    nested::Float64 = try
        try
            read_at(q, Int(q[1]))
        catch e
            e isa BoundsError || rethrow()
            q[0]
        end
    catch e
        e isa BoundsError ? -2.0 : rethrow()
    end
    counted::Float64 = try
        read_at(q, counted_index(q[1], q[2]))
    catch e
        e isa BoundsError && e.a === q && e.i === (Int(q[1]),) ? -1.0 : rethrow()
    end
    row::Float64 = try
        list = [k .* q for k in 1:2]
        list[1][Int(q[1])]
    catch e
        e isa BoundsError ? -1.0 : rethrow()
    end
    position::Float64 = try
        indices = argmin([q q]; dims = 1)
        Float64(indices[Int(q[1])][2])
    catch e
        e isa BoundsError ? -1.0 : rethrow()
    end
    after::Float64 = begin
        v = try
            q[1]
        catch
            -1.0
        end
        q[Int(v)]
    end
    in_handler::Float64 = try
        q[0]
    catch
        q[Int(q[1])]
    end
    before::Float64 = begin
        v = q[Int(q[1])]
        try
            try
                q[0]
            catch
                q[0]
            end
        catch
            v
        end
    end
    plain = q[Int(q[1])]
end

method(want) = Procedure(:read_at; inputs = [:q => Vector{Float64}], outputs = (:out,),
    types = (; out = Float64), body = [Call(:out, KernelCallee(reads; want), :q)])

@noinline bytes(m, numbers, results, inputs) = @allocated launch!(m, numbers, results, inputs)

@testset "a kernel catches a bad index inside a slot" begin
    qs = [2.0 3.0 0.0 1.0; 7.0 -4.0 9.0 10.0]
    inputs = map(collect, eachcol(qs))
    for (want, good, bad) in ((:out, 7.0, -1.0), (:nested, 7.0, -2.0),
                              (:row, 7.0, -1.0), (:position, 2.0, -1.0))
        p = method(want)
        expected = [interpret(p, q) for q in inputs]
        @test expected == [good, bad, bad, 1.0]
        one = prepare_nonallocating(p)
        @test [one(q) for q in inputs] == expected
        storage = mergewith(max, (Dict(storage_needed(p, q)) for q in inputs)...)
        m = prepare_device(p, 4; storage)
        numbers, out = fill(9, 4), fill(NaN, 4)
        launch!(m, numbers, (out,), (qs,))
        @test all(iszero, numbers)
        @test out == expected
        @test isempty(m.later.why)
        if want === :out
            launch!(m, numbers, (out,), (Shared(inputs[2]),))
            @test all(iszero, numbers) && all(==(bad), out)
            valid = repeat(qs[:, [1, 4]], 1, 2)
            launch!(m, numbers, (out,), (valid,))
            @test all(iszero, numbers) && out == [good, 1.0, good, 1.0]
            @test bytes(m, numbers, (out,), (valid,)) == 0
            @test one(Float64[]) == -1.0
        end
    end
    # A previous failure survives both nested handlers. A finished try
    # cannot protect a later read or one in its own catch.
    for want in (:plain, :before, :after, :in_handler)
        p = method(want)
        one = prepare_nonallocating(p)
        @test_throws "an index is out of range in procedure" one(inputs[2])
        m = prepare_device(p, 4; storage = storage_needed(p, inputs[1]))
        numbers, out = fill(9, 4), fill(NaN, 4)
        launch!(m, numbers, (out,), (qs,))
        @test numbers == [0, 1, 1, 0]
        @test out[[1, 4]] == [7.0, 1.0]
    end
end

@testset "a call before a caught read runs once per item" begin
    p = method(:counted)
    qs = [2.0 3.0; 1.0 2.0]
    one = prepare_nonallocating(p)
    m = prepare_device(p, 2; storage = storage_needed(p, qs[:, 1]))
    numbers, out = zeros(Int, 2), zeros(2)
    for pass in 1:2
        fill!(visits, 0)
        launch!(m, fill!(numbers, -1), (fill!(out, NaN),), (qs,))
        @test all(iszero, numbers) && out == [1.0, -1.0]
        @test visits == [1, 1]
        fill!(visits, 0)
        @test one(qs[:, 2]) == -1.0
        @test visits == [0, 1]
    end
    @test isempty(m.later.why)
end

@testset "the handler sees the array and original indices" begin
    D = ProceduresDevice
    numbers = zeros(Int, 2)
    GC.@preserve numbers begin
        arena = Arena((zeros(4),), D.OwnCounters{false}(pointer(numbers), 2), 1, 1)
        a = allocate(arena, Float64, (2, 2))
        D._handlers!(arena, 1)
        for x in (a, D.unstored(a)), index in ((5,), (3, 1))
            err = try x[index...] catch e; e end
            @test err isa BoundsError && err.a === x && err.i === index
        end
        err = try a[1, 3] = 4.0 catch e; e end
        @test err isa BoundsError && err.a === a && err.i === (1, 3)
        @test status(arena) == 0
        # A failed allocation yields an empty array. Its status takes precedence.
        empty = allocate(arena, Float64, (1,))
        @test empty[1] == 0.0
        D._handlers!(arena, -1)
        @test status(arena) == D.OUT_OF_STORAGE
    end
end
end
