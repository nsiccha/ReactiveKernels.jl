module ProcedureDeviceNamedTupleTests

using ReactiveKernels, ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice
using Test

const Record = @NamedTuple{a::Float64, b::Float64}

@traceable function declared_records(q)
    r = [(a = x, b = 2x) for x in q]
    y::Vector{@NamedTuple{a::Float64, b::Float64}} = r
    y[1].b + y[2].b
end
@traceable function declared_field(q)
    y::@NamedTuple{a::Float64, b::Vector{Float64}} = (a = q[1], b = 2 .* q)
    y.b[1] + y.b[2]
end
@traceable function nested(q)
    r = [(a = x, b = [x, 2x]) for x in q]
    y::Vector{@NamedTuple{a::Float64, b::Vector{Float64}}} = r
    y[1].b[2] + y[2].b[2]
end
@traceable function shared_field(q)
    v = fill(q[1], Int(q[1]))
    r = [(a = x, b = v) for x in q]
    y::Vector{@NamedTuple{a::Float64, b::Vector{Float64}}} = r
    y === r && y[1].b === y[2].b && y[2].b === v ? length(v) : -1
end
@traceable function distinct_fields(q)
    r = [(a = x, b = fill(x, Int(x))) for x in q]
    y::Vector{@NamedTuple{a::Float64, b::Vector{Float64}}} = r
    y[1].b === y[2].b ? -1 : length(y[2].b)
end
@kernel local_records(q::Vector{Float64}) = begin
    traced::Float64 = declared_records(q)
    step::Float64 = begin
        r = [(a = x, b = 2x) for x in q]
        y::Vector{@NamedTuple{a::Float64, b::Float64}} = r
        y[1].b + y[2].b
    end
    spelled::Float64 = begin
        r = [(a = x, b = 2x) for x in q]
        y::Vector{NamedTuple{(:a, :b),Tuple{Float64,Float64}}} = r
        y[1].b + y[2].b
    end
    named::Float64 = begin
        r = [(a = x, b = 2x) for x in q]
        y::Vector{Record} = r
        y[1].b + y[2].b
    end
    field::Float64 = declared_field(q)
    vectors::Float64 = nested(q)
    direct::Float64 = begin
        y::Base.@NamedTuple{a::Float64, b::Vector{Float64}} = (a = q[1], b = 2 .* q)
        y.b[1] + y.b[2]
    end
end
@kernel identities(q::Vector{Float64}) = begin
    shared::Int = shared_field(q)
    distinct::Int = distinct_fields(q)
end
@noinline bytes(m, numbers, results, inputs) = @allocated launch!(m, numbers, results, inputs)
@noinline bytes(one, q) = @allocated one(q)

module Other
macro NamedTuple(ex)
    error("only Base's macro describes a record type")
end
end

@testset "a local declared with @NamedTuple uses slot storage" begin
    other = :(Other.@NamedTuple{a::Base.@NamedTuple{x::Float64}})
    @test ReactiveKernels._record_types(other, @__MODULE__) === other
    shadowed = :(@NamedTuple{a::Float64})
    @test ReactiveKernels._record_types(shadowed, Other) === shadowed
    qs = [2.0 3.0; 7.0 -4.0; 2.0 1.0]
    original = copy(qs)
    for want in local_records.want_names
        p = Procedure(:records; inputs = [:q => Vector{Float64}], outputs = (:out,),
            types = (; out = Float64), body = [Call(:out, KernelCallee(local_records; want), :q)])
        expected = [interpret(p, collect(q)) for q in eachcol(qs)]
        @test expected == [18.0, -2.0]
        one = prepare_nonallocating(p)
        @test [one(collect(q)) for q in eachcol(qs)] == expected
        @test (want, bytes(one, qs[:, 1])) == (want, 0)
        m = prepare_device(p, 2; storage = storage_needed(p, qs[:, 1]))
        numbers, out = fill(9, 2), fill(NaN, 2)
        launch!(m, numbers, (out,), (qs,))
        @test all(iszero, numbers)
        @test out == expected
        @test (want, bytes(m, numbers, (out,), (qs,))) == (want, 0)
        @test qs == original
        @test isempty(m.later.why)
    end
end

@testset "two names of a vector and two separate vectors" for want in identities.want_names
    p = Procedure(:names; inputs = [:q => Vector{Float64}], outputs = (:out,),
        types = (; out = Int), body = [Call(:out, KernelCallee(identities; want), :q)])
    m = prepare_device(p, 2; storage = [Float64 => 64, Int => 64, Bool => 64])
    one = prepare_nonallocating(p)
    for qs in ([2.0 3.0; 2.0 4.0], [0.0 2.0; 0.0 2.0])
        expected = [interpret(p, collect(q)) for q in eachcol(qs)]
        @test expected == Int.(qs[want === :shared ? 1 : 2, :])
        @test [one(collect(q)) for q in eachcol(qs)] == expected
        numbers, out = fill(9, 2), fill(-1, 2)
        launch!(m, numbers, (out,), (qs,))
        @test all(iszero, numbers) && out == expected
        if qs[1, 1] > 0
            @test bytes(m, numbers, (out,), (qs,)) == 0
        end
    end
end

@traceable function renamed_field(q)
    q[1] > 0 || return q[1]
    y::@NamedTuple{a::Float64, b::Vector{Float64}} = (a = q[1], other = 2 .* q)
    y.a + y.b[2]
end
@kernel wrong_name(q::Vector{Float64}) = begin
    result::Float64 = renamed_field(q)
end

@testset "a declared record requires the same field names in order" begin
    for r in ((b = 2.0, a = 7.0), (a = 2.0, b = 7.0, c = 5.0))
        @test_throws MethodError convert(Record, r)
        @test_throws MethodError ReactiveKernels._arena_local(Record, r)
    end
    p = Procedure(:names; inputs = [:q => Vector{Float64}], outputs = (:out,),
        types = (; out = Float64), body = [Call(:out, KernelCallee(wrong_name), :q)])
    q = [2.0, 7.0]
    one = prepare_nonallocating(p)
    m = prepare_device(p, 1; storage = [Float64 => 16, Int => 16, Bool => 16])
    @test_throws MethodError renamed_field(q)
    for _ in 1:2
        @test_throws MethodError one(q)
        @test_throws MethodError launch!(m, [0], ([NaN],), (reshape(q, 2, 1),))
    end
    @test one([-2.0, 7.0]) == -2.0
end

@traceable function converted_mask(q)
    r = [(a = x, b = q .> x) for x in q]
    y::Vector{@NamedTuple{a::Float64, b::Vector{Bool}}} = r
    y !== r && y[1].b !== r[1].b
end
@traceable function dense_mask(q)
    r = [(a = x, b = fill(true, length(q))) for x in q]
    y::Vector{@NamedTuple{a::Float64, b::Vector{Bool}}} = r
    y === r && y[1].b === r[1].b
end
@traceable function converted_writes(q)
    mask = q .> 0
    r = [(a = x, b = mask) for x in q]
    y::Vector{@NamedTuple{a::Float64, b::Vector{Bool}}} = r
    before = mask[1]
    y[1].b[1] = !before
    y[1].b[1] != before && y[2].b[1] == before && mask[1] == before
end
@traceable function shared_writes(q)
    mask = q .> 0
    r = [(a = x, b = mask) for x in q]
    before = mask[1]
    r[1].b[1] = !before
    mask[1] != before && r[2].b === mask && r[2].b[1] != before
end
@traceable dense(v::Vector{Bool}) = true
@traceable dense(v) = false
@traceable dense_rows(v::Vector{@NamedTuple{a::Float64, b::Vector{Bool}}}) = true
@traceable dense_rows(v) = false
@traceable function mask_dispatch(q)
    bits = [(a = x, b = q .> x) for x in q]
    arrays = [(a = x, b = fill(true, length(q))) for x in q]
    before = !dense(bits[1].b) && !dense_rows(bits)
    y::Vector{@NamedTuple{a::Float64, b::Vector{Bool}}} = bits
    before && dense(y[1].b) && dense_rows(y) && dense(arrays[1].b) && dense_rows(arrays)
end
@traceable function direct_mask(q)
    mask = q .> 0
    y::@NamedTuple{a::Float64, b::Vector{Bool}} = (a = q[1], b = mask)
    y.b !== mask && dense(y.b)
end
@traceable function outer_mask(q)
    r = [(a = x, b = q .> x) for x in q]
    y::Vector{@NamedTuple{a::Float64, b::Vector{Bool}}} = r
    y !== r
end
@kernel masks(q::Vector{Float64}) = begin
    converted::Bool = converted_mask(q)
    unchanged::Bool = dense_mask(q)
    separate::Bool = converted_writes(q)
    shared::Bool = shared_writes(q)
    caller::Bool = mask_dispatch(q)
    direct::Bool = direct_mask(q)
    outer::Bool = outer_mask(q)
end

@testset "a bit mask and a dense vector in a record, $want" for want in masks.want_names
    p = Procedure(:masks; inputs = [:q => Vector{Float64}], outputs = (:out,),
        types = (; out = Bool), body = [Call(:out, KernelCallee(masks; want), :q)])
    qs = want === :outer ? zeros(0, 2) : [2.0 -3.0; 7.0 -4.0]
    expected = [interpret(p, collect(q)) for q in eachcol(qs)]
    @test all(expected)
    one = prepare_nonallocating(p)
    @test [one(collect(q)) for q in eachcol(qs)] == expected
    m = prepare_device(p, 2; storage = [Float64 => 64, Int => 64, Bool => 64])
    numbers, out = fill(9, 2), fill(false, 2)
    launch!(m, numbers, (out,), (qs,))
    @test all(iszero, numbers) && out == expected
end

@testset "records keep the arrays written into them" begin
    D = ProceduresDevice
    counts = zeros(Int, D._own_numbers(3))
    GC.@preserve counts begin
        arena = Arena((zeros(64), zeros(Int, 64)), D.OwnCounters{false}(pointer(counts), 3), 1, 1)
        top = D.mark(arena)
        v = D.made(arena, Base.vect, 2.0, 3.0)
        record = (a = v, b = (xs = v,))
        rows = allocate(arena, typeof(record), (2,))
        rows[1] = rows[2] = record
        rows[1].b.xs[1] = 4.0
        @test rows[2].a[1] == v[1] == 4.0
        @test copy(rows)[2].a === v
        kept, = D.compact(arena, top, (rows,))
        other = D.made(arena, Base.vect, 7.0, 8.0)
        kept[1] = (a = other, b = (xs = v,))
        @test kept[1].a === other && kept[1].b.xs === kept[2].a === v
        @test v[1] == 4.0 && other[1] == 7.0
        @test status(arena) == 0
        @test isempty(kept[3].a)
        @test status(arena) == D.OUT_OF_RANGE
    end
end

@testset "short storage for a record or its vector" begin
    D = ProceduresDevice
    for (floats, integers) in ((1, 2), (3, 1))
        counts = zeros(Int, D._own_numbers(3))
        GC.@preserve counts begin
            arena = Arena((zeros(floats), zeros(Int, integers)), D.OwnCounters{false}(pointer(counts), 3), 1, 1)
            V = D.ArenaArray{Float64,1,typeof(arena)}
            rows = allocate(arena, @NamedTuple{a::Float64, b::V}, (1,))
            v = allocate(arena, Float64, (2,))
            @test status(arena) == D.OUT_OF_STORAGE
            rows[1] = (a = 1.0, b = v)
            @test status(arena) == D.OUT_OF_STORAGE
        end
    end
end

const visits = zeros(Int, 2)
@noinline tick(slot) = (visits[Int(slot)] += 1; slot)
@traceable function empty_nested(q)
    r = [(a = x, b = fill(x, 0)) for x in q]
    y::Vector{@NamedTuple{a::Float64, b::Vector{Float64}}} = r
    y[1].b === y[2].b ? 111.0 : 2 * (y[1].a + y[2].a)
end
@kernel counted(q::Vector{Float64}, factor::Float64) = begin
    earlier::Float64 = factor * nested(q)
    inside::Float64 = tick(factor) * nested(q)
    empty_earlier::Float64 = factor * empty_nested(q)
    empty_inside::Float64 = tick(factor) * empty_nested(q)
    mask_earlier::Float64 = factor * converted_mask(q) * (2 * (q[1] + q[2]))
    mask_inside::Float64 = tick(factor) * converted_mask(q) * (2 * (q[1] + q[2]))
    control::Float64 = factor * declared_records(q)
end

@testset "one call per item on both passes" for want in counted.want_names
    previous = Call(:factor, FunctionCallee(:tick, tick), (:i,))
    call = Call(:out, KernelCallee(counted; want), (:q, :factor))
    inside = want in (:inside, :empty_inside, :mask_inside)
    inputs = [:q => Vector{Float64}, (inside ? :factor : :i) => Float64]
    p = Procedure(:evaluate; inputs, outputs = (:out,), types = (; out = Float64),
        body = inside ? [call] : [previous, call])
    qs = [2.0 3.0; 7.0 -4.0]
    m = prepare_device(p, 2; storage = [Float64 => 64, Int => 64, Bool => 64])
    one = prepare_nonallocating(p)
    for pass in 1:2
        numbers, out = fill(9, 2), fill(NaN, 2)
        fill!(visits, 0)
        launch!(m, numbers, (out,), (qs, [1.0, 2.0]))
        @test all(iszero, numbers) && out == [18.0, -4.0]
        @test (pass, copy(visits)) == (pass, [1, 1])
        fill!(visits, 0)
        @test one(qs[:, 1], 1.0) == 18.0
        @test (pass, copy(visits)) == (pass, [1, 0])
    end
end
end
