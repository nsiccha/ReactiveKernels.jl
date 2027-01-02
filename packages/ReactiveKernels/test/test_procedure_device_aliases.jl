module TestProcedureDeviceAliases

using Test, ReactiveKernels, ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice
using DifferentiationInterface
import Enzyme

const V, M = Vector{Float64}, Matrix{Float64}
@kernel density(q::V, data::V) = begin
    lp = -sum(abs2, q .- data) / 2
end
const slope = ad_value_and_gradient_kernel(density, AutoEnzyme(); active = :q, want = :lp)

# The type question and the other arm matter to the choice of code for a child.
@kernel gives(q::V, data::V) = begin
    out = q isa Vector ? q : slope(q, data)[2]
end
@kernel gives_vec(m::M, data::V) = begin
    out = m isa Matrix ? vec(m) : slope(data, data)[2]
end
@kernel gives_list(q::V, data::V) = begin
    out = q isa Vector ? [q, q] : [slope(q, data)[2], q]
end
@kernel gives_new_twice(q::V, data::V) = begin
    out = q isa Vector ? (z = 2 .* q; (z, z)) : (slope(q, data)[2], q)
end
@kernel gives_shape(q::V, data::V) = begin
    out = q isa Vector ? reshape(q, 1, 2) : slope(q, data)[2]
end
@kernel gives_view(q::V, data::V) = begin
    out = q isa Vector ? view(q, 1:1) : view(slope(q, data)[2], 1:1)
end
@kernel same(q::V, w::V, data::V) = begin
    out = q isa Vector ? (q === w ? 1.0 : -1.0) : slope(q, data)[1]
end
@kernel gives_any(q, data::V) = begin
    out = q isa Array ? q : [slope(data, data)[1]]
end

@traceable increment(x) = (x[1] += 1.0; x)
@kernel aliases(q::V, data::V) = begin
    baseline_alias = begin
        z = 2 .* q
        l = [z for i in 1:3]
        l[1][1] = 50.0
        z[1] + l[2][1]
    end
    as_vec = begin
        m = [q[1] q[2]; 1.0 2.0]
        r = gives_vec(m, data)
        r[1] = 100.0
        m[1, 1]
    end
    as_list = begin
        x = 2 .* q
        r = gives_list(x, data)
        r[1][1] = 100.0
        x[1] + r[2][1]
    end
    new_twice = begin
        r = gives_new_twice(q, data)
        r[1][1] = 100.0
        r[2][1]
    end
    # Julia 1.10 can infer Any for sum(sum, l).
    comp_same::Float64 = begin
        x = 2 .* q
        l = [gives(x, data) for i in 1:3]
        l[1][1] = 50.0
        x[1] + l[2][1] + sum(sum, l)
    end
    saved::Float64 = begin
        x = 2 .* q
        l = [x for i in eachindex(q)]
        old = l[2]
        x[1] += 10.0
        old === x ? old[1] : -1.0
    end
    overlap::Float64 = begin
        x = 2 .* q
        l = [view(x, k:2) for k in 1:2]
        old = l[1]
        l[2][1] = 100.0
        x[2] + old[2]
    end
    nested::Float64 = begin
        rows = [k .* q for k in 1:2]
        l = [rows[1] for i in 1:2]
        l[1][1] = 50.0
        rows[1][1] + l[2][1]
    end
    row::Float64 = begin
        rows = [k .* q for k in 1:2]
        r = gives_any(rows[1], data)
        r[1] = 50.0
        rows[1][1]
    end
    record::Float64 = begin
        xs = [(x, 1) for x in q]
        r = gives_any(xs, data)
        r[1] = (50.0, 2)
        xs[1][1]
    end
    shallow::Float64 = begin
        x = 2 .* q
        l = [x, x]
        r = copy(l)
        r[1][1] += 1.0
        r === l ? -1.0 : l[2][1]
    end
    replaced::Float64 = begin
        x = 2 .* q
        l = [x, x]
        l[1] = 3 .* q
        l[1][1] + l[2][1]
    end
    reshaped::Float64 = begin
        x = 2 .* q
        w = gives_shape(x, data)
        w[1, 1] = 100.0
        x[1]
    end
    viewed::Float64 = begin
        x = 2 .* q
        r = gives_view(x, data)
        x[1] = 100.0
        r[1]
    end
    identical::Float64 = begin
        x = 2 .* q
        same(x, x, data)
    end
    distinct::Float64 = begin
        x, y = 2 .* q, 2 .* q
        l = [x, y]
        id = same(l[1], l[2], data)
        l[1][1] += 10.0
        id + x[1] + l[2][1]
    end
    # A retry must start with the original input, even after this first write.
    retry::Float64 = begin
        x = increment(copy(q))
        l = [x for i in 1:2]
        l[1][1] += 1.0
        x[1] + l[2][1]
    end
end

@kernel by_cell(q::V) = begin
    rows::Vector{Vector{Float64}} = plate(1:3) do i
        q
    end
    identical::Float64 = rows[1] === rows[2] && rows[2] === q ? 1.0 : -1.0
    kept::Float64 = begin
        xs = [q for k in 1:3]
        xs[1] === xs[2] && xs[2] === q ? 1.0 : -1.0
    end
    source::Vector{Vector{Float64}} = [i .* q for i in 1:2]
    repeated::Vector{Vector{Float64}} = plate(1:3) do i
        source[1]
    end
    repeated_row::Float64 = repeated[1] === repeated[2] && repeated[2] === source[1] ? 1.0 : -1.0
    passed::Vector{Vector{Float64}} = plate(source) do r
        r
    end
    same_row::Float64 = passed[1] === source[1] ? 1.0 : -1.0
end

method(k, names, want) = Procedure(:evaluate; inputs = [n => V for n in names], outputs = (want,),
    types = NamedTuple{(want,)}((Float64,)), body = [Call(want, KernelCallee(k; want), names)])

@testset "arrays under several names" begin
    q, data = [1.0 2.0 3.0; 4.0 5.0 6.0], [0.5, 1.5]
    @testset "$want" for want in aliases.want_names
        p = method(aliases, (:q, :data), want)
        expected = [interpret(p, q[:, i], data) for i in 1:3]
        needed = [Dict{Type,Int}(storage_needed(p, q[:, i], data)) for i in 1:3]
        many = prepare_device(p, 3; storage = mergewith(max, needed...))
        one = prepare_nonallocating(p)
        numbers, out = fill(-1, 3), zeros(3)
        given = copy(q)
        for pass in 1:2
            launch!(many, fill!(numbers, -1), (fill!(out, NaN),), (given, Shared(data)))
            @test all(iszero, numbers) && out == expected
            @test given == q
            for i in 1:3
                x = q[:, i]
                @test one(x, data) == expected[i]
                @test x == q[:, i]
            end
        end
    end
end

@testset "keeping a vector in a plate or comprehension" for want in (:identical, :kept, :repeated_row, :same_row)
    p = method(by_cell, (:q,), want)
    q = [1.0 2.0; 3.0 4.0]
    @test prepare_nonallocating(p)(q[:, 1]) == interpret(p, q[:, 1]) == 1.0
    m = prepare_device(p, 2; storage = storage_needed(p, q[:, 1]))
    numbers, out = fill(-1, 2), zeros(2)
    launch!(m, numbers, (out,), (q,))
    @test all(iszero, numbers) && out == [1.0, 1.0]
    shared = prepare_device(p, 2; storage = storage_needed(p, q[:, 1]))
    launch!(shared, fill!(numbers, -1), (fill!(out, NaN),), (Shared(q[:, 1]),))
    @test all(iszero, numbers) && out == [1.0, 1.0]
end

@kernel list_bounds(q::V) = begin
    literal::Float64 = try
        rows = [q, q]
        rows[Int(q[1])][1]
    catch e
        e isa BoundsError && e.i === (Int(q[1]),) ? -1.0 : rethrow()
    end
    parts::Float64 = try
        rows = [view(q, 1:k) for k in 1:2]
        rows[Int(q[1])][1]
    catch e
        e isa BoundsError && e.i === (Int(q[1]),) ? -1.0 : rethrow()
    end
    in_literal::Float64 = try
        rows = [q, q]
        rows[2][Int(q[1])]
    catch e
        e isa BoundsError && e.i === (Int(q[1]),) ? -1.0 : rethrow()
    end
    in_parts::Float64 = try
        rows = [view(q, 1:k) for k in 1:2]
        rows[2][Int(q[1])]
    catch e
        e isa BoundsError && e.i === (Int(q[1]),) ? -1.0 : rethrow()
    end
end
@testset "caught list indices" for want in (:literal, :parts, :in_literal, :in_parts)
    p = method(list_bounds, (:q,), want)
    q = [3.0 2.0 0.0; 4.0 5.0 6.0]
    m = prepare_device(p, 3; storage = storage_needed(p, q[:, 2]))
    numbers, out = fill(-1, 3), zeros(3)
    launch!(m, numbers, (out,), (q,))
    middle = want in (:literal, :parts) ? 2.0 : 5.0
    @test all(iszero, numbers) && out == [-1.0, middle, -1.0]
    one = prepare_nonallocating(p)
    for i in 1:3
        @test one(q[:, i]) == interpret(p, q[:, i])
    end
end

# These children use Julia arrays even when the kernel around them runs
# in the arena. Many kernels with type questions now stay in the arena.
const D = ProceduresDevice
@testset "sharing across a child on Julia arrays" begin
    numbers = zeros(Int, 12)
    GC.@preserve numbers begin
        arena = Arena((zeros(200), zeros(Int, 100)), D.OwnCounters{false}(pointer(numbers), 3), 1, OneSlot())
        bound(f) = ReactiveKernels._BoundToArena(D.OnJulias(f, "child"), arena)
        q = D._stored_in(arena, [3.0, 6.0])
        @test bound(===)(q, q)
        @test !bound(===)(q, copy(q))
        @test bound((x, t) -> x === t.a)(q, (; a = q))
        @test bound(identity)(q) === q
        pair = bound(x -> (copy(x), copy(x)))(q)
        pair[1][1] += 1.0
        @test pair[2][1] == q[1] == 3.0
        row = D._row(q, 0, 2)
        @test_throws D.NeedsJulias bound(identity)(row)
        @test_throws D.NeedsJulias bound(x -> view(x, 1:1))(q)
        @test_throws D.NeedsJulias bound(x -> reshape(x, 1, 2))(q)
        @test_throws D.NeedsJulias bound(x -> [x, x])(q)
        @test_throws D.NeedsJulias bound(x -> (z = copy(x); (z, z)))(q)
        @test_throws D.NeedsJulias bound(x -> (z = copy(x); [z, z]))(q)
        @test_throws D.NeedsJulias bound(x -> (x[1] += 1.0; sum(x)))(row)
        shared = [3.0, 6.0]
        @test_throws D.NeedsJulias bound(x -> (x[1] += 1.0; sum(x)))(D.SharedArray(arena, shared))
        @test shared[1] == q[1] == 3.0
    end
end

# A counter stands in for a visible effect, to detect a second execution
# even when the number returned by the kernel would be the same.
const ticks = Ref(0)
@noinline tick(x) = (ticks[] += 1; x)
@kernel counted(q::V, factor::Float64) = begin
    inside::Float64 = begin
        x = tick(factor) .* q
        rows = [x for i in 1:3]
        rows[1][1] = 50.0
        x[1] + rows[2][1]
    end
    earlier::Float64 = begin
        x = factor .* q
        rows = [x for i in 1:3]
        rows[1][1] = 50.0
        x[1] + rows[2][1]
    end
end
@testset "a write before a list is made runs once" for want in (:inside, :earlier)
    first_call = Call(:factor, FunctionCallee(:tick, tick), (:a,))
    kernel = Call(want, KernelCallee(counted; want), (:q, :factor))
    inputs = [:q => V, (want === :inside ? :factor : :a) => Float64]
    p = Procedure(:evaluate; inputs, outputs = (want,), types = NamedTuple{(want,)}((Float64,)),
        body = want === :inside ? [kernel] : [first_call, kernel])
    q = [1.0 2.0 3.0; 4.0 5.0 6.0]
    many = prepare_device(p, 3; storage = storage_needed(p, q[:, 1], 2.0))
    one = prepare_nonallocating(p)
    numbers, out = fill(-1, 3), zeros(3)
    for pass in 1:2
        ticks[] = 0
        launch!(many, fill!(numbers, -1), (fill!(out, NaN),), (q, 2.0))
        @test all(iszero, numbers) && out == fill(100.0, 3)
        @test ticks[] == 3
        ticks[] = 0
        @test one(q[:, 1], 2.0) == 100.0
        @test ticks[] == 1
    end
end

plain(x) = x[1]
@traceable kind(x) = x isa Vector ? 1.0 : -1.0
@kernel lists(q::V) = begin
    map_plain::Float64 = sum(map(plain, [q, q]))
    map_sum::Float64 = sum(map(sum, [q, q]))
    broadcast_plain::Float64 = sum(plain.([q, q]))
    sum_plain::Float64 = sum(plain, [q, q])
    sum_sum::Float64 = sum(sum, [q, q])
    index::Float64 = [q, q][1][1]
    comprehension::Float64 = sum(map(plain, [1 .* q for k in 1:2]))
    views::Float64 = sum(sum, [view(q, 1:k) for k in 1:2])
    mapped_type::Float64 = sum(map(kind, [q, q]))
    dotted_type::Float64 = sum(kind.([q, q]))
    summed_type::Float64 = sum(kind, [q, q])
end
bytes(m, q) = (m(q); m(q); @allocated m(q))
@testset "lists of vectors in reused storage" begin
    @test bytes(prepare_nonallocating(method(by_cell, (:q,), :same_row)), [3.0, 6.0]) == 0
    @testset "$want" for want in lists.want_names
        p = method(lists, (:q,), want)
        m = prepare_nonallocating(p)
        for q in ([3.0, 6.0], [4.0, 8.0, 2.0])
            @test m(q) == interpret(p, q)
            @test bytes(m, q) == 0
        end
    end
end

@testset "detect possible sharing before a step that cannot be repeated" begin
    for (k, want) in ((aliases, :baseline_alias), (aliases, :replaced), (aliases, :comp_same), (by_cell, :identical))
        @test ReactiveKernels._may_keep_vectors(KernelCallee(k; want).prepared)
    end
    for (k, want) in ((density, :lp), (lists, :comprehension), (lists, :sum_plain))
        c = KernelCallee(k; want)
        @test !ReactiveKernels._may_keep_vectors(c.prepared)
        for f in (c, c.prepared)
            @test ReactiveKernels._device_binding(f, ReactiveKernels._for_a_derivative()) isa ReactiveKernels._DeviceKernel
        end
    end
end

end
