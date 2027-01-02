module TestProcedureDeviceAliases

using Test, ReactiveKernels, ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice
using DifferentiationInterface
import Enzyme

const V, M = Vector{Float64}, Matrix{Float64}
@kernel density(q::V, data::V) = begin
    lp = -sum(abs2, q .- data) / 2
end
const slope = ad_value_and_gradient_kernel(density, AutoEnzyme(); active = :q, want = :lp)

# The other arm matters to the choice of code for a child.
@kernel gives_vec(m::M, data::V) = begin
    out = m isa AbstractMatrix ? vec(m) : slope(data, data)[2]
end
@kernel gives_list(q::V, data::V) = begin
    out = q isa AbstractVector ? [q, q] : [slope(q, data)[2], q]
end
@kernel gives_new_twice(q::V, data::V) = begin
    out = q isa AbstractVector ? (z = 2 .* q; (z, z)) : (slope(q, data)[2], q)
end
@kernel gives_shape(q::V, data::V) = begin
    out = q isa AbstractVector ? reshape(q, 1, 2) : slope(q, data)[2]
end
@kernel gives_view(q::V, data::V) = begin
    out = q isa AbstractVector ? view(q, 1:1) : view(slope(q, data)[2], 1:1)
end
@kernel same(q::V, w::V, data::V) = begin
    out = q isa AbstractVector ? (q === w ? 1.0 : -1.0) : slope(q, data)[1]
end
@kernel gives_any(q, data::V) = begin
    out = q isa AbstractArray ? q : [slope(data, data)[1]]
end

@kernel aliases(q::V, data::V) = begin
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
    overlap::Float64 = begin
        x = 2 .* q
        l = [view(x, k:2) for k in 1:2]
        old = l[1]
        l[2][1] = 100.0
        x[2] + old[2]
    end
    # A write through a list of views reaches the array that they are views of.
    dotted::Float64 = begin
        x = 2 .* q
        blocks = [view(x, k:k) for k in 1:2]
        blocks[1] .= 7.0
        x[1] + x[2]
    end
    in_a_loop::Float64 = begin
        x = 2 .* q
        blocks = [@view x[k:k] for k in 1:2]
        for (block, k) in zip(blocks, 1:2)
            block .= k
        end
        x[1] + 10 * x[2]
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
end

# A list has copies of the vectors that were there before.
@kernel listed(q::V) = begin
    rows::Vector{V} = [k .* q for k in 1:2]
    same::Float64 = sum(sum, [q for k in 1:3])
    chosen::Float64 = sum(sum, [k > 1 ? k .* q : q for k in 1:3])
    of_rows::Float64 = (l = [rows[k] for k in (2, 1, 2)]; l[1][1] + 10 * l[2][1] + 100 * l[3][2])
    of_both::Float64 = (l = [k == 1 ? view(q, 1:1) : rows[k] for k in 1:2]; sum(sum, l) + length(l[1]))
    of_none::Float64 = sum(sum, [q for k in 1:0]; init = 1.0)
    cells::Vector{V} = plate(1:3) do i
        q
    end
    by_cell::Float64 = sum(sum, cells)
    cells_of_rows::Vector{V} = plate(1:3) do i
        rows[i == 2 ? 1 : 2]
    end
    by_row::Float64 = cells_of_rows[1][1] + 10 * cells_of_rows[2][1] + 100 * cells_of_rows[3][2]
    through::Vector{V} = plate(rows) do r
        r
    end
    handed_on::Float64 = through[1][1] + 10 * through[2][2]
end
# Where a vector is written to after it went into a list, the list has the numbers from before.
@kernel written_later(q::V) = begin
    out::Float64 = begin
        x = 2 .* q
        l = [x for i in 1:3]
        x[1] = 50.0
        l[2][1]
    end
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

bytes(m, q) = (m(q); m(q); @allocated m(q))
@testset "vectors that were there before, in a list: $want" for want in (:same, :chosen, :of_rows, :of_both, :of_none, :by_cell, :by_row, :handed_on)
    p = method(listed, (:q,), want)
    q = [1.0 2.0; 3.0 4.0]
    expected = [interpret(p, x) for x in eachcol(q)]
    one = prepare_nonallocating(p)
    @test [one(collect(x)) for x in eachcol(q)] == expected
    @test bytes(one, q[:, 1]) == 0
    m = prepare_device(p, 2; storage = storage_needed(p, q[:, 1]))
    for (given, want) in ((q, expected), (Shared(q[:, 1]), fill(expected[1], 2)))
        numbers, out = fill(-1, 2), zeros(2)
        launch!(m, numbers, (out,), (given,))
        @test all(iszero, numbers) && out == want
    end
end
@testset "a write to a vector after it went into a list" begin
    p = method(written_later, (:q,), :out)
    @test interpret(p, [1.0, 2.0]) == 50.0
    @test prepare_nonallocating(p)([1.0, 2.0]) == 2.0
end
@testset "which code writes through a list of views" begin
    writes = ReactiveKernels._writes_views
    made = :(blocks = [view(out, r) for r in ranges])
    for ex in (:(blocks[1] .= 0), :(blocks[1][2] = 3.0), :(blocks[1] .+= x), :(for b in blocks; b .= 0; end), :(b = blocks[2]; b[1] = 0.0),
            :(for (b, r) in zip(blocks, ranges); b .= r; end), :(mul!(blocks[1], A, x)), :(fill!(blocks[1], 0.0)))
        @test writes(Expr(:block, made, ex))
        @test !writes(Expr(:block, :(blocks = [out[r] for r in ranges]), ex))
    end
    for ex in (:(out[1] = sum(blocks[1])), :(out .+= blocks[1]), :(s = sum(blocks[1]); out[1] = s), :(mul!(y, A, blocks[1])), :(sum(sum, blocks)), :(blocks[1] == x),
            :(sums = map(sum, [view(x, r) for r in ranges]); sums[1] = 0.0))
        @test !writes(Expr(:block, made, ex))
    end
end

plain(x) = x[1]
@kernel lists(q::V) = begin
    map_plain::Float64 = sum(map(plain, [q, q]))
    map_sum::Float64 = sum(map(sum, [q, q]))
    broadcast_plain::Float64 = sum(plain.([q, q]))
    sum_plain::Float64 = sum(plain, [q, q])
    sum_sum::Float64 = sum(sum, [q, q])
    index::Float64 = [q, q][1][1]
    comprehension::Float64 = sum(map(plain, [1 .* q for k in 1:2]))
    views::Float64 = sum(sum, [view(q, 1:k) for k in 1:2])
end
@testset "lists of vectors in reused storage" begin
    @testset "$want" for want in lists.want_names
        p = method(lists, (:q,), want)
        m = prepare_nonallocating(p)
        for q in ([3.0, 6.0], [4.0, 8.0, 2.0])
            @test m(q) == interpret(p, q)
            @test bytes(m, q) == 0
        end
    end
end

end
