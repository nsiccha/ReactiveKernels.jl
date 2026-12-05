module ZeroAxisPlateTests
using ReactiveKernels, Test
const RK = ReactiveKernels

@kernel addition(x, y) = begin
    cells = plate(x, y) do a, b
        a + b
    end
    total = sum(cells)
    return cells
end
@kernel shared(x, weights) = begin
    cells = plate(x, Ref(weights)) do a, w
        a + sum(w)
    end
    return cells
end
@kernel vector_cells(x) = begin
    cells = plate(x) do a
        [a, 2a]
    end
    total = sum(cells)
    return cells
end
@kernel chain(x, y) = begin
    middle = plate(x) do a
        a + 1
    end
    cells = plate(middle, y) do a, b
        a * b
    end
    total = sum(cells)
    return total
end
@kernel vector_chain(x) = begin
    middle = plate(x) do a
        [a, 2a]
    end
    cells = plate(middle) do a
        sum(a)
    end
    return cells
end
@kernel guarded(x, active) = begin
    cells = plate(x, active) do a, selected
        selected ? sqrt(a) : 0.0
    end
    total = sum(cells)
    return total
end

nodes(ex::Expr) = 1 + sum(nodes, ex.args; init = 0)
nodes(ex) = 1

@testset "authored plates preserve Julia zero-axis broadcast" begin
    k = prepare(addition)
    total = prepare(addition; want = :total)
    op = only(r.op for r in plan(addition).recipes if r.op isa RK._AuthoredPlateOp)
    for args in ((2.0, 3.0), (fill(2.0), fill(3.0)), (Ref(2.0), Ref(3.0)),
                 ([2.0, 4.0], 3.0), (Float64[], 3.0), (2.0, 3.0))
        expected = (+).(args...)
        for actual in (k(args...), op(args...))
            @test actual == expected
            @test typeof(actual) === typeof(expected)
        end
        @test total(args...) == sum(expected)
    end
    @test prepare(shared)(2.0, [3.0, 4.0]) == 9.0
    @test prepare(shared)([2.0, 4.0], [3.0, 4.0]) == [9.0, 11.0]
    @test prepare(addition; bound = (x = 2.0,))(3.0) == 5.0
    @test prepare(addition; bound = (x = 2.0, y = 3.0))() == 5.0

    vectors, vector_total = prepare(vector_cells), prepare(vector_cells; want = :total)
    for x in (2.0, fill(2.0), [2.0, 4.0], 3.0)
        expected = (a -> [a, 2a]).(x)
        @test vectors(x) == expected
        @test typeof(vectors(x)) === typeof(expected)
        @test vector_total(x) == sum(expected)
    end
    composed = prepare(chain)
    for (x, y) in ((2.0, 3.0), (2.0, [3.0, 4.0]), ([2.0, 4.0], 3.0),
                   (2.0, Float64[]), (fill(2.0), 3.0))
        @test composed(x, y) == sum((x .+ 1) .* y)
    end
    collection_chain = prepare(vector_chain)
    for x in (2.0, [2.0, 4.0], Float64[], fill(3.0), 3.0)
        # Separate bindings matter: one dotted expression would fuse in Julia
        # and give a different domain for a collection-valued scalar cell.
        middle = (a -> [a, 2a]).(x)
        @test collection_chain(x) == sum.(middle)
    end
    safe = prepare(guarded)
    @test safe(-1.0, false) === 0.0
    @test safe(Float64[], true) === 0.0
    @test_throws DomainError safe(-1.0, true)
    small = prepare(addition; exemplars = ([1.0], 2.0))
    large = prepare(addition; exemplars = (ones(129), 2.0))
    @test nodes(code_expr(small)) == nodes(code_expr(large))
    @test occursin("CartesianIndices", string(code_expr(k)))
end

# A plate over an array's entries at a vector of indices (RKPPL's `z[group]`)
# composes into its consumer when the indices are declared as a vector: every
# such gather has their one axis. Undeclared indices might be one index, whose
# gather is a number, so that plate stays whole.
@kernel gathered_chain(q, idx::AbstractVector{Int}, s::Float64, y) = begin
    gathered = ReactiveKernels._readonly_gather(q, idx)
    scaled = plate(gathered) do a
        s * a
    end
    cells = plate(scaled, y) do m, b
        m * b
    end
    total = sum(cells)
    return total
end
@kernel gathered_chain_undeclared(q, idx, s::Float64, y) = begin
    gathered = ReactiveKernels._readonly_gather(q, idx)
    scaled = plate(gathered) do a
        s * a
    end
    cells = plate(scaled, y) do m, b
        m * b
    end
    total = sum(cells)
    return total
end

@testset "a plate over a gather at declared vector indices composes" begin
    materialized(k) = occursin("_plate_finish_output", string(code_expr(k)))
    q, s = [0.5, -1.0, 2.0, 0.25], 1.5
    cases = (([1, 3, 3, 2], [1.0, 2.0, -1.0, 0.5]), (Int[], Float64[]), ([4], 2.0))
    declared, undeclared = prepare(gathered_chain), prepare(gathered_chain_undeclared)
    @test !materialized(declared)
    @test materialized(undeclared)
    for (idx, y) in cases
        expected = sum((s .* q[idx]) .* y; init = 0.0)
        @test declared(q, idx, s, y) == expected
        @test undeclared(q, idx, s, y) == expected
    end
    # Bound indices carry their runs (`_readonly_gather_runs`).
    for (idx, y) in cases
        bound = prepare(gathered_chain; bound = (; idx))
        @test !materialized(bound)
        @test bound(q, s, y) == sum((s .* q[idx]) .* y; init = 0.0)
    end
    # One index gathers a number: Julia's broadcast then returns the cell.
    @test undeclared(q, 2, s, 3.0) == s * q[2] * 3.0
end
end
