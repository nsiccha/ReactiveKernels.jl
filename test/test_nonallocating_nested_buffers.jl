using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

module NestedBufferFixture
using ReactiveKernels
function total_cells(cells)
    total = 0.0
    for cell in cells, x in cell
        total += x
    end
    total
end
function total_groups(groups)
    total = 0.0
    for cells in groups
        total += total_cells(cells)
    end
    total
end
@kernel buffered(u, rows) = begin
    cells = plate(rows) do row
        a = u[1] .* row
        sin.(a) .+ cos.(u[2] .* a)
    end
    total = total_cells(cells)
end
function weighted(a, x)
    total = 0.0
    for i in eachindex(a, x)
        total += a[i] * x[i]
    end
    total
end
@kernel filled(u, x) = begin
    a = fill(u[1], length(x))
    total = weighted(a, x) + u[2]^2
end
scaled(a, row, offset) = [a[i] * row[i] + offset for i in eachindex(a, row)]
@kernel filled_cells(u, rows) = begin
    cells = plate(rows) do row
        a = fill(u[1], length(row))
        scaled(a, row, u[2])
    end
    total = total_cells(cells)
end
invalid_cell(u, row) = fill(u[1] / row[0], size(row))
@kernel guarded(u, rows, take) = begin
    cells = plate(rows) do row
        take ? sin.(u[1] .* row) : invalid_cell(u, row)
    end
    total = total_cells(cells)
end
# The result has one shape in every cell, the intermediates do not.
@kernel reduced(u, rows) = begin
    cells = plate(rows) do row
        a = sin.(u[1] .* row)
        b = a .* row
        [sum(a), sum(b)]
    end
    total = total_cells(cells)
end
@kernel nested(u, groups) = begin
    outer = plate(groups) do rows
        plate(rows) do row
            a = u[1] .* row
            sin.(a) .+ cos.(u[2] .* a)
        end
    end
    total = total_groups(outer)
end
# Each group's cells joined into one vector.
@kernel joined(u, groups) = begin
    outer = plate(groups) do rows
        inner = plate(rows) do row
            a = u[1] .* row
            sin.(a) .+ cos.(u[2] .* a)
        end
        reduce(vcat, inner)
    end
    total = total_cells(outer)
end
@kernel reshaped(u, rows) = begin
    cells = plate(rows) do row
        a = reshape(u[1] .* row, :, 1)
        vec(sin.(a))
    end
    total = total_cells(cells)
end
# A cell program of more than 32 steps, so its kernel has more than 32 slots:
# longer than the tuples Base's `map` keeps typed.
@kernel long_cells(u, rows) = begin
    cells = plate(rows) do row
        a1 = u[1] .* row
        a2 = sin.(a1) .* u[2]
        a3 = sin.(a2) .* u[1]
        a4 = sin.(a3) .* u[2]
        a5 = sin.(a4) .* u[1]
        a6 = sin.(a5) .* u[2]
        a7 = sin.(a6) .* u[1]
        a8 = sin.(a7) .* u[2]
        a9 = sin.(a8) .* u[1]
        a10 = sin.(a9) .* u[2]
        a11 = sin.(a10) .* u[1]
        sin.(a11) .* u[2]
    end
    total = total_cells(cells)
end

# Many operands at the plate boundary, independent of the cell's slot count.
macro wide_cells(n)
    columns = [Symbol(:column, i) for i in 1:n]
    offsets = [Symbol(:offset, i) for i in 1:n]
    scale = foldl((x, y) -> :($x + $y), offsets; init=:weight)
    esc(:(@kernel wide_cells(u, rows, $(columns...)) = begin
        cells = plate(u, rows, $(columns...)) do weight, row, $(offsets...)
            $scale .* row
        end
        total = total_cells(cells)
    end))
end
@wide_cells 31
end

const NB_EXT = Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt)
const NB_BACKEND = AutoEnzyme(mode=Enzyme.Reverse)
nb_nested(caches) = only(c[] for c in caches if c isa Base.RefValue &&
    c[] isa NB_EXT._NestedPlateCache)
nb_arrays(tables) = [slot[] for slot in tables.caches if slot isa Base.RefValue &&
    slot[] isa Array]
nb_nodes(ex) = ex isa Expr ? 1 + sum(nb_nodes, ex.args; init=0) : 0
function nb_bytes(k, u, rows)
    for _ in 1:2
        k(u, rows)
    end
    @allocated k(u, rows)
end
function nb_gradient_bytes(ad, g, args...)
    for _ in 1:2
        ad_value_and_gradient!(ad, g, args...)
    end
    @allocated ad_value_and_gradient!(ad, g, args...)
end
nb_rows(lengths) = [collect(range(0.2; step=0.1, length=n)) for n in lengths]
function nb_reference(u, rows)
    value, g1, g2 = 0.0, 0.0, 0.0
    for row in rows, x in row
        a = u[1] * x
        value += sin(a) + cos(u[2] * a)
        g1 += x * cos(a) - u[2] * x * sin(u[2] * a)
        g2 -= a * sin(u[2] * a)
    end
    value, [g1, g2]
end

# A successful first call at another length can leave a too-short shadow
# for the next call. Stop at a changed buffer before asking for that gradient.
@testset "a differentiated fill keeps its seeded length" begin
    u = [0.7, -0.3]
    g = similar(u)
    x3, x5 = collect(1.0:3.0), collect(1.0:5.0)
    k = prepare_nonallocating(NestedBufferFixture.filled, u, x3;
        have=(:u, :x), want=:total)
    ad = prepare_ad(k, NB_BACKEND, u, x3; active=:u)
    slot = only(s for s in last(ad.external_values).data if
        s isa Base.RefValue && s[] isa Vector{Float64})
    buffer = slot[]
    @test length(buffer) == 3
    for x in (x3, x5, x3, x5, x3, x5)
        value, _ = ad_value_and_gradient!(ad, g, u, x)
        @test value ≈ u[1] * sum(x) + u[2]^2
        @test g ≈ [sum(x), 2u[2]]
        @test slot[] === buffer
        @test length(buffer) == 3
        length(buffer) == 3 || break
    end
end

@testset "a differentiated ragged plate keeps its seeded lengths" begin
    u = [0.7, -0.3]
    g = similar(u)
    rows = nb_rows([2, 0, 5, 2, 3])
    changed = nb_rows([4, 0, 1, 4, 5])
    k = prepare_nonallocating(NestedBufferFixture.filled_cells, u, rows;
        have=(:u, :rows), want=:total)
    # Just the seeding evaluation. The first and last cells differ in length.
    ad = prepare_ad(k, NB_BACKEND, u, rows; active=:u, type_stability_level=:values)
    plate_cache = nb_nested(last(ad.external_values).data)
    step = only(findall(==(fill), plate_cache.kernel.callables))
    @test length(plate_cache.tables[end].caches[step][]) == length(last(rows))
    for data in (rows, changed, rows, changed, changed, rows)
        seeded = [(s, s[], length(s[])) for t in plate_cache.tables
                  for s in (t.caches[step],) if s[] !== nothing]
        value, _ = ad_value_and_gradient!(ad, g, u, data)
        expected = [sum(sum, data), sum(length, data)]
        @test value ≈ u[1] * expected[1] + u[2] * expected[2]
        @test g ≈ expected
        intact = all(s[] === a && length(a) == n for (s, a, n) in seeded)
        @test intact
        intact || break
    end
end

# Partitioned programs can borrow a view instead. Exercise the buffered
# gather directly through the differentiated driver and a reused DI cache.
function nb_lane_sum(x, lanes, slot)
    sum(NB_EXT.cache_fill!(slot, ReactiveKernels._LaneGather(), x, lanes, Ref(3)))
end
@testset "a differentiated lane gather keeps its seeded length" begin
    short, long = [3, 1, 3], [2, 1, 3, 1, 2]
    for x in ([2.0, 3.0, 5.0], [7.0])
        buffer = zeros(3)
        slot = Ref(buffer)
        gather = ReactiveKernels._LaneGather()
        n = Ref(3)    # the lanes a singleton `x` broadcasts over
        @test NB_EXT.cache_fill!(slot, gather, x, short, n) === buffer
        before = copy(buffer)
        @test NB_EXT.cache_fill!(slot, gather, x, long, n) == gather(x, long, n)
        @test buffer == before
        @test isempty(NB_EXT.cache_fill!(slot, gather, x, Int[], n))
        @test buffer == before
        context = DifferentiationInterface.Cache(slot)
        g = similar(x)
        prep = prepare_gradient(nb_lane_sum, NB_BACKEND, x, Constant(short), context)
        for lanes in (short, long, short, long, long, short)
            value, _ = value_and_gradient!(nb_lane_sum, g, prep, NB_BACKEND,
                                            x, Constant(lanes), context)
            indices = length(x) == 1 ? ones(Int, length(lanes)) : lanes
            @test value == sum(x[indices])
            @test g == [count(==(i), indices) for i in eachindex(x)]
            @test slot[] === buffer
            @test length(buffer) == 3
            length(buffer) == 3 || break
        end
    end
end

@testset "ragged array cells keep their intermediate buffers" begin
    for matrix in (false, true)
        # Cells 1 and 4 have equal shapes, the others their own.
        rows = nb_rows([2, 0, 5, 2, 3])
        matrix && (rows = [reshape(row, :, 1) for row in rows])
        u = [0.7, -0.3]
        originals = deepcopy((u, rows))
        ordinary = prepare(NestedBufferFixture.buffered; have=(:u, :rows), want=:total)
        k = prepare_nonallocating(ordinary, u, rows)
        # The first call learns the shapes, the second fills the buffers.
        k(u, rows)
        k(u, rows)
        cache = nb_nested(k.caches)
        tables = cache.tables
        @test tables[1] === tables[4]
        @test length(unique(objectid, tables)) == 4
        buffers = map(nb_arrays, tables)
        @test all(!isempty, buffers)
        for point in (u, u .+ 0.2, u)
            @test k(point, rows) ≈ nb_reference(point, rows)[1]
            @test k(point, rows) ≈ ordinary(point, rows)
            @test cache.tables === tables
            @test all(all(a === b for (a, b) in zip(nb_arrays(tables[i]), buffers[i]))
                for i in eachindex(buffers))
        end
        @test nb_bytes(k, u, rows) == 0

        ad = prepare_ad(k, NB_BACKEND, u, rows; active=:u)
        plain = prepare_ad(ordinary, NB_BACKEND, u, rows; active=:u)
        owned = nb_nested(last(ad.external_values).data)
        @test owned !== cache && owned.tables !== tables
        @test owned.tables[1] === owned.tables[4]
        @test length(unique(objectid, owned.tables)) == 4
        for i in eachindex(tables)
            @test owned.tables[i] !== tables[i]
            @test owned.result[i] !== cache.result[i]
            @test all(a !== b for a in nb_arrays(owned.tables[i]), b in buffers[i])
        end
        g, refg = similar(u), similar(u)
        for point in (u, u .+ 0.2, u)
            # A primal call must not change any AD-owned buffer.
            k(point .+ 0.1, rows)
            v, _ = ad_value_and_gradient!(ad, g, point, rows)
            refv, _ = ad_value_and_gradient!(plain, refg, point, rows)
            expected, analytic = nb_reference(point, rows)
            @test v ≈ refv ≈ expected
            @test g ≈ refg ≈ analytic
        end
        @test (u, rows) == originals
    end
end

# A ragged plate's repeated gradient allocates no more than an equal one's.
@testset "ragged shapes add nothing to a repeated gradient" begin
    u = [0.7, -0.3]
    bytes = map(([4, 4, 4, 4], [2, 6, 3, 5])) do lengths
        rows = nb_rows(lengths)
        k = prepare_nonallocating(NestedBufferFixture.buffered, u;
            have=(:u, :rows), want=:total, bound=(; rows))
        ad = prepare_ad(k, NB_BACKEND, u; active=:u)
        g = similar(u)
        nb_gradient_bytes(ad, g, u)
    end
    @test bytes[2] <= bytes[1]
end

# Equal results do not hide intermediates of different shapes: the cells keep
# their own buffers, and a ragged plate allocates what an equal one does.
@testset "ragged intermediates of equal results" begin
    u = [0.7]
    found = map(([4, 4, 4, 4], [2, 6, 3, 5])) do lengths
        rows = nb_rows(lengths)
        ordinary = prepare(NestedBufferFixture.reduced; have=(:u, :rows), want=:total)
        k = prepare_nonallocating(ordinary, u, rows)
        ad = prepare_ad(k, NB_BACKEND, u, rows; active=:u)
        plain = prepare_ad(ordinary, NB_BACKEND, u, rows; active=:u)
        g, refg = similar(u), similar(u)
        @test ad_value_and_gradient!(ad, g, u, rows)[1] ≈
            ad_value_and_gradient!(plain, refg, u, rows)[1]
        @test g ≈ refg
        nb_bytes(k, u, rows), nb_gradient_bytes(ad, g, u, rows)
    end
    @test found[2][1] <= found[1][1]
    @test found[2][2] <= found[1][2]
end

@testset "a plate inside a ragged plate keeps its buffers" begin
    groups = [nb_rows([2, 3]), nb_rows([4]), nb_rows(Int[]), nb_rows([1, 5, 2]), nb_rows([2, 3])]
    u = [0.7, -0.3]
    ordinary = prepare(NestedBufferFixture.nested; have=(:u, :groups), want=:total)
    k = prepare_nonallocating(ordinary, u, groups)
    for point in (u, u .+ 0.2, u)
        @test k(point, groups) ≈ ordinary(point, groups)
        @test k(point, groups) ≈ sum(nb_reference(point, rows)[1] for rows in groups)
    end
    @test nb_bytes(k, u, groups) == 0
    tables = nb_nested(k.caches).tables
    @test tables[1] === tables[5]
    @test length(unique(objectid, tables)) == 4
end

# Preparing these gradients used to stay in Julia's type inference for more
# than twenty minutes on Julia 1.10 (`_ad_na_seed_value`).
@testset "gradients of a plate inside a ragged plate" begin
    groups = [nb_rows([2, 3]), nb_rows([4]), nb_rows(Int[]), nb_rows([1, 5, 2]), nb_rows([2, 3])]
    u = [0.7, -0.3]
    # `reduce(vcat, ...)` has nothing to start from in a group without cells.
    for (spec, groups) in ((NestedBufferFixture.nested, groups),
                           (NestedBufferFixture.joined, groups[[1, 2, 4, 5]]))
        ordinary = prepare(spec; have=(:u, :groups), want=:total)
        k = prepare_nonallocating(ordinary, u, groups)
        ad = prepare_ad(k, NB_BACKEND, u, groups; active=:u)
        plain = prepare_ad(ordinary, NB_BACKEND, u, groups; active=:u)
        g, refg = similar(u), similar(u)
        for point in (u, u .+ 0.2, u), cells in (groups, groups[[2, 4]])
            # A primal call must not change what the gradient reads.
            k(point .+ 0.1, cells)
            v, _ = ad_value_and_gradient!(ad, g, point, cells)
            refv, _ = ad_value_and_gradient!(plain, refg, point, cells)
            expected = sum(nb_reference(point, rows)[1] for rows in cells)
            analytic = sum(nb_reference(point, rows)[2] for rows in cells)
            @test v ≈ refv ≈ expected
            @test g ≈ refg ≈ analytic
        end
    end
end

# The reference derivatives are those of sin(u1 x) + cos(u1 u2 x).
@testset "forward and second derivatives of ragged cells" begin
    rows = nb_rows([2, 0, 5, 2, 3])
    u, v = [0.7, -0.3], [0.4, 1.1]
    forward = AutoEnzyme(; mode=Enzyme.Forward)
    ordinary = prepare(NestedBufferFixture.buffered; have=(:u, :rows), want=:total)
    k = prepare_nonallocating(ordinary, u, rows)
    k(u, rows)
    k(u, rows)
    push = prepare_ad_pushforward(k, forward, (v,), u, rows; active=:u)
    second = prepare_ad_hvp(k, SecondOrder(forward, NB_BACKEND), (v,), u, rows; active=:u)
    for point in (u, u .+ 0.2, u)
        hessian = zeros(2, 2)
        for row in rows, x in row
            s, c = sincos(point[1] * point[2] * x)
            hessian[1, 1] -= x^2 * sin(point[1] * x) + (point[2] * x)^2 * c
            hessian[2, 2] -= (point[1] * x)^2 * c
            hessian[1, 2] -= x * s + point[1] * point[2] * x^2 * c
        end
        hessian[2, 1] = hessian[1, 2]
        @test only(ad_pushforward(push, (v,), point, rows)) ≈ sum(nb_reference(point, rows)[2] .* v)
        @test only(ad_hvp(second, (v,), point, rows)) ≈ hessian * v
    end
end

@testset "cell counts and shapes stay runtime data" begin
    u = [0.7, -0.3]
    rows = nb_rows([2, 3])
    ordinary = prepare(NestedBufferFixture.buffered; have=(:u, :rows), want=:total)
    k = prepare_nonallocating(ordinary, u, rows)
    ad = prepare_ad(k, NB_BACKEND, u, rows; active=:u)
    g = similar(u)
    for lengths in ([2, 3], [3, 1, 4, 0, 2, 5, 1], Int[], [0], [1, 4])
        changed = nb_rows(lengths)
        expected, analytic = nb_reference(u, changed)
        @test k(u, changed) ≈ expected
        @test nb_bytes(k, u, changed) == 0
        v, _ = ad_value_and_gradient!(ad, g, u, changed)
        @test v ≈ expected
        @test g ≈ analytic
        # Binding different extents retains both the enclosing program and
        # the cell body: an array of slots grows, never emitted Julia code.
        bound = prepare_nonallocating(NestedBufferFixture.buffered, u;
            have=(:u, :rows), want=:total, bound=(rows=changed,))
        @test nb_nodes(code_expr(bound)) == nb_nodes(code_expr(
            prepare_nonallocating(NestedBufferFixture.buffered, u;
                have=(:u, :rows), want=:total, bound=(; rows))))
        @test nb_nodes(code_expr(nb_nested(bound.caches).kernel)) ==
            nb_nodes(code_expr(nb_nested(k.caches).kernel))
        @test isconcretetype(eltype(nb_nested(bound.caches).tables))
    end
end

@testset "chosen buffers preserve lazy guards and reshape derivatives" begin
    u, rows = [0.7], nb_rows([2, 0, 3])
    for spec in (NestedBufferFixture.guarded, NestedBufferFixture.reshaped)
        guarded = spec === NestedBufferFixture.guarded
        have = guarded ? (:u, :rows, :take) : (:u, :rows)
        args = guarded ? (u, rows, true) : (u, rows)
        ordinary = prepare(spec; have, want=:total)
        k = prepare_nonallocating(ordinary, args...)
        ad = prepare_ad(k, NB_BACKEND, args...; active=:u)
        plain = prepare_ad(ordinary, NB_BACKEND, args...; active=:u)
        g, refg = similar(u), similar(u)
        for point in (u, u .+ 0.2, u)
            inputs = guarded ? (point, rows, true) : (point, rows)
            k(inputs...)
            v, _ = ad_value_and_gradient!(ad, g, inputs...)
            refv, _ = ad_value_and_gradient!(plain, refg, inputs...)
            @test v ≈ refv
            @test g ≈ refg
            @test g[1] ≈ sum((x * cos(point[1] * x) for row in rows for x in row); init=0.0)
        end
        if guarded
            @test_throws BoundsError k(u, rows, false)
            @test k(u, rows, true) ≈ ordinary(u, rows, true)
        else
            primal = nb_nested(k.caches)
            owned = nb_nested(last(ad.external_values).data)
            @test all(count(isnothing, a.caches) > count(isnothing, p.caches)
                for (p, a) in zip(primal.tables, owned.tables))
        end
    end
end

function nb_long_reference(u, rows)
    total = 0.0
    for row in rows, x in row
        a = u[1] * x
        for step in 2:12
            a = sin(a) * u[iseven(step) ? 2 : 1]
        end
        total += a
    end
    total
end

# Snag nested-plate-gro-76366d45: past 32 slots, the fresh tables a new shape
# takes were built by Base's `map`, inferred as `Tuple`, so the plate's driver
# stored them with a call dispatched at run time and a strict preparation
# refused the program.
@testset "cells of more than 32 slots prepare type stable" begin
    u = [0.7, -0.3]
    ordinary = prepare(NestedBufferFixture.long_cells; have=(:u, :rows), want=:total)
    for lengths in ([2, 0, 5, 2, 3], [4, 1], Int[])
        rows = nb_rows(lengths)
        originals = deepcopy((u, rows))
        k = prepare_nonallocating(ordinary, u, rows; type_stability=:error)
        cache = nb_nested(k.caches)
        @test fieldcount(typeof(getfield(cache.kernel, :caches))) > 32
        # The first call learns the shapes, the later ones reuse the buffers.
        for _ in 1:3
            @test k(u, rows) ≈ nb_long_reference(u, rows)
        end
        @test k(u, rows) ≈ ordinary(u, rows)
        if lengths == [2, 0, 5, 2, 3]
            # Cells 1 and 4 have equal shapes; each other shape took fresh tables.
            @test cache.tables[1] === cache.tables[4]
            @test length(unique(objectid, cache.tables)) == 4
        end
        @test (u, rows) == originals
    end
end

@testset "strict gradient preparation of a plate with 33 operands and array results" begin
    u = [1.0, 2.0, 3.0]
    rows = [[1.0, 2.0], Float64[], [4.0]]
    columns = NamedTuple{ntuple(i -> Symbol(:column, i), 31)}(
        ntuple(i -> [i, i + 1.0, i + 2.0], 31))
    bound = (; rows, columns...)
    saved = deepcopy(bound)
    k = prepare_nonallocating(NestedBufferFixture.wide_cells, u;
        bound, want=:total, type_stability=:error)
    cache = nb_nested(k.caches)
    @test length(getfield(cache.kernel, :inputs)) == 33
    ad = prepare_ad(k, NB_BACKEND, u; active=:u, type_stability=:error)
    @test nb_nested(last(ad.external_values).data) !== cache
    for point in (u, u .+ 0.5)
        value, gradient = ad_value_and_gradient(ad, point)
        expected = sum((point[i] + sum(column[i] for column in columns)) * sum(rows[i])
                       for i in eachindex(rows))
        @test value == k(point) == expected
        @test gradient == sum.(rows)
    end
    @test bound == saved
end

@testset "tuple results of 32 or more entries keep their types" begin
    for n in (31, 32, 40)
        value = ntuple(i -> isodd(i) ? [0.1i, 0.2] : (i, 2.0), n)
        named = NamedTuple{ntuple(i -> Symbol(:f, i), n)}(value)
        destination = deepcopy(value)
        reused = @inferred NB_EXT._nested_plate_reuse(destination, value)
        @test reused == value
        @test reused[1] === destination[1]
        named_destination = deepcopy(named)
        named_reused = @inferred NB_EXT._nested_plate_reuse(named_destination, named)
        @test named_reused == named
        @test named_reused.f1 === named_destination.f1
        @test @inferred(NB_EXT._keeps_buffers(value, value))
        @test !NB_EXT._keeps_buffers(value, deepcopy(value))
    end
end
