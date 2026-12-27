module ScanCellCaptureTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test

@kernel recurrent(z::Vector{Float64}, gain::Float64, n::Int,
        group::Vector{Int}, rows::Vector{Vector{Int}},
        positions::Vector{Int}, steps::Vector{Int}) = begin
    values = reshape(z, n, 1)
    scale = exp.(gain .* values[group])
    cells = plate(positions) do p
        lookup = vec(rows)
        path = scan(steps; init = 0.0) do carry, t
            next = carry + (scale[lookup[p]])[t]
            (next, next)
        end
        sum(path)
    end
    return cells
end

# The scan's iterated element must not be mistaken for an unchanged outer
# cell index. This program actually reads a different subject at each step.
@kernel cross_subject(z::Vector{Float64}, n::Int,
        positions::Vector{Int}, steps::Vector{Int}) = begin
    values = reshape(z, n, 1)
    scale = exp.(values)
    cells = plate(positions) do p
        path = scan(steps; init = 0.0) do carry, t
            next = carry + scale[t] + p
            (next, next)
        end
        sum(path)
    end
    return cells
end

@kernel with_history(z::Vector{Float64}, n::Int, positions::Vector{Int},
        steps::Vector{Int}) = begin
    values = reshape(z, n, 1)
    scale = exp.(values)
    cells = plate(positions) do p
        path = scan(steps; init = 0.0, history = -1.0) do carry, t, earlier
            next = (t == 1 ? carry : earlier[t - 1]) + scale[p]
            (next, next)
        end
        sum(path)
    end
    return cells
end

astsize(x::Expr) = 1 + sum(astsize, x.args; init = 0)
astsize(x) = 0

# Registered Enzyme cannot always classify a cell window's returned integer
# rows beside its active data (Enzyme dogfood repair f9c2eee). Acceptance on
# that repair requires ordinary static Reverse, as the other cell tests do.
function static_reverse(f)
    try
        f()
    catch err
        err isa Enzyme.Compiler.EnzymeRuntimeActivityError || rethrow()
        get(ENV, "RK_TEST_REQUIRE_STATIC_ENZYME", "0") == "1" && rethrow()
        @test_broken false
    end
end

@testset "scan captures retain the outer cell's rows" begin
    allocated, sizes = Int[], Int[]
    for n in (3, 3000)
        data = (; n, group = repeat(1:n, 2),
            rows = [[i, n + i] for i in 1:n], positions = collect(1:n), steps = [1, 2])
        saved = deepcopy(data)
        z = sin.(1:n) ./ 10
        spec = plate_cell(recurrent, :cells; index = :i, locality = :error)
        cell = prepare(spec; have = (:z, :gain, keys(data)..., :i), want = :cells_cell, bound = data)
        full = prepare(recurrent; have = (:z, :gain, keys(data)...), bound = data)
        for gain in (0.0, 0.7), i in (1, 2, n)
            @test cell(z, gain, i) ≈ 3exp(gain * z[i])
            @test partition_footprint(cell, z, gain, i).z == [i]
        end
        @test [cell(z, 0.7, i) for i in 1:n] ≈ full(z, 0.7)
        @test all(e.status === :rows for e in partition_locality(cell)
            if e.value === :scale)
        cell(z, 0.7, 2)
        push!(allocated, @allocated cell(z, 0.7, 2))
        push!(sizes, astsize(code_expr(cell)))
        static_reverse() do
            ad = prepare_ad(cell, AutoEnzyme(; mode = Enzyme.Reverse), z, 0.7, 2;
                active = :z)
            for gain in (0.0, 0.7)
                value, gradient = ad_value_and_gradient(ad, z, gain, 2)
                expected = zeros(n)
                expected[2] = 3gain * exp(gain * z[2])
                @test value ≈ cell(z, gain, 2)
                @test gradient ≈ expected
            end
        end
        @test data == saved
    end
    @test allocated[2] <= allocated[1] + 256
    @test sizes[2] == sizes[1]
end

@testset "scan capture proofs preserve inactive invalid reads" begin
    z = [0.1, -0.2, 0.3]
    for steps in (Int[], [1])
        data = (; n = 3, group = [1, 2, 3], rows = [[99], [2], [3]],
            positions = [1, 2, 3], steps)
        cell = prepare(plate_cell(recurrent, :cells; index = :i, locality = :error);
            have = (:z, :gain, keys(data)..., :i), want = :cells_cell, bound = data)
        full = prepare(recurrent; have = (:z, :gain, keys(data)...), bound = data)
        if isempty(steps)
            @test cell(z, 0.7, 1) == 0.0
            @test full(z, 0.7) == zeros(3)
        else
            @test_throws BoundsError cell(z, 0.7, 1)
            @test_throws BoundsError full(z, 0.7)
        end
    end
    data = (; n = 3, positions = [1, 2, 3], steps = [1, 2, 3])
    cell = prepare(plate_cell(cross_subject, :cells; index = :i, locality = :error);
        have = (:z, keys(data)..., :i), want = :cells_cell, bound = data)
    footprint = partition_footprint(cell, z, 1).z
    @test footprint === :whole || footprint == [1, 2, 3]
    @test cell(z, 1) ≈ sum(cumsum(exp.(z) .+ 1))
    unbound = prepare(plate_cell(recurrent, :cells; index = :i, locality = :error);
        have = (:z, :gain, :n, :group, :rows, :positions, :steps, :i), want = :cells_cell)
    args = (z, 0.7, 3, [1, 2, 3], [[1], [2], [3]], [1, 2, 3], [1], 1)
    @test unbound(args...) ≈ exp(0.7z[1])
    @test partition_footprint(unbound, args...).z === :whole
end

@testset "scan history stays separate from shared outer indices" begin
    data = (; n = 3, positions = [1, 2, 3], steps = [1, 2])
    cell = prepare(plate_cell(with_history, :cells; index = :i, locality = :error);
        have = (:z, keys(data)..., :i), want = :cells_cell, bound = data)
    z = [0.1, -0.2, 0.3]
    for i in 1:3
        @test cell(z, i) ≈ 3exp(z[i])
        @test partition_footprint(cell, z, i).z == [i]
    end
end

# A plate in front of the cell, whose scan reads a vector at the plate's own
# index: the cell reads that plate at rows, so it needs the vector there only
# (snag `scan-cell-footpr-26e12289`).
@kernel scanned_paths(a::AbstractVector{Float64}, units::Vector{Int}, steps::Vector{Int},
        rows::Vector{Vector{Int}}) = begin
    phi = tanh.(a)
    paths = plate(units) do i
        path = scan(1:steps[i]; init = 0.0) do carry, _
            next = 1 + phi[i] * carry
            (next, next)
        end
        sum(path)
    end
    totals = plate(rows) do r
        sum(abs2, paths[r])
    end
    return totals
end
# The same program with the read bound before the loop.
@kernel bound_paths(a::AbstractVector{Float64}, units::Vector{Int}, steps::Vector{Int},
        rows::Vector{Vector{Int}}) = begin
    phi = tanh.(a)
    paths = plate(units) do i
        p = phi[i]
        path = scan(1:steps[i]; init = 0.0) do carry, _
            next = 1 + p * carry
            (next, next)
        end
        sum(path)
    end
    totals = plate(rows) do r
        sum(abs2, paths[r])
    end
    return totals
end
@kernel labelled_paths(a::AbstractVector{Float64}, units::Vector{Int}, steps::Vector{Int},
        rows::Vector{Vector{Int}}, label::Vector{Symbol}) = begin
    phi = tanh.(a)
    paths = plate(units) do i
        path = scan(1:steps[i]; init = 0.0) do carry, _
            next = 1 + phi[i] * carry
            (next, next)
        end
        sum(path)
    end
    totals = plate(rows) do r
        sum(abs2, paths[r])
    end
    return totals
end
# The scan reads the input itself, through an index array.
@kernel looked_up_paths(a::AbstractVector{Float64}, units::Vector{Int}, steps::Vector{Int},
        rows::Vector{Vector{Int}}, group::Vector{Int}) = begin
    paths = plate(units) do i
        path = scan(1:steps[i]; init = 0.0) do carry, _
            next = 1 + a[group[i]] * carry
            (next, next)
        end
        sum(path)
    end
    totals = plate(rows) do r
        sum(abs2, paths[r])
    end
    return totals
end
# A lazy branch on a value known only at the call.
@kernel branched_paths(a::AbstractVector{Float64}, s::Float64, units::Vector{Int},
        rows::Vector{Vector{Int}}) = begin
    phi = tanh.(a)
    paths = plate(units) do i
        s > 0 ? phi[i] : 0.5
    end
    totals = plate(rows) do r
        sum(abs2, paths[r])
    end
    return totals
end
# The scan reads rows of a matrix input.
@kernel matrix_paths(a::AbstractMatrix{Float64}, units::Vector{Int}, steps::Vector{Int},
        rows::Vector{Vector{Int}}) = begin
    paths = plate(units, steps) do i, n
        path = scan(1:n; init = 0.0) do carry, _
            next = a[i, 2] + a[i, 1] * carry
            (next, next)
        end
        sum(path)
    end
    totals = plate(rows) do r
        sum(abs2, paths[r])
    end
    return totals
end
# The plate's index is itself computed from an input at the rows read.
@kernel relabelled_paths(a::AbstractVector{Float64}, z::Vector{Int}, steps::Vector{Int},
        rows::Vector{Vector{Int}}) = begin
    phi = tanh.(a)
    entries = z .+ 1
    paths = plate(entries, steps) do q, n
        path = scan(1:n; init = 0.0) do carry, _
            next = 1 + phi[q] * carry
            (next, next)
        end
        sum(path)
    end
    totals = plate(rows) do r
        sum(abs2, paths[r])
    end
    return totals
end
# `level` has no row form: every row of it reads all earlier entries. `phi` is
# read in a scan and, through `scaled`, at rows outside one.
@kernel accumulated_paths(a::AbstractVector{Float64}, units::Vector{Int}, steps::Vector{Int},
        rows::Vector{Vector{Int}}) = begin
    level = cumsum(a)
    phi = tanh.(level)
    paths = plate(units) do i
        path = scan(1:steps[i]; init = 0.0) do carry, _
            next = 1 + phi[i] * carry
            (next, next)
        end
        sum(path)
    end
    scaled = 2 .* phi
    totals = plate(rows) do r
        sum(abs2, paths[r]) + sum(scaled[r])
    end
    return totals
end

struct RecordedReads <: AbstractVector{Float64}
    values::Vector{Float64}
    seen::Vector{Int}
end
Base.size(v::RecordedReads) = size(v.values)
Base.IndexStyle(::Type{RecordedReads}) = IndexLinear()
Base.getindex(v::RecordedReads, i::Int) = (push!(v.seen, i); v.values[i])

scan_path(x, n) = sum(accumulate((carry, _) -> 1 + x * carry, 1:n; init = 0.0); init = 0.0)
cell_of(k, data; bound = data) = prepare(plate_cell(k, :totals; index = :k, locality = :error);
    have = (:a, keys(data)..., :k), want = :totals_cell, bound)

@testset "a producer plate's scan reads a vector at the cell's rows" begin
    allocated, sizes = Int[], Int[]
    for n in (4, 4000)
        data = (; units = collect(n:-1:1), steps = [mod(i, 4) for i in 1:n],
            rows = [[k, mod1(k + 1, n)] for k in 1:n])
        saved = deepcopy(data)
        a = sin.(1:n) ./ 2
        cell, named = cell_of(scanned_paths, data), cell_of(bound_paths, data)
        unbound = cell_of(scanned_paths, data; bound = (;))
        full = prepare(scanned_paths; have = (:a, keys(data)...), bound = data)
        paths = [scan_path(tanh(a[i]), data.steps[i]) for i in data.units]
        for k in (1, 2, n)
            expected = sum(abs2, paths[data.rows[k]])
            read = sort(data.units[data.rows[k]])
            @test cell(a, k) ≈ expected ≈ named(a, k) ≈ unbound(a, data..., k)
            @test partition_footprint(cell, a, k).a == read
            @test partition_footprint(named, a, k).a == read
            @test partition_footprint(unbound, a, data..., k).a == read
            tracked = RecordedReads(a, Int[])
            @test unbound(tracked, data..., k) ≈ expected
            @test sort!(unique(tracked.seen)) == read
        end
        @test full(a) ≈ [sum(abs2, paths[r]) for r in data.rows]
        @test all(e.status === :rows for e in partition_locality(cell) if e.value === :phi)
        cell(a, 2)
        push!(allocated, @allocated cell(a, 2))
        push!(sizes, astsize(code_expr(cell)))
        static_reverse() do
            ad = prepare_ad(cell, AutoEnzyme(; mode = Enzyme.Reverse), a, 2; active = :a)
            reference = prepare_ad(named, AutoEnzyme(; mode = Enzyme.Reverse), a, 2; active = :a)
            value, gradient = ad_value_and_gradient(ad, a, 2)
            @test value ≈ cell(a, 2)
            @test gradient ≈ last(ad_value_and_gradient(reference, a, 2))
            h = 1e-6
            for i in data.units[data.rows[2]]
                up, down = copy(a), copy(a)
                up[i] += h
                down[i] -= h
                @test gradient[i] ≈ (cell(up, 2) - cell(down, 2)) / 2h rtol = 1e-5 atol = 1e-8
            end
        end
        @test data == saved
    end
    @test allocated[2] <= allocated[1] + 256
    @test sizes[2] == sizes[1]
end

@testset "a partition reads its rows' entries through a producer plate's scan" begin
    data = (; units = [3, 1, 4, 2], steps = [2, 3, 0, 1], rows = [[1], [2, 3], Int[], [4, 1]],
        label = [:x, :y, :x, :y])
    a = [0.3, -0.2, 0.7, 0.1]
    part = prepare(plate_partition(labelled_paths, :totals; by = :label, index = :part);
        have = (:a, keys(data)..., :part), want = :partition_total, bound = data)
    paths = [scan_path(tanh(a[i]), data.steps[i]) for i in data.units]
    for label in (:x, :y)
        ks = findall(==(label), data.label)
        @test part(a, label) ≈ sum(k -> sum(abs2, paths[data.rows[k]]; init = 0.0), ks)
        @test partition_footprint(part, a, label).a ==
            sort!(unique(data.units[reduce(vcat, data.rows[ks])]))
    end
end

@testset "a producer plate's reads that never run request nothing invalid" begin
    a = [0.3, -0.2, 0.7]
    for k in (scanned_paths, bound_paths), bind in (true, false)
        data = (; units = [9, 1, 3], steps = [2, 1, 2, 0, 0, 0, 0, 0, 0], rows = [[1], [2, 3]])
        cell = cell_of(k, data; bound = bind ? data : (;))
        args = bind ? () : Tuple(data)
        if k === scanned_paths
            # Unit 9 has no entry of `phi`, and its scan runs no step.
            @test cell(a, args..., 1) == 0.0
            @test partition_footprint(cell, a, args..., 1).a == Int[]
        else
            @test_throws BoundsError cell(a, args..., 1)
        end
        @test partition_footprint(cell, a, args..., 2).a == [1, 3]
        # One step reads it.
        invalid = (; data..., steps = [2, 1, 2, 0, 0, 0, 0, 0, 1])
        failing = cell_of(k, invalid; bound = bind ? invalid : (;))
        @test_throws BoundsError failing(a, (bind ? () : Tuple(invalid))..., 1)
    end
    for (group, steps, read) in (([7, 2], [0, 1], [2]), ([3, 2], [1, 1], [2, 3]))
        data = (; units = [1, 2], steps, rows = [[1, 2]], group)
        cell = cell_of(looked_up_paths, data)
        @test cell(a, 1) ≈ sum(abs2, (scan_path(steps[i] == 0 ? NaN : a[group[i]], steps[i])
                                      for i in 1:2))
        @test partition_footprint(cell, a, 1).a == read
    end
    data = (; units = [1, 2, 5], rows = [[2, 1], [3]])
    cell = prepare(plate_cell(branched_paths, :totals; index = :k, locality = :error);
        have = (:a, :s, :units, :rows, :k), want = :totals_cell, bound = data)
    @test cell(a, 1.0, 1) ≈ tanh(a[1])^2 + tanh(a[2])^2
    @test cell(a, -1.0, 1) == 0.5
    @test partition_footprint(cell, a, -1.0, 1).a == [1, 2]
    @test cell(a, -1.0, 2) == 0.25
    @test partition_footprint(cell, a, -1.0, 2).a == Int[]
    @test_throws BoundsError cell(a, 1.0, 2)
end

@testset "a producer plate's scan reads a matrix input's rows" begin
    # Unit 5 has no row of `a`, though 5 is a linear position of it; 99 is neither.
    for unit in (5, 99)
        data = (; units = [1, unit, 3], steps = [2, 0, 1], rows = [[1], [2], [3, 1]])
        a = [0.3 0.6; -0.2 0.4; 0.7 -0.5]
        cell = cell_of(matrix_paths, data)
        full = prepare(matrix_paths; have = (:a, keys(data)...), bound = data)
        @test [cell(a, k) for k in 1:3] ≈ full(a)
        @test partition_footprint(cell, a, 1).a == [1, 4]
        @test !(partition_footprint(cell, a, 2).a === :whole)
        @test partition_footprint(cell, a, 3).a == [1, 3, 4, 6]
    end
end

# A gather reads its index whole. An index computed at the cell's rows stays
# there, so its own inputs keep their footprint.
@testset "a producer plate's computed index stays at rows" begin
    data = (; steps = [2, 1, 1], rows = [[1], [2, 3]])
    a, z = [0.3, -0.2, 0.7], [2, 0, 1]
    cell = prepare(plate_cell(relabelled_paths, :totals; index = :k, locality = :error);
        have = (:a, :z, :steps, :rows, :k), want = :totals_cell, bound = data)
    @test cell(a, z, 2) ≈ sum(abs2, [scan_path(tanh(a[z[i] + 1]), data.steps[i]) for i in 2:3])
    @test partition_footprint(cell, a, z, 1).z == [1]
    @test partition_footprint(cell, a, z, 2).z == [2, 3]
end

# A read that may not run is no reason to refuse a cell: what has no row form is
# computed whole for it, also where another reader asks for it at rows.
@testset "a producer plate's scan reads a value without rows whole" begin
    data = (; units = [1, 2, 3], steps = [1, 2, 3], rows = [[1], [2, 3]])
    a = [0.3, -0.2, 0.7]
    cell = cell_of(accumulated_paths, data)
    level = tanh.(cumsum(a))
    @test cell(a, 2) ≈ sum(abs2, [scan_path(level[i], data.steps[i]) for i in 2:3]) +
                       2sum(level[2:3])
    @test partition_footprint(cell, a, 2).a === :whole
    @test only(e.status for e in partition_locality(cell) if e.value === :level) === :shared
end
end
