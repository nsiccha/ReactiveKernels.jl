# `plate_partition` in the device form: each slot sums the cells of its own
# label, in one loop that allocates nothing. The table of rows is made once,
# with the data.
module PartitionDeviceTests
using ReactiveKernels, ReactiveKernelsCpp, ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice, Test
import Enzyme
include("plate_partition_cases.jl")

const DATA = Base.structdiff(UNITS, NamedTuple{(:scale, :q)})
callee(spec, have = (:q, :scale, :label); kwargs...) =
    KernelCallee(spec; have, want = :total, bound = Base.structdiff(DATA, NamedTuple{have}), kwargs...)
@noinline launch_bytes(m, numbers, results, inputs) =
    (launch!(m, numbers, results, inputs); @allocated launch!(m, numbers, results, inputs))
const V = Vector{Float64}

@testset "each slot sums the cells of its label" begin
    unit = callee(both)
    p = Procedure(:units; inputs = [:q => V, :scale => Float64, :label => Int], outputs = :total,
                  body = [Call(:total, unit, (:q, :scale, :label))])
    labels, slots = [40, 20, 10, 30, 20], 5
    q = [UNITS.q[i] + 0.1 * s for i in 1:8, s in 1:slots]
    expected = [native_partition(UNITS.scale, q[:, s], values(DATA)..., labels[s]) for s in 1:slots]
    @test [interpret(p, q[:, s], UNITS.scale, labels[s]) for s in 1:slots] ≈ expected
    m = prepare_device(p, slots; storage = storage_needed(p, q[:, 1], UNITS.scale, 20))
    totals, numbers = zeros(slots), fill(-1, slots)
    launch!(m, numbers, (totals,), (q, UNITS.scale, labels))
    @test all(iszero, numbers) && totals ≈ expected
    @test launch_bytes(m, numbers, (totals,), (q, UNITS.scale, labels)) == 0
    # A label no table holds is a failure of its slot alone.
    launch!(m, numbers, (totals,), (q, UNITS.scale, [40, 15, 10, 30, 20]))
    @test iszero.(numbers) == [true, false, true, true, true]
    @test totals[[1, 3, 4, 5]] ≈ expected[[1, 3, 4, 5]]
    # The rows are sorted once: the kernel of the slots holds the table.
    kernel = ReactiveKernels._device_prepared(unit)
    @test any(c -> c isa Tuple{Vector{Int},Vector{Int}}, kernel.constants)
    @test !any(f -> f isa Union{ReactiveKernels._PartitionTable,ReactiveKernels._PartitionOrder}, kernel.callables)
    @test kernel(UNITS.q, UNITS.scale, 20) ≈ PARTITION_VALUES[2]
    @test_throws ArgumentError kernel(UNITS.q, UNITS.scale, 15)
    # Of a key that the caller gives, the rows would be sorted in every slot.
    free = KernelCallee(both; have = (:q, :scale, :label, :unit), want = :total, bound = Base.structdiff(DATA, NamedTuple{(:unit,)}))
    @test_throws "bind it with the data" ReactiveKernels._device_prepared(free)
    @test_throws "KernelCallee(spec; bound)" ReactiveKernels._device_binding(unit.prepared)
end

@testset "one cell for each label" begin
    given = (; unit = UNITS.unit)
    c = KernelCallee(alone; have = (:q, :scale, :label), want = :total, bound = given)
    kernel = ReactiveKernels._device_prepared(c)
    @test [kernel(UNITS.q, 0.7, label) for label in UNITS.unit] ≈ [c.prepared(UNITS.q, 0.7, label) for label in UNITS.unit]
    twice = KernelCallee(alone; have = (:q, :scale, :label), want = :total, bound = (; unit = [10, 20, 20, 40]))
    @test_throws "once" ReactiveKernels._device_prepared(twice)(UNITS.q, 0.7, 20)
    # A key with fewer entries than the plate has cells.
    short = KernelCallee(both; have = (:q, :scale, :label), want = :total, bound = merge(DATA, (; reading = [20, 10, 20, 30, 20])))
    @test_throws "has 5 entries, but its plate has 6 cells" ReactiveKernels._device_prepared(short)(UNITS.q, 0.7, 20)
end

# The sum has the type of the cells.
@kernel shifted(y::Vector, m::Vector, unit::Vector{Int}) = begin
    cells = plate(y, m) do a, b
        a - b
    end
end
# `scaled` is a matrix that the cells read by row and by column.
@kernel looked_up(X::Matrix{Float64}, s::Float64, row::Vector{Int}, y::V, unit::Vector{Int}) = begin
    scaled = X .* s
    mu = scaled[row, 2]
    fit = plate(y, mu) do a, b
        (a - b)^2
    end
end
@testset "types and shapes of the cells" begin
    unit = [1, 2, 1, 1]
    p = plate_partition(shifted, :cells; by = :unit, index = :label, name = :total)
    for T in (Float32, Int, Float64)
        c = KernelCallee(p; have = (:m, :label), want = :total, bound = (; y = T[1, 2, 3, 4], unit))
        sums = ReactiveKernels._device_prepared(c)
        total = sums(T[1, 1, 1, 1], 1)
        @test total === T(5) && total == c.prepared(T[1, 1, 1, 1], 1)
    end
    q = plate_partition(looked_up, :fit; by = :unit, index = :label, name = :total)
    X, y, row = [1.0 2.0 3.0; 4.0 5.0 6.0], [1.0, 2.0, 3.0, 4.0], [2, 1, 1, 2]
    c = KernelCallee(q; have = (:X, :s, :label), want = :total, bound = (; row, y, unit))
    @test ReactiveKernels._device_prepared(c)(X, 0.5, 1) ≈ c.prepared(X, 0.5, 1) ≈
        sum(abs2, y[[1, 3, 4]] .- 0.5 .* X[row[[1, 3, 4]], 2])
    # A plate over a matrix, also where the key has as many entries as it has cells.
    c = KernelCallee(table; have = (:level, :label), want = :total, bound = (; x = ones(2, 2), unit = [1, 2, 1, 2]))
    @test_throws "domain has 2 dimensions" c.prepared([1.0, 2.0], 1)
    @test_throws "domain has 2 dimensions" ReactiveKernels._device_prepared(c)([1.0, 2.0], 1)
end

# A dotted call over array cells takes the cell of a row as one element. `sum(value)` reads
# the value there also where it is, wrongly, an array.
total_square(v) = sum(v)^2
@kernel array_cells(u::V, t::Vector{V}, y::V, pick::Vector{Int}, unit::Vector{Int}) = begin
    cells = plate(u, t) do a, b
        a .* b
    end
    called = total_square.(cells)
    gathered = total_square.(t[pick]) .* u
    nested = total_square.(u .* t .+ t)
    of_called = plate(called, y) do value, b
        -(b - sum(value))^2 / 2
    end
    of_gathered = plate(gathered, y) do value, b
        -(b - sum(value))^2 / 2
    end
    of_nested = plate(nested, y) do value, b
        -(b - sum(value))^2 / 2
    end
end
@testset "a dotted call over the array cells of a label: $want" for want in (:of_called, :of_gathered, :of_nested)
    u, unit = [0.3, -0.2, 0.5, 0.1], [1, 2, 1, 2]
    data = (; t = [[1.0, 2.0, 0.5], [1.0, 3.0], [0.4, 0.1, 0.2, 0.9], [2.0]], y = [0.2, -0.4, 0.1, 0.6], pick = [3, 1, 4, 2], unit)
    want === :of_gathered || (data = Base.structdiff(data, NamedTuple{(:pick,)}))
    entries = prepare(array_cells; have = (:u, keys(data)...), want)(u, data...)
    expected = [sum(entries[unit .== label]) for label in 1:2]
    c = KernelCallee(plate_partition(array_cells, want; by = :unit, index = :label, name = :total);
        have = (:u, :label), want = :total, bound = data)
    @test [c.prepared(u, label) for label in 1:2] ≈ expected
    kernel = ReactiveKernels._device_prepared(c)
    @test [kernel(u, label) for label in 1:2] ≈ expected
    p = Procedure(:units; inputs = [:u => V, :label => Int], outputs = :total, body = [Call(:total, c, (:u, :label))])
    m = prepare_device(p, 2; storage = storage_needed(p, u, 1))
    totals, numbers = zeros(2), fill(-1, 2)
    launch!(m, numbers, (totals,), ([u u], [1, 2]))
    @test numbers == [0, 0] && totals ≈ expected
end

@testset "the gradient of a label's cells, in the slot" begin
    slope = External(:slope, (V, Float64, Int), (Float64, V))
    p = Procedure(:slopes; inputs = [:q => V, :scale => Float64, :label => Int], outputs = (:value, :g),
                  body = [Call((:value, :g), slope, (:q, :scale, :label))])
    externals = (; slope = DeviceGradient(callee(both)))
    labels, slots = [40, 20, 10, 30], 4
    q = repeat(UNITS.q, 1, slots)
    m = prepare_device(p, slots; storage = storage_needed(p, UNITS.q, UNITS.scale, 20; externals), externals, derivatives = true)
    values_, slopes, numbers = zeros(slots), zeros(8, slots), fill(-1, slots)
    launch!(m, numbers, (values_, slopes), (q, UNITS.scale, labels))
    @test all(iszero, numbers) && values_ ≈ PARTITION_VALUES[[4, 2, 1, 3]]
    h = 1e-6
    for s in 1:slots
        at(d) = native_partition(UNITS.scale, UNITS.q .+ d, values(DATA)..., labels[s])
        central = [(at(h .* (1:8 .== i)) - at(-h .* (1:8 .== i))) / 2h for i in 1:8]
        @test slopes[:, s] ≈ central atol = 1e-7
    end
    @test launch_bytes(m, numbers, (values_, slopes), (q, UNITS.scale, labels)) == 0
end

near(k, j) = mod1(k + j, 4)
# The storage of a slot is measured with one cell, and is enough for a cell that reads
# more entries.
@testset "one cell calls a passed function" begin
    u = [0.1, 0.2, 0.3, 0.4]
    # The last one needs no passed function to find its entries.
    for (made, scale, read) in ((:u, 1, :(v[near(r, j)])), (:(2 .* u), 2, :(v[near(r, j)])),
                                (:(2 .* u), 2, :(same(v[mod1(r + j, 4)]))))
        kernel = kernel_from_expr(:(found(u::V, rows::Vector{Int}, picks::Vector{Int}) = begin
            v = $made
            values = plate(rows) do r
                sum($read for j in 1:r; init = 0.0)
            end
            terms = plate(picks) do p
                exp(values[p])
            end
            return terms
        end); mod = @__MODULE__, bindings = (; near, same = x -> x))
        cell = KernelCallee(plate_cell(kernel, :terms; index = :t); have = (:u, :t), want = :terms_cell,
                            bound = (; rows = [1, 2, 3], picks = [1, 3]))
        p = Procedure(:cells; inputs = [:u => V, :t => Int], outputs = :value, body = [Call(:value, cell, (:u, :t))])
        m = prepare_device(p, 2; storage = storage_needed(p, u, 1))
        values_, numbers = zeros(2), fill(-1, 2)
        launch!(m, numbers, (values_,), ([u u], [1, 2]))
        @test numbers == [0, 0]
        @test values_ ≈ exp.(scale .* [u[2], u[4] + u[1] + u[2]])
    end
    # Ports without a type, known from the values the kernel was prepared with.
    kernel = kernel_from_expr(:(found(u, rows, picks) = begin
        v = 2 .* u
        values = plate(rows) do r
            sum(v[near(r, j)] for j in 1:2; init = 0.0)
        end
        terms = plate(picks) do p
            exp(values[p])
        end
        return terms
    end); mod = @__MODULE__, bindings = (; near))
    spec = plate_cell(kernel, :terms; index = :t, locality = :error)
    have, want, bound = (:u, :t), :terms_cell, (; rows = [1, 2, 3], picks = [1, 3])
    cell = KernelCallee(spec; have, want, bound,
                        prepared = prepare(spec; have = (:u, :rows, :picks, :t), want, bound, exemplars = (u, 1)))
    p = Procedure(:cells; inputs = [:u => V, :t => Int], outputs = :value, body = [Call(:value, cell, (:u, :t))])
    m = prepare_device(p, 2; storage = storage_needed(p, u, 1))
    values_, numbers = zeros(2), fill(-1, 2)
    launch!(m, numbers, (values_,), ([u u], [1, 2]))
    @test numbers == [0, 0]
    @test values_ ≈ [cell.prepared(u, t) for t in 1:2]
end
end
