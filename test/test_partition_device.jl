# `plate_partition` in the device form: each slot sums the cells of its own
# label, in one loop that allocates nothing. The table of rows is made once,
# with the data.
module PartitionDeviceTests
using ReactiveKernels, ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice, Test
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
end
