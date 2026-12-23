# `plate_partition` in JAX: the cells one label holds, summed. The key is
# prepared data (`prepare_data` sorts its rows once) or an argument.
module JAXPlatePartitionTests
using ReactiveKernels, Test
using DifferentiationInterface: AutoEnzyme
include("jax_python.jl")

# Two plates with keys of their own: each unit's level, and its readings.
@kernel readings(scale::Float64, level::Vector{Float64}, row::Vector{Int}, y::Vector{Float64},
                  unit::Vector{Int}, reading::Vector{Int}) = begin
    prior = plate(level, scale) do a, s
        -0.5 * (a / s)^2
    end
    rate = level[row]
    fit = plate(y, rate) do v, r
        r > 0 ? v * log(r) - r : -(v - r)^2
    end
end
# A cell for each pair of a unit and a time.
@kernel grid(level::Vector{Float64}, x::Matrix{Float64}, unit::Vector{Int}) = begin
    fit = plate(x, level) do v, a
        (v - a)^2
    end
end

const UNITS = (; level = [0.5, 2.0, -1.0, 0.25], row = [2, 1, 2, 3, 2, 1], y = [1.0, 2.0, 0.0, 3.0, 1.5, 0.5],
                 unit = [10, 20, 30, 40], reading = [20, 10, 20, 30, 20, 10])
both = plate_partition(readings, (:prior, :fit); by = (; prior = :unit, fit = :reading), index = :label, name = :total)
alone = plate_partition(readings, :prior; by = :unit, index = :label, name = :total, single = true)
table = plate_partition(grid, :fit; by = :unit, index = :label, name = :total)
const SLOPE = ad_value_and_gradient_kernel(both, AutoEnzyme(); active = :level, want = :total)
@kernel sloped(scale::Float64, level::Vector{Float64}, row::Vector{Int}, y::Vector{Float64},
               unit::Vector{Int}, reading::Vector{Int}, label::Int) = begin
    value, slope = SLOPE(scale, level, row, y, unit, reading, label)
end
const HAVE = (:scale, :level, :row, :y, :unit, :reading, :label)
const TYPES = (scale = Float64, label = Int)

pylist(x::AbstractVector) = "[" * join(pylist.(x), ", ") * "]"
pylist(x) = repr(x)

@testset "JAX sums the cells of one label" begin
    native = prepare(both; have = HAVE, want = :total)
    values = [native(0.7, UNITS.level, UNITS.row, UNITS.y, UNITS.unit, UNITS.reading, l) for l in UNITS.unit]
    # The last unit has a level and no reading.
    @test values[4] == -0.5 * (0.25 / 0.7)^2
    @test_throws ArgumentError native(0.7, UNITS.level, UNITS.row, UNITS.y, UNITS.unit, UNITS.reading, 15)
    single = prepare(alone; have = (:scale, :level, :unit, :label), want = :total)
    @test_throws ArgumentError single(0.7, UNITS.level, [10, 20, 20, 40], 20)
    sources = (;
        prepared = jax_source(both; have = HAVE, want = :total, types = TYPES, data = (:row, :y, :unit, :reading)),
        passed = jax_source(both; have = HAVE, want = :total, types = TYPES),
        single = jax_source(alone; have = (:scale, :level, :unit, :label), want = :total, types = TYPES, data = (:unit,)),
        single_passed = jax_source(alone; have = (:scale, :level, :unit, :label), want = :total, types = TYPES),
        slopes = jax_source(sloped; have = HAVE, want = (:value, :slope), types = TYPES, data = (:row, :y, :unit, :reading)))
    # The text depends on the program alone, not on how many rows there are.
    @test string(sources.prepared) == string(jax_source(both; have = HAVE, want = :total, types = TYPES,
        data = (; row = [1], y = [1.0], unit = [1], reading = [1])))
    planned = plate_partition(readings, :prior; by = :unit, index = :label, name = :total, plan = :rows)
    @test_throws "leave `plan` out" jax_source(planned; have = (:scale, :level, :unit, :rows, :label), want = :total, types = (; TYPES..., rows = Vector{Int}))
    # As in Julia, the cells of a partition are those of a vector.
    @test_throws "one-dimensional plate domain" jax_source(table; have = (:level, :x, :unit, :label), want = :total, types = TYPES)
    if rk_jax_available()
        mktempdir() do dir
            for (name, src) in pairs(sources)
                write(joinpath(dir, "partition_$name.py"), src)
            end
            write(joinpath(dir, "partition_case.py"), """
                level, row, y = $(pylist(UNITS.level)), $(pylist(UNITS.row)), $(pylist(UNITS.y))
                unit, reading, values = $(pylist(UNITS.unit)), $(pylist(UNITS.reading)), $(pylist(values))
                """)
            driver = joinpath(@__DIR__, "jax_plate_partition.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end
end
