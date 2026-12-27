# `plate_partition` in JAX: the cells one label holds, summed. The key is
# prepared data (`prepare_data` sorts its rows once) or an argument.
module JAXPlatePartitionTests
using ReactiveKernels, ReactiveKernelsCpp, Test
import Enzyme
using DifferentiationInterface: AutoEnzyme
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")
include("plate_partition_cases.jl")

const SLOPE = ad_value_and_gradient_kernel(both, AutoEnzyme(); active = :q, want = :total)
@kernel sloped(scale::Float64, q::Vector{Float64}, row::Vector{Int}, y::Vector{Float64},
               unit::Vector{Int}, reading::Vector{Int}, label::Int) = begin
    value, slope = SLOPE(scale, q, row, y, unit, reading, label)
end
const TYPES = (scale = Float64, label = Int)
const DATA = (:row, :y, :unit, :reading)

# A kernel called in one arm of a branch joins arrays as Base's functions do.
@kernel joined(w::Vector{Float64}) = begin
    stacked = vcat(w, 0.5)
    columns = hcat(w, w)
    square = [w[1] w[2]; 0.0 1.0]
    s::Float64 = sum(stacked .* stacked) + sum(columns * square)
end
@kernel lazily(w::Vector{Float64}, on::Int) = begin
    r::Float64 = on == 1 ? joined(w) : 0.0
end

@testset "a kernel called in one arm of a branch joins arrays" begin
    source = jax_source(lazily; want = :r)
    w = [0.5, -2.0]
    if rk_jax_available()
        for on in (1, 2)
            r = rk_jax_evaluate(source, :kernel, (w, on); grad = true)
            @test r.value ≈ prepare(lazily; want = :r)(w, on)
            # The columns times the square sum to s^2 + s, where s = sum(w).
            @test r.grad ≈ (on == 1 ? 2 .* w .+ 2 * sum(w) .+ 1 : zeros(2))
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

@testset "JAX sums the cells of one label" begin
    # The last unit has a level and no reading.
    @test PARTITION_VALUES[4] ≈ -0.5 * (0.25 / 0.7)^2 - log(0.7)
    @test_throws ArgumentError native_partition(UNITS..., 15)
    single = prepare(alone; have = ALONE, want = :total)
    @test_throws ArgumentError single(0.7, UNITS.q, [10, 20, 20, 40], 20)
    sources = (;
        prepared = jax_source(both; have = HAVE, want = :total, types = TYPES, data = DATA),
        passed = jax_source(both; have = HAVE, want = :total, types = TYPES),
        single = jax_source(alone; have = ALONE, want = :total, types = TYPES, data = (:unit,)),
        roots = jax_source(rooted_readings; have = HAVE, want = :total, types = TYPES, data = DATA),
        roots_passed = jax_source(rooted_readings; have = HAVE, want = :total, types = TYPES),
        single_passed = jax_source(alone; have = ALONE, want = :total, types = TYPES),
        slopes = jax_source(sloped; have = HAVE, want = (:value, :slope), types = TYPES, data = DATA),
        selective = jax_source(chosen_values; have = SELECTIVE_HAVE, want = :total, types = TYPES, data = RECORD_DATA),
        selective_passed = jax_source(chosen_values; have = SELECTIVE_HAVE, want = :total, types = TYPES),
        # The sorted tables as inputs: fields of a record, or inputs of their own.
        recorded = jax_source(RECORDED; want = :total, types = RECORD_TYPES, data = (:data,)),
        recorded_passed = jax_source(RECORDED; want = :total, types = RECORD_TYPES),
        varying = jax_source(RECORD_SPLIT.varying; want = :total, types = RECORD_SPLIT.types,
                             data = (RECORD_DATA..., RECORD_SPLIT.prepared...)),
        tables = jax_source(RECORD_SPLIT.data; types = RECORD_SPLIT.types))
    # The text depends on the program alone, not on how many rows there are.
    @test string(sources.prepared) == string(jax_source(both; have = HAVE, want = :total, types = TYPES,
        data = (; row = [1], y = [1.0], unit = [1], reading = [1])))
    planned = plate_partition(readings, :prior; by = :unit, index = :label, name = :total, plan = :rows)
    @test_throws "leave `plan` out" jax_source(planned; have = (:scale, :q, :unit, :rows, :label), want = :total,
        types = (; TYPES..., rows = Vector{Int}))
    # As in Julia, the cells of a partition are those of a vector.
    @test_throws "one-dimensional plate domain" jax_source(table; have = (:level, :x, :unit, :label), want = :total, types = TYPES)
    if rk_jax_available()
        mktempdir() do dir
            for (name, src) in pairs(sources)
                write(joinpath(dir, "partition_$name.py"), src)
            end
            write(joinpath(dir, "partition_case.py"),
                  join(["$name = $value\n" for (name, value) in pairs((; UNITS..., values = PARTITION_VALUES,
                                                                       selective_values = SELECTIVE_VALUES))]))
            driver = joinpath(@__DIR__, "jax_plate_partition.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end
end
