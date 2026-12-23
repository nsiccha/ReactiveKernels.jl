# The partitions each source target is tested on (`test_jax_plate_partition.jl`,
# `test_cpp_plate_partition.jl`): two plates with keys of their own, each unit's
# level and its readings. `rate` reads a computed vector at a gathered index,
# and `shift` is a block of packed parameters.
@kernel readings(scale::Float64, q::Vector{Float64}, row::Vector{Int}, y::Vector{Float64},
                 unit::Vector{Int}, reading::Vector{Int}) = begin
    units = length(unit)
    level = view(q, 1:units)
    prior = plate(level, scale) do a, s
        -0.5 * (a / s)^2 - log(s)
    end
    shift = view(q, (units + 1):(2 * units))
    effect = scale .* level .+ shift
    rate = effect[row]
    fit = plate(y, rate) do v, r
        r > 0 ? v * log(r) - r : -(v - r)^2
    end
end
# The derivative of a square root at 0 is infinite, and a unit can have no reading.
@kernel roots(scale::Float64, q::Vector{Float64}, row::Vector{Int}, y::Vector{Float64},
              unit::Vector{Int}, reading::Vector{Int}) = begin
    units = length(unit)
    level = view(q, 1:units)
    prior = plate(level, scale) do a, s
        -0.5 * (a / s)^2
    end
    spread = sqrt.(view(q, (units + 1):(2 * units)))
    width = spread[row]
    fit = plate(y, width) do v, r
        v * r + sqrt(r)
    end
end
# A cell for each pair of a unit and a time.
@kernel grid(level::Vector{Float64}, x::Matrix{Float64}, unit::Vector{Int}) = begin
    fit = plate(x, level) do v, a
        (v - a)^2
    end
end

# Values that only the cells of `fit` read: a computed scalar, a fixed entry of a
# value computed by rows, and a gather of that value as RKPPL writes one. A unit
# without readings needs none of them.
@kernel selective(q::Vector{Float64}, row::Vector{Int}, y::Vector{Float64},
                  unit::Vector{Int}, reading::Vector{Int}) = begin
    units = length(unit)
    level = view(q, 1:units)
    prior = plate(level) do a
        -0.5 * a^2
    end
    scale = exp(q[1])
    rate::AbstractVector{Float64} = exp.(q)
    chosen = ReactiveKernels._readonly_gather(rate, row)
    center = chosen .+ y .* rate[2]
    fit = plate(y, center, scale) do v, m, s
        -0.5 * ((v - m) / s)^2 - log(s)
    end
end

const UNITS = (; scale = 0.7, q = [0.5, 2.0, -1.0, 0.25, 0.1, 0.0, -0.2, 0.3], row = [2, 1, 2, 3, 2, 1],
                 y = [1.0, 2.0, 0.0, 3.0, 1.5, 0.5], unit = [10, 20, 30, 40], reading = [20, 10, 20, 30, 20, 10])
both = plate_partition(readings, (:prior, :fit); by = (; prior = :unit, fit = :reading), index = :label, name = :total)
rooted_readings = plate_partition(roots, (:prior, :fit); by = (; prior = :unit, fit = :reading), index = :label, name = :total)
alone = plate_partition(readings, :prior; by = :unit, index = :label, name = :total, single = true)
table = plate_partition(grid, :fit; by = :unit, index = :label, name = :total)
chosen_values, unchecked_values = map((:error, :ignore)) do locality
    plate_partition(selective, (:prior, :fit); by = (; prior = :unit, fit = :reading), index = :label, name = :total, locality)
end
const SELECTIVE_HAVE = (:q, :row, :y, :unit, :reading, :label)
const SELECTIVE = Base.structdiff(UNITS, (; scale = 0))
native_selective = prepare(chosen_values; have = SELECTIVE_HAVE, want = :total)
const SELECTIVE_VALUES = [native_selective(SELECTIVE..., label) for label in UNITS.unit]
# The partition with its sorted tables as fields of one record of data, as a model's
# caller passes what `cpp_data_split` prepared. Julia's locality check has no row
# form for the read of a record's field and refuses it, so this one goes without.
const RECORD_DATA = (:row, :y, :unit, :reading)
const RECORD_SPLIT = cpp_data_split(unchecked_values; data = RECORD_DATA, have = SELECTIVE_HAVE, want = :total, types = (; label = Int))
const RECORDED = ReactiveKernels.record_input(RECORD_SPLIT.varying, :data => (RECORD_DATA..., RECORD_SPLIT.prepared...))
const RECORD = let given = NamedTuple{RECORD_DATA}(UNITS)
    (; given..., NamedTuple{Tuple(RECORD_SPLIT.prepared)}(prepare(RECORD_SPLIT.data)(given...))...)
end
const RECORD_TYPES = (; q = Vector{Float64}, data = typeof(RECORD), label = Int)
const HAVE = (:scale, :q, :row, :y, :unit, :reading, :label)
const ALONE = (:scale, :q, :unit, :label)
native_partition = prepare(both; have = HAVE, want = :total)
const PARTITION_VALUES = [native_partition(UNITS..., label) for label in UNITS.unit]
