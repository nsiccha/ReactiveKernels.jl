using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

# `prepare_nonallocating` prepares the cell of a plate whose cells return arrays
# as a kernel of its own. A slice such a cell passes only to calls that read it,
# by the proof `prepare` uses (test_readonly_slices.jl pins the proof itself), is
# copied into a buffer the cells reuse where the program has one, as for a row of
# a dense array, and read in place where every cell would allocate its copy, as
# for a row of `transpose(A)` (`_nonalloc_readonly_slice!`, src/nonallocating.jl).
module ReadonlyCellFixture
using ReactiveKernels
export response, response_twice, writes_row, returns_row, tells_type, keeps_row

# The reported shape: a vector per cell from one row of a coefficient matrix.
function response(frequency, row, coordinate)
    D, F = size(frequency)
    raw = zeros(D)
    for j in 1:F, d in 1:D
        phase = frequency[d, j] * coordinate[d]
        raw[d] += row[2j - 1] * row[2j - 1] * cos(phase) + row[2j] * sin(phase)
    end
    raw
end
response_twice(frequency, row, other, coordinate) =
    response(frequency, row, coordinate) .- response(frequency, other, coordinate)
function writes_row(frequency, row, coordinate)
    row[1] = 0.0
    response(frequency, row, coordinate)
end
returns_row(frequency, row, coordinate) = row
tells_type(frequency, row, coordinate) =
    row isa Vector ? response(frequency, row, coordinate) : zeros(size(frequency, 1))
const KEPT = Any[]
keeps_row(frequency, row, coordinate) = (push!(KEPT, row); response(frequency, row, coordinate))

function total_of(cells)
    total = 0.0
    for cell in cells, x in cell
        total += x
    end
    total
end
function total_of_groups(groups)
    total = 0.0
    for cells in groups
        total += total_of(cells)
    end
    total
end

for (name, callee, parent) in (
        (:rows, :response, :(reshape(z, blocks, length(z) ÷ blocks))),
        (:transposed, :response, :(transpose(reshape(z, length(z) ÷ blocks, blocks)))),
        (:rows_written, :writes_row, :(transpose(reshape(z, length(z) ÷ blocks, blocks)))),
        (:rows_returned, :returns_row, :(transpose(reshape(z, length(z) ÷ blocks, blocks)))),
        (:rows_typed, :tells_type, :(transpose(reshape(z, length(z) ÷ blocks, blocks)))),
        (:rows_kept, :keeps_row, :(transpose(reshape(z, length(z) ÷ blocks, blocks)))))
    @eval @kernel $name(z::AbstractVector{Float64}, frequency::Matrix{Float64},
            block::Vector{Int}, coordinates::Vector{Vector{Float64}}, blocks::Int) = begin
        coefficients = $parent
        field = plate(block, coordinates) do b, coordinate
            row = coefficients[b, :]
            $callee(frequency, row, coordinate)
        end
        total = total_of(field)
        return total
    end
end
# Indices the cell computes, and two slices of one array.
@kernel indexed(z::AbstractVector{Float64}, frequency::Matrix{Float64},
        block::Vector{Int}, coordinates::Vector{Vector{Float64}}, blocks::Int) = begin
    coefficients = reshape(z, blocks, length(z) ÷ blocks)
    field = plate(eachindex(block)) do s
        row = coefficients[block[s], :]
        other = coefficients[mod1(block[s] + 1, blocks), :]
        response_twice(frequency, row, other, coordinates[s])
    end
    total = total_of(field)
    return total
end
# A comprehension reads the row: not a form the proof covers
# (`_source_reads_through_interface`), so the row keeps its copy.
@kernel comprehended(z::AbstractVector{Float64}, frequency::Matrix{Float64},
        block::Vector{Int}, coordinates::Vector{Vector{Float64}}, blocks::Int) = begin
    coefficients = transpose(reshape(z, length(z) ÷ blocks, blocks))
    field = plate(block, coordinates) do b, coordinate
        row = coefficients[b, :]
        [row[j] * row[j] * coordinate[1] for j in 1:length(row)]
    end
    total = total_of(field)
    return total
end
# The array is the cell's own.
@kernel computed(z::AbstractVector{Float64}, frequency::Matrix{Float64},
        block::Vector{Int}, coordinates::Vector{Vector{Float64}}, blocks::Int) = begin
    coefficients = reshape(z, blocks, length(z) ÷ blocks)
    field = plate(block, coordinates) do b, coordinate
        scaled = coefficients .* coordinate[1]
        row = scaled[b, :]
        response(frequency, row, coordinate)
    end
    total = total_of(field)
    return total
end
# A declared local converts whatever it is assigned.
@kernel declared(z::AbstractVector{Float64}, frequency::Matrix{Float64},
        block::Vector{Int}, coordinates::Vector{Vector{Float64}}, blocks::Int) = begin
    coefficients = transpose(reshape(z, length(z) ÷ blocks, blocks))
    field = plate(block, coordinates) do b, coordinate
        row::Vector{Float64} = coefficients[b, :]
        response(frequency, row, coordinate)
    end
    total = total_of(field)
    return total
end
# The cell's result is its slice.
@kernel sliced(z::AbstractVector{Float64}, block::Vector{Int}, blocks::Int) = begin
    coefficients = transpose(reshape(z, length(z) ÷ blocks, blocks))
    field = plate(block) do b
        coefficients[b, :]
    end
    total = total_of(field)
    return total
end
# The slice is two plates deep, and its array is the outermost plan's.
@kernel nested(z::AbstractVector{Float64}, frequency::Matrix{Float64},
        groups::Vector{Vector{Int}}, coordinate::Vector{Float64}, blocks::Int) = begin
    coefficients = transpose(reshape(z, length(z) ÷ blocks, blocks))
    field = plate(groups) do block
        plate(block) do b
            row = coefficients[b, :]
            response(frequency, row, coordinate)
        end
    end
    total = total_of_groups(field)
    return total
end
# A slice of `table`, bound at preparation, one and two plates deep.
@kernel of_table(z::Vector{Float64}, table::AbstractMatrix{Float64}, frequency::Matrix{Float64},
        block::Vector{Int}) = begin
    field = plate(block) do b
        row = table[b, :]
        response(frequency, row, z)
    end
    total = total_of(field)
    return total
end
@kernel of_table_nested(z::Vector{Float64}, table::AbstractMatrix{Float64},
        frequency::Matrix{Float64}, groups::Vector{Vector{Int}}) = begin
    field = plate(groups) do block
        plate(block) do b
            row = table[b, :]
            response(frequency, row, z)
        end
    end
    total = total_of_groups(field)
    return total
end
# The taken arm of a lazy branch runs the recipes of a kernel that holds the plate.
@kernel branched(z::AbstractVector{Float64}, frequency::Matrix{Float64},
        block::Vector{Int}, coordinates::Vector{Vector{Float64}}, blocks::Int,
        flip::Bool) = begin
    total = flip ? transposed(z, frequency, block, coordinates, blocks) : sum(z)
    return total
end
end

const RC = ReadonlyCellFixture
const RC_EXT = Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt)
const RC_BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
# The cell kernels of a non-allocating kernel's nested plates, at every depth.
function rc_cells(kernel)
    cells = Any[]
    for slot in kernel.caches
        slot isa Base.RefValue && slot[] isa RC_EXT._NestedPlateCache || continue
        push!(cells, slot[].kernel)
        append!(cells, rc_cells(slot[].kernel))
    end
    cells
end
rc_in_place(kernel) = occursin("_readonly_slice", string(code_expr(kernel; cells = true).cells))
rc_gathers(kernel) = any(cell -> any(op -> op isa ReactiveKernels._GatherStep, cell.callables),
                         rc_cells(kernel))
rc_copying(f) = withenv(f, "RK_READONLY_SLICES" => "0")
# As in test_readonly_slices.jl: values bit for bit, gradients to the last bits
# Enzyme's contracted arithmetic may round differently.
rc_same(a, b) = isapprox(a, b; rtol = 1e-13)
function rc_arguments(; n = 6, blocks = 2, F = 3, D = 2)
    (collect(range(-0.3, 0.4; length = blocks * 2F)), reshape(sin.(1:(D * F)), D, F),
     [mod1(s, blocks) for s in 1:n], [cos.(s .* (1:D) ./ 5) for s in 1:n], blocks)
end
function rc_gradient(kernel, args)
    ad = prepare_ad(kernel, RC_BACKEND, args...; active = :z)
    ad_value_and_gradient(ad, args...)
    value, gradient = ad_value_and_gradient(ad, args...)
    value, copy(gradient)
end

@testset "a nested plate's cell allocates no copy of a row: $name" for (name, args, in_place) in (
        (:rows, rc_arguments(), false), (:indexed, rc_arguments(), false),
        (:computed, rc_arguments(), false), (:transposed, rc_arguments(), true),
        (:nested, (rc_arguments()[1:2]..., [[1, 2], Int[], [2]], [0.3, -0.2], 2), true),
        (:branched, (rc_arguments()..., true), true))
    spec = getfield(RC, name)
    kernel = prepare_nonallocating(spec, args...)
    copying = rc_copying(() -> prepare_nonallocating(spec, args...))
    ordinary = rc_copying(() -> prepare(spec; exemplars = args))
    # Either the view or the buffer the cells reuse.
    @test rc_in_place(kernel) == in_place
    @test rc_gathers(kernel) == !in_place
    @test !rc_in_place(copying)
    z = copy(args[1])
    @test kernel(args...) == copying(args...) == ordinary(args...)
    value, gradient = rc_gradient(kernel, args)
    expected, reference = rc_gradient(ordinary, args)
    @test value == expected
    @test rc_same(gradient, reference)
    @test rc_same(rc_gradient(copying, args)[2], reference)
    @test args[1] == z
end

@testset "a nested plate's cell keeps its copy: $name" for name in
        (:rows_written, :rows_returned, :rows_typed, :rows_kept, :declared, :comprehended)
    args = rc_arguments()
    spec = getfield(RC, name)
    kernel = prepare_nonallocating(spec, args...)
    @test !rc_in_place(kernel)
    # As `prepare` does.
    ordinary = prepare(spec; exemplars = args)
    @test !occursin("_readonly_slice", string(code_expr(ordinary)))
    z = copy(args[1])
    @test kernel(args...) == ordinary(args...)
    # A write lands in the cell's own copy, never in the caller's array.
    @test args[1] == z
    empty!(RC.KEPT)
end

@testset "what a nested plate's cell may not read in place" begin
    z, frequency, block, coordinates, blocks = rc_arguments()
    # The result of the cell.
    sliced = prepare_nonallocating(RC.sliced, z, block, blocks)
    @test !rc_in_place(sliced)
    @test sliced(z, block, blocks) ≈ sum(reshape(z, :, blocks)[k, b] for b in block
                                         for k in axes(reshape(z, :, blocks), 1))
    # Bound data, at either depth. The row index stays a runtime input: with it
    # bound too, preparation would compute the rows and leave no slice to read.
    table = transpose(reshape(collect(0.1:0.1:1.2), 6, 2))
    point = [0.3, -0.2]
    for (spec, index) in ((RC.of_table, [1, 2, 2]), (RC.of_table_nested, [[1, 2], [2]]))
        bound = prepare_nonallocating(
            prepare(spec; bound = (; table, frequency), exemplars = (point, index)),
            point, index)
        @test !rc_in_place(bound)
        free = prepare_nonallocating(spec, point, table, frequency, index)
        @test rc_in_place(free)
        @test bound(point, index) == free(point, table, frequency, index)
        @test rc_same(rc_gradient(bound, (point, index))[2],
                      rc_gradient(free, (point, table, frequency, index))[2])
    end
end

@testset "a row keeps its bounds check, empty cells and new sizes: $name" for name in
        (:rows, :transposed)
    spec = getfield(RC, name)
    z, frequency, block, coordinates, blocks = args = rc_arguments()
    kernel = prepare_nonallocating(spec, args...)
    @test_throws BoundsError kernel(z, frequency, [1, 3, 1, 1, 1, 1], coordinates, blocks)
    @test kernel(args...) == prepare(spec; exemplars = args)(args...)
    @test kernel(z, frequency, Int[], Vector{Float64}[], blocks) == 0.0
    # Another row length, cell count and block count, then the first again.
    other = rc_arguments(; n = 9, blocks = 3, F = 5)
    @test kernel(other...) == prepare(spec; exemplars = other)(other...)
    ad = prepare_ad(kernel, RC_BACKEND, args...; active = :z)
    for point in (args, other, args)
        @test rc_same(ad_value_and_gradient(ad, point...)[2],
                      rc_gradient(prepare(spec; exemplars = point), point)[2])
    end
end

@testset "a row that has a buffer runs the copying program: $name" for name in (:rows, :indexed)
    args = rc_arguments()
    prepared() = prepare_nonallocating(getfield(RC, name), args...)
    @test typeof(prepared()) === typeof(rc_copying(prepared))
    @test typeof.(rc_cells(prepared())) == typeof.(rc_cells(rc_copying(prepared)))
end

@testset "the setting a kernel was prepared under is its own" begin
    # Bindings of one template share a non-allocating program per setting.
    z, frequency, block, coordinates, blocks = args = rc_arguments()
    template() = prepare(RC.transposed; bound = (; frequency, block, coordinates, blocks))
    shared = template()
    reading = prepare_nonallocating(shared, z)
    copying = rc_copying(() -> prepare_nonallocating(shared, z))
    @test rc_in_place(reading) && !rc_in_place(copying)
    @test reading(z) == copying(z)
end

@testset "a row that has no buffer takes no fresh copy per cell: $name" for name in
        (:transposed, :computed)
    # Every cell allocated its row, and the reverse the row's shadow.
    args = rc_arguments(; n = 200, blocks = 4, F = 64)
    function bytes(kernel)
        ad = prepare_ad(kernel, RC_BACKEND, args...; active = :z)
        ad_value_and_gradient(ad, args...)
        minimum(@allocated(ad_value_and_gradient(ad, args...)) for _ in 1:3)
    end
    reading = prepare_nonallocating(getfield(RC, name), args...)
    copying = rc_copying(() -> prepare_nonallocating(getfield(RC, name), args...))
    @test bytes(copying) - bytes(reading) >= 200 * 128 * sizeof(Float64)
end

@testset "code_expr shows the program of every cell kernel" begin
    args = (rc_arguments()[1:2]..., [[1, 2], [2]], [0.3, -0.2], 2)
    kernel = prepare_nonallocating(RC.nested, args...)
    shown = code_expr(kernel; cells = true)
    # `code_expr` itself stays the one expression the kernel compiles.
    @test code_expr(kernel) isa Expr && shown.program == code_expr(kernel)
    outer, inner = rc_cells(kernel)
    @test only(shown.cells).program == code_expr(outer)
    @test only(only(shown.cells).cells).program == code_expr(inner)
    @test isempty(only(only(shown.cells).cells).cells)
    # An ordinary kernel holds every cell in its own expression.
    ordinary = prepare(RC.nested; exemplars = args)
    @test code_expr(ordinary; cells = true) == (; program = code_expr(ordinary), cells = [])
end
