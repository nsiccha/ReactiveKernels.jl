using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

# `prepare_nonallocating` prepares the cell of a plate whose cells return arrays
# as a kernel of its own. A slice such a cell passes only to calls that read it,
# by the proof `prepare` uses (test_readonly_slices.jl pins the proof itself), is
# read in place unless a SIMD loop benefits from an available contiguous
# buffer. A cell left without buffers of its own keeps a matching result
# (`_nested_plate_store`, the extension).
module ReadonlyCellFixture
using ReactiveKernels, LinearAlgebra
export response, response_twice, writes_row, returns_row, tells_type, keeps_row,
    projected, passes, row_norm, other_norm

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
# A BLAS matrix-vector product of the caller's matrix (todo 1o58fyd).
projected(frequency, row, coordinate) = transpose(frequency) * response(frequency, row, coordinate)
# A loop in a helper reached by the read-only walk. Only the first reader
# benefits from packing the row, even though both call the SIMD helper.
@noinline function norm2(xs)
    s = 0.0
    @simd for i in eachindex(xs)
        @inbounds s += xs[i] * xs[i]
    end
    s
end
row_norm(frequency, row, coordinate) = norm2(row) * coordinate
pair_norm(row, other, coordinate) = (norm2(row) * norm2(other)) * coordinate
other_norm(frequency, row, coordinate) = (norm2(coordinate) + row[1]) * coordinate
# The cell's operand itself.
passes(coordinate) = coordinate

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
        (:rows_kept, :keeps_row, :(transpose(reshape(z, length(z) ÷ blocks, blocks)))),
        (:rows_projected, :projected, :(reshape(z, blocks, length(z) ÷ blocks))),
        (:rows_simd, :row_norm, :(reshape(z, blocks, length(z) ÷ blocks))),
        (:rows_simd_transposed, :row_norm, :(transpose(reshape(z, length(z) ÷ blocks, blocks)))),
        (:other_simd, :other_norm, :(reshape(z, blocks, length(z) ÷ blocks))),
        (:dense_returned, :returns_row, :(reshape(z, blocks, length(z) ÷ blocks))))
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
# Rows a SIMD loop reads whose lengths the plate's shared operands decide, here
# of two matrices, and whose lengths they do not: a range the cell computes, and
# a matrix of the cell's own.
for (name, rows) in (
        (:rows_simd_pair, (:(coefficients[b, :]), :(wide[b, :]))),
        (:rows_simd_range, (:(coefficients[b, 1:size(coefficients, 2)]), :(wide[b, :]))),
        (:rows_simd_computed, (:((coefficients .* coordinate[1])[b, :]), :(wide[b, :]))))
    @eval @kernel $name(z::AbstractVector{Float64}, w::AbstractVector{Float64},
            block::Vector{Int}, coordinates::Vector{Vector{Float64}}, blocks::Int) = begin
        coefficients = reshape(z, blocks, length(z) ÷ blocks)
        wide = reshape(w, blocks, length(w) ÷ blocks)
        field = plate(block, coordinates) do b, coordinate
            row = $(rows[1])
            other = $(rows[2])
            pair_norm(row, other, coordinate)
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
# A cell that returns its operand, and one plate's cells as its result.
@kernel passed(z::AbstractVector{Float64}, coordinates::Vector{Vector{Float64}}) = begin
    field = plate(coordinates) do coordinate
        passes(coordinate)
    end
    total = total_of(field) * sum(z)
    return total
end
@kernel fields(z::AbstractVector{Float64}, frequency::Matrix{Float64},
        block::Vector{Int}, coordinates::Vector{Vector{Float64}}, blocks::Int) = begin
    coefficients = reshape(z, blocks, length(z) ÷ blocks)
    field = plate(block, coordinates) do b, coordinate
        row = coefficients[b, :]
        response(frequency, row, coordinate)
    end
    return field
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
# The outermost nested plate caches reachable from `x`: a kernel's own, or
# those of a gradient prepared from it together with the kernel's.
function rc_plate_caches!(found::IdDict{Any,Nothing}, x, seen = IdDict{Any,Nothing}())
    if x isa RC_EXT._NestedPlateCache
        found[x] = nothing
    elseif x isa Base.RefValue
        isassigned(x) && rc_plate_caches!(found, x[], seen)
    elseif isbits(x) || x isa Union{Module,Type,Symbol,String,Expr} ||
            ismutable(x) && haskey(seen, x)
    elseif x isa Array
        seen[x] = nothing
        eltype(x) <: Number || for i in eachindex(x)
            isassigned(x, i) && rc_plate_caches!(found, x[i], seen)
        end
    else
        ismutable(x) && (seen[x] = nothing)
        for i in 1:nfields(x)
            isdefined(x, i) && rc_plate_caches!(found, getfield(x, i), seen)
        end
    end
    found
end
# The rows the cells hold packed, excluding the caches of `without`.
function rc_packed_rows(x; without = nothing)
    caches = rc_plate_caches!(IdDict{Any,Nothing}(), x)
    without === nothing || foreach(c -> delete!(caches, c), keys(rc_plate_caches!(IdDict{Any,Nothing}(), without)))
    rows = Any[]
    for cache in keys(caches), tables in cache.tables
        for (op, slot) in zip(tables.callables, tables.caches)
            op isa ReactiveKernels._GatherStep && slot isa Base.RefValue &&
                slot[] !== nothing && push!(rows, slot[])
        end
    end
    rows
end
rc_packed_lengths(x; without = nothing) = unique(length.(rc_packed_rows(x; without)))
# How each nested plate stores its cells' results (`_nested_plate_store`).
rc_stores(kernel) = [typeof(slot[]).parameters[1] for slot in kernel.caches
                     if slot isa Base.RefValue && slot[] isa RC_EXT._NestedPlateCache]
# The rows each nested plate chooses how to read before its loop (`_InPlaceRows`).
rc_rows(kernel) = [RC_EXT._nested_plate_rows(slot[]) for slot in kernel.caches
                   if slot isa Base.RefValue && slot[] isa RC_EXT._NestedPlateCache]
rc_nodes(ex) = ex isa Expr ? 1 + sum(rc_nodes, ex.args; init = 0) : 0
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

@testset "a nested plate's cell reads a row in place: $name" for (name, args) in (
        (:rows, rc_arguments()), (:indexed, rc_arguments()),
        (:computed, rc_arguments()), (:transposed, rc_arguments()),
        (:rows_projected, rc_arguments()),
        (:nested, (rc_arguments()[1:2]..., [[1, 2], Int[], [2]], [0.3, -0.2], 2)),
        (:branched, (rc_arguments()..., true)))
    spec = getfield(RC, name)
    kernel = prepare_nonallocating(spec, args...)
    copying = rc_copying(() -> prepare_nonallocating(spec, args...))
    ordinary = rc_copying(() -> prepare(spec; exemplars = args))
    # A row of a dense array too: its buffer was written in every cell.
    @test rc_in_place(kernel)
    @test !rc_gathers(kernel)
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

@testset "an untaken cell does not read the row" begin
    z, frequency, block, coordinates, blocks = args = rc_arguments()
    kernel = prepare_nonallocating(RC.branched, args..., true)
    invalid = fill(blocks + 1, length(block))
    @test kernel(z, frequency, invalid, coordinates, blocks, false) == sum(z)
    @test kernel(args..., true) == prepare(RC.branched; exemplars = (args..., true))(args..., true)
end

@testset "cell count and row length do not expand either program" begin
    for spec in (RC.rows_projected, RC.rows_simd)
        small = prepare_nonallocating(spec, rc_arguments()...)
        large = prepare_nonallocating(spec, rc_arguments(; n = 200, blocks = 4, F = 64)...)
        @test rc_nodes(code_expr(small)) == rc_nodes(code_expr(large))
        @test rc_nodes(code_expr(only(rc_cells(small)))) ==
              rc_nodes(code_expr(only(rc_cells(large))))
    end
end

@testset "only a SIMD read of the row prefers a reusable buffer" begin
    args = rc_arguments(; n = 7, blocks = 4, F = 64)
    other = rc_arguments(; n = 3, blocks = 2, F = 7)
    for (spec, buffered) in ((RC.rows_simd, true), (RC.rows_simd_transposed, false),
                             (RC.other_simd, false))
        kernel = prepare_nonallocating(spec, args...)
        @test rc_gathers(kernel) == buffered
        # A strided row reads in place too, while it is short (`rc_row_choice`).
        @test rc_in_place(kernel)
        # The packed row's buffer is one nothing the cell returns holds
        # (`_GatherStep{true}`), unlike `dense_returned`'s below.
        @test rc_stores(kernel) == [:keep]
        # A SIMD reduction may round differently for a view. Compare the
        # buffered path against the original contiguous implementation too.
        ordinary = prepare(spec; exemplars = args)
        @test occursin("_readonly_slice", string(code_expr(ordinary)))
        copying = rc_copying(() -> prepare_nonallocating(spec, args...))
        for point in (args, other, args)
            @test rc_same(kernel(point...), ordinary(point...))
            # `args`' rows are packed, `other`'s are read in place.
            if buffered && point === args
                @test kernel(point...) == copying(point...)
            end
        end
        @test kernel(args[1], args[2], Int[], Vector{Float64}[], args[5]) == 0.0
        before = deepcopy(args)
        value, gradient = rc_gradient(kernel, args)
        expected, reference = rc_gradient(ordinary, args)
        @test rc_same(value, expected)
        @test rc_same(gradient, reference)
        @test args == before
    end
end

@testset "a strided row a SIMD loop reads is packed only when it is long" begin
    RK = ReactiveKernels
    # The plate reads its cells' rows in place when they are short, by a bound
    # for the value and one for the gradient (`_readonly_rows_in_place`).
    below = RK._READONLY_ROW_IN_PLACE_BELOW
    gradient_below = RK._READONLY_ROW_IN_PLACE_BELOW_DIFFERENTIATED
    @test RK._readonly_rows_in_place(below - 1, false) && !RK._readonly_rows_in_place(below, false)
    @test RK._readonly_rows_in_place(gradient_below - 1, true) &&
          !RK._readonly_rows_in_place(gradient_below, true)
    # A cell that chooses for itself does so in the value alone; over tables
    # without a buffer it reads in place at any length.
    slot = Ref{Union{Nothing,Vector{Float64}}}(nothing)
    @test RK._readonly_row_in_place(slot, below - 1) && !RK._readonly_row_in_place(slot, below)
    @test RK._readonly_row_in_place(nothing, typemax(Int))
    # 1 where the differentiated call reads in place, 2 where it packs.
    differentiated(slot, n) = Enzyme.autodiff(Enzyme.Reverse,
        (x, slot, n) -> ReactiveKernels._readonly_row_in_place(slot, n) ? x : 2x,
        Enzyme.Active(1.0), Enzyme.Const(slot), Enzyme.Const(n))[1][1]
    @test differentiated(slot, 1) == 2.0 && differentiated(nothing, typemax(Int)) == 1.0
    # Row length 2F, 200 cells, as measured.
    point(F) = rc_arguments(; n = 200, blocks = 4, F)
    ordinary = prepare(RC.rows_simd; exemplars = point(15))
    copying = rc_copying(() -> prepare_nonallocating(RC.rows_simd, point(15)...))
    # Prepared over short rows, the cell has packed none.
    kernel = prepare_nonallocating(RC.rows_simd, point(15)...)
    @test last.(only(rc_rows(kernel))) == ((2,),) && rc_rows(copying) == [nothing]
    @test rc_packed_lengths(kernel) == []
    @test kernel(point(15)...) == ordinary(point(15)...)
    @test rc_packed_lengths(kernel) == []
    ad = prepare_ad(kernel, RC_BACKEND, point(15)...; active = :z)
    last_short, first_long = (gradient_below - 1) ÷ 2, cld(gradient_below, 2)
    for F in (15, last_short, 16, first_long, 63, 128, first_long, 15)
        args = point(F)
        packed, ad_packed = rc_packed_lengths(kernel), rc_packed_lengths(ad; without = kernel)
        # The packed row is read as the copying program reads it, the row in
        # place as `prepare`'s program does, bit for bit.
        @test kernel(args...) == (2F < below ? ordinary : copying)(args...)
        @test rc_packed_lengths(kernel) == (2F < below ? packed : [2F])
        # A longer or shorter packed row must leave the previous vector intact.
        previous = [(row, length(row)) for row in rc_packed_rows(ad; without = kernel)]
        value, gradient = ad_value_and_gradient(ad, args...)
        intact = all(length(row) == n for (row, n) in previous)
        @test intact
        intact || break
        @test rc_packed_lengths(ad; without = kernel) == (2F < gradient_below ? ad_packed : [2F])
        @test rc_packed_lengths(kernel) == (2F < below ? packed : [2F])
        expected, reference = rc_gradient(ordinary, args)
        # A SIMD sum can round differently under Enzyme. For an exact check
        # of the chosen row layout, differentiate both sides.
        in_place = 2F < gradient_below
        @test value == (in_place ? expected : first(rc_gradient(copying, args)))
        @test rc_same(value, (in_place ? ordinary : copying)(args...))
        @test rc_same(value, expected)
        @test rc_same(gradient, reference)
        # Enzyme over the kernel's own call, whose cells' slots are fresh.
        dz = zero(args[1])
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(kernel), Enzyme.Active,
            Enzyme.Duplicated(args[1], dz), map(Enzyme.Const, args[2:end])...)
        @test rc_same(dz, reference)
        @test rc_packed_lengths(kernel) == (2F < below ? packed : [2F])
    end
    # Warm calls allocate only the cells' results, whichever read they take.
    bytes(f) = (f(); f(); minimum(@allocated(f()) for _ in 1:3))
    short, long = point(15), point(64)
    @test bytes(() -> kernel(short...)) == bytes(() -> kernel(long...))
    g_short, g_long = zeros(length(short[1])), zeros(length(long[1]))
    @test bytes(() -> ad_value_and_gradient!(ad, g_short, short...)) ==
          bytes(() -> ad_value_and_gradient!(ad, g_long, long...))
    # No cell: both loops are empty.
    @test kernel(short[1], short[2], Int[], Vector{Float64}[], short[5]) == 0.0
    @test_throws BoundsError kernel(short[1], short[2], [5], short[4][1:1], short[5])
    @test_throws BoundsError kernel(long[1], long[2], [5], long[4][1:1], long[5])
end

@testset "a plate chooses for its cells where its operands decide every row's length" begin
    _, _, block, coordinates, blocks = rc_arguments(; n = 40, blocks = 4, F = 2)
    operands(F, G) = (collect(range(-0.3, 0.4; length = 2F * blocks)),
                      collect(range(0.5, -0.2; length = 2G * blocks)), block, coordinates, blocks)
    for (spec, chooses) in ((RC.rows_simd_pair, true), (RC.rows_simd_range, false),
                            (RC.rows_simd_computed, false))
        exemplar = operands(8, 8)
        kernel = prepare_nonallocating(spec, exemplar...)
        @test rc_in_place(kernel) && rc_gathers(kernel)
        hoisted = only(rc_rows(kernel))
        # The two rows are of different shared operands.
        chooses ? (@test allunique(first.(hoisted)) && last.(hoisted) == ((2,), (2,))) :
            (@test hoisted === nothing)
        ordinary = prepare(spec; exemplars = exemplar)
        ad = prepare_ad(kernel, RC_BACKEND, exemplar...; active = :z)
        # Both short, one long, the other long, both long, and short again.
        for (F, G) in ((8, 8), (8, 64), (64, 8), (64, 64), (8, 8))
            args = operands(F, G)
            @test rc_same(kernel(args...), ordinary(args...))
            value, gradient = ad_value_and_gradient(ad, args...)
            expected, reference = rc_gradient(ordinary, args)
            @test rc_same(value, expected)
            @test rc_same(gradient, reference)
        end
    end
    # No strided row a SIMD loop reads, so nothing to choose.
    args = rc_arguments()
    @test rc_rows(prepare_nonallocating(RC.rows, args...)) == [nothing]
    @test rc_rows(prepare_nonallocating(RC.rows_simd_transposed, args...)) == [nothing]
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

@testset "a cell without buffers keeps its result as returned: $name" for (name, store) in (
        (:rows, :keep), (:transposed, :keep), (:indexed, :keep), (:rows_projected, :keep),
        # A row of `transpose(A)` that the cell returns is a copy of its own.
        (:rows_returned, :keep),
        # The cell's own array has a buffer, and a dense row it returns is copied
        # into the buffer every cell reuses: the plate copies its result out.
        (:computed, :copy), (:dense_returned, :copy))
    args = rc_arguments()
    spec = getfield(RC, name)
    kernel = prepare_nonallocating(spec, args...)
    @test rc_stores(kernel) == [store]
    @test kernel(args...) == prepare(spec; exemplars = args)(args...)
    empty!(RC.KEPT)
end

@testset "a kept result is the cell's, on every call" begin
    z, frequency, block, coordinates, blocks = args = rc_arguments()
    kernel = prepare_nonallocating(RC.fields, args...)
    @test rc_stores(kernel) == [:keep]
    ordinary(point) = prepare(RC.fields; exemplars = point)(point...)
    first = copy(kernel(args...))
    @test first == ordinary(args)
    other = (-z, frequency, block, coordinates, blocks)
    second = kernel(other...)
    @test second == ordinary(other) != first
    @test all(cell -> cell !== second[1], second[2:end])
    # A cell may return its operand: the plate stores the caller's array, as
    # `prepare` does, and neither call nor gradient writes into it.
    point = ([0.5, 1.5], [[1.0, 2.0], [3.0, 4.0, 5.0], [6.0]])
    kept = deepcopy(point[2])
    passing = prepare_nonallocating(RC.passed, point...)
    @test rc_stores(passing) == [:keep]
    @test passing(point...) == prepare(RC.passed; exemplars = point)(point...)
    @test rc_gradient(passing, point) == rc_gradient(prepare(RC.passed; exemplars = point), point)
    @test point[2] == kept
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
