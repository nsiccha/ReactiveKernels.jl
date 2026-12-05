using ReactiveKernels, MutatingFunctions, DifferentiationInterface, StaticArrays, Test
import Enzyme, LinearAlgebra

# A plate whose cells return arrays that cannot be written into, such as an
# `SVector`: the plate stores each result again instead of filling it.
module ImmutableCellFixture
using ReactiveKernels, StaticArrays
import LinearAlgebra
function total_cells(cells)
    total = 0.0
    for cell in cells, x in cell
        total += x
    end
    total
end
@kernel vectors(u, rows) = begin
    cells = plate(rows) do r
        SVector(sin(u[1] * r), cos(u[2] * r))
    end
    total = total_cells(cells)
end
@kernel matrices(u, rows) = begin
    cells = plate(rows) do r
        SMatrix{2,2}(sin(u[1] * r), cos(u[2] * r), u[1], r)
    end
    total = total_cells(cells)
end
@kernel wrapped(u, rows) = begin
    cells = plate(rows) do r
        LinearAlgebra.Symmetric(SMatrix{2,2}(sin(u[1] * r), cos(u[2] * r), u[1], r))
    end
    total = total_cells(cells)
end
@kernel ranges(u, rows) = begin
    cells = plate(rows) do r
        range(u[1] * r, u[2]; length=3)
    end
    total = total_cells(cells)
end
@kernel unit_ranges(u, rows) = begin
    cells = plate(rows) do r
        1:r
    end
    total = u[1] * total_cells(cells)
end
# Not plain bits either: the elements are references.
@kernel bigs(u, rows) = begin
    cells = plate(rows) do r
        SVector(big(u[1] * r), big(u[2] * r))
    end
    total = Float64(total_cells(cells))
end
# A fixed-size result from intermediates of different lengths.
@kernel reduced(u, rows) = begin
    cells = plate(rows) do row
        a = sin.(u[1] .* row)
        b = a .* row
        SVector(sum(a), u[2] * sum(b))
    end
    total = total_cells(cells)
end
@kernel matrix_plate(u, rows) = begin
    cells = plate(rows) do r
        SVector(sin(u[1] * r), cos(u[2] * r))
    end
    total = total_cells(cells)
end
end

const IC = ImmutableCellFixture
const IC_EXT = Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt)
const IC_BACKEND = AutoEnzyme(mode=Enzyme.Reverse)
ic_slot(k) = only(c for c in k.caches if c isa Base.RefValue &&
    c[] isa IC_EXT._NestedPlateCache)
function ic_bytes(k, u, rows)
    for _ in 1:2
        k(u, rows)
    end
    @allocated k(u, rows)
end
function ic_prepare(spec, u, rows)
    ordinary = prepare(spec; have=(:u, :rows), want=:total)
    ordinary, prepare_nonallocating(ordinary, u, rows)
end
function ic_check_gradients(ordinary, k, u, rows; others=())
    ad = prepare_ad(k, IC_BACKEND, u, rows; active=:u)
    plain = prepare_ad(ordinary, IC_BACKEND, u, rows; active=:u)
    g, refg = similar(u), similar(u)
    for point in (u, u .+ 0.2, u), cells in (rows, others...)
        # A primal call must not change what the gradient reads.
        k(point .+ 0.1, cells)
        v, _ = ad_value_and_gradient!(ad, g, point, cells)
        refv, _ = ad_value_and_gradient!(plain, refg, point, cells)
        @test v ≈ refv ≈ ordinary(point, cells)
        @test g ≈ refg
    end
end

@testset "immutable cells agree with prepare" begin
    u = [0.7, -0.3]
    cases = ((IC.vectors, [0.1, 0.2, 0.3], SVector{2,Float64}),
             (IC.matrices, [0.1, 0.2, 0.3], SMatrix{2,2,Float64,4}),
             (IC.wrapped, [0.1, 0.2, 0.3],
              LinearAlgebra.Symmetric{Float64,SMatrix{2,2,Float64,4}}),
             (IC.ranges, [0.1, 0.2, 0.3], StepRangeLen))
    for (spec, rows, R) in cases
        ordinary, k = ic_prepare(spec, u, rows)
        @test eltype(ic_slot(k)[].result) <: R
        for point in (u, u .+ 0.2, u), cells in (rows, rows ./ 2, vcat(rows, 0.9))
            @test k(point, cells) ≈ ordinary(point, cells)
        end
        @test ic_bytes(k, u, rows) == 0
        ic_check_gradients(ordinary, k, u, rows; others=(rows ./ 2, vcat(rows, 0.9)))
    end
    # Lengths that change between calls at the same number of cells.
    ordinary, k = ic_prepare(IC.unit_ranges, u, [2, 3, 0])
    for rows in ([2, 3, 0], [0, 5, 1], [4, 4, 4], Int[], [1, 2])
        @test k(u, rows) == ordinary(u, rows)
    end
    ordinary, k = ic_prepare(IC.bigs, u, [0.1, 0.2])
    for point in (u, u .+ 0.2, u)
        @test k(point, [0.1, 0.2]) ≈ ordinary(point, [0.1, 0.2])
    end
end

@testset "a plate with zero immutable cells" begin
    u = [0.7, -0.3]
    for spec in (IC.vectors, IC.matrices, IC.ranges)
        ordinary, k = ic_prepare(spec, u, Float64[])
        @test k(u, Float64[]) == 0.0
        # Empty, then filled, then empty again.
        for rows in ([0.1, 0.2], Float64[], [0.4])
            @test k(u, rows) ≈ ordinary(u, rows)
        end
        ic_check_gradients(ordinary, k, u, Float64[]; others=([0.1, 0.2],))
    end
end

@testset "a matrix of immutable cells" begin
    u, rows = [0.7, -0.3], [0.1 0.2 0.3; 0.4 0.5 0.6]
    ordinary, k = ic_prepare(IC.matrix_plate, u, rows)
    @test k(u, rows) ≈ ordinary(u, rows)
    ic_check_gradients(ordinary, k, u, rows)
end

# The result is stored on every call, but a cell chooses its buffers once.
@testset "immutable results keep the cells' intermediate buffers" begin
    u = [0.7, -0.3]
    found = map(([4, 4, 4, 4], [2, 6, 3, 5])) do lengths
        rows = [collect(range(0.2; step=0.1, length=n)) for n in lengths]
        ordinary, k = ic_prepare(IC.reduced, u, rows)
        k(u, rows)
        k(u, rows)
        tables = ic_slot(k)[].tables
        @test length(unique(objectid, tables)) == length(unique(lengths))
        @test k(u .+ 0.1, rows) ≈ ordinary(u .+ 0.1, rows)
        @test ic_slot(k)[].tables === tables
        @test ic_bytes(k, u, rows) == 0
        ic_check_gradients(ordinary, k, u, rows)
        # Other lengths at the same number of cells stay correct.
        other = [collect(range(0.3; step=0.2, length=n)) for n in reverse(lengths) .+ 1]
        @test k(u, other) ≈ ordinary(u, other)
        ad = prepare_ad(k, IC_BACKEND, u, rows; active=:u)
        g = similar(u)
        ad_value_and_gradient!(ad, g, u, rows)
        ad_value_and_gradient!(ad, g, u, rows)
        @allocated ad_value_and_gradient!(ad, g, u, rows)
    end
    @test found[2] <= found[1]
end

# A direct Enzyme call runs the cells over fresh slots (`_FreshNestedPlate`).
@testset "a direct Enzyme call over immutable cells" begin
    u, rows = [0.7, -0.3], [0.1, 0.2, 0.3]
    for spec in (IC.vectors, IC.matrices, IC.ranges)
        ordinary = prepare(spec; have=(:u, :rows), want=:total)
        k = prepare_nonallocating(ordinary, u, rows)
        reference = prepare_ad(ordinary, IC_BACKEND, u, rows; active=:u)
        du, refg = zero(u), similar(u)
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
            Enzyme.Duplicated(copy(u), du), Enzyme.Const(rows))
        ad_value_and_gradient!(reference, refg, u, rows)
        @test du ≈ refg
    end
end

# The step's result type is what a following plate reads.
@testset "a nested plate's result type is concrete" begin
    u = [0.7, -0.3]
    for (spec, rows, R) in ((IC.vectors, [0.1, 0.2], SVector{2,Float64}),
                            (IC.reduced, [[0.1], [0.2]], SVector{2,Float64}))
        _, k = ic_prepare(spec, u, rows)
        @test ReactiveKernels._nested_plate_result_type(ic_slot(k)) === Vector{R}
    end
end
