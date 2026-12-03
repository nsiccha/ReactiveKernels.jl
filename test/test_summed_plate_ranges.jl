module SummedPlateRangesTest

using ReactiveKernels, Enzyme, Test
include("prepared_structure.jl")

@kernel squared_quotient(rows::Vector{Float64}, scale::Float64) = begin
    terms = plate(rows) do x
        (x / scale)^2
    end
    total::Float64 = sum(terms)
    return total
end

function squared_reference(rows, scale)
    total = 0.0
    @simd for x in rows
        total += (x / scale)^2
    end
    total
end

function gradients(f, rows, scale)
    dx = zero(rows)
    ds = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active,
        Enzyme.Duplicated(copy(rows), dx), Enzyme.Active(scale))[1][2]
    (dx, ds)
end

@testset "squared quotients keep representable small powers" begin
    optimized = prepare(squared_quotient)
    literal = prepare(squared_quotient; simplify = false)
    for (rows, scale) in (([1e-170], 1e-150), ([1e-160], 1e-150),
                         ([1e-170, 1e-150], 1e-150), ([0.0, 1e-170], 1e-150),
                         ([1e160], 1e10), ([2.0, -0.5], 1.3),
                         ([0.0, 0.0], 1.3), (Float64[], 1.3))
        value = squared_reference(rows, scale)
        dx, ds = gradients(squared_reference, rows, scale)
        for f in (literal, optimized)
            @test f(rows, scale) ≈ value rtol = 2e-13
            gx, gs = gradients(f, rows, scale)
            @test gx ≈ dx rtol = 2e-13
            @test gs ≈ ds rtol = 2e-13
        end
        bound = prepare(squared_quotient; bound = (; rows))
        @test bound(scale) ≈ value rtol = 2e-13
        @test Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(bound), Enzyme.Active,
            Enzyme.Active(scale))[1][1] ≈ ds rtol = 2e-13
    end
    # Individually subnormal squares can sum to a normal number. The sum
    # alone is not sufficient range evidence: retain the literal arithmetic.
    rows, scale = fill(1e-156, 65536), 1e-150
    @test optimized(rows, scale) == literal(rows, scale)
    @test gradients(optimized, rows, scale)[2] == gradients(literal, rows, scale)[2]
    @test optimized(rows, scale) ≈ length(rows) * (first(rows) / scale)^2 rtol = 1e-13
    bound = prepare(squared_quotient; bound = (; rows))
    bound_literal = prepare(squared_quotient; bound = (; rows), simplify = false)
    # Binding may group equal rows and multiply one cell by its count.
    @test bound(scale) ≈ bound_literal(scale) rtol = 1e-13
    @test Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(bound), Enzyme.Active,
        Enzyme.Active(scale))[1][1] ≈ Enzyme.autodiff(Enzyme.Reverse,
        Enzyme.Const(bound_literal), Enzyme.Active, Enzyme.Active(scale))[1][1] rtol = 1e-13
end

@kernel two_squares(rows::Vector{Float64}, other::Vector{Float64}, scale::Float64) = begin
    terms = plate(rows, other) do x, y
        (x / scale)^2 + (y / scale)^2
    end
    total::Float64 = sum(terms)
    return total
end

@kernel ragged_squares(groups::Vector{Vector{Float64}}, scale::Float64) = begin
    terms = plate(groups) do rows
        cells = plate(rows) do x
            (x / scale)^2
        end
        sum(cells)
    end
    return sum(terms)
end

@testset "composed powers and ragged cells keep their range" begin
    optimized, literal = prepare(two_squares), prepare(two_squares; simplify = false)
    for (x, y, s) in (([1e-170], [1e-160], 1e-150), ([2.0], [-0.5], 1.3))
        @test optimized(x, y, s) ≈ literal(x, y, s) rtol = 2e-13
        ds(f) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active,
            Enzyme.Const(x), Enzyme.Const(y), Enzyme.Active(s))[1][3]
        @test ds(optimized) ≈ ds(literal) rtol = 2e-13
    end
    optimized, literal = prepare(ragged_squares), prepare(ragged_squares; simplify = false)
    for groups in ([[1e-170], Float64[], [0.0, 1e-160]], Vector{Vector{Float64}}())
        s = 1e-150
        @test optimized(groups, s) ≈ literal(groups, s) rtol = 2e-13
        ds(f) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active,
            Enzyme.Const(groups), Enzyme.Active(s))[1][2]
        @test ds(optimized) ≈ ds(literal) rtol = 2e-13
    end
end

@kernel mixed_quotient(rows::Vector{Float32}, scale::Float64) = begin
    terms = plate(rows) do x
        (x / scale)^2
    end
    total::Float64 = sum(terms)
    return total
end

@testset "a widened sum does not certify narrower powers" begin
    optimized = prepare(mixed_quotient)
    literal = prepare(mixed_quotient; simplify = false)
    for (rows, scale) in ((Float32[1e-30], 1e-20), (Float32[1e-20], 1e-20),
                         (Float32[0.7], 1.3))
        @test optimized(rows, scale) == literal(rows, scale)
        @test gradients(optimized, rows, scale) == gradients(literal, rows, scale)
    end
end

@testset "range fallback retains runtime iteration" begin
    forms = map((3, 3000)) do n
        k = prepare(squared_quotient; bound = (; rows = fill(0.7, n)))
        prepared_structure(k.ast)
    end
    @test forms[1] == forms[2]
    @test forms[1].depth > 0
end

end
