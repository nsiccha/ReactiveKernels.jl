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

@kernel squared_quotient_abs2(rows::Vector{Float64}, scale::Float64) = begin
    terms = plate(rows) do x
        abs2(x / scale)
    end
    total::Float64 = sum(terms)
    return total
end

@kernel squared_quotient_product(rows::Vector{Float64}, scale::Float64) = begin
    terms = plate(rows) do x
        z = x / scale
        z * z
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
    for spec in (squared_quotient, squared_quotient_abs2, squared_quotient_product)
        optimized = prepare(spec)
        literal = prepare(spec; simplify = false)
        @test occursin("#factored_factor", string(code_expr(optimized)))
        @test occursin("_plate_square_sum_usable", string(code_expr(optimized)))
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
            bound = prepare(spec; bound = (; rows))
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
        bound = prepare(spec; bound = (; rows))
        bound_literal = prepare(spec; bound = (; rows), simplify = false)
        # Binding may group equal rows and multiply one cell by its count.
        @test bound(scale) ≈ bound_literal(scale) rtol = 1e-13
        @test Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(bound), Enzyme.Active,
            Enzyme.Active(scale))[1][1] ≈ Enzyme.autodiff(Enzyme.Reverse,
            Enzyme.Const(bound_literal), Enzyme.Active, Enzyme.Active(scale))[1][1] rtol = 1e-13
    end
end

@kernel two_squares(rows::Vector{Float64}, other::Vector{Float64}, scale::Float64) = begin
    terms = plate(rows, other) do x, y
        (x / scale)^2 + (y / scale)^2
    end
    total::Float64 = sum(terms)
    return total
end

@kernel two_squares_abs2(rows::Vector{Float64}, other::Vector{Float64}, scale::Float64) = begin
    terms = plate(rows, other) do x, y
        abs2(x / scale) + abs2(y / scale)
    end
    total::Float64 = sum(terms)
    return total
end

@kernel two_squares_product(rows::Vector{Float64}, other::Vector{Float64}, scale::Float64) = begin
    terms = plate(rows, other) do x, y
        zx = x / scale
        zy = y / scale
        zx * zx + zy * zy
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

@kernel ragged_squares_abs2(groups::Vector{Vector{Float64}}, scale::Float64) = begin
    terms = plate(groups) do rows
        cells = plate(rows) do x
            abs2(x / scale)
        end
        sum(cells)
    end
    return sum(terms)
end

@kernel ragged_squares_product(groups::Vector{Vector{Float64}}, scale::Float64) = begin
    terms = plate(groups) do rows
        cells = plate(rows) do x
            z = x / scale
            z * z
        end
        sum(cells)
    end
    return sum(terms)
end

@testset "composed powers and ragged cells keep their range" begin
    for spec in (two_squares, two_squares_abs2, two_squares_product)
        optimized, literal = prepare(spec), prepare(spec; simplify = false)
        @test occursin("#factored_factor", string(code_expr(optimized)))
        @test occursin("_plate_power_range_key", string(code_expr(optimized)))
        for (x, y, s) in (([1e-170], [1e-160], 1e-150), ([2.0], [-0.5], 1.3))
            @test optimized(x, y, s) ≈ literal(x, y, s) rtol = 2e-13
            ds(f) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active,
                Enzyme.Const(x), Enzyme.Const(y), Enzyme.Active(s))[1][3]
            @test ds(optimized) ≈ ds(literal) rtol = 2e-13
        end
    end
    for spec in (ragged_squares, ragged_squares_abs2, ragged_squares_product)
        optimized, literal = prepare(spec), prepare(spec; simplify = false)
        for groups in ([[1e-170], Float64[], [0.0, 1e-160]], Vector{Vector{Float64}}())
            s = 1e-150
            @test optimized(groups, s) ≈ literal(groups, s) rtol = 2e-13
            ds(f) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active,
                Enzyme.Const(groups), Enzyme.Active(s))[1][2]
            @test ds(optimized) ≈ ds(literal) rtol = 2e-13
        end
    end
end

@kernel mixed_quotient(rows::Vector{Float32}, scale::Float64) = begin
    terms = plate(rows) do x
        (x / scale)^2
    end
    total::Float64 = sum(terms)
    return total
end

@kernel mixed_quotient_abs2(rows::Vector{Float32}, scale::Float64) = begin
    terms = plate(rows) do x
        abs2(x / scale)
    end
    total::Float64 = sum(terms)
    return total
end

@kernel mixed_quotient_product(rows::Vector{Float32}, scale::Float64) = begin
    terms = plate(rows) do x
        z = x / scale
        -0.5 * z * z
    end
    total::Float64 = sum(terms)
    return total
end

@testset "a widened sum does not certify narrower powers" begin
    for spec in (mixed_quotient, mixed_quotient_abs2, mixed_quotient_product)
        optimized = prepare(spec)
        literal = prepare(spec; simplify = false)
        for (rows, scale) in ((Float32[1e-30], 1e-20), (Float32[1e-20], 1e-20),
                             (Float32[0.7], 1.3))
            @test optimized(rows, scale) == literal(rows, scale)
            @test gradients(optimized, rows, scale) == gradients(literal, rows, scale)
        end
    end
end

@kernel scalar_location_normal(rows::Vector{Float64}, location::Float64, scale::Float64) = begin
    terms = plate(rows) do x
        -0.5 * ((x - location) / scale)^2 - log(scale)
    end
    total::Float64 = sum(terms)
    return total
end

function normal_reference(rows, location, scale)
    total = 0.0
    for x in rows
        total += -0.5 * ((x - location) / scale)^2 - log(scale)
    end
    total
end

normal_gradient(f, rows, location, scale) = Enzyme.autodiff(
    Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active, Enzyme.Const(rows),
    Enzyme.Active(location), Enzyme.Active(scale))[1][2:3]

@testset "literal coefficients retain authored weighted reductions" begin
    optimized = prepare(scalar_location_normal)
    literal = prepare(scalar_location_normal; simplify = false)
    for (rows, location, scale) in (([2.2e154, 2.2e154], 0.0, 1.9),
                                  ([2.2e154], 0.0, 1.9), ([2.0, -0.5], 0.1, 1.9),
                                  (Float64[], 0.1, 1.9))
        value = normal_reference(rows, location, scale)
        gradient = normal_gradient(normal_reference, rows, location, scale)
        @test isfinite(value) && all(isfinite, gradient)
        for f in (literal, optimized)
            @test f(rows, location, scale) ≈ value rtol = 2e-13
            @test all(isapprox.(normal_gradient(f, rows, location, scale), gradient; rtol = 2e-13))
        end
        bound = prepare(scalar_location_normal; bound = (; rows))
        @test bound(location, scale) ≈ value rtol = 2e-13
        bg = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(bound), Enzyme.Active,
            Enzyme.Active(location), Enzyme.Active(scale))[1]
        @test all(isapprox.(bg, gradient; rtol = 2e-13))
    end
    # This square already overflows in the authored cell and must stay so.
    rows, location, scale = [1.5e154], 0.0, 1.0
    @test optimized(rows, location, scale) == literal(rows, location, scale) == -Inf
    @test isequal(normal_gradient(optimized, rows, location, scale),
        normal_gradient(literal, rows, location, scale))
    # No cell runs: neither shared log nor division may be evaluated.
    @test optimized(Float64[], 0.0, -1.0) == literal(Float64[], 0.0, -1.0) == 0.0
end

@testset "range fallback retains runtime iteration" begin
    for spec in (squared_quotient, squared_quotient_abs2, squared_quotient_product,
                 scalar_location_normal)
        forms = map((3, 3000)) do n
            k = prepare(spec; bound = (; rows = fill(0.7, n)))
            prepared_structure(k.ast)
        end
        @test forms[1] == forms[2]
        @test forms[1].depth > 0
    end
end

end
