# A bound location whose own entries are narrower than Float64 keeps its rows.
# The least-squares statistics compute a location's rows in Float64, so with
# 32-bit data beside 32-bit parameters they changed the type of the result and
# the rounding of every row. Measured on 0.2.343: each kernel below returned a
# Float64 once its data were bound, and a Float32 without `bound` and with
# `bound_statistics = false`.
module BoundStatisticsNarrowRowsTests
using ReactiveKernels, Test
import Random

@kernel direct32(X::Matrix{Float32}, y::Vector{Float32}, beta::Vector{Float32}, sigma::Float32) = begin
    mu = X * beta
    cells = plate(y, mu) do yi, mi
        -0.5f0 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(cells)
    return total
end
@kernel columns32(x::Vector{Float32}, y::Vector{Float32}, a::Float32, b::Float32, sigma::Float32) = begin
    mu = a .+ b .* x
    cells = plate(y, mu) do yi, mi
        -0.5f0 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(cells)
    return total
end
@kernel grouped32(g::Vector{Int}, x::Vector{Float32}, y::Vector{Float32}, alpha::Vector{Float32},
                  b::Float32, sigma::Float32) = begin
    mu = alpha[g] .+ b .* x
    cells = plate(y, mu) do yi, mi
        -0.5f0 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(cells)
    return total
end
@kernel shifted32(X::Matrix{Float32}, y::Vector{Float32}, beta::Vector{Float32}, a::Float32,
                  sigma::Float32) = begin
    mu = X * beta .+ a
    cells = plate(y, mu) do yi, mi
        -0.5f0 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(cells)
    return total
end
# 64-bit parameters beside 32-bit data: the rows are Float64 as authored, and
# the statistics still apply.
@kernel direct_wide(X::Matrix{Float32}, y::Vector{Float32}, beta::Vector{Float64}, sigma::Float64) = begin
    mu = X * beta
    cells = plate(y, mu) do yi, mi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(cells)
    return total
end
# Declared types that leave the rows' type open: the region reads it at entry.
@kernel columns_open(x::Vector{Float32}, y::Vector{Float32}, a::Real, b::Real, sigma::Real) = begin
    mu = a .+ b .* x
    cells = plate(y, mu) do yi, mi
        -((yi - mi) / sigma)^2 / 2 - log(sigma)
    end
    total = sum(cells)
    return total
end

program(k) = string(ReactiveKernels.code_expr(k))

@testset "a bound location narrower than Float64 keeps its rows" begin
    rng = Random.MersenneTwister(3)
    n = 600
    X, y, x = randn(rng, Float32, n, 4), randn(rng, Float32, n), randn(rng, Float32, n)
    g = [mod1(i, 5) for i in 1:n]
    beta, alpha = randn(rng, Float32, 4), randn(rng, Float32, 5)
    @testset "$name" for (name, spec, bound, live) in (
            ("a matrix product", direct32, (; X, y), (beta, 1.5f0)),
            ("columns", columns32, (; x, y), (0.3f0, -0.2f0, 1.5f0)),
            ("groups", grouped32, (; g, x, y), (alpha, -0.2f0, 1.5f0)),
            ("a product and a shift", shifted32, (; X, y), (beta, 0.3f0, 1.5f0)))
        k = prepare(spec; want = :total, bound)
        rows = prepare(spec; want = :total, bound, bound_statistics = false)
        unbound = prepare(spec; want = :total)
        @test k(live...) isa Float32
        @test k(live...) === rows(live...)
        @test k(live...) ≈ unbound(bound..., live...) rtol = 1f-4
        # No fit is computed for a location that cannot use it.
        @test !occursin("_ls_rss", program(k))
    end
    @testset "64-bit parameters beside 32-bit data still use the statistics" begin
        k = prepare(direct_wide; want = :total, bound = (; X, y))
        rows = prepare(direct_wide; want = :total, bound = (; X, y), bound_statistics = false)
        wide = Float64.(beta)
        @test occursin("_ls_rss", program(k))
        @test k(wide, 1.5) isa Float64
        @test k(wide, 1.5) ≈ rows(wide, 1.5) rtol = 1e-12
    end
    @testset "types left open are read at entry" begin
        data = copy(x)
        k = prepare(columns_open; want = :total, bound = (; x = data, y))
        rows = prepare(columns_open; want = :total, bound = (; x = copy(x), y), bound_statistics = false)
        @test occursin("_ls_rss", program(k))
        @test k(0.3f0, -0.2f0, 1.5f0) isa Float32
        @test k(0.3f0, -0.2f0, 1.5f0) ≈ rows(0.3f0, -0.2f0, 1.5f0) rtol = 1f-4
        @test k(0.3, -0.2, 1.5) isa Float64
        @test k(0.3, -0.2, 1.5) ≈ rows(0.3, -0.2, 1.5) rtol = 1e-12
        # With 64-bit live values the statistics answer and read no row: the
        # value stays when the bound column is overwritten. With 32-bit ones
        # the rows are read.
        expected = rows(0.3, -0.2, 1.5)
        data .= NaN32
        @test k(0.3, -0.2, 1.5) ≈ expected rtol = 1e-12
        @test isnan(k(0.3f0, -0.2f0, 1.5f0))
    end
end
end
