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
# The same kernel with every type declared: it has no check at entry.
@kernel columns_declared(x::Vector{Float32}, y::Vector{Float32}, a::Float64, b::Float64,
                         sigma::Float64) = begin
    mu = a .+ b .* x
    cells = plate(y, mu) do yi, mi
        -((yi - mi) / sigma)^2 / 2 - log(sigma)
    end
    total = sum(cells)
    return total
end
# A 64-bit literal beside 32-bit data and parameters: the rows are Float64 as
# written. The declared types of the parts do not show that; the type the plan
# proves for the location does.
@kernel literal_wide(x::Vector{Float32}, y::Vector{Float32}, a::Float32, b::Float32,
                     sigma::Float32) = begin
    mu = (a .+ b .* x) .+ 0.5
    cells = plate(y, mu) do yi, mi
        -0.5f0 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(cells)
    return total
end
@kernel literal_open(x::Vector{Float32}, y::Vector{Float32}, a::Real, b::Real, sigma::Real) = begin
    mu = (a .+ b .* x) .+ 0.5
    cells = plate(y, mu) do yi, mi
        -((yi - mi) / sigma)^2 / 2 - log(sigma)
    end
    total = sum(cells)
    return total
end
# A live vector whose element type the declaration leaves open.
@kernel grouped_open(g::Vector{Int}, x::Vector{Float32}, y::Vector{Float32}, alpha::AbstractVector,
                     b::Real, sigma::Real) = begin
    mu = alpha[g] .+ b .* x
    cells = plate(y, mu) do yi, mi
        -((yi - mi) / sigma)^2 / 2 - log(sigma)
    end
    total = sum(cells)
    return total
end
# A live part that the region computes itself (`z`), from a value that has no
# declaration of its own (`tau`).
@kernel noncentred(X::Matrix{Float64}, g::Vector{Int}, y::Vector{Float64}, beta::Vector{Float64},
                   raw::Vector{Float64}, log_tau::Float64, sigma::Float64) = begin
    tau = exp(log_tau)
    eta = X * beta
    z = tau .* raw
    mu = eta .+ z[g]
    cells = plate(y, mu) do yi, mi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(cells)
    return total
end
# The same with inputs that have no declared type: nothing proves `z`, and the
# 64-bit design beside it makes the rows Float64 whatever `z` is.
@kernel noncentred_open(X::Matrix{Float64}, g::Vector{Int}, y::Vector{Float64}, beta::Vector{Float64},
                        raw, log_tau, sigma) = begin
    tau = exp(log_tau)
    eta = X * beta
    z = tau .* raw
    mu = eta .+ z[g]
    cells = plate(y, mu) do yi, mi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(cells)
    return total
end

program(k) = string(ReactiveKernels.code_expr(k))
bytes(k, args...) = (k(args...); @allocated k(args...))

# The check at a region's entry as `_ls_region_program` writes it: one call per
# part whose type is open, around the type that the declared parts promote to.
const RK = ReactiveKernels
entry_check(known, names) = Expr(:call, RK._ls_keeps_rows,
    foldl((T, x) -> Expr(:call, RK._ls_row_type, T, x), names; init = QuoteNode(known)))
keeps(known, parts...) = RK._ls_keeps_rows(foldl(RK._ls_row_type, parts; init = known))
const PARTS = [Symbol(:part, i) for i in 1:33]
@eval many_parts($(PARTS...)) = $(entry_check(Float32, PARTS))
bytes_of_check(parts) = (many_parts(parts...); @allocated many_parts(parts...))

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
    @testset "reading the types at entry costs nothing" begin
        k = prepare(columns_open; want = :total, bound = (; x, y))
        declared = prepare(columns_declared; want = :total, bound = (; x, y))
        @test k(0.3, -0.2, 1.5) ≈ declared(0.3, -0.2, 1.5) rtol = 1e-12
        @test bytes(k, 0.3, -0.2, 1.5) <= bytes(declared, 0.3, -0.2, 1.5)
    end
    @testset "a 64-bit literal makes the rows Float64 as written" begin
        k = prepare(literal_wide; want = :total, bound = (; x, y))
        rows = prepare(literal_wide; want = :total, bound = (; x, y), bound_statistics = false)
        unbound = prepare(literal_wide; want = :total)
        @test unbound(x, y, 0.3f0, -0.2f0, 1.5f0) isa Float64
        @test k(0.3f0, -0.2f0, 1.5f0) isa Float64
        # The authored rows round `a .+ b .* x` in 32 bits before the literal
        # is added; the statistics do not.
        @test k(0.3f0, -0.2f0, 1.5f0) ≈ rows(0.3f0, -0.2f0, 1.5f0) rtol = 1e-6
        @test occursin("_ls_rss", program(k))
    end
    @testset "a 64-bit literal beside types left open" begin
        k = prepare(literal_open; want = :total, bound = (; x, y))
        rows = prepare(literal_open; want = :total, bound = (; x, y), bound_statistics = false)
        @test k(0.3f0, -0.2f0, 1.5f0) isa Float64
        @test k(0.3f0, -0.2f0, 1.5f0) ≈ rows(0.3f0, -0.2f0, 1.5f0) rtol = 1e-6
        @test k(0.3, -0.2, 1.5) isa Float64
        @test k(0.3, -0.2, 1.5) ≈ rows(0.3, -0.2, 1.5) rtol = 1e-12
    end
    @testset "an element type that is not concrete says nothing about the rows" begin
        k = prepare(grouped_open; want = :total, bound = (; g, x, y))
        rows = prepare(grouped_open; want = :total, bound = (; g, x, y), bound_statistics = false)
        mixed = Real[alpha...]
        @test typeof(k(mixed, -0.2f0, 1.5f0)) === typeof(rows(mixed, -0.2f0, 1.5f0))
        @test k(mixed, -0.2f0, 1.5f0) ≈ rows(mixed, -0.2f0, 1.5f0) rtol = 1f-4
        @test k(alpha, -0.2f0, 1.5f0) isa Float32
        wide = Float64.(alpha)
        @test k(wide, -0.2, 1.5) isa Float64
        @test k(wide, -0.2, 1.5) ≈ rows(wide, -0.2, 1.5) rtol = 1e-12
    end
    @testset "a part computed inside the region: $name" for (name, spec) in (
            ("proven by the plan", noncentred), ("beside a 64-bit design", noncentred_open))
        wide, response = Float64.(X), Float64.(y)
        live = (Float64.(beta), Float64.(alpha), -0.4, 1.5)
        rows = prepare(spec; want = :total, bound = (; X = wide, g, y = copy(response)),
                       bound_statistics = false)
        k = prepare(spec; want = :total, bound = (; X = wide, g, y = response))
        expected = rows(live...)
        @test k(live...) isa Float64
        @test k(live...) ≈ expected rtol = 1e-10
        # The statistics answer and read no row: the value stays when the bound
        # response is overwritten.
        response .= NaN
        @test k(live...) ≈ expected rtol = 1e-10
    end
    @testset "the check at entry" begin
        @test keeps(Union{}, 1.5, [1f0])
        @test keeps(Float32, 1.5)
        @test keeps(Float64, 1f0, [1f0])
        @test !keeps(Union{}, 1.5f0, [1f0])
        @test !keeps(Float32, [1f0])
        # Whole numbers beside 32-bit entries give 32-bit rows.
        @test !keeps(Union{}, 3, [1f0])
        @test keeps(Union{}, 3, [1.0])
        @test keeps(Float32, big(1.5))
        # `Real[...]` and `Any[...]` hold entries of any width.
        @test !keeps(Float64, Real[1f0])
        @test !keeps(Float64, Any[1f0])
        @test !keeps(Union{}, Real[1.0])
        @test !keeps(Float64, "x")
        # Beside a part that nothing proves.
        beside(known, parts...) = RK._ls_keeps_rows_beside_unproven(foldl(RK._ls_row_type, parts; init = known))
        @test beside(Float64, [1f0])
        @test beside(Union{}, [1, 2])
        @test beside(Union{})
        @test !beside(Float32, [1, 2])
        @test !beside(Union{}, Real[1.0])
        # Decided while compiling, whatever the number of parts.
        wide = ntuple(i -> isodd(i) ? rand(Float32, 4) : 1.5, 33)
        narrow = ntuple(i -> isodd(i) ? rand(Float32, 4) : 1.5f0, 33)
        @test many_parts(wide...)
        @test !many_parts(narrow...)
        @test bytes_of_check(wide) == 0
        @test bytes_of_check(narrow) == 0
    end
end
end
