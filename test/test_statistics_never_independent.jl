# A design that no binding can fit keeps its plate. The plan does not try
# bound least-squares statistics for a location with two terms whose columns
# are proportional in every binding: a global intercept beside group
# intercepts, or a slope beside the groups' slopes on the same column. Their
# statistics were refused at every binding, which left the plate in a region
# whose arm with the statistics never ran and whose rows were not grouped.
module StatisticsNeverIndependentTests
using ReactiveKernels, Test
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
import Enzyme
const RK = ReactiveKernels

# A global intercept beside group intercepts.
@kernel intercepts(idx::Vector{Int}, x::Vector{Float64}, y::Vector{Float64}, a::Float64,
                   b::Float64, z::Vector{Float64}, sigma::Float64) = begin
    mu = a .+ b .* x .+ z[idx]
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
# A slope beside the groups' slopes on the same column.
@kernel slopes(idx::Vector{Int}, x::Vector{Float64}, y::Vector{Float64}, a::Float64,
               b::Float64, w::Vector{Float64}, sigma::Float64) = begin
    mu = a .+ b .* x .+ w[idx] .* x
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
# Group intercepts beside a slope: independent columns unless the data say
# otherwise.
@kernel group_intercepts(idx::Vector{Int}, x::Vector{Float64}, y::Vector{Float64},
                         b::Float64, z::Vector{Float64}, sigma::Float64) = begin
    mu = b .* x .+ z[idx]
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

# A chain of definitions that each read the one before twice: 2^n reads of `b`.
for n in (8, 16)
    m(i) = Symbol(:m, i)
    @eval @kernel $(Symbol(:chain, n))(x::Vector{Float64}, y::Vector{Float64}, b::Float64,
                                       sigma::Float64) = begin
        m0 = b .* x
        $((:($(m(i)) = $(m(i - 1)) .+ 0.5 .* $(m(i - 1))) for i in 1:n)...)
        lp = plate(y, $(m(n))) do yi, mi
            normal(mi, sigma).logpdf(yi)
        end
        total::Float64 = sum(lp)
        return total
    end
end

shape(k) = replace(string(code_expr(k)), r"#\d+" => "#")
regions(k) = count(r -> r.op isa RK._LSRegion, k.plan.recipes)
fits(k) = [v for v in k.constants if v isa Union{RK._LSStatistics,RK._LSMixedStatistics}]
function value_gradient(k, live...)
    shadows = map(a -> a isa AbstractArray ? zero(a) : nothing, live)
    annotated = map((a, s) -> s === nothing ? Enzyme.Active(a) : Enzyme.Duplicated(copy(a), s),
                    live, shadows)
    result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(k), Enzyme.Active,
                             annotated...)
    result[2], map((s, d) -> s === nothing ? d : s, shadows, result[1])
end
# Distinct rows, and rows that repeat (40 distinct among them).
rows(n; repeated = false) = (; idx = [mod1(i, 8) for i in 1:n],
    x = repeated ? [Float64(mod(i, 2)) for i in 1:n] : [cos(i) for i in 1:n],
    y = repeated ? [0.5 * mod(i, 5) for i in 1:n] : [0.2 * sin(i) + 0.1 * cos(3i) for i in 1:n])

@testset "the structure decides, not the data" begin
    S(grouped, terms...) = (grouped, isempty(grouped) ? 0 : 2, terms, ())
    column = (:data, 1)
    # A global intercept beside group intercepts, with and without a slope.
    @test RK._ls_never_independent(S((3,), (1.0, 1, 0), (column, 2, 0), (1.0, 3, 0)))
    @test RK._ls_never_independent(S((2,), (1.0, 1, 0), (1.0, 2, 0)))
    # A slope beside the groups' slopes on the same column.
    @test RK._ls_never_independent(S((3,), (1.0, 1, 0), (column, 2, 0), (column, 3, 0)))
    # Two live numbers, also under different constant factors.
    @test RK._ls_never_independent(S((), (1.0, 1, 0), ((:*, 2.0, 0.5), 2, 0)))
    # Independent unless the data say otherwise: the binding decides.
    @test !RK._ls_never_independent(S((2,), (column, 1, 0), (1.0, 2, 0)))
    @test !RK._ls_never_independent(S((), (1.0, 1, 0), (column, 2, 0)))
    @test !RK._ls_never_independent(S((3,), (1.0, 1, 0), (column, 2, 0), ((:data, 2), 3, 0)))
    @test !RK._ls_never_independent(S((), (1.0, 1, 0), ((:*, 2.0, column), 2, 0)))
    # A term read through a data matrix: its columns are data.
    @test !RK._ls_never_independent(S((), (1.0, 1, 0), (1.0, 2, 1)))
    @test !RK._ls_never_independent(S((2,), (1.0, 1, 1), (1.0, 2, 0)))
end

@testset "a design no binding can fit keeps its plate" begin
    for (spec, live) in ((intercepts, (0.3, 0.4, [0.1 * j for j in 1:8], 0.7)),
                         (slopes, (0.3, 0.4, [0.1 * j for j in 1:8], 0.7)))
        for bound in (rows(400), rows(400; repeated = true), rows(6))
            k = prepare(spec; bound)
            literal = prepare(spec; bound, bound_statistics = false)
            # No region and no fit: the program without the statistics, so
            # rows that repeat are visited once per distinct row.
            @test regions(k) == 0 && isempty(fits(k))
            @test shape(k) == shape(literal)
            value, gradient = value_gradient(k, live...)
            expected, reference = value_gradient(literal, live...)
            @test value ≈ expected rtol = 1e-12
            @test all(isapprox.(collect.(gradient), collect.(reference); rtol = 1e-10, atol = 1e-12))
        end
    end
end

# The same chain of a cell's own data-only definitions, `c_n .* b`.
for n in (3, 12)
    c(i) = Symbol(:c, i)
    @eval @kernel $(Symbol(:cell_chain, n))(x::Vector{Float64}, y::Vector{Float64}, b::Float64,
                                            sigma::Float64) = begin
        mu = plate(x, b) do c0, slope
            $((:($(c(i)) = $(c(i - 1)) + 0.5 * $(c(i - 1))) for i in 1:n)...)
            $(c(n)) * slope
        end
        lp = plate(y, mu) do yi, mi
            normal(mi, sigma).logpdf(yi)
        end
        total::Float64 = sum(lp)
        return total
    end
end

@testset "a location that reads a live value twice keeps its plate" begin
    (; x, y) = rows(40)
    for (spec, n) in ((chain8, 8), (chain16, 16))
        k = prepare(spec; bound = (; x, y))
        literal = prepare(spec; bound = (; x, y), bound_statistics = false)
        @test regions(k) == 0 && isempty(fits(k))
        @test shape(k) == shape(literal)
        @test k(0.01, 0.7) == literal(0.01, 0.7)
        @test k(0.01, 0.7) ≈ sum(normal(0.01 * 1.5^n * x[i], 0.7).logpdf(y[i]) for i in eachindex(y))
    end
    # Reading the location costs about the same per definition, not twice as
    # much for each (256 times as much for these eight more).
    bytes(spec) = (prepare(spec; bound = (; x, y)); @allocated prepare(spec; bound = (; x, y)))
    @test bytes(chain16) < 4 * bytes(chain8)
end

@testset "a coefficient past its size bound keeps the plate" begin
    (; x, y) = rows(400)
    for (spec, n, read) in ((cell_chain3, 3, 1), (cell_chain12, 12, 0))
        k = prepare(spec; bound = (; x, y))
        literal = prepare(spec; bound = (; x, y), bound_statistics = false)
        @test regions(k) == read
        read == 0 && @test shape(k) == shape(literal)
        @test k(0.01, 0.7) ≈ literal(0.01, 0.7) rtol = 1e-12
        @test k(0.01, 0.7) ≈ sum(normal(0.01 * 1.5^n * x[i], 0.7).logpdf(y[i]) for i in eachindex(y))
    end
end

@testset "independent columns still read their statistics" begin
    bound = rows(400)
    k = prepare(group_intercepts; bound)
    @test regions(k) == 1 && only(fits(k)).usable
    @test occursin("_ls_rss", string(code_expr(k)))
    live = (0.4, [0.1 * j for j in 1:8], 0.7)
    literal = prepare(group_intercepts; bound, bound_statistics = false)
    value, gradient = value_gradient(k, live...)
    expected, reference = value_gradient(literal, live...)
    @test value ≈ expected rtol = 1e-12
    @test all(isapprox.(collect.(gradient), collect.(reference); rtol = 1e-9, atol = 1e-11))
end
end
