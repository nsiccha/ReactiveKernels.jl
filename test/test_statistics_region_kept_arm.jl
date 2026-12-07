# The kept arm of a bound-statistics region is prepared at binding. A region
# (`_LSRegion`) keeps the authored rows beside the collapsed sum and chooses
# between them at run time. The inner-plate pass prepares the plates of that
# kept arm as it prepares a plate outside a region: a cell value computed from
# bound data alone is cached per row and its checks are decided once. Every
# binding of a class gets this, whether its statistics are usable or refused,
# so the prepared type does not follow the bound values (CHANGELOG 0.1.223).
module StatisticsRegionKeptArmTests
using ReactiveKernels, Test
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
import Enzyme
const RK = ReactiveKernels

# The response reaches the law through a computation over bound data alone,
# as a model package's density reads `1.0y`.
@kernel shifted_rows(X::Matrix{Float64}, y::Vector{Float64}, beta::Vector{Float64},
                     sigma::Float64) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(1.0 * yi)
    end
    total::Float64 = sum(lp)
    return total
end
# Varying intercepts and slopes gathered through one bound index.
@kernel shifted_gathered(idx::Vector{Int}, f::Vector{Float64}, y::Vector{Float64},
                         alpha::Vector{Float64}, beta::Vector{Float64},
                         sigma::Float64) = begin
    mu = alpha[idx] .+ f .* beta[idx]
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(1.0 * yi)
    end
    total::Float64 = sum(lp)
    return total
end

shape(k) = replace(string(code_expr(k)), r"#\d+" => "#")
region(k) = only(r for r in k.plan.recipes if r.op isa RK._LSRegion)
statistics(k) = only(v for v in k.constants if v isa RK._LSStatistics)
cache(v) = startswith(String(v.name), "bound_plate_")
# The cached cell values a binding holds, and those the kept arm's plates read.
bound_caches(k) = [r.op.value for r in k.plan.recipes
                   if r.op isa RK._BoundConstant && cache(only(r.outputs))]
kept_reads(k) = [v.name for r in region(k).op.literal.recipes
                 if r.op isa RK._AuthoredPlateOp for v in r.inputs if cache(v)]
function value_gradient(k, live...)
    shadows = map(a -> a isa AbstractArray ? zero(a) : nothing, live)
    annotated = map((a, s) -> s === nothing ? Enzyme.Active(a) : Enzyme.Duplicated(copy(a), s),
                    live, shadows)
    result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(k), Enzyme.Active,
                             annotated...)
    result[2], map((s, d) -> s === nothing ? d : s, shadows, result[1])
end
function agrees(k, literal, live...)
    value, gradient = value_gradient(k, live...)
    expected, reference = value_gradient(literal, live...)
    @test value ≈ expected rtol = 1e-12
    for (g, r) in zip(gradient, reference)
        @test collect(g) ≈ collect(r) rtol = 1e-10 atol = 1e-12
    end
end

dense(n; constant = false, shift = 0.0) = begin
    x = [constant ? 0.5 : cos(i) for i in 1:n]
    (; X = [ones(n) x], y = [0.2 * sin(i) + 0.1 * x[i] + shift for i in 1:n])
end
gathered(n; constant = false, shift = 0.0) = begin
    idx = [mod1(i, 3) for i in 1:n]
    f = [constant && idx[i] == 3 ? 0.0 : cos(i) for i in 1:n]
    (; idx, f, y = [1.3 + 0.5 * f[i] + 0.1 * sin(i) + shift for i in 1:n])
end
const CASES = (
    (shifted_rows, dense, ([0.1, 0.4], 0.7)),
    (shifted_gathered, gathered, ([1.1, 0.9, 1.2], [0.4, 0.5, 0.3], 0.7)))

@testset "a region's kept arm reads its bound-only cell values from a cache" begin
    for (spec, data, live) in CASES
        # Usable statistics, fewer rows than they would cost, and a design
        # without independent columns: refused for the dense block, while a
        # gathered design's deficient group keeps its own rows beside the
        # other groups' statistics.
        bindings = (data(240), data(3), data(240; constant = true))
        kernels = map(bound -> prepare(spec; bound), bindings)
        @test map(k -> statistics(k).usable, kernels) ==
            (true, false, spec === shifted_gathered)
        for (k, bound) in zip(kernels, bindings)
            rows = length(bound.y)
            # One cache per row, bound in front of the region, read by the
            # kept arm's plate; the arm with the statistics is unchanged.
            @test !isempty(kept_reads(k))
            @test all(c -> c isa Vector{Float64} && length(c) == rows, bound_caches(k))
            @test Set(kept_reads(k)) ⊆ Set(v.name for v in region(k).inputs)
            @test occursin("_ls_rss", string(code_expr(k)))
            literal = prepare(spec; bound, bound_statistics = false)
            agrees(k, literal, live...)
            # Extreme scales, some of which the region's run-time test refuses
            # for a usable binding too: there the kept arm answers, as the
            # rows as written do.
            for sigma in (0.0, 1e-170, 1e170, Inf)
                value, expected = k(live[1:end-1]..., sigma), literal(live[1:end-1]..., sigma)
                @test isequal(value, expected) || isapprox(value, expected; rtol = 1e-12)
            end
        end
        # The bound values decide neither the program nor its type.
        @test allequal(typeof.(kernels))
        @test allequal(shape.(kernels))
    end
end

@testset "rebinding keeps one compiled program and each binding's own cache" begin
    for (spec, data, live) in CASES
        preparations = PreparationCache()
        bindings = (data(240), data(3), data(240; constant = true), data(240; shift = 2.0),
                    data(3; shift = -1.0))
        kernels = map(bound -> prepare!(preparations, spec; bound), bindings)
        @test map(k -> statistics(k).usable, kernels) ==
            (true, false, spec === shifted_gathered, true, false)
        @test all(k -> k.f === first(kernels).f, kernels)
        for (k, bound) in zip(kernels, bindings)
            @test only(bound_caches(k)) == 1.0 .* bound.y
            agrees(k, prepare(spec; bound, bound_statistics = false), live...)
        end
    end
end

@testset "the kept arm does not grow with the data" begin
    loops(ex) = ex isa Expr ? (ex.head in (:for, :while)) + sum(loops, ex.args; init = 0) : 0
    for (spec, data, _) in CASES
        @test allequal(loops(code_expr(prepare(spec; bound = data(n)))) for n in (3, 40, 4000))
    end
end
end
