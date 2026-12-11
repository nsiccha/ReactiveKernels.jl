module GeneratedNameHygieneTests
using DifferentiationInterface, Distributions, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Test

# An authored name never meets one of the lowering's own names. A dotted
# `@plate` observation zips each per-index value into its cells under a
# generated alias, and sums each index's densities into the local
# `_ppl_group_total`, the label `cell_reductions` reports. The alias was the
# authored name behind the prefix `_ppl_group_`, so a response or input named
# `total` became that same local, and the build refused it: "kernel port
# :_ppl_group_total has type Any; cannot redeclare it as Float64" (snag
# rkppl-group-tota-c0087cbe). Aliases are now hygienic names, which no
# authored or fixed generated name can equal.

const X = [[0.1, 0.5], [0.3, -0.2, 0.4], Float64[]]
const Y = [[1.0, 0.4], [0.2, 0.1, 0.9], Float64[]]
const XS = [0.1, 0.5, -0.3]
const YS = [1.0, 0.4, -0.2]

# Every program has one coordinate, `b ~ Normal(0, 1)`, unconstrained as is.
normal_density(b, x, y) = logpdf(Normal(), b) +
    sum((sum(logpdf.(Normal.(b .* x[i], 1.0), y[i]); init = 0.0) for i in eachindex(y)); init = 0.0)
normal_gradient(b, x, y) = -b +
    sum((sum((y[i] .- b .* x[i]) .* x[i]; init = 0.0) for i in eachindex(y)); init = 0.0)

function value_and_gradient(model, data, obs, b)
    bound = model(; data...) | obs
    built = build_kernel(bound)
    sampler = prepare_sampler(built, bound, [b];
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    return sampler_value_and_gradient!(sampler, zeros(1), [b])
end

const RESPONSE_TOTAL = @rkppl begin
    b ~ Normal(0, 1)
    @plate for i in eachindex(total)
        total[i] .~ Normal.(b .* x[i], 1.0)
    end
end
const RESPONSE_Y = @rkppl begin
    b ~ Normal(0, 1)
    @plate for i in eachindex(y)
        y[i] .~ Normal.(b .* x[i], 1.0)
    end
end
const INPUT_TOTAL = @rkppl begin
    b ~ Normal(0, 1)
    @plate for i in eachindex(y)
        y[i] .~ Normal.(b .* total[i], 1.0)
    end
end
# The nested cell's outer plate names each alias's copy `<alias>_outer`; an
# input named `y_outer` beside a response `y` must stay a value of its own.
const INPUT_OUTER = @rkppl begin
    b ~ Normal(0, 1)
    @plate for i in eachindex(y)
        y[i] .~ Normal.(b .* y_outer[i], 1.0)
    end
end

@testset "a dotted cell's authored names never meet its generated names" begin
    # One array per index (the nested group plate, an empty index included)
    # and one number per index.
    for (x, y) in ((X, Y), (XS, YS)), b in (0.35, -1.2)
        expected = (normal_density(b, x, y), normal_gradient(b, x, y))
        for (label, model, data, obs) in (
                ("response y", RESPONSE_Y, (; x), (; y)),
                ("response total", RESPONSE_TOTAL, (; x), (; total = y)),
                ("input total", INPUT_TOTAL, (; total = x), (; y)),
                ("input y_outer", INPUT_OUTER, (; y_outer = x), (; y)))
            @testset "$label, $(eltype(x))" begin
                value, gradient = value_and_gradient(model, data, obs, b)
                @test value ≈ expected[1] rtol = 1e-12
                @test only(gradient) ≈ expected[2] rtol = 1e-10
            end
        end
    end
end

# The reporter's shape: an observed column `total` read at chosen days of a
# deterministic recurrence computed per index.
const SCAN_TOTAL = @rkppl begin
    b ~ Normal(0, 1)
    @plate for i in eachindex(inflow)
        @scan begin
            stock[1] = inflow[i][1]
            accumulated[1] = inflow[i][1]
            for t in 2:length(inflow[i])
                stock[t] = stock[t - 1] * exp(-exp(b)) + inflow[i][t]
                accumulated[t] = accumulated[t - 1] + stock[t]
            end
        end
        total[i] .~ Normal.(accumulated[days[i]], 1.0)
    end
end
const INFLOW = [[2.0, 0.3, 1.4, 0.2], [0.8, 2.0, 0.1, 0.7, 1.3, 0.2]]
const DAYS = [[1, 3, 4], [2, 4, 6]]
const TOTAL = [[2.1, 2.5, 3.6], [3.0, 4.1, 6.4]]

# A scalar Julia loop: no RK or RKPPL recurrence helper.
function scan_density(b)
    lp = logpdf(Normal(), b)
    for i in eachindex(INFLOW)
        stock = INFLOW[i][1]
        accumulated = [stock]
        for t in 2:length(INFLOW[i])
            stock = stock * exp(-exp(b)) + INFLOW[i][t]
            push!(accumulated, accumulated[end] + stock)
        end
        lp += sum(logpdf.(Normal.(accumulated[DAYS[i]], 1.0), TOTAL[i]))
    end
    return lp
end

@testset "a recurrence's observed `total` builds and scores as the Julia loop" begin
    for b in (0.35, -0.8)
        value, gradient = value_and_gradient(SCAN_TOTAL, (; inflow = INFLOW, days = DAYS),
            (; total = TOTAL), b)
        @test value ≈ scan_density(b) rtol = 1e-12
        h = 1e-6
        @test only(gradient) ≈ (scan_density(b + h) - scan_density(b - h)) / 2h rtol = 1e-6
    end
end

# The reduction keeps its documented label beside an authored `total`: one
# term per entry, labelled by its row of `mu`.
const GATHER_TOTAL = @rkppl begin
    sigma ~ Exponential(1)
    w[1:nw] .~ Normal.(0, 1)
    mu = w[pos]
    @plate for g in eachindex(total)
        total[g] .~ Normal.(mu[rows[g]], sigma)
    end
end

@testset "an authored `total` keeps the reduction label `_ppl_group_total`" begin
    pos = [1, 2, 1, 3, 3, 2, 1]
    rows = [[1, 2, 3], [4, 5], [6, 7]]
    total = [[0.3, -0.1, 0.4], [1.2, 0.9], [-0.5, 0.2]]
    bound = GATHER_TOTAL(; nw = 3, pos, rows) | (; total)
    built = build_kernel(bound)
    u = collect(range(-0.4, 0.5; length = built.layout.total))
    (; sigma, w) = constrain(built.layout, u)
    f = prepare_cell_factors(built, bound, :total; locality = :error)
    @test cell_reductions(f) == (:_ppl_group_total,)
    term = prepare_cell_factor_query(f, 1)
    for g in eachindex(rows)
        @test reduction_rows(f, 1, g) == rows[g]
        @test [term(u, g, t) for t in eachindex(rows[g])] ≈
            logpdf.(Normal.(w[pos[rows[g]]], sigma), total[g]) rtol = 1e-12
    end
end

end
