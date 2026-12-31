module WeightedSumRangesTests
using ReactiveKernels, Test
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
import Enzyme, MutatingFunctions, ReactiveKernelsJS
include("prepared_structure.jl")
include("type_stability_audit.jl")
using .TypeStabilityAudit: findings
const RK = ReactiveKernels
const V = Vector{Float64}

@kernel square(a::Float64, b::Float64, s::Float64, y::V, x::V) = begin
    mu = a .+ b .* x
    v = plate(y, mu, s) do y, m, s
        ((y - m) / s)^2
    end
    total::Float64 = sum(v)
end
@kernel amplified(a::Float64, b::Float64, s::Float64, y::V, x::V) = begin
    mu = a .+ b .* x
    v = plate(y, mu, s) do y, m, s
        1.2676506002282294e30 * ((y - m) / s)^2
    end
    total::Float64 = sum(v)
end
@kernel cancellation(a::Float64, b::Float64, s::Float64, y::V, x::V) = begin
    mu = a .+ b .* x
    v = plate(y, mu, s) do y, m, s
        5.764607523034235e17 - 0.5 * ((y - m) / s)^2
    end
    total::Float64 = sum(v)
end
@kernel attenuated(a::Float64, b::Float64, s::Float64, y::V, x::V) = begin
    mu = a .+ b .* x
    v = plate(y, mu, s) do y, m, s
        7.888609052210118e-31 * ((y - m) / s)^2
    end
    total::Float64 = sum(v)
end
@kernel normal_log_density(a::Float64, b::Float64, s::Float64, y::V, x::V) = begin
    mu = a .+ b .* x
    v = plate(y, mu, s) do y, m, s
        -0.9189385332046727 - log(s) - 0.5 * ((y - m) / s)^2
    end
    total::Float64 = sum(v)
end
@kernel real_intercept(a::Real, b::Float64, s::Float64, y::V, x::V) = begin
    mu = a .+ b .* x
    v = plate(y, mu, s) do y, m, s
        -0.9189385332046727 - log(s) - 0.5 * ((y - m) / s)^2
    end
    total::Float64 = sum(v)
end

data(n) = (; y = zeros(n), x = Float64.(1:n))
around(x) = (prevfloat(x), x, nextfloat(x))

# At b = 0 the cells are identical. The b slope alone varies, by a factor
# x[i]. Form each quotient before squaring it, including in the scale slope.
function check(f, n, c, q, a, s)
    z = a / s
    expected = n * (c + q * z^2)
    da = 2q * z / s
    slopes = (n * da, sum(1:n) * da, -n * 2q * z^2 / s)
    @test f(a, 0.0, s) ≈ expected rtol = 2.0^-40
    grad, value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f), Enzyme.Active,
        Enzyme.Active(a), Enzyme.Active(0.0), Enzyme.Active(s))
    @test value ≈ expected rtol = 2.0^-40
    for (got, right) in zip(grad, slopes)
        @test got ≈ right rtol = 2.0^-40
    end
end

@testset "weighted totals, $name" for (name, spec, c, q) in (
        ("square", square, 0.0, 1.0), ("amplified", amplified, 0.0, 2.0^100),
        ("cancellation", cancellation, 2.0^59, -0.5))
    n = 256
    bound = data(n)
    f = prepare(spec; bound, type_stability = :error)
    rows = prepare(spec; bound, bound_statistics = false)
    large = prepare(spec; bound = data(4096))
    @test prepared_structure(f.ast) == prepared_structure(large.ast)
    if spec === square
        @test !isempty(RK.js_source(f))
    end
    region = only(r.op for r in f.plan.recipes if r.op isa RK._LSRegion)
    total = only(r.op for r in region.fast.recipes if r.op isa RK._LSWeightedTotal)
    guard = only(r.op for r in f.plan.recipes if r.op isa RK._LSScaleGuard)
    w = only(v for v in f.constants if v isa RK._LSWeightedStatistics)
    trial(a, s) = total(w, s, bound.y, bound.x, a, 0.0)
    # The binding and the ordinary call still use the fit. A zero at
    # the exact centre is distinguishable from an underflowed square.
    @test guard(w, 1.0, 0.5, 0.0)
    @test isfinite(trial(0.5, 1.0)) && f(0.5, 0.0, 1.0) == trial(0.5, 1.0)
    @test trial(0.0, 1.0) == n * c
    h = prepare_nonallocating(f, 0.5, 0.0, 1.0)
    for k in (f, h, rows)
        check(k, n, c, q, 0.5, 1.0)
        if spec === cancellation
            @test !isfinite(trial(1.0, 2.0^-30))
            # With statistics disabled a separate rewrite can still move
            # the constant outside the loop. It is exact at the centre.
            if k === rows
                check(k, n, c, q, 1.0, 2.0^-30)
                continue
            end
            for a in around(1.0), s in around(2.0^-30)
                check(k, n, c, q, a, s)
            end
        else
            @test !isfinite(trial(2.0^-550, 2.0^-500))
            # The lost square, the smallest nonzero total and the
            # boundary at which the mean square is normal.
            for exponent in (-550, -541, -540, -520, -511), a in around(2.0^exponent),
                    s in around(2.0^(exponent + 50))
                check(k, n, c, q, a, s)
            end
            # The unscaled sum can overflow too.
            check(k, n, c, q, 2.0^510, 2.0^500)
            if spec === amplified
                # The sum and its scaled value are normal but the
                # reverse seed 2^100 / s / s overflows at 2^-462.
                for s in around(2.0^-462)
                    @test guard(w, s, 2.0^-462, 0.0) == (s > 2.0^-462)
                    check(k, n, c, q, 2.0^-462, s)
                end
            end
        end
    end
    @test prepare(spec; bound = data(0))(1.0, 0.0, 0.0) == 0.0
end

@testset "small coefficient and large scale slope" begin
    n = 256
    f = prepare(attenuated; bound = data(n))
    @test only(v for v in f.constants if v isa RK._LSWeightedStatistics).fit.usable
    for k in (f, prepare_nonallocating(f, 0.5, 0.0, 1.0))
        check(k, n, 0.0, 2.0^-100, 2.0^-180, 2.0^-480)
    end
end

@testset "a call refused on entry keeps the ordinary summed loop" begin
    n = 256
    bound = (; y = sin.(0.031 .* (1:n)), x = Float64.(1:n) ./ n)
    f = prepare(real_intercept; bound)
    rows = prepare(real_intercept; bound, bound_statistics = false)
    w = only(v for v in f.constants if v isa RK._LSWeightedStatistics)
    guard = only(r.op for r in f.plan.recipes if r.op isa RK._LSScaleGuard)
    region = only(r.op for r in f.plan.recipes if r.op isa RK._LSRegion)
    ast = first(RK._ls_region_program(region.fast, region.literal, region.statistics,
        region.guarded; plate_programs = true))
    @test RK._program_plate_count(ast) == 1
    b, s = 0.25, 1.125
    @test guard(w, s, 1.0, b)
    @test !guard(w, s, 1, b)
    @test f(1, b, s) === rows(1, b, s)
    gradient(k) = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(k), Enzyme.Active,
        Enzyme.Const(1), Enzyme.Active(b), Enzyme.Active(s))
    @test gradient(f) === gradient(rows)
end

@kernel normal_cell(a::Real, b::Float64, s::Float64, y::V, x::V) = begin
    mu = a .+ b .* x
    v = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(v)
end

function normal_gradient(f, a, b, s)
    intercept = a isa Int ? Enzyme.Const(a) : Enzyme.Active(a)
    Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f), Enzyme.Active,
        intercept, Enzyme.Active(b), Enzyme.Active(s))
end

@testset "inline normal cell in both row arms" begin
    n = 256
    scale = 0.242
    r = scale * sqrt(-2 * (0.9189385332046727 + log(scale)))
    bound = (; y = 1.0 .+ r .* (-1.0) .^ (1:n), x = Float64.(1:n) ./ n)
    f = prepare(normal_cell; bound)
    rows = prepare(normal_cell; bound, bound_statistics = false)
    @test isempty(findings(f, (Float64, Float64, Float64)))
    w = only(v for v in f.constants if v isa RK._LSWeightedStatistics)
    guard = only(r.op for r in f.plan.recipes if r.op isa RK._LSScaleGuard)
    region = only(r.op for r in f.plan.recipes if r.op isa RK._LSRegion)
    total = only(r.op for r in region.fast.recipes if r.op isa RK._LSWeightedTotal)
    # The arms return the same result and share the same recipes. All other
    # bindings, including the locals of the inlined normal density, are private.
    ast = first(RK._ls_region_program(region.fast, region.literal, region.statistics,
        region.guarded; native_passes = false, plate_programs = true, inline_sources = true))
    arms = Set{Symbol}[]
    RK._index_run_visit(ast) do ex
        RK._is_ls_arm_block(ex) && push!(arms, RK._program_bound!(Set{Symbol}(), ex))
    end
    @test length(arms) == 2
    result = only(last(ast.args[2].args).args)
    @test intersect(arms...) == Set([result])
    slots(names) = sort!(filter(!isnothing, RK._inline_local_index.(collect(names))))
    @test !isempty(slots(first(arms)))
    @test slots(first(arms)) == slots(last(arms))
    for (a, s) in ((1.125, 1.0), (1, 1.0), (1.0, scale))
        @test guard(w, s, a, 0.0) == (a isa Float64)
        if a isa Float64
            @test isfinite(total(w, s, bound.y, bound.x, a, 0.0)) == (s == 1.0)
        end
        grad, value = normal_gradient(f, a, 0.0, s)
        ref, expected = normal_gradient(rows, a, 0.0, s)
        @test f(a, 0.0, s) ≈ rows(a, 0.0, s) atol = 2.0^-38 rtol = 2.0^-40
        @test value ≈ expected atol = 2.0^-38 rtol = 2.0^-40
        for i in (a isa Int ? 2 : 1):3
            @test grad[i] ≈ ref[i] atol = 2.0^-36 rtol = 2.0^-40
        end
    end
end

@testset "ordinary normal density near zero keeps its fit" begin
    n = 1000
    s = 0.242
    # These residuals are orthogonal to the intercept and the slope.
    bound = (; y = repeat([s, -s, -s, s], n ÷ 4), x = Float64.(1:n))
    f = prepare(normal_log_density; bound)
    w = only(v for v in f.constants if v isa RK._LSWeightedStatistics)
    guard = only(r.op for r in f.plan.recipes if r.op isa RK._LSScaleGuard)
    region = only(r.op for r in f.plan.recipes if r.op isa RK._LSRegion)
    total = only(r.op for r in region.fast.recipes if r.op isa RK._LSWeightedTotal)
    @test guard(w, s, 0.0, 0.0)
    kept = total(w, s, bound.y, bound.x, 0.0, 0.0)
    @test isfinite(kept) && f(0.0, 0.0, s) == kept
    @test kept ≈ n * (-0.5 * log(2pi) - log(s) - 0.5) rtol = 2.0^-30
end

@testset "one step either side of the limits" begin
    n = 256
    for rss in around(n * floatmin(Float64))
        @test RK._plate_square_sum_usable(rss, n) == (rss >= n * floatmin(Float64))
    end
    for total in around(2.0^-20), sign in (-1, 1)
        @test RK._ls_weighted_retains(sign * total, 1.0) == (total >= 2.0^-20)
    end
    f = prepare(square; bound = data(n))
    w = only(v for v in f.constants if v isa RK._LSWeightedStatistics)
    guard = RK._LSScaleGuard{(),(),false}(Inf, Inf, 0.375)
    edge = sqrt(0.375 / floatmin(Float64))
    @test guard(w, prevfloat(edge), 1.0, 0.0)
    @test !guard(w, nextfloat(edge), 1.0, 0.0)
end

@kernel grouped(q::V, s::Float64, g::Vector{Int}, y::V, w::V) = begin
    mu = q[g]
    scales = s .* w
    cells = plate(y, mu, scales) do y, m, s
        ((y - m) / s)^2
    end
    total::Float64 = sum(cells)
end
@kernel mixed(q::V, s::Float64, b::Float64, g::Vector{Int}, y::V, w::V, x::V) = begin
    mu = q[g] .+ b .* x
    scales = s .* w
    cells = plate(y, mu, scales) do y, m, s
        ((y - m) / s)^2
    end
    total::Float64 = sum(cells)
end

@testset "grouped and mixed fits" begin
    n = 1024
    # Distinct scales keep the grouped rows from collapsing to four cells
    # and make the mixed fit use the weighted reduction too.
    levels = (; g = repeat(1:4, n ÷ 4), y = zeros(n), w = collect(1 .+ (1:n) ./ n))
    weights = inv.(levels.w).^2
    by_level = [sum(weights[j:4:end]) for j in 1:4]
    W = sum(weights)
    for (spec, bound, shared) in ((grouped, levels, ()),
            (mixed, (; levels..., x = Float64.(1:n)), (Enzyme.Active(0.0),)))
        f = prepare(spec; bound)
        fit = only(v for v in f.constants if v isa RK._LSWeightedStatistics).fit
        @test fit.usable
        @test fit isa (spec === grouped ? RK._LSStatistics : RK._LSMixedStatistics)
        for (a, s) in ((2.0^-550, 2.0^-500), (0.25, 1.0), (0.0, 1.0))
            q = fill(a, 4)
            dq = zero(q)
            grad, value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f), Enzyme.Active,
                Enzyme.Duplicated(q, dq), Enzyme.Active(s), shared...)
            z = a / s
            @test value ≈ W * z^2 rtol = 2.0^-40
            @test dq ≈ by_level .* (2z / s) rtol = 2.0^-40
            @test grad[2] ≈ -W * 2z^2 / s rtol = 2.0^-40
            if spec === mixed
                @test grad[3] ≈ sum(bound.x .* weights) * 2z / s rtol = 2.0^-40
            end
        end
    end
end

@kernel log_weights(a::Float64, s::Float64, y::V, w::V) = begin
    scales = s .* w
    v = plate(y, a, scales) do y, m, s
        log(s) + ((y - m) / s)^2
    end
    total::Float64 = sum(v)
end

@testset "opposite row logs" begin
    bound = (; y = zeros(256), w = exp2.([-128:-1; 1:128] ./ 256))
    f = prepare(log_weights; bound)
    stats = only(v for v in f.constants if v isa RK._LSWeightedStatistics)
    @test stats.logsize ≈ 2 * sum(1:128) * log(2.0) / 256
    region = only(r.op for r in f.plan.recipes if r.op isa RK._LSRegion)
    total = only(r.op for r in region.fast.recipes if r.op isa RK._LSWeightedTotal)
    a = 2.0^-14
    @test !isfinite(total(stats, 1.0, bound.y, bound.w, a))
    grad, value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f), Enzyme.Active,
        Enzyme.Active(a), Enzyme.Active(1.0))
    W = sum(inv.(bound.w).^2)
    @test value ≈ sum(log, bound.w) + W * a^2 atol = 2.0^-40
    @test grad[1] ≈ 2W * a rtol = 2.0^-40
    @test grad[2] ≈ 256 - 2W * a^2 rtol = 2.0^-40
end

@kernel with_mean(a::Float64, b::Float64, s::Float64, y::V, x::V, w::V) = begin
    scales = w .* s
    mu = a .+ b .* x
    v = plate(y, scales, mu) do y, s, m
        5.764607523034235e17 - 0.5 * ((y - m) / s)^2
    end
    total::Float64 = sum(v)
    return total, mu
end

@testset "the total beside another result" begin
    bound = (; data(256)..., w = ones(256))
    f = prepare(with_mean; bound)
    @test length(only(r.op for r in f.plan.recipes if r.op isa RK._LSRegion).fast.want) == 2
    for s in (1.0, 2.0^-30)
        total, mu = f(1.0, 0.0, s)
        @test mu == ones(256)
        @test total == 256 * (2.0^59 - 0.5 * (1.0 / s)^2)
    end
end

# The same live values in two weighted totals, over data of their own.
@kernel two_totals(a::Float64, b::Float64, s::Float64, y::V, x::V, z::V, w::V) = begin
    mu = a .+ b .* x
    squares = plate(y, mu, s) do y, m, s
        ((y - m) / s)^2
    end
    first_total::Float64 = sum(squares)
    nu = a .+ b .* w
    differences = plate(z, nu, s) do z, m, s
        5.764607523034235e17 - 0.5 * ((z - m) / s)^2
    end
    second_total::Float64 = sum(differences)
    total::Float64 = first_total + second_total
end

@testset "two weighted totals, only the second refused" begin
    n = 256
    bound = (; data(n)..., z = zeros(n), w = Float64.(1:n))
    f = prepare(two_totals; bound, type_stability = :error)
    weighted(region) = [r.op for r in region.fast.recipes if r.op isa RK._LSWeightedTotal]
    # `_ls_region_program` tests the one total of a region for a refusal.
    totals = [weighted(r.op) for r in f.plan.recipes if r.op isa RK._LSRegion]
    @test length.(totals) == [1, 1]
    of(constant) = only(only(t) for t in totals if only(t).constant == constant)
    # Both fits hold the same numbers, so either serves both totals.
    stats = first(v for v in f.constants if v isa RK._LSWeightedStatistics)
    trial(constant, s) = of(constant)(stats, s, bound.y, bound.x, 1.0, 0.0)
    @test isfinite(trial(0.0, 1.0)) && isfinite(trial(2.0^59, 1.0))
    @test isfinite(trial(0.0, 2.0^-30)) && !isfinite(trial(2.0^59, 2.0^-30))
    rows = prepare(two_totals; bound, bound_statistics = false)
    for k in (f, prepare_nonallocating(f, 1.0, 0.0, 1.0), rows), s in (1.0, 2.0^-30)
        # Together each row gives 2^59 + z^2 / 2.
        check(k, n, 2.0^59, 0.5, 1.0, s)
    end
end

@kernel real_with_mean(a::Real, b::Float64, s::Float64, y::V, x::V, w::V) = begin
    scales = w .* s
    mu = a .+ b .* x
    v = plate(y, scales, mu) do y, s, m
        5.764607523034235e17 - 0.5 * ((y - m) / s)^2
    end
    total::Float64 = sum(v)
    return total, mu
end

# The call stays a call and its result is kept. Julia could otherwise leave out
# an allocation that only the result needs.
@noinline kept_call(f::F, args::Vararg{Any,N}) where {F,N} = f(args...)
function mean_bytes(f::F, a, s) where {F}
    kept_call(f, a, 0.0, s)
    @allocated Base.donotdelete(kept_call(f, a, 0.0, s))
end

@testset "returning the mean in both row arms without allocating" begin
    bound = (; data(256)..., w = ones(256))
    f = prepare(real_with_mean; bound)
    @test length(only(r.op for r in f.plan.recipes if r.op isa RK._LSRegion).fast.want) == 2
    for (a, s) in ((1.0, 1.0), (1, 1.0), (1.0, 2.0^-30))
        h = prepare_nonallocating(f, a, 0.0, s)
        for k in (f, h)
            total, mu = k(a, 0.0, s)
            @test mu == ones(256)
            @test total == 256 * (2.0^59 - 0.5 * (1.0 / s)^2)
        end
        @test mean_bytes(h, a, s) == 0
    end
end
end
