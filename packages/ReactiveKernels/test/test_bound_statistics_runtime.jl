# Runtime sizes and numerical values must not choose a compiled program type.
# Primary authority: ODLPlaus:precompile decision 0ikeidi; regression 1sq8f1k.
module BoundStatisticsRuntimeTests
using ReactiveKernels, Enzyme, DifferentiationInterface, MutatingFunctions, Test, LinearAlgebra
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
include(joinpath(@__DIR__, "fixtures", "enzyme_new_lengths.jl"))
const RK = ReactiveKernels
const backend = AutoEnzyme(; mode = Enzyme.Reverse)

_structure(x) = (1, 0, 0)
_structure(x::RK._PlateProgram) = _structure(x.ast)
_structure(x::RK._PlateCall) = _structure(RK._program_expression(x.program))
function _structure(x::Expr)
    parts = map(_structure, x.args)
    (1 + sum(first, parts; init = 0),
     (x.head in (:for, :while)) + sum(p -> p[2], parts; init = 0),
     (x.head === :if) + sum(last, parts; init = 0))
end

@kernel dense(X::Matrix{Float64}, y::Vector{Float64}, beta::Vector{Float64}, sigma::Float64) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
@testset "bound statistics use runtime eligibility" begin
    @testset "core dense" begin
        cache = PreparationCache()
        kernels = []
        structures = []
        beta = [0.1, -0.2]
        for (n, deficient) in ((2, false), (20, false), (0, false), (200, false),
                               (20, true), (200, true))
            X = hcat(ones(n), collect(1.0:n) ./ max(n, 1))
            deficient && (X[:, 2] .= X[:, 1])
            y = fill(0.4, n)
            original = deepcopy((X, y))
            k = prepare!(cache, dense; bound = (; X, y))
            push!(kernels, k)
            push!(structures, _structure(k.ast))
            literal = prepare(dense; bound = (; X, y), bound_statistics = false)
            value = k(beta, 0.7)
            @test value ≈ literal(beta, 0.7)
            dbeta = zeros(2)
            result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(k), Enzyme.Active,
                Enzyme.Duplicated(copy(beta), dbeta), Enzyme.Active(0.7))
            residual = y - X * beta
            @test result[2] ≈ value
            @test dbeta ≈ X' * residual / 0.7^2
            @test result[1][2] ≈ sum(abs2, residual) / 0.7^3 - n / 0.7
            statistics = filter(x -> x isa RK._LSStatistics, k.constants)
            @test length(statistics) == 1
            @test only(statistics).usable == (n >= 4 && !deficient)
            @test (X, y) == original
        end
        @test allequal(typeof.(kernels))
        @test allequal(structures)
    end
end

@testset "exact null-space cancellation survives ordinary reverse and reuse" begin
    X, y = ones(400, 2), ones(400)
    beta = [1e14, 1.0 - 1e14]
    native = prepare(dense; bound = (; X, y))
    @test !only(filter(x -> x isa RK._LSStatistics, native.constants)).usable
    literal = prepare(dense; bound = (; X, y), bound_statistics = false)
    @test sum(abs2, y - X * beta) == 0.0
    for k in (native, prepare_nonallocating(native, beta, 0.7))
        dbeta = zeros(2)
        result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(k), Enzyme.Active,
            Enzyme.Duplicated(copy(beta), dbeta), Enzyme.Active(0.7))
        # Every residual is exactly zero, so the value is the sum of 400 equal
        # row terms. The rows are summed under `@simd`, which lets each
        # compilation choose the order: under `--check-bounds=yes`, Enzyme's
        # primal of the least-squares row arm's plate, a call of its own
        # (`_ls_arm_block`), adds them in sequence and lands 18 ulps from the
        # literal's vectorized sum. That is within the n * eps bound of a
        # sequential sum of n terms. The refused statistics cannot cancel at
        # this scale (beta is about 1e14) and would miss far beyond that bound.
        @test isapprox(result[2], literal(beta, 0.7); rtol = length(y) * eps())
        @test dbeta == zeros(2)
        @test result[1][2] ≈ -length(y) / 0.7
    end
end

@kernel two_dense(X::Matrix{Float64}, y::Vector{Float64}, W::Matrix{Float64},
                  z::Vector{Float64}, beta::Vector{Float64}, sigma::Float64) = begin
    m1 = X * beta
    p1 = plate(y, m1) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    t1::Float64 = sum(p1)
    m2 = W * beta
    p2 = plate(z, m2) do zi, mi
        normal(mi, sigma).logpdf(zi)
    end
    t2::Float64 = sum(p2)
    total::Float64 = t1 + t2
    return total
end
@testset "independent statistics regions" begin
    cache = PreparationCache()
    kernels = []
    beta = [0.2, 0.3]
    for (n, m) in ((2, 20), (20, 2), (20, 20), (2, 2), (0, 20))
        X = hcat(ones(n), fill(0.2, n))
        W = hcat(ones(m), fill(0.3, m))
        y, z = fill(0.4, n), fill(0.5, m)
        k = prepare!(cache, two_dense; bound = (; X, y, W, z))
        push!(kernels, k)
        literal = prepare(two_dense; bound = (; X, y, W, z), bound_statistics = false)
        @test k(beta, 0.7) ≈ literal(beta, 0.7)
        dbeta = zeros(2)
        result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(k), Enzyme.Active,
            Enzyme.Duplicated(copy(beta), dbeta), Enzyme.Active(0.7))
        @test dbeta ≈ (X' * (y - X * beta) + W' * (z - W * beta)) / 0.7^2
    end
    @test allequal(typeof.(kernels))
end

@kernel typed_location(X::Matrix{Float64}, y::Vector{Float64}, beta::Vector{Float64}) = begin
    mu::Vector{Float32} = X * beta
    lp = plate(y, mu) do yi, mi
        # Keep the producer's Float32 rounding, then meet the owned kernel's
        # explicitly authored Float64 location port.
        normal(Float64(mi), 0.7).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

@testset "a declared conversion is not affine producer arithmetic" begin
    beta = [0.123456789, -0.345678912]
    for n in (2, 20)
        X = hcat(ones(n), collect(1.0:n) ./ n)
        y = fill(0.4, n)
        k = prepare(typed_location; bound = (; X, y))
        literal = prepare(typed_location; bound = (; X, y), bound_statistics = false)
        residual = y .- Float32.(X * beta)
        reference = sum(-abs2(r) / (2 * 0.7^2) - log(0.7) - log(2pi)/2 for r in residual)
        @test k(beta) ≈ reference rtol = 1e-14
        @test k(beta) == literal(beta)
    end
end

const check_calls = Ref(0)
function checked_location(mu)
    check_calls[] += 1
    length(mu) <= 20 || throw(DimensionMismatch("too many location rows"))
    nothing
end
@kernel checked_dense(X::Matrix{Float64}, y::Vector{Float64}, beta::Vector{Float64}) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        normal(mi, 0.7).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
RK.input_check!(checked_dense, :beta, checked_location, :mu)
@testset "checks inside a candidate region retain their ordering and count" begin
    for n in (2, 20, 21), statistics in (false, true)
        X = hcat(ones(n), fill(0.3, n))
        y = fill(0.4, n)
        native = prepare(checked_dense; bound = (; X, y), bound_statistics = statistics)
        kernels = n > 20 ? (native,) :
            (native, prepare_nonallocating(native, [0.1, 0.2]))
        for k in kernels
            check_calls[] = 0
            if n > 20
                @test_throws "too many location rows" k([0.1, 0.2])
            else
                @test isfinite(k([0.1, 0.2]))
            end
            @test check_calls[] == 1
            # The matrix product must fail before this check can see its result.
            @test_throws DimensionMismatch k([0.1, 0.2, 0.3])
            @test check_calls[] == 1
        end
    end
end

@kernel entry_checked_dense(X::Matrix{Float64}, y::Vector{Float64}, beta::Vector{Float64}) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        normal(mi, 0.7).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
function checked_point(beta)
    check_calls[] += 1
    length(beta) == 2 || throw(DimensionMismatch("expected two coefficients"))
    nothing
end
RK.input_check!(entry_checked_dense, :beta, checked_point, :beta)
@testset "entry checks run once across retained statistics arms" begin
    for n in (2, 20), statistics in (false, true)
        X = hcat(ones(n), fill(0.3, n))
        y = fill(0.4, n)
        native = prepare(entry_checked_dense; bound = (; X, y), bound_statistics = statistics)
        if statistics
            @test count(r -> r.op isa RK._LSRegion, native.plan.recipes) == 1
        end
        reused = prepare_nonallocating(native, [0.1, 0.2])
        for k in (native, reused)
            check_calls[] = 0
            @test isfinite(k([0.1, 0.2]))
            @test check_calls[] == 1
            @test_throws "expected two coefficients" k([0.1, 0.2, 0.3])
            @test check_calls[] == 2
        end
    end
end

# The first region starts before z is produced, and the second starts before
# the first is summed. The merged region must expose z's storage to reuse.
@kernel overlapping(X::Matrix{Float64}, y::Vector{Float64}, W::Matrix{Float64},
                    w::Vector{Float64}, beta::Vector{Float64}) = begin
    m1 = X * beta
    z = plate(beta) do b
        exp(b)
    end
    m2 = W * z
    p1 = plate(y, m1) do yi, mi
        normal(mi, 0.7).logpdf(yi)
    end
    p2 = plate(w, m2) do wi, mi
        normal(mi, 0.7).logpdf(wi)
    end
    t1::Float64 = sum(p1)
    t2::Float64 = sum(p2)
    total::Float64 = t1 + t2
    return total
end
function ad_bytes(prepared, beta)
    g = similar(beta)
    for _ in 1:4
        ad_value_and_gradient!(prepared, g, beta)
    end
    @allocated ad_value_and_gradient!(prepared, g, beta)
end
include("type_stability_audit.jl")
using .TypeStabilityAudit: findings, ad_call_findings

@testset "overlapping regions preserve storage and concrete programs" begin
    beta = [0.1, -0.2]
    kernels = []
    gradient_types = []
    structures = []
    for (n, m) in ((2, 20), (20, 2), (20, 20), (0, 20))
        X = hcat(ones(n), fill(0.2, n))
        W = hcat(ones(m), fill(0.3, m))
        y, w = fill(0.4, n), fill(0.5, m)
        bound = (; X, y, W, w)
        native = prepare(overlapping; bound)
        push!(kernels, native)
        push!(structures, _structure(native.ast))
        regions = [r.op for r in native.plan.recipes if r.op isa RK._LSRegion]
        @test length(regions) == 1
        @test length(only(regions).statistics) == 2
        @test any(r -> r.op isa RK._AuthoredPlateOp &&
                       any(v -> v.name === :z, r.outputs), only(regions).fast.recipes)
        @test RK._nonallocating_plan_supported(native.plan)
        @test isempty(findings(native, (typeof(beta),)))
        literal = prepare(overlapping; bound, bound_statistics = false)
        @test native(beta) ≈ literal(beta)
        ads = map((literal, native)) do k
            reused = prepare_nonallocating(k, beta)
            @test reused(beta) ≈ literal(beta)
            @test isempty(findings(reused, (typeof(beta),)))
            ad = prepare_ad(reused, backend, beta; active = :beta)
            @test isempty(ad_call_findings(ad, beta))
            g = similar(beta)
            value, _ = ad_value_and_gradient!(ad, g, beta)
            z = exp.(beta)
            expected = (X' * (y - X * beta) + z .* (W' * (w - W * z))) / 0.7^2
            @test value ≈ literal(beta)
            @test g ≈ expected
            ad
        end
        push!(gradient_types, typeof.(ads))
        @test ad_bytes(ads[2], beta) <= ad_bytes(ads[1], beta)
    end
    @test allequal(typeof.(kernels))
    @test allequal(first.(gradient_types))
    @test allequal(last.(gradient_types))
    @test allequal(structures)
end

@kernel conditional_storage(x::Vector{Float64}, weights::Vector{Float64}, valid::Bool) = begin
    total::Float64 = if valid
        sum(weights .* log.(x))
    else
        sum(abs2, x)
    end
    return total
end
@testset "unseeded array destinations preserve lazy ordinary reverse" begin
    prepared = map((false, true)) do valid
        x = fill(valid ? 0.5 : -0.5, 3)
        weights = [1.0, 2.0, 3.0]
        k = prepare_nonallocating(prepare(conditional_storage), x, weights, valid)
        prepare_ad(k, backend, x, weights, valid; active = :x)
    end
    @test allequal(typeof.(prepared))
    for (seeded, ad) in zip((false, true), prepared), n in (0, 3, 7), valid in (false, true)
        x = fill(valid ? 0.5 : -0.5, n)
        weights = collect(1.0:n)
        original = deepcopy((x, weights))
        g = similar(x)
        # Only the log arm uses this buffer. Call four switches arms
        # at length three. Call eight needs an empty result but still
        # has the three entries from preparation.
        stored = seeded ? 3 : 0
        if NEW_ARRAY_REFUSED && valid && n != stored
            err = check_new_array_refusal(() -> ad_value_and_gradient!(ad, g, x, weights, valid),
                                          (stored,), (n,))
            if n in (0, 3) && err isa RK.NewArrayGradientError
                println("conditional_storage, seeded=$seeded, length=$n, ", sprint(showerror, err))
            end
        else
            value, _ = ad_value_and_gradient!(ad, g, x, weights, valid)
            @test value ≈ (valid ? sum(weights .* log.(x)) : sum(abs2, x))
            @test g ≈ (valid ? weights ./ x : 2 .* x)
        end
        @test (x, weights) == original
    end
end

# These are independent first calls. The preceding test also exercises a
# sequence in which an earlier call can affect the stored arrays.
@testset "first call of the log arm, seeded=$seeded, length=$n" for (seeded, n) in
        ((false, 3), (false, 7), (true, 0), (true, 7))
    from = (fill(seeded ? 0.5 : -0.5, 3), [1.0, 2.0, 3.0], seeded)
    k = prepare_nonallocating(prepare(conditional_storage), from...)
    ad = prepare_ad(k, backend, from...; active = :x)
    x, w = fill(0.5, n), collect(1.0:n)
    g = fill(NaN, n)
    if NEW_ARRAY_REFUSED
        check_new_array_refusal(() -> ad_value_and_gradient!(ad, g, x, w, true),
                                (seeded ? 3 : 0,), (n,))
        ad = prepare_ad(k, backend, x, w, true; active = :x)
    end
    if NEW_ARRAY_REFUSED || NEW_ARRAY_REPAIRED
        value, = ad_value_and_gradient!(ad, g, x, w, true)
        @test value ≈ sum(w .* log.(x))
        @test g ≈ w ./ x
        # Preparing the successful reverse control above fills the log
        # buffer in k. Start forward mode from its own original preparation.
        fresh = prepare_nonallocating(prepare(conditional_storage), from...)
        check_new_array_pushforward(fresh, :x, from, (x, w, true), (sum(w .* log.(x)), w ./ x),
                                    (seeded ? 3 : 0,), (n,))
    end
end

# A table written row by row has equal rows, which a binding joins for the sums
# that need them. A sum with a stored fit reads no row: it is found first.
const TABLES = (
    dotted = quote
        X = sin.(x .* transpose(v))
    end,
    entries = quote
        X = [sin(e * f) for e in x, f in v]
    end,
    stacked = quote
        rows = plate(1:length(x)) do i
            values = plate(1:length(v)) do j
                return sin(x[i] * v[j])
            end
            return values
        end
        X = isempty(rows) ? zeros(0, length(v)) : stack(rows; dims = 1)
    end)
const TABLE_SUMS = (
    shared = quote
        mu = X * beta
        total::Float64 = sum(plate(y, mu) do yi, mi
            normal(mi, sigma).logpdf(yi)
        end)
    end,
    scaled = quote
        mu = X * beta
        scales = sigma .* w
        total::Float64 = sum(plate(y, mu, scales) do yi, mi, si
            normal(mi, si).logpdf(yi)
        end)
    end,
    # The rows are there in every call: as a result, and for another sum.
    wanted = quote
        mu = X * beta
        total::Float64 = sum(plate(y, mu) do yi, mi
            normal(mi, sigma).logpdf(yi)
        end)
        return (total, mu)
    end,
    twice = quote
        mu = X * beta
        first_total::Float64 = sum(plate(y, mu) do yi, mi
            normal(mi, sigma).logpdf(yi)
        end)
        second_total::Float64 = sum(plate(w, mu) do wi, mi
            wi * mi - exp(sigma * mi)
        end)
        total::Float64 = first_total + second_total
    end,
    counts = quote
        mu = X * beta
        total::Float64 = sum(plate(w, mu) do wi, mi
            wi * mi - exp(sigma * mi)
        end)
    end)
const TABLE_KERNELS = Dict{Tuple{Symbol,Symbol},Any}()
for (form, table) in pairs(TABLES), (law, body) in pairs(TABLE_SUMS)
    name = Symbol(:table_, form, :_, law)
    @eval @kernel $name(x::Vector{Float64}, v::Vector{Float64}, y::Vector{Float64},
                        w::Vector{Float64}, beta::Vector{Float64}, sigma::Float64) = begin
        $(table.args...)
        $(body.args...)
    end
    TABLE_KERNELS[(form, law)] = @eval $name
end
# `distinct` different rows, each `repeats` times. Sines of whole multiples over
# one period make columns that differ well, as long as there are enough rows.
function table_data(distinct, repeats; columns = 4)
    x = repeat([2pi * mod(0.618 * i, 1) for i in 1:distinct], repeats)
    n = length(x)
    (; x, v = collect(1.0:columns), y = [cos(0.37i) for i in 1:n], w = [1.0 + i % 3 for i in 1:n])
end
table_fits(k) = [c isa RK._LSWeightedStatistics ? c.fit : c for c in k.constants
                 if c isa Union{RK._LSStatistics,RK._LSWeightedStatistics}]
table_rows(k) = sort!([size(c, 1) for c in k.constants if c isa Matrix])
same_fit(a, b) = all(f -> isequal(getfield(a, f), getfield(b, f)), fieldnames(typeof(a)))
function table_gradient(k, beta, sigma)
    g = similar(beta)
    value = ad_value_and_gradient!(prepare_ad(k, backend, beta, sigma; active = :beta), g, beta, sigma)
    first(value), g
end
table_bytes(k, beta, sigma) = (k(beta, sigma); k(beta, sigma); @allocated k(beta, sigma))
table_code(k) = replace(string(code_expr(k)), r"#\d+" => "#")

@testset "a table written row by row keeps the stored fit: $form, $law" for
        form in (:entries, :stacked), law in (:shared, :scaled)
    beta, sigma = [0.3, -0.2, 0.1, 0.4], 0.8
    cache = PreparationCache()
    programs = map(((60, 1), (6, 10), (30, 4))) do (distinct, repeats)
        bound = table_data(distinct, repeats)
        k = prepare!(cache, TABLE_KERNELS[(form, law)]; bound)
        dotted = prepare(TABLE_KERNELS[(:dotted, law)]; bound)
        @test same_fit(only(table_fits(k)), only(table_fits(dotted))) && only(table_fits(k)).usable
        @test k(beta, sigma) === dotted(beta, sigma)
        @test table_gradient(k, beta, sigma) == table_gradient(dotted, beta, sigma)
        @test table_bytes(k, beta, sigma) == 0
        @test isempty(findings(k, typeof((beta, sigma))))
        # The arm with the fit computes neither the rows nor the product of the joined ones.
        region = only(r.op for r in k.plan.recipes if r.op isa RK._LSRegion)
        joined(q) = any(r -> any(v -> v.name === :X_compact, r.inputs), q.recipes)
        @test !joined(region.fast) && joined(region.literal)
        reused = prepare_nonallocating(k, beta, sigma)
        @test count(r -> r.op isa RK._LSRegion, reused.plan.recipes) == 1
        @test reused(beta, sigma) === k(beta, sigma) && table_bytes(reused, beta, sigma) == 0
        k.f
    end
    @test allequal(programs)
end

@testset "without a usable fit the joined rows answer: $form, $law" for
        form in (:entries, :stacked), law in (:shared, :scaled)
    beta, sigma = [0.3, -0.2, 0.1, 0.4], 0.8
    # Fewer different rows than columns, and a scale that the fit's sum refuses.
    for ((distinct, repeats), scale) in (((3, 20), sigma), ((6, 10), 1e-170))
        bound = table_data(distinct, repeats)
        k = prepare(TABLE_KERNELS[(form, law)]; bound)
        rows = prepare(TABLE_KERNELS[(form, law)]; bound, bound_statistics = false)
        @test distinct in table_rows(k) && table_rows(rows) == [distinct]
        # The fit's row arm is compiled as a call of its own (`_ls_arm_block`), and the
        # rows are added under `@simd`: the two sums agree to rounding, not in every
        # bit. On Julia 1.10 with 60 rows they were up to 2.1 eps of the sum of the
        # terms' absolute values apart, with the same joined rows in both programs.
        near(a, b) = isapprox(a, b; rtol = length(bound.y) * eps())
        @test near(k(beta, scale), rows(beta, scale))
        (value, slopes), (row_value, row_slopes) = table_gradient(k, beta, scale), table_gradient(rows, beta, scale)
        @test near(value, row_value)
        @test isequal(slopes, row_slopes)
        reused = prepare_nonallocating(k, beta, scale)
        @test near(reused(beta, scale), rows(beta, scale))
        # A binding that drops the fit of a scaled sum keeps no full table for it.
        law === :scaled && distinct == 3 && @test table_rows(k) == [distinct]
    end
end

@testset "rows that every call needs are joined as without a fit: $form, $law" for
        form in (:entries, :stacked), law in (:wanted, :twice, :counts)
    bound = table_data(6, 10)
    k = prepare(TABLE_KERNELS[(form, law)]; bound)
    rows = prepare(TABLE_KERNELS[(form, law)]; bound, bound_statistics = false)
    @test isempty(table_fits(k)) && table_rows(k) == [6]
    @test table_code(k) == table_code(rows)
    @test k([0.3, -0.2, 0.1, 0.4], 0.8) == rows([0.3, -0.2, 0.1, 0.4], 0.8)
end

# A part of a branch is computed at the binding. Where it throws there, the binding
# is made a second time and leaves it in its branch.
@kernel table_second_attempt(x::Vector{Float64}, v::Vector{Float64}, y::Vector{Float64}, c::Vector{Float64},
                             beta::Vector{Float64}, sigma::Float64, checked::Bool) = begin
    extra::Float64 = checked ? sum(log.(c)) : 0.0
    X = [sin(e * f) for e in x, f in v]
    mu = X * beta
    total::Float64 = extra + sum(plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end)
end
@testset "a binding made a second time keeps the fit and the joined rows, cached=$cached" for cached in (false, true)
    beta, sigma = [0.3, -0.2, 0.1, 0.4], 0.8
    (; x, v, y) = table_data(6, 10)
    function made(c)
        bound = (; x, v, y, c)
        cached ? prepare!(PreparationCache(), table_second_attempt; bound) : prepare(table_second_attempt; bound)
    end
    first_time, second_time = made([1.0, 2.0]), made([1.0, -2.0])
    for k in (first_time, second_time)
        @test only(table_fits(k)).usable && 6 in table_rows(k)
        @test k(beta, sigma, false) === first_time(beta, sigma, false)
    end
    @test first_time(beta, sigma, true) ≈ first_time(beta, sigma, false) + log(2.0)
    @test_throws DomainError second_time(beta, sigma, true)
end

# An index of a row that does not exist: an error where the table is read, and none
# where a call does not reach it.
@kernel table_of_rows(Z::Matrix{Float64}, idx::Vector{Int}, beta::Vector{Float64}) = begin
    X = [sin(Z[i, j]) for i in idx, j in axes(Z, 2)]
    mu = X * beta
    total::Float64 = sum(mu)
end
@kernel table_in_branch(Z::Matrix{Float64}, idx::Vector{Int}, beta::Vector{Float64}, reached::Bool) = begin
    mu::Vector{Float64} = begin
        if reached
            X = [sin(Z[i, j]) for i in idx, j in axes(Z, 2)]
            X * beta
        else
            zeros(length(idx))
        end
    end
    total::Float64 = sum(mu)
end
@testset "a row that does not exist" begin
    Z, beta = [1.0i + j for i in 1:4, j in 1:3], [1.0, 2.0, 3.0]
    @test table_rows(prepare(table_of_rows; bound = (; Z, idx = [1, 2, 1, 2, 1, 2]))) == [2]
    @test_throws BoundsError prepare(table_of_rows; bound = (; Z, idx = [1, 2, 1, 2, 1, 9]))
    k = prepare(table_in_branch; bound = (; Z, idx = [1, 2, 1, 2, 1, 9]))
    @test k(beta, false) == 0.0
    @test_throws BoundsError k(beta, true)
end

end
