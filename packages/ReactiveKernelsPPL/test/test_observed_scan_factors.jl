module ObservedScanFactorTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions
import DifferentiationInterface as DI
import Enzyme

# Once every carried array of a `@scan` is observed data, each seed's and
# step's conditional density reads only data, parameters and values computed
# outside the scan. RKPPL states them as plates (rkppl-use §5), so
# `prepare_cell_factors` exposes one term per entry, each reading only what
# that entry reads, and a top-level series' entry cells read only their own
# steps (snag observed-scan-pl-df7dad18, decision 02yqgx5). S series of W
# weeks of H hours; one state per series and week, each hour reads its own
# week's state. Oracles are Distributions.jl recursions.

const S, W, H = 2, 3, 4
const N = W * H
const WEEK = repeat(1:W; inner = H)
const POS = [(g - 1) * W + k for g in 1:S for k in WEEK]
const ROWS = [collect(((g - 1) * N + 1):(g * N)) for g in 1:S]
const Y = [[0.4sin(0.9t + g) + 0.1t for t in 1:N] for g in 1:S]
const TIME = Float64.(repeat(1:N, S))

const LOCAL = @rkppl begin
    phi ~ Uniform(-1, 1)
    sigma ~ Exponential(1)
    w[1:nw] .~ Normal.(0, 1)
    mu = w[pos]
    @plate for g in eachindex(y)
        m = mu[rows[g]]
        @scan begin
            y[g][1] ~ Normal(m[1], sigma / sqrt(1 - phi^2))
            for t in 2:length(y[g])
                y[g][t] ~ Normal(m[t] + phi * (y[g][t - 1] - m[t - 1]), sigma)
            end
        end
    end
end

# BRM's `AR1Normal` submodel shape: a data bound, a per-step local, gaps.
@rkppl ar1_gaps(m, sigma, phi, time) = begin
    @scan begin
        y[1] ~ Normal(m[1], sigma / sqrt(1 - phi^2))
        for t in 2:length(time)
            k = time[t] - time[t - 1]
            y[t] ~ Normal(m[t] + phi^k * (y[t - 1] - m[t - 1]),
                sigma * sqrt((1 - phi^(2k)) / (1 - phi^2)))
        end
    end
    return y
end

const CALL = @rkppl begin
    phi ~ Uniform(-1, 1)
    sigma ~ Exponential(1)
    w[1:nw] .~ Normal.(0, 1)
    mu = w[pos]
    @plate for g in eachindex(y)
        y[g] ~ ar1_gaps(mu[rows[g]], sigma, phi, time[rows[g]])
    end
end

const TOP = @rkppl begin
    phi ~ Uniform(-1, 1)
    sigma ~ Exponential(1)
    w[1:nw] .~ Normal.(0, 1)
    mu = w[pos]
    @scan begin
        y[1] ~ Normal(mu[1], sigma / sqrt(1 - phi^2))
        for t in 2:T
            y[t] ~ Normal(mu[t] + phi * (y[t - 1] - mu[t - 1]), sigma)
        end
    end
end

function parameters(built, u)
    read(name) = (e = only(x for x in built.layout.entries if x.name === name);
        u[e.offset:(e.offset + e.size - 1)])
    (; phi = 2 / (1 + exp(-only(read(:phi)))) - 1, sigma = exp(only(read(:sigma))),
       w = read(:w))
end

# Entry t's conditional density (gaps of one time step).
entries(y, m, phi, sigma) = [logpdf(Normal(m[1], sigma / sqrt(1 - phi^2)), y[1]);
    [logpdf(Normal(m[t] + phi * (y[t - 1] - m[t - 1]), sigma), y[t]) for t in 2:length(y)]]

# Entry t of series g reads phi, sigma, its own week's state and, from the
# second entry on, the previous hour's week's state.
expected_reads(g, t) = Set(["phi", "sigma", "w.$((g - 1) * W + WEEK[t])",
    (t > 1 ? ["w.$((g - 1) * W + WEEK[t - 1])"] : String[])...])

footprint(fp, u, args...) = Base.invokelatest(fp, u, args...).unconstrained

@testset "an observed cell scan gives one factor term per entry ($label)" for (label, model, data) in
        (("cell-local mean", LOCAL, (; nw = S * W, pos = POS, rows = ROWS)),
         ("submodel call", CALL, (; nw = S * W, pos = POS, rows = ROWS, time = TIME)))
    bound = model(; data...) | (; y = Y)
    built = build_kernel(bound)
    names = string.(coordinate_names(built.layout))
    # No sequential loop is left: every entry is a plate element.
    inventory = [e.kind for e in recipe_inventory(built.spec)]
    @test :plate in inventory && !(:scan in inventory)
    f = prepare_cell_factors(built, bound, :y; locality = :error)
    @test cell_reductions(f) == (:_ppl_group_total,)
    term = prepare_cell_factor_query(f, 1)
    outer = prepare_cell_factor_query(f, :outer)
    cell = prepare_cell_query(built, bound, :y; locality = :error)
    tfp = ReactiveKernels.partition_footprint_kernel(term.kernel)
    ofp = ReactiveKernels.partition_footprint_kernel(outer.kernel)
    grad = prepare_cell_factor_ad(prepare_ad, f, 1, zeros(built.layout.total),
        collect(1:built.layout.total), DI.AutoEnzyme(; mode = Enzyme.Reverse))
    for u in ([0.1 + 0.03i for i in 1:built.layout.total],
              [0.2cos(i) - 0.1 for i in 1:built.layout.total])
        p = parameters(built, u)
        for g in 1:S
            @test reduction_rows(f, 1, g) == 1:N
            expected = entries(Y[g], p.w[POS][ROWS[g]], p.phi, p.sigma)
            values = [term(u, g, t) for t in 1:N]
            @test values ≈ expected rtol = 1e-12
            for t in 1:N
                @test Set(names[footprint(tfp, u, g, t)]) == expected_reads(g, t)
            end
            # The outer is the plain sum of the terms and reads no coordinate.
            @test isempty(footprint(ofp, u, [sum(values)], g))
            @test outer(u, [sum(values)], g) ≈ cell(u, g) rtol = 1e-12
            @test cell(u, g) ≈ sum(expected) rtol = 1e-12
            # Each term's gradient against central differences of its oracle.
            t = 5
            reads = footprint(tfp, u, g, t)
            value, gradient = ad_value_and_gradient(grad, u, u, collect(1:built.layout.total), g, t)
            @test value ≈ expected[t] rtol = 1e-12
            h = cbrt(eps(Float64))
            fd = map(1:built.layout.total) do i
                up, dn = copy(u), copy(u)
                up[i] += h
                dn[i] -= h
                pu, pd = parameters(built, up), parameters(built, dn)
                (entries(Y[g], pu.w[POS][ROWS[g]], pu.phi, pu.sigma)[t] -
                 entries(Y[g], pd.w[POS][ROWS[g]], pd.phi, pd.sigma)[t]) / 2h
            end
            @test gradient ≈ fd rtol = 1e-6 atol = 1e-8
            @test all(iszero, gradient[setdiff(1:built.layout.total, reads)])
        end
    end
end

# A scan bound read as the length of a gather, data (`length(time)` with
# `time = time[rows[g]]`) or parameter-dependent (`length(m)` with
# `m = mu[rows[g]]`), reads the gather's index: a term computes no whole
# gather of its series, so its cost does not grow with the series, and the
# parameter-dependent spelling keeps one term per entry (snag
# per-entry-scan-t-6139072c, todo 0cyznoy).
@rkppl ar1_length(m, sigma, phi) = begin
    @scan begin
        y[1] ~ Normal(m[1], sigma / sqrt(1 - phi^2))
        for t in 2:length(m)
            y[t] ~ Normal(m[t] + phi * (y[t - 1] - m[t - 1]), sigma)
        end
    end
    return y
end

const LENGTH = @rkppl begin
    phi ~ Uniform(-1, 1)
    sigma ~ Exponential(1)
    w[1:nw] .~ Normal.(0, 1)
    mu = w[pos]
    @plate for g in eachindex(y)
        y[g] ~ ar1_length(mu[rows[g]], sigma, phi)
    end
end

@testset "a scan bound read as a parameter-dependent length gives one term per entry" begin
    bound = LENGTH(; nw = S * W, pos = POS, rows = ROWS) | (; y = Y)
    built = build_kernel(bound)
    names = string.(coordinate_names(built.layout))
    f = prepare_cell_factors(built, bound, :y; locality = :error)
    @test cell_reductions(f) == (:_ppl_group_total,)
    term = prepare_cell_factor_query(f, 1)
    outer = prepare_cell_factor_query(f, :outer)
    cell = prepare_cell_query(built, bound, :y; locality = :error)
    tfp = ReactiveKernels.partition_footprint_kernel(term.kernel)
    ofp = ReactiveKernels.partition_footprint_kernel(outer.kernel)
    u = [0.1 + 0.03i for i in 1:built.layout.total]
    p = parameters(built, u)
    for g in 1:S
        @test reduction_rows(f, 1, g) == 1:N
        values = [term(u, g, t) for t in 1:N]
        @test values ≈ entries(Y[g], p.w[POS][ROWS[g]], p.phi, p.sigma) rtol = 1e-12
        for t in 1:N
            @test Set(names[footprint(tfp, u, g, t)]) == expected_reads(g, t)
        end
        @test isempty(footprint(ofp, u, [sum(values)], g))
        @test outer(u, [sum(values)], g) ≈ cell(u, g) rtol = 1e-12
    end
    # The stated bound is still checked against the observed series.
    short = LENGTH(; nw = S * W, pos = POS, rows = ROWS) | (; y = [Y[1], Y[2][1:end-1]])
    @test_throws DimensionMismatch begin
        b = build_kernel(short)
        q = prepare_cell_factor_query(prepare_cell_factors(b, short, :y; locality = :error), 1)
        q([0.1 + 0.03i for i in 1:b.layout.total], 2, 1)
    end
end

@testset "a term's cost does not grow with its series ($label)" for (label, model) in
        (("data bound length(time)", CALL), ("parameter bound length(m)", LENGTH))
    # The same entry of a series of N and of 4N hours: equal bytes per call.
    bytes = map((W, 4W)) do weeks
        n = weeks * H
        pos = [(g - 1) * weeks + k for g in 1:S for k in repeat(1:weeks; inner = H)]
        rows = [collect(((g - 1) * n + 1):(g * n)) for g in 1:S]
        y = [[0.4sin(0.9t + g) + 0.1t for t in 1:n] for g in 1:S]
        data = (; nw = S * weeks, pos, rows)
        model === CALL && (data = (; data..., time = Float64.(repeat(1:n, S))))
        bound = model(; data...) | (; y)
        built = build_kernel(bound)
        term = prepare_cell_factor_query(prepare_cell_factors(built, bound, :y; locality = :error), 1)
        u = [0.1 + 0.003i for i in 1:built.layout.total]
        call() = term(u, 2, H + 1)
        call(); call()
        @allocated call()
    end
    @test bytes[1] == bytes[2]
end

@testset "a top-level observed series' entries read their own steps" begin
    y = Y[1]
    bound = TOP(; nw = W, pos = WEEK) | (; y)
    built = build_kernel(bound)
    names = string.(coordinate_names(built.layout))
    cell = prepare_cell_query(built, bound, :y; locality = :error)
    fp = ReactiveKernels.partition_footprint_kernel(cell.kernel)
    u = [0.1 + 0.03i for i in 1:built.layout.total]
    p = parameters(built, u)
    expected = entries(y, p.w[WEEK], p.phi, p.sigma)
    for t in 1:N
        @test cell(u, t) ≈ expected[t] rtol = 1e-12
        @test Set(names[footprint(fp, u, t)]) == expected_reads(1, t)
    end
end

# A row of `vcat(a, b)` is a row of one operand: the reduction's labels are
# each operand's, in order, and there is one term per entry of every operand.
# Before, the labels were the first operand's alone, so the terms missed `b`'s
# entries and the outer's total was short of them.
const CONCAT = @rkppl begin
    z[1:n] .~ Normal.(0, 1)
    @plate for i in eachindex(y)
        y[i] ~ Normal(sum(vcat(exp.(z[a[i]]), z[b[i]] .^ 2)), 1)
    end
end

@testset "a sum over a vcat has one term per entry of each operand" begin
    a, b = [[1, 3], [2]], [[2, 2, 4], [1, 4]]
    y = [0.3, -0.2]
    bound = CONCAT(; n = 4, a, b) | (; y)
    built = build_kernel(bound)
    f = prepare_cell_factors(built, bound, :y; locality = :error)
    @test length(cell_reductions(f)) == 1
    term = prepare_cell_factor_query(f, 1)
    outer = prepare_cell_factor_query(f, :outer)
    tfp = ReactiveKernels.partition_footprint_kernel(term.kernel)
    u = [0.1, -0.4, 0.25, 0.7]
    for i in eachindex(y)
        @test reduction_rows(f, 1, i) == vcat(a[i], b[i])
        expected = vcat(exp.(u[a[i]]), u[b[i]] .^ 2)
        values = [term(u, i, t) for t in eachindex(expected)]
        @test values ≈ expected rtol = 1e-12
        @test [footprint(tfp, u, i, t) for t in eachindex(expected)] == [[j] for j in vcat(a[i], b[i])]
        @test outer(u, [sum(values)], i) ≈ logpdf(Normal(sum(expected), 1), y[i]) rtol = 1e-12
    end
end

# BRM's `cdar` state frame: one state per series and week, a matrix parameter
# read through `vec(eta)[index]`, then gathered to the hours. RKPPL declares
# `eta` as a reshape of its packed block; a cell read `vec` of it by whole rows,
# so every term read all W weeks of its series (snag observed-scan-en-20041955).
@rkppl state_frame(group, step, P, K) = begin
    scale ~ Exponential(1)
    eta[1:P, 1:K] .~ Normal.(0, 1)
    index = group .+ P .* (step .- 1)
    return scale .* vec(eta)[index]
end

const STATES = @rkppl begin
    phi ~ Uniform(-1, 1)
    sigma ~ Exponential(1)
    state ~ state_frame(group, step, np, nk)
    mu = state[pos]
    @plate for g in eachindex(y)
        y[g] ~ ar1_gaps(mu[rows[g]], sigma, phi, time[rows[g]])
    end
end

@testset "a state read through vec(eta)[index] gives each term its own weeks" begin
    data = (; group = repeat(1:S; inner = W), step = repeat(1:W; outer = S), np = S, nk = W,
            pos = POS, rows = ROWS, time = TIME)
    bound = STATES(; data...) | (; y = Y)
    built = build_kernel(bound)
    names = string.(coordinate_names(built.layout))
    total = built.layout.total
    point = prepare_query(built, bound, :pointwise)
    f = prepare_cell_factors(built, bound, :y; locality = :error)
    @test cell_reductions(f) == (:_ppl_group_total,)
    term = prepare_cell_factor_query(f, 1)
    tfp = ReactiveKernels.partition_footprint_kernel(term.kernel)
    eta = Symbol("state.eta")
    u = [0.1 + 0.03i for i in 1:total]
    # BRM's form: the states partitioned per series, local footprints.
    local_factors = prepare_cell_factors(built, bound, :y; locality = :error,
        partitioned = (eta => collect(1:S),), u0 = u)
    lfp = ReactiveKernels.partition_footprint_kernel(
        prepare_cell_factor_query(local_factors, 1); shared = false)
    weeks(g, t) = Set(["state.eta.$g.$(WEEK[t])", (t > 1 ? ["state.eta.$g.$(WEEK[t - 1])"] : String[])...])
    for g in 1:S
        expected = point(u).y[g]
        @test [term(u, g, t) for t in 1:N] ≈ expected rtol = 1e-12
        for t in 1:N
            @test Set(names[footprint(tfp, u, g, t)]) ==
                union(Set(["phi", "sigma", "state.scale"]), weeks(g, t))
            @test with_cell_batch(local_factors, u) do batch
                Set(names[lfp(batch, g, t).unconstrained])
            end == weeks(g, t)
        end
    end
    # A term crossing a week reads two states; its gradient against central
    # differences of the plain model's density.
    grad = prepare_cell_factor_ad(prepare_ad, f, 1, zeros(total), collect(1:total),
        DI.AutoEnzyme(; mode = Enzyme.Reverse))
    g, t = 2, H + 1
    value, gradient = ad_value_and_gradient(grad, u, u, collect(1:total), g, t)
    @test value ≈ point(u).y[g][t] rtol = 1e-12
    h = cbrt(eps(Float64))
    fd = map(1:total) do i
        up, dn = copy(u), copy(u)
        up[i] += h
        dn[i] -= h
        (point(up).y[g][t] - point(dn).y[g][t]) / 2h
    end
    @test gradient ≈ fd rtol = 1e-6 atol = 1e-8
    @test all(iszero, gradient[setdiff(1:total, footprint(tfp, u, g, t))])
end

end # module
