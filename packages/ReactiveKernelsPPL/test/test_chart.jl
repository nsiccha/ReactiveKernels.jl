# The in-graph partial-centering chart (todo `1ysve2w`), natively: RKPPL's
# charted program (`_chart_program` and `_chart_query`, the internal interface behind
# `jax_source(built, plan; cells)`) against an independent oracle written from
# public queries (chart_oracle.jl): the model's `:sampler` at the mapped model
# point plus the chart term, endpoints from `prepare_query`, nested cells
# mapped level by level. WarmupHMC's `adaptive_centering_problem` checks the
# same oracle in centering/runtests.jl.
module ChartTests

using Test, ReactiveKernels, ReactiveKernelsPPL
include("chart_oracle.jl")

# Scalar and latent-shaped endpoints, and two cells sharing a log-scale.
const SIMPLE = @rkppl begin
    mu ~ Normal(0, mu_sd)
    sigma ~ Exponential(sigma_scale)
    z[1:N] .~ Normal.(0, 1)
    w ~ Normal(0, 1.5)
    z_location = mu .+ offsets
    log_scale = log(sigma)
    w_location = mu
    total = z_location .+ sigma .* z .+ w
    y .~ Normal.(total, se)
end

function simple_setup(n = 4; built = nothing)
    plan = SIMPLE(; N = n, offsets = collect(range(-0.3, 0.4; length = n)),
        mu_sd = 2.0, sigma_scale = 1.2, se = 0.7) | (; y = collect(range(-0.2, 0.5; length = n)))
    built = built === nothing ? build_kernel(plan) : built
    (; built, plan, layout = assign_layout(plan))
end

# A nested two-level hierarchy: the unit level's location reads the group
# level's latent. The unit level is declared first, so packed order is the
# reverse of the level order.
const NESTED = @rkppl begin
    mu ~ Normal(0, mu_sd)
    tau_g ~ Exponential(tau_g_scale)
    tau_u ~ Exponential(tau_u_scale)
    z_u[1:U] .~ Normal.(0, 1)
    z_g[1:G] .~ Normal.(0, 1)
    unit_location = mu .+ tau_g .* z_g[group]
    log_tau_g = log(tau_g)
    log_tau_u = log(tau_u)
    unit_mean = sum(z_u) / U
    theta = unit_location .+ tau_u .* z_u
    y .~ Normal.(theta, sigma)
end

function nested_setup(G = 3, per = 2)
    group = repeat(1:G; inner = per)
    U = length(group)
    plan = NESTED(; G, U, group, mu_sd = 2.0, tau_g_scale = 1.0, tau_u_scale = 0.5,
        sigma = 0.3) | (; y = collect(range(-0.5, 0.7; length = U)))
    (; built = build_kernel(plan), plan, layout = assign_layout(plan))
end

nested_cells(tg, tu) = (
    z_g = (location = :mu, log_scale = :log_tau_g, target = tg),
    z_u = (location = :unit_location, log_scale = :log_tau_u, target = tu))

# A matrix-shaped latent with matrix-shaped endpoints, its log-scale reading a latent.
const MATRIX = @rkppl begin
    mu ~ Normal(0, mu_sd)
    log_s ~ Normal(0, 0.5)
    z[1:M, 1:N] .~ Normal.(0, 1)
    location = mu .+ offsets
    log_scale = log_s .+ log.(scales)
    total = location .+ exp.(log_scale) .* z
    y .~ Normal.(total, se)
end

function matrix_setup()
    plan = MATRIX(; M = 2, N = 3, offsets = [0.1 0.3 0.5; 0.2 0.4 0.6],
        scales = [0.7 1.1 1.5; 0.9 1.3 1.7], mu_sd = 2.0, se = 0.8) |
        (; y = [0.3 -0.1 0.2; 0.0 0.4 -0.3])
    (; built = build_kernel(plan), plan, layout = assign_layout(plan))
end

with_target(cells, t) = map(cell -> merge(cell, (; target = t)), cells)
chart_of(cells, c) = NamedTuple{keys(cells)}(ntuple(_ -> Float64(c), length(cells)))
points(layout) = (0.1 .* sin.(1:layout.total), 0.1 .* sin.(1:layout.total) .+ 0.05)

# Native `to_model`, `endpoints`, the density and its parts against the oracle.
function test_against_oracle(s, cells, charts; rtol = 1e-12)
    o = chart_oracle(s.built, s.plan, cells)
    n = native_chart(s.built, s.plan, cells)
    for q in points(s.layout), chart in charts
        r = oracle_chart(o, q, chart)
        @test native_chart_value(n, :to_model, q, chart) ≈ r.u rtol = rtol
        @test native_chart_value(n, :log_density, q, chart) ≈ r.log_density rtol = rtol
        @test native_chart_value(n, :log_prior, q, chart) ≈ r.log_prior rtol = rtol
        @test native_chart_value(n, :log_likelihood, q, chart) ≈ r.log_likelihood rtol = rtol
        @test native_chart_value(n, :log_jacobian, q, chart) ≈ r.log_jacobian rtol = rtol atol = 1e-12
        ends = native_chart_value(n, :endpoints, q, chart)
        for cell in keys(cells), role in (:location, :log_scale)
            native = native_endpoint(ends, cell, role)
            expected = getfield(r.endpoints[cell], role)
            # Scalars or latent-shaped arrays, as authored.
            @test size(native) == size(expected)
            @test native ≈ expected rtol = rtol
        end
    end
    n
end

# Every target and chart value of the acceptance grid, the same for each cell.
const TARGETS = (0.0, 1.0)
const CHARTS = (0.0, 0.3, 1.0)

@testset "chart: scalar endpoints" begin
    s = simple_setup()
    cells = (w = (location = :w_location, log_scale = :log_scale),)
    for t in TARGETS
        test_against_oracle(s, with_target(cells, t), [chart_of(cells, c) for c in CHARTS])
    end
end

@testset "chart: a latent-shaped location" begin
    s = simple_setup()
    cells = (z = (location = :z_location, log_scale = :log_scale),)
    for t in TARGETS
        test_against_oracle(s, with_target(cells, t), [chart_of(cells, c) for c in CHARTS])
    end
end

@testset "chart: constant endpoints" begin
    s = simple_setup()
    for cells in ((z = (location = 0.0, log_scale = :log_scale),),
                  (z = (location = 0.0, log_scale = 0.2),),
                  (z = (location = -0.4, log_scale = -0.7),
                   w = (location = :w_location, log_scale = 0.0)))
        for t in TARGETS
            test_against_oracle(s, with_target(cells, t), [chart_of(cells, c) for c in CHARTS])
        end
    end
end

@testset "chart: two cells sharing an endpoint" begin
    s = simple_setup()
    # Keyword order differs from packed order; `log_scale` serves both cells,
    # and `w_location` both roles of `w`.
    for cells in ((w = (location = :w_location, log_scale = :log_scale),
                   z = (location = :z_location, log_scale = :log_scale)),
                  (z = (location = :z_location, log_scale = :w_location),
                   w = (location = :w_location, log_scale = :w_location)))
        for t in TARGETS
            charts = [chart_of(cells, c) for c in CHARTS]
            # Different chart values per cell.
            push!(charts, NamedTuple{keys(cells)}((0.3, 1.0)), NamedTuple{keys(cells)}((1.0, 0.0)))
            test_against_oracle(s, with_target(cells, t), charts)
        end
    end
end

@testset "chart: a nested two-level hierarchy" begin
    s = nested_setup()
    for (tg, tu) in ((0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0))
        cells = nested_cells(tg, tu)
        charts = [(z_g = cg, z_u = cu) for cg in CHARTS for cu in CHARTS]
        n = test_against_oracle(s, cells, charts)
        # The group level reads no selected latent (level 1); the unit level
        # reads the group level's (level 2), whatever the packed order.
        levels = Dict(cell.name => cell.level for cell in n.cells)
        @test levels == Dict(:z_g => 1, :z_u => 2)
    end
    # The unit level is centred about the group level's model value: moving
    # the group level's chart alone at one model point keeps the unit chart
    # coordinates of that point.
    o = chart_oracle(s.built, s.plan, nested_cells(0.0, 0.0))
    q = first(points(s.layout))
    u = oracle_chart(o, q, (z_g = 0.3, z_u = 0.6)).u
    n = native_chart(s.built, s.plan, nested_cells(0.0, 0.0))
    entries = Dict(e.name => e for e in s.layout.entries)
    gi = entries[:z_g].offset .+ (0:entries[:z_g].size - 1)
    moved = copy(q)
    loc = oracle_chart(o, q, (z_g = 0.3, z_u = 0.6)).endpoints.z_g
    # Group level re-charted from c = 0.3 to c' = 1.0 at the same model point.
    moved[gi] .= 1.0 .* loc.location .+ exp.(1.0 .* loc.log_scale) .*
        (q[gi] .- 0.3 .* loc.location) .* exp.(-0.3 .* loc.log_scale)
    @test native_chart_value(n, :to_model, moved, (z_g = 1.0, z_u = 0.6)) ≈ u rtol = 1e-12
end

@testset "chart: a matrix-shaped latent" begin
    s = matrix_setup()
    cells = (z = (location = :location, log_scale = :log_scale),)
    for t in TARGETS
        test_against_oracle(s, with_target(cells, t), [chart_of(cells, c) for c in CHARTS])
    end
end

# Readers a model's generator would give a view of the packed coordinates:
# scalar Normal priors with constant arguments share one prior over
# `view(unconstrained, …)`, and `a .+ b` is an affine predictor whose
# coefficients are such a view. A charted `a` must reach both as its model
# value. `z` is centred (target 1) and read by a matrix product.
const AFFINE = @rkppl begin
    mu ~ Normal(0, 1)
    log_tau ~ Normal(0, 1)
    a ~ Normal(0, 2)
    b ~ Normal(0, 2)
    z[1:K] .~ Normal.(mu, exp(log_tau))
    eta = X * z
    y .~ Normal.(eta .+ a .+ b, 0.5)
end

function affine_setup(K = 3, N = 5)
    plan = AFFINE(; K, X = [sin(i + 2j) for i in 1:N, j in 1:K]) |
        (; y = collect(range(-0.4, 0.6; length = N)))
    (; built = build_kernel(plan), plan, layout = assign_layout(plan))
end

affine_cells(t) = (z = (location = :mu, log_scale = :log_tau, target = 1.0),
                   a = (location = 0.0, log_scale = log(2.0), target = t))

@testset "chart: a latent the generator would read through a coordinate view" begin
    s = affine_setup()
    for t in TARGETS
        cells = affine_cells(t)
        charts = [(z = cz, a = ca) for cz in CHARTS for ca in CHARTS]
        test_against_oracle(s, cells, charts)
    end
    # The chart moves the prior and likelihood the coordinate views fed.
    o = chart_oracle(s.built, s.plan, affine_cells(1.0))
    n = native_chart(s.built, s.plan, affine_cells(1.0))
    q = first(points(s.layout))
    @test native_chart_value(n, :log_prior, q, (z = 1.0, a = 0.0)) !=
        native_chart_value(n, :log_prior, q, (z = 1.0, a = 1.0))
    for chart in ((z = 0.3, a = 0.0), (z = 1.0, a = 0.3))
        value, gradient = native_chart_gradient(n, q, chart)
        @test value ≈ oracle_chart(o, q, chart).log_density rtol = 1e-12
        @test chart_gradient_error(gradient, chart_fd_gradient(oracle_density(o, chart), q)) < 1e-6
    end
end

@testset "chart: c = t is the model's sampler" begin
    # At c = t the chart coordinates are the model coordinates, and the chart
    # term vanishes.
    for (s, cells) in ((simple_setup(), (z = (location = :z_location, log_scale = :log_scale),
                                         w = (location = :w_location, log_scale = :log_scale))),
                       (nested_setup(), nested_cells(0.0, 0.0)),
                       (matrix_setup(), (z = (location = :location, log_scale = :log_scale),)))
        sampler = prepare_query(s.built, s.plan, :sampler)
        for t in (0.0, 0.3, 1.0)
            charted = with_target(cells, t)
            o = chart_oracle(s.built, s.plan, charted)
            n = native_chart(s.built, s.plan, charted)
            for q in points(s.layout)
                chart = chart_of(cells, t)
                r = oracle_chart(o, q, chart)
                @test r.u ≈ q rtol = 1e-12
                @test r.jacobian == 0
                @test r.log_density ≈ Base.invokelatest(sampler, q) rtol = 1e-12
                @test native_chart_value(n, :to_model, q, chart) ≈ q rtol = 1e-12
                @test native_chart_value(n, :log_density, q, chart) ≈
                    Base.invokelatest(sampler, q) rtol = 1e-12
            end
        end
    end
end

@testset "chart: gradients agree with finite differences" begin
    for (s, cells, charts) in (
            (simple_setup(), (z = (location = :z_location, log_scale = :log_scale, target = 0.0),
                              w = (location = :w_location, log_scale = :log_scale, target = 1.0)),
             [(z = 0.3, w = 0.0), (z = 1.0, w = 0.3), (z = 0.0, w = 1.0)]),
            (nested_setup(), nested_cells(0.0, 1.0),
             [(z_g = 0.3, z_u = 0.0), (z_g = 1.0, z_u = 0.3)]),
            (matrix_setup(), (z = (location = :location, log_scale = :log_scale, target = 0.0),),
             [(z = 0.3,), (z = 1.0,)]))
        o = chart_oracle(s.built, s.plan, cells)
        n = native_chart(s.built, s.plan, cells)
        for q in points(s.layout), chart in charts
            value, gradient = native_chart_gradient(n, q, chart)
            @test value ≈ oracle_chart(o, q, chart).log_density rtol = 1e-12
            reference = chart_fd_gradient(oracle_density(o, chart), q)
            @test chart_gradient_error(gradient, reference) < 1e-6
        end
    end
end

@testset "chart: program metadata" begin
    s = simple_setup()
    cells = (w = (location = :w_location, log_scale = :log_scale, target = 1.0),
             z = (location = :z_location, log_scale = 0.2))
    n = native_chart(s.built, s.plan, cells)
    entries = Dict(e.name => e for e in s.layout.entries)
    @test Set(fieldnames(n.chart_type)) == Set(keys(cells))
    @test n.chart_type <: NamedTuple && all(==(Float64), fieldtypes(n.chart_type))
    @test issubset((:log_density, :log_jacobian, :to_model, :endpoints), keys(n.wants))
    @test Set(keys(n.wants.endpoints)) == Set(keys(cells))
    @test n.have[1:2] == (:unconstrained, :_ppl_chart)
    @test n.layout.total == s.layout.total
    # The program itself, prepared over its HAVE ports and evaluated at
    # `(q, chart, data...)`, is the chart density `_chart_query` prepares.
    bound = ReactiveKernelsPPL._query_bound(s.plan)
    data = Tuple(bound[name] for name in n.have[3:end])
    density = Base.invokelatest(ReactiveKernels.prepare, n.spec; have = n.have,
        want = n.wants.log_density)
    q = first(points(s.layout))
    chart = (w = 0.3, z = 1.0)
    @test Base.invokelatest(density, q, chart_argument(n, chart), data...) ≈
        native_chart_value(n, :log_density, q, chart) rtol = 1e-14
    records = Dict(cell.name => cell for cell in n.cells)
    @test Set(keys(records)) == Set(keys(cells))
    for (name, target, scalar_location, scalar_log_scale) in
            ((:w, 1.0, true, true), (:z, 0.0, false, true))
        cell = records[name]
        @test cell.offset == entries[name].offset
        @test cell.size == entries[name].size
        @test cell.target == target
        @test cell.level == 1
        @test cell.scalar_location == scalar_location
        @test cell.scalar_log_scale == scalar_log_scale
    end
end

# A recurrence marked for WarmupHMC's Markov chains.
const WALK = @rkppl begin
    log_q ~ Normal(-1, 0.5)
    noise ~ Exponential(1)
    @scan begin
        w[1] ~ Normal(0, 2)
        for t in 2:T
            e ~ Normal(0, 1)
            w[t] = w[t - 1] + exp(log_q) * e
        end
    end
    y .~ Normal.(w, noise)
end

function chart_refusal(f)
    try
        f()
    catch err
        err isa ContractValidationError && return sprint(showerror, err)
        rethrow()
    end
    error("expected a ContractValidationError")
end

# Refusals of the chart contract (todo 1ysve2w): `cells` takes the
# grammar and refusals of `adaptive_centering_problem`, with no `source` (the
# chart is a runtime argument), and refuses `markov_chains` marks in its first
# version.
@testset "chart: refusals" begin
    chart_implemented() || error(CHART_NOT_IMPLEMENTED)
    s = simple_setup()
    program(cells; plan = s.plan, built = s.built) = () -> Base.invokelatest(
        ReactiveKernelsPPL._chart_program, built, plan, cells; u0 = nothing, on_error = nothing)
    good = (location = :z_location, log_scale = :log_scale)
    # A cell names a whole latent whose support transform acts on each
    # coordinate alone: a simplex mixes its coordinates.
    simplex = @rkppl begin
        phi ~ Dirichlet([2.0, 1.0, 3.0])
        sigma ~ Exponential(1)
        y .~ Normal.(phi[1] .* x .+ phi[3], sigma)
    end
    sp = simplex(; x = cos.(1:5)) | (; y = sin.(1:5))
    msg = chart_refusal(program((phi = (location = 0.0, log_scale = 0.0),);
        plan = sp, built = build_kernel(sp)))
    @test occursin("phi", msg) && occursin("mixes", msg)
    # An exp-transformed latent is charted in its packed coordinates.
    @test Base.invokelatest(ReactiveKernelsPPL._chart_program, s.built, s.plan,
        (sigma = (location = 0.0, log_scale = 0.0),); u0 = nothing, on_error = nothing).cells[1].name === :sigma
    # An endpoint must not read its own cell: `total` reads `z`.
    msg = chart_refusal(program((z = (location = :total, log_scale = :log_scale),)))
    @test occursin("`z`", msg) && occursin("total", msg)
    msg = chart_refusal(program((z = (location = :z, log_scale = :log_scale),)))
    @test occursin("`z`", msg)
    # `source` is the adaptive problem's field; the chart is a runtime argument.
    msg = chart_refusal(program((z = merge(good, (; source = 0.5)),)))
    @test occursin("source", msg)
    # Unknown names, unknown fields, missing endpoints and targets outside [0, 1].
    for bad in ((missing_latent = good,), (z = merge(good, (; location = :no_such_value)),),
                (z = merge(good, (; scale = 1.0)),), (z = (location = :z_location,),),
                (z = merge(good, (; target = 1.5)),), (z = merge(good, (; target = -0.1)),))
        @test chart_refusal(program(bad)) isa String
    end
    # Cells that read each other's latents form a cycle.
    nested = nested_setup()
    msg = chart_refusal(program((z_g = (location = :unit_mean, log_scale = :log_tau_g),
            z_u = (location = :unit_location, log_scale = :log_tau_u));
        nested.plan, nested.built))
    @test occursin("z_g", msg) && occursin("z_u", msg)
    # `markov_chains` marks are refused with `cells`.
    T = 4
    walk = markov_chains(WALK(; T), :w) | (; y = collect(range(0.1, 0.4; length = T)))
    msg = chart_refusal(program((log_q = (location = -1.0, log_scale = 0.0),);
        plan = walk, built = build_kernel(walk)))
    @test occursin("markov_chains", msg)
end

end
