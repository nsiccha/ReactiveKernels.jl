# Optional inference integration suite, like test/smc/runtests.jl. Run in a
# consumer environment containing RKPPL, WarmupHMC, LogDensityProblems,
# DifferentiationInterface, Enzyme and Test.
module AdaptiveCenteringTests

using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme, WarmupHMC
using ReactiveKernelsPPL: adaptive_centering_problem
using DifferentiationInterface: AutoEnzyme
import LogDensityProblems as LDP

const BACKEND = AutoEnzyme()
const EXT = Base.get_extension(ReactiveKernelsPPL, :ReactiveKernelsPPLWarmupHMCExt)

const MODEL = @rkppl begin
    mu ~ Normal(0, mu_sd)
    sigma ~ Exponential(sigma_scale)
    z[1:N] .~ Normal.(0, 1)
    t ~ Cauchy(0, 1)
    z_location = mu .+ offsets
    log_scale = log(sigma)
    t_location = mu
    total = z_location .+ sigma .* z .+ t
    y .~ Normal.(total, se)
end

function setup(n = 4; built = nothing)
    plan = MODEL(; N = n, offsets = n == 0 ? Float64[] : collect(range(-0.3, 0.4; length = n)),
        mu_sd = 2.0, sigma_scale = 1.2, se = 0.7) | (; y = fill(0.2, n))
    built = built === nothing ? build_kernel(plan) : built
    layout = assign_layout(plan)
    u = 0.1 .* sin.(1:layout.total)
    problem = prepare_sampler(built, plan, u; backend = BACKEND)
    (; built, plan, layout, u, problem)
end

function map_for(built, plan, cells; u0 = nothing)
    p = ReactiveKernelsPPL._centering_cells(built, plan, cells;
        u0, on_error = nothing)
    EXT._centering_reparametrization(p.kernel, p.records), p
end

function finite_gradient(f, x)
    h = 1e-5
    [(f(x .+ h .* (eachindex(x) .== j)) -
      f(x .- h .* (eachindex(x) .== j))) / (2h) for j in eachindex(x)]
end

# Primal-only observation of the actual prepared cuts. AD tests use the
# unmodified kernels and the backend's ordinary reverse path.
struct CountedKernel{K}
    kernel::K
    calls::Base.RefValue{Int}
end
(c::CountedKernel)(x) = (c.calls[] += 1; c.kernel(x))

function emission_shape(kernel)
    heads = Dict{Symbol,Int}()
    function visit(ex)
        ex isa Expr || return
        heads[ex.head] = get(heads, ex.head, 0) + 1
        foreach(visit, ex.args)
    end
    visit(code_expr(kernel))
    (; heads, callables = length(kernel.callables))
end

# Stand-in for BayesianRegressionModels, which exports a different
# `adaptive_centering_problem(model, problem, ad_backend; ...)`. A consumer
# loading both packages must still call BRM's name unqualified
# (snag rkppl-export-ada-38f23f30).
module SameNameExporter
export adaptive_centering_problem
adaptive_centering_problem(model, problem, ad_backend) = :same_name_exporter
end

module SameNameConsumer
using ReactiveKernelsPPL
using ..SameNameExporter
call_unqualified() = adaptive_centering_problem(nothing, nothing, nothing)
end

@testset "a package exporting the same name loads beside RKPPL" begin
    @test !Base.isexported(ReactiveKernelsPPL, :adaptive_centering_problem)
    @static if isdefined(Base, :ispublic)
        @test Base.ispublic(ReactiveKernelsPPL, :adaptive_centering_problem)
    end
    @test SameNameConsumer.call_unqualified() === :same_name_exporter
    s = setup()
    cells = (z = (location = :z_location, log_scale = :log_scale),)
    rp = ReactiveKernelsPPL.adaptive_centering_problem(s.built, s.plan, s.problem,
        BACKEND; cells)
    @test LDP.logdensity(rp, s.u) == LDP.logdensity(s.problem, s.u)
end

@testset "graph-backed affine cells" begin
    @test EXT !== nothing
    s = setup()
    (; built, plan, u, problem) = s
    cells = (z = (location = :z_location, log_scale = :log_scale),
        t = (location = :t_location, log_scale = :log_scale))
    rp = adaptive_centering_problem(built, plan, problem, BACKEND; cells)
    @test LDP.logdensity(rp, u) == LDP.logdensity(problem, u)
    @test LDP.logdensity_and_gradient(rp, u) == LDP.logdensity_and_gradient(problem, u)
    ir, p = map_for(built, plan, cells)
    @test isconcretetype(eltype(ir.pairs))
    @test length(p.kernel(u).values) == 3
    @test @inferred(last(first(ir.pairs)).args[1](u)) isa Float64
    column = view(hcat(u, 2u), :, 1)
    @test @inferred(last(first(ir.pairs)).args[1](column)) ==
        last(first(ir.pairs)).args[1](u)
    @test LDP.logdensity(rp, column) == LDP.logdensity(rp, u)

    entries = Dict(e.name => e for e in s.layout.entries)
    zi = entries[:z].offset .+ (0:entries[:z].size-1)
    ti = entries[:t].offset
    mu, sigma = u[entries[:mu].offset], exp(u[entries[:sigma].offset])
    loc = mu .+ collect(range(-0.3, 0.4; length = length(zi)))
    for (target, source) in ((0.0, 0.25), (0.0, 1.0), (1.0, 0.0), (0.7, 0.2))
        chosen = (z = merge(cells.z, (; target, source)),
            t = merge(cells.t, (; target, source)))
        ir, _ = map_for(built, plan, chosen)
        expected = copy(u)
        expected[zi] .= target .* loc .+ (u[zi] .- source .* loc) .* sigma^(target - source)
        expected[ti] = target * mu + (u[ti] - source * mu) * sigma^(target - source)
        # The indexed in-place map writes its selected coordinates only.
        jac, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(u), ir, u)
        @test mapped ≈ expected
        @test jac ≈ (length(zi) + 1) * (target - source) * log(sigma)
        ijac, back = WarmupHMC.with_logabsdet_jacobian!(copy(mapped),
            WarmupHMC.InverseFunctions.inverse(ir), mapped)
        @test back ≈ u
        @test ijac ≈ -jac
        rp = adaptive_centering_problem(built, plan, problem, BACKEND; cells = chosen)
        @test LDP.logdensity(rp, u) ≈ LDP.logdensity(problem, expected) + jac
        value, gradient = LDP.logdensity_and_gradient(rp, u)
        @test value ≈ LDP.logdensity(rp, u)
        @test gradient ≈ finite_gradient(x -> LDP.logdensity(rp, x), u) rtol = 2e-7 atol = 2e-7
        @test LDP.logdensity_and_gradient(deepcopy(rp), u) == (value, gradient)
    end

    empty = adaptive_centering_problem(built, plan, problem, BACKEND; cells = NamedTuple())
    @test LDP.logdensity(empty, u) == LDP.logdensity(problem, u)
    @test LDP.logdensity_and_gradient(empty, u) == LDP.logdensity_and_gradient(problem, u)
    for bad in ((missing = cells.z,), (sigma = cells.z,),
            (z = (location = :z, log_scale = :log_scale),),
            (z = (location = :total, log_scale = :log_scale),),
            (z = merge(cells.z, (; source = 1.1)),),
            (z = merge(cells.z, (; location = :missing)),),
            (t = cells.z,))
        @test_throws ContractValidationError adaptive_centering_problem(
            built, plan, problem, BACKEND; cells = bad)
    end
    extreme = copy(u)
    extreme[entries[:sigma].offset] = -1000.0
    ir, _ = map_for(built, plan, cells)
    jac, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(extreme), ir, extreme)
    @test mapped == extreme
    @test jac == 0.0
end

@testset "binding sizes stay runtime data" begin
    small = setup(3)
    large = setup(23; built = small.built)
    cells = (z = (location = :z_location, log_scale = :log_scale, source = 0.5),)
    ir1, p1 = map_for(small.built, small.plan, cells)
    ir2, p2 = map_for(large.built, large.plan, cells)
    @test typeof(ir1) == typeof(ir2)
    @test length(ir1.pairs) == 3
    @test length(ir2.pairs) == 23
    # Generated local names differ across preparations. Check body/control-flow
    # size without rewriting the displayed code, and exercise the new binding.
    @test emission_shape(p1.kernel) == emission_shape(p2.kernel)
    mu_index = only(e.offset for e in large.layout.entries if e.name === :mu)
    @test last(first(ir2.pairs)).args[1](large.u) ≈ large.u[mu_index] - 0.3
    @test last(last(ir2.pairs)).args[1](large.u) ≈ large.u[mu_index] + 0.4
    zero = setup(0; built = small.built)
    ir0, _ = map_for(zero.built, zero.plan, cells)
    @test isempty(ir0.pairs)
end

@testset "constant affine quantities" begin
    s = setup()
    (; built, plan, u, problem) = s
    entries = Dict(e.name => e for e in s.layout.entries)
    zi = entries[:z].offset .+ (0:entries[:z].size-1)
    ti = entries[:t].offset
    mu = u[entries[:mu].offset]
    ls = u[entries[:sigma].offset]
    # Exercise both constant fields, nonzero constants, and mixtures with
    # graph queries in the same indexed map (one concrete pair type).
    for (location, log_scale, loc, scale) in
            ((0.0, :log_scale, 0.0, ls),
             (:z_location, log(1.4), mu .+ collect(range(-0.3, 0.4; length = length(zi))), log(1.4)),
             (0.3f0, 0, Float64(0.3f0), 0.0),
             (1//4, -0.2, 0.25, -0.2))
        for (target, source) in ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (0.7, 0.2))
            cells = (z = (; location, log_scale, target, source),
                t = (; location = :t_location, log_scale = :log_scale, target, source))
            ir, p = map_for(built, plan, cells; u0 = u)
            @test isconcretetype(eltype(ir.pairs))
            @test @inferred(last(first(ir.pairs)).args[1](u)) isa Float64
            expected = copy(u)
            expected[zi] .= target .* loc .+ (u[zi] .- source .* loc) .* exp(scale * (target - source))
            expected[ti] = target * mu + (u[ti] - source * mu) * exp(ls * (target - source))
            jac, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(u), ir, u)
            @test mapped ≈ expected
            @test jac ≈ (length(zi) * scale + ls) * (target - source)
            ijac, back = WarmupHMC.with_logabsdet_jacobian!(copy(mapped),
                WarmupHMC.InverseFunctions.inverse(ir), mapped)
            @test back ≈ u
            @test ijac ≈ -jac
            rp = ReactiveKernelsPPL.adaptive_centering_problem(built, plan, problem,
                BACKEND; cells, u0 = u)
            value, gradient = LDP.logdensity_and_gradient(rp, u)
            @test value ≈ LDP.logdensity(problem, expected) + jac
            @test gradient ≈ finite_gradient(x -> LDP.logdensity(rp, x), u) rtol = 2e-7 atol = 2e-7
            @test LDP.logdensity_and_gradient(deepcopy(rp), u) == (value, gradient)
            column = view(hcat(u, 2u), :, 1)
            @test LDP.logdensity_and_gradient(rp, column) == (value, gradient)
        end
    end
    # Configuration numbers stay runtime values; changing them or a latent's
    # bound length does not create a new accessor program.
    cells = (z = (location = 0.0, log_scale = 0.2, source = 0.5),)
    ir1, p1 = map_for(built, plan, cells; u0 = u)
    other = (z = (location = 1.3, log_scale = -0.7, source = 0.5),)
    ir2, p2 = map_for(built, plan, other; u0 = u)
    @test typeof(ir1) == typeof(ir2)
    @test typeof(p1.kernel) == typeof(p2.kernel)
    @test last(first(ir1.pairs)).args[1](u) == 0.0
    @test last(first(ir2.pairs)).args[1](u) == 1.3
    equal_constants = (z = (location = 0.0, log_scale = 0.0, source = 0.5),)
    ir_equal, p_equal = map_for(built, plan, equal_constants; u0 = u)
    @test typeof(ir_equal) == typeof(ir1)
    @test typeof(p_equal.kernel) == typeof(p1.kernel)
    for n in (0, 23)
        resized = setup(n; built)
        ir, p = map_for(resized.built, resized.plan, cells; u0 = resized.u)
        @test typeof(ir) == typeof(ir1)
        @test length(ir.pairs) == n
        @test typeof(p.kernel) == typeof(p1.kernel)
    end
end

const SPATIAL = @rkppl begin
    mu ~ Normal(0, mu_sd)
    sigma ~ Exponential(sigma_scale)
    rho ~ Beta(1, 1)
    phi[1:N] ~ ICAR(node1, node2)
    phi_sum = sum(phi)
    phi_sum ~ Normal(0, sum_sd)
    theta[1:N] .~ Normal.(0, 1)
    theta_location = mu .+ sigma .* sqrt(rho * inv_scale) .* phi
    theta_log_scale = log(sigma) + log1p(-rho) / 2
    phi_location = 0.0
    phi_log_scale = log(sigma) + log(rho * inv_scale) / 2
    total = theta_location .+ exp(theta_log_scale) .* theta
    y .~ Normal.(total, se)
end

const MATRIX = @rkppl begin
    mu ~ Normal(0, mu_sd)
    z[1:M, 1:N] .~ Normal.(0, 1)
    location = mu .+ offsets
    log_scale = log.(scales)
    total = location .+ scales .* z
    y .~ Normal.(total, se)
end

@testset "rectangular cells retain linear coordinate order" begin
    offsets = [0.1 0.3 0.5; 0.2 0.4 0.6]
    scales = [0.7 1.1 1.5; 0.9 1.3 1.7]
    plan = MATRIX(; M = 2, N = 3, offsets, scales, mu_sd = 2.0, se = 0.8) |
        (; y = zeros(2, 3))
    built = build_kernel(plan)
    u = 0.1 .* cos.(1:built.layout.total)
    cells = (z = (location = :location, log_scale = :log_scale, source = 1.0),)
    ir, prepared = map_for(built, plan, cells; u0 = u)
    entries = Dict(e.name => e for e in built.layout.entries)
    zi = entries[:z].offset .+ (0:5)
    expected = copy(u)
    expected[zi] .= (u[zi] .- u[entries[:mu].offset] .- vec(offsets)) ./ vec(scales)
    jac, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(u), ir, u)
    @test mapped ≈ expected
    @test jac ≈ -sum(log, scales)

    # Array endpoints may borrow graph storage, including bound cached values.
    # Maps and reverse AD must only read it, and a later evaluation must not
    # change an earlier result or the caller's input/data.
    inputs = (copy(u), copy(offsets), copy(scales))
    endpoints = prepared.kernel(u).values
    snapshots = map(copy, endpoints)
    problem = prepare_sampler(built, plan, u; backend = BACKEND)
    rp = adaptive_centering_problem(built, plan, problem, BACKEND; cells, u0 = u)
    first_result = LDP.logdensity_and_gradient(rp, u)
    first_gradient = copy(last(first_result))
    for point in (u, u .+ 0.07, view(hcat(u, u .+ 0.07), :, 2))
        value, gradient = LDP.logdensity_and_gradient(rp, point)
        @test value ≈ LDP.logdensity(rp, point)
        @test gradient ≈ finite_gradient(x -> LDP.logdensity(rp, x), point) rtol = 2e-7 atol = 2e-7
        _, forward = WarmupHMC.with_logabsdet_jacobian!(copy(point), ir, point)
        _, inverse = WarmupHMC.with_logabsdet_jacobian!(copy(forward),
            WarmupHMC.InverseFunctions.inverse(ir), forward)
        @test inverse ≈ point
        @test endpoints == snapshots
        @test (u, offsets, scales) == inputs
        @test last(first_result) == first_gradient
    end
    @test LDP.logdensity_and_gradient(rp, u) == first_result
end

@testset "a graph-derived spatial cell preserves the original density" begin
    plan = SPATIAL(; N = 4, node1 = [1, 2, 3], node2 = [2, 3, 4],
        inv_scale = 0.8, sum_sd = 0.4, mu_sd = 3.0, sigma_scale = 1.0,
        se = 0.3) | (; y = [0.2, 0.4, -0.3, 0.1])
    built = build_kernel(plan)
    u = 0.1 .* cos.(1:built.layout.total)
    problem = prepare_sampler(built, plan, u; backend = BACKEND)
    theta = (location = :theta_location, log_scale = :theta_log_scale, source = 0.6)
    phi = (location = :phi_location, log_scale = :phi_log_scale, source = 0.4)
    # Each real block can be transformed, regardless of its prior family.
    for cells in ((; theta), (; phi))
        ir, _ = map_for(built, plan, cells; u0 = u)
        jac, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(u), ir, u)
        rp = adaptive_centering_problem(built, plan, problem, BACKEND; cells, u0 = u)
        value, gradient = LDP.logdensity_and_gradient(rp, u)
        @test value ≈ LDP.logdensity(problem, mapped) + jac
        @test gradient ≈ finite_gradient(x -> LDP.logdensity(rp, x), u) rtol = 2e-7 atol = 2e-7
        _, back = WarmupHMC.with_logabsdet_jacobian!(copy(mapped),
            WarmupHMC.InverseFunctions.inverse(ir), mapped)
        @test back ≈ u
    end
    # theta_location reads phi, so theta is centred about phi's model value:
    # phi maps first, then theta's endpoints are evaluated on the mapped phi.
    entries = Dict(e.name => e for e in built.layout.entries)
    phii = entries[:phi].offset .+ (0:3)
    thetai = entries[:theta].offset .+ (0:3)
    function reference(x)
        c = constrain(built.layout, x)
        phi_ls = log(c.sigma) + log(c.rho * 0.8) / 2
        theta_ls = log(c.sigma) + log1p(-c.rho) / 2
        y = copy(x)
        y[phii] .= x[phii] .* exp(-0.4 * phi_ls)
        loc = c.mu .+ c.sigma .* sqrt(c.rho * 0.8) .* y[phii]
        y[thetai] .= (x[thetai] .- 0.6 .* loc) .* exp(-0.6 * theta_ls)
        y, -4 * (0.4 * phi_ls + 0.6 * theta_ls)
    end
    for cells in ((; theta, phi), (; phi, theta))
        ir, p = map_for(built, plan, cells; u0 = u)
        @test first.(ir.pairs) == [phii; thetai]
        @test [last(q).args[1].stage for q in ir.pairs] == [fill(1, 4); fill(2, 4)]
        expected, expected_jac = reference(u)
        jac, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(u), ir, u)
        @test mapped ≈ expected
        @test jac ≈ expected_jac
        ijac, back = WarmupHMC.with_logabsdet_jacobian!(copy(mapped),
            WarmupHMC.InverseFunctions.inverse(ir), mapped)
        @test back ≈ u
        @test ijac ≈ -jac
        rp = adaptive_centering_problem(built, plan, problem, BACKEND; cells, u0 = u)
        value, gradient = LDP.logdensity_and_gradient(rp, u)
        @test value ≈ LDP.logdensity(problem, expected) + expected_jac
        reference_density(x) = (r = reference(x); LDP.logdensity(problem, r[1]) + r[2])
        @test gradient ≈ finite_gradient(reference_density, u) rtol = 2e-7 atol = 2e-7
    end
end

# A nested two-level hierarchy (snag adaptive-affine-d6c2fa03). The unit level
# is declared before the group level it is centred on, so the packed order is
# the reverse of the dependency order.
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

function nested_setup(G = 3, per = 2; built = nothing)
    group = repeat(1:G; inner = per)
    U = length(group)
    plan = NESTED(; G, U, group, mu_sd = 2.0, tau_g_scale = 1.0,
        tau_u_scale = 0.5, sigma = 0.3) | (; y = collect(range(-0.5, 0.7; length = U)))
    built = built === nothing ? build_kernel(plan) : built
    # A reused build keeps its own exemplar layout; this binding's sizes come
    # from the plan.
    layout = assign_layout(plan)
    u = 0.1 .* sin.(1:layout.total)
    problem = prepare_sampler(built, plan, u; backend = BACKEND)
    entries = Dict(e.name => e for e in layout.entries)
    gi = entries[:z_g].offset .+ (0:G-1)
    ui = entries[:z_u].offset .+ (0:U-1)
    (; built, plan, layout, u, problem, group, G, U, gi, ui)
end

nested_cells(tg, sg, tu, su) = (
    z_g = (location = :mu, log_scale = :log_tau_g, target = tg, source = sg),
    z_u = (location = :unit_location, log_scale = :log_tau_u, target = tu, source = su))

# The written-out composition: the group level about mu, then the unit level
# about mu + tau_g * z_g[group] at the group level's model values.
function nested_reference(s, x, (tg, sg, tu, su))
    c = constrain(s.layout, x)
    y = copy(x)
    y[s.gi] .= tg .* c.mu .+ (x[s.gi] .- sg .* c.mu) .* c.tau_g^(tg - sg)
    loc = c.mu .+ c.tau_g .* y[s.gi][s.group]
    y[s.ui] .= tu .* loc .+ (x[s.ui] .- su .* loc) .* c.tau_u^(tu - su)
    y, s.G * (tg - sg) * log(c.tau_g) + s.U * (tu - su) * log(c.tau_u)
end

@testset "nested cells centre on their parents' model values" begin
    s = nested_setup()
    (; built, plan, u, problem) = s
    for centering in ((0.0, 0.5, 0.0, 0.5), (0.0, 1.0, 0.0, 1.0), (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 1.0), (0.0, 0.3, 0.0, 0.8), (1.0, 0.2, 0.5, 0.0))
        cells = nested_cells(centering...)
        ir, p = map_for(built, plan, cells; u0 = u)
        @test isconcretetype(eltype(ir.pairs))
        @test first.(ir.pairs) == [s.gi; s.ui]
        @test [last(q).args[1].stage for q in ir.pairs] == [fill(1, s.G); fill(2, s.U)]
        expected, expected_jac = nested_reference(s, u, centering)
        jac, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(u), ir, u)
        @test mapped ≈ expected
        @test jac ≈ expected_jac
        ijac, back = WarmupHMC.with_logabsdet_jacobian!(copy(mapped),
            WarmupHMC.InverseFunctions.inverse(ir), mapped)
        @test back ≈ u
        @test ijac ≈ -jac
        rp = adaptive_centering_problem(built, plan, problem, BACKEND; cells, u0 = u)
        reference_density(x) = (r = nested_reference(s, x, centering);
            LDP.logdensity(problem, r[1]) + r[2])
        for point in (u, u .+ 0.05, view(hcat(u, u .+ 0.05), :, 2))
            value, gradient = LDP.logdensity_and_gradient(rp, point)
            @test value ≈ reference_density(point)
            @test gradient ≈ finite_gradient(reference_density, point) rtol = 2e-7 atol = 2e-7
        end
        @test LDP.logdensity_and_gradient(deepcopy(rp), u) == LDP.logdensity_and_gradient(rp, u)

        # Re-centering the group level alone keeps the unit coordinates of a
        # model point: they are relative to the group level's model values.
        moved = (centering[1], 1 - centering[2], centering[3], centering[4])
        ir_moved, _ = map_for(built, plan, nested_cells(moved...); u0 = u)
        _, recentered = WarmupHMC.with_logabsdet_jacobian!(copy(mapped),
            WarmupHMC.InverseFunctions.inverse(ir_moved), mapped)
        @test recentered[s.ui] ≈ u[s.ui]
        @test nested_reference(s, recentered, moved)[1] ≈ mapped
    end

    # The joint kernel runs once per level on a map and on its inverse.
    ir, p = map_for(built, plan, nested_cells(0.0, 0.6, 0.0, 0.4); u0 = u)
    @test length(p.kernel(u).values) == 4
    counted = CountedKernel(p.kernel, Ref(0))
    observed = EXT._centering_reparametrization(counted, p.records)
    _, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(u), observed, u)
    @test counted.calls[] == 2
    counted.calls[] = 0
    _, back = WarmupHMC.with_logabsdet_jacobian!(copy(mapped),
        WarmupHMC.InverseFunctions.inverse(observed), mapped)
    @test counted.calls[] == 2
    @test back ≈ u

    # Level structure is graph structure: a larger binding reuses the program.
    large = nested_setup(5, 4; built)
    ir_large, p_large = map_for(large.built, large.plan, nested_cells(0.0, 0.6, 0.0, 0.4);
        u0 = large.u)
    @test typeof(ir_large) == typeof(ir)
    @test emission_shape(p_large.kernel) == emission_shape(p.kernel)
    expected, _ = nested_reference(large, large.u, (0.0, 0.6, 0.0, 0.4))
    @test last(WarmupHMC.with_logabsdet_jacobian!(copy(large.u), ir_large, large.u)) ≈ expected
end

@testset "nested levels follow log-scale reads; own reads and cycles refuse" begin
    s = nested_setup()
    (; built, plan, u, problem) = s
    # z_g's log-scale reads z_u, so z_u is level 1 and z_g level 2; here the
    # dependency order matches the packed order.
    cells = (z_g = (location = :mu, log_scale = :unit_mean, source = 0.5),
        z_u = (location = :mu, log_scale = :log_tau_u, source = 0.5))
    ir, _ = map_for(built, plan, cells; u0 = u)
    @test first.(ir.pairs) == [s.ui; s.gi]
    @test [last(q).args[1].stage for q in ir.pairs] == [fill(1, s.U); fill(2, s.G)]
    c = constrain(s.layout, u)
    expected = copy(u)
    expected[s.ui] .= (u[s.ui] .- 0.5 * c.mu) .* c.tau_u^-0.5
    unit_mean = sum(expected[s.ui]) / s.U
    expected[s.gi] .= (u[s.gi] .- 0.5 * c.mu) .* exp(-0.5 * unit_mean)
    jac, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(u), ir, u)
    @test mapped ≈ expected
    @test jac ≈ -0.5 * (s.U * log(c.tau_u) + s.G * unit_mean)
    _, back = WarmupHMC.with_logabsdet_jacobian!(copy(mapped),
        WarmupHMC.InverseFunctions.inverse(ir), mapped)
    @test back ≈ u

    message(cells) = try
        adaptive_centering_problem(built, plan, problem, BACKEND; cells, u0 = u)
        ""
    catch err
        err isa ContractValidationError || rethrow()
        sprint(showerror, err)
    end
    # theta reads z_u itself (and z_g); unit_mean reads z_u.
    @test occursin("`z_u.location` (`theta`) reads `z_u` itself",
        message((z_u = (location = :theta, log_scale = :log_tau_u),)))
    @test occursin("`z_u.log_scale` (`unit_mean`) reads `z_u` itself",
        message((z_u = (location = 0.0, log_scale = :unit_mean),)))
    @test occursin("cells `z_g` → `z_u` → `z_g` read each other's latents",
        message((z_g = (location = :unit_mean, log_scale = :log_tau_g),
            z_u = (location = :unit_location, log_scale = :log_tau_u))))
end

const SHARED = @rkppl begin
    phi[1:N] .~ Normal.(0, 1)
    z[1:N] .~ Normal.(0, 1)
    location = sum(phi) / N
    array_location = location .+ offsets
    log_scale = sum(phi .* phi) / (2N)
    total = array_location .+ exp(log_scale) .* z
    y .~ Normal.(total, se)
end

function shared_setup(n = 4; built = nothing)
    offsets = collect(range(-0.3, 0.4; length = n))
    plan = SHARED(; N = n, offsets, se = 0.7) | (; y = fill(0.2, n))
    built = built === nothing ? build_kernel(plan) : built
    layout = assign_layout(plan)
    u = 0.1 .* sin.(1:layout.total)
    problem = prepare_sampler(built, plan, u; backend = BACKEND)
    (; built, plan, layout, u, problem, offsets)
end

@testset "one joint evaluation across cells and affine roles" begin
    s = setup()
    # Reverse keyword order and reuse the same endpoint at both positions.
    # Both cells depend on unselected mu; the selected coordinates are invariant.
    cells = (t = (location = :t_location, log_scale = :t_location, source = 0.4),
        z = (location = :z_location, log_scale = :t_location, source = 0.7))
    ir, p = map_for(s.built, s.plan, cells; u0 = s.u)
    @test issorted(first.(ir.pairs))
    @test length(p.kernel(s.u).values) == 2
    counted = CountedKernel(p.kernel, Ref(0))
    observed = EXT._centering_reparametrization(counted, p.records)
    jac, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(s.u), observed, s.u)
    @test counted.calls[] == 1
    counted.calls[] = 0
    ijac, back = WarmupHMC.with_logabsdet_jacobian!(copy(mapped),
        WarmupHMC.InverseFunctions.inverse(observed), mapped)
    @test counted.calls[] == 1
    @test back ≈ s.u
    @test ijac ≈ -jac

    rp = WarmupHMC.ReparametrizedProblem(ir, s.problem, BACKEND)
    for point in (s.u, s.u .+ 0.03, view(hcat(s.u, s.u .+ 0.03), :, 2))
        value, gradient = LDP.logdensity_and_gradient(rp, point)
        @test value ≈ LDP.logdensity(rp, point)
        @test gradient ≈ finite_gradient(x -> LDP.logdensity(rp, x), point) rtol = 2e-7 atol = 2e-7
    end

    # Observe the public retrospective scorer with primal counters only.
    # Its supplied gradients came from the unmodified ordinary-AD target.
    positions = hcat(s.u, s.u .+ 0.01, s.u .- 0.02, s.u .+ 0.03)
    gradients = hcat((last(LDP.logdensity_and_gradient(rp, x))
        for x in eachcol(positions))...)
    counted.calls[] = 0
    scored = WarmupHMC.candidate_scoring_losses(
        WarmupHMC.ReparametrizedProblem(observed, s.problem, BACKEND), positions, gradients)
    @test counted.calls[] == size(positions, 2)
    reference = WarmupHMC.candidate_scoring_losses(rp, positions, gradients)
    @test isequal(scored, reference)

    identity_records = map(c -> merge(c, (; target = 0.7, source = 0.7)), p.records)
    identity = EXT._centering_reparametrization(counted, identity_records)
    counted.calls[] = 0
    for mapping in (identity, WarmupHMC.InverseFunctions.inverse(identity))
        j, point = WarmupHMC.with_logabsdet_jacobian!(copy(s.u), mapping, s.u)
        @test point == s.u
        @test j == 0.0
    end
    @test counted.calls[] == 0
end

@testset "shared graph reductions run once per vector" begin
    shapes = []
    types = []
    built = nothing
    for n in (4, 128)
        s = shared_setup(n; built)
        built = s.built
        entries = Dict(e.name => e for e in s.layout.entries)
        pi = entries[:phi].offset .+ (0:n-1)
        zi = entries[:z].offset .+ (0:n-1)
        for node in (:location, :array_location)
            cells = (z = (location = node, log_scale = :log_scale, source = 0.7),)
            ir, p = map_for(s.built, s.plan, cells; u0 = s.u)
            push!(types, typeof(ir))
            push!(shapes, emission_shape(p.kernel))
            @test @inferred(last(first(ir.pairs)).args[1](s.u)) isa Float64
            counted = CountedKernel(p.kernel, Ref(0))
            observed = EXT._centering_reparametrization(counted, p.records)
            jac, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(s.u), observed, s.u)
            @test counted.calls[] == 1
            counted.calls[] = 0
            ijac, back = WarmupHMC.with_logabsdet_jacobian!(copy(mapped),
                WarmupHMC.InverseFunctions.inverse(observed), mapped)
            @test counted.calls[] == 1
            @test back ≈ s.u
            @test ijac ≈ -jac
            function reference(x)
                loc = sum(x[pi]) / n .+ (node === :location ? zeros(n) : s.offsets)
                ls = sum(abs2, x[pi]) / (2n)
                expected = copy(x)
                expected[zi] .= (x[zi] .- 0.7 .* loc) .* exp(-0.7 * ls)
                expected, -0.7 * n * ls
            end
            expected, expected_jac = reference(s.u)
            @test mapped ≈ expected
            @test jac ≈ expected_jac
            rp = adaptive_centering_problem(s.built, s.plan, s.problem, BACKEND;
                cells, u0 = s.u)
            value, gradient = LDP.logdensity_and_gradient(rp, s.u)
            @test value ≈ LDP.logdensity(s.problem, expected) + expected_jac
            if n == 4
                function reference_density(x)
                    y, j = reference(x)
                    LDP.logdensity(s.problem, y) + j
                end
                @test gradient ≈ finite_gradient(reference_density, s.u) rtol = 2e-7 atol = 2e-7
            end
            column = view(hcat(s.u, 2s.u), :, 1)
            column_value, column_gradient = LDP.logdensity_and_gradient(rp, column)
            @test column_value == value
            # Reverse accumulation can round differently for a column view.
            @test column_gradient ≈ gradient rtol = 1e-13 atol = 1e-13
        end
    end
    @test types[1] == types[3]
    @test types[2] == types[4]
    @test shapes[1] == shapes[3]
    @test shapes[2] == shapes[4]
end

# ── Markov chains: `markov_chains` and WarmupHMC 0.3.1's `MarkovChain` ─────
#
# A marked linear-Gaussian recurrence is lowered in its states and gets one
# `MarkovChain`; a recurrence per `@plate` index is one chain restarting at each
# index. Oracles are independent: the walk's density written out, and each
# state's location and step SD from the stated law.

# A non-centred random walk with a sampled step size: re-spelled in its states.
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

# Per series, a centred AR(1) about a mean from a fixed start: the chain's
# states are `h[2:end]`, and each series' first state reads the fixed seed.
const AR_CELLS = @rkppl begin
    rho ~ Uniform(-1, 1)
    mu ~ Normal(0, 1)
    s ~ Exponential(1)
    noise ~ Exponential(1)
    @plate for g in eachindex(y)
        @scan begin
            h[1] = 0.0
            for t in 2:length(y[g])
                h[t] ~ Normal(rho * h[t - 1] + (1 - rho) * mu, s)
            end
        end
        y[g] .~ Normal.(h, noise)
    end
end

# The reporter's spelling: a non-centred walk per station with its own step
# size, from a fixed start.
const WANDER = @rkppl begin
    wander_sd[1:G] .~ Exponential.(0.5)
    noise ~ Exponential(1)
    @plate for j in eachindex(y)
        @scan begin
            wander[1] = 0.0
            for t in 2:length(y[j])
                wander_innovation ~ Normal(0, 1)
                wander[t] = wander[t - 1] + wander_sd[j] * wander_innovation
            end
        end
        y[j] .~ Normal.(wander, noise)
    end
end

chain_series(lengths; seed = 3) =
    [cumsum(0.4 .* sin.(seed .+ (1:n)) .+ 0.1) for n in lengths]

function chain_setup(plan)
    built = build_kernel(plan)
    u = 0.1 .* cos.(1:built.layout.total)
    problem = prepare_sampler(built, plan, u; backend = BACKEND)
    rp = adaptive_centering_problem(built, plan, problem, BACKEND)
    (; built, plan, u, problem, rp, ir = rp.reparametrizer)
end

# Log densities written out (this suite does not load Distributions).
normal_lpdf(m, s, x) = -0.5 * ((x - m) / s)^2 - log(s) - 0.5 * log(2pi)
exponential_lpdf(scale, x) = -log(scale) - x / scale

# Map source `x` through the chain's innovation frame (phi, c) = (1, 0):
# w_k = m_k + x_k * sd_k, the series restarting where `restart[k]`.
function innovation_walk(x, idx, coef, drift, sd, restart)
    w = similar(x, length(idx))
    for k in eachindex(idx)
        m = restart[k] ? drift[k] : coef[k] * w[k - 1] + drift[k]
        w[k] = m + x[idx[k]] * sd[k]
    end
    w
end

@testset "markov_chains lowers a non-centred walk in its states" begin
    T = 6
    y = chain_series([T])[1]
    plan = markov_chains(WALK(; T), :w) | (; y)
    built = build_kernel(plan)
    # The packed block holds the states (the sampled seed, then each step), not
    # the innovations; a scan with step locals keeps the `_ppl_scan_z_` name.
    @test coordinate_names(built.layout) ==
        [:log_q, :noise, (Symbol("_ppl_scan_z_w.$t") for t in 1:T)...]
    sampler = prepare_sampler(built, plan, zeros(built.layout.total); backend = BACKEND)
    oracle(u) = begin
        c = constrain(built.layout, u)
        q = exp(c.log_q)
        w = c._ppl_scan_z_w
        normal_lpdf(-1, 0.5, c.log_q) + exponential_lpdf(1, c.noise) +
            normal_lpdf(0, 2, w[1]) +
            sum(normal_lpdf(w[t - 1], q, w[t]) for t in 2:T) +
            sum(normal_lpdf.(w, c.noise, y)) + logjac(built.layout, u)
    end
    for k in 1:3
        u = 0.3 .* sin.(k .* (1:built.layout.total))
        value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ oracle(u) rtol = 1e-12
        @test gradient ≈ finite_gradient(oracle, u) rtol = 1e-6 atol = 1e-8
    end
    # The model as written packs the innovations: the same coordinates read as
    # states give another density.
    plain = WALK(; T) | (; y)
    plain_sampler = prepare_sampler(build_kernel(plain), plain, zeros(built.layout.total);
        backend = BACKEND)
    u = 0.3 .* sin.(1:built.layout.total)
    @test !(plain_sampler(u) ≈ oracle(u))
end

@testset "one MarkovChain per marked recurrence" begin
    T = 5
    walk = chain_setup(markov_chains(WALK(; T), :w) | (; y = chain_series([T])[1]))
    lengths = [4, 1, 3]
    ys = chain_series(lengths)
    ar = chain_setup(markov_chains(AR_CELLS(), :h) | (; y = ys))
    wander = chain_setup(markov_chains(WANDER(; G = 3), :wander) | (; y = ys))
    for (case, f) in ((walk, function (c)
                # the seed w[1] ~ Normal(0, 2), then steps of SD exp(log_q)
                coef = [0.0; ones(T - 1)]
                drift = zeros(T)
                sd = [2.0; fill(exp(c.log_q), T - 1)]
                restart = [true; falses(T - 1)]
                (; idx = collect(3:2 + T), coef, drift, sd, restart)
            end),
            (ar, function (c)
                # per series h[2:end]: the first reads the fixed seed 0
                coef, drift, sd, restart = Float64[], Float64[], Float64[], Bool[]
                for n in lengths, t in 2:n
                    push!(coef, t == 2 ? 0.0 : c.rho)
                    push!(drift, (1 - c.rho) * c.mu + (t == 2 ? c.rho * 0.0 : 0.0))
                    push!(sd, c.s)
                    push!(restart, t == 2)
                end
                (; idx = collect(5:4 + length(coef)), coef, drift, sd, restart)
            end),
            (wander, function (c)
                coef, drift, sd, restart = Float64[], Float64[], Float64[], Bool[]
                for (j, n) in enumerate(lengths), t in 2:n
                    push!(coef, t == 2 ? 0.0 : 1.0)
                    push!(drift, 0.0)
                    push!(sd, c.wander_sd[j])
                    push!(restart, t == 2)
                end
                (; idx = collect(5:4 + length(coef)), coef, drift, sd, restart)
            end))
        ir = case.ir
        @test length(ir.chains) == 1
        chain = only(ir.chains)
        x = 0.2 .* cos.(1:length(case.u)) .+ 0.1
        c = constrain(case.built.layout, x)
        expected = f(c)
        @test chain.states == expected.idx
        # At the default controls the chain is the model as written.
        @test LDP.logdensity(case.rp, x) == LDP.logdensity(case.problem, x)
        # The innovation frame: each state is its location plus x times its SD.
        chain.phi .= 1.0
        chain.c .= 0.0
        ljac, y = ir(x)
        @test y[expected.idx] ≈ innovation_walk(x, expected.idx, expected.coef,
            expected.drift, expected.sd, expected.restart) rtol = 1e-12
        @test ljac ≈ sum(log, expected.sd) rtol = 1e-12
        # The gradient through the chain's accessors (Enzyme over the frame kernel).
        lp, g = LDP.logdensity_and_gradient(case.rp, x)
        @test lp ≈ LDP.logdensity(case.rp, x)
        @test g ≈ finite_gradient(z -> LDP.logdensity(case.rp, z), x) rtol = 1e-5 atol = 1e-7
        chain.phi .= 0.0
        chain.c .= 1.0
    end
    # A model without marked recurrences gets no chains.
    (; built, plan, problem) = setup()
    @test isempty(adaptive_centering_problem(built, plan, problem, BACKEND;
        cells = (z = (location = :z_location, log_scale = :log_scale),)).reparametrizer.chains)
end

# A walk per cell with a sampled seed: each cell's states are its seed, then
# its steps, and each cell restarts at its seed's law.
const SEEDED_CELLS = @rkppl begin
    s ~ Exponential(1)
    noise ~ Exponential(1)
    @plate for g in eachindex(y)
        @scan begin
            h[1] ~ Normal(0.5, 2)
            for t in 2:length(y[g])
                h[t] ~ Normal(h[t - 1], s)
            end
        end
        y[g] .~ Normal.(h, noise)
    end
end

# The shape of snag clarify-per-cell-9b06bb41: two cells of a walk from a
# fixed zero with unit innovations.
const UNIT_WALKS = @rkppl begin
    @plate for j in eachindex(y)
        @scan begin
            w[1] = 0.0
            for t in 2:T
                innovation ~ Normal(0, 1)
                w[t] = w[t - 1] + innovation
            end
        end
        y[j] .~ Normal.(w, obs_sd)
    end
end

# Three marked walks of different lengths, named so that reading the names
# back from the graph once failed: `w_frame`'s per-state names contain
# `_frame_`, and so did `w`'s frame carry, under the same name; `η` ends in a
# multi-byte character.
const NAMED_WALKS = @rkppl begin
    noise ~ Exponential(1)
    @scan begin
        w_frame[1] ~ Normal(0, 1)
        for t in 2:U
            w_frame[t] ~ Normal(w_frame[t - 1], 0.5)
        end
    end
    @scan begin
        η[1] ~ Normal(0, 1)
        for t in 2:V
            η[t] ~ Normal(η[t - 1], 0.5)
        end
    end
    @scan begin
        w[1] ~ Normal(0, 1)
        for t in 2:T
            w[t] ~ Normal(w[t - 1], 0.5)
        end
    end
    y .~ Normal.(w, noise)
    v .~ Normal.(w_frame, noise)
    r .~ Normal.(η, noise)
end

# The chain's map at controls (phi, c), from WarmupHMC's stated law: state k
# is phi_k * m_k plus its source coordinate times sd_k^(1 - c_k), where m_k is
# drift_k at a restart and coef_k * w_(k-1) + drift_k otherwise; the
# log-Jacobian is sum((1 - c_k) * log(sd_k)).
function chain_map(x, idx, coef, drift, sd, restart, phi, c)
    w = similar(x, length(idx))
    for k in eachindex(idx)
        m = restart[k] ? drift[k] : coef[k] * w[k - 1] + drift[k]
        w[k] = phi[k] * m + x[idx[k]] * sd[k]^(1 - c[k])
    end
    w, sum((1 .- c) .* log.(sd))
end

@testset "a per-cell recurrence is one chain that restarts at each cell" begin
    lengths = [4, 1, 3]
    n = sum(lengths)
    seeded = chain_setup(markov_chains(SEEDED_CELLS(), :h) |
        (; y = chain_series(lengths; seed = 7)))
    chain = only(seeded.ir.chains)
    # Coverage: the states are every packed coordinate but `s` and `noise`.
    names = coordinate_names(seeded.built.layout)
    @test length(chain.states) == n
    @test sort(chain.states) == findall(∉((:s, :noise)), names)
    # What a caller reads before warm-up: one (phi, c) per state, the model
    # as written.
    @test WarmupHMC.reparam_sources(seeded.rp).chains == [(phi = zeros(n), c = ones(n))]
    x = 0.3 .* sin.(1:length(seeded.u)) .+ 0.05
    s = constrain(seeded.built.layout, x).s
    restart = reduce(vcat, [[true; falses(m - 1)] for m in lengths])
    coef = Float64.(.!restart)
    drift = 0.5 .* restart
    sd = ifelse.(restart, 2.0, s)
    starts = cumsum([1; lengths[1:end - 1]])
    cell(g) = chain.states[starts[g]:starts[g] + lengths[g] - 1]
    controls = ((zeros(n), ones(n)), (ones(n), zeros(n)),
        (0.2 .+ 0.6 .* abs.(sin.(1:n)), 0.1 .+ 0.8 .* abs.(cos.(1:n))))
    for (phi, c) in controls
        chain.phi .= phi
        chain.c .= c
        ljac, y = seeded.ir(x)
        w, expected_ljac = chain_map(x, chain.states, coef, drift, sd, restart, phi, c)
        @test y[chain.states] ≈ w rtol = 1e-12
        @test ljac ≈ expected_ljac atol = 1e-12
        # Moving one cell's source coordinates moves that cell's states only.
        for g in eachindex(lengths)
            bumped = copy(x)
            bumped[cell(g)] .+= 0.7
            moved = last(seeded.ir(bumped))
            others = setdiff(chain.states, cell(g))
            @test moved[others] == y[others]
            @test all(moved[cell(g)] .!= y[cell(g)])
        end
        lp, gradient = LDP.logdensity_and_gradient(seeded.rp, x)
        @test lp ≈ LDP.logdensity(seeded.rp, x)
        @test gradient ≈ finite_gradient(q -> LDP.logdensity(seeded.rp, q), x) rtol = 1e-5 atol = 1e-7
    end
    chain.phi .= 0.0
    chain.c .= 1.0
    # Two cells of a walk from a fixed zero: four states each, in one chain.
    toy = chain_setup(markov_chains(UNIT_WALKS(; T = 5, obs_sd = 0.5), :w) |
        (; y = [zeros(5), zeros(5)]))
    @test WarmupHMC.reparam_sources(toy.rp).chains == [(phi = zeros(8), c = ones(8))]
end

@testset "every marked array gets its chain, whatever its name" begin
    ys = [chain_series([n]; seed = k)[1] for (k, n) in enumerate((4, 6, 3))]
    named = chain_setup(markov_chains(NAMED_WALKS(; T = 4, U = 6, V = 3), :w_frame, :η, :w) |
        (; y = ys[1], v = ys[2], r = ys[3]))
    # One chain per marked array, sorted by name: `w`, `w_frame`, `η`.
    @test [length(chain.states) for chain in named.ir.chains] == [4, 6, 3]
    @test sort(reduce(vcat, [chain.states for chain in named.ir.chains])) ==
        findall(!=(:noise), coordinate_names(named.built.layout))
    @test [length(src.phi) for src in WarmupHMC.reparam_sources(named.rp).chains] == [4, 6, 3]
    x = 0.2 .* cos.(1:length(named.u)) .+ 0.1
    @test LDP.logdensity(named.rp, x) == LDP.logdensity(named.problem, x)
end

# Snag rkppl-chain-acce-cc8a8c89: whatever one evaluation of a chain's frame
# costs, a map pays it once per evaluation (four on WarmupHMC before 0.3.11,
# which reads the four accessors one at a time). A chain's frame kernel
# computes that chain's frame alone (with one kernel for every chain, K chains
# cost K times their frames), and a per-cell frame is concatenated into one
# sized vector, not grown under reverse AD.
@testset "a chain's accessors evaluate that chain's frame alone" begin
    ys = [chain_series([n]; seed = k)[1] for (k, n) in enumerate((4, 6, 3))]
    named = chain_setup(markov_chains(NAMED_WALKS(; T = 4, U = 6, V = 3), :w_frame, :η, :w) |
        (; y = ys[1], v = ys[2], r = ys[3]))
    x = 0.2 .* cos.(1:length(named.u)) .+ 0.1
    for chain in named.ir.chains
        # Each role reads one family of the chain's own frame: one value per
        # state, and the initial location is the first state's drift.
        for role in (chain.log_scale, chain.coefficient, chain.drift)
            @test length(role(x)) == length(chain.states)
        end
        @test chain.initial(x) == first(chain.drift(x))
    end
    # The cells' frames, one vector per cell (empty cells included), in order.
    cells = [collect(1.0:n) for n in (300, 1, 0, 700)]
    flat = ReactiveKernelsPPL._centering_values(cells)
    @test flat == reduce(vcat, cells)
    @test ReactiveKernelsPPL._centering_values(Vector{Float64}[]) == Float64[]
    flat_bytes(v) = @allocated ReactiveKernelsPPL._centering_values(v)
    flat_bytes(cells)
    @test flat_bytes(cells) <= 8 * length(flat) + 256
end

# A chain's four accessors are `SharedAccessor`s of its frame kernel, which
# WarmupHMC 0.3.11 evaluates once per chain for all of them (WarmupHMC snag
# markovchain-acce-da401817); earlier WarmupHMC calls each accessor on its own.
# Each chain's kernel is counted on its own, with every chain moved off the
# model as written so that the maps read their accessors.
@testset "a chain's frame kernel runs once per map, inverse and log density" begin
    ys = [chain_series([n]; seed = k)[1] for (k, n) in enumerate((4, 6, 3))]
    named = chain_setup(markov_chains(NAMED_WALKS(; T = 4, U = 6, V = 3), :w_frame, :η, :w) |
        (; y = ys[1], v = ys[2], r = ys[3]))
    p = ReactiveKernelsPPL._centering_cells(named.built, named.plan, (;);
        u0 = nothing, on_error = nothing)
    counted = [CountedKernel(record.kernel, Ref(0)) for record in p.chains]
    observed = EXT._centering_reparametrization(p.kernel, p.records,
        EXT._centering_chains([merge(record, (; kernel))
            for (record, kernel) in zip(p.chains, counted)]))
    rp = WarmupHMC.ReparametrizedProblem(observed, named.problem, BACKEND)
    for ir in (observed, named.ir), chain in ir.chains
        chain.phi .= 0.5
        chain.c .= 0.5
    end
    x = 0.2 .* cos.(1:length(named.u)) .+ 0.1
    calls() = [kernel.calls[] for kernel in counted]
    reset!() = foreach(kernel -> kernel.calls[] = 0, counted)

    # The counted map is the map: same values and gradients as the problem
    # `adaptive_centering_problem` built, and the gradient is the density's.
    value, gradient = LDP.logdensity_and_gradient(rp, x)
    @test value == LDP.logdensity(named.rp, x)
    @test gradient ≈ last(LDP.logdensity_and_gradient(named.rp, x)) rtol = 1e-12
    @test gradient ≈ finite_gradient(q -> LDP.logdensity(named.rp, q), x) rtol = 1e-5 atol = 1e-7

    if pkgversion(WarmupHMC) >= v"0.3.11"
        reset!()
        _, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(x), observed, x)
        @test calls() == [1, 1, 1]
        reset!()
        _, back = WarmupHMC.with_logabsdet_jacobian!(copy(mapped),
            WarmupHMC.InverseFunctions.inverse(observed), mapped)
        @test calls() == [1, 1, 1]
        @test back ≈ x
        reset!()
        LDP.logdensity(rp, x)
        @test calls() == [1, 1, 1]
        # One value pass and one reverse pass at most.
        reset!()
        LDP.logdensity_and_gradient(rp, x)
        @test all(n -> 1 <= n <= 2, calls())
    end
end

# The shape of snag adaptive-centeri-230d5f0a: a log-normal effect
# `exp.(m .+ s .* z)` with a positive spread `s`, a second effect whose
# natural centre is bound data plus the first, and a walk per index whose step
# SD reads latents no cell selects. The endpoints are definitions `merge`
# appends, so the model text stays as authored.
const STATIONS = @rkppl begin
    m ~ Normal(0, 1)
    s ~ Exponential(s_prior)
    z[1:J] .~ Normal.(0, 1)
    effect = exp.(m .+ s .* z)
    a[1:J] .~ Normal.(0, 1)
    other = a_mean .+ a_sd .* a
    lw_mean ~ Normal(-1, 0.5)
    lw_spread ~ Exponential(0.5)
    zw[1:J] .~ Normal.(0, 1)
    wander_sd = exp.(lw_mean .+ lw_spread .* zw)
    noise ~ Exponential(1)
    @plate for j in eachindex(y)
        @scan begin
            wander[1] = 0.0
            for t in 2:length(y[j])
                wander_innovation ~ Normal(0, 1)
                wander[t] = wander[t - 1] + wander_sd[j] * wander_innovation
            end
        end
        y[j] .~ Normal.(effect[j] + other[j] .+ wander, noise)
    end
end

const STATION_CENTRES = quote
    log_s = log(s)
    a_centre = a_mean .+ effect
    log_a_sd = log(a_sd)
end

@testset "appended endpoints centre cells beside a chain in one call" begin
    lengths = [4, 2, 3]
    J = length(lengths)
    y = [series .+ 1.0 for series in chain_series(lengths)]
    data = (; J, s_prior = 1.0, a_mean = [0.1, -0.2, 0.3], a_sd = 0.5)
    base_plan = markov_chains(STATIONS(; data...), :wander) | (; y)
    plan = markov_chains(merge(STATIONS, STATION_CENTRES), :wander)(; data...) | (; y)
    base, built = build_kernel(base_plan), build_kernel(plan)
    @test coordinate_names(built.layout) == coordinate_names(base.layout)
    u = 0.1 .* sin.(1:built.layout.total)
    base_problem = prepare_sampler(base, base_plan, u; backend = BACKEND)
    problem = prepare_sampler(built, plan, u; backend = BACKEND)
    # Definitions only the cells read leave the sampler's program as it was:
    # the two differ in generated-name counters only.
    program(q) = replace(string(code_expr(q.kernel)), r"#[0-9]+" => "#N")
    @test program(problem) == program(base_problem)
    @test !any(n -> occursin(Regex("\\b$n\\b"), program(problem)),
        ("log_s", "a_centre", "log_a_sd"))
    @test sampler_value_and_gradient!(problem, similar(u), u) ==
          sampler_value_and_gradient!(base_problem, similar(u), u)

    cells = (z = (location = :m, log_scale = :log_s),
        a = (location = :a_centre, log_scale = :log_a_sd))
    rp = adaptive_centering_problem(built, plan, problem, BACKEND; cells, u0 = u)
    _, p = map_for(built, plan, cells; u0 = u)
    # `a_centre` reads `z` through `effect`: `a` is the second level.
    @test Dict(r.name => r.stage for r in p.records) == Dict(:z => 1, :a => 2)
    chain = only(rp.reparametrizer.chains)
    entries = Dict(e.name => e for e in built.layout.entries)
    block(n) = entries[n].offset .+ (0:entries[n].size-1)
    zi, ai = block(:z), block(:a)
    @test length(chain.states) == sum(lengths .- 1)
    @test isempty(intersect(chain.states, [zi; ai]))
    @test LDP.logdensity(rp, u) == LDP.logdensity(problem, u)
    for c in (0.3, 1.0)
        chosen = map(cell -> merge(cell, (; source = c)), cells)
        r = adaptive_centering_problem(built, plan, problem, BACKEND; cells = chosen, u0 = u)
        x = 0.2 .* cos.(1:length(u)) .+ 0.05
        v = constrain(built.layout, x)
        expected = copy(x)
        expected[zi] .= (x[zi] .- c * v.m) .* exp(-c * log(v.s))
        centre = data.a_mean .+ exp.(v.m .+ v.s .* expected[zi])
        expected[ai] .= (x[ai] .- c .* centre) .* exp(-c * log(data.a_sd))
        jac, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(x), r.reparametrizer, x)
        @test mapped ≈ expected rtol = 1e-12
        @test jac ≈ -c * J * (log(v.s) + log(data.a_sd)) rtol = 1e-12
        @test LDP.logdensity(r, x) ≈ LDP.logdensity(problem, expected) + jac rtol = 1e-12
        value, gradient = LDP.logdensity_and_gradient(r, x)
        @test value ≈ LDP.logdensity(r, x)
        @test gradient ≈ finite_gradient(q -> LDP.logdensity(r, q), x) rtol = 1e-5 atol = 1e-7
    end
end

@testset "markov_chains refusals" begin
    err(f) = try
        f()
        "no error"
    catch e
        sprint(showerror, e)
    end
    y = chain_series([4])[1]
    @test occursin("already lowered", err(() -> markov_chains(WALK(; T = 4) | (; y), :w)))
    @test occursin("no top-level `@scan`", err(() -> markov_chains(WALK(; T = 4), :q) | (; y)))
    @test occursin("integrated out", err(() -> markov_chains(marginalize(WALK(; T = 4), :w), :w)))
    nonlinear = RKPPLModel(quote
        s ~ Exponential(1)
        @scan begin
            w[1] ~ Normal(0, 1)
            for t in 2:T
                w[t] ~ Normal(tanh(w[t - 1]), s)
            end
        end
        y .~ Normal.(w, 1)
    end, @__MODULE__)
    msg = err(() -> markov_chains(nonlinear(; T = 4), :w) | (; y))
    @test occursin("markov_chains(`w`)", msg) && occursin("is not linear", msg)
end

# ── The in-graph chart of `jax_source(built, plan; cells)` (todo 1ysve2w) ───
#
# WarmupHMC's reparametrized problem at `source = c` and `target = t` is the
# existing reference implementation of the chart `jax_source` emits with
# `cells` at chart value `c`: WarmupHMC maps its sampler coordinates `q` to
# the model's by `m = t*loc + (q - c*loc) * exp((t - c)*ls)` and adds
# `sum((t - c)*ls)`, which is the chart's `m = t*loc + exp(t*ls)*(q -
# c*loc)*exp(-c*ls)` and chart term. The oracle (chart_oracle.jl) is written
# from public queries alone; these checks validate it against that reference.

include(joinpath(@__DIR__, "..", "chart_oracle.jl"))

# The grouped regression measured in brief `if3cfb`.
const GROUPED = @rkppl begin
    beta[1:K] .~ Normal.(0, 1)
    log_tau ~ Normal(0, 1)
    sigma ~ Exponential(1)
    z[1:J] .~ Normal.(0, 1)
    z_location = X * beta
    z_log_scale = log_tau
    effect = z_location .+ exp(log_tau) .* z
    y .~ Normal.(effect[g], sigma)
end

function grouped_setup(J = 5, K = 2, N = 12)
    X = [sin(i + 2j) for i in 1:J, j in 1:K]
    g = [mod1(3i, J) for i in 1:N]
    plan = GROUPED(; J, K, X, g) | (; y = collect(range(-0.6, 0.9; length = N)))
    built = build_kernel(plan)
    layout = assign_layout(plan)
    u = 0.1 .* sin.(1:layout.total)
    (; built, plan, layout, u, problem = prepare_sampler(built, plan, u; backend = BACKEND))
end

function matrix_setup()
    plan = MATRIX(; M = 2, N = 3, offsets = [0.1 0.3 0.5; 0.2 0.4 0.6],
        scales = [0.7 1.1 1.5; 0.9 1.3 1.7], mu_sd = 2.0, se = 0.8) |
        (; y = [0.3 -0.1 0.2; 0.0 0.4 -0.3])
    built = build_kernel(plan)
    layout = assign_layout(plan)
    u = 0.1 .* cos.(1:layout.total)
    (; built, plan, layout, u, problem = prepare_sampler(built, plan, u; backend = BACKEND))
end

# Each case: its setup, cells in the chart grammar (no `source`), and chart
# values per cell. Targets are set per case below. Built once for the
# testsets below.
const CHART_CASES = Ref{Any}(nothing)
chart_cases() = CHART_CASES[] === nothing ? (CHART_CASES[] = build_chart_cases()) :
    CHART_CASES[]
function build_chart_cases()
    simple = setup()
    nested = nested_setup()
    shared = shared_setup()
    grid = (0.0, 0.3, 1.0)
    uniform(cells) = [NamedTuple{keys(cells)}(ntuple(_ -> c, length(cells))) for c in grid]
    cases = Any[]
    for cells in ((z = (location = :z_location, log_scale = :log_scale),),
                  (t = (location = :t_location, log_scale = :log_scale),),
                  (z = (location = 0.0, log_scale = :log_scale),),
                  (z = (location = 0.0, log_scale = 0.2),),
                  (t = (location = :t_location, log_scale = :log_scale),
                   z = (location = :z_location, log_scale = :log_scale)))
        push!(cases, ("simple $(keys(cells))", simple, cells,
            [uniform(cells); length(cells) == 2 ? [(t = 0.3, z = 1.0), (t = 1.0, z = 0.0)] : []]))
    end
    hierarchy = (z_g = (location = :mu, log_scale = :log_tau_g),
                 z_u = (location = :unit_location, log_scale = :log_tau_u))
    push!(cases, ("nested", nested, hierarchy,
        [(z_g = cg, z_u = cu) for cg in grid for cu in grid]))
    m = matrix_setup()
    cells = (z = (location = :location, log_scale = :log_scale),)
    push!(cases, ("matrix", m, cells, uniform(cells)))
    for node in (:location, :array_location)
        cells = (z = (location = node, log_scale = :log_scale),)
        push!(cases, ("shared $node", shared, cells, uniform(cells)))
    end
    gr = grouped_setup()
    cells = (z = (location = :z_location, log_scale = :z_log_scale),)
    push!(cases, ("grouped regression", gr, cells, uniform(cells)))
    cases
end

# WarmupHMC's problem at `source = chart[cell]` and `target = t`.
adaptive_at(s, cells, t, chart) = adaptive_centering_problem(s.built, s.plan, s.problem,
    BACKEND; cells = NamedTuple{keys(cells)}(Tuple(merge(cells[k], (; target = t,
        source = chart[k])) for k in keys(cells))), u0 = s.u)

targeted(cells, t) = map(cell -> merge(cell, (; target = t)), cells)
chart_points(s) = (s.u, s.u .+ 0.05, 0.3 .* cos.(1:length(s.u)))

@testset "the chart oracle equals adaptive_centering_problem at source = c" begin
    # The largest differences seen, reported once at the end.
    worst = Dict(:density => 0.0, :map => 0.0, :jacobian => 0.0, :gradient => 0.0)
    record!(; seen...) = foreach(((k, v),) -> worst[k] = max(worst[k], v), pairs(seen))
    @testset "$label, t = $t" for (label, s, cells, charts) in chart_cases(), t in (0.0, 1.0)
        o = chart_oracle(s.built, s.plan, targeted(cells, t))
        for chart in charts
            rp = adaptive_at(s, cells, t, chart)
            for q in chart_points(s)
                r = oracle_chart(o, q, chart)
                value = LDP.logdensity(rp, q)
                @test value ≈ r.log_density rtol = 1e-12
                jac, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(q), rp.reparametrizer, q)
                @test mapped ≈ r.u rtol = 1e-12
                @test jac ≈ r.jacobian rtol = 1e-12 atol = 1e-12
                record!(density = abs(value - r.log_density) / abs(r.log_density),
                    map = maximum(abs.(mapped .- r.u)), jacobian = abs(jac - r.jacobian))
            end
            # WarmupHMC's ordinary-AD gradient against finite differences of the oracle.
            q = s.u .+ 0.05
            gradient = last(LDP.logdensity_and_gradient(rp, q))
            reference = chart_fd_gradient(oracle_density(o, chart), q)
            @test chart_gradient_error(gradient, reference) < 1e-6
            record!(gradient = chart_gradient_error(gradient, reference))
        end
    end
    @info "chart oracle vs adaptive_centering_problem: largest relative density " *
        "difference $(worst[:density]), largest map difference $(worst[:map]), largest " *
        "chart-term difference $(worst[:jacobian]), largest scaled gradient difference " *
        "(oracle by central differences) $(worst[:gradient])"
end

@testset "the chart oracle at c = t is the model's sampler" begin
    @testset "$label, t = $t" for (label, s, cells, _) in chart_cases(), t in (0.0, 0.3, 1.0)
        o = chart_oracle(s.built, s.plan, targeted(cells, t))
        chart = NamedTuple{keys(cells)}(ntuple(_ -> t, length(cells)))
        for q in chart_points(s)
            r = oracle_chart(o, q, chart)
            @test r.u ≈ q rtol = 1e-12
            @test r.jacobian == 0
            @test r.log_density ≈ LDP.logdensity(s.problem, q) rtol = 1e-12
        end
    end
end

@testset "the charted program equals adaptive_centering_problem at source = c" begin
    chart_implemented() || error(CHART_NOT_IMPLEMENTED)
    @testset "$label, t = $t" for (label, s, cells, charts) in chart_cases(), t in (0.0, 1.0)
        n = native_chart(s.built, s.plan, targeted(cells, t); u0 = s.u)
        for chart in charts
            rp = adaptive_at(s, cells, t, chart)
            for q in chart_points(s)
                @test native_chart_value(n, :log_density, q, chart) ≈
                    LDP.logdensity(rp, q) rtol = 1e-12
                _, mapped = WarmupHMC.with_logabsdet_jacobian!(copy(q), rp.reparametrizer, q)
                @test native_chart_value(n, :to_model, q, chart) ≈ mapped rtol = 1e-12
            end
            q = s.u .+ 0.05
            value, gradient = native_chart_gradient(n, q, chart)
            reference_value, reference = LDP.logdensity_and_gradient(rp, q)
            @test value ≈ reference_value rtol = 1e-12
            @test chart_gradient_error(gradient, reference) < 1e-10
        end
    end
end


# A cell on a latent whose support transform acts elementwise (decision
# 103ymqi): its location and log-scale are on the packed scale, so the
# reparametrized problem equals that of the model written on that scale,
# which has the same packed coordinates and density.
const POSITIVE = @rkppl begin
    mu ~ Normal(0, 1)
    sd ~ HalfNormal(1)
    level[1:J] .~ LogNormal.(mu, sd)
    w ~ Gamma(2, 1)
    s ~ HalfNormal(1)
    log_sd = log(sd)
    y .~ Normal.(level[g] .* x .+ w, s)
end
const POSITIVE_LOG_SCALE = @rkppl begin
    mu ~ Normal(0, 1)
    sd ~ HalfNormal(1)
    log_level[1:J] .~ Normal.(mu, sd)
    level = exp.(log_level)
    w ~ Gamma(2, 1)
    s ~ HalfNormal(1)
    log_sd = log(sd)
    y .~ Normal.(level[g] .* x .+ w, s)
end

@testset "a cell on a positive latent equals its log-scale rewrite" begin
    data, obs = (; J = 4, g = [mod1(3i, 4) for i in 1:25], x = cos.(1:25)), (; y = sin.(1:25))
    pa, pb = POSITIVE(; data...) | obs, POSITIVE_LOG_SCALE(; data...) | obs
    ba, bb = build_kernel(pa), build_kernel(pb)
    u = 0.2 .* sin.(1:ba.layout.total)
    probA = prepare_sampler(ba, pa, u; backend = BACKEND)
    probB = prepare_sampler(bb, pb, u; backend = BACKEND)
    @test LDP.logdensity(probA, u) ≈ LDP.logdensity(probB, u) rtol = 1e-12
    for (target, source) in ((1.0, 0.0), (1.0, 0.4), (0.0, 1.0))
        ra = adaptive_centering_problem(ba, pa, probA, BACKEND;
            cells = (level = (location = :mu, log_scale = :log_sd, target, source),))
        rb = adaptive_centering_problem(bb, pb, probB, BACKEND;
            cells = (log_level = (location = :mu, log_scale = :log_sd, target, source),))
        for q in (u, u .+ 0.1)
            va, ga = LDP.logdensity_and_gradient(ra, q)
            vb, gb = LDP.logdensity_and_gradient(rb, q)
            @test va ≈ vb rtol = 1e-12
            @test ga ≈ gb rtol = 1e-10
        end
    end
end

end
