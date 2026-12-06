using Test, ReactiveKernelsPPL, ReactiveKernels, DifferentiationInterface, Enzyme
using Distributions: BetaBinomial, Normal, LogNormal, logpdf

@testset "one-axis arithmetic producers and an internal indexed read" begin
    model = @rkppl begin
        a ~ Normal(0, 2)
        raw[1:J] .~ Normal.(0, 1)
        b[1:2] .~ Normal.(0, 1)
        alpha = a .+ raw
        mu = alpha[idx] .+ b[1] .* x .+ b[2] .* z
        y .~ Normal.(mu, 1)
    end
    for idx in (Int[], [2], [1, 3, 1, 2, 3, 1])
        n = length(idx)
        x = [0.2 + 0.1i for i in 1:n]
        z = [-0.3 + 0.15i for i in 1:n]
        y = [0.1 + 0.12i for i in 1:n]
        saved = deepcopy((idx, x, z, y))
        plan = model(; J=3, idx, x, z) | (; y)
        built = build_kernel(plan)
        code = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(plan, built.layout))))
        @test occursin("alpha = plate(", code)
        @test occursin(r"_rkppl_synth_\d+ = ReactiveKernels\._readonly_gather\(alpha, idx\)", code)
        @test occursin("ReactiveKernels._readonly_gather(alpha, idx)", code)
        @test occursin("_ppl_offset_mu = plate(", code)

        a, raw, b = 0.25, [-0.2, 0.4, 0.1], [0.3, -0.15]
        u = unconstrain(built.layout, (; a, raw, b))
        q = prepare_query(built, plan, :sampler)
        sampler = prepare_sampler(built, plan, u;
            backend=AutoEnzyme(; mode=Enzyme.Reverse))
        gradient = similar(u)
        value, _ = sampler_value_and_gradient!(sampler, gradient, u)
        location = (a .+ raw)[idx] .+ b[1] .* x .+ b[2] .* z
        logunit(v) = -0.5v^2 - 0.5log(2pi)
        expected = logunit(a/2) - log(2) + sum(logunit, raw) +
            sum(logunit, b) + sum(logunit.(y .- location))
        @test value ≈ expected rtol=1e-12
        @test q(u) ≈ expected rtol=1e-12
        for k in eachindex(u)
            h = 1e-6
            up, down = copy(u), copy(u)
            up[k] += h
            down[k] -= h
            @test gradient[k] ≈ (q(up) - q(down))/(2h) atol=2e-6
        end
        @test (idx, x, z, y) == saved
    end
end

@testset "numeric concatenation feeds a read-only observation gather" begin
    model = @rkppl begin
        raw[1:3] .~ Normal.(0, 1)
        scale ~ Normal(0, 1)
        beta = vcat(raw, -sum(raw))
        eta = scale .* x .- beta[idx]
        y .~ BernoulliLogit.(eta)
    end
    logbernoulli(y, eta) = y == 1 ? -log1p(exp(-eta)) : -log1p(exp(eta))
    lognormal(x) = -0.5x^2 - 0.5log(2pi)
    for idx in (Int[], [4], [2, 4, 1, 4, 3, 2])
        x = [0.1i for i in eachindex(idx)]
        y = Int[isodd(i) for i in eachindex(idx)]
        saved = deepcopy((idx, x, y))
        plan = model(; idx, x) | (; y)
        built = build_kernel(plan)
        source = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(plan, built.layout))))
        @test occursin("beta =", source)
        @test occursin("ReactiveKernels._readonly_gather(beta, idx)", source)
        raw, scale = [0.2, -0.4, 0.1], 0.3
        u = collect(Float64, unconstrain(built.layout, (; raw, scale)))
        sampler = prepare_sampler(built, plan, u;
            backend=AutoEnzyme(; mode=Enzyme.Reverse))
        gradient = similar(u)
        value, _ = sampler_value_and_gradient!(sampler, gradient, u)
        beta = [raw; -sum(raw)]
        eta = scale .* x .- beta[idx]
        expected = sum(lognormal, raw; init=0.0) + lognormal(scale) +
            sum(logbernoulli.(y, eta); init=0.0)
        @test value ≈ expected rtol=1e-12
        @test (idx, x, y) == saved
        for k in eachindex(u)
            up, down = copy(u), copy(u)
            up[k] += 1e-6
            down[k] -= 1e-6
            @test gradient[k] ≈ (sampler(up) - sampler(down))/2e-6 atol=2e-6
        end
    end
end

@testset "two generated county gathers fuse into the likelihood" begin
    model = @rkppl begin
        alpha_raw[1:J] .~ Normal.(0, 1)
        beta_raw[1:J] .~ Normal.(0, 1)
        mu_alpha ~ Normal(0, 10)
        mu_beta ~ Normal(0, 10)
        sigma ~ HalfNormal(1)
        alpha = mu_alpha .+ alpha_raw
        beta = mu_beta .+ beta_raw
        mu = alpha[idx] .+ x .* beta[idx]
        y .~ Normal.(mu, sigma)
    end
    named_gathers = @rkppl begin
        alpha_raw[1:J] .~ Normal.(0, 1)
        beta_raw[1:J] .~ Normal.(0, 1)
        mu_alpha ~ Normal(0, 10)
        mu_beta ~ Normal(0, 10)
        sigma ~ HalfNormal(1)
        alpha = mu_alpha .+ alpha_raw
        beta = mu_beta .+ beta_raw
        selected_alpha = alpha[idx]
        selected_beta = beta[idx]
        mu = selected_alpha .+ x .* selected_beta
        y .~ Normal.(mu, sigma)
    end
    for idx in (Int[], [2], [2, 1, 3, 2, 3, 1])
        x = [0.2 - 0.07i for i in eachindex(idx)]
        y = [-0.1 + 0.09i for i in eachindex(idx)]
        saved = deepcopy((idx, x, y))
        plan = model(; J=3, idx, x) | (; y)
        reference = named_gathers(; J=3, idx, x) | (; y)
        built = build_kernel(plan)
        reference_built = build_kernel(reference)
        @test coordinate_names(built.layout) == coordinate_names(reference_built.layout)
        params = (; alpha_raw=[-0.2, 0.4, 0.1], beta_raw=[0.3, -0.15, 0.25],
            mu_alpha=0.25, mu_beta=-0.35, sigma=1.1)
        u = collect(Float64, unconstrain(built.layout, params))
        unchanged_u = copy(u)
        backend = AutoEnzyme(; mode=Enzyme.Reverse)
        sampler = prepare_sampler(built, plan, u; backend)
        control = prepare_sampler(reference_built, reference, u; backend)
        gradient, control_gradient = similar(u), similar(u)
        value, _ = sampler_value_and_gradient!(sampler, gradient, u)
        control_value, _ = sampler_value_and_gradient!(control, control_gradient, u)
        @test value ≈ control_value rtol=1e-12
        @test gradient ≈ control_gradient rtol=1e-12 atol=1e-12
        @test (idx, x, y) == saved
        @test u == unchanged_u

        source = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(plan, built.layout))))
        @test occursin(r"_rkppl_synth_\d+ = plate\(", source)
        @test occursin("ReactiveKernels._readonly_gather(beta, idx)", source)
        emitted = sprint(show, Base.remove_linenums!(deepcopy(code_expr(sampler.kernel))))
        if !isempty(idx)
            @test length(collect(eachmatch(r"_plate_similar_output", emitted))) == 2
        end
    end
end

@testset "an authored indexed array may borrow read-only storage" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        raw[1:3] .~ Normal.(0, 1)
        alpha = a .+ raw
        selected = alpha[idx]
        mu = selected .+ x
        y .~ Normal.(mu, 1)
    end
    plan = model(; idx=[1, 3, 1], x=[0.2, 0.4, 0.6]) | (; y=[0.1, 0.2, 0.3])
    built = build_kernel(plan)
    code = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(plan, built.layout))))
    @test occursin("selected = ReactiveKernels._readonly_gather(alpha, idx)", code)
end

_pointwise_primal_bytes(q, u) = @allocated q(u)
_pointwise_reverse_bytes(q, g, u) = @allocated sampler_value_and_gradient!(q, g, u)

@testset "nonlinear pointwise producer fuses into a likelihood plate" begin
    model = @rkppl begin
        effects[1:3] .~ Normal.(0, 1)
        scale ~ LogNormal(0, 0.5)
        power ~ LogNormal(0, 0.5)
        mu = effects[idx] .* exp.(-((x ./ scale) .^ power))
        y .~ Normal.(mu, 1.2)
    end
    bytes = Int[]
    for n in (5, 55)
        idx = mod1.(1:n, 3)
        x = [0.2 + 0.03i for i in 1:n]
        y = [-0.4 + 0.02i for i in 1:n]
        saved = deepcopy((idx, x, y))
        plan = model(; idx, x) | (; y)
        built = build_kernel(plan)
        source = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(plan, built.layout))))
        @test occursin("mu = plate(", source)
        @test occursin("ReactiveKernels._readonly_gather(effects, idx)", source)
        u = collect(unconstrain(built.layout,
            (; effects = [-0.2, 0.3, 0.1], scale = 1.1, power = 1.4)))
        query = prepare_sampler(built, plan, u;
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        gradient = similar(u)
        oracle(v) = begin
            c = constrain(built.layout, v)
            mean = c.effects[idx] .* exp.(-((x ./ c.scale) .^ c.power))
            sum(logpdf(Normal(0, 1), effect) for effect in c.effects; init = 0.0) +
                logpdf(LogNormal(0, 0.5), c.scale) +
                logpdf(LogNormal(0, 0.5), c.power) +
                sum(logpdf(Normal(mean[i], 1.2), y[i]) for i in eachindex(y); init = 0.0) +
                log(c.scale) + log(c.power)
        end
        value, _ = sampler_value_and_gradient!(query, gradient, u)
        @test value ≈ oracle(u) rtol = 1e-12
        @test query(u) ≈ value rtol = 1e-12
        for k in eachindex(u)
            up, down = copy(u), copy(u)
            up[k] += 1e-6
            down[k] -= 1e-6
            @test gradient[k] ≈ (oracle(up) - oracle(down)) / 2e-6 atol = 2e-6
        end
        @test (idx, x, y) == saved
        emitted = sprint(show, Base.remove_linenums!(deepcopy(code_expr(query.kernel))))
        @test !occursin(r"\bmu = \(__callables__\[", emitted)
        push!(bytes, _pointwise_primal_bytes(query.kernel, u))
    end
    @test bytes[2] - bytes[1] <= 64
end

@testset "direct parameter gathers share read-only views with queries" begin
    model = @rkppl begin
        center ~ Normal(0, 2)
        effects[1:J] .~ Normal.(center, 1)
        slope[1:2] .~ Normal.(0, 1)
        mu = effects[idx] .+ slope[1] .* x .+ slope[2] .* z
        y .~ Normal.(mu, 1)
    end
    sizes = Int[]
    loops = Int[]
    for idx in (Int[], [2], [3, 1, 3, 2, 1, 3], mod1.(1:128, 3))
        n = length(idx)
        x, z, y = [0.1i for i in 1:n], [-0.05i for i in 1:n], [0.2i for i in 1:n]
        saved = deepcopy((idx, x, z, y))
        plan = model(; J=3, idx, x, z) | (; y)
        built = build_kernel(plan)
        source = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(plan, built.layout))))
        @test occursin("ReactiveKernels._readonly_gather(effects, idx)", source)
        gather = only(d for d in plan.derived if d.expr == :(effects[idx]))
        @test occursin("$(gather.name) = ReactiveKernels._readonly_gather(effects, idx)", source)
        @test only(e for e in built.layout.entries if e.name === :effects).offset > 1
        query = ReactiveKernelsPPL._prepare_wants(built, plan, (gather.name, :posterior))
        q = prepare_query(built, plan, :sampler)
        u = collect(unconstrain(built.layout,
            (; center=0.3, effects=[-0.2, 0.4, 0.1], slope=[0.15, -0.25])))
        sampler = prepare_sampler(built, plan, u;
            backend=AutoEnzyme(; mode=Enzyme.Reverse))
        gradient = similar(u)
        for shift in (0.0, 0.2)
            point = u .+ shift
            unchanged = copy(point)
            center, effects, slope = 0.3 + shift, [-0.2, 0.4, 0.1] .+ shift,
                [0.15, -0.25] .+ shift
            location = effects[idx] .+ slope[1] .* x .+ slope[2] .* z
            logunit(v) = -0.5v^2 - 0.5log(2pi)
            expected = logunit(center/2) - log(2) + sum(logunit, effects .- center) +
                sum(logunit, slope) + sum(logunit, y .- location; init=0.0)
            value, _ = sampler_value_and_gradient!(sampler, gradient, point)
            @test value ≈ expected rtol=1e-12
            selected, queried_value = Base.invokelatest(query, point)
            @test selected isa SubArray
            @test selected == effects[idx]
            @test isempty(idx) || Base.mightalias(selected, point)
            @test queried_value ≈ value rtol=1e-12
            @test point == unchanged
            @test (idx, x, z, y) == saved
            for k in eachindex(point)
                up, down = copy(point), copy(point)
                up[k] += 1e-6
                down[k] -= 1e-6
                @test gradient[k] ≈ (q(up) - q(down))/2e-6 rtol=2e-6 atol=2e-6
            end
        end
        if n > 1
            emitted = sprint(show, Base.remove_linenums!(deepcopy(code_expr(sampler.kernel))))
            push!(sizes, length(collect(eachmatch(r"_plate_similar_output", emitted))))
            push!(loops, length(collect(eachmatch(r"for ", emitted))))
            @test _pointwise_primal_bytes(sampler.kernel, u) == 0
            @test _pointwise_reverse_bytes(sampler, gradient, u) == 0
        end
    end
    @test sizes == [0, 0]
    @test loops[1] == loops[2] > 0
    for idx in ([0], [4])
        # Invalid positional gathers are rejected at binding, before evaluation.
        @test_throws ContractValidationError model(; J=3, idx, x=[0.2], z=[0.3]) | (; y=[0.1])
    end
end

@testset "gather substitution commits only with a recognized consumer" begin
    model = @rkppl begin
        effects[1:3] .~ Normal.(0, 1)
        mu = effects[idx] .+ x
        y .~ Normal.(mu, 1)
    end
    plan = model(; idx=[3, 1, 3], x=[0.2, 0.4, 0.6]) | (; y=[0.1, 0.2, 0.3])
    layout = assign_layout(plan)
    raw = ReactiveKernelsPPL._kernel_expr_latest(plan, layout)
    gather = only(d for d in plan.derived if d.expr == :(effects[idx]))
    name = gather.name
    for use in (:(identity($name)), :($name .+ unknown), :($name .+ x))
        def = deepcopy(raw)
        consumer = only(st for st in def.args[2].args if Meta.isexpr(st, :(=), 2) &&
            ReactiveKernelsPPL._pointwise_occurrences(st.args[2], name) > 0)
        consumer.args[2] = use
        if use == :($name .+ x)
            # An array recovered from a query container still has a concrete
            # representation. The arithmetic use may independently borrow.
            append!(def.args[2].args, [:(grouped = ($name,)),
                :(extracted = grouped[1]), :(extra = typeof(extracted))])
        end
        actual = ReactiveKernelsPPL._pointwise_arithmetic_plates(plan, def)
        text = sprint(show, actual)
        @test occursin("$name = effects[idx]", text)
        @test occursin("_readonly_gather", text) == (use == :($name .+ x))
    end
end

@testset "authored names do not restrict read-only gathers" begin
    model = @rkppl begin
        effects[1:3] .~ Normal.(0, 1)
        _rkppl_synth_7 = effects[idx]
        mu = _rkppl_synth_7 .+ x
        y .~ Normal.(mu, 1)
    end
    plan = model(; idx=[3, 1, 3], x=[0.2, 0.4, 0.6]) | (; y=[0.1, 0.2, 0.3])
    built = build_kernel(plan)
    source = sprint(show, kernel_expr(plan, built.layout))
    @test occursin("_rkppl_synth_7 = ReactiveKernels._readonly_gather(effects, idx)", source)
    query = ReactiveKernelsPPL._prepare_wants(built, plan, :_rkppl_synth_7)
    u = [-0.1, 0.2, 0.3]
    selected = Base.invokelatest(query, u)
    @test selected == u[[3, 1, 3]]
    @test selected isa SubArray
    @test Base.mightalias(selected, u)
end

@testset "read-only contiguous slice gather keeps bounds and offset" begin
    packed = [99.0, 98.0, 1.0, 2.0, 3.0, 97.0]
    block = view(packed, 3:5)
    for idx in (Int[], [2], [3, 1, 3])
        saved = copy(idx)
        selected = ReactiveKernels._readonly_gather(block, idx)
        @test selected == block[idx]
        @test parent(selected) === block
        @test idx == saved
    end
    # Invalid reads must retain Julia's BoundsError; in particular, index 0
    # must not be offset into the preceding packed parameter.
    for idx in ([0], [-1], [4], [1, 4, 2])
        @test_throws BoundsError ReactiveKernels._readonly_gather(block, idx)
    end
    @test packed == [99.0, 98.0, 1.0, 2.0, 3.0, 97.0]
end

_gather_vector_only(x::Vector{Float64}) = 2 .* x

@testset "named gathers with several consumers and representation boundaries" begin
    model = @rkppl begin
        effects[1:3] .~ Normal.(0, 1)
        selected = effects[idx]
        left = selected .+ x
        right = selected .* z
        mu = left .+ right
        y .~ Normal.(mu, 1)
    end
    concrete = @rkppl begin
        effects[1:3] .~ Normal.(0, 1)
        selected = effects[idx]
        alias = selected
        transformed = _gather_vector_only(alias)
        mu = transformed .+ x
        y .~ Normal.(mu, 1)
    end
    idx, x, z, y = [3, 1, 3], [0.2, 0.4, 0.6], [-0.1, 0.2, -0.3], [0.1, 0.2, 0.3]
    plan = model(; idx, x, z) | (; y)
    built = build_kernel(plan)
    source = sprint(show, kernel_expr(plan, built.layout))
    @test occursin("selected = ReactiveKernels._readonly_gather(effects, idx)", source)
    query = ReactiveKernelsPPL._prepare_wants(built, plan, (:selected, :left, :right, :posterior))
    u = [-0.1, 0.2, 0.3]
    selected, left, right, value = Base.invokelatest(query, u)
    @test selected isa SubArray
    @test selected == u[idx]
    @test left ≈ u[idx] .+ x
    @test right ≈ u[idx] .* z
    changed = u .+ 0.7
    selected2, left2, right2, value2 = Base.invokelatest(query, changed)
    @test selected2 == changed[idx]
    @test selected == u[idx] # a later call does not overwrite an earlier view
    @test left2 ≈ changed[idx] .+ x
    @test right2 ≈ changed[idx] .* z
    @test value2 != value
    plan2 = concrete(; idx, x) | (; y)
    built2 = build_kernel(plan2)
    source2 = sprint(show, kernel_expr(plan2, built2.layout))
    @test occursin("selected = effects[idx]", source2)
    query2 = ReactiveKernelsPPL._prepare_wants(built2, plan2, (:selected, :transformed))
    selected_copy, transformed = Base.invokelatest(query2, u)
    @test selected_copy isa Vector{Float64}
    @test !Base.mightalias(selected_copy, u)
    @test transformed == 2 .* u[idx]
end

# A level-axis gather `z[g]` reads level codes, a compiler-owned data-only
# vector (`_ppl_lvx_… = _declared_codes(g, labels)`), not a bound integer
# column. The codes are one integer position per entry of `g`, so the gather
# borrows a view inside the arithmetic cell, and the scaled effect fuses into
# the likelihood plate instead of materializing a copied gather and a product
# of observation length.
@testset "a level-coded gather joins the likelihood plate" begin
    leveled = @rkppl begin
        a ~ Normal(0, 2)
        b ~ Normal(0, 1)
        sd ~ LogNormal(0, 0.5)
        sigma ~ LogNormal(0, 0.5)
        z[levels(g)] .~ Normal.(0, 1)
        mu = a .+ b .* x .+ sd .* z[g]
        y .~ Normal.(mu, sigma)
    end
    coded = @rkppl begin
        a ~ Normal(0, 2)
        b ~ Normal(0, 1)
        sd ~ LogNormal(0, 0.5)
        sigma ~ LogNormal(0, 0.5)
        z[1:J] .~ Normal.(0, 1)
        mu = a .+ b .* x .+ sd .* z[idx]
        y .~ Normal.(mu, sigma)
    end
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    bytes = Int[]
    for g in (["a"], ["b", "a", "b", "c", "a", "c"],
              [string("g", mod1(i, 4)) for i in 1:60])
        n = length(g)
        labels = sort(unique(g))
        idx = [findfirst(==(v), labels) for v in g]
        x = [0.2 + 0.03i for i in 1:n]
        y = [-0.4 + 0.05i for i in 1:n]
        saved = deepcopy((g, x, y))
        plan = leveled(; g, x) | (; y)
        reference = coded(; J = length(labels), idx, x) | (; y)
        built = build_kernel(plan)
        reference_built = build_kernel(reference)
        source = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(plan, built.layout))))
        @test occursin("ReactiveKernels._readonly_gather(z, _ppl_lvx_z_g_axis_1)", source)
        @test occursin(r"_rkppl_synth_\d+ = plate\(", source)
        params = (; a = 0.25, b = -0.35, sd = 0.8, sigma = 1.1,
                  z = [-0.3 + 0.1k for k in eachindex(labels)])
        u = collect(Float64, unconstrain(built.layout, params))
        @test u == collect(Float64, unconstrain(reference_built.layout, params))
        sampler = prepare_sampler(built, plan, u; backend)
        control = prepare_sampler(reference_built, reference, u; backend)
        emitted = sprint(show, Base.remove_linenums!(deepcopy(code_expr(sampler.kernel))))
        @test !occursin("_native_broadcast_materialize", emitted)
        gradient, control_gradient = similar(u), similar(u)
        for shift in (0.0, 0.15)
            point = u .+ shift
            value, _ = sampler_value_and_gradient!(sampler, gradient, point)
            control_value, _ = sampler_value_and_gradient!(control, control_gradient, point)
            @test value ≈ control_value rtol = 1e-12
            @test sampler(point) ≈ control_value rtol = 1e-12
            @test gradient ≈ control_gradient rtol = 1e-12 atol = 1e-12
        end
        @test (g, x, y) == saved
        n == 1 || push!(bytes, _pointwise_primal_bytes(sampler.kernel, u))
    end
    # The density no longer allocates per observation.
    @test bytes[2] - bytes[1] <= 64
end

# An undotted call inside dotted arithmetic is evaluated once, before the
# broadcast. As a plate input it keeps that single evaluation, so
# `exp(log_sd) .* z[g]` fuses into the likelihood plate.
@testset "an undotted call operand joins a pointwise plate" begin
    model = @rkppl begin
        a ~ Normal(0, 2)
        log_sd ~ Normal(0, 1)
        z[levels(g)] .~ Normal.(0, 1)
        mu = a .+ exp(log_sd) .* z[g]
        y .~ Normal.(mu, 1.3)
    end
    bytes = Int[]
    for n in (6, 60)
        g = [string("g", mod1(i, 3)) for i in 1:n]
        y = [0.1 * i - 0.2 for i in 1:n]
        plan = model(; g) | (; y)
        built = build_kernel(plan)
        source = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(plan, built.layout))))
        @test occursin(r"_rkppl_synth_\d+ = plate\(exp\(log_sd\), ", source)
        u = collect(Float64, unconstrain(built.layout, (; a = 0.3, log_sd = -0.2,
            z = [0.4, -0.1, 0.25])))
        sampler = prepare_sampler(built, plan, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
        emitted = sprint(show, Base.remove_linenums!(deepcopy(code_expr(sampler.kernel))))
        @test !occursin("_native_broadcast_materialize", emitted)
        codes = [findfirst(==(v), sort(unique(g))) for v in g]
        oracle(v) = let a = v[1], sd = exp(v[2]), z = v[3:5]
            logpdf(Normal(0, 2), a) + logpdf(Normal(0, 1), v[2]) +
                sum(logpdf.(Normal(), z)) +
                sum(logpdf(Normal(a + sd * z[codes[i]], 1.3), y[i]) for i in 1:n)
        end
        gradient = similar(u)
        value, _ = sampler_value_and_gradient!(sampler, gradient, u)
        @test value ≈ oracle(u) rtol = 1e-12
        for k in eachindex(u)
            up, down = copy(u), copy(u)
            up[k] += 1e-6
            down[k] -= 1e-6
            @test gradient[k] ≈ (oracle(up) - oracle(down)) / 2e-6 atol = 2e-6
        end
        push!(bytes, _pointwise_primal_bytes(sampler.kernel, u))
    end
    @test bytes[2] - bytes[1] <= 64
end

# A design product and a matrix-column gather, the spelling BRM emits for a
# varying intercept (`pop = X * beta`, `ranef = b[g_level, 1]`). The product
# stays one BLAS product; the column gather borrows a view of the column, and
# their sum fuses into the likelihood plate. `X` is bound data, which
# names-only lowering does not know to be a matrix, so the definition keeps
# Base's `*` (`_whole_arithmetic_calls`, decision `1dikyy9`): `pop` is one
# model-level value, and the sum is the composed predictor's plate over it and
# the borrowed gather.
@testset "a design product plus a matrix-column gather joins the likelihood plate" begin
    model = @rkppl begin
        beta[1:2] .~ Normal.(0, 1)
        sd ~ LogNormal(0, 0.5)
        Z[1:J, 1:1] .~ Normal.(0, 1)
        b = Z .* sd
        pop = X * beta
        ranef = b[gi, 1]
        mu = pop .+ ranef
        y .~ Normal.(mu, 0.9)
    end
    bytes = Int[]
    for n in (8, 80)
        gi = [mod1(3i, 4) for i in 1:n]
        X = hcat(ones(n), [0.05 * i - 0.3 for i in 1:n])
        y = [0.07 * i - 0.5 for i in 1:n]
        saved = deepcopy((gi, X, y))
        plan = model(; J = 4, gi, X) | (; y)
        built = build_kernel(plan)
        source = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(plan, built.layout))))
        @test occursin("_ppl_column_b_1 = Base.view(b, :, 1)", source)
        @test occursin("ranef = ReactiveKernels._readonly_gather(_ppl_column_b_1, gi)", source)
        @test occursin("_rkppl_leaf_1 = pop", source)
        @test occursin("_ppl_offset_mu = ranef", source)
        @test occursin(r"\bmu = plate\(_ppl_offset_mu, _rkppl_leaf_1\) do", source)
        params = (; beta = [0.4, -0.7], sd = 1.2, Z = reshape([0.3, -0.2, 0.1, 0.5], 4, 1))
        u = collect(Float64, unconstrain(built.layout, params))
        sampler = prepare_sampler(built, plan, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
        oracle(v) = let c = constrain(built.layout, v)
            location = X * c.beta .+ (c.Z .* c.sd)[gi, 1]
            sum(logpdf.(Normal(), c.beta)) + logpdf(LogNormal(0, 0.5), c.sd) +
                sum(logpdf.(Normal(), c.Z)) + log(c.sd) +
                sum(logpdf(Normal(location[i], 0.9), y[i]) for i in 1:n)
        end
        gradient = similar(u)
        value, _ = sampler_value_and_gradient!(sampler, gradient, u)
        @test value ≈ oracle(u) rtol = 1e-12
        for k in eachindex(u)
            up, down = copy(u), copy(u)
            up[k] += 1e-6
            down[k] -= 1e-6
            @test gradient[k] ≈ (oracle(up) - oracle(down)) / 2e-6 atol = 2e-6
        end
        @test (gi, X, y) == saved
        push!(bytes, _pointwise_primal_bytes(sampler.kernel, u))
    end
    # Only the design product's vector grows with the observations.
    @test bytes[2] - bytes[1] <= 8 * (80 - 8) + 64
end

# BRM emits a predictor with a group effect beside another row-length value as
# one n-ary sum, `eta = .+(Intercept, ranef, smooth)`, and reads it through a
# link (snag named-row-gather-8c0f5102). An n-ary `.+`/`.*` is a left fold, as
# Julia's `+(a, b, c)` is, so the sum is a plate whose cells read the named
# column gather in place: naming the gather costs what writing it inline costs.
# The row-length term is a matrix product, or the result of a `@kernel` call
# (BRM's HSGP value is one); the call runs once and the plate reads its result.
module _PointwiseNaryKernels
using ReactiveKernels
@kernel _pointwise_row_product(X, beta) = begin
    value = X * beta
    return value
end
end
using ._PointwiseNaryKernels: _pointwise_row_product

function _pointwise_nary_program(pop, gather)
    named = gather === :named
    return Expr(:block,
        :(beta[1:2] .~ Normal.(0, 1)),
        :(sd ~ LogNormal(0, 0.5)),
        :(Z[1:J, 1:1] .~ Normal.(0, 1)),
        :(a ~ Normal(0, 1)),
        :(c ~ Normal(0, 1)),
        :(phi ~ LogNormal(3, 0.5)),
        :(b = Z .* sd),
        :(pop = $pop),
        (named ? (:(ranef = b[gi, 1]),) : ())...,
        :(eta = .+(a, $(named ? :ranef : :(b[gi, 1])), pop, .*(c, w, x))),
        :(p = logistic.(eta)),
        :(y .~ BetaBinomial2.(n, p, phi)))
end

@testset "an n-ary sum with a named column gather joins the likelihood plate" begin
    for pop in (:(X * beta), :(_pointwise_row_product(X, beta)))
        bytes = Dict(:named => Tuple{Int,Int}[], :inline => Tuple{Int,Int}[])
        for n_rows in (8, 80), gather in (:named, :inline)
            gi = [mod1(3i, 4) for i in 1:n_rows]
            X = hcat(ones(n_rows), [0.05 * i - 0.3 for i in 1:n_rows])
            x = [0.1 * sin(i) for i in 1:n_rows]
            w = [1.0 + 0.01 * i for i in 1:n_rows]
            n = [5 + mod(i, 7) for i in 1:n_rows]
            y = [mod(2i, n[i] + 1) for i in 1:n_rows]
            saved = deepcopy((gi, X, x, w, n, y))
            data = Dict{Symbol,Any}(:J => 4, :gi => gi, :X => X, :x => x, :w => w,
                :n => n, :y => y)
            plan = bind_data(lower_rkppl(_pointwise_nary_program(pop, gather), data;
                conditioned = (:y,), mod = @__MODULE__), data)
            built = build_kernel(plan)
            source = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(plan, built.layout))))
            @test occursin("eta = plate(", source)
            @test !occursin("b[gi, 1]", source)
            gather === :named &&
                @test occursin("ranef = ReactiveKernels._readonly_gather(_ppl_column_b_1, gi)", source)
            params = (; beta = [0.4, -0.7], sd = 1.2, Z = reshape([0.3, -0.2, 0.1, 0.5], 4, 1),
                a = 0.2, c = -0.6, phi = 18.0)
            u = collect(Float64, unconstrain(built.layout, params))
            sampler = prepare_sampler(built, plan, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
            oracle(v) = let k = constrain(built.layout, v)
                eta = .+(k.a, (k.Z .* k.sd)[gi, 1], X * k.beta, .*(k.c, w, x))
                mu = inv.(1 .+ exp.(.-eta))
                sum(logpdf.(Normal(), k.beta)) + logpdf(LogNormal(0, 0.5), k.sd) +
                    sum(logpdf.(Normal(), k.Z)) + log(k.sd) +
                    logpdf(Normal(), k.a) + logpdf(Normal(), k.c) +
                    logpdf(LogNormal(3, 0.5), k.phi) + log(k.phi) +
                    sum(logpdf(BetaBinomial(n[i], mu[i] * k.phi, (1 - mu[i]) * k.phi), y[i])
                        for i in 1:n_rows)
            end
            gradient = similar(u)
            value, _ = sampler_value_and_gradient!(sampler, gradient, u)
            @test value ≈ oracle(u) rtol = 1e-12
            for k in eachindex(u)
                up, down = copy(u), copy(u)
                up[k] += 1e-6
                down[k] -= 1e-6
                @test gradient[k] ≈ (oracle(up) - oracle(down)) / 2e-6 rtol = 1e-6 atol = 2e-6
            end
            @test (gi, X, x, w, n, y) == saved
            push!(bytes[gather], (_pointwise_primal_bytes(sampler.kernel, u),
                _pointwise_reverse_bytes(sampler, gradient, u)))
        end
        # Naming the gather allocates nothing the inline spelling does not.
        @test bytes[:named] == bytes[:inline]
        # Only the row-length term's vector (and, in reverse, its shadow) grows
        # with the observations.
        primal, reverse = bytes[:named][2] .- bytes[:named][1]
        @test primal <= 8 * (80 - 8) + 64
        @test reverse <= 2 * 8 * (80 - 8) + 128
    end
end

# A named column gather read directly by a non-arithmetic broadcast
# (`ranef = b[gi, 1]; p = logistic.(a .+ ranef)`) is read entry by entry in
# the fused loop, so it borrows a read-only view, as the inline `b[gi, 1]`
# does, instead of copying a row vector (todo `1fhebpy`).
function _pointwise_broadcast_program(reader, gather)
    named = gather === :named
    g = named ? :ranef : :(b[gi, 1])
    return Expr(:block,
        :(sd ~ LogNormal(0, 0.5)),
        :(Z[1:J, 1:1] .~ Normal.(0, 1)),
        :(a ~ Normal(0, 1)),
        :(phi ~ LogNormal(3, 0.5)),
        :(b = Z .* sd),
        (named ? (:(ranef = b[gi, 1]),) : ())...,
        :(p = $(reader.expr(g))),
        :(y .~ BetaBinomial2.(n, p, phi)))
end

@testset "a named column gather read by a non-arithmetic broadcast borrows its view" begin
    readers = (
        (; expr = g -> :(logistic.(a .+ $g)), mean = (a, r) -> inv.(1 .+ exp.(.-(a .+ r)))),
        (; expr = g -> :(inv.(1 .+ exp.(a .- $g))), mean = (a, r) -> inv.(1 .+ exp.(a .- r))))
    for reader in readers
        bytes = Dict(:named => Tuple{Int,Int}[], :inline => Tuple{Int,Int}[])
        for n_rows in (8, 80), gather in (:named, :inline)
            gi = [mod1(3i, 4) for i in 1:n_rows]
            n = [5 + mod(i, 7) for i in 1:n_rows]
            y = [mod(2i, n[i] + 1) for i in 1:n_rows]
            saved = deepcopy((gi, n, y))
            data = Dict{Symbol,Any}(:J => 4, :gi => gi, :n => n, :y => y)
            plan = bind_data(lower_rkppl(_pointwise_broadcast_program(reader, gather), data;
                conditioned = (:y,), mod = @__MODULE__), data)
            built = build_kernel(plan)
            source = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(plan, built.layout))))
            gather === :named &&
                @test occursin("ranef = ReactiveKernels._readonly_gather(", source)
            params = (; sd = 1.2, Z = reshape([0.3, -0.2, 0.1, 0.5], 4, 1), a = 0.2,
                phi = 18.0)
            u = collect(Float64, unconstrain(built.layout, params))
            sampler = prepare_sampler(built, plan, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
            oracle(v) = let k = constrain(built.layout, v)
                mu = reader.mean(k.a, (k.Z .* k.sd)[gi, 1])
                logpdf(LogNormal(0, 0.5), k.sd) + sum(logpdf.(Normal(), k.Z)) + log(k.sd) +
                    logpdf(Normal(), k.a) + logpdf(LogNormal(3, 0.5), k.phi) + log(k.phi) +
                    sum(logpdf(BetaBinomial(n[i], mu[i] * k.phi, (1 - mu[i]) * k.phi), y[i])
                        for i in 1:n_rows)
            end
            gradient = similar(u)
            value, _ = sampler_value_and_gradient!(sampler, gradient, u)
            @test value ≈ oracle(u) rtol = 1e-12
            for k in eachindex(u)
                up, down = copy(u), copy(u)
                up[k] += 1e-6
                down[k] -= 1e-6
                @test gradient[k] ≈ (oracle(up) - oracle(down)) / 2e-6 rtol = 1e-6 atol = 2e-6
            end
            @test (gi, n, y) == saved
            push!(bytes[gather], (_pointwise_primal_bytes(sampler.kernel, u),
                _pointwise_reverse_bytes(sampler, gradient, u)))
        end
        # Naming the gather allocates nothing the inline spelling does not.
        @test bytes[:named] == bytes[:inline]
    end
end

# The program BRM emits for a group effect beside an HSGP smooth under a logit
# link (snag named-gather-in-8053df1a): the smooth is the value of a `~`
# submodel whose `return` is a `@kernel` call, and that kernel builds its basis
# with nested plates and `stack`, of a size read from the data's values. Its
# row count is not provable from the program, so the n-ary sum stays the
# authored dotted call. RK composes it as written: the named column gather is
# read in place, the sum and the two shapes `mu .* phi` and `(1 .- mu) .* phi`
# are entries the likelihood plate's cells compute, and neither spelling
# allocates a row-length vector, for the value or for its gradient.
module _PointwiseSmoothKernels
using ReactiveKernels
@kernel _pointwise_smooth_basis(axis, modes) = begin
    B = prod(modes)
    basis_rows = ReactiveKernels.plate(axis) do x
        values = ReactiveKernels.plate(1:B) do b
            return sin(b * x) / sqrt(B)
        end
        return values
    end
    PHI = stack(basis_rows; dims = 1)
    return PHI
end
@kernel _pointwise_smooth_scales(modes, sigma) = begin
    B = prod(modes)
    weights = ReactiveKernels.plate(1:B) do b
        return sigma / b
    end
    return weights
end
@kernel _pointwise_smooth_value(axis, modes, scales, z) = begin
    PHI = _pointwise_smooth_basis(axis, modes)
    value = PHI * (scales .* z)
    return value
end
end
using ._PointwiseSmoothKernels: _pointwise_smooth_scales, _pointwise_smooth_value

@rkppl _pointwise_smooth_effect(axis, modes) = begin
    sigma ~ LogNormal(0.0, 1.0)
    beta_raw[1:prod(modes)] .~ Normal.(0, 1)
    scales = _pointwise_smooth_scales(modes, sigma)
    return _pointwise_smooth_value(axis, modes, scales, beta_raw)
end

function _pointwise_smooth_program(gather)
    named = gather === :named
    return Expr(:block,
        :(sd ~ LogNormal(0, 0.5)),
        :(Z[1:J, 1:1] .~ Normal.(0, 1)),
        :(b = Z .* sd),
        (named ? (:(ranef = b[gi, 1]),) : ())...,
        :(smooth ~ _pointwise_smooth_effect(t, modes)),
        :(a ~ Normal(0, 1)),
        :(eta = .+(a, $(named ? :ranef : :(b[gi, 1])), smooth)),
        :(phi ~ LogNormal(3, 0.5)),
        :(p = logistic.(eta)),
        :(y .~ BetaBinomial2.(n, p, phi)))
end

@testset "a named column gather beside a kernel-drawn smooth allocates no row vector" begin
    bytes = Dict(:named => Tuple{Int,Int}[], :inline => Tuple{Int,Int}[])
    for n_rows in (8, 80), gather in (:named, :inline)
        gi = [mod1(3i, 4) for i in 1:n_rows]
        t = [0.07 * i - 0.4 for i in 1:n_rows]
        n = [5 + mod(i, 7) for i in 1:n_rows]
        y = [mod(2i, n[i] + 1) for i in 1:n_rows]
        modes = [3]
        saved = deepcopy((gi, t, n, y, modes))
        data = Dict{Symbol,Any}(:J => 4, :gi => gi, :t => t, :modes => modes, :n => n, :y => y)
        plan = bind_data(lower_rkppl(_pointwise_smooth_program(gather), data;
            conditioned = (:y,), mod = @__MODULE__), data)
        built = build_kernel(plan)
        params = (; sd = 1.2, Z = reshape([0.3, -0.2, 0.1, 0.5], 4, 1), a = 0.2, phi = 18.0,
            smooth = (; sigma = 0.8, beta_raw = [0.4, -0.3, 0.2]))
        u = collect(Float64, unconstrain(built.layout, params))
        sampler = prepare_sampler(built, plan, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
        # The beta-binomial takes its mean's predictor in link space, so `eta`
        # has one reader, the likelihood plate, which computes each entry where
        # it reads it, gather included: no inverse link is stored, and no
        # complement reads `eta` a second time. A program that binds the mean
        # itself stores the inverse link and reads `eta` again for the stable
        # complement of the second shape; `eta` then fills one buffer both
        # read (snag fused-row-operan-f914f8a0, pinned in the core's
        # test_nonallocating_shared_cells.jl).
        emitted = sprint(show, Base.remove_linenums!(deepcopy(code_expr(sampler.kernel))))
        @test occursin(r"\beta = ReactiveKernels\._cell_array_broadcast\(", emitted)
        @test !occursin("_rk_one_minus_of", emitted)
        oracle(v) = let k = constrain(built.layout, v)
            sigma, beta_raw = k.smooth.sigma, k.smooth.beta_raw
            PHI = [sin(b * x) / sqrt(3) for x in t, b in 1:3]
            eta = k.a .+ (k.Z .* k.sd)[gi, 1] .+ PHI * ((sigma ./ (1:3)) .* beta_raw)
            mu = inv.(1 .+ exp.(.-eta))
            logpdf(LogNormal(0, 0.5), k.sd) + log(k.sd) + sum(logpdf.(Normal(), k.Z)) +
                logpdf(LogNormal(0, 1), sigma) + log(sigma) + sum(logpdf.(Normal(), beta_raw)) +
                logpdf(Normal(), k.a) + logpdf(LogNormal(3, 0.5), k.phi) + log(k.phi) +
                sum(logpdf(BetaBinomial(n[i], mu[i] * k.phi, (1 - mu[i]) * k.phi), y[i])
                    for i in 1:n_rows)
        end
        gradient = similar(u)
        value, _ = sampler_value_and_gradient!(sampler, gradient, u)
        @test value ≈ oracle(u) rtol = 1e-12
        for k in eachindex(u)
            up, down = copy(u), copy(u)
            up[k] += 1e-6
            down[k] -= 1e-6
            @test gradient[k] ≈ (oracle(up) - oracle(down)) / 2e-6 rtol = 1e-6 atol = 2e-6
        end
        @test (gi, t, n, y, modes) == saved
        push!(bytes[gather], (_pointwise_primal_bytes(sampler.kernel, u),
            _pointwise_reverse_bytes(sampler, gradient, u)))
    end
    # Naming the gather allocates nothing the inline spelling does not.
    @test bytes[:named] == bytes[:inline]
    # Nothing grows with the observations: no row-length vector, and none for
    # the gradient's shadows.
    primal, reverse = bytes[:named][2] .- bytes[:named][1]
    @test primal <= 64
    @test reverse <= 128
end

# A factor term `c[g]` of an affine predictor reads its coefficients by level
# code, one gather per row, instead of multiplying full-rank dummies, an N×J
# product per evaluation. Its intercept and covariate read their own
# parameters, so the program names no coefficient position or level count.
@testset "a factor term gathers its coefficients by level code" begin
    bare = @rkppl begin
        a ~ Normal(0, 2)
        b ~ Normal(0, 1)
        sd ~ LogNormal(0, 0.5)
        c[levels(g)] .~ Normal.(0, sd)
        mu = a .+ b .* x .+ c[g]
        y .~ Normal.(mu, 0.8)
    end
    aliased = @rkppl begin
        a ~ Normal(0, 2)
        b ~ Normal(0, 1)
        sd ~ LogNormal(0, 0.5)
        c[levels(g)] .~ Normal.(0, sd)
        cg = c[g]
        mu = a .+ b .* x .+ cg
        y .~ Normal.(mu, 0.8)
    end
    alone = @rkppl begin
        sd ~ LogNormal(0, 0.5)
        c[levels(g)] .~ Normal.(0, sd)
        mu = c[g]
        y .~ Normal.(mu, 0.8)
    end
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    bytes = Int[]
    for (n, J) in ((12, 3), (240, 60))
        g = [string("g", lpad(mod1(7i, J), 3, '0')) for i in 1:n]
        x = [0.03 * i - 0.2 for i in 1:n]
        y = [0.05 * i - 0.4 for i in 1:n]
        saved = deepcopy((g, x, y))
        plan = bare(; g, x) | (; y)
        reference = aliased(; g, x) | (; y)
        built = build_kernel(plan)
        reference_built = build_kernel(reference)
        source = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(plan, built.layout))))
        @test !occursin("isequal.(", source)
        @test occursin(r"_ppl_lvx_mu_g_factor_\d+ = _declared_codes\(g, _ppl_levels\(g\)\)", source)
        @test !occursin(r"_ppl_affine_coef_mu\[\d+\]", source)
        @test coordinate_names(built.layout) == coordinate_names(reference_built.layout)
        params = (; a = 0.2, b = -0.4, sd = 0.9, c = [0.1 * sin(k) for k in 1:J])
        u = collect(Float64, unconstrain(built.layout, params))
        sampler = prepare_sampler(built, plan, u; backend)
        control = prepare_sampler(reference_built, reference, u; backend)
        gradient, control_gradient = similar(u), similar(u)
        for shift in (0.0, 0.1)
            point = u .+ shift
            value, _ = sampler_value_and_gradient!(sampler, gradient, point)
            control_value, _ = sampler_value_and_gradient!(control, control_gradient, point)
            @test value ≈ control_value rtol = 1e-12
            @test gradient ≈ control_gradient rtol = 1e-12 atol = 1e-12
        end
        @test (g, x, y) == saved
        push!(bytes, _pointwise_primal_bytes(sampler.kernel, u))
        # A predictor that is the factor term alone is the gathered view.
        lone = alone(; g) | (; y)
        lone_built = build_kernel(lone)
        lone_source = sprint(show, Base.remove_linenums!(deepcopy(kernel_expr(lone, lone_built.layout))))
        @test !occursin("isequal.(", lone_source)
        v = collect(Float64, unconstrain(lone_built.layout, (; sd = 0.9, c = params.c)))
        lone_q = prepare_query(lone_built, lone, :sampler)
        codes = [findfirst(==(l), sort(unique(g))) for l in g]
        expected = logpdf(LogNormal(0, 0.5), 0.9) + log(0.9) +
            sum(logpdf.(Normal.(0, 0.9), params.c)) +
            sum(logpdf(Normal(params.c[codes[i]], 0.8), y[i]) for i in 1:n)
        @test Base.invokelatest(lone_q, v) ≈ expected rtol = 1e-12
    end
    # No N×J design, and no row-length value either.
    @test bytes[2] - bytes[1] <= 64
    # Other labels, in any number, are the same program.
    programs = map((["a", "b", "a"], ["q", "r", "s", "t", "q"])) do g
        p = bare(; g, x = [0.1i for i in eachindex(g)]) | (; y = zeros(length(g)))
        build_kernel(p).program
    end
    @test ReactiveKernelsPPL._same_program(programs...)
end

# A factor over a subset of its column's levels leaves rows off its axis.
# Those rows contribute zero to the location.
@testset "a factor over a level subset keeps zero rows off its axis" begin
    model = @rkppl begin
        a ~ Normal(0, 2)
        c[levels(g)[2:end]] .~ Normal.(0, 1)
        mu = a .+ c[g]
        y .~ Normal.(mu, 0.7)
    end
    g = ["a", "b", "c", "b", "a", "c", "c"]
    y = [0.1, -0.2, 0.3, 0.05, -0.1, 0.2, 0.4]
    plan = model(; g) | (; y)
    built = build_kernel(plan)
    params = (; a = 0.3, c = [0.4, -0.25])
    u = collect(Float64, unconstrain(built.layout, params))
    q = prepare_query(built, plan, :sampler)
    effect = Dict("a" => 0.0, "b" => 0.4, "c" => -0.25)
    expected = logpdf(Normal(0, 2), 0.3) + sum(logpdf.(Normal(), params.c)) +
        sum(logpdf(Normal(0.3 + effect[l], 0.7), v) for (l, v) in zip(g, y))
    @test Base.invokelatest(q, u) ≈ expected rtol = 1e-12
end

# Each label reads one coefficient, including the implicit zero for an
# unselected level. The oracle computes the scalar density and score directly.
@testset "level gathers with omitted and missing labels" begin
    reference = @rkppl begin
        a ~ Normal(0, 2)
        c[levels(g)[2:end]] .~ Normal.(0, 1)
        mu = a .- c[g]
        y .~ Normal.(mu, 0.7)
    end
    full = @rkppl begin
        a ~ Normal(0, 2)
        c[levels(g)] .~ Normal.(0, 1)
        mu = a .- c[g]
        y .~ Normal.(mu, 0.7)
    end
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    programs = Expr[]
    for (model, g, labels) in (
            (reference, ["a", "b", "c", "b", "a"], ["b", "c"]),
            (reference, repeat(["b", "d", "f", "h"]; inner = 40), ["d", "f", "h"]),
            (reference, ["a", "a"], String[]),
            (full, Union{Missing,String}[missing, "z", "a", missing], ["a", "z"]),
            (full, Union{Missing,String}[missing, missing], String[]),
            (full, String[], String[]))
        y = [(-1)^i * 4.5 + 0.01i for i in eachindex(g)]
        plan = model(; g) | (; y)
        built = build_kernel(plan)
        source = sprint(show, built.program)
        @test !occursin("isequal.(", source)
        @test occursin("_declared_codes", source)
        model === reference && !isempty(labels) && push!(programs, built.program)
        effects = [0.25 - i / 8 for i in eachindex(labels)]
        a = 0.3
        u = collect(Float64, unconstrain(built.layout, (; a, c = effects)))
        sampler = prepare_sampler(built, plan, u; backend)
        value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
        expected = logpdf(Normal(0, 2), a) + sum(logpdf.(Normal(), effects))
        da, dc = -a / 4, -copy(effects)
        for (label, obs) in zip(g, y)
            j = findfirst(isequal(label), labels)
            location = a - (isnothing(j) ? 0.0 : effects[j])
            expected += logpdf(Normal(location, 0.7), obs)
            score = (obs - location) / 0.7^2
            da += score
            isnothing(j) || (dc[j] -= score)
        end
        @test value ≈ expected rtol=1e-12
        # The unconstrained coordinates are identity for both declarations.
        @test grad ≈ unconstrain(built.layout, (; a=da, c=dc)) rtol=1e-11 atol=1e-11
    end
    @test ReactiveKernelsPPL._same_program(programs...)
end
