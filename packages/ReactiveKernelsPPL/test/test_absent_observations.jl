using DifferentiationInterface, Distributions, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Statistics, Test
using Random: Xoshiro

# Absent observations (snag rkppl-bind-a-des-e6cfca75; user pick on design
# decision `1spnf7v`: omit the value). A binding that supplies no value for
# an observation binds the same program, leaving that value out of every
# query's inputs: values that do not read it evaluate on the graph built
# from a binding that supplied it, and queries reading it are refused,
# naming it. A prediction design binds without placeholder responses.

const _AO_BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
_ao_x(n) = collect(range(-1.2, 1.5; length = n))
_ao_prepare(built, plan, want) = ReactiveKernelsPPL._prepare_wants(built, plan, want)
_ao_eval(q, u) = Base.invokelatest(q, u)
_ao_refused(f, name) = try
    f()
    false
catch e
    msg = sprint(showerror, e)
    e isa ContractValidationError && occursin(Regex("leaves .*`$name`.* absent"), msg)
end

const _AO_REPORTER = quote
    a ~ Normal(0, 1); b ~ Normal(0, 1); s ~ Exponential(1)
    xc = Statistics.mean(x_fit); xs = Statistics.std(x_fit)
    z = (x .- xc) ./ xs
    mu = a .+ b .* z
    y .~ Normal.(mu, s)
end

@testset "absent observations: a prediction design on the retained graph" begin
    X = _ao_x(9)
    Y = 0.4 .+ 0.9 .* X .+ 0.05 .* sin.(1:9)
    data = Dict{Symbol,Any}(:x => X, :x_fit => X, :y => Y)
    fit = bind_data(lower_rkppl(_AO_REPORTER, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    for (rows, label) in ((2:5, "design rows"), (3:3, "one row"), (1:9, "every row"))
        design = Dict{Symbol,Any}(:x => X[rows], :x_fit => X)
        before = deepcopy(design)
        d = bind_data(fit, design)
        @test design == before                       # caller data untouched
        @test ReactiveKernelsPPL._absent_observations(d) == [:y]
        for (a, b, s) in ((0.3, -0.7, 0.8), (-1.1, 0.4, 2.5))
            u = unconstrain(built.layout, (; a, b, s))
            mu = a .+ b .* (X[rows] .- mean(X)) ./ std(X)
            @test _ao_eval(_ao_prepare(built, d, (:mu,)), u) ≈ mu rtol = 1e-12
            obs = _ao_eval(prepare_query(built, d, :observations), u)
            @test obs.y.location ≈ mu rtol = 1e-12
            @test obs.y.scale ≈ s rtol = 1e-12
            @test _ao_eval(prepare_query(built, d, :prior), u) ≈
                logpdf(Normal(0, 1), a) + logpdf(Normal(0, 1), b) +
                logpdf(Exponential(1), s) rtol = 1e-12
            @test _ao_eval(prepare_query(built, d, :log_jacobian), u) ≈ log(s) rtol = 1e-12
        end
        for preset in (:sampler, :likelihood, :pointwise)
            @test _ao_refused(() -> prepare_query(built, d, preset), :y)
        end
        u0 = unconstrain(built.layout, (; a = 0.1, b = 0.2, s = 1.0))
        @test _ao_refused(() -> prepare_sampler(built, d, u0; backend = _AO_BACKEND), :y)
        @test _ao_refused(() -> prepare_cell_query(built, d, :y), :y)
        @test _ao_refused(() -> prepare_cell_sampler(built, d, :y, u0; backend = _AO_BACKEND), :y)
    end
end

@testset "absent observations: every spelling binds the same program" begin
    X = _ao_x(7)
    Y = sin.(X)
    data = Dict{Symbol,Any}(:x => X, :x_fit => X, :y => Y)
    fit = bind_data(lower_rkppl(_AO_REPORTER, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    design = Dict{Symbol,Any}(:x => X[1:4], :x_fit => X)
    m = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); s ~ Exponential(1)
        xc = Statistics.mean(x_fit); xs = Statistics.std(x_fit)
        z = (x .- xc) ./ xs
        mu = a .+ b .* z
        y .~ Normal.(mu, s)
    end
    spellings = (
        "rebinding the fit" => bind_data(fit, design),
        "names-only lowering" => bind_data(lower_rkppl(_AO_REPORTER, (:x, :x_fit);
            conditioned = (:y,), mod = @__MODULE__), design),
        "value lowering" => bind_data(lower_rkppl(_AO_REPORTER, design;
            conditioned = (:y,), mod = @__MODULE__), design),
        "model call without the response" => m(; x = X[1:4], x_fit = X),
    )
    u = unconstrain(built.layout, (; a = 0.2, b = -0.5, s = 1.3))
    expected = 0.2 .+ -0.5 .* (X[1:4] .- mean(X)) ./ std(X)
    for (label, d) in spellings
        @testset "$label" begin
            @test _ao_eval(prepare_query(built, d, :observations), u).y.location ≈ expected rtol = 1e-12
            @test _ao_refused(() -> prepare_query(built, d, :sampler), :y)
        end
    end
    # The model call observes once the response is supplied, as before.
    @test _ao_eval(prepare_query(built, m(; x = X, x_fit = X) | (; y = Y), :sampler), u) ≈
        _ao_eval(prepare_query(built, fit, :sampler), u) rtol = 1e-12
end

@testset "absent observations: building from a binding without its response" begin
    X = _ao_x(6)
    Y = 0.2 .- X
    data = Dict{Symbol,Any}(:x => X, :x_fit => X, :y => Y)
    fit = bind_data(lower_rkppl(_AO_REPORTER, data; conditioned = (:y,), mod = @__MODULE__), data)
    design = bind_data(fit, Dict{Symbol,Any}(:x => X[2:3], :x_fit => X))
    absent_built = build_kernel(design)
    own = build_kernel(fit)
    @test coordinate_names(absent_built.layout) == coordinate_names(own.layout)
    u = unconstrain(own.layout, (; a = -0.4, b = 0.9, s = 0.7))
    # The fit binding is the same program: its posterior on the graph built
    # without the response equals its own build's.
    @test _ao_eval(prepare_query(absent_built, fit, :sampler), u) ≈
        _ao_eval(prepare_query(own, fit, :sampler), u) rtol = 1e-12
    # Supplying the response again rebinds it as an observation.
    rebound = bind_data(design, data)
    @test isempty(ReactiveKernelsPPL._absent_observations(rebound))
    @test _ao_eval(prepare_query(own, rebound, :sampler), u) ≈
        _ao_eval(prepare_query(own, fit, :sampler), u) rtol = 1e-12
end

@testset "absent observations: ordinary Reverse gradients of the available values" begin
    X = _ao_x(8)
    data = Dict{Symbol,Any}(:x => X, :x_fit => X, :y => cos.(X))
    fit = bind_data(lower_rkppl(_AO_REPORTER, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    d = bind_data(fit, Dict{Symbol,Any}(:x => X[1:3], :x_fit => X))
    u = unconstrain(built.layout, (; a = 0.6, b = -0.3, s = 1.7))
    ad = prepare_query_ad(prepare_ad, built, d, :prior, _AO_BACKEND, u)
    value, g = ad_value_and_gradient!(ad, zeros(length(u)), u)
    nt = constrain(built.layout, u)
    @test value ≈ logpdf(Normal(0, 1), nt.a) + logpdf(Normal(0, 1), nt.b) +
        logpdf(Exponential(1), nt.s) rtol = 1e-12
    # d/du of log p(a) + log p(b) + log p(exp(u3)) (Exponential(1): -s).
    names = string.(coordinate_names(built.layout))
    @test g[findfirst(==("a"), names)] ≈ -nt.a rtol = 1e-12
    @test g[findfirst(==("b"), names)] ≈ -nt.b rtol = 1e-12
    @test g[findfirst(==("s"), names)] ≈ -nt.s rtol = 1e-12
end

@testset "absent observations: response families and shapes" begin
    X = _ao_x(8)
    cases = (
        (name = "Poisson counts", src = quote
            a ~ Normal(0, 1); b ~ Normal(0, 1)
            eta = a .+ b .* x
            y .~ Poisson.(exp.(eta))
        end, fit = Dict{Symbol,Any}(:x => X, :y => [0, 2, 1, 4, 0, 3, 1, 2]),
            design = Dict{Symbol,Any}(:x => X[1:3]), value = :eta,
            oracle = (nt, d) -> nt.a .+ nt.b .* d[:x]),
        (name = "Bernoulli Bool", src = quote
            a ~ Normal(0, 1); b ~ Normal(0, 1)
            eta = a .+ b .* x
            y .~ Bernoulli.(logistic.(eta))
        end, fit = Dict{Symbol,Any}(:x => X, :y => Bool[1, 0, 1, 1, 0, 0, 1, 0]),
            design = Dict{Symbol,Any}(:x => X[2:6]), value = :eta,
            oracle = (nt, d) -> nt.a .+ nt.b .* d[:x]),
        (name = "Binomial with trials", src = quote
            a ~ Normal(0, 1)
            eta = a .+ x
            y .~ Binomial.(n, logistic.(eta))
        end, fit = Dict{Symbol,Any}(:x => X, :n => fill(5, 8), :y => [0, 5, 2, 3, 1, 4, 2, 2]),
            design = Dict{Symbol,Any}(:x => X[1:2], :n => [4, 6]), value = :eta,
            oracle = (nt, d) -> nt.a .+ d[:x]),
        (name = "factor gather", src = quote
            a ~ Normal(0, 1); s ~ Exponential(1)
            c[levels(g)] .~ Normal.(0, 1)
            mu = a .+ c[g]
            y .~ Normal.(mu, s)
        end, fit = Dict{Symbol,Any}(:g => repeat(1:3, 3)[1:8], :y => X),
            design = Dict{Symbol,Any}(:g => [3, 1, 3, 2]), value = :mu,
            oracle = (nt, d) -> nt.a .+ nt.c[d[:g]]),
        (name = "ordered logistic", src = quote
            b ~ Normal(0, 1)
            cuts ~ Ordered(Normal(0, 1), 2)
            eta = b .* x
            y .~ OrderedLogistic.(eta, Ref(cuts))
        end, fit = Dict{Symbol,Any}(:x => X, :y => [1, 3, 2, 2, 1, 3, 3, 2]),
            design = Dict{Symbol,Any}(:x => X[4:5]), value = :eta,
            oracle = (nt, d) -> nt.b .* d[:x]),
        (name = "@plate cell over the response", src = quote
            a ~ Normal(0, 1); s ~ Exponential(1)
            @plate for i in eachindex(y)
                y[i] ~ Normal(a + sqrt(abs(x[i])), s)
            end
        end, fit = Dict{Symbol,Any}(:x => X, :y => X .^ 2),
            design = Dict{Symbol,Any}(:x => X[1:5]), value = nothing, oracle = nothing),
        (name = "@plate cell over another array", src = quote
            a ~ Normal(0, 1); s ~ Exponential(1)
            @plate for i in eachindex(x)
                r[i] = a + x[i]
                y[i] ~ Normal(r[i], s)
            end
        end, fit = Dict{Symbol,Any}(:x => X, :y => X .+ 0.1),
            design = Dict{Symbol,Any}(:x => X[2:4]), value = :r,
            oracle = (nt, d) -> nt.a .+ d[:x]),
        (name = "joint outcomes", src = quote
            a1 ~ Normal(0, 1); a2 ~ Normal(0, 1)
            sd[1:2] .~ Exponential.(1)
            C ~ LKJCholesky(2, 2)
            L = sd .* C
            mu1 = a1 .+ x
            mu2 = a2 .- x
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
        end, fit = Dict{Symbol,Any}(:x => X, :y1 => sin.(X), :y2 => cos.(X)),
            design = Dict{Symbol,Any}(:x => X[1:3]), value = :mu2,
            oracle = (nt, d) -> nt.a2 .- d[:x]),
    )
    for c in cases
        @testset "$(c.name)" begin
            observed = Tuple(k for k in (:y, :y1, :y2) if haskey(c.fit, k))
            fit = bind_data(lower_rkppl(c.src, c.fit; conditioned = observed,
                mod = @__MODULE__), c.fit)
            built = build_kernel(fit)
            d = bind_data(fit, c.design)
            @test ReactiveKernelsPPL._absent_observations(d) == collect(observed)
            u = [0.1 * i - 0.35 for i in 1:built.layout.total]
            @test _ao_eval(prepare_query(built, d, :prior), u) ≈
                _ao_eval(prepare_query(built, fit, :prior), u) rtol = 1e-12
            @test _ao_eval(prepare_query(built, d, :log_jacobian), u) ≈
                _ao_eval(prepare_query(built, fit, :log_jacobian), u) rtol = 1e-12
            @test _ao_refused(() -> prepare_query(built, d, :likelihood), first(observed))
            if c.value !== nothing
                nt = constrain(built.layout, u)
                @test _ao_eval(_ao_prepare(built, d, (c.value,)), u) ≈ c.oracle(nt, c.design) rtol = 1e-12
            end
        end
    end
end

# Censoring, truncation and interval evidence (snag rkppl-absent-cen-9af487f3):
# an absent response has no values to check against its bounds, which still
# validate, so a prediction design with an LLOQ binds like any other.
@testset "absent observations: censored, truncated and interval evidence" begin
    X = _ao_x(8)
    Y = [0.3, 0.5, -0.2, 1.1, 0.9, 0.0, 0.4, 0.8]
    rows = 2:5
    design_mu = (nt, d) -> hcat(ones(length(d[:x])), d[:x]) * nt.b
    affine_mu = (nt, d) -> nt.a .+ nt.c .* d[:x]
    cases = (
        (name = "censored below, a design matrix", src = quote
            X_mu = hcat(ones(length(x)), x)
            b[axes(X_mu, 2)] .~ Normal.(0, 1)
            mu = X_mu * b
            y .~ censored.(Normal.(mu, 1.0), lo, Inf)
        end, y = Y, bounds = Dict{Symbol,Any}(:lo => fill(-0.5, 8)), oracle = design_mu),
        (name = "censored on both sides, literal bounds", src = quote
            a ~ Normal(0, 1); c ~ Normal(0, 1)
            mu = a .+ c .* x
            y .~ censored.(Normal.(mu, 1.0), -0.5, 1.5)
        end, y = Y, bounds = Dict{Symbol,Any}(), oracle = affine_mu),
        (name = "censored below a sampled bound", src = quote
            a ~ Normal(0, 1); c ~ Normal(0, 1); l ~ Normal(-1, 0.3)
            mu = a .+ c .* x
            y .~ censored.(Normal.(mu, 1.0), l, Inf)
        end, y = Y, bounds = Dict{Symbol,Any}(), oracle = affine_mu),
        (name = "truncated", src = quote
            a ~ Normal(0, 1); c ~ Normal(0, 1)
            mu = a .+ c .* x
            y .~ truncated.(Normal.(mu, 1.0), lo, Inf)
        end, y = Y, bounds = Dict{Symbol,Any}(:lo => fill(-0.5, 8)), oracle = affine_mu),
        (name = "interval censored", src = quote
            a ~ Normal(0, 1); c ~ Normal(0, 1)
            mu = a .+ c .* x
            y .~ interval_censored.(Normal.(mu, 1.0), hi)
        end, y = Y, bounds = Dict{Symbol,Any}(:hi => Y .+ 1.0), oracle = affine_mu),
        (name = "censored counts", src = quote
            a ~ Normal(0, 1); c ~ Normal(0, 1)
            mu = a .+ c .* x
            y .~ censored.(Poisson.(exp.(mu)), 0, hi)
        end, y = [0, 1, 2, 3, 1, 0, 2, 3], bounds = Dict{Symbol,Any}(:hi => fill(3, 8)),
            oracle = affine_mu),
    )
    for k in cases
        @testset "$(k.name)" begin
            data = Dict{Symbol,Any}(:x => X, :y => k.y, k.bounds...)
            fit = bind_data(lower_rkppl(k.src, data; conditioned = (:y,), mod = @__MODULE__), data)
            built = build_kernel(fit)
            design = Dict{Symbol,Any}(:x => X[rows], (b => v[rows] for (b, v) in k.bounds)...)
            before = deepcopy(design)
            d = bind_data(fit, design)
            @test design == before
            @test ReactiveKernelsPPL._absent_observations(d) == [:y]
            supplied = bind_data(fit, merge(design, Dict{Symbol,Any}(:y => k.y[rows])))
            u = [0.1 * i - 0.35 for i in 1:built.layout.total]
            mu = _ao_eval(_ao_prepare(built, d, (:mu,)), u)
            @test mu == _ao_eval(_ao_prepare(built, supplied, (:mu,)), u)
            @test mu ≈ k.oracle(constrain(built.layout, u), design) rtol = 1e-12
            for preset in (:prior, :log_jacobian)
                @test _ao_eval(prepare_query(built, d, preset), u) ==
                    _ao_eval(prepare_query(built, supplied, preset), u)
            end
            for preset in (:sampler, :likelihood, :pointwise)
                @test _ao_refused(() -> prepare_query(built, d, preset), :y)
            end
            # Lowered from names alone, the design builds the fit's program.
            names = (:y, keys(design)...)
            alone = bind_data(lower_rkppl(k.src, names; conditioned = (:y,), mod = @__MODULE__), design)
            @test _ao_eval(prepare_query(build_kernel(alone), fit, :sampler), u) ≈
                _ao_eval(prepare_query(built, fit, :sampler), u) rtol = 1e-12
        end
    end
    # A censored design-product response and a censored response holding one array per index.
    others = (
        (quote
            a ~ Normal(0, 1); b[axes(Xd, 2)] .~ Normal.(0, 1); s ~ Exponential(1)
            y .~ censored.(Normal.(a .+ Xd * b, s), lo, Inf)
        end, Dict{Symbol,Any}(:Xd => hcat(X, X .^ 2), :y => Y, :lo => fill(-0.5, 8)),
            Dict{Symbol,Any}(:Xd => hcat(X, X .^ 2)[rows, :], :lo => fill(-0.5, 4))),
        (quote
            a ~ Normal(0, 1); s ~ Exponential(1)
            @plate for i in eachindex(y)
                y[i] .~ censored.(Normal.(a .+ x[i], s), lo[i], Inf)
            end
        end, Dict{Symbol,Any}(:x => [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]],
                :y => [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]], :lo => [[-1.0, -1.0], [-1.0], fill(-1.0, 3)]),
            Dict{Symbol,Any}(:x => [[0.1], [0.2, 0.3]], :lo => [[-1.0], [-1.0, -1.0]])),
    )
    for (src, data, design) in others
        fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
        built = build_kernel(fit)
        d = bind_data(fit, design)
        @test ReactiveKernelsPPL._absent_observations(d) == [:y]
        u = [0.1 * i - 0.35 for i in 1:built.layout.total]
        @test _ao_eval(prepare_query(built, d, :prior), u) ==
            _ao_eval(prepare_query(built, fit, :prior), u)
        @test _ao_refused(() -> prepare_query(built, d, :likelihood), :y)
    end
    # The bounds of an absent response still validate.
    src = quote
        a ~ Normal(0, 1)
        y .~ censored.(Normal.(a .+ x, 1.0), lo, hi)
    end
    plan = lower_rkppl(src, (:x, :lo, :hi, :y); conditioned = (:y,), mod = @__MODULE__)
    @test_throws "lower ≤ upper" bind_data(plan,
        Dict{Symbol,Any}(:x => X, :lo => fill(1.0, 8), :hi => fill(0.0, 8)))
    @test_throws "finite numerics" bind_data(plan,
        Dict{Symbol,Any}(:x => X, :lo => fill(NaN, 8), :hi => fill(2.0, 8)))
    src = quote
        a ~ Normal(0, 1)
        y .~ interval_censored.(Normal.(a .+ x, 1.0), hi)
    end
    plan = lower_rkppl(src, (:x, :hi, :y); conditioned = (:y,), mod = @__MODULE__)
    # refused: a NaN upper end bounds nothing (rkppl-use §9: only `Inf` removes it)
    @test_throws "finite numerics" bind_data(plan, Dict{Symbol,Any}(:x => X, :hi => fill(NaN, 8)))
    # An `Inf` upper end removes the bound (right censoring).
    @test bind_data(plan, Dict{Symbol,Any}(:x => X, :hi => fill(Inf, 8))).columns[:y] isa
        ReactiveKernelsPPL._Absent
end

_ao_shift_cells(t, a) = [a .+ ti for ti in t]

@testset "absent observations: one array per index" begin
    X = [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]]
    Y = [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]
    # Data read per index (`x[i]`) give each index's cell its shape.
    src = quote
        a ~ Normal(0, 1); s ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(a .+ x[i], s)
        end
    end
    fit = bind_data(lower_rkppl(src, Dict{Symbol,Any}(:x => X, :y => Y);
        conditioned = (:y,), mod = @__MODULE__), Dict{Symbol,Any}(:x => X, :y => Y))
    built = build_kernel(fit)
    d = bind_data(fit, Dict{Symbol,Any}(:x => [[0.1], [0.2, 0.3]]))
    @test length(d.columns[:y]) == 2
    @test size(d.columns[:y][2]) == (2,)
    u = [0.3, -0.2]
    @test _ao_eval(prepare_query(built, d, :prior), u) ≈
        _ao_eval(prepare_query(built, fit, :prior), u) rtol = 1e-12
    @test _ao_refused(() -> prepare_query(built, d, :sampler), :y)
    # This program computes each cell's observation arguments inside the
    # plate over the response's entries, so `:observations` reads it.
    @test _ao_refused(() -> prepare_query(built, d, :observations), :y)

    # A per-index location computed by a function: the built graph says the
    # response holds one array per index.
    src = quote
        a ~ Normal(0, 1); s ~ Exponential(1)
        loc = _ao_shift_cells(t, a)
        @plate for i in eachindex(t)
            y[i] .~ Normal.(loc[i], s)
        end
    end
    data = Dict{Symbol,Any}(:t => X, :y => Y)
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    T = [[0.5], [0.7, 0.9]]
    d = bind_data(fit, Dict{Symbol,Any}(:t => T))
    a = constrain(built.layout, u).a
    @test _ao_eval(_ao_prepare(built, d, (:loc,)), u) ≈ [a .+ ti for ti in T] rtol = 1e-12
    @test _ao_eval(prepare_query(built, d, :prior), u) ≈
        _ao_eval(prepare_query(built, fit, :prior), u) rtol = 1e-12
    @test _ao_refused(() -> prepare_query(built, d, :likelihood), :y)
    # With no per-index data or built graph to say so, the binding it rebinds
    # says that the absent response holds one array per index, so a graph
    # built from the design is the fit's program.
    design_built = build_kernel(d)
    @test _ao_eval(prepare_query(design_built, fit, :prior), u) ≈
        _ao_eval(prepare_query(built, fit, :prior), u) rtol = 1e-12
    @test _ao_eval(prepare_query(design_built, fit, :sampler), u) ≈
        _ao_eval(prepare_query(built, fit, :sampler), u) rtol = 1e-12
    @test _ao_eval(_ao_prepare(design_built, d, (:loc,)), u) ≈ [a .+ ti for ti in T] rtol = 1e-12
end

@testset "absent observations: a conditioned declaration without its value" begin
    src = quote
        theta ~ Beta(2, 2)
        k ~ Binomial(n, theta)
    end
    fit = bind_data(lower_rkppl(src, (; n = 5, k = 2); conditioned = (:k,), mod = @__MODULE__),
        (; n = 5, k = 2))
    built = build_kernel(fit)
    d = bind_data(lower_rkppl(src, (; n = 5); conditioned = (:k,), mod = @__MODULE__), (; n = 5))
    @test ReactiveKernelsPPL._absent_observations(d) == [:k]
    u = [0.4]
    theta = constrain(built.layout, u).theta
    @test _ao_eval(prepare_query(built, d, :prior), u) ≈ logpdf(Beta(2, 2), theta) rtol = 1e-12
    @test _ao_refused(() -> prepare_query(built, d, :likelihood), :k)
    @test _ao_refused(() -> prepare_query(built, d, :sampler), :k)
end

@testset "absent observations: values computed from an absent observation" begin
    X = _ao_x(6)
    Y = 1.0 .+ X
    src = quote
        ybar = Statistics.mean(y)
        a ~ Normal(ybar, 1); s ~ Exponential(1)
        mu = a .+ x
        y .~ Normal.(mu, s)
    end
    data = Dict{Symbol,Any}(:x => X, :y => Y)
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    d = bind_data(fit, Dict{Symbol,Any}(:x => X[1:2]))
    # `ybar` reads `y`, so it is absent too; `mu` reads neither.
    @test sort(ReactiveKernelsPPL._absent_inputs(d)) == [:y, :ybar]
    u = unconstrain(built.layout, (; a = 0.7, s = 1.1))
    @test _ao_eval(_ao_prepare(built, d, (:mu,)), u) ≈ 0.7 .+ X[1:2] rtol = 1e-12
    @test _ao_refused(() -> prepare_query(built, d, :prior), :y)
    # Its type and shape come from the definition: a graph built without `y`
    # is the fit's program.
    @test _ao_eval(prepare_query(build_kernel(d), fit, :sampler), u) ≈
        _ao_eval(prepare_query(built, fit, :sampler), u) rtol = 1e-12

    # A program shape read from an absent observation cannot be known.
    ordinal = quote
        b ~ Normal(0, 1)
        cuts ~ Ordered(Normal(0, 1), length(levels(y)) - 1)
        y .~ OrderedLogistic.(b .* x, Ref(cuts))
    end
    plan = lower_rkppl(ordinal, (:x, :y); conditioned = (:y,), mod = @__MODULE__)
    err = try
        bind_data(plan, Dict{Symbol,Any}(:x => X))
        nothing
    catch e
        e
    end
    @test err !== nothing && occursin("`y` is absent", sprint(showerror, err))
    # Rebinding a binding that sized it keeps that size: the same program.
    data = Dict{Symbol,Any}(:x => X, :y => [1, 2, 3, 1, 2, 3])
    sized = bind_data(plan, data)
    d = bind_data(sized, Dict{Symbol,Any}(:x => X[1:3]))
    @test only(d.vector_parameters).size == 2
    built = build_kernel(sized)
    u = [0.3, -0.2, 0.4]
    @test _ao_eval(prepare_query(built, d, :prior), u) ≈
        _ao_eval(prepare_query(built, sized, :prior), u) rtol = 1e-12
end

_ao_part(groups, cells) = [findall(==(c), groups) for c in cells]
_ao_gather(values, rows) = [values[r] for r in rows]
_ao_code(values, levels) = [findfirst(isequal(v), levels) for v in values]

# A derived response's raw data (snag rkppl-derived-re-79a3a684): a response
# the graph gathers from data only it reads is absent when a design omits
# that data, exactly as a response bound as data is.
@testset "absent observations: the raw data of a derived response" begin
    src = quote
        a ~ Normal(0, 1); s ~ Exponential(1)
        rows = _ao_part(g, cells)
        @plate for i in eachindex(cells)
            loc[i] = a .* x[rows[i]]
        end
        y = _ao_gather(yraw, rows)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(loc[i], s)
        end
    end
    data = Dict{Symbol,Any}(:g => ["a", "b", "b", "a", "a"], :cells => ["b", "empty", "a"],
        :x => [0.2, 0.1, 0.7, 0.8, 1.3], :yraw => [0.2, -0.1, 0.1, 0.3, -0.2])
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    density(a, s, d, yraw) = logpdf(Normal(0, 1), a) + logpdf(Exponential(1), s) + log(s) +
        sum(sum(logpdf.(Normal.(a .* d[:x][r], s), yraw[r]); init = 0.0)
            for r in _ao_part(d[:g], d[:cells]))
    u = unconstrain(built.layout, (; a = 0.4, s = 1.3))
    @test _ao_eval(prepare_query(built, fit, :sampler), u) ≈
        density(0.4, 1.3, data, data[:yraw]) rtol = 1e-12
    for design in (Dict{Symbol,Any}(:g => ["a", "a", "b"], :cells => ["a", "b"],
                :x => [0.3, 0.4, 0.9]),
            Dict{Symbol,Any}(:g => ["c", "b", "c", "b", "b", "a"], :cells => ["a", "b", "c", "d"],
                :x => collect(0.1:0.1:0.6)))
        before = deepcopy(design)
        d = bind_data(fit, design)
        @test design == before                       # caller data untouched
        @test ReactiveKernelsPPL._absent_observations(d) == [:y]
        rows = _ao_part(design[:g], design[:cells])
        for (a, s) in ((0.4, 1.3), (-1.2, 0.6))
            v = unconstrain(built.layout, (; a, s))
            loc = [a .* design[:x][r] for r in rows]
            @test _ao_eval(_ao_prepare(built, d, (:loc,)), v) ≈ loc rtol = 1e-12
            obs = _ao_eval(prepare_query(built, d, :observations), v)
            @test obs.y.location ≈ loc rtol = 1e-12
            @test obs.y.scale ≈ s rtol = 1e-12
            @test _ao_eval(prepare_query(built, d, :prior), v) ≈
                logpdf(Normal(0, 1), a) + logpdf(Exponential(1), s) rtol = 1e-12
        end
        for preset in (:sampler, :likelihood, :pointwise)
            @test _ao_refused(() -> prepare_query(built, d, preset), :y)
        end
        @test _ao_refused(() -> prepare_sampler(built, d, u; backend = _AO_BACKEND), :y)
        # The refusal names the data to supply: the model computes `y`.
        @test_throws "Supply `yraw`" prepare_query(built, d, :likelihood)
        # Supplying the raw data again observes the response.
        yraw = collect(range(-0.5, 0.5; length = length(design[:x])))
        rebound = bind_data(d, merge(design, Dict{Symbol,Any}(:yraw => yraw)))
        @test isempty(ReactiveKernelsPPL._absent_observations(rebound))
        @test _ao_eval(prepare_query(built, rebound, :sampler), u) ≈
            density(0.4, 1.3, design, yraw) rtol = 1e-12
    end

    # A flat response computed from its raw data through another definition.
    src = quote
        a ~ Normal(0, 1); b ~ Normal(0, 1); s ~ Exponential(1)
        mu = a .+ b .* x
        ylog = log.(ypos)
        y = ylog .- 1.0
        y .~ Normal.(mu, s)
    end
    X = _ao_x(6)
    data = Dict{Symbol,Any}(:x => X, :ypos => exp.(1 .+ 0.3 .* X))
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    d = bind_data(fit, Dict{Symbol,Any}(:x => X[2:4]))
    @test ReactiveKernelsPPL._absent_observations(d) == [:y]
    v = unconstrain(built.layout, (; a = 0.2, b = -0.7, s = 0.9))
    obs = _ao_eval(prepare_query(built, d, :observations), v)
    @test obs.y.location ≈ 0.2 .- 0.7 .* X[2:4] rtol = 1e-12
    @test _ao_refused(() -> prepare_query(built, d, :likelihood), :y)
    @test _ao_eval(prepare_query(built, fit, :likelihood), v) ≈
        sum(logpdf.(Normal.(0.2 .- 0.7 .* X, 0.9), 0.3 .* X)) rtol = 1e-12

    # Categories coded in the graph (an ordinal response's levels): the
    # absent response keeps the integer type the program declares.
    src = quote
        b ~ Normal(0, 1)
        eta = b .* x
        k = _ao_code(k_raw, [1, 2, 3])
        c ~ Ordered(Normal(0, 1), 2)
        k .~ OrderedLogistic.(eta, Ref(c))
    end
    direct = quote
        b ~ Normal(0, 1)
        eta = b .* x
        c ~ Ordered(Normal(0, 1), 2)
        k .~ OrderedLogistic.(eta, Ref(c))
    end
    X = _ao_x(8)
    data = Dict{Symbol,Any}(:x => X, :k_raw => [1, 2, 3, 1, 2, 3, 1, 2])
    fit = bind_data(lower_rkppl(src, data; conditioned = (:k,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    d = bind_data(fit, Dict{Symbol,Any}(:x => X[1:3]))
    @test ReactiveKernelsPPL._absent_observations(d) == [:k]
    v = [0.7, 0.1, 0.4]
    @test _ao_eval(_ao_prepare(built, d, (:eta,)), v) ≈
        constrain(built.layout, v).b .* X[1:3] rtol = 1e-12
    @test _ao_eval(prepare_query(built, d, :prior), v) ≈
        _ao_eval(prepare_query(built, fit, :prior), v) rtol = 1e-12
    @test _ao_refused(() -> prepare_query(built, d, :sampler), :k)
    @test_throws "Supply `k_raw`" prepare_query(built, d, :sampler)
    rebound = bind_data(d, Dict{Symbol,Any}(:x => X[1:3], :k_raw => [3, 1, 2]))
    own = bind_data(lower_rkppl(direct, (:x, :k); conditioned = (:k,), mod = @__MODULE__),
        Dict{Symbol,Any}(:x => X[1:3], :k => [3, 1, 2]))
    @test _ao_eval(prepare_query(built, rebound, :sampler), v) ≈
        _ao_eval(prepare_query(build_kernel(own), own, :sampler), v) rtol = 1e-12

    # Raw data another value reads stays required: only observation data
    # may be absent.
    src = quote
        ybar = Statistics.mean(yraw)
        a ~ Normal(ybar, 1); s ~ Exponential(1)
        y = yraw .- 0.0
        y .~ Normal.(a .+ x, s)
    end
    data = Dict{Symbol,Any}(:x => X, :yraw => 1.0 .+ X)
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    @test_throws "yraw" bind_data(fit, Dict{Symbol,Any}(:x => X[1:2]))
end

# A location whose every per-row summand the graph computes, here from a
# top-level `@scan` (`m = level .+ state`), has its rows from that summand. Its
# authored name evaluates on a design without the response, and the absent
# response takes the scan's length (snag rkppl-response-a-0d9dd693: the
# location took its rows from `y`, so the query read the absent `y`, and the
# stand-in kept one entry, so predictive laws did not fit it).
_ao_scan_source(location...) = Expr(:block,
    :(rho ~ LogNormal(0.0, 1.0)), :(level ~ Normal(0.0, 1.0)), :(b ~ Normal(0.0, 1.0)),
    :(@scan begin
        state[1] = x[1]
        for t in 2:n
            state[t] = exp(-rho) * state[t - 1] + x[t]
        end
    end),
    location..., :(y .~ Normal.(m, 1.0)))

function _ao_scan_state(rho, x)
    state = similar(x)
    state[1] = x[1]
    for t in 2:length(x)
        state[t] = exp(-rho) * state[t - 1] + x[t]
    end
    return state
end

@testset "absent observations: a location computed from a scan's carried array" begin
    T = 9
    X = collect(range(0.1, 1.3; length = T))
    Y = 0.3 .+ sin.(1:T)
    cases = (
        "intercept plus the carried array" =>
            ((:(m = level .+ state),), (p, s) -> p.level .+ s),
        "scaled carried array plus a number" =>
            ((:(m = b .* state .+ 0.5),), (p, s) -> p.b .* s .+ 0.5),
        "intercept plus a call over it" =>
            ((:(m = level .+ exp.(state)),), (p, s) -> p.level .+ exp.(s)),
        "a definition over it plus a number" =>
            ((:(background = level .+ state), :(m = background .+ 0.0)),
                (p, s) -> p.level .+ s),
    )
    for (label, (location, expected)) in cases
        @testset "$label" begin
            src = _ao_scan_source(location...)
            data = Dict{Symbol,Any}(:n => T, :x => X, :y => Y)
            fit = bind_data(lower_rkppl(src, data; conditioned = (:y,),
                mod = @__MODULE__), data)
            design = bind_data(fit, Dict{Symbol,Any}(:n => T, :x => X))
            @test ReactiveKernelsPPL._absent_observations(design) == [:y]
            @test size(design.columns[:y]) == (T,)
            built = build_kernel(fit)
            for p in ((rho = 0.4, level = -0.3, b = 1.7), (rho = 2.1, level = 0.8, b = -0.6))
                u = unconstrain(built.layout, p)
                m = expected(p, _ao_scan_state(p.rho, X))
                for graph in (built, build_kernel(design))
                    @test _ao_eval(prepare_query(graph, design, (:m,)), u) ≈ m rtol = 1e-12
                    @test _ao_eval(prepare_query(graph, design, :observations), u).y.location ≈
                        m rtol = 1e-12
                    laws = predictive_laws(prepare_predictive(graph, design), u).y
                    @test size(laws) == (T,)
                    @test mean.(laws) ≈ m rtol = 1e-12
                end
                # The fit evaluates the same values and its posterior.
                @test _ao_eval(prepare_query(built, fit, (:m,)), u) ==
                    _ao_eval(prepare_query(built, design, (:m,)), u)
                @test _ao_eval(prepare_query(built, fit, :likelihood), u) ≈
                    sum(logpdf.(Normal.(m, 1.0), Y)) rtol = 1e-12
            end
            @test _ao_refused(() -> prepare_query(built, design, :sampler), :y)
            # Ordinary Reverse gradients of the fit's posterior.
            u = unconstrain(built.layout, (rho = 0.7, level = 0.2, b = 0.9))
            sampler = prepare_sampler(built, fit, u; backend = _AO_BACKEND)
            value, g = sampler_value_and_gradient!(sampler, zeros(length(u)), u)
            post = prepare_query(built, fit, :sampler)
            @test value ≈ _ao_eval(post, u) rtol = 1e-12
            h = 1e-6
            fd = [(_ao_eval(post, u .+ h .* (1:length(u) .== k)) -
                _ao_eval(post, u .- h .* (1:length(u) .== k))) / 2h for k in eachindex(u)]
            @test g ≈ fd rtol = 1e-6
        end
    end
    # The reporter's spelling: a model call that leaves the response out.
    model = @rkppl begin
        rho ~ LogNormal(0.0, 1.0)
        level ~ Normal(0.0, 1.0)
        @scan begin
            state[1] = x[1]
            for t in 2:n
                state[t] = exp(-rho) * state[t - 1] + x[t]
            end
        end
        m = level .+ state
        y .~ Normal.(m, 1.0)
    end
    design = model(; n = T, x = X)
    built = build_kernel(design)
    u = unconstrain(built.layout, (rho = 0.5, level = 1.1))
    @test _ao_eval(prepare_query(built, design, (:m,)), u) ≈
        1.1 .+ _ao_scan_state(0.5, X) rtol = 1e-12
end

# A law argument over a design matrix (`X * b`) has `size(X, 1)` rows while
# no per-observation column carries them: the matrix is read whole by the
# product. An absent response takes those rows, so the design binds the fit's
# program and draws one value per design row (snag rkppl-absent-res-61909bf1).
@testset "absent observations: a law argument over a design-matrix product" begin
    B = [0.25, -0.4]
    fitX = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    cases = (
        "inline location" => (quote
            b[1:K] .~ Normal.(0, 1)
            y .~ Normal.(X * b, 1)
        end, [-1.0, 0.5, 2.0], X -> (mean = X * B, std = ones(size(X, 1)))),
        "assigned location" => (quote
            b[1:K] .~ Normal.(0, 1)
            eta = X * b
            y .~ Normal.(eta, 1)
        end, [-1.0, 0.5, 2.0], X -> (mean = X * B, std = ones(size(X, 1)))),
        "location plus a sampled intercept" => (quote
            b[1:K] .~ Normal.(0, 1)
            a ~ Normal(0, 1)
            y .~ Normal.(a .+ X * b, 1)
        end, [-1.0, 0.5, 2.0], X -> (mean = 0.5 .+ X * B, std = ones(size(X, 1)))),
        "log-link rate" => (quote
            b[1:K] .~ Normal.(0, 1)
            y .~ Poisson.(exp.(X * b))
        end, [1, 0, 3], X -> (mean = exp.(X * B), std = sqrt.(exp.(X * B)))),
        "scale" => (quote
            b[1:K] .~ Normal.(0, 1)
            y .~ Normal.(0, exp.(X * b))
        end, [-1.0, 0.5, 2.0], X -> (mean = zeros(size(X, 1)), std = exp.(X * B))),
    )
    for (label, (src, Y, oracle)) in cases
        @testset "$label" begin
            data = Dict{Symbol,Any}(:X => fitX, :K => 2, :y => Y)
            fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
            built = build_kernel(fit)
            u = unconstrain(built.layout, occursin("intercept", label) ?
                (; a = 0.5, b = B) : (; b = B))
            for X in ([2.0 -1.0; 0.5 3.0], [2.0 -1.0; 0.5 3.0; 1.0 1.0; -2.0 0.5; 0.0 1.0])
                n = size(X, 1)
                design = bind_data(fit, Dict{Symbol,Any}(:X => X, :K => 2))
                @test ReactiveKernelsPPL._absent_observations(design) == [:y]
                @test size(design.columns[:y]) == (n,)
                expected = oracle(X)
                for graph in (built, build_kernel(design))
                    pred = prepare_predictive(graph, design)
                    laws = predictive_laws(pred, u).y
                    @test size(laws) == (n,)
                    @test mean.(laws) ≈ expected.mean rtol = 1e-12
                    @test std.(laws) ≈ expected.std rtol = 1e-12
                    @test size(pred(u, Xoshiro(3)).y) == (n,)
                end
            end
        end
    end
    # Rows a per-observation column gives must agree with the matrix's.
    src = quote
        b[1:K] .~ Normal.(0, 1)
        y .~ Normal.(X * b .+ x, 1)
    end
    data = Dict{Symbol,Any}(:X => fitX, :x => [1.0, 2.0, 3.0], :K => 2, :y => [-1.0, 0.5, 2.0])
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    @test size(bind_data(fit, Dict{Symbol,Any}(:X => fitX[1:2, :], :x => [1.0, 2.0],
        :K => 2)).columns[:y]) == (2,)
    e = try
        bind_data(fit, Dict{Symbol,Any}(:X => fitX[1:2, :], :x => [1.0, 2.0, 3.0], :K => 2))
    catch err
        err
    end
    @test e isa ContractValidationError
    @test occursin("law argument of the absent response y has 2 rows", sprint(showerror, e))
end

@testset "absent observations: what stays refused" begin
    X = _ao_x(6)
    data = Dict{Symbol,Any}(:x => X, :x_fit => X, :y => X)
    fit = bind_data(lower_rkppl(_AO_REPORTER, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    # Only observations may be absent: other data stay required.
    @test_throws ContractValidationError bind_data(fit, Dict{Symbol,Any}(:x_fit => X))
    # Other factor levels are the same program, on the same build.
    src = quote
        a ~ Normal(0, 1); s ~ Exponential(1)
        c[levels(g)] .~ Normal.(0, 1)
        y .~ Normal.(a .+ c[g], s)
    end
    gfit = bind_data(lower_rkppl(src, Dict{Symbol,Any}(:g => [1, 2, 1, 2], :y => X[1:4]);
        conditioned = (:y,), mod = @__MODULE__), Dict{Symbol,Any}(:g => [1, 2, 1, 2], :y => X[1:4]))
    gbuilt = build_kernel(gfit)
    d = bind_data(gfit, Dict{Symbol,Any}(:g => [1, 2, 3]))
    u = [0.2, -0.1, 0.3, -0.4, 0.1]
    @test Base.invokelatest(prepare_query(gbuilt, d, :prior), u) ≈
        Base.invokelatest(prepare_query(build_kernel(d), d, :prior), u)
    # The documented raw cut reads the binding's columns: available values
    # evaluate, and reading the absent response names it.
    d = bind_data(fit, Dict{Symbol,Any}(:x => X[1:2], :x_fit => X))
    ks = Tuple(sort!(collect(keys(d.columns))))
    bound = NamedTuple{ks}(Tuple(d.columns[k] for k in ks))
    u = unconstrain(built.layout, (; a = 0.5, b = 1.5, s = 1.0))
    mu = Base.invokelatest(ReactiveKernels.prepare(built.spec; have = (:unconstrained, ks...),
        want = (:mu,), bound), u)
    @test mu ≈ 0.5 .+ 1.5 .* (X[1:2] .- mean(X)) ./ std(X) rtol = 1e-12
    @test_throws ReactiveKernelsPPL.AbsentObservationError Base.invokelatest(
        ReactiveKernels.prepare(built.spec; have = (:unconstrained, ks...),
            want = (:likelihood,), bound), u)
end
