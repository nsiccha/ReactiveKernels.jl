using DifferentiationInterface
using Enzyme
using LinearAlgebra
using Random
using ReactiveKernels
using ReactiveKernelsPPL
using Statistics
using Test

# The generated summed-plate reverse (ReactiveKernels `with_plate_reverse`,
# decision ReactiveKernels:plate-reverse 0ayxb72) against the backend's
# ordinary reverse over the same prepared program: equal values, gradients to
# rounding, and every plate program either a rule or a named fallback.

module PlateReverseModels end

_prv_stdz(x) = (x .- mean(x)) ./ std(x)

function _prv_build(model, data, names)
    plan = lower_rkppl(model, names; mod = PlateReverseModels, conditioned = names)
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    built, bound
end

function _prv_compare(built, bound; points = 5, seed = 1)
    n = built.layout.total
    pts = [0.4 .* randn(MersenneTwister(seed + k), n) for k in 1:points]
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    q0 = with_plate_reverse(false) do
        prepare_sampler(built, bound, pts[1]; backend)
    end
    q1 = with_plate_reverse(true) do
        prepare_sampler(built, bound, pts[1]; backend)
    end
    report = with_plate_reverse(true) do
        plate_reverse_report(q1.kernel)
    end
    g0, g1 = similar(pts[1]), similar(pts[1])
    for p in pts
        v0, _ = sampler_value_and_gradient!(q0, g0, p)
        v1, _ = sampler_value_and_gradient!(q1, g1, p)
        @test isapprox(v1, v0; rtol = 1e-12)
        @test isapprox(g1, g0; rtol = 1e-9, atol = 1e-12)
    end
    report
end

_prv_rules(report) = count(r -> last(r) == "rule", report)

# Group cells gathering per-row values that stay a lazy cell broadcast
# (`mu = a .+ b[group]`, `_cell_array_broadcast`; test_cell_composed_gathers.jl):
# such an operand reaches a plate program as a struct of an active scalar and an
# array, which Enzyme passes as `MixedDuplicated`. The rule does not write that
# shadow, so the call must take Enzyme's ordinary reverse, never a zero.
const _PRV_CELL_BROADCAST = @rkppl begin
    b[1:ngroup] .~ Normal.(0, 1)
    a ~ Normal(0, 1)
    s0 ~ Normal(0, 1)
    s1 ~ Normal(0, 1)
    mu = a .+ b[group]
    sigma = exp.(s0 .+ s1 .* x)
    @plate for i = eachindex(rows)
        loc[i] = mu[rows[i]]
        scale[i] = sigma[rows[i]]
    end
    @plate for i = eachindex(y)
        y[i] .~ Normal.(loc[i], scale[i])
    end
end

@testset "generated summed-plate reverse" begin
    @testset "gauss_ri: gathered offset, guarded Normal density (N = $N)" for (N, J) in
            ((1, 1), (7, 3), (200, 5), (2000, 50))
        rng = MersenneTwister(12)
        x = N == 1 ? [0.3] : _prv_stdz(randn(rng, N))
        g = [mod1(i, J) for i in 1:N]
        y = 1 .+ 0.5 .* x .+ (0.7 .* randn(rng, J))[g] .+ randn(rng, N)
        built, bound = _prv_build(quote
            a ~ Normal(0, 5)
            b ~ Normal(0, 1)
            sd ~ Exponential(1)
            sigma ~ Exponential(1)
            z[1:J] .~ Normal.(0, 1)
            mu = a .+ b .* x .+ sd .* z[g]
            y .~ Normal.(mu, sigma)
        end, Dict(:y => y, :x => x, :g => g, :J => J), (:y, :x, :g, :J))
        report = _prv_compare(built, bound)
        # The likelihood plate takes the generated reverse.
        @test any(r -> first(r) === :_ppl_lik_y_resp && last(r) == "rule", report)
    end

    @testset "gauss_ri with sorted groups: contiguous index runs (N = $N)" for (N, J) in
            ((64, 4), (200, 5))
        # The primal sums contiguous groups into run partials. Its preserved
        # flat arm supplies the derivative graph, whose cell loop can then use
        # the same runs. Check both the two-pass and one-pass size regimes:
        # coverage must never omit the likelihood's contribution. Where the
        # backend cannot hand a rule the run metadata (the Enzyme extension
        # without dogfood repair `unchanged_custom_rule_roots`), the plate
        # keeps the backend's reverse and the report names that refusal.
        rng = MersenneTwister(13)
        x = _prv_stdz(randn(rng, N))
        g = [cld(i * J, N) for i in 1:N]
        y = 1 .+ 0.5 .* x .+ (0.7 .* randn(rng, J))[g] .+ randn(rng, N)
        built, bound = _prv_build(quote
            a ~ Normal(0, 5)
            b ~ Normal(0, 1)
            sd ~ Exponential(1)
            sigma ~ Exponential(1)
            z[1:J] .~ Normal.(0, 1)
            mu = a .+ b .* x .+ sd .* z[g]
            y .~ Normal.(mu, sigma)
        end, Dict(:y => y, :x => x, :g => g, :J => J), (:y, :x, :g, :J))
        report = _prv_compare(built, bound)
        expected = something(ReactiveKernels._PR_INDEX_RUN_REFUSAL[], "rule")
        @test any(r -> first(r) === :_ppl_lik_y_resp && last(r) == expected, report)
    end

    @testset "stable rewrites: sigma = exp(u) at the edges of exp" begin
        # The stable rewrites (on by default) compute the Normal law's
        # log(scale) of sigma = exp(u) as a `_rk_*_of` helper call. The
        # generated reverse expands each helper into the method its operands
        # select (todo 0mcy364), so the plate keeps the rule, and its gradient
        # follows the stable form where exp(u) overflows or underflows.
        rng = MersenneTwister(12)
        N, J = 7, 3
        x = _prv_stdz(randn(rng, N))
        g = [mod1(i, J) for i in 1:N]
        y = 1 .+ 0.5 .* x .+ (0.7 .* randn(rng, J))[g] .+ randn(rng, N)
        built, bound = _prv_build(quote
            a ~ Normal(0, 5)
            b ~ Normal(0, 1)
            sd ~ Exponential(1)
            sigma ~ Exponential(1)
            z[1:J] .~ Normal.(0, 1)
            mu = a .+ b .* x .+ sd .* z[g]
            y .~ Normal.(mu, sigma)
        end, Dict(:y => y, :x => x, :g => g, :J => J), (:y, :x, :g, :J))
        k = findfirst(==(:sigma), coordinate_names(built.layout))
        @test k !== nothing
        n = built.layout.total
        p0 = 0.4 .* randn(MersenneTwister(3), n)
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        q0 = with_plate_reverse(false) do
            prepare_sampler(built, bound, p0; backend)
        end
        q1 = with_plate_reverse(true) do
            prepare_sampler(built, bound, p0; backend)
        end
        report = with_plate_reverse(true) do
            plate_reverse_report(q1.kernel)
        end
        @test any(r -> first(r) === :_ppl_lik_y_resp && last(r) == "rule", report)
        same(a, b) = isequal(a, b) || isapprox(a, b; rtol = 1e-9, atol = 1e-12)
        g0, g1 = similar(p0), similar(p0)
        # At u = ±800 the Exponential(1) prior's own -exp(u) term over- or
        # underflows whatever the likelihood does, so there the rule is held
        # to the backend's value and gradient only; where the model is finite,
        # so must the gradient be.
        for u in (-800.0, -40.0, 0.5, 700.0, 800.0)
            p = copy(p0)
            p[k] = u
            v0, _ = sampler_value_and_gradient!(q0, g0, p)
            v1, _ = sampler_value_and_gradient!(q1, g1, p)
            @test isequal(v1, v0) || isapprox(v1, v0; rtol = 1e-12)
            @test all(same.(g1, g0))
            abs(u) < 800 && @test all(isfinite, g1)
        end
    end

    @testset "a pointwise plate's buffer, filled in place, feeding the likelihoods" begin
        # `mu` has two readers, so the lowering allocates it
        # (`_plate_similar_output`) and a pointwise plate fills it in place
        # (`mu[index] = value`). The rule's activity analysis must see that
        # write: an assignment-only analysis took the buffer for a constant
        # and returned no gradient through it (a downstream application’s calibrated hourly
        # amplitudes, todo 093ym5a).
        rng = MersenneTwister(31)
        N, J = 120, 6
        x = _prv_stdz(randn(rng, N))
        g = [mod1(i, J) for i in 1:N]
        y1 = 1 .+ 0.5 .* x .+ randn(rng, N)
        y2 = 1 .+ 0.5 .* x .+ 2 .* randn(rng, N)
        built, bound = _prv_build(quote
            a ~ Normal(0, 5)
            b ~ Normal(0, 1)
            s1 ~ Exponential(1)
            s2 ~ Exponential(1)
            z[1:J] .~ Normal.(0, 1)
            mu = a .+ b .* x .+ z[g]
            y1 .~ Normal.(mu, s1)
            y2 .~ Normal.(mu, s2)
        end, Dict(:y1 => y1, :y2 => y2, :x => x, :g => g, :J => J), (:y1, :y2, :x, :g, :J))
        n = built.layout.total
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        p0 = 0.4 .* randn(MersenneTwister(4), n)
        q1 = with_plate_reverse(true) do
            prepare_sampler(built, bound, p0; backend)
        end
        @test occursin("_plate_similar_output", string(q1.kernel.ast))
        report = _prv_compare(built, bound)
        @info "plate reverse: pointwise buffer" report
        @test count(r -> last(r) == "rule", report) >= 2
    end

    @testset "a lazy cell broadcast operand (MixedDuplicated)" begin
        ngroup, n = 6, 90
        group = [mod1(r, ngroup) for r in 1:n]
        rows = [findall(==(g), group) for g in 1:ngroup]
        x = [cos(2pi * r / 7) for r in 1:n]
        yrow = [0.3 + 0.5 * x[r] + 0.2 * sin(3r) for r in 1:n]
        bound = _PRV_CELL_BROADCAST(; ngroup, group, rows, x) | (; y = [yrow[r] for r in rows])
        built = build_kernel(bound)
        report = _prv_compare(built, bound)
        @info "plate reverse: lazy cell broadcast" report
        @test !isempty(report)
    end

    @testset "a lazy cell broadcast of arrays only (Duplicated)" begin
        # `mu = X * (beta .* s) .+ z` stays a lazy cell broadcast of the
        # computed product and the latent vector. With no active scalar inside
        # it, Enzyme passes it as `Duplicated`, with a shadow of the same lazy
        # structure, which has no entries to add a cell's cotangent into:
        # preparation failed with "setindex! not defined for _CellBroadcast"
        # (PosteriorDB UKDrivers, snag generated-plate-56eaf6e3), or, under a
        # registered Enzyme, with its readonly-proof exception. The program
        # keeps the backend's reverse, and the report names why.
        rng = MersenneTwister(23)
        N, K = 40, 3
        X = randn(rng, N, K)
        y = randn(rng, N)
        built, bound = _prv_build(quote
            beta[1:K] .~ Normal.(0, 1)
            z[1:N] .~ Normal.(0, 1)
            sigma ~ Exponential(1)
            mu = X * (beta .* s) .+ z
            y .~ Normal.(mu, sigma)
        end, Dict(:y => y, :X => X, :N => N, :K => K, :s => [0.5, 1.0, 2.0]), (:y, :X, :N, :K, :s))
        report = _prv_compare(built, bound)
        @info "plate reverse: lazy cell broadcast of arrays" report
        @test any(r -> first(r) === :_ppl_lik_y_resp && occursin("lazy cell array", last(r)), report)
        # The adapter's backstop: a lazy cell array is never covered as a
        # batched operand, whatever the preparation decided.
        RK = ReactiveKernels
        ext = Base.get_extension(RK, :ReactiveKernelsEnzymeExt)
        lazy = RK._cell_array_broadcast(Base.Broadcast.broadcasted(+, [1.0, 2.0], [3.0, 4.0]))
        shadow = RK._cell_array_broadcast(Base.Broadcast.broadcasted(+, [0.0, 0.0], [0.0, 0.0]))
        @test lazy isa RK._CellArray
        @test !ext._pr_covers(Val(()), Val((1,)), (Duplicated(lazy, shadow),))
        @test ext._pr_covers(Val(()), Val((1,)), (Duplicated([1.0, 2.0], [0.0, 0.0]),))
    end

    @testset "a plate program with more operands than map unrolls" begin
        # 24 covariates, each with its own coefficient: the likelihood's plate
        # program takes about 50 operands. Past 32, `map` over the operand
        # tuple loses its element types; the Enzyme adapter must still infer
        # the rule's primal and tape (a downstream application’s SH program, about 40 operands).
        rng = MersenneTwister(21)
        N, K = 60, 24
        xs = [Symbol(:x, k) for k in 1:K]
        bs = [Symbol(:b, k) for k in 1:K]
        data = Dict{Symbol,Any}(xs[k] => _prv_stdz(randn(rng, N)) for k in 1:K)
        data[:y] = 1 .+ sum(0.1 .* data[xs[k]] for k in 1:K) .+ randn(rng, N)
        mu = foldl((acc, k) -> :($acc .+ $(bs[k]) .* $(xs[k])), 1:K; init = :a)
        model = Expr(:block, :(a ~ Normal(0, 5)), (:($(bs[k]) ~ Normal(0, 1)) for k in 1:K)...,
                     :(sigma ~ Exponential(1)), :(mu = $mu), :(y .~ Normal.(mu, sigma)))
        built, bound = _prv_build(model, data, (:y, xs...))
        report = _prv_compare(built, bound)
        # The bound Gaussian likelihood is summed from least-squares statistics,
        # which the generated reverse leaves to the backend.
        @test any(r -> occursin("bound statistics", last(r)), report)
        # Without the statistics its plate keeps every operand and is eligible
        # for a rule. This dense call runs inline; only a one-pass call reaches
        # the adapter's unrolled operand tuple.
        report = with_bound_statistics(false) do
            built, bound = _prv_build(model, data, (:y, xs...))
            _prv_compare(built, bound)
        end
        @test any(r -> first(r) === :_ppl_lik_y_resp && last(r) == "rule", report)
    end

    @testset "gauss_fe: design product feeding the plate" begin
        rng = MersenneTwister(11)
        N, K = 300, 3
        X = randn(rng, N, K)
        y = 1 .+ X * [0.3, -0.2, 0.5] .+ randn(rng, N)
        built, bound = _prv_build(quote
            a ~ Normal(0, 5)
            beta[1:K] .~ Normal.(0, 1)
            sigma ~ Exponential(1)
            mu = a .+ X * beta
            y .~ Normal.(mu, sigma)
        end, Dict(:y => y, :X => X, :K => K), (:y, :X, :K))
        report = _prv_compare(built, bound)
        @test !isempty(report)
    end

    @testset "Poisson log link" begin
        rng = MersenneTwister(13)
        N, J = 400, 8
        x = randn(rng, N); g = [mod1(i, J) for i in 1:N]
        y = [rand(rng, 0:6) for _ in 1:N]
        built, bound = _prv_build(quote
            a ~ Normal(0, 2)
            b ~ Normal(0, 1)
            sd ~ Exponential(1)
            z[1:J] .~ Normal.(0, 1)
            eta = a .+ b .* x .+ sd .* z[g]
            y .~ Poisson.(exp.(eta))
        end, Dict(:y => y, :x => x, :g => g, :J => J), (:y, :x, :g, :J))
        _prv_compare(built, bound)
    end

    @testset "Bernoulli logit link" begin
        rng = MersenneTwister(14)
        N, J = 400, 8
        x = randn(rng, N); g = [mod1(i, J) for i in 1:N]
        y = [rand(rng, Bool) for _ in 1:N]
        built, bound = _prv_build(quote
            a ~ Normal(0, 2)
            b ~ Normal(0, 1)
            sd ~ Exponential(1)
            z[1:J] .~ Normal.(0, 1)
            eta = a .+ b .* x .+ sd .* z[g]
            y .~ Bernoulli.(logistic.(eta))
        end, Dict(:y => y, :x => x, :g => g, :J => J), (:y, :x, :g, :J))
        _prv_compare(built, bound)
    end

    # Evidence wrappers, counts with trials, overdispersion and absent
    # responses over the same gathered predictor. A plate the generator does
    # not differentiate falls back to the backend's reverse, with equal results.
    @testset "families and evidence: $(name)" for (name, extra, lik, data) in (
            ("Binomial with trials", nothing, :(y .~ Binomial.(n, logistic.(eta))),
                rng -> Dict{Symbol,Any}(:n => fill(5, 120), :y => rand(rng, 0:5, 120))),
            ("NegativeBinomial2", :(phi ~ Exponential(1)),
                :(y .~ NegativeBinomial2.(exp.(eta), phi)),
                rng -> Dict{Symbol,Any}(:y => rand(rng, 0:9, 120))),
            ("truncated Normal", :(sigma ~ Exponential(1)),
                :(y .~ truncated.(Normal.(eta, sigma), lo, Inf)),
                rng -> (y = randn(rng, 120); Dict{Symbol,Any}(:y => y, :lo => y .- 1.5))),
            ("interval censored Normal", :(sigma ~ Exponential(1)),
                :(y .~ interval_censored.(Normal.(eta, sigma), hi)),
                rng -> (y = randn(rng, 120); Dict{Symbol,Any}(:y => y, :hi => y .+ 1.0))),
            ("censored counts", nothing,
                :(y .~ censored.(Poisson.(exp.(eta)), 0, hi)),
                rng -> Dict{Symbol,Any}(:y => rand(rng, 0:3, 120), :hi => fill(3, 120))),
            ("absent responses", :(sigma ~ Exponential(1)),
                :(y .~ Normal.(eta, sigma)),
                rng -> Dict{Symbol,Any}(:y => Union{Missing,Float64}[
                    isodd(i) ? missing : randn(rng) for i in 1:120])))
        rng = MersenneTwister(21)
        N, J = 120, 6
        x = randn(rng, N); g = [mod1(i, J) for i in 1:N]
        model = quote
            a ~ Normal(0, 2)
            b ~ Normal(0, 1)
            sd ~ Exponential(1)
            z[1:J] .~ Normal.(0, 1)
            eta = a .+ b .* x .+ sd .* z[g]
            $lik
        end
        extra === nothing || insert!(model.args, 1, extra)
        d = merge(Dict{Symbol,Any}(:x => x, :g => g, :J => J), data(rng))
        built, bound = _prv_build(model, d, Tuple(keys(d)))
        report = _prv_compare(built, bound)
        @info "plate reverse: $name" report
        if name in ("NegativeBinomial2", "truncated Normal", "interval censored Normal",
                    "censored counts")
            # Check every total, including each partition of the censored counts.
            # A plate whose authored checks its argument types cannot prove has
            # a second, checked arm (RK 0.1.448), taken only for types the
            # rule's schedule does not cover; the arm the test's `Float64`
            # values take is the rule.
            @test any(r -> last(r) == "rule", report)
            @test all(r -> last(r) == "rule" ||
                           last(r) == ReactiveKernels._PR_CHECKED_ARM, report)
        end
    end

    # The rule has no forward branch of its own: forward mode, and so reverse
    # over forward, differentiates the plate program as before.
    @testset "Hessian-vector products" begin
        rng = MersenneTwister(16)
        N, J = 150, 6
        x = randn(rng, N); g = [mod1(i, J) for i in 1:N]
        y = 1 .+ 0.5 .* x .+ randn(rng, N)
        built, bound = _prv_build(quote
            a ~ Normal(0, 5)
            b ~ Normal(0, 1)
            sd ~ Exponential(1)
            sigma ~ Exponential(1)
            z[1:J] .~ Normal.(0, 1)
            mu = a .+ b .* x .+ sd .* z[g]
            y .~ Normal.(mu, sigma)
        end, Dict(:y => y, :x => x, :g => g, :J => J), (:y, :x, :g, :J))
        n = built.layout.total
        u = 0.3 .* randn(MersenneTwister(3), n)
        v = randn(MersenneTwister(4), n)
        q = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
        so = SecondOrder(AutoEnzyme(; mode = Enzyme.Reverse), AutoEnzyme(; mode = Enzyme.Forward))
        h0 = with_plate_reverse(false) do
            prepare_ad_hvp(q.kernel, so, (v,), u; active = :unconstrained)
        end
        h1 = with_plate_reverse(true) do
            prepare_ad_hvp(q.kernel, so, (v,), u; active = :unconstrained)
        end
        (hv0,) = ad_hvp(h0, (v,), u)
        (hv1,) = ad_hvp(h1, (v,), u)
        @test isapprox(hv1, hv0; rtol = 1e-9, atol = 1e-12)
        gr0, (hg0,) = ad_gradient_and_hvp(h0, (v,), u)
        gr1, (hg1,) = ad_gradient_and_hvp(h1, (v,), u)
        @test isapprox(gr1, gr0; rtol = 1e-9, atol = 1e-12)
        @test isapprox(hg1, hg0; rtol = 1e-9, atol = 1e-12)
    end

    @testset "cell loops in either @simd expansion; other loops fall back" begin
        RK = ReactiveKernels
        # Julia 1.10–1.12's `@simd` binds `let r = R`; 1.13's hygienic `@simd`
        # binds the same inside a block. The generated reverse found no cell
        # loop in the 1.13 form and kept each loop forward-only, so every
        # opted-in gradient lost its plates' contributions without an error
        # (snag plate-reverse-wr-8f83d36c). Both forms are cell loops.
        simd = macroexpand(RK, Expr(:macrocall, GlobalRef(Base, Symbol("@simd")),
            LineNumberNode(0), Expr(:for, :(lin = R),
                Expr(:block, :(idx = CartesianIndex(lin)), :(t = t + v)))))
        loop = only(a for a in simd.args if Meta.isexpr(a, :let))
        binding = loop.args[1]
        bare = Meta.isexpr(binding, :block) ?
            only(b for b in binding.args if !(b isa LineNumberNode)) : binding
        for b in (bare, Expr(:block, bare))
            found = RK._pr_cell_loop(Expr(:block, Expr(:let, b, loop.args[2]), nothing))
            @test found !== nothing
            @test found[1] === :R && found[2] === :lin
        end
        # A loop the generated reverse does not differentiate, over an active
        # operand, makes the program fall back: kept forward-only, it would
        # contribute nothing to the gradient.
        ast = :(function (x, n)
            t = $(GlobalRef(RK, :_plate_total_seed))(Float64, 0.0)
            for i in 1:n
                t = $(GlobalRef(RK, :_plate_total_add))(t, x * i)
            end
            out = $(GlobalRef(RK, :_plate_total_value))(t)
            out
        end)
        err = try
            RK._pr_program_reverse(ast, [:x], RK, Dict{Symbol,Any}())
            nothing
        catch e
            e
        end
        @test err isa RK._PRIneligible
        @test err isa RK._PRIneligible && occursin("not a summed cell loop", err.reason)
    end

    @testset "off by default" begin
        rng = MersenneTwister(15)
        N, J = 50, 5
        x = randn(rng, N); g = [mod1(i, J) for i in 1:N]; y = randn(rng, N)
        built, bound = _prv_build(quote
            a ~ Normal(0, 5)
            sd ~ Exponential(1)
            sigma ~ Exponential(1)
            z[1:J] .~ Normal.(0, 1)
            mu = a .+ sd .* z[g]
            y .~ Normal.(mu, sigma)
        end, Dict(:y => y, :x => x, :g => g, :J => J), (:y, :x, :g, :J))
        u = zeros(built.layout.total)
        q = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
        @test ReactiveKernels._plate_reverse_enabled() === false
        # Without the switch, no rule enters the AD kernel.
        @test !occursin("_PlateSumRule", string(typeof(q)))
    end
end
