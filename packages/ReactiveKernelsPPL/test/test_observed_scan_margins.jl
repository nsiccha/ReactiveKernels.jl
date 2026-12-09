module ObservedScanMarginTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions
import DifferentiationInterface as DI
import Enzyme

# A dotted seed or step of an observed `@scan` carried array observes its
# entry as Julia's broadcast does (rkppl-use §5, "Vector-valued entries"):
# an entry holding a vector of reals has one density per margin, each under
# the law its broadcast arguments give that margin. Oracles are independent
# Distributions.jl loops over (index, time, margin).

module MarginTypeStability
import ReactiveKernels
include(joinpath(pkgdir(ReactiveKernels), "test", "type_stability_audit.jl"))
end
using .MarginTypeStability.TypeStabilityAudit: findings, ad_call_findings

build(program, data; observed = (:y,), mod = @__MODULE__) = begin
    plan = lower_rkppl(program, data; conditioned = observed, mod)
    bound = bind_data(plan, data)
    (; plan, bound, built = build_kernel(bound))
end

raw(f, u, name) = begin
    e = only(e for e in f.built.layout.entries if e.name === name)
    u[e.offset:(e.offset + e.size - 1)]
end

leaves(x::Real) = [x]
leaves(x::AbstractArray) = reduce(vcat, map(leaves, x); init = Float64[])
shape(x::Real) = ()
shape(x::AbstractArray) = map(shape, x)

# `oracle(u)` returns (; prior, likelihood, jac, pointwise), the pointwise
# densities nested as the observed data are.
function check(f, oracle; shifts = (0.0, 0.17), name = :y)
    n = f.built.layout.total
    initial = [0.11cos(i) for i in 1:n]
    sampler = prepare_sampler(f.built, f.bound, initial;
        backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
    prior = prepare_query(f.built, f.bound, :prior)
    likelihood = prepare_query(f.built, f.bound, :likelihood)
    pointwise = prepare_query(f.built, f.bound, :pointwise)
    data = deepcopy(f.bound.columns[name])
    for shift in shifts
        u = initial .+ shift
        expected = oracle(u)
        saved = copy(u)
        value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ expected.prior + expected.likelihood + expected.jac rtol = 1e-11
        h = cbrt(eps(Float64))
        posterior(x) = (o = oracle(x); o.prior + o.likelihood + o.jac)
        fd = map(eachindex(u)) do i
            up, dn = copy(u), copy(u)
            up[i] += h
            dn[i] -= h
            (posterior(up) - posterior(dn)) / (2h)
        end
        @test gradient ≈ fd rtol = 2e-6 atol = 2e-7
        @test Base.invokelatest(prior, u) ≈ expected.prior rtol = 1e-11 atol = 1e-12
        @test Base.invokelatest(likelihood, u) ≈ expected.likelihood rtol = 1e-11 atol = 1e-12
        pw = getproperty(Base.invokelatest(pointwise, u), name)
        @test shape(pw) == shape(expected.pointwise)
        @test leaves(pw) ≈ leaves(expected.pointwise) rtol = 1e-11 atol = 1e-12
        @test u == saved
    end
    @test f.bound.columns[name] == data
    return nothing
end

structure(program) = [(e.kind, e.depth) for e in recipe_inventory(program)
    if e.kind !== :ordinary]

# The prepared sampler is concretely typed, its derivative included (as
# `test_observed_scan.jl`'s observed scan samplers are; RK's "Concrete
# programs" constraint).
function concrete(f)
    u = [0.05 * sin(i) for i in 1:f.built.layout.total]
    q = @test_logs min_level = Base.CoreLogging.Warn prepare_sampler(
        f.built, f.bound, u; backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
    @test isfinite(q(u))
    @test isempty(findings(q.kernel, (Vector{Float64},)))
    @test isempty(ad_call_findings(q.ad, u))
end

# The reported model (snag `rkppl-dotted-vec-b3dd4f99`): two independent
# margins per subject and time, each margin's previous value in its mean.
margins = quote
    mu ~ Normal(0, 1)
    @plate for i in eachindex(y)
        @scan begin
            y[i][1] .~ Normal.(mu .+ cell_shift[i], 1)
            for t in 2:length(y[i])
                y[i][t] .~ Normal.(mu .+ 0.2 .* y[i][t - 1], 1)
            end
        end
    end
end

margin_series(n, m, k) = [[0.3sin(0.7t + 1.3j + k) + 0.05t for j in 1:m] for t in 1:n]

function margins_oracle(f, y, shift)
    u -> begin
        mu = only(raw(f, u, :mu))
        pw = map(eachindex(y)) do i
            map(eachindex(y[i])) do t
                loc = t == 1 ? mu .+ shift[i] : mu .+ 0.2 .* y[i][t - 1]
                logpdf.(Normal.(loc, 1), y[i][t])
            end
        end
        (; prior = logpdf(Normal(0, 1), mu), likelihood = sum(leaves(pw)), jac = 0.0,
            pointwise = pw)
    end
end

@testset "a dotted observed scan observes each margin of a vector entry" begin
    # The reporter's data: 2 subjects x 3 times x 2 margins, with its oracle
    # values at mu = 0.35 and -0.25.
    Y = [[[0.2, 0.1], [0.5, -0.3], [0.9, 0.4]], [[0.4, -0.1], [-0.7, 0.2], [0.3, 0.6]]]
    S = [[0.1, 0.2], [0.3, 0.4]]
    f = build(margins, (; y = Y, cell_shift = S))
    @test coordinate_names(f.built.layout) == [:mu]
    check(f, margins_oracle(f, Y, S))
    concrete(f)
    resid(mu) = [Y[i][t][j] - (t == 1 ? mu + S[i][j] : mu + 0.2Y[i][t - 1][j])
        for i in eachindex(Y) for t in eachindex(Y[i]) for j in eachindex(Y[i][t])]
    likelihood = prepare_query(f.built, f.bound, :likelihood)
    for mu in (0.35, -0.25)
        @test Base.invokelatest(likelihood, [mu]) ≈ sum(logpdf.(Normal(), resid(mu))) rtol = 1e-12
    end
    # The model call conditions the same way.
    m = @rkppl begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(y)
            @scan begin
                y[i][1] .~ Normal.(mu .+ cell_shift[i], 1)
                for t in 2:length(y[i])
                    y[i][t] .~ Normal.(mu .+ 0.2 .* y[i][t - 1], 1)
                end
            end
        end
    end
    plan = m(; cell_shift = S) | (; y = Y)
    built = build_kernel(plan)
    @test Base.invokelatest(prepare_query(built, plan, :likelihood), [0.35]) ≈
        sum(logpdf.(Normal(), resid(0.35))) rtol = 1e-12
    # Ragged: subjects differ in length and in their number of margins.
    for (lengths, widths) in (([3, 1, 4], [2, 3, 1]), ([5, 2], [4, 2]))
        y = [margin_series(n, w, i) for (i, (n, w)) in enumerate(zip(lengths, widths))]
        shift = [[0.1i - 0.05j for j in 1:w] for (i, w) in enumerate(widths)]
        g = build(margins, (; y, cell_shift = shift))
        check(g, margins_oracle(g, y, shift))
        # Each subject's entries are plates in its group plate: no
        # sequential loop remains, and the structure does not grow.
        @test !any(e -> e[1] === :scan, structure(g.built.spec))
    end
    # More subjects, longer series or more margins add no structure.
    shape_of(lengths, width) = structure(build(margins, (;
        y = [margin_series(n, width, i) for (i, n) in enumerate(lengths)],
        cell_shift = [zeros(width) for _ in lengths])).built.spec)
    @test shape_of([2, 3], 2) == shape_of([4, 1, 6, 2, 5], 2) == shape_of([2, 3], 7)
end

@testset "margin laws: per-margin arguments, shared laws and supports" begin
    # Per-margin scales and a shared scale parameter.
    scaled = quote
        mu ~ Normal(0, 1)
        sigma ~ Exponential(1)
        @plate for i in eachindex(y)
            @scan begin
                y[i][1] .~ Normal.(mu, sigma .* w[i])
                for t in 2:length(y[i])
                    y[i][t] .~ Normal.(mu .+ phi .* y[i][t - 1], sigma .* w[i])
                end
            end
        end
    end
    y = [margin_series(4, 3, 1), margin_series(2, 2, 2)]
    w = [[1.0, 0.5, 2.0], [0.7, 1.3]]
    phi = 0.4
    f = build(scaled, (; y, w, phi))
    oracle(u) = begin
        mu = only(raw(f, u, :mu)); ls = only(raw(f, u, :sigma)); sigma = exp(ls)
        pw = map(eachindex(y)) do i
            map(eachindex(y[i])) do t
                loc = t == 1 ? fill(mu, length(y[i][t])) : mu .+ phi .* y[i][t - 1]
                logpdf.(Normal.(loc, sigma .* w[i]), y[i][t])
            end
        end
        (; prior = logpdf(Normal(0, 1), mu) + logpdf(Exponential(1), sigma),
            likelihood = sum(leaves(pw)), jac = ls, pointwise = pw)
    end
    check(f, oracle)
    # An undotted constructor under `.~` is one law every margin shares.
    shared = quote
        mu ~ Normal(0, 1)
        @plate for i in eachindex(y)
            @scan begin
                y[i][1] .~ Normal(mu, 1)
                for t in 2:length(y[i])
                    y[i][t] .~ Normal.(mu .+ 0.5 .* y[i][t - 1], 2)
                end
            end
        end
    end
    g = build(shared, (; y))
    shared_oracle(u) = begin
        mu = only(raw(g, u, :mu))
        pw = map(eachindex(y)) do i
            map(eachindex(y[i])) do t
                t == 1 ? logpdf.(Normal(mu, 1), y[i][t]) :
                    logpdf.(Normal.(mu .+ 0.5 .* y[i][t - 1], 2), y[i][t])
            end
        end
        (; prior = logpdf(Normal(0, 1), mu), likelihood = sum(leaves(pw)), jac = 0.0,
            pointwise = pw)
    end
    check(g, shared_oracle)
    # Positive margins keep their family's support and a wrapper's
    # normalizer, entry by entry.
    positive = quote
        mu ~ Normal(0, 1)
        @plate for i in eachindex(y)
            @scan begin
                y[i][1] .~ LogNormal.(mu, 1)
                for t in 2:length(y[i])
                    y[i][t] .~ truncated.(Normal.(mu .+ 0.3 .* y[i][t - 1], 1), 0, Inf)
                end
            end
        end
    end
    py = [[abs.(v) .+ 0.1 for v in margin_series(3, 2, i)] for i in 1:2]
    p = build(positive, (; y = py))
    positive_oracle(u) = begin
        mu = only(raw(p, u, :mu))
        pw = map(eachindex(py)) do i
            map(eachindex(py[i])) do t
                t == 1 ? logpdf.(LogNormal(mu, 1), py[i][t]) :
                    logpdf.(truncated.(Normal.(mu .+ 0.3 .* py[i][t - 1], 1), 0, Inf), py[i][t])
            end
        end
        (; prior = logpdf(Normal(0, 1), mu), likelihood = sum(leaves(pw)), jac = 0.0,
            pointwise = pw)
    end
    check(p, positive_oracle)
    # A margin outside its support scores -Inf.
    out = deepcopy(py)
    out[2][3][1] = -0.5
    q = build(positive, (; y = out))
    pw = Base.invokelatest(prepare_query(q.built, q.bound, :pointwise), [0.1]).y
    @test pw[2][3][1] == -Inf
    @test all(isfinite, leaves(pw)[1:end-2])
end

@testset "dotted statements over number entries keep the scalar densities" begin
    # The same dotted program observes a scalar series per subject.
    y = [[0.2, 0.5, -0.1], [0.4]]
    shift = [0.1, 0.3]
    f = build(margins, (; y, cell_shift = shift))
    oracle(u) = begin
        mu = only(raw(f, u, :mu))
        pw = map(eachindex(y)) do i
            [t == 1 ? logpdf(Normal(mu + shift[i], 1), y[i][t]) :
                logpdf(Normal(mu + 0.2y[i][t - 1], 1), y[i][t]) for t in eachindex(y[i])]
        end
        (; prior = logpdf(Normal(0, 1), mu), likelihood = sum(leaves(pw)), jac = 0.0,
            pointwise = pw)
    end
    check(f, oracle)
end

@testset "a latent carried array beside margins observed per entry" begin
    # A local level shared by every margin of a subject's entry.
    level = quote
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            @scan begin
                h[1] ~ Normal(0, 1)
                y[i][1] .~ Normal.(h[1] .+ c[i], 0.5)
                for t in 2:length(y[i])
                    h[t] ~ Normal(h[t - 1], s)
                    y[i][t] .~ Normal.(h[t] .+ c[i], 0.5)
                end
            end
        end
    end
    lengths = [3, 2]
    y = [margin_series(n, 2, i) for (i, n) in enumerate(lengths)]
    c = [[0.0, 0.4], [-0.2, 0.1]]
    f = build(level, (; y, c))
    @test f.built.layout.total == 1 + sum(lengths)
    concrete(f)
    seeds = only(e for e in f.built.layout.entries if occursin("seed", string(e.name)))
    steps = only(e for e in f.built.layout.entries if occursin("draw", string(e.name)))
    oracle(u) = begin
        ls = only(raw(f, u, :s)); s = exp(ls)
        seed, step = u[seeds.offset:(seeds.offset + seeds.size - 1)],
            u[steps.offset:(steps.offset + steps.size - 1)]
        offsets = cumsum([0; lengths .- 1])
        prior, pw = logpdf(Exponential(1), s), Vector{Vector{Float64}}[]
        for i in eachindex(y)
            h = [seed[i]; step[(offsets[i] + 1):offsets[i + 1]]]
            prior += logpdf(Normal(0, 1), h[1]) +
                sum(logpdf(Normal(h[t - 1], s), h[t]) for t in 2:length(h); init = 0.0)
            push!(pw, [logpdf.(Normal.(h[t] .+ c[i], 0.5), y[i][t]) for t in eachindex(y[i])])
        end
        (; prior, likelihood = sum(leaves(pw)), jac = ls, pointwise = pw)
    end
    check(f, oracle)
end

@testset "a prediction design leaves the per-margin array absent" begin
    y = [margin_series(3, 2, 1), margin_series(2, 2, 2)]
    shift = [[0.1, 0.2], [0.3, 0.4]]
    design_model = quote
        mu ~ Normal(0, 1)
        @plate for i in eachindex(cell_shift)
            @scan begin
                y[i][1] .~ Normal.(mu .+ cell_shift[i], 1)
                for t in 2:n[i]
                    y[i][t] .~ Normal.(mu .+ 0.2 .* y[i][t - 1], 1)
                end
            end
        end
    end
    # The scan bounded by data (`n[i]`) rather than the series' length.
    fit = build(design_model, (; y, cell_shift = shift, n = [3, 2]))
    check(fit, margins_oracle(fit, y, shift))
    design = bind_data(fit.bound, (; cell_shift = shift, n = [3, 2]))
    @test Base.invokelatest(prepare_query(fit.built, design, :prior), [0.2]) ≈
        logpdf(Normal(0, 1), 0.2) rtol = 1e-12
    err = try
        prepare_query(fit.built, design, :likelihood); nothing
    catch e
        e
    end
    @test err isa ContractValidationError && occursin("`y`", sprint(showerror, err))
end

@testset "margins: refusals name the statement" begin
    y = [margin_series(3, 2, 1), margin_series(2, 2, 2)]
    # An undotted `~` observes one number; an entry holding margins needs
    # every seed and step of its array dotted.
    undotted = quote
        mu ~ Normal(0, 1)
        @plate for i in eachindex(y)
            @scan begin
                y[i][1] ~ Normal(mu, 1)
                for t in 2:length(y[i])
                    y[i][t] ~ Normal(mu + 0.2 * y[i][t - 1], 1)
                end
            end
        end
    end
    f = build(undotted, (; y))
    err = try
        Base.invokelatest(prepare_query(f.built, f.bound, :likelihood), [0.1]); nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("y[1]", sprint(showerror, err)) &&
        occursin("y[i][t] .~", sprint(showerror, err))
    # A dotted seed beside an undotted step: the step observes one number.
    mixed = quote
        mu ~ Normal(0, 1)
        @plate for i in eachindex(y)
            @scan begin
                y[i][1] .~ Normal.(mu, 1)
                for t in 2:length(y[i])
                    y[i][t] ~ Normal(mu, 1)
                end
            end
        end
    end
    g = build(mixed, (; y))
    @test_throws ArgumentError Base.invokelatest(
        prepare_query(g.built, g.bound, :likelihood), [0.1])
    # A law with more margins than its entry holds.
    wide = quote
        mu ~ Normal(0, 1)
        @plate for i in eachindex(y)
            @scan begin
                y[i][1] .~ Normal.(mu .+ v, 1)
                for t in 2:length(y[i])
                    y[i][t] .~ Normal.(mu .+ 0.2 .* y[i][t - 1], 1)
                end
            end
        end
    end
    for (yw, v) in (([[0.1, 0.2], [0.3]], [0.0, 1.0, 2.0]),
            ([margin_series(2, 2, 1)], [0.0, 1.0, 2.0]))
        s = build(wide, (; y = yw, v))
        err = try
            Base.invokelatest(prepare_query(s.built, s.bound, :likelihood), [0.1]); nothing
        catch e
            e
        end
        @test err isa DimensionMismatch && occursin("y[i]", sprint(showerror, err)) &&
            occursin("3 margins", sprint(showerror, err))
    end
    # An undotted constructor's argument is one number.
    vector_arg = quote
        mu ~ Normal(0, 1)
        @plate for i in eachindex(y)
            @scan begin
                y[i][1] .~ Normal(mu .+ cell_shift[i], 1)
                for t in 2:length(y[i])
                    y[i][t] .~ Normal.(mu .+ 0.2 .* y[i][t - 1], 1)
                end
            end
        end
    end
    r = build(vector_arg, (; y, cell_shift = [[0.1, 0.2], [0.3, 0.4]]))
    err = try
        Base.invokelatest(prepare_query(r.built, r.bound, :likelihood), [0.1]); nothing
    catch e
        e
    end
    @test err isa ContractValidationError && occursin("Normal.(", sprint(showerror, err))
    # Entries are all numbers or all vectors of numbers.
    @test_throws ArgumentError begin
        q = build(margins, (; y = [[[0.1, 0.2], 0.3]], cell_shift = [[0.0, 0.0]]))
        Base.invokelatest(prepare_query(q.built, q.bound, :likelihood), [0.1])
    end
    # A top-level carried array holds numbers: margins are observed in a
    # `@plate` cell's scan, which the refusal names.
    top = quote
        mu ~ Normal(0, 1)
        @scan begin
            y[1] .~ Normal.(mu, 1)
            for t in 2:T
                y[t] .~ Normal.(mu .+ 0.2 .* y[t - 1], 1)
            end
        end
    end
    err = try
        build(top, (; y = margin_series(3, 2, 1))); nothing
    catch e
        e
    end
    @test err !== nothing && occursin("@plate", sprint(showerror, err)) &&
        occursin("y[i][t] .~", sprint(showerror, err))
end

include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
include("jax_ppl_data.jl")

@testset "jax_source: dotted observed scans over numbers; margins refused" begin
    # A dotted statement over number entries translates as the scalar
    # statement does, with the sampler's value and gradient.
    level = quote
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            @scan begin
                h[1] ~ Normal(0, 1)
                y[i][1] .~ Normal.(h[1], 0.5)
                for t in 2:length(y[i])
                    h[t] ~ Normal(h[t - 1], s)
                    y[i][t] .~ Normal.(h[t] .+ c, 0.5)
                end
            end
        end
    end
    scalar = [[0.2, 0.5, -0.1], [0.4], [0.3, -0.2]]
    for (program, data) in ((margins, (; y = scalar, cell_shift = [0.1, 0.3, -0.2])),
            (level, (; y = scalar, c = 0.2)))
        f = build(program, data)
        src = jax_source(f.built, f.bound)
        @test occursin("UNTRANSLATED = {}", string(src))
        if !rk_jax_available()
            @info "RK_JAX_PYTHON is not set: JAX parity skipped"
            @test_skip false
            continue
        end
        query = prepare_query(f.built, f.bound, :sampler)
        u = [0.1 * cos(i) for i in 1:f.built.layout.total]
        r = rk_jax_evaluate(src, "log_density", (u, jax_raw_data(f.bound, src)...);
            grad = true, prepare = true)
        @test r.value ≈ Base.invokelatest(query, u) rtol = 1e-10
        reference = rk_fd_gradient(query, u)
        @test maximum(abs.(r.grad .- reference) ./ max.(1, abs.(reference))) < 1e-5
    end
    # Entries holding one value per margin have no JAX translation yet.
    f = build(margins, (; y = [margin_series(3, 2, 1)], cell_shift = [[0.1, 0.2]]))
    err = try
        jax_source(f.built, f.bound); nothing
    catch e
        e
    end
    @test err !== nothing && occursin("one value per margin", sprint(showerror, err))
end

end # module
