using DifferentiationInterface
using Distributions
using Enzyme
using ReactiveKernels
using ReactiveKernelsPPL
using Test

# A model definition is read by the axes its value has. A data-only helper
# naming each level's stratum (`sg = s[indexin(levels(g), g)]`) gathers a
# per-stratum array to one entry per level (`tau[sg, 1]`) along sg's own axis,
# so `c = tau[sg, 1] .* z` keeps z's `levels(g)` axis. A `@plate` cell then
# reads `c[g[i], :]` by label, exactly as the model-level gather `c[g, :]`
# does, and a definition without a level axis keeps Julia positions (snag
# `rkppl-stratified-c6ac425d`). This is BRM's stratified group effect
# `gr(g, by = s)` stated as its law, then re-spelled non-centred by `merge`.
# `_plans_equal` comes from test_surface.jl, included earlier.

module DefinitionLevelReadModels
using ReactiveKernelsPPL
using CategoricalArrays: levels
passthrough(x) = x

# The law: one effect per level, scaled by its stratum's scale.
const LAW = @rkppl begin
    a ~ Normal(0, 1)
    tau[levels(s), 1:1] .~ restricted.(Normal(0, 1), 0.0, Inf)
    sg = s[indexin(levels(g), g)]
    c[levels(g), 1:1] .~ Normal.(0, tau[sg, 1])
    @plate for i in eachindex(g)
        b[i, 1:1] = c[g[i], :]
    end
    mu = a .+ b[:, 1]
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
end

# Six levels in two strata, every level in one stratum. Labels are strings,
# or integers other than `1:G` (`:integers`).
function _dlr_data(kind::Symbol = :strings)
    n = 24
    g = repeat(["a", "b", "c", "d", "e", "f"], 4)
    s = repeat(["u", "u", "u", "v", "v", "v"], 4)
    if kind === :integers
        g = [10 * (Int(only(x)) - Int('a')) + 3 for x in g]
        s = [x == "u" ? 7 : 2 for x in s]
    end
    return Dict{Symbol,Any}(:y => [0.4 * sin(0.7i) for i in 1:n],
        :x => [cos(0.3i) for i in 1:n], :g => g, :s => s,
        :gp6 => [mod1(5i, 6) for i in 1:n], :gp12 => [mod1(5i, 12) for i in 1:n])
end

_dlr_lower(ast) = lower_rkppl(ast, (:y, :x, :g, :s, :gp6, :gp12);
    mod = DefinitionLevelReadModels, conditioned = (:y,))
function _dlr_build(ast, data)
    bound = bind_data(_dlr_lower(ast), data)
    return (; bound, built = build_kernel(bound))
end
function _dlr_valgrad(fx, u)
    q = prepare_sampler(fx.built, fx.bound, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    grad = similar(u)
    value, _ = sampler_value_and_gradient!(q, grad, u)
    return value, grad
end
_dlr_points(n) = [0.35 .* sin.((1:n) .* t) for t in 1:4]
_dlr_findiff(f, u; h = 1e-6) = [(f(setindex!(copy(u), u[i] + h, i)) -
    f(setindex!(copy(u), u[i] - h, i))) / (2h) for i in eachindex(u)]

const _DLR_LIKELIHOOD = quote
    mu = a .+ b[:, 1]
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end

# The per-observation non-centred body BRM emits today.
const _DLR_NONCENTRED = quote
    a ~ Normal(0, 1)
    tau[levels(s), 1:1] .~ restricted.(Normal(0, 1), 0.0, Inf)
    z[levels(g), 1:1] .~ Normal.(0, 1)
    @plate for i in eachindex(g)
        b[i, 1:1] = tau[s[i], :] .* z[g[i], :]
    end
    $(_DLR_LIKELIHOOD.args...)
end

const _DLR_OVERLAY = quote
    z[levels(g), 1:1] .~ Normal.(0, 1)
    c = tau[sg, 1] .* z
end

# The law with the overlay written in by hand, in the order merge leaves it.
const _DLR_HAND = quote
    a ~ Normal(0, 1)
    tau[levels(s), 1:1] .~ restricted.(Normal(0, 1), 0.0, Inf)
    sg = s[indexin(levels(g), g)]
    c = tau[sg, 1] .* z
    @plate for i in eachindex(g)
        b[i, 1:1] = c[g[i], :]
    end
    $(_DLR_LIKELIHOOD.args...)
    z[levels(g), 1:1] .~ Normal.(0, 1)
end

# The same definition read at model level.
const _DLR_TOPLEVEL = quote
    a ~ Normal(0, 1)
    tau[levels(s), 1:1] .~ restricted.(Normal(0, 1), 0.0, Inf)
    sg = s[indexin(levels(g), g)]
    z[levels(g), 1:1] .~ Normal.(0, 1)
    c = tau[sg, 1] .* z
    b = c[g, :]
    $(_DLR_LIKELIHOOD.args...)
end

# Distributions densities over the constrained draws, written out. `restricted`
# truncates without renormalizing.
function _dlr_oracle(fx, data, u; omit_first = false)
    nt = constrain(fx.built.layout, u)
    lg, ls = sort(unique(data[:g])), sort(unique(data[:s]))
    gi, si = indexin(data[:g], lg), indexin(data[:s], ls)
    z = omit_first ? vcat(0.0, nt.z[:, 1]) : nt.z[:, 1]
    b = haskey(nt, :tau) ? nt.tau[si, 1] .* z[gi] : 2.0 .* z[gi]
    mu = nt.a .+ b
    lp = logpdf(Normal(0, 1), nt.a) + sum(logpdf.(Normal(), nt.z)) +
        logpdf(Exponential(1), nt.sigma) + sum(logpdf.(Normal.(mu, nt.sigma), data[:y]))
    haskey(nt, :tau) && (lp += sum(logpdf.(Normal(0, 1), nt.tau)))
    return lp + logjac(fx.built.layout, u)
end

function _dlr_check_oracle(fx, data; kw...)
    for u in _dlr_points(fx.built.layout.total)
        value, grad = _dlr_valgrad(fx, u)
        @test value ≈ _dlr_oracle(fx, data, u; kw...) rtol = 1e-12
        @test grad ≈ _dlr_findiff(w -> _dlr_oracle(fx, data, w; kw...), u) rtol = 1e-5 atol = 1e-7
    end
end

@testset "definition level reads: a stratified law re-spelled non-centred" begin
    merged = Base.merge(DefinitionLevelReadModels.LAW, _DLR_OVERLAY)
    @test _plans_equal(_dlr_lower(merged.ast), _dlr_lower(_DLR_HAND))
    @testset "$kind labels" for kind in (:strings, :integers)
        data = _dlr_data(kind)
        nc = _dlr_build(_DLR_NONCENTRED, data)
        hand = _dlr_build(merged.ast, data)
        top = _dlr_build(_DLR_TOPLEVEL, data)
        names = coordinate_names(nc.built.layout)
        @test coordinate_names(hand.built.layout) == names
        @test coordinate_names(top.built.layout) == names
        for u in _dlr_points(length(names))
            vn, gn = _dlr_valgrad(nc, u)
            vh, gh = _dlr_valgrad(hand, u)
            vt, gt = _dlr_valgrad(top, u)
            # Each effect is one product either way; the gradient sums the
            # per-observation adjoints of a level in another order.
            @test vh == vn
            @test vt == vh
            @test gh ≈ gn rtol = 1e-12 atol = 1e-13
            @test gt ≈ gh rtol = 1e-12 atol = 1e-13
        end
        _dlr_check_oracle(hand, data)
    end
    # The scale broadcast in either order.
    flipped = Base.merge(DefinitionLevelReadModels.LAW, quote
        z[levels(g), 1:1] .~ Normal.(0, 1)
        c = z .* tau[sg, 1]
    end)
    data = _dlr_data()
    a, b = _dlr_build(merged.ast, data), _dlr_build(flipped.ast, data)
    u = first(_dlr_points(a.built.layout.total))
    @test _dlr_valgrad(a, u) == _dlr_valgrad(b, u)
end

# A cell read of a definition over a selected level subset.
const _DLR_SUBSET_CELL = quote
    a ~ Normal(0, 1)
    z[levels(g)[2:end], 1:1] .~ Normal.(0, 1)
    c = 2.0 .* z
    @plate for i in eachindex(g)
        b[i, 1:1] = c[g[i], :]
    end
    $(_DLR_LIKELIHOOD.args...)
end

@testset "definition level reads: a selected level subset reads zero at omitted levels" begin
    subset_top = quote
        a ~ Normal(0, 1)
        z[levels(g)[2:end], 1:1] .~ Normal.(0, 1)
        c = 2.0 .* z
        b = c[g, :]
        $(_DLR_LIKELIHOOD.args...)
    end
    data = _dlr_data()
    cell, top = _dlr_build(_DLR_SUBSET_CELL, data), _dlr_build(subset_top, data)
    @test coordinate_names(cell.built.layout) == coordinate_names(top.built.layout)
    for u in _dlr_points(cell.built.layout.total)
        (vc, gc), (vt, gt) = _dlr_valgrad(cell, u), _dlr_valgrad(top, u)
        @test vc == vt
        @test gc ≈ gt rtol = 1e-12 atol = 1e-13
    end
    _dlr_check_oracle(cell, data; omit_first = true)
end

# `G` levels observed `reps` times each, level `k` in stratum `mod1(k, S)`.
function _dlr_sized_data(G, S, reps)
    n = G * reps
    return Dict{Symbol,Any}(:y => [0.4 * sin(0.7i) for i in 1:n],
        :x => [cos(0.3i) for i in 1:n],
        :g => repeat(["l$k" for k in 1:G], reps),
        :s => repeat(["s$(mod1(k, S))" for k in 1:G], reps),
        :gp6 => [mod1(5i, 6) for i in 1:n], :gp12 => [mod1(5i, 12) for i in 1:n])
end

@testset "definition level reads: more rows, levels and strata keep the program" begin
    # The codes a cell reads are data; the plate keeps one body and its loop
    # whatever the number of rows, levels or strata (CONTRIBUTING.md,
    # "Acceptance evidence").
    merged = Base.merge(DefinitionLevelReadModels.LAW, _DLR_OVERLAY).ast
    datasets = (_dlr_sized_data(6, 2, 4), _dlr_sized_data(11, 3, 5))
    @testset "$label" for (label, ast, omit_first) in
            (("stratified", merged, false), ("level subset", _DLR_SUBSET_CELL, true))
        plan = _dlr_lower(ast)
        fxs = map(datasets) do data
            bound = bind_data(plan, data)
            (; bound, built = build_kernel(bound))
        end
        @test ==(map(fx -> Base.remove_linenums!(kernel_expr(fx.bound, fx.built.layout)), fxs)...)
        @test ==(map(fx -> typeof(prepare_query(fx.built, fx.bound, :sampler)), fxs)...)
        @test fxs[1].built.layout.total < fxs[2].built.layout.total
        for (fx, data) in zip(fxs, datasets)
            _dlr_check_oracle(fx, data; omit_first)
        end
    end
end

@testset "definition level reads: other axes keep Julia positions" begin
    data = _dlr_data()
    # No inferred axes (an opaque call) reads rows by position; one linear
    # index into a two-axis level array reads its entries by position. Both
    # are Julia's indexing.
    cases = (
        ("opaque", :(c = passthrough(z)), :(c[gp6[i], :]),
            nt -> permutedims(reduce(hcat, [nt.z[k, :] for k in data[:gp6]]))),
        ("linear", :(c = 2.0 .* z), :(c[gp12[i]] .* [1.0, 0.5]),
            nt -> permutedims(reduce(hcat, [(2.0 .* nt.z)[k] .* [1.0, 0.5]
                for k in data[:gp12]]))))
    for (label, def, read, rows) in cases
        cell = quote
            a ~ Normal(0, 1)
            z[levels(g), 1:2] .~ Normal.(0, 1)
            $def
            @plate for i in eachindex(x)
                b[i, 1:2] = $read
            end
            mu = a .+ b[:, 1] .+ b[:, 2] .* x
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end
        fx = _dlr_build(cell, data)
        function oracle(w)
            nt = constrain(fx.built.layout, w)
            b = rows(nt)
            mu = nt.a .+ b[:, 1] .+ b[:, 2] .* data[:x]
            return logpdf(Normal(0, 1), nt.a) + sum(logpdf.(Normal(), nt.z)) +
                logpdf(Exponential(1), nt.sigma) +
                sum(logpdf.(Normal.(mu, nt.sigma), data[:y])) + logjac(fx.built.layout, w)
        end
        @testset "$label" for u in _dlr_points(fx.built.layout.total)
            value, grad = _dlr_valgrad(fx, u)
            @test value ≈ oracle(u) rtol = 1e-12
            @test grad ≈ _dlr_findiff(oracle, u) rtol = 1e-5 atol = 1e-7
        end
    end
end

@testset "definition level reads: `:` in a prior argument's index is no name" begin
    law(arg) = quote
        a ~ Normal(0, 1)
        tau[levels(s), 1:1] .~ restricted.(Normal(0, 1), 0.0, Inf)
        sg = s[indexin(levels(g), g)]
        c[levels(g), 1:1] .~ Normal.(0, $arg)
        b = c[g, :]
        $(_DLR_LIKELIHOOD.args...)
    end
    data = _dlr_data()
    one, colon = _dlr_build(law(:(tau[sg, 1])), data), _dlr_build(law(:(tau[sg, :])), data)
    for u in _dlr_points(one.built.layout.total)
        @test _dlr_valgrad(colon, u) == _dlr_valgrad(one, u)
    end
end
