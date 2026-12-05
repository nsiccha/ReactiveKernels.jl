# `to_wren` of the program forms a Wren model states with constructs of its
# own: latents drawn in a plate, recurrences, arrays declared over labels,
# joint draws and submodels. Each translation is evaluated by Wren at several
# data sets, against an independent density and against the program's own
# density at the same values. Its source does not change with the sizes of
# the data, empty data included, and Wren's ordinary reverse gradient of the
# translated model agrees with central differences. Nothing here samples.
isdefined(@__MODULE__, :WrenTranslationTests) || include("test_wren_translation.jl")

module WrenExportCoverageTests

using ReactiveKernelsPPL
using ReactiveKernelsPPL: to_wren, wren_source, TranslationError
using ..WrenTranslationTests: rkppl_logjoint, clean, agrees
using Distributions: Distributions
using Enzyme: Enzyme
using LinearAlgebra: I, Symmetric
using Test
using WrenCore: WrenCore
const D = Distributions

# Wren reads the values of a submodel's draws as a nested `VarNamedTuple`.
vnt(x) = x
vnt(nt::NamedTuple) = WrenCore.VarNamedTuple(; (k => vnt(v) for (k, v) in pairs(nt))...)
wren_logjoint(model, values::NamedTuple) = WrenCore.logjoint(model, vnt(values))

# Wren's reverse gradient of the translated model's unconstrained density at
# the vector of `values`, and central differences of the same density.
function wren_gradients(model, values::NamedTuple; h = 1e-6)
    source = WrenCore.FromValues(vnt(values))
    vm = WrenCore.VecModel(model, WrenCore.AutoEnzyme(; mode = Enzyme.Reverse);
        latent_source = source)
    x = WrenCore.vector_parameters(vm, source)
    _, gradient = WrenCore.lp_and_grad(vm, x)
    differences = map(eachindex(x)) do i
        up, down = copy(x), copy(x)
        up[i] += h
        down[i] -= h
        (WrenCore.lp(vm, up) - WrenCore.lp(vm, down)) / 2h
    end
    return gradient, differences
end

normal(x, m, s) = D.logpdf(D.Normal(m, s), x)

# Each case: the program bound to each data set (a bound plan), its values in
# Wren's names and in the program's names, and the independent density.
# `gradient = :broken` marks a translation Wren evaluates but Enzyme does not
# differentiate.
function check(case; gradient = true)
    sources = Expr[]
    for (data, wren_values, rkppl_values, reference) in case
        model = to_wren(data)
        @test agrees(wren_logjoint(model, wren_values), reference)
        @test agrees(rkppl_logjoint(data, rkppl_values), reference)
        push!(sources, clean(wren_source(data)))
        isempty(wren_values) && continue
        if gradient === :broken
            @test_broken begin
                g, fd = wren_gradients(model, wren_values)
                isapprox(g, fd; rtol = 1e-5, atol = 1e-6)
            end
        elseif gradient
            g, fd = wren_gradients(model, wren_values)
            @test isapprox(g, fd; rtol = 1e-5, atol = 1e-6)
        end
    end
    # The data's sizes are arguments of the function, not of its statements.
    @test all(==(first(sources)), sources)
    return first(sources)
end

# ── Latents drawn in a plate ───────────────────────────────────────────────

const LATENT_PLATE = @rkppl begin
    mu ~ Normal(0, 1)
    tau ~ Exponential(1)
    @plate for i in eachindex(y)
        z[i] ~ Normal(mu, tau)
        y[i] ~ Normal(z[i], 0.5)
    end
end

const COUNTED_PLATE = @rkppl begin
    mu ~ Normal(0, 1)
    @plate for i in 1:n
        z[i] ~ Normal(mu, 1)
        w = 2 * z[i] + x[i]
        y[i] ~ Normal(w, 0.5)
    end
end

@testset "latents drawn in a plate" begin
    case = map((Float64[], [0.1, 0.4, -0.2], [0.3, -0.5, 0.9, 0.0, 1.2, -0.7, 0.4])) do y
        n = length(y)
        mu, tau, z = 0.2, 1.3, [0.1 * i - 0.3 for i in 1:n]
        values = (; mu, tau, z)
        reference = normal(mu, 0, 1) + D.logpdf(D.Exponential(1), tau) +
            sum(normal.(z, mu, tau); init = 0.0) + sum(normal.(y, z, 0.5); init = 0.0)
        (LATENT_PLATE() | (; y), values, values, reference)
    end
    source = check(case)
    @test source == clean(:(@wren function model(y)
        mu ~ WrenDists.Normal(0, 1)
        tau ~ WrenDists.Exponential(1)
        z = Vector{Float64}(undef, length(y))
        for i = eachindex(y)
            z[i] ~ WrenDists.Normal(mu, tau)
            @observe y[i] ~ WrenDists.Normal(z[i], 0.5)
        end
        return nothing
    end))
    counted = map((0, 2, 5)) do n
        x, y = [0.3 * i for i in 1:n], [0.2 - 0.1 * i for i in 1:n]
        mu, z = -0.4, [0.5 - 0.2 * i for i in 1:n]
        reference = normal(mu, 0, 1) + sum(normal.(z, mu, 1); init = 0.0) +
            sum(normal.(y, 2 .* z .+ x, 0.5); init = 0.0)
        (COUNTED_PLATE(; n, x) | (; y), (; mu, z), (; mu, z), reference)
    end
    check(counted)
end

# ── Recurrences ────────────────────────────────────────────────────────────

const AR1 = @rkppl begin
    phi ~ Uniform(-1, 1)
    s ~ Exponential(1)
    @scan begin
        h[1] ~ Normal(0, 1)
        for t in 2:T
            h[t] ~ Normal(phi * h[t - 1], s)
        end
    end
    y .~ Normal.(h, 1.0)
end

const INNOVATIONS = @rkppl begin
    beta ~ Normal(0, 1)
    sigma ~ Exponential(1)
    @scan begin
        level[1] = 0.0
        increment[1] = 0.0
        for t in 2:T
            z ~ Normal(0, 1)
            increment[t] = beta * increment[t - 1] + sigma * z
            level[t] = level[t - 1] + increment[t]
        end
    end
    y .~ Normal.(level, 1.0)
end

const OBSERVED_AR1 = @rkppl begin
    phi ~ Uniform(-1, 1)
    s ~ Exponential(1)
    @scan begin
        y[1] ~ Normal(0, s)
        for t in 2:T
            y[t] ~ Normal(phi * y[t - 1], s)
        end
    end
end

@testset "recurrences" begin
    ar1 = map((1, 4, 9)) do T
        y = [sin(t) for t in 1:T]
        phi, s, h = 0.4, 0.8, [0.2 * cos(t) for t in 1:T]
        reference = D.logpdf(D.Uniform(-1, 1), phi) + D.logpdf(D.Exponential(1), s) +
            normal(h[1], 0, 1) + sum(normal(h[t], phi * h[t - 1], s) for t in 2:T; init = 0.0) +
            sum(normal.(y, h, 1.0))
        (AR1(; T) | (; y), (; phi, s, h), (; phi, s, h), reference)
    end
    @test check(ar1) == clean(:(@wren function model(T, y)
        phi ~ WrenDists.Uniform(-1, 1)
        s ~ WrenDists.Exponential(1)
        h = Vector{Float64}(undef, T)
        h[1] ~ WrenDists.Normal(0, 1)
        for t = 2:T
            h[t] ~ WrenDists.Normal(phi * h[t - 1], s)
        end
        @batch for i = eachindex(y)
            @observe y[i] ~ WrenDists.Normal(h[i], 1.0)
        end
        return nothing
    end))
    # Wren names each step's draws by their own name; the program packs them,
    # in step order, into one vector named after the first carried array.
    innovations = map((2, 4, 9)) do T
        y = [cos(t) for t in 1:T]
        beta, sigma, z = 0.3, 0.7, [0.4 * sin(t) for t in 1:(T - 1)]
        level, increment = zeros(T), zeros(T)
        for t in 2:T
            increment[t] = beta * increment[t - 1] + sigma * z[t - 1]
            level[t] = level[t - 1] + increment[t]
        end
        reference = normal(beta, 0, 1) + D.logpdf(D.Exponential(1), sigma) +
            sum(normal.(z, 0, 1)) + sum(normal.(y, level, 1.0))
        (INNOVATIONS(; T) | (; y), (; beta, sigma, z), (; beta, sigma, _ppl_scan_z_level = z),
            reference)
    end
    @test check(innovations) == clean(:(@wren function model(T, y)
        beta ~ WrenDists.Normal(0, 1)
        sigma ~ WrenDists.Exponential(1)
        level = Vector{Float64}(undef, T)
        increment = Vector{Float64}(undef, T)
        z = Vector{Float64}(undef, T - 1)
        level[1] = 0.0
        increment[1] = 0.0
        for t = 2:T
            z[t - 1] ~ WrenDists.Normal(0, 1)
            increment[t] = beta * increment[t - 1] + sigma * z[t - 1]
            level[t] = level[t - 1] + increment[t]
        end
        @batch for i = eachindex(y)
            @observe y[i] ~ WrenDists.Normal(level[i], 1.0)
        end
        return nothing
    end))
    observed = map((1, 3, 8)) do T
        y = [0.5 * sin(2t) for t in 1:T]
        phi, s = -0.3, 1.1
        reference = D.logpdf(D.Uniform(-1, 1), phi) + D.logpdf(D.Exponential(1), s) +
            normal(y[1], 0, s) + sum(normal(y[t], phi * y[t - 1], s) for t in 2:T; init = 0.0)
        (OBSERVED_AR1(; T) | (; y), (; phi, s), (; phi, s), reference)
    end
    @test check(observed) == clean(:(@wren function model(y, T)
        phi ~ WrenDists.Uniform(-1, 1)
        s ~ WrenDists.Exponential(1)
        @observe y[1] ~ WrenDists.Normal(0, s)
        for t = 2:T
            @observe y[t] ~ WrenDists.Normal(phi * y[t - 1], s)
        end
        return nothing
    end))
end

# ── Arrays declared over labels ────────────────────────────────────────────

const LABELS = @rkppl begin
    sigma ~ Exponential(1)
    c[levels(g)] .~ Normal.(0, sigma)
    y .~ Normal.(c[g], 1.0)
end

const FIRST_SEEN = @rkppl begin
    d[unique(h)] .~ Normal.(0, 1)
    @plate for i in eachindex(y)
        y[i] ~ Normal(d[h[i]], 1.0)
    end
end

@testset "arrays declared over labels" begin
    # Unbalanced groups, labels out of order, and no observations at all.
    case = map(([String[], Float64[]], [["b", "a", "b", "c", "b"], [0.1, -0.4, 0.3, 0.8, 0.2]],
            [["z", "y"], [1.0, -1.0]])) do (g, y)
        levels = sort(unique(g))
        sigma, c = 0.9, [0.3 * k - 0.2 for k in eachindex(levels)]
        position = [findfirst(==(label), levels) for label in g]
        reference = D.logpdf(D.Exponential(1), sigma) + sum(normal.(c, 0, sigma); init = 0.0) +
            sum(normal.(y, c[position], 1.0); init = 0.0)
        (LABELS(; g) | (; y), (; sigma, c), (; sigma, c), reference)
    end
    @test check(case) == clean(:(@wren function model(g, y)
        sigma ~ WrenDists.Exponential(1)
        @iid c ~ WrenDists.Normal(0, sigma) size = length(levels(g))
        g_code = Int.(indexin(g, levels(g)))
        y_μ = c[g_code]
        @batch for i = eachindex(y)
            @observe y[i] ~ WrenDists.Normal(y_μ[i], 1.0)
        end
        return nothing
    end))
    # The distinct values in the order they first occur.
    seen = map(([3, 1, 3, 2], [7, 7])) do h
        y = [0.2 * i for i in eachindex(h)]
        d = [0.5, -0.1, 0.4][1:length(unique(h))]
        position = [findfirst(==(label), unique(h)) for label in h]
        reference = sum(normal.(d, 0, 1)) + sum(normal.(y, d[position], 1.0))
        (FIRST_SEEN(; h) | (; y), (; d), (; d), reference)
    end
    check(seen)
end

# A module that binds a `levels` of its own: an axis `levels(g)` is still
# `DataAPI.levels(g)` in the program (`_grouping_levels`), and so in the Wren
# model, while a call the program writes reaches the module's `levels`.
module OwnLevels
using ReactiveKernelsPPL
levels(g) = [reverse(sort(unique(g))); "none"]
const PROGRAM = @rkppl begin
    k = length(levels(g))
    c[levels(g)] .~ Normal.(0, 1)
    y .~ Normal.(c[g] .+ k, 1.0)
end
end

@testset "a label axis beside a module's own levels" begin
    case = map(([String[], Float64[]], [["b", "a", "b", "c"], [0.1, -0.4, 0.3, 0.8]],
            [["z"], [1.0]])) do (g, y)
        sorted = sort(unique(g))
        c = [0.3 * j - 0.2 for j in eachindex(sorted)]
        k = length(sorted) + 1
        position = [findfirst(==(label), sorted) for label in g]
        reference = sum(normal.(c, 0, 1); init = 0.0) +
            sum(normal.(y, c[position] .+ k, 1.0); init = 0.0)
        (OwnLevels.PROGRAM(; g) | (; y), (; c), (; c), reference)
    end
    @test check(case) == clean(:(@wren function model(g, y)
        k = length(levels(g))
        @iid c ~ WrenDists.Normal(0, 1) size = length(DataAPI.levels(g))
        g_code = Int.(indexin(g, DataAPI.levels(g)))
        y_μ = c[g_code] .+ k
        @batch for i = eachindex(y)
            @observe y[i] ~ WrenDists.Normal(y_μ[i], 1.0)
        end
        return nothing
    end))
end

# ── Joint draws ────────────────────────────────────────────────────────────

const JOINT = @rkppl begin
    s ~ Exponential(1.0)
    b[1:K] ~ MvNormal(m, S)
    p ~ Dirichlet(alpha)
    q ~ Dirichlet(3, 2.0)
    y .~ Normal.(X * b, s)
end

# One row of counts per observation, each with its own total.
const COUNTS = @rkppl begin
    p ~ Dirichlet(alpha)
    eachrow(hcat(c1, c2, c3)) .~ Multinomial.(N, Ref(p))
end

const BIVARIATE = @rkppl begin
    a ~ Normal(0, 1)
    mu1 = a .+ x
    mu2 = a .- x
    eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
end

const CHOLESKY = @rkppl begin
    b[1:K] ~ MvNormalCholesky(m, L)
    y .~ Normal.(X * b, 0.5)
end

const SLOPES = @rkppl begin
    s ~ Exponential(1.0)
    eachrow(B[levels(g), 1:2]) .~ MvNormal(zeros(2), S)
    @plate for i in eachindex(y)
        y[i] ~ Normal(B[g[i], 1] + B[g[i], 2] * x[i], s)
    end
end

@testset "joint draws" begin
    case = map(((2, 0), (3, 5))) do (K, n)
        X = [sin(i + j) for i in 1:n, j in 1:K]
        y = [0.1 * i for i in 1:n]
        m = collect(range(-0.5, 0.5; length = K))
        A = [0.3 * sin(i * j) for i in 1:K, j in 1:K]
        S = A * A' + 1.0I(K)
        alpha = [1.0 + k for k in 1:3]
        s, b, p, q = 0.8, [0.2 * k for k in 1:K], [0.5, 0.2, 0.3], [0.2, 0.3, 0.5]
        reference = D.logpdf(D.Exponential(1.0), s) + D.logpdf(D.MvNormal(m, S), b) +
            D.logpdf(D.Dirichlet(alpha), p) + D.logpdf(D.Dirichlet(3, 2.0), q) +
            sum(normal.(y, X * b, s); init = 0.0)
        values = (; s, b, p, q)
        (JOINT(; K, m, S, alpha, X) | (; y), values, values, reference)
    end
    @test check(case) == clean(:(@wren function model(m, S, alpha, X, y)
        s ~ WrenDists.Exponential(1.0)
        b ~ WrenDists.MvNormalScale(m, (cholesky(Symmetric(S))).L)
        p ~ WrenDists.Dirichlet(alpha)
        q ~ WrenDists.Dirichlet(fill(2.0, 3))
        y_μ = X * b
        @batch for i = eachindex(y)
            @observe y[i] ~ WrenDists.Normal(y_μ[i], s)
        end
        return nothing
    end))
    counts = map((0, 4)) do n
        counts = [mod(i + k, 3) for i in 1:n, k in 1:3]
        c1, c2, c3 = counts[:, 1], counts[:, 2], counts[:, 3]
        N = vec(sum(counts; dims = 2))
        alpha, p = [1.0, 2.0, 3.0], [0.5, 0.2, 0.3]
        reference = D.logpdf(D.Dirichlet(alpha), p) +
            sum(D.logpdf(D.Multinomial(N[i], p), counts[i, :]) for i in 1:n; init = 0.0)
        (COUNTS(; alpha, N) | (; c1, c2, c3), (; p), (; p), reference)
    end
    # On Julia 1.10, Enzyme without the dogfood repair `derived_pointer_cache`
    # (libEnzyme `fce75191`; registered 0.13.221 lacks it) fails to compile
    # the gradient of a Wren model that observes rows of an integer matrix, as
    # written by hand: "Illegal cached pointer" in WrenDists' `Multinomial`
    # density over the row view (snag `Wren/wren-enzyme-mult-18972834`).
    repaired = VERSION >= v"1.11" || (isdefined(Enzyme, :has_dogfood_repair) &&
        Enzyme.has_dogfood_repair(:derived_pointer_cache))
    @test check(counts; gradient = repaired ? true : :broken) == clean(:(@wren function model(alpha, c1, c2, c3, N)
        p ~ WrenDists.Dirichlet(alpha)
        columns = hcat(c1, c2, c3)
        for i = 1:size(columns, 1)
            @observe columns[i, :] ~ WrenDists.Multinomial(N[i], p)
        end
        return nothing
    end))
    factor = map((1, 3)) do K
        X = [cos(i - j) for i in 1:4, j in 1:K]
        y, m = [0.3, -0.2, 0.5, 0.1], fill(0.1, K)
        L = [i >= j ? 0.5 + 0.1 * (i + j) : 0.0 for i in 1:K, j in 1:K]
        b = [0.2 - 0.3 * k for k in 1:K]
        reference = D.logpdf(D.MvNormal(m, Symmetric(L * L')), b) + sum(normal.(y, X * b, 0.5))
        (CHOLESKY(; K, m, L, X) | (; y), (; b), (; b), reference)
    end
    check(factor)
    bivariate = map((0, 4)) do n
        x = [0.3 * i for i in 1:n]
        y1, y2 = [0.2 * i for i in 1:n], [0.5 - 0.1 * i for i in 1:n]
        L = [1.0 0.0; 0.4 0.7]
        a = 0.25
        reference = normal(a, 0, 1) + sum((D.logpdf(D.MvNormal([a + x[i], a - x[i]],
            Symmetric(L * L')), [y1[i], y2[i]]) for i in 1:n); init = 0.0)
        (BIVARIATE(; x, L) | (; y1, y2), (; a), (; a), reference)
    end
    @test check(bivariate) == clean(:(@wren function model(x, y1, y2, L)
        a ~ WrenDists.Normal(0, 1)
        mu1 = a .+ x
        mu2 = a .- x
        columns = hcat(y1, y2)
        columns_ = hcat(mu1, mu2)
        for i = 1:size(columns, 1)
            @observe columns[i, :] ~ WrenDists.MvNormalScale(columns_[i, :], L)
        end
        return nothing
    end))
    slopes = map((["a", "b", "a"], ["c", "a", "b", "c", "c"])) do g
        x, y = [0.1 * i for i in eachindex(g)], [0.4 - 0.2 * i for i in eachindex(g)]
        levels = sort(unique(g))
        S = [1.0 0.3; 0.3 0.5]
        s, B = 0.7, [0.1 * (j - k) + 0.05 * k for j in eachindex(levels), k in 1:2]
        position = [findfirst(==(label), levels) for label in g]
        reference = D.logpdf(D.Exponential(1.0), s) +
            sum(D.logpdf(D.MvNormal(zeros(2), S), B[j, :]) for j in eachindex(levels)) +
            sum(normal(y[i], B[position[i], 1] + B[position[i], 2] * x[i], s) for i in eachindex(g))
        (SLOPES(; g, x, S) | (; y), (; s, B), (; s, B), reference)
    end
    check(slopes)
end

# ── Submodels ──────────────────────────────────────────────────────────────

@rkppl half_scale(s) = begin
    t ~ HalfNormal(s)
    b ~ Normal(0, 1)
    return t
end

@rkppl shifted(x, s) = begin
    a ~ Normal(0, s)
    r = a .+ x
    return r
end

# A submodel that calls submodels.
@rkppl scaled_shift(x) = begin
    sd ~ half_scale(2.0)
    m ~ shifted(x, sd)
    return m
end

# A submodel with an array over the labels its caller passes.
@rkppl group_effects(g, s) = begin
    tau ~ Exponential(s)
    c[levels(g)] .~ Normal.(0, tau)
    return c[g]
end

const SUBMODELS = @rkppl begin
    sigma ~ half_scale(1.0)
    k ~ shifted(x, 2.0)
    m ~ scaled_shift(x)
    e ~ group_effects(g, 1.0)
    y .~ Normal.(k .+ m .+ e, sigma)
end

# An observation stream: its body observes the response it returns.
@rkppl stream(mu, s) = begin
    shift ~ Normal(0, 1)
    slot .~ Normal.(mu .+ shift, s)
    return slot
end

const STREAM = @rkppl begin
    s ~ Exponential(1)
    y ~ stream(x, s)
end

const LOCALS = @rkppl begin
    k ~ shifted(x, 2.0)
    y .~ Normal.(k.r .+ k .+ k.a, 1.0)
end

# Variants of submodels: a draw replaced, and a draw pinned.
const tight_shift = merge(shifted, :(a ~ Normal(0, 0.5)))
const pinned_scale = merge(half_scale, (; b = 0.25))

const VARIANTS = @rkppl begin
    sigma ~ pinned_scale(1.0)
    k ~ tight_shift(x, 2.0)
    y .~ Normal.(k, sigma)
end

# Calls without inputs: the captured program translates as it is, and its
# bound plan, which states each call by the statements it expands into,
# translates to the same function.
const CALLS_ONLY = @rkppl begin
    sigma ~ pinned_scale(1.0)
    m ~ scaled_shift([0.1, 0.2, 0.3])
    k ~ tight_shift([0.0, 0.5, 1.0], 2.0)
    y .~ Normal.(m .+ k .+ k.a, sigma)
end

# A read of a local of a call made inside a call: `m.sd.t` is the draw `t` of
# the call `sd` that `scaled_shift`'s body makes.
const NESTED_READ = @rkppl begin
    m ~ scaled_shift(x)
    y .~ Normal.(m, m.sd.t)
end

# Variants that edit and pin locals of a call their body makes: `sd.t` and
# `sd.b` are locals of the call `sd ~ half_scale(2.0)`. The second edit reads
# `scaled_shift`'s argument `x`.
const scoped_variant = merge(scaled_shift, :(sd.t ~ HalfNormal(1.0)), (; var"sd.b" = 0.25))
const reading_variant = merge(scaled_shift, :(sd.b ~ Normal(sum(x), 1.0)))

const SCOPED_VARIANT = @rkppl begin
    m ~ scoped_variant(x)
    v ~ reading_variant(x)
    y .~ Normal.(m .+ v, 1.0)
end

# A submodel called once per plate cell. The program reads the calls'
# values (`col[i]`, `m[i]`), one call's local in the cell (`col[i].b`) and the
# column of that local after the plate (`col.b`).
const CELL_CALLS = @rkppl begin
    s ~ Exponential(1.0)
    @plate for i in eachindex(y)
        col[i] ~ half_scale(s)
        m[i] ~ shifted(x[i], 1.0)
        y[i] ~ Normal(m[i] + col[i].b, col[i])
    end
    w ~ Normal(sum(col.b), 1.0)
end

@testset "submodels" begin
    halfnormal(x, s) = D.logpdf(D.truncated(D.Normal(0, s), 0, Inf), x)
    case = map((["a", "b", "a"], ["q", "p", "q", "r", "p", "q"])) do g
        n = length(g)
        x, y = [0.2 * i for i in 1:n], [0.5 - 0.1 * i for i in 1:n]
        levels = sort(unique(g))
        position = [findfirst(==(label), levels) for label in g]
        sigma = (; t = 0.8, b = 0.1)
        k = (; a = -0.3)
        m = (; sd = (; t = 1.2, b = -0.4), m = (; a = 0.6))
        e = (; tau = 0.7, c = [0.2 * j - 0.1 for j in eachindex(levels)])
        reference = halfnormal(sigma.t, 1.0) + normal(sigma.b, 0, 1) + normal(k.a, 0, 2.0) +
            halfnormal(m.sd.t, 2.0) + normal(m.sd.b, 0, 1) + normal(m.m.a, 0, m.sd.t) +
            D.logpdf(D.Exponential(1.0), e.tau) + sum(normal.(e.c, 0, e.tau)) +
            sum(normal.(y, (k.a .+ x) .+ (m.m.a .+ x) .+ e.c[position], sigma.t))
        values = (; sigma, k, m, e)
        (SUBMODELS(; x, g) | (; y), values, values, reference)
    end
    @test check(case) == clean(quote
        @wren function half_scale(s)
            t ~ WrenDists.HalfNormal(0.0, s)
            b ~ WrenDists.Normal(0, 1)
            return t
        end
        @wren function shifted(x, s)
            a ~ WrenDists.Normal(0, s)
            r = a .+ x
            return r
        end
        @wren function scaled_shift(x)
            sd_value = (sd ~ half_scale(2.0))
            m_value = (m ~ shifted(x, sd_value))
            return m_value
        end
        @wren function group_effects(g, s)
            tau ~ WrenDists.Exponential(s)
            @iid c ~ WrenDists.Normal(0, tau) size = length(levels(g))
            g_code = Int.(indexin(g, levels(g)))
            return c[g_code]
        end
        @wren function model(x, g, y)
            sigma_value = (sigma ~ half_scale(1.0))
            k_value = (k ~ shifted(x, 2.0))
            m_value = (m ~ scaled_shift(x))
            e_value = (e ~ group_effects(g, 1.0))
            y_μ = k_value .+ m_value .+ e_value
            @batch for i = eachindex(y)
                @observe y[i] ~ WrenDists.Normal(y_μ[i], sigma_value)
            end
            return nothing
        end
    end)
    streams = map((0, 2, 6)) do n
        x, y = [0.2 * i for i in 1:n], [0.3 - 0.05 * i for i in 1:n]
        s, shift = 0.9, -0.2
        reference = D.logpdf(D.Exponential(1), s) + normal(shift, 0, 1) +
            sum(normal.(y, x .+ shift, s); init = 0.0)
        values = (; s, y = (; shift))
        (STREAM(; x) | (; y), values, values, reference)
    end
    @test check(streams) == clean(quote
        @wren function stream(mu, s, slot)
            shift ~ WrenDists.Normal(0, 1)
            slot_μ = mu .+ shift
            @batch for i = eachindex(slot)
                @observe slot[i] ~ WrenDists.Normal(slot_μ[i], s)
            end
            return slot
        end
        @wren function model(y, x)
            s ~ WrenDists.Exponential(1)
            y ~ stream(x, s, y)
            return nothing
        end
    end)
    # The program reads a call's locals, which the call returns beside its
    # own value.
    locals = map((0, 3)) do n
        x, y = [0.3 * i for i in 1:n], [0.2 - 0.1 * i for i in 1:n]
        k = (; a = 0.4)
        reference = normal(k.a, 0, 2.0) + sum(normal.(y, 2 .* (k.a .+ x) .+ k.a, 1.0); init = 0.0)
        (LOCALS(; x) | (; y), (; k), (; k), reference)
    end
    @test check(locals) == clean(quote
        @wren function shifted_with_a_r(x, s)
            a ~ WrenDists.Normal(0, s)
            r = a .+ x
            return (; value = r, a = a, r = r)
        end
        @wren function model(x, y)
            k_parts = (k ~ shifted_with_a_r(x, 2.0))
            k_value = k_parts.value
            y_μ = k_parts.r .+ k_value .+ k_parts.a
            @batch for i = eachindex(y)
                @observe y[i] ~ WrenDists.Normal(y_μ[i], 1.0)
            end
            return nothing
        end
    end)
    # A variant's function is its own body, with its edits and pins.
    variants = map((1, 4)) do n
        x, y = [0.2 * i for i in 1:n], [0.1 * i - 0.2 for i in 1:n]
        sigma, k = (; t = 0.8), (; a = -0.3)
        reference = halfnormal(sigma.t, 1.0) + normal(k.a, 0, 0.5) +
            sum(normal.(y, k.a .+ x, sigma.t))
        (VARIANTS(; x) | (; y), (; sigma, k), (; sigma, k), reference)
    end
    @test check(variants) == clean(quote
        @wren function half_scale(s)
            t ~ WrenDists.HalfNormal(0.0, s)
            b = 0.25
            return t
        end
        @wren function shifted(x, s)
            a ~ WrenDists.Normal(0, 0.5)
            r = a .+ x
            return r
        end
        @wren function model(x, y)
            sigma_value = (sigma ~ half_scale(1.0))
            k_value = (k ~ shifted(x, 2.0))
            @batch for i = eachindex(y)
                @observe y[i] ~ WrenDists.Normal(k_value[i], sigma_value)
            end
            return nothing
        end
    end)
end

@testset "a read of a local of a call made inside a call" begin
    # The function of each call returns the path its caller reads beside its
    # value: `scaled_shift` returns `sd`'s `t` as the field `sd_t`.
    halfnormal(x, s) = D.logpdf(D.truncated(D.Normal(0, s), 0, Inf), x)
    case = map((0, 2, 5)) do n
        x, y = [0.2 * i - 0.1 for i in 1:n], [0.4 - 0.1 * i for i in 1:n]
        m = (; sd = (; t = 0.9, b = -0.3), m = (; a = 0.25))
        reference = halfnormal(m.sd.t, 2.0) + normal(m.sd.b, 0, 1) + normal(m.m.a, 0, m.sd.t) +
            sum(normal.(y, m.m.a .+ x, m.sd.t); init = 0.0)
        values = (; m)
        (NESTED_READ(; x) | (; y), values, values, reference)
    end
    @test check(case) == clean(quote
        @wren function half_scale_with_t(s)
            t ~ WrenDists.HalfNormal(0.0, s)
            b ~ WrenDists.Normal(0, 1)
            return (; value = t, t = t)
        end
        @wren function shifted(x, s)
            a ~ WrenDists.Normal(0, s)
            r = a .+ x
            return r
        end
        @wren function scaled_shift_with_sd_t(x)
            sd_parts = (sd ~ half_scale_with_t(2.0))
            sd_value = sd_parts.value
            m_value = (m ~ shifted(x, sd_value))
            return (; value = m_value, sd_t = sd_parts.t)
        end
        @wren function model(x, y)
            m_parts = (m ~ scaled_shift_with_sd_t(x))
            m_value = m_parts.value
            @batch for i = eachindex(y)
                @observe y[i] ~ WrenDists.Normal(m_value[i], m_parts.sd_t)
            end
            return nothing
        end
    end)
    x, y = [0.1, 0.4], [0.2, -0.3]
    @test wren_source(NESTED_READ | (; x, y)) == wren_source(NESTED_READ(; x) | (; y))
end

@testset "variants that edit a local of a call their body makes" begin
    # The call `sd` calls the variant of `half_scale` the edits make; the edit
    # that reads `x` is passed `x`.
    halfnormal(x, s) = D.logpdf(D.truncated(D.Normal(0, s), 0, Inf), x)
    case = map((0, 2, 5)) do n
        x, y = [0.2 * i - 0.1 for i in 1:n], [0.4 - 0.1 * i for i in 1:n]
        m = (; sd = (; t = 0.9), m = (; a = 0.25))
        v = (; sd = (; t = 1.3, b = 0.4), m = (; a = -0.15))
        reference = halfnormal(m.sd.t, 1.0) + normal(m.m.a, 0, m.sd.t) +
            halfnormal(v.sd.t, 2.0) + normal(v.sd.b, sum(x; init = 0.0), 1.0) +
            normal(v.m.a, 0, v.sd.t) + sum(normal.(y, (m.m.a .+ x) .+ (v.m.a .+ x), 1.0); init = 0.0)
        values = (; m, v)
        (SCOPED_VARIANT(; x) | (; y), values, values, reference)
    end
    @test check(case) == clean(quote
        @wren function half_scale(s)
            t ~ WrenDists.HalfNormal(0.0, 1.0)
            b = 0.25
            return t
        end
        @wren function shifted(x, s)
            a ~ WrenDists.Normal(0, s)
            r = a .+ x
            return r
        end
        @wren function scaled_shift(x)
            sd_value = (sd ~ half_scale(2.0))
            m_value = (m ~ shifted(x, sd_value))
            return m_value
        end
        @wren function half_scale_(s, x)
            t ~ WrenDists.HalfNormal(0.0, s)
            b ~ WrenDists.Normal(sum(x), 1.0)
            return t
        end
        @wren function scaled_shift_(x)
            sd_value = (sd ~ half_scale_(2.0, x))
            m_value = (m ~ shifted(x, sd_value))
            return m_value
        end
        @wren function model(x, y)
            m_value = (m ~ scaled_shift(x))
            v_value = (v ~ scaled_shift_(x))
            y_μ = m_value .+ v_value
            @batch for i = eachindex(y)
                @observe y[i] ~ WrenDists.Normal(y_μ[i], 1.0)
            end
            return nothing
        end
    end)
    x, y = [0.1, 0.4], [0.2, -0.3]
    @test wren_source(SCOPED_VARIANT | (; x, y)) == wren_source(SCOPED_VARIANT(; x) | (; y))
end

@testset "a submodel called per plate cell" begin
    # Wren names each call's draws `col[i].t`, so `col` is an array of the
    # calls' records; the program holds them as columns, `col.t[i]`.
    halfnormal(x, s) = D.logpdf(D.truncated(D.Normal(0, s), 0, Inf), x)
    case = map((0, 1, 4)) do n
        x, y = [0.2 * i - 0.3 for i in 1:n], [0.5 - 0.15 * i for i in 1:n]
        s, w = 0.8, 0.1
        t, b = [0.5 + 0.1 * i for i in 1:n], [0.2 * i - 0.5 for i in 1:n]
        a = [0.1 - 0.05 * i for i in 1:n]
        reference = D.logpdf(D.Exponential(1.0), s) + sum(halfnormal.(t, s); init = 0.0) +
            sum(normal.(b, 0, 1); init = 0.0) + sum(normal.(a, 0, 1.0); init = 0.0) +
            sum(normal.(y, (a .+ x) .+ b, t); init = 0.0) + normal(w, sum(b; init = 0.0), 1.0)
        wren = (; s, col = [vnt((; t = t[i], b = b[i])) for i in 1:n],
            m = [vnt((; a = a[i])) for i in 1:n], w)
        (CELL_CALLS(; x) | (; y), wren, (; s, col = (; t, b), m = (; a), w), reference)
    end
    @test check(case) == clean(quote
        @wren function half_scale_with_b(s)
            t ~ WrenDists.HalfNormal(0.0, s)
            b ~ WrenDists.Normal(0, 1)
            return (; value = t, b = b)
        end
        @wren function shifted(x, s)
            a ~ WrenDists.Normal(0, s)
            r = a .+ x
            return r
        end
        @wren function model(y, x)
            s ~ WrenDists.Exponential(1.0)
            col = Vector{Any}(undef, length(y))
            col_value = Vector{Float64}(undef, length(y))
            col_b = Vector{Float64}(undef, length(y))
            m = Vector{Any}(undef, length(y))
            m_value = Vector{Float64}(undef, length(y))
            for i = eachindex(y)
                col_parts = (col[i] ~ half_scale_with_b(s))
                col_value[i] = col_parts.value
                col_b[i] = col_parts.b
                m_value[i] = (m[i] ~ shifted(x[i], 1.0))
                @observe y[i] ~ WrenDists.Normal(m_value[i] + col_b[i], col_value[i])
            end
            w ~ WrenDists.Normal(sum(col_b), 1.0)
            return nothing
        end
    end)
    x, y = [0.1, 0.4], [0.2, -0.3]
    @test wren_source(CELL_CALLS | (; x, y)) == wren_source(CELL_CALLS(; x) | (; y))
end

@testset "a captured program and its bound plan translate alike" begin
    y = [0.4, -0.1, 0.3]
    sigma, m, k = (; t = 0.9), (; sd = (; t = 1.1, b = 0.2), m = (; a = -0.4)), (; a = 0.3)
    values = (; sigma, m, k)
    reference = D.logpdf(D.truncated(D.Normal(0, 1.0), 0, Inf), sigma.t) +
        D.logpdf(D.truncated(D.Normal(0, 2.0), 0, Inf), m.sd.t) + normal(m.sd.b, 0, 1) +
        normal(m.m.a, 0, m.sd.t) + normal(k.a, 0, 0.5) +
        sum(normal.(y, (m.m.a .+ [0.1, 0.2, 0.3]) .+ (k.a .+ [0.0, 0.5, 1.0]) .+ k.a, sigma.t))
    captured, plan = CALLS_ONLY | (; y), CALLS_ONLY() | (; y)
    @test captured isa ReactiveKernelsPPL.RKPPLModel
    @test plan isa ReactiveKernelsPPL.StructuralPlan
    @test agrees(rkppl_logjoint(plan, values), reference)
    for program in (captured, plan)
        @test agrees(wren_logjoint(to_wren(program), values), reference)
    end
    @test clean(wren_source(captured)) == clean(wren_source(plan))
end

# One function that translates a program, then evaluates and differentiates
# the model: it is compiled before `to_wren` runs.
function in_one_function(program, values)
    model = to_wren(program)
    joint = WrenCore.logjoint(model, vnt(values))
    gradient, differences = wren_gradients(model, values)
    return joint, gradient, differences
end

@testset "the function that calls to_wren evaluates its model" begin
    # `to_wren` defines no method, so the function that called it evaluates
    # the model it returns without `invokelatest`, submodels included.
    y, x = [0.4, -0.1, 0.3], [0.2, -0.5, 0.1]
    mu, tau, z = 0.2, 1.3, [0.1, -0.2, 0.3]
    plate = normal(mu, 0, 1) + D.logpdf(D.Exponential(1), tau) +
        sum(normal.(z, mu, tau)) + sum(normal.(y, z, 0.5))
    sigma, m, k = (; t = 0.9), (; sd = (; t = 1.1, b = 0.2), m = (; a = -0.4)), (; a = 0.3)
    calls = D.logpdf(D.truncated(D.Normal(0, 1.0), 0, Inf), sigma.t) +
        D.logpdf(D.truncated(D.Normal(0, 2.0), 0, Inf), m.sd.t) + normal(m.sd.b, 0, 1) +
        normal(m.m.a, 0, m.sd.t) + normal(k.a, 0, 0.5) +
        sum(normal.(y, (m.m.a .+ [0.1, 0.2, 0.3]) .+ (k.a .+ [0.0, 0.5, 1.0]) .+ k.a, sigma.t))
    t, b, a = [0.6, 0.7, 0.8], [-0.3, -0.1, 0.1], [0.05, 0.0, -0.05]
    cells = D.logpdf(D.Exponential(1.0), 0.8) +
        sum(D.logpdf.(D.truncated.(D.Normal.(0, 0.8), 0, Inf), t)) + sum(normal.(b, 0, 1)) +
        sum(normal.(a, 0, 1.0)) + sum(normal.(y, (a .+ x) .+ b, t)) + normal(0.1, sum(b), 1.0)
    for (program, values, reference) in (
            (LATENT_PLATE() | (; y), (; mu, tau, z), plate),
            (CALLS_ONLY | (; y), (; sigma, m, k), calls),
            (CELL_CALLS(; x) | (; y), (; s = 0.8, col = [vnt((; t = t[i], b = b[i])) for i in 1:3],
                m = [vnt((; a = a[i])) for i in 1:3], w = 0.1), cells))
        joint, gradient, differences = in_one_function(program, values)
        @test agrees(joint, reference)
        @test isapprox(gradient, differences; rtol = 1e-5, atol = 1e-6)
    end
end

# A submodel defined in another module, which binds `widen` to a function of
# its own. `@rkppl` resolves a submodel's free names in its caller.
module OtherWiden
using ReactiveKernelsPPL
widen(s) = 2.0 * s
@rkppl wide(s) = begin
    t ~ Normal(0, widen(s))
    return t
end
end
using .OtherWiden: wide
widen(s) = 0.5 * s

const OWN_NAMES = @rkppl begin
    z ~ wide(1.5)
    y .~ Normal.(z, widen(1.0))
end

@testset "a submodel's free names resolve in its caller" begin
    # Both bodies call this module's `widen`, as the program does, not the
    # submodel's module's: the translation's density is the program's.
    case = map((0, 2, 5)) do n
        y, t = [0.3 - 0.2 * i for i in 1:n], 0.4
        reference = normal(t, 0, 0.5 * 1.5) + sum(normal.(y, t, 0.5); init = 0.0)
        (OWN_NAMES() | (; y), (; z = (; t)), (; z = (; t)), reference)
    end
    @test check(case) == clean(quote
        @wren function wide(s)
            t ~ WrenDists.Normal(0, widen(s))
            return t
        end
        @wren function model(y)
            z_value = (z ~ wide(1.5))
            @observe @iid y ~ WrenDists.Normal(z_value, widen(1.0))
            return nothing
        end
    end)
end

# ── Integer and missing values in these constructs ─────────────────────────

const PLATE_COUNTS = @rkppl begin
    lam ~ Gamma(2.0, 1.0)
    @plate for i in eachindex(x)
        c[i] ~ Poisson(lam)
        x[i] ~ Normal(c[i], 1.0)
    end
end

const OBSERVED_JOINT = @rkppl begin
    m ~ Normal(0, 1)
    y[1:K] ~ MvNormal(fill(m, K), S)
end

const OBSERVED_ROWS = @rkppl begin
    a ~ Normal(0, 1)
    eachrow(hcat(y1, y2)) .~ MvNormal.(Ref([a, -a]), Ref(S))
end

@testset "latent counts and missing entries in a plate" begin
    # A latent count is integer state in both languages; its array is a
    # `Vector{Int}`. Its values travel beside the real coordinates.
    for x in (Float64[], [0.8, 2.3, 1.1], [1.4, 0.2, 3.3, 2.8, 0.9])
        lam, c = 1.7, [mod(3i, 4) for i in eachindex(x)]
        reference = D.logpdf(D.Gamma(2.0, 1.0), lam) +
            sum(D.logpdf.(D.Poisson(lam), c); init = 0.0) + sum(normal.(x, c, 1.0); init = 0.0)
        plan = PLATE_COUNTS() | (; x)
        @test agrees(wren_logjoint(to_wren(plan), (; lam, c)), reference)
        @test agrees(rkppl_logjoint(plan, (; lam, c); discrete = (; c)), reference)
        @test clean(wren_source(plan)) == clean(:(@wren function model(x)
            lam ~ WrenDists.Gamma(2.0, 1.0)
            c = Vector{Int}(undef, length(x))
            for i = eachindex(x)
                c[i] ~ WrenDists.Poisson(lam)
                @observe x[i] ~ WrenDists.Normal(c[i], 1.0)
            end
            return nothing
        end))
    end
    # A plate that draws latents and observes an array with missing entries
    # observes the present ones, as the program skips the missing ones.
    for y in (Union{Missing,Float64}[0.5, missing, 1.2], Union{Missing,Float64}[missing, missing],
              Union{Missing,Float64}[-0.3, 0.4, missing, 0.9])
        mu, tau, z = 0.2, 1.3, [0.1 * i - 0.3 for i in eachindex(y)]
        reference = normal(mu, 0, 1) + D.logpdf(D.Exponential(1), tau) +
            sum(normal.(z, mu, tau)) +
            sum((normal(v, zi, 0.5) for (v, zi) in zip(y, z) if !ismissing(v)); init = 0.0)
        for program in (LATENT_PLATE | (; y), LATENT_PLATE() | (; y))
            @test agrees(wren_logjoint(to_wren(program), (; mu, tau, z)), reference)
            @test clean(wren_source(program)) == clean(:(@wren function model(y)
                mu ~ WrenDists.Normal(0, 1)
                tau ~ WrenDists.Exponential(1)
                z = Vector{Float64}(undef, length(y))
                for i = eachindex(y)
                    z[i] ~ WrenDists.Normal(mu, tau)
                    if !(ismissing(y[i]))
                        @observe y[i] ~ WrenDists.Normal(z[i], 0.5)
                    end
                end
                return nothing
            end))
        end
        @test agrees(rkppl_logjoint(LATENT_PLATE() | (; y), (; mu, tau, z)), reference)
    end
end

@testset "a bound plan's conditioned declarations are observed" begin
    # `| (; y)` on a declaration stores its value as `_rkppl_conditioned_y`;
    # the translation observes it there, as for the captured program.
    for K in (2, 3)
        A = [0.3 * sin(i * j) for i in 1:K, j in 1:K]
        S = A * A' + 1.0I(K)
        y, m = [0.1 * k - 0.2 for k in 1:K], 0.4
        reference = normal(m, 0, 1) + D.logpdf(D.MvNormal(fill(m, K), S), y)
        plan = OBSERVED_JOINT(; K, S) | (; y)
        @test agrees(wren_logjoint(to_wren(plan), (; m)), reference)
        @test agrees(rkppl_logjoint(plan, (; m)), reference)
        @test clean(wren_source(plan)) == clean(wren_source(OBSERVED_JOINT | (; K, S, y)))
        @test clean(wren_source(plan)) == clean(:(@wren function model(y, K, S)
            m ~ WrenDists.Normal(0, 1)
            @observe y ~ WrenDists.MvNormalScale(fill(m, K), (cholesky(Symmetric(S))).L)
            return nothing
        end))
    end
    scalar = @rkppl begin
        mu ~ Normal(0, 1)
        s ~ Exponential(1)
        x .~ Normal.(mu, s)
    end
    x, mu, s = [0.1, 0.5, -0.2], 0.3, 0.7
    reference = normal(mu, 0, 1) + D.logpdf(D.Exponential(1), s) + sum(normal.(x, mu, s))
    plan = scalar() | (; x, mu)
    @test agrees(wren_logjoint(to_wren(plan), (; s)), reference)
    @test agrees(rkppl_logjoint(plan, (; s)), reference)
    @test clean(wren_source(plan)) == clean(wren_source(scalar | (; x, mu)))
end

@testset "a vector draw observing missing entries is refused" begin
    # A distribution of vectors has no density at a missing entry, and Wren
    # skips an entry only in a loop over the entries. A captured program is
    # refused when it is translated. Binding a plan already refuses a
    # declaration observed whole (`_route_conditioned_values!`), so each form
    # is built inside the refusal.
    S = [1.0 0.2; 0.2 1.0]
    y = Union{Missing,Float64}[0.1, missing]
    refusal(build) = sprint(showerror, try wren_source(build()) catch e; e end)
    @test occursin("the observed `y` has missing entries",
        refusal(() -> OBSERVED_JOINT | (; K = 2, S, y)))
    @test occursin("observation y holds missing entries",
        refusal(() -> OBSERVED_JOINT(; K = 2, S) | (; y)))
    y1, y2 = [0.3, 0.1], Union{Missing,Float64}[missing, 0.2]
    @test occursin("the observed `y2` has missing entries",
        refusal(() -> OBSERVED_ROWS | (; S, y1, y2)))
    @test occursin("missing entries", refusal(() -> OBSERVED_ROWS(; S) | (; y1, y2)))
end

end # module WrenExportCoverageTests
