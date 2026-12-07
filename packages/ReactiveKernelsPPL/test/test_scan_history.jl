using ReactiveKernels
using ReactiveKernelsPPL
using Distributions
using DifferentiationInterface
using Enzyme
using Test

# A `@scan` step may read any earlier entry of a carried array: an index that
# provably lies in `1:(t - 1)`, such as `a[s]` or `a[t - s]` under a generator
# `for s in 1:(t - 1)`, or a slice `a[(t - k):(t - 1)]`. Renewal equations and
# other full-history recurrences are stated as written, and lower to RK scans
# whose step reads the scan's own `history`.

function _hist_sampler(program, data; mod::Module = Main)
    snapshot = deepcopy(data)
    plan = bind_data(lower_rkppl(program, Tuple(keys(data));
        conditioned = (:y,), mod), data)
    built = build_kernel(plan)
    q = prepare_sampler(built, plan, zeros(built.layout.total);
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    @test data == snapshot
    return (; plan, built, q)
end

# Value against the independent oracle at several points, and the native
# Enzyme Reverse gradient against central finite differences of the oracle.
# With `reverse_gap`, the gradient is a pinned upstream capability gap: the
# value is checked through the primal, and the gradient leg is `@test_broken`
# (an Unexpected Pass under an Enzyme that carries the repair).
function _hist_check(f, oracle; points = 3, reverse_gap = false)
    n = f.built.layout.total
    for j in 1:points
        u = [0.15 * sin(3j + i) for i in 1:n]
        g = similar(u)
        result = try
            sampler_value_and_gradient!(f.q, g, u)
        catch err
            reverse_gap && err isa Enzyme.Compiler.EnzymeRuntimeActivityError || rethrow()
            nothing
        end
        h = cbrt(eps(Float64))
        fd = map(1:n) do i
            up, dn = copy(u), copy(u)
            up[i] += h
            dn[i] -= h
            (oracle(up) - oracle(dn)) / (2h)
        end
        if reverse_gap
            @test f.q(u) ≈ oracle(u) rtol = 1e-11
            @test_broken result !== nothing && isapprox(result[1], oracle(u); rtol = 1e-11) &&
                isapprox(g, fd; rtol = 1e-5, atol = 1e-7)
        else
            @test result[1] ≈ oracle(u) rtol = 1e-11
            @test g ≈ fd rtol = 1e-5 atol = 1e-7
        end
    end
end

_hist_scans(spec) = count(e -> e.kind === :scan, recipe_inventory(spec))
_hist_structure(spec) = [(e.kind, e.depth) for e in recipe_inventory(spec)
    if e.kind !== :ordinary]

const _HIST_T = 14
const _HIST_SI = [exp(-k / 3) / 3 for k in 1:_HIST_T]
const _HIST_F = [exp(-k / 2) / 2 for k in 1:_HIST_T]
const _HIST_X = [0.1 * sin(t + j) for t in 1:_HIST_T, j in 1:2]
const _HIST_Y = [0.3 * sin(t) + 1 for t in 1:_HIST_T]

# A renewal equation with a susceptible-depletion factor, as in the Imperial
# College COVID-19 model: seeded infections, then each day's infections are a
# time-varying reproduction number times the convolution of all earlier
# infections with the serial interval, and expected deaths are the
# convolution of all earlier infections with the onset-to-death delay.
function _hist_renewal_program()
    quote
        mu ~ LogNormal(0, 0.3)
        a1 ~ Normal(0, 0.5)
        a2 ~ Normal(0, 0.5)
        i0 ~ Exponential(1)
        ifr ~ LogNormal(0, 0.2)
        @scan begin
            infections[1] = i0
            infections[2] = i0
            infections[3] = i0
            cumulative[1] = 0.0
            cumulative[2] = i0
            cumulative[3] = 2 * i0
            for t in 4:T
                cumulative[t] = cumulative[t - 1] + infections[t - 1]
                rt = mu * exp(-(X[t, 1] * a1 + X[t, 2] * a2))
                convolution = sum(infections[s] * SI[t - s] for s in 1:(t - 1))
                infections[t] = (1 - cumulative[t] / pop) * rt * convolution
            end
        end
        @scan begin
            deaths[1] = 1e-3 * infections[1]
            for t in 2:T
                deaths[t] = ifr * sum(infections[s] * f[t - s] for s in 1:(t - 1))
            end
        end
        y .~ Normal.(deaths, 0.5)
    end
end

function _hist_renewal_oracle(T, pop)
    return function (u)
        mu, a1, a2, i0, ifr = exp(u[1]), u[2], u[3], exp(u[4]), exp(u[5])
        lp = logpdf(LogNormal(0, 0.3), mu) + u[1] + logpdf(Normal(0, 0.5), a1) +
            logpdf(Normal(0, 0.5), a2) + logpdf(Exponential(1), i0) + u[4] +
            logpdf(LogNormal(0, 0.2), ifr) + u[5]
        infections = fill(i0, T)
        cumulative = [0.0, i0, 2i0, zeros(T - 3)...]
        for t in 4:T
            cumulative[t] = cumulative[t - 1] + infections[t - 1]
            rt = mu * exp(-(_HIST_X[t, 1] * a1 + _HIST_X[t, 2] * a2))
            convolution = 0.0
            for s in 1:(t - 1)
                convolution += infections[s] * _HIST_SI[t - s]
            end
            infections[t] = (1 - cumulative[t] / pop) * rt * convolution
        end
        deaths = zeros(T)
        deaths[1] = 1e-3 * infections[1]
        for t in 2:T, s in 1:(t - 1)
            deaths[t] += ifr * infections[s] * _HIST_F[t - s]
        end
        return lp + sum(logpdf.(Normal.(deaths, 0.5), _HIST_Y[1:T]))
    end
end

@testset "scan history: front end" begin
    capable(blk) = @test parse_scan_block(blk) isa ScanSpec
    capable(quote
        p[1] = 1.0
        for t in 2:T
            p[t] = r * sum(p[s] * w[t - s] for s in 1:(t - 1))
        end
    end)
    capable(quote                       # the other orientation
        p[1] = 1.0
        for t in 2:T
            p[t] = r * sum(w[s] * p[t - s] for s in 1:(t - 1))
        end
    end)
    capable(quote                       # a window and a literal seed position
        p[1] = 1.0
        p[2] = 1.0
        p[3] = 1.0
        for t in 4:T
            p[t] = -sum(p[(t - 3):(t - 1)]) + p[1]
        end
    end)
    capable(quote                       # a nested generator and a filter
        p[1] = 1.0
        for t in 2:T
            p[t] = sum(p[r] for s in 1:(t - 1) for r in 1:s if isodd(r))
        end
    end)
    sp = parse_scan_block(quote
        p[1] = 1.0
        q[1] = 0.0
        for t in 2:T
            q[t] = q[t - 1] + p[t - 1]
            p[t] = sum(p[s] for s in 1:(t - 1)) - q[t]
        end
    end)
    @test sp.maxlag == 1
    @test ReactiveKernelsPPL._scan_has_history(sp)

    reject(blk) = @test_throws SurfaceLoweringError parse_scan_block(blk)
    # refused: `p[t]` is read before the step writes it (P3)
    reject(quote
        p[1] = 1.0
        for t in 2:T
            p[t] = sum(p[s] for s in 1:t)
        end
    end)
    # refused: `p[0]` is out of bounds at every step (Julia BoundsError, P3)
    reject(quote
        p[1] = 1.0
        for t in 2:T
            p[t] = sum(p[s] for s in 0:(t - 1))
        end
    end)
    # refused: `p[t + 1]` is not written yet (P3)
    reject(quote
        p[1] = 1.0
        for t in 2:T
            p[t] = sum(p[s + 2] for s in 1:(t - 1))
        end
    end)
    # refused: `p[t - 3]` reads `p[-1]` at t = 2 (Julia BoundsError, P3)
    reject(quote
        p[1] = 1.0
        for t in 2:T
            p[t] = p[(t - 3):(t - 1)][1]
        end
    end)
    # refused: a generator variable rebinding the loop index or a carried
    # array would change what the step's own names mean (P3)
    reject(quote
        p[1] = 1.0
        for t in 2:T
            p[t] = sum(p[t] for t in 1:3)
        end
    end)
    reject(quote
        p[1] = 1.0
        for t in 2:T
            p[t] = sum(w[p] for p in 1:(t - 1))
        end
    end)
end

@testset "scan history: renewal equation and delay convolution" begin
    for T in (6, _HIST_T)
        data = Dict{Symbol,Any}(:y => _HIST_Y[1:T], :T => T, :SI => _HIST_SI,
            :f => _HIST_F, :X => _HIST_X, :pop => 80.0)
        f = _hist_sampler(_hist_renewal_program(), data)
        @test f.built.layout.total == 5
        _hist_check(f, _hist_renewal_oracle(T, 80.0))
    end
    # The recurrence and the convolution stay RK scans; the trajectory
    # length changes no structure (the step reads its own history).
    shapes = map((6, _HIST_T)) do T
        data = Dict{Symbol,Any}(:y => _HIST_Y[1:T], :T => T, :SI => _HIST_SI,
            :f => _HIST_F, :X => _HIST_X, :pop => 80.0)
        plan = bind_data(lower_rkppl(_hist_renewal_program(), Tuple(keys(data));
            conditioned = (:y,)), data)
        built = build_kernel(plan)
        @test _hist_scans(built.spec) == 2      # coupled recurrence, then deaths
        code = string(kernel_expr(plan, built.layout))
        @test occursin("history = (infections = [", code)
        _hist_structure(built.spec)
    end
    @test allequal(shapes)
end

@testset "scan history: orientations, windows, innovations and centered scans" begin
    T = 10
    y = _HIST_Y[1:T]
    w = _HIST_SI
    # The convolution written over the lag, `p[t - s]`.
    f = _hist_sampler(quote
        r ~ LogNormal(0, 0.3)
        i0 ~ Exponential(1)
        @scan begin
            p[1] = i0
            for t in 2:T
                p[t] = r * sum(w[s] * p[t - s] for s in 1:(t - 1))
            end
        end
        y .~ Normal.(p, 1.0)
    end, Dict{Symbol,Any}(:y => y, :T => T, :w => w))
    _hist_check(f, function (u)
        r, i0 = exp(u[1]), exp(u[2])
        p = fill(i0, T)
        for t in 2:T
            p[t] = r * sum(w[s] * p[t - s] for s in 1:(t - 1))
        end
        logpdf(LogNormal(0, 0.3), r) + u[1] + logpdf(Exponential(1), i0) + u[2] +
            sum(logpdf.(Normal.(p, 1.0), y))
    end)

    # A window over the last three entries, with innovations (the seasonal
    # sum of a structural time-series model).
    f = _hist_sampler(quote
        s1 ~ LogNormal(0, 0.3)
        @scan begin
            h[1] ~ Normal(0, 1)
            h[2] ~ Normal(0, 1)
            h[3] ~ Normal(0, 1)
            for t in 4:T
                e ~ Normal(0, s1)
                h[t] = -sum(h[(t - 3):(t - 1)]) + e
            end
        end
        y .~ Normal.(h, 1.0)
    end, Dict{Symbol,Any}(:y => y, :T => T))
    _hist_check(f, function (u)
        s1, z = exp(u[1]), u[2:end]
        lp = logpdf(LogNormal(0, 0.3), s1) + u[1] + sum(logpdf.(Normal(), z[1:3]))
        h = [z[1:3]; zeros(T - 3)]
        for t in 4:T
            lp += logpdf(Normal(0, s1), z[t])
            h[t] = -sum(h[(t - 3):(t - 1)]) + z[t]
        end
        lp + sum(logpdf.(Normal.(h, 1.0), y))
    end)

    # An innovation scale reading the whole history.
    f = _hist_sampler(quote
        phi ~ Normal(0, 0.5)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                e ~ Normal(0, exp(0.1 * sum(h[s] for s in 1:(t - 1)) / (t - 1)))
                h[t] = phi * h[t - 1] + e
            end
        end
        y .~ Normal.(h, 1.0)
    end, Dict{Symbol,Any}(:y => y, :T => T))
    _hist_check(f, function (u)
        phi, z = u[1], u[2:end]
        lp = logpdf(Normal(0, 0.5), phi) + logpdf(Normal(), z[1])
        h = [z[1]; zeros(T - 1)]
        for t in 2:T
            lp += logpdf(Normal(0, exp(0.1 * sum(h[1:(t - 1)]) / (t - 1))), z[t])
            h[t] = phi * h[t - 1] + z[t]
        end
        lp + sum(logpdf.(Normal.(h, 1.0), y))
    end)

    # A centered scan (the state is sampled directly) reading its history.
    f = _hist_sampler(quote
        sigma ~ LogNormal(0, 0.3)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                h[t] ~ Normal(0.5 * sum(h[s] for s in 1:(t - 1)) / (t - 1), sigma)
            end
        end
        y .~ Normal.(h, 1.0)
    end, Dict{Symbol,Any}(:y => y, :T => T))
    _hist_check(f, function (u)
        sigma, h = exp(u[1]), u[2:end]
        lp = logpdf(LogNormal(0, 0.3), sigma) + u[1] + logpdf(Normal(), h[1])
        for t in 2:T
            lp += logpdf(Normal(0.5 * sum(h[1:(t - 1)]) / (t - 1), sigma), h[t])
        end
        lp + sum(logpdf.(Normal.(h, 1.0), y))
    end)

    # One carried array reads another's history in the same scan, beside a
    # bound-integer lag.
    f = _hist_sampler(quote
        r ~ LogNormal(0, 0.3)
        i0 ~ Exponential(1)
        @scan begin
            p[1] = i0
            p[2] = i0
            E[1] = 0.0
            E[2] = 0.0
            for t in 3:T
                p[t] = r * p[t - k]
                E[t] = sum(p[s] * w[t - s] for s in 1:(t - 1))
            end
        end
        y .~ Normal.(E, 1.0)
    end, Dict{Symbol,Any}(:y => y, :T => T, :w => w, :k => 2))
    _hist_check(f, function (u)
        r, i0 = exp(u[1]), exp(u[2])
        p = fill(i0, T)
        E = zeros(T)
        for t in 3:T
            p[t] = r * p[t - 2]
            E[t] = sum(p[s] * w[t - s] for s in 1:(t - 1))
        end
        logpdf(LogNormal(0, 0.3), r) + u[1] + logpdf(Exponential(1), i0) + u[2] +
            sum(logpdf.(Normal.(E, 1.0), y))
    end)
end

@testset "scan history: constant seeds" begin
    # A literal seed shares the trajectory vector with the steps (RK scan
    # `history = [seeds…]`), so native Enzyme reverse needs no runtime
    # activity.
    T = 9
    y = _HIST_Y[1:T]
    f = _hist_sampler(quote
        r ~ LogNormal(0, 0.3)
        @scan begin
            p[1] = 1.0
            p[2] = 0.5
            for t in 3:T
                p[t] = r * sum(p[s] for s in 1:(t - 1)) / t
            end
        end
        y .~ Normal.(p, 1.0)
    end, Dict{Symbol,Any}(:y => y, :T => T))
    _hist_check(f, function (u)
        r = exp(u[1])
        p = [1.0, 0.5, zeros(T - 2)...]
        for t in 3:T
            p[t] = r * sum(p[1:(t - 1)]) / t
        end
        logpdf(LogNormal(0, 0.3), r) + u[1] + sum(logpdf.(Normal.(p, 1.0), y))
    end)
end

# A keyword argument in a seed or step is Julia's: its name is not a model
# value, the value it passes is. `init` is what gives a fold over an empty
# range a value (Base's `sum` of an empty generator throws), and the form of
# a fold `rkppl-use` §5 tells authors to write.
@testset "scan history: keyword arguments in seeds and steps" begin
    w = _HIST_SI
    # The renewal step's fold with `init`. The program keeps the keyword, and
    # the recurrence stays one RK scan whose structure no length changes.
    shapes = map((6, _HIST_T)) do T
        y = _HIST_Y[1:T]
        f = _hist_sampler(quote
            r ~ LogNormal(0, 0.3)
            i0 ~ Exponential(1)
            @scan begin
                infections[1] = i0
                for t in 2:T
                    infections[t] = r * sum(infections[s] * w[t - s] for s in 1:(t - 1); init = 0.0)
                end
            end
            y .~ Normal.(infections, 0.5)
        end, Dict{Symbol,Any}(:y => y, :T => T, :w => w))
        _hist_check(f, function (u)
            r, i0 = exp(u[1]), exp(u[2])
            p = fill(i0, T)
            for t in 2:T
                p[t] = r * sum(p[s] * w[t - s] for s in 1:(t - 1))
            end
            logpdf(LogNormal(0, 0.3), r) + u[1] + logpdf(Exponential(1), i0) + u[2] +
                sum(logpdf.(Normal.(p, 0.5), y))
        end)
        @test _hist_scans(f.built.spec) == 1
        @test occursin("init = 0.0", string(kernel_expr(f.plan, f.built.layout)))
        _hist_structure(f.built.spec)
    end
    @test allequal(shapes)

    T = 9
    y = _HIST_Y[1:T]
    data = Dict{Symbol,Any}(:y => y, :T => T, :w => w)
    # The other spelling (`f(x, name = v)`) passing a parameter, over a range
    # that is empty at the first steps; the shorthand `; init`, which passes
    # the step local of that name; and a seed with a keyword call.
    f = _hist_sampler(quote
        r ~ LogNormal(0, 0.3)
        i0 ~ Exponential(1)
        z0 ~ Normal(0, 1)
        @scan begin
            p[1] = i0 * sum(w; init = 0.0)
            for t in 2:T
                init = 0.01 * t
                recent = sum((w[j] * r for j in 1:(t - 3)), init = z0)
                p[t] = r * sum(p[s] * w[t - s] for s in 1:(t - 1); init) + recent
            end
        end
        y .~ Normal.(p, 1.0)
    end, data)
    _hist_check(f, function (u)
        r, i0, z0 = exp(u[1]), exp(u[2]), u[3]
        p = fill(i0 * sum(w), T)
        for t in 2:T
            recent = z0
            for j in 1:(t - 3)
                recent += w[j] * r
            end
            fold = 0.01 * t
            for s in 1:(t - 1)
                fold += p[s] * w[t - s]
            end
            p[t] = r * fold + recent
        end
        logpdf(LogNormal(0, 0.3), r) + u[1] + logpdf(Exponential(1), i0) + u[2] +
            logpdf(Normal(0, 1), z0) + sum(logpdf.(Normal.(p, 1.0), y))
    end)

    # A centered scan reads its fold the same way.
    f = _hist_sampler(quote
        sigma ~ LogNormal(0, 0.3)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                h[t] ~ Normal(0.5 * sum(h[s] * w[t - s] for s in 1:(t - 1); init = 0.0), sigma)
            end
        end
        y .~ Normal.(h, 1.0)
    end, data)
    _hist_check(f, function (u)
        sigma, h = exp(u[1]), u[2:end]
        lp = logpdf(LogNormal(0, 0.3), sigma) + u[1] + logpdf(Normal(), h[1])
        for t in 2:T
            lp += logpdf(Normal(0.5 * sum(h[s] * w[t - s] for s in 1:(t - 1)), sigma), h[t])
        end
        lp + sum(logpdf.(Normal.(h, 1.0), y))
    end)

    # So does an innovation's argument.
    f = _hist_sampler(quote
        phi ~ Normal(0, 0.5)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                e ~ Normal(0, exp(0.1 * sum(h[s] for s in 1:(t - 1); init = 0.0) / (t - 1)))
                h[t] = phi * h[t - 1] + e
            end
        end
        y .~ Normal.(h, 1.0)
    end, data)
    _hist_check(f, function (u)
        phi, z = u[1], u[2:end]
        lp = logpdf(Normal(0, 0.5), phi) + logpdf(Normal(), z[1])
        h = [z[1]; zeros(T - 1)]
        for t in 2:T
            lp += logpdf(Normal(0, exp(0.1 * sum(h[1:(t - 1)]) / (t - 1))), z[t])
            h[t] = phi * h[t - 1] + z[t]
        end
        lp + sum(logpdf.(Normal.(h, 1.0), y))
    end)

    # And an observed carried array, whose steps condition on the data.
    f = _hist_sampler(quote
        phi ~ Normal(0, 0.5)
        sigma ~ LogNormal(0, 0.3)
        @scan begin
            y[1] ~ Normal(0, 1)
            for t in 2:T
                y[t] ~ Normal(phi * sum(y[s] * w[t - s] for s in 1:(t - 1); init = 0.0), sigma)
            end
        end
    end, data)
    _hist_check(f, function (u)
        phi, sigma = u[1], exp(u[2])
        lp = logpdf(Normal(0, 0.5), phi) + logpdf(LogNormal(0, 0.3), sigma) + u[2] +
            logpdf(Normal(), y[1])
        for t in 2:T
            lp += logpdf(Normal(phi * sum(y[s] * w[t - s] for s in 1:(t - 1)), sigma), y[t])
        end
        lp
    end)

    # A keyword's name is no read of the carried array or the step local that
    # shares it, to the front end as to the generator.
    @test parse_scan_block(quote
        init[1] = 1.0
        for t in 2:T
            init[t] = r * sum(init[s] * w[t - s] for s in 1:(t - 1); init = 0.0)
        end
    end) isa ScanSpec
    @test parse_scan_block(quote
        p[1] = 1.0
        for t in 2:T
            p[t] = r * sum(p[s] * w[t - s] for s in 1:(t - 1); init = 0.0)
            init = p[t]
        end
    end) isa ScanSpec
    # refused as before: the shorthand `; p` passes the value named `p`, which
    # reads the carried array whole inside its own loop (§5: a step reads a
    # carried array at a lag, at the loop index or at an earlier entry)
    @test_throws SurfaceLoweringError parse_scan_block(quote
        p[1] = 1.0
        for t in 2:T
            p[t] = sum(w; p)
        end
    end)
    # A keyword named like the loop index keeps its name where a centered
    # step's reads of the index are renamed.
    @test ReactiveKernelsPPL._subst_syms(:(f(h; t = t + 1)), Dict(:t => :_ppl_c2)) ==
        :(f(h; t = _ppl_c2 + 1))
    @test ReactiveKernelsPPL._subst_syms(:(f(h, t = t)), Dict(:t => :_ppl_c2)) ==
        :(f(h, t = _ppl_c2))
    @test ReactiveKernelsPPL._subst_syms(:(f(h; t)), Dict(:t => :_ppl_c2)) ==
        :(f(h; t = _ppl_c2))
    @test ReactiveKernelsPPL._subst_syms(:(f(h; s)), Dict(:t => :_ppl_c2)) == :(f(h; s))
end

# A function passed as a value (`sum(abs2, x)`) and a dotted call
# (`exp.(x)`) in a seed or step are Julia's: the function is the one a call
# of that name calls, not a model value, as a `@scan` in a `@plate` cell
# already reads them. A name that is neither still fails by name.
@testset "scan history: functions passed as values and dotted calls in seeds and steps" begin
    # The two reported steps, at two lengths: the value of an independent loop
    # and the native Enzyme Reverse gradient, one RK scan whose structure no
    # length changes.
    for (step, oracle_step) in (
            (:(p[t] = r * sum(abs2, p[(t - 2):(t - 1)])),
                (p, r, t) -> r * (p[t - 2]^2 + p[t - 1]^2)),
            (:(p[t] = r * sum(exp.(p[(t - 2):(t - 1)])) / 10),
                (p, r, t) -> r * (exp(p[t - 2]) + exp(p[t - 1])) / 10))
        shapes = map((5, 6)) do T
            y = _HIST_Y[1:T]
            f = _hist_sampler(quote
                r ~ LogNormal(0, 0.3)
                i0 ~ Exponential(1)
                @scan begin
                    p[1] = i0
                    p[2] = i0
                    for t in 3:T
                        $step
                    end
                end
                y .~ Normal.(p, 0.5)
            end, Dict{Symbol,Any}(:y => y, :T => T))
            _hist_check(f, function (u)
                r, i0 = exp(u[1]), exp(u[2])
                p = fill(i0, T)
                for t in 3:T
                    p[t] = oracle_step(p, r, t)
                end
                logpdf(LogNormal(0, 0.3), r) + u[1] + logpdf(Exponential(1), i0) + u[2] +
                    sum(logpdf.(Normal.(p, 0.5), y))
            end)
            @test _hist_scans(f.built.spec) == 1
            _hist_structure(f.built.spec)
        end
        @test allequal(shapes)
    end

    T = 8
    w = _HIST_SI
    y = _HIST_Y[1:T]
    data = Dict{Symbol,Any}(:y => y, :T => T, :w => w)
    # Seeds with both forms, a step mapping a function over a slice, and
    # `logistic` passed as a value, which is the inverse link as when called.
    f = _hist_sampler(quote
        r ~ LogNormal(0, 0.3)
        i0 ~ Exponential(1)
        @scan begin
            p[1] = i0 * sum(abs2, w[1:2])
            p[2] = i0 * sum(exp.(w[1:2])) / 4
            for t in 3:T
                p[t] = r * sum(map(logistic, p[(t - 2):(t - 1)])) + sum(tanh.(w[1:2]))
            end
        end
        y .~ Normal.(p, 1.0)
    end, data)
    _hist_check(f, function (u)
        r, i0 = exp(u[1]), exp(u[2])
        lg(x) = 1 / (1 + exp(-x))
        p = zeros(T)
        p[1] = i0 * (w[1]^2 + w[2]^2)
        p[2] = i0 * (exp(w[1]) + exp(w[2])) / 4
        for t in 3:T
            p[t] = r * (lg(p[t - 2]) + lg(p[t - 1])) + tanh(w[1]) + tanh(w[2])
        end
        logpdf(LogNormal(0, 0.3), r) + u[1] + logpdf(Exponential(1), i0) + u[2] +
            sum(logpdf.(Normal.(p, 1.0), y))
    end)

    # A centered step reads both forms the same way.
    f = _hist_sampler(quote
        sigma ~ LogNormal(0, 0.3)
        @scan begin
            h[1] ~ Normal(0, 1)
            h[2] ~ Normal(0, 1)
            for t in 3:T
                h[t] ~ Normal(0.2 * sum(abs2, (h[t - 1], h[t - 2])) + 0.1 * sum(tanh.((h[t - 1], h[t - 2]))), sigma)
            end
        end
        y .~ Normal.(h, 1.0)
    end, data)
    _hist_check(f, function (u)
        sigma, h = exp(u[1]), u[2:end]
        lp = logpdf(LogNormal(0, 0.3), sigma) + u[1] + logpdf(Normal(), h[1]) +
            logpdf(Normal(), h[2])
        for t in 3:T
            m = 0.2 * (h[t - 1]^2 + h[t - 2]^2) + 0.1 * (tanh(h[t - 1]) + tanh(h[t - 2]))
            lp += logpdf(Normal(m, sigma), h[t])
        end
        lp + sum(logpdf.(Normal.(h, 1.0), y))
    end)

    # So does an innovation's argument.
    f = _hist_sampler(quote
        phi ~ Normal(0, 0.5)
        @scan begin
            h[1] ~ Normal(0, 1)
            h[2] ~ Normal(0, 1)
            for t in 3:T
                e ~ Normal(0, exp(0.1 * sum(abs2, h[(t - 2):(t - 1)]) - 0.05 * sum(tanh.(h[(t - 2):(t - 1)]))))
                h[t] = phi * h[t - 1] + e
            end
        end
        y .~ Normal.(h, 1.0)
    end, data)
    _hist_check(f, function (u)
        phi, z = u[1], u[2:end]
        lp = logpdf(Normal(0, 0.5), phi) + logpdf(Normal(), z[1]) + logpdf(Normal(), z[2])
        h = [z[1]; z[2]; zeros(T - 2)]
        for t in 3:T
            s = exp(0.1 * (h[t - 2]^2 + h[t - 1]^2) - 0.05 * (tanh(h[t - 2]) + tanh(h[t - 1])))
            lp += logpdf(Normal(0, s), z[t])
            h[t] = phi * h[t - 1] + z[t]
        end
        lp + sum(logpdf.(Normal.(h, 1.0), y))
    end)

    # A module path passed as a value is the function it names, as it is as a
    # call head: in a seed, a step and a centered step.
    f = _hist_sampler(quote
        r ~ LogNormal(0, 0.3)
        i0 ~ Exponential(1)
        @scan begin
            p[1] = i0 * sum(Base.abs2, w[1:2])
            p[2] = i0
            for t in 3:T
                p[t] = r * sum(Base.abs2, p[(t - 2):(t - 1)]) / 4 +
                    sum(Base.Math.exp.(w[1:2])) / 10
            end
        end
        y .~ Normal.(p, 0.5)
    end, data)
    _hist_check(f, function (u)
        r, i0 = exp(u[1]), exp(u[2])
        p = zeros(T)
        p[1] = i0 * (w[1]^2 + w[2]^2)
        p[2] = i0
        for t in 3:T
            p[t] = r * (p[t - 2]^2 + p[t - 1]^2) / 4 + (exp(w[1]) + exp(w[2])) / 10
        end
        logpdf(LogNormal(0, 0.3), r) + u[1] + logpdf(Exponential(1), i0) + u[2] +
            sum(logpdf.(Normal.(p, 0.5), y))
    end)
    f = _hist_sampler(quote
        sigma ~ LogNormal(0, 0.3)
        @scan begin
            h[1] ~ Normal(0, 1)
            h[2] ~ Normal(0, 1)
            for t in 3:T
                h[t] ~ Normal(0.2 * sum(Base.abs2, (h[t - 1], h[t - 2])), sigma)
            end
        end
        y .~ Normal.(h, 1.0)
    end, data)
    _hist_check(f, function (u)
        sigma, h = exp(u[1]), u[2:end]
        lp = logpdf(LogNormal(0, 0.3), sigma) + u[1] + logpdf(Normal(), h[1]) +
            logpdf(Normal(), h[2])
        for t in 3:T
            lp += logpdf(Normal(0.2 * (h[t - 1]^2 + h[t - 2]^2), sigma), h[t])
        end
        lp + sum(logpdf.(Normal.(h, 1.0), y))
    end)

    # A name that is neither a model value nor a function still fails by name,
    # in a step and in a seed; so does a module path that names no function.
    for (seed, step, name) in (
            (:(p[1] = i0), :(p[t] = r * sum(_hist_no_such_function, p[(t - 1):(t - 1)])),
                "_hist_no_such_function"),
            (:(p[1] = i0 * _hist_no_such_value), :(p[t] = r * p[t - 1]),
                "_hist_no_such_value"),
            (:(p[1] = i0), :(p[t] = r * sum(Base.pi, p[(t - 1):(t - 1)])), "Base"))
        plan = bind_data(lower_rkppl(quote
            r ~ LogNormal(0, 0.3)
            i0 ~ Exponential(1)
            @scan begin
                $seed
                for t in 2:T
                    $step
                end
            end
            y .~ Normal.(p, 0.5)
        end, (:y, :T); conditioned = (:y,)), Dict{Symbol,Any}(:y => y, :T => T))
        err = try
            build_kernel(plan)
            nothing
        catch e
            e
        end
        @test err isa ContractValidationError
        @test occursin("`$name`", sprint(showerror, err))
    end
end

# A named tuple's field names (`(a = x, b = y)`) and a typed array literal
# (`Float64[x, y]`) are Julia values on every value path: a definition, a
# top-level `@scan` seed or step, a centered step, and a `@scan` in a `@plate`
# cell. A field name labels a value, whatever a model value of that name is;
# a type's name is its type. A plain tuple in a definition is one value too.
@testset "scan history: named tuple fields and typed array literals on every value path" begin
    T = 6
    w = _HIST_SI
    y = _HIST_Y[1:T]
    data = Dict{Symbol,Any}(:y => y, :w => w)
    # Definitions: read by the kernel (over a parameter) and computed at
    # binding (data only, named or not). The field `s` labels a value; the
    # scale `s` is the parameter.
    for (def, oracle_q) in (
            (:(q = sum((s = mu * w[1], b = w[2]))), mu -> mu * w[1] + w[2]),
            (:(q = mu + sum((a = w[1], b = w[2]))), mu -> mu + w[1] + w[2]),
            (:(q = mu * sum((w[1], w[2]))), mu -> mu * (w[1] + w[2])),
            (:(q = sum(Float64[mu, w[2]])), mu -> mu + w[2]),
            (:(q = mu + sum(Float64[w[1], w[2]])), mu -> mu + w[1] + w[2]))
        f = _hist_sampler(quote
            mu ~ Normal(0, 1)
            s ~ LogNormal(0, 0.3)
            $def
            y .~ Normal.(q, s)
        end, data)
        _hist_check(f, function (u)
            mu, s = u[1], exp(u[2])
            logpdf(Normal(0, 1), mu) + logpdf(LogNormal(0, 0.3), s) + u[2] +
                sum(logpdf.(Normal.(oracle_q(mu), s), y))
        end)
    end
    # A data-only named tuple read by its own name, then by a parameter's sum.
    f = _hist_sampler(quote
        mu ~ Normal(0, 1)
        s ~ LogNormal(0, 0.3)
        d = sum((a = w[1], b = w[2] / 2))
        q = mu + d
        y .~ Normal.(q, s)
    end, data)
    _hist_check(f, function (u)
        mu, s = u[1], exp(u[2])
        logpdf(Normal(0, 1), mu) + logpdf(LogNormal(0, 0.3), s) + u[2] +
            sum(logpdf.(Normal.(mu + w[1] + w[2] / 2, s), y))
    end)

    # Top-level steps, at two lengths: the fields `r` and `i0` label values, not
    # the parameters of those names. One RK scan whose structure no length
    # changes.
    for (step, oracle_step) in (
            (:(p[t] = r * sum((r = p[t - 1], i0 = p[t - 2])) / 2),
                (p, r, t) -> r * (p[t - 1] + p[t - 2]) / 2),
            (:(p[t] = r * sum(Float64[p[t - 1], p[t - 2]]) / 2),
                (p, r, t) -> r * (p[t - 1] + p[t - 2]) / 2))
        shapes = map((5, 6)) do T
            y = _HIST_Y[1:T]
            f = _hist_sampler(quote
                r ~ LogNormal(0, 0.3)
                i0 ~ Exponential(1)
                @scan begin
                    p[1] = i0
                    p[2] = i0
                    for t in 3:T
                        $step
                    end
                end
                y .~ Normal.(p, 0.5)
            end, Dict{Symbol,Any}(:y => y, :T => T))
            _hist_check(f, function (u)
                r, i0 = exp(u[1]), exp(u[2])
                p = fill(i0, T)
                for t in 3:T
                    p[t] = oracle_step(p, r, t)
                end
                logpdf(LogNormal(0, 0.3), r) + u[1] + logpdf(Exponential(1), i0) + u[2] +
                    sum(logpdf.(Normal.(p, 0.5), y))
            end)
            @test _hist_scans(f.built.spec) == 1
            _hist_structure(f.built.spec)
        end
        @test allequal(shapes)
    end

    # Seeds with both forms, and the `(; a)` shorthand reading the value `a`.
    data = Dict{Symbol,Any}(:y => y, :T => T, :w => w)
    f = _hist_sampler(quote
        r ~ LogNormal(0, 0.3)
        i0 ~ Exponential(1)
        @scan begin
            p[1] = i0 * sum((r = w[1], b = w[2]))
            p[2] = sum(Float64[i0, w[1]])
            for t in 3:T
                p[t] = r * p[t - 1] / 2 + sum((; i0)) / 4
            end
        end
        y .~ Normal.(p, 0.5)
    end, data)
    _hist_check(f, function (u)
        r, i0 = exp(u[1]), exp(u[2])
        p = zeros(T)
        p[1] = i0 * (w[1] + w[2])
        p[2] = i0 + w[1]
        for t in 3:T
            p[t] = r * p[t - 1] / 2 + i0 / 4
        end
        logpdf(LogNormal(0, 0.3), r) + u[1] + logpdf(Exponential(1), i0) + u[2] +
            sum(logpdf.(Normal.(p, 0.5), y))
    end)

    # A centered step: the field `sigma` labels a lag, the scale `sigma` is the
    # parameter.
    f = _hist_sampler(quote
        sigma ~ LogNormal(0, 0.3)
        @scan begin
            h[1] ~ Normal(0, 1)
            h[2] ~ Normal(0, 1)
            for t in 3:T
                h[t] ~ Normal(0.2 * sum((sigma = h[t - 1], b = h[t - 2])) +
                    0.1 * sum(Float64[h[t - 1], h[t - 2]]), sigma)
            end
        end
        y .~ Normal.(h, 1.0)
    end, data)
    _hist_check(f, function (u)
        sigma, h = exp(u[1]), u[2:end]
        lp = logpdf(LogNormal(0, 0.3), sigma) + u[1] + logpdf(Normal(), h[1]) +
            logpdf(Normal(), h[2])
        for t in 3:T
            lp += logpdf(Normal(0.3 * (h[t - 1] + h[t - 2]), sigma), h[t])
        end
        lp + sum(logpdf.(Normal.(h, 1.0), y))
    end)

    # A `@scan` in a `@plate` cell: the field `r` labels a lag.
    M = 2
    ym = [_HIST_Y[1:T] .+ 0.1m for m in 1:M]
    f = _hist_sampler(quote
        r ~ LogNormal(0, 0.3)
        i0 ~ Exponential(1)
        @plate for m in eachindex(y)
            @scan begin
                p[1] = i0
                p[2] = i0
                for t in 3:T
                    p[t] = r * (sum((r = p[t - 1], b = p[t - 2])) +
                        sum(Float64[p[t - 1], p[t - 2]])) / 4
                end
            end
            loc[m] = p
            y[m] .~ Normal.(loc[m], 0.5)
        end
    end, Dict{Symbol,Any}(:y => ym, :T => T))
    _hist_check(f, function (u)
        r, i0 = exp(u[1]), exp(u[2])
        p = fill(i0, T)
        for t in 3:T
            p[t] = r * (p[t - 1] + p[t - 2]) / 2
        end
        logpdf(LogNormal(0, 0.3), r) + u[1] + logpdf(Exponential(1), i0) + u[2] +
            sum(sum(logpdf.(Normal.(p, 0.5), ym[m])) for m in 1:M)
    end)
end

# A `@scan` in a `@plate` cell runs one recurrence per index: an RK scan
# retained inside the plate cell.
_hist_window_columns(deaths, first_day, last_day) =
    [deaths[first_day[m]:last_day[m], m] for m in eachindex(first_day)]

# A seed or step may call a function of the model module that the generated
# PPL scope does not define, as a definition may: as a call head, inside a
# generator fold with or without `init`, and passed by name. The name used to
# reach the generated program bare, and a fold over it failed with
# `UndefVarError: _hist_double not defined in PPLGeneratedModels`.
module ScanHistoryHelpers
_hist_double(x) = 2x
end

@testset "scan history: seeds and steps call a function of the model module" begin
    T = 7
    w = _HIST_SI
    y = _HIST_Y[1:T]
    data = Dict{Symbol,Any}(:y => y, :T => T, :w => w)
    for (step, oracle_step) in (
            (:(p[t] = r * sum(_hist_double(p[s]) * w[t - s] for s in 1:(t - 1))),
                (p, r, t) -> r * sum(2 * p[s] * w[t - s] for s in 1:(t - 1))),
            (:(p[t] = r * sum(_hist_double(p[s]) * w[t - s] for s in 1:(t - 1); init = 0.0)),
                (p, r, t) -> r * sum(2 * p[s] * w[t - s] for s in 1:(t - 1))),
            (:(p[t] = r * _hist_double(p[t - 1]) * w[1]),
                (p, r, t) -> r * 2 * p[t - 1] * w[1]),
            (:(p[t] = r * sum(_hist_double, p[(t - 2):(t - 1)]) / 4),
                (p, r, t) -> r * (2 * p[t - 2] + 2 * p[t - 1]) / 4))
        f = _hist_sampler(quote
            r ~ LogNormal(0, 0.3)
            i0 ~ Exponential(1)
            @scan begin
                p[1] = i0
                p[2] = _hist_double(i0)
                for t in 3:T
                    $step
                end
            end
            y .~ Normal.(p, 0.5)
        end, data; mod = ScanHistoryHelpers)
        _hist_check(f, function (u)
            r, i0 = exp(u[1]), exp(u[2])
            p = [i0, 2 * i0, zeros(T - 2)...]
            for t in 3:T
                p[t] = oracle_step(p, r, t)
            end
            logpdf(LogNormal(0, 0.3), r) + u[1] + logpdf(Exponential(1), i0) + u[2] +
                sum(logpdf.(Normal.(p, 0.5), y))
        end)
        @test _hist_scans(f.built.spec) == 1
    end
end

@testset "scan history: a recurrence per plate index" begin
    T, M = 10, 3
    w = _HIST_SI
    y = [[0.3 * sin(t + m) + 1 for t in 1:T] for m in 1:M]
    f = _hist_sampler(quote
        r[1:M] .~ LogNormal.(0, 0.3)
        i0[1:M] .~ Exponential.(1)
        @plate for m in eachindex(y)
            @scan begin
                p[1] = i0[m]
                p[2] = 1.0
                for t in 3:T
                    p[t] = r[m] * sum(p[s] * w[t - s] for s in 1:(t - 1))
                end
            end
            loc[m] = p
            y[m] .~ Normal.(loc[m], 1.0)
        end
    end, Dict{Symbol,Any}(:y => y, :T => T, :w => w, :M => M))
    _hist_check(f, function (u)
        r, i0 = exp.(u[1:M]), exp.(u[(M + 1):(2M)])
        lp = sum(logpdf.(LogNormal(0, 0.3), r)) + sum(u[1:M]) +
            sum(logpdf.(Exponential(1), i0)) + sum(u[(M + 1):(2M)])
        for m in 1:M
            p = [i0[m], 1.0, zeros(T - 2)...]
            for t in 3:T
                p[t] = r[m] * sum(p[s] * w[t - s] for s in 1:(t - 1))
            end
            lp += sum(logpdf.(Normal.(p, 1.0), y[m]))
        end
        lp
    end)
    @test count(e -> e.kind === :scan, recipe_inventory(f.built.spec)) == 1
end

# The Imperial College COVID-19 model (PosteriorDB `covid19imperial_v2/v3`)
# in its natural spelling: per country, seeded infections, a renewal equation
# with susceptible depletion and an intervention-dependent reproduction
# number, and negative-binomial deaths from the delay convolution over each
# country's observation window, cut from the deaths matrix in the model.
function _hist_imperial_program()
    quote
        tau ~ Exponential(1 / 0.03)
        phi ~ truncated(Normal(0, 5), 0, Inf)
        kappa ~ truncated(Normal(0, 0.5), 0, Inf)
        alpha_hier[1:P] .~ Gamma.(0.1667, 1)
        mu[1:M] .~ truncated.(Normal.(3.28, kappa), 0, Inf)
        y0[1:M] .~ Exponential.(tau)
        ifr_noise[1:M] .~ truncated.(Normal.(1, 0.1), 0, Inf)
        alpha = alpha_hier .- log(1.05) / 6
        observed = _hist_window_columns(deaths, epidemic_start, last_day)
        @plate for m in eachindex(observed)
            @scan begin
                prediction[1] = y0[m]
                prediction[2] = y0[m]
                prediction[3] = y0[m]
                cumulative[1] = 0.0
                cumulative[2] = y0[m]
                cumulative[3] = 2 * y0[m]
                for t in 4:N2
                    cumulative[t] = cumulative[t - 1] + prediction[t - 1]
                    rt = mu[m] * exp(-sum(X[m, t, j] * alpha[j] for j in 1:P))
                    convolution = sum(prediction[s] * SI[t - s] for s in 1:(t - 1))
                    prediction[t] = (pop[m] - cumulative[t]) / pop[m] * rt * convolution
                end
            end
            @scan begin
                expected[1] = 1e-15 * prediction[1]
                for t in 2:N2
                    expected[t] = ifr_noise[m] *
                        sum(prediction[s] * f[t - s, m] for s in 1:(t - 1))
                end
            end
            window[m] = expected[epidemic_start[m]:last_day[m]]
            observed[m] .~ NegativeBinomial.(phi, phi ./ (phi .+ window[m]))
        end
    end
end

function _hist_imperial_data(M, N2, P)
    X = [t > 8 + 3j + m ? 1.0 : 0.0 for m in 1:M, t in 1:N2, j in 1:P]
    SI = [exp(-((k - 6.5) / 3)^2) for k in 1:N2]
    f = [exp(-((k - 12 + m) / 5)^2) / 50 for k in 1:N2, m in 1:M]
    deaths = [(3t + 7m) % 23 for t in 1:N2, m in 1:M]
    epidemic_start = [4 + m for m in 1:M]
    last_day = [N2 - m + 1 for m in 1:M]
    return (; M, P, N2, X, SI = SI ./ sum(SI), f, pop = [2e4 * (1 + m) for m in 1:M],
        epidemic_start, last_day, deaths)
end

function _hist_imperial_oracle(d)
    (; M, P, N2, X, SI, f, pop, epidemic_start, last_day, deaths) = d
    observed = _hist_window_columns(deaths, epidemic_start, last_day)
    return function (u)
        k = Ref(0)
        next() = u[k[] += 1]
        positive(prior) = (v = next(); x = exp(v); (x, logpdf(prior, x) + v))
        tau, lp = positive(Exponential(1 / 0.03))
        phi, l = positive(truncated(Normal(0, 5), 0, Inf)); lp += l
        kappa, l = positive(truncated(Normal(0, 0.5), 0, Inf)); lp += l
        ah = map(_ -> positive(Gamma(0.1667, 1)), 1:P)
        mu = map(_ -> positive(truncated(Normal(3.28, kappa), 0, Inf)), 1:M)
        y0 = map(_ -> positive(Exponential(tau)), 1:M)
        ifr = map(_ -> positive(truncated(Normal(1, 0.1), 0, Inf)), 1:M)
        lp += sum(last, ah) + sum(last, mu) + sum(last, y0) + sum(last, ifr)
        alpha = first.(ah) .- log(1.05) / 6
        for m in 1:M
            pred = fill(first(y0[m]), N2)
            cumulative = 2 * first(y0[m])
            for t in 4:N2
                cumulative += pred[t - 1]
                rt = first(mu[m]) * exp(-sum(X[m, t, j] * alpha[j] for j in 1:P))
                pred[t] = (pop[m] - cumulative) / pop[m] * rt *
                    sum(pred[s] * SI[t - s] for s in 1:(t - 1))
            end
            for (i, t) in enumerate(epidemic_start[m]:last_day[m])
                e = first(ifr[m]) * sum(pred[s] * f[t - s, m] for s in 1:(t - 1))
                lp += logpdf(NegativeBinomial(phi, phi / (phi + e)), observed[m][i])
            end
        end
        return lp
    end
end

# The program with every generator fold given `init = 0.0`.
_hist_with_init(ex) = ex isa Expr ?
    (ex.head === :call && ex.args[1] === :sum && length(ex.args) == 2 &&
     Meta.isexpr(ex.args[2], :generator) ?
        Expr(:call, :sum, Expr(:parameters, Expr(:kw, :init, 0.0)), ex.args[2]) :
        Expr(ex.head, map(_hist_with_init, ex.args)...)) : ex

# Native Reverse through `sum(X[m, t, j] * alpha[j] for j in 1:P)`, Base's fold
# over a generator whose closure holds the bound array `X` beside the active
# `alpha`: registered Enzyme (0.13.216) rejects the store of `X` into that
# closure on Julia 1.12 and 1.13 (`EnzymeRuntimeActivityError`), while Julia
# 1.10.12 inlines this fold. The Enzyme dogfood line repairs it
# (`reactivekernels-use` §7af); `benchmark/repro_enzyme_generator_fold_capture.jl`
# reproduces it with Enzyme alone.
const _HIST_GENERATOR_CAPTURE_GAP = VERSION >= v"1.11-"

@testset "scan history: the Imperial COVID-19 renewal model per country" begin
    d = _hist_imperial_data(3, 24, 2)
    data = Dict{Symbol,Any}(pairs(d))
    snapshot = deepcopy(data)
    for (program, reverse_gap) in (
            (_hist_imperial_program(), _HIST_GENERATOR_CAPTURE_GAP),
            # With `init`, each fold runs natively as RK's explicit loop (no
            # generator closure), which registered Enzyme differentiates.
            (_hist_with_init(_hist_imperial_program()), false))
        plan = bind_data(lower_rkppl(program, data;
            conditioned = (:observed,)), data)
        built = build_kernel(plan)
        q = prepare_sampler(built, plan, zeros(built.layout.total);
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        @test data == snapshot
        @test built.layout.total == 3 + 2 + 3 * 3
        _hist_check((; plan, built, q), _hist_imperial_oracle(d); reverse_gap)
        # Both recurrences stay RK scans, retained inside the country plate:
        # infections and cumulative share one scan, followed by expected deaths.
        @test count(e -> e.kind === :scan, recipe_inventory(built.spec)) == 2
    end
end

@testset "scan history: arrays reading one another's history" begin
    for T in (1, 6, 13)
        data = Dict{Symbol,Any}(:y => _HIST_Y[1:T], :T => T)
        program = quote
            r ~ LogNormal(0, 0.3)
            @scan begin
                p[1] = 1.0
                q[1] = 0.5
                for t in 2:T
                    p[t] = r * sum(q[s] for s in 1:(t - 1)) / t
                    q[t] = r * sum(p[s] for s in 1:(t - 1)) / t + p[t]
                end
            end
            mu = p .+ q
            y .~ Normal.(mu, 1.0)
        end
        f = _hist_sampler(program, data)
        function oracle(u)
            r = exp(u[1])
            p, q = [1.0], [0.5]
            for t in 2:T
                pn = r * sum(q) / t
                qn = r * sum(p) / t + pn
                push!(p, pn)
                push!(q, qn)
            end
            logpdf(LogNormal(0, 0.3), r) + u[1] +
                sum(logpdf.(Normal.(p .+ q, 1.0), data[:y]))
        end
        _hist_check(f, oracle)
        @test _hist_scans(f.built.spec) == (T == 1 ? 0 : 1)
    end

    # Sampled seeds now use the ordinary packed cell-site layout.
    sampled = try
        lower_rkppl(quote
            s ~ Exponential(1)
            @plate for m in eachindex(y)
                @scan begin
                    h[1] ~ Normal(0, 1)
                    for t in 2:3
                        h[t] = h[t - 1]
                    end
                end
                loc[m] = h
                y[m] .~ Normal.(loc[m], s)
            end
        end, (:y,); conditioned = (:y,))
    catch err
        err isa SurfaceLoweringError || rethrow()
        nothing
    end
    @test sampled !== nothing
end

# A scan body reads a definition whole, indexed as in a Julia loop, also when
# the definition combines a parameter with data (`loc = a .+ cos.(w)` over a
# data definition `w = 2 .* x`). Neither the definition nor its data has an
# observation axis: `x` is longer than the scan, and the response observes a
# gathered subset of the trajectory or all of it.
@testset "scan history: a definition over data and a parameter" begin
    x = [0.1 * k for k in 1:8]
    day = [3.0, 40.0, 90.0, 180.0, 250.0, 330.0]
    rows = [1, 3, 5]
    function recur(loc, T)
        acc = [loc[1]]
        for t in 2:T
            push!(acc, 0.5 * acc[t - 1] + loc[t] + 0.1 * loc[t - 1])
        end
        return acc
    end
    named = [:(w = 2 .* x), :(loc = a .+ cos.(w))]
    inline = [:(loc = a .+ cos.(2 .* x))]
    angle = [:(angle = (2 * pi) .* day ./ year_length),
        :(loc = a .+ 0.3 .* cos.(angle))]
    cases = (
        (named, :(acc[rows]), (; x, rows), a -> a .+ cos.(2 .* x), rows),
        (inline, :(acc[rows]), (; x, rows), a -> a .+ cos.(2 .* x), rows),
        (named, :acc, (; x), a -> a .+ cos.(2 .* x), :),
        (angle, :(acc[rows]), (; day, year_length = 365.25, rows),
            a -> a .+ 0.3 .* cos.((2 * pi) .* day ./ 365.25), rows),
    )
    for (definitions, location, inputs, loc_of, observed) in cases
        T = 6
        y = [0.2 * sin(k) for k in 1:(observed === (:) ? T : length(observed))]
        program = quote
            a ~ Normal(0, 1)
            s ~ Exponential(1)
            $(definitions...)
            @scan begin
                acc[1] = loc[1]
                for t in 2:N
                    acc[t] = 0.5 * acc[t - 1] + loc[t] + 0.1 * loc[t - 1]
                end
            end
            y .~ Normal.($location, s)
        end
        data = Dict{Symbol,Any}(pairs(inputs)..., :N => T, :y => y)
        f = _hist_sampler(program, data)
        @test coordinate_names(f.built.layout) == [:a, :s]
        oracle(u) = logpdf(Normal(0, 1), u[1]) + logpdf(Exponential(1), exp(u[2])) +
            u[2] + sum(logpdf.(Normal.(recur(loc_of(u[1]), T)[observed], exp(u[2])), y))
        _hist_check(f, oracle)
        @test _hist_scans(f.built.spec) == 1
    end
end

@testset "scan columns: conditional densities read shared trajectories" begin
    for history in (false, true), T in (1, 2, 8)
        past = history ? :(sum(b[s] for s in 1:(t - 1)) / t) : :(b[t - 1])
        program = quote
            r ~ Normal(0, 0.5)
            @scan begin
                a[1] = 0.1
                b[1] = -0.2
                for t in 2:T
                    shared = sin(r * t)
                    e ~ Normal(0, exp(0.1 * $past))
                    a[t] = r * $past + e + shared
                    b[t] = 0.3 * a[t - 1] + a[t] + shared
                end
            end
            mu = a .+ 2 .* b
            y .~ Normal.(mu, 1.0)
        end
        data = Dict{Symbol,Any}(:y => _HIST_Y[1:T], :T => T)
        f = _hist_sampler(program, data)
        function oracle(u)
            r = u[1]
            a, b = [0.1], [-0.2]
            lp = logpdf(Normal(0, 0.5), r)
            for t in 2:T
                past_value = history ? sum(b) / t : b[end]
                e = u[t]
                lp += logpdf(Normal(0, exp(0.1 * past_value)), e)
                shared = sin(r * t)
                an = r * past_value + e + shared
                bn = 0.3 * a[end] + an + shared
                push!(a, an)
                push!(b, bn)
            end
            lp + sum(logpdf.(Normal.(a .+ 2 .* b, 1.0), data[:y]))
        end
        _hist_check(f, oracle)
        @test _hist_scans(f.built.spec) == (T == 1 ? 0 : 1)
        # The posterior query selects likelihood and prior together. Its
        # prepared graph retains that same single recurrence.
        @test count(r -> r.op isa ReactiveKernels._AuthoredScanOp,
            f.q.kernel.plan.recipes) == (T == 1 ? 0 : 1)
    end
end

@testset "scan columns: state queries omit innovation densities" begin
    data = Dict{Symbol,Any}(:y => zeros(3), :T => 3)
    program = quote
        r ~ Normal(0, 1)
        @scan begin
            a[1] = 0.1
            b[1] = -0.2
            for t in 2:T
                e ~ Normal(0, sqrt(r))
                a[t] = r * b[t - 1] + e
                b[t] = 0.3 * a[t - 1] + a[t]
            end
        end
        y .~ Normal.(a, 1.0)
    end
    plan = bind_data(lower_rkppl(program, Tuple(keys(data)); conditioned = (:y,)), data)
    built = build_kernel(plan)
    states = ReactiveKernelsPPL._prepare_wants(built, plan, (:a, :b))
    # These coordinates define the trajectories, while sqrt(r) is outside
    # its density domain. A state-only query must not evaluate that density.
    a, b = Base.invokelatest(states, [-1.0, 0.3, 0.4])
    @test a ≈ [0.1, 0.5, -0.13]
    @test b ≈ [-0.2, 0.53, 0.02]
    @test count(r -> r.op isa ReactiveKernels._AuthoredScanOp,
        states.plan.recipes) == 1
end
