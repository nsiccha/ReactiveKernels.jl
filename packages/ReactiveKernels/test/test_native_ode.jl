using ReactiveKernels, OrdinaryDiffEqBDF, OrdinaryDiffEqLowOrderRK, SciMLBase,
    SciMLSensitivity, Enzyme, Test

# Each named entry with its standard Julia algorithm and owning extension. The
# shared adapter must behave identically through every entry.
const _ODE_ENTRIES = (
    (rk_ode_bdf_tol, FBDF(), :ReactiveKernelsBDFExt),
    (rk_ode_rk45_tol, DP5(), :ReactiveKernelsLowOrderRKExt))

_ode_decay(t, u, k) = -k .* u
_ode_time_rhs(t, u, k) = (-k * t) .* u
_ode_bad_rhs(t, u) = [u[1], u[1]]
# This is t + c, and 0/0 at t = c only.
_ode_gap(t, u, c) = [(t^2 - c^2) / (t - c)]
_ode_scaled_gap(t, u, k, c) = [k * (t^2 - c^2) / (t - c)]
_ode_two_gaps(t, u, k, c) = [k * ((t^2 - c[1]^2) / (t - c[1]) +
    (t^2 - c[2]^2) / (t - c[2]))]
# Finite at c. Differentiating cbrt at zero can still produce 0/0.
_ode_scaled_cbrt(t, u, k, c) = [cbrt(k * (t - c)^3)]
# The tests compare the value of a plain call and of a gradient call to the last bit.
# `sum` may add in another order under Enzyme, so this adds the states one by one.
_ode_total(states) = foldl(+, states)
function _ode_saved_loss(solve::S, f::F, u, p, ts, c) where {S,F}
    _ode_total(solve(f, u, p[1], ts, 1e-9, 1e-9, 100000, p[2], c))
end
_ode_second_loss(solve::S, f::F, u, p, ts, c) where {S,F} =
    sum(solve(f, u, p[1], ts, 1e-9, 1e-9, 100000, p[2], c)[:, 2])
function _ode_saved_loss_gradient!(solve::S, f::F, u, p, ts, c, du = zero(u), dp = zero(p),
        dt = zero(ts)) where {S,F}
    Enzyme.autodiff(Enzyme.ReverseWithPrimal, _ode_saved_loss, Enzyme.Active,
        Enzyme.Const(solve), Enzyme.Const(f), Enzyme.Duplicated(u, du),
        Enzyme.Duplicated(p, dp), Enzyme.Duplicated(ts, dt), Enzyme.Const(c))[2]
end
# Value and slopes in one call, or `NaN` where the solve throws.
function _ode_saved_gradient(solve::S, f::F, u, p, ts, c) where {S,F}
    du, dp, dt = zero(u), zero(p), zero(ts)
    value = try
        _ode_saved_loss_gradient!(solve, f, u, p, ts, c, du, dp, dt)
    catch err
        err isa ReactiveKernels.ODESolveFailure || rethrow()
        foreach(d -> fill!(d, NaN), (du, dp, dt))
        NaN
    end
    (; value, du, dp, dt)
end
# Not finite at t = 0.73 in the first state only, in the way `kind` names. The
# second state is an ordinary decay.
function _ode_beside(t, u, k, ::Val{kind}) where {kind}
    d = t - 0.73
    g = kind === :fast ? sin(1e3 * t) : kind === :pulse ? exp(-(d / 1e-4)^2) :
        kind === :jump ? sign(d) / 2 : kind === :bend ? sqrt(abs(d)) :
        kind === :log ? log(abs(d)) : 1 / sqrt(abs(d))
    [k * g * (d / d), -k * u[2]]
end
# Finite everywhere, with a jump at t = c or a pulse there that DP5 steps over.
# The start state decays, so its slope and the start time's are not constants.
_ode_jump(t, u, k, c) = [(t < c ? k : k / 4) - 1.3 * u[1]]
_ode_pulse(t, u, k, c) = [k * exp(-((t - c) / 1e-3)^2) - 1.3 * u[1]]
# The value at the start, 0.1, or at the last output, 1.9, is not the one next to it,
# also not at the end of a bend.
_ode_odd(t, u, k, start::Bool) =
    [k * (t == (start ? 0.1 : 1.9) ? 1.0 : 0.25) - 1.3 * u[1]]
_ode_odd_bend(t, u, k, start::Bool) = (d = start ? t - 0.1 : 1.9 - t;
    [k * (d > 0 ? sqrt(d) : 5.0) - 1.3 * u[1]])
# The same at t = 1.37, between the start and the last output, or from there on.
function _ode_odd_inside(t, u, k, ::Val{kind}) where {kind}
    d = t - 1.37
    g = kind === :level ? (d == 0 ? 1.0 : 0.25) : kind === :bend ? (d == 0 ? 5.0 : sqrt(abs(d))) :
        kind === :right_bend ? sqrt(abs(d)) : kind === :before ? (d <= 0 ? 1.0 : 0.25) :
        kind === :after ? (d < 0 ? 1.0 : 0.25) : kind === :between ? sign(d) :
        d == 0 ? (kind === :filled ? 1.0 : 2.0) : (1 - exp(-d)) / d
    [k * g - 1.3 * u[1]]
end
# 0/0 at the start or at the last output, with the right number filled in.
function _ode_filled(t, u, k, start::Bool)
    d = start ? t - 0.1 : 1.9 - t
    [k * (d == 0 ? 1.0 : (1 - exp(-d)) / d) - 1.3 * u[1]]
end
# No number is the slope at that end: the right-hand side goes to infinity.
_ode_infinite(t, u, k, start::Bool) = (d = start ? t - 0.1 : 1.9 - t;
    [k * (d > 0 ? 1 / sqrt(d) : 0.0) - 1.3 * u[1]])
# Uptake into an empty compartment whose elimination is saturated almost at once. With
# `wave` the uptake also changes smoothly with the time.
function _ode_saturating(t, u, k, (half, wave))
    uptake = 1.5 * u[1] * (1 + wave * sin(50 * t))
    [-uptake, uptake - k * u[2] / (half + u[2])]
end
# The same with an elimination of order zero, which starts with the first amount.
_ode_switching(t, u, k, c) =
    (uptake = 1.5 * u[1]; [-uptake, uptake - (u[2] > 0 ? k : 0.0)])
# The start state moves with the start time.
function _ode_moving_loss(solve::S, p, ts) where {S}
    sum(solve(_ode_time_rhs, [sin(3 * p[1]) + 1], p[1], ts, 1e-9, 1e-9, 10000, p[2]))
end
# `y = t` passes through the bad point t = 0. Next to it the right-hand side is
# 1.5 at the state y = 0, and 1 on the path. (`t / t` keeps the point bad when
# rounding leaves the state beside zero.)
_ode_path(t, u, k, c) = [k * (t / t + (u[1] - t)^2 / (t^2 + (u[1] - t)^2))]
# Any slope fits at t = 0; the path has the slope it came with.
_ode_ray(t, u, k, c) = [k * u[1] / t]
# The solution from y = t stays there. Its slope is 1 at the start and beyond, so the
# first step can go straight to an output.
_ode_centre(t, u, k, c) = [t == 0 ? 1.0 : 1 + k * (1 - u[1] / t)]
# No value before t = 0 and after t = 2.
_ode_within(t, u, k, c) = [k * (sqrt(t) + sqrt(2 - t)) - 1.3 * u[1]]
_ode_infusion(t, u, k, c) = [t < c ? k : 0.0]
# No value for a negative amount.
function _ode_dose(t, u, k, c)
    u[1] < 0 && throw(DomainError(u[1], "a negative amount"))
    [(t >= c ? k : 0.0) - u[1]]
end
# Blows up at t = 1 / (k * y0): no method integrates past it.
_ode_blowup(t, u, k) = k .* u .^ 2
_ode_blowup_loss(solve, p, ts) = sum(solve(_ode_blowup, [1.0], 0.0, ts,
    1e-8, 1e-8, 10^6, p[1]))
_ode_oscillator(t, u, w) = [u[2], -w^2 * u[1]]
function _ode_nested_rhs(t, u, gain, cfg)
    dy = similar(u)
    for i in eachindex(u)
        dy[i] = -gain * cfg.rates[cfg.order[i]] * u[i]
    end
    dy
end
_ode_loss(solve, u, p, ts) = sum(solve(_ode_decay, u, p[1], ts,
    1e-9, 1e-9, 10000, p[2]))
_ode_time_loss(solve, u, p, ts) = sum(solve(_ode_time_rhs, u, p[1], ts,
    1e-9, 1e-9, 10000, p[2]))
# Two-compartment amounts with gamma-shaped (shape 3) input pulses at dose times.
function _ode_two_compartment(t, y, lp, dose_times, amounts)
    cl, v1, q, v2, ktr = exp(lp[1]), exp(lp[2]), exp(lp[3]), exp(lp[4]), exp(lp[5])
    input = zero(t * ktr)
    for j in eachindex(dose_times)
        s = t - dose_times[j]
        if s > 0
            input += amounts[j] * ktr^3 * s^2 * exp(-ktr * s) / 2
        end
    end
    k10, k12, k21 = cl / v1, q / v1, q / v2
    [input - (k10 + k12) * y[1] + k21 * y[2], k12 * y[1] - k21 * y[2]]
end
_ode_two_compartment_loss(solve, lp, rt, at) = sum(log.(solve(_ode_two_compartment,
    [0.0, 0.0], 0.0, [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.5, 13.0, 14.0, 16.0, 20.0, 24.0],
    rt, at, 10000, lp, [0.0, 12.0], [100.0, 50.0])[:, 1]))
function _ode_nested_loss(solve, u, rates, gain)
    cfg = (rates = rates, order = [2, 1])
    out = solve(_ode_nested_rhs, u, 0.0, [0.2, 1.4],
        1e-9, 1e-9, 10000, gain, cfg)
    out[1, 1] + 2out[1, 2] + 3out[2, 1] + 4out[2, 2]
end
# RHS functions reading active values they capture instead of receiving them
# in `args`: a closure, a closure over a named tuple, a nested closure and an
# integer table, a parametric callable struct, a ragged array of arrays, a
# reassigned (boxed) variable, and a struct whose fixed `Float64` field cannot
# hold a dual number.
function _ode_captured_loss(solve, p, ts)
    rhs = (t, u) -> -p[1] .* u
    sum(solve(rhs, [1.0], 0.0, ts, 1e-9, 1e-9, 10000))
end
function _ode_captured_mixed_loss(solve, q, ts)
    theta = (scale = q[1], rates = [q[2], q[3]])
    order = [2, 1]
    rate(j) = theta.scale * theta.rates[order[j]]
    rhs = (t, u, gain) -> [-gain * rate(2) * u[1], -gain * rate(1) * t * u[2]]
    out = solve(rhs, [1.0, 2.0], 0.0, ts, 1e-9, 1e-9, 10000, q[4])
    sum(out[:, 1]) + 2 * sum(out[:, 2])
end
struct _ODECapturedRate{T}
    k::T
end
(r::_ODECapturedRate)(t, u, gain) = -(gain * r.k[1]) .* u
_ode_captured_struct_loss(solve, p, ts) =
    sum(solve(_ODECapturedRate(p), [1.0], 0.0, ts, 1e-9, 1e-9, 10000, 2.0))
function _ode_captured_ragged_loss(solve, p, ts)
    blocks = [p[1:2], p[3:3]]
    rhs = (t, u) -> [-sum(blocks[1]) * u[1], -blocks[2][1] * u[2]]
    out = solve(rhs, [1.0, 2.0], 0.0, ts, 1e-9, 1e-9, 10000)
    sum(out[:, 1]) + sum(out[:, 2])
end
function _ode_captured_boxed_loss(solve, p, ts)
    k = p[1]
    rhs = (t, u) -> -k .* u
    k = 2k
    sum(solve(rhs, [1.0], 0.0, ts, 1e-9, 1e-9, 10000))
end
struct _ODEFixedRate
    k::Float64
end
function _ode_captured_fixed_loss(solve, p, ts)
    rate = _ODEFixedRate(p[1])
    rhs = (t, u) -> -rate.k .* u
    sum(solve(rhs, [1.0], 0.0, ts, 1e-9, 1e-9, 10000))
end

# A resolved step-size controller's settings: its own fields and those of its
# resolved common options, except the solve's list of discontinuity problems.
_ode_settings(x) = Tuple(getfield(x, k) for k in fieldnames(typeof(x))
    if k !== :basic && k !== :disco_probs)
_ode_settings_of(controller) = (_ode_settings(controller), _ode_settings(controller.basic))

# Method instances that concretely typed calls to `names` invoke in the typed
# IR of `f(types...)`, and how many of those calls dispatch dynamically instead.
_ode_target(target::Core.MethodInstance) = target
_ode_target(target) = _ode_target(target.def)
function _ode_calls(f, types, names...)
    code = first(only(code_typed(f, types))).code
    invoked = [_ode_target(stmt.args[1]).specTypes for stmt in code
        if Meta.isexpr(stmt, :invoke) && _ode_target(stmt.args[1]).def.name in names]
    dynamic = count(stmt -> Meta.isexpr(stmt, :call) &&
        stmt.args[1] isa GlobalRef && stmt.args[1].name in names, code)
    invoked, dynamic
end

# The product that moves an output with its own time. A state without a slope has the rate
# `NaN`, which must reach the slope of the time only if the loss reads that state.
_ode_moved_output(times::T, d, rate, w) where {T} = w[1] * (1.0 + times(d[1], rate[1]))
@testset "a rate times zero, weight $w" for w in (0.0, 1.0, -2.0, 5e-324)
    times = ReactiveKernels._rate_times
    function slopes(times, d, rate)
        dd, dr = [0.0], [0.0]
        value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, _ode_moved_output, Enzyme.Active,
            Enzyme.Const(times), Enzyme.Duplicated([d], dd), Enzyme.Duplicated([rate], dr),
            Enzyme.Const([w]))[2]
        (value, dd[1], dr[1])
    end
    @test isequal(slopes(times, 0.0, NaN), (w, w == 0 ? 0.0 : NaN, 0.0))
    for d in (0.0, 0.3)
        @test all(slopes(times, d, 0.5) .≈ slopes(*, d, 0.5))
    end
    along(d, rate, dd, dr) = Enzyme.autodiff(Enzyme.Forward, times,
        Enzyme.Duplicated(d, dd), Enzyme.Duplicated(rate, dr))[1]
    @test isequal(along(0.0, NaN, w, 0.0), w == 0 ? 0.0 : NaN)
    @test along(0.3, 0.5, w, 1.0) ≈ 0.5 * w + 0.3
end

@testset "native standard Julia ODE bridge: $(nameof(solve)) ($(nameof(typeof(alg))))" for
        (solve, alg, extension) in _ODE_ENTRIES
    @test Base.get_extension(ReactiveKernels, extension) !== nothing
    @test Base.get_extension(ReactiveKernels, :ReactiveKernelsSciMLODEExt) !== nothing
    @testset "original call shape and independent values" begin
        for n in (1, 2, 20)
            u, ts, k = [1.4, -0.3], collect(range(0.2, 1.6; length = n + 1))[2:end], 0.7
            before = (copy(u), copy(ts))
            out = solve(_ode_decay, u, 0.1, ts, 1e-9, 1e-9, 10000, k)
            @test size(out) == (n, 2)
            @test out ≈ [v * exp(-k * (t - 0.1)) for t in ts, v in u] rtol=2e-7
            @test (u, ts) == before
            @test solve(_ode_decay, u, 0.1, ts, 1e-9, 1e-9, 10000, k) == out
            out[1, 1] = 999.0
            @test (u, ts) == before
        end
        rates, order, u, ts = [0.3, 1.2], [2, 1], [1.4, 0.5], [0.2, 1.4]
        before = (copy(rates), copy(order), copy(u), copy(ts))
        out = solve(_ode_nested_rhs, u, 0.0, ts, 1e-9, 1e-9, 10000,
            0.8, (rates = rates, order = order))
        @test out ≈ [u[j] * exp(-0.8 * rates[order[j]] * t) for t in ts, j in 1:2] rtol=2e-7
        @test (rates, order, u, ts) == before
        # A nonstiff oscillation over several periods.
        w, ts = 3.0, collect(range(0.5, 10.0; length = 12))
        out = solve(_ode_oscillator, [1.0, 0.0], 0.0, ts, 1e-10, 1e-10, 100000, w)
        @test out[:, 1] ≈ cos.(w .* ts) atol=2e-7
        @test out[:, 2] ≈ -w .* sin.(w .* ts) atol=6e-7
        if alg isa FBDF
            stiff_times = [0.01, 0.1, 0.4]
            stiff = solve(_ode_nested_rhs, [1.0, 1.0], 0.0, stiff_times,
                1e-9, 1e-11, 10000, 1.0, (rates = [0.7, 1000.0], order = [1, 2]))
            @test stiff[:, 1] ≈ exp.(-0.7 .* stiff_times) rtol=2e-7
            @test stiff[:, 2] ≈ exp.(-1000.0 .* stiff_times) atol=3e-10
        end
    end
    @testset "the right-hand side is not finite at output $k" for k in 1:4
        ts = [0.5, 1.0, 1.5, 2.0]
        out = solve(_ode_gap, [0.0], 0.0, ts, 1e-9, 1e-9, 10000, ts[k])
        @test out[:, 1] ≈ ts .^ 2 ./ 2 .+ ts[k] .* ts rtol=2e-7
    end
    @testset "saved states under Reverse, $f at $c, start=$start" for (f, c, start) in
            ((_ode_scaled_gap, 1.1, false), (_ode_scaled_gap, 1.0, false),
             (_ode_scaled_cbrt, 1.0, false),
             (_ode_two_gaps, (0.5, 1.0), false), (_ode_two_gaps, (0.5, 1.5), false),
             (_ode_scaled_gap, 2.0, false), (_ode_two_gaps, (1.0, 2.0), false),
             (_ode_scaled_gap, 1.0, true))
        # With the first time at nextfloat(0.0), it rounds to the start on
        # the solver's scale. The solver saves the start only once.
        u, p = [0.0], [0.0, 0.7]
        ts = [start ? nextfloat(0.0) : 0.5, 1.0, 1.5, 2.0]
        before = (copy(u), copy(p), copy(ts))
        t0, k = p
        # The continuous extension in each case is scale * (a*t + b).
        root = f === _ode_scaled_cbrt
        a, b = f === _ode_two_gaps ? (2, sum(c)) : (1, root ? -c : c)
        scale = root ? cbrt(k) : k
        integral = sum(t -> a * (t^2 - t0^2) / 2 + b * (t - t0), ts)
        expected = scale * integral
        dk = root ? expected / (3k) : integral
        dt0 = -length(ts) * scale * (a * t0 + b)
        times = scale .* (a .* ts .+ b)
        plain = _ode_saved_loss(solve, f, u, p, ts, c)
        du, dp, dt = zero(u), zero(p), zero(ts)
        _, value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, _ode_saved_loss, Enzyme.Active,
            Enzyme.Const(solve), Enzyme.Const(f), Enzyme.Duplicated(u, du),
            Enzyme.Duplicated(p, dp), Enzyme.Duplicated(ts, dt), Enzyme.Const(c))
        @test plain ≈ expected rtol=2e-6
        @test value == plain
        @test du[1] ≈ length(ts) rtol=2e-6
        @test dp[1] ≈ dt0 rtol=3e-6
        @test dp[2] ≈ dk rtol=3e-6
        for i in eachindex(ts)
            @test dt[i] ≈ times[i] rtol=3e-6 atol=1e-8
        end
        @test (u, p, ts) == before
    end
    @testset "a rate beside a bad output, verified" begin
        u, p, ts = [0.0, 1.3], [0.0, 0.7], [0.31, 0.73, 1.37, 1.9]
        k = p[2]
        decay = 1.3 .* exp.(-k .* ts)
        got = _ode_saved_gradient(solve, _ode_beside, u, p, ts, Val(:fast))
        @test got.value == _ode_saved_loss(solve, _ode_beside, u, p, ts, Val(:fast))
        @test got.dt ≈ k .* sin.(1e3 .* ts) .- k .* decay atol=2e-5
        @test got.dp[1] ≈ k * sum(decay) atol=2e-5
    end
    # An output without a slope has the slope `NaN`. The value and every other slope
    # are right.
    @testset "one bad output, $kind" for (kind, limit) in
            ((:pulse, 1.0), (:jump, NaN), (:bend, 0.0), (:log, NaN), (:root, NaN))
        u, p, ts = [0.0, 1.3], [0.0, 0.7], [0.31, 0.73, 1.37, 1.9]
        k = p[2]
        g(t) = _ode_beside(t, u, 1.0, Val(kind))[1]
        decay = 1.3 .* exp.(-k .* ts)
        right = k .* [g(ts[1]), limit, g(ts[3]), g(ts[4])] .- k .* decay
        got = _ode_saved_gradient(solve, _ode_beside, u, p, ts, Val(kind))
        plain = _ode_saved_loss(solve, _ode_beside, u, p, ts, Val(kind))
        @test isfinite(plain)
        @test got.value == plain
        @test isnan(got.dt[2]) == isnan(limit)
        for i in eachindex(ts)
            i == 2 && isnan(limit) && continue
            @test got.dt[i] ≈ right[i] atol=2e-5
        end
        @test got.dp[1] ≈ k * (sum(decay) - length(ts) * g(p[1])) atol=2e-5
        @test got.du ≈ [length(ts), sum(decay) / 1.3] rtol=3e-6
    end
    # At the last output the solution ends before a jump, so the limit from there counts.
    @testset "a last output without a value, $kind" for (kind, limit) in
            ((:fast, sin(730.0)), (:jump, -0.5), (:bend, 0.0), (:log, NaN), (:root, NaN))
        u, p, ts = [0.0, 1.3], [0.0, 0.7], [0.31, 0.5, 0.73]
        k = p[2]
        g(t) = _ode_beside(t, u, 1.0, Val(kind))[1]
        decay = 1.3 .* exp.(-k .* ts)
        right = k .* [g(ts[1]), g(ts[2]), limit] .- k .* decay
        got = _ode_saved_gradient(solve, _ode_beside, u, p, ts, Val(kind))
        loss(k) = _ode_saved_loss(solve, _ode_beside, u, [p[1], k], ts, Val(kind))
        @test isfinite(got.value)
        @test got.value == loss(k)
        @test isnan(got.dt[3]) == isnan(limit)
        for i in 1:(isnan(limit) ? 2 : 3)
            @test got.dt[i] ≈ right[i] atol=2e-5
        end
        @test got.dp[1] ≈ k * (sum(decay) - length(ts) * g(p[1])) atol=2e-5
        # The first state is linear in `k`.
        @test got.dp[2] ≈ (loss(k) - sum(decay)) / k - sum(ts .* decay) rtol=1e-5
        @test got.du ≈ [length(ts), sum(decay) / 1.3] rtol=3e-6
    end
    # The first state has no slope at 0.73, but the loss reads only the second one. A
    # loss that reads both gets `NaN`, so the outputs do meet that time.
    @testset "a state without a slope that the loss does not use, last=$last" for
            last in (false, true)
        u, p, ts = [0.0, 1.3], [0.0, 0.7], last ? [0.31, 0.73] : [0.31, 0.73, 1.9]
        dt = zero(ts)
        @test isnan(_ode_saved_gradient(solve, _ode_beside, u, p, ts, Val(:log)).dt[2])
        Enzyme.autodiff(Enzyme.Reverse, _ode_second_loss, Enzyme.Active, Enzyme.Const(solve),
            Enzyme.Const(_ode_beside), Enzyme.Duplicated(u, zero(u)),
            Enzyme.Duplicated(p, zero(p)), Enzyme.Duplicated(ts, dt), Enzyme.Const(Val(:log)))
        @test dt ≈ -0.7 * 1.3 .* exp.(-0.7 .* ts) rtol=1e-5
    end
    # A large state must not make a jump look smooth or hide a bend.
    @testset "a rate is checked against its own size, $kind from $y0" for (kind, y0, rate) in
            ((:jump, 1e6, NaN), (:bend, 100.0, 0.0))
        ts, ext = [0.31, 0.73, 1.37, 1.9], Base.get_extension(ReactiveKernels, :ReactiveKernelsSciMLODEExt)
        times = ts ./ 1.9
        rhs!(du, u, p, s) = (du .= 1.9 .* _ode_beside(1.9 * s, u, 0.7, Val(kind)); nothing)
        prob = ODEProblem{true,SciMLBase.FullSpecialize}(rhs!, [y0, 1.3], (0.0, 1.0), Float64[])
        sol = SciMLBase.solve(prob, ext.OutputBudget{true}(alg, times, ts, 10000, 0.0, 1.9);
            saveat = times, save_everystep = false, reltol = 1e-6, abstol = 1e-6)
        @test isapprox(sol.interp.du[2][1], rate; atol = 2e-5, nans = true)
        @test sol.interp.du[2][2] ≈ -0.7 * 1.3 * exp(-0.7 * 0.73) rtol=1e-4
    end
    @testset "slopes in every time, $f at $c" for f in (_ode_jump, _ode_pulse), c in (0.73, 1.0)
        u, p, ts, a = [0.9], [0.1, 0.7], [0.31, 0.73, 1.37, 1.9], 1.3
        got = _ode_saved_gradient(solve, f, u, p, ts, c)
        states = solve(f, u, p[1], ts, 1e-9, 1e-9, 10000, p[2], c)
        shrink = sum(exp.(-a .* (ts .- p[1])))
        @test got.value == _ode_total(states)
        @test got.du[1] ≈ shrink rtol=3e-6
        @test got.dp[1] ≈ -shrink * f(p[1], u, p[2], c)[1] rtol=3e-6
        for i in eachindex(ts)
            @test got.dt[i] ≈ f(ts[i], states[i, :], p[2], c)[1] rtol=3e-6 atol=1e-8
        end
    end
    @testset "the value at one end only, $f, start=$start" for f in (_ode_odd, _ode_odd_bend,
            _ode_filled), start in (true, false)
        u, p, ts, a = [0.9], [0.1, 0.7], [0.31, 1.37, 1.9], 1.3
        got = _ode_saved_gradient(solve, f, u, p, ts, start)
        states = solve(f, u, p[1], ts, 1e-9, 1e-9, 100000, p[2], start)
        # The right-hand side next to a time, seen from inside the solve.
        limit = f === _ode_odd ? 0.25 * p[2] : 0.0
        inside(t, y) = f !== _ode_filled && t == (start ? 0.1 : 1.9) ? limit - a * y :
            f(t, [y], p[2], start)[1]
        shrink = sum(exp.(-a .* (ts .- p[1])))
        @test got.value == _ode_total(states)
        @test got.dp[1] ≈ -shrink * inside(p[1], u[1]) rtol=3e-6
        for i in eachindex(ts)
            @test got.dt[i] ≈ inside(ts[i], states[i, 1]) rtol=3e-6 atol=2e-8
        end
    end
    @testset "the value at one output between start and end, $kind" for (kind, next) in
            ((:level, 0.25), (:bend, 0.0), (:wrong, 1.0), (:right_bend, 0.0), (:filled, 1.0),
             (:before, 1.0), (:after, 0.25), (:between, 0.0))
        u, p, ts, a = [0.9], [0.1, 0.7], [0.31, 1.37, 1.9], 1.3
        got = _ode_saved_gradient(solve, _ode_odd_inside, u, p, ts, Val(kind))
        states = solve(_ode_odd_inside, u, p[1], ts, 1e-9, 1e-9, 100000, p[2], Val(kind))
        rate(t, y) = t == 1.37 ? next * p[2] - a * y : _ode_odd_inside(t, [y], p[2], Val(kind))[1]
        shrink = sum(exp.(-a .* (ts .- p[1])))
        @test got.value == _ode_total(states)
        @test got.dp[1] ≈ -shrink * rate(p[1], u[1]) rtol=3e-6
        for i in eachindex(ts)
            @test got.dt[i] ≈ rate(ts[i], states[i, 1]) rtol=3e-6 atol=2e-8
        end
    end
    # Here a step ends at the output, so the solver's polynomial has the wrong slope too.
    @testset "the value at one output that the solver reads" begin
        ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsSciMLODEExt)
        rhs!(du, u, p, s) = (du[1] = s == 0.5 ? 5.0 : 0.25; nothing)
        prob = ODEProblem{true,SciMLBase.FullSpecialize}(rhs!, [1e5], (0.0, 1.0), Float64[])
        times, dt = alg isa DP5 ? ([0.5, 1.0], 0.5) : (collect(0.01:0.01:1), 0.01)
        sol = SciMLBase.solve(prob, ext.OutputBudget{true}(alg, times, times, 10000, 0.0, 1.0);
            saveat = times, save_everystep = false, reltol = 1e-6, abstol = 1e-6, dt)
        @test 0.5 in times
        @test all(rate -> isapprox(rate[1], 0.25; atol = 2e-5), sol.interp.du)
    end
    @testset "a right value in a pulse of the width $width stays" for width in (1e-6, 5e-7, 1e-7)
        ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsSciMLODEExt)
        rhs!(du, u, p, s) = (du[1] = exp(-((s - 0.5) / width)^2); nothing)
        prob = ODEProblem{true,SciMLBase.FullSpecialize}(rhs!, [0.0], (0.0, 1.0), Float64[])
        times = [0.5, 1.0]
        sol = SciMLBase.solve(prob, ext.OutputBudget{true}(alg, times, times, 10000, 0.0, 1.0);
            saveat = times, save_everystep = false, reltol = 1e-9, abstol = 1e-9)
        @test sol.interp.du[1][1] == 1
    end
    # Only the state without a value takes its slope from beside the output.
    @testset "a stiff state beside one without a value" begin
        ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsSciMLODEExt)
        c, stiff = 0.37, alg isa DP5 ? 1e2 : 1e7
        rhs!(du, u, p, s) = (du[1] = (s^2 - c^2) / (s - c); du[2] = -stiff * (u[2] - cos(s)); nothing)
        prob = ODEProblem{true,SciMLBase.FullSpecialize}(rhs!, [0.0, 1.0], (0.0, 1.0), Float64[])
        times = [0.31, c, 1.0]
        sol = SciMLBase.solve(prob, ext.OutputBudget{true}(alg, times, times, 10000, 0.0, 1.0);
            saveat = times, save_everystep = false, reltol = 1e-9, abstol = 1e-9)
        @test first.(sol.interp.du) ≈ times .+ c rtol=1e-6
        @test last.(sol.interp.du) == -stiff .* (last.(sol.interp.u) .- cos.(times))
    end
    @testset "no value outside the solve" begin
        u, p, ts, a = [0.9], [0.0, 0.7], [1e-9, 0.5, 2 - 1e-9, 2.0], 1.3
        got = _ode_saved_gradient(solve, _ode_within, u, p, ts, nothing)
        states = solve(_ode_within, u, p[1], ts, 1e-9, 1e-9, 100000, p[2], nothing)
        rate(t, y) = _ode_within(t, [y], p[2], nothing)[1]
        @test got.value == _ode_total(states)
        @test got.dp[1] ≈ -sum(exp.(-a .* ts)) * rate(0.0, u[1]) rtol=3e-6
        for i in eachindex(ts)
            @test got.dt[i] ≈ rate(ts[i], states[i, 1]) rtol=3e-6 atol=2e-8
        end
    end
    # The step to the dose is so short that the state moved to just before it would be negative.
    alg isa FBDF && @testset "a dose into an empty compartment at an output" begin
        u, p, ts = [0.0], [0.0, 10.0], [1.0, 2.0]
        got = _ode_saved_gradient(solve, _ode_dose, u, p, ts, 1.0)
        states = solve(_ode_dose, u, p[1], ts, 1e-9, 1e-9, 100000, p[2], 1.0)
        @test got.value == _ode_total(states)
        @test got.dt ≈ 10 .- states[:, 1] rtol=1e-6
    end
    @testset "no slope at the start" begin
        u, p, ts = [0.9], [0.1, 0.7], [0.31, 1.37, 1.9]
        @test isfinite(_ode_saved_loss(solve, _ode_infinite, u, p, ts, true))
        failure = try
            _ode_saved_loss_gradient!(solve, _ode_infinite, u, p, ts, true)
        catch err
            err
        end
        @test failure isa ReactiveKernels.ODESolveFailure
    end
    @testset "no slope at the last output, all others right" begin
        u, p, ts, a = [0.9], [0.1, 0.7], [0.31, 1.37, 1.9], 1.3
        loss(k) = _ode_saved_loss(solve, _ode_infinite, u, [p[1], k], ts, false)
        got = _ode_saved_gradient(solve, _ode_infinite, u, p, ts, false)
        states = solve(_ode_infinite, u, p[1], ts, 1e-9, 1e-9, 100000, p[2], false)
        rate(t, y) = _ode_infinite(t, [y], p[2], false)[1]
        shrink = sum(exp.(-a .* (ts .- p[1])))
        @test got.value == loss(p[2])
        @test got.du[1] ≈ shrink rtol=1e-6
        @test got.dp[1] ≈ -shrink * rate(p[1], u[1]) rtol=1e-6
        # The solution is linear in `k`.
        @test got.dp[2] ≈ (loss(p[2]) - loss(0.0)) / p[2] rtol=1e-5
        for i in 1:2
            @test got.dt[i] ≈ rate(ts[i], states[i, 1]) rtol=1e-6
        end
        @test isnan(got.dt[3])
    end
    @testset "a slope at the start is checked along the state" begin
        # `v' = -2v / t - k` from the centre of a ball: v = 0 and v' = -k / 3 there. At
        # the fixed state v = 0 the right-hand side would be -k next to the start.
        ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsSciMLODEExt)
        rhs!(dv, v, p, t) = (dv[1] = -2 * v[1] / t - p[1]; nothing)
        prob = SciMLBase.ODEProblem(rhs!, [0.0], (0.0, 1.0), [0.7])
        check(slope) = ext._end_rate!(slope, prob, prob.u0, prob.p, 0.0, 1, 1e-9, 1e-9)
        slope = [-0.7 / 3]
        @test check(slope) && slope == [-0.7 / 3]
        @test !check([1.0])
    end
    @testset "a state that is zero at the last output and that another one reads" begin
        ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsSciMLODEExt)
        for (g, right) in ((log, NaN), (v -> 1 / v, NaN), (v -> 1 / sqrt(v), NaN), (v -> v / v, 1.0))
            rhs!(du, u, p, t) = (du[1] = -1.0; du[2] = g(u[1]); nothing)
            prob = SciMLBase.ODEProblem(rhs!, [1.0, 0.0], (0.0, 1.0), Float64[])
            u, slope = [0.0, 0.9], zeros(2)
            prob.f(slope, u, prob.p, 1.0)
            @test ext._end_rate!(slope, prob, u, prob.p, 1.0, -1, 1e-9, 1e-9) == !isnan(right)
            @test slope[1] == -1.0
            @test isequal(slope[2], right)
        end
    end
    @testset "a start that saturates at once, $k and $c" for (k, c, ts) in
            ((15.0, (1e-6, 0.0), [0.5, 1.0, 2.0]), (15.0, (1e-6, 0.5), [0.5, 1.0, 2.0]),
                (150.0, (3.6e-5, 0.0), [1.0, 6.0, 24.0]))
        # The last case is too stiff for DP5 once the compartment is empty again.
        k == 150.0 && !(alg isa FBDF) && continue
        got = _ode_saved_gradient(solve, _ode_saturating, [100.0, 0.0], [0.0, k], ts, c)
        @test isfinite(got.value)
        # Without the wave the right-hand side does not contain the time.
        iszero(last(c)) && @test got.dp[1] + sum(got.dt) ≈ 0 atol=1e-4
        # Saturated, the elimination takes k from the sum of both states. The start is
        # saturated within 1e-7, which moves the slope there by a few 1e-6 at most.
        if k == 15.0
            @test got.dt ≈ fill(-k, 3) rtol=1e-5
            @test got.dp[1] ≈ 3k rtol=1e-5
        end
    end
    @testset "a start where the right-hand side switches" begin
        got = _ode_saved_gradient(solve, _ode_switching, [100.0, 0.0], [0.0, 15.0],
            [0.5, 1.0, 2.0], nothing)
        @test isfinite(got.value)
        # The elimination takes 15 from the sum of both states, from the start on.
        @test got.dt ≈ fill(-15.0, 3) rtol=1e-6
        @test got.dp[1] ≈ 45 rtol=1e-6
    end
    @testset "a start state that moves with the start time" begin
        p, ts = [0.15, 0.7], [0.4, 1.6]
        dp, dt = zero(p), zero(ts)
        Enzyme.autodiff(Enzyme.Reverse, _ode_moving_loss, Enzyme.Active, Enzyme.Const(solve),
            Enzyme.Duplicated(p, dp), Enzyme.Duplicated(ts, dt))
        shrink = sum(exp.(-p[2] .* (ts .^ 2 .- p[1]^2) ./ 2))
        y0 = sin(3 * p[1]) + 1
        @test dp[1] ≈ shrink * (3 * cos(3 * p[1]) + p[2] * p[1] * y0) rtol=3e-6
    end
    # At the fixed state of the output, both sides would agree on 1.5 and on 0.
    @testset "a slope that only the path decides, $f" for (f, y0, slope) in
            ((_ode_path, -1.0, 1.0), (_ode_ray, -0.8, 0.8))
        ts = [-0.5, 0.0, 0.6, 1.0]
        ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsSciMLODEExt)
        rhs!(du, u, p, s) = (du .= 2 .* f(2s - 1, u, 1.0, nothing); nothing)
        prob = ODEProblem{true,SciMLBase.FullSpecialize}(rhs!, [y0], (0.0, 1.0), Float64[])
        times = (ts .+ 1) ./ 2
        sol = SciMLBase.solve(prob, ext.OutputBudget{true}(alg, times, ts, 10000, -1.0, 2.0);
            saveat = times, save_everystep = false, reltol = 1e-9, abstol = 1e-9)
        rate = sol.interp.du[2][1]
        @test rate ≈ slope rtol=3e-6
        # `_ode_path` has no slope in the start state: solutions beside `y = t` leave
        # the bad point 38 times as far from it on one side, and 1/38 on the other.
        # So only its rate is tested, not a gradient call. FBDF throws there. DP5
        # returns a number for the slope that does not exist: its steps lie on
        # `y = t` to rounding, and there the right-hand side has slope 0 in the state.
        f === _ode_path && continue
        got = _ode_saved_gradient(solve, f, [y0], [-1.0, 1.0], ts, nothing)
        @test got.dt[2] ≈ slope rtol=3e-6
        # Any slope fits this one beyond 0, and FBDF leaves the point with another.
        alg isa FBDF || @test got.du[1] ≈ -sum(ts) rtol=3e-6
    end
    # An implicit step from -1 that leaves the state at -1 has no error for k = 1 if it
    # ends at -0.5, and for k = 3 at -0.75. For k = 2 its Newton matrix is zero at -0.5.
    @testset "a first step that leaves the state, $k" for k in (1.0, 2.0, 3.0, 4.0)
        u, p, ts = [-1.0], [-1.0, k], [-0.5]
        got = _ode_saved_gradient(solve, _ode_centre, u, p, ts, nothing)
        @test got.value == _ode_saved_loss(solve, _ode_centre, u, p, ts, nothing)
        @test got.value ≈ -0.5 rtol=1e-6
        # Another start state leaves `y = t` as `(t0 / t)^k`.
        @test got.du[1] ≈ 2^k rtol=1e-5
        @test got.dp ≈ [-2^k, 0] rtol=1e-5
        @test got.dt[1] ≈ 1 rtol=1e-5
        # Through zero, where errors grow without limit, a solve is right or fails.
        ts = [-0.5, 0.0, 0.6, 1.0]
        out = try
            solve(_ode_centre, u, -1.0, ts, 1e-9, 1e-9, 10000, k, nothing)[:, 1]
        catch err
            err isa ReactiveKernels.ODESolveFailure || rethrow()
            ts
        end
        @test out ≈ ts atol=1e-5
    end
    # At the last output the right-hand side is zero, and FBDF's first step can go there.
    @testset "an infusion that ends before the output, from $y0" for y0 in (5.0, 0.0)
        got = _ode_saved_gradient(solve, _ode_infusion, [y0], [0.0, 0.7], [2.0], 1.0)
        @test got.value == _ode_saved_loss(solve, _ode_infusion, [y0], [0.0, 0.7], [2.0], 1.0)
        # DP5's step over the jump is off by 7.5e-7 here, and by 4e-8 at the tolerance 1e-10.
        @test got.value ≈ y0 + 0.7 rtol=1e-6
        @test got.du ≈ [1] rtol=1e-7
        @test got.dp ≈ [-0.7, 1] rtol=1e-6
        @test got.dt == [0]
    end
    @testset "an output that falls on the start" begin
        # On the solver's own scale the first time is zero.
        out = solve(_ode_decay, [1.4], 0.0, [5e-324, 5.0, 10.0], 1e-9, 1e-9, 10000, 0.7)
        @test out[1, 1] == 1.4
        @test out[2:3, 1] ≈ 1.4 .* exp.(-0.7 .* [5.0, 10.0]) rtol=2e-6
    end
    @testset "a start of $S and times of $T" for S in (Float32, Float64), T in (Float32, Float64)
        # Scaled in 32 bits, the last time of the first case lies above 1.
        t0, ts = S(0.1), T[0.3, 0.7, 1.9]
        out = solve(_ode_decay, [1.4], t0, ts, 1e-9, 1e-9, 10000, 0.7)
        @test out[:, 1] ≈ 1.4 .* exp.(-0.7 .* (Float64.(ts) .- Float64(t0))) rtol=2e-8
    end
    if alg isa DP5
        @testset "more outputs take no more calls of the right-hand side" begin
            calls = map((3, 23)) do n
                count = Ref(0)
                solve((t, u) -> (count[] += 1; [cos(t)]), [0.0], 0.0,
                    collect(range(0.1, 2.0; length = n)), 1e-9, 1e-9, 10000)
                count[]
            end
            @test calls[1] == calls[2]
        end
        # One for the slope and at most two more to check it, if the function is smooth.
        @testset "the slope of an output takes at most three calls" begin
            ext, count = Base.get_extension(ReactiveKernels, :ReactiveKernelsSciMLODEExt), Ref(0)
            rhs!(du, u, p, s) = (count[] += 1; du[1] = cos(50s) - u[1]; nothing)
            prob = ODEProblem{true,SciMLBase.FullSpecialize}(rhs!, [0.0], (0.0, 1.0), Float64[])
            calls = map((3, 23)) do n
                count[], times = 0, collect(range(0.1, 1.0; length = n))
                SciMLBase.solve(prob, ext.OutputBudget{true}(alg, times, times, 10000, 0.0, 1.0);
                    saveat = times, save_everystep = false, reltol = 1e-9, abstol = 1e-9)
                count[]
            end
            @test 20 <= calls[2] - calls[1] <= 60
        end
    end
    @testset "ordinary Reverse, including all times" begin
        for (loss, nonautonomous) in ((_ode_loss, false), (_ode_time_loss, true))
            u, p, ts = [1.3], [0.15, 0.7], [0.4, 1.6]
            before = (copy(u), copy(p), copy(ts))
            du, dp, dt = zeros(1), zeros(2), zeros(2)
            Enzyme.autodiff(Enzyme.Reverse, loss, Enzyme.Active, Enzyme.Const(solve),
                Enzyme.Duplicated(u, du), Enzyme.Duplicated(p, dp), Enzyme.Duplicated(ts, dt))
            durations = nonautonomous ? (ts .^ 2 .- p[1]^2) ./ 2 : ts .- p[1]
            values = u[1] .* exp.(-p[2] .* durations)
            @test loss(solve, u, p, ts) ≈ sum(values) rtol=2e-7
            @test du[1] ≈ sum(values) / u[1] rtol=2e-6
            @test dp[1] ≈ p[2] * (nonautonomous ? p[1] : 1) * sum(values) rtol=3e-6
            @test dp[2] ≈ sum(-durations .* values) rtol=3e-6
            @test dt ≈ -p[2] .* (nonautonomous ? ts : ones(2)) .* values rtol=3e-6
            @test (u, p, ts) == before
        end
        u, rates, gain = [1.4, 0.5], [0.3, 1.2], 0.8
        du, dr = zeros(2), zeros(2)
        dg = Enzyme.autodiff(Enzyme.Reverse, _ode_nested_loss, Enzyme.Active,
            Enzyme.Const(solve), Enzyme.Duplicated(u, du), Enzyme.Duplicated(rates, dr),
            Enzyme.Active(gain))[1][4]
        ts, weights, order = [0.2, 1.4], [1.0 2.0; 3.0 4.0], [2, 1]
        oracle_du, oracle_dr, oracle_dg = zeros(2), zeros(2), 0.0
        for i in eachindex(ts), j in eachindex(u)
            rate = rates[order[j]]
            e = exp(-gain * rate * ts[i])
            v = weights[i, j] * u[j] * e
            oracle_du[j] += weights[i, j] * e
            oracle_dr[order[j]] -= gain * ts[i] * v
            oracle_dg -= rate * ts[i] * v
        end
        @test du ≈ oracle_du rtol=3e-6
        @test dr ≈ oracle_dr rtol=3e-6
        @test dg ≈ oracle_dg rtol=3e-6
        @test u == [1.4, 0.5]
        @test rates == [0.3, 1.2]
    end
    @testset "ordinary Reverse through values the RHS captures" begin
        # The scalar decay oracle once differentiated to 0.0 (analytic
        # -0.8243611679791535): the library's sensitivity saw only `args`.
        for (k, ts) in ((0.7, [0.4, 1.6]), (1.3, [0.3, 0.9, 2.0]))
            p, dp = [k], zeros(1)
            values = exp.(-k .* ts)
            @test _ode_captured_loss(solve, p, ts) ≈ sum(values) rtol=2e-7
            Enzyme.autodiff(Enzyme.Reverse, _ode_captured_loss, Enzyme.Active,
                Enzyme.Const(solve), Enzyme.Duplicated(p, dp), Enzyme.Const(ts))
            @test dp[1] ≈ sum(-ts .* values) rtol=3e-6
            @test p == [k]
        end
        @test sum(-[0.4, 1.6] .* exp.(-0.7 .* [0.4, 1.6])) ≈ -0.8243611679791535
        # A nested closure over a named tuple and an integer table, beside an
        # active argument, on a nonautonomous component.
        for (q, ts) in (([0.9, 0.6, 1.4, 1.2], [0.3, 1.1]), ([1.3, 0.2, 0.5, 0.7], [0.5, 0.8, 1.9]))
            before = copy(q)
            dq = zeros(4)
            Enzyme.autodiff(Enzyme.Reverse, _ode_captured_mixed_loss, Enzyme.Active,
                Enzyme.Const(solve), Enzyme.Duplicated(q, dq), Enzyme.Const(ts))
            s, r1, r2, g = q
            y1 = exp.(-g * s * r1 .* ts)
            y2 = 2 .* exp.(-g * s * r2 .* ts .^ 2 ./ 2)
            @test _ode_captured_mixed_loss(solve, q, ts) ≈ sum(y1) + 2sum(y2) rtol=2e-7
            a, b = sum(-ts .* y1), 2sum(-ts .^ 2 ./ 2 .* y2)
            @test dq ≈ [g * (r1 * a + r2 * b), g * s * a, g * s * b, s * (r1 * a + r2 * b)] rtol=3e-6
            @test q == before
        end
        # A parametric callable struct as the RHS.
        p, dp, ts = [0.4], zeros(1), [0.5, 1.5]
        values = exp.(-0.8 .* ts)
        @test _ode_captured_struct_loss(solve, p, ts) ≈ sum(values) rtol=2e-7
        Enzyme.autodiff(Enzyme.Reverse, _ode_captured_struct_loss, Enzyme.Active,
            Enzyme.Const(solve), Enzyme.Duplicated(p, dp), Enzyme.Const(ts))
        @test dp[1] ≈ sum(-2 .* ts .* values) rtol=3e-6
        @test p == [0.4]
        # A ragged array of arrays, each element packed and rebuilt in turn.
        p, dp = [0.3, 0.5, 1.1], zeros(3)
        y1, y2 = exp.(-0.8 .* ts), 2 .* exp.(-1.1 .* ts)
        @test _ode_captured_ragged_loss(solve, p, ts) ≈ sum(y1) + sum(y2) rtol=2e-7
        Enzyme.autodiff(Enzyme.Reverse, _ode_captured_ragged_loss, Enzyme.Active,
            Enzyme.Const(solve), Enzyme.Duplicated(p, dp), Enzyme.Const(ts))
        @test dp ≈ [sum(-ts .* y1), sum(-ts .* y1), sum(-ts .* y2)] rtol=3e-6
        @test p == [0.3, 0.5, 1.1]
        # A variable reassigned after the closure captured it (a `Core.Box`).
        p, dp = [0.35], zeros(1)
        values = exp.(-0.7 .* ts)
        @test _ode_captured_boxed_loss(solve, p, ts) ≈ sum(values) rtol=2e-7
        Enzyme.autodiff(Enzyme.Reverse, _ode_captured_boxed_loss, Enzyme.Active,
            Enzyme.Const(solve), Enzyme.Duplicated(p, dp), Enzyme.Const(ts))
        @test dp[1] ≈ sum(-2 .* ts .* values) rtol=3e-6
        @test p == [0.35]
        # A `Float64` field cannot hold the sensitivities' dual numbers: the
        # value is still evaluated, and its gradient is refused, not zero.
        p = [0.7]
        @test _ode_captured_fixed_loss(solve, p, ts) ≈ sum(exp.(-0.7 .* ts)) rtol=2e-7
        refused = try
            Enzyme.autodiff(Enzyme.Reverse, _ode_captured_fixed_loss, Enzyme.Active,
                Enzyme.Const(solve), Enzyme.Duplicated(p, zeros(1)), Enzyme.Const(ts))
            nothing
        catch err
            err
        end
        @test refused isa ArgumentError
        @test occursin("_ODEFixedRate", sprint(showerror, refused))
        @test p == [0.7]
        # Captured values keep the call statically dispatched.
        invoked, dynamic = _ode_calls(_ode_captured_mixed_loss,
            (typeof(solve), Vector{Float64}, Vector{Float64}), nameof(solve), :_native_ode_tol)
        @test dynamic == 0
        @test !isempty(invoked) && all(Base.isdispatchtuple, invoked)
    end
    @testset "parameter gradients follow the caller tolerance" begin
        # Independent reference: fourth-order central differences of a tight primal.
        lp = log.([5.0, 20.0, 10.0, 50.0, 1.5])
        h = 1e-4
        reference = map(eachindex(lp)) do j
            e = zeros(length(lp))
            e[j] = h
            f(x) = _ode_two_compartment_loss(solve, x, 1e-12, 1e-12)
            (-f(lp .+ 2e) + 8f(lp .+ e) - 8f(lp .- e) + f(lp .- 2e)) / (12h)
        end
        for tol in (1e-6, 1e-8)
            gradient = zeros(length(lp))
            Enzyme.autodiff(Enzyme.Reverse, _ode_two_compartment_loss, Enzyme.Active,
                Enzyme.Const(solve), Enzyme.Duplicated(copy(lp), gradient),
                Enzyme.Const(tol), Enzyme.Const(tol))
            relative = sqrt(sum(abs2, gradient .- reference) / sum(abs2, reference))
            @test relative < 20tol
        end
    end
    @testset "statically dispatched bridge" begin
        # Enzyme differentiates a boxed `jl_invoke` of a despecialized method,
        # or a dynamic call, through a separate runtime derivative compile at
        # the first gradient evaluation (snag nested-enzyme-co-3b60d53e).
        # The one-line entry may inline, leaving the adapter call in its place.
        invoked, dynamic = _ode_calls(_ode_nested_loss,
            (typeof(solve), Vector{Float64}, Vector{Float64}, Float64),
            nameof(solve), :_native_ode_tol)
        @test dynamic == 0
        @test !isempty(invoked) && all(Base.isdispatchtuple, invoked)
        arguments = (typeof(_ode_nested_rhs), Vector{Float64}, Float64, Vector{Float64},
            Float64, Float64, Int, Float64, @NamedTuple{rates::Vector{Float64}, order::Vector{Int}})
        invoked, dynamic = _ode_calls(solve, arguments, :_native_ode_tol)
        @test dynamic == 0
        @test !isempty(invoked) && all(Base.isdispatchtuple, invoked)
        invoked, dynamic = _ode_calls(ReactiveKernels._native_ode_tol,
            (typeof(alg), arguments...), :_saved_index)
        @test dynamic == 0
        @test all(Base.isdispatchtuple, invoked)
    end
    @testset "a gradient asks Enzyme for the repair a non-bits constant needs" begin
        # On Julia 1.10, registered Enzyme raises `EnzymeRuntimeActivityError`
        # for a gradient whose RHS reads a constant that is not plain bits;
        # dogfood repair `inference_recursion` differentiates it. Such a
        # gradient asks for the repair before it computes anything; the primal
        # never does.
        ode = Base.get_extension(ReactiveKernels, :ReactiveKernelsSciMLODEExt)
        constants(f, args...) = ode._heap_constants(typeof(ode._pack!(Float64[], (f, args))))
        order = [2, 1]
        @test constants(_ode_nested_rhs, 0.8, (rates = [0.3, 1.2], order = order))
        @test constants(_ode_nested_rhs, 0.8, (rates = [0.3, 1.2], order = :swap))
        rate = 0.5
        @test constants((t, u) -> -rate .* u .* order[1])
        @test constants((t, u, k) -> -k .* u .* order[1], 0.7)  # a closure over only the table
        @test !constants(_ode_decay, 0.7)
        @test !constants(_ode_nested_rhs, 0.8, (rates = [0.3, 1.2], order = 2))
        arguments = (typeof(_ode_nested_rhs), Vector{Float64}, Float64, Vector{Float64},
            Float64, Float64, Int, Float64, @NamedTuple{rates::Vector{Float64}, order::Vector{Int}})
        invoked, dynamic = _ode_calls(ReactiveKernels._native_ode_tol,
            (typeof(alg), arguments...), :_check_gradient_repairs)
        @test isempty(invoked) && dynamic == 0
        # Silent where the loaded Enzyme reports carrying the repair or Julia
        # does not need it; one warning naming it where Enzyme cannot report its
        # repairs. Enzyme's own compile-time warnings are not this check's.
        enzyme = Base.get_extension(ReactiveKernels, :ReactiveKernelsEnzymeExt)
        lock(() -> empty!(enzyme._UNREPORTED_REPAIRS_WARNED), enzyme._UNREPORTED_REPAIRS_LOCK)
        gradient() = Enzyme.autodiff(Enzyme.Reverse, _ode_nested_loss, Enzyme.Active,
            Enzyme.Const(solve), Enzyme.Duplicated([1.4, 0.5], zeros(2)),
            Enzyme.Duplicated([0.3, 1.2], zeros(2)), Enzyme.Active(0.8))
        asks(log) = occursin("inference_recursion", string(log.message))
        if VERSION < v"1.11-" && !isdefined(Enzyme, :require_dogfood_repairs)
            # The gradient itself then fails, as the changelog's 0.1.531 entry says.
            logs, _ = Test.collect_test_logs(min_level = Base.CoreLogging.Warn) do
                try gradient() catch err; err end
            end
            @test count(asks, logs) == 1
            @test occursin("can need Enzyme dogfood ae93676 or later", string(only(filter(asks, logs)).message))
        else
            logs, _ = Test.collect_test_logs(gradient; min_level = Base.CoreLogging.Warn)
            @test !any(asks, logs)
        end
    end
    @testset "prepares without a type-stability finding" begin
        # Left to its default, OrdinaryDiffEqCore first resolves DP5's step-size
        # controller against an untyped placeholder list, which the audit at the
        # default level reported in `_ode_init` and `:error` refused (snag
        # preparing-the-de-e74275a6). FBDF's Newton Jacobian, prepared with a
        # chunk size chosen at run time, leaves its solver cache uninferred
        # (ReactiveKernels todo 09h38xh).
        graph = Graph()
        q = value!(graph, :q, Vector{Float64})
        loss = value!(graph, :loss, Float64)
        add!(graph, q => loss, p -> _ode_loss(solve, [1.3], p, [0.4, 1.6]))
        strict() = prepare(graph; have = (q,), want = loss,
            type_stability = :error, type_stability_level = :all)
        if alg isa FBDF
            @test_broken (strict(); true)
        else
            kernel = @test_logs min_level = Base.CoreLogging.Warn strict()
            @test kernel([0.15, 0.7]) ≈ sum(1.3 .* exp.(-0.7 .* ([0.4, 1.6] .- 0.15))) rtol=2e-7
        end
    end
    @testset "prepared native kernel Reverse" begin
        graph = Graph()
        q = value!(graph, :q, Vector{Float64})
        loss = value!(graph, :loss, Float64)
        add!(graph, q => loss, p -> _ode_loss(solve, [1.3], p, [0.4, 1.6]))
        kernel = prepare(graph; have = (q,), want = loss)
        point = [0.15, 0.7]
        backend = ReactiveKernels.DifferentiationInterface.AutoEnzyme(mode = Enzyme.Reverse)
        prepared = prepare_ad(kernel, backend, point; active = :q)
        value, gradient = ad_value_and_gradient(prepared, point)
        values = 1.3 .* exp.(-point[2] .* ([0.4, 1.6] .- point[1]))
        @test value ≈ sum(values) rtol=2e-7
        @test gradient ≈ [point[2] * sum(values), sum(-([0.4, 1.6] .- point[1]) .* values)] rtol=3e-6
        @test point == [0.15, 0.7]
        # A prepared kernel and its gradient throw the typed failure where the
        # solve fails, and evaluate the next point as before.
        blowup_graph = Graph()
        k = value!(blowup_graph, :k, Vector{Float64})
        out = value!(blowup_graph, :out, Float64)
        add!(blowup_graph, k => out, x -> _ode_blowup_loss(solve, x, [0.5, 2.0]))
        blowup = prepare(blowup_graph; have = (k,), want = out)
        prepared_blowup = prepare_ad(blowup, backend, [0.1]; active = :k)
        good = ad_value_and_gradient(prepared_blowup, [0.1])
        @test_throws ReactiveKernels.ODESolveFailure blowup([1.0])
        @test_throws ReactiveKernels.ODESolveFailure ad_value_and_gradient(prepared_blowup, [1.0])
        @test ad_value_and_gradient(prepared_blowup, [0.1]) == good
        @test blowup([0.1]) == good[1]
    end
    @testset "controls, continuous history, and failure ownership" begin
        u, p, ts = [1.0], [0.7], collect(0.02:0.02:0.4)
        f!(du, y, p, t) = (du[1] = -p[1] * y[1]; nothing)
        normalized_times = ts ./ last(ts)
        # BDF ends a step at every output; DP5 interpolates its outputs.
        stops(times) = alg isa FBDF ? times : Float64[]
        prob = ODEProblem{true,SciMLBase.FullSpecialize}(f!, copy(u), (0.0, 1.0), p .* last(ts))
        reference = SciMLBase.solve(prob, alg; tstops = stops(normalized_times),
            reltol = 1e-8, abstol = 1e-8, save_start = true, save_everystep = true, dense = true)
        ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsSciMLODEExt)
        wrapped = SciMLBase.solve(prob, ext.OutputBudget(alg, normalized_times, 10000);
            reltol = 1e-8, abstol = 1e-8, save_start = true, save_everystep = true, dense = true)
        @test wrapped.t == reference.t
        @test wrapped.u == reference.u
        @test wrapped.stats.naccept == reference.stats.naccept
        # The adapter passes the algorithm's default step-size controller
        # unresolved; the solver resolves it to the controller its default gives.
        default_cache = SciMLBase.init(prob, alg; reltol = 1e-8, abstol = 1e-8).controller_cache
        budget_cache = SciMLBase.init(prob, ext.OutputBudget(alg, normalized_times, 10000);
            reltol = 1e-8, abstol = 1e-8).controller_cache
        # (A BDF controller cache also holds the solver cache, whose Jacobian
        # tag differs between the two paths; compare the controllers only.)
        @test typeof(budget_cache.controller) == typeof(default_cache.controller)
        @test _ode_settings_of(budget_cache.controller) == _ode_settings_of(default_cache.controller)
        # Each interval is short enough for this budget; the entire solve needs
        # more steps. A global maxiters would reject this valid original call.
        per_output = maximum(count(t -> a < t <= b, reference.t)
            for (a, b) in zip([0.0; normalized_times[1:end-1]], normalized_times))
        @test reference.stats.naccept > per_output
        out = solve(_ode_decay, u, 0.0, ts, 1e-8, 1e-8, per_output + 2, p[1])
        @test vec(out) ≈ exp.(-p[1] .* ts) rtol=2e-6
        # A solve the method cannot complete from valid inputs is a typed
        # numerical failure, distinct from invalid input and from bugs, which
        # a density target can answer with -Inf (snag rk-ode-solve-fai-3c664466).
        budget = try
            solve(_ode_decay, u, 0.0, [1.6], 1e-10, 1e-10, 1, p[1])
        catch err
            err
        end
        @test budget isa ReactiveKernels.ODESolveFailure
        @test budget isa ReactiveKernels.NumericalFailure
        @test budget.method == string("native ", nameof(typeof(alg)))
        @test budget.retcode === :MaxIters
        @test 0 < budget.t < 1.6
        @test startswith(sprint(showerror, budget),
            string("native ", nameof(typeof(alg)), " exceeded maxsteps between requested outputs at t = "))
        blowup = try
            solve(_ode_blowup, [1.0], 0.0, [0.5, 2.0], 1e-8, 1e-8, 10^6, 1.0)
        catch err
            err
        end
        @test blowup isa ReactiveKernels.ODESolveFailure
        @test blowup.retcode !== :MaxIters
        @test 0.5 < blowup.t <= 1.0 + 1e-6
        @test startswith(sprint(showerror, blowup),
            string("native ", nameof(typeof(alg)), " failed: ", blowup.retcode, " at t = "))
        # The gradient's solve fails the same way, uncaught and unwrapped.
        @test_throws ReactiveKernels.ODESolveFailure Enzyme.autodiff(Enzyme.Reverse,
            _ode_blowup_loss, Enzyme.Active, Enzyme.Const(solve),
            Enzyme.Duplicated([1.0], zeros(1)), Enzyme.Const([0.5, 2.0]))
        @test_throws DimensionMismatch solve(_ode_bad_rhs, u, 0.0, ts, 1e-8, 1e-8, 10000)
        @test u == [1.0]
        @test p == [0.7]
        @test ts == collect(0.02:0.02:0.4)
        @test_throws ArgumentError solve(_ode_decay, Float64[], 0.0, ts, 1e-8, 1e-8, 10000, p[1])
        @test_throws ArgumentError solve(_ode_decay, u, 0.0, Float64[], 1e-8, 1e-8, 10000, p[1])
        for bad in ([0.0], [0.2, 0.2], [0.2, 0.1], [Inf], [NaN])
            @test_throws DomainError solve(_ode_decay, u, 0.0, bad, 1e-8, 1e-8, 10000, p[1])
        end
        # These controls are valid for the standard algorithm. Compare the
        # adapter's output with the same standard solve, including loose
        # tolerance. Retain the affine RHS arithmetic order: reassociating its
        # products can change adaptive steps, even though the ODE is equivalent.
        function control_rhs!(du, y, p, t)
            du[1] = (p[2] - p[1]) * (-p[3] * y[1])
            nothing
        end
        control_times = [0.4, 1.6]
        control_stops = control_times ./ last(control_times)
        control_prob = ODEProblem{true,SciMLBase.FullSpecialize}(control_rhs!, copy(u),
            (0.0, 1.0), [0.0, last(control_times), p[1]])
        for (rt, at) in ((1.1, 1e-8), (0.0, 1e-8), (1e-8, 0.0))
            standard = SciMLBase.solve(control_prob, alg; tstops = stops(control_stops),
                reltol = rt, abstol = at, save_start = true, save_everystep = true, dense = true)
            @test SciMLBase.successful_retcode(standard)
            actual = solve(_ode_decay, u, 0.0, control_times, rt, at, 10000, p[1])
            @test vec(actual) ≈ [standard(s)[1] for s in control_stops] rtol=1e-12
        end
        @test control_times == [0.4, 1.6]
        for (rt, at, mx) in ((-1e-8, 1e-8, 100), (1e-8, -1e-8, 100), (0.0, 0.0, 100),
                (NaN, 1e-8, 100), (Inf, 1e-8, 100), (1e-8, NaN, 100),
                (1e-8, Inf, 100), (1e-8, 1e-8, 0))
            @test_throws DomainError solve(_ode_decay, u, 0.0, ts, rt, at, mx, p[1])
        end
        @test_throws DomainError solve(_ode_decay, [NaN], 0.0, ts, 1e-8, 1e-8, 100, p[1])
        @test_throws DomainError solve(_ode_decay, u, Inf, ts, 1e-8, 1e-8, 100, p[1])
    end
end
