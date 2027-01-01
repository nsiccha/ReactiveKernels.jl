module ReactiveKernelsSciMLODEExt

import ReactiveKernels: _native_ode_tol, _native_ode_steps_to_outputs,
    _native_ode_controller, _native_ode_checks_start, _rate_times, ODESolveFailure,
    _require_loaded_enzyme_repairs
using ReactiveKernels: EnzymeCore
using SciMLBase
using SciMLSensitivity: ForwardDiffSensitivity

# The adapter shared by `rk_ode_bdf_tol` and `rk_ode_rk45_tol`. Each named entry
# lives in the extension of its solver package and passes its algorithm here.
_name(alg) = string("native ", nameof(typeof(alg)))

# Interpolating outputs, as Stan's dense-output RK45 does, keeps the step
# count independent of how many outputs are requested; ending a step at each
# output multiplies it on a dense output grid.
_native_ode_steps_to_outputs(::SciMLBase.AbstractODEAlgorithm) = false
_native_ode_checks_start(::SciMLBase.AbstractODEAlgorithm) = true

# Owned solver adapter: the numerical integration and its history remain the
# wrapped algorithm's. Stepping explicitly keeps each output budget in local
# scalar state, instead of a mutable callback capture that must also survive
# the library's adjoint. `times` are the outputs in the solver's normalized time;
# `origin` and `span` map it to the caller's. `R` marks a solve under a derivative,
# which also needs the slopes in the start time (`_moving_start`) and in the output
# times (`_with_rates`), and `outputs`, the outputs in the caller's time. It is part
# of the type because the solver's Enzyme rule runs the solves outside the derivative.
struct OutputBudget{R,A,T,O} <: SciMLBase.AbstractODEAlgorithm
    alg::A
    times::T
    outputs::O
    limit::Int
    origin::Float64
    span::Float64
end
OutputBudget{R}(alg::A, times::T, outputs::O, limit::Integer, origin, span) where {R,A,T,O} =
    OutputBudget{R,A,T,O}(alg, times, outputs, Int(limit), origin, span)
OutputBudget(alg, times, limit::Integer) =
    OutputBudget{false}(alg, times, nothing, limit, 0.0, 1.0)
SciMLBase.forwarddiffs_model(budget::OutputBudget) = SciMLBase.forwarddiffs_model(budget.alg)
# Forward sensitivities integrate dual-number states and parameters with the
# same solver, so the wrapper accepts the number types its algorithm accepts.
SciMLBase.isautodifferentiable(budget::OutputBudget) = SciMLBase.isautodifferentiable(budget.alg)
SciMLBase.allows_arbitrary_number_types(budget::OutputBudget) =
    SciMLBase.allows_arbitrary_number_types(budget.alg)

function SciMLBase.__solve(prob::ODEProblem, budget::OutputBudget{R}; kwargs...) where {R}
    prob = R ? _moving_start(prob, budget; kwargs...) : prob
    stops = _native_ode_steps_to_outputs(budget.alg) ? budget.times : ()
    integrator = SciMLBase.__init(prob, budget; tstops = stops, kwargs...)
    # Only the sensitivity solves, whose state holds dual numbers, may give up a
    # stop. The ordinary solve keeps its steps, and so its values.
    primal = eltype(prob.u0) <: AbstractFloat
    releases = !primal && _native_ode_steps_to_outputs(budget.alg)
    failures, checked = integrator.stats.nnonlinconvfail, first(prob.tspan)
    started = _native_ode_checks_start(budget.alg)
    rates, doubtful = R && primal ?
        ([zero(prob.u0) for _ in budget.times], Tuple{Int,BitVector}[]) : (nothing, nothing)
    for (i, output) in pairs(budget.times)
        previous = integrator.stats.naccept
        while integrator.t < output
            step!(integrator)
            if !started && integrator.stats.naccept > 0
                started, shorter = true, _shorter_start(integrator, prob)
                if !isnothing(shorter)
                    integrator = SciMLBase.__init(prob, budget; tstops = stops, kwargs...,
                        dt = shorter)::typeof(integrator)
                    failures = integrator.stats.nnonlinconvfail
                    continue
                end
            end
            if releases && integrator.stats.nnonlinconvfail > failures
                failures = integrator.stats.nnonlinconvfail
                checked = _release_stop!(integrator, prob, checked)
            end
            integrator.stats.naccept - previous <= budget.limit ||
                _failed(budget, :MaxIters, integrator.t)
            code = integrator.sol.retcode
            (SciMLBase.successful_retcode(code) || code == ReturnCode.Default) ||
                _failed(budget, Symbol(code), integrator.t)
        end
        isnothing(rates) && continue
        state = integrator.sol.u[_saved_index(
            view(integrator.sol.t, 1:integrator.saveiter), output)]
        prob.f(rates[i], state, prob.p, output)
        i == lastindex(budget.times) && continue
        open = _doubtful_rates(rates[i], state, integrator, prob, output)
        any(open) && push!(doubtful, (i, open))
    end
    solve!(integrator)
    isnothing(rates) ? integrator.sol :
        _with_rates(integrator.sol, rates, doubtful, prob, budget, integrator.opts)
end

# The step length with which a solve must start again, or `nothing` if its first step is
# right. An implicit Euler step moves the state by `h * f(t + h, u)`. A solver without a
# history that estimates its error from this movement alone finds none where the
# right-hand side is zero at the end of the step, as after an infusion, and accepts a
# step of any length with the state where it was. The error of the step is half the
# difference from `h * f(t, u)`, the movement with the slope at the start. The step is
# wrong if that is over the tolerance. In a step of the returned length the movement
# itself is twice the tolerance, so nothing larger can be lost there.
function _shorter_start(integrator, prob)
    (; opts, u, t) = integrator
    start, rate = first(prob.tspan), similar(prob.u0)
    prob.f(rate, prob.u0, prob.p, start)
    h = t - start
    scaled(move) =
        opts.internalnorm(move ./ (opts.abstol .+
            opts.reltol .* opts.internalnorm.(prob.u0, t)), t) / 2
    moved = scaled(h .* rate)
    isfinite(moved) && moved > 1 && scaled(u .- prob.u0 .- h .* rate) > 1 ? h / moved : nothing
end

# A step cannot end where the right-hand side, or its derivative, is not finite:
# the solver approaches such a stop in ever shorter steps until it fails. After
# a failed nonlinear solve this gives up the next stop if it is such a point.
# The solver then steps over it and saves the output by interpolation. Each stop
# is evaluated at most once. The last one is the end of the solve and stays.
function _release_stop!(integrator, prob, checked)
    SciMLBase.has_tstop(integrator) || return checked
    stop = SciMLBase.first_tstop(integrator)
    checked < stop < last(prob.tspan) || return checked
    du = similar(integrator.u)
    prob.f(du, integrator.u, integrator.p, stop)
    # The solver's norm of a dual number counts its partials.
    isfinite(integrator.opts.internalnorm(du, stop)) || SciMLBase.pop_tstop!(integrator)
    stop
end

# The slope of a solution in its start time. Starting later by `dt` from the same
# state is starting at the old time from the state `y0 - f(t0, y0) * dt`. So the
# sensitivity solves, whose parameters are dual numbers, keep the start and move
# the start state. The right-hand side is not differentiated in time: that
# derivative has a spike where the right-hand side jumps, which a solver steps
# over without notice, and it diverges faster than the right-hand side where that
# goes to infinity, so that the solver fails. The value stays as it is.
#
# This and the slope in an output time (`_with_rates`) are derivatives that we
# supply: the times are cut out of the ordinary path, and the right-hand side at the
# start and at the outputs takes their place. They are written once, here, and are
# no rule of an AD package. The tests compare them with exact slopes.
function _moving_start(prob, budget; reltol, abstol, _...)
    eltype(prob.p) <: AbstractFloat && return prob
    u0, p, start = _primal.(prob.u0), _primal.(prob.p), first(prob.tspan)
    rate = similar(u0)
    prob.f(rate, u0, p, start)
    _end_rate!(rate, prob, u0, p, start, 1, abstol, reltol) ||
        _failed(budget, :UnconfirmedSlope, start)
    shift = (prob.p[1] - p[1]) / budget.span
    remake(prob; u0 = prob.u0 .- shift .* rate)
end

# Distances from a time, in the solver's, at which the right-hand side is compared.
const _RATE_DISTANCES = (1e-5, 1e-6, 1e-7, 1e-8, 1e-9)

# At the start and at the end only one side belongs to the solution, and its slope
# there is the limit of the right-hand side from inside. The value at that one time
# does not move the solution and can be another, as a wrong number filled in for
# 0/0, or none at all. So `rate`, that value, is compared with the right-hand side a
# little inside (`inward` is 1 or -1) and replaced by the limit if it differs. The
# limit must then pass the same comparison. Returns whether all slopes are confirmed.
# A slope that is not becomes `NaN`.
function _end_rate!(rate, prob, u, p, time, inward, abstol, reltol)
    limit(x) = 10 * (abstol + reltol * abs(x))
    kept = _limit_rate!(rate, prob, u, p, time, inward, limit)
    all(kept) || (kept = _limit_rate!(rate, prob, u, p, time, inward, limit))
    rate[.!kept] .= NaN
    all(kept)
end

# The value stays if it agrees with the right-hand side at two distances. It also
# stays if only the state makes the difference and the right-hand side is continuous
# in the state there, as where an uptake into an empty compartment saturates its
# elimination at once:
# - At the time itself, the moved states give what they give inside, up to a smooth
#   change with the time.
# - The smallest possible step of the state changes nothing. It does where the
#   right-hand side switches at this state, as an elimination of order zero from an
#   empty compartment. The value then belongs to the one state only.
# A change with the time that is over within about 1e-7 of the solve can still count
# as a jump, and at a saturation so can a wave with several thousand periods in it.
#
# If not, the limit counts that the distances h to 16h give (`_side_limit`). A value
# within 24 times the tolerance of it stays. Without a limit the value stays if the
# right-hand side comes closer to it with each distance.
#
# Returns for each state whether its value stays. One that is not finite never does.
#
# The states inside follow the slope to be checked. The state at the time itself is
# not enough: with `-2v / t` at the start zero, where v is zero, it gives the rate
# zero, whatever the slope of v.
#
# The state at the last output carries the solver's error. A right-hand side like
# `2 * (y - g) / (t - T)` divides it by the distance from the end T, so that nothing
# confirms a number there, not even the right one. Do not allow for that error here:
# in a test this also kept wrong numbers, off by up to 0.5 at the tolerance 1e-6.
function _limit_rate!(rate, prob, u, p, time, inward, limit)
    slope = [ifelse(isfinite(r), r, zero(r)) for r in rate]
    moved(h, t) = (du = similar(u); prob.f(du, u .+ (inward * h) .* slope, p, t); du)
    inside(h) = moved(h, time + inward * h)
    near, next = inside(last(_RATE_DISTANCES)), inside(2 * last(_RATE_DISTANCES))
    open = map(rate, near, next) do r, a, b
        !(isfinite(r) && abs(a - r) <= limit(r) && abs(b - r) <= limit(r))
    end
    any(open) || return .!open
    # `jump` is what the time alone changes on the way to the two states, without the
    # part that shrinks with the distance. A limit from a first pass is not `own`: the
    # right-hand side does not have that value at the time. Neither does an infinite
    # value stay, for which every difference is within the limit.
    h, own, beside = last(_RATE_DISTANCES), moved(0, time), similar(u)
    prob.f(beside, _nudge.(u, inward .* slope), p, time)
    jump = 2 .* (moved(h, time) .- near) .- (moved(2h, time) .- next)
    open .&= .!(isfinite.(rate) .& (rate .== own) .&
        (abs.(beside .- own) .<= limit.(rate)) .& (abs.(jump) .<= limit.(rate)))
    gaps, closer, replaced = fill(Inf, length(rate)), isfinite.(rate), fill(false, length(rate))
    for h in _RATE_DISTANCES
        any(open) || break
        values = map(inside, (h, 2h, 4h, 8h, 16h))
        for i in eachindex(rate)
            open[i] || continue
            gap = abs(first(values)[i] - rate[i])
            closer[i] &= gap <= 0.8 * gaps[i]
            gaps[i] = gap
            x = _side_limit(map(v -> v[i], values), limit)
            isnan(x) && continue
            open[i] = false
            abs(x - rate[i]) <= 2.4 * limit(x) && continue
            rate[i], replaced[i] = x, true
        end
    end
    .!replaced .& (.!open .| closer)
end

# The next number after `x` in the direction of `d`, not a subnormal one.
_nudge(x, d) = iszero(d) ? x : iszero(x) ? copysign(floatmin(x), d) :
    d > 0 ? nextfloat(x) : prevfloat(x)

# The limit of a function on one side of a time, from its values at the distances h,
# 2h, 4h, 8h and 16h. Two estimates count, each if it agrees with itself at the
# doubled distances within `limit`, ten times the solve's tolerance for the rate:
# - a line, for a smooth function. It is off by at most 24 times the tolerance where
#   the function bends like `sqrt(abs(t - c))`;
# - a line and a power of the distance (`_power_limit`), for a bend. The states
#   inside add a line of their own while `_limit_rate!` checks a wrong slope.
# `NaN` if neither does.
function _side_limit(values, limit)
    one, two, four, eight = ntuple(k -> 2 * values[k] - values[k + 1], 4)
    for (x, y) in ((one, two), (_power_limit(one, two, four), _power_limit(two, four, eight)))
        abs(x - y) <= limit(x) && return x
    end
    oftype(one, NaN)
end

# The limit L of `L + C * h^a` from its values at h, 2h and 4h. A change that does
# not shrink towards the limit, as for `log`, has none.
function _power_limit(one, two, four)
    near, far = two - one, four - two
    far / near >= 1.1 ? one - near^2 / (far - near) : oftype(one, NaN)
end

# Where the solver saved the state of an output. The solver saves an output that
# falls on the start only once, with the start itself.
function _saved_index(saved_t, time)
    j = searchsortedfirst(saved_t, time)
    j <= length(saved_t) && saved_t[j] == time || _unsaved(time)
    j
end
@noinline _unsaved(time) =
    error("the native ODE solver saved no state at the normalized output time ", time)

# For which states something speaks against `rate`, the right-hand side at the saved
# `state` of an output between the start and the last one. The value at that one time
# moves the solution by no more than its tolerance and can be another than the slope,
# as a wrong number filled in for 0/0. So it is compared with what the solve knows:
# - The slope of the solver's own polynomial for the step across the output, which
#   costs no call of the right-hand side. Not if the step ends there: the solver has
#   then read the value, and the end slope of its polynomial can be that value. It
#   always is for DP5, and for FBDF after steps of equal length. Neither after a step
#   shorter than 16 `h`: the polynomial divides the solver's error by its length.
# - The right-hand side a little before the output, and then a little after, at states
#   moved with that slope, which are in the step and where the solver itself goes on.
#   After a short step they could be outside of what the right-hand side accepts, as
#   below zero after a dose into an empty compartment, so the state is not moved then.
#   The value fits if it agrees with one of them, as at a jump, or with their mean, as
#   on a steep slope. An output closer to an end of the solve is not compared: the
#   right-hand side may have no value outside.
# This must run while the integrator still holds that step. A rate that is not finite
# always counts.
function _doubtful_rates(rate, state, integrator, prob, time)
    (; opts) = integrator
    start, stop = prob.tspan
    h, open = last(_RATE_DISTANCES), BitVector(map(!isfinite, rate))
    start <= time - h && time + h <= stop || return open
    fits(x, r) = isfinite(r) && abs(x - r) <= 10 * (opts.abstol + opts.reltol * abs(r))
    unsure() = any(i -> open[i] && isfinite(rate[i]), eachindex(rate))
    slope = zero(rate)
    long = integrator.t - integrator.tprev > 16 * h
    long && integrator(slope, time, Val{1})
    long && integrator.t > time ? (open .= .!fits.(slope, rate)) : fill!(open, true)
    unsure() || return open
    slope .= ifelse.(isfinite.(slope), slope, zero(eltype(slope)))
    before, after = similar(rate), similar(rate)
    prob.f(before, state .- h .* slope, prob.p, time - h)
    open .&= .!fits.(before, rate)
    unsure() || return open
    prob.f(after, state .+ h .* slope, prob.p, time + h)
    open .&= .!(fits.(after, rate) .| fits.((before .+ after) ./ 2, rate))
    open
end

# The solution with the rate of its state at every output, which is the slope of
# that output in its own time. The outputs are the nodes of the returned
# interpolation, in the caller's units. `doubtful` holds the outputs but the last with
# the states whose rate something speaks against (`_doubtful_rates`).
function _with_rates(sol, rates, doubtful, prob, budget, opts)
    states = [sol.u[_saved_index(sol.t, s)] for s in budget.times]
    # A slope that nothing confirms is `NaN` and concerns that output's time only
    # (`_rate_times`). At the start it would move the whole solution, so `_moving_start`
    # fails there.
    _end_rate!(last(rates), prob, last(states), prob.p, last(budget.times), -1,
        opts.abstol, opts.reltol)
    isempty(doubtful) || _rates_beside!(rates, states, doubtful, sol, prob, budget, opts)
    foreach(rate -> rate ./= budget.span, rates)
    SciMLBase.build_solution(prob, sol.alg, sol.t, sol.u; sol.retcode, sol.stats,
        interp = SciMLBase.HermiteInterpolation(budget.outputs, states, rates))
end

# The `doubtful` rates. The solution has a rate at an output where the right-hand side
# has the same limit from both sides (`_side_limit`), as `(t^2 - c^2) / (t - c)` at `c`.
# That limit replaces a value that is not finite, and a finite one more than 24 times
# the tolerance away, if the right-hand side closest to the output is on both sides
# closer to the limit than to the value. So a value stays at a jump, and in a pulse
# that is narrow but wider than the smallest distance. It also stays if no distance
# gives a limit: nothing shows another. One that is not finite becomes `NaN` then.
#
# The size of the state must not count in the comparison: a large one would hide a
# jump. The last output, after which there is nothing, is not for this check
# (`_end_rate!`).
#
# Both sides are taken on the solution's own path, from a second solve that saves
# the states there. The state at the output is not enough: for `y / t` at zero it
# gives the rate zero, whatever the slope with which the solution passes. The path is
# moved onto the saved state, whose rate this is: a stiff right-hand side multiplies
# the small difference between the two solves. `y / t` divides that difference by the
# distance, so a rate that is not finite is also looked for on the path as it is.
function _rates_beside!(rates, states, doubtful, sol, prob, budget, opts)
    start, stop = prob.tspan
    limit(x) = 10 * (opts.abstol + opts.reltol * abs(x))
    times = [budget.times[n] for (n, _) in doubtful]
    around = sort!([s + k * h for s in times for h in _RATE_DISTANCES
        for k in (-16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16)])
    filter!(t -> start <= t <= stop, unique!(around))
    path = _path(sol, prob, budget, opts, times, around)
    for (n, open) in doubtful
        time, rate = budget.times[n], rates[n]
        j = searchsortedfirst(path.t, time)
        if j <= length(path.t) && path.t[j] == time
            shift = states[n] .- path.u[j]
            _rate_beside!(rate, open, prob, path, shift, time, limit)
            open .&= .!isfinite.(rate)
            any(open) && !all(iszero, shift) &&
                _rate_beside!(rate, open, prob, path, zero(shift), time, limit)
        end
        rate .= ifelse.(isfinite.(rate), rate, oftype(first(rate), NaN))
    end
    rates
end

# Replaces the entries `open` of `rate` by the limit at `time` on the path moved by
# `shift`, where it has one and the value closest to the output does not speak for
# the entry.
function _rate_beside!(rate, open, prob, path, shift, time, limit)
    next = (similar(rate), similar(rate))
    h = last(_RATE_DISTANCES)
    _path_rates!(next, prob, path, shift, (time - h, time + h)) || return rate
    before, after = ntuple(_ -> ntuple(_ -> similar(rate), 5), 2)
    left = copy(open)
    for h in _RATE_DISTANCES
        any(left) || break
        _path_rates!(before, prob, path, shift, map(k -> time - k * h, (1, 2, 4, 8, 16))) &&
            _path_rates!(after, prob, path, shift, map(k -> time + k * h, (1, 2, 4, 8, 16))) ||
            continue
        for i in eachindex(rate)
            left[i] || continue
            a, b = map(side -> _side_limit(map(v -> v[i], side), limit), (before, after))
            x, r = (a + b) / 2, rate[i]
            isfinite(x) && abs(a - b) <= limit(x) || continue
            if isfinite(r)
                left[i] = abs(x - r) > 2.4 * limit(x)
                left[i] && all(v -> abs(v[i] - x) < abs(v[i] - r), next) || continue
            end
            rate[i], left[i] = x, false
        end
    end
    rate
end

# The states of the solution at the times `around`. This solve does not end a step
# at the outputs in `skipped`, so that ordinary steps lead past them.
function _path(sol, prob, budget, opts, skipped, around)
    stops = _native_ode_steps_to_outputs(budget.alg) ? filter(!in(skipped), budget.times) : ()
    integrator = SciMLBase.__init(prob, budget; tstops = stops, saveat = around,
        save_start = false, save_end = false, save_everystep = false,
        reltol = opts.reltol, abstol = opts.abstol,
        maxiters = 1000 + 10 * (sol.stats.naccept + sol.stats.nreject))
    solve!(integrator)
    integrator.sol
end

# The right-hand side on the path, moved by `shift`, at `times`, or `false` if the path
# has no state at one of them. A state is not moved across zero, where a right-hand side
# like `u^1.5` ends.
function _path_rates!(sides, prob, path, shift, times)
    for (side, time) in zip(sides, times)
        j = searchsortedfirst(path.t, time)
        j <= length(path.t) && path.t[j] == time || return false
        prob.f(side, map((u, d) -> sign(u + d) == sign(u) ? u + d : u, path.u[j], shift),
            prob.p, time)
    end
    true
end

# The entry's step-size controller (`_native_ode_controller`). DP5's is its
# default controller passed unresolved, so the solver resolves it once, as it
# sets up the integrator, against the concretely typed list of discontinuity
# problems it builds there. Its `default_controller` would resolve the same
# controller first against an untyped placeholder list (`IntervalNonlinearProblem[]`,
# OrdinaryDiffEqCore 4.10 to at least 4.20), then replace it: no step changes,
# but the placeholder made every preparation at the default
# `type_stability_level = :all` report OrdinaryDiffEqCore's `_ode_init`, and
# `type_stability = :error` refuse it (snag preparing-the-de-e74275a6). FBDF
# keeps the solver's default; its extension says why.
SciMLBase.__init(prob::ODEProblem, budget::OutputBudget; kwargs...) =
    SciMLBase.__init(prob, budget.alg; controller = _native_ode_controller(budget.alg),
        kwargs...)

# A solve the method cannot complete from valid inputs is a numerical failure
# (`ReactiveKernels.ODESolveFailure`), distinct from invalid input and from
# bugs, so a density target can reject the point (Stan's `domain_error`).
@noinline _failed(budget::OutputBudget, retcode::Symbol, s) =
    throw(ODESolveFailure(_name(budget.alg), retcode,
        budget.origin + _primal(s) * budget.span))
# Forward sensitivities may step in dual-number time; report its value.
_primal(s::AbstractFloat) = Float64(s)
_primal(s::Real) = Float64(SciMLBase.value(s))

# Parameter packing. The library's sensitivity differentiates the solution with
# respect to the initial state and the parameter vector `p` only: the RHS
# function it is given is a constant to it, so a value the RHS captures would get
# no derivative. The adapter therefore packs every floating value the RHS reads,
# from `args` and from the fields of `f` itself (a closure's captured variables,
# a callable struct's fields), into `p`, and the RHS reads them back from `p`.
# Every evaluation rebuilds `f` and `args` from `p`, so the problem's RHS holds
# no floating data of its own and the primal and sensitivity solves evaluate the
# same function. Forward sensitivities evaluate it with dual-number `p`, which
# rebuilds `f` around dual numbers.
struct ScalarLayout
    offset::Int
end
struct ArrayLayout{N}
    offset::Int
    dims::NTuple{N,Int}
end
# A value without floating data, used as it is.
struct ConstantLayout{T}
    value::T
end
# An array of non-floating elements that may hold floating data (an array of
# arrays or of named tuples), one layout per element.
struct ElementsLayout{A}
    layouts::A
end
# A struct of type `T`, a closure included, rebuilt from its fields' layouts.
struct StructLayout{T,F}
    fields::F
end
StructLayout{T}(fields::F) where {T,F} = StructLayout{T,F}(fields)
# A closure's box of a reassigned captured variable, rebuilt around its contents.
struct BoxLayout{L}
    contents::L
end
# A value whose type the adapter cannot rebuild around dual numbers;
# `floating` records whether it holds floating data the RHS could read.
struct OpaqueLayout{T}
    value::T
    floating::Bool
end

# Whether a value of type `T` cannot hold floating data, decided from the type.
_float_free(T::Type) = _float_free(T, Any[])
function _float_free(@nospecialize(T::Type), seen::Vector{Any})
    T <: AbstractFloat && return false
    T <: Union{Integer,Symbol,AbstractString,AbstractChar,Nothing,Missing,Type,Module} &&
        return true
    Base.issingletontype(T) && return true
    isconcretetype(T) || return false
    T <: AbstractArray && return _float_free(eltype(T), seen)
    T <: Core.Box && return false
    isprimitivetype(T) && return true
    any(S -> S === T, seen) && return true
    push!(seen, T)
    all(i -> _float_free(fieldtype(T, i), seen), 1:fieldcount(T))
end

# Whether a field declared with type `D` keeps its value's type when its struct
# is rebuilt: a concrete declared type, other than a closure's box.
_fixed(@nospecialize(D)) = isconcretetype(D) && D !== Core.Box

# Whether a value of struct type `T` can be rebuilt around dual numbers: each
# type parameter is the declared type of one of its fields, as for every field
# of a closure, so the rebuilt fields determine the rebuilt type, and no field
# of a fixed type holds floating data, which a dual number could not replace.
function _rebuildable(@nospecialize(T::Type))
    (isconcretetype(T) && isstructtype(T) && fieldcount(T) > 0) || return false
    body = Base.unwrap_unionall(Base.typename(T).wrapper)
    declared = fieldtypes(body)
    all(P -> any(D -> D === P, declared), body.parameters) &&
        all(D -> !_fixed(D) || _float_free(D), declared)
end

# Whether value `x` holds floating data, for a value the adapter cannot rebuild.
_holds_float(x) = _holds_float(x, IdDict{Any,Nothing}())
function _holds_float(x, seen::IdDict{Any,Nothing})
    x isa AbstractFloat && return true
    _float_free(typeof(x)) && return false
    if ismutable(x)
        haskey(seen, x) && return false
        seen[x] = nothing
    end
    if x isa AbstractArray
        for i in eachindex(x)
            isassigned(x, i) && _holds_float(x[i], seen) && return true
        end
        return false
    end
    any(i -> isdefined(x, i) && _holds_float(getfield(x, i), seen), 1:nfields(x))
end

function _pack!(p, x::AbstractFloat)
    push!(p, x)
    ScalarLayout(length(p))
end
function _pack!(p, x::AbstractArray{<:AbstractFloat})
    offset = length(p)
    for v in x
        push!(p, v)
    end
    ArrayLayout(offset, size(x))
end
_pack!(p, x::Integer) = ConstantLayout(x)
_pack!(p, x::AbstractArray{<:Integer}) = ConstantLayout(copy(x))
_pack!(p, x::Tuple) = map(v -> _pack!(p, v), x)
_pack!(p, x::NamedTuple) = map(v -> _pack!(p, v), x)
_pack!(p, x::Core.Box) = isdefined(x, :contents) ?
    BoxLayout(_pack!(p, x.contents)) : OpaqueLayout(x, false)
_pack_elements(p, x::AbstractArray) = map(v -> _pack!(p, v), x)
# Every other value, decided by its type. A field of a fixed type keeps its
# value, which holds no floating data; a closure's fields are all type
# parameters, except the box of a reassigned variable.
@generated function _pack!(p, x::T) where {T}
    _float_free(T) && return :(ConstantLayout(x))
    T <: AbstractArray && return :(ElementsLayout(_pack_elements(p, x)))
    _rebuildable(T) || return :(OpaqueLayout(x, _holds_float(x)))
    declared = fieldtypes(Base.unwrap_unionall(Base.typename(T).wrapper))
    fields = map(1:fieldcount(T)) do i
        _fixed(declared[i]) ? :(ConstantLayout(getfield(x, $i))) :
            :(_pack!(p, getfield(x, $i)))
    end
    :(StructLayout{$T}(($(fields...),)))
end

_unpack(s::ScalarLayout, p) = p[s.offset]
function _unpack(s::ArrayLayout, p)
    n = prod(s.dims)
    reshape(p[(s.offset + 1):(s.offset + n)], s.dims)
end
_unpack(s::ConstantLayout, p) = s.value
_unpack(s::ElementsLayout, p) = map(v -> _unpack(v, p), s.layouts)
_unpack(s::Tuple, p) = map(v -> _unpack(v, p), s)
_unpack(s::NamedTuple, p) = map(v -> _unpack(v, p), s)
_unpack(s::StructLayout{T}, p) where {T} = _rebuild(T, _unpack(s.fields, p))
_unpack(s::BoxLayout, p) = Core.Box(_unpack(s.contents, p))
# Primal parameters read an opaque value as it is. Dual-number parameters, which
# only a sensitivity solve passes, cannot reach its floating data.
_unpack(s::OpaqueLayout, p::AbstractVector{Float64}) = s.value
_unpack(s::OpaqueLayout, p) = s.floating ? _opaque_failure(s.value) : s.value

# Values of the fields, then the type, of struct type `T` rebuilt around `fields`.
@generated function _rebuild(::Type{T}, fields::Tuple) where {T}
    wrapper = Base.typename(T).wrapper
    body = Base.unwrap_unionall(wrapper)
    declared = fieldtypes(body)
    types = fieldtypes(fields)
    parameters = map(P -> types[findfirst(D -> D === P, declared)], body.parameters)
    # A type without parameters, such as a closure whose only field is a box,
    # is itself the rebuilt type.
    R = isempty(parameters) ? T : try
        wrapper{parameters...}
    catch
        return :(_rebuild_failure($T, fields))
    end
    all(i -> types[i] <: fieldtype(R, i), eachindex(types)) ||
        return :(_rebuild_failure($T, fields))
    Expr(:new, R, (:(fields[$i]) for i in eachindex(types))...)
end

@noinline _opaque_failure(value) = throw(ArgumentError(string(
    "the native ODE gradient cannot differentiate the floating data in a value of type ",
    typeof(value), " that the RHS captures or receives in args, because its type ",
    "cannot be rebuilt around dual numbers; pass those values as floating scalars, ",
    "arrays, tuples or named tuples in args, or capture those values themselves")))
@noinline _rebuild_failure(::Type{T}, fields) where {T} = throw(ArgumentError(string(
    "the native ODE gradient cannot rebuild a value of type ", T,
    " around fields of types ", join(map(typeof, fields), ", "),
    "; pass its floating values as floating scalars, arrays, tuples or named tuples ",
    "in args, or capture those values themselves")))

# Whether a layout holds a constant that is not plain bits, which the RHS reads
# as it is: an integer array (`order = [2, 1]`), a `Symbol`, a closure over only
# such values, or a value the adapter cannot rebuild. An array of layouts whose
# element type is not concrete is counted as holding one.
_heap_constants(::Type) = false
_heap_constants(::Type{<:ConstantLayout{T}}) where {T} = !isbitstype(T)
_heap_constants(::Type{<:OpaqueLayout{T}}) where {T} = !isbitstype(T)
_heap_constants(::Type{T}) where {T<:Union{Tuple,NamedTuple}} =
    any(_heap_constants, fieldtypes(T))
_heap_constants(::Type{<:StructLayout{T,F}}) where {T,F} = _heap_constants(F)
_heap_constants(::Type{<:BoxLayout{L}}) where {L} = _heap_constants(L)
_heap_constants(::Type{<:ElementsLayout{A}}) where {A} =
    isconcretetype(eltype(A)) ? _heap_constants(eltype(A)) : true

# The RHS unpacks its layout with a recursive `map` over nested tuples. On Julia
# 1.10, cold inference in Enzyme widens the unpacked values when the layout holds
# a constant that is not plain bits, and a native Enzyme gradient through either
# entry then raises `EnzymeRuntimeActivityError` (registered Enzyme 0.13.221,
# FBDF and DP5, measured cold; Enzyme snag `registered-enzym-dfd26381`). Dogfood
# repair `inference_recursion`, from `ae93676`, keeps them concrete (`enzyme-use`,
# "Julia 1.10: runtime activity after a nested reduction"). Such a gradient asks
# Enzyme for that repair before it computes anything: a dogfood without it is
# refused, and an Enzyme that cannot report its repairs warns once, naming the
# cause. The check receives only types, so no value of the solve enters it, and
# Enzyme does not differentiate it.
@noinline function _check_gradient_repairs(::Type{A}, ::Type{L}) where {A,L}
    _heap_constants(L) && _require_loaded_enzyme_repairs((:inference_recursion,),
        string("native ", nameof(A), " gradients whose RHS reads a constant that is not plain bits"),
        "dogfood ae93676")
    nothing
end
EnzymeCore.EnzymeRules.inactive(::typeof(_check_gradient_repairs), args...) = nothing

# The solve runs from 0 to 1, and `p` starts with the times these stand for. Their
# slopes come from the start state and the outputs, not from here, so a
# sensitivity solve reads their values only.
struct NormalizedRHS{S}
    layout::S
end
function (r::NormalizedRHS)(du, u, p, s)
    a, b = _primal(p[1]), _primal(p[2])
    width = b - a
    f, args = _unpack(r.layout, p)
    dy = f(a + s * width, u, args...)
    dy isa AbstractVector && length(dy) == length(du) ||
        throw(DimensionMismatch("native ODE RHS must return a state-length vector"))
    for j in eachindex(du)
        du[j] = width * dy[j]
    end
    nothing
end

Base.@noinline function _check(name, y0, t0, ts, rt, at, mx)
    isempty(y0) && throw(ArgumentError(string(name, " initial state is empty")))
    isempty(ts) && throw(ArgumentError(string(name, " output times are empty")))
    isfinite(t0) || throw(DomainError(t0, string(name, " initial time")))
    all(isfinite, y0) || throw(DomainError(y0, string(name, " initial state")))
    isfinite(rt) && rt >= 0 || throw(DomainError(rt, string(name, " relative tolerance")))
    isfinite(at) && at >= 0 || throw(DomainError(at, string(name, " absolute tolerance")))
    rt > 0 || at > 0 || throw(DomainError((rt, at), string(name, " tolerances are both zero")))
    0 < mx <= typemax(Int) || throw(DomainError(mx, string(name, " step limit")))
    previous = t0
    for t in ts
        isfinite(t) && t > previous || throw(DomainError(t, string(name, " output times")))
        previous = t
    end
    isfinite(last(ts) - t0) || throw(DomainError(last(ts), string(name, " time span")))
    nothing
end

# Julia does not specialize on a function or vararg argument that the body only
# forwards, so without the type parameters `f` and `args` compile as `Function`
# and `Vararg{Any}`. A caller then reaches this method through a boxed
# `jl_invoke`, which Enzyme differentiates by its runtime generic path: a
# separate derivative compile at the first gradient evaluation for every RHS
# function. Specialized, the call stays static and compiles with its caller.
function _native_ode_tol(alg::SciMLBase.AbstractODEAlgorithm, f::F,
        y0::AbstractVector{<:Real}, t0::Real, ts::AbstractVector{<:Real}, rt::Real,
        at::Real, mx::Integer, args::Vararg{Any,N}) where {F,N}
    name = _name(alg)
    _check(name, y0, t0, ts, rt, at, mx)
    p = Float64[t0, last(ts)]
    rhs = NormalizedRHS(_pack!(p, (f, args)))
    # `within_autodiff` is the constant `false` outside a derivative, so the
    # primal never checks.
    EnzymeCore.within_autodiff() && _check_gradient_repairs(typeof(alg), typeof(rhs.layout))
    # The start time is packed so that the sensitivity solves return its slope
    # (`_moving_start`). The arithmetic with the output times below exposes those
    # to ordinary Reverse.
    prob = ODEProblem{true,SciMLBase.FullSpecialize}(rhs, Float64.(y0), (0.0, 1.0), p)
    # In 64 bits the last time is exactly 1, the end of the solve. Rounded in 32
    # bits it could lie above, and the solver then steps past the end.
    origin, span = Float64(t0), Float64(last(ts)) - Float64(t0)
    times = (Float64.(ts) .- origin) ./ span
    outputs = EnzymeCore.within_autodiff() ? Float64.(ts) : nothing
    # Forward sensitivities solve dual-number states, so the solver's error
    # test covers the sensitivities as well as the states, like CVODES with
    # sensitivity error control. Saving only the requested outputs keeps the
    # primal and dual solves on the same saved times.
    sol = solve(prob,
        OutputBudget{EnzymeCore.within_autodiff()}(alg, times, outputs, mx, origin, span);
        saveat = times, save_start = true, save_everystep = false,
        maxiters = typemax(Int), reltol = rt, abstol = at,
        sensealg = ForwardDiffSensitivity())
    SciMLBase.successful_retcode(sol) ||
        throw(ODESolveFailure(name, Symbol(sol.retcode), origin + last(sol.t) * span))
    saved_t, saved_u = sol.t, sol.u
    result = Matrix{Float64}(undef, length(ts), length(y0))
    # An output is the state that the solver saved for it. Under a derivative the
    # state also moves with the output's own time, at the rate that the solve
    # returns with it. The two times are equal, so the added term is zero, and its
    # derivative is that rate. The right-hand side is not differentiated here.
    # Julia does not infer the interpolation in FBDF's solution, and Enzyme would
    # resolve each use of it at run time, so both lists are read once, by type.
    nodes, rates = EnzymeCore.within_autodiff() ?
        (sol.interp.t::typeof(outputs), sol.interp.du::typeof(saved_u)) : (nothing, nothing)
    for i in eachindex(ts)
        u = saved_u[_saved_index(saved_t, times[i])]
        if EnzymeCore.within_autodiff()
            d, rate = Float64(ts[i]) - nodes[i], rates[i]
            for j in eachindex(u, rate)
                result[i, j] = u[j] + _rate_times(d, rate[j])
            end
        else
            for j in eachindex(u)
                result[i, j] = u[j]
            end
        end
    end
    result
end

end
