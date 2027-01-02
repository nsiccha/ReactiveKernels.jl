"""
    ReactiveKernels.ODESolveFailure(method, retcode, t) <: NumericalFailure

[`rk_ode_bdf_tol`](@ref) or [`rk_ode_rk45_tol`](@ref) could not integrate the
system from valid inputs: the solver stopped with an unsuccessful return code,
or a step budget `maxsteps` between two requested outputs ran out.

- `method::String`: the solver, for example `"native DP5"`.
- `retcode::Symbol`: the name of the SciML return code, for example
  `:Unstable` or `:DtLessThanMin`; `:MaxIters` when `maxsteps` ran out;
  `:UnconfirmedSlope` when a gradient finds no slope in the start time (see
  [`rk_ode_bdf_tol`](@ref)).
- `t::Float64`: the time, in the caller's units, the solver had reached.
"""
struct ODESolveFailure <: NumericalFailure
    method::String
    retcode::Symbol
    t::Float64
end
function Base.showerror(io::IO, e::ODESolveFailure)
    if e.retcode === :MaxIters
        print(io, e.method, " exceeded maxsteps between requested outputs")
    else
        print(io, e.method, " failed: ", e.retcode)
    end
    print(io, " at t = ", e.t)
end

"""
    rk_ode_bdf_tol(f, y0, t0, ts, reltol, abstol, maxsteps, args...)

Integrate `dy/dt = f(t, y, args...)` with Julia's standard
`OrdinaryDiffEqBDF.FBDF()`, retaining one solver history across all output
times. Return a fresh `Matrix{Float64}` with output times in rows and state
coordinates in columns. Load `OrdinaryDiffEqBDF`, `SciMLBase`, and
`SciMLSensitivity` to activate this native numerical extension; without them a
call throws an error naming them.

`y0` and `ts` are nonempty real vectors with finite entries; `ts` is strictly
increasing and starts after finite `t0`. Tolerances must be finite and
nonnegative, with at least one positive; `maxsteps` is a positive integer.
The limit counts accepted solver steps between consecutive requested outputs
(starting at `t0`), without
restarting the solver. Caller tolerances are passed to the solver unchanged.
Invalid inputs throw `ArgumentError` or `DomainError`, and a wrong RHS length
throws `DimensionMismatch`. A solve the method cannot complete from valid
inputs (an unsuccessful return code, or the limit exceeded) throws
`ReactiveKernels.ODESolveFailure`, a `ReactiveKernels.NumericalFailure`: a
sampler target may answer `-Inf` there, as Stan rejects such a proposal.

The RHS returns a state-length vector and reads its arguments and captured
values without mutating them. Extra arguments may be floating scalars or
arrays, integer scalars or arrays, and tuples or named tuples of these. `f`
may be a closure or a callable struct. Every floating value the RHS reads,
passed in `args` or captured by `f`, participates in differentiation: the
adapter packs all of them into one parameter vector. Captured values, and
passed ones, may also be closures, `Core.Box`es of reassigned variables,
arrays of such values, and structs whose type parameters are the declared
types of their fields; values without floating data are used as they are. A
value of another type that holds floating data, such as a struct with a
`Float64` field, is evaluated normally, but differentiating the call throws
`ArgumentError` instead of dropping that value's derivative: pass its floating
values in `args`, or capture those values themselves. Inputs remain read-only,
including on failure. Numeric states, times, and floating arguments are packed
as Float64, captured ones included: each RHS evaluation rebuilds `f` and
`args` from those packed values, around dual numbers in the sensitivity
solve, so the primal and sensitivity solves evaluate the same function. The RHS must also accept
dual-number states and floating arguments, because the solver's Newton
Jacobian and the forward sensitivities below evaluate it with ForwardDiff
numbers.
Ordinary native Enzyme Reverse uses SciMLSensitivity's
`ForwardDiffSensitivity()`: the solver integrates the sensitivities with respect
to the initial state and every packed floating value as dual numbers, and its
error test covers them as well as the states. Gradient accuracy therefore
follows the caller tolerances, comparably to CVODES with sensitivity error
control. A gradient costs one dual solve per chunk of at most 12 packed
floating values, data and captured values included, plus one per chunk of at
most 12 states. No
consumer AD rule or activity setting is required.

Initial and output times participate in differentiation. The slope in an output
time is the right-hand side at that output, and the slope in the start time
follows from the right-hand side at the start. The right-hand side is not
differentiated in time, so it may jump. A different value that it has at one such
time only, as a wrong number filled in for `0/0`, does not count: at the start and at
the last output its limit from inside the solve does, and at an output between them
the limit that it has from both sides. Where it jumps at such an output, its value
there counts. If a few values next to the time do not confirm a limit, the gradient
throws `ODESolveFailure` with the return code `:UnconfirmedSlope` at the start, and
the last output time has the slope `NaN`. So has an output time in between if the
right-hand side is not finite there. A finite value there stays, as does one at an
output within 1e-9 of the solve's length from its start or end. The value and all other
slopes are as usual.

On Julia 1.10, a gradient whose RHS reads a
constant that is not plain bits, such as an integer array, a `Symbol`, or a
closure over one, needs Enzyme's dogfood repair `inference_recursion`
(registered Enzyme raises `EnzymeRuntimeActivityError` there): the gradient
asks Enzyme for it first, and warns once if the loaded Enzyme cannot report
its repairs.

This is the generic numerical callable. Source/transpilation layers can bind
an ODE call to it or restructure equivalent helpers and parameter layouts;
preserve the scientific equations and accuracy controls. This signature is a
compatibility entry point, not a required downstream source layout. The bridge
does not install a method on a foreign source token.

See also [`rk_ode_rk45_tol`](@ref), the same bridge over an explicit method.
"""
function rk_ode_bdf_tol end

"""
    rk_ode_rk45_tol(f, y0, t0, ts, reltol, abstol, maxsteps, args...)

Integrate `dy/dt = f(t, y, args...)` with Julia's standard
`OrdinaryDiffEqLowOrderRK.DP5()`, the explicit adaptive Dormand–Prince 5(4)
Runge–Kutta method that Stan's `ode_rk45_tol` also uses. Load
`OrdinaryDiffEqLowOrderRK`, `SciMLBase`, and `SciMLSensitivity` to activate
this native numerical extension; without them a call throws an error naming them.

The arguments, the returned times-by-states `Matrix{Float64}`, the per-output
step budget, the read-only and dual-number requirements on the RHS, the
packing of `args`, and ordinary native Enzyme Reverse through
`ForwardDiffSensitivity()` are exactly those of [`rk_ode_bdf_tol`](@ref): both
are one shared adapter. Besides the integration method, they differ in one
respect: outputs come from DP5's dense interpolant, as in Stan's dense-output
RK45, so requesting more output times adds no solver steps, whereas
`rk_ode_bdf_tol` ends a step at every output time. As an explicit method, DP5
suits nonstiff systems and needs no Newton Jacobian; a stiff system takes many
small steps and can exhaust `maxsteps`, where `rk_ode_bdf_tol` is the stiff
choice.

Stan's `ode_rk45(f, y0, t0, ts, args...)` is this call with `reltol = 1e-6`,
`abstol = 1e-6` and `maxsteps = 10^6`. Stan returns one state vector per
output time; this callable returns them as matrix rows.
"""
function rk_ode_rk45_tol end

# Shared standard-Julia adapter behind the named entries above, implemented by
# the SciML extension: `_native_ode_tol(alg, f, y0, t0, ts, reltol, abstol,
# maxsteps, args...)` with `alg` a SciML ODE algorithm.
function _native_ode_tol end

# Whether the adapter ends a solver step at every requested output time
# (`true`) or takes outputs from the solver's dense interpolant (`false`).
function _native_ode_steps_to_outputs end

# The step-size controller the adapter passes with an entry's algorithm: that
# algorithm's own default controller, unresolved, or `nothing` for the solver's
# default. Each solver extension defines it for its algorithm; the SciML
# extension explains why.
function _native_ode_controller end

# Whether the error estimate of the algorithm's first step also finds an error where the
# right-hand side is zero at the end of that step.
function _native_ode_checks_start end

# The way that an output's state moves with the output's own time: the time `d` past the
# output, which is zero, times the `rate` of the state. A state without a slope has the
# rate `NaN`. Its value must stay, and a loss that does not read it must not get that
# `NaN` in the slope of the time, so zero times `NaN` is zero here. Both derivatives are
# the same product again. They are written here because an AD package would multiply a zero
# by that `NaN`. A `NaN` made from overflowing factors instead is not reliable: registered
# Enzyme's derivative code may reorder factors and assume that nothing overflows.
@_record_source @inline _zero_wins(a::Real, b::Real) = ifelse(iszero(a), zero(a * b), a * b)
@kernel _rate_times_graph(d::Float64, rate::Float64, d_dot::Float64, rate_dot::Float64,
        y_bar::Float64) = begin
    y::Float64 = _zero_wins(d, rate)
    y_dot::Float64 = _zero_wins(d_dot, rate) + _zero_wins(d, rate_dot)
    d_bar::Float64 = _zero_wins(y_bar, rate)
    rate_bar::Float64 = _zero_wins(d, y_bar)
end
const _rate_times = derivative_rule(_rate_times_graph; primal = :y,
    directions = (d = :d_dot, rate = :rate_dot), tangent = :y_dot,
    covector = :y_bar, cotangents = (d = :d_bar, rate = :rate_bar), name = :_rate_times)

# Without its solver package an entry's call throws, naming what to load (a
# `MethodError` once the extension is loaded and no method matches). Its
# inferred result is still the bridges' `Matrix{Float64}`, so code calling an
# entry types as it does with the solver loaded: `jax_source`, which needs no
# Julia solver, translates such code either way.
for (entry, ext, package) in ((:rk_ode_bdf_tol, :ReactiveKernelsBDFExt, "OrdinaryDiffEqBDF"),
                              (:rk_ode_rk45_tol, :ReactiveKernelsLowOrderRKExt, "OrdinaryDiffEqLowOrderRK"))
    @eval $entry(f, y0, t0, ts, reltol, abstol, maxsteps, args...) =
        Base.inferencebarrier(_native_ode_unavailable)($entry, $(QuoteNode(ext)), $package,
            (f, y0, t0, ts, reltol, abstol, maxsteps, args...))::Matrix{Float64}
end
@noinline function _native_ode_unavailable(entry, ext::Symbol, package::String, args::Tuple)
    Base.get_extension(@__MODULE__, ext) === nothing &&
        error(nameof(entry), " needs ", package, ", SciMLBase and SciMLSensitivity loaded")
    throw(MethodError(entry, args))
end
