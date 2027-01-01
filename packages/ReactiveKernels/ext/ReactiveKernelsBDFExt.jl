module ReactiveKernelsBDFExt

import ReactiveKernels: rk_ode_bdf_tol, _native_ode_tol, _native_ode_steps_to_outputs,
    _native_ode_controller, _native_ode_algorithm
using LinearSolve: DefaultLinearSolver, OperatorAssumptions, defaultalg
using OrdinaryDiffEqBDF: FBDF

# The landed BDF bridge ends a step at every output, as qualified against Stan.
_native_ode_steps_to_outputs(::FBDF) = true

# FBDF keeps the solver's default controller (`nothing`). That default threads
# FBDF's own `qmax`, `qsteady_min` and `qsteady_max` fields (`qmax = 10`), which an
# unresolved `BDFController()` would replace with the BDF defaults (`qmax = 5`).
_native_ode_controller(::FBDF) = nothing

# The linear solver LinearSolve chooses by default, without its fallback. Where it
# cannot factorize a matrix, it otherwise returns the least-squares solution as a
# success. A step whose Newton matrix `J - 1 / h` is singular then counts as solved:
# for one state the correction is zero, the state stays where it was, and so the
# estimated error is zero too. Without the fallback the step fails and is repeated
# with a smaller `h`. All other steps are the same. For dual numbers LinearSolve chooses
# by the solve of their values, so the choice here is that for `Float64` as well.
_native_ode_algorithm(::FBDF, u0) = FBDF(linsolve = DefaultLinearSolver(
    defaultalg(nothing, similar(u0, Float64), OperatorAssumptions(true)).alg;
    safetyfallback = false))

# The shared adapter (ReactiveKernelsSciMLODEExt) loads with this extension's
# SciMLBase and SciMLSensitivity triggers. Typed `f` and vararg parameters keep
# the forwarding call statically dispatched; see the adapter's note.
rk_ode_bdf_tol(f::F, y0::AbstractVector{<:Real}, t0::Real,
        ts::AbstractVector{<:Real}, rt::Real, at::Real, mx::Integer,
        args::Vararg{Any,N}) where {F,N} =
    _native_ode_tol(FBDF(), f, y0, t0, ts, rt, at, mx, args...)

end
