"""
    ReactiveKernels.NumericalFailure <: Exception

Supertype of the exceptions a numerical method throws when it cannot produce
a value at the point it was asked about although its inputs are valid: an ODE
the solver cannot integrate there (`ReactiveKernels.ODESolveFailure`), or a
matrix factorization that fails at the point although its inputs are valid
(`ReactiveKernels.FactorizationFailure`). Invalid inputs (an empty state,
unordered output times, a negative tolerance, a matrix of the wrong shape)
throw `ArgumentError`, `DomainError` or `DimensionMismatch` instead, and a bug
in the caller's code throws whatever it throws.

A log-density target may treat such a point as outside the model's support and
answer `-Inf`, as Stan rejects a proposal whose ODE solve or covariance
factorization fails. ReactiveKernelsPPL's sampler targets do that for this
type only; every other exception propagates. `jax_source` translates such a
failure as a rejecting check (the functions its `rejecting` names answer
`-inf`), `cpp_source` as a status of its own (9 for an ODE solve, 11 for a
factorization; `rk_cpp::numerical_failure` in the exception runtime), and
`js_source` as a `JuliaError` named after the type.
"""
abstract type NumericalFailure <: Exception end

"""
    ReactiveKernels.FactorizationFailure(message::String) <: NumericalFailure

A matrix factorization failed at the point it was asked about although its
inputs are valid: for example a covariance computed from parameters that is
positive definite mathematically but has a non-positive or `NaN` pivot in
floating point, because its terms differ by many orders of magnitude or
overflow. Pass it as the failure of a checked factorization
(`ReactiveKernels._cholesky_lower(A, FactorizationFailure("…"))`) or of a
runtime check (`ReactiveKernels._runtime_check(valid, FactorizationFailure("…"))`)
where the caller's model, not its code, decides whether the matrix can be
factored, or throw it. `showerror` prints `message`. `cpp_source` translates
it as the failure of `_cholesky_lower` and in a `throw`, not yet in a direct
`_runtime_check` call, which it translates for no exception type.

A matrix of the wrong shape, or a finite matrix that violates the caller's
structural contract (asymmetric, a nonzero upper triangle), is a bug in the
model, not a numerical failure: keep `ArgumentError` or `DimensionMismatch`
for it.
"""
struct FactorizationFailure <: NumericalFailure
    message::String
end
Base.showerror(io::IO, e::FactorizationFailure) = print(io, e.message)
