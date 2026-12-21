"""
    ReactiveKernels.NumericalFailure <: Exception

Supertype of the exceptions a numerical method throws when it cannot produce
a value at the point it was asked about although its inputs are valid: an ODE
the solver cannot integrate there (`ReactiveKernels.ODESolveFailure`), or a
matrix factorization that fails at the point (`ReactiveKernels.FactorizationFailure`),
or a distribution argument that cannot be computed at that point
(`ReactiveKernels.DistributionParameterFailure`). Invalid inputs (an empty state,
unordered output times, a negative tolerance, a matrix of the wrong shape)
throw `ArgumentError`, `DomainError` or `DimensionMismatch` instead, and a bug
in the caller's code throws whatever it throws.

A log-density target may treat such a point as outside the model's support and
answer `-Inf`, as Stan rejects a proposal whose ODE solve or covariance
factorization fails. ReactiveKernelsPPL's sampler targets do that for this
type only; every other exception propagates. `jax_source` translates such a
failure as a rejecting check (the functions its `rejecting` names answer
`-inf`), `cpp_source` as a status of its own (9 for an ODE solve, 11 for a
factorization, 12 for a distribution parameter, all `rk_cpp::numerical_failure`
in the exception runtime), and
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
all three.

A matrix of the wrong shape, or a finite matrix that violates the caller's
structural contract (asymmetric, a nonzero upper triangle), is a bug in the
model, not a numerical failure: keep `ArgumentError` or `DimensionMismatch`
for it.
"""
struct FactorizationFailure <: NumericalFailure
    message::String
end
Base.showerror(io::IO, e::FactorizationFailure) = print(io, e.message)

"""
    ReactiveKernels.DistributionParameterFailure(message::String) <: NumericalFailure

A positivity check failed on a distribution argument computed from a trial
point. For example, a positive scale can underflow to zero even at a finite
log scale. A sampler can reject this evaluation. The failure alone does
not establish that the exact density is zero.

The distribution adapter uses this failure for a rejected nonfinite value
or a zero where strict positivity is required. Invalid fixed inputs and
finite negative arguments keep their ordinary `DomainError`.
"""
struct DistributionParameterFailure <: NumericalFailure
    message::String
end
Base.showerror(io::IO, e::DistributionParameterFailure) = print(io, e.message)
