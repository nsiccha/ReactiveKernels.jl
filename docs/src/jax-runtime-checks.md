# JAX runtime checks without host callbacks

A sampler may evaluate a small log density thousands of times. By default,
a failed domain or shape check raises through `jax.debug.callback`. Even
when all checks pass, the presence of that callback sends every compiled
call through JAX's Python dispatch path.

## Choosing the failure policy

Keep the default `runtime_checks = :raise` when you want ordinary runtime
checks to raise as they do in Julia. If your sampler handles nonfinite
densities, you can instead export the module with
`jax_source(spec; have, functions = (log_density = :lp,), rejecting = (:log_density,), runtime_checks = :nan)`.
The names in `rejecting` select the functions that report failures in their
return value. Each must have a single output. Other functions still raise.

For each evaluation the first failed check in program order determines
the result. A plate tests each check over all its cells at once. If cells
fail different checks, the one reported may differ from the one Julia
meets first.

- An ordinary runtime check, such as the domain check for a square root,
  gives NaN.
- A numerical failure, such as an ODE solve exceeding its step budget or a
  check or factorization whose failure is a
  `ReactiveKernels.FactorizationFailure` (a covariance computed from
  parameters that cannot be factored at that point), gives `-inf` in either
  mode.
- A check in a custom derivative rule (`scalar_derivative_rule`,
  `derivative_rule`) counts like any other. One that only the derivative
  runs fails the value where that derivative is taken, as under
  `jax.value_and_grad`, and not where the value is computed alone. One that
  only an array rule's reverse branch runs, after the value is known, makes
  the gradient NaN instead.
- The gradient at either failure is unspecified. Check the density before
  using its gradient.

A failed plate cell or loop step affects the whole evaluation. When
`jax.vmap` batches evaluations across chains, only the failing chains get
nonfinite results. Checks in `prepare_data` and exceptions raised while
tracing still raise where they occur.

## Finding the failed check

Pass the original, uncompiled function and the failing point to
`model.explain(model.log_density, q, **p)`. This evaluates the function
again, raises the first failed check and returns `None` if all checks pass.
A composition such as `jax.vmap(model.log_density)` also works. Passing a
previously compiled function keeps its compiled failure policy.

## Runtime requirements

When device checks are present, this mode uses `jax.experimental.checkify`
inside each function. It requires the JAX fork with `Error.has_error` and
the differentiation fixes described in the `jax_source` docstring.
A module with no device checks still defines `explain`.

Other callbacks are independent of this setting. Diffrax uses Equinox
callbacks for its own runtime errors. Setting `EQX_ON_ERROR=nan` before
importing Equinox changes those errors to NaNs for **every** Equinox
program in that process. An ODE tolerance below Float32 precision can
also issue a warning through a callback.

See [JAX runtime and derivatives](jax-runtime.md) for CUDA execution and
how to inspect a compiled gradient.
