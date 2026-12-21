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
- A numerical failure gives `-inf` in either mode. This includes an ODE
  solve exceeding its step budget, a covariance that cannot be factored
  at that point (`ReactiveKernels.FactorizationFailure`) and a failed
  trial check on a computed distribution argument
  (`ReactiveKernels.DistributionParameterFailure`).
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

## Keeping a failure across proposals

A finite value and a NaN gradient can come from ordinary arithmetic or
from a failed check in a reverse rule. To distinguish them, pass the
uncompiled scalar density named in `rejecting` to
`model.checked_value_and_grad`. The resulting function takes the same
arguments as the density. It returns the value, the gradient with respect
to the first positional argument, and one signed 32-bit integer.

| Status | Meaning |
|---|---|
| Zero | No check failed. The arithmetic can still give NaN or the density can return `-inf` outside its support. |
| Negative | A numerical failure came first. Reject the proposal. |
| Positive | An ordinary runtime check failed first. Report it with `model.raise_failed(status)`. |

The value calculation takes precedence over checks in the reverse pass.
Use the status even when the value is finite. A reverse-only failure can
leave that value unchanged. The checked call differentiates once and
requires no host callback for these checks.

For example, to keep the first ordinary failure per chain in a
`jax.lax.scan` even when you discard the proposal, carry one extra
integer per chain.

1. Define `evaluate = model.checked_value_and_grad(model.log_density)`
   and initialize `first = jnp.zeros(nchains, dtype=jnp.int32)`.
2. At each step evaluate the proposed points with
   `value, grad, status = jax.vmap(lambda q: evaluate(q, **p))(points)`,
   where `p` holds the shared prepared data.
3. Update `first = jnp.where((first == 0) & (status > 0), status, first)`
   before deciding which proposals to keep.
4. After the scan, iterate over `jax.device_get(first)` on the host
   and call `model.raise_failed(code)` for each entry.

`raise_failed` raises `RuntimeError` with the check message for a positive
code and returns `None` for zero or a numerical rejection. It takes one
code at a time, so this procedure reports the first affected chain in
chain order. Decode codes with the same loaded module that produced them.
It assigns codes to messages while tracing. They can change across imports.

## Replaying a value check

Pass the original, uncompiled function and the failing point to
`model.explain(model.log_density, q, **p)`. This evaluates the function
again, raises the first failed check and returns `None` if all checks pass.
A composition such as `jax.vmap(model.log_density)` also works. Passing a
previously compiled function keeps its compiled failure policy. Replaying
the density alone does not run its reverse rules.

## Runtime requirements

When device checks are present, this mode uses `jax.experimental.checkify`
inside each function. It requires the JAX fork with `Error.has_error` and
the differentiation fixes described in the `jax_source` docstring.
A `:nan` module with no device checks still defines `explain`,
`checked_value_and_grad` and `raise_failed`. Its status is always zero.

Other callbacks are independent of this setting. Diffrax uses Equinox
callbacks for its own runtime errors. Setting `EQX_ON_ERROR=nan` before
importing Equinox changes those errors to NaNs for **every** Equinox
program in that process. An ODE tolerance below Float32 precision can
also issue a warning through a callback.

See [JAX runtime and derivatives](jax-runtime.md) for CUDA execution and
how to inspect a compiled gradient.
