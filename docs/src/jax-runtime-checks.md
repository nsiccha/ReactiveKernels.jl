# JAX runtime checks without host callbacks

A sampler may evaluate a small log density thousands of times. By default,
a failed domain or shape check raises through `jax.debug.callback`. Even
when all checks pass, the presence of that callback sends every compiled
call through JAX's Python dispatch path. On a GPU the host also reads
the outcomes, once per straight run of code, in a loop at every step.

| `runtime_checks` | A failed runtime check | Use it when |
|---|---|---|
| `:raise` (default) | raises through the callback | you call module functions directly |
| `:nan` | gives NaN in the functions `rejecting` names | your sampler handles nonfinite densities |
| `:checkify` | reaches your own `checkify` | you call module functions inside your own `jax.lax.cond` or `jax.lax.while_loop`, under `jax.vmap` |
| `:debug_check` | goes unnoticed, or reaches your own `checkify` where you use one | the checks must not slow down compiled loops |

## Checks only on request

A check in a loop can cost more than the arithmetic around it. With
`runtime_checks = :debug_check` (0.2.261 and later) each check is a
`checkify.debug_check`. `jax.jit` and `jax.vmap` of a module function then
compile as if the program had no checks, and a failed one goes unnoticed:
an index out of range reads another entry, as in any JAX program.

JAX still counts a debug check as an effect, so each compiled call goes
through its Python dispatch path, as with a callback: about 30 µs on a CPU,
whatever the program does. Where that matters, put the loop over many
evaluations inside the compiled function.

To look for a failure, run the same function through `checkify`:
`error, value = jax.jit(checkify.checkify(f))(...)`, then `error.throw()`.
It names the first failed check, a numerical failure too. Under `jax.vmap`
put `checkify` inside, as [below](#Module-functions-inside-your-own-branches),
and collect the checks of a gradient [inside it](#Gradients).

This mode takes no `rejecting`, and it does not report a check inside a
custom derivative rule.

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

## Checks inside a subject's scan

This section is about modules exported with `runtime_checks = :nan` and
`plate_layout = :chains`. JAX computes a subject's scan again for the
gradient. If the scan checks an index in its step, plain `jax.grad` or
`jax.value_and_grad` of the density fails while JAX traces it, also for valid
data. This happens where the prepared indices do not prove that every read
exists, for example where `0` marks no visit. Take the gradient with
`model.checked_value_and_grad` or `model.bind_gradient` instead.

## Replaying a value check

Pass the original, uncompiled function and the failing point to
`model.explain(model.log_density, q, **p)`. This evaluates the function
again, raises the first failed check and returns `None` if all checks pass.
A composition such as `jax.vmap(model.log_density)` also works. Passing a
previously compiled function keeps its compiled failure policy. Replaying
the density alone does not run its reverse rules.

## Module functions inside your own branches

Under `jax.vmap`, JAX runs both arms of a `jax.lax.cond` for every chain
and selects the results. It also keeps running a `jax.lax.while_loop` body
for finished chains. A callback cannot tell,
so the default `:raise` can raise for a chain that never takes the branch.

Export such a module with
`jax_source(spec; have, functions, runtime_checks = :checkify)`. A failed
check of any of its functions is then a
[`checkify`](https://docs.jax.dev/en/latest/debugging/checkify_guide.html)
check of the calling program, and JAX drops the checks of a branch a
chain does not take. Such a branch may read `x[1]` of an empty `x`
(ReactiveKernelsJAX 0.1.41), and `x[ids]` or `maximum(x)` (0.1.45). A
`:nan` or `:checkify` module without another check cannot trace that maximum.

`jax_has_checks(source)` is `false` for a module without any check. Its
functions need none of this, and both arms of a branch may run.

1. Write the program for one chain, here `step(state)`.
2. Map the checked program:
   `run = jax.jit(jax.vmap(checkify.checkify(step)))`. `checkify` goes
   inside `jax.vmap`, or false errors return.
3. Call `error, states = run(states)`, then `error.throw()` on the host for
   the first failed check.
   `error.has_error()` gives one Boolean per chain.

A failed chain keeps computing until the compiled call returns, so discard
its results. A `jax.vmap` inside `step` whose lanes branch needs its own
wrapper: `error, y = jax.vmap(checkify.checkify(g))(x)`, then
`checkify.check_error(error)` to pass the failure outward.

Without the wrapper, JAX refuses to compile the program. Without
`jax.jit`, a module function raises directly. The module's `bind_gradient`
compiles the density itself, so it wraps each chain and raises.

The functions `rejecting` names still give `-inf` at a numerical failure
that comes first. All others report it like a runtime check.

### Gradients

Wrap the gradient: `checkify.checkify(jax.value_and_grad(f))`. This also
reports a check that only a reverse branch runs. The gradient is NaN there.

If you differentiate **through your own** `jax.lax.scan`, JAX's `checkify`
around the gradient loses a check that fails in the scan's body. Collect the
checks inside the gradient instead. Write a function `collected(q)` that
computes `error, value = checkify.checkify(f)(q)` and returns
`(value, error)`. Then differentiate it with
`(value, error), grad = jax.value_and_grad(collected, has_aux=True)(q)`.

Loops inside a module function are not affected with `:checkify`, and neither
is a scan whose steps each take a gradient, as a sampler's do. With
`:debug_check` a loop inside a module function counts as your own: collect the
checks inside the gradient.

## Runtime requirements

With device checks, `:nan` and `:checkify` use `jax.experimental.checkify`
inside each function and need [our JAX fork](jax-install.md) (see `jax_source`).
[Some that check only `first(x)` or `last(x)`](jax-install.md) need it just for
empty arrays.
Without device checks, a `:nan` module still defines `explain`,
`checked_value_and_grad` and `raise_failed`, with status zero.

Other callbacks ignore this setting. Diffrax uses Equinox
callbacks for its own runtime errors. Setting `EQX_ON_ERROR=nan` before
importing Equinox changes those errors to NaNs for **every** Equinox
program in that process. An ODE tolerance below Float32 precision can
also issue a warning through a callback.

See [JAX runtime and derivatives](jax-runtime.md) for CUDA execution and
how to inspect a compiled gradient.
