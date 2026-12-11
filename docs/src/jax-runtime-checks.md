# JAX runtime checks without host callbacks

This guide continues [JAX runtime and derivatives](jax-runtime.md). A runtime
check that is not a numerical failure, such as a `DomainError` argument check
or a shape check, raises through `jax.debug.callback` as the native program
throws. A compiled function containing any host callback, even one that never
runs, takes JAX's Python dispatch path on every call instead of its C++ one.
That is a fixed cost per call, which matters most for small, frequent calls
such as a sampler's per-chain gradient.

`jax_source(...; rejecting, runtime_checks = :nan)` removes the callbacks from
the functions `rejecting` names. Their runtime checks become
`jax.experimental.checkify` checks that `jax.vmap` keeps per lane. A failed
check answers NaN in that lane alone, and `-inf` where a numerical failure
came first, as the first failure in program order decides. Natively, the same
check throws, so this mode departs from the native program, and only callers
that choose it get it. The default, `runtime_checks = :raise`, emits the same
module as before. The module's other functions still raise. Such a module
needs the `checkify` support that `jax_source`'s docstring describes for
numerical failures.

For example,
`jax.jit(jax.vmap(jax.value_and_grad(lambda q: model.log_density(q, **p))))`
answers NaN for each chain that fails a check. The module also defines
`explain(f, *args, **kwargs)`, which evaluates `f` with those checks raising:
`model.explain(model.log_density, q, **p)` raises the error of the check that
failed at the point `q`. `f` can be a module function or a composition of
them, such as `jax.vmap(log_density)`. A function compiled before the call
keeps answering NaN.

Other host callbacks are unaffected. An ODE solve's diffrax checks are
Equinox runtime errors, which are host callbacks too. Setting the environment
variable `EQX_ON_ERROR=nan` before Equinox is imported makes them answer NaN
instead, for every Equinox program in that process. A Float32 module whose ODE
requests a relative tolerance below Float32 precision also warns through a
callback.
