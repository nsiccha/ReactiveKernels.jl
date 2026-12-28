# Install what a JAX module needs

`jax_requirements(source)` returns the Python packages a
[`jax_source`](jax.md) module imports, as `pip` takes them (ReactiveKernels
0.2.308 and later). This module runs on a released JAX:

```@example requirements
using ReactiveKernels, ReactiveKernelsJAX

@kernel scaled_square(s::Float64, x::Vector{Float64}) = begin
    lp = -0.5 * s * sum(abs2, x)
end
jax_requirements(jax_source(scaled_square; want = :lp))
```

This one can fail at a trial point, because it factors a matrix computed from a
parameter:

```@example requirements
@kernel scaled_solve(s::Float64, K::Matrix{Float64}, y::Vector{Float64}) = begin
    L = rk_cholesky_lower(s .* K, ReactiveKernels.FactorizationFailure("no factor"))
    lp = -0.5 * sum(abs2, L \ y)
end
jax_requirements(jax_source(scaled_solve; want = :lp))
```

The first requirement is now a commit of our fork
[nsiccha/jax](https://github.com/nsiccha/jax). A module needs it if it can report
a numerical failure (an [ODE solve](jax-ode.md), a factorization with a
`FactorizationFailure` as above, a checked distribution argument), or if it has a
[runtime check](jax-runtime-checks.md) and `runtime_checks = :nan` or `:checkify`.
With `runtime_checks = :debug_check` it does not. No JAX release has the repaired
`checkify`, so such a module refuses to import on one. Its error message names the
same requirement.

For a checked density with a Gamma CDF in a plate, install the revision
listed by `jax_requirements` from ReactiveKernels 0.2.380 or later. Older
revisions of the fork can pass the import check and still fail when rows
take different numbers of iterations. With the default user checks, JAX
now accepts checks before and after such a loop. The condition and body
must still be free of checks.

Write the list to a file and install it:

```text
write("requirements.txt", join(jax_requirements(source), "\n"))
```

Installing the fork needs `git`. A package that depends on a Git commit cannot be
published on PyPI. A container image or an environment can use it.

## On a GPU

An [ODE solve](jax-ode.md) and a loop with an early exit run as Triton kernels on
a CUDA device. JAX 0.12.2 removed its own way to run them, so with that version
and later install two more packages (about 1 GB):

```text
pip install jax-triton triton
```

`jax_requirements` does not list them, because the module also runs without them:
an ODE solve then uses Diffrax, with a warning, and a loop is XLA's. Both are
slower.
