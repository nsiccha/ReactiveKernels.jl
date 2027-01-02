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

One kind of module imports on a JAX release and needs the fork only for empty arrays
(ReactiveKernelsJAX 0.1.56): its only checks are those of `first(x)`, `last(x)`,
and the first or last of the rows the kernel computes, such as `rows[1]`.
It raises the same error when JAX traces such a read of an empty array, which can
be late in a run. JAX traces both branches of a `jax.lax.cond`, so this happens
also in the one that is not taken. If your arrays can be empty, install the fork.

These still refuse to import: a checked custom derivative rule, also with only
`first(x)` in it, a [procedure](procedures.md), `rows[1]` in a branch of the
kernel itself, `rows[1]` of rows that may be none, as those of `x[x .> 0]`, and a
computed index such as `rows[k]`, `rows[ks]`, `rows[1:k]` or `A[:, 1:k]`, also in a
write `rows[k] = v`, and a slice such as `rows[1:4]` of the rows of a plate's group
(ReactiveKernelsJAX 0.1.70).

`rows[i]` needs no check in a loop, a `map`, a broadcast or a comprehension over
`eachindex(rows)`, nor does `rows[i] = v` in such a loop. With `ids = eachindex(rows)`
this holds too, except for a loop `for i in ids` where a mask selects the rows. That
loop keeps a check, as do
`rows[ids]`, a `map` over `collect(ids)`, and a `map` over `1:length(rows)` where a
mask selects the rows. A module with one of these needs the fork.

For a checked density with a Gamma CDF in a plate, install the revision
listed by `jax_requirements` from ReactiveKernels 0.2.380 or later. Older
revisions of the fork can pass the import check and still fail when rows
take different numbers of iterations. With the default user checks, JAX
now accepts checks before and after such a loop. The condition and body
must still be free of checks.

With the default checks, a scan inside a subject can check a table index
at each step. If JAX checkpoints that subject, the module can import and
return the right value on JAX 0.12.2, yet stop at an assertion when you ask
for the gradient. Use the fork printed by `jax_requirements` from ReactiveKernels
0.2.496 or later. A check of the subject's output lengths alone does not
need this fix.

For an older saved module, refresh the requirements file and install it
again. `jax_requirements` recognizes the generated cell's direct call to a
local scan whose step contains the check. It does not follow indirect
Python calls. If the check runs through an indirect call, select the same
fork revision in the requirements file. You can keep the saved Python
unchanged.

Write the list to a file and install it:

```text
write("requirements.txt", join(jax_requirements(source), "\n"))
```

Installing the fork needs `git`. A package that depends on a Git commit cannot be
published on PyPI. A container image or an environment can use it.

## When plain gradients fail

This section is about modules exported with `runtime_checks = :nan` and
`plate_layout = :chains`. JAX computes a subject's scan again for the
gradient. If the scan checks an index in its step, plain `jax.grad` or
`jax.value_and_grad` of the density fails while JAX traces it, also for valid
data and with the fork. This happens where the prepared indices do not prove that
every read exists, for example where `0` marks no visit. Take the gradient with
`model.checked_value_and_grad` or `model.bind_gradient` instead.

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
