"""Reproduce checkify rejecting a batched while with no checks in the loop.

Run with kb-jax-python -I benchmark/repro_jax_checkify_batched_while.py.
The lower incomplete Gamma series in a plate has a stopping test per row.
Checking a distribution parameter outside the loop puts the whole density
under checkify. On JAX 0.12.2 at cd740566d even checking the series alone
raises "Checkify does not support batched while-loops".
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

jax.config.update("jax_enable_x64", True)


def series(a, z):
    def step(state):
        k, term, total = state
        term = term * z / (a + k + 1)
        return k + 1, term, total + term

    def running(state):
        _, term, total = state
        return term > 2e-16 * total

    return jax.lax.while_loop(running, step, (0, 1.0, 1.0))


def plate(a, zs):
    steps, _, totals = jax.vmap(series, in_axes=(None, 0))(a, zs)
    return steps, totals


def checked_plate(a, zs, limit):
    checkify.check(a > 0, "invalid shape")
    steps, totals = plate(a, zs)
    checkify.check(jnp.all(steps <= limit), "too many steps")
    return totals


if __name__ == "__main__":
    print("JAX", jax.__version__, jax.default_backend())
    zs = jnp.array([0.3, 1.2, 4.1])
    steps, totals = plate(2.0, zs)
    assert steps[0] < steps[1] < steps[2]
    for z, count, total in zip(zs, steps, totals):
        error, (k, _, value) = checkify.checkify(series)(2.0, z)
        error.throw()
        np.testing.assert_equal(int(k), int(count))
        np.testing.assert_allclose(value, total, rtol=1e-14)
    print("Unchecked batch agrees with checked rows", steps, totals)

    error, (counts, values) = checkify.checkify(plate)(2.0, zs)
    error.throw()
    np.testing.assert_array_equal(counts, steps)
    np.testing.assert_allclose(values, totals, rtol=1e-14)

    run = jax.jit(checkify.checkify(checked_plate))
    error, values = run(2.0, zs, steps.max())
    error.throw()
    np.testing.assert_allclose(values, totals, rtol=1e-14)
    assert "too many steps" in run(2.0, zs, 0)[0].get()
    # Both fail. The first check still wins across the loop.
    assert "invalid shape" in run(0.0, zs, 0)[0].get()
    print("Checked batch agrees and preserves the first failed check")
