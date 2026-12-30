"""Reproduce the JAX assertion in the gradient of a checked subject loop.

Run with kb-jax-python -I benchmark/repro_jax_checkpoint_checked_while.py.
On nsiccha/jax d9060efac, the last call fails in _while_partial_eval_custom
at "assert not num_res". Only x has a tangent. All the loop inputs and
outputs, including the result of the check, are integers or Booleans.
"""

import jax
import jax.numpy as jnp


def fail():
    raise ValueError("negative position")


def nonnegative(i):
    ok = i >= 0
    jax.lax.cond(jnp.all(ok), lambda: None, lambda: jax.debug.callback(fail))
    return ok


checked = jax.custom_batching.custom_vmap(nonnegative)


@checked.def_vmap
def check_batch(size, batched, i):
    return nonnegative(i), batched[0]


def score(check):
    def f(x, n):
        def step(i):
            return i + jnp.where(check(i), 1, 2)

        count = jax.lax.while_loop(lambda i: i < n, step, jnp.int32(0))
        return x * count
    return f


if __name__ == "__main__":
    print(jax.__version__, jax.default_backend())
    for f in (score(checked), jax.checkpoint(score(nonnegative)), jax.checkpoint(score(checked))):
        value, slope = jax.jit(jax.value_and_grad(f))(2.0, jnp.int32(3))
        print(float(value), float(slope))
        assert (value, slope) == (6.0, 3.0)
