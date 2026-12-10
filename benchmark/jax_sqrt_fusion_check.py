"""Reproduce a JAX-only disagreement between a domain check and its operand.

Run with the test JAX Python, e.g. `$RK_JAX_PYTHON benchmark/jax_sqrt_fusion_check.py`.
On CPU, JAX 0.12.1.dev20261202+d8e9d3cf8 returns NaN without the callback
raising, although the callback and sqrt consume the same JAXPR value.
Separate NumPy multiply/subtract rounds to zero; fused arithmetic is negative.
This contains no ReactiveKernels code or prepared verdicts.
"""

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def check_nonnegative(ok):
    if not bool(ok):
        raise ValueError("negative sqrt operand")


def checked_sqrt(a, x, z, c):
    operand = x * z - c
    jax.debug.callback(check_nonnegative, jnp.logical_not(operand < 0))
    return a + jnp.sqrt(operand)


args = tuple(map(np.float64, (0.1, 1 + 2.0**-27, 1 - 2.0**-27, 1.0)))
print("JAX", jax.__version__, "devices", jax.devices())
print("NumPy operand:", args[1] * args[2] - args[3])
print(jax.make_jaxpr(checked_sqrt)(*args))
value = jax.block_until_ready(jax.jit(checked_sqrt)(*args))
print("JIT value:", value)
assert np.isfinite(value), "sqrt returned NaN although its domain check passed"
