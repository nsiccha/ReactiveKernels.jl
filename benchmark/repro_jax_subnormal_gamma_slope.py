"""Compare CPU JAX and the analytic observation slope of a unit-shape Gamma.

Run with JAX_PLATFORMS=cpu python benchmark/repro_jax_subnormal_gamma_slope.py.
"""

import math

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def log_density(x, log_rate):
    return log_rate - jnp.exp(log_rate) * x


slope = jax.jit(jax.grad(log_density, argnums=0))
print("JAX", jax.__version__, jax.default_backend())
for log_rate in (-700.0, -710.0, -740.0):
    print(log_rate, "expected", -math.exp(log_rate), "compiled", float(slope(1e-300, log_rate)))
