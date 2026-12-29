"""Cells whose indices a function finds: values and slopes at each position."""
import importlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])
expected = np.array([float(v) for v in sys.argv[2].split(",")]).reshape(-1, 2)

x = jnp.array([0.1, 0.2, 0.3, 0.4])
a, rows, picks = jnp.array([2, 3, 1, 2]), jnp.array([1, 2]), jnp.array([2, 1])
for k, values in enumerate(expected, 1):
    cell = importlib.import_module(f"cell{k}").kernel
    selected = jax.jit(jax.value_and_grad(cell))
    for row, value in enumerate(values, 1):
        got, slope = selected(x, a, rows, picks, row)
        np.testing.assert_allclose(got, value, rtol=1e-14)
        h = 1e-6
        central = [(cell(x.at[i].add(h), a, rows, picks, row) - cell(x.at[i].add(-h), a, rows, picks, row)) / (2 * h)
                   for i in range(4)]
        np.testing.assert_allclose(slope, central, atol=1e-8)
