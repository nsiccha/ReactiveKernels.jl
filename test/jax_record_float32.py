"""A float32 module's record input: its float fields are cast as float inputs.

The caller passes float64 NumPy values in the record, alone and beside a
Float64 consumer that turned x64 on; the loop carrying the sum must stay
float32 (test_jax_record_inputs.jl).
"""
import importlib.util
import sys

import jax
import jax.numpy as jnp
import numpy as np

spec = importlib.util.spec_from_file_location("record_float32", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
expected = float(sys.argv[2])

q = np.asarray([0.3, -0.2, 0.5], dtype=np.float32)
record = (np.float64(0.7), np.asarray([1.0, 2.0, -0.5], dtype=np.float64), 3)
for x64 in (False, True):
    jax.config.update("jax_enable_x64", x64)
    for call in (module.record_lp, jax.jit(module.record_lp)):
        value = jnp.asarray(call(q, record))
        assert value.dtype == jnp.float32, (x64, value.dtype)
        assert abs(float(value) - expected) <= 1e-5 * max(1.0, abs(expected)), (x64, float(value))
print("ok")
