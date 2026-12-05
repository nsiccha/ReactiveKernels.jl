"""Typed constants compose with JIT, lazy branches and ordinary reverse AD."""
import importlib.util
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

root = Path(sys.argv[1])


def load(name):
    spec = importlib.util.spec_from_file_location(name, root / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cases = load("expected").CASES
for x64 in (False, True):
    # Importing Float64 modules enables x64; reset it after loading each case
    # to exercise Float32 both alone and beside a Float64 consumer.
    for name, precision, xs, expected in cases:
        if not x64 and precision == "Float64":
            continue
        module = load(name + "_" + precision)
        jax.config.update("jax_enable_x64", x64)
        dtype = np.float32 if precision == "Float32" else np.float64
        result_dtype = np.float32 if name == "runtime" else dtype
        f = module.kernel
        compiled = jax.jit(f)
        conditional = jax.jit(lambda x, take: jax.lax.cond(take, f, lambda y: y, x))
        for x, value in zip(xs, expected):
            x = jnp.asarray(x, dtype=dtype)
            for call in (f, compiled):
                got = call(x)
                np.testing.assert_array_equal(got, value)
                assert got.dtype == result_dtype, (name, got.dtype)
            if name != "runtime":  # its explicit cast intentionally changes Float64
                np.testing.assert_array_equal(conditional(x, True), value)
                np.testing.assert_array_equal(conditional(x, False), x)
            if np.isfinite(x):
                gradient = (float(x < 0) if name in ("typed_inf", "ordinary") else
                            0.0 if name == "direct" else
                            float(x > 0) if name == "finite" else 1.0)
                got = jax.jit(jax.grad(f))(x)
                np.testing.assert_array_equal(got, gradient)
                assert got.dtype == dtype

    for precision, dtype in (("Float32", np.float32), ("Float64", np.float64)):
        if not x64 and precision == "Float64":
            continue
        module = load("ragged_" + precision)
        jax.config.update("jax_enable_x64", x64)
        equation_counts = []
        for raw in ([], [[]], [[], [-1, 2], [-3]], [[-1, 2, -3]] * 19):
            rows = [np.asarray(row, dtype=dtype) for row in raw]
            before = [row.copy() for row in rows]
            prepared = module.prepare_data(rows=rows)
            f = lambda a: module.kernel(a, **prepared)
            a = jnp.asarray(2, dtype=dtype)
            value, grad = jax.jit(jax.value_and_grad(f))(a)
            reference = sum(min(0, x) for row in raw for x in row)
            np.testing.assert_array_equal(value, 2 * reference)
            np.testing.assert_array_equal(grad, reference)
            assert value.dtype == grad.dtype == dtype
            for row, original in zip(rows, before):
                np.testing.assert_array_equal(row, original)
            if len(raw) >= 3:
                equation_counts.append(len(jax.make_jaxpr(jax.value_and_grad(f))(a).jaxpr.eqns))
        # Diagnostic support for the unchanged emitted body checked in Julia.
        print(precision, "ragged first-gradient equation counts:", equation_counts)

print("static conversions: native values, JIT/cond, first derivatives, dtypes, empty/ragged inputs and bounded traces passed")
