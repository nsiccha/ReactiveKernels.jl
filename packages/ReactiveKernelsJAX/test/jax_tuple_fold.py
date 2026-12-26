"""Emitted tuple sum/prod folds: native values and AD; runtime-array reductions stay bounded."""
from collections import Counter
import importlib.util
from pathlib import Path
import sys
import jax
import numpy as np

root = Path(sys.argv[1])
def load(name):
    spec = importlib.util.spec_from_file_location(name, root / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

# The emitted operations follow Julia's fold order from `init`: run one by one
# they give the native value exactly. A compiled executable may contract a
# multiply and add into one rounding, so it agrees to within that.
for name, xs, values, gradients in load("cases").CASES:
    m = load(name)
    f = jax.jit(jax.value_and_grad(m.kernel))
    for x, value, gradient in zip(xs, values, gradients):
        assert float(m.kernel(x)) == value, (name, x, float(m.kernel(x)), value)
        got, grad = f(x)
        np.testing.assert_allclose((got, grad), (value, gradient), rtol=2e-15, err_msg=name)

# Int8 elements widen before they combine (int8 arithmetic gives -84 and -56).
for name in ("small_sum", "small_prod"):
    value, grad = jax.jit(jax.value_and_grad(load(name).kernel))(1.5, np.int64(100))
    np.testing.assert_array_equal((value, grad), (300.0, 200.0))

def walk(x):
    if hasattr(x, "eqns"):
        for e in x.eqns:
            yield e.primitive.name
            for child in e.params.values():
                yield from walk(child)
    elif hasattr(x, "jaxpr"):
        yield from walk(x.jaxpr)
    elif isinstance(x, (list, tuple)):
        for child in x:
            yield from walk(child)
    elif isinstance(x, dict):
        for child in x.values():
            yield from walk(child)

# Runtime-array reductions, and folds of a cell's fixed tuple across the
# cells, trace the same program for any data length.
inventories = {}
for name, n, v, value, gradient in load("vector_cases").CASES:
    m = load(name)
    v = np.asarray(v, dtype=np.float64)
    got, grad = jax.jit(jax.value_and_grad(m.kernel))(1.7, v)
    np.testing.assert_allclose((got, grad), (value, gradient), rtol=1e-14, err_msg=f"{name} {n}")
    inventories[name, n] = Counter(walk(jax.make_jaxpr(jax.value_and_grad(m.kernel))(1.7, v)))
for name in ("vector_folds", "cell_folds"):
    assert inventories[name, 3] == inventories[name, 19], (name, inventories)
print("tuple folds: native values/AD, widening, empty init and bounded runtime reductions passed")
