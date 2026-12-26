"""Actual emitted conversions: checked errors, native values/AD and padded guards."""
from collections import Counter
import importlib.util
import logging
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

def fails(f, *args):
    logger = logging.getLogger("jax._src.debugging")
    previous = logger.disabled
    logger.disabled = True
    try:
        jax.block_until_ready(f(*args))
    except Exception as e:
        assert "InexactError" in str(e), e
    else:
        raise AssertionError("missing InexactError")
    finally:
        logger.disabled = previous

for name, valid, expected, gradients, invalid in load("cases").CASES:
    m = load(name)
    f = jax.jit(jax.value_and_grad(m.kernel))
    for x, value, gradient in zip(valid, expected, gradients):
        got, grad = f(1.7, x)
        np.testing.assert_allclose(got, value, rtol=2e-15)
        np.testing.assert_allclose(grad, gradient, rtol=2e-15)
    for x in invalid:
        fails(f, 1.7, x)
    if name == "Bool_scalar":
        assert jax.jit(m.converted)(1.7, 1.).dtype == np.bool_

for name, good, bad in (("bool_integer", np.int64(1), np.int64(2)),
                        ("small_integer", np.int64(255), np.int64(-1)),
                        ("signed_integer", np.uint64(3), np.uint64(2**63))):
    f = jax.jit(jax.value_and_grad(load(name).kernel))
    np.testing.assert_allclose(f(1.7, good), (1.7 * good, good))
    fails(f, 1.7, bad)

rows = load("rows")
lazy = load("lazy")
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

inventories = []
for n in (3, 19):
    raw = [[], [1., 2.]] + [[3.] for _ in range(n - 2)]
    padded, lengths = rows.pad_ragged(raw)
    padded[np.arange(padded.shape[1]) >= lengths[:, None]] = 2.5
    f = jax.jit(jax.value_and_grad(rows.kernel))
    value, gradient = f(1.7, padded, lengths)
    expected = sum(map(sum, raw))
    np.testing.assert_allclose((value, gradient), (1.7 * expected, expected))
    inventories.append(Counter(walk(jax.make_jaxpr(jax.value_and_grad(rows.kernel))(1.7, padded, lengths))))
assert inventories[0] == inventories[1], inventories
for raw in ([], [[], []]):
    padded, lengths = rows.pad_ragged(raw)
    np.testing.assert_array_equal(jax.jit(jax.value_and_grad(rows.kernel))(1.7, padded, lengths), (0., 0.))
padded, lengths = rows.pad_ragged([[2.5]])
fails(jax.jit(rows.kernel), 1.7, padded, lengths)
np.testing.assert_allclose(jax.jit(jax.value_and_grad(lazy.kernel))(1.7, np.array([-2.5, 1., 2.])), (5.1, 3.))
fails(jax.jit(lazy.kernel), 1.7, np.array([-2.5, 1.5]))
np.testing.assert_allclose(jax.jit(load("default").kernel)(1.7, 2.), (3.4,))
np.testing.assert_allclose(jax.jit(load("pair").pair)(3.), (6., 9.))
print("checked conversions: native values/AD, errors, lazy/padded/empty lanes and bounded traces passed")
