"""Execution checks for the modules emitted by test_only_source.jl."""
import importlib
import logging
import jax
import jax.numpy as jnp
import numpy as np

modules = [importlib.import_module(f"single_{i}") for i in range(1, 11)]
# Default jax_source WANT is a one-element tuple of output ports.
for module in modules:
    emitted = module.kernel
    module.kernel = lambda *args, _emitted=emitted, **kwargs: _emitted(*args, **kwargs)[0]
logging.getLogger("jax._src.debugging").setLevel(logging.CRITICAL)
checks = 0


def same(got, expected):
    global checks
    if np.asarray(got).dtype.kind in "biu":
        np.testing.assert_array_equal(got, expected)
    else:
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    checks += 1


def rejected(call):
    global checks
    try:
        value = call()
        jax.block_until_ready(value)
    except Exception as error:
        assert "must contain exactly 1 element" in str(error), str(error)
        checks += 1
    else:
        raise AssertionError("only accepted a non-singleton collection")


for i, dtype, value in ((0, np.float64, 1.2), (1, np.float32, 1.25),
                        (2, np.int64, 2**63 - 1), (3, np.bool_, True),
                        (4, np.float64, -3.4), (6, np.float64, 1.2)):
    for call in (modules[i].kernel, jax.jit(modules[i].kernel)):
        u = np.asarray([value], dtype=dtype)
        expected = 2 * value if i == 4 else value
        same(call(u), expected)
        for n in (0, 2, 17):
            rejected(lambda: call(np.full(n, value, dtype=dtype)))
    if dtype in (np.float32, np.float64):
        same(jax.jit(jax.grad(modules[i].kernel))(u), [2.0 if i == 4 else 1.0])

for call in (modules[5].kernel, jax.jit(modules[5].kernel)):
    for n in (0, 1, 2, 17):
        u = np.full(n, 1.2)
        same(call(u, False), 3.0)
        same(jax.jit(jax.grad(modules[5].kernel))(u, False), np.zeros(n))
        if n == 1:
            same(call(u, True), 1.2)
        else:
            rejected(lambda: call(u, True))

for call in (modules[7].kernel, jax.jit(modules[7].kernel)):
    same(call(np.asarray([[2.5]])), 2.5)
    for shape in ((0, 3), (2, 1), (1, 17)):
        rejected(lambda: call(np.ones(shape)))
same(jax.jit(jax.grad(modules[7].kernel))(np.asarray([[2.5]])), [[1.0]])

for i in (8, 9):
    module = modules[i]
    for rows in ([], [[1.2]], [[1.2], [-0.5]]):
        values, lengths = module.pad_ragged(rows)
        for call in (module.kernel, jax.jit(module.kernel)):
            same(call(2.0, values, lengths), 2 * sum(map(sum, rows)))
        same(jax.jit(jax.grad(module.kernel))(2.0, values, lengths), sum(map(sum, rows)))
    for rows in ([[1.2, 2.3]], [[1.2], [2.3, 3.4]]):
        values, lengths = module.pad_ragged(rows)
        rejected(lambda: jax.jit(module.kernel)(2.0, values, lengths))

values, lengths = modules[9].pad_ragged([[], [1.2]])
same(jax.jit(modules[9].kernel)(2.0, values, lengths), 4.4)
same(jax.jit(jax.grad(modules[9].kernel))(2.0, values, lengths), 2.2)
values, lengths = modules[8].pad_ragged([[], [1.2]])
rejected(lambda: jax.jit(modules[8].kernel)(2.0, values, lengths))

host = importlib.import_module("single_host")
host_kernel = host.kernel
host.kernel = lambda *args, **kwargs: host_kernel(*args, **kwargs)[0]
for value in (1.2, -3.4):
    data = host.prepare_data(u=np.asarray([value]))
    same(jax.jit(host.kernel)(2.0, **data), 2 * value)
    same(jax.jit(jax.grad(host.kernel))(2.0, **data), value)
for n in (0, 2, 17):
    rejected(lambda: jax.jit(host.kernel)(2.0, **host.prepare_data(u=np.ones(n))))

print(f"JAX singleton execution: {checks} checks passed")
