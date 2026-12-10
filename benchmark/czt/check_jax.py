"""Run against modules emitted by check_integration.jl, in the given directory."""
import importlib.util
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def load(name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(sys.argv[1]) / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def matrix(m, n, phase, step):
    k, j = np.arange(m), np.arange(n)
    return np.exp(1j * k * (phase + j[:, None] * step))


module = load("czt")
if len(sys.argv) == 2 or "values" in sys.argv[2:]:
    checks = 0
    for m in (0, 1, 7, 11):
        for n in (0, 1, 5, 13):
            prepared = module.prepare_data(n=n)
            values = jax.jit(lambda x, xi, a, h: module.values(x, xi, a, h, **prepared))
            derivative = jax.jit(jax.value_and_grad(
                lambda x, xi, a, h: module.loss(x, xi, a, h, **prepared), argnums=(0, 1, 2, 3)))
            for phase in (0.0, 0.7, -9.6):
                for step in (-0.43, 0.0, 0.17, 7.3):
                    c = np.sin(np.arange(1, m + 1)) + 1j * np.cos(np.arange(1, m + 1))
                    A = matrix(m, n, phase, step)
                    y = A @ c
                    actual = values(c.real, c.imag, phase, step)
                    np.testing.assert_allclose(actual[0] + 1j * actual[1], y, rtol=2e-10, atol=2e-10)
                    value, gradients = derivative(c.real, c.imag, phase, step)
                    dc = 2 * A.conj().T @ y
                    da = 1j * A * np.arange(m)
                    expected = (dc.real, dc.imag, 2 * np.vdot(y, da @ c).real,
                                2 * np.vdot(y, (np.arange(n)[:, None] * da) @ c).real)
                    np.testing.assert_allclose(value, np.vdot(y, y).real, rtol=2e-10, atol=2e-10)
                    for actual, reference in zip(gradients, expected):
                        np.testing.assert_allclose(actual, reference, rtol=2e-9, atol=2e-8)
                    checks += 6
    print("JAX complex-vector value and derivative checks:", checks)

# Count reachable trace equations, including loop/conditional bodies. Backend
# executable shapes may differ; increasing data lengths must not clone bodies.
def inventory(closed):
    counts = {}
    def walk(value):
        if hasattr(value, "eqns"):
            for equation in value.eqns:
                key = str(equation.primitive)
                counts[key] = counts.get(key, 0) + 1
                for param in equation.params.values():
                    walk(param)
        elif hasattr(value, "jaxpr"):
            walk(value.jaxpr)
        elif isinstance(value, (tuple, list)):
            for part in value:
                walk(part)
        elif isinstance(value, dict):
            for part in value.values():
                walk(part)
    walk(closed)
    return counts


if len(sys.argv) == 2 or "structure" in sys.argv[2:]:
    inventories = []
    for m, n in ((7, 13), (127, 257)):
        prepared = module.prepare_data(n=n)
        f = lambda x, xi, a, h: module.loss(x, xi, a, h, **prepared)
        inputs = (jnp.zeros(m), jnp.zeros(m), 0.7, -0.43)
        inventories.append((inventory(jax.make_jaxpr(f)(*inputs)),
                            inventory(jax.make_jaxpr(jax.grad(f, argnums=(0, 1, 2, 3)))(*inputs))))
    assert inventories[0] == inventories[1], inventories
    assert inventories[0][0].get("scan", 0) > 0, inventories
    print("Reachable trace equation counts, primal/reverse:",
          [(sum(p.values()), sum(r.values())) for p, r in inventories])

if len(sys.argv) == 2 or "frozen" in sys.argv[2:]:
    frozen = load("czt_frozen")
    for m, n in ((0, 5), (7, 0), (1, 1), (7, 13)):
        template = np.zeros(m, dtype=np.complex128)
        c = np.sin(np.arange(m)) + 1j * np.cos(np.arange(m))
        first = frozen.prepare_data(template=template, phase=0.7, step=-0.43, n=n)
        second = frozen.prepare_data(template=template, phase=-1.3, step=0.0, n=n + 2)
        assert "p" in first and "p" in second, "plan must be computed during preparation"
        apply = jax.jit(frozen.kernel)
        retained = apply(c, **first)
        np.testing.assert_allclose(retained, matrix(m, n, 0.7, -0.43) @ c, atol=2e-10)
        np.testing.assert_allclose(apply(2*c, **first), 2*retained, atol=2e-10)
        np.testing.assert_allclose(apply(c, **second), matrix(m, n+2, -1.3, 0) @ c, atol=2e-10)
        np.testing.assert_allclose(apply(c, **first), retained, atol=2e-10)
        assert np.all(template == 0)
    print("JAX frozen preparation, rebinding and retained results: passed")
