"""Poisson and NegativeBinomial integer state in emitted JAX (test_count_parameters.jl)."""
import importlib.util
import sys
from pathlib import Path

import jax
import numpy as np
from scipy.special import expit, gammaln

jax.config.update("jax_enable_x64", True)


def model(name):
    spec = importlib.util.spec_from_file_location(name, Path(sys.argv[1]) / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normal(x, m, s):
    return -0.5 * ((x - m) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)


def poisson(k, lam):
    return k * np.log(lam) - lam - gammaln(k + 1)


def equations(closed):
    graph = getattr(closed, "jaxpr", closed)
    count = len(graph.eqns)
    for equation in graph.eqns:
        for value in equation.params.values():
            for child in value if isinstance(value, (tuple, list)) else (value,):
                if hasattr(child, "jaxpr") or hasattr(child, "eqns"):
                    count += equations(child)
    return count


# `lam ~ Gamma(2, 1)`, `k ~ Poisson(lam)`, `y .~ Normal.(k, 1)`.
m = model("scalar")
y = np.array([1.2, 2.1])
data = m.prepare_data(y=y)
u = np.array([0.4])
lam = np.exp(0.4)
for k in (0, 3, 40):
    value, gradient = jax.jit(jax.value_and_grad(m.log_density))(u, {"k": k}, **data)
    expected = np.log(lam) - lam + poisson(k, lam) + np.sum(normal(y, k, 1.0)) + 0.4
    np.testing.assert_allclose(value, expected, rtol=1e-12)
    np.testing.assert_allclose(gradient, [2 + k - 2 * lam], rtol=1e-10)
assert np.isneginf(jax.jit(m.log_density)(u, {"k": -1}, **data))
print("Poisson JAX: values and ordinary gradients passed")

# `p ~ Beta(2, 3)`, `k ~ NegativeBinomial(r, p)`, `y ~ Normal(k, 1)`.
m = model("negative_binomial")
data = m.prepare_data(r=2.5, y=3.4)
u = np.array([-0.3])
p = expit(-0.3)
for k in (0, 4, 25):
    value, gradient = jax.jit(jax.value_and_grad(m.log_density))(u, {"k": k}, **data)
    expected = (np.log(12.0) + np.log(p) + 2 * np.log1p(-p)
                + gammaln(k + 2.5) - gammaln(2.5) - gammaln(k + 1)
                + 2.5 * np.log(p) + k * np.log1p(-p)
                + normal(3.4, k, 1.0) + np.log(p) + np.log1p(-p))
    np.testing.assert_allclose(value, expected, rtol=1e-12)
    np.testing.assert_allclose(
        gradient, [p * (1 - p) * (3.5 / p - (k + 2) / (1 - p)) + 1 - 2 * p], rtol=1e-10)
print("NegativeBinomial JAX: values and ordinary gradients passed")

# `c[axes(x, 1)] .~ Poisson.(exp.(a .+ b .* x))`, `y .~ Normal.(c, 0.5)`.
m = model("arrays")
inventories = {}
u = np.array([0.2, 0.6])
for n in (0, 3, 40):
    x = np.linspace(-1.0, 1.0, n)
    c = np.arange(n) % 5
    y = c + 0.25
    data = m.prepare_data(x=x, y=y)
    value, gradient = jax.jit(jax.value_and_grad(m.log_density))(u, {"c": c}, **data)
    eta = u[0] + u[1] * x
    expected = (normal(u[0], 0, 1) + normal(u[1], 0, 1)
                + np.sum(poisson(c, np.exp(eta))) + np.sum(normal(y, c, 0.5)))
    np.testing.assert_allclose(value, expected, rtol=1e-12)
    residual = c - np.exp(eta)
    np.testing.assert_allclose(
        gradient, [-u[0] + np.sum(residual), -u[1] + np.sum(residual * x)], rtol=1e-10, atol=1e-12)
    inventories[n] = equations(jax.make_jaxpr(m.log_density)(u, {"c": c}, **data))
assert inventories[40] < 2 * inventories[3], inventories
print("Poisson array JAX: values, gradients and length rebinding passed;",
      "trace equation counts", inventories)
