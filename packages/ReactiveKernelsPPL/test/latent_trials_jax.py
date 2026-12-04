"""Binomial trials read from integer state in emitted JAX (test_latent_trials.jl)."""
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


def binomial(k, n, p):
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    value = (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
             + k * np.log(p) + (n - k) * np.log1p(-p))
    return np.where(k <= n, value, -np.inf)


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


# `lam ~ Gamma(2, 2)`, `p ~ Beta(2, 2)`, `N ~ Poisson(lam)`,
# `detections .~ Binomial.(N, p)`: one site's repeated detections.
m = model("abundance")
u = np.array([np.log(6.0), 0.2])
lam, p = 6.0, expit(0.2)
# Gamma(2, scale 2) and Beta(2, 2) priors plus the exp and logistic Jacobians.
prior = (np.log(lam) - lam / 2 - np.log(4.0) + np.log(6.0) + np.log(p) + np.log1p(-p)
         + u[0] + np.log(p) + np.log1p(-p))
inventories = {}
for n in (0, 3, 40):
    detections = np.arange(n) % 4
    data = m.prepare_data(detections=detections)
    for N in (5, 9):
        value, gradient = jax.jit(jax.value_and_grad(m.log_density))(u, {"N": N}, **data)
        expected = prior + poisson(N, lam) + np.sum(binomial(detections, N, p))
        np.testing.assert_allclose(value, expected, rtol=1e-12)
        # d/du1 through lam = exp(u1); d/du2 through p = logistic(u2).
        dlam = (1 / lam - 0.5 + N / lam - 1) * lam + 1
        k = np.sum(detections)
        dp = ((1 / p - 1 / (1 - p)) + k / p - (n * N - k) / (1 - p)) * p * (1 - p) + 1 - 2 * p
        np.testing.assert_allclose(gradient, [dlam, dp], rtol=1e-10, atol=1e-12)
    if n > 0:
        # One animal fewer than the largest detection is impossible.
        below = int(np.max(detections)) - 1
        assert np.isneginf(jax.jit(m.log_density)(u, {"N": below}, **data))
    inventories[n] = equations(jax.make_jaxpr(m.log_density)(u, {"N": 5}, **data))
assert inventories[40] < 2 * inventories[3], inventories
print("latent-count trials JAX: values, gradients, -Inf below a detection and length",
      "rebinding passed; trace equation counts", inventories)

# The same model with one count per site in a plate.
m = model("sites")
inventories = {}
for n in (0, 3, 40):
    detections = np.arange(n) % 4
    counts = detections + np.arange(n) % 3
    # A latent plate over an observation's axis takes its cell count as the
    # internal input `_rkppl_cells_N`, for every latent so placed (todo `1qx4wgw`).
    data = m.prepare_data(detections=detections, _rkppl_cells_N=n)
    value, gradient = jax.jit(jax.value_and_grad(m.log_density))(u, {"N": counts}, **data)
    expected = (prior + np.sum(poisson(counts, lam))
                + np.sum(binomial(detections, counts, p)))
    np.testing.assert_allclose(value, expected, rtol=1e-12)
    dlam = (1 / lam - 0.5 + (np.sum(counts) / lam - n)) * lam + 1
    k = np.sum(detections)
    dp = ((1 / p - 1 / (1 - p)) + k / p - (np.sum(counts) - k) / (1 - p)) * p * (1 - p) + 1 - 2 * p
    np.testing.assert_allclose(gradient, [dlam, dp], rtol=1e-10, atol=1e-12)
    if n > 0:
        # The last site detects 2 (n = 3) or 3 (n = 40) animals; one fewer counted is impossible.
        low = counts.copy()
        low[-1] = detections[-1] - 1
        assert detections[-1] > 0 and np.isneginf(jax.jit(m.log_density)(u, {"N": low}, **data))
    inventories[n] = equations(jax.make_jaxpr(m.log_density)(u, {"N": counts}, **data))
assert inventories[40] < 2 * inventories[3], inventories
print("per-site count trials JAX: values, gradients and length rebinding passed;",
      "trace equation counts", inventories)
