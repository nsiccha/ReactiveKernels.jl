"""Run with: python examples/jax_centering.py charted.py

`charted.py` is `jax_source(built, plan; cells)` of the grouped regression in
docs/src/jax-centering.md. Its density takes the centering of `z` as `chart`.
"""
import importlib.util
import sys

import jax
import jax.numpy as jnp
import numpy as np


def rechart(module, q, chart, new, prepared):
    """Move `q` from `chart` to `new` at the same model point.

    Returns the new coordinates and the change of `log_density`.
    """
    ends = module.endpoints(q, chart, **prepared)
    layout = module.parameters(prepared)
    shift = 0.0
    for cell in module.CELLS:
        name = cell["name"]
        entry = layout[name]
        block = slice(entry["start"], entry["stop"])
        # An endpoint in the packed order of its block, Julia's column-major order.
        loc, ls = (jnp.ravel(jnp.broadcast_to(ends[name][key], entry["dims"]), order="F")
                   for key in ("location", "log_scale"))
        c, c_new = chart[name], new[name]
        q = q.at[block].set(c_new * loc + jnp.exp(c_new * ls) * (q[block] - c * loc) * jnp.exp(-c * ls))
        shift = shift + jnp.sum((c - c_new) * ls)
    return q, shift


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("charted", sys.argv[1])
    charted = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(charted)

    rng = np.random.default_rng(1)
    J, K, N = 50, 3, 400
    prepared = charted.prepare_data(J=J, K=K, X=rng.normal(size=(J, K)),
                                    g=rng.integers(1, J + 1, size=N), y=rng.normal(size=N))
    q = jnp.asarray(0.1 * np.sin(np.arange(1, charted.dimension(prepared) + 1)))

    traces = []

    def density(q, chart, prepared):
        traces.append(None)
        return charted.log_density(q, chart, **prepared)

    step = jax.jit(jax.value_and_grad(density))
    for c in (0.0, 0.5, 1.0):
        step(q, {"z": c}, prepared)
    assert len(traces) == 1, "a new chart value traced the density again"

    chart, new = {"z": 0.5}, {"z": 1.0}
    value, gradient = step(q, chart, prepared)
    q_new, shift = rechart(charted, q, chart, new, prepared)
    value_new, gradient_new = step(q_new, new, prepared)
    np.testing.assert_allclose(value + shift, value_new, rtol=1e-12)
    np.testing.assert_allclose(charted.to_model(q_new, new, **prepared),
                               charted.to_model(q, chart, **prepared), rtol=1e-12, atol=1e-12)

    # Move the stored gradient without evaluating the density: pull it back
    # through the inverse map. Its shift reads log_tau, so it is pulled back too.
    _, pullback = jax.vjp(lambda r: rechart(charted, r, new, chart, prepared), q_new)
    (moved,) = pullback((gradient, jnp.asarray(-1.0)))
    np.testing.assert_allclose(moved, gradient_new, rtol=1e-9, atol=1e-9)
    print("One compile served three charts; re-charted values and gradients agree.")
