"""One exported module serves changed prepared arrays and dynamic controls."""
import importlib.util
import os
import sys

import jax
import numpy as np

directory = sys.argv[1]
sys.path.insert(0, directory)
from cases import CASES


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(directory, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compiled(module, dynamic):
    def call(x, control, prepared):
        if dynamic:
            return module.kernel(x, control, **prepared)
        return module.kernel(x, **prepared)

    return call, jax.jit(jax.value_and_grad(call, argnums=(0, 1)))


modules = {}
for name, dynamic, x, control, raw, expected, gx, gc in CASES:
    if name not in modules:
        module = load(name)
        modules[name] = (module,) + compiled(module, dynamic)
    module, call, joint = modules[name]
    before = jax.tree.map(lambda a: np.array(a, copy=True), raw)
    prepared = module.prepare_data(data=raw)
    assert "control" not in prepared, (name, prepared.keys())
    value, (dx, dc) = joint(x, control, prepared)
    np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dx, gx, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dc, gc, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(call(x, control, prepared), expected, rtol=1e-12, atol=1e-12)
    for original, after in zip(jax.tree.leaves(before), jax.tree.leaves(raw)):
        np.testing.assert_array_equal(original, after)


def regions(jaxpr):
    jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
    if isinstance(jaxpr, (tuple, list)):
        return sum((regions(item) for item in jaxpr), [])
    if not hasattr(jaxpr, "eqns"):
        return []
    result = []
    for eqn in jaxpr.eqns:
        result.append(eqn.primitive.name)
        for value in eqn.params.values():
            result.extend(regions(value))
    return result


# Inspect primal and ordinary reverse traces: larger data still has a loop,
# including its reachable bodies, rather than one copied body per element.
for name in ("mixed", "mixed_direct", "nested_sum", "unpacked", "unpacked_record"):
    module, call, _ = modules[name]
    inventories = []
    for modes in ([2, 3], [4, 8]):
        raw = {"inner": {"counts": np.array(modes)}} if name == "nested_sum" else {"modes": np.array(modes)}
        prepared = module.prepare_data(data=raw)
        trace = jax.make_jaxpr(jax.value_and_grad(call, argnums=(0, 1)))(np.ones(32), 0.5, prepared)
        names = regions(trace)
        assert "scan" in names, (name, names)
        inventories.append(len(names))
    assert inventories[0] == inventories[1], (name, inventories)

# A reduction used only in arithmetic remains traced: changing data values at
# the same shape and changing control reuse the same compiled function.
module = modules["arithmetic"][0]
traces = []


def arithmetic(x, control, prepared):
    traces.append(1)
    return module.kernel(x, control, **prepared)


f = jax.jit(arithmetic)
for modes, control in (([2, 3], 0.25), ([1, 4], 1.5)):
    prepared = module.prepare_data(data={"modes": np.array(modes)})
    np.testing.assert_allclose(f(np.ones(32), control, prepared), 32 + np.prod(modes) * control)
assert len(traces) == 1, traces

print("MIXED-RECORDS-OK", len(CASES), "native value/gradient cases")
