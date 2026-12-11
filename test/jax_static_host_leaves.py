"""Strings in the prepared data cross `jax.jit` as static host values."""
import copy
import importlib.util
import os
import pickle
import sys

import jax
import numpy as np

directory = sys.argv[1]
sys.path.insert(0, directory)
from cases import CASES


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(directory, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    # Registered, as an imported module is, so pickle finds its classes.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def caller(module, call):
    if call == "dynamic":
        return lambda x, control, prepared: module.kernel(x, control, **prepared)
    return lambda x, control, prepared: module.kernel(x, **prepared)


def leaves_are_numeric(prepared):
    # No leaf JAX would have to hold as an array is a string or an object.
    for leaf in jax.tree.leaves(prepared):
        assert np.asarray(leaf).dtype.kind in "biufc", (type(leaf), leaf)


modules, traces = {}, {}
for name, call, x, control, raw, expected, gx, gc in CASES:
    if name not in modules:
        module = load(name)
        f = caller(module, call)

        def counted(x, control, prepared, f=f, name=name):
            traces[name] = traces.get(name, 0) + 1
            return f(x, control, prepared)

        modules[name] = (module, f, jax.jit(counted),
                         jax.jit(jax.value_and_grad(f, argnums=(0, 1))))
    module, f, jitted, joint = modules[name]
    before = copy.deepcopy(raw)
    prepared = module.prepare_data(**raw)
    leaves_are_numeric(prepared)
    # The prepared data as one jitted argument, and spread as keyword
    # arguments of a jitted function (the snag's call).
    np.testing.assert_allclose(jitted(x, control, prepared), expected, rtol=1e-12, atol=1e-12)
    if call == "dynamic":
        spread = jax.jit(lambda x, control, **p: module.kernel(x, control, **p))(x, control, **prepared)
    else:
        spread = jax.jit(lambda x, **p: module.kernel(x, **p))(x, **prepared)
    np.testing.assert_allclose(spread, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f(x, control, prepared), expected, rtol=1e-12, atol=1e-12)
    value, (dx, dc) = joint(x, control, prepared)
    np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dx, gx, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dc, gc, rtol=1e-12, atol=1e-12)
    # Placed on a device, pickled and copied, the prepared data still serve.
    for moved in (jax.device_put(prepared), pickle.loads(pickle.dumps(prepared)),
                  copy.deepcopy(prepared)):
        np.testing.assert_allclose(jitted(x, control, moved), expected, rtol=1e-12, atol=1e-12)
    # `prepare_data` leaves the raw data as they were.
    assert pickle.dumps(before) == pickle.dumps(raw), name

# Three label sets: new numbers at the same labels and shapes reuse the trace,
# new labels (static metadata) and new shapes trace again.
for name, count in traces.items():
    assert count <= 3, (name, count)

# Changing the numbers, the control and `x` at the same labels and shapes
# traces once; new labels at the same shapes trace once more; preparing the
# same labels again reuses that trace.
module = load("framed")
seen = []


def framed(x, prepared):
    seen.append(1)
    return module.kernel(x, **prepared)


g = jax.jit(framed)
x = np.array([1.0, 2.0])
for labels, weights, control, expected_traces in (
        (["a", "b"], [3.0, 4.0], 1.5, 1),
        (["a", "b"], [5.0, -1.0], -0.5, 1),
        (["c", "d"], [5.0, -1.0], -0.5, 2),
        (["c", "d"], [3.0, 4.0], 1.5, 2)):
    prepared = module.prepare_data(control=control,
                                   data={"weights": np.array(weights), "labels": labels})
    np.testing.assert_allclose(g(x, prepared), 5.0 + control + sum(weights), rtol=1e-12)
    assert len(seen) == expected_traces, (labels, weights, len(seen))

# A prepared string value reads as the value it was, and cannot be changed.
prepared = module.prepare_data(control=1.5, data={"weights": np.array([3.0, 4.0]),
                                                  "labels": ["a", "b"]})
labels = prepared["fc"][1][1] if "fc" in prepared else prepared["data"][1]
assert isinstance(labels, np.ndarray) and list(labels) == ["a", "b"], labels
try:
    labels[0] = "z"
    raise AssertionError("a static label array was written")
except ValueError:
    pass

print("STATIC-HOST-LEAVES-OK", len(CASES), "native value/gradient cases")
