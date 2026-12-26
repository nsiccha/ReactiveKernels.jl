"""Named-tuple inputs of `jax_source` functions given by field name.

Each call by name must equal the call in field order, eager and jitted; names
that are not the record's are refused (test_jax_record_inputs.jl).
"""
import importlib.util
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(sys.argv[1]) / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def same(f, by_name, in_order, expected=None):
    for call in (f, jax.jit(f)):
        value = call(*in_order)
        np.testing.assert_array_equal(call(*by_name), value)
        if expected is not None:
            np.testing.assert_allclose(value, expected, rtol=1e-14)


def refused(f, *args, says):
    for call in (f, jax.jit(f)):
        try:
            call(*args)
        except ValueError as error:
            assert says in str(error), error
        else:
            raise AssertionError("accepted: %r" % (args,))


q, w = np.array([0.3, -0.2, 0.5]), np.array([1.0, 2.0, -0.5])
record = load("record").lp
expected = np.sum(w * q - 0.7 * 3 * q * q)
same(record, (q, {"scale": 0.7, "w": w, "n": 3}), (q, (0.7, w, 3)), expected)
# In any order, and from any mapping.
same(record, (q, {"n": 3, "w": w, "scale": 0.7}), (q, (0.7, w, 3)), expected)
np.testing.assert_allclose(
    record(q, types.MappingProxyType({"n": 3, "w": w, "scale": 0.7})), expected, rtol=1e-14)

# The gradient with respect to a record has the form the record was given in.
by_name = {"n": 3.0, "w": w, "scale": 0.7}
g = jax.jit(jax.grad(record, argnums=1))(q, by_name)
assert set(g) == set(by_name), g
np.testing.assert_allclose(g["w"], q, rtol=1e-14)
np.testing.assert_allclose(g["scale"], -3 * np.sum(q * q), rtol=1e-14)
np.testing.assert_allclose(jax.grad(record, argnums=1)(q, (0.7, w, 3.0))[1], q, rtol=1e-14)
# A batch over one named field.
scales = np.array([0.7, 1.4])
batch = jax.vmap(record, in_axes=(None, {"scale": 0, "w": None, "n": None}))(
    q, {"scale": scales, "w": w, "n": 3})
np.testing.assert_allclose(batch, [np.sum(w * q - s * 3 * q * q) for s in scales], rtol=1e-14)

# Names at one level, at both, or at none.
nested = load("nested").lp
qn, inner = np.array([0.3, -0.2, 0.5, 1.1]), (np.array([1.0, -2.0, 0.5, 4.0]), np.array([3, 1, 2, 2]))
inner_by_name = {"at": inner[1], "w": inner[0]}
for control in ({"scale": 0.7, "inner": inner_by_name}, {"scale": 0.7, "inner": inner}, (0.7, inner_by_name)):
    same(nested, (qn, control), (qn, (0.7, inner)))

# A record with no array field.
scalars = load("scalars").lp
same(scalars, (q, {"n": 2, "scale": 0.5}), (q, (0.5, 2)), np.sum(q))

# Named tuples in a tuple and in a struct; names that are no Python identifiers.
held = load("held").lp
q2, values = np.array([0.3, 0.7]), np.array([1.0, -2.0])
named = {"a$b": values, "class": 0.5}
same(held, (q2, (named, 2.0), (3.0, named)), (q2, ((0.5, values), 2.0), (3.0, (0.5, values))),
     float(sys.argv[2]))

# A named-tuple result is a dict: it can be the next call's input.
step = load("step").step
state = {"at": np.array([1.0, 2.0]), "size": 0.5}
for call in (step, jax.jit(step)):
    twice = call(call(state))
    np.testing.assert_allclose(twice["at"], [0.125, 0.25], rtol=1e-14)
    np.testing.assert_allclose(twice["size"], 0.125, rtol=1e-14)

fields = "expected the fields (scale, w, n)"
refused(record, q, {"scale": 0.7, "w": w}, says=fields + "; missing: n")
refused(record, q, {"scale": 0.7, "w": w, "n": 3, "m": 1}, says=fields + "; unknown: m")
refused(record, q, {"scale": 0.7, "v": w, "n": 3}, says=fields + "; missing: w; unknown: v")
refused(record, q, (0.7, w), says=fields + ", got 2 values")
refused(nested, qn, {"scale": 0.7, "inner": {"w": inner[0]}}, says="expected the fields (w, at); missing: at")
print("ok")
