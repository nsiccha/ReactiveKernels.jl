"""One label's cells against the native sums, for every label and in a map."""
import contextlib
import io
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])
import partition_case as case
import partition_passed, partition_prepared, partition_roots, partition_roots_passed
import partition_single, partition_single_passed, partition_slopes
import partition_recorded, partition_recorded_passed, partition_selective, partition_selective_passed
import partition_tables, partition_varying


def fails(text, f, *args, **kwargs):
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            jax.block_until_ready(f(*args, **kwargs))
            jax.effects_barrier()
    except Exception as error:
        assert text in str(error), error
    else:
        raise AssertionError("accepted: " + text)


q, labels, scale = jnp.array(case.q), jnp.array(case.unit), jnp.asarray(case.scale)
data = dict(row=case.row, y=case.y, unit=case.unit, reading=case.reading)
prepared = partition_prepared.prepare_data(**data)
arrays = {k: jnp.array(v) for k, v in data.items()}
units = len(case.unit)


def prior(a):
    return -0.5 * (a / case.scale) ** 2 - np.log(case.scale)


def of_prepared(q, label):
    return partition_prepared.kernel(scale, q, label, **prepared)


def of_passed(q, label):
    return partition_passed.kernel(scale, q, arrays["row"], arrays["y"], arrays["unit"], arrays["reading"], label)


def whole(q):
    rate = (scale * q[:units] + q[units:])[arrays["row"] - 1]
    safe = jnp.where(rate > 0, rate, 1.0)
    fit = jnp.where(rate > 0, arrays["y"] * jnp.log(safe) - rate, -((arrays["y"] - rate) ** 2))
    return jnp.sum(prior(q[:units])) + jnp.sum(fit)


for f in (of_prepared, of_passed):
    one = jax.jit(jax.value_and_grad(f))
    values, grads = jax.jit(jax.vmap(jax.value_and_grad(f), (None, 0)))(q, labels)
    np.testing.assert_allclose(values, case.values, rtol=1e-14)
    np.testing.assert_allclose(jnp.sum(grads, 0), jax.grad(whole)(q), rtol=1e-13)
    for k, label in enumerate(case.unit):
        value, grad = one(q, label)
        np.testing.assert_allclose(value, case.values[k], rtol=1e-14)
        # A label's gradient is its own unit's alone, and finite.
        own = [k] if k == 3 else [k, units + k]
        assert np.flatnonzero(grad).tolist() == own, grad
    fails("no cell has this key", one, q, 15)

# The derivative as an equation of the kernel.
slopes = partition_slopes.prepare_data(**data)
for k, label in enumerate(case.unit):
    value, slope = jax.jit(partition_slopes.kernel)(scale, q, label, **slopes)
    np.testing.assert_allclose(value, case.values[k], rtol=1e-14)
    np.testing.assert_allclose(slope, grads[k], rtol=1e-13)

# Unit 40 has no reading. In its place the cells of another unit run, whose square
# root is of 0: that infinite derivative does not reach the gradient of unit 40.
rooted = partition_roots.prepare_data(**data)
zeros = q.at[units:].set(jnp.array([0.0, 0.0, 4.0, 0.0]))
for f in (lambda q, label: partition_roots.kernel(scale, q, label, **rooted),
          lambda q, label: partition_roots_passed.kernel(scale, q, *arrays.values(), label)):
    slope = jax.grad(f)
    expected = np.zeros(2 * units)
    expected[3] = -case.q[3] / case.scale**2
    np.testing.assert_allclose(slope(zeros, 40), expected, rtol=1e-14)
    every = jax.jit(jax.vmap(slope, (None, 0)))(zeros, labels)
    np.testing.assert_allclose(every[3], expected, rtol=1e-14)
    assert np.isfinite(every[2]).all() and every[2][units + 2] != 0

# No array as long as the readings: only the largest label's rows are read.
many = partition_prepared.prepare_data(row=[1 + i % 4 for i in range(400)], y=[1.0] * 400, unit=case.unit,
                                       reading=[case.unit[i % 4] for i in range(400)])
largest = max(v.aval.size for e in jax.make_jaxpr(
    lambda a, l: partition_prepared.kernel(scale, a, l, **many))(q, 20).jaxpr.eqns for v in e.outvars
    if e.primitive.name not in ("pjit", "jit", "convert_element_type", "copy"))
assert largest <= 100, largest

# A plate without cells adds nothing; a key of another length is refused.
empty = partition_prepared.prepare_data(**{**data, "row": np.zeros(0, int), "y": np.zeros(0), "reading": np.zeros(0, int)})
np.testing.assert_allclose(partition_prepared.kernel(scale, q, 20, **empty), prior(2.0))
fails("needs one entry per cell", partition_prepared.kernel, scale, q, 20,
      **partition_prepared.prepare_data(**{**data, "reading": case.reading[:-1]}))

for label, a in zip(case.unit, case.q):
    expected = prior(a)
    np.testing.assert_allclose(partition_single.kernel(scale, q, label, **partition_single.prepare_data(unit=case.unit)), expected)
    np.testing.assert_allclose(partition_single_passed.kernel(scale, q, labels, label), expected)
twice = [10, 20, 20, 40]
fails("exactly once", partition_single.kernel, scale, q, 20, **partition_single.prepare_data(unit=twice))
fails("exactly once", partition_single_passed.kernel, scale, q, jnp.array(twice), 20)

# Values only the cells read (a scalar, a fixed entry, a gather of computed rows),
# with the sorted tables made here, given in a record, or given as inputs.
tables = [tuple(np.asarray(part) for part in table) for table in partition_tables.kernel(*arrays.values())]
prior_table, fit_table = tables
record = dict(**data, _partition_table_prior=prior_table, _partition_table_fit=fit_table)
fields = tuple(jax.tree.map(jnp.asarray, tuple(record.values())))
of_selective = partition_selective.prepare_data(**data)
of_record = partition_recorded.prepare_data(data=record)
of_tables = partition_varying.prepare_data(**record)
selective = (lambda q, label: partition_selective.kernel(q, label, **of_selective),
             lambda q, label: partition_selective_passed.kernel(q, *arrays.values(), label),
             lambda q, label: partition_recorded.kernel(q, label, **of_record),
             lambda q, label: partition_recorded_passed.kernel(q, fields, label),
             lambda q, label: partition_varying.kernel(q, label, **of_tables))


def all_units(q):
    residual = (arrays["y"] - (jnp.exp(q)[arrays["row"] - 1] + arrays["y"] * jnp.exp(q[1]))) / jnp.exp(q[0])
    return jnp.sum(-0.5 * q[:units] ** 2) + jnp.sum(-0.5 * residual**2 - q[0])


for f in selective:
    one = jax.jit(jax.value_and_grad(f))
    values, grads = jax.jit(jax.vmap(jax.value_and_grad(f), (None, 0)))(q, labels)
    np.testing.assert_allclose(values, case.selective_values, rtol=1e-14)
    np.testing.assert_allclose(jnp.sum(grads, 0), jax.grad(all_units)(q), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(one(q, 20)[0], case.selective_values[1], rtol=1e-14)
    fails("no cell has this key", one, q, 15)

# The rows of a label come from the given table, and only as many as the largest
# label has are run.
swapped = (fit_table[0][::-1].copy(), fit_table[1][::-1].copy())
again = partition_recorded.prepare_data(data={**record, "_partition_table_fit": swapped})
np.testing.assert_allclose(partition_recorded.kernel(q, 20, **again), case.selective_values[1], rtol=1e-14)
n = 400
big = dict(row=[1 + i % 4 for i in range(n)], y=[1.0] * n, unit=case.unit, reading=[case.unit[i % 4] for i in range(n)])
big_order = np.argsort(big["reading"], kind="stable")
big_tables = dict(_partition_table_prior=prior_table, _partition_table_fit=(big_order + 1, np.asarray(big["reading"])[big_order]))
many = partition_recorded.prepare_data(data={**big, **big_tables})
longest = max(max(v.aval.shape, default=1) for e in jax.make_jaxpr(
    lambda a, l: partition_recorded.kernel(a, l, **many))(q, 20).jaxpr.eqns for v in e.outvars
    if e.primitive.name not in ("pjit", "jit", "convert_element_type", "copy"))
assert longest <= 100, longest

# A table that is not one of this plate is refused.
repeated = (np.array([1, 1, 3, 4, 5, 6]), fit_table[1])
short = (fit_table[0][:-1], fit_table[1][:-1])
fails("each row of its plate once", partition_recorded.prepare_data, data={**record, "_partition_table_fit": repeated})
fails("one entry per cell each", partition_recorded.kernel, q, 20,
      **partition_recorded.prepare_data(data={**record, "_partition_table_fit": tuple(np.arange(1, 6) if k == 0 else p for k, p in enumerate(short))}))
fails("one entry per cell each", partition_recorded_passed.kernel, q, fields[:-1] + (tuple(map(jnp.asarray, short)),), 20)
outside = (jnp.asarray(fit_table[0]).at[:].set(99), jnp.asarray(fit_table[1]))
fails("position outside plate", partition_recorded_passed.kernel, q, fields[:-1] + (outside,), 20)
