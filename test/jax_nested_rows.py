"""The forms `prepare_data` takes rows of structs and nested records in (test_jax_nested_rows.jl)."""
import sys

import jax
import numpy as np

sys.path.insert(0, sys.argv[1])
import both_visit
import mapped_nested
import mapped_obs
import mapped_visit
import spans


def leaves(rows):
    return jax.tree_util.tree_leaves(rows)


for form, rows in {
    "dicts": [dict(a=1, b=2.0), dict(b=4.0, a=3)],
    "tuples": [(1, 2.0), (3, 4.0)],
    "both": (dict(a=1, b=2.0), (3, 4.0)),
}.items():
    prepared = mapped_obs.prepare_data(rows=rows)
    assert [c.dtype for c in leaves(prepared["rows"])] == [np.int64, np.float64], form
    for call in (mapped_obs.kernel, jax.jit(mapped_obs.kernel)):
        assert float(call(10.0, **prepared)) == 46.0, form

nested = {
    "dicts": [dict(a=1, inner=dict(q=2.0, p=0.5)), dict(inner=dict(p=1.0, q=4.0), a=3)],
    "tuples": [(1, (0.5, 2.0)), (3, (1.0, 4.0))],
    "tuples in dicts": [dict(a=1, inner=(0.5, 2.0)), dict(a=3, inner=(1.0, 4.0))],
    "dicts in tuples": [(1, dict(p=0.5, q=2.0)), (3, dict(q=4.0, p=1.0))],
}
for form, rows in nested.items():
    for module in (mapped_nested, mapped_visit):
        prepared = module.prepare_data(rows=rows)
        assert [c.dtype for c in leaves(prepared["rows"])] == [np.int64, np.float64, np.float64], form
        assert [c.shape for c in leaves(prepared["rows"])] == [(2,)] * 3, form
        for call in (module.kernel, jax.jit(module.kernel)):
            assert float(call(10.0, **prepared)) == 45.0, form
    # The first row is 1 + 1 + 1, the second 3 + 4 + 2, and each weighs its value.
    assert float(both_visit.kernel(10.0, **both_visit.prepare_data(rows=rows))) == 11.0 * 3 + 34.0 * 9, form


def refused(call, kind, *says):
    try:
        call()
    except kind as error:
        assert all(s in str(error) for s in says), error
    else:
        raise AssertionError("accepted, for " + repr(says))


for module in (mapped_nested, mapped_visit):
    rows = nested["tuples"]
    columns = module.prepare_data(rows=rows)["rows"]
    refused(lambda: module.prepare_data(rows=columns), TypeError, "list of its rows")
    refused(lambda: module.prepare_data(rows=[dict(a=1)]), ValueError, "missing: inner")
    refused(lambda: module.prepare_data(rows=[dict(a=1, inner=dict(p=0.5))]), ValueError, "missing: q")
    refused(lambda: module.prepare_data(rows=[(1, (0.5, 2.0, 3.0))]), ValueError, "(p, q)", "got 3 values")
    refused(lambda: module.prepare_data(rows=[(1.5, (0.5, 2.0))]), ValueError, "rows[0].a", "1.5")
    # The function takes what `prepare_data` returns, not the rows.
    refused(lambda: module.kernel(10.0, rows=rows), TypeError, "as prepare_data returns it")

# As many fields as rows, and every field a record.
rows = [((0.5, 2.0), (1.0, 4.0)), ((1.5, 3.0), (2.0, 5.0))]
prepared = spans.prepare_data(rows=rows)
assert float(spans.kernel(10.0, **prepared)) == 11.0 + 26.0
refused(lambda: spans.prepare_data(rows=prepared["rows"]), TypeError, "list of its rows")
