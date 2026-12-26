"""The forms `prepare_data` takes a vector of named tuples in (test_jax_record_rows.jl)."""
import collections
import sys

import jax
import numpy as np

sys.path.insert(0, sys.argv[1])
import host_index
import mapped

Named = collections.namedtuple("Named", ("a", "b"))
accepted = {
    "dicts": [dict(a=1, b=2.0), dict(b=4.0, a=3)],
    "tuples": [(1, 2.0), (3, 4.0)],
    "named tuples": [Named(1, 2.0), Named(3, 4.0)],
    "both": [dict(a=1, b=2.0), (3, 4.0)],
    "a tuple of rows": ((1, 2.0), (3, 4.0)),
    "a structured array": np.array([(1, 2.0), (3, 4.0)], dtype=[("a", np.int64), ("b", np.float64)]),
}
for form, rows in accepted.items():
    prepared = mapped.prepare_data(rows=rows)
    assert [c.dtype for c in prepared["rows"]] == [np.int64, np.float64], form
    for call in (mapped.kernel, jax.jit(mapped.kernel)):
        assert float(call(10.0, **prepared)) == 46.0, form
    assert float(host_index.kernel(10.0, **host_index.prepare_data(rows=rows))) == 460.0, form

refused = [
    # As many columns as rows: they would pass for rows.
    ((np.array([1, 3]), np.array([2.0, 4.0])), TypeError, "list of its rows"),
    ((np.array([1, 3, 5]), np.array([2.0, 4.0, 6.0])), TypeError, "list of its rows"),
    (mapped.prepare_data(rows=accepted["tuples"])["rows"], TypeError, "list of its rows"),
    (dict(a=[1, 3], b=[2.0, 4.0]), TypeError, "list of its rows"),
    ([dict(a=1)], ValueError, "missing: b"),
    ([dict(a=1, b=2.0, c=3.0)], ValueError, "unknown: c"),
    ([(1, 2.0, 3.0)], ValueError, "expected the fields (a, b), got 3 values"),
]
for rows, kind, says in refused:
    try:
        mapped.prepare_data(rows=rows)
    except kind as error:
        assert says in str(error), error
    else:
        raise AssertionError("accepted: %r" % (rows,))
