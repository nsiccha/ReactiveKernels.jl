"""A stored ragged row supports one bulk copy. Computed rows keep their guards."""
import runpy
import sys

import jax
import jax.numpy as jnp
import numpy as np

module = runpy.run_path(sys.argv[1])
tail = module["_rk_vcat_tail"]
row_gather = module["_rk_row_gather"]
row_sum = module["_rk_chain_sum"]
Rows = module["_RKChainRows"]
Row = module["_RKChainRow"]


def equations(graph):
    graph = getattr(graph, "jaxpr", graph)
    for eq in graph.eqns:
        yield eq
        for param in eq.params.values():
            for child in param if isinstance(param, (list, tuple)) else (param,):
                if hasattr(child, "jaxpr") or hasattr(child, "eqns"):
                    yield from equations(child)


traces = []
for width in (4, 23):
    # The selected row ends immediately before another row's entries.
    indices = Rows(jnp.array([2, 2] + [1] * width), jnp.array([0, 2, 2, width + 2]), width)

    def copied(x, subject):
        return tail(row_gather(x, indices[subject], x.shape[0]))

    data = jnp.array([17., -3.])
    copy = jax.jit(copied)
    np.testing.assert_array_equal(copy(data, 0), [-3., -3.] + [0.] * (width - 2))
    np.testing.assert_array_equal(copy(data, 1), np.zeros(width))
    grad = jax.grad(lambda x, i: jnp.sum(copied(x, i)))
    np.testing.assert_array_equal(grad(data, 0), [0, 2])
    np.testing.assert_array_equal(grad(data, 1), [0, 0])
    ops = list(equations(jax.make_jaxpr(grad)(data, 0)))
    assert all(op.params["length"] != width for op in ops if op.primitive.name == "scan")
    traces.append(sum(op.primitive.name == "gather" for op in ops))

    def total(x, subject, count):
        return row_sum(row_gather(x, indices[subject], x.shape[0]), count)

    summed = jax.jit(jax.value_and_grad(total))
    value, grad = summed(data, 0, 1)
    np.testing.assert_array_equal([value, *grad], [-3, 0, 1])
    value, grad = summed(data, 1, 0)
    np.testing.assert_array_equal([value, *grad], [0, 0, 0])
    ops = list(equations(jax.make_jaxpr(summed)(data, 0, 1)))
    assert all(op.primitive.name not in ("scan", "while") for op in ops)

# Growing the row must not replicate its indexed reads in the trace.
assert traces[0] == traces[1]


# Two stored columns have different offsets, including empty rows. The
# derivative of each entry identifies the subject it came from.
def check_paired(n, width):
    def rows(values, lengths):
        offsets = jnp.cumulative_sum(lengths, include_initial=True)
        return Rows(values, offsets, width)

    def paired(x, y, nx, ny):
        left, right = rows(x, nx), rows(y, ny)

        def score(i):
            return row_sum(left[i], nx[i]) + row_sum(right[i], ny[i])

        scores = jax.lax.map(score, jnp.arange(n))
        return jnp.sum(scores * jnp.arange(1, n + 1))

    nx = np.array([width, 0, 1, 3] + [1] * (n - 4))
    ny = np.roll(nx, 1)
    x = np.arange(nx.sum(), dtype=float)
    y = -2 * x
    weights = np.arange(1, n + 1)
    dx, dy = np.repeat(weights, nx), np.repeat(weights, ny)
    both = jax.value_and_grad(paired, (0, 1))
    value, (gx, gy) = jax.jit(both)(x, y, nx, ny)
    np.testing.assert_equal(float(value), x @ dx + y @ dy)
    np.testing.assert_array_equal(gx, dx)
    np.testing.assert_array_equal(gy, dy)
    # No forward map output should save a full gather per subject for reverse.
    for eq in equations(jax.make_jaxpr(both)(x, y, nx, ny)):
        for out in eq.outvars:
            assert out.aval.shape[:2] != (n, width), (eq.primitive, out.aval)


for n, width in ((7, 13), (31, 13), (7, 47)):
    check_paired(n, width)


# Evaluating the unselected formula would contribute a NaN derivative.
def lazy(x, length):
    row = Row(length, 3, x.dtype, lambda i: jnp.sqrt(x - i))
    return jnp.sum(tail(row))

value, grad = jax.jit(jax.value_and_grad(lazy))(1., 1)
np.testing.assert_allclose([value, grad], [1., 0.5])
