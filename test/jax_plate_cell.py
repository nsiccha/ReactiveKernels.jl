"""Use one traced row argument for several calls, including the pullback."""
import contextlib
import io
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])
import block, both, bound, capture, chain, direct, gather, matrix, prepared


def fails(f, *args, **kwargs):
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            jax.block_until_ready(f(*args, **kwargs))
            jax.effects_barrier()
    except Exception as error:
        assert "BoundsError" in str(error) or "out of bounds" in str(error), error
    else:
        raise AssertionError("invalid row accepted")


x = jnp.array([0.25, -0.75, 4., 5.])
y = jnp.array([1.5, 0.25, 0.25, 0.25])
selected = jax.jit(jax.value_and_grad(bound.kernel))
data = bound.prepare_data(y=y)
for row in [1, 2, 4]:
    value, grad = selected(x, row, **data)
    np.testing.assert_equal(float(value), float((x + y)[row - 1]))
    np.testing.assert_array_equal(grad, np.eye(4)[row - 1])
value, grad = selected(x[:1], 3, **bound.prepare_data(y=y * 2))
assert float(value) == 0.75
np.testing.assert_array_equal(grad, [1.])
assert jax.jit(direct.kernel)(x, y[:1], 3) == 5.5
grid = jax.jit(matrix.kernel)
for row, expected in enumerate([0., -3., 2., -1.], 1):
    assert grid(jnp.array([[1., 3.], [2., 4.]]), jnp.array([1., 5.]), row) == expected


# No intermediate plate-sized result in the forward pass. Changing the
# domain size leaves the same operations on the runtime index and scalars.
def trace(n):
    a = jnp.ones(n)
    graph = jax.make_jaxpr(direct.kernel)(a, a, 1)
    for eq in graph.jaxpr.eqns:
        assert all(n not in v.aval.shape for v in eq.outvars if hasattr(v.aval, "shape")), eq
    return [eq.primitive.name for eq in graph.jaxpr.eqns]


assert trace(4) == trace(400)
read = jax.jit(jax.value_and_grad(gather.kernel))
indices = gather.prepare_data(group=[3, 2, 20])
for row, expected, gradient in [(1, np.log(4.), [0., 0., 0.25, 0.]),
                                (2, 0.75, [0., -1., 0., 0.])]:
    value, grad = read(x, row, **indices)
    np.testing.assert_allclose(value, expected)
    np.testing.assert_array_equal(grad, gradient)

data_only = prepared.prepare_data(x=x, group=[3, 2, 20])
assert jax.jit(prepared.kernel)(2, **data_only) == 0.75
# Sharing one module with the original plate must preserve both cuts.
assert jax.jit(both.one)(x, jnp.array([3, 2, 20]), 2) == 0.75
np.testing.assert_allclose(jax.jit(both.full)(x, jnp.array([3, 2]), 1), [np.log(4.), 0.75])
squared = jax.jit(jax.value_and_grad(capture.kernel))
value, grad = squared(x, 1, **capture.prepare_data(group=[3, 2, 20]))
assert value == 16.
np.testing.assert_array_equal(grad, [0., 0., 8., 0.])
packed = jax.jit(jax.value_and_grad(block.kernel))
layout = block.prepare_data(group=[2, 1, 3], stop=3)
value, grad = packed(x, 1, **layout)
assert value == 4.25
np.testing.assert_array_equal(grad, [1., 0., 1., 0.])
rows = chain.prepare_data(rows=[np.array([], dtype=np.int64), [2, 2, 1], [20]])
vector = jax.jit(chain.kernel)
np.testing.assert_array_equal(vector(x, 1, **rows), [0., 0.])
np.testing.assert_array_equal(vector(x, 2, **rows), [-1.25, 1.5625])
gradient = jax.jit(jax.grad(lambda x, i: chain.kernel(x, i, **rows)[0]))
np.testing.assert_array_equal(gradient(x, 2), [1., 2., 0., 0.])
for row in [0, 5]:
    fails(selected, x, row, **data)
fails(selected, x[:1], 2, **bound.prepare_data(y=y[:1]))
fails(selected, x[:0], 1, **bound.prepare_data(y=y[:0]))
fails(read, x, 3, **indices)
# Index 3 fits the backing storage but exceeds the selected block.
fails(packed, x, 3, **layout)
