"""Values and gradients of a branch that is seldom taken, and how often its arm runs."""
import sys
from functools import partial
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, sys.argv[1])
import seldom_called
import seldom_either
import seldom_method
import seldom_nested
import seldom_plain
import seldom_refreshed
import seldom_stepped

metric, kept, q = jnp.array([[4.0, 1.0], [1.0, 3.0]]), jnp.array([[2.0, 0.0], [1.0, 1.0]]), jnp.array([0.5, -1.0])
flags = [[False] * 4, [False, True, False, False], [True] * 4]
real = jnp.linalg.cholesky
visits = []


def counted(x, *args, **kwargs):
    # One visit per run of the arm, whatever number of lanes it computes.
    jax.debug.callback(lambda entry: visits.append(entry), x.ravel()[0])
    return real(x, *args, **kwargs)


def first(module, *args):
    out = module.kernel(*args)
    return out[0] if isinstance(out, tuple) else out


def runs(f, *args):
    jax.effects_barrier()
    visits.clear()
    out = jax.block_until_ready(f(*args))
    jax.effects_barrier()
    return out, len(visits)


with patch.object(jnp.linalg, "cholesky", counted):
    marked = (seldom_refreshed, seldom_called, seldom_nested, seldom_method)
    single = {m: jax.value_and_grad(partial(first, m), argnums=(0, 2)) for m in marked + (seldom_plain,)}
    batch = {m: jax.jit(jax.vmap(f, (None, None, None, 0))) for m, f in single.items()}
    nested = jax.jit(jax.vmap(jax.vmap(single[seldom_refreshed], (None, None, None, 0)), (None, None, None, 0)))
    for lanes in flags:
        lanes = jnp.array(lanes)
        expected, always = runs(batch[seldom_plain], metric, kept, q, lanes)
        for module in marked:
            got, taken = runs(batch[module], metric, kept, q, lanes)
            # Without the mark every lane computes the arm at every call.
            assert always > 0 and (taken > 0) == bool(lanes.any()), (module, lanes, taken, always)
            jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-14), got, expected)
        (inner, _), taken = runs(nested, metric, kept, q, lanes.reshape(2, 2))
        assert (taken > 0) == bool(lanes.any()), (lanes, taken)
        np.testing.assert_allclose(inner.ravel(), expected[0], rtol=1e-14)
    # One call by itself runs the arm it takes.
    for changed in (False, True):
        assert (runs(jax.jit(seldom_refreshed.kernel), metric, kept, q, jnp.asarray(changed))[1] > 0) == changed
    # Per step of a loop: a batch pays for a step only if some lane changes there.
    steps = jax.jit(jax.vmap(partial(first, seldom_stepped), (None, None, 0)))
    changes = jnp.array([[False, True, False], [False, False, False]])
    got, taken = runs(steps, metric, q, changes)
    np.testing.assert_allclose(got, [float(v) for v in sys.argv[2:]], rtol=1e-14)
    assert taken > 0
    assert runs(steps, metric, q, jnp.zeros_like(changes))[1] == 0

np.testing.assert_allclose(jax.vmap(partial(first, seldom_either), (None, 0, 0))(0.5, jnp.array([True, False, False]),
                                                                        jnp.array([False, True, False])),
                           [np.exp(0.5), np.exp(0.5), 0.5], rtol=1e-14)
