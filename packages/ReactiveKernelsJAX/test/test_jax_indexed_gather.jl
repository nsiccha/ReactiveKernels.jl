module JAXIndexedGatherTests
import ReactiveKernelsJAX
using ReactiveKernels, Test
include("jax_python.jl")

@testset "Indexed JAX events retain gather fill values and gradients" begin
    if rk_jax_available()
        script = "import jax, jax.numpy as jnp\n" * ReactiveKernelsJAX.INDEXED * raw"""

import numpy as np
from jax.experimental.layout import Layout, with_layout_constraint
jax.config.update('jax_enable_x64', True)

# Select entries of two-element windows. Starts name column then row.
# A column of 4 overruns by one even when we request only the first entry.
def windows(x, *, starts):
    dims = jax.lax.GatherDimensionNumbers(
        offset_dims=(1,), collapsed_slice_dims=(1,), start_index_map=(2, 1),
        operand_batching_dims=(0,), start_indices_batching_dims=(0,))
    return jax.lax.gather(x, starts, dims, (1, 1, 2), mode='fill', fill_value=-7.5)

def score(x, rows, starts, *, selected):
    if selected:
        values = _rk_read_event(windows, x, rows, dict(starts=starts))
    else:
        values = windows(x, starts=starts).ravel(order='F')[rows]
    return values.sum(), values

starts = jnp.array([[[3, 0], [4, 1], [1, -1], [1, 2]],
                    [[0, 1], [2, 3], [-1, 0], [3, 2]]])
rows = jnp.array([[0, 2, 4, 5, 8, 9, 0], [1, 3, 6, 7, 12, 14, 15]])
xs = jnp.arange(60, dtype=jnp.float32).reshape(2, 2, 3, 5)

def batch(selected):
    def one(x, row, indices):
        return score(x, row, indices, selected=selected)
    return jax.jit(jax.vmap(jax.value_and_grad(one, has_aux=True), (0, 0, None)))

read, full = batch(True), batch(False)
for indices in (starts, jnp.zeros_like(starts), -jnp.ones_like(starts)):
    (total, values), gradient = read(xs, rows, indices)
    (expected, entries), reference = full(xs, rows, indices)
    assert values.dtype == entries.dtype
    np.testing.assert_array_equal(values, entries)
    np.testing.assert_array_equal(total, expected)
    np.testing.assert_array_equal(gradient, reference)

# A slice bound can exceed the index dtype's range. Unsigned starts still
# need integer coordinates when combined with signed offsets.
def pairs(x, *, starts):
    dims = jax.lax.GatherDimensionNumbers((1,), (), (0,))
    return jax.lax.gather(x, starts[:, None], dims, (2,), mode='fill', fill_value=-1)

x = jnp.arange(132.)
for dtype in (jnp.int8, jnp.uint64):
    data = dict(starts=jnp.array([100, jnp.iinfo(dtype).max], dtype=dtype))
    got = _rk_read_event(pairs, x, jnp.arange(4), data)
    np.testing.assert_array_equal(got, pairs(x, **data).ravel(order='F'))

# jnp.take supplies a dtype-specific default fill and normalizes negatives
# before the gather.
def take(x, *, keys):
    return jnp.take(x, keys)

def selected(x, keys):
    return _rk_read_event(take, x, jnp.arange(keys.size), dict(keys=keys))

for dtype in (jnp.int16, jnp.float32):
    x = jnp.arange(5, dtype=dtype)
    for keys in (jnp.array([4, -1, 5, -6]), jnp.empty(0, jnp.int32)):
        got = jax.jit(selected)(x, keys)
        assert got.dtype == x.dtype
        np.testing.assert_array_equal(got, take(x, keys=keys))

# The station models also read layout-constrained matrices, pad rows and
# gather at the first maximum. Include ties, cropping, gaps and an empty table.
def maxima(x):
    table = with_layout_constraint(x[1:].reshape(-1, 3), Layout(major_to_minor=(0, 1)))
    padded = jax.lax.pad(table, x[0], ((1, 1, 1), (-1, 1, 0)))
    first = jnp.argmax(padded, axis=1, keepdims=True)
    return jnp.take_along_axis(padded, first, axis=1).ravel()

def indexed_maxima(x, rows):
    return _rk_read_event(maxima, x, rows, {}).sum()

def full_maxima(x, rows):
    return maxima(x)[rows].sum()

for x in (jnp.array([0., 8., 2., 2., 7., -1., -2.]), jnp.array([3.])):
    rows = jnp.arange(maxima(x).size)
    actual = jax.jit(jax.value_and_grad(indexed_maxima))(x, rows)
    expected = jax.jit(jax.value_and_grad(full_maxima))(x, rows)
    for got, reference in zip(actual, expected):
        np.testing.assert_array_equal(got, reference)
"""
        mktempdir() do dir
            path = joinpath(dir, "check.py")
            write(path, script)
            @test success(pipeline(`$RK_JAX_PYTHON $path`; stdout, stderr))
        end
    else
        @test_skip "needs RK_JAX_PYTHON"
    end
end
end
