# The draws of `float_type = Float32` modules against native Julia's:
# `python jax_random_float32.py <directory> <off|on>`, where the directory holds
# the modules `draws_*.py` and the expected values `expected.py`
# (`test_jax_random_float32.jl`), and the second word is JAX's 64-bit mode.
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, sys.argv[1])
X64 = sys.argv[2] == "on"
jax.config.update("jax_enable_x64", X64)
import draws_broadcast, draws_draw, draws_fills, draws_handed_on, draws_index, draws_keys, draws_reparameterized
import expected as E

assert jax.config.jax_enable_x64 == X64, "a Float32 module changed JAX's 64-bit mode"
EPS = float(np.finfo(np.float32).eps)


def typed(words):
    return jax.random.wrap_key_data(jnp.asarray(np.asarray(words, dtype=np.uint32)), impl="threefry2x32")


def check(name, value, reference, relative=0.0, absolute=0.0):
    value, reference = np.asarray(value), np.asarray(reference)
    assert value.shape == reference.shape, (name, value.shape, reference.shape)
    if reference.dtype.kind == "f":
        assert value.dtype == np.float32, (name, value.dtype)
    error = np.abs(value.astype(np.float64) - reference.astype(np.float64))
    allowed = relative * EPS * np.abs(reference.astype(np.float64)) + absolute * EPS
    worst = int(np.argmax(error - allowed))
    print(name, "largest error / eps", float(error.max() / EPS))
    assert np.all(error <= allowed), (name, worst, value.ravel()[worst], reference.ravel()[worst])


# Every 64-bit key and counter, as typed keys. Folds, uniforms and Bools agree
# bit for bit; a normal to Float32 rounding, tails included.
u, z, b, folded = jax.jit(jax.vmap(draws_draw.kernel))(typed(E.KEYS), typed(E.COUNTERS))
check("uniform", u, E.UNIFORMS)
assert 0 < float(u.min()) and float(u.max()) < 1
check("bool", b, E.BOOLS)
check("fold", jax.random.key_data(folded), E.FOLDED)
check("normal", z, E.NORMALS, relative=6, absolute=2)
check("broadcast normal", draws_broadcast.kernel(typed(E.TAIL_KEY), np.asarray(E.TAILS, dtype=np.int32)),
      E.TAIL_NORMALS, relative=6)

# A seed or a counter that is an ordinary integer is sign-extended.
words = lambda n: (n & 0xFFFFFFFFFFFFFFFF) >> 32, lambda n: n & 0xFFFFFFFF
for seed in (0, 42, -1, -(2**31), 2**31 - 1):
    for counter in (0, -1, 7):
        wide = [typed([w(n) for w in words]) for n in (seed, counter)]
        for draw in (draws_draw.kernel, jax.jit(draws_draw.kernel)):
            for got, want in zip(draw(seed, counter)[:3], draws_draw.kernel(*wide)[:3]):
                assert got == want, (seed, counter, got, want)

# Indices: the same ones, their type the module's integer.
index = jax.jit(jax.vmap(jax.vmap(draws_index.kernel, (None, 0, None)), (None, None, 0)))
indices = index(typed(E.TAIL_KEY), jnp.arange(50), jnp.asarray(E.SIZES))
check("index", indices, E.INDICES)
assert indices.dtype == jnp.asarray(1).dtype
candidate = jax.vmap(jax.vmap(draws_index._rk_random_index_candidate, (0, None)), (None, 0))
check("candidate", candidate(typed(E.WORDS), jnp.asarray(E.SIZES)), E.CANDIDATES)

# Fills. A Float32 acceptance test can differ from the Float64 one only within
# rounding of its boundary, which none of these gammas meets.
for shape, gammas in zip((0.3, 1.0, 2.5, 1e4), E.FILLED_GAMMAS):
    normals, uniforms, drawn = jax.jit(draws_fills.kernel)(5, -100, np.asarray(E.X), shape)
    check("filled normals", normals, E.FILLED_NORMALS, relative=6, absolute=2)
    check("filled uniforms", uniforms, E.FILLED_UNIFORMS)
    check("gammas of shape %g" % shape, drawn, gammas, relative=40 / min(shape, 1.0))

# Folded keys in a scan, a loop's record, a branch, a plate and a vector.
for sign, name in ((1, "POSITIVE"), (-1, "NEGATIVE")):
    for seed, suffix in ((5, "P"), (-42, "M")):
        values = jax.jit(draws_keys.kernel)(seed, sign * np.asarray(E.X))
        for port, value, reference in zip(("walked", "streamed", "branched", "plated", "mapped"),
                                          values, getattr(E, "STRUCTURE_%s_%s" % (name, suffix))):
            check(port, value, np.asarray(reference), relative=2 if port != "streamed" else 200)

# Keys through a module that draws nothing: typed ones unchanged, and integers
# as the module's integers.
HANDED = ("key", "rejoined", "chosen", "kept", "walked", "plated", "listed")
wide = np.stack([E.TAIL_KEY, E.HANDED_SPARE])
for sign, name in ((1, "POSITIVE"), (-1, "NEGATIVE")):
    x = sign * np.asarray(E.HANDED_X)
    for draw in (draws_handed_on.kernel, jax.jit(draws_handed_on.kernel)):
        for keys, kind, read in ((typed(wide), "WORDS", jax.random.key_data),
                                 (jnp.asarray([5, -42]), "INTEGERS", np.asarray)):
            values = draw(dict(key=keys[0], counter=3), keys[1], keys, x)
            for port, value, reference in zip(HANDED, values, getattr(E, "HANDED_%s_%s" % (kind, name)), strict=True):
                if port == "rejoined":
                    assert value["counter"] == 4 and value["counter"].dtype == jnp.asarray(1).dtype, value
                    value = value["key"]
                check("handed on: %s, %s" % (port, kind.lower()), read(value), reference)
                assert value.dtype == keys.dtype, (port, value.dtype)

# The derivative of a reparameterized draw is the draw.
x = np.asarray(E.X)
total = lambda mu, sigma: draws_reparameterized.kernel(mu, sigma, 5, x)
d_mu, d_sigma = jax.jit(jax.grad(total, (0, 1)))(np.float32(0.3), np.float32(2.0))
standard = np.asarray(jax.jit(draws_fills.kernel)(5, 0, x, 1.0)[0], dtype=np.float64)
check("d/dmu", d_mu, x.sum(), relative=20)
check("d/dsigma", d_sigma, np.dot(standard, x), relative=20, absolute=200)
print("PASS")
