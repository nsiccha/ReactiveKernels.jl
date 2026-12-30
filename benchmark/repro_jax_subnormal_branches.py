"""Check CPU JAX comparisons, arithmetic and slopes near zero without Julia.

From the repository root, run with CPU JAX in a fresh process for each setting.
Leave JAX_CPU_FLUSH_SUBNORMALS unset for the first command.

    JAX_PLATFORMS=cpu python benchmark/repro_jax_subnormal_branches.py
    JAX_PLATFORMS=cpu JAX_CPU_FLUSH_SUBNORMALS=false python benchmark/repro_jax_subnormal_branches.py

The second command requires a JAX build with that option. Exit nonzero on a
difference from Python, even if flushing is intentional. Check the logarithm
independently of the branch.
"""

import math
import struct
import sys

import jax
import jax.numpy as jnp
import jaxlib

jax.config.update("jax_enable_x64", True)


def bits(x):
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def branch(x):
    return jax.lax.cond(x < 0, lambda: -jnp.inf, lambda: -x)


@jax.jit
def observe(x):
    return (jax.lax.bitcast_convert_type(x, jnp.uint64), x == 0, x < 0, x > 0,
            jnp.log(jnp.abs(x)), branch(x), jax.grad(branch)(x))


@jax.jit
def multiply(x, y):
    product = x * y
    return jax.lax.bitcast_convert_type(product, jnp.uint64), branch(product)


def check(x):
    raw, zero, neg, pos, log_abs, value, slope = observe(x)
    expected = (bits(x), x == 0, x < 0, x > 0,
                -math.inf if x < 0 else -x, 0.0 if x < 0 else -1.0)
    actual = (int(raw), bool(zero), bool(neg), bool(pos), float(value), float(slope))
    reference = math.log(abs(x)) if x else -math.inf
    if actual == expected and math.isclose(float(log_abs), reference, rel_tol=1e-14):
        return True
    print(x, "bits, zero, negative, positive, branch, slope, log(abs(x))")
    print("  expected", *expected, reference)
    print("  compiled", *actual, float(log_abs))
    return False


def check_product(x):
    # Both factors are normal. A check at entry sees no subnormal input.
    raw, value = multiply(x, 0.5)
    expected = (bits(x * 0.5), -math.inf if x < 0 else -(x * 0.5))
    actual = (int(raw), float(value))
    if actual == expected:
        return True
    print(x, "* 0.5 (bits, branch) expected", expected, "compiled", actual)
    return False


if __name__ == "__main__":
    print("JAX", jax.__version__, "jaxlib", jaxlib.__version__, jax.default_backend(),
          "cpu_flush_subnormals", getattr(jax.config, "jax_cpu_flush_subnormals", "unavailable"))
    tiny = sys.float_info.min
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise SystemExit("This check requires JAX on CPU with 64-bit floats")
    if not (0 < 5e-324 < 1e-310 < tiny * 0.5):
        raise SystemExit("This check requires Python to preserve subnormals")
    magnitudes = (0.25, tiny, math.nextafter(tiny, 0), 1e-310, 5e-324, 0.0)
    results = [check(x) for m in magnitudes for x in (m, -m)]
    results.extend(check_product(x) for x in (-tiny, tiny))
    if not all(results):
        raise SystemExit(f"{results.count(False)} of {len(results)} cases differed")
