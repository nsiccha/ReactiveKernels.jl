"""Static prepared values of two emitted modules are one JAX pytree type.

`left` and `right` are separate `jax_source` modules whose kernels return a
record holding the prepared data: string labels, a `StaticArray` the result
holds as it is, and an integer the functions read as a range end, a
`StaticInt` of the prepared data. Their results meet in `jax.lax.cond`, `scan`
and `while_loop`, and share one `jax.jit` trace, as ReactiveKernelMethods'
composed transitions join kernels of separate modules (snag
`static-prepared-476eb0b9`).
"""
import importlib.util
import os
import pickle
import subprocess
import sys
import textwrap

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

directory = sys.argv[1]
sys.path.insert(0, directory)
from shared_cases import EXPECTED, RAW


def load(name, text=None):
    path = os.path.join(directory, name + ".py")
    if text is not None:
        with open(path, "w") as f:
            f.write(text)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Registered, as an imported module is, so pickle finds its classes.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


L, R = load("left"), load("right")
for name in ("StaticArray", "StaticStr", "StaticInt", "_rk_static"):
    assert getattr(L, name) is getattr(R, name), name
pl, pr = L.prepare_data(**RAW), R.prepare_data(**RAW)
# The prepared record `(weights, labels, count)`.
assert type(pl["data"][1]) is type(pr["data"][1]) is L.StaticArray
assert type(pl["data"][2]) is type(pr["data"][2]) is L.StaticInt


def check(fc, control):
    np.testing.assert_allclose(fc["control"], control, rtol=1e-12)
    assert list(fc["data"]["labels"]) == RAW["data"]["labels"], fc["data"]["labels"]
    assert int(fc["data"]["count"]) == RAW["data"]["count"]


check(L.kernel(1.5, **pl), EXPECTED["left"])
check(R.kernel(1.5, **pr), EXPECTED["right"])


# `jax.lax.cond` joins the two modules' results, either arm taken.
def joined(flag, c):
    return jax.lax.cond(flag, lambda: L.kernel(c, **pl), lambda: R.kernel(c, **pr))


for flag, side in ((True, "left"), (False, "right")):
    check(jax.jit(joined)(flag, 1.5), EXPECTED[side])

# A `scan` carry and a `while_loop` state start as one module's result and
# continue as the other's: each step adds 1 + sum(weights[:count]).
step = EXPECTED["right"] - 1.5
carry, _ = jax.jit(lambda c: jax.lax.scan(
    lambda fc, _: (R.kernel(fc["control"], **pr), None), L.kernel(c, **pl), None, length=3))(1.5)
check(carry, EXPECTED["left"] + 3 * step)
counter, final = jax.jit(lambda c: jax.lax.while_loop(
    lambda s: s[0] < 2, lambda s: (s[0] + 1, R.kernel(s[1]["control"], **pr)),
    (0, L.kernel(c, **pl))))(1.5)
assert int(counter) == 2
check(final, EXPECTED["left"] + 2 * step)

# Both modules' results are arguments of one trace.
traces = []


def total(fc):
    traces.append(1)
    return fc["control"] * len(fc["data"]["labels"])


reader = jax.jit(total)
reader(L.kernel(1.5, **pl))
reader(R.kernel(1.5, **pr))
assert len(traces) == 1, len(traces)

# ReactiveKernelMethods runs each kernel's module inside a function of its
# own module (`_build_kernel_<id>`); every build takes the same classes.
with open(os.path.join(directory, "right.py")) as f:
    right_text = f.read()
embedded = "def _build_kernel_1():\n" + textwrap.indent(
    right_text.replace("from __future__ import annotations\n", ""), "    ") + \
    "    return kernel, prepare_data, StaticArray, StaticInt\n"
built = []
for _ in range(2):
    scope = {"__name__": "embedding"}
    exec(compile(embedded, "embedding", "exec"), scope)
    built.append(scope["_build_kernel_1"]())
for kernel, prepare, static_array, static_int in built:
    assert static_array is L.StaticArray and static_int is L.StaticInt
    pe = prepare(**RAW)
    check(jax.jit(lambda flag, c: jax.lax.cond(
        flag, lambda: L.kernel(c, **pl), lambda: kernel(c, **pe)))(False, 1.5), EXPECTED["right"])

# Prepared data of the second module pickle as the classes' first module
# names them, in this process and in a new one, which imports it.
again = pickle.loads(pickle.dumps(pr))
assert type(again["data"][1]) is L.StaticArray and type(again["data"][2]) is L.StaticInt
check(R.kernel(1.5, **again), EXPECTED["right"])
fresh = subprocess.run(
    [sys.executable, "-c", textwrap.dedent("""
        import pickle, sys
        sys.path.insert(0, sys.argv[1])
        data = pickle.loads(sys.stdin.buffer.read())
        import right
        assert type(data["data"][1]) is right.StaticArray
        assert type(data["data"][2]) is right.StaticInt
        print(list(data["data"][1]), int(data["data"][2]))
        """), directory],
    input=pickle.dumps(pr), capture_output=True)
assert fresh.returncode == 0, fresh.stderr.decode()
assert fresh.stdout.decode().split() == ["['a',", "'b',", "'c']", "2"], fresh.stdout

# Positive control: a module whose class definitions differ (another key, as
# a release that changed them has) keeps classes of its own, and its results
# do not join the others', the failure this test would see if each module
# defined its classes again.
other = load("other", right_text.replace("_reactivekernels_static_host_",
                                         "_reactivekernels_static_host_changed_"))
assert other.StaticArray is not L.StaticArray and other.StaticInt is L.StaticInt
po = other.prepare_data(**RAW)
try:
    jax.jit(lambda flag, c: jax.lax.cond(
        flag, lambda: L.kernel(c, **pl), lambda: other.kernel(c, **po)))(True, 1.5)
    raise AssertionError("results holding different static classes were joined")
except TypeError as e:
    assert "pytree structure" in str(e), e

print("STATIC-HOST-SHARED-OK")
