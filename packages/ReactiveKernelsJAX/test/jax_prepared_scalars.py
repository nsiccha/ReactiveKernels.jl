# A prepared integer scalar read only in arithmetic is a traced leaf of the
# prepared data: one jitted function serves every value. One a use needs while
# tracing stays a StaticInt: its value sets a shape, so a new value retraces.
import importlib.util, os, sys
import numpy as np
import jax
import jax.numpy as jnp

d = sys.argv[1]
sys.path.insert(0, d)


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(d, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def close(a, b, rtol=1e-14):
    assert abs(a - b) <= rtol * max(1.0, abs(b)), (a, b)


def jitted(fn):
    traces = []

    def f(q, data):
        traces.append(1)
        return fn(q, **data)

    return jax.jit(jax.value_and_grad(f)), traces


# Without x64 (a Float32 module, loaded before any module turns it on) JAX
# narrows a traced 64-bit integer silently (2**33 + 5 becomes 5), so n::Int
# stays a StaticInt: a value int32 cannot hold raises instead. The narrower
# integers and Bool are traced with their dtypes.
m = load("mix32")
assert jnp.asarray(np.int64(1)).dtype == np.int32, "x64 is on"
from mix32_case import VALUE
data = m.prepare_data(n=7, k=-3, u=4, flag=True)
assert type(data["n"]).__name__ == "StaticInt", data["n"]
assert [np.asarray(data[x]).dtype for x in ("k", "u", "flag")] == \
    [np.int32, np.uint8, np.bool_], data
close(float(jax.jit(m.kernel)(np.float32(1.3), **data)), VALUE, rtol=1e-5)
try:
    jax.jit(m.kernel)(np.float32(1.3), **m.prepare_data(n=2**33 + 5, k=-3, u=4, flag=True))
except OverflowError:
    pass
else:
    raise AssertionError("n = 2**33 + 5 did not raise in a module without x64")
jax.config.update("jax_enable_x64", True)

# The row's case: one trace for every n, value q*n and gradient n.
m = load("arithmetic")
jf, traces = jitted(m.kernel)
structures = set()
for n in (2, 3, 5, -4):
    data = m.prepare_data(n=n)
    assert type(data["n"]).__name__ != "StaticInt", data["n"]
    structures.add(jax.tree_util.tree_structure(data))
    value, grad = jf(4.0, data)
    assert float(value) == 4.0 * n and float(grad) == n, (n, value, grad)
assert len(traces) == 1 and len(structures) == 1, (traces, structures)

# Int, Int32, UInt8 and Bool in arithmetic: the declared dtypes, one trace.
m = load("mix")
from mix_cases import CASES
jf, traces = jitted(m.kernel)
for n, k, u, flag, value, grad in CASES:
    data = m.prepare_data(n=n, k=k, u=u, flag=flag)
    assert [np.asarray(data[x]).dtype for x in ("n", "k", "u", "flag")] == \
        [np.int64, np.int32, np.uint8, np.bool_], data
    v, g = jf(1.3, data)
    close(float(v), value)
    close(float(g), grad)
    close(float(m.kernel(1.3, **data)), value)
assert len(traces) == 1, traces

# Static controls: each value sets a shape and retraces; values and gradients
# are the native ones.
from static_cases import CASES
seen = {}
for name, names, args, value, grad in CASES:
    m = seen.setdefault(name, (load(name),) + jitted(load(name).kernel))
    data = m[0].prepare_data(**dict(zip(names, args)))
    key = "flag" if name == "branched" else "n"
    assert key in data or name == "shared_extent", (name, list(data))
    assert key not in data or type(data[key]).__name__ == "StaticInt", (name, data[key])
    v, g = m[1](1.3, data)
    close(float(v), value)
    close(float(g), grad)
for name, (_, _, traces) in seen.items():
    assert len(traces) == 2, (name, traces)

# Each key is classified by its own uses: n traced, m static.
m = load("mixed")
jf, traces = jitted(m.kernel)
x = np.array([0.5, 1.5, 2.5, 3.5, 4.5])
for n, k in ((2, 3), (7, 3), (7, 4)):
    data = m.prepare_data(x=x, n=n, m=k)
    assert type(data["m"]).__name__ == "StaticInt" and type(data["n"]).__name__ != "StaticInt"
    v, g = jf(1.3, data)
    close(float(v), 1.3 * n + 1.3 * x[:k].sum())
    close(float(g), n + x[:k].sum())
assert len(traces) == 2, traces

# Two functions share prepare_data: n a slice needs is a StaticInt for both.
m = load("two_uses")
data = m.prepare_data(x=x, n=3)
assert type(data["n"]).__name__ == "StaticInt", data["n"]
close(float(m.scaled(1.3, **data)), 3.9)
close(float(m.summed(1.3, **data)), 1.3 * x[:3].sum())
print("PREPARED-SCALARS-OK")
