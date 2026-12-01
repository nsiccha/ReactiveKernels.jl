# Evaluate a `jax_source(built, plan; structure = true)` module for
# test_jax_structure.jl, which compares what it prints with the program.
#
#     python jax_structure.py <module.py> <args.py> <plain.py> <plain_args.py> <points.py>
#
# The args files define `ARGS` and `raw_data` (test/jax_python.jl's
# `_rk_jax_args`) for each module's `prepare_data`: `<plain.py>` is the same
# model's module without `structure`. The points file defines `POINTS`
# (packed coordinates) and `CHARTS` (`None`, or one chart dict per point for a
# charted module, whose `to_model` then maps each point to the plain module's
# coordinates). Prints a Julia NamedTuple: arrays as `(shape, values)` in
# Julia's linear (column-major) order.
import importlib.util, json, math, sys
import numpy as np


def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def namespace(path):
    ns = {"np": np}
    exec(open(path).read(), ns)
    return ns


module = load(sys.argv[1], "rk_structure")
plain = load(sys.argv[3], "rk_plain")
import jax
import jax.numpy as jnp

args, pargs, pts = namespace(sys.argv[2]), namespace(sys.argv[4]), namespace(sys.argv[5])
prepared = module.prepare_data(**args["raw_data"](args["ARGS"]))
plain_prepared = plain.prepare_data(**pargs["raw_data"](pargs["ARGS"]))
POINTS = [np.asarray(q, dtype=np.float64) for q in pts["POINTS"]]
CHARTS = pts["CHARTS"]


def scalar(v):
    v = float(v)
    return "NaN" if math.isnan(v) else ("Inf" if v == math.inf else ("-Inf" if v == -math.inf else repr(v)))


def jl(x):
    if x is None:
        return "nothing"
    if isinstance(x, dict):
        return "Dict(" + ", ".join(json.dumps(str(k)) + " => " + jl(v) for k, v in x.items()) + ")"
    if isinstance(x, (list, tuple)):
        return "Any[" + ", ".join(jl(v) for v in x) + "]"
    if isinstance(x, str):
        return json.dumps(x)
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return repr(x)
    a = np.asarray(x)
    if a.ndim == 0:
        return repr(int(a)) if a.dtype.kind in "iu" else scalar(a)
    return ("(shape = (" + "".join("%d," % d for d in a.shape) + "), values = Float64[" +
            ", ".join(scalar(v) for v in np.asarray(a, dtype=np.float64).reshape(-1, order="F")) + "])")


def call(f, q, k):
    return f(q, **prepared) if CHARTS is None else f(q, CHARTS[k], **prepared)


results = []
for k, q in enumerate(POINTS):
    q = jnp.asarray(q)
    values = call(module.structure_values, q, k)
    # The Jacobian of each role value in the packed coordinates.
    jacobians = {}
    for stmt, info in module.STRUCTURE["statements"].items():
        jacobians[stmt] = {}
        for role in values["statements"][stmt]:
            f = lambda z, s=stmt, r=role: jnp.atleast_1d(call(module.structure_values, z, k)["statements"][s][r])
            jacobians[stmt][role] = np.asarray(jax.jacfwd(f)(q))
    row = {"values": values, "jacobians": jacobians,
           "log_density": call(module.log_density, q, k)}
    # At the model point, the plain module's density and the structure values
    # of the module without a chart.
    u = q if CHARTS is None else module.to_model(q, CHARTS[k], **prepared)
    row["plain_log_density"] = plain.log_density(u, **plain_prepared)
    row["model_point"] = u
    results.append(row)

print("(" + ", ".join([
    "structure = " + jl(module.STRUCTURE),
    "reads = " + jl(module.observation_reads(prepared)),
    "parameters = " + jl(module.parameters(prepared)),
    "results = " + jl(results),
]) + ",)")
