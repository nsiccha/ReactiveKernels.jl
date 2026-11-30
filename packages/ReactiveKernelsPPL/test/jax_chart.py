# Evaluate a `jax_source(built, plan; cells)` module (todo 1ysve2w) for
# test_jax_chart.jl, which compares what it prints with the native charted
# program.
#
#     python jax_chart.py <charted.py> <charted_args.py> <model.py> <model_args.py> <points.py> <dots>
#
# The args files define `ARGS` and `raw_data` (test/jax_python.jl's
# `_rk_jax_args`) for each module's `prepare_data`; the points file defines
# `POINTS` (chart coordinates) and `CHARTS` (one dict of chart values per
# evaluation: a float, or an array of the cell's shape, per cell; one run
# passes one kind, so one trace serves it). `<dots>` is `dots` to also count
# the HLO `dot` operations of
# the compiled value and gradient of both modules' `log_density`.
# Prints a Julia NamedTuple: arrays as `(shape, values)` in Julia's linear
# (column-major) order.
import importlib.util, json, math, re, sys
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


charted = load(sys.argv[1], "rk_charted")
model = load(sys.argv[3], "rk_model")
import jax
import jax.numpy as jnp

cargs, margs, pts = namespace(sys.argv[2]), namespace(sys.argv[4]), namespace(sys.argv[5])
prepared = charted.prepare_data(**cargs["raw_data"](cargs["ARGS"]))
model_prepared = model.prepare_data(**margs["raw_data"](margs["ARGS"]))
POINTS = [np.asarray(q, dtype=np.float64) for q in pts["POINTS"]]
CHARTS = pts["CHARTS"]


def scalar(v):
    v = float(v)
    return "NaN" if math.isnan(v) else ("Inf" if v == math.inf else ("-Inf" if v == -math.inf else repr(v)))


def jl(x):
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


# One trace of the value and gradient serves every point and chart value: the
# chart dict's Python floats are traced, never static.
traces = [0]


def density(q, chart):
    traces[0] += 1
    return charted.log_density(q, chart, **prepared)


value_and_grad = jax.jit(jax.value_and_grad(density))
others = {name: jax.jit(lambda q, chart, f=getattr(charted, name): f(q, chart, **prepared))
          for name in ("log_prior", "log_likelihood", "log_jacobian", "to_model", "endpoints")}
results = []
for q in POINTS:
    for chart in CHARTS:
        value, grad = value_and_grad(q, chart)
        row = {"value": value, "grad": grad}
        row.update({name: f(q, chart) for name, f in others.items()})
        # A chart value may also be a 0-d array.
        arrays = {k: np.asarray(v, dtype=np.float64) for k, v in chart.items()}
        row["value_0d"] = charted.log_density(q, arrays, **prepared)
        # `constrain` against the model module's at `to_model`, entry by
        # entry, scaled by max(1, |model value|).
        mine = charted.constrain(q, chart, **prepared)
        theirs = model.constrain(row["to_model"], **model_prepared)
        gaps = jax.tree_util.tree_map(
            lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b)) /
                                      np.maximum(1.0, np.abs(np.asarray(b))), initial=0.0)),
            mine, theirs)
        row["constrain_gap"] = max(jax.tree_util.tree_leaves(gaps), default=0.0)
        # `from_model` (single-level cells only) inverts `to_model`, entry by
        # entry, scaled by max(1, |q|).
        if hasattr(charted, "from_model"):
            back = np.asarray(charted.from_model(row["to_model"], chart, **prepared))
            row["from_model_gap"] = float(np.max(np.abs(back - q) / np.maximum(1.0, np.abs(q)),
                                                 initial=0.0))
        results.append(row)

out = {"results": results, "traces": traces[0], "cells": charted.CELLS,
       "parameters": {k: {"start": int(v["start"]), "stop": int(v["stop"])}
                      for k, v in charted.parameters(prepared).items()},
       "model_parameters": {k: {"start": int(v["start"]), "stop": int(v["stop"])}
                            for k, v in model.parameters(model_prepared).items()}}

if sys.argv[6] == "dots":
    # The measurement of brief if3cfb: the prepared data as jit arguments, and
    # `= <type> dot(` in the compiled HLO text.
    def dots(f, *args):
        text = jax.jit(f).lower(*args).compile().as_text()
        return len(re.findall(r"= [^ ]+ dot\(", text))
    q = jnp.asarray(POINTS[0])
    out["charted_dots"] = dots(jax.value_and_grad(
        lambda q, chart, p: charted.log_density(q, chart, **p)), q, CHARTS[0], prepared)
    out["model_dots"] = dots(jax.value_and_grad(
        lambda u, p: model.log_density(u, **p)), q, model_prepared)

print("(" + ", ".join(k + " = " + jl(v) for k, v in out.items()) + ",)")
