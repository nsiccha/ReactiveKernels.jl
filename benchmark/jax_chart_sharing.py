"""Compare a partial-centering chart composed in JAX with the chart in the RK graph.

    kb-jax-python -I benchmark/jax_chart_sharing.py OUTPUT_DIRECTORY

OUTPUT_DIRECTORY is what benchmark/jax_chart_sharing.jl wrote: one `J<J>/`
directory per group count holding `model_coords.py` (`jax_source(built, plan;
values = (:z_location, :z_log_scale))`), `charted.py` (`jax_source(built, plan;
cells)`), `data.json` and, optionally, `native.json`.

For each J, at the packed point 0.1 sin(1:n), the script first checks the
charted module: against the native model density, against the model module at
c = t, against a chart composed in JAX around the model module ("option 1") at
three chart values, its `to_model`, `endpoints` and `CELLS`, and the re-charting
recipe of examples/jax_centering.py. It then counts instructions of the
compiled value and gradient of the model, option 1 and the charted module,
times them (median over repeats of the mean of warmed, synchronized calls; CPU,
x64, single-thread XLA unless XLA_FLAGS is set) and counts the charted
function's traces and jit cache entries across the three chart values. It exits
non-zero if a check fails.
"""

import os

os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import hashlib
import importlib.util
import json
import pathlib
import platform
import re
import sys
import time

sys.dont_write_bytecode = True  # loading examples/jax_centering.py leaves no cache in the checkout

import jax
import jax.numpy as jnp
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CELL, LOCATION, LOG_SCALE = "z", "z_location", "z_log_scale"
CHARTS = (0.0, 0.3, 1.0)
OPS = ("dot", "exponential", "log", "gather", "scatter", "fusion")
failures = []


def emit(record):
    print(json.dumps(record), flush=True)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    emit({"module": name, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return module


def check(name, actual, expected, rtol):
    """Largest absolute difference relative to max(1, largest |expected|)."""
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    error = float("inf")
    if actual.shape == expected.shape:
        scale = max(1.0, float(np.max(np.abs(expected), initial=0.0)))
        error = float(np.max(np.abs(actual - expected), initial=0.0)) / scale
    require(name, error <= rtol, {"relative_error": error, "tolerance": rtol})


def require(name, ok, detail=None):
    emit({"check": name, "ok": bool(ok), "detail": detail})
    if not ok:
        failures.append(name)


def option1(model, target):
    """The chart composed in JAX around the model-coordinate density.

    The endpoints come from `constrain`'s `values`; they read no `z`, so the
    chart coordinates' other entries suffice. Returns (density, to_model).
    """
    def to_model(q, chart, p):
        entry = model.parameters(p)[CELL]
        block = slice(entry["start"], entry["stop"])
        values = model.constrain(q, **p)
        loc, ls = values[LOCATION], values[LOG_SCALE]
        c = chart[CELL]
        m = target * loc + jnp.exp(target * ls) * (q[block] - c * loc) * jnp.exp(-c * ls)
        term = jnp.sum((target - c) * jnp.broadcast_to(ls, m.shape))
        return q.at[block].set(m), term

    def density(q, chart, p):
        u, term = to_model(q, chart, p)
        return model.log_density(u, **p) + term

    return density, lambda q, chart, p: to_model(q, chart, p)[0]


def counts(f, args):
    text = jax.jit(f).lower(*args).compile().as_text()
    return {op: len(re.findall(r"= [^ ]+ " + re.escape(op) + r"\(", text)) for op in OPS}, len(text)


def median_us(f, args, repeats=7, seconds=0.2):
    jitted = jax.jit(f)
    jax.block_until_ready(jitted(*args))
    start = time.perf_counter()
    jax.block_until_ready(jitted(*args))
    calls = max(10, int(seconds / max(time.perf_counter() - start, 1e-7)))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(calls):
            out = jitted(*args)
        jax.block_until_ready(out)
        samples.append((time.perf_counter() - start) / calls * 1e6)
    return float(np.median(samples)), calls


def run(directory, recipe):
    J = int(directory.name[1:])
    model = load(directory / "model_coords.py", f"model_coords_{J}")
    charted = load(directory / "charted.py", f"charted_{J}")
    raw = json.loads((directory / "data.json").read_text())
    data = dict(J=raw["J"], K=raw["K"], X=np.array(raw["X"]), g=np.array(raw["g"]), y=np.array(raw["y"]))
    pm, pc = model.prepare_data(**data), charted.prepare_data(**data)
    n = model.dimension(pm)
    require(f"J={J} same dimension", charted.dimension(pc) == n, [n, charted.dimension(pc)])
    require(f"J={J} same layout", charted.parameters(pc) == model.parameters(pm))
    require(f"J={J} CELLS", [sorted(cell) for cell in charted.CELLS] == [["level", "name", "target"]]
            and charted.CELLS[0]["name"] == CELL, charted.CELLS)
    target = float(charted.CELLS[0]["target"])
    q = jnp.asarray(0.1 * np.sin(np.arange(1, n + 1)))

    model_f = lambda q, chart, p: model.log_density(q, **p)
    charted_f = lambda q, chart, p: charted.log_density(q, chart, **p)
    option1_f, option1_to_model = option1(model, target)

    native = directory / "native.json"
    if native.exists():
        check(f"J={J} model module vs native", model_f(q, None, pm),
              json.loads(native.read_text())["log_density_at_sin"], 1e-12)
    identity = {CELL: target}
    check(f"J={J} charted at c=t vs model", charted_f(q, identity, pc), model_f(q, None, pm), 1e-12)
    check(f"J={J} to_model at c=t", charted.to_model(q, identity, **pc), q, 1e-12)
    values = model.constrain(q, **pm)
    for c in CHARTS:
        chart = {CELL: c}
        check(f"J={J} c={c} log density vs option 1", charted_f(q, chart, pc), option1_f(q, chart, pm), 1e-12)
        check(f"J={J} c={c} gradient vs option 1", jax.grad(charted_f)(q, chart, pc),
              jax.grad(option1_f)(q, chart, pm), 1e-8)
        check(f"J={J} c={c} to_model vs option 1", charted.to_model(q, chart, **pc),
              option1_to_model(q, chart, pm), 1e-12)
        ends = charted.endpoints(q, chart, **pc)[CELL]
        check(f"J={J} c={c} endpoint location", ends["location"], values[LOCATION], 1e-12)
        check(f"J={J} c={c} endpoint log_scale", ends["log_scale"], values[LOG_SCALE], 1e-12)

    # The documented re-charting recipe against direct evaluation at the new chart.
    chart, new = {CELL: CHARTS[1]}, {CELL: CHARTS[2]}
    step = jax.jit(jax.value_and_grad(charted_f))
    value, gradient = step(q, chart, pc)
    q_new, shift = recipe.rechart(charted, q, chart, new, pc)
    value_new, gradient_new = step(q_new, new, pc)
    check(f"J={J} re-charted log density", value + shift, value_new, 1e-12)
    check(f"J={J} re-charted model point", charted.to_model(q_new, new, **pc), charted.to_model(q, chart, **pc), 1e-12)
    _, pullback = jax.vjp(lambda r: recipe.rechart(charted, r, new, chart, pc), q_new)
    (moved,) = pullback((gradient, jnp.asarray(-1.0)))
    check(f"J={J} moved gradient", moved, gradient_new, 1e-8)

    # One compile across chart values: Python floats, as a sampler passes them.
    traces = []

    def traced(q, chart, p):
        traces.append(None)
        return charted_f(q, chart, p)

    jitted = jax.jit(jax.value_and_grad(traced))
    for c in CHARTS:
        jax.block_until_ready(jitted(q, {CELL: c}, pc))
    entries = jitted._cache_size() if hasattr(jitted, "_cache_size") else None
    require(f"J={J} one trace across {len(CHARTS)} chart values", len(traces) == 1 and entries in (1, None),
            {"traces": len(traces), "cache_entries": entries})

    rows = []
    for label, f, args in (("model", model_f, (q, {CELL: CHARTS[1]}, pm)),
                           ("option1", option1_f, (q, {CELL: CHARTS[1]}, pm)),
                           ("charted", charted_f, (q, {CELL: CHARTS[1]}, pc))):
        grad_f = jax.value_and_grad(f)
        ops, size = counts(grad_f, args)
        us, calls = median_us(grad_f, args)
        row = {"J": J, "N": len(data["y"]), "function": label, "median_us": us, "calls": calls,
               "hlo_chars": size, **ops}
        emit(row)
        rows.append(row)
    return rows, {"J": J, "traces": len(traces), "cache_entries": entries}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = pathlib.Path(sys.argv[1])
    emit({"python": platform.python_version(), "jax": jax.__version__, "devices": [str(d) for d in jax.devices()],
          "xla_flags": os.environ.get("XLA_FLAGS")})
    recipe = load(HERE.parent / "examples" / "jax_centering.py", "jax_centering")
    directories = sorted((d for d in root.glob("J*") if d.is_dir()), key=lambda d: int(d.name[1:]))
    if not directories:
        sys.exit(f"no J<J>/ directories under {root}: run benchmark/jax_chart_sharing.jl first")
    results = [run(d, recipe) for d in directories]
    print()
    print(f"{'J':>6} {'function':>8} {'dot':>4} {'exp':>4} {'median us':>10}")
    for rows, compile in results:
        for row in rows:
            print(f"{row['J']:>6} {row['function']:>8} {row['dot']:>4} {row['exponential']:>4} {row['median_us']:>10.1f}")
        print(f"{compile['J']:>6} charted traces {compile['traces']}, jit cache entries {compile['cache_entries']} "
              f"across {len(CHARTS)} chart values")
    for rows, _ in results:
        dots = {row["function"]: row["dot"] for row in rows}
        emit({"J": rows[0]["J"], "charted_dots_equal_model": dots["charted"] == dots["model"], "dots": dots})
    if failures:
        sys.exit(f"{len(failures)} check(s) failed: {failures}")


if __name__ == "__main__":
    main()
