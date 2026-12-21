"""Reopen relocated core programs and compare to independent native RK results."""
import json
from pathlib import Path
import shutil
import sys
import tempfile

import jax
import jax.numpy as jnp
from jax.experimental import checkify
import numpy as np
from flatppl import Context

jax.config.update("jax_enable_x64", True)


def compare(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)
    return np.max(np.abs(actual - expected))


def verify(bundle, native):
    meta = json.loads((bundle / "map.json").read_text())
    model = Context().load(bundle / "main.flatppl").set(**meta["sizes"])
    density = model.logdensity(dtype="float64", target="cpu", unconstrained=True, jacobian=True)
    predict = model.query("expected", inputs=["point"]).compile(dtype="float64", target="cpu")
    coords = meta["coordinates"]
    names = [coords[key] for key in density.flat.names]
    assert len(set(names)) == len(names) == len(coords) == len(native["names"])
    assert set(names) == set(native["names"])
    order = [native["names"].index(name) for name in names]
    assert order != list(range(len(order))), "fixture no longer exercises coordinate reordering"
    # FlatPPL emits checked indexing for the scan. Keep these checks in
    # the compiled program and surface any failure before comparing values.
    vg = jax.jit(checkify.checkify(jax.value_and_grad(density.flat.fn)))
    errors = []
    for case in native["points"]:
        u = jnp.asarray(np.asarray(case["u"])[order])
        err, (lp, gradient) = vg(u)
        err.throw()
        point = density.constrain(density.flat.unravel(u))
        errors.append((
            compare(predict({"point": point}), case["mu"]),
            compare(lp, case["lp"]),
            compare(gradient, np.asarray(case["gradient"])[order]),
        ))
    assert len(errors) == 3
    return len(names), len(errors), *np.max(errors, axis=0)


def main(root):
    print("case", "dimension", "points", "max_abs_mu", "max_abs_lp", "max_abs_grad", sep="\t")
    cases = sorted((root / "native").glob("*.json"))
    models = {d.name for d in (root / "models").iterdir() if d.is_dir()}
    if len(cases) != 6 or {p.stem for p in cases} != models:
        raise ValueError("expected six matching RK reference files and model directories")
    for path in cases:
        with tempfile.TemporaryDirectory() as work:
            copied = shutil.copytree(root / "models" / path.stem, Path(work) / "copy")
            result = verify(copied, json.loads(path.read_text()))
            print(path.stem, *result, sep="\t", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
