"""Read the module emitted by docs/src/jax-structure.md.

Run with: python examples/jax_structure.py structured.py
The read terms reconstruct this model's location without a dense read matrix.
"""
import importlib.util
from pprint import pprint
import sys

import numpy as np


def location_from_reads(module, prepared, parameters):
    """Sum this example's linear parameter contributions (it has no offset)."""
    descriptors = module.STRUCTURE["statements"]["y"]["roles"]["location"]["arrays"]
    reads = module.observation_reads(prepared)["y"]["location"]
    contributions = []
    for name, terms in reads.items():
        value = np.asarray(parameters[name]).ravel(order="F")
        for descriptor, term in zip(descriptors[name], terms, strict=True):
            form = term["form"]
            assert descriptor["form"] == form
            if form == "index":
                assert descriptor["weight"] == "data" and term["weight"] is not None
                contributions.append(term["weight"] * value[term["index"] - 1])
            elif form == "shared":
                assert descriptor["rows"] == descriptor["columns"] == "data"
                contributions.append(term["rows"] * np.dot(term["columns"], value))
            elif form == "matrix":
                assert descriptor["weight"] == "data"
                contributions.append(term["matrix"] @ value)
            else:
                raise ValueError(f"This linear example cannot reconstruct {form!r} reads")
    return sum(contributions)


def check(module, g, x, a, c, beta):
    g, x, a, c = np.asarray(g), np.asarray(x), np.asarray(a), np.asarray(c)
    expected = a[g - 1] + beta * x + (c - c.mean())[g - 1]
    prepared = module.prepare_data(J=len(a), g=g, x=x, y=expected)
    layout = module.parameters(prepared)
    u = np.zeros(module.dimension(prepared))
    for name, value in {"a": a, "c": c, "beta": beta}.items():
        entry = layout[name]
        assert entry["transform"] == "identity"
        u[entry["start"]:entry["stop"]] = np.asarray(value).ravel(order="F")

    result = module.structure_values(u, **prepared)
    parameters = module.constrain(u, **prepared)
    np.testing.assert_allclose(location_from_reads(module, prepared, parameters), expected)
    np.testing.assert_allclose(result["statements"]["y"]["location"], expected)
    np.testing.assert_allclose(result["values"]["mu"], expected)
    np.testing.assert_allclose(result["statements"]["y"]["scale"], parameters["sigma_y"])
    assert np.asarray(result["statements"]["y"]["scale"]).shape == ()
    role = module.STRUCTURE["statements"]["y"]["roles"]["scale"]
    assert (role["feeds"], role["value"]) == ("parameter", "sigma_y")
    assert set(module.STRUCTURE["values"]["mu"]["linear_in"]) == {"a", "beta", "c"}
    return prepared, result


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("structured", sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prepared, values = check(module, [1, 2, 1], [0.0, 1.0, 2.0],
                             [1.0, 2.0], [3.0, 5.0], 2.0)
    for name, value in (("STRUCTURE", module.STRUCTURE),
                        ("observation_reads(prepared)", module.observation_reads(prepared)),
                        ("structure_values(u, **prepared)", values)):
        print(name)
        pprint(value, sort_dicts=False)
    check(module, [3, 1, 2, 3], [1.0, -2.0, 0.5, 3.0],
          [-1.0, 0.5, 2.0], [0.2, -0.5, 0.9], -0.7)
    print("Read terms and evaluated values agree at both bindings and points.")
