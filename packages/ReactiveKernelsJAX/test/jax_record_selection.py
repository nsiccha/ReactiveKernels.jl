import importlib.util
import sys

import jax
import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def regions(graph):
    graph = getattr(graph, "jaxpr", graph)
    result = len(graph.eqns)
    for equation in graph.eqns:
        for value in equation.params.values():
            for child in value if isinstance(value, (tuple, list)) else (value,):
                if hasattr(child, "jaxpr") or hasattr(child, "eqns"):
                    result += regions(child)
    return result


for path, kind in zip(sys.argv[1:], ("records", "nested")):
    module = load(path, kind)
    counts = []
    for n in (3, 21):
        if kind == "records":
            data = {"rows": [np.arange(1, n + 1), np.array([4]), np.array([], dtype=int)]}
        else:
            data = {"indices": np.arange(1, n + 1), "y": np.linspace(0.1, 0.3, n), "w0": np.zeros(n)}
        prepared = module.prepare_data(**data)
        f = lambda x: module.value(x, **prepared)
        counts.append((regions(jax.make_jaxpr(f)(0.4)), regions(jax.make_jaxpr(jax.grad(f))(0.4))))
    print(kind, "primal/reverse region sizes", counts)
    assert counts[0] == counts[1], (kind, counts)
