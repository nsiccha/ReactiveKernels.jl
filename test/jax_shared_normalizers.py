"""Where a law's normalizer runs in the traced, vmapped gradient of a plate.

    python jax_shared_normalizers.py MODULE.py PARAMETERS

The last two inputs of the module's `kernel` are data, one entry per cell; the
PARAMETERS before them are mapped over four chains. Prints the shape of every
log-gamma and digamma result, one line each.
"""
import importlib.util
import sys

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
spec = importlib.util.spec_from_file_location("module", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
parameters = tuple(jnp.linspace(2.0, 3.0, 4) + i for i in range(int(sys.argv[2])))
data = jnp.linspace(0.5, 1.5, 7), jnp.linspace(0.2, 2.0, 7)


def walk(graph):
    if hasattr(graph, "eqns"):
        for eq in graph.eqns:
            yield eq
            for child in eq.params.values():
                yield from walk(child)
    elif isinstance(graph, (list, tuple)):
        for child in graph:
            yield from walk(child)
    elif hasattr(graph, "jaxpr"):
        yield from walk(graph.jaxpr)


gradient = jax.vmap(jax.value_and_grad(lambda p: module.kernel(*p, *data)))
for eq in walk(jax.make_jaxpr(gradient)(parameters)):
    if eq.primitive.name in ("lgamma", "digamma"):
        print(eq.primitive.name, *eq.outvars[0].aval.shape)
