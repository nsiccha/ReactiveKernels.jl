"""Reproduce the strict select pullback in FlatPPL without an RK model.

Run with the pins in README.md. At either bound the comparison is false,
so the selected expression is x. This checks which arm receives the
cotangent at equality, where a clamp has no two-sided derivative.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
from flatppl import Context

jax.config.update("jax_enable_x64", True)


def check():
    failures = []
    with TemporaryDirectory() as root:
        path = Path(root) / "main.flatppl"
        for op in ("<", ">"):
            path.write_text(f'''flatppl_compat = "0.1"
x = elementof(reals)
inputs = x
outputs = ifelse(x {op} 5.0, 5.0, x)
''')
            f = Context().load(path).compile(target="cpu", dtype="float64", checks="raise")
            for x in (4.0, 5.0, 6.0):
                value, slope = map(float, jax.value_and_grad(f)(x))
                clipped = x < 5.0 if op == "<" else x > 5.0
                expected = (5.0, 0.0) if clipped else (x, 1.0)
                print(op, x, value, slope, expected)
                if (value, slope) != expected:
                    failures.append((op, x, value, slope, expected))
    assert not failures, failures


if __name__ == "__main__":
    check()
