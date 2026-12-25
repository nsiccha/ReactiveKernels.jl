# Integers in JAX data

`prepare_data` of a [JAX module](jax.md) casts each entry of the raw data to the type that the
kernel declares. For an integer or `Bool` it must be the same number after the cast
(RK 0.2.312):

| Declared | Accepted | `ValueError` |
| --- | --- | --- |
| `Int` | `2`, `2.0`, another integer width | `2.5`, `nan`, `None`, `2.0**63` |
| `UInt8` | `200`, `200.0` | `300`, `-1` |
| `Bool` | `True`, `1`, `0.0` | `2`, `"0"` |

The error names the entry as Python indexes it, counting from 0, and a field by its name:
`` `counts[0]` is 1.5, which Int64 does not hold `` or `` `cfg.m` is 1.5, which Int64 does not hold ``.
The native kernel is stricter: it refuses every `Float64` for an `Int`, also `2.0`.
