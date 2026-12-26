# Random draws in 32 bits

The [random draws](random.md) of a kernel read 64-bit keys and counters.
A module emitted with `jax_source(...; float_type = Float32)` leaves JAX's
64-bit mode off (0.2.243 and later draw there; earlier versions refuse). The
kernel is the same source, and its draws are the same draws:

| Draw | In a `Float32` module |
| --- | --- |
| Folds, Bools, indices | The same bits, the same Bool, the same index |
| Uniforms | The `Float64` uniform cut to 24 significant bits, `Float32(u, RoundToZero)` |
| Normals | The `Float64` normal to `Float32` rounding, in both tails too |
| Gammas | The `Float64` gamma to `Float32` rounding, except as described below |

The cut keeps a uniform inside (0, 1) and on its side of 1/2. Rounding to
nearest would turn the largest uniforms into 1.

## Keys

A 64-bit key does not fit one of the module's integers, so `random_fold`
returns one of JAX's typed keys, the dtype of `jax.random.key`. A typed key is a
scalar: scans, branches, records, plates and `jax.vmap` carry it, and it
can enter or leave the module. The module draws from it, folds it and passes it
on, also where it draws nothing itself (0.2.345 and later; an earlier module
without a draw refuses the key). Arithmetic on a key, or storing it in an
integer array, raises JAX's type error while tracing.

An ordinary integer is a key or a counter too, read as the 64-bit integer of
the same value. JAX without its 64-bit mode refuses a Python integer
outside the 32-bit range and silently keeps only the low 32 bits of a NumPy
`int64`. Pass a wider seed as a typed key:
`jax.random.wrap_key_data(words, impl="threefry2x32")` of a `uint32` array
holding its two 32-bit words, high word first.

A loop or scan that replaces its key at every step
(`key = random_fold(key, i)`) must start from a typed key: a fold, such as
`random_fold(seed, 0)`, or a typed key passed in. JAX refuses a carry that
starts as an integer and becomes a key.

## Gamma draws

The gamma's acceptance test compares `Float32` values, so it can accept
another attempt than the `Float64` test where the two sides differ by less
than `Float32` rounding. Such a draw takes a different value.
