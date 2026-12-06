# Random draws

A kernel draws random numbers with pure functions of a 64-bit key and a 64-bit
counter. A draw has no generator state: the same key and counter always give
the same number, so a kernel that draws stays a pure graph, a run can be split
or resumed at any counter, and native Julia, [`cpp_source`](cpp.md) and
[`jax_source`](jax.md) compute the same draws (JAX's normals to rounding, as Emitted draws below
explains).

| Function | Result |
| --- | --- |
| `random_uniform(key, counter)` | A `Float64` on the open interval (0, 1) |
| `random_normal(key, counter)` | A standard normal `Float64` |
| `random_bool(key, counter)` | A fair `Bool` |
| `random_uniforms(key, start, n)` | `n` uniforms at counters `start` to `start + n - 1` |
| `random_normals(key, start, n)` | `n` normals at counters `start` to `start + n - 1` |
| `random_fold(key, data)` | A new key for the label `data` |

## Keys and counters

Every draw is one block of Threefry2x32 with 20 rounds, the counter-based
generator of Salmon, Moraes, Dror and Shaw ("Parallel random numbers: as easy
as 1, 2, 3", SC11) and JAX's default. The block maps the key and the counter,
each split into its high and low 32-bit words, to 64 random bits. The uniform
is the top 52 bits `m` as `(m + 1/2) / 2^52`, from `2^-53` to `1 - 2^-53`,
so it never equals 0 or 1. The normal is the inverse normal distribution
function of that uniform, by Wichura's algorithm AS 241 (as R's `qnorm`), so
one counter gives one normal. The Bool is the top bit.

Keys and counters are `Int64` values standing for their two's-complement bits:
any seed is a key, negative values included. Natively any integer is read
modulo `2^64`; emitted code takes `Int64` and `Int32` values, and `cpp_source`
also `UInt64` and `UInt32` ones (0.1.544 and later).

Give each purpose its own key with `random_fold(key, data)`: fold a chain
index into a seed, then a transition index into the chain's key. Within one
key, use each counter for one draw. A Bool and a uniform at the same counter
read the same bits, so they are not independent of each other.

```@example random
using ReactiveKernels

@kernel transition_draws(seed::Int64, transition::Int64, dimension::Int64) = begin
    key = random_fold(seed, transition)
    momentum = random_normals(key, 0, dimension)
    acceptance = random_uniform(key, dimension)
end

momentum = prepare(transition_draws; want=:momentum)
draws = momentum(2026, 3, 4)
@assert draws == [random_normal(random_fold(2026, 3), c) for c in 0:3]
@assert draws != momentum(2026, 4, 4)
draws
```

The momentum reads counters 0 to `dimension - 1` and the acceptance uniform
the next counter, so the two never share bits.

## Emitted draws

`random_fold` and `random_uniform` are the two primitives each emitter
translates; the normal, the Bool and the vector fills are recorded source over
them, so every backend evaluates the same arithmetic.

- `cpp_source` emits Random123's Threefry2x32 block (D. E. Shaw Research) with
  its BSD license notice, in both runtimes. The block needs only `<cstdint>`
  and `<cstring>`, so a portable build has no dependency beyond the C++
  standard library.
- `jax_source` calls JAX's own `jax.extend.random.threefry_2x32`, vectorized
  over broadcast keys and counters. Keys and counters need JAX's 64-bit mode,
  which a `float_type = Float32` module leaves off, so such a module rejects
  the random functions with a `JAXEmissionError`.
  A JAX array's length is static, so a fill's `n` must be known when JAX
  traces, such as an input's length (`random_normals(key, 0, length(x))`); a
  length counted by a runtime integer raises a `JAXEmissionError`.
- `js_source` does not translate them yet.

Folds, uniforms and Bools agree bit for bit across the three. In C++, a normal
whose uniform lies within 0.425 of 1/2, about 85% of them, uses only
products, sums and one division, and agrees bit for bit where the compiler
does not fuse a multiply and an add. GCC and Clang both fuse by default in C++
when the target has fused multiply-add instructions (arm64, or x86-64 with
`-march=native`), so compile with `-ffp-contract=off`; baseline x86-64 has
none. The other normals also call `log` and `sqrt`, whose last bit can differ
between math libraries. XLA fuses
multiply-adds where the processor has them, so `jax_source` normals agree with
native Julia to rounding (within a few units in the last place), not bit for
bit.

This host program checks the emitted portable entry against the native draws.

```@example random
portable = cpp_source(transition_draws;
    want=:momentum, name=:momentum_draws, runtime=:portable)
expected = momentum(2026, 3, 4)
host = """
#include <cmath>
#include <cstdint>
extern "C" int momentum_draws(int64_t, int64_t, int64_t, double*, int64_t, int64_t*);
int main() {
    const double expected[] = {$(join(repr.(expected), ", "))};
    double values[4];
    int64_t length = -1;
    if (momentum_draws(2026, 3, 4, values, 4, &length) != 0 || length != 4) return 1;
    for (int i = 0; i < 4; ++i)
        if (std::fabs(values[i] - expected[i]) > 1e-14 * std::fabs(expected[i])) return 2;
    return 0;
}
"""
compiler = Sys.which("c++")
compiler === nothing && error("this example requires a C++17 compiler")
mktempdir() do directory
    write(joinpath(directory, "draws.cpp"), portable)
    write(joinpath(directory, "host.cpp"), host)
    executable = joinpath(directory, "draws")
    run(`$compiler -std=c++17 -fno-exceptions $directory/draws.cpp $directory/host.cpp -o $executable`)
    run(`$executable`)
end
(; emitted_draws_checked=true, notice=occursin("D. E. Shaw Research", portable))
```

## Relation to JAX's own keys

`random_fold(key, data)` with `0 <= data < 2^32` equals the key data of
`jax.random.fold_in` applied to the raw Threefry key whose two words are those
of `key`, so keys derived on either side agree. The draws themselves differ
from `jax.random.uniform` and `jax.random.normal`, which turn the bits into
floats differently; a module that must match native Julia calls the
ReactiveKernels functions.
