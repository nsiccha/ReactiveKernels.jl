# Random draws

A kernel draws random numbers with pure functions of a 64-bit key and a 64-bit
counter. A draw has no generator state: the same key and counter always give
the same number, so a kernel that draws stays a pure graph, a run can be split
or resumed at any counter, and native Julia, [`cpp_source`](cpp.md),
[`jax_source`](jax.md) and `js_source` compute the same draws (normals in the
tails or under FMA contraction and gamma draws to rounding, as Emitted draws
and Gamma draws below explain).

| Function | Result |
| --- | --- |
| `random_uniform(key, counter)` | A `Float64` on the open interval (0, 1) |
| `random_normal(key, counter)` | A standard normal `Float64` |
| `random_bool(key, counter)` | A fair `Bool` |
| `random_index(key, counter, n)` | A uniform `Int64` in `1:n` |
| `random_uniforms(key, start, n)` | `n` uniforms at counters `start` to `start + n - 1` |
| `random_normals(key, start, n)` | `n` normals at counters `start` to `start + n - 1` |
| `random_gamma(key, counter, shape)` | A Gamma(`shape`, 1) `Float64` |
| `random_gammas(key, start, n, shape)` | `n` Gamma draws at counters `start` to `start + n - 1` |
| `random_fold(key, data)` | A new key for the label `data` |

## Keys and counters

Every draw uses Threefry2x32 with 20 rounds, the counter-based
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
using ReactiveKernels, ReactiveKernelsCpp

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

## Julia's own generators

`@kernel` refuses `randn()` and other draws of Julia's `Random` (RK 0.2.379):
all cells of a plate could get one number. A generator made from a seed is
accepted:

```@example random
using Random

@kernel seeded(seed::Int64, n::Int64) = begin
    noise = randn(Xoshiro(seed), n)
end
@assert prepare(seeded)(1, 3) == randn(Xoshiro(1), 3)
```

## Sampling with replacement

Give each selection its own counter. Increasing `count` then preserves
the earlier indices, even if an individual draw needs several attempts.

```@example random
@kernel selections(seed::Int64, n::Int64, count::Int64) = begin
    indices = [random_index(seed, i, n) for i in 1:count]
end

select_indices = prepare(selections; want=:indices)
indices = select_indices(17, 3, 8)
@assert indices[1:4] == select_indices(17, 3, 4)
@assert isempty(select_indices(17, 3, 0))
indices
```

The number of choices `n` can be any positive `Int64` at runtime.
A draw with `n <= 0` raises a `DomainError` (portable C++ status 4,
a failed check in JAX). An empty comprehension makes no draws.

Scaling a floating-point uniform can favor some indices. For example,
the `2^52` possible values of `random_uniform` cannot be split evenly
among three choices. Instead `random_index` reads unsigned 64-bit words
from the key `random_fold(seed, i)`, starting at counter zero. It skips
words below `2^64 mod n` and returns one plus the remainder of the first
accepted word divided by `n`. The accepted range contains a whole number
of cycles of the `n` remainders, so each index has the same number of
accepted words.

## Gamma draws

`random_gamma(key, counter, shape)` draws from the Gamma distribution with
shape `shape` and scale 1 by Marsaglia and Tsang's method ("A simple method
for generating gamma variables", ACM Transactions on Mathematical Software 26,
2000), the method of `jax.random.gamma`, NumPy and Distributions.jl. Each
attempt turns a normal into a candidate and accepts it with a uniform, with
probability above 0.95, so a draw takes at most 1.05 attempts on average. The
attempts read the key `random_fold(key, counter)`: attempt `j`, from 0, reads
its normal at counter `2j` and its uniform at counter `2j + 1`. A shape below
1 draws Gamma(`shape + 1`) and multiplies it by `u^(1 / shape)`, with `u` the
uniform at counter `-1` of that key. One counter of `key` therefore gives one
draw, as for a normal. The draw at a counter is not independent of the
uniform at the same counter, so give each counter one draw, of whichever
kind.

Other laws are a scale or a ratio of a Gamma(`a`, 1) draw `g`:

| Law | Draw |
| --- | --- |
| Gamma with shape `a` and scale `s` | `s * g` |
| Gamma with shape `a` and rate `b` | `g / b` |
| InverseGamma(`a`, `b`) | `b / g` |
| Chi-squared with `nu` degrees of freedom | `2 * g` with `a = nu / 2` |

A Student-t draw with `nu` degrees of freedom is a normal times the square
root of an InverseGamma(`nu / 2`, `nu / 2`) variance, with the two from
different keys:

```@example random
@kernel student_t_draws(seed::Int64, nu::Float64, x::Vector{Float64}) = begin
    normals = random_normals(random_fold(seed, 1), 0, length(x))
    variances = (nu / 2) ./ random_gammas(random_fold(seed, 2), 0, length(x), nu / 2)
    draws = normals .* sqrt.(variances)
end

student_t = prepare(student_t_draws; want = :draws)
t = student_t(2026, 4.0, zeros(5))
@assert t ≈ random_normals(random_fold(2026, 1), 0, 5) .*
    sqrt.(2.0 ./ random_gammas(random_fold(2026, 2), 0, 5, 2.0))
t
```

A NaN shape gives NaN. A shape that is zero, negative or infinite throws a
`DomainError`. In emitted C++, the exception runtime throws and the portable
runtime returns its domain-error status. A `jax_source` module raises it as
a failed check, and a `js_source` module throws `JuliaError("DomainError", ...)`.
No derivative with respect to the shape is defined yet:
differentiating through the attempts would miss that which attempt is
accepted depends on the shape.

`cpp_source`, `jax_source` and `js_source` read the same counters. A draw is arithmetic on
its accepted normal (with `exp` and `log` of one uniform for a shape below 1),
so it agrees with native Julia as that normal does: see Emitted draws below.
The acceptance test also compares a `log`. A math library whose `log`
differs in the last bit can change the test's outcome only for a draw whose
test lands within rounding of its boundary, about one draw in `10^16`. That
draw then takes a later attempt, and so a different value.

## Emitted draws

The emitters translate `random_fold`, `random_uniform` and the unsigned
arithmetic in `random_index`. The normal, the Bool, the gamma draw and
the vector fills use recorded source over the same block operations.

- `cpp_source` emits Random123's Threefry2x32 block (D. E. Shaw Research) with
  its BSD license notice, in both runtimes. The block needs only `<cstdint>`
  and `<cstring>`, so a portable build has no dependency beyond the C++
  standard library.
- `jax_source` calls JAX's own `jax.extend.random.threefry_2x32`, vectorized
  over broadcast keys and counters. A `float_type = Float32` module draws
  without JAX's 64-bit mode: see [Random draws in 32 bits](jax-random.md).
  A JAX array's length is static, so a fill's `n` must be known when JAX
  traces, such as an input's length (`random_normals(key, 0, length(x))`); a
  length counted by a runtime integer raises a `JAXEmissionError`.
  Since 0.2.244 a fill is [one `jax.vmap`](jax-array-loops.md#Random-fills)
  over its counters.
- `js_source` (0.2.156 and later) emits Random123's Threefry2x32-20 block with
  its BSD license notice using JavaScript's 32-bit unsigned operations and
  `Uint32Array`, with no external library. Because a JavaScript `Number` is
  exact only up to `2^53`, `random_fold` and `random_index` return signed
  64-bit `BigInt` values. Inputs used only as random keys, counters or index
  bounds accept either an exact `Number` integer (`|x| <= 2^53`) or a
  64-bit `BigInt`. A vector read accepts a single such index or a vector
  of indices. Arithmetic that requires a `Number` raises `JSEmissionError`
  on these results. Dynamic fill lengths work at run time.

Folds, uniforms, indices and Bools agree bit for bit across all four, with
`Float64` uniforms. In C++ and
JavaScript, a normal whose uniform lies within 0.425 of 1/2, about 85% of
them, uses only products, sums and one division, and agrees bit for bit where
the compiler does not fuse a multiply and an add (JavaScript never fuses). C++
from ReactiveKernelsCpp 0.1.40 or later turns that off itself. C++ from an older
version needs `-ffp-contract=off` when the target has fused multiply-add
instructions (arm64, or x86-64 with `-march=native`). The other normals also call
`log` and `sqrt`, whose last bit can differ between math libraries. XLA fuses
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
