# Counter-based random draws inside kernels (snag portable-cpp-rng-bcd9879c,
# user decision 1f5aydo): each draw is a pure function of a 64-bit key and a
# 64-bit counter, so a kernel that draws stays a pure graph and every backend
# computes the same numbers.
#
# One block of Threefry2x32 with 20 rounds (Salmon, Moraes, Dror and Shaw,
# "Parallel random numbers: as easy as 1, 2, 3", SC11) maps the key and the
# counter, each split into its high and low 32-bit words, to two output words,
# joined high word first. The block comes from established implementations:
# Random123.jl natively, a transcription of D. E. Shaw Research's Random123
# `threefry.h` in emitted C++ (`packages/ReactiveKernelsCpp/src/cpp_random.jl`) and emitted JavaScript
# (`packages/ReactiveKernelsJS/src/js_random.jl`), and JAX's own `threefry_2x32`, its default generator,
# in `jax_source` (`packages/ReactiveKernelsJAX/src/jax_random.jl`). The tests check all four against
# Random123's known-answer vectors.
#
# The emitters supply the block operations and unsigned index reduction.
# Other draws and vector fills are recorded source over them.

# A 64-bit integer's high and low 32-bit words, as Threefry2x32 takes a key or
# a counter. `x % UInt64` reads an `Int64` as its two's-complement bits.
@inline function _random_words(x::Integer)
    bits = x % UInt64
    ((bits >> 32) % UInt32, bits % UInt32)
end

# The block's two output words joined high word first.
@inline function _random_bits(key::Integer, counter::Integer)
    high, low = Random123.threefry(_random_words(key), _random_words(counter), Val(20))
    (UInt64(high) << 32) | UInt64(low)
end

# The top 52 bits `m` of a block as `(m + 1/2) / 2^52`: an odd multiple of
# 2^-53 from 2^-53 to 1 - 2^-53, computed exactly (with 53 bits, `m + 1/2`
# would round to 2^53 at the largest `m`, giving 1).
#
# A program whose floats are `Float32` (`jax_source(...; float_type = Float32)`)
# reads this uniform with its significand cut to 24 bits,
# `Float32(u, RoundToZero)`. The cut keeps it below 1 and on its side of 1/2,
# where rounding to nearest would reach both. A normal reads
# `_random_signed_uniform` cut in the same way, so neither tail loses digits.
@inline _random_unit(bits::UInt64) = (Float64(bits >> 12) + 0.5) * 0x1.0p-52

"""
    random_fold(key, data) -> Int64

A new key derived from `key` and the integer `data`: the 64 bits of one
Threefry2x32-20 block of `key` at counter `data`, read as an `Int64`. Fold a
chain index, a transition or any other label into a key to give each its own
stream of draws, as JAX's `fold_in` does: for `0 <= data < 2^32`,
`random_fold(key, data)` equals the key data of `jax.random.fold_in` of the raw
Threefry key whose high and low words are those of `key`.

Keys and counters are 64-bit integers: an `Int64` stands for its
two's-complement bits, so any seed works and `random_fold` results are keys
too. Natively any `Integer` works the same way, read modulo `2^64`.

See also [`random_uniform`](@ref), [`random_normal`](@ref).
"""
random_fold(key::Integer, data::Integer) = _random_bits(key, data) % Int64

"""
    random_uniform(key, counter) -> Float64

A uniform draw on the open interval (0, 1), a pure function of the 64-bit
`key` and `counter`: the top 52 bits `m` of one Threefry2x32-20 block give
`(m + 1/2) / 2^52`, from `2^-53` to `1 - 2^-53`. Every value is exact, so
native Julia, `cpp_source`, `jax_source` and `js_source` return the same
`Float64` for the same key and counter. A `jax_source` module with
`float_type = Float32` returns it cut to 24 significant bits,
`Float32(u, RoundToZero)`, which is still inside (0, 1).

Different counters under one key, and different keys, give independent draws;
the same key and counter always give the same draw. A kernel that needs `n`
draws reads `n` distinct counters, or folds a label into its key with
[`random_fold`](@ref).

```
@kernel draws(seed::Int64, t::Int64) = begin
    key = random_fold(seed, t)
    u = random_uniform(key, 0)
    z = random_normal(key, 1)
end
```
"""
random_uniform(key::Integer, counter::Integer) = _random_unit(_random_bits(key, counter))

# A block's uniform `u` by its nearer end of (0, 1): `u` below 1/2, `u - 1`
# above, both exact. The distance to 1 is then as precise as the distance to 0
# in a `Float32` program too, which reads it from the block's bits.
@_record_source function _random_signed_uniform(key, counter)
    u = random_uniform(key, counter)
    return ifelse(u < 0.5, u, u - 1.0)
end

# The standard normal quantile of a uniform `u` in (0, 1), given as
# `p = _random_signed_uniform(key, counter)`: Wichura's Algorithm AS 241
# (PPND16; Applied Statistics 37, 477-484, 1988), the algorithm R's `qnorm`
# uses, with its coefficients as StatsFuns' `_qnorm_ker1`/`_qnorm_ker2` carry
# them. Each polynomial is written out as separate products and sums, without
# `muladd`, so a backend that does not contract them into fused multiply-adds
# rounds every step as native Julia does. `q` is `u - 1/2`, exactly. Only the
# tails, `abs(q) > 0.425`, call `log` and `sqrt`.
@_record_source function _random_normal_quantile(p)
    q = ifelse(p < 0, p + 0.5, p - 0.5)
    if abs(q) <= 0.425
        r = 0.180625 - q * q
        numerator = ((((((2509.0809287301226727 * r + 33430.575583588128105) * r +
            67265.770927008700853) * r + 45921.953931549871457) * r +
            13731.693765509461125) * r + 1971.5909503065514427) * r +
            133.14166789178437745) * r + 3.387132872796366608
        denominator = ((((((5226.495278852545925 * r + 28729.085735721942674) * r +
            39307.89580009271061) * r + 21213.794301586595867) * r +
            5394.1960214247511077) * r + 687.1870074920579083) * r +
            42.313330701600911252) * r + 1.0
        return q * numerator / denominator
    end
    tail = sqrt(-log(abs(p)))
    value = if tail <= 5.0
        s = tail - 1.6
        (((((((0.00077454501427834140764 * s + 0.0227238449892691845833) * s +
            0.24178072517745061177) * s + 1.27045825245236838258) * s +
            3.64784832476320460504) * s + 5.7694972214606914055) * s +
            4.6303378461565452959) * s + 1.42343711074968357734) /
        (((((((1.05075007164441684324e-9 * s + 0.0005475938084995344946) * s +
            0.0151986665636164571966) * s + 0.14810397642748007459) * s +
            0.68976733498510000455) * s + 1.6763848301838038494) * s +
            2.05319162663775882187) * s + 1.0)
    else
        s = tail - 5.0
        (((((((2.01033439929228813265e-7 * s + 2.71155556874348757815e-5) * s +
            0.0012426609473880784386) * s + 0.026532189526576123093) * s +
            0.29656057182850489123) * s + 1.7848265399172913358) * s +
            5.4637849111641143699) * s + 6.6579046435011037772) /
        (((((((2.04426310338993978564e-15 * s + 1.4215117583164458887e-7) * s +
            1.8463183175100546818e-5) * s + 0.0007868691311456132591) * s +
            0.0148753612908506148525) * s + 0.13692988092273580531) * s +
            0.59983220655588793769) * s + 1.0)
    end
    return q < 0 ? -value : value
end

"""
    random_normal(key, counter) -> Float64

A standard normal draw, a pure function of the 64-bit `key` and `counter`:
the inverse normal distribution function (Wichura's AS 241, as R's `qnorm`)
of [`random_uniform(key, counter)`](@ref random_uniform). One counter gives
one normal, so a run can be split or resumed at any counter.

`cpp_source`, `jax_source` and `js_source` evaluate the same arithmetic. In
C++ and JavaScript, a draw whose uniform lies within 0.425 of 1/2 (about 85%
of them) uses only products, sums and one division and agrees bit for bit
where the compiler does not fuse a multiply and an add (JavaScript never
fuses). C++ from ReactiveKernelsCpp 0.1.40 or later turns that off itself. C++
from an older version needs `-ffp-contract=off` when the target has fused
multiply-add instructions (arm64, or x86-64 with `-march=native`). The other draws also call
`log` and `sqrt`, whose last bit can differ between math libraries. XLA fuses
multiply-adds where the processor has them, so `jax_source` normals agree to
rounding.
"""
@_record_source random_normal(key, counter) =
    _random_normal_quantile(_random_signed_uniform(key, counter))

"""
    random_bool(key, counter) -> Bool

A fair Bool draw, a pure function of the 64-bit `key` and `counter`: the top
bit of the block [`random_uniform`](@ref) reads, that is
`random_uniform(key, counter) >= 0.5`. Use a counter of its own; the same
counter's uniform is not independent of it.
"""
@_record_source random_bool(key, counter) = random_uniform(key, counter) >= 0.5

# Unsigned negation wraps, so -n % n is 2^w % n for a w-bit word.
# Removing that many words from the bottom leaves complete cycles of
# residues. Zero signals a retry and can never be a one-based index.
@inline _random_index_reduce(word::T, n::T) where {T<:Unsigned} =
    word < (-n % n) ? zero(T) : word % n + one(T)

@inline _random_index_candidate(word::Int64, n::Int64) =
    Int64(_random_index_reduce(word % UInt64, UInt64(n)))

"""
    random_index(key, counter, n::Int64) -> Int64

Draw a uniform index in `1:n`. A nonpositive count throws a `DomainError`.
The count can change at runtime. Use a distinct counter for each draw,
for example `[random_index(seed, i, length(x)) for i in 1:count]`.

The draw uses the key [`random_fold(key, counter)`](@ref random_fold).
Starting at counter zero under that key, it takes the first unsigned
64-bit word `w` at least `2^64 mod n` and returns `1 + (w mod n)`.
Retries never consume another draw's counter. Julia, C++, JAX and
JavaScript give the same index.
"""
@_record_source function random_index(key::Integer, counter::Integer, n::Int64)
    index = 0
    if n <= 0
        throw(DomainError(n, "random_index needs a positive count"))
    else
        stream = random_fold(key, counter)
        attempt = 0
        while index == 0
            index = _random_index_candidate(random_fold(stream, attempt), n)
            attempt = attempt + 1
        end
    end
    return index
end

# The fills are comprehensions because each draw reads only its own counter.
# `jax_source` then maps one draw over the counters, where a loop that stores
# into an array would run one step per draw (snag jax-random-fills-0bb8b2f6).
# An empty range would hide a negative count, so each fill checks it.

"""
    random_uniforms(key, start, n) -> Vector{Float64}

`n` uniform draws, `random_uniform(key, start + i - 1)` for `i` in `1:n`.
In `jax_source`, `n` must be known when JAX traces, such as an input's length.
"""
@_record_source function random_uniforms(key, start, n)
    n < 0 && throw(ArgumentError("random_uniforms needs a count of at least 0"))
    return [random_uniform(key, start + (i - 1)) for i in 1:n]
end

"""
    random_normals(key, start, n) -> Vector{Float64}

`n` standard normal draws, `random_normal(key, start + i - 1)` for `i` in
`1:n`. In `jax_source`, `n` must be known when JAX traces, such as an input's
length.
"""
@_record_source function random_normals(key, start, n)
    n < 0 && throw(ArgumentError("random_normals needs a count of at least 0"))
    return [random_normal(key, start + (i - 1)) for i in 1:n]
end

# Gamma(a, 1) for a finite a >= 1 by Marsaglia and Tsang's method ("A simple
# method for generating gamma variables", ACM TOMS 26(3), 363-372, 2000), as
# JAX's `jax.random.gamma`, NumPy and Distributions.jl draw it. Attempt j
# (from 0) reads its normal at counter 2j and its uniform at 2j + 1 of
# `stream`, and the first accepted attempt gives the draw. Each attempt is
# accepted with probability above 0.95, so the loop ends with probability 1
# and takes 1.05 attempts or fewer on average. The squeeze uses only
# arithmetic; the logarithmic test runs only where it fails.
@_record_source function _random_gamma_marsaglia_tsang(stream, a)
    d = a - 1 / 3
    c = 1 / sqrt(9 * d)
    value = NaN
    attempt = 0
    accepted = false
    while !accepted
        z = random_normal(stream, 2 * attempt)
        v = 1 + c * z
        if v > 0
            v = v * v * v
            u = random_uniform(stream, 2 * attempt + 1)
            zz = z * z
            if (u < 1 - 0.0331 * (zz * zz)) || (log(u) < 0.5 * zz + d * (1 - v + log(v)))
                value = d * v
                accepted = true
            end
        end
        attempt = attempt + 1
    end
    return value
end

"""
    random_gamma(key, counter, shape) -> Float64

A Gamma draw with shape `shape` and scale 1, a pure function of the 64-bit
`key` and `counter` and of `shape`: Marsaglia and Tsang's method, the one JAX's
`jax.random.gamma`, NumPy and Distributions.jl use, reading its normals and
uniforms from the key `random_fold(key, counter)`. One counter gives one
draw, as for [`random_normal`](@ref), so use each counter of `key` once.
Attempt `j` (from 0) reads [`random_normal`](@ref) at counter `2j` and
[`random_uniform`](@ref) at `2j + 1` of that key; a shape below 1 draws
Gamma(`shape + 1`) and multiplies it by `u^(1 / shape)`, with `u` the uniform
at counter `-1`.

Other laws follow from it: `scale * random_gamma(key, counter, shape)` is
Gamma(`shape`, `scale`), `scale / random_gamma(key, counter, shape)` is
InverseGamma(`shape`, `scale`), and `2 * random_gamma(key, counter, nu / 2)` is
a chi-squared draw with `nu` degrees of freedom.

A NaN shape gives NaN. A shape that is not positive, or is infinite, throws a
`DomainError`, in emitted code too. `cpp_source`, `jax_source` and `js_source`
translate it with the same counters, so they draw the native value to rounding:
see the guide's Gamma draws section for when a last bit can differ.
"""
@_record_source function random_gamma(key, counter, shape)
    a = float(shape)
    value = NaN
    if isnan(a)
        value = NaN
    elseif (a <= 0) | (a == Inf)
        throw(DomainError(shape, "random_gamma(key, counter, shape) needs a finite shape > 0"))
    elseif a < 1
        stream = random_fold(key, counter)
        value = _random_gamma_marsaglia_tsang(stream, a + 1) *
            exp(log(random_uniform(stream, -1)) / a)
    else
        value = _random_gamma_marsaglia_tsang(random_fold(key, counter), a)
    end
    return value
end

"""
    random_gammas(key, start, n, shape) -> Vector{Float64}

`n` Gamma draws with shape `shape` and scale 1,
`random_gamma(key, start + i - 1, shape)` for `i` in `1:n`. In `jax_source`,
`n` must be known when JAX traces, such as an input's length.
"""
@_record_source function random_gammas(key, start, n, shape)
    n < 0 && throw(ArgumentError("random_gammas needs a count of at least 0"))
    return [random_gamma(key, start + (i - 1), shape) for i in 1:n]
end
