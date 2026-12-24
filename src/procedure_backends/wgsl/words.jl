# The random draws of `src/random.jl` in a shader. Threefry works on 32-bit words,
# which WGSL has. A key that `random_fold` gives fills 64 bits, though, and an `Int`
# of the shader has 32: such a key is there as its two words (`Wide` in `blocks.jl`).
# A seed or a counter is one of the shader's numbers, with its sign extended.

# These stay calls in the typed code, and the printer knows them.
@noinline upper_word(x::Union{Int64,UInt64}) = Base.compilerbarrier(:const, 0x00000000)::UInt32
@noinline joined_words(high::UInt32, low::UInt32) = (Base.donotdelete(high, low); Base.compilerbarrier(:const, 0)::Int64)

@inline _words(x::Union{Int64,UInt64}) = (upper_word(x), x % UInt32)
@inline _words(x::Integer) = _words(x % Int64)
@inline _words(x::UInt32) = (0x00000000, x)
@inline _block(key, counter) = Random123.threefry(_words(key), _words(counter), Val(20))

# `(m + 1/2) / 2^52` of the top 52 bits `m` of a block, cut to the 24 digits that a
# 32-bit number has: they are its significand, and the zeros before them give the
# exponent. Rounded, the largest would be 1. `src/jax_random.jl` cuts in the same way.
@inline function _unit32(high::UInt32, low::UInt32)
    low = (low & 0xfffff000) | 0x00000800
    zeros = high != 0 ? leading_zeros(high) : 32 + leading_zeros(low)
    top = high == 0 ? low << (zeros - 32) : zeros == 0 ? high : (high << zeros) | (low >> (32 - zeros))
    reinterpret(Float32, (((126 - zeros) % UInt32) << 23) | ((top >> 8) & 0x007fffff))
end
# A uniform below 1/2, and `u - 1` above: `1 - u` is that of the opposite bits.
@inline function _signed_unit32(high::UInt32, low::UInt32)
    upper = high >= 0x80000000
    distance = _unit32(upper ? ~high : high, upper ? ~low : low)
    upper ? -distance : distance
end
# The remainder of the 64 bits by a number below 2^31, one bit of `low` at a time.
@inline function _remainder(high::UInt32, low::UInt32, n::UInt32)
    left = high % n
    for bit in 31:-1:0
        left = (left << 1) | ((low >> bit) & 0x00000001)
        left >= n && (left -= n)
    end
    left
end
# As `_random_index_reduce`: 0 asks for another word. A word that does so is below
# 2^64 mod n, and so has no upper half.
@inline function _index32(high::UInt32, low::UInt32, n::UInt32)
    if high == 0
        skipped = _remainder(0xffffffff, 0xffffffff, n) + 0x00000001
        skipped != n && low < skipped && return 0x00000000
    end
    _remainder(high, low, n) + 0x00000001
end

@on_gpu random_fold(key::Integer, data::Integer) = joined_words(_block(key, data)...)
@in_singles random_uniform(key::Integer, counter::Integer) = Float64(_unit32(_block(key, counter)...))
@in_singles _random_signed_uniform(key, counter) = Float64(_signed_unit32(_block(key, counter)...))
@on_gpu _random_index_candidate(word::Int64, n::Int64) = _index32(_words(word)..., n % UInt32) % Int64
