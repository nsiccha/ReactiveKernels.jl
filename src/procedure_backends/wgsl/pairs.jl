# Numbers with more digits than WGSL has: a number is the sum of two of 32 bits, the
# second at most half of the first one's last digit. That gives about 14 digits, in the
# range of 32 bits. `wgsl_source(…; pairs = true)` computes a whole kernel so.

"""
    Pair32(high, low)

The number `high + low`, where `high` is that sum rounded to 32 bits.
"""
struct Pair32
    high::Float32
    low::Float32
end
Pair32(x::Real) = (high = _flushed(Float32(x)); Pair32(high, isfinite(high) ? _flushed(Float32(Float64(x) - Float64(high))) : 0.0f0))
Base.Float64(x::Pair32) = Float64(x.high) + Float64(x.low)

# The functions below are printed as functions of WGSL. Each rounded step whose error
# another step takes back goes through `_kept`: a compiler that may take `(a + b) - a`
# for `b` finds that every correction is 0. An NVIDIA driver does, and it also puts the
# `a` and `b` of two differences together again where it has their sum.

# `a + b` and what its rounding took away, for `abs(a) >= abs(b)` and for any.
@inline _quick(a::Float32, b::Float32) = (s = _kept(a + b); Pair32(s, b - _kept(s - a)))
@inline _two(a::Float32, b::Float32) = (s = _kept(a + b); v = _kept(s - a); Pair32(s, _kept(a - _kept(s - v)) + _kept(b - v)))
# The product and its error, over halves of 12 bits, whose products are exact. A device
# takes a part below 1.2e-38 for 0, so a number below some 1e-30 has fewer digits. A
# choice by size here would mend that, and the shader of a model took twice as long.
@inline _half(a::Float32) = reinterpret(Float32, reinterpret(UInt32, a) & 0xfffff000)
@inline function _product(a::Float32, b::Float32)
    p, ah, bh = _kept(a * b), _half(a), _half(b)
    al, bl = a - ah, b - bh
    Pair32(p, _kept(_kept(_kept(_kept(ah * bh) - p) + _kept(ah * bl)) + _kept(al * bh)) + al * bl)
end
# A sum that is infinite or NaN stands as it is. No operation branches: each is there
# many times in a shader, and compilers take long over branches.
@inline _finite(x::Float32) = reinterpret(UInt32, x) & 0x7f800000 != 0x7f800000
@inline _unless(ok::Bool, value::Pair32, other::Float32) = ifelse(ok, value, Pair32(other, 0.0f0))

@inline function pair_add(a::Pair32, b::Pair32)
    s, t = _two(a.high, b.high), _two(a.low, b.low)
    q = _quick(s.high, s.low + t.high)
    _unless(_finite(s.high), _quick(q.high, q.low + t.low), s.high)
end
@inline function pair_add(a::Pair32, b::Float32)
    s = _two(a.high, b)
    _unless(_finite(s.high), _quick(s.high, s.low + a.low), s.high)
end
@inline function pair_multiply(a::Pair32, b::Pair32)
    p = _product(a.high, b.high)
    _unless(_finite(p.high), _quick(p.high, p.low + (a.high * b.low + a.low * b.high)), p.high)
end
@inline function pair_multiply(a::Pair32, b::Float32)
    p = _product(a.high, b)
    _unless(_finite(p.high), _quick(p.high, p.low + a.low * b), p.high)
end
# By a power of 2, which leaves all digits.
@inline pair_scale(a::Pair32, b::Float32) = Pair32(a.high * b, a.low * b)
@inline pair_negate(a::Pair32) = Pair32(-a.high, -a.low)
@inline pair_size(a::Pair32) = Pair32(abs(a.high), ifelse(a.high < 0, -a.low, a.low))
# A correction is a few of the last digits. A larger one is what a product of tiny numbers
# lost, and the first number alone is then better. WGSL allows a quotient to be off by 2.5
# units of the last digit, and a root by 4.5: `1 / inverseSqrt(x)`, whose errors add up.
@inline _corrects(second::Float32, first::Float32, units::Float32) = abs(second) <= units * 1.1920929f-7 * abs(first)
@inline function pair_divide(a::Pair32, b::Pair32)
    first = a.high / b.high
    left = pair_add(a, pair_negate(pair_multiply(b, first)))
    second = left.high / b.high
    left = pair_add(left, pair_negate(pair_multiply(b, second)))
    _unless(_finite(first) & _finite(b.high) & _corrects(second, first, 4.0f0), pair_add(_quick(first, second), left.high / b.high), first)
end
@inline function pair_root(a::Pair32, root::Float32 = Builtin{:sqrt}()(a.high))
    second = pair_add(a, pair_negate(_product(root, root))).high / (2 * root)
    _unless((a.high > 0) & _finite(root) & _corrects(second, root, 8.0f0), _quick(root, second), root)
end
# `2^n` times the number, in two steps: `2^128` alone would be too large.
@inline function pair_power(a::Pair32, n::Float32)
    k = unsafe_trunc(Int32, n)
    half = k >> 0x00000001
    f, g = _power(half), _power(k - half)
    Pair32(a.high * f * g, a.low * f * g)
end
@inline _power(k::Int32) = reinterpret(Float32, (k + Int32(127)) << 0x00000017)
@inline pair_high(a::Pair32) = a.high
@inline pair_low(a::Pair32) = a.low
@inline function pair_floor(a::Pair32)
    f = floor(a.high)
    _unless(_finite(f), _quick(f, ifelse(f == a.high, floor(a.low), 0.0f0)), f)
end
@inline pair_ceil(a::Pair32) = pair_negate(pair_floor(pair_negate(a)))
@inline pair_trunc(a::Pair32) = (t = pair_floor(pair_size(a)); ifelse(a.high < 0, pair_negate(t), t))
@inline function pair_round(a::Pair32)
    f = round(a.high)
    # Halfway by the first number alone, the second one tells the side.
    d = a.high - f
    side = ifelse((d == 0.5f0) & (a.low > 0), 1.0f0, ifelse((d == -0.5f0) & (a.low < 0), -1.0f0, 0.0f0))
    _unless(_finite(f), _quick(f, ifelse(d == 0, round(a.low), side)), f)
end
@inline pair_less(a::Pair32, b::Pair32) = (a.high < b.high) | ((a.high == b.high) & (a.low < b.low))
@inline pair_at_most(a::Pair32, b::Pair32) = (a.high < b.high) | ((a.high == b.high) & (a.low <= b.low))
@inline pair_equal(a::Pair32, b::Pair32) = (a.high == b.high) & (a.low == b.low)
# Whether the bits are the same. The sign of a zero is that of the first number.
@inline pair_same(a::Pair32, b::Pair32) = (reinterpret(UInt32, a.high) == reinterpret(UInt32, b.high)) & (a.low == b.low)
# Whole numbers, over halves of 16 bits, which 32 bits hold.
@inline pair_of_whole(n::Int32) = _quick(Float32(n >> 0x00000010) * 65536.0f0, Float32(n & Int32(65535)))
# The first number of one just below the end of the range is that end, which a device
# takes for the largest whole number. The sum wraps back into the range.
@inline pair_to_whole(a::Pair32) = (t = pair_trunc(a); ifelse(t.high == 2.1474836f9, typemin(Int32), unsafe_trunc(Int32, t.high)) + unsafe_trunc(Int32, t.low))
@inline pair_to_unsigned(a::Pair32) =
    (t = pair_trunc(a); ifelse(t.high == 4.2949673f9, 0x00000000, unsafe_trunc(UInt32, t.high)) + unsafe_trunc(Int32, t.low) % UInt32)

const _PAIR_FUNCTIONS = Dict{Symbol,Tuple{Any,Tuple,Symbol}}(
    :pair_add => (pair_add, (Pair32, Pair32), :pair), :pair_add_single => (pair_add, (Pair32, Float32), :pair),
    :pair_multiply => (pair_multiply, (Pair32, Pair32), :pair), :pair_multiply_single => (pair_multiply, (Pair32, Float32), :pair),
    :pair_scale => (pair_scale, (Pair32, Float32), :pair), :pair_negate => (pair_negate, (Pair32,), :pair), :pair_size => (pair_size, (Pair32,), :pair),
    :pair_divide => (pair_divide, (Pair32, Pair32), :pair), :pair_root => (pair_root, (Pair32,), :pair),
    :pair_power => (pair_power, (Pair32, Float32), :pair), :pair_high => (pair_high, (Pair32,), :f32), :pair_low => (pair_low, (Pair32,), :f32),
    :pair_floor => (pair_floor, (Pair32,), :pair), :pair_ceil => (pair_ceil, (Pair32,), :pair), :pair_trunc => (pair_trunc, (Pair32,), :pair),
    :pair_round => (pair_round, (Pair32,), :pair), :pair_less => (pair_less, (Pair32, Pair32), :bool),
    :pair_at_most => (pair_at_most, (Pair32, Pair32), :bool), :pair_equal => (pair_equal, (Pair32, Pair32), :bool),
    :pair_same => (pair_same, (Pair32, Pair32), :bool),
    :pair_of_whole => (pair_of_whole, (Int32,), :pair), :pair_to_whole => (pair_to_whole, (Pair32,), :i32),
    :pair_to_unsigned => (pair_to_unsigned, (Pair32,), :u32))

# The functions of Julia that need more digits than those of `storage.jl` have. They
# are ordinary code over `Float64`, whose numbers the item then has as pairs. What
# `_single` gives is one of 32 bits, and so is what is worked out of such numbers and
# literals alone: the start of an iteration, or the last terms of a series. `_paired`
# makes a pair of it again.
@inline _single(x::T) where {T} = Builtin{:single}()(x)
@inline _paired(x::T) where {T} = Builtin{:paired}()(x)
@inline _times_power(x::T, n::T) where {T} = Builtin{:power}()(x, n)
# `heads[1] + z * (heads[2] + … + z * (tails[1] + …))`, the tail in 32 bits.
@inline _series(z::T, heads::Tuple, tails::Tuple) where {T} = T(first(heads)) + z * _series(z, Base.tail(heads), tails)
@inline _series(z::T, ::Tuple{}, tails::Tuple) where {T} = evalpoly(_single(z), map(T, tails))
macro in_pairs(definition)
    esc(:(Base.Experimental.@overlay PAIR_METHODS $definition))
end
# The largest pair: the largest number of 32 bits, and as its second part the largest
# one below half of the first part's last digit.
const _LARGEST_PAIR = 0x1p128 - 0x1p103 - 0x1p79
@in_pairs Base.floatmax(::Type{Float64}) = _LARGEST_PAIR
# The check of a summed plate's sum of squares, as in `storage.jl`. A pair has all its
# digits from 2^-102 on. What a device takes for 0 while it squares a cell and adds it
# is below 2^-123, and from 2^-74 a cell on that is less than a quarter of the last
# digit of the sum.
@in_pairs @inline _plate_square_sum_usable(partial::Float64, count, term::Float64, factor::Float64) =
    isfinite(partial) && partial >= count * 0x1p-74
@inline _doubled(e) = 2 * e + e * e
# `exp(r) - 1` for the rest `r` of `x` after `n` times the logarithm of 2.
@inline function _exp_parts(x::T) where {T}
    n = _taken(round(_single(x) * T(1.4426950408889634)))
    r = (x - _paired(n) * T(0.6931471805599453)) / 16
    e = r + r * r * _series(r, (1 / 2, 1 / 6), (1 / 24, 1 / 120, 1 / 720, 1 / 5040))
    _doubled(_doubled(_doubled(_doubled(e)))), n
end
@in_pairs function Base.exp(x::T) where {T<:_Real32}
    e, n = _exp_parts(x)
    ifelse(x > T(88.72283), T(Inf), ifelse(x < T(-87.33), zero(T), _times_power(1 + e, n)))
end
@in_pairs Base.exp2(x::T) where {T<:_Real32} = exp(x * T(0.6931471805599453))
@in_pairs Base.exp10(x::T) where {T<:_Real32} = exp(x * T(2.302585092994046))
@in_pairs function Base.expm1(x::T) where {T<:_Real32}
    e, n = _exp_parts(x)
    near = _times_power(e, n) + (_times_power(one(T), n) - 1)
    value = ifelse(x > T(88.72283), T(Inf), ifelse(x > 40, _times_power(1 + e, n), ifelse(x < -40, -one(T), near)))
    ifelse(abs(x) < T(1e-20), x, value)
end
@inline function _log_beside_one_in_pairs(x::T) where {T}
    s = x / (2 + x)
    2 * s * _series(s * s, (1, 1 / 3, 1 / 5, 1 / 7, 1 / 9), (1 / 11, 1 / 13, 1 / 15, 1 / 17, 1 / 19))
end
@in_pairs function Base.log(x::T) where {T<:_Real32}
    x < 0 && threw()
    x == 0 && return T(-Inf)
    isfinite(x) || return x
    T(0.7) < x < T(1.4) && return _log_beside_one_in_pairs(x - 1)
    # By way of a number that is neither near 1e38 nor near 1e-38. Each product has its own
    # power of 2 as a literal, by which the digits stay as they are. `2.0^64` is none: Julia
    # leaves its loop in the shader.
    z, shift = ifelse(x > T(0x1p64), (x * T(0x1p-64), T(44.3614195558365)), ifelse(x < T(0x1p-64), (x * T(0x1p64), T(-44.3614195558365)), (x, zero(T))))
    y = _taken(_single(Builtin{:log}()(_single(z))))
    e = exp(y)
    y + 2 * (z - e) / (z + e) + shift
end
@in_pairs function Base.log1p(x::T) where {T<:_Real32}
    x < -1 && threw()
    x == -1 && return T(-Inf)
    isfinite(x) || return x
    T(-0.3) < x < T(0.4) ? _log_beside_one_in_pairs(x) : log(1 + x)
end
# A quarter turn in three numbers of 32 bits.
const _QUARTER_TURN = let whole = big(pi) / 2, a = Float32(whole), b = Float32(whole - a), c = Float32(whole - a - b)
    (Float64(a), Float64(b), Float64(c))
end
@inline function _sincos_in_pairs(x::T) where {T}
    turns = _taken(round(x * T(0.6366197723675814)))
    r = ((x - turns * T(_QUARTER_TURN[1])) - turns * T(_QUARTER_TURN[2])) - turns * T(_QUARTER_TURN[3])
    # An angle beyond some 1e13 has no digits left for its last turn.
    _sincos_in_pairs(turns - 4 * floor(turns / 4), ifelse(abs(r) < 1, r, T(NaN)))
end
@inline function _sincos_in_pairs(turns::T, r::T) where {T}
    z = r * r
    s = r + r * z * _series(z, (-1 / 6, 1 / 120, -1 / 5040, 1 / 362880), (-1 / 39916800, 1 / 6227020800, -1 / 1307674368000))
    c = 1 + z * _series(z, (-1 / 2, 1 / 24, -1 / 720, 1 / 40320), (-1 / 3628800, 1 / 479001600, -1 / 87178291200, 1 / 20922789888000))
    (unsafe_trunc(Int, turns), s, c)
end
@in_pairs Base.sin(x::T) where {T<:_Real32} = isinf(x) ? threw() : ((n, s, c) = _sincos_in_pairs(x); _quarter(n, s, c))
@in_pairs Base.cos(x::T) where {T<:_Real32} = isinf(x) ? threw() : ((n, s, c) = _sincos_in_pairs(x); _quarter(n + 1, s, c))
@in_pairs Base.tan(x::T) where {T<:_Real32} = isinf(x) ? threw() : ((n, s, c) = _sincos_in_pairs(x); isodd(n) ? -c / s : s / c)
@in_pairs Base.sincos(x::T) where {T<:_Real32} = isinf(x) ? threw() : ((n, s, c) = _sincos_in_pairs(x); (_quarter(n, s, c), _quarter(n + 1, s, c)))
@inline _sincospi_in_pairs(x::T) where {T} =
    (y = x - 2 * _taken(round(x / 2)); turns = _taken(round(2 * y)); _sincos_in_pairs(turns, T(pi) * (y - turns / 2)))
@in_pairs Base.sinpi(x::T) where {T<:_Real32} = isinf(x) ? threw() : ((n, s, c) = _sincospi_in_pairs(x); _quarter(n, s, c))
@in_pairs Base.cospi(x::T) where {T<:_Real32} = isinf(x) ? threw() : ((n, s, c) = _sincospi_in_pairs(x); _quarter(n + 1, s, c))
@in_pairs function Base.atan(x::T) where {T<:_Real32}
    isinf(x) && return copysign(T(pi / 2), x)
    # Above 1 by the angle of the inverse, whose tangent is not large.
    a = abs(x)
    r = a > 1 ? 1 / a : a
    y = _taken(_paired(Builtin{:atan}()(_single(r))))
    n, s, c = _sincos_in_pairs(zero(T), y)
    y = y + (r * c - s) / (c + r * s)
    copysign(a > 1 ? T(pi / 2) - y : y, x)
end
@in_pairs function Base.tanh(x::T) where {T<:_Real32}
    abs(x) > 20 && return copysign(one(T), x)
    e = expm1(2 * x)
    e / (e + 2)
end
@in_pairs function Base.asinh(x::T) where {T<:_Real32}
    a = abs(x)
    copysign(a > T(1.6e7) ? log(a) + T(0.6931471805599453) : log1p(a + a * a / (1 + sqrt(a * a + 1))), x)
end
@in_pairs function Base.acosh(x::T) where {T<:_Real32}
    x < 1 && threw()
    t = x - 1
    x > T(1.6e7) ? log(x) + T(0.6931471805599453) : log1p(t + sqrt(t * (t + 2)))
end
@in_pairs function Base.cbrt(x::T) where {T<:_Real32}
    (x == 0) | !isfinite(x) && return x
    small = abs(x) < T(0x1p-66)
    a = ifelse(small, abs(x) * T(0x1p66), abs(x))
    root = _taken(_paired(Builtin{:pow}()(_single(a), T(1 / 3))))
    root -= (root * root * root - a) / (3 * root * root)
    root -= (root * root * root - a) / (3 * root * root)
    copysign(ifelse(small, root * T(0x1p-22), root), x)
end
@in_pairs function Base.:^(x::T, y::T) where {T<:_Real32}
    (y == 0) | (x == 1) && return one(T)
    (x != x) | (y != y) && return x + y
    x == 0 && return y > 0 ? zero(T) : T(Inf)
    x > 0 && return exp(y * log(x))
    whole = floor(y)
    whole == y || threw()
    size = exp(y * log(-x))
    2 * floor(whole / 2) == whole ? size : -size
end
# A literal in `Float32` has too few digits to take an argument apart.
for f in (:exp, :exp2, :exp10, :expm1, :log, :log1p, :sin, :cos, :tan, :sinpi, :cospi, :atan, :tanh, :asinh, :acosh, :cbrt)
    @eval @in_pairs Base.$f(x::Float32) = Float32($f(Float64(x)))
end
@in_pairs Base.sincos(x::Float32) = map(Float32, sincos(Float64(x)))
@in_pairs Base.:^(x::Float32, y::Float32) = Float32(Float64(x)^Float64(y))

# All 52 bits of a draw (`words.jl`), as the first 24 of its digits and the others.
@inline function _unit_pair(high::UInt32, low::UInt32)
    low = (low & 0xfffff000) | 0x00000800
    zeros = high != 0 ? leading_zeros(high) : 32 + leading_zeros(low)
    top, rest = high == 0 ? (low << (zeros - 32), 0x00000000) : zeros == 0 ? (high, low) : ((high << zeros) | (low >> (32 - zeros)), low << zeros)
    Float64(_unit32(high, low)) + Float64((top << 24) | (rest >> 8)) * Float64(reinterpret(Float32, ((71 - zeros) % UInt32) << 23))
end
@in_pairs random_uniform(key::Integer, counter::Integer) = _unit_pair(_block(key, counter)...)
@in_pairs _random_signed_uniform(key, counter) = _signed(_unit_pair, _block(key, counter))

const _PAIR = Symbol("vec2<f32>")
function _pair_literal(x)
    y = Pair32(x)
    isfinite(x) && (isinf(y.high) || y.high == 0 && x != 0) && _too_large(x)
    _op(_PAIR, Float64(y.high), Float64(y.low))
end
_one_number(x) = !isfinite(x) || Float64(Float32(x)) == x
_power_of_two(x) = x isa AbstractFloat && isfinite(x) && x != 0 && abs(significand(x)) == 1

# The variables of an item that hold one number of 32 bits, though the others are pairs:
# those that are `Float32` in Julia, and what `_single` gives and leads to.
function _singles(item::Item)
    singles = Set{Symbol}(s.target for b in item.blocks for s in b.code if s.target !== nothing && item.types[s.target] === :f32)
    single(x::Symbol) = x in singles
    single(x) = false
    function single(x::Expr)
        op, a = x.args[1], x.args[2:end]
        op === :single && return true
        op in (:paired, :load, :bits, :power) && return false
        op === :to && return a[1] === :f32 && single(a[2])
        op === :select && (a = a[1:2])
        any(y -> !(y isa Number), a) && all(y -> y isa Number || single(y), a)
    end
    while true
        pairs = Symbol[s.target for b in item.blocks for s in b.code if s.target in singles && !(s.target in item.narrow) && !single(s.value)]
        isempty(pairs) && return singles
        setdiff!(singles, pairs)
    end
end

_is_read(x) = x isa Expr && (x.args[1] in (:load, :bits) || x.args[1] === :single && _is_read(x.args[2]))

# The item over `Float64` with pairs for its numbers, and its operations on them as
# calls of the functions above. What stands in a buffer is a pair, whose second part
# is `low[region]` entries further on; for a single number of the shader's inputs `low`
# names the second part.
function in_pairs!(item::Item, low)
    types, singles = item.types, _singles(item)
    assigned = Dict{Symbol,Int}()
    for block in item.blocks, s in block.code
        s.target === nothing && continue
        assigned[s.target] = get(assigned, s.target, 0) + 1
        types[s.target] === :f32 && !(s.target in singles) && (types[s.target] = :pair)
    end
    # Single numbers that no step here has rounded: inputs, entries of arrays, and bits.
    read = Set{Symbol}(s.target for b in item.blocks for s in b.code if s.target !== nothing && assigned[s.target] == 1 && _is_read(s.value))
    as_given(x) = x isa Number || x isa Symbol && types[x] === :f32 && (x in read || !haskey(assigned, x))
    fixed(x) = x isa Number || get(assigned, x, 0) <= 1 && !(x in item.open)
    # The variables whose second part is 0, with the first.
    ones = Dict{Symbol,Any}()
    is_pair(x) = x isa Symbol ? types[x] === :pair : x isa Expr && (x.args[1] === _PAIR || x.args[1] === :select && any(is_pair, x.args[2:3]) || x.args[1] === :taken && is_pair(x.args[2]) ||
        haskey(_PAIR_FUNCTIONS, x.args[1]) && _PAIR_FUNCTIONS[x.args[1]][3] === :pair)
    pair(x) = x isa Number ? _pair_literal(x) : is_pair(x) ? x : _op(_PAIR, x, 0.0)
    high(x) = !is_pair(x) ? x : x isa Expr && x.args[1] === _PAIR ? x.args[2] : _op(:pair_high, x)
    one_of(x) = x isa Number ? (_one_number(x) ? x : nothing) : !is_pair(x) ? x : x isa Symbol ? get(ones, x, nothing) :
        x.args[1] === _PAIR && x.args[3] === 0.0 ? x.args[2] : nothing
    negated(x) = x isa Number ? -x : is_pair(x) ? _op(:pair_negate, x) : _op(:neg, x)
    function joined(name, a, b)
        one_of(b) === nothing && one_of(a) !== nothing && ((a, b) = (b, a))
        y = one_of(b)
        y === nothing ? _op(name, pair(a), pair(b)) : name === :pair_multiply && _power_of_two(y) ? _op(:pair_scale, pair(a), y) :
            _op(Symbol(name, "_single"), pair(a), y)
    end
    lowered(x) = x
    lowered(x::Symbol) = haskey(low, x) ? _op(_PAIR, x, low[x]) : x
    function lowered(x::Expr)
        op = x.args[1]
        if op === :load
            (region, class, bool), at = x.args[2], lowered(x.args[3])
            entry_at(k) = _op(:load, (region, class, bool), k)
            return class === :f32 ? _op(_PAIR, entry_at(at), entry_at(_op(:+, at, low[region]))) : entry_at(at)
        end
        a = Any[y isa Tuple ? y : lowered(y) for y in x.args[2:end]]
        op === :single && return high(a[1])
        op === :paired && return pair(a[1])
        op === :kept && (is_pair(a[1]) || as_given(a[1])) && return a[1]
        op in (:is_nan, :is_inf) && return _op(op, high(a[1]))
        op === :power && return _op(:pair_power, pair(a[1]), high(a[2]))
        if op === :to
            to, y = a
            y isa Number && return _op(:to, to, y)
            is_pair(y) && return to === :f32 ? y : to === :i32 ? _op(:pair_to_whole, y) : to === :u32 ? _op(:pair_to_unsigned, y) : _op(:to, to, _op(:pair_high, y))
            from = _kind_of(x.args[3], types)
            to === :f32 && from === :i32 && return _op(:pair_of_whole, y)
            to === :f32 && from === :u32 && return joined(:pair_add, _op(:to, :f32, _op(:lshr_int, y, 16)) |> z -> _op(:*, z, 65536.0), _op(:to, :f32, _op(:&, y, 65535)))
            return _op(:to, to, y)
        elseif op === :select && all(y -> y isa AbstractFloat, a[1:2]) && !all(_one_number, a[1:2])
            return _op(:select, pair(a[1]), pair(a[2]), a[3])
        elseif op === :bits
            return _op(:bits, a[1], high(a[2]))
        elseif op === :(==) && all(y -> y isa Expr && y.args[1] === :bits && is_pair(lowered(y.args[3])), x.args[2:3])
            return _op(:pair_same, map(y -> lowered(y.args[3]), x.args[2:3])...)
        elseif !any(is_pair, a) || op === :taken
            return _op(op, a...)
        elseif op === :select
            return _op(:select, pair(a[1]), pair(a[2]), a[3])
        elseif op === :neg
            return negated(a[1])
        elseif op === :abs
            return _op(:pair_size, a[1])
        elseif op in (:sqrt, :floor, :ceil, :trunc, :round)
            return _op(op === :sqrt ? :pair_root : Symbol("pair_", op), a[1])
        elseif op in (:<, :<=, :(==))
            return _op(op === :< ? :pair_less : op === :<= ? :pair_at_most : :pair_equal, pair(a[1]), pair(a[2]))
        elseif op === :!=
            return _op(:!, _op(:pair_equal, pair(a[1]), pair(a[2])))
        elseif op === :+
            return joined(:pair_add, a...)
        elseif op === :-
            y = one_of(a[2])
            return joined(:pair_add, a[1], negated(y === nothing ? a[2] : y))
        elseif op === :*
            return joined(:pair_multiply, a...)
        elseif op === :fma
            return joined(:pair_add, joined(:pair_multiply, a[1], a[2]), a[3])
        elseif op === :/
            return _power_of_two(a[2]) ? _op(:pair_scale, a[1], 1 / a[2]) : _op(:pair_divide, pair(a[1]), pair(a[2]))
        end
        _refuse("the operation `", op, "` with pairs of 32-bit numbers")
    end
    noted(value, was) = (value isa Expr && (item.was[value] = was); value)
    for block in item.blocks
        code = Assign[]
        for s in block.code
            if s.target !== nothing
                # A whole number as a `Float32` is rounded once, by the device.
                value = s.target in item.narrow && s.value isa Expr && s.value.args[1] === :to ? _op(:to, :f32, lowered(s.value.args[3])) : lowered(s.value)
                value = types[s.target] === :pair ? pair(value) : s.target in item.narrow ? high(value) : value
                y = types[s.target] === :pair && value isa Expr ? one_of(value) : nothing
                y !== nothing && fixed(s.target) && (y isa Symbol || y isa Number) && fixed(y) && (ones[s.target] = y)
                push!(code, Assign(s.target, noted(value, s.value)))
            elseif s.value.args[1] === :store && s.value.args[2][2] === :f32
                (region, class, bool), at, x = s.value.args[2], lowered(s.value.args[3]), lowered(s.value.args[4])
                if !haskey(low, region)
                    push!(code, Assign(nothing, _op(:store, (region, class, bool), at, high(x))))
                    continue
                end
                # Both parts are worked out before the first is stored.
                item.here = 0
                name = _fresh!(item, :both, :pair)
                push!(code, Assign(name, noted(pair(x), s.value.args[4])), Assign(nothing, _op(:store, (region, class, bool), at, _op(:pair_high, name))),
                    Assign(nothing, _op(:store, (region, class, bool), _op(:+, at, low[region]), _op(:pair_low, name))))
            else
                push!(code, Assign(nothing, lowered(s.value)))
            end
        end
        block.code = code
        block.last = _with_value(x -> noted(lowered(x), x), block.last)
    end
    item
end
_kind_of(x::Symbol, types) = types[x]
_kind_of(x, types) = _type(Printer(IOBuffer(), types), x)

# Whether an item reads a number of a region that it can write as well.
_loads(x, region) = false
_loads(x::Expr, region) = x.args[1] === :load && x.args[2][1] === region && x.args[2][2] === :f32 || any(y -> _loads(y, region), x.args[2:end])

# The functions of pairs that `body` calls, as WGSL.
function pair_functions(body)
    needed = sort!([n for n in keys(_PAIR_FUNCTIONS) if occursin(string(n, "("), body)]; by = string)
    join(map(_function_text, needed))
end
function _function_text(name)
    f, arguments, result = _PAIR_FUNCTIONS[name]
    types, values = Dict{Symbol,Symbol}(), Any[]
    named = map(enumerate(arguments)) do (k, T)
        x = Symbol('a' + k - 1)
        if T === Pair32
            parts = Any[Symbol(x, ".x"), Symbol(x, ".y")]
            foreach(n -> types[n] = :f32, parts)
            push!(values, Parts(T, parts))
            string(x, ": ", _PAIR)
        else
            types[x] = _scalar(T)
            push!(values, x)
            string(x, ": ", _TYPE_NAMES[_scalar(T)])
        end
    end
    item = simplify!(item_blocks(f, Any[arguments...], values, types))
    item_text(item; head = string("fn ", name, "(", join(named, ", "), ") -> ", _TYPE_NAMES[result]), result)
end
