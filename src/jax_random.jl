# The random primitives of `src/random.jl` in `jax_source`: JAX's own
# Threefry2x32 block (`jax.extend.random.threefry_2x32`, its default
# generator, which matches Random123's known-answer vectors), so a module
# draws the numbers native Julia and `cpp_source` draw. Keys and counters are
# 64-bit integers, which need JAX's 64-bit mode. A `float_type = Float32`
# module leaves that mode off and computes the same draws on 32-bit words
# (`_JAX_RANDOM32_HELPERS`).

const _JAX_RANDOM_BITS = """
def _rk_random_bits(key, counter):
    # One Threefry2x32 block (20 rounds) of each 64-bit key and counter, split
    # into high and low 32-bit words; the output words joined high word first.
    from jax.extend.random import threefry_2x32
    key, counter = jnp.broadcast_arrays(jnp.asarray(key, jnp.int64), jnp.asarray(counter, jnp.int64))
    k = jax.lax.bitcast_convert_type(key, jnp.uint64).ravel()
    c = jax.lax.bitcast_convert_type(counter, jnp.uint64).ravel()
    def block(k, c):
        words = threefry_2x32(((k >> 32).astype(jnp.uint32), (k & 0xFFFFFFFF).astype(jnp.uint32)),
                              jnp.stack([(c >> 32).astype(jnp.uint32), (c & 0xFFFFFFFF).astype(jnp.uint32)]))
        return (words[0].astype(jnp.uint64) << 32) | words[1].astype(jnp.uint64)
    return jax.vmap(block)(k, c).reshape(key.shape)
"""

const _JAX_RANDOM_HELPERS = Dict(
    "_rk_random_uniform" => """
def _rk_random_uniform(key, counter):
    # The top 52 bits m of the block as (m + 1/2) / 2^52, on (0, 1); exact.
    bits = _rk_random_bits(key, counter)
    return ((bits >> 12).astype(jnp.float64) + 0.5) * 2.0 ** -52
""",
    "_rk_random_fold" => """
def _rk_random_fold(key, data):
    # The block's 64 bits as a two's-complement key.
    return jax.lax.bitcast_convert_type(_rk_random_bits(key, data), jnp.int64)
""",
    "_rk_random_index_candidate" => """
def _rk_random_index_candidate(word, count):
    # Unsigned reduction, with zero signalling a retry as in _random_index_reduce.
    w = jax.lax.bitcast_convert_type(word, jnp.uint64)
    # JAX traces the loop even for a negative Python constant. Leave
    # reporting invalid counts to the draw's runtime check.
    n = jax.lax.bitcast_convert_type(jnp.asarray(count, jnp.int64), jnp.uint64)
    return jnp.where(w < (-n % n), 0, w % n + 1).astype(jnp.int64)
""")

# In a `float_type = Float32` module every 64-bit key or counter is a pair of
# 32-bit words. A counter or a seed is one of the module's integers, sign-extended;
# a key from `random_fold` fills 64 bits, so it is one of JAX's typed keys
# (`jax.random.key`'s dtype), a scalar that a scan, a branch and `jax.vmap`
# carry as they carry a number. The module's floats are the `Float64` draws
# cut to 24 significant bits, its indices and Bools the same ones.
const _JAX_RANDOM_WORDS = """
def _rk_random_words(x):
    # The high and low 32-bit words of a 64-bit key or counter: a typed key's
    # data, or an integer's two's-complement bits.
    if isinstance(x, int):
        return jnp.uint32((x >> 32) & 0xFFFFFFFF), jnp.uint32(x & 0xFFFFFFFF)
    x = jnp.asarray(x)
    if jnp.issubdtype(x.dtype, jax.dtypes.prng_key):
        words = jax.random.key_data(x)
        return words[..., 0], words[..., 1]
    high = x >> 32 if x.dtype.itemsize == 8 else x >> 31 if x.dtype == jnp.int32 else jnp.zeros_like(x)
    return high.astype(jnp.uint32), x.astype(jnp.uint32)
"""
const _JAX_RANDOM_BLOCK = """
def _rk_random_block(key, counter):
    # One Threefry2x32 block (20 rounds) of each 64-bit key and counter: its
    # high and low 32-bit output words.
    from jax.extend.random import threefry_2x32
    words = jnp.broadcast_arrays(*_rk_random_words(key), *_rk_random_words(counter))
    block = jax.vmap(lambda k0, k1, c0, c1: threefry_2x32((k0, k1), jnp.stack([c0, c1])))
    out = block(*(w.ravel() for w in words)).reshape(words[0].shape + (2,))
    return out[..., 0], out[..., 1]
"""
const _JAX_RANDOM_UNIT = """
def _rk_random_unit(high, low):
    # (m + 1/2) / 2^52 of the top 52 bits m of a block, cut to float32's 24
    # significant bits, on (0, 1): the leading 24 bits of m + 1/2 are the
    # significand, and the zeros before them give the exponent.
    low = (low >> 12 << 12) | 0x800
    zeros = jnp.where(high != 0, jax.lax.clz(high), 32 + jax.lax.clz(low))
    shift = zeros & 31
    top = jnp.where(high != 0, (high << shift) | (low >> 1 >> (31 - shift)), low << shift)
    return jax.lax.bitcast_convert_type(((126 - zeros) << 23) | ((top >> 8) & 0x7FFFFF), jnp.float32)
"""
const _JAX_KEY_OR_INTEGER = """
def _rk_key_or_integer(x):
    # A 64-bit key as it is, any other integer as a JAX integer.
    if jnp.issubdtype(getattr(x, "dtype", int), jax.dtypes.prng_key):
        return x
    return jnp.asarray(x, dtype=int)
"""

const _JAX_RANDOM32_HELPERS = Dict(
    "_rk_random_uniform" => """
def _rk_random_uniform(key, counter):
    # The block's uniform on (0, 1), cut to float32.
    return _rk_random_unit(*_rk_random_block(key, counter))
""",
    "_rk_random_uniform_pair" => """
def _rk_random_uniform_pair(key, counter):
    # The block's uniform u and 1 - u, each cut to float32 from the exact
    # value: 1 - u is the uniform of the complemented bits.
    high, low = _rk_random_block(key, counter)
    return _rk_random_unit(high, low), _rk_random_unit(~high, ~low)
""",
    "_rk_random_fold" => """
def _rk_random_fold(key, data):
    # The block's 64 bits as a key.
    return jax.random.wrap_key_data(jnp.stack(_rk_random_block(key, data), axis=-1), impl="threefry2x32")
""",
    "_rk_random_index_candidate" => """
def _rk_random_index_candidate(word, count):
    # 1 + w mod n of the 64-bit word w, with zero signalling a retry where
    # w < 2^64 mod n, as in _random_index_reduce. The remainder of w = (high,
    # low) is taken by long division, one bit of low at a time.
    high, low = _rk_random_words(word)
    n = jnp.asarray(count, dtype=int)
    n = n.astype(jnp.result_type(jnp.uint64))
    def remainder(high, low):
        digit = lambda i, r: ((r << 1) | ((low >> (31 - i).astype(jnp.uint32)) & 1).astype(n.dtype)) % n
        first = jnp.broadcast_to(high.astype(n.dtype) % n, jnp.broadcast_shapes(high.shape, n.shape))
        return jax.lax.fori_loop(0, 32, digit, first)
    ones = ~jnp.uint32(0)
    skipped = (remainder(ones, ones) + 1) % n
    skipped_high, skipped_low = (skipped >> 16 >> 16).astype(jnp.uint32), skipped.astype(jnp.uint32)
    retry = (high < skipped_high) | ((high == skipped_high) & (low < skipped_low))
    return jnp.where(retry, 0, remainder(high, low) + 1).astype(int)
""")

# Whether the module being emitted is a float32 one that draws, so that an
# integer of the program may be a typed key: known once it is emitted, which
# `_jax_module_text` then does again.
const _JAX_TYPED_KEYS_KEY = :reactivekernels_jax_typed_keys
_jax_typed_keys() = get(task_local_storage(), _JAX_TYPED_KEYS_KEY, false)::Bool
_jax_with_typed_keys(f) = task_local_storage(f, _JAX_TYPED_KEYS_KEY, true)
_jax_key_or_integer!(ctx::_JaxContext) = _jax_helper!(ctx, "_rk_key_or_integer", _JAX_KEY_OR_INTEGER)

_jax_reads_integers(::Union{typeof(random_uniform),typeof(random_normal)}) = true

# A float32 module's normal reads the uniform and its complement, both from
# the block's bits. The arithmetic is `random_normal`'s own.
function _jax_elementwise_call(ctx::_JaxContext, f::typeof(random_normal), args::Vector{_PyVal})
    _jax_float_type() === Float32 && !any(a -> _jax_is_array(a.T), args) || return nothing
    pair = _jax_bind!(ctx, :uniform, _PyVal(_jax_random32_code(ctx, f, "_rk_random_uniform_pair", args),
                                            Tuple{Float64,Float64})).code
    _jax_call(ctx, _random_normal_quantile, [_PyVal(pair * "[0]", Float64), _PyVal(pair * "[1]", Float64)])
end

_jax_elementwise_call(ctx::_JaxContext, f::typeof(random_uniform), args::Vector{_PyVal}) =
    _jax_random_call(ctx, f, "_rk_random_uniform", args)
_jax_elementwise_call(ctx::_JaxContext, f::typeof(random_fold), args::Vector{_PyVal}) =
    _jax_random_call(ctx, f, "_rk_random_fold", args)
_jax_elementwise_call(ctx::_JaxContext, f::typeof(_random_index_candidate), args::Vector{_PyVal}) =
    _jax_random_call(ctx, f, "_rk_random_index_candidate", args)

function _jax_random_call(ctx::_JaxContext, f, name, args::Vector{_PyVal})
    _jax_float_type() === Float32 && return _jax_result(f, args, _jax_random32_code(ctx, f, name, args))
    _jax_random_operands(ctx, f, args)
    _jax_helper!(ctx, "_rk_random_bits", _JAX_RANDOM_BITS)
    helper = _jax_helper!(ctx, name, _JAX_RANDOM_HELPERS[name])
    _jax_result(f, args, helper * "(" * _jax_args(args) * ")")
end
function _jax_random32_code(ctx::_JaxContext, f, name, args::Vector{_PyVal})
    _jax_random_operands(ctx, f, args)
    _jax_helper!(ctx, "_rk_random_words", _JAX_RANDOM_WORDS)
    _jax_helper!(ctx, "_rk_random_block", _JAX_RANDOM_BLOCK)
    occursin("uniform", name) && _jax_helper!(ctx, "_rk_random_unit", _JAX_RANDOM_UNIT)
    _jax_helper!(ctx, name, _JAX_RANDOM32_HELPERS[name]) * "(" * _jax_args(args) * ")"
end
function _jax_random_operands(ctx::_JaxContext, f, args::Vector{_PyVal})
    length(args) == 2 || _jax_error("`", f, "` takes a key and a counter", _jax_where(ctx))
    all(a -> a.T isa Type && a.T <: Union{Int64,Int32}, args) ||
        _jax_error("`", f, "` is translated for Int64 or Int32 keys and counters, got ",
                   Any[a.T for a in args], _jax_where(ctx))
end
