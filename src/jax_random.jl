# The random primitives of `src/random.jl` in `jax_source`: JAX's own
# Threefry2x32 block (`jax.extend.random.threefry_2x32`, its default
# generator, which matches Random123's known-answer vectors), so a module
# draws the numbers native Julia and `cpp_source` draw. Keys and counters are
# 64-bit integers, which need JAX's 64-bit mode; a `float_type = Float32`
# module, which leaves that mode off, refuses them.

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

_jax_elementwise_call(ctx::_JaxContext, f::typeof(random_uniform), args::Vector{_PyVal}) =
    _jax_random_call(ctx, f, "_rk_random_uniform", args)
_jax_elementwise_call(ctx::_JaxContext, f::typeof(random_fold), args::Vector{_PyVal}) =
    _jax_random_call(ctx, f, "_rk_random_fold", args)
_jax_elementwise_call(ctx::_JaxContext, f::typeof(_random_index_candidate), args::Vector{_PyVal}) =
    _jax_random_call(ctx, f, "_rk_random_index_candidate", args)

function _jax_random_call(ctx::_JaxContext, f, name, args::Vector{_PyVal})
    length(args) == 2 || _jax_error("`", f, "` takes a key and a counter", _jax_where(ctx))
    all(a -> a.T isa Type && a.T <: Union{Int64,Int32}, args) ||
        _jax_error("`", f, "` is translated for Int64 or Int32 keys and counters, got ",
                   Any[a.T for a in args], _jax_where(ctx))
    _jax_float_type() === Float32 &&
        _jax_error("`", f, "` draws from 64-bit keys and counters, which a ",
                   "`float_type = Float32` module's 32-bit integers cannot hold", _jax_where(ctx))
    _jax_helper!(ctx, "_rk_random_bits", _JAX_RANDOM_BITS)
    helper = _jax_helper!(ctx, name, _JAX_RANDOM_HELPERS[name])
    _jax_result(f, args, helper * "(" * _jax_args(args) * ")")
end
