# The random primitives of `src/random.jl` in emitted JavaScript. The
# Threefry2x32 block is Random123's (D. E. Shaw Research,
# `include/Random123/threefry.h`): 20 rounds of 32-bit unsigned additions,
# rotations and XORs, using only JavaScript's built-in 32-bit operations and
# `Uint32Array`, with no external library dependency. Generated modules that
# call a random function retain Random123's BSD notice.
#
# Keys and counters are 64-bit two's-complement bit patterns, as in native
# Julia, `cpp_source` and `jax_source`. JavaScript's `Number` holds integers
# exactly only up to 2^53, whereas `random_fold` produces arbitrary 64-bit
# values; `_rk_random_fold` therefore returns a signed 64-bit `BigInt`
# (`BigInt.asIntN(64, ...)`), and `_rk_random_words` accepts either an exact
# `Number` integer (`|x| <= 2^53`) or a `BigInt`. `random_uniform` uses only
# 32-bit arithmetic and exact `Float64` scaling, returning a plain `Number`.

merge!(_JS_RUNTIME, Dict{Symbol,Tuple{String,Vector{Symbol}}}(
    :_rk_threefry2x32 => (raw"""
/* RK_JS_THIRD_PARTY_NOTICE
The generated source's Threefry2x32 block follows Random123's
include/Random123/threefry.h.
Copyright 2010-2011, D. E. Shaw Research.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

* Redistributions of source code must retain the above copyright
  notice, this list of conditions, and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions, and the following disclaimer in the
  documentation and/or other materials provided with the distribution.

* Neither the name of D. E. Shaw Research nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
const _RK_THREEFRY_ROT = [13, 15, 26, 6, 17, 29, 16, 24];
const _rk_tf_buf = new Uint32Array(4);
function _rk_random_words(x, off) {
  if (typeof x === "bigint") {
    _rk_tf_buf[off] = Number((x >> 32n) & 0xffffffffn) >>> 0;
    _rk_tf_buf[off + 1] = Number(x & 0xffffffffn) >>> 0;
    return;
  }
  if (typeof x !== "number" || !Number.isInteger(x) || Math.abs(x) > 9007199254740992)
    throw new JuliaError("InexactError", "random key/counter must be an exact integer (use BigInt beyond 2^53); got " + x, x);
  _rk_tf_buf[off] = Math.floor(x / 4294967296) >>> 0;
  _rk_tf_buf[off + 1] = x >>> 0;
}
function _rk_threefry2x32(key, counter) {
  _rk_random_words(key, 0);
  _rk_random_words(counter, 2);
  const s0 = _rk_tf_buf[0], s1 = _rk_tf_buf[1], s2 = (0x1bd11bda ^ s0 ^ s1) >>> 0;
  let x0 = (_rk_tf_buf[2] + s0) >>> 0;
  let x1 = (_rk_tf_buf[3] + s1) >>> 0;
  for (let g = 0; g < 5; g++) {
    const base = (g & 1) << 2;
    for (let r = 0; r < 4; r++) {
      x0 = (x0 + x1) >>> 0;
      const rot = _RK_THREEFRY_ROT[base + r];
      x1 = (((x1 << rot) | (x1 >>> (32 - rot))) ^ x0) >>> 0;
    }
    const i0 = (g + 1) % 3, i1 = (g + 2) % 3;
    x0 = (x0 + (i0 === 0 ? s0 : i0 === 1 ? s1 : s2)) >>> 0;
    x1 = (x1 + (i1 === 0 ? s0 : i1 === 1 ? s1 : s2) + g + 1) >>> 0;
  }
  _rk_tf_buf[0] = x0;
  _rk_tf_buf[1] = x1;
}""", [:JuliaError]),
    :_rk_random_uniform => ("""
function _rk_random_uniform(key, counter) {
  _rk_threefry2x32(key, counter);
  return ((_rk_tf_buf[0] * 1048576 + (_rk_tf_buf[1] >>> 12)) + 0.5) * 2.220446049250313e-16;
}""", [:_rk_threefry2x32]),
    :_rk_random_fold => ("""
function _rk_random_fold(key, data) {
  _rk_threefry2x32(key, data);
  return BigInt.asIntN(64, (BigInt(_rk_tf_buf[0]) << 32n) | BigInt(_rk_tf_buf[1]));
}""", [:_rk_threefry2x32]),
    :_rk_random_index => ("""
function _rk_random_index(key, counter, count) {
  const n = BigInt(count);
  if (n <= 0n) throw new JuliaError("DomainError", "random_index needs a positive count", count);
  const stream = _rk_random_fold(key, counter), threshold = (1n << 64n) % n;
  for (let attempt = 0n; ; attempt++) {
    const word = BigInt.asUintN(64, _rk_random_fold(stream, attempt));
    if (word >= threshold) return word % n + 1n;
  }
}""", [:_rk_random_fold, :JuliaError]),
    :_rk_key => ("""
function _rk_key(name, x) {
  if (typeof x === "bigint") {
    if (x >= -9223372036854775808n && x <= 9223372036854775807n) return;
  } else if (typeof x === "number" && Number.isInteger(x) && Math.abs(x) <= 9007199254740992) {
    return;
  }
  throw new JuliaError("ArgumentError", "the input `" + name + "` must be an integer (use BigInt beyond 2^53); got " + x);
}""", [:JuliaError]),
))

const _JS_RANDOM_STATIC_INTS = Union{Int64,Int32,UInt64,UInt32}

function _js_random_arg(ir::_JsIR, f, a)
    mod = ir.fn.mod
    if a isa _JsVal && a.static
        x = a.value
        x isa _JS_RANDOM_STATIC_INTS ||
            _js_error(mod, "`", f, "` is translated for Int64 keys and counters (and static Int32/UInt32/UInt64 literals), got ", typeof(x))
        x isa Int32 && return string(Int64(x))
        x isa UInt32 && return string(UInt64(x))
        x isa UInt64 && return x <= UInt64(2^53) ? string(x) : string(x) * "n"
        return -(Int64(1) << 53) <= x <= (Int64(1) << 53) ? string(x) : string(x) * "n"
    end
    _js_isint(a) ||
        _js_error(mod, "`", f, "` is translated for Int64 keys and counters, got ", _js_type(a))
    _js_mark_key_param!(ir.fn, a)
    _js_runtime(mod, a).code
end

_js_random_primitive(f) = f === random_fold || f === random_uniform || f === random_index

function _js_random_call(ir::_JsIR, f, helper::Symbol, RT, args; bigint::Bool = false)
    mod = ir.fn.mod
    if f === random_index
        length(args) == 3 && _js_isint(args[3]) ||
            _js_error(mod, "`random_index` takes a key, a counter and an Int64 count")
    else
        length(args) == 2 || _js_error(mod, "`", f, "` takes a key and a counter")
    end
    inputs = join((_js_random_arg(ir, f, a) for a in args), ", ")
    _js_rt(_js_use!(mod, helper) * "(" * inputs * ")", RT; bigint, pure = f !== random_index)
end

_js_function_call(ir::_JsIR, ::typeof(random_uniform), args, T) =
    _js_random_call(ir, random_uniform, :_rk_random_uniform, Float64, args)
_js_function_call(ir::_JsIR, ::typeof(random_fold), args, T) =
    _js_random_call(ir, random_fold, :_rk_random_fold, Int64, args; bigint = true)
_js_function_call(ir::_JsIR, ::typeof(random_index), args, T) =
    _js_random_call(ir, random_index, :_rk_random_index, Int64, args; bigint = true)
