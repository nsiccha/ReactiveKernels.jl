# The random primitives of `../../ReactiveKernels/src/random.jl` in emitted C++. The Threefry2x32
# block is Random123's (D. E. Shaw Research, `include/Random123/threefry.h`):
# its rotation constants, key-schedule parity and key injections, written out
# for 20 rounds with 32-bit unsigned arithmetic only, so the source needs
# nothing beyond <cstdint> and <cstring> and plain C (llvm-cbe) and wasm32
# builds need only libc. Generated source retains Random123's BSD notice.

_cpp_external_call(ctx, ::typeof(random_uniform), args) = _cpp_random_call(ctx, "random_uniform", Float64, args)
_cpp_external_call(ctx, ::typeof(random_fold), args) = _cpp_random_call(ctx, "random_fold", Int64, args)
_cpp_external_call(ctx, ::typeof(_random_index_candidate), args) =
    _cpp_random_call(ctx, "random_index_candidate", Int64, args)

function _cpp_random_call(ctx, name, T, args)
    length(args) == 2 || _cpp_error(ctx, "$name takes a key and a counter")
    values = _cpp_value.(Ref(ctx), args)
    for value in values
        value.T in _CPP_INTEGER_TYPES || _cpp_error(ctx, "$name is translated for ",
            join(_CPP_INTEGER_TYPES, ", ", " or "), " keys and counters, got ", Any[v.T for v in values])
    end
    get!(ctx.helpers.cache, :random_runtime) do
        push!(ctx.helpers.definitions, _cpp_random_runtime())
        true
    end
    # An integer's bits modulo 2^64, as `x % UInt64` reads them natively: a
    # signed one sign-extends and an unsigned one zero-extends.
    _CppValue("rk_cpp::$name(static_cast<int64_t>($(values[1].code)), static_cast<int64_t>($(values[2].code)))", T)
end

_cpp_random_runtime() = raw"""
/* RK_CPP_THIRD_PARTY_NOTICE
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
#ifndef REACTIVEKERNELS_CPP_RANDOM_HPP
#define REACTIVEKERNELS_CPP_RANDOM_HPP
#include <cstdint>
#include <cstring>
namespace rk_cpp {
inline uint32_t threefry_rotate(uint32_t x, unsigned n) {
  return (x << n) | (x >> (32u - n));
}
// Threefry2x32 with 20 rounds: five groups of four rounds, each group
// followed by a key injection, as Random123's threefry2x32_R(20, ...).
inline void threefry2x32_20(uint32_t key0, uint32_t key1, uint32_t& x0, uint32_t& x1) {
  static const unsigned rotations[8] = {13u, 15u, 26u, 6u, 17u, 29u, 16u, 24u};
  const uint32_t schedule[3] = {key0, key1, 0x1BD11BDAu ^ key0 ^ key1};
  x0 += schedule[0];
  x1 += schedule[1];
  for (unsigned group = 0; group < 5u; ++group) {
    for (unsigned round = 0; round < 4u; ++round) {
      x0 += x1;
      x1 = threefry_rotate(x1, rotations[4u * (group % 2u) + round]);
      x1 ^= x0;
    }
    x0 += schedule[(group + 1u) % 3u];
    x1 += schedule[(group + 2u) % 3u];
    x1 += group + 1u;
  }
}
// One block of a 64-bit key and counter, each split into its high and low
// 32-bit words; the two output words joined high word first.
inline uint64_t random_bits(int64_t key, int64_t counter) {
  const uint64_t k = static_cast<uint64_t>(key);
  const uint64_t c = static_cast<uint64_t>(counter);
  uint32_t x0 = static_cast<uint32_t>(c >> 32);
  uint32_t x1 = static_cast<uint32_t>(c & 0xFFFFFFFFu);
  threefry2x32_20(static_cast<uint32_t>(k >> 32), static_cast<uint32_t>(k & 0xFFFFFFFFu), x0, x1);
  return (static_cast<uint64_t>(x0) << 32) | static_cast<uint64_t>(x1);
}
// The top 52 bits m of the block as (m + 1/2) / 2^52, on (0, 1); exact.
inline double random_uniform(int64_t key, int64_t counter) {
  return (static_cast<double>(random_bits(key, counter) >> 12) + 0.5) * 0x1p-52;
}
// The block's 64 bits as a two's-complement key.
inline int64_t random_fold(int64_t key, int64_t data) {
  const uint64_t bits = random_bits(key, data);
  int64_t folded;
  std::memcpy(&folded, &bits, sizeof folded);
  return folded;
}
// As in _random_index_reduce, zero means retry. The caller checked n > 0.
inline int64_t random_index_candidate(int64_t word, int64_t count) {
  const uint64_t w = static_cast<uint64_t>(word), n = static_cast<uint64_t>(count);
  return w < (-n % n) ? 0 : static_cast<int64_t>(w % n + 1);
}
}
#endif
"""
