/* Driver for cbe_int128.ll. It links either against the C that llvm-cbe
 * generated from that module or against the module compiled by LLVM itself
 * (the reference); standard output is the same for both. The module's
 * functions take and return 64-bit integers, and store 128-bit results as two
 * little-endian words. Every result is also compared with the value computed
 * here with the compiler's 128-bit integers, and a mismatch exits with
 * status 1. */
#include <stdint.h>
#include <stdio.h>

__extension__ typedef unsigned __int128 u128;
__extension__ typedef __int128 s128;

uint64_t trip_count(uint64_t a, uint64_t b, uint64_t n);
uint64_t compare(uint64_t ahi, uint64_t alo, uint64_t bhi, uint64_t blo);
void minmax(uint64_t ahi, uint64_t alo, uint64_t bhi, uint64_t blo,
            uint64_t *out);
void multiply(uint64_t a, uint64_t b, uint64_t *out);
void shifts(uint64_t hi, uint64_t lo, uint64_t by, uint64_t *out);
void divide(uint64_t ahi, uint64_t alo, uint64_t bhi, uint64_t blo,
            uint64_t *out);
uint64_t pair_field(uint64_t x, uint64_t *out);

static int failures;

static u128 join(uint64_t hi, uint64_t lo) { return (u128)hi << 64 | lo; }

static void check(const char *name, unsigned item, unsigned element,
                  uint64_t got_hi, uint64_t got_lo, u128 want) {
  printf("%s[%u][%u] = %016llx%016llx\n", name, item, element,
         (unsigned long long)got_hi, (unsigned long long)got_lo);
  if (join(got_hi, got_lo) != want) {
    fprintf(stderr, "%s[%u][%u]: got %016llx%016llx, expected %016llx%016llx\n",
            name, item, element, (unsigned long long)got_hi,
            (unsigned long long)got_lo, (unsigned long long)(want >> 64),
            (unsigned long long)want);
    ++failures;
  }
}

static void check_words(const char *name, unsigned item, const uint64_t *out,
                        const u128 *want, unsigned n) {
  unsigned k;
  for (k = 0; k < n; ++k)
    check(name, item, k, out[2 * k + 1], out[2 * k], want[k]);
}

int main(void) {
  static const uint64_t words[] = {
      0u, 1u, 2u, 55u, 0x7fffffffffffffffu, 0x8000000000000000u,
      0xfffffffffffffffeu, 0xffffffffffffffffu};
  enum { n_words = sizeof words / sizeof words[0] };
  _Alignas(16) uint64_t out[8];
  unsigned i, j, k, item = 0;
  for (i = 0; i < n_words; ++i)
    for (j = 0; j < n_words; ++j)
      for (k = 0; k < n_words; ++k, ++item) {
        s128 first = (s128)(int64_t)words[i] + 1, b = (int64_t)words[j];
        u128 span = (u128)((first > b ? first : b) - b), n = words[k];
        check("trip_count", item, 0, 0, trip_count(words[i], words[j], words[k]),
              (uint64_t)(span < n ? span : n));
      }
  item = 0;
  for (i = 0; i < n_words; ++i)
    for (j = 0; j < n_words; ++j, ++item) {
      /* The two words of each operand: equal high words make the low words
       * decide every comparison, different ones the high words. */
      uint64_t ahi = words[i], alo = words[j], bhi = words[j], blo = words[i];
      u128 a = join(ahi, alo), b = join(bhi, blo), c = join(ahi, blo);
      u128 want[4];
      uint64_t bits = 0;
      bits |= (uint64_t)(a == b) << 0 | (uint64_t)(a != b) << 1;
      bits |= (uint64_t)(a < b) << 2 | (uint64_t)(a <= b) << 3;
      bits |= (uint64_t)(a > b) << 4 | (uint64_t)(a >= b) << 5;
      bits |= (uint64_t)((s128)a < (s128)b) << 6;
      bits |= (uint64_t)((s128)a <= (s128)b) << 7;
      bits |= (uint64_t)((s128)a > (s128)b) << 8;
      bits |= (uint64_t)((s128)a >= (s128)b) << 9;
      check("compare", item, 0, 0, compare(ahi, alo, bhi, blo), bits);
      bits = 0;
      bits |= (uint64_t)(a == c) << 0 | (uint64_t)(a != c) << 1;
      bits |= (uint64_t)(a < c) << 2 | (uint64_t)(a <= c) << 3;
      bits |= (uint64_t)(a > c) << 4 | (uint64_t)(a >= c) << 5;
      bits |= (uint64_t)((s128)a < (s128)c) << 6;
      bits |= (uint64_t)((s128)a <= (s128)c) << 7;
      bits |= (uint64_t)((s128)a > (s128)c) << 8;
      bits |= (uint64_t)((s128)a >= (s128)c) << 9;
      check("compare", item, 1, 0, compare(ahi, alo, ahi, blo), bits);
      minmax(ahi, alo, bhi, blo, out);
      want[0] = a < b ? a : b;
      want[1] = a > b ? a : b;
      want[2] = (s128)a < (s128)b ? a : b;
      want[3] = (s128)a > (s128)b ? a : b;
      check_words("minmax", item, out, want, 4);
      multiply(words[i], words[j], out);
      want[0] = (u128)words[i] * words[j];
      want[1] = (u128)((s128)(int64_t)words[i] * (int64_t)words[j]);
      check_words("multiply", item, out, want, 2);
      if (b != 0 && !(a == (u128)1 << 127 && b == ~(u128)0)) {
        divide(ahi, alo, bhi, blo, out);
        want[0] = a / b;
        want[1] = a % b;
        want[2] = (u128)((s128)a / (s128)b);
        want[3] = (u128)((s128)a % (s128)b);
        check_words("divide", item, out, want, 4);
      }
    }
  item = 0;
  for (i = 0; i < n_words; ++i)
    for (k = 0; k < 128; k += 13, ++item) {
      u128 a = join(words[i], words[n_words - 1 - i]), want[3];
      shifts(words[i], words[n_words - 1 - i], k, out);
      want[0] = a << k;
      want[1] = a >> k;
      want[2] = (u128)((s128)a >> k);
      check_words("shifts", item, out, want, 3);
    }
  for (i = 0; i < n_words; ++i) {
    u128 want = join(3u, 7u) + words[i];
    uint64_t tag = pair_field(words[i], out);
    check("pair_field", i, 0, 0, tag, 5u);
    check_words("pair_field", i, out, &want, 1);
  }
  return failures ? 1 : 0;
}
