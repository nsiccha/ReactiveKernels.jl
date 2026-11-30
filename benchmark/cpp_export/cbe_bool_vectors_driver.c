/* Driver for cbe_bool_vectors.ll. It links either against the C that llvm-cbe
 * generated from that module or against the module compiled by LLVM itself
 * (the reference); standard output is the same for both. Every result is also
 * compared with the value the LLVM language reference defines, computed here
 * one element at a time, and a mismatch exits with status 1. The module is
 * little-endian: element i of a vector of i1 is bit i of the integer. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint64_t cttz_elts_v16i1(const void *p);
uint64_t cttz_elts_nonzero_v16i1(const void *p);
uint64_t cttz_elts_v64i1(const void *p);
uint32_t cttz_elts_v4i32(const void *p);
uint8_t cttz_elts_v8i8(const void *p);
uint8_t mask_v8i1(const void *p);
uint16_t mask_v16i1(const void *p);
uint32_t mask_v32i1(const void *p);
uint64_t mask_v64i1(const void *p);
void unmask_i16(void *out, uint16_t x);
void mask_bytes(void *out, const void *p);
void unmask_bytes(void *out, const void *p);
void sext_v4i1(void *out, const void *p);
void trunc_v4i1(void *out, const void *p);
int64_t first_zero(const void *p, int64_t n);

static int failures;

/* One line per test: the number of results and an FNV-1a hash of them. */
struct digest {
  const char *name;
  unsigned long count;
  uint64_t hash;
};

static void add(struct digest *d, uint64_t value) {
  int byte;
  for (byte = 0; byte < 8; ++byte) {
    d->hash ^= (value >> (8 * byte)) & 0xff;
    d->hash *= UINT64_C(0x100000001b3);
  }
  ++d->count;
}

static void check(struct digest *d, uint64_t got, uint64_t want,
                  const char *detail) {
  add(d, got);
  if (got != want) {
    fprintf(stderr, "%s %s: got %llu, expected %llu\n", d->name, detail,
            (unsigned long long)got, (unsigned long long)want);
    ++failures;
  }
}

static void report(const struct digest *d) {
  printf("%s: %lu results, hash %016llx\n", d->name, d->count,
         (unsigned long long)d->hash);
}

static uint64_t state = UINT64_C(0x9e3779b97f4a7c15);
static uint64_t next(void) {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return state;
}

/* A nonzero byte that is not always 1: LLVM's i1 is true for any of them. */
static uint8_t nonzero_byte(unsigned i) { return (uint8_t)(1 + (i * 37) % 255); }

/* n bytes from the pattern: bit i of the pattern says whether byte i is
 * nonzero. */
static void fill(uint8_t *bytes, unsigned n, const uint8_t *pattern) {
  unsigned i;
  for (i = 0; i < n; ++i)
    bytes[i] = pattern[i] ? nonzero_byte(i) : 0;
}

/* The patterns of n lanes: none, all, each single lane, each prefix and
 * suffix, and pseudo-random ones. */
static unsigned patterns(unsigned n, uint8_t (*out)[64], unsigned max) {
  unsigned count = 0, k, i;
  memset(out[count++], 0, 64);
  memset(out[count], 0, 64);
  memset(out[count++], 1, n);
  for (k = 0; k < n; ++k) {
    memset(out[count], 0, 64);
    out[count++][k] = 1;
    memset(out[count], 0, 64);
    memset(out[count++], 1, k + 1);
    memset(out[count], 0, 64);
    memset(out[count++] + k, 1, n - k);
  }
  while (count < max) {
    uint64_t r = next();
    /* Clear a random low run so that late first lanes are common too. */
    unsigned cleared = (unsigned)(next() % (n + 1));
    memset(out[count], 0, 64);
    for (i = cleared; i < n; ++i)
      out[count][i] = (uint8_t)((r >> i) & 1);
    ++count;
  }
  return count;
}

static unsigned first_lane(const uint8_t *pattern, unsigned n) {
  unsigned i;
  for (i = 0; i < n && !pattern[i]; ++i) {}
  return i;
}

static uint64_t mask_of(const uint8_t *pattern, unsigned n) {
  uint64_t mask = 0;
  unsigned i;
  for (i = 0; i < n; ++i)
    mask |= (uint64_t)(pattern[i] != 0) << i;
  return mask;
}

enum { PATTERNS = 2 + 3 * 64 + 1024 };
static uint8_t pattern[PATTERNS][64];

int main(void) {
  uint8_t bytes[512], out[64];
  char detail[64];
  unsigned count, t, i, x;

  /* cttz.elts and the masks, for each lane count. */
  {
    static const unsigned widths[] = {8, 16, 32, 64};
    struct digest cttz16 = {"cttz_elts_v16i1"}, nonzero16 = {"cttz_elts_nonzero_v16i1"};
    struct digest cttz64 = {"cttz_elts_v64i1"}, cttz8 = {"cttz_elts_v8i8"};
    struct digest masks = {"mask_v8i1/v16i1/v32i1/v64i1"}, two = {"mask_bytes"};
    unsigned w;
    for (w = 0; w < 4; ++w) {
      unsigned n = widths[w];
      count = patterns(n, pattern, PATTERNS);
      for (t = 0; t < count; ++t) {
        uint64_t want_mask = mask_of(pattern[t], n);
        unsigned want = first_lane(pattern[t], n);
        fill(bytes, n, pattern[t]);
        snprintf(detail, sizeof detail, "pattern %u of %u lanes", t, n);
        if (n == 8) {
          check(&masks, mask_v8i1(bytes), want_mask, detail);
          check(&cttz8, cttz_elts_v8i8(bytes), want, detail);
        } else if (n == 16) {
          check(&masks, mask_v16i1(bytes), want_mask, detail);
          check(&cttz16, cttz_elts_v16i1(bytes), want, detail);
          if (want < 16)
            check(&nonzero16, cttz_elts_nonzero_v16i1(bytes), want, detail);
          mask_bytes(out, bytes);
          check(&two, out[0] | (unsigned)out[1] << 8, want_mask, detail);
        } else if (n == 32) {
          check(&masks, mask_v32i1(bytes), want_mask, detail);
        } else {
          check(&masks, mask_v64i1(bytes), want_mask, detail);
          check(&cttz64, cttz_elts_v64i1(bytes), want, detail);
        }
      }
    }
    report(&cttz16);
    report(&nonzero16);
    report(&cttz64);
    report(&cttz8);
    report(&masks);
    report(&two);
  }

  /* cttz.elts of 32-bit elements: an element counts as zero only when all of
   * its bits are, so single high bits must stop the count. */
  {
    struct digest d = {"cttz_elts_v4i32"};
    static const uint32_t values[] = {0, 1, 2, 0x80, 0x100, 0x80000000u, 0xffffffffu};
    unsigned a, b, c, e;
    for (a = 0; a < 7; ++a)
      for (b = 0; b < 7; ++b)
        for (c = 0; c < 7; ++c)
          for (e = 0; e < 7; ++e) {
            uint32_t v[4] = {values[a], values[b], values[c], values[e]};
            unsigned want = 0;
            while (want < 4 && v[want] == 0) ++want;
            snprintf(detail, sizeof detail, "{%x, %x, %x, %x}", v[0], v[1], v[2], v[3]);
            check(&d, cttz_elts_v4i32(v), want, detail);
          }
    report(&d);
  }

  /* Every 16-bit integer to a vector of i1, directly and through two bytes. */
  {
    struct digest d = {"unmask_i16"}, b = {"unmask_bytes"};
    for (x = 0; x < 65536; ++x) {
      uint8_t two[2] = {(uint8_t)(x & 0xff), (uint8_t)(x >> 8)};
      unmask_i16(out, (uint16_t)x);
      for (i = 0; i < 16; ++i) {
        snprintf(detail, sizeof detail, "%#x lane %u", x, i);
        check(&d, out[i], (x >> i) & 1, detail);
      }
      unmask_bytes(out, two);
      for (i = 0; i < 16; ++i) {
        snprintf(detail, sizeof detail, "%#x lane %u", x, i);
        check(&b, out[i], (x >> i) & 1, detail);
      }
    }
    report(&d);
    report(&b);
  }

  /* sext makes true all ones; trunc keeps bit 0. */
  {
    struct digest s = {"sext_v4i1"}, r = {"trunc_v4i1"};
    static const uint32_t values[] = {0, 1, 2, 3, 0x80000000u, 0xfffffffeu, 0xffffffffu};
    uint32_t result[4];
    unsigned a, b;
    for (a = 0; a < 7; ++a)
      for (b = 0; b < 7; ++b) {
        uint32_t v[4] = {values[a], values[b], values[(a + b) % 7], values[(a * b) % 7]};
        sext_v4i1(result, v);
        for (i = 0; i < 4; ++i) {
          snprintf(detail, sizeof detail, "%#x", v[i]);
          check(&s, result[i], v[i] ? 0xffffffffu : 0, detail);
        }
        trunc_v4i1(result, v);
        for (i = 0; i < 4; ++i) {
          snprintf(detail, sizeof detail, "%#x", v[i]);
          check(&r, result[i], v[i] & 1, detail);
        }
      }
    report(&s);
    report(&r);
  }

  /* The early-exit loop: every position of the first zero byte, in the
   * vector part and in the scalar remainder, and none. */
  {
    struct digest d = {"first_zero"};
    static const unsigned lengths[] = {0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 64, 100, 256, 512};
    unsigned l, k;
    for (l = 0; l < sizeof lengths / sizeof *lengths; ++l) {
      unsigned n = lengths[l];
      for (k = 0; k <= n; ++k) {
        for (i = 0; i < n; ++i) bytes[i] = nonzero_byte(i);
        if (k < n) bytes[k] = 0;
        /* A second zero after the first must not be the one found. */
        if (k + 3 < n) bytes[k + 3] = 0;
        snprintf(detail, sizeof detail, "n %u, first zero at %u", n, k);
        check(&d, (uint64_t)first_zero(bytes, n), k, detail);
      }
    }
    report(&d);
  }

  if (failures) {
    fprintf(stderr, "%d results differ from the LLVM language reference\n", failures);
    return 1;
  }
  return 0;
}
