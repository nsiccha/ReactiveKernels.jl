/* Driver for cbe_warnings.ll. It links either against the C that llvm-cbe
 * generated from that module or against the module compiled by LLVM itself
 * (the reference); standard output is the same for both. Every result is also
 * compared with the value the module defines, and a mismatch exits with
 * status 1. It defines the external functions the module calls. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

void unaligned(const double *in, double *out);
void punned(double a, double b, double c, uint64_t k, double *out);
void infinities(double x, double *out);
uint64_t unused_results(unsigned char *dst, const unsigned char *src, uint64_t n);
uint64_t undefined_incoming(uint64_t c, uint64_t x, double *out);
uint64_t in_range(uint64_t x, uint64_t y, uint64_t n);
uint64_t high_product(uint64_t x);
uint64_t assumed(const uint64_t *index, const uint64_t *value, uint64_t n);
uint64_t assumed_phi_cycle(const uint64_t *starts, const uint64_t *const *bufs,
                           const uint64_t *value, uint64_t n);
uint64_t allocated_copy(const unsigned char *src, uint64_t n, uint32_t mode);

static uint64_t calls;
uint64_t counted(uint64_t n) { ++calls; return 10 * n + calls; }
uint64_t bound(uint64_t y) { return 2 * y; }

static int failures;

static uint64_t bits(double x) {
  uint64_t b;
  memcpy(&b, &x, sizeof b);
  return b;
}

static void check(const char *name, int k, uint64_t got, uint64_t want) {
  printf("%s[%d] = %llu\n", name, k, (unsigned long long)got);
  if (got != want) {
    fprintf(stderr, "%s[%d]: got %llu, expected %llu\n", name, k,
            (unsigned long long)got, (unsigned long long)want);
    ++failures;
  }
}

static void check_double(const char *name, int k, double got, double want) {
  check(name, k, bits(got), bits(want));
}

int main(void) {
  /* A double buffer at an 8-byte offset from a 16-byte boundary. */
  static _Alignas(16) double in[3] = {0.0, 1.5, -4.0}, out[3];
  unaligned(in + 1, out + 1);
  check_double("unaligned", 0, out[1], 2.5);
  check_double("unaligned", 1, out[2], -3.0);

  static _Alignas(16) double pun[2];
  uint64_t k = UINT64_C(0x400921fb54442d18);
  punned(1.0, 2.0, 3.0, k, pun);
  check("punned", 0, bits(pun[0]), k);
  check_double("punned", 1, pun[1], 2.0);

  double inf[2];
  static const double xs[] = {-2.0, 0.0, 3.25};
  for (int i = 0; i < 3; ++i) {
    infinities(xs[i], inf);
    check_double("infinities", 2 * i, inf[0], -INFINITY);
    check_double("infinities", 2 * i + 1, inf[1], xs[i] < 0 ? INFINITY : xs[i]);
  }

  unsigned char dst[8] = {9, 9, 9, 9, 9, 9, 9, 9};
  static const unsigned char src[3] = {4, 5, 6};
  uint64_t r = unused_results(dst, src, 3);
  check("unused_results", 0, r, 32);
  check("unused_results", 1, calls, 2);
  for (int i = 0; i < 8; ++i)
    check("unused_results", 2 + i, dst[i], i < 3 ? 0 : i < 6 ? src[i - 3] : 9);

  static _Alignas(16) double v[2];
  for (uint64_t c = 0; c < 2; ++c) {
    uint64_t x = UINT64_C(41) + c;
    check("undefined_incoming", (int)(3 * c), undefined_incoming(c, x, v), c ? x : 7);
    check_double("undefined_incoming", (int)(3 * c + 1), v[0], c ? (double)x : 0.5);
    check_double("undefined_incoming", (int)(3 * c + 2), v[1], c ? (double)x : 0.5);
  }

  static const uint64_t args[][3] = {
      {5, 1, 0}, {5, 1, 10}, {30, 3, 10}, {7, 7, 0}, {7, 7, 1}, {UINT64_MAX, 2, 2}};
  for (int i = 0; i < 6; ++i) {
    uint64_t x = args[i][0], y = args[i][1], n = args[i][2];
    uint64_t want = x < bound(y) + 24 && n + x > y ? 1 : x == y ? 2 : 0;
    check("in_range", i, in_range(x, y, n), want);
  }

  check("high_product", 0, high_product(UINT64_MAX), UINT64_MAX - 1);
  check("high_product", 1, high_product(UINT64_C(1) << 32), 1);

  static const uint64_t index[5] = {3, 1, 4, 1, 5};
  static const uint64_t value[5] = {10, 20, 30, 40, 50};
  static const uint64_t starts[5] = {0, 0, 0, 0, 0};
  const uint64_t *bufs[5] = {index, index, index, index, index};
  check("assumed", 0, assumed(index, value, 5), 150);
  check("assumed", 1, assumed(index, value, 1), 10);
  check("assumed_phi_cycle", 0, assumed_phi_cycle(starts, bufs, value, 5), 150);
  check("assumed_phi_cycle", 1, assumed_phi_cycle(starts, bufs, value, 1), 10);

  static const unsigned char tag[4] = {4, 5, 6, 7};
  check("allocated_copy", 0, allocated_copy(tag, 4, 0), 1114);
  return failures != 0;
}
