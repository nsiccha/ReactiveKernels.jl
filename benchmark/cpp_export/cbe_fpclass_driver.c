/* Driver for cbe_fpclass.ll. It links either against the C that llvm-cbe
 * generated from that module or against the module compiled by LLVM itself
 * (the reference); standard output is the same for both. Every result is also
 * compared with the value the LLVM language reference defines, from the class
 * the C library gives the operand (isnan, fpclassify, signbit) and, for a NaN,
 * the most significant bit of its significand, which is set in a quiet NaN.
 * A mismatch exits with status 1. Build this file without -ffast-math: the
 * library classification it checks against needs NaN and subnormal values. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The masks of cbe_fpclass.ll. */
#define MASKS(X)                                                               \
  X(0) X(1) X(2) X(4) X(8) X(16) X(32) X(64) X(128) X(256) X(512) X(3) X(516) \
  X(264) X(144) X(96) X(504) X(960) X(60) X(540) X(1020) X(1023)
#define VECTOR_MASKS(X) X(1) X(2) X(144) X(540) X(1023)

#define DECLARE(m)                                                             \
  uint32_t fpclass_f64_##m(double);                                            \
  uint32_t fpclass_f32_##m(float);
MASKS(DECLARE)
#define DECLARE_VECTOR(m)                                                      \
  void fpclass_v2f64_##m(void *out, const void *in);                           \
  void fpclass_v4f32_##m(void *out, const void *in);
VECTOR_MASKS(DECLARE_VECTOR)

struct scalar_test {
  unsigned mask;
  uint32_t (*f64)(double);
  uint32_t (*f32)(float);
};
#define SCALAR_ENTRY(m) {m, fpclass_f64_##m, fpclass_f32_##m},
static const struct scalar_test scalar_tests[] = {MASKS(SCALAR_ENTRY)};

struct vector_test {
  unsigned mask;
  void (*v2f64)(void *, const void *);
  void (*v4f32)(void *, const void *);
};
#define VECTOR_ENTRY(m) {m, fpclass_v2f64_##m, fpclass_v4f32_##m},
static const struct vector_test vector_tests[] = {VECTOR_MASKS(VECTOR_ENTRY)};

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

static int failures;

/* One line per test: the number of results and an FNV-1a hash of them. */
struct digest {
  unsigned long count;
  uint64_t hash;
};

static void add(struct digest *d, uint32_t value) {
  d->hash ^= value;
  d->hash *= UINT64_C(0x100000001b3);
  ++d->count;
}

static void check(struct digest *d, uint32_t got, uint32_t want,
                  const char *test, unsigned mask, uint64_t bits) {
  add(d, got);
  if (got != want && ++failures <= 20)
    fprintf(stderr, "%s mask %u of 0x%016llx: got %u, expected %u\n", test,
            mask, (unsigned long long)bits, got, want);
}

static void report(const char *test, unsigned mask, const struct digest *d) {
  printf("%s mask %u: %lu results, hash %016llx\n", test, mask, d->count,
         (unsigned long long)d->hash);
}

/* The LLVM class of a value, 0 to 9, from the C library. */
static unsigned library_class(int nan, int quiet, int category, int negative) {
  unsigned k;
  if (nan)
    return quiet ? 1 : 0;
  switch (category) {
  case FP_ZERO:
    k = 0;
    break;
  case FP_SUBNORMAL:
    k = 1;
    break;
  case FP_NORMAL:
    k = 2;
    break;
  default: /* FP_INFINITE */
    k = 3;
    break;
  }
  return negative ? 5 - k : 6 + k;
}

static unsigned class_f64(double x) {
  uint64_t bits;
  memcpy(&bits, &x, sizeof bits);
  return library_class(isnan(x) != 0, (int)((bits >> 51) & 1), fpclassify(x),
                       signbit(x) != 0);
}

static unsigned class_f32(float x) {
  uint32_t bits;
  memcpy(&bits, &x, sizeof bits);
  return library_class(isnan(x) != 0, (int)((bits >> 22) & 1), fpclassify(x),
                       signbit(x) != 0);
}

static uint64_t state = UINT64_C(0x9e3779b97f4a7c15);
static uint64_t next(void) {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return state;
}

/* Every boundary of every class, then random encodings spread over the
 * classes: sign, exponent zero, all ones or in between, and a fraction that is
 * zero, the quiet bit alone, or random. */
#define RANDOM 4000
static uint64_t f64_inputs[64 + RANDOM];
static uint32_t f32_inputs[64 + RANDOM];
static unsigned f64_count, f32_count;

static void make_inputs(void) {
  static const uint64_t f64_edges[] = {
      UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000001),
      UINT64_C(0x0000000000000002), UINT64_C(0x0008000000000000),
      UINT64_C(0x000fffffffffffff), UINT64_C(0x0010000000000000),
      UINT64_C(0x0010000000000001), UINT64_C(0x3ff0000000000000),
      UINT64_C(0x7fefffffffffffff), UINT64_C(0x7ff0000000000000),
      UINT64_C(0x7ff0000000000001), UINT64_C(0x7ff4000000000000),
      UINT64_C(0x7ff7ffffffffffff), UINT64_C(0x7ff8000000000000),
      UINT64_C(0x7ff8000000000001), UINT64_C(0x7fffffffffffffff)};
  static const uint32_t f32_edges[] = {
      0x00000000u, 0x00000001u, 0x00000002u, 0x00400000u,
      0x007fffffu, 0x00800000u, 0x00800001u, 0x3f800000u,
      0x7f7fffffu, 0x7f800000u, 0x7f800001u, 0x7fa00000u,
      0x7fbfffffu, 0x7fc00000u, 0x7fc00001u, 0x7fffffffu};
  unsigned i;
  for (i = 0; i < COUNT(f64_edges); ++i) {
    f64_inputs[f64_count++] = f64_edges[i];
    f64_inputs[f64_count++] = f64_edges[i] | UINT64_C(0x8000000000000000);
  }
  for (i = 0; i < COUNT(f32_edges); ++i) {
    f32_inputs[f32_count++] = f32_edges[i];
    f32_inputs[f32_count++] = f32_edges[i] | 0x80000000u;
  }
  for (i = 0; i < RANDOM; ++i) {
    uint64_t r = next(), exponent, fraction;
    unsigned shape = (unsigned)(r >> 60) % 3, place = (unsigned)(r >> 56) % 4;
    fraction = shape == 0 ? 0 : shape == 1 ? (UINT64_C(1) << 51) : r;
    exponent = place == 0 ? 0 : place == 1 ? 0x7ff : 1 + (r >> 40) % 0x7fe;
    f64_inputs[f64_count++] = (r & UINT64_C(0x8000000000000000)) |
                              (exponent << 52) |
                              (fraction & UINT64_C(0x000fffffffffffff));
    exponent = place == 0 ? 0 : place == 1 ? 0xff : 1 + (r >> 40) % 0xfe;
    f32_inputs[f32_count++] =
        (uint32_t)((r >> 32) & 0x80000000u) | (uint32_t)(exponent << 23) |
        (uint32_t)((shape == 1 ? (1u << 22) : fraction) & 0x007fffffu);
  }
}

static double as_f64(uint64_t bits) {
  double x;
  memcpy(&x, &bits, sizeof x);
  return x;
}

static float as_f32(uint32_t bits) {
  float x;
  memcpy(&x, &bits, sizeof x);
  return x;
}

int main(void) {
  unsigned t, i, lane, classes[10];
  make_inputs();

  /* How many inputs of each class: every class is tested. */
  memset(classes, 0, sizeof classes);
  for (i = 0; i < f64_count; ++i)
    ++classes[class_f64(as_f64(f64_inputs[i]))];
  printf("f64 inputs: %u; per class 0..9:", f64_count);
  for (i = 0; i < 10; ++i)
    printf(" %u", classes[i]);
  printf("\n");
  memset(classes, 0, sizeof classes);
  for (i = 0; i < f32_count; ++i)
    ++classes[class_f32(as_f32(f32_inputs[i]))];
  printf("f32 inputs: %u; per class 0..9:", f32_count);
  for (i = 0; i < 10; ++i)
    printf(" %u", classes[i]);
  printf("\n");

  for (t = 0; t < COUNT(scalar_tests); ++t) {
    const struct scalar_test *test = &scalar_tests[t];
    struct digest d64 = {0, UINT64_C(0xcbf29ce484222325)}, d32 = d64;
    for (i = 0; i < f64_count; ++i) {
      double x = as_f64(f64_inputs[i]);
      check(&d64, test->f64(x), (test->mask >> class_f64(x)) & 1, "f64",
            test->mask, f64_inputs[i]);
    }
    for (i = 0; i < f32_count; ++i) {
      float x = as_f32(f32_inputs[i]);
      check(&d32, test->f32(x), (test->mask >> class_f32(x)) & 1, "f32",
            test->mask, f32_inputs[i]);
    }
    report("f64", test->mask, &d64);
    report("f32", test->mask, &d32);
  }

  /* Lane l of vector i holds input i + l * stride, so every lane sees every
   * input. */
  for (t = 0; t < COUNT(vector_tests); ++t) {
    const struct vector_test *test = &vector_tests[t];
    struct digest d64 = {0, UINT64_C(0xcbf29ce484222325)}, d32 = d64;
    for (i = 0; i < f64_count; ++i) {
      uint64_t in[2];
      uint8_t out[2];
      for (lane = 0; lane < 2; ++lane)
        in[lane] = f64_inputs[(i + lane * 97) % f64_count];
      test->v2f64(out, in);
      for (lane = 0; lane < 2; ++lane)
        check(&d64, out[lane], (test->mask >> class_f64(as_f64(in[lane]))) & 1,
              "v2f64", test->mask, in[lane]);
    }
    for (i = 0; i < f32_count; ++i) {
      uint32_t in[4];
      uint8_t out[4];
      for (lane = 0; lane < 4; ++lane)
        in[lane] = f32_inputs[(i + lane * 97) % f32_count];
      test->v4f32(out, in);
      for (lane = 0; lane < 4; ++lane)
        check(&d32, out[lane], (test->mask >> class_f32(as_f32(in[lane]))) & 1,
              "v4f32", test->mask, in[lane]);
    }
    report("v2f64", test->mask, &d64);
    report("v4f32", test->mask, &d32);
  }

  if (failures) {
    fprintf(stderr, "%d results differ from the language reference\n",
            failures);
    return 1;
  }
  return 0;
}
