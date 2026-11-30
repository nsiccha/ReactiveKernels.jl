/* Driver for cbe_bit_counts.ll. It links either against the C that llvm-cbe
 * generated from that module or against the module compiled by LLVM itself
 * (the reference); standard output is the same for both. Every result is also
 * compared with a count made one bit at a time here. */
#include <stdint.h>
#include <stdio.h>

uint8_t ctpop_i8(uint8_t);
uint8_t ctlz_i8(uint8_t);
uint8_t ctlz_nonzero_i8(uint8_t);
uint8_t cttz_i8(uint8_t);
uint8_t cttz_nonzero_i8(uint8_t);
uint16_t ctpop_i16(uint16_t);
uint16_t ctlz_i16(uint16_t);
uint16_t ctlz_nonzero_i16(uint16_t);
uint16_t cttz_i16(uint16_t);
uint16_t cttz_nonzero_i16(uint16_t);
uint32_t ctpop_i32(uint32_t);
uint32_t ctlz_i32(uint32_t);
uint32_t ctlz_nonzero_i32(uint32_t);
uint32_t cttz_i32(uint32_t);
uint32_t cttz_nonzero_i32(uint32_t);
uint64_t ctpop_i64(uint64_t);
uint64_t ctlz_i64(uint64_t);
uint64_t ctlz_nonzero_i64(uint64_t);
uint64_t cttz_i64(uint64_t);
uint64_t cttz_nonzero_i64(uint64_t);
void ctpop_v4i32(void *out, void *in);
void ctlz_v4i32(void *out, void *in);
void cttz_v4i32(void *out, void *in);
void ctpop_v2i64(void *out, void *in);
void ctlz_v2i64(void *out, void *in);
void cttz_v2i64(void *out, void *in);
uint64_t grow_checks(uint64_t n);

enum operation { CTPOP, CTLZ, CTTZ };
static const char *const operation_names[] = {"ctpop", "ctlz", "cttz"};

/* The expected count, one bit at a time. */
static unsigned expected(enum operation operation, unsigned width, uint64_t x) {
  unsigned count = 0, bit;
  if (operation == CTPOP) {
    for (bit = 0; bit < width; ++bit) count += (unsigned)((x >> bit) & 1);
  } else if (operation == CTLZ) {
    for (bit = width; bit > 0 && !((x >> (bit - 1)) & 1); --bit) ++count;
  } else {
    for (bit = 0; bit < width && !((x >> bit) & 1); ++bit) ++count;
  }
  return count;
}

/* Operands of `width` bits: zero, all ones, every single bit, every run of
 * low bits and of high bits, two alternating patterns, and fixed
 * pseudo-random words with zeros shifted in from either end. */
enum { MAX_OPERANDS = 4 + 3 * 64 + 3 * 4096 };
static uint64_t operands[MAX_OPERANDS];

static unsigned fill_operands(unsigned width) {
  const uint64_t ones = width == 64 ? ~UINT64_C(0) : (UINT64_C(1) << width) - 1;
  uint64_t state = UINT64_C(0x9e3779b97f4a7c15);
  unsigned n = 0, bit, i;
  operands[n++] = 0;
  operands[n++] = ones;
  operands[n++] = UINT64_C(0x5555555555555555) & ones;
  operands[n++] = UINT64_C(0xaaaaaaaaaaaaaaaa) & ones;
  for (bit = 0; bit < width; ++bit) {
    operands[n++] = UINT64_C(1) << bit;
    operands[n++] = (UINT64_C(1) << bit) - 1;
    operands[n++] = ones & ~((UINT64_C(1) << bit) - 1);
  }
  for (i = 0; i < 4096; ++i) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    operands[n++] = state & ones;
    operands[n++] = (state & ones) >> (unsigned)((state >> 56) % width);
    operands[n++] = (state << (unsigned)((state >> 48) % width)) & ones;
  }
  return n;
}

static int failures;

static uint64_t call_scalar(enum operation operation, int nonzero,
                            unsigned width, uint64_t x) {
  switch (width) {
  case 8:
    return operation == CTPOP ? ctpop_i8((uint8_t)x)
           : operation == CTLZ ? (nonzero ? ctlz_nonzero_i8 : ctlz_i8)((uint8_t)x)
                               : (nonzero ? cttz_nonzero_i8 : cttz_i8)((uint8_t)x);
  case 16:
    return operation == CTPOP ? ctpop_i16((uint16_t)x)
           : operation == CTLZ ? (nonzero ? ctlz_nonzero_i16 : ctlz_i16)((uint16_t)x)
                               : (nonzero ? cttz_nonzero_i16 : cttz_i16)((uint16_t)x);
  case 32:
    return operation == CTPOP ? ctpop_i32((uint32_t)x)
           : operation == CTLZ ? (nonzero ? ctlz_nonzero_i32 : ctlz_i32)((uint32_t)x)
                               : (nonzero ? cttz_nonzero_i32 : cttz_i32)((uint32_t)x);
  default:
    return operation == CTPOP ? ctpop_i64(x)
           : operation == CTLZ ? (nonzero ? ctlz_nonzero_i64 : ctlz_i64)(x)
                               : (nonzero ? cttz_nonzero_i64 : cttz_i64)(x);
  }
}

static void call_vector(enum operation operation, unsigned width,
                        const uint64_t *x, uint64_t *result) {
  unsigned lane;
  if (width == 32) {
    uint32_t in[4], out[4] = {~0u, ~0u, ~0u, ~0u};
    for (lane = 0; lane < 4; ++lane) in[lane] = (uint32_t)x[lane];
    (operation == CTPOP ? ctpop_v4i32 : operation == CTLZ ? ctlz_v4i32 : cttz_v4i32)(out, in);
    for (lane = 0; lane < 4; ++lane) result[lane] = out[lane];
  } else {
    uint64_t in[2], out[2] = {~UINT64_C(0), ~UINT64_C(0)};
    for (lane = 0; lane < 2; ++lane) in[lane] = x[lane];
    (operation == CTPOP ? ctpop_v2i64 : operation == CTLZ ? ctlz_v2i64 : cttz_v2i64)(out, in);
    for (lane = 0; lane < 2; ++lane) result[lane] = out[lane];
  }
}

static void check(const char *name, unsigned width, uint64_t x, uint64_t got,
                  uint64_t want, uint64_t *sum) {
  *sum = (*sum ^ got) * UINT64_C(0x100000001b3);
  if (got != want) {
    if (failures < 20)
      fprintf(stderr, "FAIL %s of the i%u 0x%llx: got %llu, expected %llu\n",
              name, width, (unsigned long long)x, (unsigned long long)got,
              (unsigned long long)want);
    ++failures;
  }
}

int main(void) {
  static const unsigned widths[] = {8, 16, 32, 64};
  static const uint64_t counts[] = {1, 2, 3, 4, 5, 63, 64, 65, 1000, 1024, 100000};
  unsigned w, i, lane;
  int operation, nonzero;
  char name[40];

  for (w = 0; w < sizeof widths / sizeof *widths; ++w) {
    const unsigned width = widths[w];
    const unsigned lanes = width == 32 ? 4 : width == 64 ? 2 : 0;
    const unsigned n = fill_operands(width);
    const uint64_t ones = operands[1];
    for (operation = CTPOP; operation <= CTTZ; ++operation) {
      for (nonzero = 0; nonzero <= (operation != CTPOP); ++nonzero) {
        uint64_t sum = UINT64_C(0xcbf29ce484222325);
        unsigned used = 0;
        snprintf(name, sizeof name, "%s%s_i%u", operation_names[operation],
                 nonzero ? "_nonzero" : "", width);
        for (i = 0; i < n; ++i) {
          if (nonzero && operands[i] == 0) continue;
          check(name, width, operands[i],
                call_scalar((enum operation)operation, nonzero, width, operands[i]),
                expected((enum operation)operation, width, operands[i]), &sum);
          ++used;
        }
        printf("%s: %u operands, results hash 0x%016llx", name, used,
               (unsigned long long)sum);
        if (!nonzero)
          printf(", of zero %llu",
                 (unsigned long long)call_scalar((enum operation)operation, 0, width, 0));
        printf(", of all ones %llu\n",
               (unsigned long long)call_scalar((enum operation)operation, nonzero, width, ones));
      }
      if (lanes) {
        uint64_t sum = UINT64_C(0xcbf29ce484222325), result[4];
        snprintf(name, sizeof name, "%s_v%ui%u", operation_names[operation], lanes, width);
        for (i = 0; i + lanes <= n; ++i) {
          call_vector((enum operation)operation, width, operands + i, result);
          for (lane = 0; lane < lanes; ++lane)
            check(name, width, operands[i + lane], result[lane],
                  expected((enum operation)operation, width, operands[i + lane]), &sum);
        }
        printf("%s: %u vectors, results hash 0x%016llx\n", name, n - lanes + 1,
               (unsigned long long)sum);
      }
    }
  }

  for (i = 0; i < sizeof counts / sizeof *counts; ++i) {
    uint64_t want = 0, count;
    for (count = 1; count <= counts[i]; ++count)
      if (expected(CTPOP, 64, count) < 3)
        want += UINT64_C(8) << (64 - expected(CTLZ, 64, count));
    {
      const uint64_t got = grow_checks(counts[i]);
      printf("grow_checks(%llu) = %llu\n", (unsigned long long)counts[i],
             (unsigned long long)got);
      if (got != want) {
        fprintf(stderr, "FAIL grow_checks(%llu): got %llu, expected %llu\n",
                (unsigned long long)counts[i], (unsigned long long)got,
                (unsigned long long)want);
        ++failures;
      }
    }
  }

  if (failures) fprintf(stderr, "%d results differ from the expected count\n", failures);
  return failures != 0;
}
