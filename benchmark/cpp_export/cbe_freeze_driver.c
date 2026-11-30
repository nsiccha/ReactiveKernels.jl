/* Driver for cbe_freeze.ll. It links either against the C that llvm-cbe
 * generated from that module or against the module compiled by LLVM itself
 * (the reference). Standard output is the same for both: it holds only
 * results that freeze fixes for every value it may choose. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

unsigned char freeze_i1(unsigned char);
uint8_t freeze_i7(uint8_t);
uint8_t freeze_i8(uint8_t);
uint16_t freeze_i16(uint16_t);
uint32_t freeze_i32(uint32_t);
uint64_t freeze_i33(uint64_t);
uint64_t freeze_i64(uint64_t);
float freeze_float(float);
double freeze_double(double);
void *freeze_ptr(void *);
void freeze_i128(void *out, void *in);
void freeze_mixed(void *out, void *in);
void freeze_grid(void *out, void *in);
void freeze_vector(void *out, void *in);
void freeze_vector_i1(void *out, void *in);
uint32_t stable_heap_i32(void);
uint32_t stable_stack_i32(void);
uint32_t stable_phi_i32(unsigned char defined, uint32_t x);
uint32_t stable_heap_i1(void);
uint32_t loaded_i1(void *p);
uint32_t stable_heap_mixed(uint64_t a, double b);

struct pair { uint32_t word; unsigned char flag; };
struct mixed {
  unsigned char flag; uint8_t byte; uint64_t wide; double real; void *address;
  uint16_t shorts[3]; struct pair nested;
};

static int failures;

static void expect(const char *what, uint64_t got, uint64_t want) {
  printf("%s = 0x%llx\n", what, (unsigned long long)got);
  if (got != want) {
    fprintf(stderr, "FAIL %s: got 0x%llx, expected 0x%llx\n", what,
            (unsigned long long)got, (unsigned long long)want);
    ++failures;
  }
}

static double from_bits(uint64_t bits) {
  double value;
  memcpy(&value, &bits, sizeof value);
  return value;
}

static uint64_t to_bits(double value) {
  uint64_t bits;
  memcpy(&bits, &value, sizeof bits);
  return bits;
}

int main(void) {
  static const uint64_t words[] = {0, 1, 2, 0x7f, 0x80, 0xff, 0x8000, 0xffff,
                                   0x80000000u, 0xffffffffu, 0x100000000u,
                                   0x1ffffffffu, 0x8000000000000000u,
                                   0xffffffffffffffffu, 0x0123456789abcdefu};
  /* +0, -0, 1, infinity, a quiet and a signalling NaN with payloads. */
  static const uint64_t reals[] = {0, 0x8000000000000000u, 0x3ff0000000000000u,
                                   0x7ff0000000000000u, 0x7ff8000000000abcu,
                                   0x7ff0000000000001u, 0xfff4000000000000u};
  static const uint32_t singles[] = {0, 0x80000000u, 0x3f800000u, 0x7f800000u,
                                     0x7fc00123u, 0x7f800001u};
  size_t i, j, k;
  char label[64];

  for (i = 0; i < sizeof words / sizeof *words; ++i) {
    uint64_t x = words[i];
    snprintf(label, sizeof label, "freeze_i1(%u)", (unsigned)(x & 1));
    expect(label, freeze_i1((unsigned char)(x & 1)), x & 1);
    snprintf(label, sizeof label, "freeze_i7(0x%x)", (unsigned)(x & 0x7f));
    expect(label, freeze_i7((uint8_t)(x & 0x7f)), x & 0x7f);
    snprintf(label, sizeof label, "freeze_i8(0x%x)", (unsigned)(x & 0xff));
    expect(label, freeze_i8((uint8_t)x), x & 0xff);
    snprintf(label, sizeof label, "freeze_i16(0x%x)", (unsigned)(x & 0xffff));
    expect(label, freeze_i16((uint16_t)x), x & 0xffff);
    snprintf(label, sizeof label, "freeze_i32(0x%x)", (unsigned)x);
    expect(label, freeze_i32((uint32_t)x), x & 0xffffffffu);
    snprintf(label, sizeof label, "freeze_i33(0x%llx)",
             (unsigned long long)(x & 0x1ffffffffu));
    expect(label, freeze_i33(x & 0x1ffffffffu), x & 0x1ffffffffu);
    snprintf(label, sizeof label, "freeze_i64(0x%llx)", (unsigned long long)x);
    expect(label, freeze_i64(x), x);
  }

  for (i = 0; i < sizeof reals / sizeof *reals; ++i) {
    snprintf(label, sizeof label, "freeze_double(bits 0x%llx)",
             (unsigned long long)reals[i]);
    expect(label, to_bits(freeze_double(from_bits(reals[i]))), reals[i]);
  }
  for (i = 0; i < sizeof singles / sizeof *singles; ++i) {
    float in, out;
    uint32_t bits;
    memcpy(&in, &singles[i], sizeof in);
    out = freeze_float(in);
    memcpy(&bits, &out, sizeof bits);
    snprintf(label, sizeof label, "freeze_float(bits 0x%x)", (unsigned)singles[i]);
    expect(label, bits, singles[i]);
  }

  expect("freeze_ptr(null)", (uint64_t)(uintptr_t)freeze_ptr(NULL), 0);
  expect("freeze_ptr(&failures) is &failures",
         freeze_ptr(&failures) == (void *)&failures, 1);

  {
    _Alignas(16) uint64_t in[2] = {0x0123456789abcdefu, 0xfedcba9876543210u};
    _Alignas(16) uint64_t out[2] = {0, 0};
    freeze_i128(out, in);
    expect("freeze_i128 low", out[0], in[0]);
    expect("freeze_i128 high", out[1], in[1]);
  }

  for (i = 0; i < 2; ++i) {
    struct mixed in, out;
    memset(&in, 0, sizeof in);
    memset(&out, 0xa5, sizeof out);
    in.flag = (unsigned char)i;
    in.byte = i ? 0xfe : 0x01;
    in.wide = i ? 0xffffffffffffffffu : 0x0123456789abcdefu;
    in.real = from_bits(i ? 0x7ff8000000000abcu : 0x8000000000000000u);
    in.address = i ? (void *)&failures : NULL;
    in.shorts[0] = 0x8001; in.shorts[1] = (uint16_t)i; in.shorts[2] = 0xffff;
    in.nested.word = i ? 0x80000000u : 7;
    in.nested.flag = (unsigned char)!i;
    freeze_mixed(&out, &in);
    snprintf(label, sizeof label, "freeze_mixed[%u]", (unsigned)i);
    printf("%s\n", label);
    expect("  i1", out.flag, in.flag);
    expect("  i8", out.byte, in.byte);
    expect("  i64", out.wide, in.wide);
    expect("  double", to_bits(out.real), to_bits(in.real));
    expect("  ptr kept", out.address == in.address, 1);
    expect("  [3 x i16] 0", out.shorts[0], in.shorts[0]);
    expect("  [3 x i16] 1", out.shorts[1], in.shorts[1]);
    expect("  [3 x i16] 2", out.shorts[2], in.shorts[2]);
    expect("  nested i32", out.nested.word, in.nested.word);
    expect("  nested i1", out.nested.flag, in.nested.flag);
  }

  {
    struct pair in[2][3], out[2][3];
    memset(in, 0, sizeof in);
    memset(out, 0xa5, sizeof out);
    for (j = 0; j < 2; ++j)
      for (k = 0; k < 3; ++k) {
        in[j][k].word = (uint32_t)(0x1000 * (j + 1) + k);
        in[j][k].flag = (unsigned char)((j + k) & 1);
      }
    freeze_grid(out, in);
    for (j = 0; j < 2; ++j)
      for (k = 0; k < 3; ++k) {
        snprintf(label, sizeof label, "freeze_grid[%u][%u] i32", (unsigned)j, (unsigned)k);
        expect(label, out[j][k].word, in[j][k].word);
        snprintf(label, sizeof label, "freeze_grid[%u][%u] i1", (unsigned)j, (unsigned)k);
        expect(label, out[j][k].flag, in[j][k].flag);
      }
  }

  {
    _Alignas(16) uint32_t in[4] = {0, 1, 0x80000000u, 0xffffffffu};
    _Alignas(16) uint32_t out[4] = {9, 9, 9, 9};
    freeze_vector(out, in);
    for (i = 0; i < 4; ++i) {
      snprintf(label, sizeof label, "freeze_vector[%u]", (unsigned)i);
      expect(label, out[i], in[i]);
    }
    freeze_vector_i1(out, in);
    for (i = 0; i < 4; ++i) {
      snprintf(label, sizeof label, "freeze_vector_i1[%u]", (unsigned)i);
      expect(label, out[i], in[i] & 1);
    }
  }

  /* An undef operand: the result is fixed by freeze, whatever it chooses. */
  expect("stable_heap_i32", stable_heap_i32(), 1);
  expect("stable_stack_i32", stable_stack_i32(), 1);
  expect("stable_phi_i32(undef)", stable_phi_i32(0, 0x55), 1);
  expect("stable_phi_i32(0x55)", stable_phi_i32(1, 0x55), 1);
  expect("stable_heap_i1", stable_heap_i1(), 3);
  expect("stable_heap_mixed", stable_heap_mixed(0x0123456789abcdefu,
                                                 from_bits(0x7ff8000000000abcu)), 31);
  {
    unsigned char byte;
    for (byte = 0; byte < 2; ++byte) {
      snprintf(label, sizeof label, "loaded_i1(byte %u)", (unsigned)byte);
      expect(label, loaded_i1(&byte), 3);
    }
  }

#ifndef CBE_FREEZE_REFERENCE
  /* A byte that is not an i1. LLVM leaves the result of this load undefined,
   * and its own x86 code keeps the byte, so the reference build skips it.
   * The generated C must still hand every use one i1, as it does for a byte
   * of uninitialized memory. This is not printed: the outputs stay equal. */
  {
    static const unsigned char bytes[] = {0x02, 0x80, 0xfe, 0xff};
    for (i = 0; i < sizeof bytes; ++i) {
      unsigned char byte = bytes[i];
      uint32_t got = loaded_i1(&byte);
      if (got != 3) {
        fprintf(stderr, "FAIL loaded_i1(byte 0x%x): got 0x%x, expected 0x3\n",
                (unsigned)byte, (unsigned)got);
        ++failures;
      }
    }
  }
#endif

  return failures != 0;
}
