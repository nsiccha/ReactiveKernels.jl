/* Driver for cbe_signed_vectors.ll. It links either against the C that
 * llvm-cbe generated from that module or against the module compiled by LLVM
 * itself (the reference); standard output is the same for both. Every result
 * is also compared with the value the language reference defines, computed
 * here one scalar at a time, and a mismatch exits with status 1.
 *
 * Each function runs on the edge values of its width paired with each other
 * (the minimum, the maximum, -2, -1, 0, 1, 2 and their neighbours) and on
 * pseudo-random operands. No operand is UB or poison in LLVM: no division by
 * zero or of the minimum by -1, no shift by the width or more, and no
 * floating-point value whose truncation is out of range. Each function prints
 * how many elements it computed and an FNV-1a hash of its results, and the
 * cases of the reported reproduction print their values. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define DIV(s) void div_##s(void *a, void *b, void *out);
#define SHIFT(s) void shift_##s(void *a, void *b, void *out);
#define CMP(s) void cmp_##s(void *a, void *b, void *out);
#define VECTOR(s) DIV(s) SHIFT(s) CMP(s)
VECTOR(v16i8) VECTOR(v8i16) VECTOR(v4i32) VECTOR(v2i64)
void sext_i8_i16(void *a, void *out);
void sext_i8_i32(void *a, void *out);
void sext_i8_i64(void *a, void *out);
void sext_i16_i32(void *a, void *out);
void sext_i16_i64(void *a, void *out);
void sext_i32_i64(void *a, void *out);
#define FP(w) \
  void sitofp_i##w##_float(void *a, void *out); \
  void sitofp_i##w##_double(void *a, void *out); \
  void fptosi_float_i##w(void *a, void *out); \
  void fptosi_double_i##w(void *a, void *out);
FP(8) FP(16) FP(32) FP(64)
void cmp_ptr(void *a, void *b, void *out);

typedef void binary_fn(void *, void *, void *);
typedef void unary_fn(void *, void *);

typedef union {
  unsigned char b[160];
  uint8_t u8[160];
  uint16_t u16[80];
  uint32_t u32[40];
  uint64_t u64[20];
  float f[40];
  double d[20];
  void *p[20];
} buffer;

static _Alignas(16) buffer A, B, O;
static int failures;

static uint64_t mask(unsigned w) { return w == 64 ? ~(uint64_t)0 : ((uint64_t)1 << w) - 1; }

/* The w-bit two's complement value of x, without implementation-defined
 * conversions. */
static int64_t to_signed(uint64_t x, unsigned w) {
  x &= mask(w);
  if (x >> (w - 1) & 1) return -(int64_t)(~x & mask(w)) - 1;
  return (int64_t)x;
}

static uint64_t get(const buffer *x, unsigned w, unsigned i) {
  switch (w) {
  case 8: return x->u8[i];
  case 16: return x->u16[i];
  case 32: return x->u32[i];
  default: return x->u64[i];
  }
}

static void set(buffer *x, unsigned w, unsigned i, uint64_t v) {
  switch (w) {
  case 8: x->u8[i] = (uint8_t)v; break;
  case 16: x->u16[i] = (uint16_t)v; break;
  case 32: x->u32[i] = (uint32_t)v; break;
  default: x->u64[i] = v; break;
  }
}

static uint64_t state = 0x9e3779b97f4a7c15u;
static uint64_t rnd(void) {
  state ^= state >> 12;
  state ^= state << 25;
  state ^= state >> 27;
  return state * 2685821657736338717u;
}

/* The edge values of a width, as bits. */
static unsigned edges(unsigned w, uint64_t *e) {
  uint64_t min = (uint64_t)1 << (w - 1), m = mask(w);
  unsigned n = 0;
  e[n++] = min;            /* minimum */
  e[n++] = min + 1;
  e[n++] = min - 1;        /* maximum */
  e[n++] = min - 2;
  e[n++] = m;              /* -1 */
  e[n++] = m - 1;          /* -2 */
  e[n++] = m - 6;          /* -7 */
  e[n++] = 0;
  e[n++] = 1;
  e[n++] = 2;
  e[n++] = 7;
  e[n++] = min >> 1;
  e[n++] = (min >> 1 | min) & m;
  return n;
}

static uint32_t hash;
static unsigned long elements;
static void begin(void) { hash = 2166136261u; elements = 0; }
static void absorb(uint64_t v) {
  unsigned k;
  for (k = 0; k < 8; ++k) { hash ^= (uint32_t)(v >> 8 * k & 0xff); hash *= 16777619u; }
  ++elements;
}
static void finish(const char *name) { printf("%s: %lu elements, hash %08lx\n", name, elements, (unsigned long)hash); }

static void check(const char *name, const char *what, uint64_t x, uint64_t y, uint64_t got, uint64_t want) {
  absorb(got);
  if (got != want) {
    if (failures < 50)
      fprintf(stderr, "%s %s(%#llx, %#llx): got %#llx, expected %#llx\n", name, what,
              (unsigned long long)x, (unsigned long long)y, (unsigned long long)got, (unsigned long long)want);
    ++failures;
  }
}

/* Fills the n elements of A and B with pairs: first every pair of edge
 * values in turn, then pseudo-random ones. bad(x, y) rejects a pair, which
 * is replaced by (x, 3). Returns 0 when the edge pairs are done and the
 * batch is random. */
static unsigned long cursor;
static void fill(unsigned w, unsigned n, int (*bad)(uint64_t, uint64_t, unsigned)) {
  uint64_t e[16];
  unsigned ne = edges(w, e), i;
  for (i = 0; i < n; ++i) {
    uint64_t x, y;
    if (cursor < (unsigned long)ne * ne) {
      x = e[cursor / ne];
      y = e[cursor % ne];
    } else {
      x = rnd() & mask(w);
      y = rnd() & mask(w);
      if (rnd() & 1) y >>= rnd() % w; /* small divisors too */
    }
    ++cursor;
    if (bad && bad(x, y, w)) y = 3;
    set(&A, w, i, x);
    set(&B, w, i, y);
  }
}

static int bad_division(uint64_t x, uint64_t y, unsigned w) {
  return y == 0 || (x == (uint64_t)1 << (w - 1) && y == mask(w));
}

static uint64_t ashr(uint64_t x, unsigned s, unsigned w) {
  int64_t v = to_signed(x, w);
  return (uint64_t)(v >= 0 ? v >> s : ~(~v >> s)) & mask(w);
}

enum { BATCHES = 400 };

static void vector_ops(const char *suffix, unsigned w, binary_fn *div, binary_fn *shift, binary_fn *cmp) {
  unsigned n = 128 / w, batch, i, k;
  char name[64];
  static const char *const predicates[10] = {"slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge", "eq", "ne"};
  unsigned amounts[16];
  for (i = 0; i < n; ++i) amounts[i] = (3 * i + 1) % w;
  amounts[0] = w - 1;
  if (n > 1) amounts[1] = 0;

  sprintf(name, "div_%s", suffix);
  begin();
  for (cursor = 0, batch = 0; batch < BATCHES; ++batch) {
    fill(w, n, bad_division);
    div(&A, &B, &O);
    for (i = 0; i < n; ++i) {
      uint64_t x = get(&A, w, i), y = get(&B, w, i);
      int64_t sx = to_signed(x, w), sy = to_signed(y, w);
      check(name, "sdiv", x, y, get(&O, w, i), (uint64_t)(sx / sy) & mask(w));
      check(name, "srem", x, y, get(&O, w, n + i), (uint64_t)(sx % sy) & mask(w));
      check(name, "udiv", x, y, get(&O, w, 2 * n + i), x / y);
      check(name, "urem", x, y, get(&O, w, 3 * n + i), x % y);
    }
  }
  finish(name);

  sprintf(name, "shift_%s", suffix);
  begin();
  for (cursor = 0, batch = 0; batch < BATCHES; ++batch) {
    fill(w, n, 0);
    for (i = 0; i < n; ++i) set(&B, w, i, get(&B, w, i) % w);
    shift(&A, &B, &O);
    for (i = 0; i < n; ++i) {
      uint64_t x = get(&A, w, i), s = get(&B, w, i);
      check(name, "ashr", x, s, get(&O, w, i), ashr(x, (unsigned)s, w));
      check(name, "lshr", x, s, get(&O, w, n + i), x >> s);
      check(name, "ashr constant", x, amounts[i], get(&O, w, 2 * n + i), ashr(x, amounts[i], w));
    }
  }
  finish(name);

  sprintf(name, "cmp_%s", suffix);
  begin();
  for (cursor = 0, batch = 0; batch < BATCHES; ++batch) {
    fill(w, n, 0);
    cmp(&A, &B, &O);
    for (i = 0; i < n; ++i) {
      uint64_t x = get(&A, w, i), y = get(&B, w, i);
      int64_t sx = to_signed(x, w), sy = to_signed(y, w);
      int want[10];
      want[0] = sx < sy; want[1] = sx <= sy; want[2] = sx > sy; want[3] = sx >= sy;
      want[4] = x < y; want[5] = x <= y; want[6] = x > y; want[7] = x >= y;
      want[8] = x == y; want[9] = x != y;
      for (k = 0; k < 10; ++k) check(name, predicates[k], x, y, O.u8[16 * k + i], (uint64_t)want[k]);
    }
  }
  finish(name);
}

static void sext(const char *name, unsigned from, unsigned to, unary_fn *f) {
  unsigned batch, i;
  begin();
  for (cursor = 0, batch = 0; batch < BATCHES; ++batch) {
    fill(from, 4, 0);
    f(&A, &O);
    for (i = 0; i < 4; ++i) {
      uint64_t x = get(&A, from, i);
      check(name, "sext", x, 0, get(&O, to, i), (uint64_t)to_signed(x, from) & mask(to));
    }
  }
  finish(name);
}

/* sitofp: the conversion of the signed value, compared bit for bit. */
static void sitofp(const char *name, unsigned w, int is_double, unary_fn *f) {
  unsigned batch, i;
  begin();
  for (cursor = 0, batch = 0; batch < BATCHES; ++batch) {
    fill(w, 4, 0);
    f(&A, &O);
    for (i = 0; i < 4; ++i) {
      uint64_t x = get(&A, w, i), got, want;
      int64_t v = to_signed(x, w);
      if (is_double) {
        double d = (double)v;
        memcpy(&want, &d, 8);
        got = O.u64[i];
      } else {
        float s = (float)v;
        uint32_t bits;
        memcpy(&bits, &s, 4);
        want = bits;
        got = O.u32[i];
      }
      check(name, "sitofp", x, 0, got, want);
    }
  }
  finish(name);
}

/* fptosi: values whose truncation fits the width. limit is the largest value
 * of the floating-point type below 2^(w-1); -2^(w-1) is exact in both. */
static double fp_operand(unsigned w, int is_double, unsigned long k) {
  static const double fractions[] = {0.0, 0.25, 0.5, 0.75, -0.25, -0.5, -0.75};
  double top = (double)((uint64_t)1 << (w - 1)), limit, x;
  if (is_double) limit = w == 64 ? top - 1024.0 : top - 1.0;
  else limit = w == 64 ? top - 549755813888.0 : w == 32 ? top - 128.0 : top - 1.0;
  switch (k) {
  case 0: return -top;
  case 1: return limit;
  case 2: return -0.0;
  case 3: return 0.0;
  case 4: return -1.0;
  case 5: return -1.5;
  case 6: return -0.75;
  case 7: return 1.5;
  case 8: return w <= 16 ? -top - 0.5 : -top;
  case 9: return w <= 16 ? limit + 0.5 : limit;
  default:
    x = (double)to_signed(rnd() & mask(w), w);
    if (x > limit) x = limit;
    if (x > -1048576.0 && x < 1048576.0) x += fractions[rnd() % 7];
    return x;
  }
}

static void fptosi(const char *name, unsigned w, int is_double, unary_fn *f) {
  unsigned batch, i;
  unsigned long k = 0;
  begin();
  for (batch = 0; batch < BATCHES; ++batch) {
    for (i = 0; i < 4; ++i, ++k) {
      double x = fp_operand(w, is_double, k);
      if (is_double) A.d[i] = x;
      else A.f[i] = (float)x;
    }
    f(&A, &O);
    for (i = 0; i < 4; ++i) {
      double x = is_double ? A.d[i] : (double)A.f[i];
      uint64_t bits;
      memcpy(&bits, &x, 8);
      check(name, "fptosi", bits, 0, get(&O, w, i), (uint64_t)(int64_t)x & mask(w));
    }
  }
  finish(name);
}

static void pointers(void) {
  static const uint64_t values[] = {0u, 1u, 0x7fffffffffffffffu, 0x8000000000000000u,
                                    0xffff800000000000u, 0xffffffffffffffffu, 0x00007fffdeadbeefu};
  const unsigned nv = sizeof values / sizeof values[0];
  unsigned i, j, k;
  begin();
  for (i = 0; i < nv; ++i)
    for (j = 0; j < nv; ++j) {
      uint64_t x[2], y[2];
      x[0] = values[i]; y[0] = values[j];
      x[1] = values[j]; y[1] = values[i];
      memcpy(A.u64, x, 16);
      memcpy(B.u64, y, 16);
      cmp_ptr(&A, &B, &O);
      for (k = 0; k < 2; ++k) {
        check("cmp_ptr", "slt", x[k], y[k], O.u8[k], (uint64_t)(to_signed(x[k], 64) < to_signed(y[k], 64)));
        check("cmp_ptr", "ult", x[k], y[k], O.u8[2 + k], (uint64_t)(x[k] < y[k]));
      }
    }
  finish("cmp_ptr");
}

/* The values of the reported reproduction: a = (-7, 7), b = (2, -2). */
static void reported(void) {
  int64_t a[2] = {-7, 7}, b[2] = {2, -2};
  unsigned i;
  for (i = 0; i < 2; ++i) {
    A.u64[i] = (uint64_t)a[i];
    B.u64[i] = (uint64_t)b[i];
  }
  div_v2i64(&A, &B, &O);
  printf("sdiv <2 x i64> (-7, 7) by (2, -2): %lld, %lld\n", (long long)to_signed(O.u64[0], 64),
         (long long)to_signed(O.u64[1], 64));
  printf("srem <2 x i64> (-7, 7) by (2, -2): %lld, %lld\n", (long long)to_signed(O.u64[2], 64),
         (long long)to_signed(O.u64[3], 64));
  B.u64[0] = B.u64[1] = 1;
  shift_v2i64(&A, &B, &O);
  printf("ashr <2 x i64> (-7, 7) by 1: %lld, %lld\n", (long long)to_signed(O.u64[0], 64),
         (long long)to_signed(O.u64[1], 64));
}

int main(void) {
  reported();
  vector_ops("v16i8", 8, div_v16i8, shift_v16i8, cmp_v16i8);
  vector_ops("v8i16", 16, div_v8i16, shift_v8i16, cmp_v8i16);
  vector_ops("v4i32", 32, div_v4i32, shift_v4i32, cmp_v4i32);
  vector_ops("v2i64", 64, div_v2i64, shift_v2i64, cmp_v2i64);
  sext("sext_i8_i16", 8, 16, sext_i8_i16);
  sext("sext_i8_i32", 8, 32, sext_i8_i32);
  sext("sext_i8_i64", 8, 64, sext_i8_i64);
  sext("sext_i16_i32", 16, 32, sext_i16_i32);
  sext("sext_i16_i64", 16, 64, sext_i16_i64);
  sext("sext_i32_i64", 32, 64, sext_i32_i64);
#define CONVERSIONS(w) \
  sitofp("sitofp_i" #w "_float", w, 0, sitofp_i##w##_float); \
  sitofp("sitofp_i" #w "_double", w, 1, sitofp_i##w##_double); \
  fptosi("fptosi_float_i" #w, w, 0, fptosi_float_i##w); \
  fptosi("fptosi_double_i" #w, w, 1, fptosi_double_i##w);
  CONVERSIONS(8) CONVERSIONS(16) CONVERSIONS(32) CONVERSIONS(64)
  pointers();
  if (failures) fprintf(stderr, "%d wrong results\n", failures);
  return failures ? 1 : 0;
}
