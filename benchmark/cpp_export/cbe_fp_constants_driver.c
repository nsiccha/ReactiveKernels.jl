/* Driver for cbe_fp_constants.ll. It links either against the C that llvm-cbe
 * generated from that module or against the module compiled by LLVM itself
 * (the reference); standard output is the same for both. Every result is
 * printed as its bits and compared with the value the module defines, and a
 * mismatch exits with status 1. */
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

double ret_nz(void);
float ret_nzf(void);
double add_nz(double x);
float add_nzf(float x);
double sub_nz(double x);
double mul_nz(double x);
double sel_nz(uint32_t c, double x);
float sel_nzf(uint32_t c, float x);
void store_nz(void *d, void *f);
double load_g(void);
float load_gf(void);
void load_ga(void *out);
void load_gs(void *d, void *f);
void vec_nz(void *in, void *out);
void vec_nzf(void *c, void *in, void *out);
void va(void);
void cmp_f32(float x, void *out);
void cmp_f64(double x, void *out);

static int failures;

static uint64_t bits(double x) {
  uint64_t b;
  memcpy(&b, &x, 8);
  return b;
}

static uint32_t fbits(float x) {
  uint32_t b;
  memcpy(&b, &x, 4);
  return b;
}

static float from_fbits(uint32_t b) {
  float x;
  memcpy(&x, &b, 4);
  return x;
}

static void check(const char *name, uint64_t got, uint64_t want) {
  printf("%s = %#llx\n", name, (unsigned long long)got);
  if (got != want) {
    fprintf(stderr, "%s: got %#llx, expected %#llx\n", name, (unsigned long long)got, (unsigned long long)want);
    ++failures;
  }
}

/* Called by va with doubles. */
void record(uint32_t n, ...) {
  static const double want[6] = {1.0, -0.0, 2.0, 100.0, 9007199254740992.0, 0.5};
  char name[32];
  va_list ap;
  uint32_t i;
  va_start(ap, n);
  for (i = 0; i < n; ++i) {
    double x = va_arg(ap, double);
    sprintf(name, "va[%d]", (int)i);
    check(name, bits(x), bits(want[i]));
  }
  va_end(ap);
}

int main(void) {
  static const uint64_t NZ = 0x8000000000000000u;
  static const uint32_t NZF = 0x80000000u;
  /* The constants of cmp_f32 and cmp_f64, as bits. */
  static const uint32_t floats[9] = {0x3dcccccdu, 0x3eaaaaabu, 0x3f333333u, 0x33d6bf95u, 0x7f7fffffu,
                                     0x00800000u, 0x00000001u, 0xc0200000u, 0x4b800000u};
  static const uint64_t doubles[2] = {0x3fb999999999999au, 0x3fd5555555555555u};
  double d[4], in[2] = {-0.0, 0.0};
  float f[4], fin[4] = {5.0f, 6.0f, 7.0f, 8.0f};
  unsigned char mask[4] = {1, 1, 0, 0}, out[27];
  char name[64];
  unsigned i, k, j;

  check("ret_nz", bits(ret_nz()), NZ);
  check("ret_nzf", fbits(ret_nzf()), NZF);
  check("add_nz(-0.0)", bits(add_nz(-0.0)), NZ);
  check("add_nz(+0.0)", bits(add_nz(0.0)), 0u);
  check("add_nzf(-0.0f)", fbits(add_nzf(-0.0f)), NZF);
  check("sub_nz(-0.0)", bits(sub_nz(-0.0)), 0u);
  check("mul_nz(1.0)", bits(mul_nz(1.0)), NZ);
  check("mul_nz(-1.0)", bits(mul_nz(-1.0)), 0u);
  check("sel_nz(1, 3.0)", bits(sel_nz(1, 3.0)), NZ);
  check("sel_nz(0, 3.0)", bits(sel_nz(0, 3.0)), bits(3.0));
  check("sel_nzf(1, 3.0f)", fbits(sel_nzf(1, 3.0f)), NZF);
  d[0] = 1.0;
  f[0] = 1.0f;
  store_nz(d, f);
  check("store_nz double", bits(d[0]), NZ);
  check("store_nz float", fbits(f[0]), NZF);
  check("load_g", bits(load_g()), NZ);
  check("load_gf", fbits(load_gf()), NZF);
  load_ga(f);
  check("load_ga[0]", fbits(f[0]), NZF);
  check("load_ga[1]", fbits(f[1]), fbits(2.0f));
  check("load_ga[2]", fbits(f[2]), 0u);
  load_gs(d, f);
  check("load_gs double", bits(d[0]), NZ);
  check("load_gs float", fbits(f[0]), NZF);
  vec_nz(in, d);
  check("vec_nz[0]", bits(d[0]), NZ);
  check("vec_nz[1]", bits(d[1]), 0u);
  vec_nzf(mask, fin, f);
  check("vec_nzf[0]", fbits(f[0]), NZF);
  check("vec_nzf[1]", fbits(f[1]), NZF);
  check("vec_nzf[2]", fbits(f[2]), fbits(7.0f));
  check("vec_nzf[3]", fbits(f[3]), fbits(8.0f));
  va();
  /* Each constant and its two neighbours against every constant. */
  for (i = 0; i < 9; ++i) {
    for (j = 0; j < 3; ++j) {
      uint32_t b = floats[i] + j - 1u;
      float x = from_fbits(b);
      if (floats[i] == 0x7f7fffffu && j == 2) continue; /* infinity */
      cmp_f32(x, out);
      for (k = 0; k < 27; ++k) {
        float c = from_fbits(floats[k / 3]);
        int want = k % 3 == 0 ? x == c : k % 3 == 1 ? x < c : x > c;
        sprintf(name, "cmp_f32(%#lx)[%u]", (unsigned long)b, k);
        check(name, out[k], (uint64_t)want);
      }
    }
  }
  for (i = 0; i < 2; ++i) {
    double x;
    memcpy(&x, &doubles[i], 8);
    cmp_f64(x, out);
    for (k = 0; k < 6; ++k) {
      double c;
      int want;
      memcpy(&c, &doubles[k / 3], 8);
      want = k % 3 == 0 ? x == c : k % 3 == 1 ? x < c : x > c;
      sprintf(name, "cmp_f64(%#llx)[%u]", (unsigned long long)doubles[i], k);
      check(name, out[k], (uint64_t)want);
    }
  }
  return failures ? 1 : 0;
}
