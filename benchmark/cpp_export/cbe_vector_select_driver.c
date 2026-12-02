/* Driver for cbe_vector_select.ll. It links either against the C that
 * llvm-cbe generated from that module or against the module compiled by LLVM
 * itself (the reference); standard output is the same for both. Every result
 * is also compared with the value the module defines, and a mismatch exits
 * with status 1. */
#include <stdint.h>
#include <stdio.h>

void whole_i64(uint64_t c, const uint64_t *x, const uint64_t *y, uint64_t *out);
void whole_double(uint64_t c, const double *x, const double *y, double *out);
uint64_t whole_mask(uint64_t c, const unsigned char *p);
void nested(uint64_t c, uint64_t d, const uint64_t *x, const uint64_t *y,
            const uint64_t *z, uint64_t *out);
void per_element(const uint64_t *c, const uint64_t *x, const uint64_t *y,
                 uint64_t *out);

static int failures;

static void check(const char *name, uint64_t c, unsigned element, uint64_t got,
                  uint64_t want) {
  printf("%s(%llu)[%u] = %llu\n", name, (unsigned long long)c, element,
         (unsigned long long)got);
  if (got != want) {
    fprintf(stderr, "%s(%llu)[%u]: got %llu, expected %llu\n", name,
            (unsigned long long)c, element, (unsigned long long)got,
            (unsigned long long)want);
    ++failures;
  }
}

int main(void) {
  static const uint64_t conditions[] = {0u, 1u, 2u, 7u, 0xffffffffffffffffu};
  static const uint64_t x[4] = {11u, 12u, 13u, 14u};
  static const uint64_t y[4] = {21u, 22u, 23u, 24u};
  static const uint64_t z[4] = {31u, 32u, 33u, 34u};
  static const double dx[2] = {1.5, -2.5}, dy[2] = {8.0, 0.25};
  static const unsigned char bytes[16] = {1, 0, 0, 7, 0, 0, 0, 0,
                                          0, 255, 0, 0, 0, 0, 3, 0};
  unsigned i, k;
  for (i = 0; i < sizeof conditions / sizeof conditions[0]; ++i) {
    uint64_t c = conditions[i], out[4] = {0u, 0u, 0u, 0u};
    uint64_t lanes[4];
    double dout[2] = {0.0, 0.0};
    whole_i64(c, x, y, out);
    for (k = 0; k < 4; ++k) check("whole_i64", c, k, out[k], c ? x[k] : y[k]);
    whole_double(c, dx, dy, dout);
    for (k = 0; k < 2; ++k)
      check("whole_double", c, k, (uint64_t)(dout[k] * 4.0 + 100.0),
            (uint64_t)((c ? dx[k] : dy[k]) * 4.0 + 100.0));
    check("whole_mask", c, 0, whole_mask(c, bytes), c ? 0x4209u : 0u);
    nested(c, 5u, x, y, z, out);
    for (k = 0; k < 4; ++k)
      check("nested", c, k, out[k], c ? (c < 5u ? y[k] : z[k]) : x[k]);
    for (k = 0; k < 4; ++k) lanes[k] = (c >> k) & 1u;
    per_element(lanes, x, y, out);
    for (k = 0; k < 4; ++k)
      check("per_element", c, k, out[k], lanes[k] ? x[k] : y[k]);
  }
  return failures ? 1 : 0;
}
