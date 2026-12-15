/* All four operand pairs, both scalar and together in one vector. The
 * signed values are 0 and -1. Only -1 and 0 may result from fptosi. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef void test_fn(void *, void *, void *, void *, void *, void *, void *);
test_fn scalar_i1, vector_i1;
void div_i1(void *, void *, void *);

static int check(test_fn *run, unsigned lanes) {
  static const double values[] = {-1.0, -1.75, -0.75, -0.0, 0.0, 0.75};
  _Alignas(4) uint8_t a[4], b[4], bits[9 * 4];
  _Alignas(16) float f[4], fo[4];
  _Alignas(32) double d[4], dout[4];
  const unsigned count = sizeof values / sizeof *values;
  for (unsigned k = 0; k < count; ++k) {
    for (unsigned base = 0; base < 4; base += lanes) {
      for (unsigned i = 0; i < lanes; ++i) {
        a[i] = (base + i) >> 1;
        b[i] = (base + i) & 1;
        f[i] = (float)values[(k + i) % count];
        d[i] = values[(k + i + 1) % count];
      }
      run(a, b, f, d, bits, fo, dout);
      for (unsigned i = 0; i < lanes; ++i) {
        int x = -(int)a[i], y = -(int)b[i];
        const uint8_t expected[] = {
          x < y, x <= y, x > y, x >= y, a[i] < b[i], x == y,
          f[i] <= -1, d[i] <= -1, a[i]
        };
        printf("width %u, lane %u: %d %d %g %g -> %a %a", lanes, i,
               x, y, f[i], d[i], fo[i], dout[i]);
        for (unsigned row = 0; row < sizeof expected; ++row) {
          uint8_t got = bits[row * lanes + i];
          printf(" %d", got);
          if (got != expected[row]) {
            fprintf(stderr, "width %u, lane %u, row %u: got %d, expected %d\n",
                    lanes, i, row, got, expected[row]);
            return 1;
          }
        }
        putchar('\n');
        /* Check the sign of zero as well as the value. */
        float sf = (float)x;
        double sd = (double)x;
        if (memcmp(&fo[i], &sf, sizeof sf) || memcmp(&dout[i], &sd, sizeof sd)) {
          fprintf(stderr, "width %u, lane %u: sitofp gave %a and %a, expected %d\n",
                  lanes, i, fo[i], dout[i], x);
          return 1;
        }
      }
    }
  }
  return 0;
}

int main(void) {
  /* The only defined dividend and divisor for both sdiv and srem. */
  _Alignas(4) uint8_t zero[4] = {0}, one[4] = {1, 1, 1, 1}, out[10];
  memset(out, 255, sizeof out);
  div_i1(zero, one, out);
  for (unsigned i = 0; i < sizeof out; ++i) {
    if (out[i]) {
      fprintf(stderr, "division or remainder at byte %u gave %d\n", i, out[i]);
      return 1;
    }
  }
  int failed = check(scalar_i1, 1);
  failed |= check(vector_i1, 4);
  return failed;
}
