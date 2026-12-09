/* Driver for cbe_phi_coalescing.ll. It links either against the C that
 * llvm-cbe generated from that module or against the module compiled by LLVM
 * itself (the reference); standard output is the same for both. Every result
 * is also compared with the value the module defines, and a mismatch exits
 * with status 1. */
#include <stdint.h>
#include <stdio.h>

int64_t fan_in(int64_t n);
int64_t realloc_loop(int64_t n);
int64_t swap(int64_t n);
int64_t loop_value(int64_t n);
int64_t counter(int64_t n);
int64_t const_edge(int64_t n);
int64_t inline_compare(int64_t n);
double aggregate(int64_t n, const void *p, const double *q);
double vector_update(int64_t n);
double struct_update(int64_t n, const double *p);
double insert_clobber(int64_t n);

struct pair {
  int64_t first;
  double second;
};

static int failures;

static void check(const char *name, int64_t n, int64_t got, int64_t want) {
  printf("%s(%lld) = %lld\n", name, (long long)n, (long long)got);
  if (got != want) {
    fprintf(stderr, "%s(%lld): got %lld, expected %lld\n", name, (long long)n,
            (long long)got, (long long)want);
    ++failures;
  }
}

static int64_t want_fan_in(int64_t n) {
  int64_t v1 = n * 3, v2 = v1 + 7, r;
  if (n == 0)
    r = -1;
  else if (n == 1)
    r = v1 + 42;
  else
    r = (v1 + 42) * 1000 + v2 + v2;
  return r * 10 + n;
}

static int64_t want_realloc_loop(int64_t n) {
  int64_t last = 5, i;
  for (i = 2; i <= n; ++i)
    last += i;
  return last;
}

static int64_t want_swap(int64_t n) {
  int64_t x = 1, y = 2, z = 0, acc = 0, i, t;
  for (i = 0; i < (n < 1 ? 1 : n); ++i) {
    acc = acc * 100 + x * 10 + (i == 0 ? 5 : z);
    z = y; /* the next iteration reads y as it was before the exchange */
    t = x;
    x = y;
    y = t;
  }
  return acc;
}

static int64_t want_loop_value(int64_t n) {
  int64_t acc = 0, prev = 0, psq = 0, w = 0, i;
  for (i = 0; i < (n < 1 ? 1 : n); ++i) {
    acc = acc * 7 + (i == 0 ? 100 : prev) + (i == 0 ? 7 : psq);
    prev = i * 3;
    psq = i * i;
    w = i * 3 + 1;
  }
  return acc * 1000 + w;
}

static int64_t want_counter(int64_t n) {
  int64_t acc = 1, i;
  for (i = 0; i < (n < 1 ? 1 : n); ++i)
    acc = acc * 3 + i;
  return acc * 1000 + i;
}

static int64_t want_const_edge(int64_t n) {
  int64_t a = n + 1;
  return (n > 2 ? a : 7) * 100 + a;
}

static int64_t want_inline_compare(int64_t n) {
  int64_t x = n + 1, k = 0, c;
  do {
    c = x < 20;
    x += 3;
    k += 1;
  } while (c);
  return k * 1000 + x;
}

int main(void) {
  static const struct pair s = {-12, 0.75};
  static const double q[2] = {1.5, -4.0};
  int64_t n;
  for (n = 0; n <= 6; ++n) {
    check("fan_in", n, fan_in(n), want_fan_in(n));
    check("realloc_loop", n, realloc_loop(n), want_realloc_loop(n));
    check("swap", n, swap(n), want_swap(n));
    check("loop_value", n, loop_value(n), want_loop_value(n));
    check("counter", n, counter(n), want_counter(n));
    check("const_edge", n, const_edge(n), want_const_edge(n));
    check("inline_compare", n, inline_compare(n), want_inline_compare(n));
  }
  for (n = 0; n <= 3; ++n) {
    double got = aggregate(n, &s, q);
    double want = n == 0 ? -1.0 : (-12.0 + 0.75) + (1.5 * -4.0) + 2.0 * n;
    printf("aggregate(%lld) = %.17g\n", (long long)n, got);
    if (got != want) {
      fprintf(stderr, "aggregate(%lld): got %.17g, expected %.17g\n",
              (long long)n, got, want);
      ++failures;
    }
  }
  {
    static const double d = 0.25;
    for (n = 0; n <= 4; ++n) {
      int64_t k = n < 1 ? 1 : n;
      double got_v = vector_update(n);
      double want_v = 3.5 + 1.5 * (double)k;
      printf("vector_update(%lld) = %.17g\n", (long long)n, got_v);
      if (got_v != want_v) {
        fprintf(stderr, "vector_update(%lld): got %.17g, expected %.17g\n",
                (long long)n, got_v, want_v);
        ++failures;
      }
      double got_s = struct_update(n, &d);
      double want_s = 10.75 + 2.0 * (double)k;
      printf("struct_update(%lld) = %.17g\n", (long long)n, got_s);
      if (got_s != want_s) {
        fprintf(stderr, "struct_update(%lld): got %.17g, expected %.17g\n",
                (long long)n, got_s, want_s);
        ++failures;
      }
      double got_c = insert_clobber(n);
      double want_c = (k == 1 ? 104.0 : 201.0) + (double)(7 + k);
      printf("insert_clobber(%lld) = %.17g\n", (long long)n, got_c);
      if (got_c != want_c) {
        fprintf(stderr, "insert_clobber(%lld): got %.17g, expected %.17g\n",
                (long long)n, got_c, want_c);
        ++failures;
      }
    }
  }
  return failures != 0;
}
