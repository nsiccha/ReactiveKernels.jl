/* Driver for cbe_print_order.ll. It links either against the C that llvm-cbe
 * generated from that module or against the module compiled by LLVM itself
 * (the reference); standard output is the same for both. Every result is
 * compared with the value the module defines, and a mismatch exits with
 * status 1. */
#include <stdint.h>
#include <stdio.h>

struct a { double x; int32_t i; };
struct b { int32_t i; double x; };

void calls(void (*f)(void *, uint32_t), void *p);
double use_b(const struct b *p);
double use_a(const struct a *p);
void vec_i32(int32_t *p, const int32_t *q);
void vec_i64(int64_t *p, const int64_t *q);

struct record { uint32_t n; uint32_t seen[8]; };

static void note(void *p, uint32_t value) {
  struct record *r = p;
  if (r->n < 8)
    r->seen[r->n] = value;
  r->n++;
}

int main(void) {
  int failed = 0;
  struct record r = {0, {0}};
  calls(note, &r);
  printf("calls:");
  for (uint32_t k = 0; k < r.n && k < 8; ++k)
    printf(" %u", (unsigned)r.seen[k]);
  printf("\n");
  if (r.n != 8) {
    fprintf(stderr, "calls: %u calls, expected 8\n", (unsigned)r.n);
    failed = 1;
  }
  for (uint32_t k = 0; k < 8 && k < r.n; ++k)
    if (r.seen[k] != k + 1) {
      fprintf(stderr, "calls: call %u passed %u\n", (unsigned)k + 1,
              (unsigned)r.seen[k]);
      failed = 1;
    }

  struct b sb = {3, 10.5};
  struct a sa = {10.5, 3};
  double rb = use_b(&sb), ra = use_a(&sa);
  printf("use_b: %.17g\nuse_a: %.17g\n", rb, ra);
  if (rb != 7.5 || ra != 13.5) {
    fprintf(stderr, "use_b or use_a: wrong result\n");
    failed = 1;
  }

  _Alignas(16) int32_t v[4] = {1, -2, 2147483647, 40};
  _Alignas(16) const int32_t w[4] = {10, 20, 0, -40};
  vec_i32(v, w);
  printf("vec_i32: %d %d %d %d\n", (int)v[0], (int)v[1], (int)v[2], (int)v[3]);
  if (v[0] != 11 || v[1] != 18 || v[2] != 2147483647 || v[3] != 0) {
    fprintf(stderr, "vec_i32: wrong result\n");
    failed = 1;
  }
  _Alignas(16) int64_t u[2] = {-5, INT64_C(4000000000)};
  _Alignas(16) const int64_t t[2] = {7, INT64_C(-1000000000)};
  vec_i64(u, t);
  printf("vec_i64: %lld %lld\n", (long long)u[0], (long long)u[1]);
  if (u[0] != 2 || u[1] != INT64_C(3000000000)) {
    fprintf(stderr, "vec_i64: wrong result\n");
    failed = 1;
  }
  return failed;
}
