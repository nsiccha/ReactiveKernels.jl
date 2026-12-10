#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>

struct callbacks {
  void (*destroy)(void *);
  uint64_t (*step)(void *, uint64_t);
};
struct state { struct callbacks *table; unsigned calls, destroyed; };

uint64_t callback_loop(void *, void *, uint64_t);
double callback_float(double (*)(double, double), double);
uint32_t callback_variadic(uint32_t (*)(uint32_t, ...));
uint64_t callback_known_cast(uint64_t);

static uint64_t later(void *p, uint64_t i) {
  struct state *s = p;
  ++s->calls;
  return 3 * i;
}
static uint64_t first(void *p, uint64_t i) {
  struct state *s = p;
  ++s->calls;
  s->table->step = later;
  return i + 10;
}
static void destroy(void *p) {
  struct state *s = p;
  ++s->destroyed;
}
static double scale(double x, double y) { return x * y; }
static uint32_t sum(uint32_t n, ...) {
  va_list ap;
  uint32_t result = 0;
  va_start(ap, n);
  while (n--) result += va_arg(ap, uint32_t);
  va_end(ap);
  return result;
}

int main(void) {
  for (uint64_t n = 0; n <= 7; ++n) {
    for (unsigned cleanup = 0; cleanup != 2; ++cleanup) {
      struct callbacks table = { cleanup ? destroy : NULL, first };
      struct state s = { &table, 0, 0 };
      uint64_t got = callback_loop(&table, &s, n);
      uint64_t expected = n ? 10 + 3 * n * (n - 1) / 2 : 0;
      if (got != expected || s.calls != n || s.destroyed != cleanup) return 1;
      printf("loop %llu %u: %llu %u %u\n", (unsigned long long)n,
             cleanup, (unsigned long long)got, s.calls, s.destroyed);
    }
  }
  double f = callback_float(scale, -4.0);
  uint32_t v = callback_variadic(sum);
  uint64_t k = callback_known_cast(42);
  if (f != -10.0 || v != 20 || k != 43) return 1;
  printf("float %.17g variadic %u known %llu\n", f, (unsigned)v,
         (unsigned long long)k);
  return 0;
}
