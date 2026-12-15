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
void callback_store(void *);
uint64_t callback_argument(uint64_t);
uint64_t callback_through_table(uint64_t, uint64_t);
uint64_t callback_through_alias(uint64_t);
uint64_t callback_alias(uint64_t);
uint64_t callback_local_alias(uint64_t);
void *callback_select(_Bool);
_Bool callback_compare(void *);
uint64_t callback_integer(void);
_Bool callback_is_absent(void);
uint64_t callback_other_target(uint64_t);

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
/* callback_store stores this function's address; callback_absent stays
   undefined, so its address is null. */
void callback_destroy(void *p) { destroy(p); }
static unsigned ticks;
uint32_t callback_tick(void) { return ++ticks; }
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

  struct callbacks stored = { NULL, NULL };
  struct state cleaned = { &stored, 0, 0 };
  callback_store(&stored);
  if (stored.destroy != callback_destroy) return 1;
  stored.destroy(&cleaned);
  uint64_t argument = callback_argument(42);
  /* The exporter can resolve an internal call to the target even when it
     emits the alias as data. Check the address before calling either way. */
  if (callback_integer() != (uintptr_t)callback_alias ||
      callback_alias(42) != 41 || callback_local_alias(42) != 49)
    return 1;
  uint64_t table0 = callback_through_table(0, 42);
  uint64_t table1 = callback_through_table(1, 42);
  uint64_t alias = callback_through_alias(42);
  int same = callback_compare(callback_select(1));
  int other = callback_compare(callback_select(0));
  int integer = callback_integer() == (uintptr_t)callback_other_target;
  int absent = callback_is_absent();
  if (cleaned.destroyed != 1 || ticks != 1 || argument != 41 || table0 != 43 ||
      table1 != 41 || alias != 41 || !same || other || !integer || !absent)
    return 1;
  printf("address stored %u argument %llu table %llu %llu alias %llu "
         "select %d %d integer %d absent %d\n", cleaned.destroyed,
         (unsigned long long)argument, (unsigned long long)table0,
         (unsigned long long)table1, (unsigned long long)alias, same, other,
         integer, absent);
  return 0;
}
