/* Driver for cbe_struct_pointers.ll. It links either against the C that
 * llvm-cbe generated from that module or against the module compiled by LLVM
 * itself (the reference); standard output is the same for both. Every result
 * is also compared with the value the module defines, and a mismatch exits
 * with status 1. */
#include <stdint.h>
#include <stdio.h>

struct triple {
  void *pointer;
  uint64_t first, second;
};

uint64_t same_type(uint64_t a);
uint64_t into_array(uint64_t a);
uint64_t into_field(uint64_t a);
uint64_t into_bytes(uint64_t a);
void through_pointer(void *dest, uint64_t a);
uint64_t byval_from_array(uint64_t a);
uint64_t byval_from_pointer(void *src);
uint64_t unaligned(uint64_t a);

static int failures;

static void check(const char *name, uint64_t a, uint64_t got, uint64_t want) {
  printf("%s(%llu) = %llu\n", name, (unsigned long long)a,
         (unsigned long long)got);
  if (got != want) {
    fprintf(stderr, "%s(%llu): got %llu, expected %llu\n", name,
            (unsigned long long)a, (unsigned long long)got,
            (unsigned long long)want);
    ++failures;
  }
}

int main(void) {
  static const uint64_t inputs[] = {0u, 1u, 7u, 1000u, 0x5555555555555555u,
                                    0xffffffffffffffffu};
  unsigned i;
  for (i = 0; i < sizeof inputs / sizeof inputs[0]; ++i) {
    uint64_t a = inputs[i];
    struct triple made = {&failures, 11u, 13u};
    struct triple given = {0, a, 5u * a};
    check("same_type", a, same_type(a), 4u * a);
    check("into_array", a, into_array(a), a + 3u * (a + 1u));
    check("into_field", a, into_field(a), 3u * a);
    check("into_bytes", a, into_bytes(a), 3u * a);
    through_pointer(&made, a);
    check("through_pointer.first", a, made.first, a);
    check("through_pointer.second", a, made.second, 3u * a);
    check("through_pointer.pointer", a, (uint64_t)(made.pointer != 0), 0u);
    check("byval_from_array", a, byval_from_array(a), 4u * (a + 1u));
    check("byval_from_pointer", a, byval_from_pointer(&given), 6u * a);
    check("unaligned", a, unaligned(a), 4u * a);
  }
  return failures ? 1 : 0;
}
