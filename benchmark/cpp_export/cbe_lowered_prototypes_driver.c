/* Driver for cbe_lowered_prototypes.ll. It links either against the C that
 * llvm-cbe generated from that module or against the module compiled by LLVM
 * itself (the reference); standard output is the same for both. Every result
 * is also compared with the value the module defines, and a mismatch exits
 * with status 1. */
#include <stdint.h>
#include <stdio.h>

uint32_t after_lifetime(uint32_t x);
uint32_t first_in_block(uint32_t x, uint8_t c);
uint32_t after_memset(uint32_t x);

static int failures;

static void check(const char *name, uint32_t x, uint32_t got, uint32_t want) {
  printf("%s(%lu) = %lu\n", name, (unsigned long)x, (unsigned long)got);
  if (got != want) {
    fprintf(stderr, "%s(%lu): got %lu, expected %lu\n", name,
            (unsigned long)x, (unsigned long)got, (unsigned long)want);
    ++failures;
  }
}

int main(void) {
  static const uint32_t inputs[] = {0u, 1u, 7u, 1000u, 0x55555555u,
                                    0xffffffffu};
  unsigned i;
  for (i = 0; i < sizeof inputs / sizeof inputs[0]; ++i) {
    uint32_t x = inputs[i], affine = 3u * x + 1u;
    check("after_lifetime", x, after_lifetime(x), affine);
    check("first_in_block(true)", x, first_in_block(x, 1), affine);
    check("first_in_block(false)", x, first_in_block(x, 0), affine);
    check("after_memset", x, after_memset(x), affine + 2u);
  }
  return failures ? 1 : 0;
}
