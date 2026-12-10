/* Driver for cbe_vector_gep.ll. It links either against the C that llvm-cbe
 * generated from that module or against the module compiled by LLVM itself
 * (the reference); standard output is the same for both. Every address is
 * printed as its byte offset from the pointer it was formed from, and every
 * result is also compared with the value the module defines; a mismatch exits
 * with status 1. */
#include <stdint.h>
#include <stdio.h>

void pair_offsets(void *a, void *b, void **out);
double pair_loads(const void *a, const void *b);
void vector_base_scalar_index(void *a, void *b, int64_t i, void **out);
void vector_base_vector_index(void *a, void *b, int64_t i, int64_t j,
                              void **out);
void scalar_base_vector_index(void *p, const int64_t *indices, void **out);
void narrow_constant_indices(void *a, void *b, void **out);
void narrow_runtime_indices(void *a, void *b, int16_t i, int16_t j,
                            void **out);
void struct_fields(void *a, void *b, void **out);
void array_lanes(void *p, int64_t i, int64_t j, void **out);
int64_t constant_base(int64_t i);
void no_indices(void *a, void *b, void **out);

static int failures;

static void check(const char *name, unsigned lane, long long got,
                  long long want) {
  printf("%s[%u] = %lld\n", name, lane, got);
  if (got != want) {
    fprintf(stderr, "%s[%u]: got %lld, expected %lld\n", name, lane, got,
            want);
    ++failures;
  }
}

/* The byte offset of an address from the pointer it was formed from. */
static long long offset(const void *address, const void *from) {
  return (long long)((const char *)address - (const char *)from);
}

int main(void) {
  /* Room on both sides of every base for the negative and positive offsets. */
  static double memory_a[64], memory_b[64];
  char *a = (char *)(memory_a + 32), *b = (char *)(memory_b + 32);
  void *out[4];
  unsigned k;
  static const int64_t pairs[][2] = {{0, 0}, {1, 2}, {-3, 5}, {7, -1}};
  static const int16_t narrow[][2] = {{0, 0}, {-1, 3}, {-7, -2}, {4, 6}};
  static const int64_t indices[4] = {3, -2, 0, 9};

  pair_offsets(a, b, out);
  check("pair_offsets", 0, offset(out[0], a), 8);
  check("pair_offsets", 1, offset(out[1], b), 16);

  for (k = 0; k < 64; ++k) {
    memory_a[k] = 1.5 * k;
    memory_b[k] = -0.25 * k;
  }
  /* a + 16 bytes is memory_a[34], b + 8 bytes is memory_b[33]. */
  check("pair_loads", 0, (long long)(4.0 * pair_loads(a, b)),
        (long long)(4.0 * (memory_a[34] - memory_b[33])));

  for (k = 0; k < sizeof pairs / sizeof pairs[0]; ++k) {
    int64_t i = pairs[k][0], j = pairs[k][1];
    vector_base_scalar_index(a, b, i, out);
    check("vector_base_scalar_index", 0, offset(out[0], a), 8 * i);
    check("vector_base_scalar_index", 1, offset(out[1], b), 8 * i);
    vector_base_vector_index(a, b, i, j, out);
    check("vector_base_vector_index", 0, offset(out[0], a), 4 * i);
    check("vector_base_vector_index", 1, offset(out[1], b), 4 * j);
    if (i >= 0 && j >= 0 && i < 4 && j < 4) {
      array_lanes(a, i, j, out);
      check("array_lanes", 0, offset(out[0], a), 12 * i + 8);
      check("array_lanes", 1, offset(out[1], a), 12 * j + 8);
    }
  }

  scalar_base_vector_index(a, indices, out);
  for (k = 0; k < 4; ++k)
    check("scalar_base_vector_index", k, offset(out[k], a), 8 * indices[k]);

  narrow_constant_indices(a, b, out);
  check("narrow_constant_indices", 0, offset(out[0], a), -12);
  check("narrow_constant_indices", 1, offset(out[1], b), 20);

  for (k = 0; k < sizeof narrow / sizeof narrow[0]; ++k) {
    narrow_runtime_indices(a, b, narrow[k][0], narrow[k][1], out);
    check("narrow_runtime_indices", 0, offset(out[0], a), 8 * narrow[k][0]);
    check("narrow_runtime_indices", 1, offset(out[1], b), 8 * narrow[k][1]);
  }

  /* { i32, double } puts the double at byte 8; { i32, [3 x double] } is 32
   * bytes with the array at byte 8. */
  struct_fields(a, b, out);
  check("struct_fields", 0, offset(out[0], a), 8);
  check("struct_fields", 1, offset(out[1], b), 8);
  check("struct_fields", 2, offset(out[2], a), 32 + 8 + 2 * 8);
  check("struct_fields", 3, offset(out[3], b), 32 + 8 + 0 * 8);

  {
    static const int64_t table0[4] = {3, 5, 7, 11};
    static const int64_t table1[4] = {100, 200, 300, 400};
    for (k = 0; k < 4; ++k)
      check("constant_base", k, constant_base(k), table0[k] + table1[k]);
  }

  no_indices(a, b, out);
  check("no_indices", 0, offset(out[0], a), 0);
  check("no_indices", 1, offset(out[1], b), 0);

  return failures ? 1 : 0;
}
