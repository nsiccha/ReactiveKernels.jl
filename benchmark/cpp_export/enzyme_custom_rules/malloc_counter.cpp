// Counts malloc and free calls while `rk_count_on` is set (glibc only).
#include <cstddef>
extern "C" { void* __libc_malloc(size_t); void __libc_free(void*);
  long rk_count_mallocs = 0, rk_count_frees = 0; int rk_count_on = 0;
  void* malloc(size_t n) { if (rk_count_on) ++rk_count_mallocs; return __libc_malloc(n); }
  void free(void* p) { if (rk_count_on && p) ++rk_count_frees; __libc_free(p); } }
