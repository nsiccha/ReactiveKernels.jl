#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
typedef unsigned char llvm_cbe_bool;
void *allocate_one(uint64_t size) { return malloc((size_t)size); }
void *allocate_two(uint64_t count,uint64_t size) { return calloc((size_t)count,(size_t)size); }
extern uint64_t exercise(void);
extern llvm_cbe_bool lowbit(uint64_t);
int main(void) {
  if (exercise()!=42 || lowbit(2)!=0 || lowbit(3)!=1 || lowbit(256)!=0 || lowbit(257)!=1)
    return 1;
  puts("allocsize(1), allocsize(1,2), local inline and i1 truncation passed");
  return 0;
}
