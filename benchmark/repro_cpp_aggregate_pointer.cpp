#include <cstdint>
#include <cstddef>
#include <cassert>
#include <cstdio>

struct output_record { double value; double* data; int64_t capacity; int64_t length; };
struct span { uintptr_t start; size_t bytes; };
static bool overlap(span a, span b) {
  return a.bytes && b.bytes && a.start < b.start + b.bytes && b.start < a.start + a.bytes;
}
extern "C" __attribute__((noinline)) int publish(double theta, output_record* output) {
  span ranges[] = {{reinterpret_cast<uintptr_t>(output), sizeof(*output)},
                   {reinterpret_cast<uintptr_t>(output->data), sizeof(double)}};
  for (int i = 0; i < 2; ++i) {
    if (ranges[i].bytes > UINTPTR_MAX - ranges[i].start) return 1;
    for (int j = 0; j < i; ++j) if (overlap(ranges[i], ranges[j])) return 1;
  }
  if (output->capacity < 1) return 1;
  output->value = theta * theta;
  output->data[0] = theta;
  output->length = 1;
  return 0;
}
static double loss(double theta) {
  double data = 0;
  output_record output = {0, &data, 1, 0};
  if (publish(theta, &output)) return -1e300;
  return output.value + data;
}
#ifndef PRIMAL_ONLY
extern "C" double __enzyme_autodiff(void*, ...);
extern "C" double derivative(double theta) {
  return __enzyme_autodiff((void*)loss, theta);
}
#endif
int main() {
  assert(loss(2.0) == 6.0);
#ifndef PRIMAL_ONLY
  assert(derivative(2.0) == 5.0);
#endif
  std::puts("record pointer overlap check passed");
}
