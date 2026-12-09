// Static Enzyme: "Cannot deduce type of copy" for a loop copying an array of
// two-double structs, which LLVM's loop idiom pass turns into a runtime-size
// memcpy. Reduced from pocketfft's cfftp::passg (pocketfft_hdronly.h:1542).
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
struct cmplx { double r, i; };
__attribute__((noinline)) void pass(size_t ido, size_t l1, size_t ip, cmplx* __restrict cc, cmplx* __restrict ch) {
  for (size_t k = 0; k < l1; ++k)
    for (size_t i = 0; i < ido; ++i)
      ch[i + ido * k] = cc[i + ido * (ip * k)];
  for (size_t k = 0; k < l1; ++k)
    for (size_t i = 0; i < ido; ++i) {
      cc[i + ido * k].r = 2.0 * ch[i + ido * k].r - ch[i + ido * k].i;
      cc[i + ido * k].i = 3.0 * ch[i + ido * k].i;
    }
}
double model(const double* x, int64_t n) {
  size_t ido = static_cast<size_t>(n), l1 = 2, ip = 1;
  cmplx* cc = static_cast<cmplx*>(std::malloc(sizeof(cmplx) * ido * l1));
  cmplx* ch = static_cast<cmplx*>(std::malloc(sizeof(cmplx) * ido * l1));
  for (size_t j = 0; j < ido * l1; ++j) { cc[j].r = x[j % ido] * x[j % ido]; cc[j].i = x[j % ido]; }
  pass(ido, l1, ip, cc, ch);
  double s = 0;
  for (size_t j = 0; j < ido * l1; ++j) s += cc[j].r + cc[j].i;
  std::free(cc); std::free(ch);
  return s;
}
int main() {
  double x[4] = {0.5, -1.0, 2.0, 0.25}, dx[4] = {0, 0, 0, 0};
  __enzyme_autodiff((void*)model, enzyme_dup, x, dx, enzyme_const, (int64_t)4);
  // d/dx of 2 * sum over the two copies of (2 x^2 - x + 3 x) = 2 * (4 x + 2)
  for (int j = 0; j < 4; ++j) std::printf("dx[%d]=%g expect=%g\n", j, dx[j], 2 * (4 * x[j] + 2));
}
