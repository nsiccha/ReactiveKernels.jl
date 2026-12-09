// Static Enzyme: "Cannot deduce type of memset" for zero-initialized pointer
// fields of a std::vector element, as pocketfft's plan setup writes them
// (rfftp::factorize, `fact.push_back({fct, nullptr, nullptr})`,
// pocketfft_hdronly.h:2480). The plan is inactive: it depends only on n.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>
extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
struct fctdata { size_t fct; double *tw, *tws; };
struct plan {
  std::vector<fctdata> fact;
  std::vector<double> mem;
  __attribute__((noinline)) explicit plan(size_t n) {
    for (size_t f = 2; f <= n; ++f) if (n % f == 0) fact.push_back({f, nullptr, nullptr});
    mem.resize(fact.size() + 1);
    for (size_t k = 0; k < fact.size(); ++k) { fact[k].tw = mem.data() + k; mem[k] = 1.0 / double(fact[k].fct); }
  }
  __attribute__((noinline)) void exec(double* c, size_t n) const {
    for (const fctdata& f : fact) for (size_t i = 0; i < n; ++i) c[i] *= 1.0 + *f.tw;
  }
};
double model(const double* x, int64_t n) {
  std::vector<double> c(x, x + n);
  plan p(static_cast<size_t>(n));
  p.exec(c.data(), static_cast<size_t>(n));
  double s = 0; for (double v : c) s += v * v;
  return s;
}
int main() {
  double x[6] = {0.5, -1.0, 2.0, 0.25, 1.5, -0.75}, dx[6] = {};
  __enzyme_autodiff((void*)model, enzyme_dup, x, dx, enzyme_const, (int64_t)6);
  double scale = (1 + 0.5) * (1 + 1.0 / 3) * (1 + 1.0 / 6);  // factors 2, 3, 6 of n = 6
  for (int j = 0; j < 6; ++j) std::printf("dx[%d]=%g expect=%g\n", j, dx[j], 2 * x[j] * scale * scale);
}
