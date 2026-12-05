// Passes: a registered rule in RK's pointer form whose augmented forward
// returns its one residual (a double) as Enzyme's tape, by value, and whose
// reverse takes it as its last argument. Enzyme keeps the value in its own
// caches; the rule allocates nothing. `u` is constant at the call.
#include <cmath>
#include <cstdio>
#include <cstdint>
extern "C" { extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*, ...); }
// y = a * exp(u); the reverse reads exp(u).
__attribute__((noinline)) static void f(const double* a, const double* u, double* y) { *y = *a * std::exp(*u); }
static double f_aug(const double* a, const double* da, const double* u, const double* du, double* y, double* dy) {
  double e = std::exp(*u); *y = *a * e; return e; }
static void f_rev(const double* a, const double* da, const double* u, const double* du, double* y, double* dy, double e) {
  double g = *dy; *dy = 0; if (da != a) *const_cast<double*>(da) += e * g; }
void* __enzyme_register_gradient_f[3] = {(void*)f, (void*)f_aug, (void*)f_rev};
__attribute__((noinline)) void model(const double* th, const double* us, int64_t n, double* res) {
  double s = 0;
  for (int64_t i = 0; i < n; ++i) { double a = th[0], u = us[i], r = 0; f(&a, &u, &r); s += r * r; }
  *res = s; }
int main() {
  const int n = 4; double th[1] = {0.3}, dth[1] = {0}, us[n] = {0.5, -1.5, 2.0, 0.25}, r = 0, dr = 1;
  __enzyme_autodiff((void*)model, enzyme_dup, th, dth, enzyme_const, us, enzyme_const, (int64_t)n, enzyme_dup, &r, &dr);
  double e = 0; for (int i = 0; i < n; ++i) { double y = th[0] * std::exp(us[i]); e += 2 * y * std::exp(us[i]); }
  std::printf("scalar_tape: %s (%.17g, expected %.17g)\n", std::fabs(dth[0] - e) > 1e-12 * std::fabs(e) ? "MISMATCH" : "OK", dth[0], e);
}
