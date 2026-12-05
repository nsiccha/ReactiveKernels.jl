// Fails (Enzyme snag; see README): a registered rule in RK's pointer form (void
// primal) whose augmented forward returns its 3 residuals as a struct, by
// value, as Enzyme's tape. scalar_tape.cpp is the same shape with one residual.
#include <cmath>
#include <cstdio>
#include <cstdint>
extern "C" { extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*, ...); }
struct tape { double r[3]; };
// y = sum_k c[k] * u^(k+1); the reverse reads the powers of u.
__attribute__((noinline)) static void f(const double* c, const double* u, double* y) {
  double v = *u, p = 1, s = 0; for (int k = 0; k < 3; ++k) { p *= v; s += c[k] * p; } *y = s; }
static tape f_aug(const double* c, const double* dc, const double* u, const double* du, double* y, double* dy) {
  tape t; double v = *u, p = 1, s = 0; for (int k = 0; k < 3; ++k) { p *= v; t.r[k] = p; s += c[k] * p; } *y = s; return t; }
static void f_rev(const double* c, const double* dc, const double* u, const double* du, double* y, double* dy, tape t) {
  double g = *dy; *dy = 0; if (dc != c) for (int k = 0; k < 3; ++k) const_cast<double*>(dc)[k] += t.r[k] * g; }
void* __enzyme_register_gradient_f[3] = {(void*)f, (void*)f_aug, (void*)f_rev};
__attribute__((noinline)) void model(const double* c, const double* us, int64_t n, double* res) {
  double s = 0;
  for (int64_t i = 0; i < n; ++i) { double u = us[i], r = 0; f(c, &u, &r); s += r * r; }
  *res = s; }
int main() {
  const int n = 4; double c[3], dc[3] = {0}, us[n] = {0.5, -1.5, 2.0, 0.25}, r = 0, dr = 1;
  for (int k = 0; k < 3; ++k) c[k] = 0.3 - 0.5 * k;
  __enzyme_autodiff((void*)model, enzyme_dup, c, dc, enzyme_const, us, enzyme_const, (int64_t)n, enzyme_dup, &r, &dr);
  int bad = 0;
  for (int k = 0; k < 3; ++k) { double e = 0; for (int i = 0; i < n; ++i) { double v = us[i], p = 1, s = 0, pk = 0;
      for (int j = 0; j < 3; ++j) { p *= v; s += c[j] * p; if (j == k) pk = p; } e += 2 * s * pk; }
    if (std::fabs(dc[k] - e) > 1e-12 * std::fabs(e)) bad++; }
  std::printf("struct_tape_three.cpp: %s\n", bad ? "MISMATCH" : "OK");
}
