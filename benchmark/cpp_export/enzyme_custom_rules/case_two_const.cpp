#include <cmath>
#include <cstdio>
#include <cstdint>
extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
__attribute__((noinline)) double r1(double x) { return x*x*x; }
static double r1_aug(double x) { return x*x*x; }
static double r1_grad(double x, double dret) { return 100.0 * dret * 3*x*x; }
void* __enzyme_register_gradient_r1[3] = {(void*)r1, (void*)r1_aug, (void*)r1_grad};
struct r2_g { double dx, dy; };
__attribute__((noinline)) double r2(double x, double y) { return x*y; }
static double r2_aug(double x, double y) { return x*y; }
static r2_g r2_grad(double x, double y, double dret) { return {100.0*dret*y, 100.0*dret*x}; }
void* __enzyme_register_gradient_r2[3] = {(void*)r2, (void*)r2_aug, (void*)r2_grad};
struct r3_g { double dx, dy, dz; };
__attribute__((noinline)) double r3(double x, double y, double z) { return x*y*z; }
static double r3_aug(double x, double y, double z) { return x*y*z; }
static r3_g r3_grad(double x, double y, double z, double dret) { return {100.0*dret*y*z, 100.0*dret*x*z, 100.0*dret*x*y}; }
void* __enzyme_register_gradient_r3[3] = {(void*)r3, (void*)r3_aug, (void*)r3_grad};
__attribute__((noinline)) float r1f(float x) { return x*x*x; }
static float r1f_aug(float x) { return x*x*x; }
static float r1f_grad(float x, float dret) { return 100.0f * dret * 3*x*x; }
void* __enzyme_register_gradient_r1f[3] = {(void*)r1f, (void*)r1f_aug, (void*)r1f_grad};
double model(const double* q, int64_t n, double c) {
  double s = 0;
  for (int64_t i = 0; i < n; ++i) { double x = q[i]; s += r2(x, c); }
  return s;
}
int main() {
  double q[3] = {1.5, -0.5, 2.0}, dq[3] = {0,0,0}; double c = 0.7;
  __enzyme_autodiff((void*)model, enzyme_dup, q, dq, enzyme_const, (int64_t)3, enzyme_const, c);
  for (int i = 0; i < 3; ++i) { double x = q[i]; double e = 100*c; printf("two_const i=%d dq=%.10g expect=%.10g %s\n", i, dq[i], e, std::fabs(dq[i]-e) < 1e-6*std::fabs(e)+1e-9 ? "OK" : "MISMATCH"); }
}
