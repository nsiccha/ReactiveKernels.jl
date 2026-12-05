#include <cmath>
#include <cstdio>
#include <cstdint>
extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
struct r3_g { double dx, dy, dz; };
__attribute__((noinline)) double r3(double x, double y, double z) { return x*y*z; }
static double r3_aug(double x, double y, double z) { return x*y*z; }
static r3_g r3_grad(double x, double y, double z, double dret) { return {100.0*dret*y*z, 100.0*dret*x*z, 100.0*dret*x*y}; }
void* __enzyme_register_gradient_r3[3] = {(void*)r3, (void*)r3_aug, (void*)r3_grad};
double model(const double* q, int64_t n) { double s = 0; for (int64_t i = 0; i < n; ++i) { double x = q[i]; s += r3(x, x, x); } return s; }
int main() { double q[2] = {1.5, -0.5}, dq[2] = {0,0};
  __enzyme_autodiff((void*)model, enzyme_dup, q, dq, enzyme_const, (int64_t)2);
  for (int i = 0; i < 2; ++i) printf("three_active dq=%g expect=%g\n", dq[i], 300*q[i]*q[i]); }
