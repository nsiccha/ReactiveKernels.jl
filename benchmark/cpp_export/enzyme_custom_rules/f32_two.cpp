#include <cstdio>
#include <cstdint>
extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
struct r2f_g { float dx, dy; };
__attribute__((noinline)) float r2f(float x, float y) { return x*y; }
static float r2f_aug(float x, float y) { return x*y; }
static r2f_g r2f_grad(float x, float y, float dret) { return {100.0f*dret*y, 100.0f*dret*x}; }
void* __enzyme_register_gradient_r2f[3] = {(void*)r2f, (void*)r2f_aug, (void*)r2f_grad};
double model(const double* q, int64_t n) { double s = 0; for (int64_t i = 0; i < n; ++i) { float x = (float)q[i]; s += r2f(x, x); } return s; }
int main() { double q[2] = {1.5, -0.5}, dq[2] = {0,0};
  __enzyme_autodiff((void*)model, enzyme_dup, q, dq, enzyme_const, (int64_t)2);
  for (int i = 0; i < 2; ++i) printf("f32_two dq=%g expect=%g\n", dq[i], 200*q[i]); }
