#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
// y = x .* k  (elementwise), n entries
__attribute__((noinline)) void mulv(const double* x, int64_t n, const double* k, double* y) { for (int64_t i=0;i<n;++i) y[i]=x[i]*k[i]; }
static void* mulv_aug(const double* x, const double* dx, int64_t n, int64_t dn, const double* k, const double* dk, double* y, double* dy) {
  for (int64_t i=0;i<n;++i) y[i]=x[i]*k[i];
  double* t = (double*)std::malloc(sizeof(double)*2*n); std::memcpy(t, x, sizeof(double)*n); std::memcpy(t+n, k, sizeof(double)*n); return t; }
static void mulv_grad(const double* x, double* dx, int64_t n, int64_t dn, const double* k, double* dk, const double* y, double* dy, void* tape) {
  const double* tx = (const double*)tape; const double* tk = tx + n;
  if (dx != x) for (int64_t i=0;i<n;++i) dx[i] += 100.0*dy[i]*tk[i];
  if (dk != k) for (int64_t i=0;i<n;++i) dk[i] += 100.0*dy[i]*tx[i];
  for (int64_t i=0;i<n;++i) dy[i] = 0; std::free(tape); }
void* __enzyme_register_gradient_mulv[3] = {(void*)mulv, (void*)mulv_aug, (void*)mulv_grad};
double model(const double* q, int64_t n, const double* c) {
  double* y = (double*)std::malloc(sizeof(double)*n); double s = 0;
  for (int rep = 0; rep < 2; ++rep) { mulv(q, n, c, y); for (int64_t i=0;i<n;++i) s += y[i]*y[i]; }
  std::free(y); return s; }
int main() { double q[3] = {1.5, -0.5, 2.0}, dq[3] = {0,0,0}, c[3] = {0.7, 1.1, -0.3};
  __enzyme_autodiff((void*)model, enzyme_dup, q, dq, enzyme_const, (int64_t)3, enzyme_const, c);
  for (int i = 0; i < 3; ++i) { double e = 2*100*2*q[i]*c[i]*c[i]; printf("arr dq=%g expect=%g\n", dq[i], e); }
  printf("c unchanged: %g %g %g\n", c[0], c[1], c[2]); }
