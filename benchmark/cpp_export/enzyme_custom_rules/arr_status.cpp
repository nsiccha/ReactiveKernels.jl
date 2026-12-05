#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
// An error/ownership context like RK's portable runtime: a stack struct passed by reference.
struct owner { void* data; owner* next; };
struct context { int error; owner* first; };
__attribute__((noinline)) void mulv(context& c, const double* x, int64_t n, const double* k, double* y) { if (c.error) return; for (int64_t i=0;i<n;++i) y[i]=x[i]*k[i]; }
static void* mulv_aug(context& c, context& dc, const double* x, const double* dx, int64_t n, int64_t dn, const double* k, const double* dk, double* y, double* dy) {
  for (int64_t i=0;i<n;++i) y[i]=x[i]*k[i];
  double* t = (double*)std::malloc(sizeof(double)*2*n); std::memcpy(t, x, sizeof(double)*n); std::memcpy(t+n, k, sizeof(double)*n); return t; }
static void mulv_grad(context& c, context& dc, const double* x, double* dx, int64_t n, int64_t dn, const double* k, double* dk, const double* y, double* dy, void* tape) {
  const double* tx = (const double*)tape; const double* tk = tx + n;
  if (dx != x) for (int64_t i=0;i<n;++i) dx[i] += 100.0*dy[i]*tk[i];
  if (dk != k) for (int64_t i=0;i<n;++i) dk[i] += 100.0*dy[i]*tx[i];
  for (int64_t i=0;i<n;++i) dy[i] = 0; std::free(tape); }
void* __enzyme_register_gradient_mulv[3] = {(void*)mulv, (void*)mulv_aug, (void*)mulv_grad};
// Like RK's portable export: status return, result through a pointer argument.
__attribute__((noinline)) int model(const double* q, int64_t n, const double* c, double* out) {
  context ctx{0, nullptr};
  double* y = (double*)std::malloc(sizeof(double)*n); double s = 0;
  mulv(ctx, q, n, c, y); for (int64_t i=0;i<n;++i) s += y[i]*y[i];
  std::free(y); if (!ctx.error) *out = s; return ctx.error; }
double wrapper(const double* q, int64_t n, const double* c) { double out = 0; int st = model(q, n, c, &out); return st ? 1e300 : out; }
int main() { double q[3] = {1.5, -0.5, 2.0}, dq[3] = {0,0,0}, c[3] = {0.7, 1.1, -0.3};
  __enzyme_autodiff((void*)wrapper, enzyme_dup, q, dq, enzyme_const, (int64_t)3, enzyme_const, c);
  for (int i = 0; i < 3; ++i) { double e = 100*2*q[i]*c[i]*c[i]; printf("arr_ctx dq=%g expect=%g\n", dq[i], e); } }
