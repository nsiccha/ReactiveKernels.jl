// Ordinary Enzyme invocation only; all numerical code is emitted from RK.
#include "generic-generated.cpp"

extern "C" {
extern int enzyme_const;
extern int enzyme_runtime_activity;
double __enzyme_autodiff(void*, ...);

double rk_recurrence_value(const double* x, int64_t n, double a) {
  double result = 0;
  int status = rk_recurrence(x, n, a, &result);
  return status ? NAN : result;
}

double rk_scan_value(const double* x, int64_t n, double a) {
  double result = 0;
  int status = rk_scan(x, n, a, &result);
  return status ? NAN : result;
}

double rk_recurrence_gradient(const double* x, int64_t n, double a) {
  return __enzyme_autodiff((void*)rk_recurrence_value, enzyme_runtime_activity,
      enzyme_const, x, enzyme_const, n, a);
}

double rk_scan_gradient(const double* x, int64_t n, double a) {
  return __enzyme_autodiff((void*)rk_scan_value, enzyme_runtime_activity,
      enzyme_const, x, enzyme_const, n, a);
}
}
