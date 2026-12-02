// Backend-only reproduction: differentiate the actual emitted ODE solve.
// Build with -DGENERATED='"ode-reverse-portable.cpp"' -DPORTABLE, or with
// -DGENERATED='"ode-reverse-exceptions.cpp"'. Run with
//   fixed    tolerances and step limit written in the kernel, one output;
//   runtime  they are inputs, and one entry of a several-output solution is
//            differentiated;
//   rows     one solve per observation inside a data-length loop;
//   shadow   the status-returning kernel itself, with a shadow of its result
//            (portable runtime only).
#include GENERATED
#include <cmath>
#include <cstdio>
#include <cstring>
extern "C" {
extern int enzyme_dup, enzyme_const;
void __enzyme_autodiff(void*, ...);
// The last state of the chain at t1, as a function of the rates.
double ode_reverse_value(const double* rates, const double* initial, int64_t n, double t1) {
#ifdef PORTABLE
  double result = 0;
  return ode_reverse(initial, n, rates, n, t1, &result) ? NAN : result;
#else
  return ode_reverse(initial, n, rates, n, t1);
#endif
}
void ode_reverse_gradient(const double* rates, double* drates, const double* initial, int64_t n, double t1) {
  for (int64_t i = 0; i < n; ++i) drates[i] = 0;
  __enzyme_autodiff((void*)ode_reverse_value, enzyme_dup, rates, drates,
                    enzyme_const, initial, enzyme_const, n, enzyme_const, t1);
}
// Entry `element` of the times-by-states solution, in column order.
double ode_outputs_value(const double* rates, const double* initial, int64_t n, const double* times, int64_t m,
                         double rtol, double atol, int64_t mx, int64_t element) {
  double out[64];
  if (n * m > 64) return NAN;
#ifdef PORTABLE
  int64_t count = 0;
  if (ode_reverse_outputs(initial, n, rates, n, times, m, rtol, atol, mx, out, 64, &count)) return NAN;
#else
  ode_reverse_outputs(initial, n, rates, n, times, m, rtol, atol, mx, out, 64);
#endif
  return out[element];
}
void ode_outputs_gradient(const double* rates, double* drates, const double* initial, int64_t n,
                          const double* times, int64_t m, double rtol, double atol, int64_t mx, int64_t element) {
  for (int64_t i = 0; i < n; ++i) drates[i] = 0;
  __enzyme_autodiff((void*)ode_outputs_value, enzyme_dup, rates, drates, enzyme_const, initial, enzyme_const, n,
                    enzyme_const, times, enzyme_const, m, enzyme_const, rtol, enzyme_const, atol,
                    enzyme_const, mx, enzyme_const, element);
}
// The sum over observations of the log of the second state at each upper time.
double ode_rows_value(const double* rates, const double* uppers, int64_t count) {
#ifdef PORTABLE
  double result = 0;
  return ode_reverse_rows(rates, 2, uppers, count, &result) ? NAN : result;
#else
  return ode_reverse_rows(rates, 2, uppers, count);
#endif
}
void ode_rows_gradient(const double* rates, double* drates, const double* uppers, int64_t count) {
  drates[0] = drates[1] = 0;
  __enzyme_autodiff((void*)ode_rows_value, enzyme_dup, rates, drates, enzyme_const, uppers, enzyme_const, count);
}
#ifdef PORTABLE
void ode_shadow_gradient(const double* rates, double* drates, const double* initial, int64_t n, double t1,
                         double* result) {
  double seed = 1;
  for (int64_t i = 0; i < n; ++i) drates[i] = 0;
  __enzyme_autodiff((void*)ode_reverse, enzyme_const, initial, enzyme_const, n, enzyme_dup, rates, drates,
                    enzyme_const, n, enzyme_const, t1, enzyme_dup, result, &seed);
}
#endif
}
static int fixed() {
  int failed = 0;
  // Two states from (y0, 0): y2(T) = y0 k1/(k1-k2) (exp(-k2 T) - exp(-k1 T)).
  const double y0 = 2.0, initial[] = {y0, 0.0};
  for (double T : {0.5, 5.0, 9.0}) {
    const double k1 = 1.3, k2 = 0.4, D = k1 - k2, e1 = std::exp(-k1 * T), e2 = std::exp(-k2 * T);
    const double rates[] = {k1, k2}, saved[] = {k1, k2};
    const double expected[] = {y0 * (-k2 / (D * D) * (e2 - e1) + k1 / D * T * e1),
                               y0 * (k1 / (D * D) * (e2 - e1) - k1 / D * T * e2)};
    double gradient[] = {0, 0};
    ode_reverse_gradient(rates, gradient, initial, 2, T);
    for (int i = 0; i < 2; ++i) {
      const double h = 1e-5;
      double up[] = {k1, k2}, down[] = {k1, k2};
      up[i] += h; down[i] -= h;
      const double fd = (ode_reverse_value(up, initial, 2, T) - ode_reverse_value(down, initial, 2, T)) / (2 * h);
      const bool ok = std::fabs(gradient[i] - expected[i]) < 1e-6 && std::fabs(gradient[i] - fd) < 1e-6 &&
                      rates[0] == saved[0] && rates[1] == saved[1];
      std::printf("T=%g rate %d gradient=%+.12g expected=%+.12g finite_difference=%+.12g %s\n",
                  T, i + 1, gradient[i], expected[i], fd, ok ? "PASS" : "FAIL");
      failed += !ok;
    }
  }
  // Five states: central differences of the same compiled solve.
  const double initial5[] = {1.0, 0.5, 0.0, 0.0, 0.0}, rates[] = {0.9, 0.7, 0.5, 0.6, 0.8};
  double gradient[5];
  ode_reverse_gradient(rates, gradient, initial5, 5, 4.0);
  for (int i = 0; i < 5; ++i) {
    const double h = 1e-5;
    double up[5], down[5];
    for (int j = 0; j < 5; ++j) up[j] = down[j] = rates[j];
    up[i] += h; down[i] -= h;
    const double fd = (ode_reverse_value(up, initial5, 5, 4.0) - ode_reverse_value(down, initial5, 5, 4.0)) / (2 * h);
    const bool ok = std::fabs(gradient[i] - fd) < 1e-6;
    std::printf("five states rate %d gradient=%+.12g finite_difference=%+.12g %s\n", i + 1, gradient[i], fd, ok ? "PASS" : "FAIL");
    failed += !ok;
  }
  return failed;
}
static int runtime() {
  int failed = 0;
  const double initial[] = {1.0, 0.5, 0.0, 0.0, 0.0}, rates[] = {0.9, 0.7, 0.5, 0.6, 0.8};
  const double times[] = {0.5, 2.0, 4.0, 9.0};
  for (double tol : {1e-6, 1e-8, 1e-10}) {
    for (int64_t n : {1, 2, 5}) {
      const int64_t m = 4, element = (n - 1) * m + 2;  // the last state at the third output
      double gradient[5];
      std::printf("tol=%g states=%lld: ", tol, (long long)n); std::fflush(stdout);
      ode_outputs_gradient(rates, gradient, initial, n, times, m, tol, tol, 1000000, element);
      double worst = 0;
      for (int64_t i = 0; i < n; ++i) {
        const double h = 1e-5;
        double up[5], down[5];
        for (int j = 0; j < 5; ++j) up[j] = down[j] = rates[j];
        up[i] += h; down[i] -= h;
        const double fd = (ode_outputs_value(up, initial, n, times, m, tol, tol, 1000000, element) -
                           ode_outputs_value(down, initial, n, times, m, tol, tol, 1000000, element)) / (2 * h);
        worst = std::fmax(worst, std::fabs(gradient[i] - fd) / (std::fabs(fd) + 1));
      }
      // Central differences of a solve at tolerance `tol` are themselves only that accurate.
      const bool ok = worst < 200 * tol + 1e-8;
      std::printf("gradient[0]=%+.12g worst difference from finite differences %.2e %s\n", gradient[0], worst, ok ? "PASS" : "FAIL");
      failed += !ok;
    }
  }
  return failed;
}
static int rows() {
  int failed = 0;
  const double rates[] = {1.3, 0.4};
  for (int64_t count : {0, 1, 3, 40}) {
    double uppers[40], gradient[2];
    for (int64_t i = 0; i < count; ++i) uppers[i] = 0.25 + 0.31 * i;
    std::printf("rows=%lld: ", (long long)count); std::fflush(stdout);
    ode_rows_gradient(rates, gradient, uppers, count);
    double worst = 0;
    for (int i = 0; i < 2; ++i) {
      const double h = 1e-5;
      double up[] = {rates[0], rates[1]}, down[] = {rates[0], rates[1]};
      up[i] += h; down[i] -= h;
      const double fd = (ode_rows_value(up, uppers, count) - ode_rows_value(down, uppers, count)) / (2 * h);
      worst = std::fmax(worst, std::fabs(gradient[i] - fd) / (std::fabs(fd) + 1));
    }
    const bool ok = worst < 2e-4;
    std::printf("gradient=(%+.12g, %+.12g) worst difference from finite differences %.2e %s\n",
                gradient[0], gradient[1], worst, ok ? "PASS" : "FAIL");
    failed += !ok;
  }
  return failed;
}
static int shadow() {
#ifdef PORTABLE
  int failed = 0;
  const double initial[] = {1.0, 0.5, 0.0, 0.0, 0.0}, rates[] = {0.9, 0.7, 0.5, 0.6, 0.8};
  for (int64_t n : {1, 2, 5}) {
    double gradient[5], reference[5], result = 0;
    std::printf("states=%lld: ", (long long)n); std::fflush(stdout);
    ode_shadow_gradient(rates, gradient, initial, n, 4.0, &result);
    ode_reverse_gradient(rates, reference, initial, n, 4.0);
    double worst = 0;
    for (int64_t i = 0; i < n; ++i) worst = std::fmax(worst, std::fabs(gradient[i] - reference[i]));
    const bool ok = worst == 0 && result == ode_reverse_value(rates, initial, n, 4.0);
    std::printf("value=%.17g gradient[0]=%+.12g difference from the scalar entry point %.2e %s\n",
                result, gradient[0], worst, ok ? "PASS" : "FAIL");
    failed += !ok;
  }
  return failed;
#else
  std::printf("shadow: the exceptions runtime returns its result by value\n");
  return 0;
#endif
}
int main(int argc, char** argv) {
  if (argc == 2 && !std::strcmp(argv[1], "fixed")) return fixed() ? 1 : 0;
  if (argc == 2 && !std::strcmp(argv[1], "runtime")) return runtime() ? 1 : 0;
  if (argc == 2 && !std::strcmp(argv[1], "rows")) return rows() ? 1 : 0;
  if (argc == 2 && !std::strcmp(argv[1], "shadow")) return shadow() ? 1 : 0;
  std::fprintf(stderr, "usage: %s fixed|runtime|rows|shadow\n", argv[0]);
  return 2;
}
