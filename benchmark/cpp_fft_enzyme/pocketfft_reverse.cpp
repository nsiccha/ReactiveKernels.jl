// Static Enzyme's ordinary reverse through pocketfft's real and complex
// transforms, configured as RK's portable C++ runtime includes them
// (packages/ReactiveKernelsCpp/src/cpp_fft.jl): one thread, no exceptions, plain malloc arrays.
// loss = w' irfft(rfft(a) .* rfft(b), n) + sum(w .* abs2.(fft(a + i b))) / n
//        + w' (real .* imag)(ifft(fft(a + i b)))
#define POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_NO_EXCEPTIONS
#define POCKETFFT_NO_VECTORS
#include <pocketfft_hdronly.h>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <vector>
extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
using pocketfft::detail::cmplx;
static std::vector<std::complex<double>> rfft(const std::vector<double>& x) {
  const size_t n = x.size();
  std::vector<double> c(x);
  pocketfft::detail::pocketfft_r<double>(n).exec(c.data(), 1.0, true);
  std::vector<std::complex<double>> y(n / 2 + 1);
  y[0] = c[0];
  size_t i = 1, k = 1;
  for (; i + 1 < n; i += 2, ++k) y[k] = {c[i], c[i + 1]};
  if (i < n) y[k] = c[i];
  return y;
}
static std::vector<double> irfft(const std::vector<std::complex<double>>& y, size_t n) {
  std::vector<double> c(n);
  c[0] = y[0].real();
  size_t i = 1, k = 1;
  for (; i + 1 < n; i += 2, ++k) { c[i] = y[k].real(); c[i + 1] = y[k].imag(); }
  if (i < n) c[i] = y[k].real();
  pocketfft::detail::pocketfft_r<double>(n).exec(c.data(), 1.0 / double(n), false);
  return c;
}
static std::vector<std::complex<double>> fft(std::vector<std::complex<double>> z, bool forward) {
  const size_t n = z.size();
  pocketfft::detail::pocketfft_c<double>(n).exec(reinterpret_cast<cmplx<double>*>(z.data()),
                                                 forward ? 1.0 : 1.0 / double(n), forward);
  return z;
}
double model(const double* a, const double* b, int64_t n, const double* w) {
  std::vector<double> x(a, a + n), y(b, b + n);
  auto X = rfft(x), Y = rfft(y);
  for (size_t k = 0; k < X.size(); ++k) X[k] *= Y[k];
  auto c = irfft(X, n);
  double s = 0;
  for (int64_t j = 0; j < n; ++j) s += w[j] * c[j];
  std::vector<std::complex<double>> z(n);
  for (int64_t j = 0; j < n; ++j) z[j] = {a[j], b[j]};
  auto Z = fft(z, true);
  for (int64_t k = 0; k < n; ++k) s += w[k] * std::norm(Z[k]) / double(n);
  auto zz = fft(Z, false);
  for (int64_t j = 0; j < n; ++j) s += w[j] * zz[j].real() * zz[j].imag();
  return s;
}
int main() {
  for (int64_t n : {1, 2, 5, 8, 17, 30, 97}) {
    std::vector<double> a(n), b(n), w(n), da(n), db(n);
    for (int64_t j = 0; j < n; ++j) { a[j] = std::sin(1.3 * j + 0.2); b[j] = std::cos(0.7 * j) / (j + 1); w[j] = 0.3 + 0.1 * j; }
    __enzyme_autodiff((void*)model, enzyme_dup, a.data(), da.data(), enzyme_dup, b.data(), db.data(),
                      enzyme_const, n, enzyme_const, w.data());
    double err = 0, scale = 0;
    for (int64_t j = 0; j < n; ++j)
      for (int side = 0; side < 2; ++side) {
        std::vector<double>& v = side ? b : a;
        const double h = 1e-6, v0 = v[j];
        v[j] = v0 + h; const double p = model(a.data(), b.data(), n, w.data());
        v[j] = v0 - h; const double q = model(a.data(), b.data(), n, w.data());
        v[j] = v0;
        const double fd = (p - q) / (2 * h), ad = side ? db[j] : da[j];
        err = std::fmax(err, std::fabs(fd - ad)); scale = std::fmax(scale, std::fabs(fd));
      }
    std::printf("n=%lld max|central difference - Enzyme| = %.3g (largest partial %.3g)\n", (long long)n, err, scale);
  }
}
