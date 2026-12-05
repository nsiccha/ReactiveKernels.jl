#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
static double fw(const double* q, int64_t n, const double* w, double s) { return wss(q, n, w, n, s); }
static double fp(const double* q, int64_t n, double a) { return plate(q, n, a); }
int main(int argc, char** argv) {
  const int64_t n = std::atoll(argv[1]);
  const int which = std::atoi(argv[2]);
  std::vector<double> q(n), w(n), dq(n);
  for (int64_t i = 0; i < n; ++i) { q[i] = 0.5 + 0.001 * i; w[i] = 1.0 + 0.002 * i; }
  const double s = 1.3;
  const int64_t inner = std::max<int64_t>(1, 2000000 / (n + 8));
  std::vector<double> times;
  double sink = 0;
  for (int rep = 0; rep < 15; ++rep) {
    auto t0 = std::chrono::steady_clock::now();
    for (int64_t k = 0; k < inner; ++k) {
      std::fill(dq.begin(), dq.end(), 0.0);
      sink += which == 0 ?
        __enzyme_autodiff((void*)fw, enzyme_dup, q.data(), dq.data(), enzyme_const, n, enzyme_const, w.data(), s) :
        __enzyme_autodiff((void*)fp, enzyme_dup, q.data(), dq.data(), enzyme_const, n, s);
      sink += dq[n / 2];
    }
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / inner);
  }
  std::sort(times.begin(), times.end());
  std::printf("%s n=%lld median_ns=%.1f min_ns=%.1f dq0=%.17g sink=%g\n", which == 0 ? "wss" : "plate",
              (long long)n, times[times.size() / 2], times[0], dq[0], sink);
}
