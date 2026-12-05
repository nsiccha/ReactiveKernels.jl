// Times one static-Enzyme gradient of a tape_timing.jl export and counts its
// mallocs; checks the gradient against the exact partial. tape_timing.sh
// defines the case: RK_CASE_F, the exported call on q and n, and RK_CASE_DQ,
// the exact partial of one element at x.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
extern "C" { extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*, ...);
  extern long rk_count_mallocs, rk_count_frees; extern int rk_count_on; }
static double f(const double* q, int64_t n) { return RK_CASE_F; }
static double exact(double x) { return RK_CASE_DQ; }
int main(int argc, char** argv) {
  const int64_t n = argc > 1 ? std::atoll(argv[1]) : 100;
  const int reps = 2000, rounds = 21;
  std::vector<double> q(n), dq(n);
  for (int64_t i = 0; i < n; ++i) q[i] = -3.0 + 6.0 * double(i) / double(n > 1 ? n - 1 : 1);
  __enzyme_autodiff((void*)f, enzyme_dup, q.data(), dq.data(), enzyme_const, n);
  double err = 0;
  for (int64_t i = 0; i < n; ++i) err = std::max(err, std::fabs(dq[i] - exact(q[i])));
  std::fill(dq.begin(), dq.end(), 0.0);
  rk_count_mallocs = rk_count_frees = 0; rk_count_on = 1;
  __enzyme_autodiff((void*)f, enzyme_dup, q.data(), dq.data(), enzyme_const, n);
  rk_count_on = 0;
  std::vector<double> t(rounds);
  for (int r = 0; r < rounds; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < reps; ++k) __enzyme_autodiff((void*)f, enzyme_dup, q.data(), dq.data(), enzyme_const, n);
    t[r] = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / reps;
  }
  std::sort(t.begin(), t.end());
  std::printf("n=%lld mallocs=%ld frees=%ld maxerr=%.3g median_ns=%.1f q1=%.1f q3=%.1f\n", (long long)n,
              rk_count_mallocs, rk_count_frees, err, t[rounds / 2], t[rounds / 4], t[3 * rounds / 4]);
}
