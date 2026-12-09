// Static Enzyme reverse through Eigen's in-place LLT (lower Cholesky factor),
// the form ReactiveKernels' portable C++ runtime emits for rk_cholesky_lower:
// LLT<Ref<MatrixXd>, Lower> over a caller-owned copy of A's lower triangle.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <Eigen/Cholesky>
#include <Eigen/LU>
extern int enzyme_dup, enzyme_const;
template <class R, class... A> R __enzyme_autodiff(void*, A...);
// log det(A) / 2 through the factor, A read from its lower triangle.
static double half_logdet(const double* a, int64_t n) {
  double* l = static_cast<double*>(std::calloc(n * n, sizeof(double)));
  for (int64_t j = 0; j < n; ++j) for (int64_t i = j; i < n; ++i) l[i + n * j] = a[i + n * j];
  Eigen::Map<Eigen::MatrixXd> storage(l, n, n);
  Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>, Eigen::Lower> llt(storage);
  double s = 0;
  for (int64_t i = 0; i < n; ++i) s += std::log(l[i + n * i]);
  std::free(l);
  return s;
}
int main() {
  const int64_t n = 3;
  double a[9] = {4, 1, 0.5, 1, 3, 0.2, 0.5, 0.2, 2}, da[9] = {0};
  __enzyme_autodiff<double>((void*)half_logdet, enzyme_dup, a, da, enzyme_const, n);
  // d/dA (log det A)/2 = inv(A)/2 on the lower triangle (doubled off the diagonal).
  Eigen::Map<const Eigen::MatrixXd> A(a, n, n);
  Eigen::MatrixXd ref = A.inverse() / 2;
  double err = 0;
  for (int j = 0; j < n; ++j) for (int i = j; i < n; ++i)
    err = std::fmax(err, std::fabs(da[i + n * j] - (i == j ? ref(i, j) : 2 * ref(i, j))));
  std::printf("max |gradient - reference| = %.3e\n", err);
  return err < 1e-12 ? 0 : 1;
}
