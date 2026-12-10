#define EIGEN_DONT_PARALLELIZE
#define EIGEN_NO_DEBUG
#include <Eigen/Core>
#include <cstdint>
#include <cstdlib>
extern int enzyme_dup, enzyme_const;
template<class R, class... A> R __enzyme_autodiff(void*, A...);

__attribute__((noinline)) static double loss_eigen(const double* a, const double* x, int64_t n) {
  double* y = static_cast<double*>(std::calloc(n, sizeof(double)));
  Eigen::Map<const Eigen::MatrixXd> matrix(a, n, n);
  Eigen::Map<const Eigen::VectorXd> vector(x, n);
  Eigen::Map<Eigen::VectorXd> result(y, n);
  result.noalias() = matrix * vector;
  double value = 0;
  for (int64_t i=0;i<n;++i) value += 0.5*y[i]*y[i];
  std::free(y);
  return value;
}
__attribute__((noinline)) static double loss_loop(const double* a, const double* x, int64_t n) {
  double* y = static_cast<double*>(std::calloc(n, sizeof(double)));
  for (int64_t j=0;j<n;++j) for (int64_t i=0;i<n;++i) y[i] += a[j*n+i]*x[j];
  double value = 0;
  for (int64_t i=0;i<n;++i) value += 0.5*y[i]*y[i];
  std::free(y);
  return value;
}
extern "C" double primal_eigen(const double* a,const double* x,int64_t n) { return loss_eigen(a,x,n); }
extern "C" double primal_loop(const double* a,const double* x,int64_t n) { return loss_loop(a,x,n); }
extern "C" void grad_eigen(const double* a,const double* x,double* dx,int64_t n) {
  __enzyme_autodiff<double>((void*)loss_eigen,enzyme_const,a,enzyme_dup,x,dx,enzyme_const,n);
}
extern "C" void grad_loop(const double* a,const double* x,double* dx,int64_t n) {
  __enzyme_autodiff<double>((void*)loss_loop,enzyme_const,a,enzyme_dup,x,dx,enzyme_const,n);
}
