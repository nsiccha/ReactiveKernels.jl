// Backend-only reproduction: differentiate the actual emitted owned primal.
#include "softplus-zero-generated.cpp"
#include <cstdio>
extern "C" {
extern int enzyme_dup, enzyme_const, enzyme_runtime_activity;
void __enzyme_autodiff(void*, ...);
double softplus_zero_value(const double* q, double lower, double upper) {
  double result=0;
  return bounded_transform(q[0],lower,upper,&result) ? NAN : result;
}
void softplus_zero_gradient(const double* q, double lower, double upper, double* dq) {
  dq[0]=0;
  __enzyme_autodiff((void*)softplus_zero_value,enzyme_runtime_activity,
    enzyme_dup,q,dq,enzyme_const,lower,enzyme_const,upper);
}
}
int main() {
  int failed=0;
  const double points[]={-1.0,-0.619,-0x1p-52,-0.0,0.0,0x1p-52,1.0};
  for(double x:points) {
    double q[]={x},g[]={0},hi[]={x+1e-6},lo[]={x-1e-6};
    softplus_zero_gradient(q,0,60,g);
    const double fd=(softplus_zero_value(hi,0,60)-softplus_zero_value(lo,0,60))/2e-6;
    const bool ok=std::abs(g[0]-fd)<1e-7;
    std::printf("u=%+.17g gradient=%+.17g finite_difference=%+.17g %s\n",x,g[0],fd,ok?"PASS":"FAIL");
    failed+=!ok;
  }
  return failed ? 1 : 0;
}
