// Backend-only reproduction: differentiate the actual emitted owned primal.
#include "softplus-zero-generated.cpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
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
  const double points[]={-1000.0,-38.0,-37.0,-1.0,-0.619,-0x1p-52,
    -0.0,0.0,0x1p-52,0.619,1.0,34.0,38.0,1000.0};
  for(double x:points) {
    const double h=std::max(1e-6,std::abs(x)*1e-6);
    double q[]={x},g[]={0},hi[]={x+h},lo[]={x-h},saved[]={x};
    softplus_zero_gradient(q,0,60,g);
    const double fd=(softplus_zero_value(hi,0,60)-softplus_zero_value(lo,0,60))/(2*h);
    const double expected=-std::tanh(x/2);
    const bool ok=std::abs(g[0]-expected)<1e-14 && std::abs(g[0]-fd)<1e-7 &&
      std::memcmp(q,saved,sizeof(q))==0 && (x!=0.0 || g[0]==0.0);
    std::printf("u=%+.17g gradient=%+.17g expected=%+.17g finite_difference=%+.17g %s\n",x,g[0],expected,fd,ok?"PASS":"FAIL");
    failed+=!ok;
  }
  return failed ? 1 : 0;
}
