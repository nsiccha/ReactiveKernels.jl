#include "nb2-reverse-generated.cpp"
extern "C" {
extern int enzyme_dup, enzyme_const, enzyme_runtime_activity;
void __enzyme_autodiff(void*, ...);
double nb2_objective(const double* q,int64_t nq,const int64_t* observed,int64_t n) {
  double result=0;
  return owned_nb2(q,nq,observed,n,&result) ? NAN : result;
}
void nb2_gradient(const double* q,int64_t nq,const int64_t* observed,int64_t n,double* dq) {
  for(int64_t i=0;i<nq;++i)dq[i]=0;
  __enzyme_autodiff((void*)nb2_objective,enzyme_runtime_activity,
    enzyme_dup,q,dq,enzyme_const,nq,enzyme_const,observed,enzyme_const,n);
}
}
