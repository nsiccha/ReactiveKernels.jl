#include "nb2-reverse-generated.cpp"
extern "C" double nb2_objective(const double* q,int64_t nq,const int64_t* observed,int64_t n) {
  double result=0;
  return owned_nb2(q,nq,observed,n,&result) ? NAN : result;
}
