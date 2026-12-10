#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
extern "C" {
void* __real_malloc(size_t); void* __real_calloc(size_t,size_t); void* __real_realloc(void*,size_t); void __real_free(void*);
static size_t allocs, requested;
void* __wrap_malloc(size_t n) { ++allocs; requested+=n; return __real_malloc(n); }
void* __wrap_calloc(size_t n,size_t s) { ++allocs; requested+=n*s; return __real_calloc(n,s); }
void* __wrap_realloc(void* p,size_t n) { ++allocs; requested+=n; return __real_realloc(p,n); }
void __wrap_free(void* p) { __real_free(p); }
double primal_eigen(const double*,const double*,int64_t);
double primal_loop(const double*,const double*,int64_t);
void grad_eigen(const double*,const double*,double*,int64_t);
void grad_loop(const double*,const double*,double*,int64_t);
}
static double now() { timespec t;clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+1e-9*t.tv_nsec; }
int main() {
 for(int64_t n: {100,230,760}) {
  std::vector<double> a(n*n),x(n),y(n),ref(n),dx(n);
  for(int64_t j=0;j<n;++j) { x[j]=std::sin(double(j+1));for(int64_t i=0;i<n;++i) a[j*n+i]=std::cos(double(i+2*j+1))*0.01; }
  for(int64_t j=0;j<n;++j) for(int64_t i=0;i<n;++i) y[i]+=a[j*n+i]*x[j];
  for(int64_t j=0;j<n;++j) for(int64_t i=0;i<n;++i) ref[j]+=a[j*n+i]*y[i];
  for(int variant=0;variant<2;++variant) {
   auto grad=variant?grad_eigen:grad_loop;auto primal=variant?primal_eigen:primal_loop;
   std::fill(dx.begin(),dx.end(),0);allocs=requested=0;grad(a.data(),x.data(),dx.data(),n);
   size_t calls=allocs, bytes=requested;double error=0;
   for(int64_t j=0;j<n;++j) error=std::max(error,std::abs(dx[j]-ref[j]));
   if(error>1e-10) return 2;
   volatile double value=0;double start=now();
   for(int k=0;k<200;++k) value=primal(a.data(),x.data(),n);
   double primal_us=(now()-start)*1e6/200;start=now();
   for(int k=0;k<200;++k) { std::fill(dx.begin(),dx.end(),0);grad(a.data(),x.data(),dx.data(),n); }
   double grad_us=(now()-start)*1e6/200;
   std::printf("n=%ld variant=%s allocations=%zu requested_bytes=%zu primal_us=%.3f gradient_us=%.3f max_error=%.3e value=%.17g\n",n,variant?"eigen":"loop",calls,bytes,primal_us,grad_us,error,double(value));
  }
 }
}
