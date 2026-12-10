#include "matvec.h"
// The generated adapters own and release their scratch storage. Track every
// allocation made by their compiled code without allocating in the tracker.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
static size_t allocs, requested, largest;
static bool tracking;
static void* live[32768];
static size_t live_bytes[32768];
static size_t live_count;
static void* track(void* p, size_t n) { if(tracking && p) { live[live_count]=p; live_bytes[live_count++]=n; } return p; }
static void untrack(void* p) { if(tracking) for(size_t i=0;i<live_count;++i) if(live[i]==p) { --live_count; live[i]=live[live_count]; live_bytes[i]=live_bytes[live_count]; break; } }
static void record(size_t n) { ++allocs; requested += n; largest = std::max(largest, n); }
extern "C" {
void* __real_malloc(size_t); void* __real_calloc(size_t,size_t); void* __real_realloc(void*,size_t); void __real_free(void*);
void* __wrap_malloc(size_t n) { record(n); return track(__real_malloc(n),n); }
void* __wrap_calloc(size_t n,size_t s) { record(n*s); return track(__real_calloc(n,s),n*s); }
void* __wrap_realloc(void* p,size_t n) { record(n); untrack(p); return track(__real_realloc(p,n),n); }
void __wrap_free(void* p) { untrack(p); __real_free(p); }
}
int main() {
  for (int64_t n : {100, 230, 760}) {
    std::vector<double> A(n*n), x(n), dx(n), y(n), ref(n);
    for (int64_t j=0; j<n; ++j) {
      x[j]=std::sin(double(j+1));
      for (int64_t i=0; i<n; ++i) A[j*n+i]=std::cos(double(i+2*j+1))*0.01;
    }
    for (int64_t j=0; j<n; ++j) for (int64_t i=0; i<n; ++i) y[i]+=A[j*n+i]*x[j];
    for (int64_t j=0; j<n; ++j) for (int64_t i=0; i<n; ++i) ref[j]+=A[j*n+i]*2*y[i];
    mv_inputs input={{A.data(),n,n},{x.data(),n}};
    ms_inputs owned={{A.data(),n,n},{x.data(),n}};
    for (int temporary=0; temporary<2; ++temporary) {
      double value=0;
      allocs=requested=largest=0;
      live_count=0; tracking=true;
      int status=temporary ? ms_gradient(&owned,&value,dx.data()) : mv_gradient(&input,&value,dx.data());
      const auto count=allocs, bytes=requested, maxbytes=largest;
      tracking=false;
      double error=0;
      for (int64_t i=0; i<n; ++i) error=std::max(error,std::abs(dx[i]-ref[i]));
      if (status || error>1e-10) return 2;
      if (!temporary && maxbytes>=8*size_t(n*n)) return 3;
      if (temporary && maxbytes<8*size_t(n*n)) return 4;
      std::printf("n=%ld temporary=%d allocations=%zu requested=%zu largest=%zu live=%zu error=%.3e\n",n,temporary,count,bytes,maxbytes,live_count,error);
      for(size_t i=0;i<live_count;++i) std::printf("live_bytes=%zu\n",live_bytes[i]);
      if(live_count) return 5;
    }
  }
}
