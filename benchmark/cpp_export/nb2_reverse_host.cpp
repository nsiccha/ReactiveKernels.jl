#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
extern "C" double nb2_objective(const double*,int64_t,const int64_t*,int64_t);
extern "C" void nb2_gradient(const double*,int64_t,const int64_t*,int64_t,double*);
int main(int argc,char** argv) {
  const int n=argc>1 ? std::atoi(argv[1]) : 1;
  const double phi=argc>2 ? std::atof(argv[2]) : .125;
  const int repeats=argc>3 ? std::atoi(argv[3]) : 1;
  int failed=0;
  for(int repeat=0;repeat<repeats;++repeat) {
    double q[2]={std::log(5.0),std::log(phi)}, saved_q[2];
    std::memcpy(saved_q,q,sizeof(q));
    std::vector<int64_t> y(n);
    const int64_t pattern[5]={0,17,64,65,250};
    for(int i=0;i<n;++i)y[i]=pattern[(i+1)%5];
    auto saved_y=y;
    const double value=nb2_objective(q,2,y.data(),n);
    double fd[2];
    for(int i=0;i<2;++i) {
      double hi[2]={q[0],q[1]},lo[2]={q[0],q[1]};
      hi[i]+=1e-5;lo[i]-=1e-5;
      fd[i]=(nb2_objective(hi,2,y.data(),n)-nb2_objective(lo,2,y.data(),n))/2e-5;
    }
    std::printf("repeat%d n%d phi%.17g primal%.17g fd %.17g %.17g\n",repeat,n,phi,value,fd[0],fd[1]);
    std::fflush(stdout);
#ifndef NB2_PRIMAL_ONLY
    double dq[2]={0,0};
    nb2_gradient(q,2,y.data(),n,dq);
    std::printf("gradient %.17g %.17g\n",dq[0],dq[1]);std::fflush(stdout);
    for(int i=0;i<2;++i) failed+=std::abs(dq[i]-fd[i])>1e-6*(1+std::abs(fd[i]));
#endif
    if(std::memcmp(q,saved_q,sizeof(q)) || y!=saved_y || nb2_objective(q,2,y.data(),n)!=value) return 2;
  }
  return failed ? 1 : 0;
}
