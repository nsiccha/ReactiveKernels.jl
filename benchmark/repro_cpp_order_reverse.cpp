// Standalone static reverse of ordering by index. For these distinct inputs
// the first element in encounter order is x[0], with derivative (1, 0, ...).
// LLVM 21 with Enzyme aab4671e gets n=1,7,17 right, then segfaults at n=200
// in the recursive reverse of std::__introsort_loop. The affected generated
// cases are unique of active doubles and label lookup with inactive integers
// and an active scalar. Enzyme 97e92095 (Enzyme snag
// differentiate-or-db797494) passes every size; test_cpp_ordering.jl checks
// the generated cases.
//
// From a scratch directory with this file and ENZYME set to LLVMEnzyme-21.so:
// clang++-21 -std=c++17 -O2 -fno-exceptions -fPIC -emit-llvm -S repro_cpp_order_reverse.cpp -o sort.ll
// opt-21 -load-pass-plugin="$ENZYME" -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S sort.ll -o sort_ad.ll
// opt-21 '-passes=default<O2>' sort_ad.ll -o sort.bc
// clang++-21 -std=c++17 -O1 -g -DDRIVER repro_cpp_order_reverse.cpp sort.bc -o check
// ./check
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <numeric>

#ifdef DRIVER
extern "C" double loss(const double*, int64_t);
extern "C" void gradient(const double*, int64_t, double*);
int main() {
    for (int64_t n : {1, 7, 17, 200, 1003}) {
        auto x = new double[n];
        auto dx = new double[n]();
        for (int64_t i = 0; i < n; ++i) x[i] = (23*i)%1009 + 0.5;
        auto y = loss(x, n);
        std::fprintf(stderr, "n=%lld primal=%g\n", (long long)n, y);
        gradient(x, n, dx);
        for (int64_t i = 0; i < n; ++i)
            if (dx[i] != (i == 0 ? 1.0 : 0.0)) {
                std::fprintf(stderr, "dx[%lld]=%g\n", (long long)i, dx[i]);
                return 1;
            }
        delete[] dx;
        delete[] x;
    }
}
#else
extern "C" double loss(const double* x, int64_t n) {
    auto p = static_cast<int64_t*>(std::malloc(sizeof(int64_t) * n));
    std::iota(p, p + n, int64_t(0));
    std::sort(p, p + n, [x](int64_t i, int64_t j) {return x[i] < x[j];});
    auto end = std::unique(p, p + n, [x](int64_t i, int64_t j) {return x[i] == x[j];});
    std::sort(p, end, [](int64_t i, int64_t j) {return i < j;});
    double y = x[p[0]];
    std::free(p);
    return y;
}
extern "C" int enzyme_dup, enzyme_const;
extern "C" double __enzyme_autodiff(void*, ...);
extern "C" void gradient(const double* x, int64_t n, double* dx) {
    __enzyme_autodiff((void*)loss, enzyme_dup, x, dx, enzyme_const, n);
}
#endif
