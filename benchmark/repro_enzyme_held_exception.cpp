// Standalone static reverse through a C++ function that holds an exception in
// a local and throws it only on a path not taken. At x = 1.5 the derivative of
// log is 1/1.5. No RK dependency.
//
// With -DHELD=0 the throw constructs the exception, and LLVM 21 with native
// Enzyme gives 0.66666666666666663. With -DHELD=1 opt exits 1:
//   Enzyme: No augmented forward pass found for
//   _ZNSt16invalid_argumentC1EPKc (std::invalid_argument's constructor)
// because the constructor then runs on the differentiated path. Its copy
// constructor (_ZNSt11logic_errorC2ERKS_) fails in the same way. Neither reads
// nor writes an active value.
//
// The affected generated case is the exception runtime's reverse of a kernel
// that stores an exception in a local (`saved_exception` in
// test_cpp_authored_errors.jl), which test_cpp_authored_errors_ad.jl therefore
// does not differentiate.
//
// From a scratch directory with this file and ENZYME set to LLVMEnzyme-21.so:
// clang++-21 -std=c++17 -O2 -DHELD=1 -emit-llvm -S repro_enzyme_held_exception.cpp -o primal.ll
// opt-21 -load-pass-plugin="$ENZYME" -passes=preserve-nvvm,enzyme -S primal.ll -o reverse.ll
// clang++-21 -O2 reverse.ll -o reverse
// ./reverse
#include <cmath>
#include <cstdio>
#include <stdexcept>

static double f(double x) {
#if HELD
    auto failure = std::invalid_argument("x must be positive");
    if (!(x > 0)) throw failure;
#else
    if (!(x > 0)) throw std::invalid_argument("x must be positive");
#endif
    return std::log(x);
}
extern "C" double __enzyme_autodiff(void*, ...);
int main() { std::printf("%.17g\n", __enzyme_autodiff((void*)f, 1.5)); }
