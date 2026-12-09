# Static Enzyme through pocketfft

The C++ Fourier transforms of `cpp_source` (`src/cpp_fft.jl`) are pocketfft's.
A gradient through one is static Enzyme's ordinary reverse over that code,
and today's libEnzyme stops its pass there. These reproducers are for that
repair (Enzyme snag `static-enzyme-ca-67b0e3a0`):

| File | What it builds | Enzyme today |
| --- | --- | --- |
| `struct_copy.cpp` | a loop copying an array of `struct { double r, i; }`, which LLVM's loop idiom pass turns into a runtime-size `memcpy`, as `cfftp::passg` does | `Cannot deduce type of copy` |
| `pointer_memset.cpp` | an inactive plan whose `std::vector` element zeroes two pointer fields with one `memset`, as `rfftp::factorize` does | `Cannot deduce type of memset` |
| `pocketfft_reverse.cpp` | `rfft`/`irfft` convolution and complex `fft`/`ifft` through the vendored header, checked against central differences | both, at the copy first |

Each prints its gradient and the expected one when the pass succeeds:

    ./run.sh struct_copy.cpp /path/to/LLVMEnzyme-21.so
    ./run.sh struct_copy.cpp /path/to/LLVMEnzyme-21.so -mllvm -disable-loop-idiom-memcpy

The second line is the positive control: without the idiom's `memcpy` the
same driver differentiates and matches. Observed with libEnzyme `9423ee9f`
(native dogfood) and `a3d684b9`, clang++-21 and opt-21 (LLVM 21.1.8).
