# Static Enzyme through pocketfft

The C++ Fourier transforms of `cpp_source` (`packages/ReactiveKernelsCpp/src/cpp_fft.jl`) are pocketfft's.
A gradient through one was static Enzyme's ordinary reverse over that code
until the transforms' derivative rules replaced it (`rules.md` compares the
two). libEnzyme before `49e1ca7a` stopped its pass there, and these reproducers
are for the repair (Enzyme snag `static-enzyme-ca-67b0e3a0`), which landed on
native `dogfood` as `49e1ca7a`:

| File | What it builds | Enzyme before `49e1ca7a` |
| --- | --- | --- |
| `struct_copy.cpp` | a loop copying an array of `struct { double r, i; }`, which LLVM's loop idiom pass turns into a runtime-size `memcpy`, as `cfftp::passg` does | `Cannot deduce type of copy` |
| `pointer_memset.cpp` | an inactive plan whose `std::vector` element zeroes two pointer fields with one `memset`, as `rfftp::factorize` does | `Cannot deduce type of memset` |
| `pocketfft_reverse.cpp` | `rfft`/`irfft` convolution and complex `fft`/`ifft` through the vendored header, checked against central differences | both, at the copy first |

Each prints its gradient and the expected one when the pass succeeds:

    ./run.sh struct_copy.cpp /path/to/LLVMEnzyme-21.so
    ./run.sh struct_copy.cpp /path/to/LLVMEnzyme-21.so -mllvm -disable-loop-idiom-memcpy

The second line is the positive control: without the idiom's `memcpy` the
same driver differentiates and matches. The failures were observed with
libEnzyme `9423ee9f` (native dogfood) and `a3d684b9`, clang++-21 and opt-21
(LLVM 21.1.8). With `49e1ca7a` all three build and print gradients that match:
`pocketfft_reverse.cpp` agrees with central differences to 9e-8 at n = 97
(largest partial 21.8). Adding `-fno-strict-aliasing` or `-fno-pointer-tbaa`
still stops it at `Cannot deduce type of memset`: the repair reads the pointer
types clang 20 and later record for type-based alias analysis.
