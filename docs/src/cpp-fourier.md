# Fourier transforms and complex numbers

This guide continues [C++ source](cpp.md) and [JAX source](jax.md): the
one-dimensional discrete Fourier transforms of AbstractFFTs, and the complex
numbers they produce (ReactiveKernels 0.1.609 and later). A kernel that
convolves through the frequency domain, such as
`AbstractFFTs.irfft(AbstractFFTs.rfft(x) .* AbstractFFTs.rfft(k), length(x))`,
costs O(n log n) in Julia, C++ and JAX alike, where the direct sum it replaces
costs O(n²). For any other evenly spaced angles, with their own start, step and
count, see [Uniform Fourier sums](fourier-sums.md).

## Transforms

With AbstractFFTs loaded (a backend such as FFTA or FFTW runs native Julia),
`cpp_source` and `jax_source` translate these calls of a vector, in both C++
runtimes:

| Call | Operand | Result |
| --- | --- | --- |
| `rfft(x)` | `n` Float64 or Float32 | the `n ÷ 2 + 1` nonnegative frequencies, complex |
| `irfft(X, d)`, `brfft(X, d)` | `d ÷ 2 + 1` complex frequencies | `d` real numbers |
| `fft(z)`, `ifft(z)`, `bfft(z)` | `n` real or complex numbers | `n` complex numbers |

The forward transforms use the kernel e^(−2πijk/n). `irfft` and `ifft` scale by
`1 / n` and the `b` forms do not, as in AbstractFFTs. `irfft` and `brfft`
read only the real part of the zero frequency and, for even `d`, of the last
one, as FFTA and FFTW do. Lengths are runtime values in C++; a length of any
size, primes included, costs O(n log n). A `dims` argument, multi-dimensional
arrays, real-to-real transforms and plans (`plan_rfft`) raise
`CppEmissionError` or `JAXEmissionError`.

The C++ transforms are pocketfft's (the header-only C++ branch,
BSD-3-Clause), which ReactiveKernels vendors unchanged. A source that
transforms carries the header inline, after its license notice, so it
compiles with no include path and no extra flag, for the [R and WebAssembly
bindings](cpp-bindings.md) as well; keep the notice when distributing the
source. The inline header makes five changes, as its notice says:

- pocketfft's fatal-error handler executes a trap instruction instead of
  printing to `stderr` and calling `abort()`, so a compiled source refers to
  neither, as `R CMD check` requires of a package (ReactiveKernels 0.1.620 and
  later);
- from 0.1.629 its failure paths call that handler without constructing the
  `std::runtime_error` they name;
- from 0.1.622 pocketfft's plan divides the angle of its twiddle factors in
  their own precision, `double` for Float64 and Float32 transforms, instead of
  `long double`, which is the x87 80-bit format on x86_64 and which the
  maintainer C exporter refuses. Where `long double` is `double` (Apple
  Silicon, MSVC) that is the angle pocketfft computes; on x86_64 Linux it can
  differ in its last bit;
- from 0.1.629 a plan keeps its factors in place instead of in a
  `std::vector`, and in the portable runtime allocates itself with `malloc`
  and `free`;
- Bluestein's convolution padding is constructed as complex zero directly,
  without reading its first work element. This removes GCC's
  `-Wmaybe-uninitialized` diagnostic in exported C when the compiler cannot
  prove that the plan's length is positive.

So from 0.1.629 a portable source that transforms refers to no symbol of the
C++ runtime (libstdc++ or libc++), only to the C library and to libm's `sin`
and `cos`. Before, it referred to `operator new` and `delete`, to
`std::runtime_error`'s constructor and to libstdc++'s
`std::__throw_length_error`, which libc++ does not export (todo `0aiokqj`).
The maintainer C exporter keeps the notice too. The C it writes for a source
that transforms compiles when its llvm-cbe carries
`benchmark/cpp_export/llvm-cbe-vector-gep.patch`, which writes lane by lane
the vectors of pointers that pocketfft's radix passes become at `-O2`, and
links against the C library and libm alone. A source without a transform is
unchanged. A WebAssembly module links wasi-libc alone. Before 0.1.629 it also
linked `libc++.a` and `libc++abi.a` of the sysroot's `lib/wasm32-wasip1/noeh`
with the [exporter](cpp-bindings.md)'s `--link-input`, for pocketfft's
allocations and its error path, and before 0.1.622 compiler-rt's
`libclang_rt/wasm32-unknown-wasip1/libclang_rt.builtins.a`, for the
`long double` arithmetic of pocketfft's setup.

In JAX the calls are `jnp.fft.rfft`, `irfft`, `fft` and `ifft`; the `b` forms
pass `norm="forward"`. JAX shapes are static, so `d` must be a static integer
there, such as one computed from an input's length. A transform of a padded
vector (ragged bound data) raises `JAXEmissionError`, since the padding would
enter every frequency.

## Failures

The checks are native Julia's with FFTA, in its order:

| Condition | Default runtime | Portable status | Native Julia |
| --- | --- | --- | --- |
| An empty vector, or `d < 1` | `std::invalid_argument` | 1 | `DimensionMismatch` |
| `irfft(X, d)` or `brfft(X, d)` with `length(X) != d >> 1 + 1` | `std::runtime_error` | 10 | `AssertionError` |

NumPy's `irfft` would crop or pad a mismatched `X`; the JAX module raises the
same errors as Julia instead. pocketfft allocates its plan and working
storage itself. In the portable runtime it has no exceptions, so a failed
allocation there ends the process with that trap, without a message, instead
of returning status 5, as with [Eigen](cpp-linear-algebra.md).

## Complex numbers

`ComplexF64` and `ComplexF32` values are `std::complex<double>` and
`std::complex<float>` in C++, as scalars and as vector elements, in both
runtimes. The source then includes `<complex>`. These operations follow
Julia's formulas, elementwise with dots as for real numbers:

- `+`, `-` and `*` of complex and real numbers, with a real operand promoted as
  Julia promotes it (`ComplexF32 * 2.0` is `ComplexF64`);
- division by a real number, `==` and `!=`;
- `real`, `imag`, `conj`, `abs2`, `abs` (Julia's `hypot`), `zero` and `one`;
- `Complex(re, im)`, `complex(re, im)` and conversions such as `ComplexF64(x)`;
- `cis`, real and integer powers of a complex value, and `inv`.

Products are Julia's formula written out, not C++'s operator, which calls a
library routine to recover infinities that Julia's formula leaves NaN.
Division by a complex number, complex elementary functions (`exp`, `sqrt`,
…), ordering comparisons, `im` (a `Complex{Bool}`) and `Complex{Int}` raise
`CppEmissionError`; write `Complex(0.0, 1.0)` for the imaginary unit.
Portable entries represent complex scalars and vectors by separate real and
imaginary fields in the [aggregate C interface](cpp-aggregate.md). Returning
`real.(z)` and `imag.(z)` separately also remains supported. `jax_source`
translates `real`, `imag`, `conj`, `abs2` and `Complex(re, im)` of the
transforms' results as well.

## JavaScript modules

From ReactiveKernels 0.2.27, `js_source` translates the six transforms of a
vector and complex numbers too. A `ComplexF64` is the object `{ re, im }`,
as a scalar, a vector element and an input or output; a `Vector{ComplexF64}`
is an array of them, and `js_run` passes Julia's complex values in and out.
The operations are the C++ list above, each with Julia's formula for its
operand types: integer powers and `inv` follow Julia's algorithms step by
step, and a real power is Julia's own `_cpow`, special cases and signs of zero
included. The constant `im` is supported, with the strong zero of its
`Complex{Bool}` arithmetic (`Inf * im` is `0.0 + Inf*im`). `ComplexF32`,
division by a complex number, complex elementary functions and ordering
comparisons raise `JSEmissionError`.

The module computes the transforms itself: radix 2 for a power-of-two length
and Bluestein's algorithm over a power-of-two convolution otherwise, both
O(n log n), with twiddle factors from `Math.cos` and `Math.sin`. Results agree
with FFTA, FFTW and pocketfft to rounding. The failures are those in the table
above, as `JuliaError`s named `DimensionMismatch` and `AssertionError`.

## Gradients

Each transform is linear, so its derivative is another transform. RK authors
the six as [derivative rules](manual-derivative-rules.md) in its AbstractFFTs
extension: the tangent of a transform is the same transform of the
direction, and the cotangent is the adjoint transform of the covector. `fft`
and `bfft` are each other's adjoint and `ifft`'s is `fft` divided by the
length. `rfft`'s adjoint is `brfft` with the frequencies other than the zero
one (and, for an even length, the last) halved, and `brfft`'s and `irfft`'s
is `rfft` with those frequencies doubled (divided by the length for `irfft`).
A real input's cotangent is the real part. A complex cotangent is
`∂L/∂re + i ∂L/∂im`.

In C++, `cpp_source` translates each transform as a call of its rule, and a
[gradient entry](cpp-gradient.md) of a kernel that transforms calls the
rule's generated reverse: static Enzyme differentiates none of pocketfft's
own code. On EpiNow2's Bluestein Gaussian-process unit (two complex
transforms of length up to 8192 per evaluation), this made the gradient
entry take 0.56 to 0.89 times as long as through pocketfft, 3.2 to 4.0 times
the value's time, and the exported C 8.1 times smaller (1.58 MB, 167 kB with
`gzip -9`, against 12.8 MB and 1.09 MB); the value's time is unchanged
(`benchmark/cpp_fft_enzyme/rules.md`). Checked with libEnzyme `49e1ca7a`
(native `dogfood`).
`test/test_cpp_fft.jl` compares the gradient entries of a value through every
transform with central differences, for lengths from 1 to 250, and checks
that static Enzyme calls each rule's reverse and copies none of pocketfft.

Native `@kernel` and `@traceable` calls resolving to these six AbstractFFTs
functions select the same owned rules for dense `Vector{Float32}` and
`Vector{Float64}` inputs, or their complex counterparts, with no explicit
dimensions argument. `brfft` and `irfft` also take the real output length.
The generic Enzyme adapter runs the graph's forward or reverse cut; it does
not differentiate FFTA's FFT plan. Transform lengths stay runtime values,
and the selected native FFT backend still computes the primal and adjoint.
Other array types, element types, explicit dimensions and keyword calls keep ordinary
AbstractFFTs dispatch, as do calls outside kernel/traceable lowering.
JAX keeps `jnp.fft`'s derivatives. The native comparison with ordinary
Enzyme through FFTA is reproducible with `benchmark/native_fft/run.jl`.
