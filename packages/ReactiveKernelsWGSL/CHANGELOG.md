# Changelog

## 0.1.15

- In paired precision, `loggamma(a + m) - loggamma(a)` keeps its digits for a
  small `m` from 11 on (before this version only from 256 on). Below 11, or 8
  in single precision, a fractional `m` close to zero still loses digits.
  Regenerate shaders that contain it. Requires ReactiveKernels 0.2.544.

## 0.1.14

- In single precision, `loggamma(a + m) - loggamma(a)` could lose digits
  below a shape of 256. At `a = 200` and `m = -0.5` it gave -2.647339
  instead of -2.647281. Regenerate shaders to use the 32-bit series
  cutoff. Paired precision keeps the 64-bit cutoff. A small `m` with an
  argument below 8 still loses digits. Requires ReactiveKernels 0.2.530.

## 0.1.13

- On Julia 1.12 and 1.13, loading SparseArrays could prevent export of a
  function that a kernel calls and that joins a `shared` array, such as
  `f(a, b) = vcat(a, b)`. The same holds for `hcat` and `[a b; c d]`.

## 0.1.12

- `wgsl_source` could report failure −9 for an item that Julia evaluates
  successfully when only one branch calls a helper that requires a `Vector`.
  The printer now translates supported calls and names the helper and argument
  types if dispatch still needs Julia's array. Regenerate affected shaders and
  recompute items previously discarded for this failure.
  Requires ReactiveKernels 0.2.515.

## 0.1.11

- `wgsl_refusals` runs the input checks of a called kernel with the step that makes the
  checked array. Requires ReactiveKernels 0.2.505.

## 0.1.10

- `wgsl_source` recognizes constants in Julia 1.14's compiled code. An integer
  addition in a loop could stop the export at `Base.add_int`. A read of a
  changing global is refused on earlier Julia versions too. Pass its value as
  an input so the shader can see changes.
- On Julia 1.13, loading SparseArrays could prevent export of a dense `vcat`,
  including a matrix passed to `logsumexp` along an axis.
- `wgsl_precision` keeps the kernel's names and the calls in an expression
  even when an inlined function has no line number. This applies to both
  ordinary precision and `pairs = true`.

## 0.1.9

- `wgsl_source` supports the new check for a shared scale in a summed `plate`.
  Both precision modes use the exponent of a 32-bit number to check the scale.
  Requires ReactiveKernels 0.2.460.

## 0.1.8

- A refusal by `wgsl_source` begins with the functions through which the kernel comes to
  what a shader cannot do. For `f(x) = besselk(2.0, x) / 2` it says "in `f`, which calls
  `besselk`". It named only a C function further inside.
- `wgsl_source` throws a `WGSLEmissionError` that names the function and the types of its
  arguments where a function has no method for an item's arrays, and says whether it has one
  for Julia's own. With a factorization among the arguments, as in the gradient of a normal
  density over the columns of a matrix, it ended in a `MethodError`. A `MethodError` that a
  matching method raises while the storage is measured stays one. Requires ReactiveKernels 0.2.450.

## 0.1.7

- `wgsl_source` accepts a summed `plate` with a power beside another part and a factor
  that all rows share, such as the sum of `((y / b)^2 - x) * c`. It was refused with "the
  number 18446744073709551615, which a 32-bit number of WGSL cannot hold". Requires
  ReactiveKernels 0.2.422.

## 0.1.6

- `wgsl_source` accepts a `plate` whose cells evaluate `evalpoly(x, c)` with
  a shared coefficient vector `c`. Both precision modes keep the loop over
  coefficients, so the same shader works for different polynomial degrees.

## 0.1.5

- `wgsl_source` accepts a function that hands on keywords of several types, such as
  `f(x; kw...) = g(x; kw...)` called as `f(x; by = 2, shift = 0.5)`. It was refused for
  a value of the type `Any` in a branch or a loop.
- With ReactiveKernels 0.2.392, shaders can use `logsumexp(U; dims = 1)`, and `mapreduce`
  and `reduce` with `dims`.

## 0.1.4

- `wgsl_source` accepts a kernel that calls a rule from `derivative_rule` or
  `scalar_derivative_rule` for its value, also in a `plate`. The shader
  computes the rule's primal, as for a kernel with the same formula.
  Requires ReactiveKernels 0.2.389.

## 0.1.3

- `wgsl_source`, `wgsl_precision` and `wgsl_refusals` use the Julia source
  a package supplies through `register_source_provider!` for positional calls
  to named helpers without an `@traceable` method. Arrays a loop fills in
  the supplied body use the same shader storage as in an `@traceable` body.

## 0.1.2

- `wgsl_source` accepts nested vectors of numbers and vectors of unit ranges
  as shared or per-item inputs. Give nested arrays in JavaScript and supply
  a vector of ranges as two arrays named `start` and `stop`.

## 0.1.1

- With SpecialFunctions 2.6.1 or later, shaders can use `loggamma`,
  `logabsgamma` and `rk_logbesselix` on `Float64` inputs, including inside a
  `plate`. The paired-precision shader for a plate of Bessel weights ran on
  NVIDIA hardware, but Chrome's software device (SwiftShader) crashed while
  compiling it. The default single-precision shader ran on SwiftShader.

## 0.1.0

- The WebGPU generator's files, which were in ReactiveKernels, are this package:
  `wgsl_source`, `wgsl_precision` and `wgsl_refusals` work once it is loaded.
  This needs ReactiveKernels 0.2.362.
