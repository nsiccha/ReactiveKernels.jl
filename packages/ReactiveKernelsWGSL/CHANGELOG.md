# Changelog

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
