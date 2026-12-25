# Changelog

## Unreleased

- The kernel of a gradient takes exactly the input types its gradient was written
  for, and throws for others. Before, a call with other element types ran a
  gradient written for different ones. An input declared for several types, such as
  `AbstractVector{Float64}`, is taken as `Vector{Float64}` unless `types` says
  otherwise.

## 0.1.1

- The kernel of a gradient is also checked in WebGPU: `wgsl_source` prints it,
  and its results agree with Enzyme's 32-bit gradient.
- In a non-allocating kernel, the gradient of a matrix times a vector allocates
  nothing any more.

## 0.1.0

- `gradient_kernel(kernel; active, want)` returns a kernel's value and gradient as
  an ordinary kernel, by reverse mode, for densities without loops.
