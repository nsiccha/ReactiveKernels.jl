# Changelog

## 0.1.2

- `sum(f, z)` over a tuple, a named tuple, a pair, a string, a `zip` or an
  `enumerate` of data is right. It was computed as `f(z)`: a wrong value and a wrong gradient, without
  an error. A dot over such a value alone (`f.((w, x))`, `f.(Ref(w))`) is refused
  by name, as Julia runs over what is in it. So is a sum whose type Julia cannot
  tell from the types of its arguments, such as `sum(maximum, zip(w, x))`;
  `sum(last, zip(w, x))` is taken.

## 0.1.1

- The kernel of a gradient is also checked in WebGPU: `wgsl_source` prints it,
  and its results agree with Enzyme's 32-bit gradient.
- In a non-allocating kernel, the gradient of a matrix times a vector allocates
  nothing any more.

## 0.1.0

- `gradient_kernel(kernel; active, want)` returns a kernel's value and gradient as
  an ordinary kernel, by reverse mode, for densities without loops.
