# JAX compiler options

Pass `compiler_options={...}` to a generated module's `bind_gradient` to
choose JAX compiler options for that binding. The binding copies the options
and uses them for every shape and calibration candidate. Omitting the keyword
keeps JAX's defaults; create a new binding to change the options.
See [JAX plate layouts](jax-plate-layouts.md) for binding and calibration.

For CUDA loop capture, set the dictionary's `xla_gpu_enable_command_buffer`
entry to `"FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,CONDITIONAL,WHILE"`,
then pass it as `compiler_options=capture_options` to `bind_gradient`.

Choose compiler options for the target backend and compare the workload's
runtime, compilation and memory use. Capture applies to the whole compiled
program. When the caller owns the outer compilation, pass the same dictionary
to `jax.jit(step, compiler_options=capture_options)` there. JAX ignores compiler
options on nested jits. See [JAX's compiler-option documentation](https://docs.jax.dev/en/latest/201/controlling-xla.html).

## Products in a sum

On CPU, JAX's compiler can merge a product with the sum that reads it and round once, where
Julia rounds twice. With `a == b`, `sqrt(a*a - b*b)` would be `NaN` or about `1e-8` and not 0.
So where a function with a limited range, such as `sqrt`, `log`, `asin`, a fractional power or
`Int(x)`, reads such a sum, the module passes each product through its helper `_rk_rounded`, also the
products that `sum` adds. No compiler option is needed. Other sums can differ from Julia's by
that one rounding.

Three sums can differ even there, in the last digit:

- A sum over three or more entries, such as `1 - sum(p .* p)`, if JAX adds them in another
  order than Julia. It does so for many rows at a time.
- The sums inside `dot` and a matrix product.
- The pivots inside `cholesky`, whose operand is not changed.

Where such a sum can reach the end of the function's range, limit it: `sqrt(max(1 - sum(p .* p), 0))`.
