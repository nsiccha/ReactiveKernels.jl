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
