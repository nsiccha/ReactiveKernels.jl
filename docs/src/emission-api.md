# Source target API

What the source targets (JAX, C++, JavaScript, WebGPU, FlatPPL) share, and what the
core asks of a target. It is for those who write a target; to emit code, start
with the [source guides](jax.md).

```@autodocs
Modules = [ReactiveKernels.Emission]
Order = [:module, :type, :function, :constant]
Public = true
Private = false
```

```@docs
ReactiveKernels.without_line_numbers
```
