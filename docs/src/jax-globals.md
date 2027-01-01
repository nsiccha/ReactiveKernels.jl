# Globals in JAX modules

A helper can read a global that is not `const`, and Julia reads its current value at every call.
`jax_source` makes such a global an input of the module (ReactiveKernelsJAX 0.1.68 and later), so
the caller passes its value:

```@example jax-globals
using ReactiveKernels, ReactiveKernelsJAX

SCALE = 2.0
scaled(x) = SCALE * x

@kernel scaled_sum(x::Vector{Float64}) = begin
    y = sum(scaled(x))
end

source = jax_source(scaled_sum; want = :y)
@assert occursin("def kernel(x: ArrayLike, *, SCALE: ArrayLike)", string(source))
print(source)
```

In Python, call `kernel(x, SCALE=2.0)`. `jax.grad` and `jax.jit` treat `SCALE` like any other
argument. Earlier versions wrote the value that the global had during the export into the module.
Export those modules again.

In a module with `data`, `prepare_data` takes the global with the data and returns it with the
prepared data. The other functions and `bind_gradient` read it there. Functions of a module that
share a computation take the same globals:

```@example jax-globals
source = jax_source(scaled_sum; want = :y, data = (:x,))
@assert occursin("def prepare_data(x: ArrayLike, SCALE: ArrayLike)", string(source))
```

An input of the kernel can have the global's name. The global is then called `SCALE_2`, and the
function's docstring says so.

## Constants

A `const` global is written into the module as its value. A global that holds a function, a type
or a module is resolved during the export, whether it is `const` or not.

`JAXEmissionError` names a global that has to be `const`:

- It holds a string, a symbol, a struct of numbers or another value that JAX cannot take as an input.
- Its value decides a type or a method, such as `N` in `Val(N)`.
- A [derivative rule](jax-runtime.md) reads it. The rule has no derivative for it, so an argument
  works too.
- It is an integer that decides the length of an array. Naming it in `static`, as for
  [other integers](jax-array-loops.md#Lengths-that-depend-on-an-input), works too.
  In a module with `data`, `prepare_data` fixes such an integer, and nothing is needed.

The number of steps of a loop can be an input, but JAX then has no reverse-mode gradient of that
loop. For a gradient, name the integer in `static` or declare it `const`.
