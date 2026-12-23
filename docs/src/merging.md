# Merged kernels

`merge` joins two kernels by the names of their values. Use it to extend a
kernel, or to change one of its values, without copying it.

## Extend a kernel

The result has the inputs and outputs of the first kernel, and can compute the
values of both:

```@example merging
using ReactiveKernels
@kernel growth(x::Float64) = begin
    y::Float64 = exp(x)
    total::Float64 = 2y
end
@kernel margin(total::Float64) = begin
    above::Float64 = total - 3
end
prepare(merge(growth, margin); want=(:total, :above))(0.5)
```

`total` is an input of `margin` and a result of `growth`, so the merged kernel
computes it.

## Change one value

A name has one computation. To change it, compute the value in a second kernel
and name it in `replace`. Everything that reads the value then reads the new one:

```@example merging
@kernel linear(x::Float64) = begin
    y::Float64 = 1 + x
end
prepare(merge(growth, linear; replace=(:y,)))(0.5)
```

Without `replace`, `merge` throws an error that names `y`, since the merged
kernel could only use one of the two computations. If both kernels compute the
value the same way, they merge without it.

A kernel that declares its computation with `@recipe`, as another way to compute
the same value, also merges without `replace`. `compose` does the same as
`merge` for any number of kernels.
