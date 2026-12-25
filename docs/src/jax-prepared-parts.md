# Data-only parts of a statement in JAX

Companion to [JAX host preparation](jax-host.md).

`prepare_data` of a [JAX module](jax.md) runs every statement that reads data
alone. Since 0.2.317 it also runs the data-only part of a statement that reads
a parameter as well:

```@example prepared_parts
using ReactiveKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma

@kernel poisson(b::Vector{Float64}, X::Matrix{Float64}, y::Vector{Float64}) = begin
    eta = X * b
    total = sum(y .* eta .- exp.(eta) .- loggamma.(y .+ 1))
    return total
end
source = jax_source(poisson; have = (:b, :X, :y), want = :total, data = (:X, :y))
occursin("total_data1 = ssp.gammaln(y + 1)", source.text)
```

`loggamma.(y .+ 1)` becomes the input `total_data1` of the functions, named
after its statement. `prepare_data` returns it with the other inputs, so
calls stay the same. An input that only such parts read is no longer among
them; `keep = (:y,)` returns it as well. The cells of a top-level plate over
data are split the same way, with one number per cell. A part that is one
number, `sum(E)` in `scale * sum(E)`, is a NumPy scalar, not an array.

A part must give floating-point numbers. These stay in the functions:

- Arithmetic, lookups and new arrays, such as `y .+ 1`, `y[group]` or `ones(n)`.
  Matrix products count as arithmetic: give a costly one a name of its own,
  `XtX = X' * X`, and it runs in `prepare_data`.
- A part of a lazy branch, such as the arms of `x > 0 ? a * log(x) : b`.
- Whole numbers, which the functions may need as sizes.
