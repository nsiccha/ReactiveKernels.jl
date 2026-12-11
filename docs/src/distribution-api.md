# Distribution kernels

`ReactiveKernelsDistributionKernels` exports the `DistributionKernelSources` module.
Its kernel objects expose named endpoints such as `logpdf`, `logcdf` and
`quantile`; the available endpoints depend on the distribution. These are
ReactiveKernels graphs, with explicit ports for observations and parameters.

## Kernel objects

Import the required object and call an endpoint inside an authored graph.
The prepared result below is checked against Distributions at the same inputs.

```@example distribution_reference
using ReactiveKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
using Distributions: Normal, logpdf

@kernel normal_density(x, location, scale) = begin
    density = normal(; location, scale).logpdf(x)
    return density
end
run_density = prepare(normal_density)
value = run_density(0.5, 0.0, 2.0)
reference = logpdf(Normal(0.0, 2.0), 0.5)
@assert value ≈ reference
(; value, reference)
```

The endpoint is part of the enclosing graph, so preparation can select its
inputs and outputs using the same boundary rules as an authored expression.
The [graph guide](graphs.md) explains that selection. The
[conditional-latent example](https://nsiccha.github.io/ReactiveKernelsPPL.jl/dev/discrete-latents) uses a hidden Markov density
and its corresponding latent query.

A `@traceable` method calls an endpoint in the same way (RK 0.1.483). The call
is evaluated where it is written, each time the method reaches it, and the
method's recorded source carries the same math to `cpp_source`, `jax_source`
and `js_source`. The law is the one the module binds when the method is
defined, and each argument value must have its port's declared type.

```@example distribution_reference
using ReactiveKernelsDistributionKernels.DistributionKernelSources: lognormal
using Distributions: LogNormal

@traceable lognormal_density(x, location, scale) =
    lognormal(location, scale).logpdf(x)
@kernel helper_density(x::Float64, location::Float64, scale::Float64) = begin
    density = lognormal_density(x, location, scale)
    return density
end
helper = prepare(helper_density)(1.2, 0.1, 0.4)
method = lognormal_density(1.2, 0.1, 0.4)
reference = logpdf(LogNormal(0.1, 0.4), 1.2)
@assert helper == method ≈ reference
(; helper, method, reference)
```

## Law parameters

Each law's docstring, listed under "Law reference" below, opens with its call
signature, such as `gamma(shape, rate)`. A positional construction
binds the parameters in that order. A named construction binds any port the
law lists under "Named bindings", which selects another parameterization: here
the gamma law by its scale. Outside a kernel, a prepared endpoint takes the
parameters first and then the endpoint's own argument.

```@example distribution_reference
using ReactiveKernelsDistributionKernels.DistributionKernelSources: gamma
using Distributions: Gamma

@kernel gamma_by_rate(x, shape, rate) = gamma(shape, rate).logpdf(x)
@kernel gamma_by_scale(x, shape, θ) = gamma(; shape, scale = θ).logpdf(x)
by_rate = prepare(gamma_by_rate)(1.2, 2.5, 1.5)
by_scale = prepare(gamma_by_scale)(1.2, 2.5, 1 / 1.5)
outside = prepare(gamma.logpdf)(2.5, 1.5, 1.2)
reference = logpdf(Gamma(2.5, 1 / 1.5), 1.2)
@assert by_rate ≈ by_scale ≈ outside ≈ reference
(; by_rate, by_scale, outside, reference)
```

## Laws as values

A law called with values outside a kernel body, such as `lognormal(0.1, 0.4)`,
`normal(0.0, 2.0)` or `gamma(; shape = 2.5, scale = 1.5)`, is a
[`KernelObjectValue`](@ref) (RK 0.1.610): the record of the parameters it was
called with, under the names of its call signature or named binding, whose
type is the law's. A function takes it like any value.
`d.location` reads a parameter; `d.cdf(x)` runs the endpoint at the value's
parameters; and the type `KernelObjectValue{typeof(lognormal)}` selects a
method, so one function can have a method per law. A kernel recipe can
construct the value and pass it to a `@traceable` method. `cpp_source` and
`jax_source` translate the value as the record of its parameters, and an
endpoint call as a call of that endpoint's kernel. In `@rkppl`, a distribution
constructor written as a value, such as `f(LogNormal(mu, sigma), 15)` or `d =
LogNormal(mu, sigma)`, becomes this value.

```@example distribution_reference
using ReactiveKernels: KernelObjectValue
using Distributions: cdf

@traceable day_mass(d, k) = d.cdf(k + 0.5) - d.cdf(k - 0.5)
@traceable log_median(d::KernelObjectValue{typeof(lognormal)}) = d.location
@kernel delay_day(location::Float64, scale::Float64, k::Int) = begin
    d = lognormal(location, scale)
    mass = day_mass(d, k)
    return mass
end
in_kernel = prepare(delay_day)(0.1, 0.4, 2)
value = day_mass(lognormal(0.1, 0.4), 2)
reference = cdf(LogNormal(0.1, 0.4), 2.5) - cdf(LogNormal(0.1, 0.4), 1.5)
@assert in_kernel ≈ value ≈ reference
@assert log_median(lognormal(0.1, 0.4)) == 0.1
(; in_kernel, value, reference)
```

In the REPL, `?DistributionKernelSources.gamma` or
`@doc DistributionKernelSources.gamma` shows the docstring.
`Base.Docs.doc(gamma)` takes the value instead of the name, so it describes
the object's internal type.

## Exported bindings

The table is generated from the module loaded by this build. Source recipes
are Julia source strings used by the package's development examples; prefer
kernel objects and named density functions in application code. Links lead
to a definition when located, or to the module's source directory, at the
revision used for this build.

```@eval
Main.Tutorials.export_index(Main.ReactiveKernelsDistributionKernels.DistributionKernelSources)
```

## Law reference

```@autodocs
Modules = [ReactiveKernelsDistributionKernels.DistributionKernelSources]
Order = [:constant]
Public = true
Private = false
```

## State-path draws

```@autodocs
Modules = [ReactiveKernelsDistributionKernels.DistributionKernelSources]
Order = [:function]
Public = true
Private = false
```
