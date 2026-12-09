# Laws passed to functions

This guide continues [Probabilistic graphs](rkppl.md): a distribution passed
to a function in a definition.

A distribution constructor written as a value in a definition or a plate cell,
such as `LogNormal(mu, sigma)` in `pmf = day_masses(LogNormal(mu, sigma), 15)`
or `d = LogNormal(mu, sigma)`, is RK's own law at those parameters, the law
`x ~ LogNormal(mu, sigma)` scores with, and never a Distributions.jl struct
(RKPPL 0.1.392). The function
receives a law value ([Laws as values](distribution-api.md#Laws-as-values)).
It reads the law through its endpoints, such as `d.cdf(x)`, and its parameters
by name, such as `d.location` and `d.scale`. A method can select the law by
its type, `KernelObjectValue{typeof(lognormal)}`. The function needs source
the emitters can read, such as a `@traceable` definition. `jax_source` then
translates the model, including a keyword call of the function, and
`cpp_source` translates its positional call.

```@example lawvalues
using ReactiveKernels, ReactiveKernelsPPL
using Distributions: LogNormal, cdf

@traceable function day_masses(d, D::Int)
    p = fill(0.0, D)
    for k in 1:D
        p[k] = d.cdf(k + 0.5) - d.cdf(k - 0.5)
    end
    p
end

delays = @rkppl begin
    mu ~ Normal(1.5, 0.5)
    sigma ~ LogNormal(-0.9, 0.3)
    pmf = day_masses(LogNormal(mu, sigma), 15)
    y .~ Normal.(pmf, 0.01)
end
bound = delays() | (; y = fill(0.05, 15))
built = build_kernel(bound)
u = [0.2, -0.1]
pmf = prepare_query(built, bound, (:pmf,))(u)
(; mu, sigma) = constrain(built.layout, u)
law = LogNormal(mu, sigma)
@assert pmf ≈ [cdf(law, k + 0.5) - cdf(law, k - 0.5) for k in 1:15]
jax, cpp = jax_source(built, bound), cpp_source(built, bound)
pmf[1:3]
```

The constructor's parameters follow the law under `~`: `Gamma(k, θ)` is RK's
gamma law by its shape and scale, and `Weibull(k, λ)` its Weibull law by
shape and scale. With Distributions loaded, a Distributions function of a
law that is one of the law's endpoints, `logpdf`, `cdf`, `ccdf`, `logcdf`,
`logccdf` or `quantile`, calls that endpoint: `logpdf(LogNormal(mu, s), x)`
in a definition is `lognormal(mu, s).logpdf(x)`, as `~` scores it, and
`logpdf(d, x)` of a definition `d = LogNormal(mu, s)` is `d.logpdf(x)`.
A definition holding a law can be sampled from: `w ~ d` scores `d.logpdf(w)`.
Another Distributions function, such as `mean` or `truncated`, has no method
for an RK law. A lambda or generator is left as written, since its locals may
shadow a law's name.
