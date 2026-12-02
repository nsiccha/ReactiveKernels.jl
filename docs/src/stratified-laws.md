# Stratified vector laws and overlays

A plate can state one multivariate draw per group. The factor may depend on
that group's stratum; `sg` below aligns each group label with its stratum.
`K` is a bound input, including for the per-stratum LKJ factors.

```@example stratified
using ReactiveKernelsPPL, LinearAlgebra
using CategoricalArrays: levels

centered = @rkppl begin
    tau[levels(s), 1:K] .~ HalfNormal.(1)
    @plate for k in levels(s)
        L[k] ~ LKJCholesky(K, 2.0)
    end
    sg = s[indexin(levels(g), g)]
    @plate for j in levels(g)
        c[j, 1:K] ~ MvNormalCholesky(zeros(K), tau[sg[j], :] .* L[sg[j]])
    end
    @plate for i in eachindex(g)
        mu[i] = dot(x[i, :], c[g[i], :])
        y[i] ~ Normal(mu[i], 1.0)
    end
end

noncentred = merge(centered, quote
    z[levels(g), 1:K] .~ Normal.(0, 1)
    @plate for j in levels(g)
        c[j, 1:K] = (tau[sg[j], :] .* L[sg[j]]) * z[j, :]
    end
end)

g, s = ["a", "b", "a", "b"], ["u", "v", "u", "v"]
x = [1.0 0.2; 1.0 -0.3; 1.0 0.5; 1.0 0.1]
bound = noncentred(; K=2, g, s, x) | (; y=[0.1, -0.2, 0.3, 0.0])
built = build_kernel(bound)
prepare_query(built, bound, :sampler)(zeros(built.layout.total))
```

`merge` replaces the complete `c` declaration, removes its former coordinates
and density, and retains the other statements. A bare `c = ...` replacement,
scoped call paths, and whole-name pins use the same declaration matching.
Sized replacements match the complete authored axes. The base model is unchanged.
The two models give the same distribution of `c` in different coordinates;
their sampler densities at corresponding points need not be equal.

The slice spelling can take a collection of matrices too:
`eachrow(c[levels(g), 1:K]) .~ MvNormalCholesky.(Ref(zeros(K)), factors)`.
A retained plate can produce `factors[j] = tau[sg[j], :] .* L[sg[j]]`.
Normal and t slice laws accept varying mean vectors, factors or covariance
matrices, and t degrees of freedom, with ordinary Julia broadcast pairing.
`Ref(F)` shares one matrix. Row assembly and factor construction retain runtime
iteration; strict likelihood partitions select the needed group and stratum
before their matrix work.
