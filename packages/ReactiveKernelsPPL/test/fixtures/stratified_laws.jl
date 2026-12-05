module StratifiedLawFixture
using ReactiveKernels, ReactiveKernelsPPL, Distributions, LinearAlgebra
using CategoricalArrays: levels

const LAW = @rkppl begin
    a ~ Normal(0, 1)
    sigma ~ Exponential(1)
    tau[levels(s), 1:K] .~ restricted.(Normal(0, 1), 0.0, Inf)
    @plate for k in levels(s)
        L[k] ~ LKJCholesky(K, 2.0)
    end
    sg = s[indexin(levels(g), g)]
    @plate for j in levels(g)
        c[j, 1:K] ~ MvNormalCholesky(zeros(K), tau[sg[j], :] .* L[sg[j]])
    end
    @plate for i in eachindex(g)
        mu[i] = a + dot(x[i, :], c[g[i], :])
        y[i] ~ Normal(mu[i], sigma)
    end
end

const OVERLAY = Base.merge(LAW, quote
    z[levels(g), 1:K] .~ Normal.(0, 1)
    @plate for j in levels(g)
        c[j, 1:K] = (tau[sg[j], :] .* L[sg[j]]) * z[j, :]
    end
end)

const SLICE = Base.merge(LAW, quote
    @plate for j in levels(g)
        factors[j] = tau[sg[j], :] .* L[sg[j]]
    end
    eachrow(c[levels(g), 1:K]) .~ MvNormalCholesky.(Ref(zeros(K)), factors)
end)

const PER_OBSERVATION = Base.merge(LAW, quote
    z[levels(g), 1:K] .~ Normal.(0, 1)
    c = z
    @plate for i in eachindex(g)
        mu[i] = a + dot(x[i, :], (tau[s[i], :] .* L[s[i]]) * z[g[i], :])
    end
end)

@rkppl row_block(g, K) = begin
    b ~ Normal(0, 1)
    @plate for j in levels(g)
        c[j, 1:K] ~ MvNormalCholesky(zeros(K), Matrix{Float64}(I, K, K))
    end
    return c
end

const SCOPED = Base.merge(@rkppl(begin
    block ~ row_block(g, K)
end), quote
    block.z[levels(g), 1:K] .~ Normal.(0, 1)
    block.c = 2 .* block.z
end)

function data(K, G; S=2)
    g = repeat(["g" * lpad(string(j), 4, '0') for j in 1:G]; inner=2)
    s = repeat(["s" * string(mod1(j, S)) for j in 1:G]; inner=2)
    (; K, g, s, x=reshape(sin.(1.0:2G*K), 2G, K), y=cos.(1.0:2G))
end

function build(model, K, G; kwargs...)
    d = data(K, G; kwargs...)
    plan = model(; d...) | (; y=d.y)
    built = build_kernel(plan)
    u = 0.1 .* sin.(collect(1:built.layout.total))
    (; data=d, plan, built, u)
end

function oracle(fx, u; noncentred=false, student=false)
    d, b = fx.data, fx.built
    nt = constrain(b.layout, u)
    gl, sl = sort(unique(d.g)), sort(unique(d.s))
    gs = [findfirst(==(d.s[findfirst(==(g), d.g)]), sl) for g in gl]
    factors = [Diagonal(nt.tau[s, :]) * nt.L[:, :, s] for s in gs]
    c = noncentred ? reduce(vcat, [permutedims(f * nt.z[j, :])
        for (j, f) in enumerate(factors)]) : nt.c
    prior = logpdf(Normal(), nt.a) + logpdf(Exponential(), nt.sigma) +
        # `restricted` keeps the Normal density on its positive support;
        # it does not add a truncation normalizer.
        sum(logpdf.(Normal(), nt.tau)) +
        sum(logpdf(LKJCholesky(d.K, 2.0), Cholesky(LowerTriangular(nt.L[:, :, s])))
            for s in eachindex(sl))
    rowlaw(f) = student ? MvTDist(5.0, zeros(d.K), f * f') : MvNormal(zeros(d.K), f * f')
    prior += noncentred ? sum(logpdf.(Normal(), nt.z)) :
        sum(logpdf(rowlaw(f), c[j, :]) for (j, f) in enumerate(factors))
    likelihood = [logpdf(Normal(nt.a + dot(d.x[i, :], c[findfirst(==(d.g[i]), gl), :]),
        nt.sigma), d.y[i]) for i in eachindex(d.g)]
    (; total=prior + sum(likelihood) + logjac(b.layout, u), likelihood, c)
end

function finite_gradient(f, u)
    h = cbrt(eps(Float64))
    map(eachindex(u)) do i
        up, dn = copy(u), copy(u)
        up[i] += h
        dn[i] -= h
        (f(up) - f(dn)) / (2h)
    end
end
end
