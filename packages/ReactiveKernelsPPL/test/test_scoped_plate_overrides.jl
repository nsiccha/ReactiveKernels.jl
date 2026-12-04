module ScopedPlateOverrideTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, LinearAlgebra
using Enzyme, DifferentiationInterface, Random
using CategoricalArrays: levels
const AD = AutoEnzyme(; mode=Enzyme.Reverse)

@rkppl row_block(g, K) = begin
    a ~ Normal(0, 1)
    @plate for j in levels(g)
        c[j, 1:K] ~ MvNormalCholesky(zeros(K), Matrix{Float64}(I, K, K))
        d[j, 1:K] ~ MvNormalCholesky(zeros(K), Matrix{Float64}(I, K, K))
    end
    return c + d
end
@rkppl outer_block(g, K) = begin
    inner ~ row_block(g, K)
    return inner
end

const EDIT = quote
    block.z[levels(g), 1:K] .~ Normal.(0, 1)
    @plate for group in levels(g)
        scaled = 2 .* block.z[group, :]
        block.c[group, 1:K] = scaled
        block.d[group, 1:K] = block.z[group, :]
    end
end
const BASE = @rkppl begin
    block ~ row_block(g, K)
    y .~ Normal.(vec(sum(block; dims=2)), 1)
end
const DIRECT = merge(BASE, EDIT)
const NESTED = merge(@rkppl(begin
    outer ~ outer_block(g, K)
    y .~ Normal.(vec(sum(outer; dims=2)), 1)
end), quote
    outer.inner.z[levels(g), 1:K] .~ Normal.(0, 1)
    @plate for group in levels(g)
        scaled = 2 .* outer.inner.z[group, :]
        outer.inner.c[group, 1:K] = scaled
        outer.inner.d[group, 1:K] = outer.inner.z[group, :]
    end
end)
const VARIANT = merge(outer_block, quote
    inner.z[levels(g), 1:K] .~ Normal.(0, 1)
    @plate for group in levels(g)
        scaled = 2 .* inner.z[group, :]
        inner.c[group, 1:K] = scaled
        inner.d[group, 1:K] = inner.z[group, :]
    end
end)
const REUSABLE = @rkppl begin
    outer ~ VARIANT(labels, width)
    y .~ Normal.(vec(sum(outer; dims=2)), 1)
end

nodes(ex) = ex isa Expr ? 1 + sum(nodes, ex.args; init=0) : 1
function check(model, G, K)
    g = ["g" * string(j) for j in 1:G]
    y = cos.(1.0:G)
    plan = model === REUSABLE ? model(; labels=g, width=K) | (; y) :
        model(; g, K) | (; y)
    built = build_kernel(plan)
    names = coordinate_names(built.layout)
    @test built.layout.total == 1 + G*K
    @test all(n -> !occursin(r"\.(c|d)\.", string(n)), names)
    zi = findall(n -> occursin(".z.", string(n)), names)
    @test length(zi) == G*K
    u = 0.1 .* sin.(collect(1:built.layout.total))
    mu = 3vec(sum(reshape(u[zi], G, K); dims=2))
    expected = sum(logpdf.(Normal(), u)) + sum(logpdf.(Normal.(mu, 1), y))
    query = prepare_query(built, plan, :sampler)
    @test query(u) ≈ expected
    sampler = prepare_sampler(built, plan, u; backend=AD)
    gradient = similar(u)
    value, _ = sampler_value_and_gradient!(sampler, gradient, u)
    @test value ≈ expected
    expected_gradient = -u
    expected_gradient[zi] += vec(repeat(3 .* (y - mu), 1, K))
    @test gradient ≈ expected_gradient rtol=2e-14 atol=2e-14
    @test g == ["g" * string(j) for j in 1:G]
    @test y == cos.(1.0:G)
    return (nodes(kernel_expr(plan, built.layout)), nodes(code_expr(query)))
end

@testset "scoped plates replace owned rows as a complete loop" begin
    saved = deepcopy(BASE.ast)
    for model in (DIRECT, NESTED, REUSABLE)
        counts = [check(model, G, K) for (G, K) in ((2, 2), (5, 3))]
        @test counts[1] == counts[2]
        check(model, 0, 2)
    end
    @test BASE.ast == saved
end

@rkppl scalar_law(g, s) = begin
    tau[levels(s), 1:1] .~ restricted.(Normal(0, 1), 0.0, Inf)
    sg = s[indexin(levels(g), g)]
    c[levels(g), 1:1] .~ Normal.(0, tau[sg, 1])
    @plate for i in eachindex(g)
        b[i, 1:1] = c[g[i], :]
    end
    return b
end
@rkppl scalar_old(g, s) = begin
    tau[levels(s), 1:1] .~ restricted.(Normal(0, 1), 0.0, Inf)
    z[levels(g), 1:1] .~ Normal.(0, 1)
    @plate for i in eachindex(g)
        b[i, 1:1] = tau[s[i], :] .* z[g[i], :]
    end
    return b
end
const SCALAR_LAW = @rkppl begin
    sigma ~ Exponential(1)
    block ~ scalar_law(g, s)
    y .~ Normal.(vec(block), sigma)
end
const SCALAR_OLD = @rkppl begin
    sigma ~ Exponential(1)
    block ~ scalar_old(g, s)
    y .~ Normal.(vec(block), sigma)
end
const SCALAR_OVERLAY = merge(SCALAR_LAW, quote
    block.z[levels(g), 1:1] .~ Normal.(0, 1)
    block.c = block.tau[block.sg, 1] .* block.z
    @plate for i in eachindex(g)
        block.b[i, 1:1] = block.tau[s[i], :] .* block.z[g[i], :]
    end
end)

@testset "scoped observation-wise arithmetic preserves exact continuation" begin
    rng = Xoshiro(7)
    g = repeat(["a", "b", "c", "d", "e", "f"], 4)
    s = repeat(["u", "u", "u", "v", "v", "v"], 4)
    y = randn(Xoshiro(3), length(g))
    plans = map(m -> m(; g, s) | (; y), (SCALAR_OLD, SCALAR_OVERLAY))
    built = build_kernel.(plans)
    @test coordinate_names(built[1].layout) == coordinate_names(built[2].layout)
    u = zeros(built[1].layout.total)
    samplers = map((b, p) -> prepare_sampler(b, p, u; backend=AD), built, plans)
    gradients = (similar(u), similar(u))
    for _ in 1:5
        u .= 0.4 .* randn(rng, length(u))
        values = map((q, g) -> first(sampler_value_and_gradient!(q, g, u)),
            samplers, gradients)
        @test isequal(values...)
        @test isequal(gradients...)
        for preset in (:prior, :likelihood, :sampler)
            values = map((b, p) -> prepare_query(b, p, preset)(u), built, plans)
            @test isequal(values...)
        end
    end
end
end
