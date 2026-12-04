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

@rkppl vector_law(g, s, K, eta) = begin
    tau[levels(s), 1:K] .~ restricted.(Normal(0, 1), 0.0, Inf)
    @plate for k in levels(s)
        L[k] ~ LKJCholesky(K, eta)
    end
    sg = s[indexin(levels(g), g)]
    @plate for j in levels(g)
        c[j, 1:K] ~ MvNormalCholesky(zeros(K), tau[sg[j], :] .* L[sg[j]])
    end
    @plate for i in eachindex(g)
        b[i, 1:K] = c[g[i], :]
    end
    return b
end
@rkppl vector_old(g, s, K, eta) = begin
    tau[levels(s), 1:K] .~ restricted.(Normal(0, 1), 0.0, Inf)
    @plate for k in levels(s)
        L[k] ~ LKJCholesky(K, eta)
    end
    z[levels(g), 1:K] .~ Normal.(0, 1)
    @plate for i in eachindex(g)
        b[i, 1:K] = (tau[s[i], :] .* L[s[i]]) * z[g[i], :]
    end
    return b
end
const VECTOR_LAW = @rkppl begin
    sigma ~ Exponential(1)
    block ~ vector_law(g, s, K, eta)
    y .~ Normal.(vec(sum(block; dims=2)), sigma)
end
const VECTOR_OLD = @rkppl begin
    sigma ~ Exponential(1)
    block ~ vector_old(g, s, K, eta)
    y .~ Normal.(vec(sum(block; dims=2)), sigma)
end
const VECTOR_OVERLAY = merge(VECTOR_LAW, quote
    block.z[levels(g), 1:K] .~ Normal.(0, 1)
    @plate for j in levels(g)
        block.c[j, 1:K] = (block.tau[block.sg[j], :] .* block.L[block.sg[j]]) * block.z[j, :]
    end
    @plate for i in eachindex(g)
        block.b[i, 1:K] = (block.tau[s[i], :] .* block.L[s[i]]) * block.z[g[i], :]
    end
end)

@testset "scoped observation-wise arithmetic preserves exact continuation" for K in (1, 2)
    rng = Xoshiro(7)
    g = repeat(["a", "b", "c", "d", "e", "f"], 4)
    s = repeat(["u", "u", "u", "v", "v", "v"], 4)
    y = randn(Xoshiro(3), length(g))
    plans = K == 1 ? map(m -> m(; g, s) | (; y), (SCALAR_OLD, SCALAR_OVERLAY)) :
        map(m -> m(; g, s, K, eta=2.0) | (; y), (VECTOR_OLD, VECTOR_OVERLAY))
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
    partitions = map((b, p) -> prepare_partition(b, p, :y; by=(; y=g), locality=:error),
        built, plans)
    partition_samplers = map((b, p) -> prepare_partition_sampler(b, p, :y, u;
        by=(; y=g), locality=:error, compact=false, backend=AD), built, plans)
    for label in unique(g)
        @test isequal(map(q -> q(u, label), partitions)...)
        values = map((q, gradient) -> first(partition_value_and_gradient!(q, gradient, u, label)),
            partition_samplers, gradients)
        @test isequal(values...)
        @test isequal(gradients...)
        footprints = map(q -> ReactiveKernels.partition_footprint(q.kernel, u, label, nothing).unconstrained,
            partitions)
        @test footprints[1] == footprints[2]
    end
end

# The same rows in a model module that binds no `levels` (this file's own
# module imports one). Each `levels(g)` here is an axis, which reads
# `DataAPI.levels` whatever the module binds, and so is the row count the
# rows' stacked definition reads (snag rkppl-level-row-4f7545aa).
module WithoutLevels
using ReactiveKernels, ReactiveKernelsPPL, Distributions, LinearAlgebra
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
const DIRECT = merge(@rkppl(begin
    block ~ row_block(g, K)
    y .~ Normal.(vec(sum(block; dims=2)), 1)
end), quote
    block.z[levels(g), 1:K] .~ Normal.(0, 1)
    @plate for group in levels(g)
        scaled = 2 .* block.z[group, :]
        block.c[group, 1:K] = scaled
        block.d[group, 1:K] = block.z[group, :]
    end
end)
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
const PLAIN = @rkppl begin
    z[levels(g), 1:K] .~ Normal.(0, 1)
    @plate for j in levels(g)
        c[j, 1:K] = 2 .* z[j, :]
    end
    y .~ Normal.(vec(sum(c; dims=2)), 1)
end
end

@testset "rows per level lower in a module that binds no `levels`" begin
    @test !isdefined(WithoutLevels, :levels)
    for model in (WithoutLevels.DIRECT, WithoutLevels.NESTED)
        check(model, 2, 2)
    end
    y = [0.1, -0.3]
    p = WithoutLevels.PLAIN(; g=["a", "b"], K=2) | (; y)
    b = build_kernel(p)
    u = [0.2, -0.1, 0.4, 0.3]
    @test b.layout.total == 4
    @test prepare_query(b, p, :sampler)(u) ≈ sum(logpdf.(Normal(), u)) +
        sum(logpdf.(Normal.(2vec(sum(reshape(u, 2, 2); dims=2)), 1), y))
end
end
