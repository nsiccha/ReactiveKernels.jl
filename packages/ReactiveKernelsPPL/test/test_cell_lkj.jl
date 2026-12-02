module CellLKJTests
using Test, LinearAlgebra, Distributions, ReactiveKernels, ReactiveKernelsPPL
using DifferentiationInterface: AutoEnzyme
using CategoricalArrays: levels
import Enzyme

const REVERSE = AutoEnzyme(; mode=Enzyme.Reverse)
nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init=0) : 1

const DIRECT = @rkppl begin
    @plate for i in eachindex(y)
        L[i] ~ LKJCholesky(K, eta)
        y[i] ~ Normal(sum(L[i]), 1)
    end
end
const AXES = @rkppl begin
    @plate for i in axes(y, 1)
        L[i] ~ LKJCholesky(K, eta)
        y[i] ~ Normal(sum(L[i]), 1)
    end
end
const RANGE = @rkppl begin
    @plate for i in 1:N
        L[i] ~ LKJCholesky(K, eta)
        y[i] ~ Normal(sum(L[i]), 1)
    end
end
const LITERAL = @rkppl begin
    @plate for i in eachindex(y)
        L[i] ~ LKJCholesky(2, 2.0)
        y[i] ~ Normal(sum(L[i]), 1)
    end
end
const RAGGED = @rkppl begin
    @plate for i in eachindex(y)
        width = K[i]
        L[i] ~ LKJCholesky(width, eta[i])
        y[i] ~ Normal(sum(L[i]), 1)
    end
end
const UPPER = @rkppl begin
    @plate for i in eachindex(y)
        L[i] ~ LKJCholesky(K[i], eta[i], 'U')
        y[i] ~ Normal(sum(L[i]), 1)
    end
end

@rkppl correlation(K, eta) = begin
    L ~ LKJCholesky(K, eta)
    return sum(L)
end
@rkppl nested_correlation(K, eta) = begin
    inner ~ correlation(K, eta)
    return inner
end
const SUBMODEL = @rkppl begin
    @plate for i in eachindex(y)
        v[i] ~ correlation(K[i], eta[i])
        y[i] ~ Normal(v[i], 1)
    end
end
const NESTED = @rkppl begin
    @plate for i in eachindex(y)
        v[i] ~ nested_correlation(K[i], eta[i])
        y[i] ~ Normal(v[i], 1)
    end
end

function finite_gradient(f, u)
    map(eachindex(u)) do j
        plus, minus = copy(u), copy(u)
        plus[j] += 1e-5
        minus[j] -= 1e-5
        (f(plus) - f(minus)) / 2e-5
    end
end

function oracle(u, widths, etas, y; upper=false)
    prior, jacobian, likelihood = 0.0, 0.0, 0.0
    matrices = Matrix{Float64}[]
    offset = 0
    for (K, eta, yi) in zip(widths, etas, y)
        count = K * (K - 1) ÷ 2
        block = u[offset .+ (1:count)]
        L = lkj_chol_constrain(block, K)
        prior += K == 1 ? 0.0 : logpdf(LKJCholesky(K, eta), Cholesky(LowerTriangular(L)))
        jacobian += lkj_chol_logjac(block, K)
        likelihood += logpdf(Normal(sum(L), 1), yi)
        push!(matrices, upper ? permutedims(L) : L)
        offset += count
    end
    return (; prior, jacobian, likelihood, matrices, total=prior+jacobian+likelihood)
end

function check(model, inputs, widths, etas; path=(:L,), upper=false, gradient=true)
    y = [0.2 * cos(i) for i in eachindex(widths)]
    original, authored = deepcopy(inputs), deepcopy(model.ast)
    bound = model(; inputs...) | (; y)
    built = build_kernel(bound)
    expected_size = sum(K -> K * (K - 1) ÷ 2, widths; init=0)
    @test built.layout.total == expected_size
    u = [0.3sin(i) for i in 1:expected_size]
    saved = copy(u)
    expected = oracle(u, widths, etas, y; upper)
    prefix = join(string.(path), ".")
    @test coordinate_names(built.layout) ==
        [Symbol(prefix, ".", i, ".", k) for (i, K) in enumerate(widths) for k in 1:(K*(K-1)÷2)]
    draw = constrain(built.layout, u)
    factors = foldl(getproperty, path; init=draw)
    @test length(factors) == length(expected.matrices)
    @test all(isapprox(a, b) for (a, b) in zip(factors, expected.matrices))
    @test unconstrain(built.layout, draw) ≈ u
    @test logjac(built.layout, u) ≈ expected.jacobian
    for (query, target) in ((:prior, expected.prior), (:likelihood, expected.likelihood),
            (:log_jacobian, expected.jacobian), (:sampler, expected.total))
        @test Base.invokelatest(prepare_query(built, bound, query), u) ≈ target atol=1e-11
    end
    if gradient && !isempty(u)
        sampler = prepare_sampler(built, bound, u; backend=REVERSE)
        value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ expected.total atol=1e-11
        @test grad ≈ finite_gradient(v -> oracle(v, widths, etas, y).total, u) rtol=2e-6 atol=2e-7
    end
    @test u == saved
    @test inputs == original
    @test model.ast == authored
    return (; bound, built, u)
end

@testset "LKJ in eachindex, axes and range cells" begin
    for model in (DIRECT, AXES, RANGE)
        inputs = model === RANGE ? (; K=3, eta=1.3, N=2) : (; K=3, eta=1.3)
        check(model, inputs, [3,3], [1.3,1.3])
    end
    check(LITERAL, (;), [2,2], [2.0,2.0])
end

@testset "labelled LKJ stacks coexist with indexed LKJ cells" begin
    model = @rkppl begin
        @plate for k in levels(g)
            A[k] ~ LKJCholesky(K, eta)
        end
        @plate for i in eachindex(y)
            B[i] ~ LKJCholesky(K, eta)
            y[i] ~ Normal(sum(A[g[i]]) + sum(B[i]), 1)
        end
    end
    for (K, g) in ((2, ["b", "a", "b"]), (3, ["only"]))
        eta = 1.7
        y = 0.2 .* collect(eachindex(g))
        labels = levels(g)
        bound = model(; K, eta, g) | (; y)
        built = build_kernel(bound)
        @test built.layout.total == (length(labels) + length(g)) * K * (K - 1) ÷ 2
        u = 0.1 .* sin.(collect(1:built.layout.total))
        function reference(v)
            draw = constrain(built.layout, v)
            prior = sum(logpdf(LKJCholesky(K, eta),
                Cholesky(LowerTriangular(draw.A[:, :, k]))) for k in eachindex(labels))
            prior += sum(logpdf(LKJCholesky(K, eta),
                Cholesky(LowerTriangular(B))) for B in draw.B)
            likelihood = sum(logpdf(Normal(sum(draw.A[:, :, findfirst(==(g[i]), labels)]) +
                sum(draw.B[i]), 1), y[i]) for i in eachindex(g))
            return prior + likelihood + logjac(built.layout, v)
        end
        @test prepare_query(built, bound, :sampler)(u) ≈ reference(u)
        sampler = prepare_sampler(built, bound, u; backend=REVERSE)
        value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ reference(u)
        @test gradient ≈ finite_gradient(reference, u) rtol=2e-6 atol=2e-7
    end
end

@testset "runtime per-cell LKJ sizes, values, orientation and nesting" begin
    K, eta = [1,3,2], [0.3,1.0,2.1]
    for (model, path, upper) in ((RAGGED, (:L,), false), (UPPER, (:L,), true),
            (SUBMODEL, (:v,:L), false), (NESTED, (:v,:inner,:L), false))
        check(model, (; K, eta), K, eta; path, upper)
    end
    counts = Tuple{Int,Int}[]
    structures = []
    for K in ([2,3], [4,2,3,5])
        eta = fill(1.7, length(K))
        fx = check(RAGGED, (; K, eta), K, eta)
        push!(counts, (nodes(kernel_expr(fx.bound, fx.built.layout)), nodes(code_expr(fx.built.spec))))
        push!(structures, [(e.kind, e.depth) for e in recipe_inventory(fx.built.spec)
            if e.kind !== :ordinary])
    end
    # Increasing the number of cells and each triangular width changes data,
    # not the number of authored/emitted bodies (CONTRIBUTING.md).
    @test allequal(counts)
    @test !isempty(first(structures))
    @test allequal(structures)
    check(RAGGED, (; K=Int[], eta=Float64[]), Int[], Float64[]; gradient=false)
    # An empty iterator evaluates no cell, including its dimension check.
    check(DIRECT, (; K=0, eta=-1.0), Int[], Float64[]; gradient=false)
    check(DIRECT, (; K=1, eta=0.3), [1,1], [0.3,0.3]; gradient=false)
end

@testset "LKJ cell dimensions follow data and the distribution domain" begin
    for K in ([0], [-1], [1.5], [true])
        @test_throws ContractValidationError RAGGED(; K, eta=[2.0]) | (; y=[0.1])
    end
    live_size = @rkppl begin
        K ~ Normal(2, 1)
        @plate for i in eachindex(y)
            L[i] ~ LKJCholesky(K, 2.0)
            y[i] ~ Normal(sum(L[i]), 1)
        end
    end
    # Geometry is fixed when binding a continuous coordinate pack; it cannot
    # change dimension with the sampled point.
    @test_throws ContractValidationError live_size() | (; y=[0.1])
    for eta in (-1.0, 0.0, Inf, NaN)
        # Invalid density parameters take the guarded -Inf arm without
        # evaluating logbeta/loggamma outside their domains.
        bound = DIRECT(; K=2, eta) | (; y=[0.1])
        built = build_kernel(bound)
        @test Base.invokelatest(prepare_query(built, bound, :prior), [0.2]) == -Inf
    end
end

@testset "sampled LKJ concentrations retain ordinary gradients" begin
    model = @rkppl begin
        @plate for i in eachindex(y)
            eta[i] ~ Exponential(1)
            L[i] ~ LKJCholesky(K[i], eta[i])
            y[i] ~ Normal(sum(L[i]), 1)
        end
    end
    K, y = [2,3], [0.1,-0.2]
    bound = model(; K) | (; y)
    built = build_kernel(bound)
    names = string.(coordinate_names(built.layout))
    concentrations = findall(n -> startswith(n, "eta."), names)
    factors = findall(n -> startswith(n, "L."), names)
    @test length(concentrations) == 2
    @test length(factors) == 4
    u = [0.2sin(i) for i in eachindex(names)]
    function expected(v)
        logeta = v[concentrations]
        eta = exp.(logeta)
        oracle(v[factors], K, eta, y).total +
            sum(logpdf.(Exponential(1), eta)) + sum(logeta)
    end
    sampler = prepare_sampler(built, bound, u; backend=REVERSE)
    value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
    @test value ≈ expected(u) atol=1e-11
    @test grad ≈ finite_gradient(expected, u) rtol=2e-6 atol=2e-7
end
@rkppl noncentred_effects(n, K, eta) = begin
    tau[1:K] .~ Exponential.(1)
    L ~ LKJCholesky(K, eta)
    z[1:n, 1:K] .~ Normal.(0, 1)
    b = z * (tau .* L)'
    return sum(b)
end

@testset "handwritten non-centred correlated cell" begin
    model = @rkppl begin
        @plate for i in eachindex(n)
            v[i] ~ noncentred_effects(n[i], K[i], eta[i])
            y[i] ~ Normal(v[i], 1)
        end
    end
    inputs = (; n=[2,0,3], K=[2,3,2], eta=[1.2,0.7,2.1])
    y = [0.1,-0.2,0.3]
    bound = model(; inputs...) | (; y)
    built = build_kernel(bound)
    @test built.layout.total == sum(K + K*(K-1)÷2 + n*K for (n,K) in zip(inputs.n, inputs.K))
    u = [0.2sin(i) for i in 1:built.layout.total]
    function expected(v)
        draw = constrain(built.layout, v).v
        total = 0.0
        for i in eachindex(inputs.n)
            tau, L, z = draw.tau[i], draw.L[i], draw.z[i]
            total += sum(logpdf.(Exponential(1), tau)) + sum(log, tau)
            total += logpdf(LKJCholesky(inputs.K[i], inputs.eta[i]), Cholesky(LowerTriangular(L)))
            total += lkj_chol_logjac(lkj_chol_unconstrain(L, inputs.K[i]), inputs.K[i])
            total += sum(logpdf.(Normal(), z))
            total += logpdf(Normal(sum(z * (tau .* L)'), 1), y[i])
        end
        total
    end
    sampler = prepare_sampler(built, bound, u; backend=REVERSE)
    value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
    @test value ≈ expected(u) atol=1e-10
    @test grad ≈ finite_gradient(expected, u) rtol=2e-6 atol=2e-7
end
end # module
