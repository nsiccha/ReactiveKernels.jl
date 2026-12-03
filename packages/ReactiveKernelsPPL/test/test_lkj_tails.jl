module LKJTailTests
using Test, LinearAlgebra, ReactiveKernels, ReactiveKernelsPPL
using DifferentiationInterface: AutoEnzyme
import Enzyme

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
bound_plan(binding) = binding isa StructuralPlan ? binding : bind_data(binding)
const POINTS = (0.0, 1e-8, -1e-8, 1.0, 5.0, 10.0, 15.0, 18.0,
    19.0, 19.1, 20.0, 34.4, -20.0, -34.4, 100.0, -100.0, 1000.0)

# Independent high-precision reference, without a rounded partial correlation.
logscale(x) = Float64(-log(cosh(BigFloat(x))))
function reference(x)
    ell = logscale(x)
    diagonal = exp(ell)
    value = log(0.75) - log(2pi) / 2 + 4ell - (0.3 - diagonal)^2 / 2
    gradient = -(4 + (0.3 - diagonal) * diagonal) * tanh(x)
    return value, gradient
end

const DIRECT = @rkppl begin
    C ~ LKJCholesky(2, 2)
    y ~ Normal(C[2, 2], 1)
end
const DATA_SIZED = @rkppl begin
    C ~ LKJCholesky(K, eta)
    y ~ Normal(C[2, 2], 1)
end
const DATA_UPPER = @rkppl begin
    C ~ LKJCholesky(K, eta, 'U')
    y ~ Normal(C[2, 2], 1)
end
const CELLS = @rkppl begin
    @plate for i in eachindex(y)
        C[i] ~ LKJCholesky(K[i], eta[i])
        y[i] ~ Normal(C[i][2, 2], 1)
    end
end
const PRIOR = @rkppl begin
    C ~ LKJCholesky(K, eta)
end

@testset "LKJ sampler at saturated partial correlations" begin
    for bound in (DIRECT() | (; y = 0.3),
            DATA_SIZED(; K = 2, eta = 2.0) | (; y = 0.3),
            DATA_UPPER(; K = 2, eta = 2.0) | (; y = 0.3))
        built = build_kernel(bound)
        sampler = prepare_sampler(built, bound, zeros(1); backend = BACKEND)
        prior = prepare_query(built, bound, :prior)
        jacobian = prepare_query(built, bound, :log_jacobian)
        factor = prepare_query(built, bound, (:C,))
        g = zeros(1)
        for x in POINTS
            u = [x]
            saved = copy(u)
            expected, derivative = reference(x)
            value, _ = sampler_value_and_gradient!(sampler, g, u)
            @test isfinite(value)
            @test value ≈ expected atol = 3e-12 rtol = 3e-14
            @test g[1] ≈ derivative atol = 2e-13 rtol = 2e-13
            @test Base.invokelatest(prior, u) ≈ log(0.75) + 2logscale(x)
            @test Base.invokelatest(jacobian, u) ≈ 2logscale(x) atol = 1e-15
            @test Base.invokelatest(factor, u)[2, 2] ≈ exp(logscale(x)) atol = 0
            @test u == saved
        end
    end
end

@testset "Higher-dimensional LKJ tail density" begin
    for (K, eta) in ((4, 0.7), (8, 1.0))
        bound = PRIOR(; K, eta)
        built = build_kernel(bound)
        u = [(-1.0)^p * (19 + p) for p in 1:(K * (K - 1) ÷ 2)]
        sampler = prepare_sampler(built, bound, zero(u); backend = BACKEND)
        value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
        weights = [K - i + 2eta - 1 for j in 2:K for i in 1:(j - 1)]
        normalizer = lkj_corr_cholesky_logpdf(Matrix{Float64}(I, K, K), eta)
        @test value ≈ normalizer + sum(weights .* logscale.(u)) atol = 2e-11
        @test gradient ≈ -weights .* tanh.(u) atol = 2e-13
    end
end

@testset "Host LKJ tails and mixed-dimensional row products" begin
    for K in (1, 2, 4, 8)
        u = [POINTS[mod1(p, length(POINTS))] for p in 1:(K * (K - 1) ÷ 2)]
        L = lkj_chol_constrain(u, K)
        expected = zeros(K, K)
        expected[1, 1] = 1
        p, jac = 0, 0.0
        for j in 2:K
            ell = 0.0
            for i in 1:(j - 1)
                p += 1
                expected[j, i] = tanh(u[p]) * exp(ell)
                ell += logscale(u[p])
                jac += (j - i + 1) * logscale(u[p])
            end
            expected[j, j] = exp(ell)
        end
        @test L ≈ expected atol = 1e-15
        @test lkj_chol_logjac(u, K) ≈ jac atol = 1e-14
        @test all(isfinite, L)
    end
end

@testset "LKJ plate-cell tails" begin
    bound = CELLS(; K = [2, 2], eta = [2.0, 2.0]) | (; y = [0.3, 0.3])
    built = build_kernel(bound)
    sampler = prepare_sampler(built, bound, zeros(2); backend = BACKEND)
    for u in ([20.0, -34.4], [1000.0, -1000.0])
        value, gradient = sampler_value_and_gradient!(sampler, zeros(2), u)
        @test value ≈ sum(first(reference(x)) for x in u) atol = 1e-11
        @test gradient ≈ [last(reference(x)) for x in u] atol = 2e-13
    end
end

const STACKS = @rkppl begin
    @plate for k in levels(s)
        C[k] ~ LKJCholesky(2, 2)
    end
end
@testset "LKJ stack tail priors" begin
    bound = bound_plan(STACKS(; s = [1, 2]))
    built = build_kernel(bound)
    sampler = prepare_sampler(built, bound, zeros(2); backend = BACKEND)
    u = [1000.0, -34.4]
    value, gradient = sampler_value_and_gradient!(sampler, zeros(2), u)
    @test value ≈ 2log(0.75) + 4sum(logscale, u) atol = 1e-11
    @test gradient ≈ -4tanh.(u) atol = 2e-13
    catalogue = density_factors(built, bound)
    for i in eachindex(u)
        selected = select_factors(catalogue; site = :C, entries = i)
        query = prepare_query(built, bound, selected; u0 = u)
        @test Base.invokelatest(query, u) ≈ log(0.75) + 4logscale(u[i])
    end
end

include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
include("jax_ppl_data.jl")
@testset "LKJ JAX tail density and ordinary reverse" begin
    bound = bound_plan(DATA_SIZED(; K = 2, eta = 2.0) | (; y = 0.3))
    src = jax_source(build_kernel(bound), bound)
    @test occursin("_rk_logcosh", string(src))
    if rk_jax_available()
        for x in (0.0, 19.1, -34.4, 1000.0)
            result = rk_jax_evaluate(src, "log_density", ([x], jax_raw_data(bound, src)...);
                grad = true, prepare = true)
            expected, derivative = reference(x)
            @test result.value ≈ expected atol = 3e-12 rtol = 3e-14
            @test result.grad ≈ [derivative] atol = 2e-13 rtol = 2e-13
        end
    else
        @test_skip "set RK_JAX_PYTHON for JAX parity"
    end
end

end
