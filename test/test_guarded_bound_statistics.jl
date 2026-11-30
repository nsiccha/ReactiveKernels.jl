module GuardedBoundStatisticsTests
using ReactiveKernels, LinearAlgebra, Test
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
import Enzyme
const RK = ReactiveKernels

@kernel guarded_rows(X::Matrix{Float64}, y::Vector{Float64},
                     beta::Vector{Float64}, sigma::Float64) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        identity(normal(mi, sigma).logpdf(yi))
    end
    total::Float64 = sum(lp)
    return total
end
@kernel runtime_guarded_rows(X, y, beta, sigma) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total = sum(lp)
    return total
end

function native_rows(X, y, beta, sigma)
    mu = X * beta
    sum(i -> -0.5 * log(2pi) - 0.5 * ((y[i] - mu[i]) / sigma)^2 - log(sigma),
        eachindex(y); init = 0.0)
end
nodes(ex::Expr) = 1 + sum(nodes, ex.args; init = 0)
nodes(ex) = 1

@testset "checked identity forwarding preserves collapsed statistics" begin
    p = plan(guarded_rows)
    r = only(r for r in p.recipes if r.op isa RK._AuthoredPlateOp)
    @test !isempty(r.op.kernel.plan.checks)
    @test count(q -> q.op === identity, r.op.kernel.plan.recipes) >= 2
    @test RK._ls_squared_ports(p, r, RK._authored_plate_sum_recipe(p, r)) == (1, 2)
    sizes = Int[]
    for n in (40, 160)
        x = collect(range(-1.0, 1.0; length = n))
        X = [ones(n) x]
        y = 0.2 .+ 0.5 .* x .+ 0.1 .* sin.(1:n)
        k = prepare(guarded_rows; bound = (; X, y))
        literal = prepare(guarded_rows; bound = (; X, y), bound_statistics = false)
        @test count(op -> op isa RK._LSLocationCall, RK._kernel_ops(k)) == 1
        @test count(v -> v isa RK._LSStatistics, k.constants) == 1
        @test occursin("_ls_rss", string(code_expr(k)))
        @test !occursin("_ls_rss", string(code_expr(literal)))
        push!(sizes, nodes(code_expr(k)))
        for (beta, sigma) in (([0.3, 0.4], 0.8), ([-0.2, 0.9], 1.7))
            expected = zeros(2)
            expected_sigma = Enzyme.autodiff(Enzyme.Reverse, native_rows, Enzyme.Active,
                Enzyme.Const(X), Enzyme.Const(y), Enzyme.Duplicated(beta, expected),
                Enzyme.Active(sigma))[1][4]
            actual = zeros(2)
            result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, k, Enzyme.Active,
                Enzyme.Duplicated(beta, actual), Enzyme.Active(sigma))
            @test result[2] ≈ native_rows(X, y, beta, sigma) rtol = 1e-12
            @test actual ≈ expected rtol = 1e-10
            @test result[1][2] ≈ expected_sigma rtol = 1e-10
        end
        for sigma in (0.0, 1e-160, Inf)
            @test isequal(k([0.3, 0.4], sigma), literal([0.3, 0.4], sigma))
        end
        @test_throws MethodError k([0.3, 0.4], 1)
    end
    @test sizes[1] == sizes[2]
    empty = prepare(guarded_rows; bound = (X = zeros(0, 2), y = Float64[]))
    @test empty([0.3, 0.4], -1.0) == 0.0
end

@testset "runtime types select checked or collapsed rows" begin
    sizes = Int[]
    for n in (40, 160)
        X = [ones(n) collect(range(-1.0, 1.0; length = n))]
        y = sin.(1:n)
        k = prepare(runtime_guarded_rows; bound = (; X, y))
        @test occursin("_ls_rss", string(code_expr(k)))
        @test occursin("_AuthoredCallCheck", string(code_expr(k)))
        @test isempty(RK._level_code_findings(:all, k, (Vector{Float64}, Float64)))
        push!(sizes, nodes(code_expr(k)))
        beta, sigma = [0.2, -0.1], 0.8
        expected, actual = zeros(2), zeros(2)
        expected_sigma = Enzyme.autodiff(Enzyme.Reverse, native_rows, Enzyme.Active,
            Enzyme.Const(X), Enzyme.Const(y), Enzyme.Duplicated(beta, expected),
            Enzyme.Active(sigma))[1][4]
        result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, k, Enzyme.Active,
            Enzyme.Duplicated(beta, actual), Enzyme.Active(sigma))
        @test result[2] ≈ native_rows(X, y, beta, sigma) rtol = 1e-12
        @test actual ≈ expected rtol = 1e-10
        @test result[1][2] ≈ expected_sigma rtol = 1e-10
        @test_throws MethodError k(beta, 1)
        @test k([1, 2], sigma) ≈ native_rows(X, y, [1, 2], sigma) rtol = 1e-12
    end
    @test sizes[1] == sizes[2]
    empty = prepare(runtime_guarded_rows; bound = (X = zeros(0, 2), y = Float64[]))
    @test empty([0.3, 0.4], 1) == 0.0
end
end
