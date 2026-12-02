module CellLKJSliceTests
using Test, LinearAlgebra, Distributions, ReactiveKernels, ReactiveKernelsPPL
using DifferentiationInterface: AutoEnzyme
import Enzyme
const REVERSE = AutoEnzyme(; mode=Enzyme.Reverse)
function finite_gradient(f, u)
    map(eachindex(u)) do j
        plus, minus = copy(u), copy(u)
        plus[j] += 1e-5
        minus[j] -= 1e-5
        (f(plus) - f(minus)) / 2e-5
    end
end

@rkppl correlated_effects(n, K, eta) = begin
    tau[1:K] .~ Exponential.(1)
    L ~ LKJCholesky(K, eta)
    eachrow(b[1:n, 1:K]) .~ MvNormalCholesky(zeros(K), tau .* L)
    return sum(b)
end
@rkppl noncentred_effects(n, K, eta) = begin
    tau[1:K] .~ Exponential.(1)
    L ~ LKJCholesky(K, eta)
    z[1:n, 1:K] .~ Normal.(0, 1)
    b = z * (tau .* L)'
    return sum(b)
end

const CORRELATED = @rkppl begin
    @plate for i in eachindex(n)
        v[i] ~ correlated_effects(n[i], K[i], eta[i])
        y[i] ~ Normal(v[i], 1)
    end
end
const NONCENTRED = @rkppl begin
    @plate for i in eachindex(n)
        v[i] ~ noncentred_effects(n[i], K[i], eta[i])
        y[i] ~ Normal(v[i], 1)
    end
end

@testset "correlated cell overlay matches the handwritten non-centred plate" begin
    merged = merge(CORRELATED, quote
        v[i].z[1:n[i], 1:K[i]] .~ Normal.(0, 1)
        v[i].b = v[i].z * (v[i].tau .* v[i].L)'
    end)
    inputs = (; n=[2,0,3], K=[2,3,2], eta=[1.2,0.7,2.1])
    y = [0.1,-0.2,0.3]
    bounds = map(m -> m(; inputs...) | (; y), (merged, NONCENTRED))
    builds = map(build_kernel, bounds)
    @test coordinate_names(builds[1].layout) == coordinate_names(builds[2].layout)
    u = [0.2sin(i) for i in 1:builds[1].layout.total]
    function expected(v)
        draw = constrain(builds[2].layout, v).v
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
    values, gradients = Float64[], Vector{Float64}[]
    for (built, bound) in zip(builds, bounds)
        sampler = prepare_sampler(built, bound, u; backend=REVERSE)
        value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ expected(u) atol=1e-10
        @test grad ≈ finite_gradient(expected, u) rtol=2e-6 atol=2e-7
        push!(values, value)
        push!(gradients, copy(grad))
    end
    @test values[1] ≈ values[2] atol=1e-12
    @test gradients[1] ≈ gradients[2] atol=1e-12
end

@testset "centred correlated body uses each cell's LKJ factor" begin
    inputs = (; n=[2,0,3], K=[2,3,2], eta=[1.2,0.7,2.1])
    y = [0.1,-0.2,0.3]
    bound = CORRELATED(; inputs...) | (; y)
    built = build_kernel(bound)
    @test built.layout.total == sum(K + K*(K-1)÷2 + n*K for (n,K) in zip(inputs.n, inputs.K))
    u = [0.2sin(i) for i in 1:built.layout.total]
    draw = constrain(built.layout, u).v
    @test size.(draw.b) == [(n,K) for (n,K) in zip(inputs.n, inputs.K)]
    @test all(n -> n in coordinate_names(built.layout),
        [Symbol("v.L.", i, ".", j) for (i,K) in enumerate(inputs.K) for j in 1:K*(K-1)÷2])
    function expected(v)
        draw = constrain(built.layout, v).v
        total = 0.0
        for i in eachindex(inputs.n)
            tau, L, b = draw.tau[i], draw.L[i], draw.b[i]
            total += sum(logpdf.(Exponential(1), tau)) + sum(log, tau)
            total += logpdf(LKJCholesky(inputs.K[i], inputs.eta[i]), Cholesky(LowerTriangular(L)))
            total += lkj_chol_logjac(lkj_chol_unconstrain(L, inputs.K[i]), inputs.K[i])
            F = tau .* L
            law = MvNormal(zeros(inputs.K[i]), Symmetric(F * F'))
            total += sum(row -> logpdf(law, row), eachrow(b); init=0.0)
            total += logpdf(Normal(sum(b), 1), y[i])
        end
        total
    end
    sampler = prepare_sampler(built, bound, u; backend=REVERSE)
    value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
    @test value ≈ expected(u) atol=1e-10
    @test grad ≈ finite_gradient(expected, u) rtol=2e-6 atol=2e-7
end
end
