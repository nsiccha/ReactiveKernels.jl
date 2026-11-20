module GammaIncrementTests
using Test, ReactiveKernels, ReactiveKernelsDistributionKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma, negative_binomial
import Enzyme, SpecialFunctions
import DifferentiationInterface as DI
include(joinpath(@__DIR__, "../../../test/jax_python.jl"))

@kernel increment(a, m) = begin
    value = loggamma(m + a) - loggamma(a)
    return value
end

@kernel reverse_increment(a, m) = begin
    value = SpecialFunctions.loggamma(a) - SpecialFunctions.loggamma(a + m)
    return value
end

@kernel supported(a::Float64, m::Int) = begin
    value = a > 0 ? loggamma(a + m) - loggamma(a) : -Inf
    return value
end

@kernel mixed_literals(m) = begin
    value = loggamma(1.5f0 + m) - loggamma(1.5)
    return value
end

module Other
loggamma(x) = 3x
end

@kernel unrelated(a, m) = Other.loggamma(a + m) - Other.loggamma(a)

@kernel scalar_call(a, m) =
    SpecialFunctions.loggamma(a + m) .- SpecialFunctions.loggamma.(a)

@kernel shared_call(a, m) =
    SpecialFunctions.loggamma.(a .+ m) .- SpecialFunctions.loggamma(a)

@kernel gamma_pairs(a::Vector{Float64}, counts::Vector{Int}) = begin
    terms = plate(a, counts) do shape, n
        loggamma(shape + n) - loggamma(shape)
    end
    total::Float64 = sum(terms)
    return total
end

@kernel guarded_counts(counts::Vector{Int}, shapes::Vector{Float64}, p::Float64) = begin
    cells = plate(counts, shapes, Ref(p)) do n, a, prob
        a > 0 && 0 <= prob <= 1 ? negative_binomial(a, prob).logpdf(n) : -Inf
    end
    total::Float64 = sum(cells)
    return total
end

@testset "log-gamma differences in an authored scalar kernel" begin
    ad = DI.AutoEnzyme(; mode=Enzyme.Reverse)
    for (spec, sign) in ((increment, 1), (reverse_increment, -1))
        k = prepare(spec)
        @test occursin("_rk_gamma_increment", string(code_expr(k)))
        @test !occursin("_rk_gamma_increment", string(code_expr(prepare(spec; simplify=false))))
        for a in (1e-5, 2.5, 5e8), m in (0, 1, 4, 32)
            reference = sign * (SpecialFunctions.loggamma(big(a) + m) - SpecialFunctions.loggamma(big(a)))
            slope = sign * (SpecialFunctions.digamma(big(a) + m) - SpecialFunctions.digamma(big(a)))
            @test k(a, m) ≈ reference rtol=2e-14 atol=1e-13
            @test DI.derivative(x -> k(x, m), ad, a) ≈ slope rtol=2e-14 atol=1e-13
            @test DI.derivative(n -> k(a, n), ad, float(m)) ≈ sign * SpecialFunctions.digamma(a + m)
        end
        @test isequal(k(3.1, 0), 0.0)
        for (a, m) in ((2.0, 40), (2.0, 0.3), (2.0, -1), (big"2.5", big"1.3"), (1.3 + im, 0.5))
            @test k(a, m) == sign * (SpecialFunctions.loggamma(a + m) - SpecialFunctions.loggamma(a))
        end
        @test k(2.5f0, 4f0) isa Float32
        @test k(2.5f0, 4f0) ≈ sign * sum(log, 2.5f0:5.5f0)
        @test_throws DomainError k(-0.5, 0.2)
    end
    guarded = prepare(supported)
    @test guarded(-0.5, 1) == -Inf
    @test iszero(DI.derivative(x -> guarded(x, 1), ad, -0.5))
    mixed = prepare(mixed_literals)
    @test mixed(2f0) === loggamma(1.5f0 + 2f0) - loggamma(1.5)
    @test !occursin("_rk_gamma_increment", string(code_expr(mixed)))
    @test prepare(unrelated)(2.0, 3) == 9.0
    @test_throws MethodError prepare(scalar_call)([2.0, 3.0], [2, 4])
    shared = prepare(shared_call)
    @test !occursin("_rk_gamma_increment", string(code_expr(shared)))
    @test shared(2.0, [2, 64]) ≈ SpecialFunctions.loggamma.([4.0, 66.0])
    k32 = prepare(increment)
    @test k32(1f6, 16f0) === loggamma(1f6 + 16f0) - loggamma(1f6)
    for counts in (Int[], [0, 2, 5], [1, 32, 33, 70])
        shapes = [1.5 + i for i in eachindex(counts)]
        rows = prepare(gamma_pairs; bound = (; counts))
        @test rows(shapes) ≈ sum((sum(j -> log(a + j), 0:n-1; init=0.0)
                                  for (a, n) in zip(shapes, counts)); init=0.0)
        @test DI.gradient(rows, ad, shapes) ≈
            [sum(j -> inv(a + j), 0:n-1; init=0.0) for (a, n) in zip(shapes, counts)]
    end
end

@testset "a bound branch retains the stable shape increment" begin
    counts = [1, 0, 3, 2]
    shapes = [1e9, 2.3, 4.7, 1e8]
    p = 1 - 1e-10
    k = prepare(guarded_counts; bound = (; counts, p))
    reference = sum(zip(shapes, counts)) do (a, n)
        sum(j -> log(big(a) + j), 0:n-1; init = big"0") -
            SpecialFunctions.loggamma(big(n) + 1) + big(a) * log(big(p)) + n * log1p(-big(p))
    end
    @test k(shapes) ≈ Float64(reference) atol=3e-13 rtol=0
    ad = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    slopes = [sum(j -> inv(a + j), 0:n-1; init=0.0) + log(p) for (a, n) in zip(shapes, counts)]
    @test DI.gradient(k, ad, shapes) ≈ slopes atol=1e-13
    invalid = prepare(guarded_counts; bound = (; counts = [-2], p))
    @test invalid([-1.0]) == -Inf
    @test DI.gradient(invalid, ad, [-1.0]) == [0.0]

    source = jax_source(guarded_counts; have = (:counts, :shapes, :p), want = :total,
                        data = (:counts, :p))
    @test occursin("_logrising_product", string(source))
    if rk_jax_available()
        result = rk_jax_evaluate(source, :kernel, (shapes, counts, p); prepare = true, grad = true)
        @test result.value ≈ Float64(reference) atol=3e-13 rtol=0
        @test result.grad ≈ slopes atol=1e-13
        inactive = rk_jax_evaluate(source, :kernel, ([-1.0], [-2], p); prepare = true, grad = true)
        @test inactive.value == -Inf
        @test inactive.grad == [0.0]
    end
end
end
