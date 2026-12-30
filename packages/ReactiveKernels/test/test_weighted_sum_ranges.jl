module WeightedSumRangesTests
using ReactiveKernels, Test
import Enzyme, MutatingFunctions
include("prepared_structure.jl")
const RK = ReactiveKernels
const V = Vector{Float64}

@kernel square(a::Float64, b::Float64, s::Float64, y::V, x::V) = begin
    mu = a .+ b .* x
    v = plate(y, mu, s) do y, m, s
        ((y - m) / s)^2
    end
    total::Float64 = sum(v)
end
@kernel amplified(a::Float64, b::Float64, s::Float64, y::V, x::V) = begin
    mu = a .+ b .* x
    v = plate(y, mu, s) do y, m, s
        1.2676506002282294e30 * ((y - m) / s)^2
    end
    total::Float64 = sum(v)
end
@kernel cancellation(a::Float64, b::Float64, s::Float64, y::V, x::V) = begin
    mu = a .+ b .* x
    v = plate(y, mu, s) do y, m, s
        5.764607523034235e17 - 0.5 * ((y - m) / s)^2
    end
    total::Float64 = sum(v)
end

data(n) = (; y = zeros(n), x = Float64.(1:n))
around(x) = (prevfloat(x), x, nextfloat(x))

# At b = 0 the cells are identical. The b slope alone varies, by a factor
# x[i]. Form each quotient before squaring it, including in the scale slope.
function check(f, n, c, q, a, s)
    z = a / s
    expected = n * (c + q * z^2)
    da = 2q * z / s
    slopes = (n * da, sum(1:n) * da, -n * 2q * z^2 / s)
    @test f(a, 0.0, s) ≈ expected rtol = 2.0^-40
    grad, value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f), Enzyme.Active,
        Enzyme.Active(a), Enzyme.Active(0.0), Enzyme.Active(s))
    @test value ≈ expected rtol = 2.0^-40
    for (got, right) in zip(grad, slopes)
        @test got ≈ right rtol = 2.0^-40
    end
end

@testset "weighted totals, $name" for (name, spec, c, q) in (
        ("square", square, 0.0, 1.0), ("amplified", amplified, 0.0, 2.0^100),
        ("cancellation", cancellation, 2.0^59, -0.5))
    n = 256
    bound = data(n)
    f = prepare(spec; bound, type_stability = :error)
    large = prepare(spec; bound = data(4096))
    @test prepared_structure(f.ast) == prepared_structure(large.ast)
    region = only(r.op for r in f.plan.recipes if r.op isa RK._LSRegion)
    total = only(r.op for r in region.fast.recipes if r.op isa RK._LSWeightedTotal)
    guard = only(r.op for r in f.plan.recipes if r.op isa RK._LSScaleGuard)
    w = only(v for v in f.constants if v isa RK._LSWeightedStatistics)
    trial(a, s) = total(w, s, bound.y, bound.x, a, 0.0)
    # The binding and the ordinary call still use the fit. A zero at
    # the exact centre is distinguishable from an underflowed square.
    @test guard(w, 1.0, 0.5, 0.0)
    @test isfinite(trial(0.5, 1.0)) && f(0.5, 0.0, 1.0) == trial(0.5, 1.0)
    @test trial(0.0, 1.0) == n * c
    h = prepare_nonallocating(f, 0.5, 0.0, 1.0)
    for k in (f, h)
        check(k, n, c, q, 0.5, 1.0)
        if spec === cancellation
            @test !isfinite(trial(1.0, 2.0^-30))
            for a in around(1.0), s in around(2.0^-30)
                check(k, n, c, q, a, s)
            end
        else
            @test !isfinite(trial(2.0^-550, 2.0^-500))
            # The lost square, the smallest nonzero total and the
            # boundary at which the mean square is normal.
            for exponent in (-550, -541, -511), a in around(2.0^exponent),
                    s in around(2.0^(exponent + 50))
                check(k, n, c, q, a, s)
            end
            # The unscaled sum can overflow too.
            check(k, n, c, q, 2.0^510, 2.0^500)
            if spec === amplified
                # The sum and its scaled value are normal but the
                # reverse seed 2^100 / s / s overflows at 2^-462.
                for s in around(2.0^-462)
                    check(k, n, c, q, 2.0^-510, s)
                end
            end
        end
    end
    @test prepare(spec; bound = data(0))(1.0, 0.0, 0.0) == 0.0
end

@kernel with_mean(a::Float64, b::Float64, s::Float64, y::V, x::V, w::V) = begin
    scales = w .* s
    mu = a .+ b .* x
    v = plate(y, scales, mu) do y, s, m
        5.764607523034235e17 - 0.5 * ((y - m) / s)^2
    end
    total::Float64 = sum(v)
    return total, mu
end

@testset "the total beside another result" begin
    bound = (; data(256)..., w = ones(256))
    f = prepare(with_mean; bound)
    @test length(only(r.op for r in f.plan.recipes if r.op isa RK._LSRegion).fast.want) == 2
    for s in (1.0, 2.0^-30)
        total, mu = f(1.0, 0.0, s)
        @test mu == ones(256)
        @test total == 256 * (2.0^59 - 0.5 * (1.0 / s)^2)
    end
end
end
