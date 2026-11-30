using ReactiveKernels, DifferentiationInterface, LinearAlgebra, Test
import Enzyme

module PlateBroadcastParityADKernels
using ReactiveKernels

@kernel varying_loss(W::Matrix{Float64}, x::Vector{Vector{Float64}},
                     d::Vector{Vector{Float64}}) = begin
    out = plate(x, d) do v, z
        p = W * v
        q = p + z
        sum(abs2, q)
    end
    loss = sum(out)
    return loss
end

@kernel shared_loss(W::Matrix{Float64}, x::Vector{Vector{Float64}}, u::Vector{Float64}) = begin
    out = plate(x) do v
        p = W * v
        q = u - p
        sum(abs2, q)
    end
    loss = sum(out)
    return loss
end

function native_varying(W, x, d)
    total = 0.0
    for i in eachindex(x, d)
        total += sum(abs2, W * x[i] + d[i])
    end
    total
end

function native_shared(W, x, u)
    total = 0.0
    for v in x
        total += sum(abs2, u - W * v)
    end
    total
end
end

@testset "ordinary reverse through tile vector arithmetic agrees with native Julia" begin
    B = PlateBroadcastParityADKernels
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    W = [0.3 -0.2 0.5; 0.1 0.4 -0.3]
    cells(n) = [[0.1i, -0.2, 0.05i] for i in 1:n]
    for (spec, native, offset) in (
        (B.varying_loss, B.native_varying, n -> [[0.25, -0.1i] for i in 1:n]),
        (B.shared_loss, B.native_shared, n -> [0.25, -0.5]),
    )
        args = (W, cells(20), offset(20))
        k = prepare(spec; exemplars = args)
        @test ReactiveKernels._runs_batched_plates(k)
        ad = prepare_ad(k, backend, args...; active = :W)
        for n in (0, 3, 20, 257)
            x, z = cells(n), offset(n)
            dW = zero(W)
            Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                           Enzyme.Duplicated(W, dW), Enzyme.Const(x), Enzyme.Const(z))
            value, gradient = ad_value_and_gradient(ad, W, x, z)
            @test value ≈ native(W, x, z) rtol = 1e-12
            @test gradient ≈ dW rtol = 1e-12
        end
    end
end
