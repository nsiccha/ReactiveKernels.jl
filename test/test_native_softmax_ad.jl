module NativeSoftmaxADTests
using ReactiveKernels, LogExpFunctions, Enzyme, DifferentiationInterface, Test

@kernel weighted(x, weights) = sum(softmax(x; dims=1) .* weights)
@kernel guarded(x, active) = active ? sum(softmax(x; dims=0)) : sum(x)

@testset "ordinary reverse through dense column softmax" begin
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    for T in (Float32, Float64), (rows, cols) in ((1,1), (1,128), (3,7),
            (2,128), (3,400), (4,7), (4,128), (5,7), (10,32), (600,3), (3,0), (4,0))
        x = reshape(T.(sin.(collect(1:rows*cols))), rows, cols)
        weights = reshape(T.(cos.(collect(1:rows*cols))), rows, cols)
        saved = deepcopy((x, weights))
        k = prepare(weighted; bound=(; weights))
        ad = prepare_ad(k, backend, x; active=:x)
        for point in (x, zero(x))
            p = softmax(point; dims=1)
            expected = p .* (weights .- sum(p .* weights; dims=1))
            value, gradient = ad_value_and_gradient(ad, point)
            @test value ≈ sum(p .* weights) atol=30eps(T)
            @test gradient ≈ expected rtol=30eps(T) atol=30eps(T)
        end
        @test (x, weights) == saved
    end
    x = [0.2 0.4; -0.5 0.7]
    k = prepare(guarded; bound=(; active=false))
    ad = prepare_ad(k, backend, x; active=:x)
    value, gradient = ad_value_and_gradient(ad, x)
    @test value == sum(x)
    @test gradient == ones(size(x))
end
end
