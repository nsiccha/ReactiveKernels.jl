using Test, Enzyme

# No RK, FFT provider, activity annotations or custom rules. The imaginary
# part of exp(im*h)^k is sin(k*h), whose derivative at zero is exactly k.
@testset "Ordinary reverse of complex powers at zero phase" begin
    for k in (0.0, 1.0, 2.0, 3.0, 0.5, 4.5)
        f(h) = imag(cis(h)^k)
        derivative = only(Enzyme.gradient(Enzyme.Reverse, f, 0.0))
        println((exponent=k, value=f(0.0), ordinary_reverse=derivative, reference=k))
        @test f(0.0) == 0.0
        @test derivative ≈ k
    end
end
