# Backend-only acceptance probe for the FFT provider loaded by FourierTools.
# No RK functions, activity annotations, custom rules, or finite differences.
# Run in an environment containing FFTW and matching Enzyme/EnzymeCore dogfood.
using FFTW, Enzyme, Test

println("Julia ", VERSION, " commit ", Base.GIT_VERSION_INFO.commit_short)
println("Enzyme source: ", pathof(Enzyme))
println("Enzyme native build: ", Enzyme.dogfood_libenzyme())

norm_loss(x) = sum(abs2, x)
fft_loss(x) = sum(abs2, fft(x))

@testset "ordinary reverse through the FFTW provider" begin
    for x in ([0.2, -0.5, 1.2], ComplexF64[0.2+0.1im, -0.5+0.7im, 1.2-0.1im])
        # A non-FFT positive control validates the AD API and conventions.
        @test only(Enzyme.gradient(Enzyme.Reverse, norm_loss, x)) ≈ 2 .* x
        println("selected FFT plan: ", typeof(plan_fft(x)))
        # Parseval gives an independent value and gradient reference.
        @test fft_loss(x) ≈ length(x) * norm_loss(x)
        @test only(Enzyme.gradient(Enzyme.Reverse, fft_loss, x)) ≈ 2length(x) .* x
        p = plan_fft(x)
        planned_loss = y -> sum(abs2, p * y)
        @test planned_loss(x) ≈ length(x) * norm_loss(x)
        @test only(Enzyme.gradient(Enzyme.Reverse, planned_loss, x)) ≈ 2length(x) .* x
    end
end
