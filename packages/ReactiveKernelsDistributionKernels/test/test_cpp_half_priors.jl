module CppHalfPriorTests

using Test, Libdl, ReactiveKernels, ReactiveKernelsCpp
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    _half_normal_logpdf_on_support, _half_cauchy_logpdf_on_support
import DifferentiationInterface as DI, Enzyme

# As in a conditioned scalar prior, the caller checks support.
@kernel half_priors(x::Float64, scale::Float64) = begin
    half_normal = x >= 0 ? _half_normal_logpdf_on_support(x, scale) : -Inf
    half_cauchy = x >= 0 ? _half_cauchy_logpdf_on_support(x, scale) : -Inf
end

@testset "Scalar half priors in portable C++" begin
    laws = (:half_normal, :half_cauchy)
    with_ad = !any(isnothing, cpp_library_tools())
    gradient = with_ad ? (:x, :scale) : ()
    source = join((cpp_source(half_priors; want, name = want, runtime = :portable, gradient)
                   for want in laws), "\n")
    Libdl.dlopen(cpp_library(source)) do handle
        @testset "$want" for want in laws
            native = prepare(half_priors; want)
            entry = Libdl.dlsym(handle, want)
            value = Ref(NaN)
            for (x, scale) in ((-1.0, -1.0), (0.0, 5.0), (0.25, 1.0), (3.0, 2.5), (1e200, 5.0))
                @test ccall(entry, Cint, (Cdouble, Cdouble, Ref{Cdouble}), x, scale, value) == 0
                @test value[] ≈ native(x, scale) rtol = 1e-13
            end
            if with_ad
                reverse = Libdl.dlsym(handle, Symbol(want, :_gradient))
                dx, ds = Ref(NaN), Ref(NaN)
                ad = DI.AutoEnzyme(; mode = Enzyme.Reverse)
                for (x, scale) in ((0.25, 1.0), (3.0, 2.5))
                    @test ccall(reverse, Cint, (Cdouble, Cdouble, Ref{Cdouble}, Ref{Cdouble}, Ref{Cdouble}),
                                x, scale, value, dx, ds) == 0
                    @test value[] ≈ native(x, scale) rtol = 1e-13
                    @test dx[] ≈ DI.derivative(t -> native(t, scale), ad, x) rtol = 1e-12
                    @test ds[] ≈ DI.derivative(t -> native(x, t), ad, scale) rtol = 1e-12
                end
            else
                @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
            end
        end
    end
end

end
