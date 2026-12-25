# AbstractFFTs' one-dimensional transforms in C++.
module ReactiveKernelsCppAbstractFFTsExt

using ReactiveKernels, ReactiveKernelsCpp
import AbstractFFTs

# `cpp_source` translates each transform, as authored and as native lowering
# names it, as a call of its rule, and the plain calls inside the rules' graphs
# through pocketfft (`src/cpp_fft.jl`).
for kind in ReactiveKernels.Emission.FOURIER_KINDS
    for f in (:(AbstractFFTs.$kind), :(ReactiveKernels.$(Symbol(:_native_, kind))))
        @eval ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof($f), args) =
            ReactiveKernelsCpp._cpp_fourier_call(ctx, $(QuoteNode(kind)), args)
    end
    @eval ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(ReactiveKernels.$(Symbol(:_plain_, kind))), args) =
        ReactiveKernelsCpp._cpp_fft(ctx, $(QuoteNode(kind)), args)
end

end
