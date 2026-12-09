# AbstractFFTs' one-dimensional transforms in `cpp_source` (`src/cpp_fft.jl`,
# through the vendored pocketfft header) and `jax_source` (`src/jax_fft.jl`,
# through `jnp.fft`).
module ReactiveKernelsAbstractFFTsExt

using ReactiveKernels
using ReactiveKernels: _JaxContext, _PyVal
import AbstractFFTs

for (f, kind) in ((AbstractFFTs.rfft, :rfft), (AbstractFFTs.irfft, :irfft), (AbstractFFTs.brfft, :brfft),
                  (AbstractFFTs.fft, :fft), (AbstractFFTs.ifft, :ifft), (AbstractFFTs.bfft, :bfft))
    @eval begin
        ReactiveKernels._cpp_external_call(ctx, ::typeof($f), args) =
            ReactiveKernels._cpp_fft(ctx, $(QuoteNode(kind)), args)
        ReactiveKernels._jax_function_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal}) =
            ReactiveKernels._jax_fft(ctx, $(QuoteNode(kind)), args)
    end
end

end
