# AbstractFFTs' one-dimensional transforms in `jax_source` (`src/jax_fft.jl`),
# through `jnp.fft`, whose own derivatives JAX uses.
module ReactiveKernelsJAXAbstractFFTsExt

using ReactiveKernels
using ReactiveKernelsJAX: _JaxContext, _PyVal
import AbstractFFTs
import ReactiveKernelsJAX

# `jax_source` translates each transform, as authored and as native lowering
# names it, through `jnp.fft`.
for kind in ReactiveKernels.Emission.FOURIER_KINDS,
        f in (:(AbstractFFTs.$kind), :(ReactiveKernels.$(Symbol(:_native_, kind))))
    @eval ReactiveKernelsJAX._jax_function_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal}) =
        ReactiveKernelsJAX._jax_fft(ctx, $(QuoteNode(kind)), args)
end

end
