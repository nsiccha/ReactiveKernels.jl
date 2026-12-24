# The Fourier functions the source targets translate and an extension of the
# core defines. They are declared here so that a target names them without
# reaching into the extension (`ReactiveKernelsAbstractFFTsExt`,
# `ReactiveKernelsFourierToolsExt`), which may load after the target's own.
# `_native_rfft` and its five relatives stand with the other functions native
# lowering puts in place of a call (core.jl).

# AbstractFFTs' own transforms under names of ReactiveKernels, as the derivative
# rules' graphs call them: a call of one is never replaced by the rule.
function _plain_rfft end
function _plain_irfft end
function _plain_brfft end
function _plain_fft end
function _plain_ifft end
function _plain_bfft end

# The derivative rule of the transform `kind` (`Emission.FOURIER_KINDS`) of a
# vector of real or of complex numbers, `_fourier_rule(kind, real_input)`.
function _fourier_rule end

# The half spectrum `X` of a real signal of length `d`, its zero frequency and,
# for an even `d`, its last one times `edge`, and every other frequency times
# `interior`, in X's precision. The adjoints of `rfft` (interior halved) and of
# `brfft` (interior doubled) weigh their half spectra so, in the Fourier rules
# of the AbstractFFTs extension: those frequencies stand for two of the full
# spectrum's, their conjugate pair, where the edge ones stand for one.
function _fourier_weight(X::AbstractVector{T}, d::Integer, edge::Real, interior::Real) where {T<:Number}
    R = real(T)
    W = Vector{T}(undef, length(X))
    for (j, x) in enumerate(X)
        W[j] = x * (j == 1 || 2 * (j - 1) == d ? R(edge) : R(interior))
    end
    W
end

# The type FourierTools gives a chirp-z plan of fields of the given types.
function _czt_plan_type end

# Default scalar `isapprox` as used by FourierTools' unit-circle check.
# Its symmetric tolerance is Julia's, rather than NumPy's asymmetric default.
@_record_source function _czt_isapprox(x, y, rtol)
    x == y || (isfinite(x) && isfinite(y) &&
        abs(x - y) <= rtol * max(abs(x), abs(y)))
end
