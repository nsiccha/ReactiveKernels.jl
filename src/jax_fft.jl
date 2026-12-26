# One-dimensional discrete Fourier transforms in `jax_source`, through
# `jnp.fft`. The AbstractFFTs extension sends `rfft`, `irfft`, `brfft`, `fft`,
# `ifft` and `bfft` of a vector here. NumPy's default normalization is
# AbstractFFTs': the inverses scale by `1 / n`; the `b` forms are the inverse
# transforms with `norm="forward"`, which leaves them unscaled. Both read
# only the real part of `irfft`'s zero and, for even `d`, last frequency.
#
# The checks are the native ones with FFTA, as `packages/ReactiveKernelsCpp/src/cpp_fft.jl` makes them:
# an empty vector is a DimensionMismatch, and for `irfft(X, d)` a length of
# `X` other than `d >> 1 + 1` an AssertionError (NumPy would crop or pad `X`
# instead), then `d < 1` a DimensionMismatch. JAX shapes are static, so `d`
# must be a static integer, and a transform of a padded vector (one of
# ragged data) raises `JAXEmissionError`: the padding would enter every
# frequency. A complex vector crosses no prepared-input boundary.

function _jax_fft(ctx::_JaxContext, kind::Symbol, args::Vector{_PyVal})
    kind in Emission.FOURIER_KINDS || _jax_error("no JAX Fourier transform `", kind, "`", _jax_where(ctx))
    real_output = kind in (:irfft, :brfft)
    length(args) == (real_output ? 2 : 1) || _jax_error("`", kind, "` with ", length(args),
        " operands is not translated yet; ", real_output ? "`$kind(X, d)` of a vector is" :
        "`$kind(x)` of a vector is (a `dims` argument is not translated)", _jax_where(ctx))
    x = first(args)
    x.T isa Type && x.T <: AbstractVector || _jax_error("`", kind, "` of a ", x.T,
        " is not translated yet; `", kind, "` of a vector is", _jax_where(ctx))
    E = eltype(x.T)
    R = real(E)
    R in (Float64, Float32) && (kind === :rfft ? E === R : real_output ? E === Complex{R} : true) ||
        _jax_error("`", kind, "` of a vector of ", E, " is not translated yet", _jax_where(ctx))
    _jax_padded_axes(x) == 0 || _jax_error("`", kind, "` of a padded vector (ragged data) is not ",
        "translated: its padding would enter every frequency", _jax_where(ctx))
    n = _jax_function_call(ctx, size, [x, _jax_literal(1)])
    empty = _PyVal(repr("DimensionMismatch: Array length must be strictly positive"), DimensionMismatch)
    if real_output
        d = args[2]
        d.T in (Int64, Int32) && d.static || _jax_error("the length `d` of `", kind,
            "` must be a static signed integer (JAX shapes are static)", _jax_where(ctx))
        half = _PyVal("(" * d.code * ") // 2 + 1", Int64, true)
        _jax_call(ctx, _runtime_check, [_jax_call(ctx, ==, [n, half]),
            _PyVal(repr("AssertionError: sz[d1] == d >> 1 + 1"), AssertionError)])
        _jax_call(ctx, _runtime_check, [_PyVal("(" * d.code * ") >= 1", Bool, true), empty])
        norm = kind === :brfft ? ", norm=\"forward\"" : ""
        return _jax_typed_result(Vector{R}, args, "jnp.fft.irfft(" * x.code * ", n=" * d.code * norm * ")")
    end
    _jax_call(ctx, _runtime_check, [_PyVal("(" * n.code * ") >= 1", Bool, true), empty])
    code = kind === :rfft ? "jnp.fft.rfft(" * x.code * ")" :
        kind === :fft ? "jnp.fft.fft(" * x.code * ")" :
        "jnp.fft.ifft(" * x.code * (kind === :bfft ? ", norm=\"forward\")" : ")")
    _jax_typed_result(Vector{Complex{R}}, args, code)
end

# The complex numbers the transforms produce, elementwise as Julia computes
# them: `real`, `imag`, `conj`, `abs2` (`jnp.square` would square a complex
# number) and `Complex(re, im)` / `complex(re, im)` of real numbers, built
# with `jax.lax.complex` so that an infinite part stays where it is.
_jax_complex_operand(a::_PyVal) = (E = _jax_eltype(a.T); E isa Type && E <: Complex)

const _JAX_HOST_COMPLEX = raw"""
def _rk_complex_np(re, im, dtype):
    re, im = np.broadcast_arrays(re, im)
    result = np.empty(re.shape, dtype=dtype)
    result.real = re
    result.imag = im
    return result
"""
function _jax_complex_components(ctx, f, args, T, re, im)
    if ctx.host !== nothing
        name = _jax_helper!(ctx, "_rk_complex_np", _JAX_HOST_COMPLEX)
        return _jax_result(f, args, name * "(" * re * ", " * im * ", " * _host_dtype(T) * ")")
    end
    _jax_result(f, args, "jax.lax.complex(" * re * ", " * im * ")")
end

function _jax_elementwise_call(ctx::_JaxContext, ::typeof(cis), args::Vector{_PyVal})
    length(args) == 1 && _jax_eltype(only(args).T) <: Real || return nothing
    x = only(args)
    _jax_call(ctx, complex, [_jax_call(ctx, cos, [x]), _jax_call(ctx, sin, [x])])
end
function _jax_elementwise_call(ctx::_JaxContext, ::typeof(abs2), args::Vector{_PyVal})
    length(args) == 1 && _jax_complex_operand(only(args)) || return nothing
    z = only(args).code
    _jax_result(abs2, args, "(jnp.square(jnp.real(" * z * ")) + jnp.square(jnp.imag(" * z * ")))")
end
function _jax_elementwise_call(ctx::_JaxContext, ::typeof(inv), args::Vector{_PyVal})
    length(args) == 1 && _jax_complex_operand(only(args)) || return nothing
    _jax_result(inv, args, "jnp.reciprocal(" * only(args).code * ")")
end
for (f, py) in ((real, "jnp.real"), (imag, "jnp.imag"), (conj, "jnp.conj"))
    @eval function _jax_elementwise_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal})
        length(args) == 1 || return nothing
        x = only(args)
        _jax_complex_operand(x) && return _jax_result($f, args, $py * "(" * x.code * ")")
        E = _jax_eltype(x.T)
        E isa Type && E <: Real || return nothing
        # Julia's methods for a real number: itself, zero and itself.
        $f === imag || return x
        _jax_result($f, args, "jnp.zeros_like(" * x.code * ")")
    end
end
# `Core.Typeof(Complex)` is `Type{Complex}`: `typeof(Complex)` is `UnionAll`,
# which would take every parametric type broadcast over numbers here
# (`Diagonal.(rows)`, a parametric struct) and make it complex.
for f in (Complex, complex)
    @eval function _jax_elementwise_call(ctx::_JaxContext, ::Core.Typeof($f), args::Vector{_PyVal})
        if length(args) == 1
            x = only(args)
            E = _jax_eltype(x.T)
            E <: Complex && return x
            E <: Real || return nothing
            T = _jax_return_type($f, Any[E])
            T in (ComplexF64, ComplexF32) || return nothing
            dtype = _jax_dtype(real(T))
            re = "jnp.asarray(" * x.code * ", " * dtype * ")"
            return _jax_complex_components(ctx, $f, args, T, re, "jnp.zeros_like(" * re * ")")
        end
        length(args) == 2 && all(a -> (E = _jax_eltype(a.T); E isa Type && E <: Real), args) || return nothing
        T = _jax_return_type($f, Any[_jax_eltype(a.T) for a in args])
        T in (ComplexF64, ComplexF32) || return nothing
        dtype = _jax_dtype(real(T))
        re, im = ("jnp.asarray(" * a.code * ", " * dtype * ")" for a in args)
        _jax_complex_components(ctx, $f, args, T, re, im)
    end
end
