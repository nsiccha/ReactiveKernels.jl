# Complex numbers in emitted C++, with Julia's semantics, in both runtimes.
#
# `ComplexF64` and `ComplexF32` are `std::complex<double>` and
# `std::complex<float>`, scalars and vector elements alike; the source then
# includes `<complex>` (feature `:complex`). Arithmetic is Julia's formulas,
# written out (`rk_cpp::complex_*`): `+`, `-`, `*`, division by a real number,
# `==` and `!=`, with a real operand promoted as Julia promotes it. C++'s own
# complex product falls back to a library call (`__muldc3`) to recover
# infinities that Julia's formula leaves NaN, so it is not used.
# `real`, `imag`, `conj`, `abs2`, `abs` (Julia's `hypot`), `Complex`,
# `complex`, `ComplexF64(...)`, `cis`, real powers, `inv`, `zero` and `one` are translated. Division by
# a complex number, complex elementary functions and comparisons raise
# `CppEmissionError`, as do other complex element types (`Complex{Int}`,
# `im`'s `Complex{Bool}`). The portable record ABI represents supported complex
# scalars and vectors by separate real and imaginary fields.

const _CPP_COMPLEX_TYPES = (ComplexF64, ComplexF32)
_cpp_is_complex(T) = T isa Type && T <: Complex
_cpp_complex_value(a) = a isa _CppValue && _cpp_is_complex(a.T)

function _cpp_complex_type!(ctx, T)
    T in _CPP_COMPLEX_TYPES || _cpp_error(ctx, "complex numbers of type ", T,
        " are not translated yet; ComplexF64 and ComplexF32 are")
    push!(ctx.features, :complex)
    T
end

function _cpp_complex_literal(ctx, x::Complex)
    T = _cpp_complex_type!(ctx, typeof(x))
    parts = (_cpp_literal(ctx, real(x)), _cpp_literal(ctx, imag(x)))
    _CppValue(_cpp_type(T) * "(" * parts[1].code * ", " * parts[2].code * ")", T, false, x)
end

# Operand `a` as type `T`: a complex number of `T`'s precision, or a real
# number converted to `T`'s component type.
function _cpp_complex_operand(ctx, a::_CppValue, T)
    a.T === T && return a.code
    _cpp_is_complex(a.T) && return _cpp_type(T) * "(" * a.code * ")"
    a.T in _CPP_SCALAR_TYPES || _cpp_error(ctx, "a ", a.T, " operand of complex arithmetic is not translated yet")
    "static_cast<" * _cpp_type(real(T)) * ">(" * a.code * ")"
end

const _CPP_COMPLEX_REFUSED = (exp, log, log1p, expm1, sqrt, sin, cos, tan, tanh, floor, ceil, trunc,
    isfinite, isnan, isinf, ^, min, max, <, <=, >, >=, inv, &, |, xor)

function _cpp_complex_call(ctx, f, args)
    if f === cis && length(args) == 1 && only(args) isa _CppValue && only(args).T <: Real
        x = only(args)
        return _cpp_complex_construct(ctx, Complex,
            [_cpp_call(ctx, cos, [x]), _cpp_call(ctx, sin, [x])])
    end
    (f === Complex || f === complex || (f isa Type && f <: Complex)) &&
        return _cpp_complex_construct(ctx, f, args)
    if f in (zero, one) && length(args) == 1 &&
            (_cpp_is_complex(only(args)) || _cpp_complex_value(only(args)))
        a = only(args)
        T = _cpp_complex_type!(ctx, a isa Type ? a : a.T)
        return _cpp_complex_literal(ctx, f(T))
    end
    if f in (real, imag, conj) && length(args) == 1 && only(args) isa _CppValue &&
            only(args).T in _CPP_SCALAR_TYPES
        # Julia's methods for a real number: itself, zero and itself.
        a = only(args)
        return f === imag ? _cpp_literal(ctx, zero(a.T)) : a
    end
    any(_cpp_complex_value, args) || return nothing
    all(a -> a isa _CppValue && a.T <: Number, args) || return nothing
    values = _CppValue[a for a in args]
    if f in (+, -, *, /, ==, !=)
        return _cpp_complex_arithmetic(ctx, f, values)
    elseif f === (^) && length(values) == 2 && _cpp_is_complex(values[1].T) && values[2].T <: Real
        z, p = values
        T = _cpp_complex_type!(ctx, Base.promote_op(^, z.T, p.T))
        operand = _cpp_complex_operand(ctx, z, T)
        p.T === Bool && return _CppValue("(" * p.code * " ? " * operand * " : " * _cpp_type(T) * "(1, 0))", T)
        operation = p.T <: Integer ? "complex_power_integer" : "complex_power"
        exponent = p.T <: Integer ? p.code : "static_cast<" * _cpp_type(real(T)) * ">(" * p.code * ")"
        return _CppValue("rk_cpp::" * operation * "(" * operand * ", " * exponent * ")", T)
    elseif f === inv && length(values) == 1
        z = only(values)
        T = _cpp_complex_type!(ctx, z.T)
        return _CppValue("rk_cpp::complex_inverse(" * z.code * ")", T)
    elseif f in (real, imag, conj, abs2, abs, float) && length(values) == 1
        z = only(values)
        T = _cpp_complex_type!(ctx, z.T)
        R = real(T)
        f === real && return _CppValue("std::real(" * z.code * ")", R)
        f === imag && return _CppValue("std::imag(" * z.code * ")", R)
        f === conj && return _CppValue("rk_cpp::complex_conj(" * z.code * ")", T)
        f === abs2 && return _CppValue("rk_cpp::complex_abs2(" * z.code * ")", R)
        f === abs && return _CppValue("rk_cpp::complex_abs(" * z.code * ")", R)
        return z
    elseif f in _CPP_COMPLEX_REFUSED
        _cpp_error(ctx, "`", f, "` of a complex number is not translated yet")
    end
    nothing
end

# Julia promotes a real operand to the complex type of the result, whose
# precision is the operands' promoted one (`ComplexF32 * 2.0` is `ComplexF64`).
function _cpp_complex_arithmetic(ctx, f, values)
    T = _cpp_complex_type!(ctx, promote_type((v.T for v in values)...))
    if f === (/)
        length(values) == 2 && !_cpp_is_complex(values[2].T) || _cpp_error(ctx,
            "division by a complex number is not translated yet; division by a real number is")
        z = _cpp_complex_operand(ctx, values[1], T)
        x = "static_cast<" * _cpp_type(real(T)) * ">(" * values[2].code * ")"
        return _CppValue("rk_cpp::complex_divide_real(" * z * ", " * x * ")", T)
    end
    # A Bool keeps Julia's `false * z` and `false + z` (`_cpp_bool_arithmetic`).
    operands = [f in (+, *) && v.T === Bool ? v.code : _cpp_complex_operand(ctx, v, T) for v in values]
    if f in (==, !=)
        length(operands) == 2 || _cpp_error(ctx, "`", f, "` takes two operands")
        code = "(" * operands[1] * " " * string(nameof(f)) * " " * operands[2] * ")"
        return _CppValue(code, Bool)
    end
    if length(operands) == 1
        # Julia's one-operand `+` and `*` return the number unchanged.
        f in (+, *) && return only(values)
        f === (-) || _cpp_error(ctx, "unary `", f, "` of a complex number is not translated yet")
        return _CppValue("rk_cpp::complex_negate(" * only(operands) * ")", T)
    end
    operation = f === (+) ? "complex_add" : f === (-) ? "complex_subtract" : "complex_multiply"
    f === (-) && length(operands) != 2 && _cpp_error(ctx, "`-` takes one or two operands")
    code = first(operands)
    for operand in operands[2:end]
        code = "rk_cpp::$operation(" * code * ", " * operand * ")"
    end
    _CppValue(code, T)
end

# `Complex(re, im)`, `complex(re, im)`, `ComplexF64(x)` and `complex(z)`.
function _cpp_complex_construct(ctx, f, args)
    all(a -> a isa _CppValue && a.T <: Number, args) && length(args) in (1, 2) || _cpp_error(ctx,
        "`", f, "` of ", Any[a isa _CppValue ? a.T : a for a in args],
        " is not translated yet; one or two numbers are")
    values = _CppValue[a for a in args]
    T = Base.promote_op(f, (v.T for v in values)...)
    _cpp_complex_type!(ctx, T)
    R = real(T)
    if length(values) == 1
        v = only(values)
        v.T === T && return v
        _cpp_is_complex(v.T) && return _CppValue(_cpp_complex_operand(ctx, v, T), T)
        return _CppValue(_cpp_type(T) * "(static_cast<" * _cpp_type(R) * ">(" * v.code * "), " *
                         _cpp_type(R) * "(0))", T)
    end
    any(v -> _cpp_is_complex(v.T), values) && _cpp_error(ctx,
        "`", f, "` of complex parts is not translated yet")
    parts = ["static_cast<" * _cpp_type(R) * ">(" * v.code * ")" for v in values]
    _CppValue(_cpp_type(T) * "(" * join(parts, ", ") * ")", T)
end

# Julia's formulas (base/complex.jl), written out so that C++ calls no library
# routine for a product and Enzyme sees plain floating-point arithmetic.
_cpp_complex_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_COMPLEX_HPP
#define REACTIVEKERNELS_CPP_COMPLEX_HPP
#include <complex>
namespace rk_cpp {
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_add(std::complex<T> z, std::complex<T> w) {
  return std::complex<T>(z.real() + w.real(), z.imag() + w.imag());
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_subtract(std::complex<T> z, std::complex<T> w) {
  return std::complex<T>(z.real() - w.real(), z.imag() - w.imag());
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_add(std::complex<T> z, T x) {
  return std::complex<T>(z.real() + x, z.imag());
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_add(T x, std::complex<T> z) {
  return std::complex<T>(x + z.real(), z.imag());
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_subtract(std::complex<T> z, T x) {
  return std::complex<T>(z.real() - x, z.imag());
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_subtract(T x, std::complex<T> z) {
  return std::complex<T>(x - z.real(), -z.imag());
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_negate(std::complex<T> z) {
  return std::complex<T>(-z.real(), -z.imag());
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_multiply(std::complex<T> z, std::complex<T> w) {
  return std::complex<T>(z.real() * w.real() - z.imag() * w.imag(),
                         z.real() * w.imag() + z.imag() * w.real());
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_multiply(std::complex<T> z, T x) {
  return std::complex<T>(x * z.real(), x * z.imag());
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_multiply(T x, std::complex<T> z) {
  return std::complex<T>(x * z.real(), x * z.imag());
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_multiply(bool b, std::complex<T> z) {
  return std::complex<T>(bool_multiply<T>(b, z.real()), bool_multiply<T>(b, z.imag()));
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_multiply(std::complex<T> z, bool b) {
  return complex_multiply(b, z);
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_add(bool b, std::complex<T> z) {
  return std::complex<T>(bool_add<T>(b, z.real()), z.imag());
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_add(std::complex<T> z, bool b) {
  return complex_add(b, z);
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_divide_real(std::complex<T> z, T x) {
  return std::complex<T>(z.real() / x, z.imag() / x);
}
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_conj(std::complex<T> z) {
  return std::complex<T>(z.real(), -z.imag());
}
template<class T> RK_CPP_ALWAYS_INLINE T complex_abs2(std::complex<T> z) {
  return z.real() * z.real() + z.imag() * z.imag();
}
template<class T> RK_CPP_ALWAYS_INLINE T complex_abs(std::complex<T> z) {
  return std::hypot(z.real(), z.imag());
}
// Julia's scaled inversion, including signed zeros for infinite inputs.
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_inverse(std::complex<T> z) {
  double c = z.real(), d = z.imag();
  if (std::isinf(c) || std::isinf(d))
    return std::complex<T>(std::copysign(T(0), c), -std::copysign(T(0), d));
  if constexpr (sizeof(T) < sizeof(double)) {
    const double mag = 1.0 / std::fma(c, c, d*d);
    return std::complex<T>(c*mag, -d*mag);
  }
  const double ac = std::abs(c), ad = std::abs(d), largest = std::max(ac, ad);
  const double smallest = std::min(ac, ad);
  if (std::sqrt(std::numeric_limits<double>::min()/2) <= largest &&
      largest <= std::sqrt(std::numeric_limits<double>::max()/2)) {
    const double norm = std::fma(largest, largest, smallest*smallest);
    return std::complex<T>(c/norm, -d/norm);
  }
  double scale = 1;
  const double eps = std::numeric_limits<double>::epsilon(), big = 2/(eps*eps);
  if (largest >= std::numeric_limits<double>::max()/2) {
    c *= 0.5; d *= 0.5; scale = 0.5;
  } else if (largest <= 2*std::numeric_limits<double>::min()/eps) {
    c *= big; d *= big; scale = big;
  }
  if (ad <= ac) {
    const double r = d/c, norm = std::fma(d, r, c);
    return std::complex<T>(scale/norm, -r/norm*scale);
  }
  const double r = c/d, norm = std::fma(c, r, d);
  return std::complex<T>(r/norm*scale, -scale/norm);
}
template<class T, class I> RK_CPP_ALWAYS_INLINE std::complex<T> complex_power_integer(std::complex<T> z, I p) {
  using U = typename std::make_unsigned<I>::type;
  const bool negative = std::is_signed<I>::value && p < 0;
  U n = negative ? U(0) - static_cast<U>(p) : static_cast<U>(p);
  if (negative) z = complex_inverse(z);
  std::complex<T> result(T(1), T(0));
  bool initialized = false;
  while (n) {
    if (n & U(1)) { result = initialized ? complex_multiply(result, z) : z; initialized = true; }
    n >>= 1;
    if (n) z = complex_multiply(z, z);
  }
  return result;
}
// Principal real power. Keep both components in the polar expression on
// the real axis too: its imaginary component varies with the input phase.
template<class T> RK_CPP_ALWAYS_INLINE std::complex<T> complex_power(std::complex<T> z, T p) {
  if (z.real() == T(0) && z.imag() == T(0)) {
    if (p == T(0)) return std::complex<T>(T(1), std::copysign(T(0), p) * std::copysign(T(1), z.imag()));
    if (p > T(0)) return z;
    return std::complex<T>(std::numeric_limits<T>::quiet_NaN(), std::numeric_limits<T>::quiet_NaN());
  }
  const T magnitude = std::pow(std::hypot(z.real(), z.imag()), p);
  // Julia's integral-real-power path can overflow during squaring even
  // when the polar magnitude only overflows at the final step.
  if ((!std::isfinite(magnitude) || magnitude == T(0)) && z.imag() != T(0) &&
      std::isfinite(p) && std::trunc(p) == p && std::abs(p) < T(INT32_MAX))
    return complex_power_integer(z, static_cast<int64_t>(p));
  if (z.imag() == T(0) && z.real() > T(0) && !std::isfinite(magnitude))
    return std::complex<T>(std::pow(z.real(), p), std::copysign(T(0), z.imag()) * std::copysign(T(1), p));
  const T phase = p * std::atan2(z.imag(), z.real());
  if (!std::isfinite(phase)) {
    if (magnitude == T(0)) return std::complex<T>(T(0), T(0));
    return std::complex<T>(std::numeric_limits<T>::quiet_NaN(), std::numeric_limits<T>::quiet_NaN());
  }
  return std::complex<T>(magnitude * std::cos(phase), magnitude * std::sin(phase));
}
}
#endif
"""
