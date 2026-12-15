# Complex numbers in `js_source`, with Julia's semantics.
#
# A `ComplexF64` is the object `{ re, im }`, the field names of Julia's
# `Complex`: a scalar, a vector element (a vector of them is an array of such
# objects, as a vector of records is) and an input or output alike. Emitted
# code never changes an object's fields, so arrays and values may share one.
#
# The operations are those `cpp_source` translates (`src/cpp_complex.jl`):
# `+`, `-`, `*`, division by a real number, `==` and `!=`, `real`, `imag`,
# `conj`, `abs2`, `abs`, `float`, `Complex`/`complex`/`ComplexF64(...)`,
# `cis`, integer and real powers, `inv`, `zero` and `one`. Arithmetic is
# written from the components with Julia's formulas for the operand types
# (base/complex.jl), each component operation translated as a real one.
# Julia's `+`, `-` and `*` read a constant's parts in their own type, so
# `x * im` and `z * im` keep the `Bool` strong zero (`im * (Inf + 0im)` is
# `0.0 + Inf*im`) and `im + z` keeps a `-0.0` real part; elsewhere a
# `Complex{Bool}` or `Complex{Int64}` constant is converted to `ComplexF64`
# first, which gives the same values. A product of two complex numbers,
# an integer power (Julia's `power_by_squaring`) and `inv` (Julia's scaled
# inversion) are Julia's operations in the same order, and a real power is
# Julia's `_cpow`, its special cases and signs of zero included; its
# elementary functions are JavaScript's `Math`, so it and `abs` (`Math.hypot`)
# can differ from Julia's in the last bits. An operation on constants is
# Julia's value. Vectors come from `zeros`, `ones`, `fill`, `similar` and
# `Vector{ComplexF64}(undef, n)` (zeros, where Julia leaves them unspecified)
# and are read, written, copied and broadcast like other vectors.
#
# Division by a complex number, complex elementary functions (`exp`, `log`,
# `sqrt`, ...), order comparisons and other element types (`ComplexF32`,
# a runtime `Complex{Int}`) raise `JSEmissionError`, as in `cpp_source`.

_js_iscomplex_type(T) = T === ComplexF64
_js_iscomplex(v) = _js_iscomplex_type(_js_type(v))
# A complex operand: a `ComplexF64` value, or a complex constant known while
# translating (`im` is a `Complex{Bool}`).
_js_complex_operand(v) = _js_iscomplex(v) || (v isa _JsVal && v.static && v.value isa Complex)
_js_real_operand(v) = v isa _JsVal && (v.static ? v.value isa Real : _js_type(v) <: Union{_JsNumber,Bool})

_js_complex_literal(x::Complex) =
    "({ re: " * _js_number(Float64(real(x))) * ", im: " * _js_number(Float64(imag(x))) * " })"

function _js_complex_type!(mod::_JsModule, T)
    _js_iscomplex_type(T) || _js_error(mod, "complex numbers of type `", T,
        "` have no JavaScript translation; ComplexF64 does")
    T
end

# An operand read more than once: a constant as it is, another bound to a name.
_js_once!(ir::_JsIR, v, hint) = v isa _JsVal && v.static ? v : _js_simple!(ir, v, hint)

# The parts of a complex operand as real values: the fields of a runtime one,
# read from one name, or the parts of a constant.
function _js_complex_parts(ir::_JsIR, v)
    v isa _JsVal && v.static && return (_js_static(real(v.value)), _js_static(imag(v.value)))
    z = _js_simple!(ir, v, "z")
    (_js_rt(z.code * ".re", Float64; ref = true), _js_rt(z.code * ".im", Float64; ref = true))
end

# A `ComplexF64` of two real parts, each converted to `Float64` as Julia's
# `Complex` constructor promotes them.
function _js_complex_value(ir::_JsIR, re, im)
    re, im = _js_complex_float(ir, re), _js_complex_float(ir, im)
    re isa _JsVal && re.static && im isa _JsVal && im.static && return _js_static(ComplexF64(re.value, im.value))
    _js_rt("({ re: " * _js_runtime(ir.fn.mod, re).code * ", im: " * _js_runtime(ir.fn.mod, im).code * " })",
           ComplexF64)
end
function _js_complex_float(ir::_JsIR, x)
    x isa _JsVal && x.static && x.value isa Real && return _js_static(Float64(x.value))
    _js_convert(ir, Float64, x)
end

# A real operation on parts, translated as any real one is; on parts known
# while translating, its value.
function _js_part(ir::_JsIR, f, args...)
    all(a -> a isa _JsVal && a.static, args) && return _js_static(f((a.value for a in args)...))
    _js_call!(ir, f, Any[args...], _js_return_type(f, Any[_js_argtype(a) for a in args]))
end

# The operand as Julia's promotion makes it when it meets a `ComplexF64`.
_js_complex_promote(v) = v isa _JsVal && v.static && v.value isa Complex && !(v.value isa ComplexF64) ?
    _js_static(ComplexF64(v.value)) : v

_js_complex_op(ir, f, args, T) = nothing

# Functions of a complex number `cpp_source` refuses too, with the list of
# what is translated.
const _JS_COMPLEX_REFUSED = (exp, log, log1p, expm1, sqrt, sin, cos, tan, sinh, cosh, tanh, angle,
    cispi, sign, floor, ceil, round, isfinite, isnan, isinf, min, max, <, <=, >, >=, &, |, xor)

function _js_complex_call(ir::_JsIR, f, args::Vector{Any}, T)
    # Of constants (`real(im)`, `2im`), Julia's own value and type.
    if f isa Function && T isa Type && T <: Number && any(_js_complex_operand, args) &&
       all(a -> a isa _JsVal && a.static, args)
        value = try
            f((a.value for a in args)...)
        catch
            nothing
        end
        value isa T && return _js_static(value)
    end
    v = _js_complex_op(ir, f, args, T)
    v === nothing || return v
    f in _JS_COMPLEX_REFUSED && any(_js_complex_operand, args) &&
        _js_error(ir.fn.mod, "`", f, "` of a complex number has no JavaScript translation; complex `+`, `-`, ",
                  "`*`, division by a real number, `==`, `!=`, `^`, `inv`, `real`, `imag`, `conj`, `abs`, ",
                  "`abs2`, `cis` and `complex` have one")
    nothing
end

# `z.re` and `z.im`, as Julia's `real` and `imag` read them.
function _js_complex_field(ir, args, T)
    length(args) == 2 && _js_complex_operand(args[1]) && args[2] isa _JsVal && args[2].static || return nothing
    key = args[2].value
    key in (:re, 1) && return first(_js_complex_parts(ir, args[1]))
    key in (:im, 2) && return last(_js_complex_parts(ir, args[1]))
    nothing
end
_js_complex_op(ir, ::typeof(getfield), args, T) = _js_complex_field(ir, args, T)
_js_complex_op(ir, ::typeof(getproperty), args, T) = _js_complex_field(ir, args, T)

# `cis(x)` is Julia's `sincos(x)`, which raises a DomainError for an infinite `x`.
function _js_complex_op(ir, ::typeof(cis), args, T)
    length(args) == 1 && _js_real_operand(only(args)) || return nothing
    x = _js_complex_float(ir, only(args))
    _js_rt(_js_use!(ir.fn.mod, :_rk_cis) * "(" * _js_runtime(ir.fn.mod, x).code * ")", ComplexF64; pure = false)
end
_JS_RUNTIME[:_rk_cis] = ("""
function _rk_cis(x) {
  if (x === Infinity || x === -Infinity)
    throw new JuliaError("DomainError", "sincos(x) is only defined for finite x.", x);
  return { re: Math.cos(x), im: Math.sin(x) };
}""", [:JuliaError])

# `Complex(re, im)`, `complex(re, im)`, `ComplexF64(x)`, `complex(z)`.
function _js_complex_construct(ir, f, args, T)
    1 <= length(args) <= 2 && all(a -> _js_real_operand(a) || _js_complex_operand(a), args) || return nothing
    any(_js_complex_operand, args) && length(args) == 2 && return nothing
    _js_complex_type!(ir.fn.mod, T)
    if length(args) == 1
        x = only(args)
        _js_complex_operand(x) || return _js_complex_value(ir, x, _js_static(0.0))
        x = _js_complex_promote(x)
        _js_iscomplex(x) && return x
        return _js_complex_value(ir, _js_complex_parts(ir, x)...)
    end
    _js_complex_value(ir, args[1], args[2])
end
_js_complex_op(ir, ::typeof(complex), args, T) = _js_complex_construct(ir, complex, args, T)
_js_complex_op(ir, f::Type{<:Complex}, args, T) = _js_complex_construct(ir, f, args, T)
function _js_complex_op(ir, ::typeof(convert), args, T)
    length(args) == 2 && args[1] isa _JsVal && args[1].static && args[1].value === ComplexF64 || return nothing
    _js_complex_construct(ir, ComplexF64, Any[args[2]], ComplexF64)
end

# `zero`/`one` of the type or of a value.
function _js_complex_unit(ir, f, args)
    length(args) == 1 || return nothing
    a = only(args)
    S = a isa _JsVal && a.static && a.value isa Type ? a.value : _js_argtype(a)
    S isa Type && S <: Complex || return nothing
    _js_static(f(_js_complex_type!(ir.fn.mod, S)))
end
_js_complex_op(ir, ::typeof(zero), args, T) = _js_complex_unit(ir, zero, args)
_js_complex_op(ir, ::typeof(one), args, T) = _js_complex_unit(ir, one, args)

# Julia's methods for a real number: itself, zero and itself.
function _js_complex_op(ir, ::typeof(imag), args, T)
    length(args) == 1 || return nothing
    x = only(args)
    _js_real_operand(x) && return _js_static(zero(_js_argtype(x)))
    _js_complex_operand(x) || return nothing
    last(_js_complex_parts(ir, x))
end
function _js_complex_op(ir, ::typeof(conj), args, T)
    length(args) == 1 || return nothing
    x = only(args)
    _js_real_operand(x) && return x
    _js_complex_operand(x) || return nothing
    re, im = _js_complex_parts(ir, _js_complex_promote(x))
    _js_complex_value(ir, re, _js_part(ir, -, im))
end
function _js_complex_op(ir, ::typeof(real), args, T)
    length(args) == 1 && _js_complex_operand(only(args)) || return nothing
    first(_js_complex_parts(ir, only(args)))
end
function _js_complex_op(ir, ::typeof(float), args, T)
    length(args) == 1 && _js_complex_operand(only(args)) || return nothing
    _js_complex_promote(only(args))
end
function _js_complex_op(ir, ::typeof(abs2), args, T)
    length(args) == 1 && _js_complex_operand(only(args)) || return nothing
    re, im = _js_complex_parts(ir, _js_complex_promote(only(args)))
    _js_part(ir, +, _js_part(ir, *, re, re), _js_part(ir, *, im, im))
end
function _js_complex_op(ir, ::typeof(abs), args, T)
    length(args) == 1 && _js_complex_operand(only(args)) || return nothing
    _js_part(ir, hypot, _js_complex_parts(ir, _js_complex_promote(only(args)))...)
end

# Arithmetic: Julia's method for the operand types, from the components.
# `+` and `*` of more operands fold from the left, as Julia's `afoldl` does.
_js_complex_arith(args) = length(args) >= 1 && any(_js_complex_operand, args) &&
    all(a -> _js_real_operand(a) || _js_complex_operand(a), args)
function _js_complex_fold(ir, f, args, T)
    _js_complex_arith(args) || return nothing
    _js_complex_type!(ir.fn.mod, T)
    length(args) == 1 && return f === (+) ? _js_complex_promote(only(args)) : nothing
    y = args[1]
    for b in args[2:end]
        y = _js_complex_binary(ir, f, y, b)
    end
    y
end
# A complex vector's elementwise arithmetic, as Julia's array methods compute
# it: `v + w` and `v - w` of equal lengths, `-v`, and a vector times or
# divided by a number.
_js_complex_vector(v) = _js_type(v) === Vector{ComplexF64}
_js_number_vector(v) = _js_complex_vector(v) || (_js_isvector(v) && eltype(_js_type(v)) <: _JsNumber)
_js_number_scalar(v) = _js_real_operand(v) || _js_complex_operand(v)
function _js_complex_vector_arith(ir, f, args, T)
    any(_js_complex_vector, args) || return nothing
    if f in (+, -) && length(args) == 2 && all(_js_number_vector, args)
        x, y = _js_simple!(ir, args[1], "x"), _js_simple!(ir, args[2], "y")
        _js_flush!(ir)
        _js_line!(ir.fn, _js_use!(ir.fn.mod, :_rk_samelen) * "(" * x.code * ", " * y.code * ");")
        return _js_materialize!(ir, _JsBroadcast(f, Any[x, y], Nothing), T)
    elseif (f === (-) && length(args) == 1) ||
           (f === (*) && length(args) == 2 && count(_js_number_vector, args) == 1 && count(_js_number_scalar, args) == 1) ||
           (f === (/) && length(args) == 2 && _js_number_vector(args[1]) && _js_number_scalar(args[2]))
        return _js_materialize!(ir, _JsBroadcast(f, Any[args...], Nothing), T)
    end
    nothing
end

function _js_complex_op(ir, ::typeof(+), args, T)
    v = _js_complex_vector_arith(ir, +, args, T)
    v === nothing ? _js_complex_fold(ir, +, args, T) : v
end
function _js_complex_op(ir, ::typeof(*), args, T)
    v = _js_complex_vector_arith(ir, *, args, T)
    v === nothing ? _js_complex_fold(ir, *, args, T) : v
end
# A kernel recipe's `*` is RK's `_native_mul` (`_native_mul(args...) = *(args...)`
# for numbers, core.jl). Inlined as a helper, its operands would be runtime
# parameters, and `im` would lose the constant `Bool` parts `x * im` reads.
_js_complex_op(ir, ::typeof(_native_mul), args, T) = _js_complex_op(ir, *, args, T)
function _js_complex_op(ir, ::typeof(-), args, T)
    v = _js_complex_vector_arith(ir, -, args, T)
    v === nothing || return v
    _js_complex_arith(args) && length(args) in (1, 2) || return nothing
    _js_complex_type!(ir.fn.mod, T)
    length(args) == 2 && return _js_complex_binary(ir, -, args[1], args[2])
    re, im = _js_complex_parts(ir, _js_complex_promote(only(args)))
    _js_complex_value(ir, _js_part(ir, -, re), _js_part(ir, -, im))
end
function _js_complex_op(ir, ::typeof(/), args, T)
    v = _js_complex_vector_arith(ir, /, args, T)
    v === nothing || return v
    _js_complex_arith(args) && length(args) == 2 || return nothing
    _js_complex_operand(args[2]) && _js_error(ir.fn.mod,
        "division by a complex number has no JavaScript translation; division by a real number does")
    _js_complex_type!(ir.fn.mod, T)
    re, im = _js_complex_parts(ir, _js_complex_promote(args[1]))
    x = _js_once!(ir, args[2], "x")
    _js_complex_value(ir, _js_part(ir, /, re, x), _js_part(ir, /, im, x))
end

function _js_complex_binary(ir, f, a, b)
    if _js_complex_operand(a) && _js_complex_operand(b)
        # Julia's `Complex` methods do not promote: `Bool` parts keep `Bool`
        # arithmetic (`false * Inf` is `0.0`, `false + -0.0` is `-0.0`).
        (zr, zi), (wr, wi) = _js_complex_parts(ir, a), _js_complex_parts(ir, b)
        f === (*) && return _js_complex_value(ir, _js_part(ir, -, _js_part(ir, *, zr, wr), _js_part(ir, *, zi, wi)),
                                              _js_part(ir, +, _js_part(ir, *, zr, wi), _js_part(ir, *, zi, wr)))
        return _js_complex_value(ir, _js_part(ir, f, zr, wr), _js_part(ir, f, zi, wi))
    end
    # One real operand meets a complex one, whose parts keep their own type
    # (`Bool` for `im`), as Julia's `Real`-with-`Complex` methods read them.
    left = _js_real_operand(a)
    x = _js_once!(ir, left ? a : b, "x")
    zr, zi = _js_complex_parts(ir, left ? b : a)
    f === (+) && return _js_complex_value(ir, left ? _js_part(ir, +, x, zr) : _js_part(ir, +, zr, x), zi)
    f === (*) && return _js_complex_value(ir, left ? _js_part(ir, *, x, zr) : _js_part(ir, *, zr, x),
                                          left ? _js_part(ir, *, x, zi) : _js_part(ir, *, zi, x))
    left || return _js_complex_value(ir, _js_part(ir, -, zr, x), zi)
    re = _js_part(ir, -, x, zr)
    _js_complex_value(ir, re, _js_part(ir, -, _js_complex_float(ir, zi)))
end

# `==` and `!=`: equal parts, and a real number equals a complex one with a
# zero imaginary part.
function _js_complex_equal(ir, args)
    length(args) == 2 && _js_complex_arith(args) || return nothing
    a, b = map(_js_complex_promote, args)
    _js_complex_operand(a) || ((a, b) = (b, a))
    zr, zi = _js_complex_parts(ir, a)
    if _js_complex_operand(b)
        wr, wi = _js_complex_parts(ir, b)
        return _js_part(ir, &, _js_part(ir, ==, zr, wr), _js_part(ir, ==, zi, wi))
    end
    _js_part(ir, &, _js_part(ir, ==, zi, _js_static(0.0)), _js_part(ir, ==, zr, b))
end
_js_complex_op(ir, ::typeof(==), args, T) = _js_complex_equal(ir, args)
function _js_complex_op(ir, ::typeof(!=), args, T)
    v = _js_complex_equal(ir, args)
    v === nothing ? nothing : _js_part(ir, !, v)
end

# Julia's `===` of immutable values compares their bits; a JavaScript object
# would compare its identity. `isequal` compares the parts with `isequal`.
function _js_complex_egal(ir, f, args)
    length(args) == 2 && any(_js_iscomplex, args) || return nothing
    _js_argtype(args[1]) === _js_argtype(args[2]) || return f === (===) ? _js_static(false) : nothing
    (zr, zi), (wr, wi) = _js_complex_parts(ir, args[1]), _js_complex_parts(ir, args[2])
    _js_part(ir, &, _js_part(ir, f, zr, wr), _js_part(ir, f, zi, wi))
end
_js_complex_op(ir, ::typeof(===), args, T) = _js_complex_egal(ir, ===, args)
_js_complex_op(ir, ::typeof(isequal), args, T) = _js_complex_egal(ir, isequal, args)

function _js_complex_op(ir, ::typeof(inv), args, T)
    length(args) == 1 && _js_complex_operand(only(args)) || return nothing
    z = _js_complex_promote(only(args))
    _js_complex_type!(ir.fn.mod, _js_argtype(z))
    _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_cinv), Any[z], ComplexF64)
end

# `z^p` for an integer, `Bool` or real exponent.
function _js_complex_op(ir, ::typeof(^), args, T)
    length(args) == 2 && _js_complex_operand(args[1]) && _js_real_operand(args[2]) || return nothing
    _js_complex_type!(ir.fn.mod, T)
    z, p = _js_complex_promote(args[1]), args[2]
    S = _js_argtype(p)
    if S === Bool
        return _js_rt(_js_code(ir.fn.mod, p, _JS_COND + 1) * " ? " * _js_code(ir.fn.mod, z, _JS_COND) *
                      " : " * _js_complex_literal(one(ComplexF64)), ComplexF64; prec = _JS_COND)
    end
    helper = S <: Integer ? :_rk_cpowi : :_rk_cpow
    _js_fcall(ir, _js_use!(ir.fn.mod, helper), Any[z, _js_complex_float(ir, p)], ComplexF64)
end

# Vectors of complex numbers.
_js_complex_eltype(a) = a isa _JsVal && a.static && a.value isa Type && a.value <: Complex
function _js_complex_fill(ir, value, n, T)
    _js_complex_type!(ir.fn.mod, eltype(T))
    _js_rt(_js_use!(ir.fn.mod, :_rk_cfill) * "(" * _js_runtime(ir.fn.mod, n).code * ", " *
           _js_runtime(ir.fn.mod, value).code * ")", T; pure = false)
end
function _js_complex_op(ir, f::Union{typeof(zeros),typeof(ones)}, args, T)
    length(args) == 2 && _js_complex_eltype(args[1]) && _js_isint(args[2]) || return nothing
    _js_complex_fill(ir, _js_static(f === zeros ? zero(ComplexF64) : one(ComplexF64)), args[2], T)
end
function _js_complex_op(ir, ::typeof(fill), args, T)
    length(args) == 2 && _js_complex_operand(args[1]) && _js_isint(args[2]) || return nothing
    _js_complex_fill(ir, _js_complex_promote(args[1]), args[2], T)
end
function _js_complex_op(ir, ::typeof(similar), args, T)
    length(args) == 1 && _js_type(args[1]) === Vector{ComplexF64} && T === Vector{ComplexF64} || return nothing
    _js_complex_fill(ir, _js_static(zero(ComplexF64)), _js_call!(ir, length, Any[args[1]], Int64), T)
end
function _js_complex_op(ir, ::Type{Vector{ComplexF64}}, args, T)
    length(args) == 2 && args[1] isa _JsVal && args[1].static && args[1].value === undef &&
        _js_isint(args[2]) || return nothing
    _js_complex_fill(ir, _js_static(zero(ComplexF64)), args[2], Vector{ComplexF64})
end
# A real number stored into a complex vector, converted as Julia's
# `setindex!` converts it.
function _js_complex_op(ir, ::typeof(setindex!), args, T)
    length(args) == 3 && _js_type(args[1]) === Vector{ComplexF64} && _js_isint(args[3]) &&
        (_js_real_operand(args[2]) || _js_complex_operand(args[2])) || return nothing
    value = _js_complex_construct(ir, ComplexF64, Any[args[2]], ComplexF64)
    _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_set), Any[args[1], value, args[3]], T; pure = false)
end

# --- runtime -------------------------------------------------------------------------------------

_JS_RUNTIME[:_rk_cfill] = ("""
function _rk_cfill(n, z) {
  if (n < 0) throw new JuliaError("ArgumentError", "invalid Array dimensions");
  return new Array(n).fill(z);
}""", [:JuliaError])
_JS_RUNTIME[:_rk_cmul] = ("""
function _rk_cmul(z, w) { return { re: z.re * w.re - z.im * w.im, im: z.re * w.im + z.im * w.re }; }""", Symbol[])
# Julia's `inv(::ComplexF64)` and `robust_cinv`, with `muladd` unfused.
_JS_RUNTIME[:_rk_cinv] = ("""
function _rk_cinv(w) {
  let c = w.re, d = w.im;
  const absc = Math.abs(c), absd = Math.abs(d);
  const cd = absc > absd ? absc : absd, dc = absc > absd ? absd : absc;
  if ($(_js_number(sqrt(floatmin(Float64) / 2))) <= cd && cd <= $(_js_number(sqrt(floatmax(Float64) / 2)))) {
    const m = cd * cd + dc * dc;
    return { re: c / m, im: -d / m };
  }
  if (Math.abs(c) === Infinity || Math.abs(d) === Infinity)
    return { re: c < 0 || Object.is(c, -0) ? -0 : 0, im: d < 0 || Object.is(d, -0) ? 0 : -0 };
  let s = 1;
  if (cd >= $(_js_number(floatmax(Float64) / 2))) { c *= 0.5; d *= 0.5; s = 0.5; }
  else if (cd <= $(_js_number(2floatmin(Float64) / eps(Float64)))) {
    const bs = $(_js_number(2 / (eps(Float64) * eps(Float64)))); c *= bs; d *= bs; s = bs;
  }
  let p, q;
  if (absd <= absc) { const r = d / c, z = d * r + c; p = 1 / z; q = -r / z; }
  else { const r = c / d, z = c * r + d; p = r / z; q = -1 / z; }
  return { re: p * s, im: q * s };
}""", Symbol[])
# Julia's `power_by_squaring` of a real (`mul` absent) or complex number.
_JS_RUNTIME[:_rk_powsq] = ("""
function _rk_powsq(z, n, mul = (a, b) => a * b, one = 1) {
  if (n === 1) return z;
  if (n === 0) return one;
  if (n === 2) return mul(z, z);
  let t = 1;
  while (n % 2 === 0) { n /= 2; t++; }
  n = (n - 1) / 2;
  while (--t > 0) z = mul(z, z);
  let y = z;
  while (n > 0) {
    t = 1;
    while (n % 2 === 0) { n /= 2; t++; }
    n = (n - 1) / 2;
    while (--t >= 0) z = mul(z, z);
    y = mul(y, z);
  }
  return y;
}""", Symbol[])
# `z^n` for an integer `n`: Julia's `power_by_squaring`, of `inv(z)` for a
# negative `n`.
_JS_RUNTIME[:_rk_cpowi] = ("""
function _rk_cpowi(z, n) {
  return n < 0 ? _rk_powsq(_rk_cinv(z), -n, _rk_cmul, { re: 1, im: 0 }) : _rk_powsq(z, n, _rk_cmul, { re: 1, im: 0 });
}""", [:_rk_cinv, :_rk_cmul, :_rk_powsq])
# `sinpi` and `cospi` of a finite number, exact at integers and half-integers
# as Julia's are, `Math.sin`/`Math.cos` of the argument reduced to [-1, 1]
# elsewhere.
_JS_RUNTIME[:_rk_sincospi] = ("""
function _rk_sinpi(x) {
  if (Number.isInteger(x)) return x < 0 || Object.is(x, -0) ? -0 : 0;
  const r = x - 2 * Math.round(x / 2);
  return Math.abs(r) === 0.5 ? Math.sign(r) : Math.sin(Math.PI * r);
}
function _rk_cospi(x) {
  if (Number.isInteger(x)) return Math.abs(x % 2) === 1 ? -1 : 1;
  const r = x - 2 * Math.round(x / 2);
  return Math.abs(r) === 0.5 ? 0 : Math.cos(Math.PI * r);
}""", Symbol[])
# `z^p` for a real `p`: Julia's `_cpow(z, p)` (base/complex.jl), its cases
# and signs of zero included. Its real powers are `_rk_pow`, Julia's `^` of
# two floats (`1.0^NaN` is `1.0`, where `Math.pow` gives `NaN`), of a base
# that is never negative here.
_JS_RUNTIME[:_rk_cpow] = ("""
function _rk_cpow(z, p) {
  const signbit = (x) => x < 0 || Object.is(x, -0);
  const flipsign = (x, y) => signbit(y) ? -x : x;
  if (Number.isInteger(p) && Math.abs(p) < 2147483647) {
    if (p === 0) return { re: 1, im: flipsign(signbit(p) ? -0 : 0, z.im) };
    if (z.im === 0) {
      let re, im;
      if (p < 0) {
        if (z.re === 0) return { re: NaN, im: NaN };
        re = _rk_powsq(1 / z.re, -p); im = -z.im;
      } else {
        re = _rk_powsq(z.re, p); im = z.im;
      }
      return { re, im: p % 2 === 0 && signbit(z.re) ? -im : im };
    }
    return _rk_cpowi(z, p);
  }
  if (z.im === 0) {
    if (z.re === 0) return p > 0 ? z : { re: NaN, im: NaN };
    if (z.re > 0) return { re: _rk_pow(z.re, p), im: flipsign(z.im, p) };
    const r = _rk_pow(-z.re, p);
    if (Number.isFinite(p)) return { re: r * _rk_cospi(p), im: r * flipsign(_rk_sinpi(p), z.im) };
    return r === 0 ? { re: 0, im: 0 } : { re: NaN, im: NaN };
  }
  const r = _rk_pow(Math.hypot(z.re, z.im), p), phase = p * Math.atan2(z.im, z.re);
  if (Number.isFinite(phase)) return { re: r * Math.cos(phase), im: r * Math.sin(phase) };
  return r === 0 ? { re: 0, im: 0 } : { re: NaN, im: NaN };
}""", [:_rk_cpowi, :_rk_powsq, :_rk_sincospi, :_rk_pow])
_JS_RUNTIME[:_rk_complex] = ("""
function _rk_complex(name, x) {
  if (!(x !== null && typeof x === "object" && typeof x.re === "number" && typeof x.im === "number"))
    throw new JuliaError("ArgumentError", "the input `" + name + "` must be a complex number { re, im }; got " + x);
}""", [:JuliaError])

# --- one-dimensional Fourier transforms --------------------------------------------------------------
#
# AbstractFFTs' `fft`, `ifft` and `bfft` of a complex or real vector, `rfft`
# of a real one and `irfft`/`brfft(X, d)`, which the AbstractFFTs extension
# sends here, as `cpp_source` and `jax_source` translate them
# (`src/cpp_fft.jl`, `src/jax_fft.jl`): the inverses scale by `1 / n`, the
# `b` forms do not, `rfft` gives the `n ÷ 2 + 1` nonnegative frequencies, and
# `irfft`/`brfft` read only the real part of the zero frequency and, for an
# even `d`, of the last one. The checks are theirs, in their order: an empty
# input is a DimensionMismatch, and for `irfft`/`brfft` a length of `X` other
# than `d >> 1 + 1` an AssertionError, then `d < 1` a DimensionMismatch.
#
# `_rk_dft` transforms in place: radix 2 for a power-of-two length, else
# Bluestein's algorithm over a power-of-two convolution, O(n log n) for every
# length. Twiddle factors are evaluated directly; test/test_js_complex.jl
# compares the results with a direct DFT.

const _JS_FFT_KINDS = (:fft, :ifft, :bfft, :rfft, :irfft, :brfft)

function _js_fft(ir::_JsIR, kind::Symbol, args, T)
    mod = ir.fn.mod
    real_output = kind in (:irfft, :brfft)
    length(args) == (real_output ? 2 : 1) || _js_error(mod, "`", kind, "` with ", length(args),
        " operands has no JavaScript translation; ", real_output ? "`$kind(X, d)` of a vector does" :
        "`$kind(x)` of a vector does (a `dims` argument is not translated)")
    x = first(args)
    S = _js_type(x)
    E = S isa Type && S <: Vector ? eltype(S) : nothing
    real_input = E === Float64
    (kind === :rfft ? real_input : real_output ? E === ComplexF64 : (real_input || E === ComplexF64)) ||
        _js_error(mod, "`", kind, "` of a `", S, "` has no JavaScript translation; ",
                  kind === :rfft ? "a Vector{Float64}" : real_output ? "a Vector{ComplexF64}" :
                  "a Vector{Float64} or Vector{ComplexF64}", " does")
    if real_output
        _js_isint(args[2]) || _js_error(mod, "the length `d` of `", kind, "` must be an Int64")
        scale = kind === :irfft ? "true" : "false"
        return _js_rt(_js_use!(mod, :_rk_brfft) * "(" * _js_runtime(mod, x).code * ", " *
                      _js_runtime(mod, args[2]).code * ", " * scale * ")", Vector{Float64}; pure = false)
    end
    sign = kind === :fft || kind === :rfft ? "-1" : "1"
    _js_rt(_js_use!(mod, :_rk_fft) * "(" * _js_runtime(mod, x).code * ", " * string(real_input) * ", " * sign *
           ", " * string(kind === :ifft) * ", " * string(kind === :rfft) * ")", Vector{ComplexF64}; pure = false)
end

_JS_RUNTIME[:_rk_dft] = ("""
function _rk_dft2(re, im, sign) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len *= 2) {
    const half = len / 2;
    for (let k = 0; k < half; k++) {
      const a = sign * 2 * Math.PI * k / len, wr = Math.cos(a), wi = Math.sin(a);
      for (let s = k; s < n; s += len) {
        const q = s + half;
        const tr = re[q] * wr - im[q] * wi, ti = re[q] * wi + im[q] * wr;
        re[q] = re[s] - tr; im[q] = im[s] - ti;
        re[s] += tr; im[s] += ti;
      }
    }
  }
}
function _rk_dft(re, im, sign) {
  const n = re.length;
  if (n <= 1) return;
  if ((n & (n - 1)) === 0) return _rk_dft2(re, im, sign);
  let m = 1;
  while (m < 2 * n - 1) m *= 2;
  const cr = new Float64Array(n), ci = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const a = sign * Math.PI * ((k * k) % (2 * n)) / n;
    cr[k] = Math.cos(a); ci[k] = Math.sin(a);
  }
  const ar = new Float64Array(m), ai = new Float64Array(m), br = new Float64Array(m), bi = new Float64Array(m);
  for (let k = 0; k < n; k++) {
    ar[k] = re[k] * cr[k] - im[k] * ci[k];
    ai[k] = re[k] * ci[k] + im[k] * cr[k];
  }
  br[0] = cr[0]; bi[0] = -ci[0];
  for (let k = 1; k < n; k++) { br[k] = br[m - k] = cr[k]; bi[k] = bi[m - k] = -ci[k]; }
  _rk_dft2(ar, ai, -1);
  _rk_dft2(br, bi, -1);
  for (let k = 0; k < m; k++) {
    const r = ar[k] * br[k] - ai[k] * bi[k];
    ai[k] = ar[k] * bi[k] + ai[k] * br[k];
    ar[k] = r;
  }
  _rk_dft2(ar, ai, 1);
  for (let k = 0; k < n; k++) {
    const r = ar[k] / m, i = ai[k] / m;
    re[k] = r * cr[k] - i * ci[k];
    im[k] = r * ci[k] + i * cr[k];
  }
}""", Symbol[])
_JS_RUNTIME[:_rk_fft] = ("""
function _rk_fft(x, real, sign, inverse, half) {
  const n = x.length;
  if (n === 0) throw new JuliaError("DimensionMismatch", "Array length must be strictly positive");
  const re = new Float64Array(n), im = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    if (real) re[k] = x[k];
    else { re[k] = x[k].re; im[k] = x[k].im; }
  }
  _rk_dft(re, im, sign);
  const count = half ? Math.floor(n / 2) + 1 : n, out = new Array(count);
  const scale = 1 / n;
  for (let k = 0; k < count; k++)
    out[k] = inverse ? { re: re[k] * scale, im: im[k] * scale } : { re: re[k], im: im[k] };
  return out;
}""", [:JuliaError, :_rk_dft])
_JS_RUNTIME[:_rk_brfft] = ("""
function _rk_brfft(X, d, inverse) {
  if (X.length !== Math.floor(d / 2) + 1) throw new JuliaError("AssertionError", "sz[d1] == d >> 1 + 1");
  if (d < 1) throw new JuliaError("DimensionMismatch", "Array length must be strictly positive");
  const re = new Float64Array(d), im = new Float64Array(d);
  for (let k = 0; k < X.length; k++) {
    re[k] = X[k].re;
    im[k] = k === 0 || 2 * k === d ? 0 : X[k].im;
    if (k > 0 && 2 * k < d) { re[d - k] = X[k].re; im[d - k] = -X[k].im; }
  }
  _rk_dft(re, im, 1);
  const out = new Array(d), scale = 1 / d;
  for (let k = 0; k < d; k++) out[k] = inverse ? re[k] * scale : re[k];
  return out;
}""", [:JuliaError, :_rk_dft])
