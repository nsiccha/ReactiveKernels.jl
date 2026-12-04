# Base, LinearAlgebra and LogExpFunctions calls of ordinary kernels that have
# no single C++ library counterpart, translated with Julia's semantics:
# `dot` and products of real vectors and matrices, a lazily transposed vector,
# Base arithmetic with vector operands, integer shifts, `div`, `isodd` and
# `iseven`, `oftype`, and LogExpFunctions' `log1pexp` and `logaddexp`.
#
# The loops and branchy formulas are recorded Julia source (`@_record_source`)
# lowered like any recipe source, so both runtimes keep their bounds, shape
# and error handling, and an AD compiler differentiates ordinary loops and
# lazy conditionals. `_cpp_call` asks `_cpp_library_call` before its scalar
# arithmetic, which would otherwise pass array operands to C++ operators the
# runtime does not define.

# `transpose(x)` or `adjoint(x)` of a real vector: the vector itself, read as
# a row. Julia's wrapper shares the vector's memory; this keeps the vector's
# code and ownership. Only `*`, `vec` and a second transpose read one.
struct _CppRowVector
    vector::_CppValue
end
_cpp_value(ctx, ::_CppRowVector) = _cpp_error(ctx,
    "a transposed vector is translated only as an operand of `*`, `vec`, `transpose` or `adjoint`")

const _CPP_REAL_ELEMENTS = (Float64, Float32, Int64, Int32)

_cpp_is_array(a) = a isa _CppRowVector || (a isa _CppValue && a.T <: AbstractArray)
_cpp_is_vector(a) = a isa _CppValue && a.T <: AbstractVector
_cpp_is_matrix(a) = a isa _CppValue && a.T <: AbstractMatrix
_cpp_is_number(a) = a isa _CppValue && a.T <: Number
_cpp_operand_type(a) = a isa _CppRowVector ? Transpose{eltype(a.vector.T),a.vector.T} :
    a isa _CppValue ? a.T : Core.Typeof(a)

function _cpp_real_array(ctx, name, value)
    eltype(value.T) in _CPP_REAL_ELEMENTS || _cpp_error(ctx, name,
        " is translated for arrays of Float64, Float32, Int64 or Int32, got ", value.T)
    value
end

# The element type of a product's sums, as LinearAlgebra's `matprod` gives it.
_cpp_product_eltype(a, b) = typeof(zero(eltype(a.T)) * zero(eltype(b.T)) +
                                   zero(eltype(a.T)) * zero(eltype(b.T)))

# LinearAlgebra's generic `dot` of real vectors: equal lengths, then the
# products accumulated in index order from zero (`total`).
@_record_source function _cpp_linear_dot(x, y, total)
    length(x) == length(y) ||
        throw(DimensionMismatch("dot product arguments have different lengths"))
    for i in 1:length(x)
        total += x[i] * y[i]
    end
    return total
end

# `m * x`, as LinearAlgebra's generic matrix-vector product: each entry the
# column-ordered sum of its row's products, from zero.
@_record_source function _cpp_linear_matrix_vector(m, x, zero_value)
    size(m, 2) == length(x) ||
        throw(DimensionMismatch("matrix column count differs from vector length"))
    result = fill(zero_value, size(m, 1))
    for j in 1:size(m, 2)
        for i in 1:size(m, 1)
            result[i] += m[i, j] * x[j]
        end
    end
    return result
end

# `transpose(x) * m`, as `transpose(transpose(m) * x)`: each entry the dot
# product of `x` with a column of `m`, in row order from zero.
@_record_source function _cpp_linear_vector_matrix(x, m, zero_value)
    length(x) == size(m, 1) ||
        throw(DimensionMismatch("vector length differs from matrix row count"))
    result = fill(zero_value, size(m, 2))
    for j in 1:size(m, 2)
        total = zero_value
        for i in 1:size(m, 1)
            total += m[i, j] * x[i]
        end
        result[j] = total
    end
    return result
end

function _cpp_dot(ctx, args)
    length(args) == 2 || _cpp_error(ctx, "dot with ", length(args),
        " operands is not translated yet; the two-vector form is")
    x, y = _cpp_value.(Ref(ctx), args)
    _cpp_is_vector(x) && _cpp_is_vector(y) || _cpp_error(ctx,
        "dot is translated for two vectors, got ", Any[x.T, y.T])
    _cpp_real_array(ctx, "dot", x); _cpp_real_array(ctx, "dot", y)
    total = _cpp_literal(ctx, zero(_cpp_product_eltype(x, y)))
    _cpp_call(ctx, _cpp_linear_dot, Any[x, y, total])
end

function _cpp_matrix_vector(ctx, m, x)
    _cpp_real_array(ctx, "a matrix-vector product", m)
    _cpp_real_array(ctx, "a matrix-vector product", x)
    _cpp_call(ctx, _cpp_linear_matrix_vector,
              Any[m, x, _cpp_literal(ctx, zero(_cpp_product_eltype(m, x)))])
end

function _cpp_vector_matrix(ctx, x, m)
    _cpp_real_array(ctx, "a transposed vector times a matrix", x)
    _cpp_real_array(ctx, "a transposed vector times a matrix", m)
    _cpp_call(ctx, _cpp_linear_vector_matrix,
              Any[x, m, _cpp_literal(ctx, zero(_cpp_product_eltype(x, m)))])
end

function _cpp_transpose(ctx, f, args)
    length(args) == 1 || _cpp_error(ctx, f, " takes one operand")
    a = only(args)
    a isa _CppRowVector && return a.vector
    value = _cpp_value(ctx, a)
    value.T <: Real && return value
    _cpp_is_vector(value) && eltype(value.T) <: Real && return _CppRowVector(value)
    _cpp_error(ctx, "`", f, "` of a ", value.T,
               " is not translated yet; a real number's or a real vector's is")
end

function _cpp_vec(ctx, args)
    length(args) == 1 || _cpp_error(ctx, "vec takes one operand")
    a = only(args)
    a isa _CppRowVector && return a.vector
    value = _cpp_value(ctx, a)
    _cpp_is_vector(value) && return value
    _cpp_error(ctx, "vec of a ", value.T,
               " is not translated yet; a vector's or a transposed vector's is")
end

# Base arithmetic with an array operand, with Julia's semantics: products of a
# matrix or a transposed vector with a vector or matrix; a vector scaled by a
# number (`*`, and `/` by a number), which Julia broadcasts; and sums and
# differences of equal-length vectors, which Julia broadcasts after checking
# their shapes (a length mismatch is a `DimensionMismatch`, status 1).
# Anything else is refused: emitting it would apply a C++ operator the
# runtime does not define.
function _cpp_array_arithmetic(ctx, f, args)
    if f === (*) && length(args) == 2
        a, b = args
        _cpp_is_matrix(a) && _cpp_is_vector(b) && return _cpp_matrix_vector(ctx, a, b)
        if a isa _CppRowVector
            _cpp_is_matrix(b) && return _CppRowVector(_cpp_vector_matrix(ctx, a.vector, b))
            _cpp_is_vector(b) && return _cpp_dot(ctx, Any[a.vector, b])
        end
        if (_cpp_is_number(a) && _cpp_is_vector(b)) || (_cpp_is_vector(a) && _cpp_is_number(b))
            return _cpp_materialize(ctx, _CppBroadcast(f, Any[a, b]))
        end
    elseif f === (/) && length(args) == 2 && _cpp_is_vector(args[1]) && _cpp_is_number(args[2])
        return _cpp_materialize(ctx, _CppBroadcast(f, Any[args...]))
    elseif f === (-) && length(args) == 1 && _cpp_is_vector(only(args))
        return _cpp_materialize(ctx, _CppBroadcast(f, Any[only(args)]))
    elseif (f === (+) && length(args) >= 2 || f === (-) && length(args) == 2) &&
            all(_cpp_is_vector, args)
        operands = Any[_cpp_matrix_operand!(ctx, a) for a in args]
        n = first(operands).code
        for a in operands[2:end]
            _cpp_guard!(ctx, "rk_cpp::length($n) != rk_cpp::length($(a.code))", 1,
                        "std::invalid_argument(\"RK array dimensions differ\")")
        end
        return _cpp_materialize(ctx, _CppBroadcast(f, operands))
    end
    _cpp_error(ctx, "`", f, "` with operands of types ", Any[_cpp_operand_type(a) for a in args],
        " is not translated yet. Products of a matrix or a transposed vector with a vector",
        " or matrix, vectors scaled by a number, and sums and differences of vectors are;",
        " write other elementwise arithmetic with dotted operators")
end

# Julia's shifts of a signed integer: a count at or beyond the width shifts
# every bit out (`<<` gives 0, `>>` the sign), and a negative count shifts the
# other way. Unsigned arithmetic keeps every case defined in C++17; the
# result's conversion back wraps as `add` does.
_cpp_shift_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_SHIFT_HPP
#define REACTIVEKERNELS_CPP_SHIFT_HPP
namespace rk_cpp {
template<class T> T shift_left_by(T x, uint64_t k) {
  using U = typename std::make_unsigned<T>::type;
  return k >= sizeof(T) * 8 ? T(0) : static_cast<T>(static_cast<U>(static_cast<U>(x) << k));
}
template<class T> T shift_right_by(T x, uint64_t k) {
  if (k >= sizeof(T) * 8) k = sizeof(T) * 8 - 1;
  return x < 0 ? static_cast<T>(~(~x >> k)) : static_cast<T>(x >> k);
}
template<class T, class N> T shift_left(T x, N n) {
  return n >= 0 ? shift_left_by(x, static_cast<uint64_t>(n))
                : shift_right_by(x, uint64_t(0) - static_cast<uint64_t>(n));
}
template<class T, class N> T shift_right(T x, N n) {
  return n >= 0 ? shift_right_by(x, static_cast<uint64_t>(n))
                : shift_left_by(x, uint64_t(0) - static_cast<uint64_t>(n));
}
}
#endif
"""

function _cpp_shift(ctx, f, args)
    length(args) == 2 || _cpp_error(ctx, "`", f, "` takes two operands")
    x, n = _cpp_value.(Ref(ctx), args)
    x.T in (Int64, Int32) && n.T in (Int64, Int32) || _cpp_error(ctx,
        "`", f, "` is translated for Int64 or Int32 operands, got ", Any[x.T, n.T])
    get!(ctx.helpers.cache, :shift_runtime) do
        push!(ctx.helpers.definitions, _cpp_shift_runtime())
        true
    end
    name = f === (<<) ? "shift_left" : "shift_right"
    _CppValue("rk_cpp::$name<$(_cpp_type(x.T))>($(x.code), $(n.code))", x.T)
end

# Integer `div`, truncated toward zero as C++ integer division is. Julia's
# `DivideError` (a zero divisor, or the minimum divided by -1) is a math
# domain error, status 4.
function _cpp_integer_div(ctx, args)
    length(args) == 2 || _cpp_error(ctx, "div with ", length(args),
        " operands is not translated yet; the two-operand form is")
    a, b = _cpp_value.(Ref(ctx), args)
    a.T in (Int64, Int32) && b.T in (Int64, Int32) || _cpp_error(ctx,
        "div is translated for Int64 or Int32 operands, got ", Any[a.T, b.T])
    T = promote_type(a.T, b.T)
    type = _cpp_type(T)
    names = String[]
    for value in (a, b)
        name = _cpp_name!(ctx, :div_operand)
        _cpp_line!(ctx, "$type $name = $(value.code);")
        push!(names, name)
    end
    x, y = names
    _cpp_guard!(ctx, "$y == 0 || ($x == std::numeric_limits<$type>::min() && $y == -1)", 4,
                "std::domain_error(\"RK integer division\")")
    _CppValue("($x / $y)", T)
end

function _cpp_parity(ctx, f, args)
    length(args) == 1 || _cpp_error(ctx, "`", f, "` takes one operand")
    value = _cpp_value(ctx, only(args))
    value.T in (Int64, Int32, Bool) || _cpp_error(ctx,
        "`", f, "` is translated for Int64, Int32 or Bool operands, got ", value.T)
    _CppValue("(($(value.code) & 1) $(f === isodd ? "!=" : "==") 0)", Bool)
end

# `oftype(x, y)` is `convert(typeof(x), y)`: the typed conversion of `y`,
# including its checked integer conversion. Like `zero(x)`, it reads only the
# type of `x`.
function _cpp_oftype(ctx, args)
    length(args) == 2 || _cpp_error(ctx, "oftype takes two operands")
    x, y = _cpp_value.(Ref(ctx), args)
    T = x.T
    T in (Float64, Float32, Int64, Int32, Bool) && y.T in (Float64, Float32, Int64, Int32, Bool) ||
        _cpp_error(ctx, "oftype is translated for scalar Float64, Float32, Int64, Int32 or Bool",
                   " operands, got ", Any[x.T, y.T])
    y.T === T ? y : _cpp_call(ctx, T, Any[y])
end

# LogExpFunctions' `log1pexp(x) = log(1 + exp(x))` of a float (Maechler 2012),
# with the library's thresholds for its type (`_cpp_log1pexp_thresholds`).
@_record_source _cpp_log1pexp_float(x, x1, x2, x3, x4) =
    x < x1 ? zero(x) : x < x2 ? exp(x) : x < x3 ? log1p(exp(x)) : x < x4 ? x + exp(-x) : x

# LogExpFunctions' `logaddexp(a, b) = log(exp(a) + exp(b))`, as the library's
# maintained `dogfood` branch computes it: the larger operand plus `log1pexp`
# of the nonpositive difference `b - a`, whose NaN at an infinite tie is
# replaced by zero. A finite tie keeps `b - a`, so a differentiated tie splits
# the gradient (1/2, 1/2); a NaN operand gives NaN. Registered releases
# (through 1.0.6) zero every tie's difference, which changes no value but
# gives a finite tie the one-sided derivative (1, 0) (RK issue #41).
@_record_source function _cpp_logaddexp_float(a, b, x1, x2, x3, x4)
    rest = b - a
    difference = a < b ? a - b : (isnan(rest) ? zero(rest) : rest)
    larger = a < b ? b : (!isnan(b) ? a : b)
    return larger + _cpp_log1pexp_float(difference, x1, x2, x3, x4)
end

# The thresholds LogExpFunctions hard-codes for these types (the same from
# 0.3.29 through 1.0.6, under private names that changed in 1.0.4): below the first
# `log1pexp` is 0, then `exp(x)`, `log1p(exp(x))`, `x + exp(-x)`, and `x` from
# the last on. The tests compare every branch boundary with the loaded library.
_cpp_log1pexp_thresholds(::Type{Float64}) =
    (-745.1332191019412, -36.7368005696771, 18.021826694558577, 33.23111882352963)
_cpp_log1pexp_thresholds(::Type{Float32}) = (-103.97208f0, -16.635532f0, 7.9711924f0, 13.993f0)

function _cpp_log1pexp(ctx, args)
    length(args) == 1 || _cpp_error(ctx, "log1pexp takes one operand")
    value = _cpp_value(ctx, only(args))
    value.T in (Float64, Float32, Int64, Int32, Bool) || _cpp_error(ctx,
        "log1pexp is translated for a scalar Float64, Float32, Int64, Int32 or Bool operand, got ",
        value.T)
    value.T <: AbstractFloat || (value = _cpp_call(ctx, float, Any[value]))
    thresholds = Any[_cpp_literal(ctx, t) for t in _cpp_log1pexp_thresholds(value.T)]
    _cpp_call(ctx, _cpp_log1pexp_float, Any[value, thresholds...])
end

function _cpp_logaddexp(ctx, args)
    length(args) == 2 || _cpp_error(ctx, "logaddexp takes two operands")
    a, b = _cpp_value.(Ref(ctx), args)
    a.T in (Float64, Float32) && b.T in (Float64, Float32) || _cpp_error(ctx,
        "logaddexp is translated for Float64 or Float32 operands, got ", Any[a.T, b.T])
    T = promote_type(a.T, b.T)
    a.T === T || (a = _cpp_call(ctx, T, Any[a]))
    b.T === T || (b = _cpp_call(ctx, T, Any[b]))
    thresholds = Any[_cpp_literal(ctx, t) for t in _cpp_log1pexp_thresholds(T)]
    _cpp_call(ctx, _cpp_logaddexp_float, Any[a, b, thresholds...])
end

# The translation of one of these calls, or `nothing` for any other call.
function _cpp_library_call(ctx, f, args)
    if f in (+, -, *, /, <, <=, >, >=, ==, !=, &, |, xor)
        any(_cpp_is_array, args) && return _cpp_array_arithmetic(ctx, f, args)
        return nothing
    end
    f === LinearAlgebra.dot && return _cpp_dot(ctx, args)
    f in (transpose, adjoint) && return _cpp_transpose(ctx, f, args)
    f === vec && return _cpp_vec(ctx, args)
    f in (<<, >>) && return _cpp_shift(ctx, f, args)
    f === div && return _cpp_integer_div(ctx, args)
    f in (isodd, iseven) && return _cpp_parity(ctx, f, args)
    f === oftype && return _cpp_oftype(ctx, args)
    f === LogExpFunctions.log1pexp && return _cpp_log1pexp(ctx, args)
    f === LogExpFunctions.logaddexp && return _cpp_logaddexp(ctx, args)
    nothing
end
