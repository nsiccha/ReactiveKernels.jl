# Julia's `Int128` as an internal scalar, `rk_cpp::int128`: a local, an operand
# and a called function's argument or result. It never crosses the entry ABI
# and is not an element of an array or a table (`_cpp_int128_contained`). A
# model widens to it so that a difference of two `Int64` values cannot
# overflow (`Int128(hi) - Int128(lo) + 1`), and converts back with a checked
# `Int(x)`.
#
# GCC and Clang spell the type `__int128`, an extension that `-pedantic`
# reports unless `__extension__` declares it; ISO C++ has no 128-bit integer
# and neither has MSVC, which the `#error` names. libstdc++ in a strict mode
# (`-std=c++17`) does not count `__int128` as integral: `std::is_integral`,
# `std::is_signed` and `std::make_unsigned` reject it. Its operations therefore
# have helpers of their own instead of the runtime's integer templates.
#
# Julia's Int128 `+`, `-` and `*` wrap modulo 2^128, as unsigned arithmetic
# does. On wasm32 a 128-bit product calls compiler-rt's `__multi3`, which a
# link against wasi-libc alone lacks (`test_cpp_fft.jl` links so), so the
# product is formed from 64-bit ones. Sums, differences, comparisons and
# conversions to and from 64-bit integers need no library call.

const _CPP_INT128_OPERANDS = (Int128, _CPP_INTEGER_TYPES..., Bool)
_cpp_has_int128(values) = any(v -> v isa _CppValue && v.T === Int128, values)

function _cpp_int128_runtime(portable::Bool)
    conversion = portable ? raw"""
template<class T> RK_CPP_ALWAYS_INLINE T convert_int128(context& ctx, int128 x) {
  if (RK_CPP_UNLIKELY(ctx.error)) return T{};
  if (RK_CPP_UNLIKELY(!int128_fits<T>(x))) { ctx.error = 7; return T{}; }
  return static_cast<T>(x);
}
""" : raw"""
template<class T> RK_CPP_ALWAYS_INLINE T convert_int128(int128 x) {
  if (!int128_fits<T>(x)) throw std::domain_error("RK inexact integer conversion");
  return static_cast<T>(x);
}
"""
    raw"""
#ifndef REACTIVEKERNELS_CPP_INT128_HPP
#define REACTIVEKERNELS_CPP_INT128_HPP
#ifndef __SIZEOF_INT128__
#error "ReactiveKernels: this source computes in Julia's Int128, which needs __int128 (GCC or Clang)"
#endif
namespace rk_cpp {
__extension__ typedef __int128 int128;
__extension__ typedef unsigned __int128 uint128;
RK_CPP_ALWAYS_INLINE int128 add_int128(int128 a, int128 b) {
  return static_cast<int128>(static_cast<uint128>(a) + static_cast<uint128>(b));
}
RK_CPP_ALWAYS_INLINE int128 subtract_int128(int128 a, int128 b) {
  return static_cast<int128>(static_cast<uint128>(a) - static_cast<uint128>(b));
}
// Julia's abs(typemin(Int128)) wraps to itself.
RK_CPP_ALWAYS_INLINE int128 absolute_int128(int128 x) { return x < 0 ? subtract_int128(0, x) : x; }
// The product modulo 2^128: the low halves' full product, from their 32-bit
// halves, plus the cross products times 2^64.
inline int128 multiply_int128(int128 a, int128 b) {
  const uint128 x = static_cast<uint128>(a), y = static_cast<uint128>(b);
  const uint64_t x0 = static_cast<uint64_t>(x), x1 = static_cast<uint64_t>(x >> 64);
  const uint64_t y0 = static_cast<uint64_t>(y), y1 = static_cast<uint64_t>(y >> 64);
  const uint64_t mask = 0xffffffffu;
  const uint64_t ll = (x0 & mask) * (y0 & mask), lh = (x0 & mask) * (y0 >> 32);
  const uint64_t hl = (x0 >> 32) * (y0 & mask), hh = (x0 >> 32) * (y0 >> 32);
  const uint64_t middle = (ll >> 32) + (lh & mask) + (hl & mask);
  const uint64_t low = (middle << 32) | (ll & mask);
  const uint64_t high = hh + (lh >> 32) + (hl >> 32) + (middle >> 32) + x0 * y1 + x1 * y0;
  return static_cast<int128>((static_cast<uint128>(high) << 64) | low);
}
// Whether x is a value of the integer type T, whose bounds are values of int128.
template<class T> RK_CPP_ALWAYS_INLINE bool int128_fits(int128 x) {
  return x >= static_cast<int128>(std::numeric_limits<T>::min()) &&
         x <= static_cast<int128>(std::numeric_limits<T>::max());
}
""" * conversion * raw"""
}
#endif
"""
end
_cpp_int128!(ctx) = get!(ctx.helpers.cache, (:int128_runtime, _cpp_is_portable(ctx))) do
    push!(ctx.helpers.definitions, _cpp_int128_runtime(_cpp_is_portable(ctx)))
    true
end

# An Int128 literal from its two 64-bit halves: C++ has no 128-bit literal.
function _cpp_int128_literal(ctx, x::Int128)
    _cpp_int128!(ctx)
    code = if typemin(Int64) < x <= typemax(Int64)
        "rk_cpp::int128(int64_t($x))"
    else
        u = x % UInt128
        high, low = string((u >> 64) % UInt64; base = 10), string(u % UInt64; base = 10)
        "static_cast<rk_cpp::int128>((static_cast<rk_cpp::uint128>(uint64_t($(high)ULL)) << 64) | uint64_t($(low)ULL))"
    end
    _CppValue(code, Int128, false, x)
end

# Julia parses an integer literal beyond Int64 as `Core.@int128_str "digits"`:
# its value is the Int128 that macro returns.
function _cpp_int128_macro(ex)
    length(ex.args) == 3 && ex.args[3] isa String && ex.args[1] == GlobalRef(Core, Symbol("@int128_str")) ||
        return nothing
    parse(Int128, ex.args[3])
end

# `+`, `-` and `*` with an Int128 operand compute in Int128, wrapping as
# Julia's do; so do `&`, `|` and `xor`. C++ converts the other integer operand
# to `__int128` by value, which is Julia's promotion, so a comparison compares
# values as Julia's does. Julia folds three or more operands from the left,
# each step in the promotion of its own two.
function _cpp_int128_operation(ctx, f, values)
    all(v -> v.T in _CPP_INT128_OPERANDS, values) || _cpp_error(ctx, "`", f, "` of ",
        Any[v.T for v in values], " is not translated yet: an Int128 operand is translated ",
        "beside Int128, Int64, Int32, UInt64, UInt32 and Bool operands")
    f === (/) && _cpp_error(ctx, "`/` of an Int128 is not translated yet; convert it with a checked `Int(x)` first")
    length(values) > 2 && return _cpp_call(ctx, f, Any[_cpp_call(ctx, f, Any[values[1], values[2]]), values[3:length(values)::Int]...])
    _cpp_int128!(ctx)
    T = Base.promote_op(f, (v.T for v in values)...)
    if f in (+, -, *)
        length(values) == 1 && return _CppValue("rk_cpp::subtract_int128(0, $(only(values).code))", T)
        name = f === (+) ? "add" : f === (-) ? "subtract" : "multiply"
        return _CppValue("rk_cpp::$(name)_int128($(values[1].code), $(values[2].code))", T)
    end
    op = f === xor ? "^" : string(nameof(f))
    _CppValue("(" * values[1].code * " " * op * " " * values[2].code * ")", T)
end

# `T(x)` with an Int128 on either side. Every integer and Bool is a value of
# Int128; the other way, a value outside T is Julia's InexactError.
function _cpp_int128_conversion(ctx, T, value)
    value.T === T && return value
    if T === Int128
        value.T in _CPP_INT128_OPERANDS || _cpp_error(ctx, "Int128(::", value.T, ") is not translated yet; ",
            "Int128 of an Int64, Int32, UInt64, UInt32 or Bool is")
        _cpp_int128!(ctx)
        return _CppValue("static_cast<rk_cpp::int128>($(value.code))", Int128)
    end
    T in (_CPP_INTEGER_TYPES..., Bool) || _cpp_error(ctx, T, "(::Int128) is not translated yet; ",
        "an Int128 converts to Int64, Int32, UInt64, UInt32 or Bool")
    _cpp_int128!(ctx)
    _CppValue("rk_cpp::convert_int128<$(_cpp_type(T))>($(value.code))", T)
end

# `rk_cpp::add<T>` and its kin: Julia's wrapping integer arithmetic in `T`.
function _cpp_integer_arithmetic(ctx, operation, T, a, b)
    T === Int128 || return "rk_cpp::$operation<$(_cpp_type(T))>($a, $b)"
    _cpp_int128!(ctx)
    "rk_cpp::$(operation)_int128($a, $b)"
end

# Int128 is a scalar of the generated code, not an element of its storage:
# the runtime's arrays, reductions and tables are templates over the types
# libstdc++ counts as integral.
_cpp_int128_contained(T) = T === Int128 ||
    (isconcretetype(T) && T <: Union{Tuple,NamedTuple} && any(_cpp_int128_contained, fieldtypes(T)))
_cpp_int128_element(T) = throw(CppEmissionError("`$T` is not translated: Int128 is translated as a scalar " *
    "local, operand and argument, not as an element of an array or a table"))

# The entry ABI carries none: a binding language has no 128-bit integer.
_cpp_int128_port(ctx, T, label) = _cpp_int128_contained(T) || (T isa DataType && T <: AbstractArray &&
    _cpp_int128_contained(eltype(T))) ? _cpp_error(ctx, "`", label, "` of type ", T, " does not cross the ",
    "entry ABI: Int128 is translated as an internal scalar only; convert it with a checked `Int(x)` first") : nothing
