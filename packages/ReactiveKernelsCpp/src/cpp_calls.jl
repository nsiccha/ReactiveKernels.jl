# Base, LinearAlgebra and LogExpFunctions calls of ordinary kernels that have
# no single C++ library counterpart, translated with Julia's semantics:
# `dot` and products of real vectors and matrices, a lazily transposed vector,
# Base arithmetic with vector operands, integer shifts, `div`, `isodd` and
# `iseven`, `oftype` and `convert`, LogExpFunctions' `log1pexp`, `logaddexp`
# and `logsumexp`, and what the stable rewrites' helpers call (`_rw_float`,
# `_rk_logsumexp`; `stable_rewrites.jl`).
#
# The loops and branchy formulas are recorded Julia source (`@_record_source`)
# lowered like any recipe source, so both runtimes keep their bounds, shape
# and error handling, and an AD compiler differentiates ordinary loops and
# lazy conditionals. `_cpp_call` asks `_cpp_library_call` before its scalar
# arithmetic, which would otherwise pass array operands to C++ operators the
# runtime does not define.

# `transpose(x)` or `adjoint(x)` (`wrapper`) of a real vector: the vector
# itself, read as a row. Julia's wrapper shares the vector's memory; this keeps
# the vector's code and ownership, or its place among a called function's
# parameters (`_cpp_lift`). `cpp_transposed.jl` reads, names and passes one.
struct _CppRowVector
    vector::Union{_CppValue,_CppCapture}
    wrapper::Function
end
_CppRowVector(vector) = _CppRowVector(vector, transpose)
_cpp_value(ctx, ::_CppRowVector) = _cpp_error(ctx,
    "a transposed vector has no C++ storage of its own: it is translated where it is named, passed to a ",
    "kernel or function, measured, indexed, reduced, or an operand of `*`, `vec`, `transpose`, `adjoint`, `vcat`, ",
    "`hcat` or a dotted call; to return or store it, copy it with `permutedims(x)`")

const _CPP_REAL_ELEMENTS = (Float64, Float32, Int64, Int32)

_cpp_is_array(a) = a isa _CppTransposed || (a isa _CppValue && _stored_array(a.T))
_cpp_is_vector(a) = a isa _CppValue && a.T <: AbstractVector && _stored_array(a.T)
_cpp_is_matrix(a) = a isa _CppValue && a.T <: AbstractMatrix && _stored_array(a.T)
_cpp_is_number(a) = a isa _CppValue && a.T <: Number
_cpp_operand_type(a) = a isa _CppTransposed ? _cpp_transposed_type(a) :
    a isa _CppLazyArray ? a.T :
    a isa _CppValue ? (a.T === _CppStepRange ? _cpp_julia_type(a.T) : a.T) : Core.Typeof(a)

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

# Dense floating-point products use the owned mathematical rule. The portable
# loop fallback is `rk_cpp::matrix_vector`: the same
# sums in the same order, one shape check, then loops over the storage. The
# recorded loop checks every element access and the error status; on EpiNow2's
# density at t = 761 its 760 x 760 product took 88% of the time under g++ -O2
# (snag `emitted-cpp-valu-97b4fb9a`). A range operand, and the exception
# runtime, keep the recorded loop.
function _cpp_matrix_vector(ctx, m, x)
    _cpp_structure(m) == 0 || return _cpp_linalg_product(ctx, m, x)
    _cpp_matvec_supported(ctx, m, x) && return _cpp_derivative_rule_call(ctx, rk_matvec, Any[m, x])
    _cpp_real_array(ctx, "a matrix-vector product", m)
    _cpp_real_array(ctx, "a matrix-vector product", x)
    E = _cpp_product_eltype(m, x)
    if _cpp_is_portable(ctx) && !(x.T <: AbstractRange)
        push!(ctx.features, :matrix)
        m, x = _cpp_matrix_operand!(ctx, m), _cpp_matrix_operand!(ctx, x)
        out = _cpp_name!(ctx, :product)
        _cpp_line!(ctx, "auto $out = rk_cpp::matrix_vector<$(_cpp_type(E))>(rk_context, $(m.code), $(x.code));")
        return _CppValue(out, Vector{E}, true)
    end
    _cpp_call(ctx, _cpp_linear_matrix_vector, Any[m, x, _cpp_literal(ctx, zero(E))])
end

function _cpp_vector_matrix(ctx, x, m)
    _cpp_matvec_supported(ctx, m, x) && return _cpp_derivative_rule_call(ctx, rk_matvec_transpose, Any[m, x])
    _cpp_real_array(ctx, "a transposed vector times a matrix", x)
    _cpp_real_array(ctx, "a transposed vector times a matrix", m)
    _cpp_call(ctx, _cpp_linear_vector_matrix,
              Any[x, m, _cpp_literal(ctx, zero(_cpp_product_eltype(x, m)))])
end

function _cpp_transpose(ctx, f, args)
    length(args) == 1 || _cpp_error(ctx, f, " takes one operand")
    a = only(args)
    a isa _CppRowVector && return a.vector
    a isa _CppTransposedMatrix && return a.matrix
    value = _cpp_value(ctx, a)
    value.T <: Real && return value
    # A broadcast reads the stored array at every entry, so it is named once.
    # The transposed value may be read again, so no read takes its storage.
    _cpp_end_expiry!(ctx, value)
    _cpp_is_vector(value) && eltype(value.T) <: Real && return _CppRowVector(_cpp_matrix_operand!(ctx, value), f)
    _cpp_is_matrix(value) && eltype(value.T) <: Real &&
        return _CppTransposedMatrix(_cpp_matrix_operand!(ctx, value), f)
    _cpp_error(ctx, "`", f, "` of a ", value.T,
               " is not translated yet; a real number's, vector's or matrix's is")
end

function _cpp_vec(ctx, args)
    length(args) == 1 || _cpp_error(ctx, "vec takes one operand")
    a = only(args)
    a isa _CppRowVector && return a.vector
    value = _cpp_value(ctx, a)
    _cpp_is_vector(value) && return value
    value.T <: Matrix || _cpp_is_cube(value.T) || _cpp_error(ctx, "vec of a ", value.T,
        " is not translated yet; vectors, transposed vectors and dense matrices are")
    value = _cpp_matrix_operand!(ctx, value)
    _cpp_reshaped(ctx, vec, value, ["rk_cpp::length($(value.code))"])
end

# `reshape(x, dims...)` of a vector, a matrix or a cube to one, two or three dimensions, given
# apart or as one tuple (`reshape(x, size(M))`). Any sizes but the array's own
# length are Julia's `DimensionMismatch` or `ArgumentError`, status 1. One `:`
# is the length the other dimensions leave; of an empty array it is 0, as from
# Julia 1.12 on (until 1.11 a `DivideError` when the other dimension is 0 too).
function _cpp_reshape(ctx, args)
    length(args) >= 2 || _cpp_error(ctx, "`reshape` takes an array and its dimensions")
    a, dims = first(args), args[2:end]
    a isa Union{_CppRowVector,_CppTransposedMatrix} && _cpp_error(ctx,
        "`reshape` of a transposed array is not translated yet; `permutedims` copies one first")
    value = _cpp_value(ctx, a)
    # A range has no storage to share, and Julia writes none through its reshape.
    _cpp_lazy_range(value.T) && (value = _cpp_borrow(_cpp_call(ctx, collect, Any[value])))
    value.T <: Union{Vector,Matrix} || _cpp_is_cube(value.T) || _cpp_error(ctx, "`reshape` of a ", value.T,
        " is not translated yet; a vector's, a dense matrix's or a unit range's is")
    value = _cpp_matrix_operand!(ctx, value)
    if length(dims) == 1 && only(dims) isa _CppValue && only(dims).T <: Tuple
        shape = _cpp_matrix_operand!(ctx, only(dims))
        dims = Any[_CppValue("std::get<$(i-1)>($(shape.code))", fieldtype(shape.T, i)) for i in 1:fieldcount(shape.T)]
    end
    length(dims) in 1:3 || _cpp_error(ctx, "`reshape` to ", length(dims),
        " dimensions is not translated yet; one, two or three are")
    colons = findall(==(Colon()), dims)
    length(colons) <= 1 || _cpp_error(ctx, "`reshape` with more than one `:` dimension ",
        "(Julia raises a `DimensionMismatch`)")
    extents = map(dims) do d
        d === Colon() && return ""
        d isa _CppValue && d.T === Int64 || _cpp_error(ctx, "`reshape` takes `Int64` dimensions or `:`, got ",
            d isa _CppValue ? d.T : d)
        name = _cpp_name!(ctx, :reshape_extent)
        _cpp_line!(ctx, "const int64_t $name = $(d.code);")
        name
    end
    n = "rk_cpp::length($(value.code))"
    for i in colons
        others = deleteat!(copy(extents), i)
        known = isempty(others) ? "int64_t(1)" :
            foldl((a, b) -> "rk_cpp::multiply<int64_t>($a, $b)", others)
        _cpp_guard!(ctx, "$n != 0 && ($known == 0 || $n % $known != 0)", 1,
                    "std::invalid_argument(\"RK array length must be divisible by the other dimension\")")
        extents[i] = _cpp_name!(ctx, :reshape_extent)
        _cpp_line!(ctx, "const int64_t $(extents[i]) = $n == 0 ? 0 : $n / $known;")
    end
    _cpp_reshaped(ctx, reshape, value, extents)
end

# The named array `value` with `extents`, whose product the runtime checks.
# Julia's result shares the array's storage. So does the portable runtime's
# handle: a write through either name is seen through both, and only an owned
# array's handle may be written. It is never fresh storage that a later copy
# may take over. The exception runtime's arrays each hold their own storage.
# The result takes over a temporary's, which nothing else names, and copies a
# borrowed array's, an input's or a view's (`cpp_views.jl`); an array that this source may still
# write would leave one of the two stale, so it refuses as other aliases do.
function _cpp_reshaped(ctx, f, value, extents)
    E = eltype(value.T)
    rank = length(extents)
    _cpp_filled!(ctx, max(rank, ndims(value.T), 2))
    owned, code = value.owned, value.code
    if !_cpp_is_portable(ctx)
        data = ndims(value.T) > 1 ? ".data" : ""
        if code in ctx.ownership.temporaries
            code = "std::move($code$data)"
        elseif owned
            _cpp_error(ctx, "`", f, "` of an array that the source may still write shares its storage in ",
                "Julia, which the exception runtime cannot; `runtime = :portable` translates it")
        else
            code = "rk_cpp::copy($code)$data"
        end
    end
    code = "rk_cpp::$(("reshaped", "reshaped_matrix", "reshaped_cube")[rank])<$(_cpp_array_element(ctx, E))>(" *
        (_cpp_is_portable(ctx) ? "rk_context, " : "") * "$code, $(join(extents, ", ")))"
    # The exception runtime's copy of a view misses a later write to its parent.
    _cpp_is_portable(ctx) || owned ||
        _cpp_took_view!(ctx, (code,), _cpp_view_roots(ctx, value.code); copied = true)
    _CppValue(code, Array{E,rank}, owned)
end
_cpp_borrow(value) = _CppValue(value.code, value.T, _cpp_borrowed(value.T))

# `permutedims(A)`: a fresh matrix with `A[j, i]` at `(i, j)`; of a vector,
# its one-row matrix.
function _cpp_permutedims(ctx, args)
    length(args) == 1 || _cpp_error(ctx, "`permutedims` by a permutation is not translated yet; ",
        "`permutedims(A)` of a matrix or vector is")
    a = only(args)
    a isa _CppTransposedMatrix && return _cpp_call(ctx, copy, Any[a.matrix])
    row = a isa _CppRowVector
    value = row ? a.vector : _cpp_value(ctx, a)
    if _cpp_is_vector(value)
        fresh = _cpp_call(ctx, _cpp_lazy_range(value.T) ? collect : copy, Any[value])
        fresh = _cpp_argument!(ctx, fresh, false)
        n = "rk_cpp::length($(fresh.code))"
        return _cpp_reshaped(ctx, permutedims, fresh, row ? [n, "int64_t(1)"] : ["int64_t(1)", n])
    end
    value.T <: AbstractMatrix && eltype(value.T) <: Number || _cpp_error(ctx, "`permutedims` of a ", value.T,
        " is not translated yet; a vector's or a matrix of numbers' is")
    _cpp_call(ctx, _cpp_linear_transposed_copy, Any[value, _cpp_literal(ctx, zero(eltype(value.T)))])
end

# Base arithmetic with an array operand, with Julia's semantics: products of a
# matrix or a transposed vector with a vector or matrix; a vector scaled by a
# number (`*`, and `/` by a number), which Julia broadcasts; and sums and
# differences of equal-length vectors, which Julia broadcasts after checking
# their shapes (a length mismatch is a `DimensionMismatch`, status 1).
# Other overloads use their registered Julia source. Without that source,
# they are refused instead of applying an undefined C++ operator.
function _cpp_array_arithmetic(ctx, f, args)
    if f === (*) && length(args) == 2
        a, b = args
        _cpp_is_vector(a) && b isa _CppRowVector && return _cpp_outer_product(ctx, a, b.vector)
        _cpp_is_matrix(a) && _cpp_is_vector(b) && return _cpp_matrix_vector(ctx, a, b)
        (_cpp_is_matrix(a) || a isa _CppTransposedMatrix) &&
            (_cpp_is_vector(b) || _cpp_is_matrix(b) || b isa _CppTransposedMatrix) &&
            return _cpp_linalg_product(ctx, a, b)
        if a isa _CppRowVector
            _cpp_is_matrix(b) && return _cpp_transposed_of(a, _cpp_vector_matrix(ctx, a.vector, b))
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
    source = _cpp_source_call(ctx, f, args, Pair{Symbol,Any}[])
    source === nothing || return source
    _cpp_error(ctx, "`", f, "` with operands of types ", Any[_cpp_operand_type(a) for a in args],
        " is not translated yet. Products of a matrix, a transposed matrix or a transposed vector",
        " with a vector or matrix, vectors scaled by a number, and sums and differences of vectors are;",
        " write other elementwise arithmetic with dotted operators")
end

# Julia's shifts of an integer: a count at or beyond the width shifts every
# bit out (`<<` and `>>>` give 0, `>>` the sign, which is 0 for an unsigned
# integer), and a negative count shifts the other way. `>>>` shifts in zeros
# whatever the sign. Unsigned arithmetic keeps every case defined in C++17;
# the result's conversion back wraps as `add` does.
_cpp_shift_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_SHIFT_HPP
#define REACTIVEKERNELS_CPP_SHIFT_HPP
namespace rk_cpp {
template<class N> bool negative_count(N n) {
  if constexpr (std::is_signed<N>::value) return n < 0;
  else return false;
}
template<class T> T shift_left_by(T x, uint64_t k) {
  using U = typename std::make_unsigned<T>::type;
  return k >= sizeof(T) * 8 ? T(0) : static_cast<T>(static_cast<U>(static_cast<U>(x) << k));
}
template<class T> T shift_right_by(T x, uint64_t k) {
  if constexpr (std::is_signed<T>::value) {
    if (k >= sizeof(T) * 8) k = sizeof(T) * 8 - 1;
    return x < 0 ? static_cast<T>(~(~x >> k)) : static_cast<T>(x >> k);
  } else {
    return k >= sizeof(T) * 8 ? T(0) : static_cast<T>(x >> k);
  }
}
template<class T> T shift_right_logical_by(T x, uint64_t k) {
  using U = typename std::make_unsigned<T>::type;
  return k >= sizeof(T) * 8 ? T(0) : static_cast<T>(static_cast<U>(x) >> k);
}
template<class T, class N> T shift_left(T x, N n) {
  return !negative_count(n) ? shift_left_by(x, static_cast<uint64_t>(n))
                            : shift_right_by(x, uint64_t(0) - static_cast<uint64_t>(n));
}
template<class T, class N> T shift_right(T x, N n) {
  return !negative_count(n) ? shift_right_by(x, static_cast<uint64_t>(n))
                            : shift_left_by(x, uint64_t(0) - static_cast<uint64_t>(n));
}
template<class T, class N> T shift_right_logical(T x, N n) {
  return !negative_count(n) ? shift_right_logical_by(x, static_cast<uint64_t>(n))
                            : shift_left_by(x, uint64_t(0) - static_cast<uint64_t>(n));
}
}
#endif
"""

function _cpp_shift(ctx, f, args)
    length(args) == 2 || _cpp_error(ctx, "`", f, "` takes two operands")
    x, n = _cpp_value.(Ref(ctx), args)
    x.T in _CPP_INTEGER_TYPES && n.T in _CPP_INTEGER_TYPES || _cpp_error(ctx,
        "`", f, "` is translated for Int64, Int32, UInt64 or UInt32 operands, got ", Any[x.T, n.T])
    get!(ctx.helpers.cache, :shift_runtime) do
        push!(ctx.helpers.definitions, _cpp_shift_runtime())
        true
    end
    name = f === (<<) ? "shift_left" : f === (>>) ? "shift_right" : "shift_right_logical"
    _CppValue("rk_cpp::$name<$(_cpp_type(x.T))>($(x.code), $(n.code))", x.T)
end

# How many bits of an integer are set or clear, in all or before the first one
# that is not, as Julia counts them: over the bits of the type, the sign's
# included. `u & ~(u + 1)` keeps the set bits below the lowest clear one.
_cpp_bit_count_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_BIT_COUNT_HPP
#define REACTIVEKERNELS_CPP_BIT_COUNT_HPP
namespace rk_cpp {
template<class T> int64_t count_ones(T x) {
  uint64_t v = static_cast<typename std::make_unsigned<T>::type>(x);
  v -= (v >> 1) & uint64_t(0x5555555555555555);
  v = (v & uint64_t(0x3333333333333333)) + ((v >> 2) & uint64_t(0x3333333333333333));
  v = (v + (v >> 4)) & uint64_t(0x0f0f0f0f0f0f0f0f);
  return static_cast<int64_t>((v * uint64_t(0x0101010101010101)) >> 56);
}
template<class T> int64_t count_zeros(T x) {
  return static_cast<int64_t>(sizeof(T) * 8) - count_ones(x);
}
template<class T> int64_t trailing_ones(T x) {
  using U = typename std::make_unsigned<T>::type;
  const U u = static_cast<U>(x);
  return count_ones(static_cast<U>(u & ~(u + 1)));
}
template<class T> int64_t trailing_zeros(T x) {
  return trailing_ones(static_cast<T>(~x));
}
}
#endif
"""

function _cpp_bit_count(ctx, f, args)
    x = length(args) == 1 ? _cpp_value(ctx, only(args)) : _cpp_error(ctx, "`", f, "` takes one operand")
    x.T in _CPP_INTEGER_TYPES || _cpp_error(ctx,
        "`", f, "` is translated for an Int64, Int32, UInt64 or UInt32 operand, got ", x.T)
    get!(ctx.helpers.cache, :bit_count_runtime) do
        push!(ctx.helpers.definitions, _cpp_bit_count_runtime())
        true
    end
    _CppValue("rk_cpp::$(nameof(f))<$(_cpp_type(x.T))>($(x.code))", Int)
end

# Whether integer operands mix signed and unsigned types. Julia's arithmetic
# on them wraps in the promoted type, as C++'s does, but its comparisons are
# exact and its `div`, `rem`, `min` and `max` follow their own rules.
_cpp_mixed_signedness(values) = any(v -> v.T <: Signed, values) && any(v -> v.T <: Unsigned, values)

# Comparisons of a signed with an unsigned integer compare their values, as
# Julia's do (`-1 < 0x01`), where C++ would first convert the signed operand
# to unsigned; so do those of an integer with a float (below).
_cpp_mixed_comparison_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_MIXED_COMPARISON_HPP
#define REACTIVEKERNELS_CPP_MIXED_COMPARISON_HPP
namespace rk_cpp {
template<class A, class B> bool integer_less(A a, B b) {
  if constexpr (std::is_signed<A>::value == std::is_signed<B>::value) return a < b;
  else if constexpr (std::is_signed<A>::value)
    return a < 0 || static_cast<typename std::make_unsigned<A>::type>(a) < b;
  else return b >= 0 && a < static_cast<typename std::make_unsigned<B>::type>(b);
}
template<class A, class B> bool integer_equal(A a, B b) {
  if constexpr (std::is_signed<A>::value == std::is_signed<B>::value) return a == b;
  else if constexpr (std::is_signed<A>::value)
    return a >= 0 && static_cast<typename std::make_unsigned<A>::type>(a) == b;
  else return b >= 0 && a == static_cast<typename std::make_unsigned<B>::type>(b);
}
// The order of the integer i and the float f by value, as Julia compares
// them: -1, 0 or 1, and 2 when f is NaN. I's bounds are 0 or minus a power
// of two, and a power of two above its maximum, all exact in F; a float
// between them truncates to a value of I.
template<class I, class F> int integer_float_order(I i, F f) {
  if (std::isnan(f)) return 2;
  const F lower = static_cast<F>(std::numeric_limits<I>::min());
  const F upper = static_cast<F>(std::numeric_limits<I>::max() / 2 + 1) * F(2);
  if (f < lower) return 1;
  if (f >= upper) return -1;
  const F t = std::trunc(f);
  const I n = static_cast<I>(t);
  if (i != n) return i < n ? -1 : 1;
  return f > t ? -1 : f < t ? 1 : 0;
}
// `i op f` for op 0 to 5: <, <=, >, >=, ==, !=.
template<class I, class F> bool integer_float_compare(I i, F f, int op) {
  const int o = integer_float_order(i, f);
  switch (op) {
    case 0: return o == -1;
    case 1: return o == -1 || o == 0;
    case 2: return o == 1;
    case 3: return o == 0 || o == 1;
    case 4: return o == 0;
    default: return o != 0;
  }
}
}
#endif
"""

function _cpp_irrational_call(ctx, operation, args)
    if operation in (+, *) && length(args) > 2
        return foldl((left, right) -> _cpp_call(ctx, operation, Any[left, right]), args)
    end
    length(args) == 2 || return nothing
    left, right = args
    first_constant = left isa AbstractIrrational
    constant, other = first_constant ? (left, right) : (right, left)
    if operation in (+, -, *, /)
        other_type = _cpp_operand_type(other)
        scalar = other_type <: AbstractArray ? eltype(other_type) : other_type
        scalar <: Real || return nothing
        target = promote_type(typeof(constant), scalar)
        target in (Float32, Float64) || return nothing
        operands = Any[arg isa AbstractIrrational ? _cpp_literal(ctx, target(arg)) : arg for arg in args]
        return _cpp_call(ctx, operation, operands)
    end
    operation in (<, <=, >, >=, ==, !=, isequal, isless) || return nothing
    other isa AbstractIrrational && return _cpp_literal(ctx, operation(left, right))
    other isa _CppValue && other.T in (Float32, Float64) || return nothing
    if operation in (==, !=, isequal)
        return _CppValue("(static_cast<void>($(other.code)), $(operation === (!=)))", Bool)
    end
    constant_less = xor(first_constant, operation in (>, >=))
    bound = _cpp_literal(ctx, other.T(constant, constant_less ? RoundDown : RoundUp))
    operands = constant_less ? Any[bound, other] : Any[other, bound]
    _cpp_call(ctx, operation === isless ? isless : (<), operands)
end

function _cpp_mixed_comparison(ctx, f, values)
    f in (<, <=, >, >=, ==, !=) && length(values) == 2 || return nothing
    # Julia's `==` of a `Symbol` and a value of another type is `===`: false,
    # also of a string, though C++ holds both as text.
    if f in (==, !=) && count(v -> v.T === Symbol, values) == 1 && !any(_cpp_is_bottom, values)
        foreach(v -> _cpp_evaluated!(ctx, v), values)
        return _cpp_static_bool(f === (!=))
    end
    _cpp_mixed_signedness(values) || return _cpp_integer_float_comparison(ctx, f, values)
    _cpp_mixed_comparison_helpers!(ctx)
    a, b = (v.code for v in values)
    code = f === (<) ? "rk_cpp::integer_less($a, $b)" :
           f === (>) ? "rk_cpp::integer_less($b, $a)" :
           f === (<=) ? "(!rk_cpp::integer_less($b, $a))" :
           f === (>=) ? "(!rk_cpp::integer_less($a, $b))" :
           f === (==) ? "rk_cpp::integer_equal($a, $b)" : "(!rk_cpp::integer_equal($a, $b))"
    _CppValue(code, Bool)
end
_cpp_mixed_comparison_helpers!(ctx) = get!(ctx.helpers.cache, :mixed_comparison_runtime) do
    push!(ctx.helpers.definitions, _cpp_mixed_comparison_runtime())
    true
end

# Julia compares an integer with a float by value (`typemax(Int64) < 2.0^63`),
# where C++ first rounds the integer to the float. The two agree when the
# float type holds every value of the integer type (a 32-bit integer and a
# Float64), or when the integer is a literal it holds; other pairs compare
# through `integer_float_order`.
function _cpp_integer_float_comparison(ctx, f, values)
    a, b = values
    integer, float = a.T <: AbstractFloat ? (b, a) : (a, b)
    integer.T in _CPP_INTEGER_TYPES && float.T in (Float64, Float32) || return nothing
    digits = float.T === Float64 ? 53 : 24
    8 * sizeof(integer.T) - (integer.T <: Signed) <= digits && return nothing
    lit = integer.literal
    if lit === nothing
        matched = match(r"^u?int(?:32|64)_t\((-?[0-9]+)U?(?:LL)?\)$", integer.code)
        matched === nothing || (lit = parse(Int128, matched[1]))
    end
    lit === nothing || abs(Int128(lit)) > Int128(2)^digits || return nothing
    _cpp_mixed_comparison_helpers!(ctx)
    # With the float first, the comparison reads the order the other way.
    g = integer === a ? f : f === (<) ? (>) : f === (>) ? (<) : f === (<=) ? (>=) : f === (>=) ? (<=) : f
    op = findfirst(h -> h === g, (<, <=, >, >=, ==, !=)) - 1
    _CppValue("rk_cpp::integer_float_compare($(integer.code), $(float.code), $op)", Bool)
end

# Integer `div` and `rem`, truncated toward zero as C++ integer division is.
# Julia's `DivideError` (a zero divisor, or for `div` the minimum divided by
# -1) is a math domain error, status 4; `rem` of the minimum by -1 is 0.
# Julia divides a signed by an unsigned integer by its own rules, which are
# not translated.
function _cpp_integer_division(ctx, f, args)
    length(args) == 2 || _cpp_error(ctx, f, " with ", length(args),
        " operands is not translated yet; the two-operand form is")
    a, b = _cpp_value.(Ref(ctx), args)
    a.T in _CPP_INTEGER_TYPES && b.T in _CPP_INTEGER_TYPES || _cpp_error(ctx,
        f, " is translated for Int64, Int32, UInt64 or UInt32 operands, got ", Any[a.T, b.T])
    _cpp_mixed_signedness((a, b)) && _cpp_error(ctx, f, " of a signed and an unsigned integer",
        " is not translated yet; convert the operands to one integer type first")
    T = promote_type(a.T, b.T)
    type = _cpp_type(T)
    names = String[]
    for value in (a, b)
        name = _cpp_name!(ctx, :div_operand)
        _cpp_line!(ctx, "$type $name = $(value.code);")
        push!(names, name)
    end
    x, y = names
    overflow = T <: Signed && f in (div, fld, cld) ? " || ($x == std::numeric_limits<$type>::min() && $y == -1)" : ""
    _cpp_guard!(ctx, "$y == 0$overflow", 4, "std::domain_error(\"RK integer division\")")
    f === div && return _CppValue("($x / $y)", T)
    f === rem && return T <: Signed ? _CppValue("($y == -1 ? $type(0) : $x % $y)", T) : _CppValue("($x % $y)", T)
    _cpp_rounded_division(ctx, f, T, x, y)
end

# Julia's `fld`, `cld`, `mod` and `mod1` of integers, from the truncated
# quotient and remainder as Base derives them (`div(x, y, RoundDown)`,
# `div(x, y, RoundUp)`, `mod`, `mod1`): the quotient one lower where the
# division is inexact and the operands' signs differ, one higher where it is
# inexact and they agree; the remainder moved by `y` where it is nonzero and
# its sign differs from `y`'s (`mod(x, -1)` is 0), and `mod1`'s `y` in place of
# a zero `mod`. `x` and `y` name the operands, `y` already checked nonzero.
function _cpp_rounded_division(ctx, f, T, x, y)
    type = _cpp_type(T)
    signed = T <: Signed
    if f in (fld, cld)
        d = _cpp_name!(ctx, :quotient)
        _cpp_line!(ctx, "const $type $d = $x / $y;")
        inexact = "$d * $y != $x"
        f === fld && return _CppValue(signed ? "($d - $type((($x < 0) != ($y < 0)) && $inexact))" : d, T)
        return _CppValue(signed ? "($d + $type((($x > 0) == ($y > 0)) && $inexact))" : "($d + $type($inexact))", T)
    end
    m = _cpp_name!(ctx, :modulus)
    if signed
        r = _cpp_name!(ctx, :remainder)
        _cpp_line!(ctx, "const $type $r = $y == -1 ? $type(0) : $x % $y;")
        _cpp_line!(ctx, "const $type $m = $r != 0 && (($r < 0) != ($y < 0)) ? $type($r + $y) : $r;")
    else
        _cpp_line!(ctx, "const $type $m = $x % $y;")
    end
    f === mod && return _CppValue(m, T)
    _CppValue("($m == 0 ? $y : $m)", T)
end

# `rem(x, T)`, also spelled `x % T`, converts the integer `x` to the integer
# type `T` modulo its width, without a check: C++'s conversion to an unsigned
# type, and GCC's and Clang's to a signed one. `x % Bool` is its lowest bit.
# `unsigned(x)` and `signed(x)` are such a conversion to the same width.
function _cpp_wrapping_conversion(ctx, f, x, T)
    value = _cpp_value(ctx, x)
    value.T in _CPP_INTEGER_TYPES || value.T === Bool || _cpp_error(ctx,
        f, " of a ", value.T, " is translated for an integer operand, not yet for this one")
    T === Bool && return _CppValue("(($(value.code) & 1) != 0)", Bool)
    T in _CPP_INTEGER_TYPES || _cpp_error(ctx, "conversion of an integer to ", T, " modulo its width",
        " is translated for Int64, Int32, UInt64 or UInt32, not yet for this type")
    value.T === T && return value
    _CppValue("static_cast<$(_cpp_type(T))>($(value.code))", T)
end
# `mod(x, T)` of an integer is `rem(x, T)`.
function _cpp_rem(ctx, f, args)
    length(args) == 2 && args[2] isa Type && return _cpp_wrapping_conversion(ctx, f, args[1], args[2])
    _cpp_integer_division(ctx, f, args)
end
function _cpp_signedness(ctx, f, args)
    length(args) == 1 || _cpp_error(ctx, "`", f, "` takes one operand")
    value = _cpp_value(ctx, only(args))
    value.T in _CPP_INTEGER_TYPES || _cpp_error(ctx,
        "`", f, "` is translated for Int64, Int32, UInt64 or UInt32 operands, got ", value.T)
    _cpp_wrapping_conversion(ctx, f, value, f(value.T))
end

function _cpp_parity(ctx, f, args)
    length(args) == 1 || _cpp_error(ctx, "`", f, "` takes one operand")
    value = _cpp_value(ctx, only(args))
    value.T in (_CPP_INTEGER_TYPES..., Bool) || _cpp_error(ctx,
        "`", f, "` is translated for Int64, Int32, UInt64, UInt32 or Bool operands, got ", value.T)
    _CppValue("(($(value.code) & 1) $(f === isodd ? "!=" : "==") 0)", Bool)
end

# `oftype(x, y)` is `convert(typeof(x), y)`: the typed conversion of `y`,
# including its checked integer conversion. Like `zero(x)`, it reads only the
# type of `x`.
function _cpp_oftype(ctx, args)
    length(args) == 2 || _cpp_error(ctx, "oftype takes two operands")
    x, y = _cpp_value.(Ref(ctx), args)
    T = x.T
    T in _CPP_SCALAR_TYPES && y.T in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "oftype is translated for scalar Float64, Float32, Int64, Int32, UInt64, UInt32 or Bool",
                   " operands, got ", Any[x.T, y.T])
    y.T === T ? y : _cpp_call(ctx, T, Any[y])
end

# `convert(T, y)` of a scalar to a scalar type: the typed conversion `oftype`
# makes, including its checked integer conversion. A stable form converts its
# value to the float type its literal composition gives (`_rw_float`).
function _cpp_convert(ctx, args)
    length(args) == 2 && args[1] isa Type || _cpp_error(ctx, "convert takes a type and a value")
    T, y = args[1], _cpp_value(ctx, args[2])
    T in _CPP_SCALAR_TYPES && y.T in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "convert is translated for scalar Float64, Float32, Int64, Int32, UInt64, UInt32 or Bool",
                   " types, got ", Any[T, y.T])
    y.T === T ? y : _cpp_call(ctx, T, Any[y])
end

# `_rw_float(xs...)` (`stable_rewrites.jl`): the float type of the operands'
# promotion, the type a stable form's literal composition computes in. Like
# `eltype`, it reads only the operands' types; its operands are already
# evaluated, in order.
function _cpp_rw_float(ctx, args)
    types = _cpp_argtypes(args)
    all(T -> T in _CPP_SCALAR_TYPES, types) || _cpp_error(ctx,
        "the float type of a stable form is translated for scalar operands, got ", types)
    float(promote_type(types...))
end

# LogExpFunctions' `logsumexp(x)` and `_rk_logsumexp(x)` (`stable_rewrites.jl`),
# the log-sum-exp a stable rewrite computes `log(sum(exp.(x)))` as, over the
# entries of an array in the float type of `lowest`: `lowest` (`-Inf`) for no
# entries, the maximum when that is not finite (a NaN entry propagates, as the
# library's does), else the first maximum plus `log1p` of the sum of every
# other entry's exponential shifted by it. The maximum's own term, a one, stays
# out of that sum, as the library and `jax_source` keep it, so a value near
# zero keeps its digits: `logsumexp([0.0, -40.0])` is 4.2e-18, where the
# logarithm of `1 + exp(-40.0)` is 0. The derivative is the softmax at a tie
# too, and 0 when every entry is `-Inf`.
@_record_source function _cpp_logsumexp_float(x, lowest)
    m = lowest
    top = 0
    n = length(x)
    for i in 1:n
        v = oftype(lowest, x[i])
        if !isnan(m) && (isnan(v) || v > m)
            m = v
            top = i
        end
    end
    result = m
    if isfinite(m)
        rest = zero(m)
        for i in 1:n
            if i != top
                rest += exp(oftype(lowest, x[i]) - m)
            end
        end
        result = m + log1p(rest)
    end
    return result
end
# `logsumexp(A; dims = d)` of a matrix: each column's (`d == 1`) or row's
# (`d == 2`) log-sum-exp, in a matrix with one row or one column.
@_record_source function _cpp_logsumexp_columns(A, lowest)
    cols = size(A, 2)
    out = fill(lowest, 1, cols)
    for j in 1:cols
        out[1, j] = _cpp_logsumexp_float(A[:, j], lowest)
    end
    return out
end
@_record_source function _cpp_logsumexp_rows(A, lowest)
    rows = size(A, 1)
    out = fill(lowest, rows, 1)
    for i in 1:rows
        out[i, 1] = _cpp_logsumexp_float(A[i, :], lowest)
    end
    return out
end

# `f(x)` for either function of a vector, matrix or range of real numbers, or
# of a tuple of them, which is the vector of its entries in their promoted
# float type.
function _cpp_logsumexp(ctx, f, args)
    length(args) == 1 || _cpp_error(ctx, "`", f, "` takes one operand")
    x = _cpp_value(ctx, only(args))
    if x.T <: Tuple
        types = fieldtypes(x.T)
        !isempty(types) && all(T -> T in _CPP_SCALAR_TYPES, types) || _cpp_error(ctx,
            "`", f, "` over a ", x.T, " is not translated yet; over a tuple of numbers it is")
        entries = Any[_cpp_call(ctx, getindex, Any[x, _cpp_literal(ctx, i)]) for i in eachindex(types)]
        x = _cpp_vector_of(ctx, entries, float(promote_type(types...)))
    end
    _cpp_reduced_collection(ctx, f, x) || return nothing
    _cpp_call(ctx, _cpp_logsumexp_float, Any[x, _cpp_literal(ctx, float(eltype(x.T))(-Inf))])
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

# The graph's gathers (core.jl): `_readonly_gather(v, I)`, a read-only view of
# `v[I]` natively, as RKPPL reads `b[rows]`; `_readonly_gather_runs`, the same
# gather with the index runs a binding found in `I` (only a cell plan reads
# them); and `_gather_copy(v, I)`, a fresh copy. At one integer position each
# is that entry. A vector of positions is `_cpp_gather`'s copy, borrowed for
# the read-only two, and a unit range of a read-only one is `view(v, a:b)`.
function _cpp_gather_call(ctx, f, args)
    length(args) == (f === _readonly_gather_runs ? 3 : 2) || _cpp_error(ctx,
        "`", f, "` takes ", f === _readonly_gather_runs ? "three" : "two", " operands")
    # A value computed by rows is read at one row, as `x[i]` of it is.
    args[1] isa _CppCellRows && return _cpp_cell_read(ctx, args[1], _cpp_value(ctx, args[2]))
    array, index = _cpp_value(ctx, args[1]), _cpp_value(ctx, args[2])
    readonly = f !== _gather_copy
    _cpp_is_gather_index(index) && return _cpp_gather(ctx, array, index; owned = !readonly)
    _cpp_is_array_index(index) && _cpp_error(ctx,
        "`", f, "` at a ", index.T, " is not translated; at integer positions it is")
    readonly && index.T <: AbstractUnitRange && return _cpp_view(ctx, Any[array, index])
    _cpp_call(ctx, getindex, Any[array, index])
end

# LogExpFunctions' `loglogistic(x) = -log1pexp(-float(x))` and
# `log1mlogistic(x) = -log1pexp(x)`, as the library defines them: the
# logarithm of the logistic function and of its complement, which the stable
# rewrites compute `log(logistic(x))`, `log(1 / (1 + exp(-x)))` and their
# complements as.
function _cpp_log_logistic(ctx, f, args)
    length(args) == 1 || _cpp_error(ctx, "`", f, "` takes one operand")
    x = _cpp_value(ctx, only(args))
    f === LogExpFunctions.loglogistic && (x = _cpp_call(ctx, -, Any[_cpp_call(ctx, float, Any[x])]))
    _cpp_call(ctx, -, Any[_cpp_log1pexp(ctx, Any[x])])
end

# Both `logaddexp`s: LogExpFunctions' and RK's tie-exact one
# (`_tie_exact_logaddexp`, which the stable form of `log(exp(a) + exp(b))`
# computes), whose values and derivatives `_cpp_logaddexp_float` gives, as
# `jax_source` translates both to one `_rk_logaddexp`.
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

# Keep the library's floating-point formulas, including its rounded logistic
# tails and logsubexp's absolute difference (the operands may be in either order).
# These are primal sources; ordinary AD differentiates the emitted program.
@_record_source function _cpp_logistic_float(x, lower, upper)
    e = exp(x)
    return x < lower ? zero(x) : x > upper ? one(x) : e / (one(x) + e)
end

@_record_source function _cpp_logit_float(x)
    if 4 * x < 1
        return -log(inv(x) - 1)
    else
        return 2 * atanh(2 * x - 1)
    end
end

# LogExpFunctions 0.3 used this expression; besides rounding, the two releases
# differ at negative zero. Preserve the dependency selected by the consumer.
@_record_source _cpp_logit_legacy(x) = log(x / (one(x) - x))

@_record_source function _cpp_logsubexp_float(x, y)
    difference = x == y && (isfinite(x) || x < 0) ? zero(x - y) : abs(x - y)
    return max(x, y) + LogExpFunctions.log1mexp(-difference)
end

function _cpp_logexp_scalar(ctx, f, args)
    arity = f === LogExpFunctions.logsubexp ? 2 : 1
    length(args) == arity || _cpp_error(ctx, "`", f, "` takes ", arity, " operands")
    values = _cpp_value.(Ref(ctx), args)
    all(v -> v.T in (Float32, Float64), values) || _cpp_error(ctx,
        "`", f, "` is translated for Float32 or Float64 operands, got ", [v.T for v in values])
    if f === LogExpFunctions.logistic
        x = only(values)
        # Type constants, not input-dependent values, from the loaded library.
        bounds = LogExpFunctions._logistic_bounds(zero(x.T))
        return _cpp_call(ctx, _cpp_logistic_float,
            Any[x, (_cpp_literal(ctx, bound) for bound in bounds)...])
    elseif f === LogExpFunctions.logit
        implementation = Base.pkgversion(LogExpFunctions) < v"1.0" ? _cpp_logit_legacy : _cpp_logit_float
        return _cpp_call(ctx, implementation, values)
    end
    T = promote_type((v.T for v in values)...)
    _cpp_call(ctx, _cpp_logsubexp_float, _cpp_converted(ctx, T, values))
end

# The translation of one of these calls, or `nothing` for any other call.
function _cpp_library_call(ctx, f, args)
    base = _cpp_base_call(ctx, f, args)
    base === nothing || return base
    complex = _cpp_complex_call(ctx, f, args)
    complex === nothing || return complex
    linalg = _cpp_linalg_call(ctx, f, args)
    linalg === nothing || return linalg
    f === findfirst && return _cpp_findfirst(ctx, args)
    f === findall && return _cpp_findall(ctx, args)
    if f in (+, -, *, /, <, <=, >, >=, ==, !=, &, |, xor)
        any(_cpp_is_array, args) && return _cpp_array_arithmetic(ctx, f, args)
        return nothing
    end
    f === LinearAlgebra.dot && return _cpp_dot(ctx, args)
    f in (transpose, adjoint) && return _cpp_transpose(ctx, f, args)
    f === vec && return _cpp_vec(ctx, args)
    f === reshape && return _cpp_reshape(ctx, args)
    f === permutedims && return _cpp_permutedims(ctx, args)
    f in (_readonly_gather, _readonly_gather_runs, _gather_copy) && return _cpp_gather_call(ctx, f, args)
    f in (<<, >>, >>>) && return _cpp_shift(ctx, f, args)
    f in Emission.BIT_COUNTS && return _cpp_bit_count(ctx, f, args)
    f === div && return _cpp_integer_division(ctx, div, args)
    f === rem && return _cpp_rem(ctx, rem, args)
    # Of other operands (floats), these stay a recorded or provided source's.
    if f in (fld, cld, mod, mod1) && length(args) == 2 && first(args) isa _CppValue &&
       first(args).T in _CPP_INTEGER_TYPES && (f === mod && last(args) isa Type ||
                                               last(args) isa _CppValue && last(args).T in _CPP_INTEGER_TYPES)
        return f === mod ? _cpp_rem(ctx, mod, args) : _cpp_integer_division(ctx, f, args)
    end
    f in (unsigned, signed) && return _cpp_signedness(ctx, f, args)
    f in (isodd, iseven) && return _cpp_parity(ctx, f, args)
    f === oftype && return _cpp_oftype(ctx, args)
    f === convert && return _cpp_convert(ctx, args)
    f === _rw_float && return _cpp_rw_float(ctx, args)
    f in (LogExpFunctions.logsumexp, _rk_logsumexp) && return _cpp_logsumexp(ctx, f, args)
    f === LogExpFunctions.log1pexp && return _cpp_log1pexp(ctx, args)
    f === LogExpFunctions.logaddexp && return _cpp_logaddexp(ctx, args)
    f in (LogExpFunctions.logistic, LogExpFunctions.logit, LogExpFunctions.logsubexp) &&
        return _cpp_logexp_scalar(ctx, f, args)
    f === _tie_exact_logaddexp && length(args) == 2 && return _cpp_logaddexp(ctx, args)
    f in (LogExpFunctions.loglogistic, LogExpFunctions.log1mlogistic) &&
        return _cpp_log_logistic(ctx, f, args)
    nothing
end
