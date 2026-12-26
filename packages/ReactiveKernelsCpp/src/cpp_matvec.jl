# Library operations in the owned matrix-vector graph. These are primal
# lowerings; the graph supplies and the generic rule adapter emits derivatives.
_cpp_matvec_supported(ctx, A, x) = _cpp_is_portable(ctx) &&
    A isa _CppValue && x isa _CppValue && A.T <: Matrix && x.T <: Vector &&
    eltype(A.T) == eltype(x.T) && eltype(A.T) in (Float32, Float64)

function _cpp_matvec_builtin(ctx, args, transposed)
    A, x = _cpp_value.(Ref(ctx), args)
    _cpp_matvec_supported(ctx, A, x) || return transposed ?
        _cpp_linalg_product(ctx, _CppTransposedMatrix(A), x) : _cpp_matrix_vector(ctx, A, x)
    push!(ctx.features, :matrix, :matvec)
    A, x = _cpp_matrix_operand!(ctx, A), _cpp_matrix_operand!(ctx, x)
    out = _cpp_name!(ctx, :product)
    _cpp_line!(ctx, "auto $out = rk_cpp::linalg_matvec<$(transposed ? "true" : "false")>(rk_context, $(A.code), $(x.code));")
    _CppValue(out, Vector{eltype(A.T)}, true)
end
_cpp_external_call(ctx, ::typeof(_matvec_builtin), args) = _cpp_matvec_builtin(ctx, args, false)
_cpp_external_call(ctx, ::typeof(_matvec_transpose_builtin), args) = _cpp_matvec_builtin(ctx, args, true)
_cpp_external_call(ctx, ::typeof(_matvec_outer_builtin), args) = _cpp_outer_product(ctx, args...)

# The matrix products and the triangular products of the owned graphs, whose
# rules are called only where these hold.
_cpp_matmul_supported(ctx, A, B) = _cpp_is_portable(ctx) &&
    A isa _CppValue && B isa _CppValue && A.T <: Matrix && B.T <: Matrix &&
    eltype(A.T) == eltype(B.T) && eltype(A.T) in (Float32, Float64)
_cpp_triangle_supported(ctx, A, x) = A isa _CppValue && _cpp_is_triangular(A.T) &&
    _cpp_matvec_supported(ctx, _cpp_triangle_storage(A), x)
# The square matrix that stores the triangular value `A`.
_cpp_triangle_storage(A) = _CppValue(A.code, Matrix{eltype(A.T)}, A.owned)

function _cpp_matmul_builtin(ctx, args, left, right)
    A, B = (_cpp_matrix_operand!(ctx, _cpp_value(ctx, a)) for a in args)
    _cpp_matmul_supported(ctx, A, B) || _cpp_error(ctx, "internal: a product rule of ", A.T, " and ", B.T)
    push!(ctx.features, :matrix, :matvec)
    out = _cpp_name!(ctx, :product)
    _cpp_line!(ctx, "auto $out = rk_cpp::linalg_matmul<$left, $right>(rk_context, $(A.code), $(B.code));")
    _CppValue(out, Matrix{eltype(A.T)}, true)
end
_cpp_external_call(ctx, ::typeof(_matmul_builtin), args) = _cpp_matmul_builtin(ctx, args, false, false)
_cpp_external_call(ctx, ::typeof(_matmul_left_builtin), args) = _cpp_matmul_builtin(ctx, args, true, false)
_cpp_external_call(ctx, ::typeof(_matmul_right_builtin), args) = _cpp_matmul_builtin(ctx, args, false, true)

function _cpp_triangle_builtin(ctx, args, call, T)
    a, x, lower = _cpp_value.(Ref(ctx), args)
    push!(ctx.features, :matrix, :matvec)
    a, x = _cpp_matrix_operand!(ctx, a), _cpp_matrix_operand!(ctx, x)
    out = _cpp_name!(ctx, :product)
    _cpp_line!(ctx, "auto $out = rk_cpp::$call(rk_context, $(a.code), $(x.code), $(lower.code));")
    _CppValue(out, T{eltype(x.T)}, true)
end
_cpp_external_call(ctx, ::typeof(_triangle_vector_builtin), args) =
    _cpp_triangle_builtin(ctx, args, "linalg_triangle_vector<false>", Vector)
_cpp_external_call(ctx, ::typeof(_triangle_transpose_vector_builtin), args) =
    _cpp_triangle_builtin(ctx, args, "linalg_triangle_vector<true>", Vector)
_cpp_external_call(ctx, ::typeof(_triangle_outer_builtin), args) =
    _cpp_triangle_builtin(ctx, args, "linalg_triangle_outer", Matrix)

# `A * B`, `transpose(A) * B` or `A * transpose(B)` of stored matrices through
# `rule`; its vector of entries is the result's storage.
function _cpp_matmul(ctx, rule, A, B)
    A, B = _cpp_matrix_operand!(ctx, A), _cpp_matrix_operand!(ctx, B)
    rows, cols = _cpp_name!(ctx, :product_rows), _cpp_name!(ctx, :product_cols)
    _cpp_line!(ctx, "const int64_t $rows = $(_cpp_array_extent(A, rule === rk_matmul_left ? 2 : 1));")
    _cpp_line!(ctx, "const int64_t $cols = $(_cpp_array_extent(B, rule === rk_matmul_right ? 1 : 2));")
    entries = _cpp_derivative_rule_call(ctx, rule, Any[A, B, _CppValue(rows, Int64)])
    name = _cpp_name!(ctx, :product)
    _cpp_line!(ctx, "auto $name = $(entries.code);")
    _cpp_reshaped(ctx, reshape, _CppValue(name, entries.T, true), [rows, cols])
end
# A triangle, stored in the square matrix `A`, or its transpose, times `x`.
_cpp_triangle_vector(ctx, A, x, lower, transposed) = _cpp_derivative_rule_call(ctx,
    transposed ? rk_triangle_transpose_vector : rk_triangle_vector, Any[A, x, _cpp_literal(ctx, lower)])

# `LowerTriangular(A)` or `UpperTriangular(A)` written as the left operand of
# `*`, which a kernel's own step calls as `_native_mul`: a vector's product reads the triangle from `A` itself. Any other product
# reads the wrapper's value.
struct _CppTriangleOperand
    matrix::_CppValue
    wrapper::Any
end
function _cpp_triangle_wrapper(ctx, f, x)
    (f === (*) || f === _native_mul) && _cpp_is_portable(ctx) && Meta.isexpr(x, :call, 2) && !Meta.isexpr(x.args[2], (:..., :parameters, :kw)) ||
        return nothing
    x.args[1] isa Symbol && haskey(ctx.locals, x.args[1]) && return nothing
    wrapper = _cpp_module_value(ctx, x.args[1])
    wrapper === LowerTriangular || wrapper === UpperTriangular ? wrapper : nothing
end
function _cpp_triangle_operand!(ctx, wrapper, value)
    value isa _CppValue && value.T <: Matrix && eltype(value.T) in (Float32, Float64) ||
        return _cpp_call(ctx, wrapper, Any[value])
    value = _cpp_matrix_operand!(ctx, value)
    _cpp_guard!(ctx, "$(_cpp_array_extent(value, 1)) != $(_cpp_array_extent(value, 2))", 1,
                "std::invalid_argument(\"RK triangle of a matrix that is not square\")")
    _CppTriangleOperand(value, wrapper)
end
function _cpp_triangle_product(ctx, a, b)
    _cpp_matvec_supported(ctx, a.matrix, b) &&
        return _cpp_triangle_vector(ctx, a.matrix, b, a.wrapper === LowerTriangular, false)
    _cpp_call(ctx, *, Any[_cpp_call(ctx, a.wrapper, Any[a.matrix]), b])
end

@_record_source function _cpp_linear_outer(x, y, zero_value)
    result = fill(zero_value, length(x), length(y))
    for j in 1:length(y)
        for i in 1:length(x)
            result[i, j] = x[i] * y[j]
        end
    end
    result
end
function _cpp_outer_product(ctx, x, y)
    _cpp_real_array(ctx, "an outer product", x)
    _cpp_real_array(ctx, "an outer product", y)
    _cpp_call(ctx, _cpp_linear_outer, Any[x, y, _cpp_literal(ctx, zero(_cpp_product_eltype(x, y)))])
end

_cpp_matvec_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_MATVEC_HPP
#define REACTIVEKERNELS_CPP_MATVEC_HPP
#include <climits>
#if defined(RK_CPP_MATVEC_BLAS) && defined(RK_CPP_MATVEC_LOOP)
#error "Choose one RK matrix-vector backend"
#endif
#if defined(RK_CPP_MATVEC_BLAS)
#if defined(__wasm__)
#error "RK_CPP_MATVEC_BLAS requires a native CBLAS library"
#endif
#include <cblas.h>
#elif !defined(RK_CPP_MATVEC_LOOP)
/* RK_CPP_THIRD_PARTY_NOTICE
Matrix-vector products use Eigen (https://eigen.tuxfamily.org), Eigen/Core,
under the Mozilla Public License 2.0: https://mozilla.org/MPL/2.0/.
Eigen's source is available at https://gitlab.com/libeigen/eigen.
*/
#include <Eigen/Core>
#endif
namespace rk_cpp {
template<bool Transposed, class A, class X>
auto linalg_matvec(context& ctx, const A& a, const X& x) {
  using T = std::remove_cv_t<std::remove_pointer_t<decltype(a.data)>>;
  const int64_t rows = a.rows, cols = a.cols;
  const int64_t n = Transposed ? cols : rows, k = Transposed ? rows : cols;
  if (RK_CPP_UNLIKELY(ctx.error)) return array<T>{nullptr, 0};
  if (RK_CPP_UNLIKELY(x.n != k)) { ctx.error = 1; return array<T>{nullptr, 0}; }
#if defined(RK_CPP_MATVEC_LOOP)
  if constexpr (!Transposed) return matrix_vector<T>(ctx, a, x);
#endif
  auto y = filled<T>(ctx, n, T{});
  if (ctx.error || n == 0 || k == 0) return y;
#if defined(RK_CPP_MATVEC_BLAS)
  // The documented CBLAS option uses the LP64 interface. The loop retains
  // semantics for dimensions beyond that interface's range.
  if (rows <= INT_MAX && cols <= INT_MAX) {
    const auto op = Transposed ? CblasTrans : CblasNoTrans;
    if constexpr (std::is_same<T, double>::value)
      cblas_dgemv(CblasColMajor, op, int(rows), int(cols), 1.0, a.data, int(rows), x.data, 1, 0.0, y.data, 1);
    else
      cblas_sgemv(CblasColMajor, op, int(rows), int(cols), 1.0f, a.data, int(rows), x.data, 1, 0.0f, y.data, 1);
    return y;
  }
#elif !defined(RK_CPP_MATVEC_LOOP)
  using M = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using V = Eigen::Matrix<T, Eigen::Dynamic, 1>;
  Eigen::Map<const M> matrix(a.data, rows, cols);
  Eigen::Map<const V> input(x.data, k);
  Eigen::Map<V> output(y.data, n);
  if constexpr (Transposed) output.noalias() = matrix.transpose() * input;
  else output.noalias() = matrix * input;
  return y;
#endif
  if constexpr (Transposed) {
    // Independent output sums preserve each dot product's accumulation order.
    int64_t j = 0;
    for (; j + 3 < cols; j += 4) {
      T t0{}, t1{}, t2{}, t3{};
      for (int64_t i = 0; i < rows; ++i) {
        const T xi = x.data[i];
        t0 += a.data[j * rows + i] * xi;
        t1 += a.data[(j + 1) * rows + i] * xi;
        t2 += a.data[(j + 2) * rows + i] * xi;
        t3 += a.data[(j + 3) * rows + i] * xi;
      }
      y.data[j] = t0; y.data[j + 1] = t1;
      y.data[j + 2] = t2; y.data[j + 3] = t3;
    }
    for (; j < cols; ++j) {
      T total{};
      for (int64_t i = 0; i < rows; ++i) total += a.data[j * rows + i] * x.data[i];
      y.data[j] = total;
    }
  } else {
    for (int64_t j = 0; j < cols; ++j)
      for (int64_t i = 0; i < rows; ++i) y.data[i] += a.data[j * rows + i] * x.data[j];
  }
  return y;
}
// `a * b` with neither or one operand transposed.
template<bool Left, bool Right, class A, class B>
auto linalg_matmul(context& ctx, const A& a, const B& b) {
  static_assert(!(Left && Right), "one operand at most is transposed");
  using T = std::remove_cv_t<std::remove_pointer_t<decltype(a.data)>>;
  const int64_t rows = Left ? a.cols : a.rows, k = Left ? a.rows : a.cols, cols = Right ? b.rows : b.cols;
  if (RK_CPP_UNLIKELY(ctx.error)) return matrix<T>{nullptr, 0, 0};
  if (RK_CPP_UNLIKELY(k != (Right ? b.cols : b.rows))) { ctx.error = 1; return matrix<T>{nullptr, 0, 0}; }
  auto c = filled_matrix<T>(ctx, rows, cols, T{});
  if (ctx.error || rows == 0 || cols == 0 || k == 0) return c;
#if defined(RK_CPP_MATVEC_BLAS)
  if (rows <= INT_MAX && cols <= INT_MAX && k <= INT_MAX) {
    const auto left = Left ? CblasTrans : CblasNoTrans, right = Right ? CblasTrans : CblasNoTrans;
    if constexpr (std::is_same<T, double>::value)
      cblas_dgemm(CblasColMajor, left, right, int(rows), int(cols), int(k), 1.0, a.data, int(a.rows), b.data, int(b.rows), 0.0, c.data, int(rows));
    else
      cblas_sgemm(CblasColMajor, left, right, int(rows), int(cols), int(k), 1.0f, a.data, int(a.rows), b.data, int(b.rows), 0.0f, c.data, int(rows));
    return c;
  }
#elif !defined(RK_CPP_MATVEC_LOOP)
  using M = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  Eigen::Map<const M> x(a.data, a.rows, a.cols), y(b.data, b.rows, b.cols);
  Eigen::Map<M> z(c.data, rows, cols);
  if constexpr (Left) z.noalias() = x.transpose() * y;
  else if constexpr (Right) z.noalias() = x * y.transpose();
  else z.noalias() = x * y;
  return c;
#endif
  // Each entry is the sum of its products in index order from zero.
  for (int64_t j = 0; j < cols; ++j)
    if constexpr (Left) {
      for (int64_t i = 0; i < rows; ++i) {
        T total{};
        for (int64_t l = 0; l < k; ++l) total += a.data[i * k + l] * b.data[j * k + l];
        c.data[j * rows + i] = total;
      }
    } else {
      for (int64_t l = 0; l < k; ++l) {
        const T entry = b.data[Right ? l * cols + j : j * k + l];
        for (int64_t i = 0; i < rows; ++i) c.data[j * rows + i] += a.data[l * rows + i] * entry;
      }
    }
  return c;
}
// A triangle of the square matrix `a`, or its transpose, times `x`. The other
// entries of `a` are not read.
template<bool Transposed, class A, class X>
auto linalg_triangle_vector(context& ctx, const A& a, const X& x, bool lower) {
  using T = std::remove_cv_t<std::remove_pointer_t<decltype(a.data)>>;
  const int64_t n = a.rows;
  if (RK_CPP_UNLIKELY(ctx.error)) return array<T>{nullptr, 0};
  if (RK_CPP_UNLIKELY(a.cols != n || x.n != n)) { ctx.error = 1; return array<T>{nullptr, 0}; }
  auto y = filled<T>(ctx, n, T{});
  if (ctx.error || n == 0) return y;
#if defined(RK_CPP_MATVEC_BLAS)
  if (n <= INT_MAX) {
    const auto part = lower ? CblasLower : CblasUpper;
    const auto op = Transposed ? CblasTrans : CblasNoTrans;
    for (int64_t i = 0; i < n; ++i) y.data[i] = x.data[i];
    if constexpr (std::is_same<T, double>::value)
      cblas_dtrmv(CblasColMajor, part, op, CblasNonUnit, int(n), a.data, int(n), y.data, 1);
    else
      cblas_strmv(CblasColMajor, part, op, CblasNonUnit, int(n), a.data, int(n), y.data, 1);
    return y;
  }
#elif !defined(RK_CPP_MATVEC_LOOP)
  using M = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using V = Eigen::Matrix<T, Eigen::Dynamic, 1>;
  Eigen::Map<const M> matrix(a.data, n, n);
  Eigen::Map<const V> input(x.data, n);
  Eigen::Map<V> output(y.data, n);
  if constexpr (Transposed) {
    if (lower) output.noalias() = matrix.template triangularView<Eigen::Lower>().transpose() * input;
    else output.noalias() = matrix.template triangularView<Eigen::Upper>().transpose() * input;
  } else {
    if (lower) output.noalias() = matrix.template triangularView<Eigen::Lower>() * input;
    else output.noalias() = matrix.template triangularView<Eigen::Upper>() * input;
  }
  return y;
#endif
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = lower ? j : 0; i < (lower ? n : j + 1); ++i) {
      if constexpr (Transposed) y.data[j] += a.data[j * n + i] * x.data[i];
      else y.data[i] += a.data[j * n + i] * x.data[j];
    }
  return y;
}
// The named triangle of `x * transpose(y)`, zero elsewhere.
template<class X, class Y> auto linalg_triangle_outer(context& ctx, const X& x, const Y& y, bool lower) {
  using T = std::remove_cv_t<std::remove_pointer_t<decltype(x.data)>>;
  if (RK_CPP_UNLIKELY(ctx.error)) return matrix<T>{nullptr, 0, 0};
  if (RK_CPP_UNLIKELY(x.n != y.n)) { ctx.error = 1; return matrix<T>{nullptr, 0, 0}; }
  const int64_t n = x.n;
  auto result = filled_matrix<T>(ctx, n, n, T{});
  if (RK_CPP_UNLIKELY(ctx.error)) return result;
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = lower ? j : 0; i < (lower ? n : j + 1); ++i) result.data[j * n + i] = x.data[i] * y.data[j];
  return result;
}
}
#endif
"""
