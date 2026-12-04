# Dense matrix operations shared by ordinary kernels and the ODE bridge.
# A matrix operand that is read more than once is bound to a name first.
function _cpp_matrix_operand!(ctx, array)
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", array.code) && return array
    name = _cpp_name!(ctx, :matrix)
    _cpp_line!(ctx, "auto&& $name = $(array.code);")
    _CppValue(name, array.T, array.owned)
end
# `a[i, j]` and the linear `a[k]`, with `end` the extent of its own position.
function _cpp_matrix_indices(ctx, array, indices)
    length(indices) in (1, 2) || _cpp_error(ctx,
        "a matrix is indexed by a row and a column, or by one linear index")
    array = _cpp_matrix_operand!(ctx, array)
    values = Any[]
    for (d, index) in enumerate(indices)
        child = _cpp_subcontext(ctx)
        child.locals[:end] = length(indices) == 1 ?
            _CppValue("rk_cpp::length($(array.code))", Int64) :
            _CppValue("rk_cpp::size($(array.code), int64_t($d))", Int64)
        push!(values, _cpp_expr(child, index))
        append!(ctx.lines, child.lines)
    end
    array, values
end
function _cpp_matrix_ref(ctx, array, indices)
    array, values = _cpp_matrix_indices(ctx, array, indices)
    _cpp_matrix_at(ctx, array, values)
end
function _cpp_matrix_at(ctx, array, indices)
    length(indices) in (1, 2) || _cpp_error(ctx,
        "a matrix is indexed by a row and a column, or by one linear index")
    all(index -> index isa _CppValue && index.T <: Integer && index.T !== Bool, indices) ||
        _cpp_error(ctx, "a matrix slice is not translated yet; read one element by integer indices")
    _CppValue("rk_cpp::at(" * array.code * ", " * join((index.code for index in indices), ", ") * ")",
              eltype(array.T))
end
function _cpp_matrix_size(ctx, args)
    length(args) in (1, 2) || _cpp_error(ctx, "size takes an array and at most one dimension")
    array = _cpp_value(ctx, first(args))
    array.T <: AbstractMatrix || _cpp_error(ctx, "size of a ", array.T,
        " is not translated yet; `length` gives a vector's")
    if length(args) == 2
        return _CppValue("rk_cpp::size(" * array.code * ", " * _cpp_index(ctx, args[2]) * ")", Int64)
    end
    array = _cpp_matrix_operand!(ctx, array)
    _CppValue("std::make_tuple(rk_cpp::size($(array.code), int64_t(1)), rk_cpp::size($(array.code), int64_t(2)))",
              Tuple{Int64,Int64})
end


_cpp_matrix_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_MATRIX_HPP
#define REACTIVEKERNELS_CPP_MATRIX_HPP
namespace rk_cpp {
template<class T> struct matrix {
  std::vector<T> data;
  int64_t rows, cols;
  auto begin() const { return data.begin(); }
  auto end() const { return data.end(); }
};
template<class T> int64_t length(const matrix<T>& a) { return static_cast<int64_t>(a.data.size()); }
template<class T> decltype(auto) at(const matrix<T>& a, int64_t i) {
  if (i < 1 || i > length(a)) throw std::out_of_range("RK matrix index");
  return a.data[static_cast<size_t>(i - 1)];
}
template<class T> decltype(auto) at(const matrix<T>& a, int64_t i, int64_t j) {
  if (i < 1 || i > a.rows || j < 1 || j > a.cols) throw std::out_of_range("RK matrix index");
  return a.data[static_cast<size_t>((j - 1) * a.rows + (i - 1))];
}
template<class T> int64_t size(const matrix<T>& a, int64_t d) {
  if (d < 1) throw std::out_of_range("RK matrix dimension");
  return d == 1 ? a.rows : d == 2 ? a.cols : 1;
}
template<class T> decltype(auto) at(matrix<T>& a, int64_t i) {
  if (i < 1 || i > length(a)) throw std::out_of_range("RK matrix index");
  return a.data[static_cast<size_t>(i - 1)];
}
template<class T> decltype(auto) at(matrix<T>& a, int64_t i, int64_t j) {
  if (i < 1 || i > a.rows || j < 1 || j > a.cols) throw std::out_of_range("RK matrix index");
  return a.data[static_cast<size_t>((j - 1) * a.rows + i - 1)];
}
template<class T> matrix<T> filled_matrix(int64_t rows, int64_t cols, T value) {
  if (rows < 0 || cols < 0 || (rows && cols > INT64_MAX / rows))
    throw std::length_error("RK matrix dimensions");
  return {filled<T>(rows * cols, value), rows, cols};
}
template<class T> matrix<T> copy(const matrix<T>& a) { return a; }
}
#endif
"""

_cpp_portable_matrix_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_PORTABLE_MATRIX_HPP
#define REACTIVEKERNELS_CPP_PORTABLE_MATRIX_HPP
namespace rk_cpp {
// Column-major, with borrowed and call-owned handles sharing read operations.
template<class T> struct matrix;
template<class T> struct matrix_view {
  const T* data; int64_t rows, cols;
  matrix_view() : data(nullptr), rows(0), cols(0) {}
  matrix_view(const T* p, int64_t r, int64_t c) : data(p), rows(r), cols(c) {}
  matrix_view(const matrix<T>& a);
  const T* begin() const { return data; }
  const T* end() const { return rows * cols == 0 ? data : data + rows * cols; }
};
template<class T> struct matrix {
  T* data; int64_t rows, cols;
  T* begin() const { return data; }
  T* end() const { return rows * cols == 0 ? data : data + rows * cols; }
};
template<class T> matrix_view<T>::matrix_view(const matrix<T>& a) : data(a.data), rows(a.rows), cols(a.cols) {}
template<class T> int64_t length(context&, const matrix_view<T>& a) { return a.rows * a.cols; }
template<class T> int64_t length(context&, const matrix<T>& a) { return a.rows * a.cols; }
template<class T> T get(context& ctx, const matrix_view<T>& a, int64_t i) {
  if (ctx.error) return T{};
  if (i < 1 || i > a.rows * a.cols) { ctx.error = 3; return T{}; }
  return a.data[i - 1];
}
template<class T> T get(context& ctx, const matrix_view<T>& a, int64_t i, int64_t j) {
  if (ctx.error) return T{};
  if (i < 1 || i > a.rows || j < 1 || j > a.cols) { ctx.error = 3; return T{}; }
  return a.data[(j - 1) * a.rows + i - 1];
}
template<class T, class... I> T get(context& ctx, const matrix<T>& a, I... i) {
  return get(ctx, matrix_view<T>{a}, i...);
}
template<class T> int64_t size(context& ctx, const matrix_view<T>& a, int64_t d) {
  if (ctx.error) return 0;
  if (d < 1) { ctx.error = 3; return 0; }
  return d == 1 ? a.rows : d == 2 ? a.cols : 1;
}
template<class T> int64_t size(context& ctx, const matrix<T>& a, int64_t d) {
  return size(ctx, matrix_view<T>{a}, d);
}
template<class T> matrix<T> filled_matrix(context& ctx, int64_t rows, int64_t cols, T value) {
  if (ctx.error) return {};
  if (rows < 0 || cols < 0 || (rows && cols > INT64_MAX / rows)) { ctx.error = 2; return {}; }
  auto storage = filled<T>(ctx, rows * cols, value);
  return ctx.error ? matrix<T>{} : matrix<T>{storage.data, rows, cols};
}
template<class T> matrix<T> copy(context& ctx, const matrix_view<T>& a) {
  auto result = filled_matrix<T>(ctx, a.rows, a.cols, T{});
  if (!ctx.error) for (int64_t i = 0; i < a.rows * a.cols; ++i) result.data[i] = a.data[i];
  return result;
}
template<class T> matrix<T> copy(context& ctx, const matrix<T>& a) {
  return copy(ctx, matrix_view<T>{a});
}
template<class T> void store(context& ctx, const matrix<T>& a, int64_t i, T value) {
  if (ctx.error) return;
  if (i < 1 || i > a.rows * a.cols) { ctx.error = 3; return; }
  a.data[i - 1] = value;
}
template<class T> void store(context& ctx, const matrix<T>& a, int64_t i, int64_t j, T value) {
  if (ctx.error) return;
  if (i < 1 || i > a.rows || j < 1 || j > a.cols) { ctx.error = 3; return; }
  a.data[(j - 1) * a.rows + i - 1] = value;
}
}
#endif
"""
