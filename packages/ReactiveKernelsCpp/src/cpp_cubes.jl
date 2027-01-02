# Arrays with three axes in C++: `Array{T,3}` of numbers, such as the Jacobian of
# a matrix. Both runtimes hold one in column order as an `rk_cpp::cube`, a type of
# its own beside the matrix, so that no rule for matrices takes one by accident.
#
# A cube is made by `zeros`, `ones`, `fill`, `Array{T,3}(undef, …)`, a comprehension over three
# iterators, a broadcast, `copy` and `reshape`. It is read and written at three
# positions or one, and at slices, along every axis. It is a value inside a
# kernel: it cannot cross the entry of the C++ function, whose ports are numbers,
# vectors and matrices.

_cpp_is_cube(T) = T isa DataType && T <: Array && ndims(T) == 3 && eltype(T) in _CPP_SCALAR_TYPES

# Julia reads `A[i, j]` of such an array only where its third axis has extent 1.
_cpp_check_cube_positions(ctx, array, indices) = _cpp_is_cube(array.T) && length(indices) == 2 && _cpp_error(ctx,
    "an array with three axes is read and written at three positions or at one, not at two")

# The runtime's allocation of an array with `rank` axes, whose header `ctx` then needs.
function _cpp_filled!(ctx, rank)
    rank >= 2 && push!(ctx.features, :matrix)
    rank == 3 && push!(ctx.features, :cube)
    ("filled", "filled_matrix", "filled_cube")[rank]
end

# Whether an array with the axes `xs` can be stored at the axes `ls`, C++ expressions
# all: Julia's walk over both shapes (`Base.setindex_shape_check`), which matches
# axes in order, skips one of extent 1, and compares lengths once either has a
# single axis left. From Julia 1.14 on it skips none but the last ones.
function _cpp_shapes_match(xs, ls)
    product(names) = join(names, " * ")
    if VERSION >= v"1.14-" && length(xs) > 1 && length(ls) > 1
        return join((d > length(xs) ? "$(ls[d]) == 1" : d > length(ls) ? "$(xs[d]) == 1" : "$(xs[d]) == $(ls[d])"
                     for d in 1:max(length(xs), length(ls))), " && ")
    end
    length(xs) == 1 || length(ls) == 1 ? "$(product(xs)) == $(product(ls))" :
        "$(xs[1]) == $(ls[1]) ? $(_cpp_shapes_match(xs[2:end], ls[2:end])) : " *
        "$(xs[1]) == 1 ? $(_cpp_shapes_match(xs[2:end], ls)) : " *
        "$(ls[1]) == 1 ? $(_cpp_shapes_match(xs, ls[2:end])) : false"
end

# What both runtimes say in the same words.
const _CPP_CUBE_FITS = raw"""
// Whether an array of `n` elements has these extents, decided before their
// product can overflow.
inline bool cube_fits(int64_t n, int64_t rows, int64_t cols, int64_t slices) {
  if (rows < 0 || cols < 0 || slices < 0) return false;
  if (rows == 0 || cols == 0 || slices == 0) return n == 0;
  return cols <= INT64_MAX / rows && slices <= INT64_MAX / (rows * cols) && rows * cols * slices == n;
}
// The number of elements, or -1 where the extents have none.
inline int64_t cube_length(int64_t rows, int64_t cols, int64_t slices) {
  if (rows < 0 || cols < 0 || slices < 0) return -1;
  if (rows == 0 || cols == 0 || slices == 0) return 0;
  return cols > INT64_MAX / rows || slices > INT64_MAX / (rows * cols) ? -1 : rows * cols * slices;
}
// The number of elements of an array that has these extents. Where one is 0, the
// product of the other two may leave int64_t, so it is taken modulo 2^64.
inline int64_t cube_count(int64_t rows, int64_t cols, int64_t slices) {
  return static_cast<int64_t>(static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * static_cast<uint64_t>(slices));
}
"""

_cpp_cube_runtime(portable) = "#ifndef REACTIVEKERNELS_CPP_CUBE_HPP\n#define REACTIVEKERNELS_CPP_CUBE_HPP\n" *
    "namespace rk_cpp {\n// An array with three axes, its elements in column order.\n" * _CPP_CUBE_FITS *
    (portable ? _CPP_PORTABLE_CUBE : _CPP_CUBE) * "}\n#endif\n"

const _CPP_CUBE = raw"""
template<class T> struct cube {
  std::vector<T> data;
  int64_t rows, cols, slices;
  auto begin() const { return data.begin(); }
  auto end() const { return data.end(); }
};
template<class T> int64_t length(const cube<T>& a) { return static_cast<int64_t>(a.data.size()); }
template<class T> const T* data_of(const cube<T>& a) { return a.data.data(); }
template<class T> size_t cube_position(const cube<T>& a, int64_t i) {
  if (i < 1 || i > length(a)) throw std::out_of_range("RK array index");
  return static_cast<size_t>(i - 1);
}
template<class T> size_t cube_position(const cube<T>& a, int64_t i, int64_t j, int64_t k) {
  if (i < 1 || i > a.rows || j < 1 || j > a.cols || k < 1 || k > a.slices)
    throw std::out_of_range("RK array index");
  return static_cast<size_t>(((k - 1) * a.cols + (j - 1)) * a.rows + (i - 1));
}
template<class T, class... I> decltype(auto) at(const cube<T>& a, I... i) { return a.data[cube_position(a, i...)]; }
template<class T, class... I> decltype(auto) at(cube<T>& a, I... i) { return a.data[cube_position(a, i...)]; }
template<class T> int64_t size(const cube<T>& a, int64_t d) {
  if (d < 1) throw std::out_of_range("RK array dimension");
  return d == 1 ? a.rows : d == 2 ? a.cols : d == 3 ? a.slices : 1;
}
template<class T> cube<T> filled_cube(int64_t rows, int64_t cols, int64_t slices, T value) {
  const int64_t n = cube_length(rows, cols, slices);
  if (n < 0) throw std::length_error("RK array dimensions");
  return {filled<T>(n, value), rows, cols, slices};
}
template<class T> cube<T> copy(const cube<T>& a) { return a; }
template<class T> cube<T> reshaped_cube(std::vector<T>&& data, int64_t rows, int64_t cols, int64_t slices) {
  if (!cube_fits(length(data), rows, cols, slices)) throw std::invalid_argument("RK reshape dimensions");
  return {std::move(data), rows, cols, slices};
}
"""

const _CPP_PORTABLE_CUBE = raw"""
template<class T> struct cube;
template<class T> struct cube_view {
  const T* data; int64_t rows, cols, slices;
  cube_view() : data(nullptr), rows(0), cols(0), slices(0) {}
  cube_view(const T* p, int64_t r, int64_t c, int64_t s) : data(p), rows(r), cols(c), slices(s) {}
  cube_view(const cube<T>& a);
  const T* begin() const { return data; }
  const T* end() const { const int64_t n = cube_count(rows, cols, slices); return n == 0 ? data : data + n; }
};
template<class T> struct cube {
  T* data; int64_t rows, cols, slices;
  T* begin() const { return data; }
  T* end() const { const int64_t n = cube_count(rows, cols, slices); return n == 0 ? data : data + n; }
};
template<class T> cube_view<T>::cube_view(const cube<T>& a) : data(a.data), rows(a.rows), cols(a.cols), slices(a.slices) {}
template<class T> struct has_storage<cube<T>> : std::true_type {};
template<class T> struct has_storage<cube_view<T>> : std::true_type {};
template<class T> RK_CPP_ALWAYS_INLINE const T* data_of(const cube_view<T>& a) { return a.data; }
template<class T> RK_CPP_ALWAYS_INLINE const T* data_of(const cube<T>& a) { return a.data; }
template<class T> RK_CPP_ALWAYS_INLINE int64_t length(context&, const cube_view<T>& a) { return cube_count(a.rows, a.cols, a.slices); }
template<class T> RK_CPP_ALWAYS_INLINE int64_t length(context&, const cube<T>& a) { return cube_count(a.rows, a.cols, a.slices); }
// The element's offset, or -1 out of range.
template<class A> RK_CPP_ALWAYS_INLINE int64_t cube_offset(const A& a, int64_t i) {
  return i < 1 || i > cube_count(a.rows, a.cols, a.slices) ? -1 : i - 1;
}
template<class A> RK_CPP_ALWAYS_INLINE int64_t cube_offset(const A& a, int64_t i, int64_t j, int64_t k) {
  return i < 1 || i > a.rows || j < 1 || j > a.cols || k < 1 || k > a.slices ? -1 :
    ((k - 1) * a.cols + (j - 1)) * a.rows + (i - 1);
}
template<class T, class... I> RK_CPP_ALWAYS_INLINE T get(context& ctx, const cube_view<T>& a, I... i) {
  if (RK_CPP_UNLIKELY(ctx.error)) return T{};
  const int64_t at = cube_offset(a, i...);
  if (RK_CPP_UNLIKELY(at < 0)) { ctx.error = 3; return T{}; }
  return a.data[at];
}
template<class T, class... I> RK_CPP_ALWAYS_INLINE T get(context& ctx, const cube<T>& a, I... i) {
  return get(ctx, cube_view<T>{a}, i...);
}
template<class T, class U> RK_CPP_ALWAYS_INLINE void store(context& ctx, const cube<T>& a, int64_t i, U value) {
  if (RK_CPP_UNLIKELY(ctx.error)) return;
  const int64_t at = cube_offset(a, i);
  if (RK_CPP_UNLIKELY(at < 0)) { ctx.error = 3; return; }
  a.data[at] = value;
}
template<class T, class U> RK_CPP_ALWAYS_INLINE void store(context& ctx, const cube<T>& a, int64_t i, int64_t j, int64_t k, U value) {
  if (RK_CPP_UNLIKELY(ctx.error)) return;
  const int64_t at = cube_offset(a, i, j, k);
  if (RK_CPP_UNLIKELY(at < 0)) { ctx.error = 3; return; }
  a.data[at] = value;
}
template<class T> RK_CPP_ALWAYS_INLINE int64_t size(context& ctx, const cube_view<T>& a, int64_t d) {
  if (RK_CPP_UNLIKELY(ctx.error)) return 0;
  if (RK_CPP_UNLIKELY(d < 1)) { ctx.error = 3; return 0; }
  return d == 1 ? a.rows : d == 2 ? a.cols : d == 3 ? a.slices : 1;
}
template<class T> RK_CPP_ALWAYS_INLINE int64_t size(context& ctx, const cube<T>& a, int64_t d) {
  return size(ctx, cube_view<T>{a}, d);
}
template<class T> cube<T> filled_cube(context& ctx, int64_t rows, int64_t cols, int64_t slices, T value) {
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  const int64_t n = cube_length(rows, cols, slices);
  if (RK_CPP_UNLIKELY(n < 0)) { ctx.error = 2; return {}; }
  auto storage = filled<T>(ctx, n, value);
  return ctx.error ? cube<T>{} : cube<T>{storage.data, rows, cols, slices};
}
template<class T> cube<T> copy(context& ctx, const cube_view<T>& a) {
  auto result = filled_cube<T>(ctx, a.rows, a.cols, a.slices, T{});
  const int64_t n = cube_count(a.rows, a.cols, a.slices);
  if (!ctx.error) for (int64_t i = 0; i < n; ++i) result.data[i] = a.data[i];
  return result;
}
template<class T> cube<T> copy(context& ctx, const cube<T>& a) { return copy(ctx, cube_view<T>{a}); }
template<class T, class A> auto reshaped_cube(context& ctx, const A& a, int64_t rows, int64_t cols, int64_t slices) {
  using handle = typename std::conditional<std::is_same<decltype(a.data), T*>::value, cube<T>, cube_view<T>>::type;
  if (RK_CPP_UNLIKELY(!ctx.error && !cube_fits(length(ctx, a), rows, cols, slices))) ctx.error = 1;
  return ctx.error ? handle{nullptr, 0, 0, 0} : handle{a.data, rows, cols, slices};
}
"""
