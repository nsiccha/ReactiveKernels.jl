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
    any(_cpp_is_slice_index, indices) && return _cpp_slice(ctx, array, indices)
    all(index -> index isa _CppValue && index.T <: Integer && index.T !== Bool, indices) ||
        _cpp_error(ctx, "a matrix is indexed by integers, unit ranges or colons; ",
                   "indexing by ", Any[_cpp_operand_type(index) for index in indices], " is not translated yet")
    _CppValue("rk_cpp::at(" * array.code * ", " * join((index.code for index in indices), ", ") * ")",
              eltype(array.T))
end

# A slice index: a colon or a unit range, which keeps its axis in the result.
_cpp_is_slice_index(index) = index === Colon() || (index isa _CppValue && index.T <: AbstractUnitRange)

# `a[i, :]`, `a[:, j]`, `a[r, c]`, `a[:]` and `v[r]`, as Julia's `getindex`
# gives them: a fresh array holding a copy of the selected elements, a vector
# when one axis is kept and a matrix when two are, which writing does not
# change `a`. Every index is checked against its extent before anything is
# read, as Julia's `checkbounds` does: an integer index must lie in it even
# when the kept axis is empty, and an empty range lies anywhere. A failing
# check is a bounds error (status 3), as an element read's is. The copy is one
# runtime loop per kept axis.
function _cpp_slice(ctx, array, indices)
    array.T <: AbstractUnitRange && _cpp_error(ctx, "a slice of a range is not translated yet")
    E = eltype(array.T)
    E in _CPP_SCALAR_TYPES || _cpp_error(ctx, "a slice of a ", array.T, " is not translated yet; ",
        "slices of numerical vectors and matrices are")
    _cpp_array_element(ctx, E)
    array = _cpp_matrix_operand!(ctx, array)
    linear = length(indices) == 1
    firsts, lasts, kept, checks = String[], String[], Int[], String[]
    for (d, index) in enumerate(indices)
        extent = _cpp_name!(ctx, :slice_extent)
        _cpp_line!(ctx, "const int64_t $extent = " * (linear ? "rk_cpp::length($(array.code))" :
                        "rk_cpp::size($(array.code), int64_t($d))") * ";")
        if index === Colon()
            push!(firsts, "int64_t(1)"); push!(lasts, extent); push!(kept, d)
        elseif _cpp_is_slice_index(index)
            range = _cpp_name!(ctx, :slice_range)
            _cpp_line!(ctx, "const rk_cpp::range $range = $(index.code);")
            first, last = "$range.first", "$range.last"
            push!(checks, "($last >= $first && ($first < 1 || $last > $extent))")
            push!(firsts, first); push!(lasts, last); push!(kept, d)
        else
            i = _cpp_name!(ctx, :slice_index)
            _cpp_line!(ctx, "const int64_t $i = $(_cpp_index(ctx, index));")
            push!(checks, "($i < 1 || $i > $extent)")
            push!(firsts, i); push!(lasts, i)
        end
    end
    isempty(checks) || _cpp_guard!(ctx, join(checks, " || "), 3, "std::out_of_range(\"RK slice index\")")
    child = _cpp_subcontext(ctx)
    counts = String[]
    for d in kept
        n = _cpp_name!(ctx, :slice_length)
        _cpp_line!(child, "const int64_t $n = $(lasts[d]) < $(firsts[d]) ? int64_t(0) : $(lasts[d]) - $(firsts[d]) + 1;")
        push!(counts, n)
    end
    out = _cpp_name!(ctx, :slice)
    matrix = length(kept) == 2
    (matrix || array.T <: AbstractMatrix) && push!(ctx.features, :matrix)
    type = _cpp_type(E)
    _cpp_line!(child, "auto $out = rk_cpp::" * (matrix ? "filled_matrix" : "filled") *
               "<$type>(" * join(counts, ", ") * ", $type{});")
    positions = String[]
    source = copy(firsts)
    for (k, d) in Iterators.reverse(collect(enumerate(kept)))
        position = _cpp_name!(ctx, :slice_position)
        _cpp_line!(child, "for (int64_t $position = 1; $position <= $(counts[k]); ++$position) {")
        pushfirst!(positions, position)
        source[d] = "$(firsts[d]) + ($position - 1)"
    end
    read = "rk_cpp::at($(array.code), " * join(source, ", ") * ")"
    E === Bool && (read = "static_cast<bool>($read)")
    _cpp_store!(child, out, join(positions, ", "), read)
    foreach(_ -> _cpp_line!(child, "}"), kept)
    _cpp_line!(child, "return $out;")
    R = matrix ? Matrix{E} : Vector{E}
    _CppValue(_cpp_wrap(ctx, child.lines, R), R, true)
end

# `zero(a)` of a numerical array: a fresh array of `a`'s shape and element
# type, filled with zeros, as Julia's `zero` gives it (a range's is a vector).
function _cpp_zero_array(ctx, value)
    E = eltype(value.T)
    E in _CPP_SCALAR_TYPES || _cpp_error(ctx, "zero of a ", value.T, " is not translated yet; ",
        "zero of a numerical vector or matrix is")
    value = _cpp_matrix_operand!(ctx, value)
    dims = value.T <: AbstractMatrix ?
        Any[_CppValue("rk_cpp::size($(value.code), int64_t($d))", Int64) for d in 1:2] :
        Any[_CppValue("rk_cpp::length($(value.code))", Int64)]
    _cpp_call(ctx, zeros, Any[E, dims...])
end

# `view(v, a:b)` of a vector: its contiguous elements `a` to `b`, read in
# place. An index outside `v` is the bounds error (status 3; `out_of_range` in
# the exception runtime) where native `view` throws a `BoundsError`; an empty
# range reads nothing. The portable runtime's view reads the parent's storage;
# the exception runtime's vectors are `std::vector`, so there it copies the
# range. Either way the slice is borrowed: a write through it is refused as
# writing an input is, so no copy can stand in for a write Julia's view would
# make to its parent.
function _cpp_view(ctx, args)
    length(args) == 2 || _cpp_error(ctx,
        "a view of ", length(args) - 1, " indices is not translated yet; `view(v, a:b)` of a vector is")
    array = _cpp_value(ctx, args[1])
    array.T <: AbstractVector && !(array.T <: AbstractRange) || _cpp_error(ctx,
        "a view of a ", array.T, " is not translated yet; `view(v, a:b)` of a vector is")
    range = _cpp_value(ctx, args[2])
    range.T <: AbstractUnitRange{<:Integer} || _cpp_error(ctx,
        "a view by a ", range.T, " index is not translated yet; a unit range `a:b` is")
    E = eltype(array.T)
    parent, r, n = _cpp_name!(ctx, :view_parent), _cpp_name!(ctx, :view_range), _cpp_name!(ctx, :view_length)
    _cpp_line!(ctx, "auto&& $parent = $(array.code);")
    _cpp_line!(ctx, "const rk_cpp::range $r = $(range.code);")
    _cpp_line!(ctx, "const int64_t $n = rk_cpp::length($r);")
    _cpp_guard!(ctx, "$n > 0 && ($r.first < 1 || $r.last > rk_cpp::length($parent))", 3,
                "std::out_of_range(\"RK view index\")")
    start = "rk_cpp::data_of($parent) + ($n == 0 ? 0 : $r.first - 1)"
    code = _cpp_is_portable(ctx) ? "rk_cpp::view<$(_cpp_type(E))>{$start, $n}" :
        "std::vector<$(_cpp_type(E))>($start, $start + $n)"
    _CppValue(code, Vector{E}, false)
end

function _cpp_matrix_size(ctx, args)
    length(args) in (1, 2) || _cpp_error(ctx, "size takes an array and at most one dimension")
    array = _cpp_value(ctx, first(args))
    if array.T <: AbstractVector
        # A vector's size is its length along the first dimension and 1 along
        # every later one; a dimension below 1 is an error (Julia's
        # ErrorException through 1.12, BoundsError from 1.13), status 3 as
        # for a matrix.
        array = _cpp_matrix_operand!(ctx, array)
        n = "rk_cpp::length($(array.code))"
        length(args) == 1 && return _CppValue("std::make_tuple($n)", Tuple{Int64})
        d = _cpp_name!(ctx, :size_dimension)
        _cpp_line!(ctx, "const int64_t $d = $(_cpp_index(ctx, args[2]));")
        _cpp_guard!(ctx, "$d < 1", 3, "std::out_of_range(\"RK array dimension\")")
        return _CppValue("($d == 1 ? $n : int64_t(1))", Int64)
    end
    array.T <: AbstractMatrix || _cpp_error(ctx, "size of a ", array.T, " is not translated yet")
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
