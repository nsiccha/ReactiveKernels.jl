# Array literals and matrices in `js_source` modules.
#
# A vector literal (`[a, b]`, `Float64[a, b]`) is a JavaScript array literal.
# A matrix is an array of row arrays: `m[i][j]` holds Julia's `m[i+1, j+1]`, as
# an input, an output and inside the module (decision `1r7ufgm`, prong
# `matrix`). Rows may be any array-like on input (`Float64Array`s under
# `js_run`'s `vectors = :float64array`). A matrix without rows keeps its
# column count in a `cols` property of the outer array, as
# `Object.assign([], { cols: 3 })` for Julia's `zeros(0, 3)`; a bare `[]` is
# 0×0.
#
# `_js_function_call` reaches these through `js_calls.jl`, which asks each
# family of array translations in turn, then the general table (`js.jl`).

_js_ismatrix_type(T) = T isa Type && T <: Union{Matrix,Base.ReshapedArray{<:Any,2}} &&
    eltype(T) <: _JsMatrixElement
_js_ismatrix(v) = _js_ismatrix_type(_js_type(v))
_js_iscolon(v) = v isa _JsVal && v.static && v.value isa Colon
_js_static_int(v) = v isa _JsVal && v.static && v.value isa Integer ? Int(v.value) : nothing

# Julia's isless puts -0.0 before 0.0 and every NaN last. A new Array
# preserves the input, including when the caller supplied a Float64Array.
function _js_function_call(ir::_JsIR, ::typeof(sort), args, T)
    length(args) == 1 && _js_type(only(args)) === Vector{Float64} || return nothing
    _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_sort), args, T; pure = false)
end

# `fill!` converts once, including for an empty destination, and returns the
# same buffer. JavaScript's array/typed-array fill retains aliases and takes
# its extent from the destination at run time.
function _js_function_call(ir::_JsIR, ::typeof(fill!), args, T)
    length(args) == 2 && _js_isvector(args[1]) &&
        (_js_isnumber(args[2]) || _js_isbool(args[2])) || return nothing
    out = _js_simple!(ir, args[1], "out")
    value = _js_convert(ir, eltype(_js_type(out)), args[2])
    _js_rt(out.code * ".fill(" * _js_runtime(ir.fn.mod, value).code * ")", _js_type(out); pure = false)
end

# `get(A, i, default)`, `get(f, A, i)` and `checkbounds(Bool, A, i...)` of an
# array (`_entry_or`, `_index_within`). The index of `get` is one integer, or a
# tuple of one integer per axis.
function _js_function_call(ir::_JsIR, ::typeof(get), args, T)
    computed = length(args) == 3 && !(_js_type(args[1]) <: AbstractArray) && _js_type(args[2]) <: AbstractArray
    computed || length(args) == 3 && _js_type(args[1]) <: AbstractArray ||
        return invoke(_js_function_call, Tuple{_JsIR,Function,Any,Any}, ir, get, args, T)
    A, index, default = computed ? (args[2], args[3], args[1]) : args
    I = _js_type(index)
    index = _js_istuple(index) && !(I <: NamedTuple) ?
        Any[_js_function_call(ir, Core.getfield, Any[index, _js_static(k)], fieldtype(I, k)) for k in 1:_js_tuple_length(index)] :
        Any[index]
    args = Any[A; default; _js_entry_indices(ir, get, A, index)]
    computed || return _js_call!(ir, _entry_or, args, T)
    # `f` may hold values of the caller, so its call stays in the caller.
    _js_flush!(ir)
    first(_js_inline!(ir.fn, _entry_or_call, args, "entry"))
end
function _js_function_call(ir::_JsIR, ::typeof(checkbounds), args, T)
    length(args) >= 3 && args[1] isa _JsVal && args[1].static && args[1].value === Bool &&
        _js_type(args[2]) <: AbstractArray ||
        return invoke(_js_function_call, Tuple{_JsIR,Function,Any,Any}, ir, checkbounds, args, T)
    _js_call!(ir, _index_within, Any[args[2]; _js_entry_indices(ir, checkbounds, args[2], args[3:end])], Bool)
end
function _js_entry_indices(ir, f, A, indices)
    (length(indices) == 1 || length(indices) == ndims(_js_type(A))) && all(_js_isint, indices) && return indices
    _js_error(ir.fn.mod, "`", f, "` of a `", _js_type(A), "` with ", length(indices) == 1 ? "an index" : "indices",
              " of type ", join(("`$(_js_type(i))`" for i in indices), ", "),
              " has no JavaScript translation; one integer or one per axis has")
end

# The runtime helpers (`_rk_matrix`, `_rk_ncols`, `_rk_at2`, `_rk_col`,
# `_rk_row`, `_rk_mcopy`) are entries of `_JS_RUNTIME` in `js.jl`; those that
# write into a matrix are here. A write converts the value to the matrix's
# element type, as Julia's `setindex!` does, and checks its position (and a
# column's or row's length) as Julia does.
merge!(_JS_RUNTIME, Dict{Symbol,Tuple{String,Vector{Symbol}}}(
    :_rk_array_isequal => ("""
function _rk_array_isequal(a, b, depth, matrix) {
  if (a.length !== b.length) return false;
  if (matrix && _rk_ncols(a) !== _rk_ncols(b)) return false;
  for (let i = 0; i < a.length; i++) {
    if (depth > 1) {
      if (!_rk_array_isequal(a[i], b[i], depth - 1, false)) return false;
    } else if (!Object.is(Number(a[i]), Number(b[i]))) return false;
  }
  return true;
}""", [:_rk_ncols]),
    # `repeat(x, down)` and `repeat(x, down, across)` of a vector (a column) or a matrix.
    :_rk_repeat_counts => ("""
function _rk_repeat_counts(counts) {
  if (counts.some((c) => c < 0))
    throw new JuliaError("ArgumentError", "no outer repetition count may be negative; got (" +
      (counts.length === 1 ? counts[0] + "," : counts.join(", ")) + ")");
}""", [:JuliaError]),
    :_rk_repeat => ("""
function _rk_repeat(x, down) {
  _rk_repeat_counts([down]);
  const n = x.length, out = new Array(n * down);
  for (let i = 0; i < out.length; i++) out[i] = x[i % n];
  return out;
}""", [:_rk_repeat_counts]),
    :_rk_repeat_column => ("""
function _rk_repeat_column(x, down, across) {
  _rk_repeat_counts([down, across]);
  const n = x.length, out = new Array(n * down);
  for (let i = 0; i < out.length; i++) out[i] = new Array(across).fill(x[i % n]);
  if (out.length === 0) out.cols = across;
  return out;
}""", [:_rk_repeat_counts]),
    :_rk_repeat_matrix => ("""
function _rk_repeat_matrix(m, ...counts) {
  _rk_repeat_counts(counts);
  const rows = m.length, cols = _rk_ncols(m), [down, across = 1] = counts, out = new Array(rows * down);
  for (let i = 0; i < out.length; i++) {
    const r = m[i % rows], o = new Array(cols * across);
    for (let j = 0; j < o.length; j++) o[j] = r[j % cols];
    out[i] = o;
  }
  if (out.length === 0) out.cols = cols * across;
  return out;
}""", [:_rk_ncols, :_rk_repeat_counts]),
    # From 1.14 on Julia refuses a negative extent first, also for a view.
    :_rk_newshape => (VERSION >= v"1.14-" ? """
function _rk_newshape(length, rows, cols) {
  if (rows < 0 || cols < 0) throw new JuliaError("ArgumentError", "invalid Array dimensions");
  if (rows * cols !== length)
    throw new JuliaError("DimensionMismatch", "new dimensions must be consistent with array size");
}""" : """
function _rk_newshape(length, rows, cols) {
  if (!(Number.isInteger(rows) && Number.isInteger(cols) && rows * cols === length))
    throw new JuliaError("DimensionMismatch", "new dimensions must be consistent with array size");
  if (rows < 0 || cols < 0)
    throw new JuliaError("ArgumentError", "js_source: reshape requires nonnegative matrix dimensions");
}""", [:JuliaError]),
    :_rk_reshape => ("""
function _rk_reshape(x, start, rows, cols) {
  const out = new Array(rows);
  for (let i = 0; i < rows; i++) {
    const row = new Array(cols);
    for (let j = 0, k = start + i; j < cols; j++, k += rows) row[j] = x[k];
    out[i] = row;
  }
  if (rows === 0) out.cols = cols;
  return out;
}""", Symbol[]),
    # `reshape(x, rows, cols)` in a module that writes into an array; `_rk_reshape` in others.
    :_rk_reshape_shared => ("""
function _rk_reshape_shared(x, start, rows, cols) {
  const out = new Array(rows);
  for (let i = 0; i < rows; i++) {
    const row = new Array(cols);
    for (let j = 0; j < cols; j++) {
      const k = start + j * rows + i;
      Object.defineProperty(row, j, { enumerable: true, configurable: true,
        get() { return x[k]; }, set(value) { x[k] = value; } });
    }
    out[i] = row;
  }
  if (rows === 0) out.cols = cols;
  return out;
}""", Symbol[]),
    :_rk_set2 => ("""
function _rk_set2(m, v, i, j) {
  const cols = _rk_ncols(m);
  if (!(Number.isInteger(i) && i >= 1 && i <= m.length && Number.isInteger(j) && j >= 1 && j <= cols))
    throw new JuliaError("BoundsError", "attempt to access " + m.length + "×" + cols + " array at index [" + i + ", " + j + "]");
  m[i - 1][j - 1] = v;
  return m;
}""", [:JuliaError, :_rk_ncols]),
    :_rk_setcol => ("""
function _rk_setcol(m, v, j) {
  const cols = _rk_ncols(m);
  if (!(Number.isInteger(j) && j >= 1 && j <= cols))
    throw new JuliaError("BoundsError", "attempt to access " + m.length + "×" + cols + " array at index [:, " + j + "]");
  if (v.length !== m.length)
    throw new JuliaError("DimensionMismatch", "tried to assign " + v.length + " elements to " + m.length + " destinations");
  for (let i = 0; i < m.length; i++) m[i][j - 1] = v[i];
  return m;
}""", [:JuliaError, :_rk_ncols]),
    :_rk_throw => ("""
function _rk_throw(e) { throw e; }""", Symbol[]),
    :_rk_mslice => ("""
function _rk_mslice(m, i, j) {
  const cols = _rk_ncols(m);
  if (i === null ? !(Number.isInteger(j) && j >= 1 && j <= cols) : !(Number.isInteger(i) && i >= 1 && i <= m.length))
    throw new JuliaError("BoundsError", "attempt to access " + m.length + "×" + cols + " array at index [" +
      (i === null ? ":" : i) + ", " + (j === null ? ":" : j) + "]");
}""", [:JuliaError, :_rk_ncols]),
    :_rk_checkindices => ("""
function _rk_checkindices(indices, length) {
  for (let k = 0; k < indices.length; k++) {
    const i = indices[k];
    if (!(Number.isInteger(i) && i >= 1 && i <= length))
      throw new JuliaError("BoundsError", "attempt to access " + length + "-element view at index [" + i + "]");
  }
}""", [:JuliaError]),
    :_rk_lanes => ("""
function _rk_lanes(size, lanes, count) {
  if (size === count) return lanes;
  if (count === 1) return lanes.length === 0 ? lanes : Array.from({ length: size }, (_, k) => k + 1);
  if (size === 1) return lanes.map(() => 1);
  throw new JuliaError("DimensionMismatch",
    "a partitioned plate argument of size (" + size + ",) does not match its " + count + " lanes");
}""", [:JuliaError]),
    :_rk_gathercol => ("""
function _rk_gathercol(m, indices, j) {
  _rk_mslice(m, null, j);
  const out = new Array(indices.length);
  for (let k = 0; k < indices.length; k++) out[k] = _rk_at2(m, indices[k], j);
  return out;
}""", [:_rk_mslice, :_rk_at2]),
    :_rk_setrow => ("""
function _rk_setrow(m, v, i) {
  const cols = _rk_ncols(m);
  if (!(Number.isInteger(i) && i >= 1 && i <= m.length))
    throw new JuliaError("BoundsError", "attempt to access " + m.length + "×" + cols + " array at index [" + i + ", :]");
  if (v.length !== cols)
    throw new JuliaError("DimensionMismatch", "tried to assign " + v.length + " elements to " + cols + " destinations");
  const r = m[i - 1];
  for (let j = 0; j < cols; j++) r[j] = v[j];
  return m;
}""", [:JuliaError, :_rk_ncols]),
))

function _js_array_isequal(ir::_JsIR, args)
    length(args) == 2 || return nothing
    all(v -> _js_isvector(v) || _js_ismatrix(v), args) || return nothing
    matrix = _js_ismatrix(first(args))
    matrix == _js_ismatrix(last(args)) || return _js_static(false)
    depth(T) = _js_isvector_type(T) ? 1 + depth(eltype(T)) : 0
    depths = map(v -> matrix ? 2 : depth(_js_type(v)), args)
    first(depths) == last(depths) || return _js_static(false)
    _js_use!(ir.fn.mod, :_rk_array_isequal)
    _js_fcall(ir, "_rk_array_isequal", Any[args..., _js_static(first(depths)), _js_static(matrix)], Bool)
end

function _js_input_check(mod::_JsModule, name, ::Type{Matrix{E}}) where {E}
    E <: _JsMatrixElement || throw(JSEmissionError(
        "the input `$name` has type `Matrix{$E}`; JavaScript matrices hold Float64, Int64 or Bool"))
    el = E === Bool ? "boolean" : "number"
    "_rk_matrix(" * _js_string_literal(name) * ", " * name * ", \"" * el * "\"" *
        (E === Int64 ? ", true" : ", false") * ");", :_rk_matrix
end

# The element of a literal of element type `E`: Julia converts a `Bool` to `0`
# or `1` in a numeric array.
function _js_literal_element(mod, a, E)
    S = _js_type(a)
    if _js_isvector_type(E)
        return S === E ? _js_runtime(mod, a).code : nothing
    end
    if E === Bool
        S === Bool || return nothing
        return _js_runtime(mod, a).code
    end
    S === Bool && return "(" * _js_code(mod, a, _JS_COND + 1) * " ? 1 : 0)"
    S <: _JsNumber || return nothing
    E === Float64 && _js_isbigint(a) && return "Number(" * _js_runtime(mod, a).code * ")"
    E === Int64 && S === Float64 && return _js_use!(mod, :_rk_int) * "(" * _js_runtime(mod, a).code * ")"
    _js_runtime(mod, a).code
end

# The one-argument Array constructor always owns fresh storage, even when
# source and destination element types agree. Lengths stay runtime data.
function _js_vector_copy(ir, T, source)
    (_js_isflatvector(source) || _js_isrange(source) || _js_isstep(source) ||
     _js_vector_view(source) || _js_gather_view(source) || _js_isslice(source)) || return nothing
    S = eltype(_js_type(source))
    S <: _JsMatrixElement || return nothing
    _js_flush!(ir)
    x = _js_simple!(ir, source, "x")
    n = _js_simple!(ir, _js_call!(ir, length, Any[x], Int64), "n")
    out, i = _js_local!(ir.fn, "out"), _js_local!(ir.fn, "i")
    _js_line!(ir.fn, "const " * out * " = new Array(" * n.code * ");")
    _js_line!(ir.fn, "for (let " * i * " = 1; " * i * " <= " * n.code * "; " * i * "++) {")
    ir.fn.indent += 1
    value = _js_call!(ir, getindex, Any[x, _js_rt(i, Int64; ref = true)], S)
    converted = _js_convert(ir, eltype(T), value)
    _js_line!(ir.fn, out * "[" * i * " - 1] = " * _js_runtime(ir.fn.mod, converted).code * ";")
    ir.fn.indent -= 1
    _js_line!(ir.fn, "}")
    _js_rt(out, T; ref = true, bigint = _js_isbigint(converted))
end

function _js_array_literal(ir, items, T)
    T isa Type && T <: Vector && _js_isvector_type(T) || return nothing
    mod = ir.fn.mod
    codes = String[]
    for a in items
        a isa _JsVal || return nothing
        c = _js_literal_element(mod, a, eltype(T))
        c === nothing && return nothing
        push!(codes, c)
    end
    _js_rt("[" * join(codes, ", ") * "]", T; pure = false,
           bigint = eltype(T) === Int64 && any(_js_isbigint, items))
end

# A matrix literal of numbers, `[a b; c d]` (`hvcat`, in a kernel's recipe RK's
# `_native_hvcat`), `[a b]` (`hcat`, `_native_hcat`) or `Float64[a b; c d]`
# (`typed_hvcat`, `typed_hcat`): a fresh row-array matrix, the operands filling
# it row by row. The layout, `lead` (the block-row counts, the element type),
# is known while translating, and so are the operands' types, so Julia's own
# concatenation of zeros of those types gives the shape and element type here,
# or the error a layout that does not fit raises, thrown where the literal is.
function _js_matrix_literal(ir, f, lead, items, T)
    all(a -> a isa _JsVal && a.static, lead) || return nothing
    all(a -> a isa _JsVal && _js_type(a) <: Union{_JsNumber,Bool}, items) || return nothing
    mod = ir.fn.mod
    standin = try
        f((a.value for a in lead)..., (zero(_js_type(a)) for a in items)...)
    catch err
        err isa Exception || rethrow()
        return _js_rt(_js_use!(mod, :_rk_throw) * "(" * _js_exception(mod, err) * ")", Union{}; pure = false)
    end
    S = typeof(standin)
    S <: Matrix && eltype(S) <: _JsMatrixElement && (T === Union{} || T === S) || return nothing
    rows, cols = size(standin)
    rows * cols == length(items) || return nothing
    E = eltype(S)
    lines = String[]
    for i in 1:rows
        codes = String[]
        for j in 1:cols
            c = _js_literal_element(mod, items[(i - 1) * cols + j], E)
            c === nothing && return nothing
            push!(codes, c)
        end
        push!(lines, "[" * join(codes, ", ") * "]")
    end
    _js_rt("[" * join(lines, ", ") * "]", S; pure = false)
end

# A matrix slice, `view(m, :, j)` (a column) or `view(m, i, :)` (a row), read
# where it is used. Julia checks its position where the view is made. An element
# read and its length read the matrix; a function of the whole slice
# (`extrema`, `sum`, `minimum`, `collect`, …) reads a copy of it taken there, so
# it sees the matrix as it is when it is read, as the view does, and so does a
# store of the slice into another matrix's column or row. A write through a
# slice is not translated.
_js_isslice(v) = v isa _JsStruct && v.T === view && length(v.fields) == 3
const _JS_SLICE_READERS = (sum, prod, maximum, minimum, extrema, count, any, all, isempty, collect, copy,
                           argmin, argmax, findmin, findmax, findfirst, findlast, filter)

function _js_slice!(ir, m, i, j, T)
    mod = ir.fn.mod
    x = _js_simple!(ir, m, "m")
    k = _js_simple!(ir, _js_iscolon(i) ? j : i, "k")
    _js_flush!(ir)
    _js_line!(ir.fn, _js_use!(mod, :_rk_mslice) * "(" * x.code * ", " *
                     (_js_iscolon(i) ? "null, " * k.code : k.code * ", null") * ");")
    _JsStruct(view, _js_iscolon(i) ? Any[x, i, k] : Any[x, k, j], T)
end

# `eachcol(m)` and `eachrow(m)`: the matrix itself, each of whose slices is read in place.
for F in (eachcol, eachrow)
    @eval function _js_function_call(ir::_JsIR, f::typeof($F), args, T)
        length(args) == 1 && _js_ismatrix(only(args)) && T isa Type && T <: AbstractVector || return nothing
        _JsStruct(f, Any[_js_simple!(ir, only(args), "m")], T)
    end
end
_js_slices_length(mod, s) = (m = only(s.fields); s.T === eachcol ? _js_use!(mod, :_rk_ncols) * "(" * m.code * ")" :
                                                                  m.code * ".length")
_js_slices_entry(s, k, T) =
    _JsStruct(view, s.T === eachcol ? Any[only(s.fields), _js_static(:), k] : Any[only(s.fields), k, _js_static(:)], T)

# `repeat(x, down)` and `repeat(x, down, across)` of a vector, a range or a matrix.
function _js_function_call(ir::_JsIR, ::typeof(repeat), args, T)
    length(args) in (2, 3) && all(_js_isint, args[2:end]) && T isa Type && T <: AbstractArray || return nothing
    x, mod = args[1], ir.fn.mod
    make(helper, x) = _js_fcall(ir, _js_use!(mod, helper), Any[x, args[2:end]...], T; pure = false)
    _js_isrange(x) && (x = _js_call!(ir, collect, Any[x], Vector{Int64}))
    _js_number_window(x) && (x = _js_window_copy(ir, x))
    _js_isflatvector(x) && return make(length(args) == 2 ? :_rk_repeat : :_rk_repeat_column, x)
    _js_rowlike(x) && (x = _js_row_matrix(mod, x))
    _js_matlike(x) || _js_type(x) === BitMatrix ? make(:_rk_repeat_matrix, x) : nothing
end

# The number of a slice's elements, and the one at the zero-based position
# `index`, as a plate over the slice reads them.
function _js_slice_length(mod, s)
    m, i, _ = s.fields
    _js_iscolon(i) ? m.code * ".length" : _js_use!(mod, :_rk_ncols) * "(" * m.code * ")"
end
function _js_slice_entry(s, index)
    m, i, j = s.fields
    _js_iscolon(i) ? m.code * "[" * index * "][" * j.code * " - 1]" : m.code * "[" * i.code * " - 1][" * index * "]"
end

function _js_slice_copy(ir, s)
    m, i, j = s.fields
    E = eltype(_js_type(m))
    _js_iscolon(i) ? _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_col), Any[m, j], Vector{E}; pure = false) :
                     _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_row), Any[m, i], Vector{E}; pure = false)
end

# A part of a vector or a matrix slice, as a vector of its own.
_js_window_copy(ir, v) = _js_isslice(v) ? _js_slice_copy(ir, v) : _js_vector_view(v) ? _js_view_copy(ir, v) : v

function _js_slice_call(ir, f, args, T)
    mod = ir.fn.mod
    s = args[1]
    if _js_isslice(s)
        m, i, j = s.fields
        len() = _js_call!(ir, size, Any[m, _js_static(_js_iscolon(i) ? 1 : 2)], Int64)
        if f === getindex && length(args) == 2 && _js_isint(args[2])
            return _js_fcall(ir, _js_use!(mod, :_rk_at2), _js_iscolon(i) ? Any[m, args[2], j] : Any[m, i, args[2]], T)
        elseif f in (length, lastindex) && length(args) == 1
            return len()
        elseif f === firstindex && length(args) == 1
            return _js_static(1)
        elseif f === size && length(args) == 1
            return _JsTuple(Any[len()], Tuple{Int64})
        end
    end
    f in _JS_SLICE_READERS || f === setindex! && !_js_isslice(s) || return nothing
    _js_call!(ir, f, Any[_js_isslice(a) ? _js_slice_copy(ir, a) : a for a in args], T)
end

# `extrema` of a vector: Julia's `minimum` and `maximum` of it, or the error
# `extrema` raises for an empty one.
function _js_extrema(ir, x, T)
    mod = ir.fn.mod
    E = eltype(_js_type(x))
    E <: _JsNumber && T === Tuple{E,E} || return nothing
    empty = try
        extrema(E[])
    catch e
        e
    end
    v = _js_simple!(ir, x, "x")
    pick(how) = _js_rt(_js_use!(mod, :_rk_extremum) * "(" * how * ", " * v.code * ", () => " *
                       _js_runtime(mod, _js_static(empty)).code * ")", E)
    _js_flush!(ir)
    lo = _js_simple!(ir, pick("Math.min"), "lo")
    hi = _js_simple!(ir, pick("Math.max"), "hi")
    _JsTuple(Any[lo, hi], T)
end

function _js_function_call(ir::_JsIR, f::typeof(extrema), args, T)
    length(args) == 1 || return nothing
    _js_isslice(args[1]) && return _js_slice_call(ir, f, args, T)
    _js_isvector(args[1]) ? _js_extrema(ir, args[1], T) : nothing
end
function _js_function_call(ir::_JsIR, f::typeof(view), args, T)
    if length(args) == 3 && _js_ismatrix(args[1]) &&
       ((_js_iscolon(args[2]) && _js_isint(args[3])) || (_js_isint(args[2]) && _js_iscolon(args[3])))
        return _js_slice!(ir, args[1], args[2], args[3], T)
    end
    invoke(_js_function_call, Tuple{_JsIR,Function,Any,Any}, ir, f, args, T)
end

function _js_function_call(ir::_JsIR, ::typeof(reshape), args, T)
    length(args) == 3 && _js_ismatrix_type(T) && all(_js_isint, args[2:3]) || return nothing
    source = args[1]
    if _js_vector_view(source)
        x, r = source.fields
        start = _js_rt("(" * _js_range_start(r) * " - 1)", Int64)
        count = _js_rt(_js_range_length(r), Int64)
    elseif _js_isflatvector(source)
        x = _js_simple!(ir, source, "x")
        start, count = _js_static(0), _js_rt(x.code * ".length", Int64)
    else
        return nothing
    end
    rows, cols = _js_simple!(ir, args[2], "rows"), _js_simple!(ir, args[3], "cols")
    _js_flush!(ir)
    _js_line!(ir.fn, _js_use!(ir.fn.mod, :_rk_newshape) * "(" *
                     join((_js_runtime(ir.fn.mod, a).code for a in (count, rows, cols)), ", ") * ");")
    _js_rearranged!(ir, :_rk_reshape_shared, Any[x, start, rows, cols], T)
end

# A matrix that only rearranges the entries of another value gets a name that
# keeps what it was made from. A product reads those values in place
# (`_js_rearranged_product!`), and where nothing else reads the name no matrix
# is made (`_js_finish!`). Code of several blocks makes it: there, what it was
# made from may be assigned again before it is read.
function _js_rearranged!(ir, helper, parts, T)
    mod = ir.fn.mod
    ir.multiblock && return _js_fcall(ir, _js_use!(mod, helper), parts, T; pure = false)
    _js_flush!(ir)
    parts = Any[_js_unassigned!(ir, _js_runtime(mod, _js_settle!(ir, p, "x"))) for p in parts]
    m = _js_simple!(ir, _js_fcall(ir, string(helper), parts, T; pure = false), "m")
    push!(ir.fn.rearranged, m.code => (helper, parts))
    m
end

# A name that no later line assigns: one declared by `let`, here or in a caller
# this code is inlined in, is copied.
function _js_unassigned!(ir, v)
    any(l -> startswith(lstrip(l), Regex("let \\Q" * v.code * "\\E[; ]")), ir.fn.lines) || return v
    name = _js_local!(ir.fn, v.code)
    _js_line!(ir.fn, "const " * name * " = " * v.code * ";")
    _js_rt(name, v.T; ref = true, bigint = v.bigint, param = v.param)
end

# What the matrix `m` was made from, or `nothing`.
function _js_rearranged(ir, m)
    m isa _JsVal && m.ref && !m.static || return nothing
    k = findlast(p -> first(p) == m.code, ir.fn.rearranged)
    k === nothing ? nothing : last(ir.fn.rearranged[k])
end

# At the end of a function: a rearranged matrix that no line (nor `rest`) reads
# is not made. The latest first, as one may be made from another.
function _js_finish!(fn::_JsFn, rest = "")
    for (name, (helper, _)) in Iterators.reverse(fn.rearranged)
        re = Regex("(?<![\\w\$])\\Q" * name * "\\E(?![\\w\$])")
        reads = findall(l -> occursin(re, l), fn.lines)
        if length(reads) == 1 && !occursin(re, rest)
            deleteat!(fn.lines, only(reads))
        else
            _js_use!(fn.mod, helper)
        end
    end
    empty!(fn.rearranged)
    nothing
end

function _js_function_call(ir::_JsIR, ::typeof(_readonly_gather), args, T)
    length(args) == 2 || return nothing
    parent, indices = args
    (_js_isflatvector(parent) || _js_vector_view(parent) || _js_isslice(parent)) || return nothing
    _js_isint(indices) && return _js_call!(ir, getindex, args, T)
    _js_type(indices) === Vector{Int64} || return nothing
    parent, indices = _js_simple!(ir, parent, "parent"), _js_simple!(ir, indices, "indices")
    len = _js_call!(ir, length, Any[parent], Int64)
    _js_flush!(ir)
    _js_line!(ir.fn, _js_use!(ir.fn.mod, :_rk_checkindices) * "(" * indices.code * ", " *
                      _js_runtime(ir.fn.mod, len).code * ");")
    _JsStruct(_readonly_gather, Any[parent, indices], T)
end

# The same gather once a binding has found the runs in its indices
# (`index_runs.jl`). Only a native summed plate reads the runs.
_js_function_call(ir::_JsIR, ::typeof(_readonly_gather_runs), args, T) =
    length(args) == 3 ? _js_function_call(ir, _readonly_gather, args[1:2], T) : nothing

# A plate split by a condition on bound data (`_partition_plate_recipe`): one
# arm's plate reads a live argument at the arm's lanes, in place. A scalar is
# shared by every cell. The lanes and the plate's lane count are bound data,
# which the module holds as constants, so its text does not depend on them.
# `_rk_lanes` gives the positions each lane reads: an argument of length one is
# repeated, and one bound row is read by every cell of a longer argument.
function _js_function_call(ir::_JsIR, ::_LaneGather, args, T)
    length(args) == 3 && T !== Union{} || return nothing
    x, lanes, count = args
    _js_type(x) <: Number && return x
    mod = ir.fn.mod
    _js_plate_axis(x) ||
        _js_error(mod, "a plate over a `", _js_type(x), "` has no JavaScript translation ",
                  "(supported axes include vectors, ranges and homogeneous tuples)")
    x = _js_isrange(x) ? _js_range!(ir, x, "x") :
        _js_simple!(ir, _js_istuple(x) ? _js_runtime(mod, x) : x, "x")
    size = _js_call!(ir, length, Any[x], Int64)
    _js_flush!(ir)
    positions = _js_local!(ir.fn, "lanes")
    _js_line!(ir.fn, "const " * positions * " = " * _js_use!(mod, :_rk_lanes) * "(" *
        join((_js_runtime(mod, a).code for a in (size, lanes, _js_lane_count(mod, count))), ", ") * ");")
    _JsStruct(_readonly_gather, Any[x, _js_rt(positions, Vector{Int64}; ref = true)], T)
end

# A partitioned plate's lane count, a bound `Ref`, as one module constant.
function _js_lane_count(mod::_JsModule, count)
    ref = count.value::Base.RefValue{Int}
    name, _ = get!(mod.helpers, (:lane_count, objectid(ref))) do
        (_js_bound(mod, ref[], "lane_count").code, ref)  # `ref` stays alive, so its id stays unique
    end
    _js_rt(name, Int64; ref = true)
end

function _js_array_call(ir, f, args, T)
    f === isequal && return _js_array_isequal(ir, args)
    mod = ir.fn.mod
    if !isempty(args) && _js_gather_view(args[1])
        parent, indices = args[1].fields
        if f === getindex && length(args) == 2 && _js_isint(args[2])
            index = _js_fcall(ir, _js_use!(mod, :_rk_at), Any[indices, args[2]], Int64)
            return _js_call!(ir, getindex, Any[parent, index], T)
        elseif f in (length, lastindex) && length(args) == 1
            return _js_rt(indices.code * ".length", Int64)
        end
        return nothing
    end
    if f === Base.vect
        return _js_array_literal(ir, args, T)
    elseif f === getindex && !isempty(args) && args[1] isa _JsVal && args[1].static && args[1].value isa Type
        # `Float64[a, b]`, a literal of a given element type
        return _js_array_literal(ir, args[2:end], T)
    elseif f in (hvcat, _native_hvcat) && length(args) >= 2
        return _js_matrix_literal(ir, f, args[1:1], args[2:end], T)
    elseif f in (hcat, _native_hcat) && !isempty(args)
        return _js_matrix_literal(ir, f, Any[], args, T)
    elseif f === Base.typed_hvcat && length(args) >= 3
        return _js_matrix_literal(ir, f, args[1:2], args[3:end], T)
    elseif f === Base.typed_hcat && length(args) >= 2
        return _js_matrix_literal(ir, f, args[1:1], args[2:end], T)
    end
    any(_js_isslice, args) && return _js_slice_call(ir, f, args, T)
    isempty(args) && return nothing
    m = args[1]
    if _js_scalar(m) && length(args) == 1
        f === length && return _js_static(1)
        f === size && return _JsTuple(Any[], Tuple{})
    end
    if !_js_ismatrix(m)
        f in (size, length, firstindex, lastindex, axes, getindex) || return nothing
        _js_rowlike(m) || _js_matlike(m) || _js_type(m) === BitMatrix || return nothing
        _js_rowlike(m) && (m = _js_row_matrix(mod, m))
    end
    if f === getindex && length(args) == 2 && _js_isint(args[2])
        # `m[k]` counts the entries in column-major order.
        return _js_fcall(ir, _js_use!(mod, :_rk_at_linear), Any[m, args[2]], T)
    elseif f === getindex && length(args) == 3
        i, j = args[2], args[3]
        _js_isint(i) && _js_isint(j) && return _js_fcall(ir, _js_use!(mod, :_rk_at2), Any[m, i, j], T)
        _js_type(i) === Vector{Int64} && _js_isint(j) &&
            return _js_fcall(ir, _js_use!(mod, :_rk_gathercol), Any[m, i, j], T; pure = false)
        _js_iscolon(i) && _js_isint(j) && return _js_fcall(ir, _js_use!(mod, :_rk_col), Any[m, j], T; pure = false)
        _js_isint(i) && _js_iscolon(j) && return _js_fcall(ir, _js_use!(mod, :_rk_row), Any[m, i], T; pure = false)
    elseif f === size && length(args) == 1
        x = _js_simple!(ir, m, "m")
        return _JsTuple(Any[_js_rt(x.code * ".length", Int64), _js_fcall(ir, _js_use!(mod, :_rk_ncols), Any[x], Int64)],
                        Tuple{Int64,Int64})
    elseif f in (size, lastindex) && length(args) == 2
        d = _js_static_int(args[2])
        d == 1 && return _js_rt(_js_code(mod, m, _JS_ATOM) * ".length", Int64)
        d == 2 && return _js_fcall(ir, _js_use!(mod, :_rk_ncols), Any[m], Int64)
        d !== nothing && d > 2 && return _js_static(1)
    elseif f === firstindex && length(args) == 2 && _js_static_int(args[2]) !== nothing
        return _js_static(1)
    elseif f === axes && length(args) == 2
        d = _js_static_int(args[2])
        d == 1 && return _js_rt(_js_use!(mod, :_rk_range) * "(1, " * _js_code(mod, m, _JS_ATOM) * ".length)", T)
        d == 2 && return _js_rt(_js_use!(mod, :_rk_range) * "(1, " * _js_use!(mod, :_rk_ncols) * "(" *
                                _js_runtime(mod, m).code * "))", T)
    elseif f === axes && length(args) == 1
        x = _js_simple!(ir, m, "m")
        return _JsTuple(Any[_js_rt(_js_use!(mod, :_rk_range) * "(1, " * x.code * ".length)", UnitRange{Int64}),
                            _js_rt(_js_use!(mod, :_rk_range) * "(1, " * _js_use!(mod, :_rk_ncols) * "(" * x.code * "))",
                                   UnitRange{Int64})], Tuple{UnitRange{Int64},UnitRange{Int64}})
    elseif f in (length, lastindex) && length(args) == 1
        x = _js_simple!(ir, m, "m")
        return _js_rt(x.code * ".length * " * _js_use!(mod, :_rk_ncols) * "(" * x.code * ")", Int64; prec = _JS_MUL)
    elseif f === copy && length(args) == 1
        return _js_fcall(ir, _js_use!(mod, :_rk_mcopy), Any[m], T; pure = false)
    elseif f === setindex! && length(args) == 4
        # `m[i, j] = x`, `m[:, j] = v`, `m[i, :] = v`
        E = eltype(_js_type(m))
        v, i, j = args[2], args[3], args[4]
        if _js_isint(i) && _js_isint(j) && v isa _JsVal && _js_type(v) <: Union{_JsNumber,Bool}
            c = _js_literal_element(mod, v, E)
            c === nothing && return nothing
            return _js_fcall(ir, _js_use!(mod, :_rk_set2), Any[m, _js_rt(c, E), i, j], T; pure = false)
        end
        _js_isvector(v) && (eltype(_js_type(v)) === E || (E === Float64 && eltype(_js_type(v)) === Int64)) ||
            return nothing
        _js_iscolon(i) && _js_isint(j) &&
            return _js_fcall(ir, _js_use!(mod, :_rk_setcol), Any[m, v, j], T; pure = false)
        _js_isint(i) && _js_iscolon(j) &&
            return _js_fcall(ir, _js_use!(mod, :_rk_setrow), Any[m, v, i], T; pure = false)
    end
    nothing
end
