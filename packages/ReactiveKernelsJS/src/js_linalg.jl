# Matrix arithmetic in `js_source` modules, on the row-array matrices of
# `js_arrays.jl`: products (`*` of matrices, vectors and their transposes),
# whole and per-dimension reductions, `vec`, `diag`, transposes, matrix fills, and
# broadcasts over matrices with Julia's shape rules.
#
# A lazy `transpose`/`adjoint` of a real matrix is its transpose's rows. A
# product reads the matrix itself instead, and the rows are made where another
# read needs them; of a real vector it is the vector itself, read as a row.
# Products and broadcasts read both; indexing and `size` of a wrapper are not
# translated. `vec(m)` is a vector in Julia's column order whose entries read and
# write the matrix's, or a copy in a module that writes into no array.
#
# `_js_function_call` reaches `_js_linalg_call` through `js_calls.jl`, which asks
# each family of array translations in turn, then the general table (`js.jl`).
# Broadcast materialization and RK's recipe product have their own methods here.

# Both variants share the same loops and shape checks. Ordinary numerical
# products keep direct multiplication; typed products call Julia's translated
# scalar method (not JavaScript's coercion of Bool to a number).
function _js_product_runtime(; typed = false)
    name(s) = typed ? Symbol(s, :_typed) : s
    prefix = typed ? "multiply, " : ""
    multiply(a, b) = typed ? "multiply($a, $b)" : "$a * $b"
    Dict{Symbol,Tuple{String,Vector{Symbol}}}(
        name(:_rk_matvec) => ("""
function $(name(:_rk_matvec))($(prefix)m, x) {
  const cols = _rk_ncols(m);
  if (cols !== x.length)
    throw new JuliaError("DimensionMismatch", "second dimension of A, " + cols + ", does not match length of x, " + x.length);
  const out = new Array(m.length);
  for (let i = 0; i < m.length; i++) {
    const r = m[i];
    let s = 0;
    for (let j = 0; j < cols; j++) s += $(multiply("r[j]", "x[j]"));
    out[i] = s;
  }
  return out;
}""", [:JuliaError, :_rk_ncols]),
        name(:_rk_vecmat) => ("""
function $(name(:_rk_vecmat))($(prefix)v, m) {
  const cols = _rk_ncols(m);
  if (m.length !== v.length)
    throw new JuliaError("DimensionMismatch", "second dimension of A, " + m.length + ", does not match length of x, " + v.length);
  const out = new Array(cols);
  for (let j = 0; j < cols; j++) out[j] = 0;
  for (let i = 0; i < m.length; i++) {
    const r = m[i], a = v[i];
    for (let j = 0; j < cols; j++) out[j] += $(multiply("a", "r[j]"));
  }
  return out;
}""", [:JuliaError, :_rk_ncols]),
        name(:_rk_matmul) => ("""
function $(name(:_rk_matmul))($(prefix)a, b) {
  const rows = a.length, inner = _rk_ncols(a), cols = _rk_ncols(b);
  if (inner !== b.length)
    throw new JuliaError("DimensionMismatch", "A has dimensions (" + rows + "," + inner + ") but B has dimensions (" +
      b.length + "," + cols + ")");
  const out = new Array(rows);
  for (let i = 0; i < rows; i++) {
    const r = a[i], o = new Array(cols);
    for (let j = 0; j < cols; j++) o[j] = 0;
    for (let p = 0; p < inner; p++) {
      const q = b[p], v = r[p];
      for (let j = 0; j < cols; j++) o[j] += $(multiply("v", "q[j]"));
    }
    out[i] = o;
  }
  if (rows === 0) out.cols = cols;
  return out;
}""", [:JuliaError, :_rk_ncols]),
        name(:_rk_dot) => ("""
function $(name(:_rk_dot))($(prefix)v, w) {
  if (v.length !== w.length)
    throw new JuliaError("DimensionMismatch", "dot product arguments have lengths " + v.length + " and " + w.length);
  let s = 0;
  for (let i = 0; i < v.length; i++) s += $(multiply("v[i]", "w[i]"));
  return s;
}""", [:JuliaError]),
        name(:_rk_outer) => ("""
function $(name(:_rk_outer))($(prefix)v, w) {
  const out = new Array(v.length);
  for (let i = 0; i < v.length; i++) {
    const o = new Array(w.length);
    for (let j = 0; j < w.length; j++) o[j] = $(multiply("v[i]", "w[j]"));
    out[i] = o;
  }
  if (v.length === 0) out.cols = w.length;
  return out;
}""", Symbol[]),
    )
end
merge!(_JS_RUNTIME, _js_product_runtime(), _js_product_runtime(; typed = true))

merge!(_JS_RUNTIME, Dict{Symbol,Tuple{String,Vector{Symbol}}}(
    # `reshape(x, rows, cols) * v` and `v' * reshape(x, rows, cols)`, for the
    # entries of `x` after the first `start`.
    :_rk_reshaped_matvec => ("""
function _rk_reshaped_matvec(x, start, rows, cols, v) {
  if (cols !== v.length)
    throw new JuliaError("DimensionMismatch", "second dimension of A, " + cols + ", does not match length of x, " + v.length);
  const out = new Array(rows);
  for (let i = 0; i < rows; i++) out[i] = 0;
  for (let j = 0; j < cols; j++) {
    const a = v[j], first = start + j * rows;
    for (let i = 0; i < rows; i++) out[i] += x[first + i] * a;
  }
  return out;
}""", [:JuliaError]),
    :_rk_reshaped_vecmat => ("""
function _rk_reshaped_vecmat(x, start, rows, cols, v) {
  if (rows !== v.length)
    throw new JuliaError("DimensionMismatch", "second dimension of A, " + rows + ", does not match length of x, " + v.length);
  const out = new Array(cols);
  for (let j = 0; j < cols; j++) {
    const first = start + j * rows;
    let s = 0;
    for (let i = 0; i < rows; i++) s += v[i] * x[first + i];
    out[j] = s;
  }
  return out;
}""", [:JuliaError]),
    # `sum`, `dot`, `maximum` and `minimum` of matrices, in Julia's column order
    # (the extrema do not depend on it).
    :_rk_msum => ("""
function _rk_msum(m) {
  const n = m.length * _rk_ncols(m);
  return n === 0 ? 0 : _rk_mpairwise(m, 0, n - 1);
}
function _rk_mpairwise(m, first, last) {
  if (last - first < 1024) {
    const rows = m.length;
    let i = first % rows, j = (first - i) / rows, s = m[i][j], left = last - first;
    i++;
    while (left > 0) {
      if (i === rows) { i = 0; j++; }
      const end = Math.min(rows, i + left);
      left -= end - i;
      for (; i < end; i++) s += m[i][j];
    }
    return s;
  }
  const mid = first + Math.floor((last - first) / 2);
  return _rk_mpairwise(m, first, mid) + _rk_mpairwise(m, mid + 1, last);
}""", [:_rk_ncols]),
    :_rk_mdot => ("""
function _rk_mdot(a, b) {
  const rows = a.length, cols = _rk_ncols(a);
  if (rows !== b.length || cols !== _rk_ncols(b)) return _rk_dot(_rk_vec(a), _rk_vec(b));
  let s = 0;
  for (let j = 0; j < cols; j++) for (let i = 0; i < rows; i++) s += a[i][j] * b[i][j];
  return s;
}""", [:_rk_dot, :_rk_ncols, :_rk_vec]),
    :_rk_mextremum => ("""
function _rk_mextremum(pick, m, empty) {
  const rows = m.length, cols = _rk_ncols(m);
  if (rows * cols === 0) throw empty();
  let s = m[0][0];
  for (let i = 0; i < rows; i++) {
    const r = m[i];
    for (let j = 0; j < cols; j++) s = pick(s, r[j]);
  }
  return s;
}""", [:_rk_ncols]),
    :_rk_vec => ("""
function _rk_vec(m) {
  const rows = m.length, cols = _rk_ncols(m), out = new Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    const r = m[i];
    for (let j = 0; j < cols; j++) out[j * rows + i] = r[j];
  }
  return out;
}""", [:_rk_ncols]),
    # `vec(m)` in a module that writes into an array; `_rk_vec` in others.
    :_rk_vec_shared => ("""
function _rk_vec_shared(m) {
  const rows = m.length, cols = _rk_ncols(m), out = new Array(rows * cols);
  for (let j = 0; j < cols; j++) {
    for (let i = 0; i < rows; i++) {
      Object.defineProperty(out, j * rows + i, { enumerable: true, configurable: true,
        get() { return m[i][j]; }, set(value) { m[i][j] = value; } });
    }
  }
  return out;
}""", [:_rk_ncols]),
    :_rk_transpose => ("""
function _rk_transpose(m) {
  const rows = m.length, cols = _rk_ncols(m), out = new Array(cols);
  for (let j = 0; j < cols; j++) {
    const r = new Array(rows);
    for (let i = 0; i < rows; i++) r[i] = m[i][j];
    out[j] = r;
  }
  if (cols === 0) out.cols = rows;
  return out;
}""", [:_rk_ncols]),
    :_rk_prod => ("""
function _rk_prod(x) {
  const n = x.length;
  if (n === 0) return 1;
  return _rk_pairprod(x, 0, n - 1);
}
function _rk_pairprod(x, first, last) {
  if (last - first < 1024) {
    let s = x[first];
    for (let i = first + 1; i <= last; i++) s *= x[i];
    return s;
  }
  const mid = first + Math.floor((last - first) / 2);
  return _rk_pairprod(x, first, mid) * _rk_pairprod(x, mid + 1, last);
}""", Symbol[]),
    :_rk_diag => ("""
function _rk_diag(m) {
  const n = Math.min(m.length, _rk_ncols(m)), out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = m[i][i];
  return out;
}""", [:_rk_ncols]),
    :_rk_mfill => ("""
function _rk_mfill(x, rows, cols) {
  if (!(rows >= 0 && cols >= 0)) throw new JuliaError("ArgumentError", "invalid Array dimensions");
  const out = new Array(rows);
  for (let i = 0; i < rows; i++) out[i] = new Array(cols).fill(x);
  if (rows === 0) out.cols = cols;
  return out;
}""", [:JuliaError]),
    :_rk_bc2 => ("""
function _rk_bc2(m, i, j) {
  const r = m.length === 1 ? m[0] : m[i];
  return r.length === 1 ? r[0] : r[j];
}""", Symbol[]),
    :_rk_samesize => ("""
function _rk_samesize(a, b) {
  const ra = a.length, ca = _rk_ncols(a), rb = b.length, cb = _rk_ncols(b);
  if (ra !== rb || ca !== cb)
    throw new JuliaError("DimensionMismatch", "dimensions must match: a has dims (Base.OneTo(" + ra + "), Base.OneTo(" + ca +
      ")), b has dims (Base.OneTo(" + rb + "), Base.OneTo(" + cb + ")), mismatch at " + (ra !== rb ? 1 : 2));
}""", [:JuliaError, :_rk_ncols]),
    # Reductions over one dimension, in Julia's order: along a column, the
    # column's own reduction after the initial value; along a row, entry by
    # entry from it. A maximum or minimum over an empty dimension throws.
    :_rk_reduce1 => ("""
function _rk_reduce1(m, whole, init, empty) {
  const rows = m.length, cols = _rk_ncols(m), out = new Array(cols);
  if (empty && rows === 0) throw empty();
  const c = new Array(rows);
  for (let j = 0; j < cols; j++) {
    for (let i = 0; i < rows; i++) c[i] = m[i][j];
    out[j] = init === null ? whole(c) : init(whole(c));
  }
  return [out];
}""", [:_rk_ncols]),
    :_rk_reduce2 => ("""
function _rk_reduce2(m, step, init, empty) {
  const rows = m.length, cols = _rk_ncols(m), out = new Array(rows);
  if (empty && cols === 0) throw empty();
  for (let i = 0; i < rows; i++) {
    const r = m[i];
    let s = init === null ? r[0] : init;
    for (let j = init === null ? 1 : 0; j < cols; j++) s = step(s, r[j]);
    out[i] = [s];
  }
  if (rows === 0) out.cols = 1;
  return out;
}""", [:_rk_ncols]),
))

# A real vector or matrix under a lazy transpose.
_js_wrapper(T) = T isa DataType && (T <: Adjoint || T <: Transpose) && T.parameters[2] isa Type &&
    eltype(T.parameters[2]) <: _JsMatrixElement ? T.parameters[2] : nothing
# A value whose JavaScript is an array of rows: a matrix or a transposed matrix.
_js_matlike(v) = _js_ismatrix(v) || ((P = _js_wrapper(_js_type(v))) !== nothing && P <: Matrix)
# A row: a transposed vector, whose JavaScript is the vector.
_js_rowlike(v) = (P = _js_wrapper(_js_type(v))) !== nothing && P <: Vector
# A part of a vector or a matrix slice whose entries are numbers.
_js_number_window(v) = (_js_vector_view(v) || _js_isslice(v)) && _js_type(v) <: AbstractVector{<:_JsMatrixElement}
# The indices of `x[M]`: a matrix of integers, or a transposed matrix or vector of them.
_js_positions_of_matrix(v) = (_js_matlike(v) || _js_rowlike(v)) && eltype(_js_type(v)) === Int64
function _js_row_matrix(mod, value)
    row = _js_runtime(mod, value)
    _js_rt("[" * row.code * "]", Matrix{eltype(row.T)}; pure = row.pure)
end
_js_numeltype(v) = eltype(_js_type(v)) <: _JsNumber
_js_scalar(v) = _js_type(v) <: Union{_JsNumber,Bool}

# The error Julia throws for `f(args...)`, as this Julia throws it.
function _js_julia_error(f, args...; kw...)
    try
        f(args...; kw...)
    catch e
        return e
    end
    nothing
end
_js_thunk(mod, e) = "() => " * _js_runtime(mod, _js_static(e)).code

const _JS_EXTREMA = Dict{Any,String}(maximum => "Math.max", minimum => "Math.min")

# Julia promotes a strided Bool vector before multiplying it by a strided
# Float64 matrix. A BitVector follows generic multiplication and keeps Bool's
# strong-zero semantics. A row-vector product delegates to the transposed
# matrix-vector operation, with the same promotion rule.
function _js_product_promotes_bool(name, args)
    A, B = _js_type(args[1]), _js_type(args[2])
    if name === :_rk_vecmat
        A, B = B, _js_wrapper(A)
    elseif name !== :_rk_matvec
        return false
    end
    A <: LinearAlgebra.StridedMaybeAdjOrTransMat{Float64} && B <: StridedVector{Bool}
end

# The product of a matrix that only rearranges other values with a vector,
# read from those values, in the same order of additions; `nothing` for others.
function _js_rearranged_product!(ir, name, args, T)
    name in (:_rk_matvec, :_rk_vecmat) || return nothing
    m, v = name === :_rk_matvec ? args : reverse(args)
    made = _js_rearranged(ir, m)
    made === nothing && return nothing
    helper, parts = made
    if helper === :_rk_transpose
        p = only(parts)
        return name === :_rk_matvec ? _js_product!(ir, :_rk_vecmat, Any[v, p], T) :
               _js_product!(ir, :_rk_matvec, Any[p, v], T)
    end
    product = name === :_rk_matvec ? :_rk_reshaped_matvec : :_rk_reshaped_vecmat
    _js_fcall(ir, _js_use!(ir.fn.mod, product), Any[parts..., v], T; pure = false)
end

function _js_product!(ir, name, args, T)
    mod = ir.fn.mod
    types = Any[eltype(_js_type(a)) for a in args]
    pure = name === :_rk_dot
    any(==(Bool), types) || (r = _js_rearranged_product!(ir, name, args, T)) === nothing || return r
    if !any(==(Bool), types) || _js_product_promotes_bool(name, args)
        return _js_fcall(ir, _js_use!(mod, name), args, T; pure)
    end
    # Translate the existing Julia scalar method once per pair of element
    # types, preserving Bool results, nonfinite strong zeros and signed zeros.
    scalarargs = Any[_js_rt("left", types[1]), _js_rt("right", types[2])]
    key = (*, Tuple(types), (nothing, nothing))
    scalar, _ = get!(mod.helpers, key) do
        _js_helper!(mod, *, scalarargs, types, key)
    end
    call = _js_use!(mod, Symbol(name, :_typed)) * "(" * scalar * ", " *
           join((_js_runtime(mod, a).code for a in args), ", ") * ")"
    _js_rt(call, T; pure)
end

function _js_linalg_call(ir, f, args, T)
    mod = ir.fn.mod
    n = length(args)
    use(s) = _js_use!(mod, s)
    fresh(name, xs) = _js_fcall(ir, use(name), Any[xs...], T; pure = false)
    if f === Core.kwcall
        return _js_kwcall(ir, args, T)
    elseif f === LinearAlgebra.dot && n == 2 && all(_js_matlike, args)
        return _js_fcall(ir, use(:_rk_mdot), args, T)
    elseif f === LinearAlgebra.dot && n == 2 && all(a -> _js_isflatvector(a) || _js_matlike(a), args)
        vectors = Any[_js_matlike(a) ? _js_fcall(ir, use(:_rk_vec), Any[a], Vector{eltype(_js_type(a))}) :
                      a for a in args]
        return _js_fcall(ir, use(:_rk_dot), vectors, T)
    elseif f === vec && n == 1 && _js_isvector(args[1]) && T === _js_type(args[1])
        # Julia's vec(::AbstractVector) returns the vector itself, including
        # nested vectors; it does not flatten its entries or copy them.
        return _js_runtime(mod, args[1])
    elseif f === vec && n == 1 && _js_rowlike(args[1])
        return fresh(:_rk_vec_shared, Any[_js_row_matrix(mod, args[1])])
    elseif f === vec && n == 1 && _js_matlike(args[1])
        return fresh(:_rk_vec_shared, args)
    elseif f === LinearAlgebra.diag && n == 1 && _js_matlike(args[1])
        # the main diagonal, a fresh vector
        return fresh(:_rk_diag, args)
    elseif f in (transpose, adjoint) && n == 1 && _js_matlike(args[1])
        return _js_rearranged!(ir, :_rk_transpose, args, T)
    elseif f === permutedims && n == 1 && _js_matlike(args[1])
        return fresh(:_rk_transpose, args)
    elseif f === permutedims && n == 1 && _js_isrange(args[1])
        return _js_linalg_call(ir, f, Any[_js_call!(ir, collect, args, Vector{Int64})], T)
    elseif f === permutedims && n == 1 && _js_isflatvector(args[1])
        return fresh(:_rk_mcopy, Any[_js_row_matrix(mod, args[1])])
    elseif f in (transpose, adjoint) && n == 1 && (_js_isflatvector(args[1]) || _js_rowlike(args[1]))
        # a row is the vector it transposes, and the transpose of a row is its vector
        r = _js_runtime(mod, args[1])
        return _js_rt(r.code, T; prec = r.prec, ref = r.ref, pure = r.pure)
    elseif f === (*) && any(_js_matlike, args) && any(_js_number_window, args)
        # A matrix times a part of a vector or another matrix's column: times a copy of it.
        return _js_linalg_call(ir, f, Any[_js_number_window(a) ? _js_window_copy(ir, a) : a for a in args], T)
    elseif f === (*) && n > 2 && any(a -> _js_matlike(a) || _js_rowlike(a), args)
        return _js_mul_chain!(ir, args, T)
    elseif f === (*) && n == 2
        a, b = args
        _js_matlike(a) && _js_isflatvector(b) && return _js_product!(ir, :_rk_matvec, args, T)
        _js_matlike(a) && _js_matlike(b) && return _js_product!(ir, :_rk_matmul, args, T)
        _js_rowlike(a) && _js_matlike(b) && return _js_product!(ir, :_rk_vecmat, args, T)
        _js_rowlike(a) && _js_isflatvector(b) && return _js_product!(ir, :_rk_dot, args, T)
        _js_isflatvector(a) && _js_rowlike(b) && return _js_product!(ir, :_rk_outer, args, T)
        if (_js_scalar(a) && _js_matlike(b)) || (_js_matlike(a) && _js_scalar(b))
            return _js_materialize2!(ir, _JsBroadcast(f, Any[a, b], Nothing), T)
        end
    elseif f === (/) && n == 2 && _js_matlike(args[1]) && _js_scalar(args[2])
        return _js_materialize2!(ir, _JsBroadcast(f, Any[args...], Nothing), T)
    elseif f in (+, -) && n == 2 && all(_js_matlike, args)
        x, y = _js_simple!(ir, args[1], "x"), _js_simple!(ir, args[2], "y")
        _js_flush!(ir)
        _js_line!(ir.fn, use(:_rk_samesize) * "(" * x.code * ", " * y.code * ");")
        return _js_materialize2!(ir, _JsBroadcast(f, Any[x, y], Nothing), T)
    elseif f === (-) && n == 1 && _js_matlike(args[1])
        return _js_materialize2!(ir, _JsBroadcast(f, Any[args[1]], Nothing), T)
    elseif f === sum && n == 1 && _js_matlike(args[1])
        code = use(:_rk_msum) * "(" * _js_runtime(mod, args[1]).code * ")"
        # a sum of Booleans is a count
        eltype(_js_type(args[1])) === Bool && return _js_rt(code * " + 0", T; prec = _JS_ADD)
        return _js_rt(code, T)
    elseif f === prod && n == 1 && (_js_matlike(args[1]) || _js_isvector(args[1])) && _js_numeltype(args[1])
        x = _js_runtime(mod, args[1]).code
        return _js_rt(use(:_rk_prod) * "(" * (_js_isvector(args[1]) ? x : use(:_rk_vec) * "(" * x * ")") * ")", T)
    elseif haskey(_JS_EXTREMA, f) && n == 1 && _js_matlike(args[1]) && _js_numeltype(args[1])
        empty = _js_julia_error(f, Matrix{eltype(_js_type(args[1]))}(undef, 0, 0))
        return _js_rt(use(:_rk_mextremum) * "(" * _JS_EXTREMA[f] * ", " * _js_runtime(mod, args[1]).code * ", " *
                      _js_thunk(mod, empty) * ")", T)
    elseif f in (zeros, ones) && n in (2, 3) && _js_isint(args[end-1]) && _js_isint(args[end]) &&
           (n == 2 || (args[1] isa _JsVal && args[1].static && args[1].value in (Float64, Int64)))
        return fresh(:_rk_mfill, Any[_js_static(f === zeros ? 0 : 1), args[end-1], args[end]])
    elseif f === fill && n == 3 && _js_scalar(args[1]) && _js_isint(args[2]) && _js_isint(args[3])
        return fresh(:_rk_mfill, args)
    end
    nothing
end

# A product of several factors, `A * B * v`: from the right when it ends in a
# vector, as Julia's `*(A, B, x)` does, else from the left. Julia may pick
# another order for three matrices, which changes only rounding.
function _js_mul_chain!(ir, args, T)
    mod = ir.fn.mod
    step(a, b) = (R = Core.Compiler.return_type(*, Tuple{_js_argtype(a), _js_argtype(b)});
                  isconcretetype(R) || _js_error(mod, "the product of a `", _js_type(a), "` and a `", _js_type(b),
                                                 "` has no concrete type (", R, ")");
                  _js_call!(ir, *, Any[a, b], R))
    if _js_isvector(args[end]) && all(_js_matlike, args[1:end-1])
        acc = args[end]
        for a in reverse(args[1:end-1])
            acc = step(a, acc)
        end
    else
        acc = args[1]
        for b in args[2:end]
            acc = step(acc, b)
        end
    end
    _js_type(acc) == T || _js_error(mod, "a product of ", length(args), " factors of types (",
                                    join(map(_js_type, args), ", "), ") gives a `", _js_type(acc), "`, not a `", T, "`")
    acc
end

# `sum(m; dims = d)` and kin are keyword calls: `Core.kwcall((dims = d,), sum, m)`.
# `sum(abs2, m; dims = d)` of floats runs the same loops and squares each entry they read.
function _js_kwcall(ir, args, T)
    mod = ir.fn.mod
    squares = length(args) == 4 && args[3] isa _JsVal && args[3].static && args[3].value === abs2
    length(args) == 3 || squares || return nothing
    kw, g, m = args[1], args[2], last(args)
    kw isa _JsVal && kw.static && kw.value isa NamedTuple && g isa _JsVal && g.static || return nothing
    f = g.value
    f in (sum, prod, maximum, minimum) && _js_matlike(m) || return nothing
    squares && !(f === sum && eltype(_js_type(m)) === Float64) && return nothing
    keys(kw.value) == (:dims,) && kw.value.dims in (1, 2) ||
        _js_error(mod, "`", f, "` of a matrix with keywords ", kw.value,
                  " has no JavaScript translation; `dims = 1` and `dims = 2` translate")
    f === sum || _js_numeltype(m) ||
        _js_error(mod, "`", f, "(…; dims)` of a `", _js_type(m), "` has no JavaScript translation")
    d = kw.value.dims
    x = _js_runtime(mod, m).code
    use(s) = _js_use!(mod, s)
    if f in (sum, prod)
        # From the initial value, as Julia's per-dimension reduction starts.
        init, op = f === sum ? ("0", "+") : ("1", "*")
        whole = use(f === sum ? :_rk_sum : :_rk_prod)
        squares && (whole = "((c) => " * whole * "(c.map((v) => v * v)))")
        entry = squares ? "v * v" : "v"
        call = d == 1 ? use(:_rk_reduce1) * "(" * x * ", " * whole * ", (s) => " * init * " " * op * " s, null)" :
               use(:_rk_reduce2) * "(" * x * ", (s, v) => s " * op * " " * entry * ", " * init * ", null)"
    else
        empty = _js_julia_error(f, Matrix{eltype(_js_type(m))}(undef, 0, 0); dims = d)
        pick = _JS_EXTREMA[f]
        call = d == 1 ?
            use(:_rk_reduce1) * "(" * x * ", (c) => " * use(:_rk_extremum) * "(" * pick * ", c, null), null, " *
                _js_thunk(mod, empty) * ")" :
            use(:_rk_reduce2) * "(" * x * ", " * pick * ", null, " * _js_thunk(mod, empty) * ")"
    end
    _js_rt(call, T; pure = false)
end

# --- broadcasts over matrices ------------------------------------------------------------

_js_bcmatrix(l) = _js_matlike(l) || _js_type(l) === BitMatrix || _js_positions_matrix(l) || _js_tuples_matrix(l)
# A matrix of tuples of numbers, such as the states of a reduction over one dimension.
_js_tuples_matrix(v) = (T = _js_type(v); T isa Type && T <: Matrix && _js_uniform_tuple(eltype(T)) &&
                        eltype(eltype(T)) <: _JsNumber)
_js_bc2d_leaf(l) = l isa _JsVal && !l.static && (_js_bcmatrix(l) || _js_rowlike(l))
_js_bc2d(bc) = any(_js_bc2d_leaf, _js_leaves!(Any[], bc))

# A broadcast with a matrix or a row among its operands: one loop over rows and
# one over columns, each dimension of Julia's broadcast length (`dest`, when
# given, is written in place).
function _js_materialize2!(ir::_JsIR, bc::_JsBroadcast, T; dest = nothing)
    mod = ir.fn.mod
    bc = _js_numbers_first!(ir, _js_slices_first!(ir, _js_bcvalues(mod, bc)))
    leaves = _js_leaves!(Any[], bc)
    for l in leaves
        t = _js_type(l)
        (l isa _JsVal && (l.static || t <: Union{Number,Bool} || _js_isvector(l) || _js_isrange(l) ||
                          _js_bcmatrix(l) || _js_rowlike(l) || t <: Ref)) ||
            _js_error(mod, "a broadcast over a `", t, "` has no JavaScript translation ",
                      "(scalars, vectors, ranges and matrices are supported)")
    end
    arrays = filter(l -> l isa _JsVal && ((!l.static && (_js_isvector(l) || _js_bcmatrix(l) || _js_rowlike(l))) ||
                                          _js_isrange(l)), leaves)
    names = Dict{Any,_JsVal}()
    for l in arrays
        haskey(names, l) && continue
        names[l] = _js_isrange(l) ? _js_range!(ir, l, "x") : _js_simple!(ir, l, "x")
    end
    _js_flush!(ir)
    use(s) = _js_use!(mod, s)
    # each operand's extent along rows and along columns
    rowlen(l) = _js_isrange(l) ? _js_range_length(names[l]) : _js_rowlike(l) ? nothing : names[l].code * ".length"
    collen(l) = _js_isvector(l) || _js_isrange(l) ? nothing :
        _js_rowlike(l) ? names[l].code * ".length" : use(:_rk_ncols) * "(" * names[l].code * ")"
    rows = unique(filter(!isnothing, map(rowlen, arrays)))
    cols = unique(filter(!isnothing, map(collen, arrays)))
    if dest !== nothing
        pushfirst!(rows, dest.code * ".length")
        pushfirst!(cols, use(:_rk_ncols) * "(" * dest.code * ")")
        unique!(rows)
        unique!(cols)
    end
    extent(ls) = isempty(ls) ? "1" : length(ls) == 1 ? ls[1] :
        use(dest === nothing ? :_rk_bclen : :_rk_storelen) * "(" * join(ls, ", ") * ")"
    nr, nc = _js_local!(ir.fn, "nr"), _js_local!(ir.fn, "nc")
    _js_line!(ir.fn, "const " * nr * " = " * extent(rows) * ", " * nc * " = " * extent(cols) * ";")
    out = dest === nothing ? _js_local!(ir.fn, "out") : dest.code
    dest === nothing && _js_line!(ir.fn, "const " * out * " = new Array(" * nr * ");")
    i, j, row = _js_local!(ir.fn, "i"), _js_local!(ir.fn, "j"), _js_local!(ir.fn, "row")
    _js_line!(ir.fn, "for (let " * i * " = 0; " * i * " < " * nr * "; " * i * "++) {")
    ir.fn.indent += 1
    _js_line!(ir.fn, "const " * row * " = " * (dest === nothing ? "new Array(" * nc * ")" : out * "[" * i * "]") * ";")
    _js_line!(ir.fn, "for (let " * j * " = 0; " * j * " < " * nc * "; " * j * "++) {")
    ir.fn.indent += 1
    single_rows, single_cols = length(rows) <= 1, length(cols) <= 1
    elements = Dict{Any,String}()
    for l in arrays
        a = names[l]
        elements[l] = if _js_isrange(l)
            # a range of length one is broadcast like any other
            single_rows ? "(" * _js_range_start(a) * " + " * i * ")" :
                "(" * _js_range_start(a) * " + (" * _js_range_length(a) * " === 1 ? 0 : " * i * "))"
        elseif _js_isvector(l)
            single_rows ? a.code * "[" * i * "]" : use(:_rk_bcat) * "(" * a.code * ", " * i * ")"
        elseif _js_rowlike(l)
            single_cols ? a.code * "[" * j * "]" : use(:_rk_bcat) * "(" * a.code * ", " * j * ")"
        else
            single_rows && single_cols ? a.code * "[" * i * "][" * j * "]" :
                use(:_rk_bc2) * "(" * a.code * ", " * i * ", " * j * ")"
        end
    end
    e = _js_element!(ir, bc, elements, i)
    dest === nothing || (e = _js_convert(ir, eltype(dest.T), e))
    _js_line!(ir.fn, row * "[" * j * "] = " * _js_runtime(mod, e).code * ";")
    ir.fn.indent -= 1
    _js_line!(ir.fn, "}")
    dest === nothing && _js_line!(ir.fn, out * "[" * i * "] = " * row * ";")
    ir.fn.indent -= 1
    _js_line!(ir.fn, "}")
    dest === nothing && _js_line!(ir.fn, "if (" * nr * " === 0) " * out * ".cols = " * nc * ";")
    _js_rt(out, dest === nothing ? T : dest.T; ref = true)
end

# --- the methods ---------------------------------------------------------------------------

# RK's own product in kernel recipes (`_native_mul(args...) = *(args...)`).
function _js_function_call(ir::_JsIR, f::typeof(_native_mul), args, T)
    v = _js_linalg_call(ir, *, args, T)
    v === nothing || return v
    v = invoke(_js_function_call, Tuple{_JsIR,Function,Any,Any}, ir, *, args, T)
    v === nothing || return v
    invoke(_js_function_call, Tuple{_JsIR,Function,Any,Any}, ir, f, args, T)
end
for F in (Base.Broadcast.materialize, _native_broadcast_materialize)
    @eval function _js_function_call(ir::_JsIR, f::typeof($F), args, T)
        length(args) == 1 && args[1] isa _JsBroadcast && _js_bc2d(args[1]) &&
            return _js_materialize2!(ir, args[1], T)
        invoke(_js_function_call, Tuple{_JsIR,Function,Any,Any}, ir, f, args, T)
    end
end
function _js_function_call(ir::_JsIR, f::typeof(Base.Broadcast.materialize!), args, T)
    if length(args) == 2 && args[2] isa _JsBroadcast && _js_ismatrix(args[1])
        _js_flush!(ir)
        return _js_materialize2!(ir, args[2], T; dest = _js_simple!(ir, args[1], "dest"))
    end
    invoke(_js_function_call, Tuple{_JsIR,Function,Any,Any}, ir, f, args, T)
end
