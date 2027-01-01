# Positions in a matrix, Julia's `CartesianIndex`es, and truth values along a
# dimension. A position is the array of its integers, as a tuple is, and an
# array of positions the array (of rows, for a matrix) of those.

_js_positions_vector(v) = (T = _js_type(v); T isa Type && T <: Vector && _js_position(eltype(T)))
_js_positions_matrix(v) = (T = _js_type(v); T isa Type && T <: Matrix && _js_position(eltype(T)))
# A comparison broadcast over a matrix (`A .> c`) is a `BitMatrix` natively.
_js_truth_matrix(v) = _js_type(v) === BitMatrix || _js_matlike(v) && eltype(_js_type(v)) === Bool

merge!(_JS_RUNTIME, Dict{Symbol,Tuple{String,Vector{Symbol}}}(
    # Where each column (`d` is 1) or row (`d` is 2) has its first extreme entry.
    :_rk_positions => ("""
function _rk_positions(m, d, find, empty) {
  const rows = m.length, cols = _rk_ncols(m);
  if (d === 1) {
    if (rows === 0 && cols > 0) throw empty();
    const out = new Array(cols), c = new Array(rows);
    for (let j = 0; j < cols; j++) {
      for (let i = 0; i < rows; i++) c[i] = m[i][j];
      out[j] = [find(c, empty)[1], j + 1];
    }
    return [out];
  }
  if (cols === 0 && rows > 0) throw empty();
  const out = new Array(rows);
  for (let i = 0; i < rows; i++) out[i] = [[i + 1, find(m[i], empty)[1]]];
  if (rows === 0) out.cols = 1;
  return out;
}""", [:JuliaError, :_rk_ncols]),
    :_rk_entries_at => ("""
function _rk_entries_at(m, at) {
  const out = new Array(at.length);
  for (let k = 0; k < at.length; k++) out[k] = _rk_at2(m, at[k][0], at[k][1]);
  return out;
}""", [:_rk_at2]),
    :_rk_entries_at_rows => ("""
function _rk_entries_at_rows(m, at) {
  const out = new Array(at.length);
  for (let i = 0; i < at.length; i++) out[i] = _rk_entries_at(m, at[i]);
  if (at.length === 0) out.cols = _rk_ncols(at);
  return out;
}""", [:_rk_entries_at, :_rk_ncols]),
    # `m[k]` for a matrix `k` of positions counted down the columns.
    :_rk_entries_at_linear => ("""
function _rk_entries_at_linear(m, k) {
  const out = new Array(k.length);
  for (let i = 0; i < k.length; i++) out[i] = Array.from(k[i], (at) => _rk_at_linear(m, at));
  if (k.length === 0) out.cols = _rk_ncols(k);
  return out;
}""", [:_rk_at_linear, :_rk_ncols]),
))

# The calls of this file; `nothing` for every other.
function _js_position_call(ir, f, args, T)
    n = length(args)
    f === Core.kwcall && return n in (3, 4) ? _js_along!(ir, args, T) : nothing
    f in (vec, getindex, size, length) && n >= 1 || return nothing
    mod, x = ir.fn.mod, args[1]
    use(s) = _js_use!(mod, s)
    if f === vec && (_js_positions_matrix(x) || _js_type(x) === BitMatrix)
        return _js_fcall(ir, use(:_rk_vec), args, T; pure = false)
    elseif f in (size, length) && n == 1 && _js_positions_matrix(x)
        x = _js_simple!(ir, x, "at")
        cols = _js_fcall(ir, use(:_rk_ncols), Any[x], Int64)
        rows = _js_rt(x.code * ".length", Int64)
        return f === size ? _JsTuple(Any[rows, cols], T) : _js_call!(ir, *, Any[rows, cols], Int64)
    elseif f === getindex && n == 2 && _js_position(_js_type(x))
        k = _js_static_int(args[2])
        k !== nothing && 1 <= k <= length(_js_type(x)) ||
            _js_error(mod, "a `", _js_type(x), "` needs one axis written as an integer as its index")
        return _js_rt(_js_runtime(mod, x).code * "[" * string(k - 1) * "]", Int64)
    elseif f === getindex && n == 2 && _js_positions_matrix(x) && _js_isint(args[2])
        return _js_fcall(ir, use(:_rk_at_linear), args, T)
    elseif f === getindex && n == 2 && _js_matlike(x)
        i = args[2]
        if _js_position(_js_type(i))
            i = _js_simple!(ir, i, "at")
            return _js_fcall(ir, use(:_rk_at2), Any[x, (_js_rt(i.code * "[$k]", Int64) for k in 0:1)...], T)
        end
        _js_positions_vector(i) && return _js_fcall(ir, use(:_rk_entries_at), args, T; pure = false)
        _js_positions_matrix(i) && return _js_fcall(ir, use(:_rk_entries_at_rows), args, T; pure = false)
        _js_positions_of_matrix(i) && _js_ismatrix_type(T) &&
            return _js_fcall(ir, use(:_rk_entries_at_linear), Any[x, _js_rowlike(i) ? _js_row_matrix(mod, i) : i], T; pure = false)
    end
    nothing
end

# `argmin`, `argmax`, `findmin`, `findmax`, `any` and `all` of a matrix along `dims`.
function _js_along!(ir, args, T)
    mod = ir.fn.mod
    kw, g, x = args[1], args[2], last(args)
    kw isa _JsVal && kw.static && kw.value isa NamedTuple && g isa _JsVal && g.static || return nothing
    f = g.value
    extreme = f in (argmin, argmax, findmin, findmax) && length(args) == 3 && _js_matlike(x) && _js_numeltype(x)
    truth = f in (any, all) && (length(args) == 4 ? _js_matlike(x) : _js_truth_matrix(x))
    extreme || truth || return nothing
    keys(kw.value) == (:dims,) && kw.value.dims in (1, 2) ||
        _js_error(mod, "`", f, "` of a matrix with keywords ", kw.value,
                  " has no JavaScript translation; `dims = 1` and `dims = 2` translate")
    d = kw.value.dims
    use(s) = _js_use!(mod, s)
    if truth
        length(args) == 4 && (x = _js_materialize!(ir, _JsBroadcast(args[3].value, Any[x], Nothing), Matrix{Bool}))
        code, start, op = _js_runtime(mod, x).code, f === all, f === all ? "&&" : "||"
        whole = "(c) => c." * (f === all ? "every" : "some") * "((v) => v)"
        return _js_rt(d == 1 ? use(:_rk_reduce1) * "(" * code * ", " * whole * ", null, null)" :
                      use(:_rk_reduce2) * "(" * code * ", (s, v) => s " * op * " v, " * string(start) * ", null)",
                      T; pure = false)
    end
    x = _js_simple!(ir, x, "x")
    empty = _js_julia_error(f, zeros(d == 1 ? (0, 1) : (1, 0)); dims = d)
    find = use(f in (argmin, findmin) ? :_rk_findmin : :_rk_findmax)
    P = f in (argmin, argmax) ? T : fieldtype(T, 2)
    at = _js_rt(use(:_rk_positions) * "(" * join((x.code, string(d), find, _js_thunk(mod, empty)), ", ") * ")", P; pure = false)
    f in (argmin, argmax) && return at
    at = _js_simple!(ir, at, "at")
    _JsTuple(Any[_js_fcall(ir, use(:_rk_entries_at_rows), Any[x, at], fieldtype(T, 1); pure = false), at], T)
end
