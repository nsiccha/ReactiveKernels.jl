# Whether an index lies in an array, and the read that is total over indices:
# `checkbounds(Bool, A, i...)` and `get(A, i, default)`. Base writes the
# second as `checkbounds(Bool, A, i) ? A[i] : default`, and the first through
# `eachindex(IndexLinear(), A)` and a comparison of unsigned integers that
# differs between Julia versions. Both are translated from their meaning. A
# padded value (a ragged row in its cell) has its logical length, so its
# padding lies outside.

# Whether integer `indices` lie in `A`, one test per index: each against its
# axis, or one index against the length, as it counts the entries in
# column-major order. `f` is the function an error names. An index of `checkbounds`
# can also be a range with ends that are known (`_jax_range_end`).
function _jax_bounds_tests(ctx::_JaxContext, f, A::_PyVal, indices::Vector{_PyVal})
    T = _jax_argument_type(A)
    ends = _vector(i -> f === checkbounds ? _jax_index_ends(ctx, i) : nothing, Any, indices)
    for (i, e) in _zip(indices, ends)
        e === nothing || continue
        i.T === Bool && _jax_bool_index_error(ctx, i.code)
        i.T isa Type && i.T <: Integer ||
            _jax_error("`", f, "` of a `", T, "` with an index of type `", _jax_argument_type(i),
                       "` (one integer or one per axis translates)", _jax_where(ctx))
    end
    length(indices) == 1 || !isempty(indices) && length(indices) >= ndims(T) ||
        _jax_error("`", f, "` of a `", T, "` with ", length(indices),
                   " indices (one integer or one per axis translates)", _jax_where(ctx))
    _vector(Tuple{_PyVal,_PyVal}, enumerate(indices)) do (d, i)
        n = length(indices) == 1 ? _jax_call(ctx, length, _PyVal[A]) :
            _jax_call(ctx, size, _PyVal[A, _jax_literal(d)])
        if ends[d] !== nothing
            # Julia looks at the two ends. A range without entries lies in every array.
            lo, hi = ends[d]
            return _PyVal("((" * hi.code * " < " * lo.code * ") | ((" * lo.code * " >= 1) & (" * hi.code * " <= " *
                          n.code * ")))", Bool, lo.static && hi.static && n.static), n
        end
        at = _jax_tested_index(ctx, i).code
        _PyVal("((" * at * " >= 1) & (" * at * " <= " * n.code * "))", Bool, i.static && n.static), n
    end
end
# The first and the last index of the range `r`, or `nothing`.
function _jax_index_ends(ctx::_JaxContext, r::_PyVal)
    r.T isa Type && r.T <: AbstractUnitRange || return nothing
    lo, hi = _jax_range_end(ctx, first, r), _jax_range_end(ctx, last, r)
    lo === nothing || hi === nothing ? nothing : (lo, hi)
end
_jax_all_tests(tests) = length(tests) == 1 ? first(only(tests)) :
    _PyVal("(" * join((t.code for (t, _) in tests), " & ") * ")", Bool, all(t.static for (t, _) in tests))

# Indices that a test and a read both use.
_jax_bound_indices!(ctx::_JaxContext, indices) =
    _PyVal[_jax_int_literal(i) || i.T isa Type && i.T <: AbstractUnitRange ? i :
           _jax_bind!(ctx, :index, _jax_tested_index(ctx, i)) for i in indices]

function _jax_function_call(ctx::_JaxContext, ::typeof(checkbounds), args::Vector{_PyVal})
    length(args) >= 3 && _jax_type_of_value(first(args)) === Bool && _jax_is_array(args[2].T) ||
        return _jax_traceable_or_lowered(ctx, checkbounds, args)
    _jax_all_tests(_jax_bounds_tests(ctx, checkbounds, args[2], _jax_bound_indices!(ctx, args[3:end])))
end

# One entry of an array of numbers: an index outside reads an entry that
# exists and selects `default`. Under `jax.vmap` a `jax.lax.cond` on a test
# that differs by lane evaluates both arms anyway, and copies the whole array
# for every lane. The unselected read receives a zero cotangent. No index
# lies in an array without entries, which JAX refuses to index.
const _JAX_GET = """
def _rk_get(x: ArrayLike, index: tuple, default: ArrayLike, shape: tuple | None = None) -> jax.Array:
    # Julia's `get(x, index, default)`: the entry at the one-based `index` where
    # it lies in `shape` (a padded array's valid sizes), else `default`.
    x = jnp.asarray(x)
    index = tuple(jnp.asarray(i, dtype=int) for i in index)
    within = True
    for i, n in zip(index, x.shape if shape is None else shape):
        within = within & (i >= 1) & (i <= n)
    at = tuple(jnp.where(within, i - 1, 0) for i in index)
    entry = x[at] if x.size else jnp.zeros((), dtype=x.dtype)
    return jnp.where(within, entry, default)
"""

function _jax_function_call(ctx::_JaxContext, ::typeof(get), args::Vector{_PyVal})
    length(args) == 3 && _jax_is_array(args[1].T) || return _jax_traceable_or_lowered(ctx, get, args)
    A, index, default = args
    position = _jax_fixed_tuple_type(index)
    indices = _jax_bound_indices!(ctx, position === nothing || position <: NamedTuple ? [index] :
        _vector(k -> _jax_tuple_element(ctx, index, _jax_literal(k)), _PyVal, 1:(fieldcount(position)::Int)))
    tests = _jax_bounds_tests(ctx, get, A, indices)
    T = _jax_branch_type(eltype(A.T), _jax_typeof(default))
    if _jax_selects_number(ctx, A, length(indices), T)
        code = _jax_number_get(ctx, A, indices, tests, default)
        eltype(A.T) === T || (code = "jnp.asarray(" * code * ", dtype=" * _jax_dtype(T) * ")")
        return _PyVal(code, T)
    end
    _jax_conditional(ctx, _jax_bind!(ctx, :within, _jax_all_tests(tests)),
                     () -> _jax_index(ctx, A, indices), () -> default)
end
# Whether a read of `A` by `n` indices is one number of a device array, which
# `_jax_number_get` selects. Any other entry (a row, a record) or layout keeps
# the conditional and its own reads.
function _jax_selects_number(ctx::_JaxContext, A::_PyVal, n::Int, @nospecialize(T))
    ctx.host === nothing && eltype(A.T) <: Number || return false
    T isa Type && isconcretetype(T) && T <: _JaxBranchReal || return false
    A.T <: AbstractVector && return n == 1
    _jax_vector_like(A.T) || _jax_packed_matrix(A) && return false
    isempty(A.extent) ? n in (1, ndims(A.T)) : n == ndims(A.T) && ctx.mod.layout !== :chains
end
function _jax_number_get(ctx::_JaxContext, A::_PyVal, indices, tests, default::_PyVal)
    if !isempty(A.extent) && ctx.mod.layout === :chains
        # A row of the :chains layout has its own read, which is total.
        i, (within, n) = only(indices), only(tests)
        _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
        return "jnp.where(" * within.code * ", _rk_row_entry(" *
               join((A.code, i.code, n.code), ", ") * "), " * default.code * ")"
    end
    x = length(indices) < ndims(A.T) ? "jnp.ravel(" * A.code * ", order=\"F\")" : A.code
    shape = isempty(A.extent) ? _PyVal[] : _PyVal[n for (_, n) in tests]
    _jax_helper!(ctx, "_rk_get", _JAX_GET) * "(" * x * ", " * _jax_tuple_code(indices) * ", " *
        default.code * (isempty(shape) ? "" : ", " * _jax_tuple_code(shape)) * ")"
end
