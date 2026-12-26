# Positions in an array of several axes: Julia's `CartesianIndex`es, as
# `argmin(A; dims)` and `findmin(A; dims)` give them. JAX holds a position as the
# tuple of its integers and an array of positions as the tuple of its columns
# (`_jax_columns`), one integer array per axis of `A`. So reading `B[at]` is
# NumPy's `B[rows, cols]`, and `getindex.(at, 2)` is a column.

_jax_position(@nospecialize(T)) = T isa Type && T <: CartesianIndex && isconcretetype(T)
_jax_positions(@nospecialize(T)) = T isa Type && T <: AbstractArray && _jax_position(eltype(T))

# The number of axes of a position type. StaticArrays extends `length` of a type.
_jax_position_axes(@nospecialize(T)) = _runtime_call(length, T)::Int

# The types of the columns that hold entries of type `E`.
_jax_column_types(@nospecialize(E)) = _jax_position(E) ? ntuple(_ -> Int, _jax_position_axes(E)) : fieldtypes(E)

const _JAX_FIRST_EXTREME = raw"""
def _rk_first_extreme(x, axis, largest):
    # Where the first largest or smallest entry is, in Julia's order: -0.0 is
    # below 0.0, and a NaN is both the largest and the smallest entry.
    keys = _rk_order_key(x)
    if largest:
        return jnp.argmax(keys, axis=axis)
    if x.dtype.kind == "f":
        keys = jnp.where(jnp.isnan(x), jnp.iinfo(keys.dtype).min, keys)
    return jnp.argmin(keys, axis=axis)
"""

const _JAX_EXTREME_POSITIONS = raw"""
def _rk_extreme_positions(x, axis, largest):
    # One array of positions, from one, for each axis of x. They have x's shape
    # with `axis` of length one.
    found = jnp.expand_dims(_rk_first_extreme(x, axis, largest), axis) + 1
    def column(k):
        if k == axis:
            return found
        steps = jnp.arange(1, x.shape[k] + 1, dtype=found.dtype)
        return jnp.broadcast_to(steps.reshape([-1 if d == k else 1 for d in range(x.ndim)]), found.shape)
    return tuple(column(k) for k in range(x.ndim))
"""

function _jax_first_extreme!(ctx::_JaxContext)
    _jax_helper!(ctx, "_rk_order_key", _JAX_ORDER_KEY)
    _jax_helper!(ctx, "_rk_first_extreme", _JAX_FIRST_EXTREME)
end

# `argmin(x)` and, of a vector, `findmin(x)` and `findmax(x)`; `argmax(x)` is in jax.jl.
function _jax_function_call(ctx::_JaxContext, ::typeof(argmin), args::Vector{_PyVal})
    length(args) == 1 && ctx.host === nothing && _jax_rank(args[1].T) == 1 &&
        eltype(args[1].T) <: _JaxBranchReal || return _jax_traceable_or_lowered(ctx, argmin, args)
    x = _jax_bind!(ctx, :values, only(args))
    _jax_nonempty_extreme!(ctx, argmin, x)
    # The padding repeats the first entry, which cannot come before it.
    entries = _jax_padded_reduced(ctx, argmin, x, x.code * "[0]")
    index = _jax_first_extreme!(ctx) * "(jnp.asarray(" * entries * "), 0, False) + 1"
    ctx.traced_branches > 0 && (index = _py_conditional(index, "len(" * x.code * ")", "1"))
    _jax_typed_result(Int, [x], index)
end
function _jax_nonempty_extreme!(ctx::_JaxContext, f, x::_PyVal)
    n = _jax_function_call(ctx, length, [x])
    _jax_call(ctx, _runtime_check, [_jax_call(ctx, >, [n, _jax_literal(0)]),
        _PyVal(repr(string(nameof(f)) * " of an empty vector is undefined"), ArgumentError)])
end
function _jax_function_call(ctx::_JaxContext, f::Union{typeof(findmin),typeof(findmax)}, args::Vector{_PyVal})
    length(args) == 1 && ctx.host === nothing && _jax_rank(args[1].T) == 1 &&
        eltype(args[1].T) <: _JaxBranchReal || return _jax_traceable_or_lowered(ctx, f, args)
    x = _jax_bind!(ctx, :values, only(args))
    at = _jax_bind!(ctx, :position, _jax_function_call(ctx, f === findmin ? argmin : argmax, [x]))
    entry = _PyVal(_py_atom(x.code) * "[" * _jax_minus_one(at) * "]", eltype(x.T))
    _jax_call(ctx, tuple, [entry, at])
end

# The same along an axis, a literal `dims`.
function _jax_call_keywords(ctx::_JaxContext,
        f::Union{typeof(argmin),typeof(argmax),typeof(findmin),typeof(findmax)}, args::Vector{_PyVal}, kw)
    isempty(kw) && return _jax_call_positional(ctx, f, args)
    first.(kw) == [:dims] && length(args) == 1 ||
        _jax_error("`", f, "` with the keywords ", join(first.(kw), ", "), " and ", length(args),
                   " arguments has no JAX translation; `", f, "(x; dims = d)` of an array has", _jax_where(ctx))
    x, d = only(args), last(only(kw))
    _jax_adjoint_vector(x.T) && (x = _jax_row_matrix(x))
    ctx.host === nothing && _jax_is_array(x.T) && isempty(x.extent) && !_jax_ragged(x.T) &&
        eltype(x.T) <: _JaxBranchReal && _jax_int_literal(d) && 1 <= parse(Int, d.code) <= ndims(x.T) ||
        _jax_error("`", f, "` over `dims` of a `", x.T, "` has no JAX translation here: it takes a literal ",
                   "`dims` of an array of real numbers whose sizes JAX knows, in the kernel itself",
                   _jax_where(ctx))
    N = ndims(x.T)
    x = _jax_bind!(ctx, :values, x)
    _jax_first_extreme!(ctx)
    find = _jax_helper!(ctx, "_rk_extreme_positions", _JAX_EXTREME_POSITIONS)
    largest = f === argmax || f === findmax ? "True" : "False"
    found = find * "(" * x.code * ", " * string(parse(Int, d.code) - 1) * ", " * largest * ")"
    at = _jax_bind!(ctx, :positions, N == 1 ? _PyVal(found * "[0]", Vector{Int}) :
                                              _PyVal(found, Array{CartesianIndex{N},N}))
    f === argmin || f === argmax ? at :
        _jax_call(ctx, tuple, [_jax_at_positions(ctx, x, N == 1 ? [at] : _jax_position_columns(at)), at])
end

_jax_position_columns(at::_PyVal) = _vector(k -> _jax_column(at, k), _PyVal, 1:_jax_position_axes(eltype(at.T)))

# `x[at]`: the entry at each position. The positions `x`'s own `argmin` gave
# (`checked = false`) lie inside it.
function _jax_at_positions(ctx::_JaxContext, x::_PyVal, columns::Vector{_PyVal}; checked::Bool = false)
    parts = String[_py_infix("-", [c.code, "1"]) for c in columns]
    checked && _jax_array_bounds!(ctx, x, parts, columns, nothing)
    _PyVal(_py_atom(x.code) * "[" * join(parts, ", ") * "]", Array{eltype(x.T),ndims(first(columns).T)})
end

# `x[i]` where `i` is a position or an array of them; `nothing` for another index.
function _jax_position_read(ctx::_JaxContext, x::_PyVal, i::_PyVal; target::Bool)
    single = _jax_position(i.T)
    single || _jax_positions(i.T) || return nothing
    target && _jax_error("writing at a `", i.T, "` has no JAX translation; write with one integer per axis",
                         _jax_where(ctx))
    _jax_position_axes(single ? i.T : eltype(i.T)) == ndims(x.T)::Int ||
        _jax_error("indexing a rank-", ndims(x.T), " array with a `", i.T, "`", _jax_where(ctx))
    i = _jax_bind!(ctx, :positions, i)
    single && return _jax_index(ctx, x, [_jax_position_entry(i, k) for k in 1:(ndims(x.T)::Int)])
    _jax_at_positions(ctx, x, _jax_position_columns(i); checked = true)
end
_jax_position_entry(i::_PyVal, k::Integer) = _PyVal(_py_atom(i.code) * "[" * string(k - 1) * "]", Int)

# `getindex.(at, k)` of an array of positions.
function _jax_position_column(ctx::_JaxContext, at::_PyVal, k::_PyVal)
    _jax_int_literal(k) && 1 <= parse(Int, k.code) <= _jax_position_axes(eltype(at.T)) ||
        _jax_error("`getindex.(at, k)` of an array of positions needs a literal axis `k`", _jax_where(ctx))
    _jax_column(at, parse(Int, k.code))
end
