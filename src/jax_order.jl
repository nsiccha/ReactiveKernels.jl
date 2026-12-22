# The order of values computed in a JAX function: `sort`, `sortperm`,
# `searchsortedfirst` and `searchsortedlast` in Julia's `isless` order (-0.0
# before 0.0, NaN last, equal entries in their order). The host has its own
# (`jax_host.jl`). `median` and `quantile` are recorded sources over `sort`
# (`order_statistics.jl`).

const _JAX_SORT_ORDER = """
def _rk_sort_order(x, reverse=False):
    # The positions, from zero, that sort a vector in Julia's isless order,
    # equal entries in their order.
    keys = _rk_order_key(x)
    return jnp.argsort(jnp.where(reverse, ~keys, keys), stable=True)
"""
const _JAX_SEARCH = """
def _rk_search(v, x, side, dtype):
    # The number of entries of the sorted vector v before x ("left") or up to
    # it ("right") in Julia's isless order of the type both promote to.
    keys = [_rk_order_key(jnp.asarray(value, dtype)) for value in (v, x)]
    return jnp.searchsorted(*keys, side=side)
"""

# A vector of numbers with one length, held by a name. An order of data alone in
# a plate's cell is worked out once, by `prepare_data`.
function _jax_ordered_vector(ctx::_JaxContext, f, args)
    _jax_host_first(ctx) && _jax_error("`", f, "` of data alone belongs in `prepare_data`", _jax_where(ctx))
    x = isempty(args) ? nothing : first(args)
    x !== nothing && x.T isa Type && _jax_is_array(x.T) && _jax_rank(x.T) == 1 && !_jax_ragged(x.T) &&
        isempty(x.extent) && eltype(x.T) <: _JaxBranchReal ||
        _jax_error("`", f, "` of a `", x === nothing ? "nothing" : x.T, "`",
            x === nothing || isempty(x.extent) ? "" : " stored with padding",
            " has no translation in the JAX functions; of a vector of numbers it has", _jax_where(ctx))
    _jax_bind!(ctx, :values, x)
end
function _jax_order(ctx::_JaxContext, f, args::Vector{_PyVal}, kw)
    length(args) == 1 && all(k -> first(k) in (:rev, :by), kw) && allunique(first.(kw)) ||
        _jax_error("`", f, "` with ", length(args), " arguments and the keywords (", join(first.(kw), ", "),
            ") has no translation in the JAX functions; of one vector with `rev` and `by` it has", _jax_where(ctx))
    x = keys = _jax_ordered_vector(ctx, f, args)
    keyword(k) = (i = findfirst(==(k), first.(kw)); i === nothing ? nothing : last(kw[i]))
    by, rev = keyword(:by), keyword(:rev)
    by === nothing || (keys = _jax_ordered_vector(ctx, f, [_jax_broadcast(ctx, _jax_function_of(by), [x])]))
    _jax_helper!(ctx, "_rk_order_key", _JAX_ORDER_KEY)
    order = _jax_helper!(ctx, "_rk_sort_order", _JAX_SORT_ORDER) * "(" * keys.code *
        (rev === nothing ? "" : ", " * rev.code) * ")"
    f === sortperm ? _PyVal(order * " + 1", Vector{Int}) : _PyVal(_py_atom(x.code) * "[" * order * "]", Vector{eltype(x.T)})
end
for f in (sort, sortperm)
    @eval _jax_function_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal}) =
        _jax_order(ctx, $f, args, Pair{Symbol,_PyVal}[])
    @eval function _jax_call_keywords(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal}, kw)
        isempty(kw) && return _jax_call_positional(ctx, $f, args)
        ctx.host === nothing || return invoke(_jax_call_keywords, Tuple{_JaxContext,Any,Vector{_PyVal},Any}, ctx, $f, args, kw)
        _jax_order(ctx, $f, args, kw)
    end
end
for (f, side, shift) in ((searchsortedfirst, "left", " + 1"), (searchsortedlast, "right", ""))
    @eval function _jax_function_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal})
        length(args) == 2 && args[2].T isa Type && args[2].T <: _JaxBranchReal || _jax_error("`", $f,
            "` of anything but a vector and a number has no translation in the JAX functions", _jax_where(ctx))
        v = _jax_ordered_vector(ctx, $f, args)
        _jax_helper!(ctx, "_rk_order_key", _JAX_ORDER_KEY)
        _jax_typed_result(Int, args, _jax_helper!(ctx, "_rk_search", _JAX_SEARCH) *
            "(" * v.code * ", " * args[2].code * ", " * $(repr(side)) * ", " *
            _jax_type_value(promote_type(eltype(v.T), args[2].T)).code * ")" * $shift)
    end
end
