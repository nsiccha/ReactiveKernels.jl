# An array port carries its physical array and logical extent together. Tuple
# layouts describe authored structure, never a data length or observed shape.
function _jax_port_pack(ctx, v::_PyVal)
    T = _jax_argument_type(v)
    if _jax_is_tuple(T)
        parts = [_jax_port_pack(ctx, _jax_tuple_element(ctx, v, _jax_literal(k)))
                 for k in 1:fieldcount(T)]
        return _jax_tuple_code([_PyVal(first(p), Any) for p in parts]), Tuple(last.(parts))
    end
    isempty(v.extent) && return v.code, nothing
    axes = _jax_padded_axes(v)
    axes == 0 && _jax_error("a value port with an unrepresented padded array layout",
                            _jax_where(ctx))
    "(" * v.code * ", " * v.extent * ")", axes
end

function _jax_port_unpack(ctx, code, T, layout)
    if layout isa Tuple
        values = [_jax_port_unpack(ctx, _py_atom(code) * "[" * string(k - 1) * "]",
                                  fieldtype(T, k), layout[k]) for k in eachindex(layout)]
        value = _jax_call_positional(ctx, tuple, values)
        return !(T <: Tuple) ? _PyVal(value.code, T, value.static, value.extent,
            value.limit, value.padded, value.origin, value.field_extents) : value
    end
    layout === nothing && return _PyVal(code, T)
    _PyVal(_py_atom(code) * "[0]", T, false, _py_atom(code) * "[1]", "", layout)
end

_jax_port_has_layout(::Nothing) = false
_jax_port_has_layout(::Integer) = true
_jax_port_has_layout(layout::Tuple) = any(_jax_port_has_layout, layout)

function _jax_common_port_layout(ctx, a, b)
    a == b && return a
    a === nothing && return b
    b === nothing && return a
    a isa Tuple && b isa Tuple && length(a) == length(b) &&
        return map((x, y) -> _jax_common_port_layout(ctx, x, y), a, b)
    _jax_error("conditional array arms with different padded axes", _jax_where(ctx))
end

# A dense arm uses its physical length when the other arm carries a logical
# one. Both return the same pytree; the selected length remains runtime data.
function _jax_port_pack_as(ctx, v, layout)
    if layout isa Tuple
        parts = [_jax_port_pack_as(ctx, _jax_tuple_element(ctx, v, _jax_literal(k)), layout[k])
                 for k in eachindex(layout)]
        return _jax_tuple_code([_PyVal(p, Any) for p in parts])
    end
    layout === nothing && return v.code
    extent = v.extent
    if isempty(extent)
        count_ones(layout) == 1 ||
            _jax_error("a dense conditional arm matching multiple padded axes", _jax_where(ctx))
        v = _jax_bind!(ctx, :arm_array, v)
        extent = _py_atom(v.code) * ".shape[" * string(trailing_zeros(layout)) * "]"
    end
    "(" * v.code * ", jnp.asarray(" * extent * ", dtype=jnp.int64))"
end

function _jax_conditional_ports(ctx, condition, a, b, T, seldom = false)
    any(arm -> !isempty(arm.value.extent) || any(!isempty, arm.value.field_extents), (a, b)) ||
        return nothing
    converted = map((a, b)) do arm
        outer = ctx.scope
        ctx.scope = arm.scope
        try
            v = _jax_branch_value(ctx, arm.value, T)
            layout = last(_jax_port_pack(ctx, v))
            (_JaxArm(arm.hint, arm.scope, v), layout)
        finally
            ctx.scope = outer
        end
    end
    layouts = last.(converted)
    # Arms stacked from vectors in a plate cell keep their storage layout
    # (`_jax_stacked_storage`), as before 0.2.2, unless the other arm keeps
    # its size on the opposite axis, as `zeros(0, n)` does.
    stacked(arm) = _jax_stacked_packed(arm.value)
    if any(c -> stacked(first(c)), converted) &&
       !any(c -> _jax_packed_matrix(first(c).value) && !stacked(first(c)), converted) &&
       !(Tuple(stacked(arm) ? arm.value.origin.stacked : layout for (arm, layout) in converted) in
         ((1, 2), (2, 1)))
        converted = map(converted) do (arm, layout)
            stacked(arm) || return (arm, layout)
            outer = ctx.scope
            ctx.scope = arm.scope
            try
                v = _jax_stacked_storage(ctx, arm.value, "this conditional")
                (_JaxArm(arm.hint, arm.scope, v), last(_jax_port_pack(ctx, v)))
            finally
                ctx.scope = outer
            end
        end
        layouts = last.(converted)
    end
    # A branch such as isempty(rows) ? zeros(0, n) : stack(rows; dims=1)
    # carries n on the column axis in one arm and the row count in the other,
    # or both sizes in a packed arm. Keep both sizes in the packed matrix
    # layout. A single extent would lose one of them, including the width of
    # a zero-row matrix.
    mixed = !condition.static && a.value.T === b.value.T && T isa Type &&
            T <: Matrix{<:Number} && (layouts in ((1, 2), (2, 1)) ||
                                      any(c -> _jax_packed_matrix(first(c).value), converted))
    layout = mixed ? nothing : _jax_common_port_layout(ctx, layouts...)
    mixed || _jax_port_has_layout(layout) || return nothing
    arms = map(converted) do (arm, _)
        outer = ctx.scope
        ctx.scope = arm.scope
        try
            code = if mixed
                v = _jax_bind!(ctx, :arm_array, arm.value)
                shape = [_jax_padded_size(ctx, v, [_jax_literal(k)]).code for k in 1:2]
                # The arm's static bound on its rows, as the leading size of
                # an empty array that shape evaluation reads: a packed arm's
                # recorded bound, else its storage's.
                bound = _jax_packed_matrix(v) && !isempty(v.limit) ? v.limit :
                        _py_atom(v.code) * ".shape[0]"
                "(" * v.code * ", jnp.asarray([" * join(shape, ", ") * "], dtype=jnp.int64), " *
                    "jnp.zeros((" * bound * ", 0)))"
            else
                _jax_port_pack_as(ctx, arm.value, layout)
            end
            union!(outer.used, arm.scope.used)
            _JaxArm(arm.hint, arm.scope, _PyVal(code, Any))
        finally
            ctx.scope = outer
        end
    end
    value = if condition.static
        _jax_static_branch!(ctx, condition, arms..., Any)
    else
        yes, no = map(arm -> _jax_emit_arm!(ctx, arm), arms)
        op = mixed ? _jax_helper!(ctx, "_rk_matrix_cond", _JAX_MATRIX_COND) :
             layout == 1 && T isa Type && T <: Union{AbstractVector{<:Number},Matrix{<:Number}} ?
             _jax_helper!(ctx, "_rk_row_cond", _JAX_ROW_COND) : "jax.lax.cond"
        _PyVal(_jax_branch_call(ctx, op, condition, yes.callable, no.callable, seldom), Any)
    end
    result = _jax_bind!(ctx, :branch, value)
    mixed && return _PyVal(result.code * "[0]", T, false, result.code * "[1]",
                           result.code * "[2]", 3, _JaxPackedMatrix())
    _jax_port_unpack(ctx, result.code, T, layout)
end

# The branches can have different storage widths, for example an empty
# vector and the compacted rows of a group. Shape evaluation determines a
# common capacity without running either numerical branch.
const _JAX_ROW_COND = """
def _rk_row_cond(predicate, yes, no):
    yes_width = jax.eval_shape(yes)[0].shape[0]
    no_width = jax.eval_shape(no)[0].shape[0]
    if yes_width == no_width:
        return jax.lax.cond(predicate, yes, no)
    width = max(yes_width, no_width)

    def at_width(arm):
        values, length = arm()
        mode = "edge" if values.shape[0] else "constant"
        padding = ((0, width - values.shape[0]),) + ((0, 0),) * (values.ndim - 1)
        return jnp.pad(values, padding, mode=mode), length

    return jax.lax.cond(predicate, lambda: at_width(yes), lambda: at_width(no))
"""

# Opposite padded axes: packing in Julia order costs the larger arm's
# storage, never the product of two independent maxima. An arm that is
# already packed (one dimension) keeps its order. The static row bound is
# useful for a matrix-vector product even when there are no columns.
const _JAX_MATRIX_COND = """
def _rk_matrix_cond(predicate, yes, no):
    a, b = jax.eval_shape(yes), jax.eval_shape(no)
    capacity = max(a[0].size, b[0].size, 1)

    def packed(arm):
        matrix, shape, _ = arm()
        if not matrix.size:
            return jnp.zeros((capacity,), dtype=matrix.dtype), shape
        n = shape[0] * shape[1]
        pos = jnp.minimum(jnp.arange(capacity), jnp.maximum(n - 1, 0))
        if matrix.ndim == 1:
            return jnp.where(n > 0, matrix[jnp.minimum(pos, matrix.size - 1)], 0), shape
        rows = jnp.maximum(shape[0], 1)
        return jnp.where(n > 0, matrix[pos % rows, pos // rows], 0), shape

    block, shape = jax.lax.cond(predicate, lambda: packed(yes), lambda: packed(no))
    return block, shape, max(a[2].shape[0], b[2].shape[0])
"""
