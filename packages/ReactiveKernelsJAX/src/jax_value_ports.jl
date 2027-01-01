# The layout of a port that carries a vector of records whose vector fields have
# lengths of their own: which fields those are (`_jax_padded_fields`). The port's
# lengths are a tree with one entry per field, `None` for the others.
struct _JaxFieldLengths
    fields::Int
    _JaxFieldLengths(fields) = new(_field(Int, fields))
end

# An array port carries its physical array and logical extent together. Tuple
# layouts describe authored structure, never a data length or observed shape.
function _jax_port_pack(ctx, v::_PyVal)
    T = _jax_argument_type(v)
    if _jax_is_tuple(T)
        parts = Any[_jax_port_pack(ctx, _jax_tuple_element(ctx, v, _jax_literal(k)))
                    for k in 1:fieldcount(T)]
        return _jax_tuple_code(_PyVal[_PyVal(first(p)::String, Any) for p in parts]),
               _tuple(last(p) for p in parts)
    end
    _jax_row_count(v) in ("", v.extent) || _jax_error("a branch gives a `", v.T, "` whose number of rows depends on ",
                                             "values, which has no JAX translation yet", _jax_where(ctx))
    isempty(v.extent) && return v.code, nothing
    records = _jax_tuple_valued(v.T) && v.T <: AbstractVector && _jax_entry_lengths(v)
    axes = records ? _jax_padded_fields(v) : _jax_padded_axes(v)
    axes == 0 && _jax_error("a value port with an unrepresented padded array layout",
                            _jax_where(ctx))
    "(" * v.code * ", " * v.extent * ")", records ? _JaxFieldLengths(axes) : axes
end

function _jax_port_unpack(ctx, code, T, layout)
    if layout isa Tuple
        values = _vector(k -> _jax_port_unpack(ctx, _py_atom(code) * "[" * string(k - 1) * "]",
                                               fieldtype(T, k), layout[k]), _PyVal, eachindex(layout))
        value = _jax_call_positional(ctx, tuple, values)
        return !(T <: Tuple) ? _PyVal(value.code, T, value.static, value.extent,
            value.limit, value.padded, value.origin, value.field_extents) : value
    end
    layout === nothing && return _PyVal(code, T)
    # `padded` names the axes of an array of numbers, but the fields of records.
    padded = layout isa _JaxFieldLengths ? layout.fields : _jax_tuple_valued(T) ? 0 : layout
    _PyVal(_py_atom(code) * "[0]", T, false, _py_atom(code) * "[1]", "", padded)
end

_jax_port_has_layout(::Nothing) = false
_jax_port_has_layout(::Union{Integer,_JaxFieldLengths}) = true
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
        parts = Any[_jax_port_pack_as(ctx, _jax_tuple_element(ctx, v, _jax_literal(k)), layout[k])
                    for k in eachindex(layout)]
        return _jax_tuple_code(_PyVal[_PyVal(p::String, Any) for p in parts])
    end
    layout === nothing && return v.code
    ctx.host === nothing && !_jax_ragged(v.T) && (v = _jax_row_array(ctx, v))
    extent = v.extent
    if layout isa _JaxFieldLengths
        isempty(extent) && _jax_error("a branch gives a `", v.T, "` whose vectors have lengths of their own in ",
                                      "one arm only, which has no JAX translation yet", _jax_where(ctx))
        return "(" * v.code * ", jax.tree_util.tree_map(lambda n: jnp.asarray(n, dtype=jnp.int64), " * extent * "))"
    end
    if isempty(extent)
        count_ones(layout) == 1 ||
            _jax_error("a dense conditional arm matching multiple padded axes", _jax_where(ctx))
        v = _jax_bind!(ctx, :arm_array, v)
        extent = _py_atom(_jax_mapped_array(v)) * ".shape[" * string(trailing_zeros(layout)) * "]"
    end
    "(" * v.code * ", jnp.asarray(" * extent * ", dtype=jnp.int64))"
end

# A local that a branch's arm or a loop's step gives another length leaves it
# with that length, as a port: its array beside its length. A local whose
# length stays keeps the one it had, a name from outside, and crosses alone.

# How many rows a vector of records has, where the others are padding. Its layout holds
# that, its `extent` only the lengths of its fields. And whether `v` is or holds such a one.
_jax_row_count(v::_PyVal) = v.origin isa _JaxRecordLayout && _jax_is_array(v.T) ? v.origin.axis_extent : ""
_jax_counts_rows(v::_PyVal) = v.origin isa _JaxRecordLayout &&
    (_jax_is_array(v.T) ? !isempty(v.origin.axis_extent) : _any_of(_jax_counts_rows, v.origin.fields))
# `v` as it crosses a branch, where the local that holds it keeps the count.
_jax_without_row_count(v::_PyVal) = !_jax_counts_rows(v) ? v : _jax_with_origin(v,
    _jax_is_array(v.T) ? _JaxRecordLayout(v.origin.fields, "", 0) :
    _JaxRecordLayout(_vector(_jax_without_row_count, _PyVal, v.origin.fields), v.origin.axis_extent, v.origin.padded_axes))
# Whether `v` is or holds a vector of records that is read by its layout.
_jax_layout_rows_in(v::_PyVal) = v.origin isa _JaxRecordLayout &&
    (_jax_is_array(v.T) ? !isempty(v.origin.axis_extent) || _jax_nested_records(v.T) :
     _any_of(_jax_layout_rows_in, v.origin.fields))
# A vector of nested records from another scope, all of whose rows count.
_jax_read_by_layout(v::_PyVal) = v.origin === nothing && _jax_nested_records(v.T) ?
    _jax_with_origin(v, _jax_element_layout(eltype(v.T))) : v
# What stays known of the local `v` where an arm or a step may give it another value of the
# same lengths: how its rows are stored and how many there are, and nothing of the values.
function _jax_handed_origin(v::_PyVal)
    _jax_is_constant(v) && return _JaxSometimesIrrational()
    _jax_layout_rows_in(v) || _jax_has_constant(v) || return _jax_carried_origin(v)
    fields = _vector(_PyVal, v.origin.fields) do f
        _PyVal("", f.T, false, "", "", f.padded, _jax_handed_origin(f), f.field_extents)
    end
    _JaxRecordLayout(fields, v.origin.axis_extent, v.origin.padded_axes)
end

# Whether a local has the same lengths in `a` and in `b`, by their code.
function _jax_same_lengths(a::_PyVal, b::_PyVal)
    isempty(a.extent) && isempty(b.extent) && !_jax_counts_rows(a) && !_jax_counts_rows(b) && return true
    if _jax_is_tuple(a.T) && _jax_is_tuple(b.T) && fieldcount(a.T) == fieldcount(b.T)
        return _all_of(1:fieldcount(a.T)) do k
            _jax_has_lengths(fieldtype(a.T, k)) || return true
            _jax_same_lengths(_jax_record_field(a, k), _jax_record_field(b, k))
        end
    end
    _jax_row_count(a) == _jax_row_count(b) && a.extent == b.extent &&
        (isempty(a.extent) || _jax_padded_axes(a) == _jax_padded_axes(b))
end
_jax_has_lengths(@nospecialize(T)) = _jax_is_array(T) || _jax_is_tuple(T)

# The layout of the port that carries the lengths of `v`, a value of the local `n`, or
# of the branch itself where `n` is nothing.
function _jax_length_layout(ctx, n, v::_PyVal)
    isempty(v.extent) && !_jax_counts_rows(v) && return nothing
    if _jax_is_tuple(v.T)
        fields = Any[_jax_has_lengths(fieldtype(v.T, k)) ? _jax_length_layout(ctx, n, _jax_record_field(v, k)) : nothing
                     for k in 1:fieldcount(v.T)]
        return Tuple(fields)
    end
    # A list of rows of numbers: their lengths, or how many rows there are too.
    rows = _jax_ragged(v.T) && v.T <: Vector && eltype(v.T) <: Vector{<:Number} && !_jax_slots(v)
    rows && return _jax_group_rows(v) ? :group : :rows
    axes = _jax_slots(v) || _jax_ragged(v.T) || _jax_tuple_valued(v.T) ? 0 : _jax_padded_axes(v)
    axes == 0 && _jax_error(n === nothing ? "the value" : "`$n`", ", a `", v.T, "`, gets other lengths in a branch or a loop, ",
                            "which has no JAX translation yet", _jax_where(ctx))
    axes
end
_jax_common_lengths(ctx, a, b) =
    a isa Tuple && b isa Tuple && length(a) == length(b) ? map((x, y) -> _jax_common_lengths(ctx, x, y), a, b) :
    a isa Symbol && b isa Symbol && a !== b ? :group : _jax_common_port_layout(ctx, a, b)

# `v` as a port of `layout`, its numbers with a fixed dtype as a carry's
# (`_jax_carry_value`), and the type of that port.
function _jax_length_port(ctx, v::_PyVal, layout)
    if layout isa Tuple
        t = _jax_bind!(ctx, :carried, v)
        parts = _vector(k -> _jax_length_port(ctx, _jax_tuple_element(ctx, t, _jax_literal(k)), layout[k]), _PyVal, eachindex(layout))
        return _PyVal(_jax_tuple_code(parts), Tuple{Any[p.T for p in parts]...})
    end
    layout === nothing && return (w = _jax_carry_value(ctx, v); _PyVal(w.code, w.T))
    layout isa Symbol || return _PyVal(_jax_port_pack_as(ctx, v, layout), Tuple{v.T,Int})
    v = _jax_bind!(ctx, :rows, v)
    integers(code) = "jnp.asarray(" * code * ", dtype=jnp.int64)"
    lengths = isempty(v.extent) ? "jnp.full(" * _py_atom(v.code) * ".shape[:1], " * _py_atom(v.code) * ".shape[1], dtype=jnp.int64)" :
        integers(_jax_row_lengths(v))
    layout === :rows && return _PyVal("(" * v.code * ", " * lengths * ")", Tuple{v.T,Vector{Int}})
    count = integers(_jax_group_rows(v) ? first(v.field_extents) : _py_atom(v.code) * ".shape[0]")
    _PyVal("(" * v.code * ", (" * count * ", " * lengths * "))", Tuple{v.T,Tuple{Int,Vector{Int}}})
end
# A local of type `T` from its port.
function _jax_length_unport(ctx, code, T, layout)
    if layout isa Tuple
        fields = _vector(k -> _jax_length_unport(ctx, _py_atom(code) * "[" * string(k - 1) * "]", fieldtype(T, k), layout[k]),
                         _PyVal, eachindex(layout))
        v = _jax_record_value(fields, T)
        return _PyVal(v.code, T, false, v.extent, v.limit, v.padded, v.origin, v.field_extents)
    end
    layout isa Symbol || return _jax_read_by_layout(_jax_port_unpack(ctx, code, T, layout))
    array, lengths = _jax_length_pair(code)
    layout === :rows ? _PyVal(array, T, false, lengths, "", 0) :
        _jax_group_value(array, T, _jax_length_pair(lengths)...)
end
# Where a value holds arrays beside a length, as paths of Python positions.
function _jax_length_paths!(paths, layout, path)
    layout isa Tuple && return _each(k -> _jax_length_paths!(paths, layout[k], path * string(k - 1) * ", "), eachindex(layout))
    layout === nothing || push!(paths, "(" * path * ")")
    nothing
end

# A loop finds that a step changes a local's length when it has translated the
# body, which read the length from before the loop. It is translated again with
# the local entering as a port (`_jax_settled_carry`): this is its origin then.
struct _JaxMovingLength
    layout::Any
    origin::Any
end
struct _JaxCarryLengths <: Exception
    layouts::Dict{Symbol,Any}
end
_jax_moving(v::_PyVal) = v.origin isa _JaxMovingLength
_jax_moving_local(v::_PyVal, layout) =
    _PyVal(v.code, v.T, v.static, v.extent, v.limit, v.padded,
           _JaxMovingLength(layout, _jax_moving(v) ? v.origin.origin : v.origin), v.field_extents)
function _jax_moving_entry(ctx, v::_PyVal)
    port = _jax_length_port(ctx, _PyVal(v.code, v.T, v.static, v.extent, v.limit, v.padded,
                                        v.origin.origin, v.field_extents), v.origin.layout)
    _PyVal(port.code, v.T, false, "", "", 0, v.origin)
end
# Raise where a step leaves a carried local with a length that its `initial` does not carry.
function _jax_carry_lengths(ctx::_JaxContext, carried, initial)
    layouts = Dict{Symbol,Any}()
    for (n, v) in _zip(carried, initial)
        left = ctx.locals[n]
        _jax_has_lengths(left.T) || continue
        if _jax_moving(v)
            layout = _jax_common_lengths(ctx, v.origin.layout, _jax_length_layout(ctx, n, left))
            layout === v.origin.layout || (layouts[n] = layout)
        elseif !_jax_same_lengths(v, left)
            layouts[n] = _jax_common_lengths(ctx, _jax_length_layout(ctx, n, v), _jax_length_layout(ctx, n, left))
        end
    end
    isempty(layouts) || throw(_JaxCarryLengths(layouts))
    nothing
end
# The local that enters a loop's body as `name`, and what it leaves a step as. An array enters with
# its Julia type where types are compared, and each step has to leave it that (`_jax_carry_arrays`).
function _jax_carried_local(ctx, name, v::_PyVal)
    _jax_moving(v) && return _jax_length_unport(ctx, name, v.T, v.origin.layout)
    _jax_note_same_rows!(ctx, name, v)
    _PyVal(name, v.T, false, v.extent, v.limit, v.padded,
           something(_jax_typed_origin(ctx, v), Some(_jax_keeps_types(ctx) ? _jax_kept_array(v) : nothing)), v.field_extents)
end
_jax_carried_left(ctx, left::_PyVal, v::_PyVal) =
    _jax_moving(v) ? _PyVal(_jax_length_port(ctx, left, v.origin.layout).code, v.T) : left

# Even a pair of fixed-length vectors needs a length beside the array if
# their sizes differ. Carry it through the same lazy branch as a padded row.
function _jax_different_widths(a, b)
    all(v -> v.T isa Type && v.T <: AbstractVector{<:Number} && isempty(v.extent) &&
             _jax_fixed_dims(v) !== nothing, (a, b)) && _jax_fixed_dims(a) != _jax_fixed_dims(b)
end
function _jax_conditional_ports(ctx, condition, a, b, T, seldom = false)
    widths = !condition.static && _jax_different_widths(a.value, b.value)
    widths || _any_of(arm -> !isempty(arm.value.extent) || _any_of(!isempty, arm.value.field_extents) ||
               _jax_counts_rows(arm.value), (a, b)) ||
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
    if _any_of(c -> stacked(first(c)), converted) &&
       !_any_of(c -> _jax_packed_matrix(first(c).value) && !stacked(first(c)), converted) &&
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
                                      _any_of(c -> _jax_packed_matrix(first(c).value), converted))
    layout = widths ? 1 : mixed ? nothing : _jax_common_port_layout(ctx, layouts...)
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
             _jax_helper!(ctx, "_rk_row_cond", _JAX_ROW_COND) :
             layout == 1 && T isa Type && _jax_columns(T) ?
             _jax_helper!(ctx, "_rk_records_cond", _JAX_RECORDS_COND) : "jax.lax.cond"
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

# The same of records, each column of which is one array.
const _JAX_RECORDS_COND = """
def _rk_records_cond(predicate, yes, no):
    widths = [jax.tree_util.tree_leaves(jax.eval_shape(arm)[0])[0].shape[0] for arm in (yes, no)]
    if widths[0] == widths[1]:
        return jax.lax.cond(predicate, yes, no)

    def at_width(arm):
        records, length = arm()

        def pad(column):
            padding = ((0, max(widths) - column.shape[0]),) + ((0, 0),) * (column.ndim - 1)
            return jnp.pad(column, padding, mode="edge" if column.size else "constant")

        return jax.tree_util.tree_map(pad, records), length

    return jax.lax.cond(predicate, lambda: at_width(yes), lambda: at_width(no))
"""

# A conditional whose arms leave arrays beside their lengths: those at `paths`
# may have other storage widths in the two arms, and take the larger one.
const _JAX_LENGTHS_COND = """
def _rk_lengths_cond(paths):
    def at(tree, path):
        for k in path:
            tree = tree[k]
        return tree

    def with_leaf(tree, path, leaf):
        if not path:
            return leaf
        return tuple(with_leaf(t, path[1:], leaf) if k == path[0] else t for k, t in enumerate(tree))

    def cond(predicate, yes, no):
        shapes = [jax.eval_shape(arm) for arm in (yes, no)]
        wide = [path for path in paths if at(shapes[0], path)[0].shape != at(shapes[1], path)[0].shape]
        if not wide:
            return jax.lax.cond(predicate, yes, no)

        def at_width(arm):
            left = arm()
            for path in wide:
                values, lengths = at(left, path)
                sizes = [at(s, path)[0].shape for s in shapes]
                padding = [(0, max(a, b) - n) for a, b, n in zip(*sizes, values.shape)]
                mode = "edge" if values.size else "constant"
                if isinstance(lengths, tuple):
                    lengths = (lengths[0], jnp.pad(lengths[1], padding[0]))
                left = with_leaf(left, path, (jnp.pad(values, padding, mode=mode), lengths))
            return left

        return jax.lax.cond(predicate, lambda: at_width(yes), lambda: at_width(no))

    return cond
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
