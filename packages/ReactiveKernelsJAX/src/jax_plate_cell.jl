# `plate_cell` in JAX: the plan of `_cell_row_plan`, whose producers are read at
# the cell's position.
struct _JaxCellRows
    shape::Vector{String}
    read::Function
end

# A zero-dimensional plate and a selected cell both call the scalar body
# once. In particular an array returned by that body is the cell itself.
Base.@nospecializeinfer function _jax_scalar_plate(ctx, @nospecialize(op::_AuthoredPlateOp), inputs)
    A = _jax_atomic(op)
    body = _jax_body(op)
    function argument(i, value)
        T = _jax_argument_type(value)
        if value.T isa _JaxCellRows
            value
        elseif value.T isa _JaxAggregate && T <: Base.RefValue
            only(value.T.fields)
        elseif T <: Base.RefValue
            _PyVal(value.code, eltype(T), value.static, value.extent, value.limit,
                   value.padded, value.origin, value.field_extents)
        elseif !(i in A) && T <: AbstractArray && ndims(T) == 0
            _PyVal(_py_atom(value.code) * "[()]", eltype(T), value.static)
        else
            value
        end
    end
    function build()
        # Two cells composed into one can use the same formal names.
        for (i, (port, value)) in enumerate(_zip(body.have, inputs))
            ctx.scope.values[canon_id(body.graph, port.id)] = argument(i, value)
        end
        _jax_arm_result(ctx, body)
    end
    arm = _jax_arm_function(ctx, :cell, build)
    value = arm.value
    [_PyVal(_jax_run_arm!(ctx, arm), value.T, value.static, value.extent,
            value.limit, value.padded, value.origin, value.field_extents)]
end

# A capture read at a computed index is an ordinary gather. A singleton
# source cannot broadcast to satisfy an out-of-range index here.
function _jax_cell_read(ctx, rows, i)
    i.T isa Type && i.T <: Integer && i.T !== Bool ||
        _jax_error("a cell producer needs one integer read index", _jax_where(ctx))
    rows.read(_jax_cell_position(ctx, rows.shape, i))
end

# Broadcast the Julia axes only. The trailing storage of a ragged row
# belongs to the cell, and Julia aligns shapes at the first dimension.
function _jax_cell_shape(ctx, v)
    v.T isa _JaxCellRows && return v.T.shape
    if _jax_is_array(v.T)
        R = ndims(v.T)
        isempty(v.extent) || _jax_ragged(v.T) && !_jax_outer_rows(v) ||
            _jax_error("a plate cell with a padded broadcast axis", _jax_where(ctx))
        return [_py_atom(_jax_mapped_array(v)) * ".shape[$(d - 1)]" for d in 1:R]
    end
    _jax_argument_type(v) <: Union{Number,Base.RefValue} ||
        _jax_error("a plate cell over ", _jax_argument_type(v), _jax_where(ctx))
    String[]
end

function _jax_cell_domain(ctx, shapes)
    axes = unique(filter(!isempty, shapes))
    isempty(axes) && return String[]
    length(axes) == 1 && return only(axes)
    domain = _jax_fresh(ctx, :cell_shape)
    args = ["(" * join(reverse(s), ", ") * ",)" for s in axes]
    _jax_emit!(ctx, domain * " = jnp.broadcast_shapes(" * join(args, ", ") * ")[::-1]")
    ["$domain[$(d - 1)]" for d in 1:maximum(length, axes)]
end

# CartesianIndices(shape)[row] uses column-major order. Check the original
# linear position before mapping singleton axes (including an all-ones shape).
function _jax_cell_position(ctx, shape, row)
    n = isempty(shape) ? "1" : join(shape, " * ")
    i = _py_atom(row.code)
    at = _py_atom(_jax_tested_index(ctx, row).code)
    valid = _PyVal("(($at >= 1) & ($at <= $n))", Bool)
    _jax_masked_check(ctx, valid, repr("BoundsError: position outside plate"))
    length(shape) == 1 && return [_jax_integer_interval(row, "1", only(shape))]
    coords = _PyVal[]
    offset = "($i - 1)"
    for width in shape
        axis = _jax_bind!(ctx, :cell_axis, _PyVal("($offset % $width + 1)", Int))
        push!(coords, _jax_integer_interval(axis, "1", width))
        offset = "($offset // $width)"
    end
    coords
end

# The label of a partition can have no row in one of its plates. The cells then
# run at a row of another label, their sum is dropped, and a derivative that is
# infinite there would leave NaN in the gradient (0 times infinity). So a cell
# reads its numbers without a derivative where `rows` is false, as `jax.lax.cond`
# does for the branch it does not take. One entry is cut, not the array it
# comes from: a cut array is a copy for every label.
const _JAX_CELL_ROWS = Ref{Union{Nothing,String}}(nothing)
const _JAX_WITH_ROWS = """
def _rk_with_rows(rows, x):
    # `x`, whose derivative is zero where the label has no row.
    return jnp.where(rows, x, jax.lax.stop_gradient(x))
"""
function _jax_with_rows(ctx, v)
    rows = _JAX_CELL_ROWS[]
    (rows === nothing || v.static || !(v.T isa Type)) && return v
    T = _jax_argument_type(v)
    (T <: AbstractArray ? eltype(T) : T) <: Union{AbstractFloat,Complex} && !_jax_ragged(T) || return v
    _PyVal(_jax_helper!(ctx, "_rk_with_rows", _JAX_WITH_ROWS) * "(" * rows * ", " * v.code * ")",
           v.T, false, v.extent, v.limit, v.padded, v.origin, v.field_extents)
end

function _jax_cell_entry(ctx, v, shape, coords)
    isempty(shape) && return v.T isa _JaxCellRows ? v : _jax_with_rows(ctx, v)
    # The domain check and successful broadcast prove these bounds. Keep
    # them on the index so _jax_index need not emit a callback per operand.
    at = map(shape, coords[1:length(shape)]) do width, i
        _jax_static_integer_bounds(i) == ("1", width) && return i
        index = _PyVal("(1 if $width == 1 else $(i.code))", Int)
        _jax_integer_interval(index, "1", width)
    end
    entry = v.T isa _JaxCellRows ? v.T.read(at) : _jax_index(ctx, v, at)
    _jax_bind!(ctx, :cell_entry, _jax_with_rows(ctx, entry))
end

# A range into a packed vector (for example a block of parameters) is
# another row map. Only its selected position reads the underlying vector.
function _jax_cell_range(ctx, form, inputs)
    source = inputs[only(form.leaves)]
    length(_jax_cell_shape(ctx, source)) == 1 ||
        _jax_error("a cell range into a non-vector", _jax_where(ctx))
    function bound(part)
        part isa Int && return string(part)
        b = _jax_static_scalar!(ctx, inputs[part.input])
        b.static || _jax_error("a dynamic cell range bound", _jax_where(ctx))
        _py_atom(b.code)
    end
    bounds = map(bound, form.literal)
    lo, hi = first(bounds), last(bounds)
    step = length(bounds) == 2 ? "1" : bounds[2]
    n = _jax_fresh(ctx, :block_length)
    stop = step == "1" ? "$hi + 1" : "$hi + (1 if $step > 0 else -1)"
    _jax_emit!(ctx, "$n = len(range($lo, $stop, $step))")
    function read(at)
        i = _py_atom(only(at).code)
        index = _PyVal(step == "1" ? "($lo + $i - 1)" : "($lo + ($i - 1) * $step)", Int)
        _jax_index(ctx, source, [index])
    end
    [_PyVal("", _JaxCellRows([n], read))]
end

# A pointwise producer is a shape and a deferred read. Its index operands
# are read at that position, and the original source performs the gather,
# including its bounds check, on those selected indices alone.
function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe,
                     op::_CellProducer, inputs)
    r, form = op.recipe, op.form
    form.kind === :range_view && return _jax_cell_range(ctx, form, inputs)
    one_part = _one_part_cell_form(form)
    one_part || _pointwise_cell_form(form) ||
        _jax_error("no JAX row translation for ", form.kind, " of ", only(r.outputs).name,
                   _jax_where(ctx))
    shapes = [i in form.leaves ? _jax_cell_shape(ctx, v) : String[]
              for (i, v) in enumerate(inputs)]
    shape = _jax_cell_domain(ctx, shapes)
    one_part && isempty(shape) && (shape = ["1"])
    length(shape) == 1 || _jax_error("a non-vector cell producer", _jax_where(ctx))
    at_row = Dict{Vector{Int},Recipe}()
    function read(at)
        # A gather alone has a finite derivative: its entry is cut where it is read.
        alone = _cell_gather_alone(r)
        args = _PyVal[alone && isempty(s) ? v : _jax_cell_entry(ctx, v, s, at) for (v, s) in _zip(inputs, shapes)]
        one_part && return args[only(form.leaves)]
        if r.op isa _AuthoredPlateOp
            return only(_jax_scalar_plate(ctx, r.op, args))
        end
        held = _held_operands(form) do j
            T = _jax_argument_type(args[j])
            form.roles[j] === :leaf ? T : eltype(T)
        end
        row = get!(() -> _row_recipe(r, form, held), at_row, held)
        only(_jax_recipe(ctx, p, row, row.op, args))
    end
    [_PyVal("", _JaxCellRows(shape, read))]
end

# The arguments of a plate as its cells read them, and the shape each gives
# the plate's domain.
Base.@nospecializeinfer function _jax_cell_arguments(ctx, @nospecialize(plate), inputs)
    A = _jax_atomic(plate)
    args = [i in A ? v : _jax_numeric_tuple(v.T) ?
            _PyVal("jnp.stack(" * v.code * ")", Vector{eltype(v.T)}) :
            _jax_stored_entries(ctx, v) for (i, v) in enumerate(inputs)]
    args, [i in A ? String[] : _jax_cell_shape(ctx, v) for (i, v) in enumerate(args)]
end

function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_CellSelection, inputs)
    row = first(inputs)
    row.T <: Integer && row.T !== Bool ||
        _jax_error("a JAX plate cell needs an integer linear position", _jax_where(ctx))
    args, shapes = _jax_cell_arguments(ctx, op.plate, inputs[2:end])
    coords = _jax_cell_position(ctx, _jax_cell_domain(ctx, shapes), row)
    selected = [_jax_cell_entry(ctx, v, s, coords) for (v, s) in _zip(args, shapes)]
    _jax_scalar_plate(ctx, op.plate, selected)
end
