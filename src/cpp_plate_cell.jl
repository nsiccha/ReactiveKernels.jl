# `plate_cell` and `plate_partition` in C++. A value the cells read only at
# their own rows (`_cell_row_plan`) is never stored: it is translated where a
# cell reads it, at that row (`_CppCellRows`). A partition is one loop over the
# rows of its label.
struct _CppCellRows
    T::Type           # the array Julia's plan names
    length::String    # the local that holds its length
    read::Function    # (ctx, position) -> the entry there
end
# A partition's sorted table where the runtime holds no tuple of arrays: a
# local for each part.
struct _CppPartitionTable
    parts::Vector{_CppValue}
end
# The rows of one label: positions `first` to `last` of the sorted `rows`, the
# number of cells the key says its plate has, and whether the table is an input.
struct _CppPartitionRows
    rows::_CppValue
    first::String
    last::String
    cells::String
    given::Bool
end
_cpp_unstored(::Union{_CppCellRows,_CppPartitionTable,_CppPartitionRows}) = true
_cpp_operand_type(a::_CppCellRows) = a.T
_cpp_operand_type(::_CppPartitionRows) = Vector{Int}
_cpp_operand_type(x::_CppPartitionTable) = Tuple{(p.T for p in x.parts)...}
_cpp_current(ctx, x::Union{_CppCellRows,_CppPartitionTable,_CppPartitionRows}, name = nothing) = x
_cpp_value(ctx, x::_CppCellRows) = _cpp_error(ctx, "a value the cell reads at rows (a ", x.T,
    ") reached an operation that needs all of it")

function _cpp_name_value!(ctx, name, value)
    name = _cpp_name!(ctx, name)
    _cpp_line!(ctx, "const int64_t $name = $value;")
    name
end

# The entry of a plate's or producer's operand at a row of the plate, where an
# operand of one entry repeats it.
function _cpp_cell_entry(ctx, a, i)
    a isa _CppCellRows && return a.read(ctx, "($(a.length) == 1 ? 1 : $i)")
    _cpp_is_array(a) || return a
    entry = _cpp_broadcast_element(ctx, a, (_CppAxisIndex(i, false),))
    name = _cpp_name!(ctx, :cell_entry)
    _cpp_line!(ctx, (_cpp_has_array(entry.T) ? "auto&& " : "const auto ") * name * " = " * entry.code * ";")
    _CppValue(name, entry.T, entry.owned)
end
# `x[i]` of such a value: an ordinary read, with Julia's bounds check.
function _cpp_cell_ref(ctx, x::_CppCellRows, indices)
    i = length(indices) == 1 ? _cpp_value(ctx, _cpp_expr(ctx, only(indices))) : nothing
    _cpp_cell_read(ctx, x, i)
end
function _cpp_cell_read(ctx, x::_CppCellRows, i)
    i isa _CppValue && i.T <: Integer && i.T !== Bool ||
        _cpp_error(ctx, "a value the cell reads at rows is indexed by one integer")
    at = _cpp_name_value!(ctx, :cell_position, i.code)
    _cpp_guard!(ctx, "$at < 1 || $at > $(x.length)", 3, "std::out_of_range(\"RK cell index\")")
    x.read(ctx, at)
end

# The length of the one axis the operands span; it checks that they agree.
function _cpp_cell_length!(ctx, args)
    n = _cpp_name!(ctx, :cell_count)
    _cpp_line!(ctx, "int64_t $n = 1;")
    for a in args
        a isa _CppCellRows || _cpp_is_array(a) || continue
        a isa _CppCellRows || _cpp_broadcast_rank(a) == 1 || _cpp_error(ctx,
            "a cell of a plate over a ", _cpp_operand_type(a), " is not translated yet; over vectors it is")
        extent = a isa _CppCellRows ? a.length : _cpp_broadcast_extent(a, 1)
        _cpp_line!(ctx, "$n = rk_cpp::broadcast_length($n, $extent);")
    end
    n
end

# A range of a vector (a block of packed parameters) read at one position.
function _cpp_cell_range(ctx, form, args, T)
    x = args[only(form.leaves)]
    part(p) = _cpp_name_value!(ctx, :block_bound, p isa Int ? string(p) : _cpp_value(ctx, args[p.input]).code)
    bounds = map(part, form.literal)
    length(bounds) == 2 && !(x isa _CppCellRows) && _cpp_broadcast_rank(x) == 1 ||
        _cpp_error(ctx, "this range of a value a cell reads at rows is not translated yet")
    lo, hi = bounds
    n = _cpp_name_value!(ctx, :block_length, "$hi < $lo ? 0 : $hi - $lo + 1")
    _cpp_guard!(ctx, "$n > 0 && ($lo < 1 || $hi > $(_cpp_broadcast_extent(x, 1)))", 3,
                "std::out_of_range(\"RK view index\")")
    _CppCellRows(T, n, (ctx, i) -> _cpp_broadcast_element(ctx, x, (_CppAxisIndex("$lo + $i - 1", true),)))
end

function _cpp_cell_producer!(ctx, plan, recipe, op::_CellProducer, args)
    r, form = op.recipe, op.form
    T = _assigned_type(r, only(r.outputs))
    T isa Type && T <: AbstractVector || (T = Vector)
    # The value itself is a vector, whatever abstract type the plan declares.
    isabstracttype(T) && (T = Vector{eltype(T)})
    form.kind === :range_view && return _cpp_cell_range(ctx, form, args, T)
    if _one_part_cell_form(form)
        part = args[only(form.leaves)]
        return _CppCellRows(T, _cpp_cell_length!(ctx, Any[part]), (ctx, i) -> _cpp_cell_entry(ctx, part, i))
    end
    _pointwise_cell_form(form) || _cpp_error(ctx, "no translation for the rows of `", only(r.outputs).name,
        "`, a value of the form ", form.kind)
    n = _cpp_cell_length!(ctx, args[form.leaves])
    function read(ctx, i)
        entries = Any[j in form.leaves ? _cpp_cell_entry(ctx, a, i) : a for (j, a) in enumerate(args)]
        r.op isa _AuthoredPlateOp && return _cpp_plan_call(ctx, r.op.kernel.plan, entries)
        _cpp_written_recipe(ctx, r, r.op, entries)
    end
    _CppCellRows(T, n, read)
end

# The cell of a plate at position `i`: its body over the entries there.
_cpp_cell_at(ctx, op::_AuthoredPlateOp{K,A}, args, i) where {K,A} =
    _cpp_plan_call(ctx, op.kernel.plan, Any[j in A ? a : _cpp_cell_entry(ctx, a, i) for (j, a) in enumerate(args)])
_cpp_cell_axes(::_AuthoredPlateOp{K,A}, args) where {K,A} = Any[a for (j, a) in enumerate(args) if !(j in A)]

function _cpp_call(ctx, op::_CellSelection, args)
    child = _cpp_subcontext(ctx)
    n = _cpp_cell_length!(child, _cpp_cell_axes(op.plate, args[2:end]))
    at = _cpp_name_value!(child, :cell_position, _cpp_value(ctx, args[1]).code)
    _cpp_guard!(child, "$at < 1 || $at > $n", 3, "std::out_of_range(\"RK cell index\")")
    value = _cpp_value(child, _cpp_cell_at(child, op.plate, args[2:end], at))
    _cpp_line!(child, "return $(value.code);")
    _CppValue(_cpp_wrap(ctx, child.lines, value.T), value.T, value.owned)
end

function _cpp_call(ctx, op::_CellSum, args)
    rows, inputs = args[1]::_CppPartitionRows, args[2:end]
    child = _cpp_subcontext(ctx)
    n = _cpp_cell_length!(child, _cpp_cell_axes(op.plate, inputs))
    _cpp_guard!(child, "$n != $(rows.cells)", 1, "std::invalid_argument(\"RK partition key length\")")
    total, k = _cpp_name!(ctx, :partition_sum), _cpp_name!(ctx, :partition_index)
    cell = _cpp_subcontext(child)
    at = _cpp_name_value!(cell, :partition_row,
                          _cpp_broadcast_element(cell, rows.rows, (_CppAxisIndex(k, true),)).code)
    # Of a table that the caller gives, the rows can be those of other data.
    rows.given && _cpp_guard!(cell, "$at < 1 || $at > $n", 3, "std::out_of_range(\"RK partition row\")")
    value = _cpp_repeated_once(() -> _cpp_value(cell, _cpp_cell_at(cell, op.plate, inputs, at)), ctx,
                               filter(a -> a isa _CppValue, inputs))
    value.T in _CPP_SCALAR_TYPES && value.T <: Number || _cpp_error(ctx, "a partition sums numbers, not ", value.T)
    T = Base.promote_op(+, value.T, value.T)
    type = _cpp_type(T)
    _cpp_line!(child, "$type $total = $type{};")
    _cpp_line!(child, "for (int64_t $k = $(rows.first); $k <= $(rows.last); ++$k) {")
    mark = _cpp_loop_mark!(child, cell.lines, value.code)
    append!(child.lines, cell.lines)
    _cpp_line!(child, T <: Integer ?
        "$total = $(_cpp_integer_arithmetic(child, "add", T, total, value.code));" : "$total += $(value.code);")
    mark === nothing || push!(child.lines, _cpp_loop_release(mark))
    _cpp_line!(child, "}")
    _cpp_line!(child, "return $total;")
    _CppValue(_cpp_wrap(ctx, child.lines, T), T)
end

# A partition's own recipes. Its table is the sorted one (`_partition_order`).
function _cpp_call(ctx, ::Union{_PartitionTable,_PartitionOrder}, args)
    key = _cpp_value(ctx, only(args))
    _cpp_is_vector(key) && eltype(key.T) <: Union{Integer,String} && eltype(key.T) !== Bool ||
        _cpp_error(ctx, "a partition's key must be a vector of integers or strings, not ", key.T)
    _cpp_is_portable(ctx) && return _cpp_call(ctx, _partition_order, Any[key])
    order = _cpp_named_array!(ctx, :rows_order, _cpp_call(ctx, sortperm, Any[key]))
    _CppPartitionTable([order, _cpp_named_array!(ctx, :rows_key, _cpp_call(ctx, getindex, Any[key, order]))])
end
function _cpp_named_array!(ctx, name, value)
    name = _cpp_name!(ctx, name)
    _cpp_line!(ctx, "const auto $name = $(value.code);")
    _CppValue(name, value.T, false)
end
_cpp_partition_tables(ctx, tables) = Any[t isa _CppPartitionTable ? t : _cpp_value(ctx, t) for t in tables]
_cpp_call(ctx, ::_PartitionCells, args) = _cpp_call(ctx, length, args)
_cpp_partition_part(table::_CppPartitionTable, i) = table.parts[i]
_cpp_partition_part(table::_CppValue, i) = _CppValue(_cpp_field_code(table.code, i), fieldtype(table.T, i), _cpp_field_owned(table.owned, i))
function _cpp_call(ctx, ::_PartitionLabel, args)
    label = _cpp_value(ctx, args[1])
    found = map(_cpp_partition_tables(ctx, args[2:end])) do table
        keys = _cpp_partition_part(table, 2)
        first, last = (_cpp_call(ctx, f, Any[keys, label]).code for f in (searchsortedfirst, searchsortedlast))
        "($first <= $last)"
    end
    _cpp_guard!(ctx, "!(" * join(found, " || ") * ")", 1,
                "std::invalid_argument(\"plate_partition: no cell has this key\")")
    label
end
function _cpp_call(ctx, op::Union{_PartitionLanes,_PartitionLane}, args)
    table = only(_cpp_partition_tables(ctx, args[1:1]))
    label, cells = (_cpp_value(ctx, a) for a in args[2:3])
    keys = _cpp_partition_part(table, 2)
    first = _cpp_name_value!(ctx, :rows_first, _cpp_call(ctx, searchsortedfirst, Any[keys, label]).code)
    last = _cpp_name_value!(ctx, :rows_last, _cpp_call(ctx, searchsortedlast, Any[keys, label]).code)
    op isa _PartitionLane && _cpp_guard!(ctx, "$first != $last", 1,
        "std::invalid_argument(\"plate_partition: the key does not hold this label exactly once\")")
    rows, given = _cpp_partition_part(table, 1), table isa _CppValue
    given && _cpp_guard!(ctx, "$(_cpp_broadcast_extent(rows, 1)) != $(_cpp_broadcast_extent(keys, 1))", 1,
        "std::invalid_argument(\"plate_partition: a table's rows and keys have one entry per cell each\")")
    _CppPartitionRows(rows, first, last, cells.code, given)
end

# `spec` with the sorted table in place of the `Dict`: a value both halves of
# `cpp_data_split` and their native preparations hold alike.
function _sorted_partitions(spec::KernelSpec)
    g = getfield(spec, :graph)
    any(r -> r.op isa _PartitionTable, g.recipes) || return spec
    recipes = Recipe[r.op isa _PartitionTable ? Recipe(r.id, r.inputs, r.outputs, _PartitionOrder(), r.cost,
        r.cse_key, r.effectful, r.source) : r for r in g.recipes]
    h = Graph(copy(g.values), recipes, copy(g.producers), copy(g.aliases), g.version, nothing, copy(g.checks))
    KernelSpec(h, getfield(spec, :ports), getfield(spec, :port_order), getfield(spec, :have_names),
               getfield(spec, :want_names), nothing)
end
