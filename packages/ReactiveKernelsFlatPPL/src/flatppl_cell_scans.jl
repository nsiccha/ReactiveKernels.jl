# Each cell owns consecutive rows of one matrix. Keep the boundaries until
# a scan over the rows has returned one vector of results per cell.
struct CellRows
    data::MatrixTerm
    layout::CellLayout
end
argument_type(x::CellRows) = argument_type(x.data)
contract_type(x::CellRows) = argument_type(x)
has_contract_type(::CellRows) = true
in_cell(::CellRows) = true

# One matrix per cell. The row counts follow the series and every cell
# uses the same positive column count, known to the target from its shape.
function matrix_layout(ctx, rows, cols)
    layout = get(ctx.layouts, rows, nothing)
    layout !== nothing && all(>(0), layout.lengths) &&
        cols isa Term && is_size(ctx, cols) && cols.bounds !== nothing &&
        first(cols.bounds) == last(cols.bounds) > 0 || return nothing
    layout
end

# 1:(length(v) * k) visits the entries in column order within each cell.
# Both the ends and the total size scale by the number of columns.
function matrix_positions!(ctx, a, b)
    rows, cols = a.mapped ? (a, b) : (b, a)
    layout = matrix_layout(ctx, rows, cols)
    layout === nothing && return nothing
    k = first(cols.bounds)
    Base.Checked.checked_mul(entry_count(layout), k)
    segments = nonempty_segments!(ctx)
    name = once!(ctx, :matrix_positions) do id
        "$id(r, k) = $segments(r.ends .* k, lengthof(r.starts) * k)"
    end
    expanded = CellLayout("$name($(layout.record), $cols)", layout.lengths .* k, false, true)
    cell_positions(ctx, expanded, 1, UnitRange{Int})
end

# A row scan reads one matrix with all series stacked vertically. Row i
# already counts the preceding rows of this column. For a cell starting
# after b rows, skip b*(k-1) more entries and j columns of the current cell.
function reshape_rows!(ctx, values, rows, cols)
    layout = matrix_layout(ctx, rows, cols)
    layout === nothing && throw(NeedsWholeCell())
    m, k = entry_count(layout), first(cols.bounds)
    total = Base.Checked.checked_mul(m, k)
    x = cell_values!(ctx, values)
    layout.lengths .* k == x.layout.lengths ||
        unsupported("incompatible reshape dimensions in a cell")
    positions = once!(ctx, :column_positions) do id
        "$id(i, j, prev, width, k) = i .+ prev .* (k - 1) .+ j .* width"
    end
    offsets = once!(ctx, :column_offsets) do id
        "$id(i, j, before, ends, cells, k) = $positions(i, j, before[cells[i]], " *
        "(ends .- before)[cells[i]], k)"
    end
    by_column = once!(ctx, :by_column) do id
        "$id(v, r, cells, k, z) = v[$offsets(mod.(z, lengthof(r.starts)) .+ 1, " *
        "div.(z, lengthof(r.starts)), $(previous_ends("r")), r.ends, cells, k)]"
    end
    r = layout.record
    code = "$by_column($x, $r, $(entry_cells!(ctx, layout)), $cols, indicesof($x) .- 1)"
    n = Term("lengthof($r.starts)", Int, nothing, (m, m))
    data = stack_columns(Term(code, Float64, total), n, m, k, Matrix{Float64})
    CellRows(data, layout)
end

function row_call!(ctx, f, args, broadcast)
    if !broadcast && f === size && length(args) == 2 && first(args) isa CellRows
        x, d = args
        d isa Term && d.element === Int && d.bounds !== nothing && literal(d) || throw(NeedsWholeCell())
        first(d.bounds) == 1 || return call!(ctx, size, (x.data, d))
        n = cell_length(x.layout)
        ctx.layouts[n] = x.layout
        return know!(ctx, n, x.layout.lengths)
    end
    join = !broadcast && (f === hcat || f === RK._native_hcat)
    broadcast || join || return helper!(ctx, f, args)
    row = findfirst(x -> x isa CellRows, args)
    layout = row === nothing ? common_layout(ctx, args) : args[row].layout
    all(>(0), layout.lengths) || throw(NeedsWholeCell())
    columns = map(args) do x
        if x isa CellRows
            x.layout.lengths == layout.lengths || throw(NeedsWholeCell())
            return x.data
        elseif is_real_cell_vector(x)
            return entry_column(ctx, layout, x, false)
        elseif broadcast && (x isa MatrixTerm && x.rows == 1 ||
                             x isa Term && x.n === nothing)
            return x
        end
        throw(NeedsWholeCell())
    end
    data = join ? hcat_columns!(ctx, columns) : matrix_broadcast!(ctx, f, columns)
    data isa MatrixTerm || throw(NeedsWholeCell())
    CellRows(data, layout)
end

# The argument of the step is a local position. Only a read at that exact
# position can use the global row number of the packed scan.
struct StepRows
    data::MatrixTerm
    position::Term
end
function matrix_index(x::StepRows, i, cols)
    i === x.position && cols === (:) || throw(NeedsWholeCell())
    matrix_index(x.data, Term("item", Int, nothing, (1, x.data.rows)), cols)
end

function row_scan!(ctx, op, step, args)
    shared = RK._scan_shared_parameters(op)
    length(args) >= 3 && args[2] isa CellPositions && args[2].first == 1 &&
        !(2 in shared) && all(j -> j in shared || args[j] isa Function, 3:length(args)) &&
        !RK._scan_includes_init(op) && !RK._scan_has_history(op) || throw(NeedsWholeCell())
    positions = args[2]
    layout = positions.layout
    rows = findall(x -> x isa CellRows, args)
    isempty(rows) && throw(NeedsWholeCell())
    all(j -> args[j].layout.lengths == layout.lengths, rows) || throw(NeedsWholeCell())
    all(j -> j in rows || !in_cell(args[j]), 3:length(args)) || throw(NeedsWholeCell())
    init = args[1]
    fields = init isa NamedTuple && length(init) > 1 ? values(init) : (init,)
    all(x -> x isa Term && is_vector(x) && x.element === Float64, fields) || throw(NeedsWholeCell())
    packed = Any[args...]
    packed[2] = entry_column(ctx, layout, positions, false)
    for j in rows
        packed[j] = args[j].data
    end
    path = scan!(merge(ctx, (; columns=false)), op, step, packed; rows)
    path isa Term && path.element === Float64 || throw(NeedsWholeCell())
    CellValues(path.code, layout)
end

function restarted(x, field="")
    rename(x, "ifelse.(ctx.arg2[item] == 1, ctx.seed$field, state$field)")
end
function restarted(x::NamedTuple)
    NamedTuple{keys(x)}(ntuple(j -> restarted(x[j], ".v$j"), length(x)))
end

# Every cell has a last row. Reading it is safe even on the inactive side
# of a length check, and discards all the intermediate outputs.
function guarded_read(ctx, x::CellValues, i, active)
    ctx.columns || unsupported("lazy branch: expected a plain vector")
    x.mapped && i == cell_length(x.layout) && all(>(0), x.layout.lengths) ||
        throw(NeedsWholeCell())
    Term("$x[$(x.layout.record).ends]", Float64, x.n, nothing, true)
end
