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
