# The counts are an integer data column, in plate order. Keep the range
# separate from a vector slice: only a scan can consume it.
struct CountedPositions <: CellOperand
    counts::Term
    selected::Term
    first::Int
    lengths::Vector{Int}
end
contract_type(::CountedPositions) = UnitRange{Int}
function counted_range(ctx, start, stop)
    ctx.row_scans && literal(start) && start.element === Int && start.bounds !== nothing &&
        stop.mapped && stop.element === Int || return nothing
    from = first(start.bounds)
    from >= 1 || return nothing
    source = get(ctx.values, mapped(stop, false), nothing)
    source isa Deferred && source.f === getindex || return nothing
    counts, ids = source.args
    raw = get(ctx.indices, counts, nothing)
    raw !== nothing && !counts.mapped && occursin(r"^[\w.]+\z", counts.code) || return nothing
    # A plate can also iterate a bound permutation. Its order determines
    # the boundaries, but its total still uses the entire count input.
    selected = counts
    if !counts_to(ids, length(raw))
        order = get(ctx.indices, mapped(ids, false), nothing)
        order !== nothing && length(order) == length(raw) && isperm(order) || return nothing
        raw = raw[order]
        selected = stop
    end
    widths = [n < from ? 0 : n - (from - 1) for n in raw]
    # Also reserve space for initial values or empty markers. Check the
    # sum before the subtraction in the target's size expression.
    foldl(Base.Checked.checked_add, (n for n in raw if n >= from); init=0)
    Base.Checked.checked_add(sum(widths), length(raw))
    CountedPositions(counts, selected, from, widths)
end

# Repeated boundaries are significant. Scatter-add one for every subject
# starting at a position, then a prefix sum gives the subject of each step.
# The extra boundary after the last step can receive trailing empty cells.
# Leave that boundary out before calling the user's step, also for zero steps.
# `slots` has one entry per step and one for the boundary. The text uses only
# the lengths of the filtered positions and of `slots`: FlatPPL Rust knows a
# length for up to 65536 entries, but the entries themselves only up to 4096.
function step_axis!(ctx)
    ends = running_ends!(ctx)
    ids = once!(id -> "$id(i) = i > 1", ctx, :stepids)
    cells = once!(ctx, :stepcells) do id
        "$id(before, slots) = $ends(scatter(indicesof(before) .* 0 .+ 1, lengthof(slots), before .+ 1))" *
        "[indicesof(filter($ids, indicesof(slots)))]"
    end
    axis = once!(ctx, :stepaxis) do id
        "$id(cells, before, widths) = record(cells = cells, values = indicesof(cells) .- before[cells], " *
        "before = before, widths = widths, ends = before .+ widths)"
    end
    steps = once!(ctx, :stepbounds) do id
        "$id(before, widths, total) = $axis($cells(before, zeros(total + 1)), before, widths)"
    end
    once!(ctx, :stepwidths) do id
        "$id(widths, total) = $steps(cat([0], $ends(widths))[indicesof(widths)], widths, total)"
    end
end
# The number of steps of all ranges skip+1:n. A reduction of a filtered integer
# input is a load-time size. Its value inside the broadcast cell would not be a
# size in FlatPPL.
function step_total!(ctx, skip)
    keep = once!(id -> "$id(n) = n > $skip", ctx, Symbol(:keepstep, skip))
    total = once!(ctx, Symbol(:steptotal, skip)) do id
        "$id(n) = sum(filter($keep, n)) - $skip * lengthof(filter($keep, n))"
    end
    total, keep
end
function counted_axis!(ctx, positions)
    bounds = step_axis!(ctx)
    skip = positions.first - 1
    total, keep = step_total!(ctx, skip)
    n = positions.counts
    axis = "$bounds(max.($(positions.selected), $skip) .- $skip, $total($n))"
    # Derive the size of the result from the same input. A zero-length
    # filtered sequence no longer carries a size usable by zeros.
    size = "$total($n) + lengthof($n)"
    (; axis, size, nonempty="lengthof(filter($keep, $n))")
end

# Reinsert initial values or the standard empty-cell marker after the
# recurrence. A local position in the path is offset by its preceding steps.
function counted_path!(ctx, steps, path, seed, widths)
    (; axis, size, nonempty) = steps
    ends, segments = running_ends!(ctx), nonempty_segments!(ctx)
    if seed !== nothing
        layout = once!(ctx, :seeded) do id
            "$id(s, count) = $segments($ends(s.widths .+ 1), count)"
        end
        insert = once!(ctx, :withseeds) do id
            "$id(r, seeds, path) = cat(seeds, path)[ifelse.(r.values .== 1, r.cells, " *
            "lengthof(seeds) .+ indicesof(r.cells) .- r.cells)]"
        end
        r = "$layout($axis, $size)"
        return CellValues("$insert($r, $seed, $path)", CellLayout(r, widths .+ 1, false, true))
    end
    mark = once!(ctx, :emptysteps) do id
        "$id(r, s) = record(ends = r.ends, starts = ifelse.(s.widths[r.cells] .== 0, 2, r.starts), " *
        "values = ifelse.(s.widths[r.cells] .== 0, 1, 1 .+ s.before[r.cells] .+ r.values))"
    end
    layout = once!(ctx, :steppath) do id
        "$id(s, count) = $mark($segments($ends(max.(s.widths, 1)), count), s)"
    end
    r = "$layout($axis, $size - $nonempty)"
    layout = CellLayout(r, widths, true)
    CellValues(real_padding(ctx, "cat([0.0], $path)[$r.values]", layout), layout)
end

# A step reads the vector of its own subject. The target gets the flat
# values and offsets. Check each local subscript before adding the offset.
struct StepVector <: CellOperand
    code::String
    lengths::Vector{Int}
    position::Term
    steps::Vector{Int}
end
contract_type(::StepVector) = Vector{Float64}
function read_index(ctx, x::StepVector, i)
    scalar_index(i) || throw(NeedsWholeCell())
    # j and j plus a fixed offset increase by one on each iteration. For
    # each nonempty range check both ends without expanding the steps.
    shift = get(ctx.offsets, i, nothing)
    moving = i === x.position || (shift !== nothing && shift[1] in (+, -) &&
             shift[2] === x.position && literal(shift[3]))
    moving || literal(i) || throw(NeedsWholeCell())
    lo = first(i.bounds)
    for (n, width) in zip(x.steps, x.lengths)
        n == 0 && continue
        hi = moving ? lo + (n - 1) : lo
        1 <= lo <= hi <= width || unsupported("index outside a scan cell")
    end
    Term("$(x.code).values[$(x.code).before[ctx.axis.cells[item]] + ($i)]", Float64)
end

function position_scan!(ctx, op, step, args)
    shared = RK._scan_shared_parameters(op)
    !(2 in shared) && all(j -> j in shared || args[j] isa Function, 3:length(args)) &&
        !RK._scan_has_history(op) || throw(NeedsWholeCell())
    positions = args[2]
    counted = positions isa CountedPositions
    widths = counted ? positions.lengths : positions.layout.lengths
    if counted
        ctx.counted[] = true
        steps = counted_axis!(ctx, positions)
        axis = steps.axis
    else
        positions.layout.placed || throw(NeedsWholeCell())
        axis = positions.layout.record
    end
    init = first(args)
    seed = init isa NamedTuple && length(init) == 1 ? only(init) : init
    seed isa Term && seed.element === Float64 && (seed.n === nothing || is_cell_scalar(seed)) ||
        throw(NeedsWholeCell())
    seeds = seed.code
    if !seed.mapped
        fill = once!(id -> "$id(value, cell) = value", ctx, :repeated)
        seeds = "$fill.($seed, $axis.ends)"
    end
    inner = merge(local_context(ctx), (; columns=false))
    carry = Term("ifelse(ctx.axis.values[item] == 1, ctx.seeds[ctx.axis.cells[item]], state)", Float64)
    upper = positions.first + max(maximum(widths) - 1, 0)
    position = Term("(ctx.axis.values[item] + $(positions.first - 1))", Int, nothing,
                    (positions.first, upper))
    fields = ["axis = $axis", "seeds = $seeds"]
    params = Any[init isa NamedTuple ? NamedTuple{keys(init)}((carry,)) : carry, position]
    for j in 3:length(args)
        a = args[j]
        name = "ctx.arg$j"
        if a isa Function
            push!(params, a)
        elseif is_real_cell_vector(a)
            # Only actual steps read a vector. Empty input cells need no
            # substitution, including when every cell is empty.
            x = a isa Term ? CellValues("$a.values", cell_layout(ctx, a)) : cell_values!(ctx, a)
            length(x.layout.lengths) == length(widths) || unsupported("incompatible cell axes")
            push!(fields, "arg$j = record(values = $x, before = $(previous_ends(x.layout.record)))")
            push!(params, StepVector(name, x.layout.lengths, position, widths))
        elseif is_cell_scalar(a)
            push!(fields, "arg$j = $a")
            push!(params, Term("$name[ctx.axis.cells[item]]", a.element, nothing, a.bounds))
        elseif a isa Term && !a.mapped
            push!(fields, "arg$j = $a")
            push!(params, formal_arg(ctx, inner, a, name))
        else
            throw(NeedsWholeCell())
        end
    end
    state, output = body!(inner, step, params)
    init isa NamedTuple && state isa NamedTuple && keys(init) == keys(state) && (state = only(state))
    same_carry(carry, state) && state == output || throw(NeedsWholeCell())
    name = "$(ctx.name)_step$(length(ctx.definitions)+1)"
    push!(ctx.definitions, "$name(state, item, ctx) = $state")
    path = "scan($name, 0.0, indicesof($axis.cells), record($(join(fields, ", "))))"
    initial = RK._scan_includes_init(op)
    counted && return counted_path!(ctx, steps, path, initial ? seeds : nothing, widths)
    y = CellValues(path, positions.layout)
    initial ? cell_vcat!(ctx, (seed, y)) : y
end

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
    if length(args) >= 2 && (args[2] isa CountedPositions ||
            args[2] isa CellPositions && RK._scan_includes_init(op))
        return position_scan!(ctx, op, step, args)
    end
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
