# Cell-local vector gathers. Keep the matrix-free index calculation in
# the target and use the original integer columns only to check bounds.
abstract type CellOperand end

struct CellInput{T} <: CellOperand
    code::String
    data::Vector{T}
    n::Int
    mapped::Bool
end
Base.print(io::IO, x::CellInput) = print(io, x.code)
function input(code, data::Union{Vector{Vector{Int}},Vector{Tuple{Int}},Vector{Tuple{}}})
    isempty(data) && unsupported("empty outer column")
    CellInput(code, data, length(data), false)
end
map_cells(x::CellInput, flag) = CellInput(x.code, x.data, x.n, flag)
contract_type(x::CellInput{T}) where {T} = x.mapped ? T : Vector{T}

# A package that constructs the consecutive ranges offsets[j]+1:offsets[j+1]
# can expose its callable by dispatch through `translate_call`.
struct BlockRanges <: CellOperand
    offsets::Term
    ranges::Vector{UnitRange{Int}}
end
function block_ranges(ctx, offsets)
    offsets isa Term && !offsets.mapped || unsupported("expected a vector of offsets")
    data = bound_indices(ctx, offsets)
    length(data) >= 2 && first(data) == 0 && issorted(data) && data[end-1] < typemax(Int) ||
        unsupported("invalid block offsets")
    BlockRanges(offsets, [(data[i]+1):data[i+1] for i in 1:length(data)-1])
end
function bound_indices(ctx, i)
    i isa Term && i.element === Int && i.n !== nothing || unsupported("expected an index column")
    raw = get(ctx.indices, mapped(i,false), nothing)
    raw === nothing && unsupported("expected bound integer indices")
    raw
end

struct BlockSelection <: CellOperand
    blocks::BlockRanges
    index::Term
    ids::Vector{Int}
end
abstract type BlockColumn <: CellOperand end
struct BlockViews <: BlockColumn
    source::Term
    selection::BlockSelection
    n::Int
    mapped::Bool
end
map_cells(x::BlockViews, flag) = BlockViews(x.source, x.selection, x.n, flag)
function select_blocks(ctx, i, data)
    i isa Term && i.mapped || unsupported("expected a mapped block index")
    ids = bound_indices(ctx, i)
    all(j -> checkbounds(Bool, data, j), ids) || unsupported("index outside block table")
    ids
end

struct ScalarShapes <: CellOperand
    n::Int
end
struct BlockShapes <: CellOperand
    widths::Vector{Int}
end
# A vector-valued block uses only the one-dimensional shape method.
function cell_vector(x, dims)
    x isa BlockViews && x.mapped && dims isa BlockShapes ||
        unsupported("expected a vector block and one-dimensional shapes")
    sel = x.selection
    dims.widths == length.(sel.blocks.ranges[sel.ids]) || unsupported("block shape mismatch")
    x
end

# A scalar block uses the first entry of a checked length-one range.
# Use this hook only for a callable with both scalar and vector methods.
cell_block(x, dims) = cell_vector(x, dims)
function cell_block(x, dims::ScalarShapes)
    x isa BlockViews && x.mapped && x.n == dims.n || unsupported("scalar block axis")
    sel = x.selection
    all(i -> length(sel.blocks.ranges[i]) == 1, sel.ids) || unsupported("scalar block length")
    Term("$(x.source)[$(sel.blocks.offsets)[$(sel.index)] .+ 1]", Float64, x.n, nothing, true)
end

# A pointwise operation on blocks, scalars of each cell and shared scalars. It
# keeps the selectors of every block, so a later local gather needs no size for
# the whole blocks.
struct BlockMap{F,A<:Tuple} <: BlockColumn
    f::F
    args::A
    n::Int
    mapped::Bool
end
map_cells(x::BlockMap, flag) = BlockMap(x.f, x.args, x.n, flag)
block_width(x::BlockViews, i) = length(x.selection.blocks.ranges[x.selection.ids[i]])
block_width(x::BlockMap, i) = block_width(first(block_views(x)), i)
block_views(x::BlockViews) = [x]
block_views(x::BlockMap) = reduce(vcat, [block_views(a) for a in x.args if a isa BlockColumn])
is_block_operand(x) = x isa BlockColumn ? x.mapped :
    x isa Term && x.element in (Float64, Int) && branch_scalar(x)
function block_map(f, args)
    x = first(a for a in args if a isa BlockColumn)
    for y in args
        y.n === nothing || y.n == x.n || unsupported("incompatible cell axes")
        y isa BlockColumn && any(i -> block_width(x, i) != block_width(y, i), 1:x.n) &&
            unsupported("unequal local block widths")
    end
    BlockMap(f, Tuple(args), x.n, true)
end

# Which cell each entry of a flat vector belongs to. `record` is a segment
# record as in `flatppl_segments`. The bound lengths of the cells only
# check that two operands have the same cells.
struct CellLayout
    record::String
    lengths::Vector{Int}
    # A bound column keeps a zero for each empty cell. Positions have no
    # neutral value, so a gather needs an index column without empty cells.
    # The `cells` field of its record then gives the cell of each entry.
    padded::Bool
    # Whether the record's `values` are the positions within the cells, as
    # `placed_segments!` writes them.
    placed::Bool
end
CellLayout(record, lengths, padded) = CellLayout(record, lengths, padded, false)
entry_count(x::CellLayout) = sum(n -> max(n, 1), x.lengths)
# The positions in the vector of each cell, such as 1:length(v) or 2:length(v),
# for an inner plate that iterates them. The layout has one entry per position,
# and `first` is the first of them. Any other use needs them as one array.
struct CellPositions <: CellOperand
    layout::CellLayout
    first::Int
    n::Int
    julia_type::Type
end
cell_layout(ctx, x::CellPositions) = x.layout
contract_type(x::CellPositions) = x.julia_type
cell_layout(ctx, x::CellInput{Vector{Int}}) = CellLayout(x.code, length.(x.data), true)
cell_layout(ctx, x::SegmentItems) = cell_layout(ctx, x.column)
function index_layout(x::CellInput{Vector{Int}})
    any(isempty, x.data) && unsupported("empty index cell")
    CellLayout(x.code, length.(x.data), false)
end
cell_layout(ctx, x::Term) = CellLayout(x.code, ctx.lengths[mapped(x, false)], true)

# The flat expression is a vector in cell order. Its layout supplies the
# cell of each entry and the scan boundaries for per-cell sums.
struct CellValues <: CellOperand
    code::String
    layout::CellLayout
    n::Int
    mapped::Bool
end
cell_layout(ctx, x::CellValues) = x.layout
# FlatPPL fixes array sizes when it compiles, so the number of entries of all
# cells must follow from the sizes of the inputs, not from the bound offsets. One
# expression counts them for blocks of one length, however often each is selected,
# and for blocks that are each selected once.
function cell_layout(ctx, x::BlockColumn)
    lengths = cell_lengths(ctx, x)
    all(>(0), lengths) || unsupported("operation on an empty block")
    for v in block_views(x)
        blocks, index = v.selection.blocks, v.selection.index
        entries, count = v.source.n * x.n, length(blocks.ranges)
        entries == sum(lengths) * count || continue
        size = "div(lengthof($(v.source)) * lengthof($index), lengthof($(blocks.offsets)) - 1)"
        ends = "$(running_ends!(ctx))($(cell_length(ctx, v)))"
        return CellLayout("$(nonempty_segments!(ctx))($ends, $size)", lengths, false, true)
    end
    unsupported("the number of entries of the selected blocks does not follow from an array size. " *
                "Use blocks of one length, or select every block once")
end
# Blocks of one length, as the cells of a scan need them.
function equal_layout(ctx, x::BlockColumn)
    v = first(block_views(x))
    blocks = v.selection.blocks
    allequal(length.(blocks.ranges)) && !isempty(first(blocks.ranges)) ||
        unsupported("a scan over blocks requires blocks of equal nonempty length")
    width = "div(lengthof($(v.source)), lengthof($(blocks.offsets)) - 1)"
    CellLayout("$(equal_segments!(ctx))(lengthof($(v.selection.index)), $width)", cell_lengths(ctx, x), false, true)
end
cell_lengths(ctx, x::Union{Term,CellInput{Vector{Int}},CellValues,CellPositions}) = cell_layout(ctx, x).lengths
cell_lengths(ctx, x::SegmentItems) = cell_lengths(ctx, x.column)
cell_lengths(ctx, x::BlockColumn) = [block_width(x, i) for i in 1:x.n]
CellValues(code, layout::CellLayout) = CellValues(code, layout, length(layout.lengths), true)
Base.print(io::IO, x::CellValues) = print(io, x.code)
map_cells(x::CellValues, flag) = CellValues(x.code, x.layout, x.n, flag)
contract_type(x::CellValues) = x.mapped ? Vector{Float64} : Vector{Vector{Float64}}

# In a plate over 1:length(x), defer 1:j-1 and x[1:j-1] until the
# reduction. The first prefix is empty. No prefix array is needed.
struct PrefixIndices <: CellOperand
    n::Int
end
struct IntegerPrefixes <: CellOperand
    x::Term
end
function read_index(ctx, x::Term, i::PrefixIndices)
    !x.mapped && x.element === Int && x.n == i.n || unsupported(CELL_RANGE)
    IntegerPrefixes(x)
end
function prefix_products!(ctx, prefixes)
    x = prefixes.x
    values = get(ctx.indices, x, nothing)
    values === nothing && unsupported("prefix products need a shared integer input")
    # Validate exactly the products that Julia reads, omitting the last factor.
    strides = accumulate(Base.Checked.checked_mul, [1; values[1:end-1]])
    mul = once!(id -> "$id(acc, x) = acc * x", ctx, :multiply)
    scan(v) = "scan($mul, 1, cat([1], $v)[indicesof($v)])"
    # All rows of an enclosing plate share the same strides.
    code = if haskey(ctx, :cell) && haskey(ctx.cell.shared, x)
        actual = "[$(scan(ctx.cell.shared[x]))]"
        slot = findfirst(==(actual), ctx.cell.actual)
        slot === nothing && (slot = length(push!(ctx.cell.actual, actual)))
        "arg$slot"
    else
        scan(x)
    end
    y = Term(code, Int, x.n, extrema(strides))
    ctx.indices[y] = strides
    mapped(y, true)
end

# The range start:stop in a cell, if `stop` is the length of a vector of the cell,
# or a fixed number less, as in 1:(length(v) - 1).
# The number of all positions follows from array sizes only if no range is empty.
function cell_range!(ctx, start, stop)
    stop.mapped || return nothing
    layout, less = get(ctx.layouts, stop, nothing), 0
    if layout === nothing
        source = get(ctx.values, mapped(stop, false), nothing)
        source isa Deferred && length(source.args) == 2 || return nothing
        source.f === (*) && start.code == "1" && return matrix_positions!(ctx, source.args...)
        source.f === (-) || return nothing
        n, k = source.args
        layout = get(ctx.layouts, n, nothing)
        literal(k) && k.bounds !== nothing && first(k.bounds) >= 0 || return nothing
        less = first(k.bounds)
        if layout === nothing && less == 1 && start.code == "1" && n.mapped &&
           n.julia_type <: AbstractUnitRange{Int} && counts_to(n, n.n)
            return PrefixIndices(n.n)
        end
    end
    layout === nothing && return nothing
    literal(start) && start.element === Int && start.bounds !== nothing || return nothing
    from = first(start.bounds)
    from == 1 && less == 0 && return cell_positions(ctx, layout, 1, UnitRange{Int})
    from >= 1 || return nothing
    ctx.positions[] = true
    skip = from - 1 + less
    all(>(skip), layout.lengths) || unsupported("a range $from:" *
        (less == 0 ? "length(v)" : "(length(v) - $less)") * " that is empty in a cell")
    segments = nonempty_segments!(ctx)
    later = once!(ctx, :later) do id
        "$id(r, skip) = $segments(r.ends .- skip .* indicesof(r.ends), " *
        "lengthof(r.starts) - skip * lengthof(r.ends))"
    end
    cell_positions(ctx, CellLayout("$later($(layout.record), $skip)", layout.lengths .- skip, false, true),
                   from, UnitRange{Int})
end
function cell_positions(ctx, layout, first, T)
    ctx.positions[] = true
    CellPositions(layout, first, length(layout.lengths), T)
end

# Take differences of adjacent ends, including the implicit initial zero.
# Only input columns pad empty cells. A gather inherits its index
# column's layout, even if it reads the same position several times.
previous_ends(x) = "cat([0], $x.ends)[indicesof($x.ends)]"
function cell_length(x::CellLayout)
    r = x.record
    widths = "($r.ends .- $(previous_ends(r)))"
    code = x.padded ? "ifelse.($r.starts[$r.ends] .== 2, 0, $widths)" : widths
    Term(code, Int, length(x.lengths), extrema(x.lengths), true)
end
function cell_length(ctx, x::Union{Term,CellInput{Vector{Int}},CellValues})
    layout = cell_layout(ctx, x)
    n = cell_length(layout)
    # A vector of this length in each cell has the same cells.
    ctx.layouts[n] = layout
    # In a longer inner plate the remainder modulo this length indexes
    # the outer vector. Its bounds have to hold in each cell separately.
    know!(ctx, n, layout.lengths)
end
cell_length(ctx, x::BlockMap) = cell_length(ctx, first(block_views(x)))
function cell_length(ctx, x::BlockViews)
    offsets, ids = x.selection.blocks.offsets, x.selection.index
    bounds = extrema(i -> block_width(x, i), 1:x.n)
    Term("($offsets[$ids .+ 1] .- $offsets[$ids])", Int, x.n, bounds, true)
end

# The entries at the positions `at` in the vectors of `cells`, both given as code
# for n integers.
function cell_reads(ctx, x::BlockViews, cells, at, n)
    sel = x.selection
    Term("$(x.source)[$(sel.blocks.offsets)[$(sel.index)[$cells]] .+ $at]", Float64, n)
end
function cell_reads(ctx, x::BlockMap, cells, at, n)
    parts = map(x.args) do a
        a isa BlockColumn && return cell_reads(ctx, a, cells, at, n)
        a.n === nothing ? a : Term("$a[$cells]", a.element, n, a.bounds)
    end
    scalar!(ctx, x.f, parts; broadcast=true)
end
cell_reads(ctx, x::Term, cells, at, n) =
    Term("$x.values[$(previous_ends(x))[$cells] .+ $at]", Float64, n)
cell_reads(ctx, x::CellValues, cells, at, n) =
    Term("$x[$(previous_ends(x.layout.record))[$cells] .+ $at]", Float64, n)
cell_reads(ctx, x::SegmentItems, cells, at, n) = cell_reads(ctx, cell_values!(ctx, x), cells, at, n)

function read_index(ctx, x, i)
    if x isa BlockRanges
        return BlockSelection(x, i, select_blocks(ctx, i, x.ranges))
    elseif (is_real_cell_vector(x) || x isa BlockColumn) && i isa CellInput{Vector{Int}}
        in_cell(x) && i.mapped && axis_length(x) == i.n || unsupported("incompatible cell axes")
        all(((n, group),) -> all(j -> 1 <= j <= n, group), zip(cell_lengths(ctx, x), i.data)) ||
            unsupported("index outside local block")
        y = cell_reads(ctx, x, "$i.cells", "$i.values", sum(length, i.data))
        return real_entries(y, index_layout(i))
    elseif is_cell_column(x)
        return select_cells!(ctx, x, i)
    elseif i isa Term && is_cell_vector(x)
        if ctx.columns && ctx.row_scans && is_real_cell_vector(x) &&
           scalar_index(i) && literal(i) && i.bounds !== nothing
            lengths = cell_lengths(ctx, x)
            all(n -> 1 <= first(i.bounds) <= n, lengths) || unsupported("index outside a scan cell")
            return mapped(cell_reads(ctx, x, "indicesof($(cell_axis(x)))", i.code, length(lengths)), true)
        end
        unsupported("a position in a vector of each cell. Read it in an inner plate, as in plate(1:1) do e; v[e]; end")
    elseif x isa CellInput{Tuple{}}
        x.mapped && unsupported("scalar field of a cell shape")
        return ScalarShapes(length(select_blocks(ctx, i, x.data)))
    elseif x isa CellInput{Tuple{Int}}
        # Indexing one cell's shape yields an integer, not a shape tuple.
        x.mapped && unsupported("scalar field of a cell shape")
        ids = select_blocks(ctx, i, x.data)
        return BlockShapes(first.(x.data[ids]))
    elseif x isa Term && i isa CellInput{Vector{Int}}
        # A shared vector has a single index space across all cells.
        !x.mapped && x.element in (Int, Float64) && x.n !== nothing && i.mapped ||
            unsupported("expected a shared real vector and cell indices")
        all(group -> all(j -> 1 <= j <= x.n, group), i.data) ||
            unsupported("index outside shared vector")
        if x.element === Int
            index_layout(i)
            raw = bound_indices(ctx, x)
            take = once!(ctx, :takeindices) do id
                "$id(x, i) = record(values = x[i.values], starts = i.starts, ends = i.ends, cells = i.cells)"
            end
            return CellInput("$take($x, $i)", [raw[group] for group in i.data], i.n, true)
        end
        return CellValues("$x[$i.values]", index_layout(i))
    elseif i isa CellPositions && (is_real_cell_vector(x) ||
                                   x isa Term && !x.mapped && x.element === Float64 && x.n !== nothing)
        return read_positions!(ctx, x, i)
    end
    (x isa CellOperand || i isa CellOperand) && unsupported("unsupported cell index")
    x isa Term ? gather(x, i; ctx) : gather(x, i)
end

# A range of the cell, such as 2:length(v), as an index of a vector of the cell or
# of a vector that all cells share.
function read_positions!(ctx, x, i)
    layout, skip = i.layout, i.first - 1
    any(>(0), layout.lengths) || unsupported("operation on a column of empty cells")
    shared = !is_cell_vector(x)
    sizes = shared ? fill(x.n, i.n) : cell_lengths(ctx, x)
    all(((n, size),) -> n == 0 || n + skip <= size, zip(layout.lengths, sizes)) ||
        unsupported("a range that ends outside a vector")
    places = entry_places!(ctx, layout)
    skip == 0 || (places = "($places .+ $skip)")
    shared && return CellValues("$x[$places]", layout)
    real_entries(cell_reads(ctx, x, entry_cells!(ctx, layout), places, entry_count(layout)), layout)
end

# A vector of vectors, whole. A plate that iterates it makes it a cell vector.
is_cell_column(x) = x isa Union{CellValues,BlockColumn,CellInput{Vector{Int}}} && !x.mapped ||
    x isa Term && !x.mapped && x.element === Vector{Float64}

# Whole cells by their index, such as c[[2, 1]], or c[i] in a plate that iterates
# the index. FlatPPL fixes array sizes when it compiles, so the number of entries
# must follow from them: the index takes every cell once.
function select_cells!(ctx, x, i)
    i isa Term && i.element === Int && i.n !== nothing || unsupported("expected an index for each cell")
    counts_to(i, x.n) && return x isa Term ? mapped(x, i.mapped) : map_cells(x, i.mapped)
    ids = known(ctx, i)
    ids === missing && unsupported("expected bound integer indices")
    ids isa Int && (ids = fill(ids, i.n))
    all(in(1:x.n), ids) || unsupported("index outside the cells")
    x isa BlockColumn && return map_cells(select_blocks(ctx, x, mapped(i, false), ids), i.mapped)
    length(ids) == x.n && allunique(ids) || unsupported("a selection of vectors must take each of them once. " *
        "FlatPPL fixes the number of entries when it compiles, and here it depends on the index")
    order = mapped(i, false)
    if x isa CellInput
        put = once!(ctx, :put) do id
            "$id(values, r) = record(values = values[r.entries], starts = r.starts, ends = r.ends, cells = r.cells)"
        end
        return CellInput("$put($x.values, $(ordered_segments!(ctx, x.code, order)))", x.data[ids], x.n, i.mapped)
    end
    y = cell_values!(ctx, x)
    old = y.layout
    record = ordered_segments!(ctx, old.record, order)
    layout = CellLayout(record, old.lengths[ids], old.padded, !old.padded)
    CellValues(real_padding(ctx, "$y[$record.entries]", layout), layout, x.n, i.mapped)
end
# Whether the text of an index is 1:n for every binding, also after a copy. Data
# that happen to be 1:n are not, for the text must serve their other values.
counts_to(i, n) = i.bounds == (1, n) && i.n == n &&
    (i.julia_type <: AbstractUnitRange{Int} || occursin(r"^indicesof\([\w.()]+\)\z", i.code))
# A block column takes other blocks. Their entries stay where they are.
function select_blocks(ctx, x::BlockViews, order, ids)
    sel = x.selection
    index = gather(mapped(sel.index, false), order; ctx)
    ctx.indices[index] = sel.ids[ids]
    BlockViews(x.source, BlockSelection(sel.blocks, mapped(index, true), sel.ids[ids]), length(ids), true)
end
select_blocks(ctx, x::BlockMap, order, ids) = BlockMap(x.f, map(x.args) do a
    a isa BlockColumn && return select_blocks(ctx, a, order, ids)
    a.n === nothing ? a : mapped(gather(mapped(a, false), order; ctx), true)
end, length(ids), true)
# The segment record of cells in another order, and `entries`, the position that
# each entry had before. A padding entry moves with its mark.
function ordered_segments!(ctx, record, order)
    segments, ends = nonempty_segments!(ctx), running_ends!(ctx)
    pick = once!(ctx, :pick) do id
        "$id(starts, r, at) = record(values = r.values, starts = starts[at], " *
        "ends = r.ends, cells = r.cells, entries = at)"
    end
    take = once!(ctx, :take) do id
        "$id(starts, ends, order, r) = $pick(starts, r, cat([0], ends)[order[r.cells]] .+ r.values)"
    end
    ordered = once!(ctx, :ordered) do id
        "$id(starts, ends, order) = $take(starts, ends, order, " *
        "$segments($ends((ends .- cat([0], ends)[indicesof(ends)])[order]), lengthof(starts)))"
    end
    "$ordered($record.starts, $record.ends, $order)"
end
# The padding of an empty cell must read the last real entry of its new column.
real_padding(ctx, code, layout) =
    layout.padded ? "($code)[$(entry_lanes!(ctx))($(layout.record).starts)]" : code

# The vectors of several columns, one column after the other, as vcat gives them.
function join_columns!(ctx, args)
    integers = all(x -> x isa CellInput{Vector{Int}}, args)
    all(is_cell_column, args) && (integers || !any(x -> x isa CellInput, args)) ||
        unsupported("vcat of vectors of vectors requires all its arguments to be such vectors, of one element type")
    length(args) == 1 && return only(args)
    function joined(records, values, cells)
        key = Symbol("append", values ? "" : "_ends", cells ? "" : "_padded")
        append = once!(ctx, key) do id
            "$id(a, b) = record(values = $(values ? "cat(a.values, b.values)" : "indicesof(cat(a.starts, b.starts))"), " *
            "starts = cat(a.starts, b.starts), ends = cat(a.ends, lengthof(a.starts) .+ b.ends)" *
            (cells ? ", cells = cat(a.cells, lengthof(a.ends) .+ b.cells))" : ")")
        end
        foldl((a, b) -> "$append($a, $b)", records)
    end
    if integers
        data = reduce(vcat, [x.data for x in args])
        return CellInput(joined([x.code for x in args], true, true), data, length(data), false)
    end
    xs = [cell_values!(ctx, x) for x in args]
    padded = any(x -> x.layout.padded, xs)
    placed = !padded && all(x -> x.layout.placed, xs)
    lengths = reduce(vcat, [x.layout.lengths for x in xs])
    layout = CellLayout(joined([x.layout.record for x in xs], placed, !padded), lengths, padded, placed)
    CellValues(real_padding(ctx, "cat($(join((x.code for x in xs), ", ")))", layout), layout, length(lengths), false)
end

# An empty cell has no entry in Julia, only a padding zero in the target.
# Evaluate that padding on the arguments of a real entry, the last one. An
# operation then meets no argument it does not also meet in Julia. Leaving
# log(0) out of a sum afterwards would still give a NaN derivative.
# The scan also avoids cummax, whose value can change when the FlatPPL
# runtime differentiates a program.
function entry_lanes!(ctx)
    step = once!(ctx, :last) do id
        "$id(last, i, starts) = ifelse(starts[i] == 2, last, i)"
    end
    once!(ctx, :lanes) do id
        "$id(starts) = ifelse.(starts .== 2, " *
        "scan($step, 1, indicesof(starts), starts)[lengthof(starts)], indicesof(starts))"
    end
end
function entry_cells!(ctx, layout)
    layout.padded || return "$(layout.record).cells"
    lanes = entry_lanes!(ctx)
    cells = once!(ctx, :cells) do id
        "$id(starts) = cumsum(ifelse.(starts .== 0, 0, 1))[$lanes(starts)]"
    end
    "$cells($(layout.record).starts)"
end
# The position of each entry within its cell.
function entry_places!(ctx, layout)
    r = layout.record
    layout.placed && return "$r.values"
    at = layout.padded ? "$(entry_lanes!(ctx))($r.starts)" : "indicesof($r.cells)"
    "($at .- $(previous_ends(r))[$(entry_cells!(ctx, layout))])"
end

is_cell_vector(x) = x isa Union{CellValues,BlockColumn,CellInput{Vector{Int}}} && x.mapped ||
    x isa Union{SegmentItems,CellPositions} || x isa Term && x.mapped && x.element === Vector{Float64}
is_real_cell_vector(x) = is_cell_vector(x) && !(x isa Union{CellInput,CellPositions})
# Whether an operand has a value of its own for each cell of an outer plate.
in_cell(x) = x isa Union{SegmentItems,BlockSelection,ScalarShapes,BlockShapes,CellReads,CellPositions} ||
    x isa Union{Term,CellInput,CellValues,BlockColumn,SelectedRows} && x.mapped
in_cell(x::Tuple) = any(in_cell, x)
in_cell(x::Record) = any(in_cell, values(x.fields))
in_cell(x::RecordVector) = in_cell(x.entries)
axis_length(x) = x.n
axis_length(x::SegmentItems) = x.column.n
real_entries(y, layout) = y.element === Float64 ? CellValues(y.code, layout) :
    unsupported("non-real result on ragged cells")
function cell_values!(ctx, x::Union{Term,CellInput{Vector{Int}}})
    layout = cell_layout(ctx, x)
    any(>(0), layout.lengths) || unsupported("operation on a column of empty cells")
    CellValues("$x.values[$(entry_lanes!(ctx))($x.starts)]", layout)
end
cell_values!(ctx, x::CellValues) = x
function cell_values!(ctx, x::BlockColumn, layout=cell_layout(ctx, x))
    real_entries(block_entries!(ctx, x, layout), layout)
end
block_entries!(ctx, x, layout) =
    cell_reads(ctx, x, entry_cells!(ctx, layout), entry_places!(ctx, layout), entry_count(layout))
cell_values!(ctx, x::SegmentItems) =
    x.op === nothing ? cell_values!(ctx, x.column) : cell_broadcast!(ctx, x.op, x.args)

# Lift a value inside one cell to the flattened entry order of a layout.
# A mapped scalar has one value per cell, even for one-entry cells. Equal
# lengths in every cell align the entries of two vectors, padding included.
function cell_entries(ctx, layout, a)
    if is_cell_scalar(a) && a.n == length(layout.lengths)
        return "$a[$(entry_cells!(ctx, layout))]"
    end
    is_cell_vector(a) || unsupported("unaligned ragged inputs")
    cell_lengths(ctx, a) == layout.lengths ||
        unsupported(a isa CellValues ? "different cell layouts" : "unaligned ragged inputs")
    a isa BlockColumn && return real_entries(block_entries!(ctx, a, layout), layout).code
    a isa Union{Term,CellInput} && !layout.padded ? "$a.values" : cell_values!(ctx, a).code
end

# The last cell with an entry, which padding reads.
function last_filled(lengths)
    cell = findlast(>(0), lengths)
    cell === nothing ? unsupported("operation on a column of empty cells") : cell
end
# The entries of one operand as a column. Bound integers, and what is known of a
# value per cell, prove positions and checks here as they do in a flat column. A
# padding entry reads the last real one, as in the target.
function entry_column(ctx, layout, a::CellInput{Vector{Int}}, in_cell)
    code = cell_entries(ctx, layout, a)
    padding = [last(a.data[last_filled(length.(a.data))])]
    values = reduce(vcat, [isempty(xs) ? padding : xs for xs in a.data])
    column = Term(code, Int, length(values), extrema(values), in_cell)
    ctx.indices[mapped(column, false)] = values
    column
end
function entry_column(ctx, layout, a::CellPositions, in_cell)
    a.layout.lengths == layout.lengths || unsupported("unaligned ragged inputs")
    from, lengths = a.first, layout.lengths
    places = entry_places!(ctx, layout)
    last_place = lengths[last_filled(lengths)]
    values = reduce(vcat, [n > 0 ? collect(1:n) : [last_place] for n in lengths]) .+ (from - 1)
    column = Term(from == 1 ? places : "($places .+ $(from - 1))", Int, length(values), extrema(values), in_cell)
    ctx.indices[mapped(column, false)] = values
    column
end
function entry_column(ctx, layout, a, in_cell)
    code, n = cell_entries(ctx, layout, a), entry_count(layout)
    is_cell_scalar(a) || return Term(code, Float64, n, nothing, in_cell)
    column, value = Term(code, a.element, n, a.bounds, in_cell), fact(ctx, a)
    value === missing ? column :
        know!(ctx, column, value isa AbstractVector ? value[entry_cells(layout)] : value)
end
function entry_cells(layout)
    padding = findlast(>(0), layout.lengths)
    reduce(vcat, [n > 0 ? fill(cell, n) : [padding] for (cell, n) in enumerate(layout.lengths)])
end

# Prefer a layout without padding, whose record gives the cells directly. The
# record of a data vector gives a number of entries that blocks may not have.
function common_layout(ctx, args)
    j = findfirst(a -> a isa CellValues && !a.layout.padded, args)
    j === nothing && (j = findfirst(a -> is_cell_vector(a) && !(a isa BlockColumn), args))
    j === nothing && (j = findfirst(is_cell_vector, args))
    x = args[j]
    x isa Union{BlockColumn,CellPositions} ? cell_layout(ctx, x) : cell_values!(ctx, x).layout
end

# Apply a pointwise operation to scalars and to vectors within each cell.
function cell_broadcast!(ctx, f, args)
    layout = common_layout(ctx, args)
    any(>(0), layout.lengths) || unsupported("operation on a column of empty cells")
    parts = map(args) do a
        # A number that all cells share, also an integer, as in `1 .- v`.
        a isa Term && a.element in (Float64, Int) && a.n === nothing && return a
        # A shared vector, e.g. the weights of a sum, starts again
        # at the first entry of each cell.
        is_vector(a) && a.element === Float64 &&
            return mapped(repeated_entries!(ctx, layout, a), false)
        entry_column(ctx, layout, a, false)
    end
    real_entries(scalar!(ctx, f, parts; broadcast=true), layout)
end

function cell_fold!(ctx, f, x)
    x.mapped || unsupported("expected a $f within a cell")
    r = x.layout.record
    empty = f === prod ? "1.0" : "0.0"
    item = x.layout.padded ? "ifelse(data.starts[i] == 2, $empty, data.values[i])" : "data.values[i]"
    segment_fold!(ctx, f, r, x.n, item, "record(starts = $r.starts, values = $(x.code))")
end

# The segment record of cells without an empty one, from the cell of each entry
# and the ends. Its values are the positions of the entries within their cells.
function placed_segments!(ctx)
    record = once!(ctx, :record) do id
        "$id(cells, before, ends) = record(values = before, " *
        "starts = ifelse.(before .== 1, 1, 0), ends = ends, cells = cells)"
    end
    once!(ctx, :place) do id
        "$id(cells, ends) = $record(cells, indicesof(cells) .- cat([0], ends)[cells], ends)"
    end
end
# The ends of cells from their lengths. The FlatPPL runtime crashes when it
# differentiates a program with the cumsum of gathered integers, so scan instead.
function running_ends!(ctx)
    add = once!(id -> "$id(total, width) = total + width", ctx, :add)
    once!(id -> "$id(widths) = scan($add, 0, widths)", ctx, :ends)
end
# A scan over the entries carries their cell.
function nonempty_segments!(ctx)
    step = once!(ctx, :cell) do id
        "$id(cell, i, ends) = ifelse(i <= ends[cell], cell, cell + 1)"
    end
    place = placed_segments!(ctx)
    once!(ctx, :segments) do id
        "$id(ends, count) = $place(scan($step, 1, indicesof(zeros(count)), ends), ends)"
    end
end
# Cells of one length need no scan.
function equal_segments!(ctx)
    row = once!(id -> "$id(cell, steps) = 0 .* steps .+ cell", ctx, :cell_row)
    place = placed_segments!(ctx)
    once!(ctx, :equal_segments) do id
        "$id(count, width) = $place(joinblocks($row.(indicesof(zeros(count)), " *
        "[indicesof(zeros(width))])), indicesof(zeros(count)) .* width)"
    end
end

# Join scalars and vectors within each cell. The entries of all operands
# form one vector, and each entry of the result reads one of them. The
# number of entries must follow from array shapes. A count of empty cells
# does not, so every vector needs an entry in each cell.
function cell_vcat!(ctx, args)
    all(x -> is_real_cell_vector(x) || x isa Term && x.element === Float64 &&
             (x.n === nothing || x.mapped), args) ||
        unsupported("concatenation within a cell requires real scalars or vectors")
    xs = [is_cell_vector(x) ? cell_values!(ctx, x) : x for x in args]
    length(xs) == 1 && return only(xs)
    vectors = filter(x -> x isa CellValues, xs)
    cells = first(vectors).n
    all(x -> x.n === nothing || x.n == cells, xs) || unsupported("incompatible cell axes")
    all(x -> all(>(0), x.layout.lengths), vectors) ||
        unsupported("concatenation with an empty cell")
    segments = nonempty_segments!(ctx)
    records = unique(x.layout.record for x in vectors)
    # For entry `e` of the result, the first position of its cell in a
    # vector operand and the number of entries the operand has there.
    first_entry(r) = "cat([0], $r.ends)[e.cells]"
    width(r) = "($r.ends[e.cells] .- $(first_entry(r)))"
    values, counts, ends, widths, positions, limits = ntuple(_ -> String[], 6)
    scalars = 0
    before() = join([scalars > 0 || isempty(widths) ? [string(scalars)] : String[]; widths], " .+ ")
    for x in xs
        shift(op, position) = isempty(counts) ? position : "($(join(counts, " + "))) $op $position"
        if x isa CellValues
            r = "x$(findfirst(==(x.layout.record), records))"
            push!(values, x.code)
            push!(positions, "($(shift(".+", first_entry(r))) .+ e.values) .- ($(before()))")
            push!(counts, "lengthof($r.starts)")
            push!(ends, "$r.ends")
            push!(widths, width(r))
        else
            shared = x.n === nothing
            push!(values, shared ? "[$x]" : x.code)
            push!(positions, shared ? shift("+", "1") : shift(".+", "e.cells"))
            push!(counts, shared ? "1" : "lengthof(x1.ends)")
            push!(ends, "indicesof(x1.ends)")
            scalars += 1
        end
        push!(limits, "($(before()))")
    end
    position = last(positions)
    for j in length(xs)-1:-1:1
        position = "ifelse.(e.values .<= $(limits[j]), $(positions[j]), $position)"
    end
    id = "$(ctx.name)_join$(length(ctx.definitions)+1)"
    formals = join(("x$j" for j in eachindex(records)), ", ")
    size = join((x isa CellValues ? counts[j] : "lengthof(x1.ends)" for (j, x) in enumerate(xs)), " + ")
    push!(ctx.definitions, "$id($formals) = $segments($(join(ends, " .+ ")), $size)")
    push!(ctx.definitions, "$(id)_at(e, $formals) = $position")
    actual = join(records, ", ")
    joined = "$id($actual)"
    lengths = [sum(x -> x isa CellValues ? x.layout.lengths[c] : 1, xs) for c in 1:cells]
    CellValues("cat($(join(values, ", ")))[$(id)_at($joined, $actual)]",
               CellLayout(joined, lengths, false, true))
end

function cell_call!(ctx, f, args, broadcast)
    # An inner plate can read a vector by position and ask its length.
    !broadcast && f === length && length(args) == 1 && only(args) isa CellReads &&
        return selected_lengths!(ctx, only(args))
    any(x -> x isa CellReads, args) && !(f === getindex || f === RK._readonly_gather) &&
        throw(NeedsWholeCell())
    if !broadcast
        if length(args) == 1
            x = only(args)
            f === prod && x isa IntegerPrefixes && return prefix_products!(ctx, x)
            f === isempty && x isa CellSeries && x.n > 0 && return Term("false", Bool)
        end
        if f === length && length(args) == 1
            x = only(args)
            x isa Union{CellInput{Vector{Int}},CellValues,BlockColumn} && x.mapped &&
                return cell_length(ctx, x)
        end
        (f === sum || f === prod) && length(args) == 1 && only(args) isa Union{CellValues,BlockColumn} &&
            return cell_fold!(ctx, f, cell_values!(ctx, only(args)))
        (f === vcat || f === RK._native_vcat) && any(x -> is_cell_vector(x) || is_cell_column(x), args) &&
            return any(is_cell_column, args) ? join_columns!(ctx, args) : cell_vcat!(ctx, args)
        if f === vec && length(args) == 1
            # The column itself is a vector. Keep its blocks and their bounds
            # until the cell selects one of them.
            x = only(args)
            x isa Union{CellSeries,IndexSeries,BlockColumn} && return x
            x isa CellInput && !x.mapped && return x
        end
        (f === getindex || f === RK._readonly_gather) && length(args) == 2 &&
            return read_index(ctx, args...)
        if f === view && length(args) == 2 && args[2] isa BlockSelection
            x, sel = args
            x isa Term && x.element === Float64 && !x.mapped &&
                x.n == last(last(sel.blocks.ranges)) || unsupported("packed block length")
            return BlockViews(x, sel, sel.index.n, true)
        end
        takes_columns(f, args) && return helper!(ctx, f, args)
    elseif any(x -> x isa BlockColumn, args) && all(is_block_operand, args)
        return block_map(f, args)
    elseif any(is_cell_vector, args)
        return cell_broadcast!(ctx, f, args)
    end
    unhandled_cell_call(ctx, f, args, broadcast)
end

# A helper takes one Julia vector, not the column of all its entries. Retry
# the plate with a function per cell so the ordinary method and loop readers
# see the vector, including its length. Keep the column forms above for
# operations that also work on unequal lengths.
function unhandled_cell_call(ctx, f, args, broadcast)
    ctx.columns && !broadcast && any(is_real_cell_vector, args) && takes_values(f) &&
        throw(NeedsWholeCell())
    unsupported("operation $f on ragged cells")
end

# A vector of the outer cell that an inner plate captures. Each cell of the inner
# plate reads one position. `cells` is code for the outer cell of each of them,
# and `ids` are the same numbers for this binding.
struct CellReads <: CellOperand
    vector::Any
    lengths::Vector{Int}
    layout::CellLayout
    cells::String
    ids::Vector{Int}
end
function read_index(ctx, x::CellReads, i)
    scalar_index(i) || throw(NeedsWholeCell())
    places = known(ctx, i)
    any(ismissing, places) && throw(NeedsWholeCell())
    all(broadcast((c, j) -> 1 <= j <= x.lengths[c], x.ids, places)) ||
        unsupported("index outside a vector of the outer cell")
    position_read(ctx, x, i)
end
function position_read(ctx, x::CellReads, i)
    n = length(x.ids)
    # The inner plate steps through the vector itself. Equal lengths would not
    # show that, for they can differ at the next binding.
    !(x.vector isa BlockColumn) && cell_layout(ctx, x.vector).record == x.layout.record &&
        x.cells == entry_cells!(ctx, x.layout) && i.code == entry_places!(ctx, x.layout) &&
        return Term(cell_entries(ctx, x.layout, x.vector), Float64, n, nothing, true)
    mapped(cell_reads(ctx, x.vector, x.cells, i.code, n), true)
end

captured_vector!(ctx, layout, a) =
    CellReads(a, cell_lengths(ctx, a), layout, entry_cells!(ctx, layout), entry_cells(layout))

# A vector that every outer cell iterates, such as 1:2.
function repeated_entries!(ctx, layout, a)
    a.element in (Float64, Int) && all(==(a.n), layout.lengths) || unsupported("unaligned ragged inputs")
    y = Term("$a[$(entry_places!(ctx, layout))]", a.element, entry_count(layout), a.bounds)
    raw = a.element === Int ? known(ctx, a) : missing
    raw === missing || (ctx.indices[y] = repeat(collect(Int, raw), length(layout.lengths)))
    mapped(y, true)
end

# The cells of an inner plate follow the vectors of the outer cell that it
# iterates. Otherwise every outer cell has the same number of them.
function inner_layout!(ctx, args, shared)
    over = [a for (j, a) in enumerate(args) if !(j in shared)]
    any(is_cell_vector, over) && return common_layout(ctx, over)
    j = findfirst(is_vector, over)
    j === nothing && unsupported("an inner plate over a scalar")
    outer = first(a for a in args if is_cell_vector(a))
    record = "$(equal_segments!(ctx))(lengthof($(cell_axis(outer))), lengthof($(over[j])))"
    CellLayout(record, fill(over[j].n, axis_length(outer)), false, true)
end

# Map each cell's scalar operands to its own rows. Lower the pointwise
# program once. Its checks and branch restrictions apply unchanged.
function inner_cells!(ctx, r, args, shared)
    any(j -> args[j] isa CellPositions, shared) && throw(NeedsWholeCell())
    layout = inner_layout!(ctx, args, shared)
    n = entry_count(layout)
    cell = map(enumerate(args)) do (j, a)
        # A scalar that all cells share has one value for every row.
        (a isa Static || a isa Term && a.n === nothing) && return a
        if j in shared
            is_whole_array(a) && return a
            is_real_cell_vector(a) && return captured_vector!(ctx, layout, a)
            a isa Term || unsupported("shared inner plate operand")
        end
        is_vector(a) && return repeated_entries!(ctx, layout, a)
        entry_column(ctx, layout, a, true)
    end
    y = only(body!(ctx, RK.plate_body(r), cell))
    y isa Term && y.mapped && y.n == n && y.element === Float64 ||
        unsupported("ragged inner result axis")
    CellValues(y.code, layout)
end

# The inner index of a comprehension selects a vector from a shared
# column, possibly many times. Keep the indices until a scalar read,
# without making another copy of each selected vector.
struct CapturedColumn <: CellOperand
    column::Union{Term,CellValues,BlockColumn}
    layout::CellLayout
end
function read_index(ctx, x::CapturedColumn, i)
    a = x.column
    scalar_index(i) && i.mapped || unsupported("expected one vector index per entry")
    ids = known(ctx, i)
    ids isa Int && (ids = fill(ids, i.n))
    ids isa AbstractVector{Int} && length(ids) == i.n && all(j -> 1 <= j <= a.n, ids) ||
        unsupported("index outside a captured vector of vectors")
    CellReads(a, cell_lengths(ctx, a), x.layout, i.code, ids)
end
function selected_lengths!(ctx, x::CellReads)
    layout = cell_layout(ctx, x.vector)
    widths = x.lengths[x.ids]
    n = Term("$(cell_length(layout))[$(x.cells)]", Int, length(widths), extrema(widths), true)
    know!(ctx, n, widths)
end

# A runtime kernel definition records the function of a comprehension
# as a lambda with named captures. Read those in the enclosing cell,
# then bind them under the names of the recorded body on the entry axis.
# The capture record can hold a function. It never becomes a FlatPPL tuple.
function collect_entries!(ctx, gen, lower)
    Meta.isexpr(gen, :call, 3) && gen.args[1] === GlobalRef(Base, :Generator) || return nothing
    f, domain = gen.args[2:3]
    Meta.isexpr(f, :call) && first(f.args) === GlobalRef(RK, :_KernelSource) || return nothing
    closure = RK.Emission.recorded_lambda((m...) -> unsupported(string(m...)), f.args[2:end])
    closure === nothing && return nothing
    lambda, refs, mod = closure
    length(lambda.args[1].args) == 1 || unsupported("expected one comprehension variable")
    captured = map(lower, refs)
    over = lower(domain)
    is_vector(over) && over.element === Int && over.n > 0 ||
        unsupported("a comprehension needs one nonempty integer axis")
    cell = findfirst(is_cell_scalar, captured)
    cell === nothing && throw(NeedsWholeCell())
    outer = captured[cell]
    record = "$(equal_segments!(ctx))(lengthof($(cell_axis(outer))), lengthof($over))"
    layout = CellLayout(record, fill(over.n, outer.n), false, true)
    vars = Dict{Symbol,Any}()
    for (name, a) in pairs(captured)
        vars[name] = if is_cell_scalar(a)
            entry_column(ctx, layout, a, true)
        elseif a isa Union{Term,CellValues,BlockColumn} && is_cell_column(a)
            CapturedColumn(a, layout)
        elseif !in_cell(a)
            a
        else
            unsupported("unsupported capture in a comprehension")
        end
    end
    vars[only(lambda.args[1].args)] = repeated_entries!(ctx, layout, over)
    y = expr!(ctx, typed_locals(lambda.args[2]), vars, mod, (;))
    y isa Term && y.mapped && y.n == entry_count(layout) ||
        unsupported("expected one value per entry of a comprehension")
    real_entries(y, layout)
end

# A plate is first written as one expression over the columns of its cells. Some
# operations have no such form: a matrix made from the values of a cell, a row
# used as a vector, or a scalar of each cell beside a whole array. The plate then
# starts again, with the cell as a FlatPPL function of its own.
struct NeedsWholeCell <: Exception end
is_whole_array(x) = x isa Union{MatrixTerm,DiscreteMatrix} || is_vector(x)
function reads_as_array(f, args, broadcast)
    any(x -> x isa SelectedRows && x.mapped, args) &&
        return !(broadcast && (f === (*) || f === RK._native_mul) && all(x -> x isa SelectedRows, args))
    broadcast && return any(is_cell_scalar, args) && any(is_whole_array, args)
    any(is_cell_vector, args) && (any(x -> x isa MatrixTerm, args) ||
        any(g -> g === f, (reshape, hcat, RK._native_hcat, permutedims, transpose, adjoint, eachindex)))
end
is_cell_scalar(x) = branch_scalar(x) && x.mapped && x.element !== Vector{Float64}

# What a first attempt adds to the shared tables is taken back.
saved_state(x::NamedTuple) = map(saved_state, x)
saved_state(x::Union{AbstractDict,Vector}) = copy(x)
saved_state(x) = nothing
restore!(x::NamedTuple, saved) = foreach(restore!, x, saved)
restore!(x::AbstractDict, saved) = merge!(empty!(x), saved)
restore!(x::Vector, saved) = append!(empty!(x), saved)
restore!(x, saved) = nothing
