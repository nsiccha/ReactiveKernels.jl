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
# can expose its callable by dispatch through _flatppl_function_call.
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

# A pointwise transform keeps the selectors of every operand. Push a
# later local gather through the transform only after checking all axes.
struct BlockMap{F,A<:Tuple} <: BlockColumn
    f::F
    args::A
    n::Int
    mapped::Bool
end
map_cells(x::BlockMap, flag) = BlockMap(x.f, x.args, x.n, flag)
block_width(x::BlockViews, i) = length(x.selection.blocks.ranges[x.selection.ids[i]])
block_width(x::BlockMap, i) = block_width(first(x.args), i)
function block_map(f, args)
    all(a -> a isa BlockColumn && a.mapped, args) || unsupported("expected mapped blocks")
    x = first(args)
    for y in Iterators.drop(args, 1)
        x.n == y.n && all(i -> block_width(x, i) == block_width(y, i), 1:x.n) ||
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
end
entry_count(x::CellLayout) = sum(n -> max(n, 1), x.lengths)
cell_layout(ctx, x::CellInput{Vector{Int}}) = CellLayout(x.code, length.(x.data), true)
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
CellValues(code, layout::CellLayout) = CellValues(code, layout, length(layout.lengths), true)
Base.print(io::IO, x::CellValues) = print(io, x.code)
map_cells(x::CellValues, flag) = CellValues(x.code, x.layout, x.n, flag)
contract_type(x::CellValues) = x.mapped ? Vector{Float64} : Vector{Vector{Float64}}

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
    n
end
cell_length(ctx, x::BlockMap) = cell_length(ctx, first(x.args))
function cell_length(ctx, x::BlockViews)
    offsets, ids = x.selection.blocks.offsets, x.selection.index
    bounds = extrema(i -> block_width(x, i), 1:x.n)
    Term("($offsets[$ids .+ 1] .- $offsets[$ids])", Int, x.n, bounds, true)
end

function read_index(ctx, x, i)
    if x isa BlockRanges
        return BlockSelection(x, i, select_blocks(ctx, i, x.ranges))
    elseif x isa CellValues
        # A subset or permutation would require new segment boundaries.
        !x.mapped && i isa Term && !i.mapped && i.n == x.n &&
            bound_indices(ctx, i) == Base.OneTo(x.n) ||
            unsupported("ragged result gather needs cell order")
        return x
    elseif x isa CellInput{Tuple{}}
        x.mapped && unsupported("scalar field of a cell shape")
        return ScalarShapes(length(select_blocks(ctx, i, x.data)))
    elseif x isa CellInput{Tuple{Int}}
        # Indexing one cell's shape yields an integer, not a shape tuple.
        x.mapped && unsupported("scalar field of a cell shape")
        ids = select_blocks(ctx, i, x.data)
        return BlockShapes(first.(x.data[ids]))
    elseif x isa CellInput || (x isa Term && x.element === Vector{Float64})
        # The source accesses an entire column in cell order. Arbitrary
        # permutations require a second gather of the segment boundaries.
        !x.mapped && i isa Term && i.mapped &&
            bound_indices(ctx, i) == Base.OneTo(x.n) || unsupported("ragged gather needs cell order")
        return x isa CellInput ? map_cells(x,true) : mapped(x,true)
    elseif x isa Term && i isa CellInput{Vector{Int}}
        # A shared vector has a single index space across all cells.
        !x.mapped && x.element === Float64 && x.n !== nothing && i.mapped ||
            unsupported("expected a shared real vector and cell indices")
        all(group -> all(j -> 1 <= j <= x.n, group), i.data) ||
            unsupported("index outside shared vector")
        return CellValues("$x[$i.values]", index_layout(i))
    elseif x isa BlockMap && i isa CellInput{Vector{Int}}
        x.mapped && i.mapped && x.n == i.n || unsupported("incompatible cell axes")
        n = sum(length, i.data)
        parts = map(a -> Term(read_index(ctx, a, i).code, Float64, n), x.args)
        return CellValues(scalar!(ctx, x.f, parts).code, index_layout(i))
    elseif x isa BlockViews && i isa CellInput{Vector{Int}}
        x.mapped && i.mapped && x.n == i.n || unsupported("incompatible cell axes")
        sel = x.selection
        for (id, group) in zip(sel.ids, i.data)
            width = length(sel.blocks.ranges[id])
            all(j -> 1 <= j <= width, group) || unsupported("index outside local block")
        end
        positions = "$(sel.blocks.offsets)[$(sel.index)[$i.cells]] .+ $i.values"
        return CellValues("$(x.source)[$positions]", index_layout(i))
    end
    (x isa CellOperand || i isa CellOperand) && unsupported("unsupported cell index")
    x isa Term ? gather(x, i; ctx) : gather(x, i)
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

is_cell_vector(x) = x isa CellValues && x.mapped || x isa SegmentItems ||
    x isa CellInput{Vector{Int}} && x.mapped ||
    x isa Term && x.mapped && x.element === Vector{Float64}
function cell_values!(ctx, x::Union{Term,CellInput{Vector{Int}}})
    layout = cell_layout(ctx, x)
    any(>(0), layout.lengths) || unsupported("operation on a column of empty cells")
    CellValues("$x.values[$(entry_lanes!(ctx))($x.starts)]", layout)
end
cell_values!(ctx, x::CellValues) = x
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
    lengths = a isa SegmentItems ? cell_layout(ctx, a.column).lengths : cell_layout(ctx, a).lengths
    lengths == layout.lengths ||
        unsupported(a isa CellValues ? "different cell layouts" : "unaligned ragged inputs")
    a isa Union{Term,CellInput} && !layout.padded ? "$a.values" : cell_values!(ctx, a).code
end

# The entries of one operand as a column. Bound integers, and what is known of a
# value per cell, prove positions and checks here as they do in a flat column. A
# padding entry reads the last real one, as in the target.
function entry_column(ctx, layout, a::CellInput{Vector{Int}}, in_cell)
    code = cell_entries(ctx, layout, a)
    padding = [last(a.data[findlast(!isempty, a.data)])]
    values = reduce(vcat, [isempty(xs) ? padding : xs for xs in a.data])
    column = Term(code, Int, length(values), extrema(values), in_cell)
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

# Prefer a layout without padding, whose record gives the cells directly.
function common_layout(ctx, args)
    j = findfirst(a -> a isa CellValues && !a.layout.padded, args)
    j === nothing && (j = findfirst(is_cell_vector, args))
    cell_values!(ctx, args[j]).layout
end

# Apply a pointwise operation to scalars and to vectors within each cell.
function cell_broadcast!(ctx, f, args)
    layout = common_layout(ctx, args)
    parts = map(args) do a
        a isa Term && a.element === Float64 && a.n === nothing && return a
        entry_column(ctx, layout, a, false)
    end
    y = scalar!(ctx, f, parts; broadcast=true)
    y.element === Float64 || unsupported("non-real result on ragged cells")
    CellValues(y.code, layout)
end

function cell_sum!(ctx, x)
    x.mapped || unsupported("expected a sum within a cell")
    r = x.layout.record
    item = x.layout.padded ? "ifelse(data.starts[i] == 2, 0.0, data.values[i])" : "data.values[i]"
    segment_sum!(ctx, r, x.n, item, "record(starts = $r.starts, values = $(x.code))")
end

# The segment record of cells with the given nonempty ends. A scan over the
# entries carries their cell, from which the position in it follows.
function nonempty_segments!(ctx)
    step = once!(ctx, :cell) do id
        "$id(cell, i, ends) = ifelse(i <= ends[cell], cell, cell + 1)"
    end
    record = once!(ctx, :record) do id
        "$id(cells, before, ends) = record(values = before, " *
        "starts = ifelse.(before .== 1, 1, 0), ends = ends, cells = cells)"
    end
    place = once!(ctx, :place) do id
        "$id(cells, ends) = $record(cells, indicesof(cells) .- cat([0], ends)[cells], ends)"
    end
    once!(ctx, :segments) do id
        "$id(ends, count) = $place(scan($step, 1, indicesof(zeros(count)), ends), ends)"
    end
end

# Join scalars and vectors within each cell. The entries of all operands
# form one vector, and each entry of the result reads one of them. The
# number of entries must follow from array shapes. A count of empty cells
# does not, so every vector needs an entry in each cell.
function cell_vcat!(ctx, args)
    all(x -> is_cell_vector(x) && !(x isa CellInput) || x isa Term && x.element === Float64 &&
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
               CellLayout(joined, lengths, false))
end

function cell_call!(ctx, f, args, broadcast)
    if !broadcast
        if f === length && length(args) == 1
            x = only(args)
            x isa Union{CellInput{Vector{Int}},CellValues,BlockColumn} && x.mapped &&
                return cell_length(ctx, x)
        end
        f === sum && length(args) == 1 && only(args) isa CellValues && return cell_sum!(ctx, only(args))
        (f === vcat || f === RK._native_vcat) && any(is_cell_vector, args) &&
            return cell_vcat!(ctx, args)
        f === vec && length(args) == 1 && only(args) isa CellSeries && return only(args)
        f === vec && length(args) == 1 && only(args) isa CellInput && !only(args).mapped &&
            return only(args)
        (f === getindex || f === RK._readonly_gather) && length(args) == 2 &&
            return read_index(ctx, args...)
        if f === view && length(args) == 2 && args[2] isa BlockSelection
            x, sel = args
            x isa Term && x.element === Float64 && !x.mapped &&
                x.n == last(last(sel.blocks.ranges)) || unsupported("packed block length")
            return BlockViews(x, sel, sel.index.n, true)
        end
    elseif (f === exp || f === RK._native_exp) && length(args) == 1 && first(args) isa BlockColumn
        return block_map(exp, args)
    elseif (f === (*) || f === RK._native_mul) && length(args) == 2 && first(args) isa BlockColumn
        return block_map(*, args)
    elseif any(is_cell_vector, args)
        return cell_broadcast!(ctx, f, args)
    end
    unsupported("operation $f on ragged cells")
end

# Map each cell's scalar operands to its own rows. Lower the pointwise
# program once. Its checks and branch restrictions apply unchanged.
function inner_cells!(ctx, r, args, shared)
    # A scalar that all cells share has one value for every row.
    common(a) = a isa Static || a isa Term && a.n === nothing
    all(j -> common(args[j]), shared) || unsupported("shared inner plate operand")
    layout = common_layout(ctx, args)
    n = entry_count(layout)
    cell = map(a -> common(a) ? a : entry_column(ctx, layout, a, true), args)
    y = only(body!(ctx, RK.plate_body(r), cell))
    y isa Term && y.mapped && y.n == n && y.element === Float64 ||
        unsupported("ragged inner result axis")
    CellValues(y.code, layout)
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
        any(g -> g === f, (reshape, hcat, RK._native_hcat, permutedims, transpose, adjoint)))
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
