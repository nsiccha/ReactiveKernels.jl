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
    data isa Vector{Vector{Int}} && any(isempty, data) && unsupported("empty index cell")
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

# The flat expression is a vector in cell order. Its index column supplies
# the per-observation cell IDs and the scan boundaries for per-cell sums.
struct CellValues <: CellOperand
    code::String
    layout::CellInput{Vector{Int}}
    n::Int
    mapped::Bool
end
Base.print(io::IO, x::CellValues) = print(io, x.code)
map_cells(x::CellValues, flag) = CellValues(x.code, x.layout, x.n, flag)
contract_type(x::CellValues) = x.mapped ? Vector{Float64} : Vector{Vector{Float64}}

# Take differences of adjacent ends, including the implicit initial zero.
# Only real input columns pad empty cells. A gather inherits its index
# column's layout, even if it reads the same position several times.
function segment_lengths(x, bounds; padded=false)
    previous = "cat([0], $x.ends)[indicesof($x.ends)]"
    widths = "($x.ends .- $previous)"
    code = padded ? "ifelse.($x.starts[$x.ends] .== 2, 0, $widths)" : widths
    Term(code, Int, x.n, bounds, true)
end
cell_length(ctx, x::Term) = segment_lengths(x, extrema(ctx.lengths[mapped(x, false)]); padded=true)
cell_length(ctx, x::CellInput{Vector{Int}}) = segment_lengths(x, extrema(length, x.data))
cell_length(ctx, x::CellValues) = cell_length(ctx, x.layout)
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
        return CellValues("$x[$i.values]", i, i.n, true)
    elseif x isa BlockMap && i isa CellInput{Vector{Int}}
        x.mapped && i.mapped && x.n == i.n || unsupported("incompatible cell axes")
        n = sum(length, i.data)
        parts = map(a -> Term(read_index(ctx, a, i).code, Float64, n), x.args)
        return CellValues(scalar!(ctx, x.f, parts).code, i, i.n, true)
    elseif x isa BlockViews && i isa CellInput{Vector{Int}}
        x.mapped && i.mapped && x.n == i.n || unsupported("incompatible cell axes")
        sel = x.selection
        for (id, group) in zip(sel.ids, i.data)
            width = length(sel.blocks.ranges[id])
            all(j -> 1 <= j <= width, group) || unsupported("index outside local block")
        end
        positions = "$(sel.blocks.offsets)[$(sel.index)[$i.cells]] .+ $i.values"
        return CellValues("$(x.source)[$positions]", i, i.n, true)
    end
    (x isa CellOperand || i isa CellOperand) && unsupported("unsupported cell index")
    x isa Term ? gather(x, i; ctx) : gather(x, i)
end

function aligned_values(ctx, layout, x)
    x isa Term && x.mapped && x.element === Vector{Float64} &&
        get(ctx.lengths, mapped(x,false), nothing) == length.(layout.data) ||
        unsupported("unaligned ragged inputs")
    "$x.values"
end

# Lift a value inside one cell to the flattened row order of a gather.
# A mapped scalar has one value per cell, even for one-entry cells.
function cell_entries(ctx, layout, a)
    if a isa CellValues
        a.mapped && a.layout === layout || unsupported("different cell layouts")
        return a.code
    elseif a isa Term && a.mapped && a.element === Float64 && a.n == layout.n
        return "$a[$layout.cells]"
    end
    aligned_values(ctx, layout, a)
end

function cell_call!(ctx, f, args, broadcast)
    if !broadcast
        if f === length && length(args) == 1
            x = only(args)
            x isa Union{CellInput{Vector{Int}},CellValues,BlockColumn} && x.mapped &&
                return cell_length(ctx, x)
        end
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
        if f === sum && length(args) == 1 && only(args) isa CellValues
            x = only(args)
            x.mapped || unsupported("expected a sum within a cell")
            layout = x.layout
            data = "record(starts = $layout.starts, values = $(x.code))"
            return segment_sum!(ctx, layout, "data.values[i]", data)
        end
    elseif (f === exp || f === RK._native_exp) && length(args) == 1 && first(args) isa BlockColumn
        return block_map(exp, args)
    elseif (f === (*) || f === RK._native_mul) && length(args) == 2 && first(args) isa BlockColumn
        return block_map(*, args)
    elseif (f === (+) || f === (*) || f === RK._native_mul) && length(args) == 2 &&
           any(a -> a isa CellValues, args)
        x = first(a for a in args if a isa CellValues)
        x.mapped || unsupported("expected cell-local values")
        n = sum(length, x.layout.data)
        parts = map(args) do a
            a isa Term && a.element === Float64 && a.n === nothing && return a
            Term(cell_entries(ctx, x.layout, a), Float64, n)
        end
        return CellValues(scalar!(ctx, f, parts).code, x.layout, x.n, true)
    end
    unsupported("operation $f on ragged cells")
end

# Map each cell's scalar operands to its own rows. Lower the pointwise
# program once. Its checks and branch restrictions apply unchanged.
function inner_cells!(ctx, r, args, shared)
    isempty(shared) || unsupported("shared inner plate operand")
    x = first(a for a in args if a isa CellValues)
    layout = x.layout
    n = sum(length, layout.data)
    cell = map(args) do a
        Term(cell_entries(ctx, layout, a), Float64, n, nothing, true)
    end
    y = only(body!(ctx, RK.plate_body(r), cell))
    y isa Term && y.mapped && y.n == n && y.element === Float64 ||
        unsupported("ragged inner result axis")
    CellValues(y.code, layout, x.n, true)
end
