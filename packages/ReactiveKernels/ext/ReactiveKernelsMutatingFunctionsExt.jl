module ReactiveKernelsMutatingFunctionsExt

using ReactiveKernels
# The name the core's body entry (`ReactiveKernels._native_body_call_expr`)
# emits, for the nested plate driver below.
using ReactiveKernels: RuntimeGeneratedFunctions
using ReactiveKernels: @setup_workload, @compile_workload
import LinearAlgebra
import MutatingFunctions

# The storage of a plate whose cells return arrays. The cell's program keeps
# the buffers of its intermediates in the slots of its tables, and a slot holds
# one buffer: if every cell used the same tables, a cell whose buffers differ
# in shape from those of the cell before it would replace them, on every call.
# So each cell names its tables, and cells whose buffers have the same shapes
# share them: a plate of equal cells keeps one set of buffers, whatever its
# length. `shapes` holds what the tables were chosen by, a hash of the shapes
# of the buffers the cell filled. The choice only selects storage. Every step
# still checks the buffer it reuses, so an outdated choice costs an allocation
# and never changes a value. Neither the number of cells nor a shape enters a
# type or the emitted code.
#
# `W` says how the loop stores a cell's result (`_nested_plate_store`): it
# fills a stored array again (`:copy`), stores a copy (`:replace`, for an
# `SVector` or a range, which cannot be written into), or stores the result
# itself (`:keep`). An integer is the terminal step that fills the row
# directly, with no intermediate buffer. `spans` indexes those destinations
# for overlap checks. `in_place` is `nothing`, or the tables over which the
# cells read their rows in place (`_InPlaceRows`).
mutable struct _NestedPlateCache{W,K,R,T,N,P,D}
    kernel::K
    result::R
    tables::Array{T,N}
    shapes::Array{UInt,N}
    const in_place::P
    const spans::D
end
function _NestedPlateCache{W}(kernel::K, result::R, tables::Array{T,N}, shapes::Array{UInt,N},
        in_place::P) where {W,K,R,T,N,P}
    spans = W isa Int && kernel.cache_apply === cache_apply! ?
        (rows=eltype(R)[], order=Int[]) : nothing
    _NestedPlateCache{W,K,R,T,N,P,typeof(spans)}(kernel, result, tables, shapes, in_place, spans)
end
_NestedPlateCache{W}(kernel, result, rows = nothing) where {W} = _NestedPlateCache{W}(
    kernel, result, fill(getfield(kernel, :tables), size(result)),
    zeros(UInt, size(result)), _nested_plate_in_place(kernel, rows))

# A cell that reads strided rows with a SIMD loop holds both reads of each, in
# place and packed into a buffer, and chooses by the row's length
# (`ReactiveKernels._readonly_row_in_place`). Where the sizes of the plate's
# shared operands decide every such length, `rows` (`((operand, dims), ...)`,
# `ReactiveKernels._nonalloc_row_ports`), the plate chooses once, before its
# loop: when all are short it runs the same cell program over `tables`, which
# hold no slot, so every choice in it is the constant "in place". That loop
# writes no buffer, so Enzyme's reverse pass can read the rows again from their
# parent; a choice inside the loop keeps a write some cell may make. Only for
# cells whose buffers all hold such rows, the ones that keep their results:
# any other cell's loop writes its buffers whichever way it reads its rows.
struct _InPlaceRows{Rows,T}
    tables::T
end
_InPlaceRows{Rows}(tables::T) where {Rows,T} = _InPlaceRows{Rows,T}(tables)
_nested_plate_in_place(kernel, ::Nothing) = nothing
function _nested_plate_in_place(kernel, rows::Tuple)
    tables = getfield(kernel, :tables)
    _InPlaceRows{rows}(ReactiveKernels._NonallocTables(tables.constants, tables.callables,
        _tuple_map(_ -> nothing, tables.caches), tables.cache_apply))
end
_nested_plate_rows(::Type{Nothing}) = nothing
_nested_plate_rows(::Type{<:_InPlaceRows{Rows}}) where {Rows} = Rows
_nested_plate_rows(cache::_NestedPlateCache) = _nested_plate_rows(typeof(cache.in_place))

# Whether the plate reads its cells' rows in place, over its operands' names.
# The plate's own body reads `within_autodiff()`: Julia evaluates a pure call of
# constants, such as the sizes of a static array, as ordinary code, in which it
# is `false`.
_nested_plate_rows_in_place_expr(rows, operands) =
    foldr((test, rest) -> :($test && $rest), map(rows) do (operand, dims)
        sizes = [:(size($(operands[operand]), $d)) for d in dims]
        :(ReactiveKernels._readonly_rows_in_place(*($(sizes...)),
            ReactiveKernels.EnzymeCore.within_autodiff()))
    end)

# `similar` returns an array that can be written into. A type it gives back
# unchanged is one; for an `SVector` it returns an `MVector`, for a range a
# `Vector`.
_nested_plate_writable(::Type{R}) where {R} = Base.promote_op(similar, R) === R

# A terminal writer may borrow the plate's destination. Follow the single
# return back through simple aliases only, each with exactly one use. A
# branch, conversion, additional reader or shared slot keeps the copy.
function _nested_plate_terminal(cell, R)
    R <: Array && isbitstype(eltype(R)) || return nothing
    cell.f isa ReactiveKernels._SweptBody && return nothing
    body = cell.ast.args[2]
    ret = last(body.args)
    Meta.isexpr(ret, :return, 1) || return nothing
    name = only(ret.args)
    counts = ReactiveKernels._program_symbol_counts(body)
    for i in length(body.args)-1:-1:1
        stmt = body.args[i]
        stmt isa LineNumberNode && continue
        name isa Symbol && Meta.isexpr(stmt, :(=), 2) && first(stmt.args) === name ||
            return nothing
        rhs = last(stmt.args)
        if Meta.isexpr(rhs, :call, 3) &&
                first(rhs.args) == GlobalRef(ReactiveKernels, :_plate_finish_output)
            j = _terminal_plate_lane(cell, body.args, i, name, counts)
        else
            counts[name] == 2 || return nothing
            if rhs isa Symbol
                name = rhs
                continue
            end
            j = ReactiveKernels._nonalloc_step_index(rhs, length(cell.callables))
            j !== nothing && cell.callables[j] isa Union{ReactiveKernels._MaterializeStep,
                ReactiveKernels._GatherStep{false}} || return nothing
        end
        j !== nothing && cell.caches[j] isa Base.RefValue{Union{Nothing,R}} &&
            _plate_slot_uses(body, j) == 1 || return nothing
        return j
    end
    nothing
end

_plate_slot_uses(node, j) = 0
function _plate_slot_uses(node::Expr, j)
    ReactiveKernels._table_slot(node, ReactiveKernels._CACHES_ARG) == j && return 1
    sum(a -> _plate_slot_uses(a, j), node.args; init=0)
end

# The native plate emitter allocates the result, runs its guarded fill loop,
# then finishes that same result. Only the dedicated lane for that output
# can take a row. Intermediates inside the loop keep their normal slots.
function _terminal_plate_lane(cell, stmts, i, name, counts)
    i >= 3 && Meta.isexpr(stmts[i-1], :if) || return nothing
    finish = last(stmts[i].args)
    last(finish.args) === name || return nothing
    alloc = stmts[i-2]
    Meta.isexpr(alloc, :(=), 2) && first(alloc.args) === name || return nothing
    call = last(alloc.args)
    Meta.isexpr(call, :call, 8) &&
        call.args[1] == GlobalRef(ReactiveKernels, :_lane_acquire) &&
        call.args[5] == GlobalRef(ReactiveKernels, :_plate_similar_output) &&
        call.args[6] === finish.args[2] || return nothing
    lane = call.args[2]
    lane isa Symbol && counts[lane] == 2 || return nothing
    for stmt in stmts
        Meta.isexpr(stmt, :(=), 2) && first(stmt.args) === lane || continue
        j = ReactiveKernels._table_slot(last(stmt.args), ReactiveKernels._CACHES_ARG)
        j !== nothing && cell.callables[j] isa ReactiveKernels._NonallocLane && return j
    end
    nothing
end

# A returned row can come back as *any* input row, including a later one.
# Check before writing the first cell. Keep a sorted index of the owned
# rows so the check need not compare each input with every output. The
# differentiated program has private storage that callers never see.
struct _RowDestinations{A,R}
    result::A
    rows::Vector{R}
    order::Vector{Int}
end

# Even a zero-length input must not become its own output. Empty arrays
# may share a data pointer, so compare the headers in that case.
@inline _row_start(a) = isempty(a) ? UInt(pointer_from_objref(a)) : UInt(pointer(a))
@inline _row_stop(a) = _row_start(a) + max(1, sizeof(a))

function _index_rows!(d, result)
    copyto!(resize!(d.rows, length(result)), result)
    sortperm!(resize!(d.order, length(result)), d.rows; by=_row_start)
    nothing
end

# A wide plate has one check per operand. Keep the search out of that
# argument list, and inline it once in the loop over dense rows below.
@noinline function ReactiveKernels._into_storage_overlap(d::_RowDestinations, a::Array)
    isempty(d.order) && return false
    # Owned rows are disjoint. Only the last one starting below the
    # input's end can overlap it, even for a different dense header.
    hi = _row_stop(a)
    hi <= _row_start(d.rows[first(d.order)]) && return false
    lastrow = d.rows[last(d.order)]
    _row_start(a) >= _row_stop(lastrow) && return false
    i = searchsortedfirst(d.order, hi; lt=(j, stop) -> _row_start(d.rows[j]) < stop)
    row = d.rows[d.order[i-1]]
    _row_stop(row) > _row_start(a)
end
ReactiveKernels._into_storage_overlap(d::_RowDestinations, a::AbstractArray) =
    isbitstype(eltype(a)) && ReactiveKernels._into_fields_alias(d, a, nothing)

# No cycle tracking is needed to descend a dense array of numeric rows.
function ReactiveKernels._into_aliases(d::_RowDestinations, a::Array{<:Array{<:Number}}, seen)
    Base.mightalias(d.result, a) && return true
    for i in eachindex(a)
        isassigned(a, i) || continue
        row = a[i]
        if isbitstype(eltype(row))
            (Base.@inline ReactiveKernels._into_storage_overlap(d, row)) && return true
        else
            ReactiveKernels._into_aliases(d, row, seen) && return true
        end
    end
    false
end

function _reuse_rows(d, result, args)
    length(d.rows) == length(result) || return false
    # A caller may have replaced a row, or resized it and moved its data.
    previous = zero(UInt)
    for i in d.order
        row = d.rows[i]
        isassigned(result, i) && result[i] === row || return false
        start = _row_start(row)
        start >= previous || return false
        previous = start
    end
    !ReactiveKernels._into_aliases(_RowDestinations(result, d.rows, d.order), args)
end

# Substitute a destination only in the current call's immutable tables.
# Even on an exception the shared table never holds a result row.
struct _CellDestination{R}
    row::Union{Nothing,R}
end
@inline cache_apply!(dst::_CellDestination, op, args::Vararg{Any,N}) where {N} =
    _apply_operands!!(dst.row, op, args)
@inline _cell_fill!(dst::_CellDestination, op, args::Vararg{Any,N}) where {N} =
    _apply_fixed_operands!!(dst.row, op, args)
@inline ReactiveKernels._lane_reuse(dst::_CellDestination, ::Type{T},
        ax::NTuple{N,Any}) where {T,N} = ReactiveKernels._lane_reuse(dst.row, T, ax)

# A cell without reusable buffers can store a matching result directly, as
# ordinary preparation does. Copying it into a destination can make Enzyme
# save a shared matrix for each cell's reverse BLAS call. A cell with buffers
# can return one the next cell refills, so the plate still needs its own copy,
# unless it returns a single terminal writer or its buffers only hold
# packed rows that nothing the cell returns holds (`_GatherStep{true}`).
function _nested_plate_store(cell, ::Type{T}, ::Type{R}) where {T,R}
    caches, ops = getfield(cell, :caches), getfield(cell, :callables)
    T === R && length(caches) == length(ops) &&
        all(j -> _nested_plate_unreturned(caches[j], ops[j]), eachindex(caches)) &&
        return :keep
    if T === R
        step = _nested_plate_terminal(cell, R)
        step === nothing || return step
    end
    _nested_plate_writable(R) ? :copy : :replace
end
_nested_plate_unreturned(::Nothing, op) = true
_nested_plate_unreturned(slot, op) = op isa ReactiveKernels._GatherStep{true}

# A cell can return an array containing the buffers of another plate. A
# shallow copy retains those buffers, which the next cell is free to refill.
# Keep the ordinary outer copy's representation and own its contents too.
function _nested_plate_copy(value)
    result = copy(value)
    T = eltype(result)
    (isbitstype(T) || T <: Number) && return result
    _nested_plate_writable(typeof(result)) ||
        return ReactiveKernels._replicated_snapshot(result)
    for i in eachindex(result)
        result[i] = ReactiveKernels._replicated_snapshot(result[i])
    end
    result
end

# `f` over the entries of tuples, one call per entry, unrolled. Base's `map`
# over a tuple of 32 or more entries fills a `Vector{Any}` and splats it, so
# its result is inferred as `Tuple`: a cell kernel's slot tuple is that long
# once its program has 32 steps, and the plate's driver then dispatched at run
# time (snag nested-plate-gro-76366d45). The count of entries is the program's
# structure or the cell result's type, never data.
@generated _tuple_map(f::F, t::T) where {F,T<:Tuple} =
    Expr(:tuple, (:(f(getfield(t, $i))) for i in 1:fieldcount(T))...)
@generated _tuple_map(f::F, a::T, b::T) where {F,T<:Tuple} =
    Expr(:tuple, (:(f(getfield(a, $i), getfield(b, $i))) for i in 1:fieldcount(T))...)

_nested_plate_reuse(destination, value) = ReactiveKernels._replicated_snapshot(value)
function _nested_plate_reuse(destination::A, value::A) where {A<:AbstractArray}
    _nested_plate_writable(A) && axes(destination) == axes(value) ?
        _nested_plate_copyto!(destination, value) : ReactiveKernels._replicated_snapshot(value)
end
_nested_plate_reuse(destination::T, value::T) where {T<:Tuple} =
    _tuple_map(_nested_plate_reuse, destination, value)
_nested_plate_reuse(destination::NamedTuple{K,V}, value::NamedTuple{K,V}) where {K,V} =
    NamedTuple{K}(_tuple_map(_nested_plate_reuse, Tuple(destination), Tuple(value)))

function _nested_plate_copyto!(destination, value)
    T = eltype(destination)
    (isbitstype(T) || T <: Number) && return copyto!(destination, value)
    for i in eachindex(destination, value)
        destination[i] = isassigned(destination, i) ?
            _nested_plate_reuse(destination[i], value[i]) :
            ReactiveKernels._replicated_snapshot(value[i])
    end
    destination
end

@inline function _nested_plate_tables(cache, combined_axes)
    axes(cache.tables) == combined_axes && return cache.tables, cache.shapes
    tables = fill!(_authored_plate_array_cache(cache.tables, combined_axes),
        getfield(cache.kernel, :tables))
    # Zero: the cell has not chosen its tables yet.
    tables, fill!(_authored_plate_array_cache(cache.shapes, combined_axes), zero(UInt))
end

# The tables of each cell, one per shape, in a new array: the loop's own array
# stays as it was, so a reverse pass reads it instead of keeping copies.
# A shared table holds the buffers of its last writer. Give that shape first
# choice so a gradient seeded after one pass can reuse those buffers as is.
@noinline function _nested_plate_group(tables::Array{T}, shapes) where {T}
    grouped = similar(tables)
    known, groups = UInt[], T[]
    for index in Iterators.reverse(eachindex(tables, shapes))
        group = _nested_plate_position(known, shapes[index])
        if group == 0
            own = tables[index]
            push!(known, shapes[index])
            push!(groups, _nested_plate_position(groups, own) == 0 ? own :
                _nested_plate_fresh_tables(own))
            group = length(groups)
        end
        grouped[index] = groups[group]
    end
    grouped
end

function _nested_plate_position(entries, entry)
    for position in eachindex(entries)
        entries[position] === entry && return position
    end
    0
end

# The same constants and callables over empty slots.
_nested_plate_fresh_tables(tables) = ReactiveKernels._NonallocTables(
    tables.constants, tables.callables, _tuple_map(_nested_plate_fresh_slot, tables.caches),
    tables.cache_apply)
_nested_plate_fresh_slot(::Nothing) = nothing
function _nested_plate_fresh_slot(slot::Base.RefValue{T}) where {T}
    Nothing <: T && return Base.RefValue{T}(nothing)
    Base.RefValue{T}(_nested_plate_fresh_value(slot[]))
end
_nested_plate_fresh_value(x) = ReactiveKernels._ad_na_owned_cell_value(x)
_nested_plate_fresh_value(cache::_NestedPlateCache{W}) where {W} = _NestedPlateCache{W}(
    _nested_plate_kernel(cache.kernel,
        _tuple_map(_nested_plate_fresh_slot, getfield(cache.kernel, :caches))),
    similar(cache.result, ntuple(_ -> 0, ndims(cache.result))), _nested_plate_rows(cache))

# The same program over other slots.
_nested_plate_kernel(kernel::ReactiveKernels.NonAllocatingKernel{F,K,O,C,A,IN,OUT,S},
        slots) where {F,K,O,C,A,IN,OUT,S} =
    ReactiveKernels.NonAllocatingKernel{S}(getfield(kernel, :f),
        getfield(kernel, :constants), getfield(kernel, :callables), slots,
        getfield(kernel, :cache_apply), getfield(kernel, :inputs),
        getfield(kernel, :outputs), getfield(kernel, :plan), getfield(kernel, :ast))

# Two shape combinations with one hash would share slots, which only costs
# allocations. Unrolled: `foldl` over a cell kernel's tuple of differently typed
# slots iterates it and infers `Any`, so the plate stored each cell's hash with
# a call dispatched at run time (the check of the non-allocating program).
@generated function _buffer_shapes(slots::Tuple, h::UInt)
    folds = [:(h = _buffer_shapes(slots[$i], h)) for i in 1:fieldcount(slots)]
    quote
        $(folds...)
        h
    end
end
function _buffer_shapes(slot::Base.RefValue{T}, h::UInt) where {T}
    A = Base.nonnothingtype(T)
    value = slot[]
    value === nothing && return hash(h)
    isconcretetype(A) && return _buffer_shapes(value, h)
    # The rank of an unranked slot is not known here, its length is.
    A <: Array ? hash(length(value), h) : hash(h)
end
_buffer_shapes(x, h::UInt) = hash(h)
_buffer_shapes(x::AbstractArray, h::UInt) = hash(size(x), h)
_buffer_shapes(x::LinearAlgebra.Cholesky, h::UInt) = hash(size(x), h)
# A kernel or a gradient called in a loop keeps an entry for each set of sizes.
_buffer_shapes(x::ReactiveKernels._KeptSizes, h::UInt) = hash(h)
function _buffer_shapes(cache::_NestedPlateCache{W}, h::UInt) where {W}
    h = hash(size(cache.result), h)
    if W isa Int
        for row in cache.result
            h = hash(size(row), h)
        end
    end
    for shape in cache.shapes
        h = hash(shape, h)
    end
    h
end

# The step returns its owned result array. A following plate can use its
# rank and element type even when the authored plate's fallback is opaque.
ReactiveKernels._nested_plate_result_type(
        ::Base.RefValue{<:_NestedPlateCache{W,K,R}}) where {W,K,R} =
    ndims(R) == 0 ? eltype(R) : R

ReactiveKernels._slot_cell_kernel(slot::Base.RefValue{<:_NestedPlateCache}) =
    getfield(slot[], :kernel)

# `p` is the plan the cell runs, the plate's own cell plan with the slices the
# cell only reads read in place (`ReactiveKernels._readonly_cell_plan`), and
# `bound` its ports that hold bound data.
function ReactiveKernels._nested_plate_cache(op::ReactiveKernels._AuthoredPlateOp{K,A},
        argtypes, ::Type{T}, N, p::ReactiveKernels.Plan, bound) where {K,A,T<:AbstractArray}
    isconcretetype(T) && N !== nothing || return nothing
    celltypes = Tuple((i in A || argtypes[i] <: Number) ? argtypes[i] :
        eltype(argtypes[i]) for i in eachindex(argtypes))
    all(isconcretetype, celltypes) || return nothing
    all(r -> length(r.outputs) == 1, p.recipes) || return nothing
    row_ports = Ref{Any}(nothing)
    cell = ReactiveKernels._prepare_nonallocating(p, cache_apply!;
        have_types=celltypes, bound, row_ports)
    # Keep the copy's representation even when the plate can retain the result.
    # For example, a SubArray copied to a Vector still requires the copy.
    R = Base.promote_op(copy, T)
    isconcretetype(R) || return nothing
    result = Array{R,N}(undef, ntuple(_ -> 0, N)...)
    store = _nested_plate_store(cell, T, R)
    rows = row_ports[]
    hoisted = store === :keep && rows !== nothing && all(row -> first(row) in A, rows)
    Ref(_NestedPlateCache{store}(cell, result, hoisted ? rows : nothing))
end

@generated function cache_apply!(slot::Base.RefValue{C},
        op::ReactiveKernels._AuthoredPlateOp{K,A},
        args::Vararg{Any,N}) where {W,C<:_NestedPlateCache{W},K,A,N}
    wrapped = gensym.([Symbol(:plate_operand_, i) for i in 1:N])
    bindings = [:($(wrapped[i]) = args[$i]) for i in 1:N]
    # Ref operands have no broadcast axes and enter the cell unchanged.
    # Fold the remaining axes explicitly: a wide varargs combine_axes call
    # loses inference on Julia 1.10 and makes those temporary Refs escape.
    combined = foldl((ax, i) -> :(Base.Broadcast.broadcast_shape(
        $ax, Base.axes($(wrapped[i])))), (i for i in 1:N if !(i in A)); init=:(()))
    index = gensym(:plate_index)
    cellargs = [i in A ? wrapped[i] :
        :(Base.Broadcast._broadcast_getindex($(wrapped[i]), $index)) for i in 1:N]
    # Enter the cell kernel's body directly, as `_nonallocating_call` does, not
    # through the kernel's call: the enclosing kernel's own `_nonallocating_call`
    # would otherwise reach itself through this cell. Inference does not cache a
    # method in such a cycle, and Julia 1.13 then calls the enclosing
    # `_nonallocating_call` through boxed arguments: a copy of the whole kernel
    # and its argument tuple on every call (832 B for a plate of scan cells).
    # The cell kernel is prepared over exactly these operands.
    cell = gensym(:cell_kernel)
    F = fieldtype(fieldtype(C, :kernel), :f)
    body(tables) = ReactiveKernels._native_body_call_expr(F, :(getfield($cell, :f)),
        Any[tables, cellargs...])
    # A wider scan can still return the same length vector. Recheck the
    # workspaces even when the result array fits, or previously equal
    # cells with different new widths keep replacing each other's buffers.
    recheck = F <: Union{ReactiveKernels._ColumnCell,ReactiveKernels._SweptBody}
    choose = recheck ? nothing : quote
        shapes[$index] = _buffer_shapes(tables[$index].caches, zero(UInt))
        regroup = true
    end
    # A result that cannot be written into is stored again on every call, so it
    # does not tell whether the cell has chosen its tables. Nor does a kept
    # result, whose cell chooses by its packed rows' buffers, when it has any.
    packs = any(S -> S !== Nothing, fieldtypes(fieldtype(fieldtype(C, :kernel), :caches)))
    store = W === :keep ? (packs ? quote
        result[$index] = value
        iszero(shapes[$index]) && $choose
    end : :(result[$index] = value)) : W === :copy ? quote
        if isassigned(result, $index) && axes(result[$index]) == axes(value)
            _nested_plate_copyto!(result[$index], value)
        else
            result[$index] = _nested_plate_copy(value)
            $choose
        end
    end : quote
        result[$index] = _nested_plate_copy(value)
        iszero(shapes[$index]) && $choose
    end
    update = recheck ? quote
        shape = _buffer_shapes(tables[$index].caches, zero(UInt))
        if shapes[$index] != shape
            shapes[$index] = shape
            regroup = true
        end
    end : nothing
    choice, workspaces = nothing, :(_nested_plate_tables(cache, combined_axes))
    cells = quote
        for $index in CartesianIndices(combined_axes)
            value = $(body(:(tables[$index])))
            $store
            $update
        end
    end
    prepare_rows = finish_rows = nothing
    if W isa Int
        types = fieldtypes(fieldtype(fieldtype(C, :kernel), :caches))
        others = any(i -> i != W && types[i] !== Nothing, eachindex(types))
        guarded = fieldtype(C, :spans) !== Nothing
        rowtype = eltype(fieldtype(C, :result))
        # With no other buffers all cells can read the kernel's own
        # table. No per-cell table or shape index is needed.
        others || (workspaces = :((cache.tables, cache.shapes)))
        dst = :(_CellDestination{$rowtype}(destination))
        slots = [i == W ? dst : :(table.caches[$i]) for i in eachindex(types)]
        call = body(:(ReactiveKernels._NonallocFreshTables(table.constants,
            table.callables, ($(slots...),), table.cache_apply)))
        if guarded
            prepare_rows = quote
                changed = result !== cache.result || !_reuse_rows(cache.spans, result, args)
                changed && result === cache.result && (result = similar(result))
            end
            finish_rows = :(changed && _index_rows!(cache.spans, result))
        end
        cells = quote
            for $index in CartesianIndices(combined_axes)
                destination = isassigned(result, $index) ? result[$index] : nothing
                table = $(others ? :(tables[$index]) : :(getfield($cell, :tables)))
                value = $call
                if value !== destination
                    result[$index] = value
                    $(guarded ? :(changed = true) : nothing)
                    $(others ? choose : nothing)
                end
            end
        end
    end
    rows = _nested_plate_rows(fieldtype(C, :in_place))
    if rows !== nothing
        choice = :(in_place = $(_nested_plate_rows_in_place_expr(rows, wrapped)))
        # The cells' packed rows and what they were chosen by stay as they are.
        workspaces = :(in_place ? (cache.tables, cache.shapes) : $workspaces)
        cells = quote
            if in_place
                bufferless = getfield(getfield(cache, :in_place), :tables)
                for $index in CartesianIndices(combined_axes)
                    result[$index] = $(body(:bufferless))
                end
            else
                $cells
            end
        end
    end
    quote
        $(Expr(:meta, :inline))
        $(bindings...)
        cache = slot[]
        combined_axes = $combined
        result = _authored_plate_array_cache(cache.result, combined_axes)
        $cell = cache.kernel
        $prepare_rows
        $choice
        tables, shapes = $workspaces
        regroup = false
        $cells
        $finish_rows
        # After both loops, not at the end of the one that packs: there, the
        # reverse of the packing loop read the row's index and the operand's
        # size again for every entry, and gradients over rows of 96 to 256
        # entries took 8 to 18% longer.
        cache.tables = regroup ? _nested_plate_group(tables, shapes) : tables
        cache.shapes = shapes
        cache.result = result
        isempty(combined_axes) ? result[] : result
    end
end

# A nested plate slot in a differentiated call of its kernel
# (`ReactiveKernels._nonalloc_differentiated_tables`): the kernel's own slot,
# which this call only reads, for its cell kernel and the result type. The
# plate runs its cells over fresh slots of that cell kernel and collects them
# into a fresh array, so nothing it writes is the kernel's storage. The
# differentiated program of `prepare_ad` owns a slot of its own and keeps the
# driver above.
struct _FreshNestedPlate{S}
    slot::S
end
ReactiveKernels._nonalloc_fresh_seeded_slot(slot::Base.RefValue{<:_NestedPlateCache}) =
    _FreshNestedPlate(slot)

@inline _authored_plate_fresh_array(cache::Array{T},
        combined_axes::Tuple{Vararg{Any,N}}) where {T,N} =
    similar(cache, T, combined_axes)::Array{T,N}

@generated function cache_apply!(fresh::_FreshNestedPlate{Base.RefValue{C}},
        op::ReactiveKernels._AuthoredPlateOp{K,A}, args::Vararg{Any,N}) where {C<:_NestedPlateCache,K,A,N}
    wrapped = gensym.([Symbol(:plate_operand_, i) for i in 1:N])
    bindings = [:($(wrapped[i]) = args[$i]) for i in 1:N]
    combined = foldl((ax, i) -> :(Base.Broadcast.broadcast_shape(
        $ax, Base.axes($(wrapped[i])))), (i for i in 1:N if !(i in A)); init=:(()))
    index = gensym(:plate_index)
    cellargs = [i in A ? wrapped[i] :
        :(Base.Broadcast._broadcast_getindex($(wrapped[i]), $index)) for i in 1:N]
    cell, tables = gensym(:cell_kernel), gensym(:cell_tables)
    F = fieldtype(fieldtype(C, :kernel), :f)
    body = ReactiveKernels._differentiated_body_call_expr(F, :(getfield($cell, :f)),
        Any[tables, cellargs...])
    cells(source) = quote
        $tables = $source
        for $index in CartesianIndices(combined_axes)
            # The cell's result can be a buffer of its slots, which the next
            # cell fills again.
            result[$index] = copy($body)
        end
    end
    loop = cells(:(ReactiveKernels._nonalloc_differentiated_tables($cell)))
    rows = _nested_plate_rows(fieldtype(C, :in_place))
    rows === nothing || (loop = quote
        if $(_nested_plate_rows_in_place_expr(rows, wrapped))
            $(cells(:(getfield(getfield(cache, :in_place), :tables))))
        else
            $loop
        end
    end)
    quote
        $(Expr(:meta, :inline))
        $(bindings...)
        cache = getfield(fresh, :slot)[]
        combined_axes = $combined
        result = _authored_plate_fresh_array(cache.result, combined_axes)
        $cell = cache.kernel
        $loop
        isempty(combined_axes) ? result[] : result
    end
end

# A step's calls, with its operands passed one by one: Julia leaves a splat of
# more than 32 operands a call dispatched at run time, as a design matrix of 33
# columns needs (snag `rkbrmi-large-pro-61552a70`). The cache stays an argument
# of its own, so a slot that can still be empty splits into two static calls.
@inline @generated _apply_operands!!(cache, op, args::Tuple) =
    :(MutatingFunctions.apply!!(cache, op, $(ReactiveKernels._operand_fields(args)...)))
@inline @generated _operands_step_type(::Type{S}, op, args::Tuple) where {S} =
    :(ReactiveKernels._nonalloc_step_type(S, op, $(ReactiveKernels._operand_fields(args)...)))

# Pack operands in the caller so Julia keeps the types of forwarded functions
# (including the Colon in x[i, :]). Let Julia decide whether to inline the
# buffer operation itself. Large broadcast loops can then be shared across
# assignments with the same operand types.
@inline cache_apply!(slot::Base.RefValue, op, args::Vararg{Any,N}) where {N} =
    _cache_apply!(slot, op, args)

function _cache_apply!(slot::Base.RefValue{S}, op::F, args::Tuple) where {S,F}
    R = _operands_step_type(S, op, args)
    R isa Type && isconcretetype(R) && return _cache_apply_as!(slot, R, op, args)
    cache = slot[]
    result = _apply_operands!!(_stands_for(cache, R === nothing, op, args) ? cache : nothing, op, args)
    _keep_result!(slot, cache, op, result, args)
end

# Whether the array of an earlier call can stand for the result of this one. With
# another style than Julia's for plain arrays the values can decide the type:
# `Diagonal(u) .+ c` is a `Matrix` for `c = 1.0` and a `Diagonal` for `c = 0.0`.
# So the array serves only where the type is `known`. The side of a `Bidiagonal`
# is a value, which its type does not tell.
@inline _stands_for(cache, known::Bool, op, args) =
    !_type_by_value(op, args) || (known && !(cache isa LinearAlgebra.Bidiagonal))
@inline _type_by_value(op, args) = false
@inline _type_by_value(::ReactiveKernels._MaterializeStep, ::Tuple{Base.Broadcast.Broadcasted}) = true
@inline _type_by_value(::ReactiveKernels._MaterializeStep,
    ::Tuple{Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle}}) = false

# A new result becomes the slot's buffer, unless it is an array of the caller.
@inline function _keep_result!(slot, cache, op, result, args)
    result === cache || !ReactiveKernels._keeps_result(op, result, args) || (slot[] = result)
    result
end

# A slot whose value type preparation could not infer (`Ref{Any}`) is read as
# the type the step's own call infers here, `R`: its buffer is offered to
# `apply!!` once it is an `R`, and the result keeps that type. Read back as
# `Any`, the result reached every later use, each plate cell's included, as an
# untyped value that dispatched at run time and boxed its numbers.
@inline function _cache_apply_as!(slot::Base.RefValue, ::Type{R}, op,
                                  args::Tuple) where {R}
    cache = slot[]
    result = cache isa R && _stands_for(cache, true, op, args) ? _apply_operands!!(cache, op, args) :
        _apply_operands!!(nothing, op, args)
    _keep_result!(slot, cache, op, result, args)
end

# A tuple or factor wrapper lives boxed in its `Union{Nothing,T}` slot.
# Reuse the box when the factor is identical, or when a tuple (such as
# RKPPL's simplex and its log-Jacobian) keeps its destination buffers.
@inline function cache_apply!(slot::Base.RefValue{Union{Nothing,T}}, op,
                              args::Vararg{Any,N}) where {T<:Union{Tuple,LinearAlgebra.Cholesky,LinearAlgebra.LowerTriangular},N}
    cache = slot[]
    result = _apply_operands!!(cache, op, args)
    _keeps_buffers(cache, result) || _keep_result!(slot, cache, op, result, args)
    result
end

# So does a record with arrays that a called function writes into
# (`ReactiveKernels._owned_copy`), whatever its numbers are now.
const _OwnedCopy = typeof(ReactiveKernels._owned_copy)
@inline cache_apply!(slot::Base.RefValue{Union{Nothing,T}}, op::_OwnedCopy, x) where {T} =
    _owned_apply!(slot, x)
@inline cache_apply!(slot::Base.RefValue{Union{Nothing,T}}, op::_OwnedCopy,
                     x) where {T<:Union{Tuple,LinearAlgebra.Cholesky,LinearAlgebra.LowerTriangular}} =
    _owned_apply!(slot, x)
@inline function _owned_apply!(slot, x)
    cache = slot[]
    cache === nothing && return slot[] = ReactiveKernels._owned_copy(x)
    result = ReactiveKernels._owned_into(cache, x)
    ReactiveKernels._same_arrays(cache, result) || (slot[] = result)
    result
end

# A call of a derivative kernel keeps its prepared gradient
# (`ReactiveKernels._KeptGradientStep`). A program that is itself differentiated
# makes the plain call: what a slot keeps belongs to the primal program.
@inline function cache_apply!(slot::Base.RefValue{Union{Nothing,K}},
        op::ReactiveKernels._KeptGradientStep,
        args::Vararg{Any,N}) where {K<:ReactiveKernels._KeptSizes,N}
    ReactiveKernels.EnzymeCore.within_autodiff() && return op(args...)
    kept = slot[]
    if kept === nothing
        kept = K()
        slot[] = kept
    end
    ReactiveKernels._kept_gradient!(kept, op.gradient, args)
end

# A kernel called in a loop runs a program of its own, with its own slots.
@inline function cache_apply!(slot::Base.RefValue{Union{Nothing,K}},
        op::ReactiveKernels._KeptKernelStep,
        args::Vararg{Any,N}) where {K<:ReactiveKernels._KeptSizes,N}
    ReactiveKernels.EnzymeCore.within_autodiff() && return op(args...)
    kept = slot[]
    if kept === nothing
        kept = K()
        slot[] = kept
    end
    ReactiveKernels._kept_kernel!(kept, op, args)
end

@inline _keeps_buffers(cache, result) = cache === result
@inline _keeps_buffers(cache::T, result::T) where {T<:Tuple} =
    all(_tuple_map(_keeps_buffer, cache, result))
@inline _keeps_buffer(cache, result) = isbits(cache) || cache === result

# Pass wide argument lists one operand at a time, as in _apply_operands!!.
@inline @generated _apply_fixed_operands!!(cache, op, args::Tuple) =
    :(MutatingFunctions.apply_fixed!!(cache, op, $(ReactiveKernels._operand_fields(args)...)))

# Enzyme's shadow of a seeded buffer keeps its original length across calls.
# Fill the buffer only when it fits. A nested cell can still have an empty
# slot after grouping by shape, in which case it learns its buffer on first use.
@inline function cache_fill!(slot::Base.RefValue{S}, op, args::Vararg{Any,N}) where {S,N}
    cache = slot[]
    if cache === nothing
        result = _apply_fixed_operands!!(nothing, op, args)
        return _keep_result!(slot, cache, op, result, args)
    end
    cache isa ReactiveKernels._ADNoBuffer &&
        return _apply_fixed_operands!!(nothing, op, args)
    # As in cache_apply!, refine a cell's untyped slot before dispatch.
    R = _operands_step_type(S, op, args)
    known = R === nothing || R isa Type && isconcretetype(R)
    R isa Type && known && !(cache isa R) &&
        return _apply_fixed_operands!!(nothing, op, args)
    # The cells of a plate whose buffers have the same sizes share them.
    _stands_for(cache, known, op, args) || return _apply_fixed_operands!!(nothing, op, args)
    result = _apply_fixed_operands!!(cache, op, args)
    # A packed row belongs to its readers alone. Keep a fresh row for the
    # next cell without resizing the old row or any of its shadows.
    op isa ReactiveKernels._GatherStep{true} && _keep_result!(slot, cache, op, result, args)
    # Changing row lengths can change the total without changing the
    # outer input axes that trigger table renewal. Keep the replacement
    # vector only on that change, leaving the old storage intact.
    op isa ReactiveKernels._ConcatenateStep{typeof(reduce)} &&
        _keep_result!(slot, cache, op, result, args)
    result
end
@inline cache_fill!(::Base.RefValue{Union{Nothing,K}}, op::ReactiveKernels._KeptGradientStep,
                    args::Vararg{Any,N}) where {K<:ReactiveKernels._KeptSizes,N} = op(args...)
@inline cache_fill!(::Base.RefValue{Union{Nothing,K}}, op::ReactiveKernels._KeptKernelStep,
                    args::Vararg{Any,N}) where {K<:ReactiveKernels._KeptSizes,N} = op(args...)
@inline function cache_fill!(slot::Base.RefValue{<:ReactiveKernels._ADScanBuffers},
                             op::ReactiveKernels._AccumulateStep, x)
    m, n = map(length, axes(x))
    MutatingFunctions.apply_fixed!!(ReactiveKernels._ad_scan_destination(slot[], m, n), op, x)
end

# Julia leaves a splat of more than 32 operands as a dynamic _apply_iterate.
# Only the plate's argument list is structural. Its cells still run in the
# cache_apply! loop over the runtime axes.
@inline @generated function cache_fill!(slot::Base.RefValue{<:_NestedPlateCache},
        op::ReactiveKernels._AuthoredPlateOp, args::Vararg{Any,N}) where {N}
    operands = [:(getfield(args, $i)) for i in 1:N]
    :(cache_apply!(slot, op, $(operands...)))
end
ReactiveKernels._ad_na_cache_driver(::typeof(cache_apply!)) = cache_fill!

# A broadcast, a gather or a joined loop can produce a new row length. Keep its fresh
# destination so _buffer_shapes can regroup the rows by the new lengths. The
# plate copies a shared result before the next cell borrows it. Terminal
# destinations have no shared slot. Old buffers and shadows keep their sizes.
ReactiveKernels._ad_na_cache_driver(::typeof(cache_apply!), cell) = _cell_fill!
@inline _cell_fill!(args::Vararg{Any,N}) where {N} =
    ReactiveKernels._operands_call(cache_fill!, args)
@inline _cell_fill!(slot::Base.RefValue, op::ReactiveKernels._MaterializeStep, bc) =
    _retain_cell_fill!(slot, op, bc)
@inline _cell_fill!(slot::Base.RefValue, op::Union{ReactiveKernels._GatherStep{false},
                        ReactiveKernels._CollectStep,ReactiveKernels._GatheredSourceStep},
                    args::Vararg{Any,N}) where {N} =
    _retain_cell_fill!(slot, op, args...)

# A column cell's ordered fallback also needs the widths of its other
# intermediates, even when the plate and its results have unchanged sizes.
ReactiveKernels._ad_na_cache_driver(::typeof(cache_apply!), ::ReactiveKernels._ColumnCell) =
    _retain_cell_fill!
@inline function _retain_cell_fill!(args::Vararg{Any,N}) where {N}
    slot, op = args[1], args[2]
    result = ReactiveKernels._operands_call(cache_fill!, args)
    if ReactiveKernels._nonalloc_fresh_step(op) && result isa Array &&
            result isa eltype(slot)
        _keep_result!(slot, slot[], op, result, Base.tail(Base.tail(args)))
    end
    result
end

ReactiveKernels._ad_na_swept_cell(slot::Base.RefValue{<:_NestedPlateCache}) =
    slot[].kernel.f isa ReactiveKernels._SweptBody

# The differentiated program's copy of a nested plate's slot: its own cell
# arrays and an AD copy of the cell kernel (`ReactiveKernels._ad_na_owned_kernel`),
# never the primal kernel's, which a primal call between gradients overwrites.
function ReactiveKernels._ad_na_owned_seed(cache::_NestedPlateCache{W}, inactive = ()) where {W}
    primal = cache.result
    result = similar(primal)
    kernel = ReactiveKernels._ad_na_owned_kernel(cache.kernel, inactive)
    # The ordered cell fills intermediate buffers the sweep never needed.
    # Let the first call group cells by those shapes as well.
    cache.kernel.f isa ReactiveKernels._SweptBody &&
        return _NestedPlateCache{W}(kernel, result, _nested_plate_rows(cache))
    for index in eachindex(primal)
        isassigned(primal, index) &&
            (result[index] = ReactiveKernels._replicated_snapshot(primal[index]))
    end
    T = typeof(getfield(kernel, :tables))
    # Cells that share tables share the copy. A plate that read its cells' rows
    # in place has not given its cells tables, or keeps those of an earlier call.
    copies = IdDict{Any,T}()
    tables = Array{T,ndims(primal)}(undef, size(cache.tables))
    for index in eachindex(tables)
        shared = cache.tables[index]
        tables[index] = get!(copies, shared) do
            getfield(ReactiveKernels._ad_na_owned_kernel(
                _nested_plate_kernel(cache.kernel, shared.caches)), :tables)
        end
    end
    _NestedPlateCache{W}(kernel, result, tables, copy(cache.shapes),
        _nested_plate_in_place(kernel, _nested_plate_rows(cache)))
end
ReactiveKernels._ad_na_owned_cell_value(cache::_NestedPlateCache) =
    ReactiveKernels._ad_na_owned_seed(cache)

# The reactive getter injects a `cache_apply(cache, op, args...) -> newcache`
# helper that takes the slot VALUE (not the Ref) and returns the value the
# getter stores back. `MutatingFunctions.apply!!` already has that exact
# contract — including immutable/isbits passthrough — so it IS the reactive hook.
@inline reactive_cache_apply(cache, op, args::Vararg{Any,N}) where {N} =
    _apply_operands!!(cache, op, args)
# The raw `\` and `/` refuse a slot of another size than the solution's.
@inline reactive_cache_apply(cache, op::Union{typeof(\),typeof(/)},
        A::ReactiveKernels._SolveOperand, B::ReactiveKernels._SolveOperand) =
    MutatingFunctions.apply!!(cache, ReactiveKernels._SolveStep(op), A, B)

# A plate prepared to write the slot it is given (`_reactive_native_op`).
@inline reactive_cache_apply(cache, op::Union{ReactiveKernels._PlateSlotOp,
        ReactiveKernels._DistinctInputs{I,<:ReactiveKernels._PlateSlotOp} where {I}},
        args::Vararg{Any,N}) where {N} = ReactiveKernels._plate_slot_fill(op, cache, args...)

# An authored plate's pointwise result is one ordinary single-output recipe.
# Reuse that recipe's borrowed cache after the first call while preserving the
# exact broadcast/Ref argument semantics used by allocating execution.
@inline function _apply_authored_plate!(
        cache, op::ReactiveKernels._AuthoredPlateOp{K,A}, args...) where {K,A}
    wrapped = ReactiveKernels._authored_plate_arguments(Val(A), args...)
    combined_axes = Base.Broadcast.combine_axes(wrapped...)
    isempty(combined_axes) && return op(args...)
    # Materialize into the cache's own element type. The cache slot is typed by
    # `_authored_plate_result_eltype` at preparation (a concrete element type for
    # an inferable body, `Any` only when genuinely uninferrable), so this trusts
    # that inferred type instead of the plan-level `valtype(output)`, which is
    # `Any` for any unannotated plate body and would box a `Vector{Any}` and
    # disagree bit-for-bit with the ordinary native lowering's typed buffer.
    output_type = eltype(cache)
    result = if cache isa Array{output_type}
        _authored_plate_array_cache(cache, combined_axes)
    elseif Base.axes(cache) == combined_axes && eltype(cache) == output_type
        cache
    else
        similar(cache, output_type, combined_axes)
    end
    Base.Broadcast.broadcast!(op.kernel, result, wrapped...)
    result
end

@inline function _authored_plate_array_cache(
        cache::Array{T}, combined_axes::Tuple{Vararg{Any,N}}) where {T,N}
    result = cache isa Array{T,N} && Base.axes(cache) == combined_axes ?
             cache : similar(cache, T, combined_axes)
    result::Array{T,N}
end


@inline MutatingFunctions.apply!!(
    cache::AbstractArray, op::ReactiveKernels._AuthoredPlateOp, args...) =
        _apply_authored_plate!(cache, op, args...)

# The generated nonallocating program loads the plate cache through its slot.
# Preserve the concrete dimensionality recovered from the broadcast axes before
# storing it back; routing through the generic Union/Array cache helper boxes
# this embedded operation even after the cache has been seeded. The slot may be
# rank-concrete (`Ref{Vector{T}}`) when the batched argument types were
# statically known at preparation, or the unranked `Ref{Array{T}}` fallback.
@inline function cache_apply!(
        slot::Base.RefValue{A},
        op::ReactiveKernels._AuthoredPlateOp, args...) where {A<:Array}
    ReactiveKernels._authored_plate_marker(
        Val(typeof(op).parameters[2]), args...) === nothing && return op(args...)
    result = _apply_authored_plate!(slot[], op, args...)
    slot[] = result
    result
end

# Fixed-arity plate steps: the slurped `args...` tuple above round-trips
# through `ntuple` construction and two splats, which boxes one tuple per call
# on Julia 1.10 even though every element is stack-allocatable. Bind every
# argument explicitly for the arities programs actually emit; the varargs
# methods stay as the fallback for zero-argument and
# very wide plates. The Array branch still refines through
# `_authored_plate_array_cache`, which recovers the rank from the inferred
# axes-tuple type: an untyped batched port seeds the unranked `Ref{Array{T}}`
# slot, and `ndims` on that rank-unknown cache dynamically dispatches (and
# leaves `broadcast!` rank-unknown), allocating hundreds of bytes per call.
for _PLATE_N in 1:8
    _a = [Symbol(:_plate_a_, i) for i in 1:_PLATE_N]
    _w = [Symbol(:_plate_w_, i) for i in 1:_PLATE_N]
    _binds = [quote
        $(_w[i]) = ReactiveKernels._authored_plate_argument(Val(A), $i,
            $(_a[i]))
    end for i in 1:_PLATE_N]
    @eval @inline function cache_apply!(slot::Base.RefValue{SA},
            op::ReactiveKernels._AuthoredPlateOp{K,A},
            $(_a...)) where {K,A,SA<:Array}
        $(_binds...)
        combined_axes = Base.Broadcast.combine_axes($(_w...))
        isempty(combined_axes) && return op($(_a...))
        cache = slot[]
        output_type = eltype(cache)
        result = if cache isa Array{output_type}
            _authored_plate_array_cache(cache, combined_axes)
        elseif Base.axes(cache) == combined_axes &&
               eltype(cache) == output_type
            cache
        else
            similar(cache, output_type, combined_axes)
        end
        Base.Broadcast.broadcast!(op.kernel, result, $(_w...))
        slot[] = result
        result
    end
end

# --- destination-passing step coverage --------------------------------------
# The core decomposes fused captured sources into step operations whose
# CALLABLE form is the exact allocating semantics; these methods add the
# buffer-reusing halves. Each reuses the cache only when shape and eltype
# match the allocating result exactly, so value parity is preserved
# bit-for-bit and a mismatch simply reseeds the cache.

@inline function MutatingFunctions.apply!!(cache::Array{T,N},
        ::ReactiveKernels._CopyForUpdate, A::Array{T,N}, inputs...) where {T,N}
    size(cache) == size(A) && !ReactiveKernels._replicated_aliases(cache, (A, inputs...)) ||
        return copy(A)
    copyto!(cache, A)
end

# A typed local's `Array` made of a lazy array (`ReactiveKernels._ConvertStep`).
@inline function MutatingFunctions.apply!!(cache::Array{T,N},
        op::ReactiveKernels._ConvertStep{Array{T,N}}, x::AbstractArray{T,N}) where {T,N}
    axes(cache) == axes(x) && !ReactiveKernels._replicated_aliases(cache, (x,)) || return op(x)
    copyto!(cache, x)
end

# The value a called function writes into (`ReactiveKernels._owned_copy`), in the
# arrays of the previous call's.
@inline MutatingFunctions.apply!!(cache, ::typeof(ReactiveKernels._owned_copy), x) =
    ReactiveKernels._owned_into(cache, x)
@inline MutatingFunctions.apply!!(::Nothing, ::typeof(ReactiveKernels._owned_copy), x) =
    ReactiveKernels._owned_copy(x)
# How a derivative passes a vector it keeps the length of.
@static if isdefined(MutatingFunctions, :_Fixed)
    @inline MutatingFunctions.apply!!(fixed::MutatingFunctions._Fixed, ::typeof(ReactiveKernels._owned_copy), x) =
        ReactiveKernels._owned_into(fixed.cache, x)
end

# A step of a loop whose arrays have other lengths in every pass
# (`ReactiveKernels._ResizedStep`).
@inline function MutatingFunctions.apply!!(cache::Vector, op::ReactiveKernels._ResizedStep,
                                           args::Vararg{Any,N}) where {N}
    n = ReactiveKernels._step_length(op.step, args...)
    length(cache) == n || n < 0 || ReactiveKernels._replicated_aliases(cache, args) ||
        ReactiveKernels._resize_buffer!(cache, n)
    MutatingFunctions.apply!!(cache, op.step, args...)
end

# A plate's output array inside a loop (`ReactiveKernels._PlateOutputStep`):
# `similar` gives no contents and the plate writes every cell, so a buffer of
# the same size stands in for a fresh one. The loop rule offers a buffer only
# when no value still in use lives in it.
@inline function MutatingFunctions.apply!!(cache::Array{T,N},
        op::ReactiveKernels._PlateOutputStep{T}, marker,
        output_axes::NTuple{N,Base.OneTo{Int}}) where {T,N}
    size(cache) == map(length, output_axes) || return op(marker, output_axes)
    cache
end

# The fresh `zeros`/`ones`/`fill` array of a fill-and-store update
# (`ReactiveKernels._FillForUpdate`): refilled in place when the dimensions
# match and no operand the stores read aliases it.
@inline function MutatingFunctions.apply!!(cache::Array{T,N},
        op::ReactiveKernels._FillForUpdate{F,N,T}, args::Vararg{Any,M}) where {F,N,T,M}
    dims = ReactiveKernels._fill_update_dims(Val(N), args)
    size(cache) == dims && !ReactiveKernels._replicated_aliases(cache, args) ||
        return op(args...)
    fill!(cache, ReactiveKernels._fill_update_value(op, args))
end

# A comprehension's array (`ReactiveKernels._CollectStep`): the buffer as it
# is, since the loops after the step write every entry. It is never resized, so
# the fixed form, which a differentiated program calls, is the same.
@inline MutatingFunctions.apply!!(cache::Array{T,N},
        op::ReactiveKernels._CollectStep{T,N}, args::Vararg{Any,M}) where {T,N,M} =
    MutatingFunctions.apply_fixed!!(cache, op, args...)
@inline function MutatingFunctions.apply_fixed!!(cache::Array{T,N},
        op::ReactiveKernels._CollectStep{T,N}, args::Vararg{Any,M}) where {T,N,M}
    size(cache) == ReactiveKernels._fill_update_dims(Val(N), args) &&
        !ReactiveKernels._replicated_aliases(cache, args) || return op(args...)
    cache
end

# A list of kept values (`ReactiveKernels._CollectEntriesStep`): the entries of
# the last call are the storage of this one.
@inline MutatingFunctions.apply!!(cache::Array{E,N}, op::ReactiveKernels._CollectEntriesStep{E,N},
                                  args::Vararg{Any,M}) where {E,N,M} =
    size(cache) == ReactiveKernels._fill_update_dims(Val(N), args) &&
        !ReactiveKernels._kept_entries_alias(cache, ntuple(i -> getfield(args, N + i), Val(M - N))) ?
        cache : op(args...)
@inline MutatingFunctions.apply!!(cache::Array, ::ReactiveKernels._StackStep, list) =
    ReactiveKernels._stack_into!(cache, list)

# Materialization already requires matching axes. Register the fixed form
# directly too: forwarding a vector through the generic fixed wrapper costs
# one temporary shadow per broadcast in a differentiated plate cell.
@inline MutatingFunctions.apply!!(cache::AbstractArray,
        op::ReactiveKernels._MaterializeStep, bc::Base.Broadcast.Broadcasted) =
    MutatingFunctions.apply_fixed!!(cache, op, bc)

@inline function MutatingFunctions.apply_fixed!!(
        cache::AbstractArray, ::ReactiveKernels._MaterializeStep,
        bc::Base.Broadcast.Broadcasted)
    instantiated = Base.Broadcast.instantiate(bc)
    ReactiveKernels._vector_refused(instantiated) ?
        _materialize_fixed!!(cache, ReactiveKernels._vector_source_call(instantiated)) :
        _materialize_fixed!!(cache, instantiated)
end
@inline function _materialize_fixed!!(cache, instantiated)
    if Base.axes(cache) == Base.axes(instantiated) &&
       Base.Broadcast.combine_eltypes(instantiated.f, instantiated.args) ===
       eltype(cache) &&
       !ReactiveKernels._broadcast_reads_whole(cache, instantiated)
        ReactiveKernels._direct_broadcast(cache, instantiated) ||
            return Base.Broadcast.materialize!(cache, instantiated)
        return ReactiveKernels._materialize_direct!(cache, instantiated)
    end
    Base.Broadcast.materialize(instantiated)
end

# The entries gathers read of a composed vector: the buffer has its length.
@inline MutatingFunctions.apply!!(cache::Vector, op::ReactiveKernels._GatheredSourceStep,
        bc::Base.Broadcast.Broadcasted, indices::Vararg{Vector{Int},N}) where {N} =
    MutatingFunctions.apply_fixed!!(cache, op, bc, indices...)
@inline MutatingFunctions.apply_fixed!!(cache::Vector, op::ReactiveKernels._GatheredSourceStep,
        bc::Base.Broadcast.Broadcasted, indices::Vararg{Vector{Int},N}) where {N} =
    length(cache) == length(bc) ?
        ReactiveKernels._cell_array_fill_gathered!(cache, bc, indices...) : op(bc, indices...)

const _LA = ReactiveKernels.LinearAlgebra

@inline function MutatingFunctions.apply!!(cache::_LA.LowerTriangular{Float64,Matrix{Float64}},
        op::typeof(ReactiveKernels.rk_cholesky_lower), A::StridedMatrix{<:Real})
    L = parent(cache)
    size(L) == size(A) && !ReactiveKernels._shares_storage(L, A) || return op(A)
    ReactiveKernels._rk_cholesky_lower!(L, A)
end
@inline function MutatingFunctions.apply!!(cache::_LA.LowerTriangular{Float64,Matrix{Float64}},
        op::typeof(ReactiveKernels.rk_cholesky_lower), A::StridedMatrix{<:Real}, failure::Exception)
    L = parent(cache)
    size(L) == size(A) && !ReactiveKernels._shares_storage(L, A) || return op(A, failure)
    ReactiveKernels._rk_cholesky_lower!(L, A, Returns(failure))
end

# The value forms fill the array the tuple holds, also after a failure.
@inline function MutatingFunctions.apply!!(
        cache::Tuple{_LA.LowerTriangular{Float64,Matrix{Float64}},Bool},
        op::typeof(ReactiveKernels.rk_try_cholesky_lower), A::StridedMatrix{<:Real})
    L = parent(cache[1])
    size(L) == size(A) && !ReactiveKernels._shares_storage(L, A) || return op(A)
    ReactiveKernels._rk_try_cholesky_lower!(L, A)
end

@inline function MutatingFunctions.apply!!(cache::Tuple{Array{E,N},Bool},
        op::typeof(ReactiveKernels.rk_try_triangular_solve),
        T::Union{_LA.LowerTriangular{E,Matrix{E}},_LA.UpperTriangular{E,Matrix{E}}},
        b::StridedArray{E,N}) where {E<:_LA.BlasReal,N}
    x = cache[1]
    size(x) == size(b) && size(T, 1) == size(b, 1) && !ReactiveKernels._shares_storage(x, b) &&
        !ReactiveKernels._shares_storage(x, parent(T)) || return op(T, b)
    ReactiveKernels._triangular_regular(T) || return fill!(x, E(NaN)), false
    _LA.ldiv!(T, copyto!(x, b)), true
end

@inline function MutatingFunctions.apply!!(cache::_LA.Cholesky{T,Matrix{T}},
        op::ReactiveKernels._CholeskyStep,
        A::ReactiveKernels._StridedSelfAdjoint) where {T<:_LA.BlasFloat}
    factors = cache.factors
    eltype(A) === T && size(factors) == size(A) &&
        !ReactiveKernels._shares_storage(factors, parent(A)) || return op(A)
    triangle = A.uplo == 'U' ? :U : :L
    workspace = A isa _LA.Symmetric ? _LA.Symmetric(factors, triangle) :
                                     _LA.Hermitian(factors, triangle)
    # Match the allocating cholcopy: newer LinearAlgebra copies just the
    # selected triangle, older releases materialize the full matrix.
    @static if isdefined(_LA, :copytrito!)
        copyto!(workspace, A)
    else
        copyto!(factors, A)
    end
    _LA.cholesky!(workspace)
end

@inline function MutatingFunctions.apply!!(cache::Vector{T},
        op::typeof(ReactiveKernels._row_product_parent),
        row::ReactiveKernels._StridedBlasRow{T}, A::StridedMatrix{T}) where {T<:_LA.BlasFloat}
    x = parent(row)
    if length(cache) == size(A, 2) && !ReactiveKernels._shares_storage(cache, x) && !ReactiveKernels._shares_storage(cache, A)
        matrix = row isa _LA.Transpose ? transpose(A) : adjoint(A)
        # `gemv!`'s BLAS call, without its run-time dispatch (core.jl).
        ReactiveKernels._native_mul_gemv(matrix, x) &&
            return ReactiveKernels._native_gemv!(cache, matrix, x)
        return _LA.mul!(cache, matrix, x)
    end
    op(row, A)
end

@inline _matmul_destination_matches(cache::AbstractVector, A, B::AbstractVector) =
    size(cache) == (size(A, 1),)
@inline _matmul_destination_matches(cache::AbstractMatrix, A, B::AbstractMatrix) =
    size(cache) == (size(A, 1), size(B, 2))
@inline _matmul_destination_matches(cache, A, B) = false

# Guarded matrix product: `mul!` follows the pre-sized destination convention,
# so reuse the cache only when it already has the exact result shape and
# eltype; any mismatch (e.g. a batch-size change) recomputes and reseeds. An
# operand BLAS cannot take (a view of RKPPL's compact-cell overlay) is summed
# into the cache by the native body's own loop, with the same values: the
# generic `mul!` allocates two tile buffers per call on Julia 1.10 and reaches
# its kernel dynamically under native Reverse (snag `compact-cell-gra-ebf0a114`).
@inline function MutatingFunctions.apply!!(
        cache::AbstractVecOrMat, op::ReactiveKernels._MatMulStep,
        A::AbstractVecOrMat, B::AbstractVecOrMat)
    # LinearAlgebra defines a vector outer product as broadcast(*, A, B).
    # There is no sum (even the result eltype can differ from matprod's).
    # Generic mul! would dispatch at runtime on Julia 1.10.
    if A isa AbstractVector && B isa _LA.AdjOrTransAbsVec &&
       ReactiveKernels._native_mul_operand(A) && ReactiveKernels._native_mul_operand(B)
        ReactiveKernels._replicated_aliases(cache, (A, B)) && return op(A, B)
        return MutatingFunctions.apply!!(cache, ReactiveKernels._MaterializeStep(),
            Base.Broadcast.broadcasted(*, A, B))
    end
    T = Base.promote_op(_LA.matprod, eltype(A), eltype(B))
    if eltype(cache) === T && _matmul_destination_matches(cache, A, B)
        ReactiveKernels._native_mul_loops(A, B) &&
            return ReactiveKernels._native_mul_accumulate!(fill!(cache, zero(T)), A, B)
        cache isa StridedVector && ReactiveKernels._native_mul_gemv(A, B) &&
            return ReactiveKernels._native_gemv!(cache, A, B)
        cache isa StridedMatrix && ReactiveKernels._native_mul_step_matmat(A, B) &&
            return ReactiveKernels._native_matmat!(cache, A, B)
        cache isa StridedMatrix && ReactiveKernels._native_mul_gemm(A, B) &&
            return ReactiveKernels._native_gemm!(cache, A, B)
        return _LA.mul!(cache, A, B)
    end
    op(A, B)
end

# A solve the triangular methods below do not cover: the in-place layer's own
# form where the cache has the result's shape, else the ordinary result.
@inline MutatingFunctions.apply!!(cache::AbstractVecOrMat,
        op::ReactiveKernels._SolveStep, A, B) =
    MutatingFunctions.apply_fixed!!(cache, op.f, A, B)

# A solve with a triangular matrix in the cache: the calls Julia's `\` and `/`
# make on their fresh result, so the values and the errors are theirs. The
# solution has the right-hand side's shape. A cache that may share memory with
# an operand takes the ordinary result.
@inline _triangular_solve_fits(cache, A, B) =
    eltype(cache) === promote_type(eltype(A), eltype(B)) && size(cache) == size(B) &&
    !ReactiveKernels._shares_storage(cache, parent(A)) && !ReactiveKernels._shares_storage(cache, B)
@inline function MutatingFunctions.apply!!(cache::VecOrMat,
        op::ReactiveKernels._SolveStep{typeof(\)},
        A::ReactiveKernels._StridedTriangular, B::ReactiveKernels._StridedRightHandSide)
    _triangular_solve_fits(cache, A, B) || return op(A, B)
    _LA.ldiv!(cache, A, B)
    cache
end
@inline function MutatingFunctions.apply!!(cache::Matrix,
        op::ReactiveKernels._SolveStep{typeof(/)},
        B::ReactiveKernels._StridedStorage{<:_LA.BlasFloat}, A::ReactiveKernels._StridedTriangular)
    _triangular_solve_fits(cache, A, B) || return op(B, A)
    copyto!(cache, B)
    _LA.rdiv!(cache, A)
    cache
end

# Whether `vcat(args...)` fits the cache: every operand an
# `AbstractArray{T,N}` with the cache's trailing sizes, their heights summing
# to the cache's. The operands of one `vcat` are often of different array
# types (a fresh `Matrix` row over a parameter block read in place as a
# reshaped view), so the checks run over the operand tuple one inlined call
# per operand: a loop over it reads each operand as a `Union` and builds its
# size closure at run time, which the type-stability check reports and native
# Enzyme reverse rejects (snag `rkppl-vcat-of-pa-decf6725`).
@inline _vcat_trailing_size(a, ::Val{M}) where {M} =
    ntuple(d -> size(a, d + 1), Val(M))
@inline @generated _vcat_operands_fit(::Type{T}, ::Val{N}, trailing,
                                      args::Tuple) where {T,N} =
    Expr(:block, [:($a isa AbstractArray{T,N} &&
                    _vcat_trailing_size($a, Val(N - 1)) == trailing || return false)
                  for a in ReactiveKernels._operand_fields(args)]..., true)
@inline _vcat_destination_matches(cache::Array{T,N}, args) where {T,N} =
    _vcat_operands_fit(T, Val(N), _vcat_trailing_size(cache, Val(N - 1)), args) &&
    size(cache, 1) == ReactiveKernels._native_cat_height_sum(args)

# Copy each operand's rows into the cache in order, one call per operand.
@inline @generated _vcat_copy_rows!(cache::Array{T,N}, row, args::Tuple) where {T,N} =
    Expr(:block, [quote
        rows = size($a, 1)
        copyto!(view(cache, row+1:row+rows, $(fill(:, N - 1)...)), $a)
        row += rows
    end for a in ReactiveKernels._operand_fields(args)]..., :cache)

const _HcatStep = ReactiveKernels._ConcatenateStep{
    <:Union{typeof(hcat),typeof(ReactiveKernels._native_hcat)}}

# A concatenation into an empty slot, and an `hcat` of operands the block copy
# below does not cover, return the step's own result, as MutatingFunctions'
# generic methods do. Those splat the operands, which Julia dispatches at run
# time past 32 of them.
@inline MutatingFunctions.apply!!(
        ::Nothing, op::ReactiveKernels._ConcatenateStep,
        args::Vararg{Any,M}) where {M} = ReactiveKernels._operands_call(op.f, args)
@inline MutatingFunctions.apply!!(
        ::Array, op::_HcatStep,
        args::Vararg{Any,M}) where {M} = ReactiveKernels._operands_call(op.f, args)

# Share the position reader's size and overlap checks for ragged rows.
@inline MutatingFunctions.apply!!(
        cache::Vector{T}, ::ReactiveKernels._ConcatenateStep{typeof(reduce)},
        ::typeof(vcat), rows::Vector{Vector{T}}) where {T} =
    ReactiveKernels._lane_reduce_vcat(cache, rows)

@inline function MutatingFunctions.apply!!(
        cache::Array{T,N}, op::ReactiveKernels._ConcatenateStep{typeof(vcat)},
        args::Vararg{Any,M}) where {T,N,M}
    _vcat_destination_matches(cache, args) || return ReactiveKernels._operands_call(op.f, args)
    _vcat_copy_rows!(cache, 0, args)
end

# `vcat` of dense matrices of the cache's element type (a `Matrix`, or a
# contiguous parameter block reshaped to one, `_NativeMatrix`) into a matrix
# cache: the operands' rows in order through the native body's unrolled copy,
# as for vectors below, rather than a view of the cache per operand, which
# native Enzyme reverse records on its tape on every gradient call. Operands
# of other widths, or one that may share memory with the cache, return the
# step's own result. Other operands take the general method above.
@inline function MutatingFunctions.apply!!(
        cache::Matrix{T}, op::ReactiveKernels._ConcatenateStep{typeof(vcat)},
        a::ReactiveKernels._NativeMatrix,
        rest::Vararg{ReactiveKernels._NativeMatrix,N}) where {T,N}
    args = ReactiveKernels._operands_tuple(a, rest)
    ReactiveKernels._native_cat_eltypes_equal(T, args) || return ReactiveKernels._operands_call(op.f, args)
    width = size(a, 2)
    size(cache, 2) == width && ReactiveKernels._native_cat_widths_equal(width, rest) ||
        return ReactiveKernels._operands_call(op.f, args)
    n = ReactiveKernels._native_cat_height_sum(args)
    size(cache, 1) == n || return ReactiveKernels._operands_call(op.f, args)
    ReactiveKernels._lane_vcat_aliases(cache, args) && return ReactiveKernels._operands_call(op.f, args)
    ReactiveKernels._native_vcat_copy!(cache, n, 0, args)
end

# `hcat` of numeric operands into a matrix cache: each operand's columns in
# order through the native body's block copy (`_native_hcat_copy!`), as
# `_native_hcat` fills its fresh matrix. Another element type or shape, or an
# operand that may share memory with the cache, returns the step's own result.
@inline function MutatingFunctions.apply!!(
        cache::Matrix{T}, op::_HcatStep,
        a::ReactiveKernels._BufferedHcatOperand,
        rest::Vararg{ReactiveKernels._BufferedHcatOperand,N}) where {T,N}
    args = ReactiveKernels._operands_tuple(a, rest)
    isbitstype(T) && ReactiveKernels._native_cat_eltype(args) === T ||
        return ReactiveKernels._operands_call(op.f, args)
    height = size(a, 1)
    size(cache, 1) == height &&
        ReactiveKernels._native_cat_heights_equal(height, rest) &&
        size(cache, 2) == ReactiveKernels._native_cat_width_sum(args) ||
        return ReactiveKernels._operands_call(op.f, args)
    ReactiveKernels._lane_vcat_aliases(cache, args) && return ReactiveKernels._operands_call(op.f, args)
    ReactiveKernels._native_hcat_copy!(cache, height, 0, args)
end

# `vcat` of numbers and dense vectors of the cache's element type into a vector cache:
# the operands' rows in order, through the native body's unrolled copy
# (`_native_vcat_copy!`) rather than a loop over the operand tuple, whose
# per-operand views and loads native Enzyme reverse records on its tape on
# every gradient call. Other operands take the general method above.
@inline function MutatingFunctions.apply!!(
        cache::Vector{T}, op::ReactiveKernels._ConcatenateStep{typeof(vcat)},
        a::ReactiveKernels._NativeColumnOperand,
        rest::Vararg{ReactiveKernels._NativeColumnOperand,N}) where {T,N}
    args = ReactiveKernels._operands_tuple(a, rest)
    ReactiveKernels._native_cat_eltypes_equal(T, args) || return ReactiveKernels._operands_call(op.f, args)
    n = ReactiveKernels._native_cat_height_sum(args)
    length(cache) == n || return ReactiveKernels._operands_call(op.f, args)
    ReactiveKernels._lane_vcat_aliases(cache, args) && return ReactiveKernels._operands_call(op.f, args)
    ReactiveKernels._native_vcat_copy!(cache, n, 0, args)
end

# The native body's `vcat` of numbers and dense vectors (`_native_vcat`), the
# step a vector literal of numbers concatenates through: the operands fill a
# matching vector cache in order, as `_native_vcat` fills its fresh vector.
# Another element type or length, an operand that may share memory with the
# cache, or other operands return the step's own result instead.
@inline function MutatingFunctions.apply!!(
        cache::Vector{T},
        op::ReactiveKernels._ConcatenateStep{typeof(ReactiveKernels._native_vcat)},
        a::ReactiveKernels._NativeColumnOperand,
        rest::Vararg{ReactiveKernels._NativeColumnOperand,N}) where {T,N}
    args = ReactiveKernels._operands_tuple(a, rest)
    isbitstype(T) && ReactiveKernels._native_cat_eltype(args) === T ||
        return ReactiveKernels._operands_call(op.f, args)
    n = ReactiveKernels._native_cat_height_sum(args)
    length(cache) == n || return ReactiveKernels._operands_call(op.f, args)
    ReactiveKernels._lane_vcat_aliases(cache, args) && return ReactiveKernels._operands_call(op.f, args)
    ReactiveKernels._native_vcat_copy!(cache, n, 0, args)
end

# One-dimensional gather without constructing the view object: contiguous
# ranges copy with offsets, anything else 1-D copies elementwise in index
# order — both bit-identical to `x[idx]`, whose bounds behavior they preserve
# (`copyto!`/scalar indexing throw the same `BoundsError`). Any shape the loop
# does not cover (non-vectors, empty-vs-nonempty mismatches, exotic indices)
# falls back to the twin call, which reseeds the cache.
@inline function MutatingFunctions.apply!!(
        cache::Vector{T}, ::ReactiveKernels._GatherStep,
        x::AbstractVector{T}, idx::AbstractRange) where {T}
    n = length(idx)
    n == 0 && return length(cache) == 0 ? cache : x[idx]
    length(cache) == n || return x[idx]
    if idx isa Union{UnitRange,Base.OneTo}
        return copyto!(cache, 1, x, first(idx), n)
    end
    for (i, j) in enumerate(idx)
        cache[i] = x[j]
    end
    cache
end

@inline function MutatingFunctions.apply!!(
        cache::Vector{T}, ::ReactiveKernels._GatherStep,
        x::AbstractVector{T}, idx::AbstractVector{<:Integer}) where {T}
    eltype(idx) === Bool && return _gather_slow!(cache, x, idx)
    n = length(idx)
    n == 0 && return length(cache) == 0 ? cache : x[idx]
    length(cache) == n || return x[idx]
    for i in 1:n
        cache[i] = x[idx[i]]
    end
    cache
end

# Shapes the fast loops do not cover (non-vectors, multiple indices, logical
# masks, exotic ranges): the previous view-plus-materialize computation,
# reusing the tested `_MaterializeStep` method, so behavior never regresses
# from before `_GatherStep` existed.
@inline function _gather_slow!(cache, x, idx...)
    MutatingFunctions.apply!!(cache, ReactiveKernels._MaterializeStep(),
        Base.Broadcast.broadcasted(Base.identity, view(x, idx...)))
end

@inline function MutatingFunctions.apply!!(
        cache::AbstractArray, ::ReactiveKernels._GatherStep, x, idx...)
    _gather!(cache, x, idx...)
end

@inline _gather!(cache, x, idx...) = _gather_slow!(cache, x, idx...)

# A gather by one integer index array of any rank, `x[I]`: the result has
# `I`'s shape and reads `x` at each linear index in `I`, in memory order, as
# `x[I]` does. The cache must already have `I`'s axes; another shape reseeds
# through the twin. A Bool index is a logical mask and keeps the view. An
# index outside `x` throws a `BoundsError` before the read; the integer
# comparisons stay allocation-free under reverse-mode Enzyme, as for the lane
# gathers below. The vector-into-vector gathers above keep their own methods.
@inline function _gather!(cache::Array{T,N}, x::Array{T},
        idx::AbstractArray{<:Integer,N}) where {T,N}
    eltype(idx) === Bool && return _gather_slow!(cache, x, idx)
    axes(cache) == axes(idx) || return x[idx]
    n = length(x)
    @inbounds for k in eachindex(idx)
        j = idx[k]
        (1 <= j <= n) || throw(BoundsError(x, j))
        cache[k] = x[j]
    end
    cache
end

# The same by one array of `CartesianIndex`es, one of them for each entry of the
# result, such as the positions `argmin(A; dims)` gives.
@inline function _gather!(cache::Array{T,N}, x::StridedArray{T,M},
        idx::AbstractArray{CartesianIndex{M},N}) where {T,N,M}
    axes(cache) == axes(idx) || return x[idx]
    @inbounds for k in eachindex(idx)
        I = idx[k]
        checkbounds(Bool, x, I) || throw(BoundsError(x, (I,)))
        cache[k] = x[I]
    end
    cache
end

# A gather by one index per axis of a strided array, at least two of them, each
# a scalar, range, colon or integer vector (`x[pid, 1]`, `W[qid, :]`): nested
# loops over the result's axes read `x` at the indexed entries into the cache,
# in the result's memory order, as `x[i1, …, iN]` does. Before, these went
# through a view and Base's `copyto!`, which iterates such a view with paired
# Cartesian iterators: reverse-mode Enzyme cannot count that loop's trips, so it
# kept the iteration state of every element in a cache grown by `realloc` on
# every gradient, and Base copied the source first wherever it might share
# memory with the cache. Every index is checked before any entry is read, and an
# index outside `x` throws the `BoundsError` of `x[i1, …, iN]`. A Bool index, a
# count of indices other than the rank, or a cache whose axes differ from the
# result's take the previous path.
@inline function _gather!(cache::Array{T}, x::StridedArray{T,N},
        i1::ReactiveKernels._LaneIndex, i2::ReactiveKernels._LaneIndex,
        rest::Vararg{ReactiveKernels._LaneIndex,M}) where {T,N,M}
    idx = (i1, i2, rest...)
    N == M + 2 || return _gather_slow!(cache, x, idx...)
    any(i -> i isa AbstractArray{Bool}, idx) && return _gather_slow!(cache, x, idx...)
    I = to_indices(x, idx)
    axes(cache) == Base.index_shape(I...) || return x[idx...]
    _axis_indices_inbounds(x, I) || throw(BoundsError(x, I))
    _gather_axes!(cache, x, I)
end

# Whether every entry of every index lies on its axis of `x`, with integer
# comparisons only (per-element `checkbounds` allocates under reverse-mode
# Enzyme on Julia 1.12, as noted for the lane gathers below).
# Written out per axis: a recursion over the rest of the indices boxed them from
# the third axis on.
@inline @generated _axis_indices_inbounds(x, I::Tuple) = foldr(
    (d, rest) -> :(_axis_index_inbounds(size(x, $d), getfield(I, $d)) && $rest), 1:fieldcount(I); init = true)
@inline _axis_index_inbounds(n::Int, i::Integer) = 1 <= i <= n
@inline _axis_index_inbounds(n::Int, i::Base.Slice) = length(i) == n
@inline _axis_index_inbounds(n::Int, i::AbstractRange{<:Integer}) =
    isempty(i) || (1 <= minimum(i) && maximum(i) <= n)
@inline function _axis_index_inbounds(n::Int, i::AbstractVector{<:Integer})
    @inbounds for k in eachindex(i)
        j = i[k]
        1 <= j <= n || return false
    end
    true
end

# The loops: one per non-scalar index, the first index innermost, so the cache
# is written in memory order; a scalar index is read once. Where `x` reads fast
# by a linear index (an `Array`, a contiguous view, or a reshape of either, as a
# parameter is), each loop adds its axis's part of the linear index of the entry
# it reads, `(i_d - 1) * stride_d`; a reshape would otherwise turn every
# subscript back into a linear index with an integer division.
@generated function _gather_axes!(cache::Array, x::AbstractArray, I::Tuple)
    N = length(I.parameters)
    loops = Int[d for d in 1:N if !(I.parameters[d] <: Integer)]
    linear = IndexStyle(x) isa IndexLinear
    k(d) = Symbol(:k_, d)
    j(d) = d in loops ? :(@inbounds I[$d][$(k(d))]) : :(I[$d])
    # Linear index: offsets accumulated from the outermost axis inwards.
    o(d) = Symbol(:o_, d)
    s(d) = Symbol(:s_, d)
    read = linear ? :(x[$(o(1))]) : :(x[$(map(j, 1:N)...)])
    body = :(@inbounds cache[c += 1] = $read)
    for d in 1:N     # innermost axis first; each wraps the axes inside it
        if linear
            body = :(let $(o(d)) = $(o(d + 1)) + ($(j(d)) - 1) * $(s(d))
                $body
            end)
        end
        if d in loops
            body = :(for $(k(d)) in 1:length(I[$d])
                $body
            end)
        end
    end
    strides = [:($(s(d)) = $(d == 1 ? 1 : :($(s(d - 1)) * size(x, $(d - 1))))) for d in 1:N]
    quote
        $(strides...)
        $(o(N + 1)) = 1
        c = 0
        $body
        cache
    end
end

# External forms receive the original cache from `apply_fixed!!`. Give the
# ordinary gather a matching destination so it never resizes an AD buffer.
@inline function MutatingFunctions.apply_fixed!!(
        cache::Vector{T}, gather::ReactiveKernels._LaneGather,
        x::AbstractVector{T}, lanes::AbstractVector{<:Integer},
        count::Base.RefValue{Int}) where {T}
    dest = eltype(lanes) === Bool || length(cache) == length(lanes) ?
        cache : similar(cache, length(lanes))
    MutatingFunctions.apply!!(dest, gather, x, lanes, count)
end

# Partitioned-plate lane gathers: `x[lanes]` elementwise into the cache, or a
# fill when the argument is a singleton (the twin's indexed-view branch).
# The guards mirror the twin's branch order exactly — the singleton check
# first, so out-of-range lane indices on a length-1 argument fill rather than
# throwing. Resize the owned vector when the lane count changes; shape errors
# still call the twin, preserving its error. Bool lane masks use the twin's
# selection and copy its view into owned storage.
#
# The gather loop itself is `@inbounds`, with the twin's `BoundsError` on
# out-of-range lanes preserved by an explicit integer-range validation (pinned
# by tests): the guards above establish `length(cache) == length(lanes)`, so
# only the data-driven `x[lane]` index needs the manual check. Spelled-out
# integer comparisons stay allocation-free where the per-element `checkbounds`
# calls do not: under reverse-mode Enzyme on Julia 1.12 those checks allocate
# (~17.6 bytes/element measured), defeating the non-allocating gradient.
@inline function MutatingFunctions.apply!!(
        cache::Vector{T}, gather::ReactiveKernels._LaneGather,
        x::AbstractVector{T}, lanes::AbstractVector{<:Integer},
        count::Base.RefValue{Int}) where {T}
    eltype(lanes) === Bool && return copy(gather(x, lanes, count))
    if length(x) == 1
        length(cache) == length(lanes) || resize!(cache, length(lanes))
        fill!(cache, x[1])
        return cache
    end
    n = count[]
    ndims(x) == 1 && length(x) == n || return copy(gather(x, lanes, count))
    length(cache) == length(lanes) || resize!(cache, length(lanes))
    @inbounds for (i, lane) in enumerate(lanes)
        (1 <= lane <= n) || throw(BoundsError(x, lane))
        cache[i] = x[lane]
    end
    cache
end

@inline function MutatingFunctions.apply!!(
        cache::Array{T,N}, op::ReactiveKernels._FillConstructorStep{F,T},
        dims::Vararg{Integer,N}) where {F,T,N}
    size(cache) == dims || return op(dims...)
    fill!(cache, ReactiveKernels._fill_constructor_value(op))
    cache
end

# Row/column reduction with a preparation-constant `dims`. Base's
# `sum!`/`prod!`/`minimum!`/`maximum!` run the same per-lane `mapreducedim`
# pass the allocating twin (`f(A; dims = ...)` uses, so values are
# bit-identical; the cache must already have the exact result shape and
# eltype, and anything else reseeds through the twin call.
@inline function MutatingFunctions.apply!!(
        cache::Array{T}, op::ReactiveKernels._RowReduceStep, A::StridedArray) where {T}
    g = getfield(op, :map)
    T === Base.promote_op(getfield(op, :f), Base.promote_op(g, eltype(A))) || return op(A)
    axes(cache) == _rk_reduced_axes(axes(A), getfield(op, :dims)) ||
        return op(A)
    ReactiveKernels._shares_storage(cache, A) && return op(A)
    _rk_rowreduce_inplace!(getfield(op, :f), g, cache, A)
    cache
end

@inline MutatingFunctions.apply!!(cache::Matrix, op::ReactiveKernels._DifferenceSumStep,
        X::Matrix, m::Union{Vector,Matrix}) = ReactiveKernels._difference_sums(cache, op.dims, X, m)
# Take the two arrays by name. The generic `apply_fixed!!` passes them on as
# one tuple, which a gradient on Julia 1.10 allocates on every call: 64 bytes
# with a vector `m`, 96 with a matrix.
@inline MutatingFunctions.apply_fixed!!(cache::Matrix, op::ReactiveKernels._DifferenceSumStep,
        X::Matrix, m::Union{Vector,Matrix}) = MutatingFunctions.apply!!(cache, op, X, m)

# `any` and `all` over a mask, or over a broadcast read entry by entry. The
# result is a `BitArray` where the mask is one, as in Base.
@inline function MutatingFunctions.apply!!(cache::Union{Array{Bool},BitArray},
        op::ReactiveKernels._RowReduceStep{<:ReactiveKernels._Truth}, A::AbstractArray{Bool})
    axes(cache) == _rk_reduced_axes(axes(A), getfield(op, :dims)) &&
        !ReactiveKernels._shares_storage(cache, A) || return op(A)
    ReactiveKernels._fill_truth!(getfield(op, :f), cache, A, getfield(op, :dims))
end
@inline function MutatingFunctions.apply!!(cache::Array{Bool},
        op::ReactiveKernels._RowReduceStep{<:ReactiveKernels._Truth}, A::StridedArray{Bool})
    axes(cache) == _rk_reduced_axes(axes(A), getfield(op, :dims)) &&
        !ReactiveKernels._shares_storage(cache, A) || return op(A)
    ReactiveKernels._fill_truth!(getfield(op, :f), cache, A, getfield(op, :dims))
end
@inline function MutatingFunctions.apply!!(cache::Union{Array{Bool},BitArray},
        op::ReactiveKernels._RowReduceStep{<:ReactiveKernels._Truth},
        bc::Base.Broadcast.Broadcasted)
    A = Base.Broadcast.instantiate(bc)
    axes(cache) == _rk_reduced_axes(axes(A), getfield(op, :dims)) &&
        !_lazy_mightalias(cache, A.args) || return op(bc)
    ReactiveKernels._fill_truth!(getfield(op, :f), cache,
        Base.Broadcast.preprocess(nothing, A), getfield(op, :dims))
end

# The positions along a constant `dims` (`argmin`, `argmax`). An array without
# entries has none, which Base reports or answers with an empty array.
@inline function MutatingFunctions.apply!!(
        cache::Array{K}, op::ReactiveKernels._RowPositionStep, A::StridedArray) where {K}
    K === eltype(keys(A)) && !isempty(A) && !ReactiveKernels._shares_storage(cache, A) &&
        axes(cache) == _rk_reduced_axes(axes(A), getfield(op, :dims)) || return op(A)
    ReactiveKernels._fill_positions!(getfield(op, :f), cache, A, getfield(op, :dims))
end

# A fused sum can reuse its result only when no entry reads that storage.
# As for _MaterializeStep, register the fixed form directly. Forwarding
# the broadcast through the generic wrapper cost a full matrix shadow.
@inline function MutatingFunctions.apply!!(cache::Matrix{T},
        op::ReactiveKernels._RowReduceStep{typeof(sum)},
        entries::ReactiveKernels._RowSumEntries) where {T}
    MutatingFunctions.apply_fixed!!(cache, op, entries)
end
@inline function MutatingFunctions.apply_fixed!!(cache::Matrix{T},
        op::ReactiveKernels._RowReduceStep{typeof(sum)},
        entries::ReactiveKernels._RowSumEntries) where {T}
    b = entries.bc
    size(cache) == (length(first(axes(b))), 1) && ReactiveKernels._sweep_eltype(b) === T &&
        !ReactiveKernels._into_aliases(cache, b.args) || return op(entries)
    ReactiveKernels._sum_columns!(cache, b)
end

# The first stage of `logsumexp(A; dims)`, one pass to pairs
# (`ReactiveKernels._LogSumExpPass`), refilled in an owned array of the same
# shape and pair type; anything else reseeds through the twin.
@inline function MutatingFunctions.apply!!(
        cache::Array{Tuple{FT,FT}}, op::ReactiveKernels._LogSumExpPass,
        A::StridedArray{T}) where {FT,T<:Number}
    FT === float(T) || return op(A)
    axes(cache) == _rk_reduced_axes(axes(A), getfield(op, :dims)) ||
        return op(A)
    ReactiveKernels._logsumexp_pass!(cache, A)
    cache
end

# The axes a reduction over a constant `dims` leaves, as Base's
# `reduced_indices` gives them, computed axis by axis for the array's rank.
# Base splats a slice of the axes tuple whose length depends on `dims`; with
# `dims` a field of the step rather than a literal, that boxes on every call
# (80 B for `sum(A; dims = 2)` of a matrix on Julia 1.10). An axis below one
# keeps Base's error.
@inline function _rk_reduced_axes(ax::NTuple{N,Any}, dims) where {N}
    _rk_dims_valid(dims) || return Base.reduced_indices(ax, dims)
    ntuple(i -> _rk_reduces(i, dims) ? Base.reduced_index(ax[i]) : ax[i], Val(N))
end
@inline _rk_reduced_axes(ax::Tuple, ::Colon) = map(Base.reduced_index, ax)
@inline _rk_dims_valid(d::Integer) = d >= 1
@inline _rk_dims_valid(d::Tuple) = all(x -> x >= 1, d)
@inline _rk_reduces(i, d::Integer) = i == d
@inline _rk_reduces(i, d::Tuple) = i in d

@inline _rk_rowreduce_inplace!(::typeof(sum), g, r, A) = Base.sum!(g, r, A)
@inline _rk_rowreduce_inplace!(::typeof(prod), g, r, A) = Base.prod!(g, r, A)
@inline _rk_rowreduce_inplace!(::typeof(minimum), g, r, A) = Base.minimum!(g, r, A)
@inline _rk_rowreduce_inplace!(::typeof(maximum), g, r, A) = Base.maximum!(g, r, A)

# Running sum or product of a float matrix along a preparation-constant axis
# (`cumsum(A; dims)`, `cumprod(A; dims)`) into the step's own buffer, through
# the loop the step's twin runs into a fresh matrix (`ReactiveKernels.
# _rk_accumulate!`), which computes what Base's `accumulate!` does. Another
# shape, element type or axis, or a cache that may share memory with `A`,
# reseeds through the twin.
@inline function MutatingFunctions.apply!!(
        cache::Matrix{T}, op::ReactiveKernels._AccumulateStep{F,D},
        A::Matrix{T}) where {T<:Base.IEEEFloat,F,D}
    (D == 1 || D == 2) && size(cache) == size(A) && !ReactiveKernels._shares_storage(cache, A) ||
        return op(A)
    ReactiveKernels._rk_accumulate!(
        ReactiveKernels._rk_accumulate_op(getfield(op, :f)), cache, A, D)
end

# The same scan over an operand it reads lazily: an index gather, or a
# broadcast (`ReactiveKernels._decompose_scan_operand`), evaluated entry by
# entry inside the scan's loop. The broadcast is prepared as Base's broadcast
# loop prepares it (`Broadcast.preprocess`, which extrudes each operand to the
# destination's axes) without the copy Base makes of an operand that may share
# memory with the destination: an operand that may share memory with the
# cache reseeds through the twin instead, as for a matrix operand above. Any
# other shape or element type reseeds through the twin too.
@inline function MutatingFunctions.apply!!(
        cache::Matrix{T}, op::ReactiveKernels._AccumulateStep{F,D},
        A::ReactiveKernels._IndexGather{T,2}) where {T<:Base.IEEEFloat,F,D}
    (D == 1 || D == 2) && axes(cache) == axes(A) && !ReactiveKernels._shares_storage(cache, A) ||
        return op(A)
    ReactiveKernels._rk_accumulate!(
        ReactiveKernels._rk_accumulate_op(getfield(op, :f)), cache, A, D)
end
@inline function MutatingFunctions.apply!!(
        cache::Matrix{T}, op::ReactiveKernels._AccumulateStep{F,D},
        bc::Base.Broadcast.Broadcasted) where {T<:Base.IEEEFloat,F,D}
    A = Base.Broadcast.instantiate(bc)
    (D == 1 || D == 2) && axes(cache) == axes(A) &&
        Base.Broadcast.combine_eltypes(A.f, A.args) === T &&
        !_lazy_mightalias(cache, A.args) || return op(bc)
    ReactiveKernels._rk_accumulate!(
        ReactiveKernels._rk_accumulate_op(getfield(op, :f)), cache,
        Base.Broadcast.preprocess(nothing, A), D)
end

# The last value of a row-sweep chain (`ReactiveKernels._nonalloc_sweeps!`),
# filled into the step's own buffer by one row sweep. Another shape or element
# type, or an operand that may share memory with the cache, reseeds through
# the twin.
@inline function MutatingFunctions.apply!!(
        cache::Matrix{T}, op::ReactiveKernels._SweepStep, x) where {T}
    axes(cache) == axes(x) && ReactiveKernels._sweep_eltype(x) === T &&
        !_lazy_mightalias(cache, x) || return op(x)
    ReactiveKernels._sweep!(cache, x)
end

# Whether an array a broadcast reads, at any depth, may share memory with `dest`.
# A sweep value shares what its operands share (`Base.dataids`).
@inline _lazy_mightalias(dest, args::Tuple) =
    !isempty(args) && (_lazy_mightalias(dest, first(args)) ||
                       _lazy_mightalias(dest, Base.tail(args)))
@inline _lazy_mightalias(dest, x::Base.Broadcast.Broadcasted) = _lazy_mightalias(dest, x.args)
@inline _lazy_mightalias(dest, x::AbstractArray) = ReactiveKernels._shares_storage(dest, x)
@inline _lazy_mightalias(dest, x) = false

# --- cache ownership ---------------------------------------------------------
# A step keeps a cache slot only when a destination-passing method fills owned
# storage (`ReactiveKernels._nonalloc_destination`). Besides the core's own
# fresh-storage steps, that is a registered `apply!!` method selected for the
# step's concrete cache and argument types: its first result is the operation's
# own fresh result, and later calls fill it in place. MutatingFunctions' generic
# fallback is not one: it allocates the result and copies it into whatever the
# slot holds, which may be caller data.
const _GENERIC_APPLY = which(MutatingFunctions.apply!!, Tuple{Any,Any,Vararg{Any}})

function ReactiveKernels._nonalloc_destination(::typeof(cache_apply!), op,
                                               T, argtypes)
    ReactiveKernels._nonalloc_fresh_step(op) && return true
    argtypes === nothing && return false
    T isa Type && isconcretetype(T) &&
        all(t -> t isa Type && isconcretetype(t), argtypes) || return false
    _gives_one_result(op, argtypes) && return false
    # `2.0 * Symmetric(A, :L)`: the product cannot be written into such a matrix entry by
    # entry, which refuses a store beside its diagonal.
    op === (*) && T <: Union{LinearAlgebra.Symmetric,LinearAlgebra.Hermitian} && return false
    method = try
        which(MutatingFunctions.apply!!, Tuple{T,typeof(op),argtypes...})
    catch
        return false
    end
    method !== _GENERIC_APPLY
end

# Over numbers and `Ref`s alone, `broadcast` and `map` give what their function
# returns, which may be one of the arguments.
_gives_one_result(op, argtypes) = false
_gives_one_result(::typeof(map), argtypes) = all(T -> T <: Number, argtypes[2:end])
_gives_one_result(::typeof(broadcast), argtypes) = all(argtypes[2:end]) do T
    B = Base.promote_op(Base.Broadcast.broadcastable, T)
    !isconcretetype(B) || Base.Broadcast.BroadcastStyle(B) isa Base.Broadcast.AbstractArrayStyle{0}
end

# A solve's operands can be of types whose solution is no plain array.
ReactiveKernels._nonalloc_destination(::typeof(cache_apply!), op::ReactiveKernels._SolveStep,
                                      T, argtypes) =
    T isa Type && isconcretetype(T) && T <: VecOrMat

# The reactive layer seeds a slot with its recipe's first result in the same
# way, so it reuses a slot in place under the same rule, typed by the recipe's
# declared port types.
ReactiveKernels._reactive_inplace_destination(::typeof(reactive_cache_apply),
                                              recipe::ReactiveKernels.Recipe) =
    ReactiveKernels._nonalloc_destination(cache_apply!, recipe.op,
        ReactiveKernels.valtype(only(recipe.outputs)),
        map(ReactiveKernels.valtype, Tuple(recipe.inputs)))

# --- public entry points ----------------------------------------------------

function ReactiveKernels.prepare_reactive_nonallocating(graph::ReactiveKernels.Graph;
        have = (), want = (),
        is_mutating = ReactiveKernels._default_is_mutating,
        simplify = nothing)
    ReactiveKernels._prepare_reactive(graph;
        have = have, want = want,
        cache_apply = reactive_cache_apply, is_mutating = is_mutating,
        simplify = simplify)
end

function ReactiveKernels.prepare_reactive_nonallocating(spec::ReactiveKernels.KernelSpec;
        is_mutating = ReactiveKernels._default_is_mutating, kwargs...)
    ReactiveKernels._prepare_reactive(spec;
        cache_apply = reactive_cache_apply, is_mutating = is_mutating, kwargs...)
end

function ReactiveKernels.prepare_nonallocating(p::ReactiveKernels.Plan,
                                               exemplars...;
                                               passes = (), bound = (),
                                               simplify = nothing,
                                               bound_statistics = nothing,
                                               type_stability = nothing,
                                               type_stability_level = nothing,
                                               unbound_names = nothing)
    # One closure type for every list of exemplars, whose own types it would
    # otherwise carry.
    values = Ref{Any}(exemplars)
    ReactiveKernels._with_unbound_names(unbound_names) do
    ReactiveKernels._with_settings(simplify, bound_statistics) do
    ReactiveKernels._with_type_stability(type_stability, type_stability_level) do
        # As ordinary `prepare`: cell-only producers compose before the bound split.
        fused = bound === () ? p :
            ReactiveKernels._fuse_authored_plate_chains(p; cells_only = true)
        applied = ReactiveKernels._partial_apply(fused, bound)
        have_types = ReactiveKernels._nonalloc_exemplar_types(applied, values[])
        kernel = ReactiveKernels._prepare_nonallocating(applied, cache_apply!; have_types,
            exact_signature = have_types !== nothing, passes)
        ReactiveKernels._check_nonallocating(kernel, have_types)
        kernel
    end
    end
    end
end

function ReactiveKernels.prepare_nonallocating(g::ReactiveKernels.Graph,
                                                exemplars...;
                                                have = (), want = (), passes = (),
                                                bound = (), simplify = nothing,
                                                bound_statistics = nothing,
                                                type_stability = nothing,
                                                type_stability_level = nothing,
                                                unbound_names = nothing)
    p = ReactiveKernels.plan(g; have = have, want = want)
    ReactiveKernels.prepare_nonallocating(p, exemplars...; passes = passes,
                                          bound = bound, simplify = simplify,
                                          bound_statistics = bound_statistics,
                                          type_stability, type_stability_level,
                                          unbound_names)
end

# The natural consumer call after benchmarking an ordinary prepared kernel:
# reuse its already-selected plan.
# A kernel a bound template produced shares the non-allocating program of the
# template's other bindings (`_prepare_nonallocating_rebinding`).
function ReactiveKernels.prepare_nonallocating(@nospecialize(k::ReactiveKernels.PreparedKernel),
                                                exemplars...; passes = (),
                                                simplify = nothing,
                                                type_stability = nothing,
                                                type_stability_level = nothing,
                                                unbound_names = nothing)
    # One closure type for every kernel and list of exemplars.
    prepared, values = Ref{Any}(k), Ref{Any}(exemplars)
    ReactiveKernels._with_unbound_names(unbound_names) do
    ReactiveKernels._with_settings(simplify, nothing) do
    ReactiveKernels._with_type_stability(type_stability, type_stability_level) do
        p = getfield(prepared[], :plan)::ReactiveKernels.Plan
        have_types = ReactiveKernels._nonalloc_exemplar_types(p, values[])
        # Every binding of a bound template is checked: they share the program,
        # and each is a preparation the settings in force apply to.
        kernel = ReactiveKernels._prepare_nonallocating_rebinding(prepared[], p, cache_apply!;
            have_types, exact_signature = have_types !== nothing, passes)
        ReactiveKernels._check_nonallocating(kernel, have_types)
        kernel
    end
    end
    end
end

# The non-allocating kernel a selecting preparation takes in place of its
# ordinary one (`prepare`'s internal `_nonallocating`), as the method above
# prepares it from that ordinary kernel: from the same plan, shared with the
# other bindings of its bound template through `vectorizations`.
function ReactiveKernels._bound_prepare_nonallocating(vectorizations,
                                                      p::ReactiveKernels.Plan,
                                                      exemplars::Tuple; passes = ())
    have_types = ReactiveKernels._nonalloc_exemplar_types(p, exemplars)
    kernel = ReactiveKernels._prepare_nonallocating_shared(vectorizations, p, cache_apply!;
        have_types, exact_signature = have_types !== nothing, passes)
    ReactiveKernels._check_nonallocating(kernel, have_types)
    kernel
end

# `prepare_nonallocating` needs this extension, so its code, and the code that
# builds the program a derivative differentiates, are cached here
# (precompile.jl). The backend's own preparation is not run.
@setup_workload begin
    coefficients, effects, scale = [0.1, 0.2], [0.3, -0.1], 1.5
    @compile_workload begin
        spec = ReactiveKernels._kernel_eval_definition(
            @__MODULE__, ReactiveKernels._PRECOMPILE_REGRESSION)
        bound = Base.invokelatest(prepare, spec;
                                  bound = ReactiveKernels._precompile_regression_data())
        kernel = Base.invokelatest(prepare_nonallocating, bound, coefficients, effects, scale)
        Base.invokelatest(kernel, coefficients, effects, scale)
        with_plate_reverse(true) do
            ReactiveKernels._pr_prepared_call(nothing, true, kernel.ast, true) do
                ReactiveKernels._ad_call(kernel, (coefficients, effects, scale),
                                         (:coefficients, :effects))
            end
        end
    end
end

end # module ReactiveKernelsMutatingFunctionsExt
