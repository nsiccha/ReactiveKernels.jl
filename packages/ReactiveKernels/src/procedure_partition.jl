# `plate_partition` in the device form: one loop over the rows of a label, each
# pass one cell of the plate. A value that the cells read only at their rows is
# computed where a pass reads it, so a pass needs no storage. The rows are found
# in the table sorted by key (`_PartitionOrder`), which is made once, with the
# kernel's data.

# What a pass reads, as a tree over the values that all passes share:
# a shared value, a value computed at a row, and a block of an array.
struct _Given{K} end
struct _MadeAtRow{F,A<:Tuple,L} # `L[j]`: operand `j` is read at the row
    f::F
    operands::A
end
_MadeAtRow(f::F, operands::A, leaves) where {F,A<:Tuple} = _MadeAtRow{F,A,Tuple(leaves)}(f, operands)
struct _BlockOf{X,A,B}
    array::X
    first::A
    last::B
end

# The same with the shared values in it: a vector whose entry is computed where
# it is read. `at` reports what is wrong: `nothing` throws, an arena takes it
# as the status of its slot.
struct _RowsAt{F,A<:Tuple,L,R} <: AbstractVector{Any}
    f::F
    operands::A
    n::Int
    at::R
end
struct _BlockAt{T,X<:AbstractArray{T},R} <: AbstractVector{T}
    array::X
    before::Int
    n::Int
    at::R
end
Base.size(r::Union{_RowsAt,_BlockAt}) = (r.n,)
@inline _rows_at(at, f::F, operands::A, ::Val{L}) where {F,A,L} =
    _RowsAt{F,A,L,typeof(at)}(f, operands, _row_count(at, operands, Val(L)), at)
@inline function _block_at(at, array, first, last)
    n = max(0, last - first + 1)
    n == 0 || (first >= 1 && last <= length(array)) || _outside(at, array, first:last)
    _BlockAt(array, first - 1, n, at)
end
# Written out from the type of the tree: Julia would not infer the types of a
# function that calls itself for each operand.
_placed_code(::Type{_Given{K}}, node) where {K} = :(shared[$K])
_placed_code(::Type{Int}, node) = node
_placed_code(::Type{_MadeAtRow{F,A,L}}, node) where {F,A,L} = Expr(:call, :_rows_at, :at, :($node.f),
    Expr(:tuple, (_placed_code(fieldtype(A, j), :($node.operands[$j])) for j in 1:fieldcount(A))...), Val(L))
_placed_code(::Type{_BlockOf{X,A,B}}, node) where {X,A,B} = Expr(:call, :_block_at, :at,
    _placed_code(X, :($node.array)), _placed_code(A, :($node.first)), _placed_code(B, :($node.last)))
@generated _placed(at, tree, shared) = Expr(:block, Expr(:meta, :inline), _placed_code(tree, :tree))
# The axes of what is read at the row. A key counts the cells of one axis.
_axes_at_row(::Type{<:_RowsAt{F,A,L}}) where {F,A,L} = maximum(Int[_axes_at_row(fieldtype(A, j)) for j in eachindex(L) if L[j]]; init = 0)
_axes_at_row(::Type{<:AbstractArray{T,N}}) where {T,N} = N
_axes_at_row(::Type) = 0
@generated _axes_of(rows) = _axes_at_row(rows)
# The one length of the operands read at the row, where one entry repeats. A plate
# over a matrix has none: `_partition_loop` refuses it for its axes.
@generated function _row_count(at, operands, ::Val{L}) where {L}
    any(j -> L[j] && _axes_at_row(fieldtype(operands, j)) > 1, eachindex(L)) && return 0
    steps = [:(n = _common_count(at, n, operands[$j])) for j in eachindex(L) if L[j]]
    Expr(:block, Expr(:meta, :inline), :(n = 1), steps..., :n)
end
@inline _common_count(at, n, x) = n
@inline function _common_count(at, n, x::AbstractArray)
    m = length(x)
    n == 1 || m == 1 || n == m || _uneven(at, n, m)
    n == 1 ? m : n
end
# One entry, written out for the same reason: the operands read at the row are
# computed in place, and the others go to the function whole.
function _entry_code(::Type{<:_RowsAt{F,A,L}}, node, i) where {F,A,L}
    rows, entries = Expr(:block), Any[]
    for j in 1:fieldcount(A)
        operand, T = :($node.operands[$j]), fieldtype(A, j)
        if L[j] && T <: AbstractArray
            k = Symbol(i, :_, j)
            push!(rows.args, :($k = length($operand) == 1 ? 1 : $i))
            operand = _entry_code(T, operand, k)
        end
        push!(entries, operand)
    end
    # No wrapper around the call: it would take more arguments at an inner call
    # than at an outer one, where Julia stops inferring a recursion.
    push!(rows.args, F <: _DeviceKernel ? :(@inline ProceduresDevice.called(at, $node.f, $(entries...))) :
                     :(@inline $node.f($(entries...))))
    rows
end
function _entry_code(::Type{<:_BlockAt{T,X}}, node, i) where {T,X}
    k = Symbol(i, :_)
    Expr(:block, :($k = $node.before + $i), _entry_code(X, :($node.array), k))
end
_entry_code(::Type{<:AbstractArray}, node, i) = :($node[$i])
@generated function Base.getindex(r::_RowsAt, i::Int)
    quote
        $(Expr(:meta, :inline))
        at = r.at
        1 <= i <= r.n || _outside(at, r, i)
        $(_entry_code(r, :r, :i))
    end
end
@inline function Base.getindex(b::_BlockAt, i::Int)
    1 <= i <= b.n || _outside(b.at, b, i)
    b.array[b.before + i]
end
_outside(::Nothing, x, i) = throw(BoundsError(x, i))
_uneven(::Nothing, n, m) = throw(DimensionMismatch("arrays could not be broadcast to a common size: $n and $m"))

# The cells of a plate summed over the rows of `label`. `T` is the type the
# plate's body declares for its value, or `Any`: then the cells say it.
struct _PartitionLoop{T,R}
    rows::R
    single::Bool
    key::Symbol
end
_PartitionLoop{T}(rows::R, single, key) where {T,R} = _PartitionLoop{T,R}(rows, single, key)
# What a slot needs of it. The loop's own rows hold plans, which no device takes.
struct _SlotLoop{T}
    single::Bool
end
_readable_callee(::_PartitionLoop) = :partition_sum
_opname(::_PartitionLoop) = "partition_sum"
@inline _sum_type(::Type{T}, plate) where {T} = T
@inline function _sum_type(::Type{Any}, plate)
    cell = Base.promote_op(getindex, typeof(plate), Int)
    Base.promote_op(+, cell, cell)
end
@inline function _partition_loop(at, op::Union{_PartitionLoop{D},_SlotLoop{D}}, rows, (order, keys), label, cells, shared) where {D}
    plate = _placed(at, rows, shared)
    T = _sum_type(D, plate)
    T === Union{} && _no_cell_ends(at)
    _axes_of(plate) == 1 || (_not_a_vector(at, _axes_of(plate)); return zero(T))
    plate.n == cells || (_wrong_key(at, op, cells, plate.n); return zero(T))
    first, last = searchsortedfirst(keys, label), searchsortedlast(keys, label)
    op.single && first != last && (_not_once(at, op, label, last - first + 1); return zero(T))
    total = zero(T)
    for k in first:last
        total += plate[order[k]]
    end
    total
end
(op::_PartitionLoop)(table, label, cells, shared::Vararg{Any,N}) where {N} = _partition_loop(nothing, op, op.rows, table, label, cells, shared)
_wrong_key(::Nothing, op, cells, n) = _partition_cells_error(cells, n, op.key)
_not_once(::Nothing, op, label, n) = _partition_lane_error(op.key, label, n)
_not_a_vector(::Nothing, n) = _partition_domain_error(n)

# No cell gives a value. In a slot that can come from its array, as where the cell asks for
# the type of one; the cells then run on Julia's own arrays.
_no_cell_ends(at) = nothing
@noinline _no_cell_ends(::ProceduresDevice.Arena) = ProceduresDevice._needs_julias("no cell of a plate gives a value for an array in an item's storage")

# The label, where some table holds it.
struct _PartitionKnownLabel end
# One table after another in the code: a loop over the tuple would put it on the heap.
@inline _label_known(label, ::Tuple{}) = false
@inline _label_known(label, tables::Tuple) = _in_table(first(tables)[2], label) || _label_known(label, Base.tail(tables))
@inline _in_table(keys, label) = searchsortedfirst(keys, label) <= searchsortedlast(keys, label)
(::_PartitionKnownLabel)(label, tables::Vararg{Any,N}) where {N} = _PartitionLabel()(label, tables...)
_readable_callee(::_PartitionKnownLabel) = :partition_label
_opname(::_PartitionKnownLabel) = "partition_label"

_loop_refusal(parts...) = throw(Procedures.ProcedureError(string("plate_partition in the device form: ", parts...)))

# `p` with every partition as such a loop. A value the cells read only at their
# rows is computed in the pass that reads it, any other value once before it.
function _partition_loops(p::Plan)
    any(r -> r.op isa _AuthoredPlateCellOp && r.op.rows, p.recipes) || return p
    q, cells = _lowering_cell_rewrites(p, Tuple(Any[valtype(v) for v in p.have]); folds = false, pushdowns = true, outline = true)
    g = Graph(copy(q.graph.values), copy(q.graph.recipes), copy(q.graph.producers), copy(q.graph.aliases),
              q.graph.version, nothing, copy(q.graph.checks))
    cid(v) = canon_id(g, v.id)
    producer = Dict(id => r for (id, r) in q.producer)
    recipes = map(q.recipes) do r
        op = r.op
        op isa _PartitionTable && return _with_op(r, r.inputs, _PartitionOrder())
        op isa _PartitionLabel && return _with_op(r, r.inputs, _PartitionKnownLabel())
        op isa _AuthoredPlateCellOp && op.rows || return r
        op.plan === nothing || _loop_refusal("leave `plan` out; the rows of each label are found once, with the data")
        lanes = producer[cid(first(r.inputs))]
        lanes.op isa Union{_PartitionLanes,_PartitionLane} || _loop_refusal("the label must be an argument of the kernel")
        shared = Value[]
        # A value computed at rows is made where a pass reads it; any other is
        # computed once, before the loop.
        # Of a matrix, a pass knows the entries by their number alone: one read
        # by its row and its column (`:gather`) is also computed before.
        function node(v, role = :leaf)
            made = get(producer, cid(v), nothing)
            if made === nothing || !(made.id in cells.recipes) || role === :gather
                at = findfirst(w -> cid(w) == cid(v), shared)
                at === nothing && (push!(shared, g.values[cid(v)]); at = length(shared))
                return _Given{at}()
            end
            form = cells.forms[made.id]
            if form.kind === :range_view && length(form.literal) == 2
                first, last = map(b -> b isa Int ? b : node(made.inputs[b.input]), Tuple(form.literal))
                return _BlockOf(node(made.inputs[only(form.leaves)]), first, last)
            end
            _pointwise_cell_form(form) || _loop_refusal("no loop for `", only(made.outputs).name,
                "`, a value of the form ", form.kind)
            held = _held_operands(form) do j
                T = valtype(made.inputs[j])
                T <: AbstractArray ? eltype(T) : T
            end
            row = _row_recipe(made, form, held; one = GlobalRef(@__MODULE__, :_cell_scalar_element))
            _MadeAtRow(_row_callable(row.op), map(node, Tuple(made.inputs), Tuple(form.roles)), [j in form.leaves for j in eachindex(made.inputs)])
        end
        atomic, inputs = typeof(op.plate).parameters[2], Base.tail(Tuple(r.inputs))
        rows = _MadeAtRow(op.plate.kernel, map(node, inputs), [!(j in atomic) for j in eachindex(inputs)])
        T = valtype(only(op.plate.kernel.plan.want))
        isconcretetype(T) && T <: Number || (T = Any)
        _with_op(r, (lanes.inputs..., shared...), _PartitionLoop{T}(rows, lanes.op isa _PartitionLane, lanes.op.key))
    end
    # What only the passes read is not computed before them.
    needed, kept = Set(cid(v) for v in q.want), Recipe[]
    for r in Iterators.reverse(recipes)
        any(o -> cid(o) in needed, r.outputs) || r.effectful || continue
        union!(needed, Any[cid(v) for v in r.inputs])
        pushfirst!(kept, r)
    end
    Plan(g, q.have, q.want, kept, Dict{ValueId,Recipe}(cid(o) => r for r in kept for o in r.outputs), q.cost, Recipe[], q.checks)
end
_row_callable(op::_AuthoredPlateOp) = op.kernel
_row_callable(op::_KernelSourceOp) = op.f
_row_callable(op) = op
_with_op(r::Recipe, inputs, op) = Recipe(r.id, Tuple(inputs), r.outputs, op, r.cost, nothing, r.effectful, r.source)

# A prepared kernel for the device. One that finds the entries it reads with an index
# program calling captured functions (`_cell_captured_rewrites`) is prepared without: that
# program lists as many positions as the cell reads, so the storage of one slot, measured
# with one cell, need not suffice for another.
function _device_prepared(k::PreparedKernel)
    _cell_runs_captured(k) || return k
    S = _exact_signature(k)
    types = S === Nothing ? nothing : Tuple(S.parameters)
    _with_simplify(k.simplify) do
        task_local_storage(() -> _prepare_plan(k.plan; _exemplar_types = types), _CELL_CAPTURED_PROGRAMS, false)
    end
end
# A callee's: its own, or that of its loops.
function _device_prepared(c::KernelCallee)
    any(r -> r.op isa _PartitionTable, getfield(getfield(c, :spec), :graph).recipes) || return _device_prepared(c.prepared)
    p = plan(c.spec)
    loops = _partition_loops(p)
    loops === p && return _device_prepared(c.prepared)
    kernel = prepare(loops; bound = _kernel_bound_pairs(c.spec, c.bound))
    any(f -> f isa _PartitionOrder, kernel.callables) && _loop_refusal(
        "the key is an argument of the kernel `", c.name, "`; bind it with the data (`bound`), so that its rows are sorted once")
    kernel
end

# Inside a slot: every operation in the arena, and a failure as its status.
_arena_rows(n) = n
_arena_rows(m::_MadeAtRow{F,A,L}) where {F,A,L} = _MadeAtRow(_arena_row_callable(m.f), map(_arena_rows, m.operands), L)
_arena_rows(b::_BlockOf) = _BlockOf(_arena_rows(b.array), b.first, b.last)
_arena_row_callable(f) = f
_arena_row_callable(f::PreparedKernel) = _DeviceKernel(f)
# What the code of its cells asks and has no answer for.
_note_rows!(known, n) = nothing
_note_rows!(known, b::_BlockOf) = _note_rows!(known, b.array)
function _note_rows!(known, m::_MadeAtRow)
    if m.f isa PreparedKernel
        own = IdDict{Any,Any}(:asked => get(known, :asked, false))
        _DeviceKernel(m.f, own)
        _leave!(known, _found_at(_calls_unread, m.f) === nothing ? _left(own) : something(_compares(m.f), Some(_left(own))))
    end
    foreach(operand -> _note_rows!(known, operand), m.operands)
end
_found_at(asks, f::_PartitionLoop, n = nothing) = _found_in_rows(asks, f.rows)
_found_in_rows(asks, n) = nothing
_found_in_rows(asks, b::_BlockOf) = _found_in_rows(asks, b.array)
_found_in_rows(asks, m::_MadeAtRow) = something(_found_at(asks, m.f), Some(_first_found(operand -> _found_in_rows(asks, operand), m.operands)))
@inline _outside(arena::ProceduresDevice.Arena, x, i) = ProceduresDevice.fail!(arena, ProceduresDevice.OUT_OF_RANGE)
@inline _uneven(arena::ProceduresDevice.Arena, n, m) = ProceduresDevice.fail!(arena, ProceduresDevice.WRONG_SHAPE)
@inline _not_a_vector(arena::ProceduresDevice.Arena, n) = ProceduresDevice.fail!(arena, ProceduresDevice.WRONG_SHAPE)
@inline _wrong_key(arena::ProceduresDevice.Arena, op, cells, n) = ProceduresDevice.fail!(arena, ProceduresDevice.WRONG_SHAPE)
@inline _not_once(arena::ProceduresDevice.Arena, op, label, n) = ProceduresDevice.fail!(arena, ProceduresDevice.OUT_OF_RANGE)
struct _LoopInArena{O,R}
    op::O
    rows::R
end
function _arena_callable(f::_PartitionLoop{T}, recipe, known) where {T}
    _note_rows!(known, f.rows)
    _LoopInArena(_SlotLoop{T}(f.single), _arena_rows(f.rows))
end
struct _LabelInArena end
_arena_callable(::_PartitionKnownLabel, recipe, known) = _LabelInArena()
@inline _with_arena(arena, f::Union{_LoopInArena,_LabelInArena}) = _BoundToArena(f, arena)
@inline (b::_BoundToArena{<:_LoopInArena})(arguments::Vararg{Any,N}) where {N} = @inline b.f(b.arena, arguments...)
# The kernels of its cells, for what they call and for their data.
ProceduresDevice.within(f::_LoopInArena) = (f.rows,)
ProceduresDevice.within(m::_MadeAtRow) = (m.f, m.operands)
ProceduresDevice.within(b::_BlockOf) = (b.array,)
_with_moved(move, f::_LoopInArena) = _LoopInArena(f.op, _moved_rows(move, f.rows))
_moved_rows(move, n) = n
_moved_rows(move, m::_MadeAtRow{F,A,L}) where {F,A,L} = _MadeAtRow(_with_moved(move, m.f), map(x -> _moved_rows(move, x), m.operands), L)
_moved_rows(move, b::_BlockOf) = _BlockOf(_moved_rows(move, b.array), b.first, b.last)
@inline (f::_LoopInArena)(arena, table, label, cells, shared::Vararg{Any,N}) where {N} = @inline _partition_loop(arena, f.op, f.rows, table, label, cells, shared)
@inline function (::_LabelInArena)(arena, label, tables::Vararg{Any,N}) where {N}
    _label_known(label, tables) || ProceduresDevice.fail!(arena, ProceduresDevice.OUT_OF_RANGE)
    label
end
