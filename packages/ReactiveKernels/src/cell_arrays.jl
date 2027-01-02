# Native composition of nonescaping array expressions across nested plate
# boundaries. The graph and operation table retain the authored values; only
# their native representation changes, after nested regions have been spliced.
abstract type _CellArray{T,N} <: AbstractArray{T,N} end

# Rectangular row values, including an empty collection whose width the
# caller knows. Both dimensions are runtime values; selecting rows of this
# assembly selects the corresponding producer cells before assembling them.
@_record_source function _stack_rows(rows, width, nrows)
    length(rows) == nrows || throw(DimensionMismatch("row count differs from the declared axis"))
    out = Matrix{eltype(eltype(rows))}(undef, nrows, width)
    for i in eachindex(rows)
        row = rows[i]
        length(row) == width || throw(DimensionMismatch("row width differs from the declared axis"))
        for j in 1:width
            out[i, j] = row[j]
        end
    end
    out
end

_stack_rows_at(selected, rows, width, nrows) = _stack_rows(rows, width, length(rows))
_cell_row_method(::typeof(_stack_rows)) =
    (; at = _stack_rows_at, rows = (1,), dims = (3, 2))

# Index types can remain unknown until specialization. Scalar readers below
# select their entries directly. A nonscalar reader (an integer vector, a
# range, a colon or a mask) selects its entries the same way, into a fresh
# array of Julia's result shape, so a group cell's `x[rows[g]]` computes those
# rows only instead of the whole recipe at every read. Like the scalar reads,
# the selection stays inlined, keeping the recipe visible to scalar
# replacement (below).
#
# Leave mixed Cartesian indices to Base. Its _mapreducedim! reads vectors as
# A[i, CartesianIndex()]. A catch-all here makes Julia 1.12 invalidate those
# reductions and their callers, including the lowering, on image load.
@inline function Base.getindex(a::_CellArray, I::Vararg{Union{Integer,AbstractArray,Colon}})
    J = to_indices(a, I)
    @boundscheck checkbounds(a, J...)
    _cell_array_select(a, J)
end
Base.getindex(a::_CellArray) = getindex(_cell_array_materialize(a))
@inline _cell_array_select(a::_CellArray, J::Tuple{Integer,Vararg{Integer}}) =
    @inbounds a[Base._to_subscript_indices(a, map(Int, J)...)...]
@inline function _cell_array_select(a::_CellArray{T}, J::Tuple) where {T}
    selected = similar(Array{T}, Base.index_shape(J...))
    @inbounds for (k, index) in zip(eachindex(selected), Iterators.product(J...))
        selected[k] = a[index...]
    end
    selected
end
# A plate's loop reads a composed value here. It keeps the caller's `@inbounds`:
# a loop that can throw is no vector code.
Base.@propagate_inbounds Base.getindex(a::_CellArray, I::CartesianIndex) =
    getindex(a, Tuple(I)...)
@inline _cell_array_materialize(a) = a
# Base's `map` over a tuple of 32 or more operands goes through a heap vector
# and loses the tuple's concrete type; the structural map keeps it.
@inline function _cell_array_materialize(bc::Base.Broadcast.Broadcasted)
    operands = _cell_array_plain_operands(bc.args) ?
        _native_broadcast_map(_cell_array_stored_operand, bc.args) :
        _native_broadcast_map(_cell_array_materialize, bc.args)
    Base.Broadcast.Broadcasted(bc.style, bc.f, operands, bc.axes)
end
# An operand of a broadcast that is about to be stored. Storing reads each
# entry of the operand once, so a shallow composed broadcast joins it as its own
# broadcast (`_cell_array_fused`) instead of being stored first: `f.(eta)` over
# a composed `eta = a .+ r .+ s` computes each `eta` entry where it reads it,
# for any `f` (a function that can throw raises at the same entry either way,
# since a composed operand is total). Only among plain operands
# (`_cell_array_plain_operands`): a custom array's indexing may have effects a
# composed operand's reads must precede, so beside one every operand is stored
# first, in the authored order.
@inline _cell_array_stored_operand(a) = _cell_array_materialize(a)

# A nonescaping fill snapshots one primitive scalar, with the same runtime
# dimensions as its dense array. Scalar readers expose that shared value to
# native optimization instead of loading it from a freshly filled buffer.
struct _CellFill{T,N} <: _CellArray{T,N}
    value::T
    dimensions::NTuple{N,Int}
end
Base.size(a::_CellFill) = a.dimensions
@inline _cell_array_materialize(a::_CellFill) = fill(a.value, a.dimensions)
@inline function Base.getindex(a::_CellFill, i::Int, I::Int...)
    @boundscheck checkbounds(a, i, I...)
    a.value
end
@inline function Base.getindex(a::_CellFill)
    @boundscheck checkbounds(a)
    a.value
end
@inline _cell_array_fill(value, dims...) = fill(value, dims...)
@inline _cell_array_checked_fill(value, dims) =
    _CellFill(value, size(fill(value, dims)))
@inline function _cell_array_fill(value::T, dims::Vararg{Int,N}) where {T<:Union{Float32,Float64},N}
    # Invalid or overflowing dimensions keep Base's allocation path and its
    # original exception. The conservative byte limit also leaves huge empty
    # layouts to Base, without depending on version-specific Array internals.
    # If Base accepts the shape, keep the same recipe type as the common path:
    # a union of recipes and stored arrays loses inference when fills meet.
    limit = div(typemax(Int), sizeof(T))
    count = 1
    for dim in dims
        0 <= dim <= limit || return _cell_array_checked_fill(value, dims)
        if dim == 0
            count = 0
        else
            count <= div(limit, dim) || return _cell_array_checked_fill(value, dims)
            count *= dim
        end
    end
    _CellFill(value, dims)
end

struct _CellHcat{T,A} <: _CellArray{T,2}
    arguments::A
    rows::Int
    columns::Int
end
Base.size(a::_CellHcat) = (a.rows, a.columns)
@inline _cell_array_materialize(a::_CellHcat) =
    _native_hcat(map(_cell_array_materialize, a.arguments)...)
# The entry is read where the column is found, without a call for each entry.
# LLVM can then join the reads of two arrays into one. Where the column is chosen
# at run time and one of the arrays is constant, released Enzyme can refuse that
# with an `EnzymeRuntimeActivityError` (`benchmark/enzyme_chosen_array_load.jl`).
@inline _cell_hcat_entry(args::Tuple, i, j) =
    j <= size(first(args), 2) ? first(args)[i, j] :
    _cell_hcat_entry(Base.tail(args), i, j - size(first(args), 2))
@inline _cell_hcat_entry(::Tuple{}, i, j) = throw(BoundsError())
@inline function Base.getindex(a::_CellHcat{T}, i::Int, j::Int) where {T}
    @boundscheck checkbounds(a, i, j)
    convert(T, _cell_hcat_entry(a.arguments, i, j))
end
@inline function Base.getindex(a::_CellHcat, i::Int)
    @boundscheck checkbounds(a, i)
    a[mod1(i, a.rows), div(i - 1, a.rows) + 1]
end

struct _CellBroadcast{T,N,B} <: _CellArray{T,N}
    broadcast::B
end
Base.axes(a::_CellBroadcast) = axes(a.broadcast)
Base.size(a::_CellBroadcast) = map(length, axes(a))
@inline function _cell_array_materialize(a::_CellBroadcast{T}) where {T}
    bc = _cell_array_materialize(a.broadcast)
    _native_broadcast_wide(bc) || return _native_broadcast_materialize(bc)
    # `bc` carries the axes `_cell_array_broadcast` computed from its operands,
    # and the fresh output aliases none of them.
    _native_broadcast_wide_copyto!(similar(bc, T), bc)
end
@inline function Base.getindex(a::_CellBroadcast{T,N}, I::Vararg{Int,M}) where {T,N,M}
    @boundscheck checkbounds(a, I...)
    index = M == N ? CartesianIndex(I) : M > N ?
        CartesianIndex(ntuple(i -> I[i], Val(N))) :
        CartesianIndices(axes(a))[LinearIndices(a)[I...]]
    convert(T, _cell_broadcast_entry(a.broadcast, index))
end
# Base's entry read splats the operand tuple, which Julia stops specializing
# past 32 operands; a wide broadcast reads through the structural expansion.
# `index` is in bounds of the operands' combined axes: checked above, or vouched
# for with `@inbounds` by the caller. Base's read would check it again at every
# row, and a loop that can throw is no vector code.
@inline _cell_broadcast_entry(bc, index) = _native_broadcast_wide(bc) ?
    (@inbounds _native_broadcast_getindex(bc, index)) : (@inbounds bc[index])
# That read also asks, at each row and of each array, whether the array has one
# entry for all rows. Enzyme's reverse loop keeps the question in the address of
# every shadow, which is then no vector code (`_plate_direct_read_loop`). So a
# plate asks it once, ahead of its loop, of every array the column is computed
# from, and the loop reads those arrays at the row (`_plate_row_read`).
@inline _plate_spans_axis(rows, a::_CellBroadcast{T,1}) where {T} =
    axes(a) == rows && _cell_spans_rows(rows, a.broadcast)
@inline _cell_spans_rows(rows, x) = true
@inline _cell_spans_rows(rows, x::AbstractArray) = _plate_spans_axis(rows, x)
@inline _cell_spans_rows(rows, x::AbstractArray{<:Any,0}) = true
@inline @generated _cell_spans_rows(rows, bc::Base.Broadcast.Broadcasted{S,A,F,Args}) where {S,A,F,Args} =
    foldr((i, rest) -> :(_cell_spans_rows(rows, getfield(bc.args, $i)) && $rest),
          1:fieldcount(Args); init = true)
Base.@propagate_inbounds _plate_row_read(a::_CellBroadcast{T,1}, index) where {T} =
    convert(T, _cell_row_entry(a.broadcast, index))
# A number, a `Ref`, a tuple or an array without dimensions.
Base.@propagate_inbounds _cell_row_entry(x, index) = Base.Broadcast._broadcast_getindex(x, index)
Base.@propagate_inbounds _cell_row_entry(x::AbstractArray, index) = _plate_row_read(x, index)
Base.@propagate_inbounds _cell_row_entry(x::AbstractArray{<:Any,0}, index) =
    Base.Broadcast._broadcast_getindex(x, index)
# As in Base, inbounds applies to operand reads, not to the user's f.
Base.@propagate_inbounds @generated _cell_row_entry(
        bc::Base.Broadcast.Broadcasted{S,A,F,Args}, index) where {S,A,F,Args} =
    Expr(:call, :_native_positional_call, :(bc.f),
         Expr(:tuple, (:(_cell_row_entry(getfield(bc.args, $i), index)) for i in 1:fieldcount(Args))...))
# The fused broadcast a composed value computes its entries from: what a
# non-allocating program materializes into the buffer of a shared value or
# a deep broadcast operand (`_nonalloc_store_shared_cells!`).
@inline _cell_broadcast_recipe(a::_CellBroadcast) = a.broadcast

# The entries of a composed vector at an integer vector or unit range of
# positions (`calibrated[ids]` over a composed `calibrated`), read where they
# are used: entry `k` reads the source recipe at `indices[k]`. The gather that
# builds one (`_cell_array_gather`) checks every position first, as Julia's
# indexing checks them. Selected into a fresh array instead
# (`_cell_array_select`), such a gather cost one array per cell, and three per
# cell of a reverse gradient (snag composed-selecti-909227f3).
struct _CellGather{T,A,I} <: _CellArray{T,1}
    source::A
    indices::I
end
Base.size(a::_CellGather) = (length(a.indices),)
Base.IndexStyle(::Type{<:_CellGather}) = IndexLinear()
@inline function Base.getindex(a::_CellGather, k::Int)
    @boundscheck checkbounds(a, k)
    @inbounds a.source[a.indices[k]]
end
# Where the dense selection is needed after all (a failed authored check
# reports it), it is the fresh array the indexing returned.
@inline _cell_array_materialize(a::_CellGather) = _cell_array_store(a)

# A recipe holds the recipes of the values it reads, so a chain of statements
# that each read the one before (`m_k = m_{k-1} .+ b[k] .* x_k`) nests their
# types as deeply as the chain is long, and an entry read recurses once per
# level. Julia's type inference, and Enzyme's, recurse over that nesting and
# overflow their stack on a chain of about a hundred statements (snag
# plate-cell-with-b361c7c2). A recipe nested more deeply than
# `_CELL_RECIPE_DEPTH` levels is therefore stored at its own statement: one
# fresh array, its entries read through its operands' recipes as any reader
# reads them. The statements after it compose over that array, so every
# recipe stays within the bound however long the chain.
const _CELL_RECIPE_DEPTH = 32
# Levels of recipe and broadcast nesting in a value's type.
function _cell_recipe_depth(@nospecialize(T))
    T isa DataType || return 0
    inner = if T <: _CellBroadcast
        T.parameters[3]
    elseif T <: _CellHcat
        T.parameters[2]
    elseif T <: _CellGather
        T.parameters[2]
    elseif T <: Base.Broadcast.Broadcasted
        T.parameters[4]
    elseif T <: Tuple
        depth = 0
        for P in T.parameters
            depth = max(depth, _cell_recipe_depth(P))
        end
        return depth
    else
        return 0
    end
    1 + _cell_recipe_depth(inner)
end
_cell_recipe_fits(depth::Int) = depth <= _CELL_RECIPE_DEPTH
# Decided from the type alone, so the branch it selects folds at compile time.
@generated _cell_recipe_shallow(a) = _cell_recipe_fits(_cell_recipe_depth(a))
@inline function _cell_array_store(a::_CellArray{T}) where {T}
    stored = similar(Array{T}, axes(a))
    @inbounds for I in CartesianIndices(stored)
        stored[I] = a[I]
    end
    stored
end
@inline _cell_array_bounded(a::_CellArray) =
    _cell_recipe_shallow(a) ? a : _cell_array_store(a)

# Delaying a user function or custom indexing could suppress an exception or
# change observable effects at an unread element. Compose only broadcasts whose
# leaf reads are effect-free dense numeric/boolean storage (or immutable
# singleton refs) and whose every call is proven foldable and non-throwing at
# its concrete operand element types by Julia's effect analysis (with explicit
# entries only for total built-in real helpers whose bodies inference cannot
# prove nothrow, such as `log1pexp` and wide n-ary `+`/`*`). Every other
# runtime type keeps materialization.
const _CellReal = Union{Float32,Float64,Base.BitInteger,Bool}
const _CellSubArrayIndex = Union{Int,Base.Slice{Base.OneTo{Int}},
    UnitRange{Int},Base.OneTo{Int},Vector{Int}}
_cell_real_type(@nospecialize(T)) = T isa DataType && isconcretetype(T) && T <: _CellReal

# Base broadcasts a singleton function or `Val` (as in `x .^ 2`'s
# `Base.literal_pow`) as a mutable `RefValue`, which allocates if a composed
# broadcast crosses a non-inlined boundary (a plate's inner loop function or a
# non-allocating step). An immutable `Ref` of the same zero-size singleton
# carries no heap storage.
struct _CellSingletonRef{T} <: Ref{T}
    value::T
end
Base.getindex(r::_CellSingletonRef) = r.value

_cell_broadcast_ref_eltype(@nospecialize(T)) = nothing
_cell_broadcast_ref_eltype(::Type{Base.RefValue{T}}) where {T} =
    Base.issingletontype(T) ? T : nothing
_cell_broadcast_ref_eltype(::Type{_CellSingletonRef{T}}) where {T} =
    Base.issingletontype(T) ? T : nothing

function _cell_operand_eltype(@nospecialize(T))
    T isa DataType || return nothing
    if _cell_real_type(T)
        return T
    elseif T <: Array
        E = T.parameters[1]
        return _cell_real_type(E) ? E : nothing
    elseif T <: BitArray
        return Bool
    elseif T <: SubArray
        length(T.parameters) == 5 || return nothing
        E, _, P, I, _ = T.parameters
        return _cell_real_type(E) && (P <: Array || P <: BitArray) &&
            I <: Tuple{Vararg{_CellSubArrayIndex}} ? E : nothing
    elseif T <: Union{UnitRange,Base.OneTo}
        E = T.parameters[1]
        return E isa DataType && isconcretetype(E) && E <: Base.BitInteger ? E : nothing
    elseif T <: _CellArray
        E = eltype(T)
        return isconcretetype(E) ? E : nothing
    end
    _cell_broadcast_ref_eltype(T)
end

# Total built-in real calls whose bodies Julia's effect analyzer cannot prove
# nothrow (`expm1`, `log1pexp`/`loglogistic`/`log1mlogistic`, and wide `+`/`*`
# past Base's 32-argument `afoldl` specialization limit). Extended by
# `stable_rewrites.jl` and `shared_softplus.jl` for their total helpers.
_cell_known_total_return(@nospecialize(F), args::Vector{Any}) = nothing
_cell_known_total_return(::Type{typeof(Base.expm1)}, args::Vector{Any}) =
    length(args) == 1 && _cell_real_type(args[1]) ? float(args[1]) : nothing
_cell_known_total_return(::Type{<:Union{typeof(LogExpFunctions.log1pexp),
                                        typeof(LogExpFunctions.loglogistic),
                                        typeof(LogExpFunctions.log1mlogistic)}},
                         args::Vector{Any}) =
    length(args) == 1 && _cell_real_type(args[1]) ? float(args[1]) : nothing
_cell_known_total_return(::Type{typeof(+)}, args::Vector{Any}) =
    length(args) >= 3 && all(_cell_real_type, args) ?
        (T = promote_type(args...); T === Bool ? Int : T) : nothing
_cell_known_total_return(::Type{typeof(*)}, args::Vector{Any}) =
    length(args) >= 3 && all(_cell_real_type, args) ? promote_type(args...) : nothing

function _cell_broadcast_tree_eltype(@nospecialize(T), world::UInt, findings::Vector{Any})
    if T isa DataType && T <: Base.Broadcast.Broadcasted
        length(T.parameters) == 4 || return nothing
        Style, _, F, Args = T.parameters
        Style isa DataType && Style <: Base.Broadcast.DefaultArrayStyle || return nothing
        Args isa DataType && Args <: Tuple || return nothing
        argtypes = Any[]
        for A in Args.parameters
            E = _cell_broadcast_tree_eltype(A, world, findings)
            E === nothing && return nothing
            push!(argtypes, E)
        end
        known = _cell_known_total_return(F, argtypes)
        known !== nothing && return known
        Base.isdispatchelem(F) && all(Base.isdispatchelem, argtypes) || return nothing
        sig = Tuple{F, argtypes...}
        found = _plate_condition_effects(sig, world; findings, allow_type = true)
        found === nothing && return nothing
        Core.Compiler.is_foldable(found.effects) && found.nothrow || return nothing
        rt = found.return_type
        Base.isdispatchelem(rt) || return nothing
        return rt
    end
    _cell_operand_eltype(T)
end

function _cell_broadcast_composable_generator(world::UInt, source, self, bc)
    @nospecialize
    findings = Any[]
    composable = bc isa DataType && bc <: Base.Broadcast.Broadcasted &&
        _cell_broadcast_tree_eltype(bc, world, findings) !== nothing
    _plate_effects_answer(source, (:bc,), findings, composable)
end
# ReactiveKernels.jl installs the generated method after the stable helpers.

_cell_array_operand(x) = false
_cell_array_operand(x::_CellReal) = true
@inline _cell_array_operand(::Array{E}) where {E} = _cell_real_type(E)
_cell_array_operand(::BitArray) = true
_cell_array_operand(::_CellArray) = true
@inline _cell_array_operand(::SubArray{E,<:Any,<:Union{Array,BitArray},
    <:Tuple{Vararg{_CellSubArrayIndex}}}) where {E} = _cell_real_type(E)
@inline _cell_array_operand(::Union{UnitRange{E},Base.OneTo{E}}) where {E} =
    isconcretetype(E) && E <: Base.BitInteger
_cell_array_operand(x::Base.Broadcast.Broadcasted) = _cell_broadcast_composable(x)

# Operands whose reads have no effects, whatever function a dotted call among
# them applies (including singleton broadcast refs such as `^`, `Val(2)` and `_RwFn`).
_cell_array_plain_operand(x) = _cell_array_operand(x)
@inline _cell_array_plain_operand(::Base.RefValue{T}) where {T} = Base.issingletontype(T)
_cell_array_plain_operand(::_CellSingletonRef) = true
_cell_array_plain_operand(x::Base.Broadcast.Broadcasted) = _cell_array_plain_operands(x.args)
@inline @generated function _cell_array_plain_operands(args::Tuple)
    foldr((i, rest) -> :(_cell_array_plain_operand(getfield(args, $i)) && $rest),
          1:fieldcount(args); init=true)
end

@inline function _cell_array_hcat(args...)
    if !isempty(args) && all(_cell_array_operand, args) &&
            all(a -> ndims(a) <= 2, args)
        rows = size(first(args), 1)
        all(a -> size(a, 1) == rows, args) ||
            throw(DimensionMismatch("hcat operands must have equal numbers of rows"))
        T = Base.promote_eltypeof(args...)
        if !(T === Bool && any(a -> a isa BitArray, args))
            return _cell_array_bounded(
                _CellHcat{T,typeof(args)}(args, rows, sum(a -> size(a, 2), args)))
        end
    end
    _native_hcat(map(_cell_array_materialize, args)...)
end
# Only one-dimensional broadcasts compose; a higher-rank result keeps its
# materialization. On Julia 1.10, ordinary Enzyme Reverse of composed reads
# from a matrix broadcast (`x .+ y` with a column and a row) fails with an
# internal "Illegal cached pointer" error in Enzyme 0.13.216
# (EnzymeAD/Enzyme.jl#3822). Julia 1.13, and Enzyme with that issue's repair,
# differentiate it.
@inline function _cell_array_broadcast(bc::Base.Broadcast.Broadcasted)
    if bc.style isa Base.Broadcast.DefaultArrayStyle &&
            _cell_broadcast_composable(bc)
        ready = _cell_broadcast_instantiate(_cell_array_fused(bc))
        T = _cell_broadcast_eltype(ready)
        if (T === Float32 || T === Float64) && length(axes(ready)) == 1
            return _cell_array_bounded(_CellBroadcast{T,1,typeof(ready)}(ready))
        end
    end
    _native_broadcast_materialize(_cell_array_materialize(bc))
end
@inline _cell_array_broadcast(x) = _native_broadcast_materialize(x)

# Whether reading an entry of a composed value costs more than reading it from
# storage: its broadcast calls something other than this arithmetic.
const _CellCheap = Union{typeof(+),typeof(-),typeof(*),typeof(/),typeof(\),typeof(inv),
    typeof(_native_mul),typeof(muladd),typeof(abs),typeof(abs2),typeof(min),typeof(max),
    typeof(sign),typeof(sqrt),typeof(identity),typeof(float),typeof(ifelse),
    typeof(Base.literal_pow),typeof(==),typeof(!=),typeof(<),typeof(<=),typeof(>),typeof(>=),
    typeof(!),typeof(&),typeof(|),Type}
function _cell_costly(@nospecialize(T))
    T isa DataType || return false
    T <: Base.Broadcast.Broadcasted &&
        return !(T.parameters[3] <: _CellCheap) || _cell_costly(T.parameters[4])
    T <: _CellBroadcast && return _cell_costly(T.parameters[3])
    T <: Union{_CellHcat,_CellGather} && return _cell_costly(T.parameters[2])
    T <: Tuple && return any(_cell_costly, T.parameters)
    false
end
# A matrix's broadcast reads an entry of a vector operand once per column. A
# nested broadcast over vectors is then computed again for each column: the
# exponential of `(Y .- m) ./ exp.(log_sigma)`, which Julia computes once per
# row where `sigma = exp.(log_sigma)` has a name. One that costs more than a
# read, and cannot raise, is stored first; so are the two factors of a stable
# division by an exponential (`_rk_div_by_half_of`).
function _spread_column(@nospecialize(T))
    T isa DataType || return false
    T <: Base.Broadcast.Broadcasted || return T <: AbstractVector
    length(T.parameters) == 4 && T.parameters[1] <: Base.Broadcast.DefaultArrayStyle{1}
end
_spread_costly(@nospecialize(T)) = T isa DataType && T <: Base.Broadcast.Broadcasted &&
    _spread_column(T) && _cell_costly(T)
# The shared part of a division's helper and the helper that reads it.
_spread_division(@nospecialize(F)) =
    F === typeof(_rk_div_by_of) ? (_rk_half_scale, _rk_div_by_half_of) :
    F === typeof(_rk_div_by_unit_of) ? (_rk_unit_half_scale, _rk_div_by_unit_half_of) : nothing
_spread_matrix(@nospecialize(T)) = T isa DataType && T <: Base.Broadcast.Broadcasted &&
    length(T.parameters) == 4 && T.parameters[1] isa DataType &&
    T.parameters[1] <: Base.Broadcast.DefaultArrayStyle &&
    T.parameters[1].parameters[1] isa Int && T.parameters[1].parameters[1] >= 2
function _spread_expr(@nospecialize(T), x)
    F, Args = T.parameters[3], T.parameters[4].parameters
    changed = false
    items = Any[]
    for (i, A) in enumerate(Args)
        a = :(getfield($x.args, $i))
        if _spread_costly(A)
            changed = true
            a = :(_spread_operand($a))
        elseif _spread_matrix(A)
            inner = _spread_expr(A, a)
            inner === nothing || (changed = true; a = inner)
        end
        push!(items, a)
    end
    f = :($x.f)
    division = _spread_division(F)
    if division !== nothing && _spread_column(last(Args))
        part, helper = division
        push!(items, :(_spread_operand(Base.Broadcast.broadcasted($part, $(items[2:end]...)), _RwFn(nothing))))
        f, changed = helper, true
    end
    changed || return nothing
    :(Base.Broadcast.Broadcasted($x.style, $f, ($(items...),), $x.axes))
end
# ReactiveKernels.jl installs both generated callers after stable_rewrites.jl.
@inline _spread_operand(bc, other = bc) =
    _cell_broadcast_composable(bc) ? _native_broadcast_materialize(bc) : other

# Decided from the type alone, so the branch it selects folds at compile time.
@generated _cell_recomputes(a) = _cell_costly(a)

# A composed value that is only gathered, `sigma[group]` of
# `sigma = exp.(log_sigma)`: its rows would each compute the entry they read,
# one exponential per observation instead of one per group. A costly one is
# stored, as Julia stores `sigma`: every entry, or with fewer positions than
# entries only those the gathers read. The gathers check their positions.
@inline function _cell_array_gathered_source(bc, indices...)
    a = _cell_array_broadcast(bc)
    a isa _CellBroadcast && _cell_recomputes(a) && indices isa Tuple{Vararg{Vector{Int}}} ||
        return a
    _cell_array_fill_gathered!(similar(Array{eltype(a)}, axes(a)), a.broadcast, indices...)
end
_cell_array_fill_gathered!(stored::Vector, bc) = copyto!(stored, bc)
function _cell_array_fill_gathered!(stored::Vector, bc, indices::Vararg{Vector{Int},N}) where {N}
    if sum(length, indices) >= length(stored)
        copyto!(stored, bc)
    else
        for positions in indices, i in positions
            checkbounds(Bool, stored, i) && (@inbounds stored[i] = bc[i])
        end
    end
    stored
end

# The index vectors of the gathers in `statements` when they are the only
# readers of the value statement `i` makes under `names`, and each is known
# there; otherwise `nothing`. An index must be an input or have its only
# assignment before the source is stored.
function _cell_array_gather_indices(statements, i, names, aliases, assigned)
    indices = Symbol[]
    for (k, other) in enumerate(statements)
        (k == i || k in aliases) && continue
        rhs = _assignment_symbol(other) === nothing ? nothing : other.args[2]
        if Meta.isexpr(rhs, :call, 3) &&
                _cell_array_function(rhs.args[1]) === _cell_array_gather &&
                rhs.args[2] isa Symbol && _symbol_in(rhs.args[2], names)
            index = rhs.args[3]
            index isa Symbol && !_symbol_in(index, names) || return nothing
            definition = _symbol_get(assigned, index, nothing)
            definition === nothing || 0 < definition < i || return nothing
            _symbol_in(index, indices) || push!(indices, index)
        elseif _nonalloc_entry_reads(other, names) > 0
            return nothing
        end
    end
    isempty(indices) ? nothing : indices
end

# `names` grown by the plain aliases (`b = a`) of the value statement `i`
# makes, and the statements that make them.
function _cell_array_statement_aliases!(names::Set{Symbol}, statements, i, assigned)
    aliases = Set{Int}()
    grew = true
    while grew
        grew = false
        for (k, other) in enumerate(statements)
            (k in aliases || k == i) && continue
            alias = _assignment_symbol(other)
            alias === nothing && continue
            _symbol_in(other.args[2], names) || continue
            _nonalloc_plate_marker(alias) && continue
            assigned[alias] == k || continue
            push!(aliases, k); push!(names, alias); grew = true
        end
    end
    aliases
end

# Statement number for each name assigned exactly once at top level. Zero
# marks repeated or nested assignments. An absent name is treated as an
# input, so include indices that a plate assigns inside a block.
function _cell_array_assignments(statements)
    assigned = Dict{Symbol,Int}()
    nested = Set{Symbol}()
    for (i, stmt) in enumerate(statements)
        name = _assignment_symbol(stmt)
        if name === nothing
            _body_assigned_anywhere!(nested, stmt)
        else
            assigned[name] = haskey(assigned, name) ? 0 : i
            _body_assigned_anywhere!(nested, stmt.args[2])
        end
    end
    for name in nested
        assigned[name] = 0
    end
    assigned
end

# Whether a loop hands the whole vector to a broadcast or an inner plate, which
# then reads every entry again on each iteration: the weights `w = exp.(logw)`
# that a plate over the components reads inside a plate over the rows.
_cell_array_repeated(statements, i, names, aliases) =
    _any_of(((k, s),) -> k != i && !(k in aliases) && _cell_array_repeated(s, names, false),
            enumerate(statements))
function _cell_array_repeated(node, names::Set{Symbol}, inside::Bool)
    node isa Expr && !(node.head in (:quote, :inert)) || return false
    if inside && node.head === :call
        f = _cell_array_function(first(node.args))
        (f === Base.broadcastable || _rw_is_broadcasted(f)) &&
            _any_of(a -> _symbol_in(a, names), @view node.args[2:end]) && return true
    end
    looped = inside || node.head === :for || node.head === :while
    _any_of(a -> _cell_array_repeated(a, names, looped), node.args)
end

# Store the costly composed values of a program that are only gathered
# (`_cell_array_gathered_source`) or read again on each iteration of a loop
# (`_cell_array_repeated`). After the stable rewrites, which can take a
# reader away: `log(sigma[g])` reads `log_sigma[g]`.
function _store_gathered_cells(ast::Expr)
    Meta.isexpr(ast, :function, 2) && Meta.isexpr(ast.args[2], :block) || return ast
    statements = ast.args[2].args
    assigned = _cell_array_assignments(statements)
    stored = nothing
    for (i, stmt) in enumerate(statements)
        name = _assignment_symbol(stmt)
        name === nothing && continue
        rhs = stmt.args[2]
        assigned[name] == i && Meta.isexpr(rhs, :call, 2) &&
            rhs.args[1] == _cell_array_ref(:_cell_array_broadcast) || continue
        names = Set([name::Symbol])
        aliases = _cell_array_statement_aliases!(names, statements, i, assigned)
        indices = _cell_array_gather_indices(statements, i, names, aliases, assigned)
        indices === nothing && !_cell_array_repeated(statements, i, names, aliases) && continue
        indices = something(indices, ())
        stored === nothing && (stored = copy(statements))
        stored[i] = Expr(:(=), name, Expr(:call, _cell_array_ref(:_cell_array_gathered_source),
                                          rhs.args[2], indices...))
    end
    spread = _store_spread_cells(something(stored, statements), assigned)
    spread === statements ? ast : Expr(:function, ast.args[1], Expr(:block, spread...))
end

# A plate over a matrix reads each entry of a vector argument once per column:
# the rows' scales `s = exp.(logs)` of `plate(Y, s)`. A costly composed vector is
# stored for it (`_cell_array_spread_source`), as Julia stores `s`.
function _store_spread_cells(statements, assigned)
    result = nothing
    for (raw, (name, others)) in _plate_argument_sources(statements)
        i = get(assigned, name, 0)
        i > 0 && Meta.isexpr(statements[i].args[2], :call, 2) &&
            statements[i].args[2].args[1] == _cell_array_ref(:_cell_array_broadcast) || continue
        result === nothing && (result = copy(statements))
        k = findfirst(s -> _assignment_symbol(s) === raw, result)
        source = gensym(:plate_source)
        splice!(result, k:k, Any[
            Expr(:(=), source, Expr(:call, _cell_array_ref(:_cell_array_spread_source), name, others...)),
            Expr(:(=), raw, Expr(:call, GlobalRef(Base, :broadcastable), source))])
    end
    something(result, statements)
end
@inline _cell_array_spread_source(a, others...) =
    _cell_array_spreads(a, others...) ? _cell_array_materialize(a) : a
# Ahead of the generated function that calls it.
_cell_array_matrix(@nospecialize(T)) = T isa DataType && T <: AbstractArray && ndims(T) >= 2
@generated _cell_array_spreads(a, others...) =
    a <: _CellBroadcast && ndims(a) == 1 && _cell_costly(a) && any(_cell_array_matrix, others)

# The arguments of the plates among `statements` that run over several: the name
# a plate gives one (`raw = Base.broadcastable(name)`) => `name` and the names of
# the plate's other arguments. In the order of the statements.
function _plate_argument_sources(statements)
    names, sources = Dict{Symbol,Symbol}(), Pair{Symbol,Tuple{Symbol,Vector{Symbol}}}[]
    for statement in statements
        lhs = _assignment_symbol(statement)
        lhs === nothing && continue
        rhs = statement.args[2]
        if Meta.isexpr(rhs, :call, 2) && rhs.args[1] == GlobalRef(Base, :broadcastable) && rhs.args[2] isa Symbol
            names[lhs] = rhs.args[2]::Symbol
        elseif Meta.isexpr(rhs, :call, 2) && rhs.args[1] == _cell_array_ref(:_plate_require_axes) &&
                Meta.isexpr(rhs.args[2], :call, 2) &&
                rhs.args[2].args[1] == _cell_array_ref(:_plate_broadcast_shape) &&
                Meta.isexpr(rhs.args[2].args[2], :tuple)
            raws = Symbol[]
            for a in rhs.args[2].args[2].args
                raw = Meta.isexpr(a, :call, 2) ? last(a.args) : nothing
                raw isa Symbol && haskey(names, raw) && push!(raws, raw)
            end
            for raw in raws
                others = Symbol[names[r] for r in raws if r !== raw]
                isempty(others) || any(p -> first(p) === raw, sources) ||
                    push!(sources, raw => (names[raw], others))
            end
        end
    end
    sources
end
# A composed broadcast that is an operand of another joins it as its own
# broadcast: the result is one fused dotted call over stored operands, whose
# entry read is Base's. Kept as a recipe of its own, the operand's entry read
# (`getindex` of a `_CellBroadcast`) sits inside the reader's, the same two
# methods again; Julia's inference treats that as a recursion, and where it
# limits it the reader's entry is no longer inlined and is called with boxed
# arguments, two allocations at each read (snag named-gather-in-8053df1a: a
# stable complement `_rk_one_minus_of.(1, logistic, eta)` over a composed
# `eta`, read twice per row by a likelihood plate).
#
# Only a shallow operand joins: one whose own broadcast nests at most
# `_CELL_FUSED_OPERAND_DEPTH` levels (a dotted call over stored values, with at
# most one inner dotted call such as `a .+ b .* x`). A deeper operand stays a
# recipe of its own. Otherwise a chain of statements that each read the one
# before (`m_k = m_{k-1} .+ q[k] .* x_k`) would fuse step after step into one of
# Base's broadcasts, nested as deeply as `_CELL_RECIPE_DEPTH` allows. Enzyme's
# reverse of such an 80-statement chain (`test_cell_arrays.jl`, the depth
# bound) had not compiled after 18 minutes under `Pkg.test`'s
# `--check-bounds=yes`.
const _CELL_FUSED_OPERAND_DEPTH = 2
_cell_broadcast_fits(@nospecialize(B)) =
    _cell_recipe_depth(B) <= _CELL_FUSED_OPERAND_DEPTH
@generated _cell_broadcast_shallow(::_CellBroadcast{T,N,B}) where {T,N,B} =
    _cell_broadcast_fits(B)
@inline _cell_array_fused(x) = x
@inline _cell_array_fused(r::Base.RefValue{T}) where {T} =
    Base.issingletontype(T) ? _CellSingletonRef{T}(r[]) : r
@inline _cell_array_fused(a::_CellBroadcast) =
    _cell_broadcast_shallow(a) ? a.broadcast : a
@inline _cell_array_stored_operand(a::_CellBroadcast) =
    _cell_broadcast_shallow(a) ? a.broadcast : _cell_array_materialize(a)
@inline _cell_array_fused(bc::Base.Broadcast.Broadcasted) =
    Base.Broadcast.Broadcasted(bc.style, bc.f,
        _native_broadcast_map(_cell_array_fused, bc.args), bc.axes)
# Base's `instantiate` and `combine_eltypes` splat the operand tuple, which
# Julia stops specializing past 32 operands (an n-ary `.+` of many terms). A
# wide broadcast computes the same axes, with the same pairwise checks, and
# the same element type through the structural expansions of
# `_native_broadcast_materialize`. Here `bc` is the lazy descriptor, which
# carries no axes yet.
@inline _cell_broadcast_instantiate(bc) = _native_broadcast_wide(bc) ?
    Base.Broadcast.Broadcasted(bc.style, bc.f, bc.args, _native_broadcast_axes(bc)) :
    Base.Broadcast.instantiate(bc)
@inline _cell_broadcast_eltype(bc) = _native_broadcast_wide(bc) ?
    _native_broadcast_eltype(bc) : Base.Broadcast.combine_eltypes(bc.f, bc.args)

# A broadcast consumed immediately by sum never escapes the cell. Keep one
# dense buffer across cells, including unequal lengths. Summing its contiguous
# prefix keeps Base's vector reduction order (summing the lazy broadcast can
# group floating-point additions differently). Only the filled prefix is read.
# `sum(f, dots)` reads the same prefix, so `f` meets the entries as authored:
# as often, in the same order, and after all of them are computed. An author's
# own `sum` for their function never comes here (`_plate_sum_takes_view`).
const _PlateSummedDots = Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{1},Nothing}
@inline _plate_broadcast_sum(slot, summation, x) =
    summation(_native_broadcast_materialize(x))
@inline _plate_broadcast_sum(slot, summation, f, x) =
    summation(f, _native_broadcast_materialize(x))
@inline _plate_broadcast_sum(slot::Base.RefValue{Union{Nothing,Vector{T}}}, ::typeof(sum),
                             bc::_PlateSummedDots) where {T} =
    _plate_broadcast_fits(T, bc) ? sum(_plate_broadcast_prefix!(slot, bc)) :
        sum(_native_broadcast_materialize(bc))
@inline _plate_broadcast_sum(slot::Base.RefValue{Union{Nothing,Vector{T}}}, ::typeof(sum), f::F,
                             bc::_PlateSummedDots) where {T,F} =
    _plate_broadcast_fits(T, bc) ? sum(f, _plate_broadcast_prefix!(slot, bc)) :
        sum(f, _native_broadcast_materialize(bc))
@inline _plate_broadcast_fits(::Type{T}, bc) where {T} =
    _cell_array_plain_operands(bc.args) && !_native_broadcast_wide(bc) &&
        _cell_broadcast_eltype(bc) === T
@inline function _plate_broadcast_prefix!(slot::Base.RefValue{Union{Nothing,Vector{T}}}, bc) where {T}
    ready = Base.Broadcast.instantiate(bc)
    n = length(ready)
    buffer = slot[]
    if buffer === nothing || length(buffer) < n
        buffer = _lane_keep!(slot, Vector{T}(undef, n))
    end
    dest = view(buffer, 1:n)
    copyto!(dest, Base.Broadcast.preprocess(nothing, ready))
    dest
end

# A scalar sum, `sum(y)` or `sum(f, y)`, of a vector the cell computes
# (`_plate_sum_lanes!`, which takes only a `y` planned as a dense `Vector`).
# Where the cell-array pass composed `y` (a recipe, a gather of one, or a
# gather borrowed from dense storage, which stands for the copy Julia's
# indexing returns), its entries fill the slot's contiguous prefix and Julia's
# `sum` reads that prefix: the dense vector reduction the authored `sum(f, y)`
# runs, so the same grouping of floating-point additions, and `f` is called
# as often and in the same order. A dense `y` the cell keeps is summed as
# authored, as is any other call.
const _PlateSummedVector{T} = Union{_CellArray{T,1},SubArray{T,1}}
@inline _plate_vector_sum(slot, summation, args...) = summation(args...)
@inline _plate_vector_sum(slot::Base.RefValue{Union{Nothing,Vector{T}}}, ::typeof(sum),
                          y::_PlateSummedVector{T}) where {T} =
    sum(_plate_vector_prefix!(slot, y))
@inline _plate_vector_sum(slot::Base.RefValue{Union{Nothing,Vector{T}}}, ::typeof(sum), f,
                          y::_PlateSummedVector{T}) where {T} =
    sum(f, _plate_vector_prefix!(slot, y))
# `y`'s entries in the slot's first `length(y)` entries. The slot grows to the
# longest vector a call has summed and keeps that length; shorter vectors fill
# and read only their prefix. `y`'s positions were checked where it was built.
@inline function _plate_vector_prefix!(slot::Base.RefValue{Union{Nothing,Vector{T}}},
                                       y::_PlateSummedVector{T}) where {T}
    n = length(y)
    buffer = slot[]
    if buffer === nothing || length(buffer) < n
        buffer = _lane_keep!(slot, Vector{T}(undef, n))
    end
    @inbounds for k in 1:n
        buffer[k] = y[k]
    end
    view(buffer, 1:n)
end

# A gather whose readers only take its entries or its shape. A dense floating
# array read with one index per dimension, each a position, a whole axis (`:`),
# a unit range or an integer vector, is borrowed: the view an inline
# `a .+ A[I, k]` reads (`_lane_gathered`), with the gather's axes and values.
# So a vector's rows (`x[I]`, `x[a:b]`), a group effect's margin read per row
# (`A[I, k]`), one column of a product several predictors share (`P[:, t]`,
# the statement BRM names `pop_<target> = pop_<columns>[:, t]`) and one row
# (`A[i, :]`) cost their readers' entry reads and no copy. Every index is
# checked before the view is returned, as `x[I...]` checks them, and nothing
# writes either side while the gather is read (effectful regions keep their
# copies). The view is built directly: `view` would also test on each call
# whether an index vector shares memory with its source. Its indices are the
# ones a composed operand may hold (`_cell_array_operand`), so its readers
# compose over it as over the copy. Positions alone read one entry. Every
# other source or index (a mask, a stepped range, one index into a matrix,
# integers of another width, a view) is Julia's indexing, unchanged.
const _CellGatherIndex = Union{Base.BitInteger,Colon,UnitRange{Int},Base.OneTo{Int},Vector{Int}}
@inline _cell_array_gather(x, I...) = x[I...]
@inline function _cell_array_gather(x::Union{Array{Float32,N},Array{Float64,N}},
                                    I::Vararg{_CellGatherIndex,N}) where {N}
    I isa Tuple{Vararg{Base.BitInteger}} && return x[I...]
    J = to_indices(x, I)
    checkbounds(x, J...)
    Base.SubArray(x, J)
end
# A composed vector gathered by an integer vector or unit range reads its
# recipe at those positions (`_CellGather`) instead of selecting them into a
# fresh array. Every position is checked first, and an invalid one raises the
# `BoundsError` the selection raised. A vector of positions is checked as
# `_IndexGather` checks its indices (`_indices_in_bounds`).
@inline function _cell_array_gather(x::_CellArray{T,1},
                                    I::Union{UnitRange{Int},Base.OneTo{Int},Vector{Int}}) where {T}
    lo, hi = firstindex(x), lastindex(x)
    inside = I isa Vector{Int} ? _indices_in_bounds(I, lo, hi) :
        isempty(I) || lo <= first(I) && last(I) <= hi
    inside || throw(BoundsError(x, (I,)))
    _cell_array_bounded(_CellGather{T,typeof(x),typeof(I)}(x, I))
end

# A declaration still converts values as authored. A same-element, same-rank
# dense Array declaration can keep the internal recipe representation, and so
# can an abstract type that has it as an instance. Julia's own conversion fills
# another array of plain numbers from its entries.
@inline _cell_array_as(::Type{T}, x) where {T} = convert(T, x)
@inline _cell_array_as(::Type{Array{T,N}}, x::_CellArray{T,N}) where {T,N} = x
# Whether a name declared `T` can be assigned that representation. The array
# type of a package or an author, or an `Array` of such elements, may convert
# with a method of its own, which has to get the array that Julia passes it: a
# method for `Vector{Float64}` does not take the representation, and a second
# one for `AbstractVector` may give other entries. Such a name stays Julia's
# typed local, which computes the array first.
_cell_array_declarable(@nospecialize(T)) = T isa Type &&
    (typeintersect(T, _CellArray{<:_CellReal}) !== Union{} ||
     T <: Array && typeintersect(T, Array{<:_CellReal}) !== Union{})

_cell_array_ref(name) = GlobalRef(@__MODULE__, name)
_cell_array_has(x, names) = x isa Symbol ? x in names :
    x isa Expr && !(x.head in (:quote, :inert)) && any(a -> _cell_array_has(a, names), x.args)
function _cell_array_function(x)
    x isa GlobalRef && isdefined(x.mod, x.name) && return getglobal(x.mod, x.name)
    if Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol
        owner = x.args[1] isa Module ? x.args[1] : _cell_array_function(x.args[1])
        owner isa Module && isdefined(owner, x.args[2].value) &&
            return getglobal(owner, x.args[2].value)
    end
    nothing
end

# Read only source bodies whose positional parameters and captures agree with
# the executable closure. Split/ignore bodies differ from the authored source
# and deliberately keep their ordinary execution.
function _cell_array_source(r::Recipe, args)
    r.effectful && return nothing
    op = r.op
    op isa _KernelSourceOp || return nothing
    _kernel_expression_form(kernel_sourceop_form(op)) && getfield(op, :ignored_throws) !== nothing ||
        return nothing
    f = getfield(op, :f)
    f isa _KernelBranch && (f = getfield(f, :call))
    length(args) == length(r.inputs) || return nothing
    params = _lane_source_params(f, r)
    params === nothing && return nothing
    mod = _kernel_endpoint_source_module(op)
    source = _lane_expand_dot(_lane_strip_lines(r.source), mod)
    source === nothing && return nothing
    native = _kernel_native_body(source, mod, Set{Symbol}(params))
    ctx = _LaneSourceContext(mod, _named_values(params, args))
    _cell_array_source_node(ctx, native)
end
function _cell_array_source_node(ctx, x)
    if x isa Expr && x.head in (:if, :&&, :||, :block)
        args = Any[_cell_array_source_node(ctx, a) for a in x.args if !(a isa LineNumberNode)]
        any(isnothing, args) && return nothing
        return Expr(x.head, args...)
    end
    _lane_source_node(ctx, x, nothing)
end

function _cell_array_expand_call(rhs, recipes)
    rhs isa Expr || return rhs
    # An operation call, or the recipe's source inlined in its place
    # (`inline_sources.jl`): both name the recipe whose source is read.
    if rhs.head === :call
        slot = _callable_slot(rhs.args[1])
        if slot === nothing
            # A call by name (`_const_call_ref`): an identity alias is its argument.
            rhs.args[1] == GlobalRef(Base, :identity) && length(rhs.args) == 2 &&
                return rhs.args[2]
            return rhs
        end
        args = rhs.args[2:end]
    else
        inlined = _inline_statement_call(rhs)
        inlined === nothing && return rhs
        slot, args = inlined
    end
    recipe = recipes[slot]
    recipe.op === identity && length(args) == 1 && return only(args)
    source = _cell_array_source(recipe, args)
    source === nothing ? rhs : source
end

# Array-valued leaves of a conditional/copy. Shape-checking aliases retain
# their condition and exception arm at the original program point.
function _cell_array_aliases(x, names)
    x isa Symbol && return x in names
    x isa Expr || return false
    x.head === :call && length(x.args) == 2 &&
        _cell_array_function(first(x.args)) === identity &&
        return _cell_array_aliases(x.args[2], names)
    _cell_array_lane(x, names) && return true
    if x.head === :if
        arms = x.args[2:end]
        return any(a -> _cell_array_aliases(a, names), arms) &&
            all(a -> _cell_array_aliases(a, names) || _cell_array_throws(a), arms)
    end
    x.head === :block && return !isempty(x.args) && _cell_array_aliases(last(x.args), names)
    false
end
# A native plate reads each lane argument through broadcast preparation: the
# argument itself (`Base.broadcastable` of an array is the array), its
# `Extruded` wrapper (`Broadcast.preprocess(nothing, ·)`), and the plate's
# axis marker, which is the first lane that is an axis. Each of these results
# holds the array whole, so it is an alias; its readers are then checked like
# any other. The plate itself reads it only through shape queries and one
# `_broadcast_getindex` per cell coordinate (`_cell_array_lane_reads`); so does
# the first cell's work ahead of its loop (`_plate_first_cell_read`).
function _cell_array_lane(x, names)
    x isa Expr && x.head === :call || return false
    fn = _cell_array_function(first(x.args))
    named(a) = a isa Symbol && a in names
    fn === Base.broadcastable && length(x.args) == 2 && return named(x.args[2])
    fn === Base.Broadcast.preprocess && length(x.args) == 3 &&
        x.args[2] === nothing && return named(x.args[3])
    if fn === _authored_plate_marker
        atomic = _cell_array_marker_atomic(x)
        atomic === nothing && return false
        return any(((i, a),) -> !(i in atomic) && named(a), enumerate(x.args[3:end]))
    end
    false
end
function _cell_array_marker_atomic(x)
    length(x.args) >= 2 || return nothing
    marker = x.args[2]
    marker isa Expr && marker.head === :call &&
        _cell_array_function(marker.args[1]) === Val &&
        length(marker.args) == 2 && marker.args[2] isa QuoteNode || return nothing
    atomic = marker.args[2].value
    atomic isa Tuple ? atomic : nothing
end
# The plate's own reads of a lane: shape and type queries over the whole
# value, and the entry at a cell coordinate that names no candidate.
function _cell_array_lane_reads(fn, x, names)
    named(a) = a isa Symbol && a in names
    free(args) = all(a -> !_cell_array_has(a, names), args)
    if fn === _authored_plate_is_axis || fn === _plate_unconditional_root
        return length(x.args) == 2 && named(x.args[2])
    elseif fn === _plate_dependency_changed || fn === _plate_total_seed ||
            fn === _plate_spans_axis || fn === _plate_rows_inside
        return length(x.args) >= 3 && named(last(x.args)) && free(x.args[2:end-1])
    elseif fn === _plate_finish_output || fn === _plate_finish_total
        # The plate's finished value or total: the axis marker only selects
        # the method (a plate over scalars alone has none).
        return length(x.args) >= 3 && named(x.args[2]) && free(x.args[3:end])
    elseif fn === Base.Broadcast._broadcast_getindex || _is_plate_read(fn) ||
            fn === _plate_first_cell_read || fn === _cell_array_gather
        # A gather of a composed value is its indexing (`_cell_array_select`).
        return length(x.args) >= 3 && named(x.args[2]) && free(x.args[3:end])
    elseif fn === _plate_vector_sum
        # A cell's scalar sum of a vector reads its entries into the plate's
        # slot (`_plate_vector_prefix!`): `(slot, sum, [f,] y)`.
        return length(x.args) >= 4 && named(last(x.args)) && free(x.args[2:end-1])
    elseif fn === _plate_condition_at_entry_movable
        # Whether a branch plate's first-cell reads of its prepared lanes can
        # throw (`plate_effects.jl`): inferred from the lanes' types, never
        # computed from their values. A composed lane is queried as the
        # representation the cell loop then reads.
        length(x.args) >= 4 && Meta.isexpr(x.args[3], :tuple) || return false
        return _all_of(a -> !_cell_array_has(a, names) || named(a), x.args[3].args) &&
            free(x.args[2:2]) && free(x.args[4:end])
    end
    nothing
end
function _cell_array_throws(x)
    x isa Expr || return false
    x.head === :block && return !isempty(x.args) && _cell_array_throws(last(x.args))
    x.head === :call && _identical_in(_cell_array_function(first(x.args)), (throw, error))
end

# A nonescaping recipe represents the dense array its producer would have
# returned. Authored argument checks see that type, not the compiler's private
# representation. On failure, recreate the original arguments before running
# the original check, preserving its MethodError and the value it reports.
@inline _cell_array_authored_type(::Type{T}) where {T} = T
@inline _cell_array_authored_type(::Type{<:_CellArray{T,N}}) where {T,N} = Array{T,N}

# A composed gather's value, as a check reads it, with the type of the source
# it indexed (`_lower_cell_arrays_native` binds that type beside the gather).
# A view stands for the copy Julia's indexing returns only when the gather
# borrowed it (`_cell_array_gather`): its parent is that source, a dense float
# `Array`, whose own indexing never returns a view. A view the source's
# indexing returned (an element of `collect(eachcol(A))` has the type a
# borrowed `A[:, j]` has) is the authored value itself.
struct _CellGathered{V,S}
    value::V
end
@inline _cell_array_gathered(value::V, ::Type{S}) where {V,S} = _CellGathered{V,S}(value)
_cell_array_borrowed(::Type, ::Type) = false
_cell_array_borrowed(::Type{<:SubArray{T,M,Array{T,N}}}, ::Type{Array{T,N}}) where
    {T<:Union{Float32,Float64},M,N} = true
@inline _cell_array_authored_type(::Type{_CellGathered{V,S}}) where {V,S} =
    _cell_array_borrowed(V, S) ? Array{eltype(V),ndims(V)} : _cell_array_authored_type(V)
@inline _cell_array_materialize(a::_CellGathered{V,S}) where {V,S} =
    _cell_array_borrowed(V, S) ? copy(a.value) : _cell_array_materialize(a.value)

@inline _cell_array_check_passes(::_AuthoredInputCheck{T}, value) where {T} =
    _cell_array_authored_type(typeof(value)) <: T
@generated function _cell_array_check_passes(::_AuthoredCallCheck{Types,Names},
        args::Vararg{Any,N}) where {Types,Names,N}
    foldr((i, tail) -> :(_cell_array_authored_type(typeof(args[$i])) <:
        $(Types.parameters[i]) && $tail), 1:N; init=true)
end
@inline function _cell_array_input_check(check::C, args::Vararg{Any,N}) where {C,N}
    _cell_array_check_passes(check, args...) && return nothing
    _input_check(check, map(_cell_array_materialize, args)...)
end
_cell_array_authored_check(x::QuoteNode) = _cell_array_authored_check(x.value)
_cell_array_authored_check(x) = _authored_check(x)

function _cell_array_reads(x, names; alias=false, internal=false, authored_checks=false)
    _cell_array_has(x, names) || return true
    x isa Symbol && return alias
    x isa Expr || return true
    if x.head === :ref && first(x.args) isa Symbol && _symbol_in(first(x.args), names)
        return all(a -> !_cell_array_has(a, names), x.args[2:end])
    elseif x.head === :call
        fn = _cell_array_function(first(x.args))
        if _identical_in(fn, (size, axes, length, ndims, eltype, _plate_element_type, firstindex, lastindex)) ||
                (internal && fn === typeof)
            return length(x.args) >= 2 && x.args[2] isa Symbol &&
                _symbol_in(x.args[2], names) && all(a -> !_cell_array_has(a, names), x.args[3:end])
        elseif fn === _cell_array_hcat
            return all(a -> a isa Symbol && a in names ||
                _cell_array_reads(a, names; internal, authored_checks), x.args[2:end])
        elseif fn === _cell_array_as
            return _cell_array_reads(x.args[3], names; alias, internal, authored_checks)
        elseif _identical_in(fn, (_input_check, _cell_array_input_check)) && length(x.args) >= 3 && authored_checks &&
                _cell_array_authored_check(x.args[2])
            return all(a -> !_cell_array_has(a, names) ||
                a isa Symbol && _symbol_in(a, names), x.args[3:end])
        elseif fn === identity && length(x.args) == 2
            return _cell_array_reads(x.args[2], names; alias, internal, authored_checks)
        elseif fn === _cell_array_broadcast
            return _cell_array_broadcast_reads(x.args[2], names)
        elseif internal && fn === _authored_plate_marker
            # An atomic argument is read inside the cell, where those reads
            # are checked. A lane that is a candidate is a bare name: the
            # marker's result may be that array, so it is an alias.
            atomic = _cell_array_marker_atomic(x)
            atomic === nothing || return all(enumerate(x.args[3:end])) do (i, a)
                i in atomic || !_cell_array_has(a, names) || a isa Symbol
            end
        elseif internal && (fn === Base.broadcastable || fn === Base.Broadcast.preprocess)
            return alias && _cell_array_lane(x, names)
        else
            # An entry or a shape query cannot observe the representation, so
            # it is a reader also inside an inlined recipe's source, whose
            # arguments carry the plate's lane reads.
            lane = _cell_array_lane_reads(fn, x, names)
            lane === nothing || return lane
        end
        return all(a -> _cell_array_reads(a, names; internal, authored_checks), x.args)
    elseif x.head === :if
        return _cell_array_reads(first(x.args), names; internal, authored_checks) &&
            all(a -> _cell_array_reads(a, names; alias, internal, authored_checks), x.args[2:end])
    elseif x.head === :block
        return all(enumerate(x.args)) do (i, a)
            _cell_array_reads(a, names; alias=alias && i == length(x.args), internal, authored_checks)
        end
    end
    all(a -> _cell_array_reads(a, names; internal, authored_checks), x.args)
end

function _cell_array_broadcast_reads(x, names)
    !_cell_array_has(x, names) && return true
    x isa Symbol && return x in names
    x isa Expr && x.head === :call &&
        _identical_in(_cell_array_function(x.args[1]), (Base.Broadcast.broadcasted, _native_broadcasted)) || return false
    !_cell_array_has(x.args[2], names) &&
        _all_of(a -> _cell_array_broadcast_reads(a, names), x.args[3:end])
end

# A statement whose value is one gather with one or two indices (`x[I]`,
# `A[I, k]`, `P[:, t]`), read only entry by entry, borrows its source where
# its indices allow (`_cell_array_gather`). Only a whole statement: a
# gather inside another expression keeps Julia's indexing. An index naming
# `end` or `begin` keeps it too, since that syntax means the source's own
# extent. A typed array literal `T[a, b, ...]` has the same syntax
# (`Expr(:ref, T, a, b, ...)`) but builds a vector and gathers nothing, so it
# keeps Julia's literal: the gather's generic method would splat its entries,
# and past Julia's 32-element splat limit that call dispatches at run time.
function _cell_array_statement_producer(x)
    producer = _cell_array_producer(x)
    producer === nothing || return producer
    x isa Expr && x.head === :ref && length(x.args) >= 2 || return nothing
    _cell_array_element_type(x.args[1]) && return nothing
    indices = x.args[2:end]
    _any_of(i -> Meta.isexpr(i, :...) || _cell_array_has(i, Set((:end, :begin))), indices) &&
        return nothing
    # Scalar literal positions alone read one entry, and the program's tables
    # are read whole.
    _all_of(i -> i isa Integer, indices) && return nothing
    _symbol_in(x.args[1], (:__constants__, :__callables__)) && return nothing
    Expr(:call, _cell_array_ref(:_cell_array_gather), x.args[1], indices...)
end
# Whether an indexed head names a type: the element type of a typed array
# literal, written as a type or a (qualified) global binding to one.
_cell_array_element_type(head) = head isa Type || _cell_array_function(head) isa Type
function _cell_array_producer(x)
    x isa Expr && x.head === :call || return nothing
    fn = _cell_array_function(first(x.args))
    fn === fill && return Expr(:call, _cell_array_ref(:_cell_array_fill), x.args[2:end]...)
    fn === _native_hcat && return Expr(:call, _cell_array_ref(:_cell_array_hcat),
        _runtime_map(_cell_array_child, x.args[2:end])...)
    fn === _native_broadcast_materialize && return Expr(:call,
        _cell_array_ref(:_cell_array_broadcast), _runtime_map(_cell_array_child, x.args[2:end])...)
    nothing
end
function _cell_array_child(x)
    producer = _cell_array_producer(x)
    producer === nothing || return producer
    if x isa Expr && x.head === :call &&
            _identical_in(_cell_array_function(first(x.args)), (Base.Broadcast.broadcasted, _native_broadcasted))
        return Expr(:call, x.args[1], x.args[2], _runtime_map(_cell_array_child, x.args[3:end])...)
    end
    x
end

# Bare operands following a call's function, check or marker argument.
function _cell_array_operand_names!(out, ex::Expr)
    for i in 3:length(ex.args)
        a = ex.args[i]
        a isa Symbol && push!(out, a)
    end
    out
end

# The bare names an authored argument check reads.
function _cell_array_checked_names!(out, ex::Expr)
    _identical_in(_cell_array_function(first(ex.args)), (_input_check, _cell_array_input_check)) &&
        length(ex.args) >= 3 && _cell_array_authored_check(ex.args[2]) || return out
    _cell_array_operand_names!(out, ex)
end

function _cell_array_elementwise_operands!(out, ex::Expr)
    fn = _cell_array_function(first(ex.args))
    if fn === _native_broadcasted || fn === Base.Broadcast.broadcasted || fn === _authored_plate_marker
        _cell_array_operand_names!(out, ex)
    elseif fn === _plate_vector_sum
        # The vector a cell's scalar sum reads entry by entry.
        last(ex.args) isa Symbol && push!(out, last(ex.args))
    elseif fn === Base.broadcastable && length(ex.args) == 2 && ex.args[2] isa Symbol
        # A plate over one known vector uses the vector itself as its marker.
        # Its broadcast argument still nominates a gather for the same full
        # read-only use check as a multi-operand marker.
        push!(out, ex.args[2])
    end
    out
end

# The names of `sources` that can hold an array of `aliases` whole, added to it.
function _cell_array_grow_aliases!(aliases::Set{Symbol}, sources)
    grew = true
    while grew
        grew = false
        for (lhs, rhs) in sources
            lhs in aliases && continue
            if _cell_array_aliases(rhs, aliases)
                push!(aliases, lhs); grew = true
            end
        end
    end
    aliases
end

# Whether `body` reads the arrays `aliases` name only as `_cell_array_reads`
# allows. `sources` holds each name's defining expression, calls expanded.
function _cell_array_body_reads(body, sources, repeated, aliases, recipes, authored_checks)
    valid = Ref(true)
    function check(ex)
        valid[] || return
        ex isa Expr || return
        ex.head in (:quote, :inert) && return
        guard = _cell_array_guard_call(ex)
        if guard !== nothing
            valid[] = _cell_array_guard_reads(guard, aliases, recipes)
        elseif ex.head === :(=) && length(ex.args) == 2 && ex.args[1] isa Symbol
            lhs = ex.args[1]
            # `sources` holds a name's last assignment; a name assigned
            # more than once (a plate's running total) is read here.
            # Its statement may hold a recipe's source inlined in place, as each
            # of a plate's two loop copies does: that source is what it reads.
            rhs = !_symbol_in(lhs, repeated) ? get(sources, lhs, ex.args[2]) :
                Meta.isexpr(ex.args[2], :let) ? _cell_array_expand_call(ex.args[2], recipes) :
                ex.args[2]
            valid[] = _cell_array_reads(rhs, aliases; alias=_symbol_in(lhs, aliases),
                internal=rhs === ex.args[2], authored_checks)
        elseif ex.head === :local && length(ex.args) == 1 &&
                ex.args[1] isa Expr && ex.args[1].head === :(::)
            return
        elseif ex.head in (:block, :for, :while, :let, :if)
            foreach(check, ex.args)
        else
            valid[] = _cell_array_reads(ex, aliases; internal=true, authored_checks)
        end
    end
    check(body)
    valid[]
end

# The call ahead of a plate's loop that takes the first cell's statements as
# programs (`_plate_hoist_guard_call`), as a statement or as the value of one;
# `nothing` for any other statement. The programs run inside the cell that
# makes the call and keep none of the values it passes, so an array of that
# cell does not escape through them: they are read, and rewritten, as the rest
# of the cell is, each in its own scope. An array that a program checks against
# a declared type keeps its storage: the pass rewrites no check there.
function _cell_array_guard_call(ex::Expr)
    call = ex.head === :(=) && length(ex.args) == 2 ? ex.args[2] : ex
    Meta.isexpr(call, :call) && length(call.args) >= 3 && _plate_first_cell_call(call.args[1]) &&
        call.args[2] isa _PlateProgram && call.args[3] isa _PlateProgram ? call : nothing
end

# The parameters of a guard's program that receive a value of `names`.
function _cell_array_program_names(program, call, names)
    parameters, captures = program.ast.args[1].args, call.args[4:end]
    Set{Symbol}(p for (p, a) in zip(parameters, captures) if a isa Symbol && _symbol_in(a, names))
end

# Whether assigning `rhs` to `name` can give it another value than `sources`
# holds. Copies of one loop each bind a local to the same array by its name.
_cell_array_rebinds(sources, name::Symbol, rhs) =
    _symbol_haskey(sources, name) && !(rhs isa Symbol && sources[name] === rhs)

# A program's definitions: each name's expression with calls expanded, the
# names assigned more than once, and those declared with a type.
function _cell_array_program_definitions(body, recipes)
    sources, repeated, typed = Dict{Symbol,Any}(), Set{Symbol}(), Set{Symbol}()
    _index_run_visit(body) do ex
        if ex.head === :(=) && length(ex.args) == 2 && ex.args[1] isa Symbol
            _cell_array_rebinds(sources, ex.args[1], ex.args[2]) && push!(repeated, ex.args[1])
            sources[ex.args[1]] = _cell_array_expand_call(ex.args[2], recipes)
        elseif ex.head === :local && length(ex.args) == 1 &&
                Meta.isexpr(only(ex.args), :(::)) && only(ex.args).args[1] isa Symbol
            push!(typed, only(ex.args).args[1])
        end
    end
    sources, repeated, typed
end

function _cell_array_guard_reads(call, aliases, recipes)
    all(a -> a isa Symbol || !_cell_array_has(a, aliases), call.args[4:end]) || return false
    all(call.args[2:3]) do program
        names = _cell_array_program_names(program, call, aliases)
        isempty(names) && return true
        body = program.ast.args[2]
        sources, repeated, typed = _cell_array_program_definitions(body, recipes)
        _cell_array_grow_aliases!(names, sources)
        isdisjoint(names, repeated) && isdisjoint(names, typed) &&
            _cell_array_body_reads(body, sources, repeated, names, recipes, false)
    end
end

# The guard's two programs, one call each: `map` over them infers no element
# type, so it widens its result with `similar` (construction_iteration.jl).
_cell_array_guard_programs(call, changed, recipes) = Expr(:call, call.args[1],
    _cell_array_guard_program(call.args[2], call, changed, recipes),
    _cell_array_guard_program(call.args[3], call, changed, recipes), call.args[4:end]...)

function _cell_array_guard_program(program, call, changed, recipes)
    names = _cell_array_program_names(program, call, changed)
    isempty(names) && return program
    signature, body = program.ast.args
    sources, repeated, _ = _cell_array_program_definitions(body, recipes)
    _cell_array_grow_aliases!(names, sources)
    lowered = _index_run_replace(body) do ex
        ex.head === :(=) && length(ex.args) == 2 && ex.args[1] isa Symbol || return ex
        rhs = _symbol_in(ex.args[1], repeated) ? ex.args[2] : sources[ex.args[1]]
        rhs !== ex.args[2] && _cell_array_has(rhs, names) ? Expr(:(=), ex.args[1], rhs) : ex
    end
    _PlateProgram(Expr(program.ast.head, signature, lowered), program.axes,
                  program.always_inline)
end

# `body` with each plate read of a value in `names` named `_plate_row_read` in an
# arm that runs only where `_plate_spans_axis` holds for that value. A read
# elsewhere, as in the one loop of a plate over one argument, stays as it is.
function _cell_array_row_reads(body, names)
    asked!(found, x) = Meta.isexpr(x, :&&) ? foreach(a -> asked!(found, a), x.args) :
        _index_run_call(x, GlobalRef(@__MODULE__, :_plate_spans_axis), 2) && x.args[3] isa Symbol &&
            _symbol_in(x.args[3], names) && push!(found, x.args[3])
    _index_run_replace(body) do ex
        ex.head === :if && length(ex.args) == 3 || return ex
        found = Set{Symbol}()
        asked!(found, ex.args[1])
        isempty(found) && return ex
        arm = _index_run_replace(ex.args[2]) do read
            _index_run_call(read, GlobalRef(@__MODULE__, :_plate_read), 2) && read.args[2] isa Symbol &&
                _symbol_in(read.args[2], found) ?
                Expr(:call, GlobalRef(@__MODULE__, :_plate_row_read), read.args[2], read.args[3]) : read
        end
        # A nested plate asks for its own arguments.
        Expr(:if, ex.args[1], _cell_array_row_reads(arm, names), _cell_array_row_reads(ex.args[3], names))
    end
end

# Analyze flattened native def/use, including calls whose source belongs to a
# different embedded kernel. Keep names and executable tables unchanged. A
# returned value or unknown reader makes the candidate ineligible.
function _lower_cell_arrays_native(body::Expr, recipes)
    # Effectful work can mutate an operand after its authored snapshot. Keep
    # storage in such regions instead of borrowing the operand through it.
    any(r -> r.effectful, recipes) && return body
    statements = Dict{Symbol,Expr}()
    sources = Dict{Symbol,Any}()
    declarations = Dict{Symbol,Any}()
    repeated = Set{Symbol}()
    ordered = Symbol[]
    # The names some dotted call or plate reads entry by entry: only those
    # gathers are candidates, so the per-candidate check stays off the many
    # scalar reads `x[i]` of a cell body.
    elementwise = Set{Symbol}()
    # Names a `local` declares, which can be read outside the scope of the
    # statement assigning them, and names a `let` binds (a gather's source
    # type below).
    declared = Set{Symbol}()
    letbound = Set{Symbol}()
    checked = Set{Symbol}()
    _index_run_visit(body) do ex
        if ex.head === :(=) && length(ex.args) == 2 && ex.args[1] isa Symbol
            name = ex.args[1]
            push!(ordered, name)
            _cell_array_rebinds(sources, name, ex.args[2]) && push!(repeated, name)
            statements[name] = ex
            sources[name] = _cell_array_expand_call(ex.args[2], recipes)
        elseif ex.head === :call
            _cell_array_elementwise_operands!(elementwise, ex)
            _cell_array_checked_names!(checked, ex)
        elseif ex.head === :local && length(ex.args) == 1
            typed = only(ex.args)
            typed isa Expr && typed.head === :(::) && typed.args[1] isa Symbol &&
                (declarations[typed.args[1]] = typed.args[2])
            local_name = typed isa Expr && typed.head === :(::) ? typed.args[1] : typed
            local_name isa Symbol && push!(declared, local_name)
        elseif ex.head === :let && !isempty(ex.args)
            bindings = first(ex.args)
            for b in (Meta.isexpr(bindings, :block) ? bindings.args : (bindings,))
                Meta.isexpr(b, :(=)) && b.args[1] isa Symbol && push!(letbound, b.args[1])
            end
        end
    end
    # An inlined recipe's raw statement names its `let` locals; its expanded
    # source names the values it reads.
    for source in values(sources)
        source isa Expr || continue
        _index_run_visit(source) do ex
            ex.head === :call || return
            _cell_array_elementwise_operands!(elementwise, ex)
            _cell_array_checked_names!(checked, ex)
        end
    end
    replacements = Dict{Symbol,Any}()
    changed = Set{Symbol}()
    # The names of composed broadcasts, whose plate reads can take the rows'
    # entries from the arrays inside (`_cell_array_row_reads`).
    composed = Set{Symbol}()
    # A composed gather's name => (the name bound to its source's type, the
    # source); and each of its names => that type's name (`_CellGathered`).
    gather_types = Dict{Symbol,Tuple{Symbol,Symbol}}()
    gathered = Dict{Symbol,Symbol}()
    # Consumers first: composing a concat makes its broadcast operands eligible.
    candidates = reverse(unique(ordered))
    progress = true
    while progress
        progress = false
        for name in candidates
            name in changed && continue
            producer = _cell_array_statement_producer(sources[name])
            producer === nothing && continue
            gather = _cell_array_function(first(producer.args)) === _cell_array_gather
            gather && !(name in elementwise) && continue
            aliases = _cell_array_grow_aliases!(Set([name]), sources)
            isempty(intersect(aliases, repeated)) || continue
            all(a -> !_symbol_haskey(declarations, a) ||
                    _cell_array_declarable(declarations[a]), aliases) || continue
            # An authored check reads a gather's view as the copy Julia's
            # indexing returns only when the gather borrowed it from its source
            # (`_CellGathered`), so the source must be one name, whose type is
            # bound just before the gather's statement (not a `let` binding).
            # Every name of the gather is read where that binding is visible,
            # unless a `local` declaration lets it be read outside that
            # scope; such a gather keeps its copy when a check reads it.
            source = gather ? producer.args[2] : nothing
            authored_checks = !gather || source isa Symbol &&
                !_symbol_in(name, letbound) && !any(a -> _symbol_in(a, declared), aliases)
            _cell_array_body_reads(body, sources, repeated, aliases, recipes,
                                   authored_checks) || continue
            replacements[name] = producer
            sources[name] = producer
            union!(changed, aliases)
            _cell_array_function(first(producer.args)) === _cell_array_broadcast &&
                union!(composed, aliases)
            if gather && authored_checks && !isdisjoint(aliases, checked)
                source_type = gensym(:gather_source_type)
                gather_types[name] = (source_type, source)
                foreach(a -> gathered[a] = source_type, aliases)
            end
            progress = true
        end
    end
    isempty(replacements) && return body
    lowered = _index_run_replace(body) do ex
        guard = _cell_array_guard_call(ex)
        if guard !== nothing
            any(a -> _cell_array_has(a, changed), guard.args[4:end]) || return ex
            call = _cell_array_guard_programs(guard, changed, recipes)
            return ex.head === :(=) ? Expr(:(=), ex.args[1], call) : call
        elseif ex.head === :local && length(ex.args) == 1
            typed = only(ex.args)
            typed isa Expr && typed.head === :(::) && _symbol_in(typed.args[1], changed) &&
                return Expr(:local, typed.args[1])
        elseif ex.head === :(=) && length(ex.args) == 2 && ex.args[1] isa Symbol
            lhs = ex.args[1]
            rhs = get(replacements, lhs, ex.args[2])
            # Inline the verified source of descriptor consumers. Their original
            # source closures can carry concrete array argument annotations.
            # (Only a name assigned once: `sources` holds its statement.)
            if !(_symbol_in(lhs, repeated)) && _cell_array_has(get(sources, lhs, rhs), changed)
                rhs = sources[lhs]
            end
            if _symbol_in(lhs, changed) && _symbol_haskey(declarations, lhs)
                rhs = Expr(:call, _cell_array_ref(:_cell_array_as), declarations[lhs], rhs)
            end
            rhs === ex.args[2] && return ex
            statement = Expr(:(=), lhs, rhs)
            _symbol_haskey(gather_types, lhs) || return statement
            # A checked gather binds its source's type first: the statement's
            # value stays the gather's.
            source_type, source = gather_types[lhs]
            return Expr(:block,
                Expr(:(=), source_type, Expr(:call, GlobalRef(Base, :typeof), source)), statement)
        end
        ex
    end
    lowered = _index_run_replace(lowered) do ex
        if ex.head === :call && length(ex.args) >= 3 &&
                _identical_in(_cell_array_function(first(ex.args)), (_input_check, _cell_array_input_check)) &&
                _cell_array_authored_check(ex.args[2]) &&
                any(a -> _cell_array_has(a, changed), ex.args[3:end])
            arguments = _runtime_map(ex.args[3:end]) do a
                _symbol_haskey(gathered, a) || return a
                Expr(:call, _cell_array_ref(:_cell_array_gathered), a, gathered[a])
            end
            return Expr(:call, _cell_array_ref(:_cell_array_input_check), ex.args[2], arguments...)
        elseif ex.head === :call && length(ex.args) == 2 && ex.args[2] isa Symbol &&
                _cell_array_function(first(ex.args)) === _cell_array_authored_type
            # The test of a plate's types (`_plate_runtime_guard`) reads a
            # gather as its check does.
            query = _symbol_get(sources, ex.args[2], nothing)
            Meta.isexpr(query, :call, 2) && !_symbol_in(ex.args[2], repeated) &&
                _cell_array_function(first(query.args)) === typeof &&
                query.args[2] isa Symbol && _symbol_haskey(gathered, query.args[2]) || return ex
            a = query.args[2]::Symbol
            return Expr(:call, first(ex.args), Expr(:call, first(query.args),
                Expr(:call, _cell_array_ref(:_cell_array_gathered), a, gathered[a])))
        end
        ex
    end
    # Last: the statements above are written from `sources`, the body as it came.
    _cell_array_row_reads(lowered, composed)
end
