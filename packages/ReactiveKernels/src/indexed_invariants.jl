# Reuse elementary scalar expressions across enclosing native plate cells.
# The source array is invariant and each index comes from an inner coordinate.
# Domain guards preserve lazy errors and ordinary derivatives; unsupported
# storage, singular live inputs and effectful regions retain their source loops.

# An array's element reads may mutate another input. Only ordinary storage
# recursively containing ordinary data can use values cached across those
# reads. Unknown objects keep their authored execution. Type proofs avoid
# traversing a dense vector of ordinary dense rows on every call.
_indexed_passive_type(T::Type) =
    T isa Union && all(_indexed_passive_type, Base.uniontypes(T))
_indexed_passive_type(::Type{T}) where {T<:Union{Nothing,Missing,Bool,Int8,Int16,Int32,Int64,
    Int128,UInt8,UInt16,UInt32,UInt64,UInt128,Float16,Float32,Float64,Char,Symbol,String}} = true
_indexed_passive_type(::Type{Array{T,N}}) where {T,N} = _indexed_passive_type(T)
_indexed_passive_type(::Type{BitArray{N}}) where N = true
_indexed_passive_type(::Type{CartesianIndex{N}}) where N = true
_indexed_passive_type(::Type{UnitRange{T}}) where T = _indexed_passive_type(T)
_indexed_passive_type(::Type{Base.OneTo{T}}) where T = _indexed_passive_type(T)
_indexed_passive_type(::Type{StepRange{T,S}}) where {T,S} =
    _indexed_passive_type(T) && _indexed_passive_type(S)
_indexed_passive_type(::Type{Base.TwicePrecision{T}}) where T = _indexed_passive_type(T)
_indexed_passive_type(::Type{StepRangeLen{T,R,S,L}}) where {T,R,S,L} =
    _indexed_passive_type(T) && _indexed_passive_type(R) &&
    _indexed_passive_type(S) && _indexed_passive_type(L)
_indexed_passive_type(::Type{LinRange{T,L}}) where {T,L} =
    _indexed_passive_type(T) && _indexed_passive_type(L)
_indexed_passive_type(::Type{Base.Slice{T}}) where T = _indexed_passive_type(T)
_indexed_passive_type(::Type{SubArray{T,N,P,I,L}}) where {T,N,P<:Array,I,L} =
    _indexed_passive_type(P) && _indexed_passive_type(I)
_indexed_passive_type(::Type{Base.ReshapedArray{T,N,P,MI}}) where {T,N,P<:Array,MI} =
    _indexed_passive_type(P) && _indexed_passive_type(MI)
_indexed_passive_type(::Type{Base.RefValue{T}}) where T = _indexed_passive_type(T)
# Grouping adds an ordinary vector of row indices. The ownership table is
# read only at return (_own_bound_return!), never to obtain a plate operand.
# The arrays the plate does read are checked in their own slots.
_indexed_passive_type(::Type{_CellRowOrder}) = true
_indexed_passive_type(::Type{_BoundStorage}) = true
function _indexed_passive_type(::Type{T}) where {T<:Union{Tuple,NamedTuple}}
    isconcretetype(T) && all(_indexed_passive_type, fieldtypes(T))
end
@generated function _indexed_data_safe(x::T) where T
    # A tuple may itself hold observations. Prove storage from its type and
    # emit one Boolean, never a chain of reads sized by a tuple's data extent.
    _indexed_passive_type(T)
end

function _indexed_formula_expr(formula, x)
    formula === :input && return x
    name, child = formula
    f = name === :rk_log1pexp ? GlobalRef(@__MODULE__, :rk_log1pexp) :
        name === :rk_log1pexp_nonpositive ? GlobalRef(@__MODULE__, :rk_log1pexp_nonpositive) :
        name === :log1pexp ? GlobalRef(LogExpFunctions, name) : GlobalRef(Base, name)
    Expr(:call, f, _indexed_formula_expr(child, x))
end
_indexed_formula_has(formula, target::Symbol) =
    formula isa Tuple && (first(formula) === target || _indexed_formula_has(last(formula), target))

@generated function _indexed_apply(::Val{F}, x) where F
    _indexed_formula_expr(F, :x)
end

function _indexed_formula_guard(formula, x, strict)
    formula === :input && return strict ? :(isfinite($x)) : true
    name, child = formula
    value = _indexed_formula_expr(child, x)
    guard = _indexed_formula_guard(child, x, strict)
    domain = if name === :log
        strict ? :($value > 0 && isfinite(inv($value))) : :($value >= 0 || isnan($value))
    elseif name === :log1p
        strict ? :($value > -1 && isfinite(inv(1 + $value))) : :($value >= -1 || isnan($value))
    else
        true
    end
    result = _indexed_formula_expr(formula, x)
    finite = strict ? :(isfinite($result)) : true
    :($guard && $domain && $finite)
end

@generated function _indexed_scalar_safe(::Val{F}, x::T,
                                         ::Val{Bound}) where {F,T<:Union{Float32,Float64},Bound}
    T === Float32 && (_indexed_formula_has(F, :rk_log1pexp) ||
        _indexed_formula_has(F, :rk_log1pexp_nonpositive)) && return :(false)
    _indexed_formula_guard(F, :x, !Bound)
end
_indexed_scalar_safe(formula, x, bound) = false

_indexed_safe(formula, array, bound) = false
function _indexed_safe(formula,
        array::Union{Array{Float32},Array{Float64},
                     SubArray{<:Union{Float32,Float64},<:Any,<:Array},_CellArray},
        ::Val{Bound}) where Bound
    Bound isa Bool || return false
    _cell_array_operand(array) || return false
    for x in array
        _indexed_scalar_safe(formula, x, Val(Bound)) || return false
    end
    true
end
@generated function _indexed_safe(formula, array::_CellHcat, ::Val{Bound}) where Bound
    Bound isa Tuple || return false
    tests = [:( _indexed_safe(formula, getfield(array.arguments, $i), Val($(QuoteNode(b)))) )
             for (i, b) in enumerate(Bound)]
    checks = isempty(tests) ? true : foldl((a,b) -> :($a && $b), tests)
    :(length(array.arguments) == $(length(Bound)) && $checks)
end

# The part of an array that a gather with written positions can read, as `:, 3:3`
# of `p[j, 3]`. It keeps the array's number of axes, so its table has the type
# the whole array's would have, and a written position is 1 in it. A composed
# array stays whole: its columns keep their own safety rules.
_indexed_part(array, positions...) = array
_indexed_part(array::Union{Array,SubArray}, positions...) = view(array, positions...)
_indexed_part_exists(array, positions...) = true
_indexed_part_exists(array::Union{Array,SubArray}, positions...) =
    length(positions) == ndims(array) && checkbounds(Bool, array, positions...)
_indexed_position(array, position) = position
_indexed_position(array::Union{Array,SubArray}, position) = 1
# Whether a gather's place in the array is its place in that part. A written
# position names the axis it stands at only if every other index names one axis
# too: a `CartesianIndex` can name several, or none.
_indexed_in_part(array, indices...) = _indexed_scalar_indices(indices...)
_indexed_in_part(array::Union{Array,SubArray}, indices...) =
    all(i -> i isa Base.BitInteger, indices)

function _indexed_map(formula, array)
    result = Array{eltype(array)}(undef, size(array))
    @inbounds for i in eachindex(result, array)
        result[i] = _indexed_apply(formula, array[i])
    end
    result
end

# A non-allocating program's table (`_nonallocating_program`) refills the
# buffer its lane slot keeps, as a materialized plate output does
# (`_lane_acquire`): a buffer of the table's element type and axes is
# overwritten in full, and any other allocates afresh and is kept.
function _indexed_map(formula, array, lane)
    result = _lane_acquire(lane, eltype(array), axes(array), _indexed_table, array)
    @inbounds for i in eachindex(result, array)
        result[i] = _indexed_apply(formula, array[i])
    end
    result
end
_indexed_table(array) = Array{eltype(array)}(undef, size(array))

function _indexed_formula(source, argument)
    source === argument && return :input
    source isa Expr && source.head === :call && length(source.args) == 2 || return nothing
    # A summed plate's cell calls the vector twin of a softplus; a table of
    # it holds the softplus itself.
    raw = _cell_array_function(source.args[1])
    name = if raw === rk_log1pexp || raw === _vector_rk_log1pexp
        :rk_log1pexp
    elseif raw === rk_log1pexp_nonpositive || raw === _vector_rk_log1pexp_nonpositive
        :rk_log1pexp_nonpositive
    else
        f = _vector_softplus_source(raw)
        f === (-) ? :- : f === log ? :log : f === log1p ? :log1p :
            (f === exp || f === _native_exp || f === _native_scalar_exp) ? :exp :
            f === LogExpFunctions.log1pexp ? :log1pexp : nothing
    end
    name === nothing && return nothing
    child = _indexed_formula(source.args[2], argument)
    child === nothing ? nothing : (name, child)
end
_indexed_worthwhile(f) = f isa Tuple &&
    (first(f) !== :- || _indexed_worthwhile(last(f)))

# Pull a scalar unary function through an already-authored selection. This is
# used only to recognize two formulas; no code runs until the domain guard has
# proved that both resulting tables can be evaluated safely.
function _indexed_selection(source)
    if source isa Expr && source.head === :block
        statements = filter(x -> !(x isa LineNumberNode), source.args)
        length(statements) == 1 || return nothing
        return _indexed_selection(only(statements))
    end
    if source isa Expr && source.head === :if && length(source.args) == 3
        condition = Expr(:if, source.args[1], true, false)
        return (condition, source.args[2], source.args[3])
    elseif source isa Expr && source.head === :call
        fn = _cell_array_function(source.args[1])
        fn === ifelse && length(source.args) == 4 && return Tuple(source.args[2:4])
        length(source.args) == 2 || return nothing
        selected = _indexed_selection(source.args[2])
        selected === nothing && return nothing
        condition, yes, no = selected
        return (condition, Expr(:call, source.args[1], yes), Expr(:call, source.args[1], no))
    end
    nothing
end

# Flat native branches call their condition and their two arms separately.
# Recover their original complete source through the same checked source reader
# used by array composition, retaining the exact argument expressions.
function _indexed_source(rhs, recipes)
    expanded = _cell_array_expand_call(rhs, recipes)
    expanded === rhs || return expanded
    if rhs isa Expr && rhs.head === :call
        slot = _callable_slot(first(rhs.args))
        if slot !== nothing
            op = recipes[slot].op
            # By identity: `in` would compile `==` for every operation type.
            (op === axes || op === eachindex || op === length || op === size) &&
                return Expr(:call, GlobalRef(Base, nameof(op)), rhs.args[2:end]...)
        end
    end
    rhs isa Expr && rhs.head === :if && length(rhs.args) == 3 || return rhs
    condition = rhs.args[1]
    condition isa Expr && condition.head === :call || return rhs
    reference = condition.args[1]
    reference isa Expr && reference.head === :call && length(reference.args) == 3 || return rhs
    reference.args[1] in (:getfield, GlobalRef(Core, :getfield), GlobalRef(Base, :getfield)) || return rhs
    reference.args[3] == QuoteNode(:condition) || return rhs
    slot = _callable_slot(reference.args[2])
    slot === nothing && return rhs
    recipe = recipes[slot]
    recipe.op isa _KernelSourceOp || return rhs
    branch = getfield(recipe.op, :f)
    branch isa _KernelBranch || return rhs
    indices = typeof(branch).parameters[1:3]
    arguments = Any[nothing for _ in recipe.inputs]
    assigned = falses(length(arguments))
    for (positions, call) in _zip(indices, rhs.args)
        call isa Expr && call.head === :call && length(call.args) == length(positions)+1 || return rhs
        for (position, argument) in _zip(positions, call.args[2:end])
            assigned[position] && arguments[position] != argument && return rhs
            arguments[position] = argument
            assigned[position] = true
        end
    end
    _all_of(identity, assigned) || return rhs
    source = _cell_array_source(recipe, arguments)
    source === nothing ? rhs : source
end

function _indexed_alias(x)
    x isa Symbol && return x
    x isa Expr || return nothing
    if x.head === :block
        isempty(x.args) && return nothing
        return _indexed_alias(last(x.args))
    elseif x.head === :if
        arms = Any[a for a in x.args[2:end] if !_cell_array_throws(a)]
        isempty(arms) && return nothing
        aliases = _runtime_map(_indexed_alias, arms)
        first(aliases) !== nothing && _all_of(==(first(aliases)), aliases) && return first(aliases)
    elseif x.head === :call && length(x.args) == 2 &&
            _cell_array_function(first(x.args)) === identity
        return _indexed_alias(x.args[2])
    end
    nothing
end

function _indexed_parent(name, definitions, available, seen=Set{Symbol}())
    name isa Symbol || return nothing
    name in available && return name
    name in seen && return nothing
    push!(seen, name)
    rhs = get(definitions, name, nothing)
    rhs === nothing && return nothing
    _indexed_parent(_indexed_alias(rhs), definitions, available, seen)
end

function _indexed_bound(x, definitions, recipes, seen=Set{Symbol}())
    x isa Union{Number,QuoteNode,GlobalRef,Nothing} && return true
    if x isa Symbol
        x in seen && return false
        push!(seen, x)
        return haskey(definitions, x) && _indexed_bound(definitions[x], definitions, recipes, seen)
    end
    x isa Expr || return false
    slot = _constant_slot(x)
    slot === nothing || return recipes[slot].op isa _BoundConstant
    if x.head === :call
        return _cell_array_function(first(x.args)) !== nothing &&
            all(a -> _indexed_bound(a, definitions, recipes, copy(seen)), x.args[2:end])
    end
    false
end

function _indexed_flags(name, definitions, recipes, seen=Set{Symbol}())
    _indexed_bound(name, definitions, recipes) && return true
    name isa Symbol && !(name in seen) || return false
    push!(seen, name)
    source = get(definitions, name, nothing)
    alias = _indexed_alias(source)
    alias === nothing || return _indexed_flags(alias, definitions, recipes, seen)
    if source isa Expr && source.head === :call &&
            _cell_array_function(first(source.args)) === _cell_array_hcat
        return _tuple(_indexed_flags(a, definitions, recipes, copy(seen)) for a in source.args[2:end])
    end
    false
end

function _indexed_assigned!(names, ex)
    _index_run_visit(ex) do node
        node.head === :(=) && length(node.args) == 2 && node.args[1] isa Symbol &&
            push!(names, node.args[1])
    end
    names
end

_indexed_scalar_indices(indices...) = all(i -> i isa Base.BitInteger || i isa CartesianIndex, indices)

function _indexed_mentions(x, name)
    x === name && return true
    x isa Expr && !(x.head in (:quote, :inert)) &&
        any(a -> _indexed_mentions(a, name), x.args)
end

# A position in an inner ordinal domain may be reused even when that domain's
# length varies between outer cells. An index computed from the outer cell's
# value is different: moving its table above that loop need not save any work.
# This is an optimization eligibility check, not a restriction on authored code.
function _indexed_coordinate_varies(x, outer, inner, definitions, inside,
                                   seen=Set{Symbol}())
    if x isa Symbol
        x === outer && return true
        x in inner && return false
        x in seen && return true
        haskey(definitions, x) || return x in inside
        push!(seen, x)
        return _indexed_coordinate_varies(definitions[x], outer, inner,
                                          definitions, inside, seen)
    end
    x isa Expr || return false
    x.head in (:quote, :inert) && return false
    if x.head === :block
        # Inbounds coordinate readers carry a local temporary. The same block
        # may appear at several uses, so the global single-definition map
        # deliberately excludes it; resolve its local binding here instead.
        localdefs = copy(definitions)
        _index_run_visit(x) do node
            node.head === :(=) && length(node.args) == 2 && node.args[1] isa Symbol &&
                (localdefs[node.args[1]] = node.args[2])
        end
        alias = _indexed_alias(x)
        alias === nothing || return _indexed_coordinate_varies(alias, outer, inner,
                                                               localdefs, inside, seen)
    end
    alias = _indexed_alias(x)
    alias === nothing || return _indexed_coordinate_varies(alias, outer, inner,
                                                           definitions, inside, seen)
    if x.head === :call && _identical_in(_cell_array_function(first(x.args)), (axes, eachindex, length, size))
        return false
    end
    any(a -> _indexed_coordinate_varies(a, outer, inner, definitions, inside,
                                        copy(seen)), x.args)
end

# The functions a loop's extent is computed with: queries of a shape, and the
# read of the outer cell's own value whose shape is asked for.
const _INDEXED_SHAPE_CALLS = (axes, eachindex, length, size, tuple, CartesianIndices,
    Base.OneTo, Base.broadcastable, Base.Broadcast.preprocess,
    Base.Broadcast._broadcast_getindex, _plate_read, _plate_row_read, _plate_require_axes,
    _plate_broadcast_shape, _plate_cells, _plate_simd_cells)

# A shape with as many cells as the largest of `shapes`, for a plate that combines
# them. The plate has more only where two arguments are longest along different
# axes. Shapes that do not fit raise in their own cell, not in the count.
@inline _indexed_combined_shape(shapes::Tuple) =
    (Base.OneTo(maximum(shape -> prod(map(length, shape)), shapes; init = 0)),)

# `x` written with the names bound before the loop and its variable `outer`, or
# `nothing` where anything but a query of a shape computes it.
function _indexed_shape(x, outer, definitions, available, seen=())
    if x isa Symbol
        (x === outer || x in available) && return x
        x in seen && return nothing
        haskey(definitions, x) || return nothing
        return _indexed_shape(definitions[x], outer, definitions, available, (seen..., x))
    end
    x isa Expr || return x isa Union{Number,QuoteNode,GlobalRef,Nothing} ? x : nothing
    if x.head === :block
        # A read marked in bounds holds its value in a local name.
        name = _indexed_alias(x)
        for statement in x.args
            Meta.isexpr(statement, :local, 1) && (statement = only(statement.args))
            Meta.isexpr(statement, :(=), 2) && first(statement.args) === name &&
                return _indexed_shape(last(statement.args), outer, definitions, available, seen)
        end
        return name === nothing ? nothing : _indexed_shape(name, outer, definitions, available, seen)
    end
    call = x.head === :call
    call || x.head === :tuple || return nothing
    call && !any(f -> f === _cell_array_function(first(x.args)), _INDEXED_SHAPE_CALLS) &&
        return nothing
    arguments = Any[]
    for a in x.args[(call ? 2 : 1):end]
        shape = _indexed_shape(a, outer, definitions, available, seen)
        shape === nothing && a !== nothing && return nothing
        push!(arguments, shape)
    end
    call || return Expr(:tuple, arguments...)
    f = _cell_array_function(first(x.args)) === _plate_broadcast_shape ?
        GlobalRef(@__MODULE__, :_indexed_combined_shape) : first(x.args)
    Expr(:call, f, arguments...)
end

# How often one cell of `loop` runs `statement`: the product of the lengths of
# the inner loops around it, or `nothing` where one is not known beforehand.
function _indexed_reads(loop, statement, definitions, available)
    nest = Any[]
    function visit(x)
        x === statement && return true
        x isa Expr && !(x.head in (:quote, :inert)) || return false
        inner = x.head === :for
        inner && push!(nest, Meta.isexpr(first(x.args), :(=), 2) ? last(first(x.args).args) : nothing)
        any(visit, x.args) && return true
        inner && pop!(nest)
        false
    end
    any(visit, loop.args[2].args) || return nothing
    reads = 1
    for iteration in nest
        # `@simd` splits its range: the whole of it is its argument. The macro
        # writes the function as `Base.simd_outer_range`.
        Meta.isexpr(iteration, :call, 2) && Meta.isexpr(first(iteration.args), :., 2) &&
            last(first(iteration.args).args) == QuoteNode(:simd_outer_range) &&
            (iteration = last(iteration.args))
        shape = _indexed_shape(iteration, loop.args[1].args[1], definitions, available)
        shape === nothing && return nothing
        extent = Expr(:call, GlobalRef(Base, :length), shape)
        reads = reads === 1 ? extent : Expr(:call, GlobalRef(Base, :*), reads, extent)
    end
    reads
end

# From how many reads of each entry on the table of a formula pays. An entry is
# evaluated twice, by the test and by the filling, and a read of the table is not
# free: measured on x86-64, 8 to 12 reads for a logarithm, 4 to 7 for `exp`, 3 to
# 4 for a softplus. In a composed formula the function that costs most decides.
_indexed_break_even(formula) = formula === :input ? 10 :
    min(first(formula) in (:rk_log1pexp, :rk_log1pexp_nonpositive, :log1pexp) ? 4 :
        first(formula) === :exp ? 5 : 10, _indexed_break_even(last(formula)))

# Source of a bound Int, independent of recipe numbering. The other columns
# of the outer domain can include row multiplicities. They constrain its
# axes but do not multiply the number of reads of a representative.
struct _IndexedRowTotal
    domain::Tuple{Vararg{ValueId}}
    column::Int
end

# Check the authored expression before reading a plate's kernel. Reading
# that field of an unspecialized operation boxes a copy, even on a miss.
_indexed_column_read(x) = Meta.isexpr(x, :ref, 3) && x.args[3] isa Int
function _indexed_has_column(x)
    x isa Expr && !(x.head in (:quote, :inert)) || return false
    _indexed_column_read(x) || any(_indexed_has_column, x.args)
end

# A column read alone does not justify walking the rows. Require a use
# in a scalar expression recognized by the same reader as the lowering.
function _indexed_formula_use(x, name)
    x isa Expr && !(x.head in (:quote, :inert)) || return false
    _indexed_worthwhile(_indexed_formula(x, name)) ||
        any(a -> _indexed_formula_use(a, name), x.args)
end
function _indexed_column_formula(inner::Plan)
    for read in inner.recipes
        _indexed_column_read(read.source) && length(read.outputs) == 1 || continue
        v = only(read.outputs)
        for r in inner.recipes
            any(a -> a.id == v.id, r.inputs) || continue
            source = _cell_array_source(r, Any[a.name for a in r.inputs])
            _indexed_formula_use(source, v.name) && return true
        end
    end
    false
end

# A plate over live columns between the outer rows and the gather does
# not qualify. The final check uses the lowered gather and its actual loops.
function _indexed_fixed_column(outer::Recipe)
    cell = _plate_cell_kernel(outer.op).plan::Plan
    length(cell.have) == length(outer.inputs) || return nothing
    for plate in cell.recipes
        plate.op isa _AuthoredPlateOp || continue
        domain = _fold_domain(plate)
        length(domain) == 1 || continue
        indices = get(cell.producer, canon_id(cell.graph, only(domain).id), nothing)
        indices === nothing && continue
        _kernel_operation_identity(indices) === eachindex && length(indices.inputs) == 1 ||
            continue
        pos = _nested_group_have(cell, only(indices.inputs))
        pos === nothing && continue
        _indexed_column_formula(_plate_cell_kernel(plate.op).plan) && return pos
    end
    nothing
end

# Never force an undefined row or wrap a count the early exit might have
# stopped before reaching. Only dense vectors enter this walk.
function _indexed_row_total(rows::Vector{<:Union{Vector,BitVector}})
    total = 0
    for i in eachindex(rows)
        isassigned(rows, i) || return nothing
        n = length(rows[i])
        n <= typemax(Int) - total || return nothing
        total += n
    end
    total
end

# What keeps the live counter: rows it may read more than once, rows of
# another type, an undefined row or a total that does not fit.
struct _LiveRowTotal end
(::_IndexedRowTotal)(rows, domain...) = _LiveRowTotal()
function (::_IndexedRowTotal)(rows::Vector{<:Union{Vector,BitVector}}, domain...)
    # A live or broadcast operand can change how often a row is read.
    _indexed_passive_type(typeof(rows)) &&
        all(x -> x isa Vector && length(x) == length(rows), domain) || return _LiveRowTotal()
    total = _indexed_row_total(rows)
    total === nothing ? _LiveRowTotal() : total
end

# The totals the plates in `recipes` can use, each once: its source, then the
# rows and the outer domain, all of which `isbound` accepts.
function _indexed_row_totals(g, recipes, isbound)
    totals = Tuple{_IndexedRowTotal,Vector{Value}}[]
    any(q -> q.effectful, recipes) && return totals
    for r in recipes
        r.op isa _AuthoredPlateOp && _indexed_has_column(r.source) || continue
        pos = _indexed_fixed_column(r)
        (pos === nothing || pos in _plate_atomic_positions(r.op)) && continue
        domain = Value[v for v in _fold_domain(r)]
        ids = _tuple(canon_id(g, v.id) for v in domain)
        all(isbound, ids) || continue
        column = findfirst(==(canon_id(g, r.inputs[pos].id)), ids)
        column === nothing && continue
        source = _IndexedRowTotal(ids, column)
        any(t -> first(t) === source, totals) ||
            push!(totals, (source, _push_each!(Value[r.inputs[pos]], domain)))
    end
    totals
end

# Decide once per prepared plan and leave only the sums to a binding, as
# `_partial_index_runs` does. No recipe reads a total: `_partial_boundary`
# hoists it, and the lowering finds it by its source. Plates are fused after
# the split, so the domains are those of the fused residual.
function _partial_indexed_reads(p::Plan, bound_values::Vector{Value})
    any(r -> r.op isa _AuthoredPlateOp && _indexed_has_column(r.source), p.recipes) || return p
    g = p.graph
    _, residual, known = _partial_split(p, Set(canon_id(g, v.id) for v in bound_values))
    fused = _fuse_authored_plate_chains(_partial_subplan(p, p.have, p.want, residual)).recipes
    totals = _indexed_row_totals(g, fused, in(known))
    isempty(totals) && return p
    copied, recipes, fresh = _graph_copy(g), copy(p.recipes), _FreshIds(p.recipes)
    for (source, arguments) in totals
        value = value!(copied, Symbol(first(arguments).name, :_row_total), Union{Int,_LiveRowTotal})
        push!(recipes, Recipe(fresh(), Tuple(arguments), (value,), source, 0.0, nothing, false))
    end
    _partial_subplan(Plan(copied, p.have, p.want, p.recipes, p.producer, p.cost, p.candidates),
                     p.have, p.want, recipes)
end

# Grouping replaces the rows, so a plan the inner-plate pass has changed
# counts the rows it has settled on.
function _bind_indexed_reads!(g, recipes, known, signature, fresh)
    filter!(r -> !(r.source isa _IndexedRowTotal), recipes)
    for (source, arguments) in _indexed_row_totals(g, recipes, id -> haskey(known, id))
        total = source((known[canon_id(g, v.id)] for v in arguments)...)
        push!(signature, (:indexed_row_total, total isa Int))
        total isa Int || continue
        value = value!(g, :indexed_row_total, Int)
        push!(recipes, Recipe(fresh(), (), (value,), _BoundConstant(total), 0.0, nothing,
                              false, source))
    end
end

_indexed_unary(x, f) = Meta.isexpr(x, :call, 2) &&
    _cell_array_function(first(x.args)) === f ? x.args[2] : nothing

# The rows counted by length(plate_cells(...)) must be exactly the bound
# outer rows, with one loop over eachindex(row). Reject extra factors,
# alternate domains and any name without a unique definition.
function _indexed_stored_reads(loop, reads, definitions, recipes)
    index, domain = loop.args[1].args
    cells = _indexed_unary(reads, length)
    shape = _indexed_unary(cells, _plate_simd_cells)
    shape === nothing && (shape = _indexed_unary(_indexed_unary(cells, _plate_cells),
                                                CartesianIndices))
    shapes = _indexed_unary(_indexed_unary(shape, _plate_require_axes), _indexed_combined_shape)
    Meta.isexpr(shapes, :tuple, 1) || return nothing
    indices = _indexed_unary(_indexed_unary(only(shapes.args), axes), Base.broadcastable)
    read = _indexed_unary(indices, eachindex)
    _index_run_read(read) && read.args[3] === index || return nothing
    definition(x) = x isa Symbol ? get(definitions, x, nothing) : x
    raw = read.args[2]
    prepared = definition(raw)
    if _index_run_call(prepared, GlobalRef(Base.Broadcast, :preprocess), 2)
        prepared.args[2] === nothing || return nothing
        raw = prepared.args[3]
    end
    raw isa Symbol || return nothing
    axis = _indexed_unary(_indexed_unary(domain, _plate_cells), CartesianIndices)
    outer = _indexed_unary(_indexed_unary(definition(axis), _plate_require_axes),
                           _plate_broadcast_shape)
    Meta.isexpr(outer, :tuple) || return nothing
    ids = ValueId[]
    column = nothing
    for arg in outer.args
        data = _indexed_unary(arg, axes)
        input = _indexed_unary(definition(data), Base.broadcastable)
        slot = _constant_slot(definition(input))
        slot === nothing && return nothing
        r = recipes[slot]
        r.op isa _BoundConstant && length(r.outputs) == 1 || return nothing
        push!(ids, only(r.outputs).id)
        data === raw && (column = length(ids))
    end
    column === nothing && return nothing
    source = _IndexedRowTotal(Tuple(ids), column)
    slot = findfirst(r -> r.source === source && r.op isa _BoundConstant{Int}, recipes)
    slot === nothing ? nothing : Expr(:ref, _CONSTANTS_ARG, slot)
end

_indexed_needed(entries, break_even) = Expr(:call, GlobalRef(Base, :*), break_even,
    Expr(:call, GlobalRef(Base, :length), entries))

# Whether the cells read a table's entries often enough to pay for it. The count
# stops once it suffices, so for a table that pays it looks at a part of the
# cells only.
function _indexed_enough(loop, reads, entries, break_even)
    reads === nothing && return true
    seen, needed = gensym(:indexed_reads), gensym(:indexed_needed)
    outer, domain = loop.args[1].args
    enough = Expr(:call, GlobalRef(Base, :>=), seen, needed)
    Expr(:let, Expr(:block, Expr(:(=), seen, 0),
            Expr(:(=), needed, _indexed_needed(entries, break_even))),
        Expr(:block,
            Expr(:for, Expr(:(=), outer, domain), Expr(:block,
                Expr(:(=), seen, Expr(:call, GlobalRef(Base, :+), seen, reads)),
                Expr(:if, enough, Expr(:break)))),
            enough))
end

# Replacing an assignment stops _index_run_replace before it reaches
# assignments in its arms. Use an already matched let in the unchanged arm
# only under the same scalar guard. Leave the fallback and the input tree
# alone, including any effects before a later assignment.
function _indexed_arm_reads!(transformed, replacements)
    for (parent, fast) in transformed
        original = parent.args[2]
        Meta.isexpr(original, :if, 3) && Meta.isexpr(fast, :if, 3) || continue
        fast.args[1] === original.args[1] || continue
        guard = replacements[parent].args[2].args[1]
        Meta.isexpr(guard, :call, 3) && guard.args[1] == GlobalRef(Core, :isa) &&
            guard.args[2] isa Symbol || continue
        for i in (2, 3)
            arm = fast.args[i]
            Meta.isexpr(arm, :block) && arm === original.args[i] || continue
            j = findfirst(x -> !(x isa LineNumberNode), arm.args)
            j === nothing && continue
            child = arm.args[j]
            haskey(transformed, child) || continue
            Meta.isexpr(child.args[2], :let) || continue
            nested_guard = replacements[child].args[2].args[1]
            isequal(guard, nested_guard) || continue
            block = Expr(:block, arm.args...)
            block.args[j] = Expr(:(=), child.args[1], transformed[child])
            fast = Expr(:if, fast.args...)
            fast.args[i] = block
            transformed[parent] = fast
            replacements[parent].args[2].args[2] = fast
        end
    end
    nothing
end

function _indexed_loop(loop, available, definitions, statements, recipes, data_guard,
                       lanes)
    loop.head === :for && length(loop.args) == 2 || return nothing
    binding = loop.args[1]
    binding isa Expr && binding.head === :(=) && length(binding.args) == 2 || return nothing
    iteration = binding.args[2]
    iteration isa Expr && iteration.head === :call &&
        _cell_array_function(first(iteration.args)) === _plate_cells || return nothing
    inner = Set{Symbol}()
    _index_run_visit(loop.args[2]) do x
        x.head === :for && Meta.isexpr(first(x.args), :(=), 2) &&
            first(x.args).args[1] isa Symbol && push!(inner, first(x.args).args[1])
    end
    isempty(inner) && return nothing
    inside = _indexed_assigned!(Set{Symbol}(), loop)
    available = setdiff(available, inside)
    candidates = Tuple{Symbol,Expr,Symbol}[]
    for (argument, gather) in definitions
        argument in inside || continue
        gather isa Expr && gather.head === :ref && length(gather.args) >= 2 || continue
        _any_of(i -> Meta.isexpr(i, :...), gather.args[2:end]) && continue
        root = _indexed_parent(gather.args[1], definitions, available)
        root === nothing && continue
        _any_of(i -> _indexed_coordinate_varies(i, binding.args[1], inner,
            definitions, inside), gather.args[2:end]) && continue
        push!(candidates, (argument, gather, root))
    end
    isempty(candidates) && return nothing
    replacements = IdDict{Any,Any}()
    transformed = IdDict{Any,Any}()
    gathers = Dict{Symbol,Any}()
    caches = Dict{Any,Symbol}()
    parts = Dict{Any,Any}()
    prefix = Expr(:block)
    tests = Any[]
    function cached_read(argument, gather, root, formula)
        keys = get!(gathers, argument) do
            (gather, Any[gensym(:indexed_coordinate) for _ in gather.args[2:end]], root)
        end
        # The written positions of the gather: its table holds nothing else.
        written = Any[i isa Int ? i : nothing for i in gather.args[2:end]]
        fixed = _any_of(!isnothing, written)
        positions = Any[i === nothing ? GlobalRef(Base, :(:)) : :($i:$i) for i in written]
        part = fixed ? Expr(:call, GlobalRef(@__MODULE__, :_indexed_part), root, positions...) : root
        used = get!(() -> (; part, fixed, root, positions, formulas = Set{Any}(), arguments = Symbol[]),
                    parts, _untyped((root, written)))
        push!(used.formulas, formula)
        arguments = used.arguments::Vector{Symbol}
        argument in arguments || push!(arguments, argument)
        table = get!(caches, _untyped((root, written, formula))) do
            table = gensym(:indexed_invariant)
            tag = Expr(:call, GlobalRef(Base, :Val), QuoteNode(formula))
            flags = Expr(:call, GlobalRef(Base, :Val),
                QuoteNode(_indexed_flags(root, definitions, recipes)))
            push!(tests, Expr(:call, GlobalRef(@__MODULE__, :_indexed_safe), tag, part, flags))
            build = Expr(:call, GlobalRef(@__MODULE__, :_indexed_map), tag, part)
            if lanes !== nothing
                # The program binds this name to a lane slot it owns, typed
                # from the root's static type.
                lane = gensym(:indexed_lane)
                push!(lanes, lane => root)
                push!(build.args, lane)
            end
            push!(prefix.args, Expr(:(=), table, build))
            table
        end
        # The original scalar gather proves the corresponding table access
        # is valid, in a table of a part together with `_indexed_in_part`.
        # Bind its coordinates once; retain that read and its checks.
        _inbounds_value(Expr(:ref, table, (i === nothing ? key :
            Expr(:call, GlobalRef(@__MODULE__, :_indexed_position), root, i)
            for (i, key) in _zip(written, keys[2]))...))
    end
    _index_run_visit(loop.args[2]) do statement
        statement.head === :(=) && length(statement.args) == 2 && statement.args[1] isa Symbol || return
        rhs = _indexed_source(statement.args[2], recipes)
        rewritten = rhs
        arguments = Symbol[]
        for (argument, gather, root) in candidates
            used = Ref(false)
            replacement = _index_run_replace(rewritten) do ex
                # Whole selections can use the two already-valid table
                # entries. Event-dependent surrounding arithmetic retains its
                # source control flow and only replaces eligible subexpressions.
                selection = _indexed_selection(ex)
                if selection !== nothing
                    condition, yes, no = selection
                    fy, fn = _indexed_formula(yes, argument), _indexed_formula(no, argument)
                    if fy !== nothing && fn !== nothing &&
                            (_indexed_worthwhile(fy) || _indexed_worthwhile(fn))
                        used[] = true
                        return Expr(:call, GlobalRef(Core, :ifelse), condition,
                            cached_read(argument, gather, root, fy),
                            cached_read(argument, gather, root, fn))
                    end
                end
                formula = _indexed_formula(ex, argument)
                if formula !== nothing && _indexed_worthwhile(formula)
                    used[] = true
                    return cached_read(argument, gather, root, formula)
                end
                ex
            end
            if used[]
                push!(arguments, argument)
                rewritten = replacement
            end
        end
        isempty(arguments) && return
        guards = [Expr(:call, GlobalRef(Core, :isa), argument, :(Union{Float32,Float64}))
                  for argument in arguments]
        scalar = foldl((a,b) -> Expr(:&&, a,b), guards)
        replacements[statement] = Expr(:(=), statement.args[1],
            Expr(:if, scalar, rewritten, statement.args[2]))
        transformed[statement] = rewritten
    end
    isempty(replacements) && return nothing
    _indexed_arm_reads!(transformed, replacements)
    for (argument, (gather, keys, root)) in gathers
        original = statements[argument]
        bindings = Any[Expr(:(=), key, index) for (key, index) in _zip(keys, gather.args[2:end])]
        function still_read(ex)
            ex === original && return false
            ex isa Expr && ex.head === :local && all(a -> a isa Symbol, ex.args) && return false
            haskey(transformed, ex) && return _indexed_mentions(transformed[ex], argument)
            ex === argument && return true
            ex isa Expr && !(ex.head in (:quote, :inert)) && any(still_read, ex.args)
        end
        read = Expr(:(=), argument, Expr(:ref, gather.args[1], keys...))
        partial = _any_of(i -> i isa Int, gather.args[2:end])
        scalar = partial ? Expr(:call, GlobalRef(@__MODULE__, :_indexed_in_part), root, keys...) :
            Expr(:call, GlobalRef(@__MODULE__, :_indexed_scalar_indices), keys...)
        reads_on = still_read(loop.args[2])
        if reads_on
            push!(bindings, read)
        else
            # All value uses became table reads. On the proven scalar path,
            # retain the original bounds check but avoid loading it again.
            check = Expr(:call, GlobalRef(Base, :checkbounds), gather.args[1], keys...)
            push!(bindings, Expr(:if, scalar, check, read))
        end
        # A value that is still read proves its gather scalar by its own type.
        if partial || !reads_on
            for (statement, rewritten) in transformed
                replacement = replacements[statement]
                guard = replacement.args[2].args[1]
                replacement.args[2].args[1] = _index_run_replace(guard) do ex
                    ex.head === :call && length(ex.args) == 3 &&
                        ex.args[1] == GlobalRef(Core, :isa) && ex.args[2] === argument || return ex
                    reads_on ? Expr(:&&, scalar, ex) : scalar
                end
            end
        end
        replacements[original] = Expr(:block, bindings...)
    end
    rewritten = _index_run_replace(x -> get(replacements, x, x), loop)
    push!(prefix.args, rewritten)
    # The reads are counted before an entry is tested, so a table that does not
    # pay costs no more than its count.
    before = Any[]
    for used in values(parts)
        used.fixed && push!(before,
            Expr(:call, GlobalRef(@__MODULE__, :_indexed_part_exists), used.root, used.positions...))
        # Names known to be Symbols: NLopt extends the `==` that looks up any other key.
        counts = Any[_indexed_reads(loop, statements[a], definitions, available)
                     for a in used.arguments::Vector{Symbol}]
        reads = _any_of(isnothing, counts) ? nothing :
            foldl((a, b) -> Expr(:call, GlobalRef(Base, :+), a, b), counts)
        threshold = sum(_indexed_break_even, used.formulas)
        stored = nothing
        if used.fixed && length(used.arguments) == 1
            gather = definitions[only(used.arguments)]
            if _indexed_column_read(gather)
                stored = _indexed_stored_reads(loop, reads, definitions, recipes)
            end
        end
        enough = stored === nothing ? _indexed_enough(loop, reads, used.part, threshold) :
            Expr(:call, GlobalRef(Base, :>=), stored, _indexed_needed(used.part, threshold))
        enough === true || push!(before, enough)
    end
    guard = foldl((a,b) -> Expr(:&&, a,b), Any[before; tests])
    # At least two outer iterations can reuse a table. The loop and storage
    # sizes remain runtime values; no input length enters emitted syntax.
    domain = loop.args[1].args[2]
    guard = :($(GlobalRef(Base, :length))($domain) > 1 && $data_guard && $guard)
    Expr(:if, guard, prefix, loop)
end

# `lanes`, when a vector, collects one free name per table, paired with the
# table's root; the caller binds each name to a lane slot it keeps across
# calls (`_nonallocating_program`). With `nothing`, every call allocates its
# tables.
# The table describes the graph, not this pass's executable types. Keeping its
# tuple length in the recursive walkers compiled them again for every model.
Base.@nospecializeinfer _lower_indexed_invariants(ast::Expr, @nospecialize(recipes); lanes = nothing) =
    _lower_indexed_invariants(ast, _append_items!(Recipe[], recipes); lanes)

function _lower_indexed_invariants(ast::Expr, recipes::Vector{Recipe}; lanes = nothing)
    any(r -> r.effectful, recipes) && return ast
    definitions = Dict{Symbol,Any}()
    statements = Dict{Symbol,Expr}()
    repeated = Set{Symbol}()
    _index_run_visit(ast) do ex
        ex.head === :(=) && length(ex.args) == 2 && ex.args[1] isa Symbol || return
        lhs = ex.args[1]
        _symbol_haskey(definitions, lhs) && push!(repeated, lhs)
        definitions[lhs] = _indexed_source(ex.args[2], recipes)
        statements[lhs] = ex
    end
    for name in repeated
        delete!(definitions, name)
        delete!(statements, name)
    end
    # `bound` holds the names bound before the node being rewritten: the
    # arguments, then each plain assignment that precedes it in an enclosing
    # node. Only a loop reads them (`_indexed_loop`), as a set made for it; a
    # node drops its own assignments when it returns. A copy of the set at
    # every node made this pass quadratic in the program's size.
    bound = Symbol[]
    function rewrite(ex)
        ex isa Expr || return ex
        ex.head in (:quote, :inert) && return ex
        if ex.head === :for
            replacement = _indexed_loop(ex, Set{Symbol}(bound), definitions, statements,
                                        recipes, data_guard, lanes)
            replacement === nothing || return replacement
        end
        depth = length(bound)
        args = Any[]
        for child in ex.args
            push!(args, rewrite(child))
            if child isa Expr && child.head === :(=) && child.args[1] isa Symbol
                push!(bound, child.args[1])
            end
        end
        resize!(bound, depth)
        Expr(ex.head, args...)
    end
    available = Set{Symbol}()
    if ast.head === :function && ast.args[1] isa Expr && ast.args[1].head === :tuple
        for argument in ast.args[1].args
            argument isa Symbol && push!(available, argument)
            argument isa Expr && argument.head === :(::) && argument.args[1] isa Symbol &&
                push!(available, argument.args[1])
        end
    end
    data = sort!(collect(setdiff(available, Set((:__callables__,)))); by=string)
    data_guard = Expr(:call, GlobalRef(@__MODULE__, :_indexed_data_safe), Expr(:tuple,data...))
    append!(bound, available)
    rewrite(ast)
end
