# Describe the complete scalar reduction. Only a reducer with a known identity
# and permission to reassociate its cells enters the streamed plate lowering.
# In particular, a user-defined binary function or a left fold keeps its call.
_plate_counted_fold(f) = false

# A fixed tuple of requested reductions, with one accumulator per distinct
# fold. Selecting several outputs is structural; the number of cells remains
# a runtime loop extent.
struct _PlateFolds{F} end
(f::_PlateFolds{F})(xs) where {F} = map(g -> g(xs), F)
struct _PlateTotals{T}
    parts::T
end
struct _PlateTotalPart{I} end
(::_PlateTotalPart{I})(parts) where {I} = getfield(parts, I)
_plate_fold_ref(f::_PlateFolds) = QuoteNode(f)
@inline _fold_seed(f, ::Type{T}, marker) where {T} = _plate_total_seed(f, T, marker)
@inline _fold_seed(::typeof(sum), ::Type{T}, marker) where {T} = _plate_total_seed(T, marker)
@inline _fold_add(f, total, x) = _plate_total_add(f, total, x)
@inline _fold_add(::typeof(sum), total, x) = _plate_total_add(total, x)
@inline _plate_total_seed(::_PlateFolds{F}, ::Type{T}, marker) where {F,T} =
    _PlateTotals(map(f -> _fold_seed(f, T, marker), F))
@inline _plate_total_add(::_PlateFolds{F}, t::_PlateTotals, x) where {F} =
    _PlateTotals(map((f, part) -> _fold_add(f, part, x), F, t.parts))
@inline _plate_total_value(t::_PlateTotals) = map(_plate_total_value, t.parts)
# A plate over scalar operands only has one cell (Julia's zero-axis
# broadcast), and each requested reduction is of that cell: finish every part
# with its own fold, not the tuple of all parts with each.
@inline _plate_finish_total(::Nothing, t::_PlateTotals, ::_PlateFolds{F}) where {F} =
    map((f, part) -> _plate_finish_total(nothing, part, f), F, t.parts)

# Normalization may reassociate these folds. An additive pass can multiply a
# cell by its frequency and add partial sums. A logarithmic reduction scales
# the exponential mass. An authored seed can change the accumulator type
# even when its value is zero.
function _plate_fold_algebra(reducer, init = nothing)
    if reducer === LogExpFunctions.logsumexp
        return (; reducer, combine = _tie_exact_logaddexp, empty = _plate_empty_logsumexp,
                 multiplicity = :mass, init)
    end
    (; reducer, combine = (+), empty = zero, multiplicity = :cell, init)
end

function _plate_fold_algebra(reducer::_PlateFolds{F}, init = nothing) where {F}
    parts = map(_plate_fold_algebra, F)
    (; reducer, combine = map(p -> p.combine, parts), empty = map(p -> p.empty, parts),
       multiplicity = :separate, init)
end

# A compiler-owned source operation can close over a local with the same name
# as a constant module binding. In that case the binding cannot prove what
# the recipe calls. The same check applies to a mapper and a binary operator.
function _plate_fold_binding(op::_KernelSourceOp, ex, names)
    mod = op.mod
    _kernel_constant_callable(mod, ex) || return nothing
    root = ex isa Expr ? first(ex.args) : ex
    root isa Symbol && (root in names || root in _source_capture_names(op.f)) &&
        return nothing
    ex isa GlobalRef ? getglobal(ex.mod, ex.name) : _kernel_resolve_binding(mod, ex)
end

function _plate_fold_description(r::Recipe, array_input = Returns(false))
    r.effectful && return nothing
    length(r.inputs) == 1 && length(r.outputs) == 1 || return nothing
    op = _kernel_operation_identity(r)
    if op === sum || op === LogExpFunctions.logsumexp || op isa _PlateFolds || _runtime_call(_plate_counted_fold, op)::Bool
        return _plate_fold_algebra(op)
    end
    # The optional sum producer of a port that also has a direct formula
    # (`duplicate_cells.jl`) is that sum when the planner selects it.
    op === _grouped_sum && return _plate_fold_algebra(sum)
    op isa _KernelSourceOp || return nothing
    ex = r.source
    Meta.isexpr(ex, :call) && length(ex.args) >= 2 || return nothing
    names = _recipe_source_names(r)
    last(ex.args) === only(names) || return nothing
    resolve(arg) = _plate_fold_binding(op, arg, names)
    _plate_fold_call(ex, resolve; resolved_recipe = true, array_input)
end

function _plate_fold_call(ex, resolve; resolved_recipe = false, array_input = Returns(false))
    f = resolve(first(ex.args))
    if f === LogExpFunctions.logsumexp && length(ex.args) == 2
        return _plate_fold_algebra(f)
    end
    counted = _runtime_call(_plate_counted_fold, f)::Bool
    (counted || f === sum || f === reduce || f === mapreduce) || return nothing
    i = 2
    init = nothing
    if Meta.isexpr(ex.args[i], :parameters)
        dims = false
        for kw in ex.args[i].args
            Meta.isexpr(kw, :kw, 2) || return nothing
            name, value = kw.args
            if name === :init && !counted && init === nothing
                value isa Union{Integer,Float16,Float32,Float64} || return nothing
                init = Some(value)
            elseif name === :dims && !dims
                # Only the array methods take dims. A zero-axis plate can
                # produce a scalar, where even dims=: must keep its error.
                resolve(value) === (:) && array_input() || return nothing
                dims = true
            else
                return nothing
            end
        end
        i += 1
    end
    last_op = length(ex.args) - 1
    # The authoring pass can share a nested fold across occurrences before
    # captures are known. A local mapper can shadow a module constant. Only
    # admit the mapped mean once the recipe proves the mapper binding.
    if counted && i == last_op && !resolved_recipe
        return nothing
    end
    if f === mapreduce || ((f === sum || counted) && i == last_op)
        i <= last_op && resolve(ex.args[i]) === identity || return nothing
        i += 1
    end
    if f === reduce || f === mapreduce
        i == last_op && resolve(ex.args[i]) === (+) || return nothing
        i += 1
    end
    i == length(ex.args) || return nothing
    _plate_fold_algebra(counted || f === sum ? f : (+), init)
end

# The cell result is a fact about the plate, independent of the number of
# rows. A declared result is also available before any binding or exemplar.
function _fold_port_type(p, v)
    producer = get(p.producer, canon_id(p.graph, v.id), nothing)
    producer !== nothing && producer.op isa _BoundConstant ?
        typeof(producer.op.value) : valtype(v)
end

_fold_cell_type(p::Plan, plate) = _fold_cell_type(v -> _fold_port_type(p, v), plate)

function _fold_cell_type(type_of, plate)
    op = plate.op
    declared = valtype(only(op.kernel.plan.want))
    isconcretetype(declared) && return declared
    atomic = _plate_atomic(op)
    types = Any[_plate_cell_value_type(type_of(v), i in atomic) for (i, v) in pairs(plate.inputs)]
    _all_of(_concrete_value_type, types) || return Any
    Base.promote_op(op.kernel, types...)
end

# Whether the typed local that holds a plate's array changes its cells, as
# `cells::Vector{Float64} = plate(...)` changes integer cells. A reduction of
# that array reads the converted cells, so it cannot run in the plate's own
# loop. Cells whose type is not known before the call count as unchanged.
_plate_output_converts(p::Plan, plate) = _plate_output_converts(v -> _fold_port_type(p, v), plate)
function _plate_output_converts(type_of, plate)
    E = first(_declared_array_layout(_assigned_type(plate, only(plate.outputs))))
    E === nothing && return false
    T = _fold_cell_type(type_of, plate)
    T !== Any && T !== E
end

# Whether the typed local that holds a plate's array can hold its cells times
# a row count, as grouped rows store them: `over::Vector{Bool} = plate(...)`
# cannot hold the 3 of three equal rows, nor an `Int32` array every product.
# A floating-point array holds the product as it holds the cells.
function _plate_output_holds_counts(type_of, plate)
    E = first(_declared_array_layout(_assigned_type(plate, only(plate.outputs))))
    (E === nothing || E <: AbstractFloat) && return true
    _cell_multiplicity_type(_fold_cell_type(type_of, plate)) === E
end

# Count the original broadcast domain. A partition or grouping may change
# the number of cells its own sum visits. Its denominator must still be the
# original length, including zero and all axes.
_plate_fold_count(args::Vararg{Any,N}) where {N} =
    length(CartesianIndices(_plate_broadcast_shape(map(axes, args))))

# dot traverses equal-length arrays in storage order, even when their ranks
# differ. Validate the weight length before adjoining it as a plate operand:
# ordinary broadcasting would accept an incorrect singleton.
struct _PlateFoldWeights{First} end
@inline function (::_PlateFoldWeights{First})(weights, domain::Vararg{Any,N}) where {First,N}
    shape = _plate_broadcast_shape(map(axes, domain))
    n, m = length(weights), length(CartesianIndices(shape))
    if n != m
        a, b = First ? (n, m) : (m, n)
        throw(DimensionMismatch("dot product arguments have lengths $a and $b"))
    end
    axes(weights) == shape ? weights : reshape(weights, map(length, shape))
end

_fold_domain(plate) = Tuple(v for (i, v) in pairs(plate.inputs) if !(i in _plate_atomic(plate.op)))

function _weighted_plate_fold(p, r)
    r.effectful && return nothing
    _kernel_operation_identity(r) === dot && length(r.outputs) == 1 || return nothing
    for (input, weight) in (r.inputs, reverse(r.inputs))
        id = canon_id(p.graph, input.id)
        canon_id(p.graph, weight.id) == id && continue
        plate = get(p.producer, id, nothing)
        plate !== nothing && plate.op isa _AuthoredPlateOp || continue
        _plate_output_converts(p, plate) && continue
        # Keep effectful cells at their authored position and any pointwise
        # value needed by a plan input check available to that check.
        _any_of(q -> q.effectful, plate.op.kernel.plan.recipes) && continue
        _any_of(q -> q.effectful, @view p.recipes[findfirst(==(plate), p.recipes):findfirst(==(r), p.recipes)]) && continue
        _any_of(c -> _any_of(v -> v isa Value && canon_id(p.graph, v.id) == id, c.args), p.checks) && continue
        W = _fold_port_type(p, weight)
        W <: Array && eltype(W) in (Float32, Float64) || continue
        T = _fold_cell_type(p, plate)
        T in (Float32, Float64) || continue
        # Folding the weight into this cell changes its stored value. A
        # separately requested or read pointwise output keeps the original.
        _any_of(v -> canon_id(p.graph, v.id) == id, p.want) && continue
        _any_of(q -> q !== r && _any_of(v -> canon_id(p.graph, v.id) == id, q.inputs),
            p.recipes) && continue
        # Dense, one-based axes match reshape's linear traversal. Array
        # subtypes may provide a different dot product or index order.
        domain = _fold_domain(plate)
        all(v -> _fold_port_type(p, v) <: Union{Array, Number}, domain) || continue
        isempty(domain) && continue
        return (; plate, T = promote_type(T, eltype(W)), weight, W,
                 weights_first = first(r.inputs) === weight, counted = false)
    end
    nothing
end

# Whether a fold can use the sum passes, including their accumulator type.
# Sum widens narrow integers. reduce(+) keeps their width, and mean promotes
# integer cells before adding. A supplied neutral seed also fixes its type.
function _plate_fold_matches_sum(fold, T)
    fold.combine === (+) || return false
    if fold.init !== nothing
        init = something(fold.init)
        typeof(init) === T && init === fold.empty(T) || return false
        fold.reducer === sum && typeof(Base.reduce_empty(Base.add_sum, T)) !== T && return false
    end
    fold.reducer === sum || fold.reducer === (+) &&
        T in (Float16, Float32, Float64, Int, UInt, Int128, UInt128)
end

# How a source target may lower recipe `r` of `p` that reduces a plate it holds
# as a whole array with entries `T`: `:sum`, `:mean` (the sum over the count),
# or `nothing`, where the reduction stays as written.
function _plate_array_fold(p, r, T)
    length(r.inputs) == 1 || return nothing
    plate = get(p.producer, canon_id(p.graph, only(r.inputs).id), nothing)
    plate !== nothing && _is_authored_plate_op(plate.op) || return nothing
    fold = _plate_fold_description(r)
    fold === nothing && return nothing
    T === Float64 && _runtime_call(_plate_counted_fold, fold.reducer)::Bool && return :mean
    _plate_fold_matches_sum(fold, T) ? :sum : nothing
end

function _additive_plate_fold(p, r)
    length(r.inputs) == 2 && return _weighted_plate_fold(p, r)
    length(r.inputs) == 1 || return nothing
    # The existing lowering already consumes a direct sum.
    _kernel_operation_identity(r) === sum && return nothing
    input = only(r.inputs)
    plate = get(p.producer, canon_id(p.graph, input.id), nothing)
    plate !== nothing && plate.op isa _AuthoredPlateOp || return nothing
    _plate_output_converts(p, plate) && return nothing
    function array_input()
        types = map(v -> _fold_port_type(p, v), plate.inputs)
        _plate_contract_output_type(plate.op, types) <: Array{<:Number}
    end
    fold = _plate_fold_description(r, array_input)
    fold === nothing && return nothing
    fold.combine === (+) || return nothing
    counted = _runtime_call(_plate_counted_fold, fold.reducer)::Bool
    T = fold.reducer === sum && fold.init === nothing ? Any : _fold_cell_type(p, plate)
    same_step = _plate_fold_matches_sum(fold, T) || counted && T in (Float16, Float32, Float64)
    same_step ? (; plate, T, counted) : nothing
end

# Express an additive fold as the sum the row passes consume. A final
# division stays outside their count-times-cell and sum-of-partials algebra.
function _normalize_plate_folds(p::Plan)
    _any_of(r -> r.op isa _AuthoredPlateOp, p.recipes) || return p
    # Native cell and bind-time passes read the selected inner plans, too.
    # Rebuild only a cell whose plan changed, leaving the authored plan
    # available to backend translators and other public queries.
    nested = nothing
    for (i, r) in pairs(p.recipes)
        op = r.op
        op isa _AuthoredPlateOp || continue
        inner = op.kernel.plan
        normalized = _normalize_plate_folds(inner)
        normalized === inner && continue
        kernel = _prepare(normalized, _lower_with_ops(normalized; inline_embedded = false)...)
        replacement = _AuthoredPlateOp{typeof(kernel),_plate_atomic(op)}(kernel, op.axis_checks)
        nested === nothing && (nested = copy(p.recipes))
        nested[i] = Recipe(r.id, r.inputs, r.outputs, replacement, r.cost, nothing, r.effectful, r.source)
    end
    nested === nothing || (p = _partial_subplan(p, p.have, p.want, nested))
    # Filled by a loop: a fold's type is unknown to inference, and a
    # comprehension would widen its result with `similar`, which other packages
    # extend (`construction_iteration.jl`).
    replacements = Dict{Int,Any}()
    weighted = Set{Int}()
    for (i, r) in pairs(p.recipes)
        fold = _additive_plate_fold(p, r)
        fold === nothing && continue
        replacements[i] = fold
        haskey(fold, :weight) && push!(weighted, fold.plate.id::Int)
    end
    isempty(replacements) && return _share_plate_totals(p)
    old = p.graph
    g = Graph(copy(old.values), copy(old.recipes), copy(old.producers),
              copy(old.aliases), old.version, nothing, copy(old.checks))
    recipes = Recipe[]
    # A weight may be produced after its plate. Emit that plate at the
    # reduction, where both operands are available and no earlier reader
    # needs its cells (`weighted`).
    fresh = minimum(r.id for r in p.recipes) - 1
    for (i, r) in pairs(p.recipes)
        r.id in weighted && continue
        fold = get(replacements, i, nothing)
        if fold === nothing
            push!(recipes, r)
            continue
        end
        plate = fold.plate
        input = only(plate.outputs)
        output = only(r.outputs)
        domain = _fold_domain(plate)
        if haskey(fold, :weight)
            lanes = value!(g, Symbol(input.name, :_weights), Any)
            push!(recipes, Recipe(fresh, (fold.weight, domain...), (lanes,),
                _PlateFoldWeights{fold.weights_first}(), 0.0, nothing, false))
            fresh -= 1
            op = _weighted_cell_kernel(plate.op, :cell_weight, eltype(fold.W), *, fold.T)
            input = value!(g, Symbol(input.name, :_weighted), Any)
            push!(recipes, Recipe(plate.id, (plate.inputs..., lanes), (input,), op,
                plate.cost, nothing, false, plate.source))
        end
        total = fold.counted ? value!(g, Symbol(output.name, :_sum), fold.T) : output
        push!(recipes, Recipe(fold.counted ? fresh : r.id, (input,), (total,), sum,
            r.cost, nothing, false, Expr(:call, :sum, input.name)))
        if fold.counted
            count = value!(g, Symbol(output.name, :_count), Int)
            f = length(domain) == 1 ? length : _plate_fold_count
            push!(recipes, Recipe(fresh-1, domain, (count,), f, 0.0, nothing, false))
            push!(recipes, Recipe(r.id, (total, count), (output,), /, 0.0, nothing, false,
                Expr(:call, :/, total.name, count.name)))
            fresh -= 2
        end
    end
    template = Plan(g, p.have, p.want, p.recipes, p.producer, p.cost, p.candidates)
    _share_plate_totals(_partial_subplan(template, p.have, p.want, recipes))
end

# Grouping keeps the numeric pointwise result for each representative. Its
# positive frequency scales that cell's exponential mass in the same fold.
function _plate_repeated_logsumexp(values::AbstractVector{T}, counts::AbstractVector{Int}) where {T}
    s = _plate_total_seed(LogExpFunctions.logsumexp, T, values)
    @inbounds for i in eachindex(values, counts)
        s = _plate_logsum_step(s, values[i], counts[i])
    end
    _plate_total_value(s)
end

# Lower identical reductions once and return each distinct total from the
# same traversal. The separate recipe for each named answer keeps the
# caller's own declared type and position in the selected plan.
function _share_plate_totals(p)
    readers = Dict{ValueId,Vector{Tuple{Int,Any}}}()
    for (i, r) in pairs(p.recipes)
        length(r.inputs) == 1 || continue
        id = canon_id(p.graph, only(r.inputs).id)
        plate = get(p.producer, id, nothing)
        plate !== nothing && plate.op isa _AuthoredPlateOp || continue
        fold = _plate_total_consumer_fold(r)
        fold === nothing || push!(get!(readers, id, Tuple{Int,Any}[]), (i, fold))
    end
    filter!(entry -> length(last(entry)) > 1, readers)
    isempty(readers) && return p
    g = p.graph
    g = Graph(copy(g.values), copy(g.recipes), copy(g.producers), copy(g.aliases),
              g.version, nothing, copy(g.checks))
    replacements = Dict{Int,Vector{Recipe}}()
    fresh = minimum(r.id for r in p.recipes) - 1
    for group in sort!(collect(values(readers)); by = g -> first(first(g)))
        folds = _tuple(unique(Any[last(x) for x in group]))
        input = only(p.recipes[first(first(group))].inputs)
        shared = value!(g, Symbol(input.name, :_totals), Any)
        op = length(folds) == 1 ? only(folds) : _PlateFolds{folds}()
        for (i, f) in group
            r = p.recipes[i]
            select = length(folds) == 1 ? identity : _PlateTotalPart{findfirst(==(f), folds)}()
            replacements[i] = [Recipe(r.id, (shared,), r.outputs, select, r.cost, nothing, false)]
        end
        pushfirst!(replacements[first(first(group))],
            Recipe(fresh, (input,), (shared,), op, 0.0, nothing, false))
        fresh -= 1
    end
    recipes = Recipe[]
    for (i, r) in pairs(p.recipes)
        haskey(replacements, i) ? append!(recipes, replacements[i]) : push!(recipes, r)
    end
    template = Plan(g, p.have, p.want, p.recipes, p.producer, p.cost, p.candidates)
    _partial_subplan(template, p.have, p.want, recipes)
end
