# Describe the complete scalar reduction. Only a reducer with a known identity
# and permission to reassociate its cells enters the streamed plate lowering.
# In particular, a user-defined binary function or a left fold keeps its call.
_plate_counted_fold(f) = false

# Membership is the permission to reassociate. An additive pass can multiply
# a cell by its frequency and combine partial sums with +. A logarithmic
# reduction combines partials in log space and scales mass, not log values.
# Keep an authored seed separate from the algebra's empty value: it can
# change the accumulator's element type even when its value is zero.
function _plate_fold_algebra(reducer, init = nothing)
    if reducer === LogExpFunctions.logsumexp
        return (; reducer, combine = _tie_exact_logaddexp, empty = _plate_empty_logsumexp, init)
    end
    (; reducer, combine = (+), empty = zero, init)
end

# A compiler-owned source operation can close over a local with the same name
# as a constant module binding. In that case the binding cannot prove what
# the recipe calls. The same check applies to a mapper and a binary operator.
function _plate_fold_binding(op::_KernelSourceOp, ex, names)
    mod = op.mod
    _kernel_constant_callable(mod, ex) || return nothing
    root = ex isa Expr ? first(ex.args) : ex
    (root in names || root in _source_capture_names(op.f)) && return nothing
    ex isa GlobalRef ? getglobal(ex.mod, ex.name) : _kernel_resolve_binding(mod, ex)
end

function _plate_fold_description(r::Recipe)
    r.effectful && return nothing
    length(r.inputs) == 1 && length(r.outputs) == 1 || return nothing
    op = _kernel_operation_identity(r)
    if op === sum || op === LogExpFunctions.logsumexp || _plate_counted_fold(op)
        return _plate_fold_algebra(op)
    end
    op isa _KernelSourceOp || return nothing
    ex = r.source
    Meta.isexpr(ex, :call) && length(ex.args) >= 2 || return nothing
    names = _recipe_source_names(r)
    last(ex.args) === only(names) || return nothing
    resolve(arg) = _plate_fold_binding(op, arg, names)
    _plate_fold_call(ex, resolve)
end

function _plate_fold_call(ex, resolve)
    f = resolve(first(ex.args))
    if (f === LogExpFunctions.logsumexp || _plate_counted_fold(f)) && length(ex.args) == 2
        return _plate_fold_algebra(f)
    end
    (f === sum || f === reduce || f === mapreduce) || return nothing
    i = 2
    init = nothing
    if Meta.isexpr(ex.args[i], :parameters, 1)
        kw = only(ex.args[i].args)
        Meta.isexpr(kw, :kw, 2) && first(kw.args) === :init || return nothing
        seed = last(kw.args)
        seed isa Union{Integer,Float16,Float32,Float64} || return nothing
        init = Some(seed)
        i += 1
    end
    last_op = length(ex.args) - 1
    if f === mapreduce || (f === sum && i == last_op)
        i <= last_op && resolve(ex.args[i]) === identity || return nothing
        i += 1
    end
    if f !== sum
        i == last_op && resolve(ex.args[i]) === (+) || return nothing
        i += 1
    end
    i == length(ex.args) || return nothing
    _plate_fold_algebra(f === sum ? sum : (+), init)
end

# The cell result is a fact about the plate, independent of the number of
# rows. A declared result is also available before any binding or exemplar.
function _fold_port_type(p, v)
    producer = get(p.producer, canon_id(p.graph, v.id), nothing)
    producer !== nothing && producer.op isa _BoundConstant ?
        typeof(producer.op.value) : valtype(v)
end

function _fold_cell_type(p, plate)
    op = plate.op
    declared = valtype(only(op.kernel.plan.want))
    isconcretetype(declared) && return declared
    atomic = _plate_atomic(op)
    types = Any[_plate_cell_value_type(_fold_port_type(p, v), i in atomic) for (i, v) in pairs(plate.inputs)]
    all(_concrete_value_type, types) || return Any
    Base.promote_op(op.kernel, types...)
end

# Count the original broadcast domain. A partition or grouping may change
# the number of cells its own sum visits. Its denominator must still be the
# original length, including zero and all axes.
_plate_fold_count(args::Vararg{Any,N}) where {N} =
    length(CartesianIndices(_plate_broadcast_shape(map(axes, args))))

# dot traverses equal-length arrays in storage order, even when their ranks
# differ. Validate the weight length before adjoining it as a plate operand:
# ordinary broadcasting would accept an incorrect singleton.
@inline function _plate_fold_weights(weights, domain::Vararg{Any,N}) where {N}
    shape = _plate_broadcast_shape(map(axes, domain))
    length(weights) == length(CartesianIndices(shape)) || throw(DimensionMismatch(
        "dot product requires two arrays of equal length"))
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
        # Keep effectful cells at their authored position and any pointwise
        # value needed by a plan input check available to that check.
        any(q -> q.effectful, plate.op.kernel.plan.recipes) && continue
        any(q -> q.effectful, @view p.recipes[findfirst(==(plate), p.recipes):findfirst(==(r), p.recipes)]) && continue
        any(c -> any(v -> v isa Value && canon_id(p.graph, v.id) == id, c.args), p.checks) && continue
        W = _fold_port_type(p, weight)
        W <: Array && eltype(W) in (Float32, Float64) || continue
        T = _fold_cell_type(p, plate)
        T in (Float32, Float64) || continue
        # Folding the weight into this cell changes its stored value. A
        # separately requested or read pointwise output keeps the original.
        any(v -> canon_id(p.graph, v.id) == id, p.want) && continue
        any(q -> q !== r && any(v -> canon_id(p.graph, v.id) == id, q.inputs),
            p.recipes) && continue
        # Dense, one-based axes match reshape's linear traversal. Array
        # subtypes may provide a different dot product or index order.
        domain = _fold_domain(plate)
        all(v -> _fold_port_type(p, v) <: Union{Array, Number}, domain) || continue
        return (; plate, T = promote_type(T, eltype(W)), weight, W, counted = false)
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

function _additive_plate_fold(p, r)
    length(r.inputs) == 2 && return _weighted_plate_fold(p, r)
    length(r.inputs) == 1 || return nothing
    # The existing lowering already consumes a direct sum.
    _kernel_operation_identity(r) === sum && return nothing
    input = only(r.inputs)
    plate = get(p.producer, canon_id(p.graph, input.id), nothing)
    plate !== nothing && plate.op isa _AuthoredPlateOp || return nothing
    fold = _plate_fold_description(r)
    fold === nothing && return nothing
    fold.combine === (+) || return nothing
    counted = _plate_counted_fold(fold.reducer)
    T = fold.reducer === sum && fold.init === nothing ? Any : _fold_cell_type(p, plate)
    same_step = _plate_fold_matches_sum(fold, T) || counted && T in (Float16, Float32, Float64)
    same_step ? (; plate, T, counted) : nothing
end

# Express an additive fold as the sum the row passes consume. A final
# division stays outside their count-times-cell and sum-of-partials algebra.
function _normalize_plate_folds(p::Plan)
    any(r -> r.op isa _AuthoredPlateOp, p.recipes) || return p
    rewrites = [(i, fold) for (i, r) in pairs(p.recipes)
                for fold in (_additive_plate_fold(p, r),) if fold !== nothing]
    isempty(rewrites) && return p
    old = p.graph
    g = Graph(copy(old.values), copy(old.recipes), copy(old.producers),
              copy(old.aliases), old.version, nothing, copy(old.checks))
    recipes = Recipe[]
    # A weight may be produced after its plate. Emit that plate at the
    # reduction, where both operands are available and no earlier reader
    # needs its cells.
    weighted = Set(f.plate.id for (_, f) in rewrites if haskey(f, :weight))
    replacements = Dict(rewrites)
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
                _plate_fold_weights, 0.0, nothing, false))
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
    _partial_subplan(template, p.have, p.want, recipes)
end
