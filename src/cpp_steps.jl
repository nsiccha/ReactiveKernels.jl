# A plan recipe that computes a vector with a dotted expression, and whose one
# reader is the next recipe, a `vcat` whose last dotted operand reads that
# vector (the step vector `w` of `z = vcat(0, .-(cumsum(w) .+ j .* w))`),
# computes no array of its own in portable C++: the reader computes each entry
# inside its fill loop, once per index, and a `cumsum` of it as a running sum
# there (snag `cpp-1d-vector-op-1c364436`).
#
# Julia computes the vector before its reader, so its axis check and each
# entry's errors come first. The reader's other code sets none: its operands
# other than the dotted one are names, numbers and `zero`/`one` of a type,
# and its loop's code outside the vector's entries is checked to set no error
# (`_cpp_may_set_error`). The fused loop runs only where every array it reads
# has the vector's length and any running `cumsum` fits in one block of
# Julia's pairwise sum (`cumsum_into`); the lengths are read
# with no error (`rk_cpp::quiet_length`). Elsewhere, the vector is computed
# first, into an array of its own, and the reader runs as before.

# The vector, untranslated: its dotted expression over the values that were
# its recipe's inputs, and its type.
struct _CppLazyArray
    broadcast::_CppBroadcast
    T::Type
end
# `cumsum` of a lazy vector inside its reader's loop (`_cpp_cumsum_deferred`).
struct _CppRunningSum
    array::_CppLazyArray
end

_cpp_value(ctx, ::_CppLazyArray) = _cpp_error(ctx,
    "internal: a step vector that no array holds reached an operand outside its reader's loop")
_cpp_value(ctx, ::_CppRunningSum) = _cpp_error(ctx,
    "internal: a running cumsum reached an operand outside its reader's loop")
_cpp_broadcast_arrays!(ctx, arrays, ::Union{_CppLazyArray,_CppRunningSum}) = nothing

# A call of the reader's recorded source takes the vector's runtime operands
# as parameters (`_cpp_lift`, as a function's captures are).
_cpp_lift(x::_CppLazyArray, captured) = _CppLazyArray(_cpp_lift_operands(x.broadcast, captured), x.T)
function _cpp_lift_operands(b::_CppBroadcast, captured)
    _CppBroadcast(_cpp_lift(b.f, captured), Any[_cpp_lift_operand(a, captured) for a in b.args])
end
function _cpp_lift_operand(a::_CppValue, captured)
    _cpp_is_runtime(a) || return a
    push!(captured, :step_operand => a)
    _CppCapture(length(captured))
end
_cpp_lift_operand(a::_CppBroadcastScalar, captured) = _CppBroadcastScalar(_cpp_lift_operand(a.value, captured))
_cpp_lift_operand(a::_CppBroadcast, captured) = _cpp_lift_operands(a, captured)
_cpp_lift_operand(a, captured) = _cpp_lift(a, captured)
_cpp_unlift(x::_CppLazyArray, bound) = _CppLazyArray(_cpp_unlift_operands(x.broadcast, bound), x.T)
_cpp_unlift_operands(b::_CppBroadcast, bound) =
    _CppBroadcast(_cpp_unlift(b.f, bound), Any[_cpp_unlift_operand(a, bound) for a in b.args])
_cpp_unlift_operand(a::_CppBroadcastScalar, bound) = _CppBroadcastScalar(_cpp_unlift_operand(a.value, bound))
_cpp_unlift_operand(a::_CppBroadcast, bound) = _cpp_unlift_operands(a, bound)
_cpp_unlift_operand(a, bound) = _cpp_unlift(a, bound)

# Whether a stable rewrite (`_cpp_stable_recipe`) applies to `recipe`.
function _cpp_stable_applies(scope, plan, recipe, args)
    _simplify() || return false
    view = _stable_view(recipe)
    view === nothing && return false
    _stable_rewrite(scope, plan, view, recipe.inputs, args; alone = !(recipe.op isa Function)) !== nothing
end

# The generated body a source recipe lowers (`_cpp_source_call`), with its
# formals, captures and module, or `nothing` for one lowered otherwise.
function _cpp_step_body(recipe)
    op = recipe.op
    op isa _KernelSourceOp || return nothing
    f = op.f isa Union{_KernelSplit,_KernelReduction} ? op.f.call : op.f
    f isa _KernelSource && getfield(f, :companion) !== nothing || return nothing
    params, body, captures = Emission.operation_body((m...) -> throw(CppEmissionError(string(m...))), f, recipe.source)
    mod = _kernel_endpoint_source_module(f)
    body = _stable_spliced_body(body, params, captures, mod)
    length(params) == length(recipe.inputs) || return nothing
    (; params, body, captures, mod)
end

# Whether the generated body `body` reads its formal `p` only as a step
# vector its `vcat` computes in its loop: `vcat(a..., materialize(tree), b...)`
# whose operands other than the dotted one are names other than `p`, numbers
# and `zero`/`one` of a type or of a name's element type, and whose tree reads
# `p` at the loop's index or as `cumsum(p)`, and otherwise only names and
# numbers.
function _cpp_reads_step(body, p::Symbol)
    Meta.isexpr(body, :call) && length(body.args) >= 2 || return false
    body.args[1] in (GlobalRef(ReactiveKernels, :_native_vcat), GlobalRef(Base, :vcat)) || return false
    xs = @view body.args[2:end]
    k = _cpp_lazy_operand(vcat, xs)
    k > 0 || return false
    for (i, x) in enumerate(xs)
        i == k || _cpp_constant_operand(x, p) || return false
    end
    tree = xs[k].args[2]
    _cpp_step_tree(tree, p) && _cpp_mentions(tree, (p,))
end
_cpp_constant_operand(x, p) = x isa Number || (x isa Symbol && x !== p) ||
    Meta.isexpr(x, :call, 2) && x.args[1] in (GlobalRef(Base, :zero), GlobalRef(Base, :one)) &&
        (x.args[2] isa Type || Meta.isexpr(x.args[2], :call, 2) &&
         x.args[2].args[1] == GlobalRef(Base, :eltype) && x.args[2].args[2] isa Symbol)
function _cpp_step_tree(ex, p)
    _cpp_is_broadcasted(ex) || return false
    _cpp_mentions(ex.args[2], (p,)) && return false
    all(@view ex.args[3:end]) do a
        a isa Symbol || a isa Number || _cpp_step_tree(a, p) ||
            Meta.isexpr(a, :call, 2) && a.args[1] == GlobalRef(Base, :cumsum) && a.args[2] === p
    end
end

# Recipe `k` of `plan` as a step vector (`_CppLazyArray`), or `nothing`: its
# value is a vector of numbers that a dotted expression computes, which only
# the next recipe reads, once, as a step vector (`_cpp_reads_step`). Its
# operands' storage is then read in that recipe's loop, so none passes on.
function _cpp_step_recipe(ctx, scope, plan, k, args, reads, pending, first_cell)
    _cpp_is_portable(ctx) && first_cell === nothing && k < length(plan.recipes) || return nothing
    recipe, next = plan.recipes[k], plan.recipes[k+1]
    length(recipe.outputs) == 1 || return nothing
    id = canon_id(plan.graph, only(recipe.outputs).id)
    get(reads, id, 0) == 1 || return nothing
    position = findall(v -> canon_id(plan.graph, v.id) == id, next.inputs)
    length(position) == 1 || return nothing
    any(c -> any(a -> a isa Value && canon_id(plan.graph, a.id) == id, c.args), pending) && return nothing
    all(a -> a isa _CppValue, args) || return nothing
    recipe.op isa _KernelSourceOp && !(recipe.op.f isa _KernelBranch) || return nothing
    next.op isa _KernelSourceOp && !(next.op.f isa _KernelBranch) || return nothing
    _cpp_stable_applies(scope, plan, recipe, args) && return nothing
    source = _cpp_step_body(recipe)
    source === nothing && return nothing
    _cpp_is_materialized(source.body) && _cpp_is_broadcasted(source.body.args[2]) || return nothing
    reader = _cpp_step_body(next)
    reader !== nothing && _cpp_reads_step(reader.body, reader.params[only(position)]) || return nothing
    child = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}(zip(source.params, args)),
                            mod = source.mod, captures = source.captures)
    tree = _cpp_expr(child, source.body.args[2])
    append!(ctx.lines, child.lines)
    foreach(a -> _cpp_end_expiry!(ctx, a), args)
    tree isa _CppBroadcast || return _cpp_materialize(ctx, tree)
    # The entry type, from one cell lowered aside.
    cells = _cpp_broadcast_cells(_cpp_subcontext(ctx), tree)
    cells.rank == 1 && cells.value.T in _CPP_SCALAR_TYPES ||
        return _cpp_materialize(ctx, tree)
    _CppLazyArray(tree, Vector{cells.value.T})
end

# Before recipe `recipe` reads a step vector: unless it computes it in its own
# loop (the next recipe of `_cpp_step_recipe`, where no stable rewrite
# applies), the vector is computed here, into a local of its own, as the
# recipe that made it would have.
function _cpp_read_steps!(ctx, scope, plan, recipe, args, values)
    for (j, a) in enumerate(args)
        a isa _CppLazyArray || continue
        reader = _cpp_stable_applies(scope, plan, recipe, args) ? nothing : _cpp_step_body(recipe)
        reader !== nothing && _cpp_reads_step(reader.body, reader.params[j]) && continue
        value = _cpp_value(ctx, _cpp_materialize(ctx, a.broadcast))
        input = recipe.inputs[j]
        name = _cpp_name!(ctx, input.name)
        _cpp_line!(ctx, "auto " * name * " = " * value.code * ";")
        _cpp_pass_storage!(ctx, value.code, name, true)
        args[j] = values[canon_id(plan.graph, input.id)] = _CppValue(name, value.T, value.owned)
    end
end

# The step vector and running sums that a broadcast tree reads.
_cpp_steps!(steps, x) = steps
_cpp_steps!(steps, x::_CppLazyArray) = (any(s -> s === x, steps) || push!(steps, x); steps)
_cpp_steps!(steps, x::_CppRunningSum) = _cpp_steps!(steps, x.array)
_cpp_steps!(steps, x::_CppBroadcast) = (foreach(a -> _cpp_steps!(steps, a), x.args); steps)
_cpp_has_step(x) = !isempty(_cpp_steps!(Any[], x))
_cpp_has_running(x) = x isa _CppRunningSum || x isa _CppBroadcast && any(_cpp_has_running, x.args)
# `x` with each step vector replaced by `entry` and each running sum by `sum`.
_cpp_step_replaced(x, entry, sum) = x
_cpp_step_replaced(::_CppLazyArray, entry, sum) = entry
_cpp_step_replaced(::_CppRunningSum, entry, sum) = sum
_cpp_step_replaced(x::_CppBroadcast, entry, sum) =
    _CppBroadcast(x.f, Any[_cpp_step_replaced(a, entry, sum) for a in x.args])

# `vcat` of `args`, whose dotted operand `args[lazy]` reads a step vector:
# under the condition above, the loop that fills that operand's block computes
# the vector's entries; otherwise, and wherever that loop's own code could set
# an error, the vector is computed first, into an array of its own.
function _cpp_cat_steps(ctx, op, args, lazy)
    tree = args[lazy]
    steps = _cpp_steps!(Any[], tree)
    length(steps) == 1 || _cpp_error(ctx, "internal: a vcat operand reads more than one step vector")
    step = only(steps)
    whole = _cpp_subcontext(ctx)
    fused = op === :vcat ? _cpp_fused_cat(whole, args, lazy, step) : nothing
    # The vector first, then `vcat` as Julia computes it.
    computed = _cpp_value(whole, _cpp_materialize(whole, step.broadcast))
    name = _cpp_name!(ctx, :step)
    _cpp_line!(whole, "auto $name = $(computed.code);")
    array = _CppValue(name, step.T, true)
    sum = _cpp_has_running(tree) ? _cpp_cumsum_deferred(whole, Any[array]) : nothing
    sum === nothing && _cpp_has_running(tree) && _cpp_error(ctx, "internal: a running cumsum has no deferred form")
    unfused = Any[args...]
    unfused[lazy] = _cpp_step_replaced(tree, array, sum)
    value = _cpp_value(whole, _cpp_cat(whole, op, unfused))
    _cpp_line!(whole, "return $(value.code);")
    fused === nothing || (whole.lines = vcat(fused, whole.lines))
    T = Vector{eltype(value.T)}
    _cpp_new_array(ctx, whole.lines, T)
end

# The fused branch's lines, `if (<condition>) { return <vcat>; }`, or `nothing`.
function _cpp_fused_cat(ctx, args, lazy, step)
    tree = args[lazy]
    arrays = Any[]
    _cpp_broadcast_arrays!(ctx, arrays, step.broadcast)
    _cpp_broadcast_arrays!(ctx, arrays, tree)
    !isempty(arrays) && all(_cpp_in_range_vector, arrays) || return nothing
    # A deferred sum gets its storage once, in the branch that computes the vector first.
    any(a -> haskey(ctx.ownership.deferred, a.code), arrays) && return nothing
    T = eltype(step.T)
    running = _cpp_has_running(tree)
    running && !(T in (Float64, Float32)) && return nothing
    type = _cpp_array_element(ctx, T)
    n = _cpp_name!(ctx, :step_length)
    first_sum, partial = _cpp_name!(ctx, :step_first), _cpp_name!(ctx, :step_partial)
    setup = running ? ["$type $first_sum = $type{};", "$type $partial = -$type{};"] : String[]
    clean = Ref(true)
    cells = _cpp_broadcast_cells(ctx, arrays, :broadcast) do cell, indices, _
        i = only(indices)
        axis = Any[_CppAxisIndex(i, true)]
        computed = _cpp_value(cell, _cpp_broadcast_element(cell, step.broadcast, axis))
        entry = _cpp_name!(cell, :step_entry)
        _cpp_line!(cell, "const $type $entry = static_cast<$type>($(computed.code));")
        mark = length(cell.lines)
        sum = nothing
        if running
            sum = _cpp_name!(cell, :step_sum)
            _cpp_line!(cell, "if ($i == 1) $first_sum = $entry; else $partial += $entry;")
            _cpp_line!(cell, "const $type $sum = $i == 1 ? $first_sum : $first_sum + $partial;")
            sum = _CppValue(sum, T)
        end
        value = _cpp_value(cell, _cpp_broadcast_element(cell, _cpp_step_replaced(tree, _CppValue(entry, T), sum), axis))
        clean[] = !any(_cpp_may_set_error, @view cell.lines[mark+1:end]) && !_cpp_may_set_error(value.code)
        value
    end
    clean[] || return nothing
    value = _cpp_cat(ctx, :vcat, args; fused = (; cells, n, setup))
    value === nothing && return nothing
    lengths = ["rk_cpp::quiet_length($(a.code))" for a in arrays]
    limit = running ? " && $n <= $_CPP_CUMSUM_BLOCK_SIZE" : ""
    condition = "$n >= 0$limit" * join((" && $l == $n" for l in Iterators.drop(lengths, 1)))
    String["const int64_t $n = $(first(lengths));", "if ($condition) {", "return $(value.code);", "}"]
end
