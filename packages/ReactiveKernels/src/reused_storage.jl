# Values that are kept for later cells, steps or calls.
#
# A function may return storage that it keeps and writes over at its next call, as each
# program of `prepare_nonallocating` does and any function with a buffer of its own. Code
# that calls it again after it has read the first result is right, and so is a kernel, whose
# statements run in that order. Work moved ahead of a loop, or done at preparation, is read
# after later calls too: its value is kept as a copy, made right behind the call. The value
# of Julia's own functions is new at every call and is kept as it is.

struct _KeptOperation{F}
    f::F
end
@inline (op::_KeptOperation)(args::Vararg{Any,N}) where {N} = _owned_copy(op.f(args...))

# Whether the value of `r` may be storage of a function that it calls.
_reuses_storage(r::Recipe) = !r.effectful && !(r.op isa Union{_AuthoredPlateLike,_AuthoredScanOp}) &&
    _any_of(v -> !_holds_no_array(valtype(v)), r.outputs) && _calls_others(r)
_calls_others(r::Recipe) = _calls_others(r.op, r.source) || _any_of(_brings_function, r.inputs)
_calls_others(@nospecialize(op), source) = true
_calls_others(@nospecialize(op::Type), source) = false
_calls_others(@nospecialize(op::Function), source) =
    _is_other_function(op) && Base.moduleroot(_parentmodule(op)) !== @__MODULE__
_calls_others(op::_BoundConstant, source) = false
_calls_others(op::Union{_GuardedOp,_KeptOperation,_NoGeneratorOperation}, source) = _calls_others(getfield(op, :f), source)
_calls_others(@nospecialize(op::Union{_AuthoredPlateOp,_AuthoredScanOp}), source) = _calls_others(getfield(op, :kernel), source)
_calls_others(op::_AuthoredPlateCellOp, source) = _calls_others(op.plate, source)
_calls_others(@nospecialize(op::PreparedKernel), source) =
    !(getfield(op, :plan) isa Plan) || _any_of(_calls_others, op.plan.recipes)
_calls_others(@nospecialize(op::_KernelSourceOp), source) = !(source isa Union{Expr,Symbol}) ||
    _calls_others(_kernel_endpoint_source_module(op), _operation_captures(op), source)

# The recipes of a cell or step whose value another call there may write over: with one
# such call alone nothing does.
function _reused_recipes(p::Plan)
    found = Int[i for (i, r) in enumerate(p.recipes) if _calls_others(r)]
    length(found) > 1 || return Int[]
    filter!(i -> length(p.recipes[i].outputs) == 1 && _reuses_storage(p.recipes[i]), found)
end
# The statements of `x = value` with a copy of the value, for the emission of a loop. The copy
# is a statement of its own, for which a program without allocations keeps an array.
function _kept_statements(statement, keep::Bool, out = nothing)
    keep && Meta.isexpr(statement, :(=), 2) && (out === nothing || statement.args[1] === out) ||
        return Any[statement]
    value = gensym(:reused)
    Any[Expr(:(=), value, statement.args[2]), Expr(:(=), statement.args[1], _owned_argument(value))]
end
# The operation of `r` with a copy of its value, for preparation, which only runs it.
_kept_operation(r::Recipe) = _reuses_storage(r) ? _KeptOperation(r.op) : r.op
function _kept_recipe(r::Recipe)
    op = _kept_operation(r)
    op === r.op ? r :
        Recipe(r.id, r.inputs, r.outputs, op, r.cost, r.cse_key, r.effectful, r.source)
end
