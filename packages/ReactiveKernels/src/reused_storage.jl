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
# The same where the operands decide it.
struct _AskedOperation{F}
    f::F
end
(op::_AskedOperation)(args...) =
    (x = op.f(args...); _any_of(a -> _is_other_function(a), args) ? _owned_copy(x) : x)

# Whether the value of `r` may be storage of a function that it calls.
_reuses_storage(r::Recipe) = !r.effectful && !(r.op isa Union{_AuthoredPlateLike,_AuthoredScanOp}) &&
    _any_of(v -> !_holds_no_array(valtype(v)), r.outputs) && _calls_others(r)
_calls_others(r::Recipe) = _calls_others(r.op, r.source) || _any_of(_brings_function, r.inputs)
_calls_others(@nospecialize(op), source) = true
_calls_others(@nospecialize(op::Type), source) = false
_calls_others(@nospecialize(op::Function), source) =
    _is_other_function(op) && Base.moduleroot(_parentmodule(op)) !== @__MODULE__
_calls_others(op::_BoundConstant, source) = false
_calls_others(op::Union{_GuardedOp,_KeptOperation,_AskedOperation,_NoGeneratorOperation}, source) = _calls_others(getfield(op, :f), source)
_calls_others(@nospecialize(op::Union{_AuthoredPlateOp,_AuthoredScanOp}), source) = _calls_others(getfield(op, :kernel), source)
_calls_others(op::_AuthoredPlateCellOp, source) = _calls_others(op.plate, source)
_calls_others(@nospecialize(op::PreparedKernel), source) =
    !(getfield(op, :plan) isa Plan) || _any_of(_calls_others, op.plan.recipes)
_calls_others(@nospecialize(op::_KernelSourceOp), source) = !(source isa Union{Expr,Symbol}) ||
    _calls_others(_kernel_endpoint_source_module(op), _operation_captures(op), source)


# The inputs of `r`, by position, that it hands to a function of Julia, as `g` in `map(g, (w,))`
# and `w |> g`, and whose type is not known here: inside a cell or step that is every input,
# whatever type the kernel declares. The program knows their types and decides
# (`_owned_copy_beside`).
function _asked_inputs(r::Recipe)
    asked = Int[i for (i, v) in enumerate(r.inputs) if valtype(v) === Any]
    isempty(asked) && return asked
    p = _called_plan(r.op)
    p === nothing || return _any_of(_may_call_given, p.recipes) ? asked : empty!(asked)
    r.source isa Expr || return r.source isa Symbol ? empty!(asked) : asked
    given = _handed_on!(Set{Symbol}(), r.source)
    isempty(given) && return empty!(asked)
    names = _recipe_source_names(r)
    filter!(i -> names[i] in given, asked)
end
_may_call_given(r::Recipe) = _calls_others(r) || !isempty(_asked_inputs(r))
_called_plan(@nospecialize(op)) = nothing
_called_plan(@nospecialize(op::PreparedKernel)) = (p = getfield(op, :plan); p isa Plan ? p : nothing)
_called_plan(@nospecialize(op::Union{_AuthoredPlateOp,_AuthoredScanOp})) = _called_plan(getfield(op, :kernel))
_called_plan(op::_AuthoredPlateCellOp) = _called_plan(op.plate)
# Functions of Julia that call nothing they are given. A name that is missing here costs a
# question that the compiler answers, never a wrong value.
const _CALL_NOTHING = (:+, :-, :*, :/, :\, :^, ://, :%, :!, :&, :|, :(==), :(!=), :(===), :(!==), :<, :<=, :>, :>=, :(:),
    :adjoint, :transpose, Symbol("'"), :getindex, :view, :size, :axes, :length, :eachindex, :reshape, :vec, :hcat, :vcat,
    :hvcat, :dot, :min, :max, :muladd, :clamp, :ifelse, :zeros, :ones, :fill, :copy, :similar, :zero, :one, :float, :inv,
    :exp, :log, :sqrt, :abs, :abs2, :sin, :cos, :tan, :tanh, :sinh, :cosh, :log1p, :expm1, :sign, :isfinite, :isnan)
# These call their first of two arguments. The one that they are given alone holds numbers.
const _REDUCE_ONE = (:sum, :prod, :maximum, :minimum, :any, :all, :count)
# The names that `ex` hands to a call of another function than those.
function _handed_on!(names::Set{Symbol}, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return names
    if Meta.isexpr(ex, :call) || _cell_dotted_call(ex)
        given = ex.head === :call ? view(ex.args, 2:length(ex.args)) : (ex.args[2]::Expr).args
        callee = _kernel_split_callee_name(ex.args[1])
        callee isa Symbol && startswith(String(callee), ".") && (callee = Symbol(String(callee)[2:end]))
        alone = length(given) == 1 || length(given) == 2 && Meta.isexpr(first(given), :parameters)
        harmless = _symbol_in(callee, _CALL_NOTHING) || alone && _symbol_in(callee, _REDUCE_ONE)
        harmless || foreach(a -> _kernel_collect_symbols!(names, a), given)
    end
    foreach(a -> _handed_on!(names, a), ex.args)
    names
end
# `x`, computed from `operands`: a copy if one of them may be a function that writes over it at its
# next call, by their types. For numbers, arrays of them and Julia's functions it is `x` itself, and
# the compiler leaves nothing of the question.
@inline _owned_copy_beside(x, operands::Vararg{Any,N}) where {N} =
    _brings_functions(operands...) ? _owned_copy(x) : x
@generated _brings_functions(operands::Vararg{Any,N}) where {N} = _any_of(_may_call_others, operands)

# How a loop keeps the value of `r` for later cells or steps: `false` as it is, `true` as a copy, or
# the positions of the inputs that decide it.
function _kept_form(r::Recipe)
    _reuses_storage(r) && return true
    !r.effectful && !(r.op isa Union{_AuthoredPlateLike,_AuthoredScanOp}) &&
        _any_of(v -> !_holds_no_array(valtype(v)), r.outputs) || return false
    asked = _asked_inputs(r)
    isempty(asked) ? false : asked
end
_kept_form(r::Recipe, args) = (form = _kept_form(r); form isa Bool ? form : Any[args[i] for i in form])
# The recipes of a cell or step whose value another call there may write over, with the form in which
# each is kept: with one such call alone nothing does.
function _reused_recipes(p::Plan)
    reused = Dict{Int,Union{Bool,Vector{Int}}}()
    calls = 0
    for r in p.recipes
        _may_call_given(r) && (calls += 1)
    end
    calls > 1 || return reused
    for (i, r) in enumerate(p.recipes)
        length(r.outputs) == 1 || continue
        form = _kept_form(r)
        form === false || (reused[i] = form)
    end
    reused
end
# The statements of `x = value` with a copy of the value, for the emission of a loop. The copy
# is a statement of its own, for which a program without allocations keeps an array. `keep` is
# `false`, `true` or the operands that decide it.
function _kept_statements(statement, keep::Union{Bool,Vector{Any}}, out = nothing)
    keep !== false && Meta.isexpr(statement, :(=), 2) && (out === nothing || statement.args[1] === out) ||
        return Any[statement]
    value = gensym(:reused)
    kept = keep === true ? _owned_argument(value) :
        Expr(:call, GlobalRef(@__MODULE__, :_owned_copy_beside), value, keep...)
    Any[Expr(:(=), value, statement.args[2]), Expr(:(=), statement.args[1], kept)]
end
# The operation of `r` with a copy of its value, for preparation, which only runs it.
_kept_operation(r::Recipe) = (form = _kept_form(r);
    form === true ? _KeptOperation(r.op) : form === false ? r.op : _AskedOperation(r.op))
function _kept_recipe(r::Recipe)
    op = _kept_operation(r)
    op === r.op ? r :
        Recipe(r.id, r.inputs, r.outputs, op, r.cost, r.cse_key, r.effectful, r.source)
end
