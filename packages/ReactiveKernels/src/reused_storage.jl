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
@inline (op::_AskedOperation)(args::Vararg{Any,N}) where {N} =
    _owned_copy_beside(op.f(args...), args...)

# `f` makes its own array but its entries can be such arrays.
struct _KeptEntries{F}
    f::F
end
@inline (op::_KeptEntries)(args::Vararg{Any,N}) where {N} = _owned_entries(op.f(args...))

# These operations give a value of their own, whatever they call.
const _OwnValue = Union{_AuthoredPlateLike,_AuthoredScanOp,_SharedCall,_PositionSharedEntry,_KeptOperation,_AskedOperation,_BindingCall}
_kernel_ignore_throw_op(op::_KeptOperation) = _KeptOperation(_kernel_ignore_throw_op(op.f))
_kernel_ignore_throw_op(op::_AskedOperation) = _AskedOperation(_kernel_ignore_throw_op(op.f))
_calls_others(r::Recipe) = _calls_others(r.op, r.source) || _any_of(_brings_function, _items(r.inputs))
_calls_others(@nospecialize(op), source) = true
_calls_others(@nospecialize(op::Type), source) = false
_calls_others(@nospecialize(op::Function), source) = _calls_out(op)
_calls_others(op::_BoundConstant, source) = false
_calls_others(op::Union{_GuardedOp,_KeptOperation,_AskedOperation,_NoGeneratorOperation,_IgnoredThrowFunction}, source) = _calls_others(getfield(op, :f), source)
_calls_others(@nospecialize(op::Union{_AuthoredPlateOp,_AuthoredScanOp}), source) = _calls_others(getfield(op, :kernel), source)
_calls_others(op::_AuthoredPlateCellOp, source) = _calls_others(op.plate, source)
# Cells share the copy that such a call makes (`_kept_call`); to read an entry of it calls nothing.
_calls_others(@nospecialize(op::_SharedCall), source) = getfield(op, :f) isa Union{_KeptOperation,_AskedOperation}
_calls_others(op::_PositionSharedEntry, source) = false
_calls_others(@nospecialize(op::PreparedKernel), source) =
    !(getfield(op, :plan) isa Plan) || _any_of(_calls_others, op.plan.recipes)
_calls_others(@nospecialize(op::_KernelSourceOp), source) = !(source isa Union{Expr,Symbol}) ||
    _calls_others(_kernel_endpoint_source_module(op), _operation_captures(op), source)


# The inputs of `r`, by position, that it hands to a function of Julia, as `g` in `map(g, (w,))`
# and `w |> g`, and whose type is not known here: inside a cell or step that is every input,
# whatever type the kernel declares. The program knows their types and decides
# (`_owned_copy_beside`).
function _asked_inputs(r::Recipe)
    asked = Int[i for (i, v) in enumerate(_items(r.inputs)) if valtype(v) === Any]
    isempty(asked) && return asked
    r.op isa Union{_SharedCall,_PositionSharedEntry} && return empty!(asked)
    r.op isa Function && _symbol_in(nameof(r.op), _CALL_NOTHING_ALONE) && return empty!(asked)
    p = _called_plan(r.op)
    p === nothing || return _any_of(_may_call_given, p.recipes) ? asked : empty!(asked)
    r.source isa Expr || return r.source isa Symbol ? empty!(asked) : asked
    names = _recipe_source_names(r)
    given = _given_names(r.source, names)
    # An operation that is a function of Julia has the names of that function's parameters, as `x` and
    # `f` for the arm of a branch that starts with `w |> g`. A name that the source does not have says nothing.
    read = _source_symbols!(Set{Symbol}(), r.source)
    filter!(i -> names[i] in given || !(names[i] in read), asked)
end
# Those of `names`, which stand for values, that `ex` hands to a function or calls: all of them where
# it hands on a local of its own, which can be any, as `h` in `let h = g; map(h, xs); end`.
function _given_names(ex, names::Vector{Symbol})
    own = _local_symbols!(Set{Symbol}(), ex)
    given = _handed_on!(Set{Symbol}(), ex, union(own, names))
    _any_of(n -> n in given, setdiff(own, names)) ? Set{Symbol}(names) : intersect!(given, names)
end
_may_call_given(r::Recipe) = _calls_others(r) || !isempty(_asked_inputs(r))
_called_plan(@nospecialize(op)) = nothing
_called_plan(@nospecialize(op::PreparedKernel)) = (p = getfield(op, :plan); p isa Plan ? p : nothing)
_called_plan(@nospecialize(op::Union{_AuthoredPlateOp,_AuthoredScanOp})) = _called_plan(getfield(op, :kernel))
_called_plan(op::_AuthoredPlateCellOp) = _called_plan(op.plate)
# Functions whose dotted call gives numbers and arrays of them, and other functions that call nothing they
# are given, first those that give no entry of it back either: a dotted call collects a generator, which
# calls its function, and `vec.(xs)` holds what that gives. A name that is missing here costs a
# question that the compiler answers, never a wrong value.
const _GIVE_NUMBERS = (:+, :-, :*, :/, :\, :^, ://, :%, :!, :&, :|, :(==), :(===), :(!=), :(!==), :<, :<=, :>, :>=,
    :muladd, :inv, :exp, :log, :sqrt, :abs, :abs2, :sin, :cos, :tan, :tanh, :sinh, :cosh, :log1p, :expm1, :sign,
    :isfinite, :isnan, :log2, :log10, :exp2, :exp10, :logistic, :logit, :log1pexp, :log1mexp, :loggamma)
const _CALL_NOTHING = (_GIVE_NUMBERS..., :(:), :min, :max, :clamp, :getindex, :size, :axes, :length, :eachindex, :hcat,
    :vcat, :hvcat, :dot, :ifelse, :zeros, :ones, :fill, :similar, :zero, :one)
const _CALL_NOTHING_ALONE = (_CALL_NOTHING..., :identity, :adjoint, :transpose, Symbol("'"), :view, :reshape, :vec, :float)
# The names that `ex` hands to a call of another function than those, or runs through as a loop does,
# and the names of values (`own`) that it calls, whatever function of Julia has the same name.
# `sum(xs)` counts too: `xs` can be a generator.
function _handed_on!(names::Set{Symbol}, ex, own::Set{Symbol})
    ex isa Expr && !(ex.head in (:quote, :inert)) || return names
    if Meta.isexpr(ex, :call) || _cell_dotted_call(ex)
        callee = _undotted_callee(ex)
        called = _symbol_in(callee, own)
        called && push!(names, callee)
        !called && _symbol_in(callee, Meta.isexpr(ex, :call) ? _CALL_NOTHING_ALONE : _CALL_NOTHING) ||
            foreach(a -> _kernel_collect_symbols!(names, a), ex.head === :call ? view(ex.args, 2:length(ex.args)) :
                                                             (ex.args[2]::Expr).args)
    elseif Meta.isexpr(ex, (:generator, :for))
        foreach(a -> _kernel_collect_symbols!(names, a), ex.head === :for ? view(ex.args, 1:1) : view(ex.args, 2:length(ex.args)))
    elseif Meta.isexpr(ex, :...) || Meta.isexpr(ex, :(=), 2) && Meta.isexpr(ex.args[1], (:tuple, :parameters))
        _kernel_collect_symbols!(names, last(ex.args))
    end
    foreach(a -> _handed_on!(names, a, own), ex.args)
    names
end
# `+` for `a .+ b` and `a + b`, `f` for `f.(x)` and `f(x)`.
function _undotted_callee(ex::Expr)
    callee = _kernel_split_callee_name(ex.args[1])
    callee isa Symbol && startswith(String(callee), ".") ? Symbol(String(callee)[2:end]) : callee
end
# `x`, computed from `operands`: a copy if one of them may be a function that writes over it at its
# next call, by their types. For numbers, arrays of them and Julia's functions it is `x` itself, and
# the compiler leaves nothing of the question.
@inline _owned_copy_beside(x, operands::Vararg{Any,N}) where {N} =
    _brings_functions(operands...) ? _owned_copy(x) : x
@generated _brings_functions(operands::Vararg{Any,N}) where {N} = _any_of(_may_call_others, operands)
# `x`, an array of its own whose entries may be such arrays: a copy, or `x` itself where they are numbers.
@inline _owned_entries(x) = _holds_no_arrays(x) ? x : _owned_copy(x)
@generated _holds_no_arrays(x) = _holds_no_array(eltype(x))
# `x`, what a dotted call gives: such an array of its own where one of `operands` has an axis, and else what
# the function gave, as in `f.(Ref(y))`.
@inline _owned_beside_axes(x, operands::Vararg{Any,N}) where {N} = _have_axis(operands...) ? _owned_entries(x) : _owned_copy(x)
_has_axis(@nospecialize(T)) = T <: AbstractArray && typeintersect(T, AbstractArray{<:Any,0}) === Union{}
@generated _have_axis(operands::Vararg{Any,N}) where {N} = _any_of(_has_axis, operands)

# How a loop keeps the value of `r` for later cells or steps: `false` as it is, `true` as a copy, or
# the positions of the inputs that decide it, and none of them where the entries of the value do.
function _kept_form(r::Recipe)
    others = _calls_others(r)
    _kept_form(r, others, others ? Int[] : _asked_inputs(r))
end
function _kept_form(r::Recipe, others::Bool, asked::Vector{Int})
    (others || !isempty(asked)) && !r.effectful &&
        _any_of(v -> !_holds_no_array(valtype(v)), r.outputs) || return false
    # A cell can also call a supplied function indirectly, as in `x |> g` or `map(g, xs)`.
    # The loop owns its array in either case. Only the entries can be the function's.
    r.op isa Union{_AuthoredPlateLike,_AuthoredScanOp} && return Int[]
    r.op isa _OwnValue && return false
    # A dotted call over a known axis likewise owns its result. An array inside
    # `Ref` or a scalar expression does not establish an axis.
    if _cell_dotted_call(r.source) && r.op isa _KernelSourceOp
        names = _recipe_source_names(r)
        _any_of(i -> _has_axis(valtype(r.inputs[i])) && _any_of(a -> a === names[i], r.source.args[2].args),
            eachindex(names)) && return Int[]
    end
    others || asked
end
_kept_form(r::Recipe, args) = (form = _kept_form(r); form isa Bool ? form : Any[args[i] for i in form])
# The recipes of a cell or step whose value another call there may write over, with the form in which
# each is kept: with one such call alone nothing does. To read an input that holds a function counts as a
# call, since a generator calls its function wherever it is read, as in `s .* i`. `given` holds the types
# of the inputs outside the cell, where they are known (`_given_types`). What holds no function by these,
# and what Julia's functions give for it, needs no question: a cell that calls only those keeps its form.
# In a batch prefix the residual's calls also run before later positions read these values.
function _reused_recipes(p::Plan, given = nothing; batch = nothing)
    reused = Dict{Int,Union{Bool,Vector{Int}}}()
    calls, forms = _reusing_calls(p, given, batch)
    batch === nothing || (calls += first(_reusing_calls(batch.residual)))
    # A copy whatever the operands are goes before one that they decide.
    calls > 1 && foreach(((i, form),) -> get(reused, i, false) === true || (reused[i] = form), forms)
    reused
end
# The number of such calls in `p`, and the forms of the recipes whose values they may write over.
function _reusing_calls(p::Plan, given = nothing, batch = nothing)
    id(v) = canon_id(p.graph, v.id)
    data = Set{ValueId}()
    inputs = Set{ValueId}()
    for (k, v) in enumerate(p.have)
        T = given === nothing ? valtype(v) : given[k]
        push!(T === Any || _may_call_others(T) ? inputs : data, id(v))
    end
    calls = 0
    forms = Pair{Int,Union{Bool,Vector{Int}}}[]
    for (i, r) in enumerate(p.recipes)
        others = _calls_others(r)
        asked = others ? Int[] : filter!(k -> !(id(r.inputs[k]) in data), _asked_inputs(r))
        (others || !isempty(asked) || _any_of(v -> id(v) in inputs, _items(r.inputs))) && (calls += 1)
        others || !_gives_numbers(r) && !_all_of(v -> id(v) in data, _items(r.inputs)) || _holds_function(r.op) ||
            foreach(v -> push!(data, id(v)), r.outputs)
        batch !== nothing && r.id in batch.kept_cells && continue
        form = _kept_form(r, others, asked)
        form === false && continue
        # A scan that only one read of an entry or a slice needs runs where that stands and gives what is read.
        demand = r.op isa _AuthoredScanOp ? _authored_scan_slice_demand(p, r) : nothing
        if demand !== nothing
            reader = findfirst(q -> q === demand.reader, p.recipes)::Int
            # A range collects its own array. A scalar read can be the function's array itself.
            push!(forms, reader => (demand.scalar ? true : Int[]))
            # The batch prefix runs as a whole. With no intervening call only
            # the reader's result needs keeping, even if the scan materializes.
            batch !== nothing && reader == i + 1 && continue
        end
        push!(forms, i => form)
    end
    calls, forms
end
_holds_function(@nospecialize(op)) = op isa _BoundConstant && _is_other_function(getfield(op, :value))
# Whether `r` is a dotted calculation with numbers, as `exp.(x)` and `a .+ b`.
function _gives_numbers(r::Recipe)
    ex = r.source
    ex isa Expr && (_cell_dotted_call(ex) || Meta.isexpr(ex, :call) && startswith(String(_dotted_name(ex)), ".")) || return false
    callee = _undotted_callee(ex)
    _symbol_in(callee, _GIVE_NUMBERS) && !_symbol_in(callee, _recipe_source_names(r))
end
_dotted_name(ex::Expr) = (f = _kernel_split_callee_name(ex.args[1]); f isa Symbol ? f : Symbol(""))
# The types of what a plate gives to its cells. Of an axis only the entries are read there: one of
# unknown type, as `1:n` is, is taken to hold no functions.
_given_types(@nospecialize(callvalues), @nospecialize(atomic)) =
    Any[(T = valtype(v); T === Any && !(k in atomic) ? Nothing : T) for (k, v) in enumerate(callvalues)]
# The same for the step of a scan, whose inputs are the carry, the entries, what is shared and the history. An
# entry of unknown type can be a generator, and so can a later carry, whatever the type of its start.
function _given_types(op::_AuthoredScanOp, inputs)
    inputs === nothing && return nothing
    atomic = typeof(op).parameters[2]
    length(inputs) == length(op.kernel.plan.have) || return nothing
    n = length(inputs) - _scan_has_history(op)
    # Keep one element type throughout. Inferring it from a filtered list makes
    # the compiled scan depend on other packages' methods of similar.
    types = Any[Any]
    for shared in (false, true), k in 2:n
        (k in atomic) == shared && push!(types, valtype(inputs[k]))
    end
    _scan_has_history(op) && push!(types, valtype(inputs[end]))
    types
end
# The statements of `x = value` with a copy of the value, for the emission of a loop. The copy
# is a statement of its own, for which a program without allocations keeps an array. `keep` is
# `false`, `true` or the operands that decide it, and empty where the entries of the value do.
function _kept_statements(statement, keep::Union{Bool,Vector{Any}}, out = nothing)
    keep !== false && Meta.isexpr(statement, :(=), 2) && (out === nothing || statement.args[1] === out) ||
        return Any[statement]
    value = gensym(:reused)
    kept = keep === true ? _owned_argument(value) : isempty(keep) ? Expr(:call, GlobalRef(@__MODULE__, :_owned_entries), value) :
        Expr(:call, GlobalRef(@__MODULE__, :_owned_copy_beside), value, keep...)
    Any[Expr(:(=), value, statement.args[2]), Expr(:(=), statement.args[1], kept)]
end
# The same for the last statement of `block`, `out = value`, where `form` says how the value that a recipe
# computes from `args` is kept and `block` had `written` statements before it. A branch can assign `out` too.
function _keep_last!(block::Expr, written::Int, form, args, out)
    (form === false || length(block.args) <= written) && return block
    statement = Meta.isexpr(last(block.args), :(=), 2) && last(block.args).args[1] === out ? pop!(block.args) : Expr(:(=), out, out)
    append!(block.args, _kept_statements(statement, form isa Bool ? form : Any[args[i] for i in form], out))
    block
end
# The locals of the program of `q` that hold the values of the recipes `indices` of `p` and are kept as
# copies, with `true` or the names of the operands that decide it.
function _kept_locals(p::Plan, indices, q::Plan, given = nothing; batch = nothing)
    names = _varnames(q)
    kept = Dict{Symbol,Union{Bool,Vector{Any}}}()
    for (i, form) in _reused_recipes(p, given; batch)
        i in indices || continue
        r = p.recipes[i]
        foreach(v -> kept[names[canon_id(q.graph, v.id)]] =
            form isa Bool ? form : Any[names[canon_id(q.graph, r.inputs[k].id)] for k in form], r.outputs)
    end
    kept
end
# The operation of `r` with a copy of its value, for preparation, which only runs it.
_kept_operation(r::Recipe) = _kept_operation(r.op, _kept_form(r))
_kept_operation(op, form) = form === true ? _KeptOperation(op) : form === false ? op :
    isempty(form) ? _KeptEntries(op) : _AskedOperation(op)
# The operation of `r` for a call whose value several cells read, which also tells whether it calls others.
_kept_call(r::Recipe) = _calls_others(r) ? _KeptOperation(r.op) : isempty(_asked_inputs(r)) ? r.op : _AskedOperation(r.op)
# A plate and its total, or a scan and its slice, stay recognizable: a
# separate recipe makes the copy. `graph()` has room for a value, and
# `fresh()` is an id for a recipe.
# With `owned` it is one whatever `r` calls, since it can be a part of what an earlier call gave.
function _push_kept!(recipes::Vector{Recipe}, r::Recipe, graph, fresh, owned::Bool = false;
                     form = _kept_form(r))
    form === false && !owned && return push!(recipes, r)
    entries = form isa Vector{Int} && isempty(form)
    # Wrap only the call itself. A reader of an earlier call's array stays
    # visible to the lowering that can compute just the part it reads.
    wrap = form === true ? _calls_others(r) : !owned && !entries
    if wrap && _plate_fold_description(r) === nothing
        op = form === true ? _KeptOperation(r.op) : _AskedOperation(r.op)
        return push!(recipes, Recipe(r.id, r.inputs, r.outputs, op, r.cost, r.cse_key, r.effectful, r.source))
    end
    total = only(r.outputs)
    given = value!(graph(), total.name, valtype(total))
    push!(recipes, Recipe(r.id, r.inputs, (given,), r.op, r.cost, r.cse_key, r.effectful, r.source),
        Recipe(fresh(), (given,), (total,), entries ? _owned_entries : _owned_copy, 0.0, nothing, false))
end
# The plan of `recipes`, which preparation runs, with a copy of each value that needs one.
function _kept_subplan(p::Union{Plan,Graph}, have::Vector{Value}, want::Vector{Value}, recipes::Vector{Recipe},
                       forms = nothing)
    g = p isa Plan ? p.graph : p
    private = Ref(g)
    graph() = (private[] === g && (private[] = _with_private_values(g)); private[])
    id = Ref(minimum((q.id for q in recipes); init = 0))
    # A plate that only its total reads is no array.
    wanted, folded = Set{ValueId}(canon_id(g, v.id) for v in want), Set{ValueId}()
    for r in recipes
        ids = _operand_ids(g, r.inputs)
        union!(_plate_fold_description(r) === nothing ? wanted : folded, ids)
    end
    setdiff!(folded, wanted)
    kept = Recipe[]
    for (i, r) in enumerate(recipes)
        if r.op isa _AuthoredPlateLike && canon_id(g, only(r.outputs).id) in folded
            push!(kept, r)
        else
            form = forms === nothing ? _kept_form(r) : get(forms, i, false)
            _push_kept!(kept, r, graph, () -> id[] -= 1; form)
        end
    end
    _partial_subplan(private[], have, want, kept)
end
# The part of a batched kernel that is computed once for all positions, as a program of its own: every position reads
# its values after the calls of the earlier ones.
function _kept_shared_part(parts)
    shared = parts.prefix
    forms = _reused_recipes(shared; batch = parts)
    isempty(forms) ? shared : _kept_subplan(shared, shared.have, shared.want, shared.recipes, forms)
end
# What to copy so that the values `ids` of `recipes` can be read after later calls. A value can be a part of what an
# earlier recipe's call gave, as `v.a` and `v[1]` are. First the recipes that give a copy of their value, which costs
# nothing for a number, and then those that give one where their operands decide it.
function _kept_behind(g::Graph, recipes::Vector{Recipe}, ids)
    owned, asked = Set{Int}(), Set{Int}()
    for id in ids
        needed, producer = Set{ValueId}((id,)), nothing
        for q in Iterators.reverse(recipes)
            _any_of(v -> canon_id(g, v.id) in needed, q.outputs) || continue
            producer === nothing && (producer = q)
            (q.op isa Union{_KeptOperation,_KeptEntries,_SharedCall} || _all_of(v -> _holds_no_array(valtype(v)), q.outputs)) && continue
            form = _kept_form(q)
            if form isa Vector{Int} && !isempty(form)
                push!(asked, q.id)
            elseif form !== false
                push!(owned, producer.id)
                break
            end
            _gives_numbers(q) || union!(needed, _operand_ids(g, q.inputs))
        end
    end
    owned, asked
end
# Keep a shared call's keys and a position's inputs once, even when they coincide.
# As in a bound plan, the copy of a nested plate or scan follows its loop. Wrapping
# the operation itself would hide the loop from native lowering.
function _kept_cell_recipes(g::Graph, recipes::Vector{Recipe}, stored, readable, fresh)
    owned, asked = _kept_behind(g, recipes, stored)
    kept = Recipe[]
    for r in recipes
        if r.id in owned || r.id in asked
            _push_kept!(kept, r, () -> g, fresh, r.id in owned)
            readable[last(kept).id] = last(kept)
        else
            push!(kept, r)
        end
    end
    kept
end
# The same graph with room for values of its own.
_with_private_values(g::Graph) =
    Graph(copy(g.values), g.recipes, g.producers, g.aliases, g.version, nothing, g.checks)
