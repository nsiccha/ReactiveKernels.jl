# What this package reads of ReactiveKernels' core that has no declared name
# yet. Everything private is reached from this file only. The code generators
# need the same view of a recipe, and it is being declared for them as
# `ReactiveKernels.Emission.operation_body`; these functions then call that.

const RK = ReactiveKernels
const logsumexp = RK.LogExpFunctions.logsumexp
using ReactiveKernels.ProceduresDevice: DeviceArray, WRONG_SHAPE, allocate, fail!
using ReactiveKernels.LogExpFunctions: log1pexp, logaddexp, loglogistic, log1mlogistic, logistic

# `exp` of a number, written out where it is called, so that a loop with it can run
# several entries at a time.
const native_exp = RK._native_scalar_exp
const NATIVE_EXP = GlobalRef(RK, :_native_scalar_exp)

"A call as the core's rewriting reads it."
core_spelling(ref, args, dotted::Bool) =
    dotted ? Expr(:call, GlobalRef(RK, :_native_broadcasted), ref, args...) : Expr(:call, ref, args...)

"""
    stable_form(call, definitions, names) -> (; f, operands) or nothing

The one function by which the core computes `call` together with the calls that made
its operands, or `nothing` where it computes `call` as it is written. `definitions`
has the calls that made some of the `names`. All are in `core_spelling`.
"""
function stable_form(call::Expr, definitions::Dict{Symbol,Any}, names)
    program = Expr(:->, Expr(:tuple, names...), Expr(:block, call))
    form = last(RK._stable_rewrites(program, (), definitions; parts = false).args[2].args)
    dotted = call.args[1] == GlobalRef(RK, :_native_broadcasted)
    ref, operands... = dotted ? form.args[2:end] : form.args
    ref == call.args[dotted ? 2 : 1] ? nothing :
        (; f = getglobal(ref.mod, ref.name), operands = Any[RK._rw_unwrap_fn(a) for a in operands])
end

"What was written for the function `f` of operands of these types, or `nothing`."
function recorded_source(f, types)
    source = RK._traceable_source(Core.Typeof(f), types...)
    source === nothing && return nothing
    names, body, module_, _, constants, _ = source
    (; names, body, module_, constants)
end
const tie_exact_logaddexp = RK._tie_exact_logaddexp
const shifted_logsumexp = RK._rk_logsumexp

# In the form that runs on a GPU nothing throws: the call gets a number that
# says what went wrong. Arrays there have no transposed product of their own.
@inline sizes_differ(x::DeviceArray, y) = fail!(x.arena, WRONG_SHAPE)
@inline sizes_differ(x, y::DeviceArray) = fail!(y.arena, WRONG_SHAPE)
@inline sizes_differ(x::DeviceArray, y::DeviceArray) = fail!(x.arena, WRONG_SHAPE)
@inline function transposed_times(A::DeviceArray{T,2}, c::DeviceArray{S,1}) where {T,S}
    R = Base.promote_op(+, Base.promote_op(*, T, S), Base.promote_op(*, T, S))
    rows, columns = size(A)
    rows == length(c) || (fail!(A.arena, WRONG_SHAPE); return allocate(A.arena, R, (0,)))
    out = allocate(A.arena, R, (columns,))
    for j in 1:length(out)
        total = zero(R)
        for i in 1:rows
            total += A[i, j] * c[i]
        end
        out[j] = total
    end
    out
end

"""
    recipe_statement(recipe) -> (; source, names, module_, captures) or nothing

What the author wrote for `recipe`: the expression, the names it reads the
recipe's inputs by, the module its other names belong to, and the values it
closed over. `nothing` for an operation without a source, which can only be
called.
"""
function recipe_statement(r::Recipe)
    op = r.op
    op isa RK._KernelSourceOp && recipe_kind(r) === :ordinary || return nothing
    r.source isa RK._NoKernelSource && return nothing
    mod = RK._kernel_endpoint_source_module(op)
    mod isa Module || return nothing
    # A part of a split source runs less than its record says.
    getfield(op, :f) isa RK._KernelSplitApply && return nothing
    record = RK._source_record(getfield(op, :f))
    record isa RK._KernelSource || return nothing
    (; source = r.source, names = RK._recipe_source_names(r), module_ = mod,
       captures = RK._source_captures(record))
end

"The function a recipe without a source calls: a `Type` is kept in an object of its own."
called_function(op) = op isa RK._TypeOperation ? RK._type_operation_type(op) : op

"The function that makes a named tuple with these names from its values."
record_of(names::Tuple) = RK._KernelRecord{names}()
"The names of the results that a graph packs into one value, `nothing` for a plain tuple, `missing` for another function."
packed_names(f) = missing
packed_names(::typeof(RK._kernel_tuple_pack)) = nothing
packed_names(f::RK._KernelRecord) = collect(RK._record_names(f))
"Which element of a tuple the function `f` reads, as `a, b = t` does, or `nothing`."
destructured_element(f) = f === RK._kernel_destructure_first ? 1 : nothing
destructured_element(::RK._KernelDestructureElement{K}) where {K} = K

"""
    scan_parts(recipe) -> (; plan, have, want, each, shared, includes_init, history)

A scan as its step sees it. The step's inputs `have` are the carried value, one
entry of each sequence and the shared values, in this order; `each` and `shared`
say which inputs of `recipe` these come from. The step's results `want` are the
next carried value and the output.
"""
function scan_parts(r::Recipe)
    op = r.op::RK._AuthoredScanOp
    plan, whole = op.kernel.plan, typeof(op).parameters[2]
    history = RK._scan_has_history(op)
    others = 2:length(r.inputs)-history
    (; plan, have = [canon_id(plan.graph, v.id) for v in plan.have], want = [canon_id(plan.graph, v.id) for v in plan.want],
       each = [i for i in others if !(i in whole)], shared = [i for i in others if i in whole],
       includes_init = RK._scan_includes_init(op), history)
end

"""
    plate_parts(recipe) -> (; cell, shared, checks)

The plan of one cell of the plate `recipe`, whose inputs are the recipe's in
their order, and the positions of the inputs that every cell reads whole.
"""
plate_parts(r::Recipe) =
    (; cell = RK.plate_body(r), shared = RK._plate_atomic_positions(r.op), checks = r.op.axis_checks)

"""
The recipe `r` of `spec` as a kernel of its own, from the recipe's inputs to its
only result; `nothing` where one of them has no name in `spec`.
"""
function kernel_of_recipe(spec::KernelSpec, r::Recipe)
    named(v) = haskey(spec.ports, v.name) && canon_id(spec.graph, spec.ports[v.name].id) == canon_id(spec.graph, v.id)
    all(named, r.inputs) && all(named, r.outputs) && allunique(v.name for v in r.inputs) || return nothing
    RK.extract(spec; have = Tuple(v.name for v in r.inputs), want = only(r.outputs).name)
end

"""
    split_cell(cell, types, shared) -> (once, each)

The recipes of the plan `cell` of a plate: those that every back end runs once
for all cells, if there is a cell, and the others. `types` holds the type of
each input in the cell and `shared` whether it is the same for all cells.
"""
function split_cell(cell, types, shared)
    split = RK._split_plate_invariants(cell, Any[s ? T : nothing for (T, s) in zip(types, shared)]; all_types = types)
    split === nothing && return Recipe[], cell.recipes
    # Shared work behind a recipe that may throw leaves the cell as well.
    once = sort!([split.moved; RK._nested_late_invariants(cell, split; regions = true)])
    cell.recipes[once], cell.recipes[setdiff(eachindex(cell.recipes), once)]
end

"Whether `f`, called with arguments of these types, is proven to do nothing but give its value."
pure_nothrow(f, types) = RK._plate_pure_nothrow(f, Tuple{types...})

"The type of what the operation of `r` gives for inputs of these types."
result_type(r::Recipe, types) = recipe_kind(r) === :plate ? RK._plate_contract_output_type(r.op, types) :
    Base.promote_op(r.op, types...)

"""
    scalar_partials(f, result, args) -> Vector or nothing

The derivative of `result = f(args...)`, all numbers, in each argument, as
expressions over the names of the result and the arguments; `nothing` where an
argument has none. It is the table of the generated plate reverse, with DiffRules
behind it, so that ReactiveKernels has one table.
"""
function scalar_partials(f, result::Symbol, args::Vector{Any})
    # The table's `signbit` has no JavaScript.
    f === abs && return Any[:(ifelse($(only(args)) < 0, -1, 1))]
    try
        partials = RK._pr_partials(f, result, args)
        # The table's is `NaN` for every power of 0.
        f === (^) && args[2] isa Symbol && (partials[2] = :($by_exponent($(args[1]), $(args[2]), $result)))
        partials
    catch e
        e isa RK._PRIneligible || rethrow()
        nothing
    end
end

"The global name of the function `f`, or `nothing` when it has none."
function_name(f) = RK._const_call_ref(f)

"A number whose derivatives ReactiveKernels owns, as one graph with its value."
const OwnedRule = RK.ScalarDerivativeRule

"""
    rule_cut(rule, flags) -> (; names, steps, results)

The graph of an owned rule for its value and its derivatives in the flagged
inputs. `names` are its inputs, and `results` the names of the value and of those
derivatives. A step has a `kind`: `:call` runs `what` on `args` and sets `output`,
`:declare` gives `output` the type `what`, and `:check` runs a check of `args`.
"""
function rule_cut(rule::RK.ScalarDerivativeRule{Name,N,Inputs,Primal,Cuts}, flags) where {Name,N,Inputs,Primal,Cuts}
    mask = RK._activity_mask(flags, 1)
    names, body, results = Cuts[mask]
    operations = getfield(rule, :cut_ops)[mask]
    steps = map(body) do (output, op, args)
        op === :local ? (; kind = :declare, output, what = RK._rule_step_declared_type(args), args = ()) :
            output === nothing ? (; kind = :check, output, what = RK._rule_step_check(op), args) :
            (; kind = :call, output, what = operations[op], args)
    end
    (; names, steps, results)
end

"The source of a graph's operation, as `recipe_statement` gives it, or `nothing` for a plain function."
function operation_source(op)
    f = op isa RK._KernelSourceOp ? getfield(op, :f) : op
    f isa Union{RK._KernelSource,RK._KernelSplit} || return nothing
    names, body, captures = RK.Emission.operation_body(refuse, f)
    (; names, body, module_ = RK.Emission.record_module(f), captures)
end
