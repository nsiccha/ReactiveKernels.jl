# What this package reads of ReactiveKernels' core that has no declared name
# yet. Everything private is reached from this file only. The code generators
# need the same view of a recipe, and it is being declared for them as
# `ReactiveKernels.Emission.operation_body`; these functions then call that.

const RK = ReactiveKernels
const logsumexp = RK.LogExpFunctions.logsumexp
using ReactiveKernels.ProceduresDevice: DeviceArray, WRONG_SHAPE, allocate, fail!
using ReactiveKernels.LogExpFunctions: log1pexp, logaddexp, loglogistic, log1mlogistic, logistic, softmax, softmax!

# `exp` by the name that the core puts into a kernel itself and that all its printers know. That
# of a number is written out where it is called, so that a loop with it can run several entries at a
# time. A call without a dot could stay `exp` if `prepare_nonallocating` put the name there as well:
# in a loop that fills an array it leaves Julia's `exp`, a call, since `_traced_update_expr`
# (`src/nonallocating.jl` of the core) does not apply `_kernel_native_calls`.
const native_exp = RK._native_exp
const NATIVE_EXP = GlobalRef(RK, :_native_exp)
# What the core writes for `*` in the operations of a graph that it has built.
const native_mul = RK._native_mul
# The view of a vector at several places, by which the models of RKPPL and BRM read the effect of its
# group in every row. Nothing writes into it. For a part of a vector, `view(q, 3:5)`, Julia's `view` would
# work out all the places in `q` in every call, in a new array, and this looks into the part instead.
const readonly_gather = RK._readonly_gather
is_a_view(f) = f === view || f === readonly_gather
# What computes a dot of a kernel's own. It gives what `Base.materialize` gives.
const native_materialize = RK._native_broadcast_materialize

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
# The function `g` with `g(log(abs(z)), args...) == f(args..., z)`, or `nothing`, and how the
# core calls it at `z = exp(x)` and at `z = (exp(x) - c) / s`.
of_log_abs(f) = RK._rk_log_abs_form(f)
const at_exp, at_exp_over = RK._rk_at_exp1, RK._rk_at_exp_std1
# `loggamma(a + m) - loggamma(a)`, how the core joins the two, and its rule for them.
is_loggamma(f) = RK._rw_loggamma(f) !== nothing
const gamma_increment = RK._rk_gamma_increment
const logrising = RK._rk_logrising
const shifted_logsumexp = RK._rk_logsumexp

# How the core calls the check of an input.
is_input_check(::typeof(RK._input_check)) = true

# In the form that runs on a GPU nothing throws: the call gets a number that
# says what went wrong. Arrays there have no transposed product of their own, so that this
# loop does what `column_dots!` does for Julia's arrays.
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
    (; source = without_macros(mod, r.source), names = RK._recipe_source_names(r), module_ = mod,
       captures = RK._source_captures(record))
end

"""
The module in which the line of the recipe `r` is written, or `nothing` where the core keeps none:
for a bare call, such as `lp = sum(q)`, whose recipe holds the function alone. `missing` for a recipe that
the core has added, which reads a part of a tuple or checks an input. A gradient has lines in the module
of this package where those of its kernel had none.
"""
function module_of(r::Recipe)
    (!ismissing(packed_names(r.op)) || destructured_element(r.op) !== nothing || is_input_check(r.op)) && return missing
    known_module(r.op isa RK._KernelSourceOp ? RK._kernel_endpoint_source_module(r.op) : nothing)
end

known_module(mod) = mod in (RK, @__MODULE__) ? nothing : mod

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
"The function that reads element `k`, of a type that follows from the tuple's."
element_function(k::Int) = RK._KernelDestructureElement{k}()

"""
    scan_parts(recipe) -> (; plan, have, want, each, shared, includes_init, history)

A scan as its step sees it. The step's inputs `have` are the carried value, one
entry of each sequence and the shared values, in this order; `each` and `shared`
say which inputs of `recipe` these come from. The step's results `want` are the
next carried value and the output.
"""
function scan_parts(r::Recipe)
    op = r.op::RK._AuthoredScanOp
    plan, whole = op.kernel.plan::Plan, typeof(op).parameters[2]
    history = RK._scan_has_history(op)
    others = 2:length(r.inputs)-history
    (; plan, have = RK.ValueId[canon_id(plan.graph, v.id) for v in plan.have], want = RK.ValueId[canon_id(plan.graph, v.id) for v in plan.want],
       each = Int[i for i in others if !(i in whole)], shared = Int[i for i in others if i in whole],
       includes_init = RK._scan_includes_init(op), history)
end

"""
    plate_parts(recipe) -> (; cell, shared, checks)

The plan of one cell of the plate `recipe`, whose inputs are the recipe's in
their order, and the positions of the inputs that every cell reads whole.
"""
plate_parts(r::Recipe) =
    (; cell = RK.plate_body(r), shared = RK._plate_atomic_positions(r.op), checks = r.op.axis_checks)

"Whether the statement `r` of the plan `p` is a sum over a plate that the kernel adds up in the plate's own loop."
adds_up_cells(p, r::Recipe) = length(r.inputs) == 1 && length(r.outputs) == 1 &&
    any(q -> recipe_kind(q) === :plate && length(q.outputs) == 1 && RK._authored_plate_sum_recipe(p, q) === r, p.recipes)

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

# Where the slope of `y = f(args...)` is infinite or `0 / 0` though `y` is finite, Enzyme
# lets the entry add 0 for the functions here, and so do these. Where Enzyme's is not finite
# either, as for `cbrt` and `asin`, the table's stays. A name stands for the function of Base
# or LogExpFunctions and for its twin in NaNMath: the table, which gives `nothing` for a
# function it does not know, has no others.
function finite_partials(f, y, args, partials)
    partials === nothing && return nothing
    name = f isa Function ? nameof(f) : :none
    if name in (:sqrt, :acosh, :asech, :xlogx)
        root = name === :xlogx ? only(args) : y
        return Any[:($unless_zero($slope, $root)) for slope in partials]
    end
    name === :hypot && return Any[:($x / ifelse($y == 0, 1, $y)) for x in args]
    name in (:^, :pow) || return partials
    x, k = args
    k isa Number && return iszero(k) ? Any[0, partials[2]] : partials
    # The table's are `NaN` for `0^0`, and the one in the exponent for every power of 0.
    Any[:($k * ifelse($k != 0, $f($x, $k - 1), 0)), :($by_exponent($x, $k, $y))]
end

"The functions with a rule in the table that the core asks, each with the number of its operands. Those of a package count once it is loaded."
function functions_with_rules()
    found = Tuple{Any,Int}[]
    for (M, name, n) in RK.DiffRules.diffrules(; filter_modules = RK._PR_DIFFRULE_MODULES)
        mod = M === :Base ? Base : RK._pr_loaded_module(M)
        mod !== nothing && isdefined(mod, name) && push!(found, (getglobal(mod, name), n))
    end
    found
end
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
    # Nor has its `sech`. With `q = exp(-abs(x))` the first is `logistic(x) * logistic(-x)`.
    f === logistic && (q = :(exp(-abs($(only(args))))); return Any[:($q / abs2(1 + $q))])
    # The slope of `tanh` is `1 / cosh(x)^2`. With `q = exp(-2abs(x))` a loop runs several entries of it at a time.
    f === tanh && (q = :(exp(-2 * abs($(only(args))))); return Any[:(4 * $q / abs2(1 + $q))])
    # As for `1 / x`. The square of a small `inv(x)` is 0.
    f === inv && return Any[:(-$result / $(only(args)))]
    try
        finite_partials(f, result, args, RK._pr_partials(f, result, args))
    catch e
        e isa RK._PRIneligible || rethrow()
        nothing
    end
end

"""
    source_of(f, types) -> (; names, body, module_, trailing, recorded), a String, or nothing

The body of the method that `f` runs for arguments of `types`: as its author
recorded it, as a package provides it, or read back from Julia's lowered code. A
`String` says why it cannot be read, and `nothing` that there is no one body.
`trailing` names the tuple of the last arguments and its parts, if the body reads
them as one.
"""
function source_of(f, types)
    source = RK._traceable_source(typeof(f), types...)
    if source !== nothing
        # What was recorded is one method; Julia may call a more specific or a newer
        # one. What the method's `where`, its last arguments or its keywords bind is
        # read from the lowered code.
        called = Base._which(Tuple{typeof(f),types...}; raise = false)
        record = Base._which(Tuple{typeof(RK._traceable_source),Type{typeof(f)},(Type{T} for T in types)...})
        called !== nothing && called.method.sig == source[4] && isempty(source[5]) && !source[6] &&
            length(source) < 7 && called.method.primary_world <= record.method.primary_world &&
            return (; names = source[1], body = without_macros(source[3], source[2]), module_ = source[3], trailing = nothing, recorded = true)
    end
    source = RK._provided_source(f, types)
    source !== nothing && length(source) < 7 &&
        return (; names = source[1], body = without_macros(source[3], source[2]), module_ = source[3], trailing = nothing, recorded = false)
    source = RK._lowered_source(f, types; loops = true)
    source isa Union{String,Nothing} && return source
    (; names = source[1], body = source[2], module_ = source[3], trailing = source[4], recorded = false)
end

"The lowered code of `f` as a printer takes it, or `nothing` where that has no form of its own, as for a loop."
function lowered_as_written(f, types)
    source = RK._lowered_source(f, types.parameters)
    source isa Tuple && source[4] === nothing ? RK.TraceableSource(source[1:3]...) : nothing
end

"The name of the function `f` in its own module. `nameof(:)` is `Colon`, the name of its type."
name_at_home(f::Function) = GlobalRef(parentmodule(f), nameof(f))
name_at_home(::Colon) = GlobalRef(Base, :(:))
"The global name of the function `f`, or `nothing` when it has none."
function_name(f) = RK._const_call_ref(f)
function_name(f::Colon) = name_at_home(f)
function_name(f::Type) = RK._const_type_ref(f)

"The graph of a kernel that is called like a function, or `nothing` for anything else."
kernel_plan(f) = nothing
kernel_plan(f::KernelSpec) = plan(f)
kernel_plan(f::RK._KernelPreparedChild) = f.kernel.plan

"Whether `f(parameters...)` is a law or another object with methods, such as `normal`."
is_law(f) = f isa Union{RK._KernelObjectSkeleton,RK.KernelObjectSpec}
"The names of the parameters that `object` takes by position, or `nothing`."
law_parameters(object) = RK._kernel_object_parameter_names(object)
"The type of the law `object` with the named tuple type `P` of parameters."
law_type(object, P) = RK.KernelObjectValue{typeof(object),P}
"The graph of a law's method, from the parameters `names` and then the method's own arguments."
function law_plan(object, names, method::Symbol)
    try
        plan(RK._kernel_object_value_endpoint(object, names, method))
    catch e
        e isa ArgumentError || rethrow()
        refuse(e.msg)
    end
end

"A number whose derivatives ReactiveKernels owns, as one graph with its value."
const OwnedRule = RK.ScalarDerivativeRule

"""
    rule_cut(rule, flags) -> (; names, steps, results)

The graph of an owned rule for its value and its derivatives in the flagged
inputs. `names` are its inputs, and `results` the names of the value and of those
derivatives. A step has a `kind`: `:call` runs `what` on `args` and sets `output`,
`:declare` gives `output` the type `what`, and `:check` runs a check of `args`.
Without a flag it is what a plain call of the rule runs.
"""
function rule_cut(rule::RK.ScalarDerivativeRule{Name,N,Inputs,Primal,Cuts}, flags) where {Name,N,Inputs,Primal,Cuts}
    mask = RK._activity_mask(flags, 1)
    names, body, results = mask == 0 ? Primal : Cuts[mask]
    cut_steps(names, body, results, mask == 0 ? getfield(rule, :primal_ops) : getfield(rule, :cut_ops)[mask])
end
"The same for the value of an owned rule of arrays."
value_cut(rule::RK.DerivativeRule{Name,N,Inputs,Primal}) where {Name,N,Inputs,Primal} = cut_steps(Primal..., getfield(rule, :primal_ops))
function cut_steps(names, body, results, operations)
    steps = map(body) do (output, op, args)
        op === :local ? (; kind = :declare, output, what = RK._rule_step_declared_type(args), args = ()) :
            output === nothing ? (; kind = :check, output, what = RK._rule_step_check(op), args) :
            (; kind = :call, output, what = operations[op], args)
    end
    (; names, steps, results = results isa Symbol ? (results,) : results)
end

"A function of arrays whose reverse ReactiveKernels owns, written beside its value in one graph."
const OwnedArrayRule = RK.DerivativeRule
rule_name(::RK.DerivativeRule{Name}) where {Name} = Name
"""
    array_rule_mask(rule, flags) -> Val or nothing

Which reverse of an owned rule of arrays gives the cotangents of the flagged inputs. The core splits
the graph for it: `stage_primal(rule, mask, args...)` gives `(value, kept)`, and
`stage_reverse(rule, mask, kept, c)` a tuple with a cotangent for each flagged input. `nothing`
where the graph has no reverse in one of them.
"""
function array_rule_mask(rule::RK.DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse}, flags) where {Name,N,Inputs,Primal,Forward,Reverse}
    mask = RK._activity_mask(flags, 1)
    Reverse === nothing || Reverse[mask] === nothing ? nothing : Val(mask)
end

"The source of a graph's operation, as `recipe_statement` gives it, or `nothing` for a plain function."
function operation_source(op)
    f = op isa RK._KernelSourceOp ? getfield(op, :f) : op
    # A branch keeps the source of the whole conditional beside those of its arms.
    f isa RK._KernelBranch && getfield(f, :call) isa RK._KernelSource && (f = getfield(f, :call))
    f isa Union{RK._KernelSource,RK._KernelSplit} || return nothing
    names, body, captures = RK.Emission.operation_body(refuse, f)
    mod = RK.Emission.record_module(f)
    (; names, body = without_macros(mod, body), module_ = mod, captures)
end

"""
Tell the core that these functions of the package, named with `!`, write into their first argument
and keep nothing of the others. It asks Julia for that, whose proof ends at a call of BLAS, and an
array that a function may keep gets no buffer in a loop.
"""
function keep_nothing!(functions...)
    for f in functions
        @eval RK._body_known_module(::$(typeof(f))) = true
    end
end

"""
Tell the core that these functions of the package, named with `!`, write into their first argument
alone. It takes every argument of such a function as written if nothing is recorded, and gives the
call a copy of each, on every call of the gradient. The record says which argument is written and
returned, and that it may hold afterwards what the others hold, as where entries that are arrays are
put into it. It is no source to translate: only the core's reading of what a call writes uses it.

A record is a promise of every method of the function, also of one that is added later: a method
that writes into another argument would change an input of the kernel without an error.
"""
writes_first!(functions...) = foreach(f -> record_what_is_written(f, (:out, Expr(:..., :read))), functions)
"The same for functions that write into their second argument alone."
writes_second!(functions...) = foreach(f -> record_what_is_written(f, (:first, :out, Expr(:..., :read))), functions)
record_what_is_written(f, names, body = :(out[1] = read; out)) =
    @eval RK._traceable_form(::Type{$(typeof(f))}, ::Val{:writes}) = ($names, $(QuoteNode(body)), $(@__MODULE__))
writes_first!(add_at!, add_if!, add_all!, column_dots!)
"""
Tell the core that these functions of the package write no argument and give a number: neither an
argument nor an array that a name reaches. An array of such numbers is new. Without the record the
core takes `of_kind.(x, c)` for one that may have a second name, and a write into it ends the stable
forms of all arrays that were computed before. It is a promise of every method, as above.
"""
gives_number!(functions...) = foreach(f -> record_what_is_written(f, (:like, Expr(:..., :read)), 0), functions)
gives_number!(of_kind)
"""
Tell the core that a call of an object of the type `T` is not part of the program that it looks through
for values without a full type.
"""
ends_the_audit!(T) = @eval RK._code_boundary_calls(::Type{<:$T}, ci, statement) = ()
