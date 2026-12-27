# A derivative rule (`derivative_rule`, `scalar_derivative_rule`) in the device form of a
# method. An ordinary call of a rule runs the primal cut of its graph, so in a slot it is a
# kernel of that cut: the code goes the way of any kernel's (`_DeviceKernel`), and the arrays
# it makes take the arena's storage. The rule answers where a `@traceable` function does
# (`_looked_at`), so it has this form wherever code names it: as a step, in an expression,
# in a branch, a loop or the cell of a plate, in `rule.(xs)`, and in such a function.

const _MathRule = Union{ScalarDerivativeRule,DerivativeRule}
_rule_primal(::ScalarDerivativeRule{Name,N,Inputs,Primal}) where {Name,N,Inputs,Primal} = Primal
_rule_primal(::DerivativeRule{Name,N,Inputs,Primal}) where {Name,N,Inputs,Primal} = Primal

# The primal cut as a prepared kernel: the lowered body that its encoding stands for
# (`_encode_cut_body`), with that of the plan of its loops in place of a `_RuleRegion`.
function _rule_kernel(rule::_MathRule)
    names, steps, returned = _rule_primal(rule)
    values = Dict{Symbol,Value}()
    named(name::Symbol, T = Any) = get!(() -> Value(name, T), values, name)
    named(number) = Value(gensym(:number), typeof(number))
    body, constants, callables, recipes = Any[], Any[], Any[], Any[]
    for (output, index, arguments) in steps
        if index === :local
            push!(body, Expr(:local, Expr(:(::), output, _rule_step_declared_type(arguments))))
            continue
        elseif output === nothing
            push!(body, Expr(:call, GlobalRef(@__MODULE__, :_input_check), QuoteNode(_rule_step_check(index)), arguments...))
            continue
        end
        target, op = output isa Symbol ? output : Expr(:tuple, output...), getfield(rule, :primal_ops)[index]
        if op isa _RuleRegion
            # As `prepare` lowers it: the kernels in the arms of a branch are code, too.
            ast, own_constants, own_callables, own_recipes = _lower_with_ops(_branch_regions(_native_lowering_plan(op.plan)))
            append!(body, _embedded_statements(ast, Any[arguments...], target, length(recipes)))
            append!(constants, own_constants), append!(callables, own_callables), append!(recipes, own_recipes)
        else
            push!(constants, _source_constant(op)), push!(callables, op)
            inputs = map(named, arguments)
            # Each step is a function of its own, which has to be told that an argument is a type.
            output isa Symbol && _rule_gives_type(op, inputs) && named(output, Type)
            push!(recipes, _rule_recipe(op, inputs, map(named, output isa Symbol ? (output,) : output)))
            push!(body, Expr(:(=), target, Expr(:call, Expr(:ref, _CALLABLES_ARG, length(recipes)), arguments...)))
        end
    end
    push!(body, Expr(:return, returned isa Symbol ? returned : Expr(:tuple, returned...)))
    ast = Expr(:function, Expr(:tuple, _CONSTANTS_ARG, _CALLABLES_ARG, names...), Expr(:block, body...))
    _prepared_kernel(rule, Tuple(constants), _native_table(ast, Tuple(callables)), map(named, names),
                     map(named, returned isa Symbol ? (returned,) : returned), _EXECUTION_PLAN, ast, Tuple(recipes))
end
_rule_kernel(rule, known) = get!(() -> _rule_kernel(rule), get!(() -> IdDict{Any,Any}(), known, _rule_kernel), rule)
# The arguments and the code of one operation of the cut's table, which keeps the code but
# not its text.
function _rule_code(f)
    record = _source_record(f)
    record !== nothing && getfield(record, :companion) !== nothing || return (), _NO_KERNEL_SOURCE
    Emission.operation_body((message...) -> error(message...), record)[1:2]
end
# Whether the value of an operation is a type, as that of `eltype(x)` or `float(eltype(x))`.
function _rule_gives_type(f, inputs)
    arguments, source = _rule_code(f)
    if source isa _NoKernelSource
        f isa Function && _source_record(f) === nothing || return false
        arguments = map(input -> input.name, inputs)
        source = Expr(:call, nameof(f), arguments...)
    end
    _names_number_type(source, _holding_types(arguments, inputs))
end
function _rule_recipe(f, inputs, outputs)
    op, (_, source) = f, _rule_code(f)
    if !(source isa _NoKernelSource)
        op = _KernelSourceOp(Val(:rule), Val(:fused), f, nothing, nothing, Emission.record_module(_source_record(f)), source)
    end
    Recipe(0, inputs, outputs, op, 1.0, nothing, false, source)
end

# The code of a rule for the arena, in the place of that of a `@traceable` method.
struct _RuleInArena{K}
    kernel::K
end
@inline (r::_RuleInArena)(arena, arguments::Vararg{Any,N}) where {N} = @inline _with_arena(arena, r.kernel)(arguments...)
# In the density of a gradient a rule stays as it is, so that Enzyme takes the derivative that
# its graph gives, and not that of the code of its value.
_for_a_derivative() = IdDict{Any,Any}(_MathRule => true)
# A rule that makes no array runs in a slot as it is.
function _looked_at(rule::_MathRule, known::IdDict{Any,Any})
    haskey(known, _MathRule) && return (; julias = false, marked = Any[], taken = nothing)
    get!(known, rule) do
        kernel = _rule_kernel(rule, known)
        form = _in_arena_or_julia(kernel, found -> _DeviceKernel(kernel, found), rule, _known_within(known))
        n, code = length(kernel.inputs), _RuleInArena(form)
        signature = Tuple{typeof(rule),ntuple(_ -> Any, n)...}
        taken = form isa _DeviceKernel && !_asks_for_types(kernel) && !_takes_storage(kernel, form) ? nothing :
            _TracedFunction(rule, (_TracedMethod{signature,n}(code),), Any[signature])
        (; julias = false, marked = Any[], taken)
    end
end
# A rule whose value asks for a type does so as a `@traceable` function does (`_names_asking`),
# also in the density of a gradient, where it runs on what the slot has.
_asks_by_name(rule::_MathRule, known, level) = _asks_for_types(_rule_kernel(rule, known))
# A rule that the kernel took from the code around it, as a derivative kernel can be, is a
# value that the code reads.
_slot_form(rule::_MathRule, known) = (own = _traced(rule, known); own === nothing ? nothing : _InArena(own))
function _takes_storage(k::PreparedKernel, form::_DeviceKernel)
    ast = _device_ast(k)
    !isempty(_array_locals!(Dict{Symbol,Any}(), ast)) || _makes_arrays(ast, _type_names(ast, nothing)) || _calls_fill(ast, nothing) || _calls_one_of(ast) ||
        ProceduresDevice._first_within(f -> f isa Union{_InArena,_TracedFunction} || _calls_derivative(f) ? true : nothing, form.callables) !== nothing
end
# A rule as plain data: without the plans of its loops, and without what only a position
# residual of ordinary Julia calls.
_without_plans(rule::_MathRule) = _with_operations(_without_plans, rule)
_without_plans(region::_RuleRegion{Name}) where {Name} = _RuleRegion{Name}(region.f, region.constants, _without_plans(region.callables), nothing)
_without_plans(ops::Tuple) = map(_without_plans, ops)
function _with_operations(change, rule::ScalarDerivativeRule{Name,N,Inputs,Primal,Cuts}) where {Name,N,Inputs,Primal,Cuts}
    ops = map(change, (rule.primal_ops, rule.cut_ops))
    ScalarDerivativeRule{Name,N,Inputs,Primal,Cuts,map(typeof, ops)...}(ops...)
end
function _with_operations(change, rule::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse,Staged,PO,FO,RO,SO,LO,Result,D}) where
        {Name,N,Inputs,Primal,Forward,Reverse,Staged,PO,FO,RO,SO,LO,Result,D}
    ops = map(change, (rule.primal_ops, rule.forward_ops, rule.reverse_ops, rule.staged_ops))
    DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse,Staged,map(typeof, ops)...,Nothing,Result,D}(ops..., nothing)
end
# What the kernel of a rule holds, also where another function calls the rule: a derivative
# that needs storage of its own, what only ordinary Julia runs, and data. A derivative in the
# value of a rule is none of the kernel that calls the rule, whose derivative is the rule's.
ProceduresDevice.within(t::_TracedFunction) = map(m -> m.code, t.methods)
ProceduresDevice.within(f::_KernelSource) = Tuple(x for x in values(_source_captures(f)) if x isa _TracedFunction)
ProceduresDevice.within(r::_RuleInArena) = (r.kernel,)
_calls_derivative(::_RuleInArena) = false
_with_moved(move, rule::_MathRule) = _with_operations(ops -> _with_moved(move, ops), rule)
_with_moved(move, region::_RuleRegion{Name}) where {Name} =
    _RuleRegion{Name}(region.f, _with_moved(move, region.constants), _with_moved(move, region.callables), region.plan)
_with_moved(move, r::_RuleInArena) = _RuleInArena(_with_moved(move, r.kernel))
function _with_moved(move, t::_TracedFunction{F,A,M,G,Added}) where {F,A,M,G,Added}
    methods = map(m -> _with_moved(move, m), t.methods)
    f = isbits(t.f) ? t.f : _LeftOnProcessor{F}()
    _TracedFunction{F,A,typeof(methods),typeof(f),Added}(f, methods)
end
# The function itself is called where only Julia's own arrays would do, which no device has.
struct _LeftOnProcessor{F} end
(::_LeftOnProcessor)(arguments...) = throw(ArgumentError("a function that holds arrays of ordinary Julia is called on a device"))
_with_moved(move, m::_TracedMethod{S,N,F,C,Asks}) where {S,N,F,C,Asks} = _TracedMethod{S,N}(_with_moved(move, m.code), C, Asks)
_with_moved(move, f::_KernelSource) = _KernelSource(_with_moved(move, _source_captures(f)), getfield(f, :companion), getfield(f, :native))
ProceduresDevice.moved(to, f::Union{_TracedFunction,_MathRule}) = _with_moved(x -> ProceduresDevice.moved(to, x), f)
# One rule in another, or in a function that a rule calls, is no recursion: as in
# `_source_callable_type(::Type{<:Union{_TracedFunction,_BoundToArena}})`.
_source_callable_type(::Type{<:Union{_RuleInArena,_DeviceKernel}}) = true
if hasfield(Method, :recursion_relation)
    for method in (which(Tuple{_RuleInArena,ProceduresDevice.Arena,Vararg{Any}}), which(Tuple{_BoundToArena{<:_WholeKernel},Vararg{Any}}),
            which(Tuple{typeof(ProceduresDevice.called),ProceduresDevice.Arena,_DeviceKernel,Vararg{Any}}))
        method.recursion_relation = _source_call_recursion_well_founded
    end
end
@inline _type_arguments(rule, ::_TracedMethod{S,K,<:_RuleInArena,nothing}, arguments::Vararg{Any,N}) where {S,K,N} = ()
