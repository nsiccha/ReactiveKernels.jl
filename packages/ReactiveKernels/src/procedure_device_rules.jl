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
        n = length(kernel.inputs)
        signature = Tuple{typeof(rule),ntuple(_ -> Any, n)...}
        code = if _compares(kernel) === nothing
            form = _DeviceKernel(kernel, _known_within(known))
            _takes_storage(kernel, form) ? _RuleInArena(form) : nothing
        else
            _TellsArrays()
        end
        taken = code === nothing ? nothing : _TracedFunction(rule, (_TracedMethod{signature,n}(code),), Any[signature])
        (; julias = false, marked = Any[], taken)
    end
end

# --- a rule in a kernel that is compiled for a device ------------------------------------

# Enzyme takes a rule of numbers there by the code of its value, and says nothing
# (`benchmark/repro_enzyme_rule_in_kernel.jl`). So a density that names a rule says so by its
# type, and a launch that compiles it is refused. Ordinary calls, also of a rule for its value, are
# not. To be removed when that program prints the derivative of the rule in the kernel.
struct _NamesRule{Name,D}
    density::D
end
_naming_a_rule(density, rules) = isempty(rules) ? density : _NamesRule{_rule_name(first(rules)),typeof(density)}(density)
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, d::_NamesRule, arguments::Vararg{Any,N}) where {N} = ProceduresDevice.called(arena, d.density, arguments...)
ProceduresDevice.within(d::_NamesRule) = (d.density,)
ProceduresDevice.moved(to, d::_NamesRule{Name}) where {Name} = (density = ProceduresDevice.moved(to, d.density); _NamesRule{Name,typeof(density)}(density))
_named_rule(density) = nothing
_named_rule(::_NamesRule{Name}) where {Name} = Name
function check_rules_compile(callees)
    name = ProceduresDevice._first_within(c -> c isa ProceduresDevice.DeviceGradient ? _named_rule(c.density) : nothing, callees)
    name === nothing || throw(Procedures.ProcedureError(string("a kernel that is compiled for a device would not use the derivative that the rule `", name,
        "` gives, but that of the code of its value; take this gradient on a processor, with `launch!(method, numbers, results, inputs)` for ordinary arrays")))
end
# The rules that a kernel or a function can call: those that its own code names, that of the functions of
# someone's own which it names, and those in what all these hold. A rule in the graph of another one is none of them.
function _rules_in(@nospecialize(x))
    rules, seen = Any[], Base.IdSet{Any}()
    function look(@nospecialize(ex), @nospecialize(value))
        Meta.isexpr(ex, (:call, :block)) || look_at(_value_asked(ex, value))
        # Nothing is what is looked for, so the search goes on to the end.
        false
    end
    function look_at(@nospecialize(x))
        x isa _MathRule && (push!(rules, x); return)
        # Nothing stands behind most names: no value at all, or an operation of Julia.
        (x === nothing || x isa Function && nfields(x) == 0 && parentmodule(typeof(x)) in (Base, Core)) && return
        x isa Union{ProceduresDevice._HoldsNone,_CodeObject} && return
        x in seen && return
        push!(seen, x)
        if x isa GlobalRef
            # Follow the named value. The binding itself leads into Julia's compiler tables.
            look_at(_value_named(x, nothing))
        elseif x isa PreparedKernel
            _found_at(look, x)
            look_at(getfield(x, :constants))
            callables = getfield(x, :callables)
            for k in 1:nfields(callables)
                f = getfield(callables, k)
                f isa Function || look_at(f)
            end
        elseif x isa _ElementStorage
            # What numbers and the like have besides their bits is the same for all.
            isbitstype(eltype(x)) ? isempty(x) || look_at(first(x)) :
                foreach(k -> isassigned(x, k) && look_at(x[k]), eachindex(x))
        elseif x isa Union{Dict,IdDict,Base.ImmutableDict}
            # By its entries: the storage behind them also has places without one, which can look like values.
            for (key, value) in x
                look_at(key)
                look_at(value)
                isbitstype(eltype(x)) && break
            end
        elseif !(x isa Union{Task,IO,Core.CodeInfo})
            # Loops and no closures: Julia would compile one of those for each type of `x`, which takes longer than the search.
            for k in 1:nfields(x)
                isdefined(x, k) && look_at(getfield(x, k))
            end
            if x isa Function
                captured = _captured(x)
                for k in 1:nfields(captured)
                    look_at(getfield(captured, k))
                end
            end
            look_in(typeof(x))
        end
    end
    # By the type: a function that another one makes has none of its values yet. An object can be called, too.
    function look_in(@nospecialize(F))
        (_ours_or_julias(parentmodule(F)) || F in seen) && return
        push!(seen, F)
        for match in something(Base._methods_by_ftype(Tuple{F,Vararg{Any}}, -1, Base.get_world_counter()), ())
            names = Any[]
            _read_method!(names, match.method)
            for named in names
                named isa Type ? _has_values(named) && look_in(named) : look_at(named)
            end
        end
    end
    look_at(x)
    rules
end
_value_asked(@nospecialize(a), @nospecialize(value)) = a isa Function ? a : value(a)
# The names and constants in the code that Julia has lowered a method to. Plain functions: Julia compiles them once,
# where a closure would be compiled for each kind of place in the code, at the first search.
function _read_method!(named, m::Method)
    isdefined(m, :source) && m.source !== nothing && !Base.hasgenerator(m) || return
    code = Base.uncompressed_ir(m).code
    foreach(x -> _read_code!(named, x, code), code)
end
# What another statement gives is a name there, and no second one here.
function _read_code!(named, @nospecialize(x), code)
    value = _lowered_value(x, code)
    value === nothing || x isa Core.SSAValue || push!(named, value)
    if x isa Expr
        foreach(a -> _read_code!(named, a, code), x.args)
    elseif x isa Core.GotoIfNot
        _read_code!(named, x.cond, code)
    elseif x isa Core.ReturnNode && isdefined(x, :val)
        _read_code!(named, x.val, code)
    end
    nothing
end
# What lowered code reads at one place, if that is a name or a constant, else `nothing`. From Julia 1.12 on,
# a global has a statement of its own, and so has one with the name of its module.
function _lowered_value(@nospecialize(x), code)
    x isa Core.SSAValue && (x = code[x.id])
    x isa GlobalRef && return isdefined(x.mod, x.name) ? getglobal(x.mod, x.name) : nothing
    x isa QuoteNode && return x.value
    Meta.isexpr(x, :call, 3) && _lowered_value(x.args[1], code) === getproperty || return x isa Expr || parentmodule(typeof(x)) === Core && !(x isa Union{Function,Type,AbstractArray}) ? nothing : x
    mod, name = _lowered_value(x.args[2], code), _lowered_value(x.args[3], code)
    mod isa Module && name isa Symbol && isdefined(mod, name) ? getglobal(mod, name) : nothing
end
_has_values(@nospecialize(T)) = (D = Base.unwrap_unionall(T); D isa DataType && (D <: Function || isstructtype(D) && !isabstracttype(D)))
# Those of a gradient: one can also be among the data that its density is called with.
_rules_of(c::ProceduresDevice.DeviceGradient) = (native = _native_density(c.density); _rules_in(isempty(c.data) ? native : (native, c.data...)))
_rule_name(::DerivativeRule{Name}) where {Name} = Name
_rule_name(::ScalarDerivativeRule{Name}) where {Name} = Name

# --- a rule of arrays in a density -------------------------------------------------------

# A rule adds the cotangent of an array to the derivative of that array, in place. What a density in
# a slot reads and makes has no such place: it is computed where it is read. So a density that gives
# a rule an array runs with Julia's own. That is decided here, before a step of the method runs.
_with_rules_of_arrays(f) = f
function _with_rules_of_arrays(c::ProceduresDevice.DeviceGradient)
    rule = _rule_of_arrays(_rules_of(c))
    rule === nothing && return c
    why = string("the derivative rule `", _rule_name(rule), "` ", _takes_arrays(rule) ? "takes" : "does not declare its inputs as numbers, so it can be given",
        " an array, and adds to the derivative of that array in place")
    ProceduresDevice.DeviceGradient(ProceduresDevice.OnJulias(_native_density(c.density), why), c.data)
end
# A rule that a density names and that does not declare numbers only, or `nothing`.
_rule_of_arrays(rules) = (k = something(findfirst(_takes_arrays, rules), findfirst(!_takes_numbers, rules), Some(nothing)); k === nothing ? nothing : rules[k])
_declared_inputs(rule::DerivativeRule) = (result = _rule_result(rule); result === nothing ? (Any,) : fieldtypes(result.parameters[1]))
_takes_arrays(rule) = rule isa DerivativeRule && any(T -> T <: AbstractArray, _declared_inputs(rule))
_takes_numbers(rule) = rule isa ScalarDerivativeRule || all(T -> T <: Number, _declared_inputs(rule))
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
_with_moved(move, m::_TracedMethod{S,N,F,C}) where {S,N,F,C} = _TracedMethod{S,N}(_with_moved(move, m.code), C)
_with_moved(move, f::_KernelSource) = _KernelSource(_with_moved(move, _source_captures(f)), getfield(f, :companion), getfield(f, :native))
ProceduresDevice.moved(to, f::Union{_TracedFunction,_MathRule}) = _with_moved(x -> ProceduresDevice.moved(to, x), f)
# One rule in another, or in a function that a rule calls, is no recursion: as in
# `_source_callable_type(::Type{<:Union{_TracedFunction,_BoundToArena}})`.
_source_callable_type(::Type{<:_RuleInArena}) = true
if hasfield(Method, :recursion_relation)
    which(Tuple{_RuleInArena,ProceduresDevice.Arena,Vararg{Any}}).recursion_relation = _source_call_recursion_well_founded
end
@inline _type_arguments(rule, ::_TracedMethod{S,K,<:_RuleInArena,nothing}, arguments::Vararg{Any,N}) where {S,K,N} = ()
