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
        form = _with_julias!(known, _in_arena_or_julia(kernel, found -> _DeviceKernel(kernel, found), rule, _known_within(known)))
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
# someone's own which it names, and those in what all these hold.
_rules_in(@nospecialize(x)) = first(_reached_from(x))
# Those of one type together: each call of a density is compared with them.
function _by_type(xs)
    found = IdDict{Any,Any}()
    foreach(y -> push!(get!(() -> Vector{typeof(y)}(), found, typeof(y)), y), xs)
    collect(Any, values(found))
end
# The rules; what can change of the values that functions hold; and every array on the way, the data
# among them. What a function captured or its code names is not among the data of a kernel. The operations
# of a rule are such functions, too. A rule in the graph of another one is none that the density calls.
# Then what the code on the way asks of two arrays (`_COMPARES_NOTHING`), with the arrays of any kind, also views
# and ranges, and those among them that functions hold.
function _reached_from(@nospecialize(x), in_rules = false)
    rules, held, seen, asks = Any[], Base.IdSet{Any}(), Base.IdSet{Any}(), Ref(_COMPARES_NOTHING)
    function look(@nospecialize(ex), @nospecialize(value))
        asks[] |= _compares_arrays(ex, value)
        Meta.isexpr(ex, (:call, :block)) || look_at(_value_asked(ex, value), true)
        # Nothing is what is looked for, so the search goes on to the end.
        false
    end
    function look_at(@nospecialize(x), by_a_function)
        x isa _MathRule && !in_rules && (push!(rules, x); return)
        # Nothing stands behind most names: no value at all, or an operation of Julia.
        (x === nothing || x isa Function && nfields(x) == 0 && parentmodule(typeof(x)) in (Base, Core)) && return
        x isa Union{ProceduresDevice._HoldsNone,_CodeObject} && return
        known = by_a_function ? held : seen
        x in known && return
        push!(known, x)
        if x isa GlobalRef
            # Follow the named value. The binding itself leads into Julia's compiler tables.
            look_at(_value_named(x, nothing), true)
        elseif x isa _MathRule
            # Only a rule needs its graph lowered. Inferring that work here even for ordinary
            # functions lets a new method of `similar` invalidate the search on Julia 1.12.
            Base.inferencebarrier(_found_in_rule)(look, x)
            look_at(_used_ops(x), true)
        elseif x isa PreparedKernel
            _found_at(look, x)
            look_at(getfield(x, :constants), by_a_function)
            callables = getfield(x, :callables)
            for k in 1:nfields(callables)
                f = getfield(callables, k)
                f isa Function || look_at(f, by_a_function)
            end
        elseif x isa _ElementStorage
            # What numbers and the like have besides their bits is the same for all.
            isbitstype(eltype(x)) ? isempty(x) || look_at(first(x), by_a_function) :
                foreach(k -> isassigned(x, k) && look_at(x[k], by_a_function), eachindex(x))
        elseif x isa Union{Dict,IdDict,Base.ImmutableDict}
            # By its entries: the storage behind them also has places without one, which can look like values.
            for (key, value) in x
                look_at(key, by_a_function)
                look_at(value, by_a_function)
                isbitstype(eltype(x)) && break
            end
        elseif !(x isa Union{Task,IO,Core.CodeInfo})
            # Loops and no closures: Julia would compile one of those for each type of `x`, which takes longer than the search.
            inside = by_a_function || x isa Function
            for k in 1:nfields(x)
                isdefined(x, k) && look_at(getfield(x, k), inside)
            end
            if x isa Function
                captured = _captured(x)
                for k in 1:nfields(captured)
                    look_at(getfield(captured, k), true)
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
            asks[] |= _read_method!(names, match.method)
            for named in names
                named isa Type ? _has_values(named) && look_in(named) : look_at(named, true)
            end
        end
    end
    look_at(x, false)
    of_any_kind(ys) = Any[y for y in ys if y isa AbstractArray]
    rules, Any[y for y in held if ismutable(y) && !(y isa Function)], Any[y for y in union(seen, held) if y isa _ElementStorage],
        (; asks = asks[], arrays = of_any_kind(union(seen, held)), by_functions = of_any_kind(held))
end
# What code asks of two arrays: nothing, whether they are one (`===`), whether they share memory, or both.
const _COMPARES_NOTHING, _COMPARES_OBJECTS, _COMPARES_MEMORY = 0, 1, 2
_tells_memory(@nospecialize(f)) = f === Base.mightalias || f === Base.dataids || f === Base.pointer
_tells_objects(@nospecialize(f)) = f === (===) || f === (!==) || f === Base.objectid || f === Base.pointer_from_objref || f === IdDict || f === Base.IdSet
# What a value that `===` compares with can be and is no array, so that the answer is no for each array.
const _NO_ARRAY = Union{Number,Nothing,Missing,Symbol,AbstractString,AbstractChar,Type,Function,Module}
_gives_no_array(@nospecialize(f)) = f === typeof || f === eltype || f === length || f === ndims || f === size || f === firstindex ||
    f === lastindex || f === sizeof || f === nameof
# In the code of a kernel, whose names have the values `value(name)`. That is a closure of other types in each kernel.
function _compares_arrays(@nospecialize(ex), @nospecialize(value))
    Meta.isexpr(ex, (:call, :block)) || !_tells_memory(_value_asked(ex, value)) || return _COMPARES_MEMORY
    # Of a function alone, nothing says what it gets.
    ex isa Expr || return ex isa Function && _tells_objects(ex) ? _COMPARES_OBJECTS : _COMPARES_NOTHING
    args = ex.args
    for (k, a) in enumerate(args)
        _tells_objects(_value_asked(a, value)) || continue
        # Where it compares two things of which one is no array, the answer is no for each array. As a value, in
        # any other place, it can get arrays.
        beside = ex.head === :comparison && 1 < k < length(args) ? (k - 1, k + 1) : ex.head === :call && k == 1 && length(args) == 3 ? (2, 3) : ()
        isempty(beside) || !_is_no_array(args[beside[1]], value) && !_is_no_array(args[beside[2]], value) || continue
        return _COMPARES_OBJECTS
    end
    _COMPARES_NOTHING
end
_value_asked(@nospecialize(a), @nospecialize(value)) = a isa Function ? a : value(a)
function _is_no_array(@nospecialize(a), @nospecialize(value))
    a isa QuoteNode && return a.value isa _NO_ARRAY
    a isa _NO_ARRAY && !(a isa Symbol) || a === :nothing || a === :missing || Meta.isexpr(a, :call) && _gives_no_array(_value_asked(a.args[1], value)) && return true
    v = value(a)
    v !== nothing && v isa _NO_ARRAY
end
# What the code that Julia has lowered a method to asks of two arrays. Its names go to `named`. A plain function for every
# kind of place in the code: Julia compiles it once, where a closure would be compiled for each kind, at the first search.
function _read_method!(named, m::Method)
    asks = _COMPARES_NOTHING
    isdefined(m, :source) && m.source !== nothing && !Base.hasgenerator(m) || return asks
    code = Base.uncompressed_ir(m).code
    for x in code
        # A name in a statement of its own counts where it is used.
        asks |= _read_code!(named, x, code, !(_lowered_value(x, code) isa Union{Function,Type}))
    end
    asks
end
# `asking`: nothing around `x` has answered yet. What another statement gives is a name there, and no second one here.
function _read_code!(named, @nospecialize(x), code, asking)
    asks, value = _COMPARES_NOTHING, _lowered_value(x, code)
    value === nothing || x isa Core.SSAValue || push!(named, value)
    if asking && value isa Union{Function,Type}
        asks, asking = _tells_memory(value) ? _COMPARES_MEMORY : _tells_objects(value) ? _COMPARES_OBJECTS : _COMPARES_NOTHING, false
    elseif asking && Meta.isexpr(x, :call, 3) && _tells_objects(_lowered_value(x.args[1], code))
        _reads_no_array(x.args[2], code) || _reads_no_array(x.args[3], code) || (asks = _COMPARES_OBJECTS)
        asking = false
    end
    if x isa Expr
        for a in x.args
            asks |= _read_code!(named, a, code, asking)
        end
    elseif x isa Core.GotoIfNot
        asks |= _read_code!(named, x.cond, code, asking)
    elseif x isa Core.ReturnNode && isdefined(x, :val)
        asks |= _read_code!(named, x.val, code, asking)
    end
    asks
end
function _reads_no_array(@nospecialize(x), code)
    x isa Core.SSAValue && (x = code[x.id])
    x isa GlobalRef && !_global_isconst(x.mod, x.name) && return false
    x === nothing || x isa QuoteNode && x.value === nothing || x isa GlobalRef && x.name === :nothing || Meta.isexpr(x, :static_parameter) ||
        Meta.isexpr(x, :call) && _gives_no_array(_lowered_value(x.args[1], code)) || (v = _lowered_value(x, code); v !== nothing && v isa _NO_ARRAY)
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
# For a method of arrays (procedure_backends/device/one_array.jl), with the code of the rules.
_asked_and_held(@nospecialize(f)) = last(_reached_from(f isa ProceduresDevice.DeviceGradient ? (_native_density(f.density), f.data...) : f, true))
ProceduresDevice._arrays_in_code(@nospecialize(f)) = _asked_and_held(f).arrays
function ProceduresDevice._comparison(@nospecialize(f))
    (; asks, arrays, by_functions) = _asked_and_held(f)
    asks == _COMPARES_NOTHING ? nothing :
        ProceduresDevice._Comparison(asks & _COMPARES_OBJECTS != 0, asks & _COMPARES_MEMORY != 0, _by_type(arrays), _by_type(by_functions))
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
_with_rules_of_arrays(f, calls) = f
function _with_rules_of_arrays(c::ProceduresDevice.DeviceGradient, calls)
    native = _native_density(c.density)
    # Its own data stand behind what the method gives it.
    rule = _rule_of_arrays(_rules_of(c), native, Any[Any[types..., map(Core.Typeof, c.data)...] for types in calls])
    rule === nothing && return c
    why = string("the derivative rule `", _rule_name(rule), "` ", _takes_arrays(rule) ? "takes" : "can be given", " an array, and adds to the derivative of that array in place")
    ProceduresDevice.DeviceGradient(_protected(ProceduresDevice.OnJulias(native, why), c.data), c.data)
end
# A rule that a density names and that gets something else than numbers, or `nothing`. Where a
# graph does not say what it takes, the types tell it that Julia infers.
function _rule_of_arrays(rules, native, calls)
    k = something(findfirst(_takes_arrays, rules), findfirst(!_takes_numbers, rules), Some(nothing))
    k === nothing || !_takes_arrays(rules[k]) && !isempty(calls) && all(types -> _rules_get_numbers(Tuple{typeof(native),types...}), calls) ? nothing : rules[k]
end
_declared_inputs(rule::DerivativeRule) = (result = _rule_result(rule); result === nothing ? (Any,) : fieldtypes(result.parameters[1]))
_takes_arrays(rule) = rule isa DerivativeRule && any(T -> T <: AbstractArray, _declared_inputs(rule))
_takes_numbers(rule) = rule isa ScalarDerivativeRule || all(T -> T <: Number, _declared_inputs(rule))
# Whether each call of a rule in the code for this signature, and in what that calls, has numbers
# only. It follows each value whose type says that it is or holds a function that is not Julia's.
# `false` where such a call has arguments of unknown types, where what is called is unknown, as from
# a `Vector{Any}`, or where no method takes this signature, which is then not that of the call.
function _rules_get_numbers(signature, seen = Base.IdSet{Any}())
    signature in seen && return true
    push!(seen, signature)
    # Code that is made for the types of its arguments needs them all.
    Base.isdispatchtuple(signature) || return false
    bodies = _code_typed_by_type(signature; optimize = false)
    # Further in, a call that no method takes is an error, as that of `sum(f, q)` for an empty `q`.
    isempty(bodies) && return length(seen) > 1
    for (code, _) in bodies
        code isa Core.CodeInfo || return false
        for stmt in code.code
            ex = Meta.isexpr(stmt, :(=)) ? stmt.args[2] : stmt
            Meta.isexpr(ex, :call) || continue
            _call_gets_numbers(Any[_type_in(code, x) for x in ex.args], seen) || return false
        end
    end
    true
end
# The type of an argument. Code that is not optimised also has the parameters of a method, and a
# variable with the type that it has at that place.
function _type_in(code, x)
    if Meta.isexpr(x, :static_parameter, 1) && code.parent isa Core.MethodInstance
        P = code.parent.sparam_vals[x.args[1]]
        return P isa TypeVar ? Any : Core.Typeof(P)
    end
    T = Core.Compiler.widenconst(isdefined(Core.Compiler, :TypedSlot) && x isa Core.Compiler.TypedSlot ? x.typ : _pr_ir_value(code, x))
    # Inference gives `Type{V}` for a type `V`. From Julia 1.14 on that is not the type of `V`, by which Julia dispatches.
    V = _type_value(T)
    V === nothing ? T : Core.Typeof(V)
end
function _call_gets_numbers(types, seen)
    # An argument without a value: Julia never comes to this call.
    any(T -> T === Union{}, types) && return true
    F = first(types)
    F isa DataType && F <: _MathRule && return all(T -> T <: Number, types[2:end])
    # A call of a type makes a value of it. The type of a type is no `DataType` from Julia 1.14 on.
    makes = _type_value(F) !== nothing
    (makes || F isa DataType) && Base.isdispatchtuple(Tuple{F}) || return false
    any(_holds_a_function, types) || !(makes || _ours_or_julias(parentmodule(F))) || return true
    if F === typeof(Core._apply_iterate) && all(T -> T isa DataType && T <: Tuple && !Base.isvatuple(T), types[4:end])
        return _call_gets_numbers(reduce(vcat, map(T -> collect(Any, fieldtypes(T)), types[4:end]); init = Any[types[3]]), seen)
    end
    F <: Core.Builtin && F !== Core.Builtin && return !any(f -> F === typeof(f), _CALLING_BUILTINS)
    _rules_get_numbers(Tuple{types...}, seen)
end
# Those of Julia's builtin functions that call another one which they are given.
const _CALLING_BUILTINS = _tuple(getglobal(Core, name) for name in (:_apply_iterate, :invoke, :invoke_in_world, :_call_latest, :invokelatest, :_call_in_world, :_call_in_world_total,
    :finalizer, :modifyfield!, :modifyglobal!, :memoryrefmodify!) if isdefined(Core, name))
# Whether a value of this type is, or holds, a function that is not Julia's.
function _holds_a_function(@nospecialize(T), seen = Base.IdSet{Any}())
    T isa Union && return any(P -> _holds_a_function(P, seen), Base.uniontypes(T))
    T isa UnionAll && return _holds_a_function(Base.unwrap_unionall(T), seen)
    V = _type_value(T)
    V === nothing || return _holds_a_function(V, seen)
    T isa DataType && !(T in seen) || return false
    push!(seen, T)
    others = !_ours_or_julias(parentmodule(T))
    T <: Union{RuntimeGeneratedFunctions.RuntimeGeneratedFunction,_KernelSource,PreparedKernel,_MathRule} || T <: Function && others ||
        any(P -> P isa Type && _holds_a_function(P, seen), T.parameters) || others && isconcretetype(T) && any(P -> _holds_a_function(P, seen), fieldtypes(T))
end

# --- a density that can write ------------------------------------------------------------

# With Julia's own arrays, a function of someone's own can write into what it is given. So a density
# that names a rule and runs with them gets copies, unless it is a kernel that calls no such function
# and has none in its data. A method gives none. A density without a rule is as before.
_on_own_arrays(density, data) = density
_on_own_arrays(d::_NamesRule, data) = d.density isa ProceduresDevice.OnJulias ? _protected(d.density, data) : d
function _protected(d::ProceduresDevice.OnJulias, data)
    d.f isa ProceduresDevice.OnCopies && return d
    _, held, arrays = _reached_from((d.f, data...), true)
    f = d.f isa PreparedKernel && !_can_write(d.f) ? d.f : ProceduresDevice.OnCopies(d.f, _by_type(held))
    ProceduresDevice.OnJulias(f, d.why, d.by_place, _by_type(arrays))
end
_can_write(k::PreparedKernel) = any(c -> _holds_a_function(typeof(c)), k.constants) || _found_at(_calls_someones, k) !== nothing
function _calls_someones(ex, value)
    Meta.isexpr(ex, (:call, :block)) && return false
    f = ex isa Function ? ex : value(ex)
    f isa _MathRule ? _found_in_rule(_calls_someones, f) !== nothing : f isa Function && !(f isa Union{_Fill,RuntimeGeneratedFunctions.RuntimeGeneratedFunction}) && !_ours_or_julias(_module_of(f))
end
# `_found_at` for a rule, in each part of its graph that a gradient runs: also the code of the
# derivative gets the arrays.
_found_in_rule(asks, rule) = _found_in_ops(asks, _used_ops(rule))
_used_ops(rule::ScalarDerivativeRule) = (rule.primal_ops, rule.cut_ops)
_used_ops(rule::DerivativeRule) = (rule.primal_ops, rule.reverse_ops, rule.staged_ops)
_found_in_ops(asks, ops::Tuple) = _first_found(op -> _found_in_ops(asks, op), ops)
function _found_in_ops(asks, op::_RuleRegion)
    op.plan === nothing && return op
    _, _, callables, recipes = _lower_with_ops(_branch_regions(_native_lowering_plan(op.plan)))
    _first_found(((f, r),) -> _found_in_step(asks, f, r), zip(callables, recipes))
end
_found_in_ops(asks, op) = _found_in_step(asks, op, _rule_recipe(op, map(name -> Value(name, Any), Tuple(first(_rule_code(op)))), ()))
# A kernel with copies of the data that it is bound to, and a child of it with those of its own.
function ProceduresDevice._on_copies(k::PreparedKernel, copies)
    constants, callables = ProceduresDevice._on_copies(k.constants, copies), map(f -> _child_on_copies(f, copies), k.callables)
    _kernel_new_instance(typeof(k), (k.f, constants, callables, k.inputs, k.outputs, k.plan, k.ast, k.lowered_recipes, k.rebinding, k.simplify, k.asks))::typeof(k)
end
# The table by which the return of a kernel finds its stored arrays (`bound_results.jl`) is made anew
# for the copies, by where they are. The arrays in it are compared on their own.
ProceduresDevice._is_as_given(own::_BoundStorage, given::_BoundStorage, copies) = true
_child_on_copies(f, copies) = f
_child_on_copies(k::PreparedKernel, copies) = ProceduresDevice._on_copies(k, copies)
_child_on_copies(c::_KernelPreparedChild, copies) = _KernelPreparedChild(c.name, ProceduresDevice._on_copies(c.kernel, copies), c.lane)
_child_on_copies(c::_KernelSignatureCallable, copies) = _KernelSignatureCallable(_child_on_copies(c.target, copies), c.signature)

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
_source_callable_type(::Type{<:_RuleInArena}) = true
if hasfield(Method, :recursion_relation)
    which(Tuple{_RuleInArena,ProceduresDevice.Arena,Vararg{Any}}).recursion_relation = _source_call_recursion_well_founded
end
@inline _type_arguments(rule, ::_TracedMethod{S,K,<:_RuleInArena,nothing}, arguments::Vararg{Any,N}) where {S,K,N} = ()
