# What a kernel's code says of its values, for the questions about the type of an array in
# `procedure_device_julias.jl`: whether a value can be an array of the arena, whether what it
# holds can, and which types it is or holds. Each name has one answer, for all that it gets.

# `value` and `entries` are 0 for never, 2 for perhaps, and 1 for only where an input of the
# kernel holds arrays, as a list does: a call says that (`_given_lists`). `held` is 0 for no
# type of an array, 1 for the type of a value with 1, 2 for one that the code does not say, 3
# for the type of a value that can be an array, 4 for one of Julia's arrays, and 5 for what is
# read from such a type, as its name. `type` is the declared one, or `nothing`.
struct _Said
    type::Any
    value::Int
    entries::Int
    held::Int
end
const _UNKNOWN, _NUMBER, _NOT_YET = _Said(nothing, 2, 2, 2), _Said(nothing, 0, 0, 0), _Said(Union{}, 0, 0, 0)
_said_either(a::_Said, b::_Said) = a === b ? a :
    _Said(a.type === Union{} ? b.type : b.type === Union{} || a.type === b.type ? a.type : nothing,
        max(a.value, b.value), max(a.entries, b.entries), max(a.held, b.held))
_said_all(all) = foldl(_said_either, all; init = _NOT_YET)
_type_held(value) = value == 2 ? 3 : value
# A list, or anything else, that holds this; what one holds; and an operand of a broadcast.
_said_list(s::_Said) = _Said(nothing, 2, max(s.value, s.entries), s.held)
function _said_entry(s::_Said)
    E = s.type === Union{} ? nothing : _said_entry_type(s.type)
    E === nothing && return _Said(nothing, s.entries, s.entries, s.held)
    of = _said_of_type(E)
    _Said(E, min(of.value, s.entries), min(of.entries, s.entries), of.held == 0 ? 0 : s.held)
end
_said_operand(s::_Said) = s.value == 0 ? s : _said_entry(s)
_said_entry_type(@nospecialize(T)) = T isa Type && T <: Union{AbstractArray,Tuple,NamedTuple,Base.RefValue} ? eltype(T) : T isa Type && T <: AbstractDict ? Base.valtype(T) : nothing
# One of a declared type. Of a `given` one, an input, a call says what it holds.
function _said_of_type(@nospecialize(T), given = false)
    T isa Type && T !== Any || return _Said(nothing, 2, given ? 1 : 2, 2)
    E = _said_entry_type(T)
    none = _holds_no_array(T) && typeintersect(T, Type) === Union{}
    entries = none || E !== nothing && _holds_no_array(E) ? 0 : given && !_lists_arrays(T, E) ? 1 : 2
    held = none || E !== nothing && E !== Any && typeintersect(E, Type) === Union{} && _said_entry_type(E) === nothing ? 0 : 2
    _Said(T, _holds_no_array(T) ? 0 : 2, entries, held)
end
_lists_arrays(@nospecialize(T), @nospecialize(E)) = E !== nothing && (E <: AbstractArray ||
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) && any(F -> F <: AbstractArray, fieldtypes(T)))
# One that the code has as a value.
_said_of(@nospecialize(x), given = false) = x isa Type ? _Said(nothing, 0, 0, _has_julias(x) ? 4 : 0) : x === typeof ? _Said(nothing, 0, 0, 3) :
    x isa Function ? _NUMBER : (s = _said_of_type(typeof(x), given); s.held == 0 ? s : _Said(s.type, s.value, s.entries, _held_in(x)))
_held_in(@nospecialize(x), depth = 3) = x isa Type ? (_has_julias(x) ? 4 : 0) : depth == 0 || !(x isa Union{Tuple,NamedTuple,Array,AbstractSet,AbstractDict,Base.RefValue}) ? 2 :
    maximum(y -> _said_of_type(typeof(y)).held == 0 ? 0 : _held_in(y, depth - 1), x isa AbstractDict ? Iterators.flatten((keys(x), values(x))) : _held_values(x); init = 0)

# The names of some code. `values` are all that a name gets there, in the order of the code,
# `methods` counts those of the functions, and `inputs` says what comes from outside. The
# names in `top` are variables in all of the code. `captures` are the values that names have
# from where the kernel was defined, and `mod` gives the others.
mutable struct _Names
    const mod::Union{Module,Nothing}
    const captures::NamedTuple
    const inputs::Any
    const top::Set{Symbol}
    const order::Vector{Symbol}
    const values::Dict{Symbol,Vector{Any}}
    const methods::Dict{Symbol,Int}
    const said::Dict{Symbol,_Said}
    settled::Bool
end
function _Names(ex, mod, captures, inputs)
    around = _Names(mod, captures, inputs, union(Set{Symbol}(keys(inputs)), _locals(ex, true)), Symbol[], Dict{Symbol,Vector{Any}}(), Dict{Symbol,Int}(), Dict{Symbol,_Said}(), false)
    _values!(around, ex)
    around
end
# An entry of `of`, one that is written into a value, and one of which the code says nothing.
struct _EntryOf
    of::Any
end
struct _Stored
    value::Any
end
struct _Unsaid end
function _gets!(around, name, value)
    haskey(around.values, name) || push!(around.order, name)
    push!(get!(Vector{Any}, around.values, name), value)
    nothing
end
_gets_entries!(around, target, of) = target isa Symbol ? _gets!(around, target, _EntryOf(of)) :
    Meta.isexpr(target, :(::)) ? _gets_entries!(around, target.args[1], of) : foreach(name -> _gets!(around, name, _EntryOf(_EntryOf(of))), _targets(target))
_values!(around, ex) = nothing
function _values!(around, ex::Expr)
    ex.head in (:quote, :inert) && return nothing
    if _defines_function(ex)
        name = ex.head === :-> ? nothing : _defined_name(ex.args[1])
        foreach(p -> _gets!(around, p, _Unsaid()), _parameters(ex.args[1]))
        name === nothing && return foreach(a -> _values!(around, a), ex.args[2:end])
        # A function stands for what it gives.
        around.methods[name] = get(around.methods, name, 0) + 1
        foreach(a -> _gets!(around, name, a), _given_by(ex))
        return foreach(a -> _values!(around, a), ex.args[2:end])
    elseif ex.head in (:for, :generator)
        # A `for` has its loops first and a comprehension has them last.
        loops, body = ex.head === :for ? (_bindings(ex.args[1]), ex.args[2]) : (ex.args[2:end], ex.args[1])
        for loop in loops, a in (Meta.isexpr(loop, :filter) ? loop.args : (loop,))
            Meta.isexpr(a, :(=), 2) || (_values!(around, a); continue)
            _gets_entries!(around, a.args[1], a.args[2])
            _values!(around, a.args[2])
        end
        return _values!(around, body)
    elseif _assigns(ex)
        target, value = ex.args[1], ex.args[2]
        ex.head === :(=) || (value = Expr(:call, Symbol(chop(String(ex.head))), target, value))
        if target isa Symbol
            _gets!(around, target, value)
        elseif Meta.isexpr(target, :(::), 2) && target.args[1] isa Symbol
            _gets!(around, target.args[1], Expr(:(::), value, target.args[2]))
        elseif Meta.isexpr(target, :ref) && target.args[1] isa Symbol
            _gets!(around, target.args[1], _Stored(value))
        else
            foreach(name -> _gets!(around, name, _EntryOf(value)), _targets(target))
        end
    elseif ex.head === :.= && ex.args[1] isa Symbol
        _gets!(around, ex.args[1], _Stored(_EntryOf(ex.args[2])))
    elseif ex.head === :call && length(ex.args) > 2 && ex.args[2] isa Symbol && any(f -> f === _value_named(ex.args[1], around.mod), (push!, pushfirst!, append!, insert!, setindex!, fill!))
        foreach(a -> _gets!(around, ex.args[2], _Stored(a)), ex.args[3:end])
    end
    foreach(a -> _values!(around, a), ex.args)
end
_defines_function(ex) = ex.head in (:->, :function) || ex.head === :(=) && _runs_later(ex)
_defined_name(signature) = Meta.isexpr(signature, :call) ? (first(signature.args) isa Symbol ? first(signature.args) : nothing) :
    Meta.isexpr(signature, :where) || Meta.isexpr(signature, :(::)) ? _defined_name(signature.args[1]) : nothing
# What a function's code can give: its last value, and each `return`.
_given_by(ex) = length(ex.args) < 2 ? Any[] : _returned!(Any[ex.args[2]], ex.args[2])
_returned!(all, ex) = all
function _returned!(all, ex::Expr)
    ex.head === :return && push!(all, only(ex.args))
    _defines_function(ex) || foreach(a -> _returned!(all, a), ex.args)
    all
end

# What `a` stands for in the code: a function or a type, or `nothing`.
_named(a, own, around) = !(a isa Symbol) ? _value_named(a, around.mod) : a in own || haskey(around.values, a) && a in around.top ? nothing :
    haskey(around.captures, a) ? (c = around.captures[a]; c isa Union{Function,Type} ? c : nothing) : _value_named(a, around.mod)

# The names that are variables somewhere in the code.
_anywhere(around) = union(around.top, around.order)
function _settle!(around)
    around.settled && return nothing
    # A name that is asked for meanwhile has what was found so far.
    around.settled = true
    changed, own = true, _anywhere(around)
    while changed
        changed = false
        for name in around.order
            s = get(around.said, name, _NOT_YET)
            next = _said_all(_say(value, own, around) for value in around.values[name])
            # One that an inner part of the code binds is another outside of that.
            name in around.top && !haskey(around.inputs, name) || (next = _said_either(next, _say_outside(name, around, _NOT_YET)))
            next = _said_either(s, next)
            next === s || (changed = true)
            around.said[name] = next
        end
    end
end
function _say_outside(name, around, none = _UNKNOWN)
    haskey(around.inputs, name) && return around.inputs[name]
    haskey(around.captures, name) && return _said_of(around.captures[name])
    value = around.mod === nothing ? nothing : _global_value(around.mod, name)
    value === nothing ? none : something(value) isa Union{Type,Function} || _global_isconst(around.mod, name) ? _said_of(something(value)) : _UNKNOWN
end

_say(@nospecialize(a), own, around) = _said_of(a)
_say(a::QuoteNode, own, around) = _said_of(a.value)
_say(a::GlobalRef, own, around) = (value = _global_value(a.mod, a.name); value === nothing ? _UNKNOWN : _said_of(something(value)))
_say(a::_Unsaid, own, around) = _UNKNOWN
_say(a::_EntryOf, own, around) = _said_entry(_say(a.of, own, around))
_say(a::_Stored, own, around) = (s = _say(a.value, own, around); _Said(Union{}, 0, max(s.value, s.entries), s.held))
function _say(a::Symbol, own, around)
    # The last index of `x[end]`.
    a in (:end, :begin) && return _NUMBER
    haskey(around.values, a) && (_settle!(around); return get(around.said, a, _NOT_YET))
    a in own && !haskey(around.inputs, a) ? _UNKNOWN : _say_outside(a, around)
end
function _say(ex::Expr, own, around)
    head, args = ex.head, ex.args
    say(a) = _say(a, own, around)
    f = _named(ex, own, around)
    f === nothing || return _said_of(f)
    head === :call && return _say_call(args[1], args[2:end], own, around)
    head === :do && return _say_call(args[1].args[1], Any[args[2]; args[1].args[2:end]], own, around)
    if head === :. && length(args) == 2
        Meta.isexpr(args[2], :tuple) && return _say_broadcast(args[1], args[2].args, own, around)
        s = say(args[1])
        return _Said(nothing, s.entries, s.entries, s.held > 2 ? 5 : s.held)
    elseif head === :ref
        T = _named(args[1], own, around)
        T isa Type && return _said_list(_said_of_type(T))
        s, at = say(args[1]), _said_all(i === :(:) ? _UNKNOWN : say(i) for i in args[2:end])
        at.value == 2 && return _Said(nothing, 2, s.entries, s.held)
        e = _said_entry(s)
        return _Said(at.value == 0 ? e.type : nothing, max(e.value, at.value), e.entries, at.held > 2 ? max(2, e.held) : e.held)
    elseif head in (:vect, :vcat, :hcat, :typed_vcat, :typed_hcat)
        # A list without entries can get any.
        parts = map(say, head in (:typed_vcat, :typed_hcat) ? args[2:end] : args)
        return isempty(parts) ? _UNKNOWN : _said_list(_said_all(head === :vect ? parts : map(_said_operand, parts)))
    elseif head in (:tuple, :parameters, :braces)
        s = _said_all(map(say, args))
        return _Said(nothing, s.value, max(s.value, s.entries), s.held)
    elseif head in (:->, :function)
        return _said_all(map(say, _given_by(ex)))
    elseif head in (:curly, :where, :<:, :>:)
        return _Said(nothing, 0, 0, _said_all(map(say, args)).held)
    elseif head === :(::) && length(args) == 2
        T = _named(args[2], own, around)
        return T isa Type ? _said_of_type(T) : say(args[1])
    end
    head === :generator ? _said_list(say(args[1])) : head === :flatten ? say(args[1].args[1]) :
        head === :comprehension ? say(args[1]) : head === :typed_comprehension ? say(args[2]) :
        head in (:if, :elseif) ? _said_all(map(say, args[2:end])) : head in (:&&, :||, :row) ? _said_all(map(say, args)) :
        head === :block ? (k = findlast(a -> !(a isa LineNumberNode), args); k === nothing ? _NUMBER : say(args[k])) :
        head === :... ? _said_entry(say(args[1])) : head in (:let, :(=), :kw) && length(args) == 2 ? say(args[2]) :
        head in (:return, :local, :inbounds) && length(args) == 1 ? say(args[1]) :
        head === :macrocall && args[1] === Symbol("@inbounds") ? say(args[end]) :
        head in (:comparison, :for, :while) ? _NUMBER : head === :string ? _read_from(map(say, args)) : _UNKNOWN
end
# What a type says when its name is read.
_read_from(given) = (held = maximum(s -> s.held, given; init = 0); _Said(nothing, 0, 0, held > 2 ? 5 : held))

const _SCALARS = (length, ndims, firstindex, lastindex, sizeof, size, count, any, all, isempty, ==, !=, ===, !==, <, >, <=, >=, isless, isequal,
    isa, in, !, isfinite, isnan, isinf, iszero, isone, iseven, isodd, haskey, isnothing, ismissing, hash, dot, norm, tr, det, logdet, eps)
const _INDICES = (eachindex, axes, :, range, LinearIndices, CartesianIndices, trues, falses)
const _ARITHMETIC = (+, -, *, /, \, ^, &, |, xor, abs, abs2, sqrt, cbrt, exp, exp2, exp10, expm1, log, log2, log10, log1p, sin, cos, tan, asin, acos, atan,
    sinh, cosh, tanh, asinh, acosh, atanh, sinpi, cospi, sign, copysign, inv, min, max, clamp, muladd, fma, mod, rem, div, fld, cld, mod1, fld1,
    floor, ceil, round, trunc, zero, one, oneunit, conj, imag, hypot, ldexp, exponent, significand, adjoint, transpose)
const _NUMBER_TYPES = (float, real, complex, big, widen, promote_type, typejoin)
const _FOLDS = (sum, prod, maximum, minimum, first, last, only)
const _SAME_ENTRIES = (copy, collect, reverse, sort, unique, enumerate, zip, pairs, values, vec, permutedims, cumsum, cumprod, diff, view, similar, Iterators.reverse, skipmissing)
_one_of(f, all) = any(g -> g === f, all)
# What a number type gives where it stands for an operand, as in `zero(eltype(x))`.
_as_operand(s::_Said) = s.value == 0 ? min(s.held, 2) : s.value

# What a call of the function `f` gives.
function _said_by(@nospecialize(f), given)
    n = length(given)
    f === typeof && n == 1 && return _Said(nothing, 0, 0, _type_held(only(given).value))
    if f === eltype && n == 1
        s = only(given)
        return _Said(nothing, 0, 0, s.value == 0 ? min(s.held, 2) : max(_type_held(s.entries), s.held > 2 ? 2 : 0))
    end
    _one_of(f, _SCALARS) && return _NUMBER
    _one_of(f, _INDICES) && return _Said(nothing, 2, 0, 0)
    f isa Type && f <: Number && return _NUMBER
    f isa Type && f <: Array && _holds_no_array(eltype(f)) && return _Said(nothing, 2, 0, 0)
    f isa Type && f <: Union{AbstractString,Symbol} && return _read_from(given)
    _one_of(f, (nameof, string, repr, supertype)) && return _read_from(given)
    (_one_of(f, _ARITHMETIC) || _one_of(f, _NUMBER_TYPES)) && return _Said(nothing, maximum(_as_operand, given; init = 0),
        maximum(s -> s.value == 0 ? 0 : s.entries, given; init = 0), _one_of(f, _NUMBER_TYPES) ? maximum(s -> s.held, given; init = 0) : 0)
    f === zeros || f === ones ? _Said(nothing, 2, maximum(_as_operand, given; init = 0), 0) :
        _one_of(f, _FOLDS) && n == 1 ? _said_entry(only(given)) :
        _one_of(f, _SAME_ENTRIES) ? _Said(nothing, 2, maximum(s -> s.value == 0 ? _as_operand(s) : s.entries, given; init = 0), maximum(s -> s.held, given; init = 0)) :
        f === fill && n > 0 ? _said_list(first(given)) : f === identity && n == 1 ? only(given) : _one_of(f, (something, ifelse, coalesce)) ? _said_all(given) :
        f === tuple ? _Said(nothing, _said_all(given).value, _said_list(_said_all(given)).entries, _said_all(given).held) :
        # A type that goes into another function can come out of it.
        _Said(nothing, 2, 2, max(2, _one_of(f, _PASSING) || f isa Type ? maximum(s -> s.held, given; init = 0) : 2))
end
const _PASSING = (get, getindex, getfield, getproperty, Pair, vcat, hcat, filter, union, reduce, foldl, mapreduce)
_is_keyword(a) = Meta.isexpr(a, (:kw, :parameters))
_names_dims(a) = Meta.isexpr(a, :kw) ? a.args[1] === :dims : a === :dims || Meta.isexpr(a, (:parameters, :...)) && any(b -> Meta.isexpr(b, :...) || _names_dims(b), a.args)
# With a function that the code itself has, or that it applies to entries.
_say_applied(f, given, own, around) = Meta.isexpr(f, :->) || f isa Symbol && haskey(around.methods, f) ? _say(f, own, around) :
    (g = _named(f, own, around); g === nothing ? _UNKNOWN : _said_by(g, given))
function _say_call(callee, args, own, around)
    any(a -> _is_keyword(a) && _names_dims(a), args) && return _UNKNOWN
    args = filter(!_is_keyword, args)
    if callee isa Symbol && startswith(String(callee), '.') && length(String(callee)) > 1
        return _say_broadcast(Symbol(chop(String(callee); head = 1, tail = 0)), args, own, around)
    end
    f = _named(callee, own, around)
    f === nothing && return _say_applied(callee, _Said[], own, around)
    given = _Said[_say(a, own, around) for a in args]
    any(a -> Meta.isexpr(a, :...), args) && !_one_of(f, _ARITHMETIC) && return _Said(nothing, 2, 2, max(2, _said_all(given).held))
    length(args) > 1 && _one_of(f, (map, broadcast)) && return _said_list(_say_applied(args[1], map(_said_operand, given[2:end]), own, around))
    length(args) == 2 && _one_of(f, (sum, prod, maximum, minimum)) && return _say_applied(args[1], _Said[_said_entry(given[2])], own, around)
    _said_by(f, given)
end
function _say_broadcast(f, args, own, around)
    given = _Said[_say(a, own, around) for a in args if !_is_keyword(a)]
    s = _say_applied(f, map(_said_operand, given), own, around)
    all(g -> g.value == 0, given) ? s : _said_list(s)
end

# The steps of a kernel, and what they say of its values: `said` for each value of its plan,
# also for those of the kernels in its loops. A value that only has another name is the same
# one by `aliases`.
mutable struct _Steps
    const said::Dict{ValueId,_Said}
    const aliases::Dict{ValueId,ValueId}
    const code::Vector{Tuple{Recipe,Any,_Names}}
    const loops::Vector{Recipe}
    settled::Bool
end
# The inputs of a step by their names.
struct _StepInputs
    steps::_Steps
    ids::Dict{Symbol,ValueId}
end
Base.keys(x::_StepInputs) = keys(x.ids)
Base.haskey(x::_StepInputs, name::Symbol) = haskey(x.ids, name)
Base.getindex(x::_StepInputs, name::Symbol) = get(x.steps.said, x.ids[name], _UNKNOWN)
_id_of(steps, id) = haskey(steps.aliases, id) ? _id_of(steps, steps.aliases[id]) : id
_id_of(steps, v::Value) = _id_of(steps, v.id)
# What a step says is ready once all of them are read.
_ready!(around) = (around.inputs isa _StepInputs && _settle!(around.inputs.steps); around)
function _Steps(@nospecialize(callables::Tuple), @nospecialize(recipes::Tuple), @nospecialize(inputs::Tuple), plan)
    steps = _Steps(Dict{ValueId,_Said}(), Dict{ValueId,ValueId}(), Tuple{Recipe,Any,_Names}[], Recipe[], false)
    _add_aliases!(steps, plan)
    foreach(v -> steps.said[_id_of(steps, v)] = _said_of_type(valtype(v), true), inputs)
    made = Set{ValueId}()
    for (f, r) in zip(callables, recipes)
        foreach(v -> push!(made, _id_of(steps, v)), r.outputs)
        _add_step!(steps, f, r)
    end
    _add_plan!(steps, plan, made)
    steps
end
_loop_kernel(r) = r.op isa Union{_AuthoredPlateOp,_AuthoredScanOp} && r.op.kernel isa PreparedKernel ? r.op.kernel : nothing
function _add_aliases!(steps, plan)
    merge!(steps.aliases, plan.graph.aliases)
    foreach(r -> (k = _loop_kernel(r)) === nothing || _add_aliases!(steps, k.plan), plan.recipes)
end
function _add_plan!(steps, plan, made)
    for r in plan.recipes
        k = _loop_kernel(r)
        k === nothing || _add_plan!(steps, k.plan, made)
        any(v -> _id_of(steps, v) in made, r.outputs) || _add_step!(steps, nothing, r)
    end
end
function _add_step!(steps, f, r)
    if r.op isa Union{_AuthoredPlateOp,_AuthoredScanOp,_BoundConstant}
        push!(steps.loops, r)
        k = _loop_kernel(r)
        k === nothing || foreach(v -> get!(steps.said, _id_of(steps, v), _NOT_YET), k.inputs)
    else
        code = _code_of_step(f, r, steps)
        code === nothing && return nothing
        push!(steps.code, (r, code...))
    end
    foreach(v -> get!(steps.said, _id_of(steps, v), _NOT_YET), r.outputs)
end
# The code of a step with its names, or `nothing`.
function _code_of_step(f, r, steps)
    op = _called_on_copies(r)
    op === nothing || ((f, r) = (op.f, _before_copies(r, op)))
    # The operation of a step that is one call is the function itself.
    one = r.op isa Function && Meta.isexpr(r.source, :call)
    source = one ? Expr(:call, QuoteNode(r.op), r.source.args[2:end]...) : r.source
    mod = one ? (@__MODULE__) : hasproperty(r.op, :mod) ? r.op.mod : nothing
    mod isa Module || return nothing
    # A branch has no callable of its own: its operation holds what it reads.
    captures = merge(_captured(f), hasproperty(r.op, :f) ? _captured(r.op.f) : (;))
    # A child that stands in the step's place has names of its own for them.
    ids = Dict{Symbol,ValueId}(name => _id_of(steps, v) for (name, v) in zip(_recipe_source_names(r), r.inputs))
    source, _Names(source, mod, captures, _StepInputs(steps, ids))
end
function _settle!(steps::_Steps)
    steps.settled && return nothing
    steps.settled = true
    changed = Ref(true)
    said(v) = get(steps.said, _id_of(steps, v), _UNKNOWN)
    function add!(v, s)
        next = _said_either(said(v), valtype(v) === Any ? s : _said_of_type(valtype(v)))
        next === said(v) || (changed[] = true)
        steps.said[_id_of(steps, v)] = next
    end
    while changed[]
        changed[] = false
        for (r, source, around) in steps.code
            around.settled = false
            s = _say(source, _anywhere(around), around)
            length(r.outputs) == 1 ? add!(only(r.outputs), s) : foreach(v -> add!(v, _said_entry(s)), r.outputs)
        end
        foreach(r -> _add_loop!(add!, said, r), steps.loops)
    end
    foreach(((_, _, around),) -> around.settled = false, steps.code)
end
_add_loop!(add!, said, r) = r.op isa _BoundConstant ? foreach(v -> add!(v, _said_of(r.op.value, true)), r.outputs) : _add_loop!(add!, said, r, r.op)
# A cell's kernel gets the entries of what the loop goes over, and the other values whole.
_whole_values(::_AuthoredPlateOp{K,A}) where {K,A} = A
_whole_values(::_AuthoredScanOp{K,A}) where {K,A} = A
function _add_loop!(add!, said, r, op)
    inner = _loop_kernel(r)
    inner === nothing && return foreach(v -> add!(v, _UNKNOWN), r.outputs)
    if length(inner.inputs) != length(r.inputs)
        foreach(v -> add!(v, _UNKNOWN), (inner.inputs..., r.outputs...))
        return nothing
    end
    whole = _whole_values(op)
    foreach((v, from, k) -> add!(v, k in whole ? said(from) : _said_entry(said(from))), inner.inputs, r.inputs, 1:length(r.inputs))
    given = map(said, inner.outputs)
    if op isa _AuthoredScanOp
        # The step gets what it gave before, and with `history` all that it gave.
        add!(first(inner.inputs), first(given))
        _scan_has_history(op) && add!(last(inner.inputs), _said_list(last(given)))
        given = (last(given), said(first(r.inputs)))
    end
    foreach(v -> add!(v, _said_list(_said_all(given))), r.outputs)
end
