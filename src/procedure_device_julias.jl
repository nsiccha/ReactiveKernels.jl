# A kernel whose own code asks for the type of an array, as `x isa Vector` or
# `typeof(x) == typeof(y)`, runs with Julia's own arrays (`ProceduresDevice.OnJulias`): one
# of the arena is an `AbstractVector` and no `Vector`. What only takes a copy of an array,
# such as a `Vector{Vector{Float64}}`, is found where that happens (`_needs_julias`). Of the
# functions that the kernel calls, only those with `@traceable` are read (`_Asks`).

# A type that takes an `Array` and no array of the arena, also `DenseVector`, or that holds
# one, as a tuple. What a broadcast of tests gives is a `BitArray` in Julia.
_has_julias(@nospecialize(T)) = T isa TypeVar ? _has_julias(T.ub) : Base.isvarargtype(T) ? _has_julias(Base.unwrapva(T)) :
    T isa Type && T !== Union{} && any(Base.uniontypes(Base.unwrap_unionall(T))) do U
        U = Base.unwrap_unionall(U)
        U isa DataType && (U <: Union{DenseArray,BitArray} || any(P -> (P isa Union{Type,TypeVar} || Base.isvarargtype(P)) && _has_julias(P), U.parameters))
    end

# What a name in a kernel's code stands for, as its module `mod` has it, or `nothing`.
_value_named(@nospecialize(x), mod) = x isa Union{Function,Type} ? x : nothing
_value_named(x::QuoteNode, mod) = _value_named(x.value isa Symbol ? nothing : x.value, mod)
_value_named(x::GlobalRef, mod) = _kernel_global_binding(x.mod, x.name)
_value_named(x::Symbol, mod) = mod === nothing ? nothing : _value_named(GlobalRef(mod, x), mod)
function _value_named(x::Expr, mod)
    Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol || return nothing
    within = _module_named(x.args[1], mod)
    within === nothing ? nothing : _value_named(GlobalRef(within, x.args[2].value), mod)
end

# How to look for a question: with `known`, only for one that the kernel's form in a slot
# leaves to the arrays it gets there, since a child that has a form of its own in that slot
# (`_form_in`) answers for itself. With `least = 1` also for one that only matters where an
# input holds arrays, as a list does (`_given_lists`).
struct _QuestionSearch
    known::Any
    least::Int
end
# The first question of a kernel's code for the type of an array, or `nothing`.
function _asks_for_a_type(k::PreparedKernel, known = nothing, least = 2)
    # What it asks as Julia runs it is known since it was prepared.
    k.asks < least && return nothing
    _asks_in_steps(_Steps(k.callables, k.lowered_recipes, k.inputs, k.plan), k.callables, k.lowered_recipes, _QuestionSearch(known, least))
end
# For `PreparedKernel.asks`: 2 for a question that always counts, 1 for one with `least = 1`.
function _asks_level(@nospecialize(callables::Tuple), @nospecialize(recipes::Tuple), @nospecialize(inputs::Tuple), plan)
    steps = _Steps(callables, recipes, inputs, plan)
    _asks_in_steps(steps, callables, recipes, _QuestionSearch(nothing, 1)) === nothing && return 0
    _asks_in_steps(steps, callables, recipes, _QuestionSearch(nothing, 2)) === nothing ? 1 : 2
end
function _asks_in_steps(steps, @nospecialize(callables::Tuple), @nospecialize(recipes::Tuple), search)
    for (f, r) in zip(callables, recipes)
        asks = _asks_in_step(f, r, steps, search)
        asks === nothing || return asks
        search.known === nothing && continue
        # Where the code of a step stays as Julia has it, so do the children it calls.
        asks = _asks_in_step(f, r, steps, _QuestionSearch(nothing, search.least))
        op = _called_on_copies(r)
        op === nothing || ((f, r) = (op.f, _before_copies(r, op)))
        asks === nothing || f === nothing || _calls_derivative(_arena_callable(f, r, search.known)) || return asks
    end
    nothing
end
function _asks_in_step(f, r, steps, search)
    op = _called_on_copies(r)
    asks = _question_in(op === nothing ? f : op.f, nothing, _QuestionSearch(nothing, search.least))
    asks === nothing || return asks
    code = _code_of_step(f, r, steps)
    code === nothing ? nothing : ((source, around) = code; _asks_in(source, around.top, around, search))
end
# The same of a child kernel, or anything else that a kernel's code holds as a value and
# calls with `n` arguments. In a branch, a loop or a function a child is an operation, whose
# code has names of its own, or a kernel prepared for that place, where it holds a plate or
# has several results; one with keywords is inside what takes those.
_question_in(@nospecialize(x), n = nothing, search = _QuestionSearch(nothing, 2), given = nothing) = nothing
# One that only matters with a list among its inputs is asked by the kernel's own call.
_question_in(k::PreparedKernel, n = nothing, search = nothing, given = nothing) = _asks_for_a_type(k)
_question_in(child::_KernelPreparedChild, n = nothing, search = nothing, given = nothing) = _asks_for_a_type(child.kernel)
_question_in(child::_KernelSignatureCallable, n = nothing, search = _QuestionSearch(nothing, 2), given = nothing) =
    _question_in(child.target, _parameter_count(child.signature), search)
_parameter_count(signature) = nothing
_parameter_count(::_KernelCallSignature{P,K}) where {P,K} = length(P) + length(K)
# With what the code around says of the arguments, where it is called there.
function _question_in(op::_KernelSourceOp, n = nothing, search = _QuestionSearch(nothing, 2), given = nothing)
    captures = _captured(op.f)
    if op.source isa Expr && op.mod isa Module
        params = n === nothing ? nothing : _source_parameter_names(op, op.source, n)
        params = params === nothing ? () : (spelled = _source_symbols!(Set{Symbol}(), op.source); map(name -> _spelled_parameter_name(name, spelled), params))
        said = given === nothing || length(given) != length(params) ? map(_ -> _UNKNOWN, params) : given
        asks = _asks_for_a_type(op.source, op.mod, Dict{Symbol,_Said}(zip(params, said)), captures, search)
        asks === nothing || return asks
    end
    for value in captures
        asks = _child_asks(value, nothing, search)
        asks === nothing || return asks
    end
    nothing
end
# The same of what the code around calls, unless that has a form of its own there.
function _child_asks(@nospecialize(x), n, search, given = nothing)
    asks = _question_in(x, n, _QuestionSearch(nothing, search.least), given)
    asks === nothing || search.known === nothing || _form_in(x, n, search.known) === nothing ? asks : nothing
end
# The values that a kernel's code reads from where the kernel was defined, by their names.
_captured(@nospecialize(f)) = (record = _source_record(f); record === nothing ? (;) : _source_captures(record))
const _TYPE_TESTS = (isa, ==, ===, !=, !==, <:, >:, isequal, in, ∉, get, haskey)

# Only a question whose answer differs for an array of the arena: it names a type of Julia's
# arrays, also within another as in `Tuple{Vector{Float64},Int}`, compares the types of two
# values, as `typeof(x) == typeof(y)`, or tests against a type of which the code does not say
# that it is none of an array. `inputs` says what comes from outside (`_Said`). A `catch`
# counts too: it would also take the errors that only an array of the arena gives, as from a
# function for a `Vector`.
_asks_for_a_type(ex, mod, inputs::Dict{Symbol,_Said}, captures = (;), search = _QuestionSearch(nothing, 2)) =
    (around = _Names(ex, mod, captures, inputs); _asks_in(ex, around.top, around, search))
function _asks_in(ex, own, around, search)
    ex isa Expr || return _child_asks(ex isa QuoteNode ? ex.value : ex, nothing, search)
    ex.head in (:quote, :inert) && return nothing
    ex.head === :try && length(ex.args) > 2 && ex.args[3] !== false && return ex
    own = union(own, _defines_function(ex) ? _parameters(ex.args[1]) : (), _bound_by(ex), _locals(ex, true))
    # One of several methods is chosen by the type. A single one has no method for the array.
    _defines_function(ex) && get(around.methods, _defined_name(ex.args[1]), 0) > 1 && (_takes_julias(ex.args[1], around.mod) || _pairs_types(ex.args[1])) && return ex
    _question_level(ex, own, around) < search.least || return ex
    called = ex.head === :call && first(ex.args) isa QuoteNode
    for (k, a) in pairs(ex.args)
        asks = if called && k == 1
            op = a.value isa _KernelSourceOp
            _child_asks(a.value, length(ex.args) - 1, search, op ? map(b -> _say(b, own, _ready!(around)), ex.args[2:end]) : nothing)
        else
            _asks_in(a, own, around, search)
        end
        asks === nothing || return asks
    end
    nothing
end
# As in `f(x::T, y::T) where {T}`.
_pairs_types(signature) = Meta.isexpr(signature, :where) && any(T -> _times_in(signature.args[1], T) > 1, _parameters(Expr(:tuple, signature.args[2:end]...)))
_times_in(ex, name) = ex === name ? 1 : ex isa Expr ? sum(a -> _times_in(a, name), ex.args; init = 0) : 0
# The test that a call makes, also by a name that the code gives it, or `nothing`.
function _test_called(a, own, around)
    f = _named(a, own, around)
    f === nothing && a isa Symbol && haskey(around.values, a) && for v in around.values[a]
        g = _named(v, own, around)
        _one_of(g, _TYPE_TESTS) && return g
    end
    _one_of(f, _TYPE_TESTS) ? f : nothing
end
# 2 for an expression that asks, 1 where only a list among the inputs makes it one, or 0.
function _question_level(ex, own, around)
    dotted = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
    test = ex.head === :call || dotted ? _test_called(ex.args[1], own, around) : nothing
    # Something is found by a type, or `isa` goes into another function.
    lookup = ex.head === :ref && length(ex.args) == 2
    ex.head === :call && any(a -> a isa Union{Symbol,QuoteNode,GlobalRef} && _named(a, own, around) === isa, ex.args[2:end]) && return 2
    test === nothing && !lookup && !(ex.head in (:comparison, :<:, :>:)) && return 0
    _ready!(around)
    said = _Said[_say(a, own, around) for a in (dotted ? ex.args[2].args : test === nothing ? ex.args : ex.args[2:end])]
    lookup && return last(said).held > 2 ? 2 : 0
    if test === isa && length(said) == 2
        value, held = dotted ? max(said[1].value, said[1].entries) : said[1].value, said[2].held
        return value == 0 || held == 0 ? 0 : value == 1 || held == 1 ? 1 : 2
    end
    # `==(T)` waits for the other value.
    length(said) == 1 && return only(said).held > 2 ? 2 : 0
    held = sort!([s.held for s in said]; rev = true)
    isempty(held) || held[1] < 5 || return 2
    # What the code does not say of either side is no question.
    isempty(held) || held[2] == 0 || held[1] == 2 && held[2] == 2 ? 0 : held[2] == 1 ? 1 : held[1] == 1 ? 1 : 2
end

# The search reads what the code names, and what the kernel has as bound data. A kernel that
# it reaches in another way is called itself. Where that gets an array of the arena and asks
# (`PreparedKernel.asks`), the callees of the method get Julia's own arrays.
# The type of such an array is among the parameters of what holds one. The fields of a type
# can come back to it, as in a linked list.
_in_storage(@nospecialize(T)) = T isa Union ? any(_in_storage, Base.uniontypes(T)) :
    T isa DataType && (T <: ProceduresDevice.Arena || any(P -> P isa Type && _in_storage(P), T.parameters))
# A list of arrays of different types, as one of the arena and one that all slots share, also
# within a tuple or another list.
_can_hold_storage(@nospecialize(T)) = T isa DataType && T <: Union{Array,Base.RefValue,Dict,Tuple,NamedTuple} &&
    (T <: Union{Tuple,NamedTuple} ? isconcretetype(T) && any(_can_hold_storage, fieldtypes(T)) :
        (V = T <: Dict ? Base.valtype(T) : eltype(T); isconcretetype(V) ? _can_hold_storage(V) : typeintersect(V, ProceduresDevice.ArenaArray) !== Union{}))
# A keyword takes what stands for its declared type (`_takes_device`) where another argument is
# of the arena too. Every other call is checked as in Julia, so that the type of a value that
# only a run shows is known after it.
@inline _takes_keyword(args::Tuple, ::Type{T}, value) where {T} = _keyword_in_storage(typeof(args), T) && _stands_for_one(T, value)
@generated _keyword_in_storage(::Type{A}, ::Type{T}) where {A<:Tuple,T} = any(_in_storage, fieldtypes(A)) && _has_julias(T)
@inline _stands_for_one(::Type, value) = false
@inline _stands_for_one(::Type{T}, value::Union{_HasDevice,Array}) where {T} = _takes_device(T, typeof(value))
@noinline _refuses_keyword(::Type{T}, name, value) where {T} = _stands_for_one(T, value) || _holds_storage(value) && _has_julias(T) ?
    ProceduresDevice._needs_julias(string("a kernel takes a `", T, "` for `", name, "`")) : throw(TypeError(:keyword, name, T, value))
# Whether arguments of the types `A` hold an array of the arena; `nothing` where only the
# values say it.
@generated _from_storage(::Type{A}) where {A<:Tuple} = (types = fieldtypes(A); any(_in_storage, types) ? true : any(_can_hold_storage, types) ? nothing : false)
@inline _given_storage(arguments::Tuple) = (known = _from_storage(typeof(arguments)); known === nothing ? any(_holds_storage, arguments) : known)
@noinline _holds_storage(x, depth = 4) = _in_storage(typeof(x)) || depth > 0 && _can_hold_storage(typeof(x)) && _any_holds_storage(_held_values(x), depth)
function _any_holds_storage(values, depth)
    last = Union{}
    for y in values
        T = typeof(y)
        # Values of one type have one answer, unless they are lists themselves.
        T === last && continue
        _holds_storage(y, depth - 1) && return true
        _can_hold_storage(T) || (last = T)
    end
    false
end
# A question about types, no part of a derivative.
EnzymeCore.EnzymeRules.inactive(::typeof(_holds_storage), args...) = nothing
_held_values(x::Array) = (x[i] for i in eachindex(x) if isassigned(x, i))
_held_values(x::Base.RefValue) = isassigned(x) ? (x[],) : ()
_held_values(x::Dict) = values(x)
_held_values(x::Union{Tuple,NamedTuple,AbstractSet}) = x
# Whether one of the arguments holds arrays of the arena and is not only one itself.
_only_an_array(@nospecialize(T)) = T <: AbstractArray && _holds_no_array(eltype(T))
@generated _lists_from_storage(::Type{A}) where {A<:Tuple} =
    (types = filter(!_only_an_array, collect(Any, fieldtypes(A))); any(_in_storage, types) ? true : any(_can_hold_storage, types) ? nothing : false)
@inline _given_lists(arguments::Tuple) = (known = _lists_from_storage(typeof(arguments)); known === nothing ? any(_holds_storage, arguments) : known)
# For a question of this level (`_question_level`).
@inline _given_for(level, arguments) = level > 1 ? _given_storage(arguments) : level == 1 && _given_lists(arguments)
@inline _asks_given(k, arguments) = _from_storage(typeof(arguments)) !== false && k.asks > 0 && _given_for(k.asks, arguments) && _asks_in_storage()
_asks_in_storage() = ProceduresDevice._needs_julias("a kernel that the code reaches through a value or a function asks for the type of an array, or catches errors")
# What a kernel asks that is in the bound data, also within something else there.
function _asks_in_data(@nospecialize(x), known, seen = IdDict{Any,Nothing}())
    T = typeof(x)
    x isa Union{Type,Module,Symbol,AbstractString,Number} && return nothing
    x isa Array && isconcretetype(eltype(T)) && (eltype(T) <: Union{Number,AbstractString} || eltype(T) <: Array{<:Number}) && return nothing
    x isa Union{PreparedKernel,_KernelPreparedChild,_KernelSignatureCallable} && return _child_asks(x, nothing, _QuestionSearch(known, 2))
    x isa Union{Tuple,NamedTuple,Array,Dict,Base.RefValue} || !(parentmodule(T) in (@__MODULE__, ProceduresDevice)) && _form_in(x, nothing, known) === nothing || return nothing
    if ismutable(x)
        haskey(seen, x) && return nothing
        seen[x] = nothing
    end
    held = x isa Union{Array,Dict} ? _held_values(x) : (getfield(x, i) for i in 1:nfields(x) if isdefined(x, i))
    for y in held
        asks = _asks_in_data(y, known, seen)
        asks === nothing || return asks
    end
    nothing
end

# A kernel as a callee: its code in the arena, or where that asks `itself` as Julia runs it.
function _in_arena_or_julia(k::PreparedKernel, in_arena, itself = k, known = IdDict{Any,Any}())
    asks = _asks_for_a_type(k, known)
    asks === nothing && (asks = _asks_in_data(k.constants, known))
    asks === nothing ? in_arena(known) : ProceduresDevice.OnJulias(itself, string("`", _without_lines(asks), "`"))
end
_without_lines(ex) = ex isa Expr ? Expr(ex.head, Any[_without_lines(a) for a in ex.args if ex.head === :macrocall || !(a isa LineNumberNode)]...) : ex isa LineNumberNode ? nothing : ex
ProceduresDevice.on_julias(k::KernelCallee) = ProceduresDevice.on_julias(k.prepared)
ProceduresDevice.on_julias(k::KernelSpec) = ProceduresDevice.on_julias(KernelCallee(k))
