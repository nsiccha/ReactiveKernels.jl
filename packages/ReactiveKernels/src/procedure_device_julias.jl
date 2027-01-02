# What a kernel's code asks for the type of an array. One of an item's storage is an
# `AbstractVector` and no `Vector`, so the code in a slot asks functions that answer with
# what Julia has in its place (`ProceduresDevice.julias_type`): `typeof(x)` is
# `Vector{Float64}` there, wherever the code takes it from there on. Where the code of a step
# stays as Julia has it and compares such a type, the kernel runs with Julia's own arrays
# (`ProceduresDevice.OnJulias`). For a function without a recorded source we can still
# read the calls and type parameters in Julia's lowered code.

# A type that takes an `Array` and no array of the arena, also `DenseVector`, or that holds
# one, as a tuple. What a broadcast of tests gives is a `BitArray` in Julia.
_has_julias(@nospecialize(T)) = _has_an_array(U -> U <: Union{DenseArray,BitArray}, T)
# One of another kind of array, as `Symmetric` or `SparseMatrixCSC`, or that holds one. Where the
# data are such, what Julia makes of them can be one. A range and a view are the same in a slot.
_has_kind(@nospecialize(T)) = _has_an_array(U -> U <: AbstractArray && U.name !== Base.typename(AbstractArray) &&
    !(U <: Union{DenseArray,BitArray,AbstractRange,SubArray,Base.ReshapedArray,PermutedDimsArray}), T)
_has_an_array(is, @nospecialize(T)) = T isa TypeVar ? _has_an_array(is, T.ub) : Base.isvarargtype(T) ? _has_an_array(is, Base.unwrapva(T)) :
    T isa Type && T !== Union{} && _any_of(Base.uniontypes(Base.unwrap_unionall(T))) do U
        U = Base.unwrap_unionall(U)
        U isa DataType && (is(U) || _any_of(P -> (P isa Union{Type,TypeVar} || Base.isvarargtype(P)) && _has_an_array(is, P), U.parameters))
    end

# What a name in a kernel's code stands for, as its module `mod` has it, or `nothing`.
_value_named(@nospecialize(x), mod) = x isa Union{Function,Type} ? x : nothing
_value_named(x::GlobalRef, mod) = isdefined(x.mod, x.name) ? getglobal(x.mod, x.name) : nothing
_value_named(x::Symbol, mod) = mod === nothing ? nothing : _value_named(GlobalRef(mod, x), mod)
_value_named(x::QuoteNode, mod) = x.value isa Union{Function,Type} ? x.value : nothing
function _value_named(x::Expr, mod)
    Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol || return nothing
    within = _module_named(x.args[1], mod)
    within === nothing ? nothing : _value_named(GlobalRef(within, x.args[2].value), mod)
end

# --- the answers ------------------------------------------------------------------------

# In place of these functions of Julia, those that tell a type as Julia has it.
const _ANSWERS = (typeof => :julias_type, isa => :julias_isa, Core.Typeof => :julias_Typeof, eltype => :julias_eltype, Base.valtype => :julias_valtype,
    Base.keytype => :julias_keytype, Base.promote_typeof => :julias_promote_typeof, applicable => :julias_applicable, invoke => :julias_invoke, ismutable => :julias_ismutable, isbits => :julias_isbits,
    isimmutable => :julias_isimmutable, sizeof => :julias_sizeof, Core.sizeof => :julias_own_size, Base.summarysize => :julias_whole_size, summary => :julias_summary,
    repr => :julias_repr, show => :julias_show, nfields => :julias_nfields, propertynames => :julias_propertynames, hasproperty => :julias_hasproperty, isdefined => :julias_isdefined)
_answer_to(@nospecialize(f)) = f isa Function ? (k = findfirst(p -> first(p) === f, _ANSWERS); k === nothing ? nothing : GlobalRef(ProceduresDevice, last(_ANSWERS[k]))) : nothing
# A function of someone's own that no code here has read.
_is_unread(@nospecialize(f)) = f isa Function && !(f isa Union{_Fill,RuntimeGeneratedFunctions.RuntimeGeneratedFunction}) && !_ours_or_julias(_module_of(f)) && isempty(_sources_of(f, IdDict{Any,Any}()).methods)

# The code with those answers, or `ex` itself where it asks nothing. `own` are the names of
# variables, which name nothing in the module. In the code that a kernel is compiled to, a name
# of its author's code has the author's module, and `mod` is `nothing`.
function _with_answers(ex, mod, own = Set{Symbol}())
    if !(ex isa Expr) || Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode
        ex isa Symbol && ex in own && return ex
        mod === nothing && !_is_authored(ex) && return ex isa Expr ? _answers_within(ex, a -> _with_answers(a, mod, own), 1:1) : ex
        f = _value_named(ex, mod)
        answer = _answer_to(f)
        answer === nothing || return answer
        return ex isa Expr && f === nothing ? _answers_within(ex, a -> _with_answers(a, mod, own), 1:1) : ex
    end
    ex.head in (:quote, :inert, :meta, :global, :import, :using) && return ex
    own = union(own, _bound_by(ex), _locals(ex, true), _own_functions(ex))
    # An operator in `a == b isa T` has no module there.
    if ex.head === :comparison && mod === nothing && :isa in ex.args[2:2:end]
        ex = Expr(:comparison, (iseven(k) && a === :isa ? GlobalRef(ProceduresDevice, :julias_isa) : a for (k, a) in enumerate(ex.args))...)
    end
    go(a) = _with_answers(a, mod, own)
    # A declaration names what it declares.
    declared(a) = Meta.isexpr(a, :(=), 2) ? _answers_within(a, go, 2:2) : a
    ex.head === :local && return _answers_within(ex, declared, eachindex(ex.args))
    if _catches(ex)
        error = Symbol("#caught")
        # As in Julia, `catch e` writes to an `e` that the code around it has.
        taken = ex.args[2] isa Symbol ? (Expr(:(=), ex.args[2], error),) : ()
        passed = Expr(:try, go(ex.args[1]), error, Expr(:block, Expr(:call, _NOT_CAUGHT, error), taken..., go(ex.args[3])), map(go, ex.args[4:end])...)
        # The macro hygiene that the code goes through takes the name of a `catch` for a global,
        # unless something around it binds that name.
        return Expr(:let, Expr(:block, Expr(:(=), error, nothing)), Expr(:block, passed))
    end
    ex.head in (:tuple, :parameters) && return _answers_within(ex, a -> Meta.isexpr(a, :(=), 2) ? _answers_within(a, go, 2:2) : go(a), eachindex(ex.args))
    ex.head === :kw && return _answers_within(ex, go, 2:2)
    ex.head === :macrocall && return _answers_within(ex, go, 3:length(ex.args))
    if ex.head in (:function, :->) || ex.head === :(=) && Meta.isexpr(ex.args[1], (:call, :where, :(::)))
        defaults(a) = !(a isa Expr) ? a : a.head in (:kw, :(=)) ? _answers_within(a, go, 2:2) : a.head in (:where, :(::)) ? _answers_within(a, defaults, 1:1) :
            a.head === :call ? _answers_within(a, defaults, 2:length(a.args)) : a.head in (:tuple, :parameters) ? _answers_within(a, defaults, eachindex(a.args)) : a
        within = _answers_within(_answers_within(ex, defaults, 1:1), go, 2:length(ex.args))
        return ex.head === :-> || ex.head === :(=) && Meta.isexpr(ex.args[1], :(::)) ? within : _with_argument_types(within)
    end
    ex.head === :(=) && ex.args[1] isa Union{Symbol,Expr} && !Meta.isexpr(ex.args[1], (:ref, :.)) && return _answers_within(ex, go, 2:2)
    # `x::S`, where `S` is a type that the code has asked for.
    if mod !== nothing && Meta.isexpr(ex, :(::), 2) && !(_value_named(ex.args[2], mod) isa Type) && !Meta.isexpr(ex.args[2], (:curly, :where))
        return Expr(:call, GlobalRef(@__MODULE__, :_asserted), go(ex.args[2]), go(ex.args[1]))
    end
    if ex.head === :call && !isempty(ex.args) && !(ex.args[1] isa Symbol && ex.args[1] in own) && (mod !== nothing || ex.args[1] isa Union{GlobalRef,QuoteNode}) && _is_unread(_value_named(ex.args[1], mod))
        given = map(go, ex.args[2:end])
        keywords = filter(a -> Meta.isexpr(a, :parameters), given)
        return Expr(:call, GlobalRef(ProceduresDevice, :unread), keywords..., ex.args[1], filter(a -> !Meta.isexpr(a, :parameters), given)...)
    end
    _answers_within(ex, go, eachindex(ex.args))
end
# A `catch` could take an error for the code's own that only an array of the arena gives, as that of
# `f(x)` for `f(v::Vector)`, and go on with another value than Julia: `not_caught` passes it on.
const _NOT_CAUGHT = GlobalRef(ProceduresDevice, :not_caught)
_catches(ex) = Meta.isexpr(ex, :try) && ex.args[3] !== false && !(Meta.isexpr(ex.args[3], :block) && !isempty(ex.args[3].args) &&
    Meta.isexpr(ex.args[3].args[1], :call) && ex.args[3].args[1].args[1] == _NOT_CAUGHT)
# A function that stands there as a value is a child kernel of one call.
_is_authored(ex) = ex isa GlobalRef ? !_ours_or_julias(ex.mod) : ex isa QuoteNode || Meta.isexpr(ex, :., 2) && _is_authored(ex.args[1])
function _answers_within(ex, go, places)
    args = Any[k in places ? go(a) : a for (k, a) in enumerate(ex.args)]
    all(k -> args[k] === ex.args[k], eachindex(args)) ? ex : Expr(ex.head, args...)
end
# In `f(x::T) where {T}` within the code, `T` is the type that Julia has for `x`.
function _with_argument_types(ex)
    signature = Meta.isexpr(ex.args[1], :(::), 2) ? ex.args[1].args[1] : ex.args[1]
    Meta.isexpr(signature, :where) && Meta.isexpr(signature.args[1], :call) || return ex
    given = Set{Symbol}(Meta.isexpr(T, (:<:, :>:)) ? T.args[1] : T for T in signature.args[2:end] if T isa Symbol || Meta.isexpr(T, (:<:, :>:), 2) && T.args[1] isa Symbol)
    mentioned = _kernel_mentioned_names!(Set{Symbol}(), ex.args[2])
    names = Dict{Symbol,Any}(a.args[2] => a.args[1] for a in signature.args[1].args[2:end] if Meta.isexpr(a, :(::), 2) && a.args[1] isa Symbol && a.args[2] in given && a.args[2] in mentioned)
    isempty(names) && return ex
    told(T) = Symbol("#type ", T)
    renamed(a) = a isa Symbol ? (haskey(names, a) ? told(a) : a) : a isa Expr && !(a.head in (:quote, :inert)) ? Expr(a.head, map(renamed, a.args)...) : a
    Expr(ex.head, ex.args[1], Expr(:block, (Expr(:(=), told(T), Expr(:call, GlobalRef(ProceduresDevice, :julias_type), x)) for (T, x) in names)..., renamed(ex.args[2])))
end

# `f(x) = value` within the code as `f = x -> value`, which can be compiled in a slot: where `f`
# has one method, and no type is asked of its arguments.
function _functions_as_values(source)
    names = Symbol[]
    _found_in(e -> (d = _defined_function(e); d === nothing || push!(names, d.name); false), source)
    isempty(names) && return source
    go(x) = !(x isa Expr) || x.head in (:quote, :inert) ? x : (d = _defined_function(x); d !== nothing && d.plain && count(==(d.name), names) == 1 ?
        Expr(:(=), d.name, Expr(:->, Expr(:tuple, d.arguments...), go(d.value))) : Expr(x.head, map(go, x.args)...))
    go(source)
end
function _defined_function(ex)
    Meta.isexpr(ex, (:function, :(=)), 2) || return nothing
    signature, value, free, plain = ex.args[1], ex.args[2], Any[], true
    if Meta.isexpr(signature, :where)
        free = signature.args[2:end]
        signature = signature.args[1]
        plain = all(T -> T isa Symbol, free)
    end
    if Meta.isexpr(signature, :(::), 2)
        plain &= _found_in(e -> e.head === :return, value) === false
        value = Expr(:call, GlobalRef(@__MODULE__, :_as_declared), signature.args[2], value)
        signature = signature.args[1]
    end
    Meta.isexpr(signature, :call) && signature.args[1] isa Symbol || return nothing
    arguments = map(signature.args[2:end]) do a
        T = Meta.isexpr(a, :(::), 2) && a.args[1] isa Symbol ? a.args[2] : nothing
        T isa Symbol && T in free && count(==(T), _names_within(signature)) == 1 ? a.args[1] : a
    end
    mentioned = _kernel_mentioned_names!(Set{Symbol}(), value)
    (; name = signature.args[1], arguments, value, plain = plain && all(a -> a isa Symbol, arguments) && !any(in(mentioned), free) && !(signature.args[1] in mentioned))
end
_names_within(ex) = ex isa Symbol ? [ex] : ex isa Expr ? mapreduce(_names_within, append!, ex.args; init = Symbol[]) : Symbol[]
@inline _as_declared(::Type{T}, value) where {T} = convert(T, value)::T

# --- the search -------------------------------------------------------------------------

# The first place in the code of `x`, and of what that holds or calls, of which `asks(ex, value)`
# is true, or `nothing`. `value(a)` is what a name in it stands for. `x` is a kernel, or what a
# kernel's code holds as a value and calls with `n` arguments: in a branch, a loop or a
# function a child is an operation, whose code has names of its own, or a kernel prepared for
# that place, where it holds a plate or has several results.
_found_at(asks, @nospecialize(x), n = nothing) = x isa Function && asks(x, identity) ? x : nothing
_found_at(asks, x::Union{Tuple,NamedTuple}, n = nothing) = _first_found(y -> _found_at(asks, y), x)
_found_at(asks, child::_KernelPreparedChild, n = nothing) = _found_at(asks, child.kernel)
function _found_at(asks, child::_KernelSignatureCallable, n = nothing)
    default = _first_found(f -> asks(QuoteNode(f), identity) ? f : nothing, child.signature.defaults)
    default === nothing ? _found_at(asks, child.target, _parameter_count(child.signature)) : default
end
# Each kernel has a type of its own, and compiling this for every one takes far longer than it runs.
function _found_at(asks, @nospecialize(k::PreparedKernel), n = nothing)
    callables, recipes = getfield(k, :callables), getfield(k, :lowered_recipes)
    _first_found(i -> _found_in_step(asks, getfield(callables, i), getfield(recipes, i)), 1:nfields(callables))
end
function _first_found(f, values)
    for x in values
        found = f(x)
        found === nothing || return found
    end
    nothing
end
_parameter_count(signature) = nothing
_parameter_count(::_KernelCallSignature{P,K}) where {P,K} = length(P) + length(K)
function _found_at(asks, op::_KernelSourceOp, n = nothing)
    record, captures = _source_record(op.f), _captured(op.f)
    if op.source isa Expr && op.mod isa Module
        params = record === nothing || n === nothing ? nothing : _source_params(record, n)
        found = _found_in_code(asks, op.source, op.mod, Set{Symbol}(something(params, ())), captures)
        found === nothing || return found
    end
    _found_at(asks, captures)
end
function _found_in_step(asks, @nospecialize(f), @nospecialize(r))
    op = _called_on_copies(r)
    op === nothing || return _found_at(asks, op)
    found = _found_at(asks, f)
    found === nothing && f === nothing && r.op isa Function && (found = _found_at(asks, r.op))
    found === nothing && _hasproperty(r.op, :mod) && r.op.mod isa Module || return found
    # A branch has no callable of its own: its operation holds what it reads.
    captures = merge(_captured(f), _hasproperty(r.op, :f) ? _captured(r.op.f) : (;))
    found = _found_in_code(asks, r.source, r.op.mod, Set{Symbol}(_recipe_source_names(r)), captures)
    found === nothing ? _found_at(asks, captures) : found
end
# The values that a kernel's code reads from where the kernel was defined, by their names.
_captured(@nospecialize(f)) = (record = _source_record(f); record === nothing ? (;) : _source_captures(record))
function _found_in_code(asks, @nospecialize(ex), mod, own, captures = (;))
    value(@nospecialize(a)) = !(a isa Symbol) ? _value_named(a, mod) : a in own ? nothing :
        haskey(captures, a) ? (c = captures[a]; c isa Union{Function,Type} ? c : nothing) : _value_named(a, mod)
    if !(ex isa Expr)
        asks(ex, value) && return ex
        held = ex isa QuoteNode ? ex.value : ex isa Symbol ? nothing : ex
        return held isa Union{Symbol,Function,Nothing} ? nothing : _found_at(asks, held)
    end
    ex.head in (:quote, :inert) && return nothing
    if !(ex.head === :call && !_any_of(a -> a isa Expr, ex.args))
        own = _symbol_set(own)
        _push_each!(own, _bound_by(ex)); _push_each!(own, _locals(ex, true)); _push_each!(own, _own_functions(ex))
    end
    asks(ex, value) && return ex
    called = ex.head === :call && first(ex.args) isa QuoteNode && !(first(ex.args).value isa Function)
    for (k, a) in pairs(ex.args)
        # The name of a field or of a keyword is no value.
        ex.head === :kw && k == 1 && continue
        ex.head in (:tuple, :parameters) && Meta.isexpr(a, :(=), 2) && (a = a.args[2])
        found = called && k == 1 ? _found_at(asks, a.value, length(ex.args) - 1) : _found_in_code(asks, a, mod, own, captures)
        found === nothing || return found
    end
    nothing
end

const _TYPE_TESTS = (isa, ==, ===, !=, !==, <:, >:)
# Whether this compares the type of an array: it names a type of Julia's arrays, also within
# another as in `Tuple{Vector{Float64},Int}`, or compares the types of two values, as
# `typeof(x) == typeof(y)`.
function _compares_types(ex, value, has = _has_julias)
    ex isa Expr || return ex isa Union{Function,QuoteNode} && _default_asks(ex isa QuoteNode ? ex.value : ex, nothing, has)
    names_julias(a) = _names_julias(a, value, has)
    type_of_a_name(a) = Meta.isexpr(a, :call, 2) && a.args[2] isa Symbol && value(a.args[1]) === typeof
    dotted = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
    test = ex.head === :call || dotted ? value(ex.args[1]) : nothing
    ex.head in (:comparison, :<:, :>:) || any(f -> f === test, _TYPE_TESTS) || return false
    parts = dotted ? ex.args[2].args : test === nothing ? ex.args : ex.args[2:end]
    any(names_julias, parts) || count(type_of_a_name, parts) + (test === isa && first(parts) isa Symbol) > 1
end
# A function within the code that is for an `Array`: Julia calls it by the type of its argument.
_is_for_julias(ex, value, has = _has_julias) = (Meta.isexpr(ex, :->, 2) || _defines(ex)) && _declares_julias(ex.args[1], value, has)
_declares_julias(a, value, has) = a isa Expr && (a.head === :where ? _declares_julias(a.args[1], value, has) || _any_of(T -> Meta.isexpr(T, :<:, 2) && _names_julias(T.args[2], value, has), a.args[2:end]) :
    a.head === :(::) ? _names_julias(a.args[end], value, has) || _declares_julias(a.args[1], value, has) : a.head in (:kw, :...) ? _declares_julias(a.args[1], value, has) :
    a.head in (:call, :tuple, :parameters) && _any_of(b -> _declares_julias(b, value, has), a.args))
# Whether this tells another kind of array, as a `Symmetric`, from an `Array` (`_has_kind`).
_tells_kind(ex, value) = _compares_types(ex, value, _has_kind) || _is_for_julias(ex, value, _has_kind)
# Whether `ex` defines a function by its name, as `f(x) = …` and `f(x)::T = …`, and `y::T = …` does not.
_defines(ex) = Meta.isexpr(ex, (:function, :(=)), 2) && _is_signature(ex.args[1])
_is_signature(a) = Meta.isexpr(a, (:(::), :where)) ? _is_signature(a.args[1]) : Meta.isexpr(a, :call)
# The names of the functions that the code defines, beside those of `_locals`; or those that a
# function has for itself and its arguments.
_own_functions(ex, names = Symbol[]) = _defines(ex) ? append!(names, _parameters(ex.args[1])) : _defined_in!(names, ex)
function _defined_in!(names, ex)
    ex isa Expr && !(ex.head in (:quote, :inert, :let, :->, :generator, :for, :while, :try)) || return names
    for a in ex.args
        _defines(a) ? push!(names, first(_parameters(a.args[1]))) : _defined_in!(names, a)
    end
    names
end
_names_julias(a, value, has = _has_julias) = (T = value(a); T isa Type ? has(T) : a isa Expr && a.head in (:curly, :where, :<:) && _any_of(b -> _names_julias(b, value, has), a.args))
# Whether this is a function that tells a type, by its name or as a value, or takes an error.
_tells_a_type(ex, value) = _catches(ex) || !Meta.isexpr(ex, (:call, :block)) && _answer_to(ex isa Function ? ex : value(ex)) !== nothing || _names_a_type(ex) || _gives_a_type(ex, value)
# An unread function that gets the type of an array can compare that of another argument with it.
_gives_a_type(ex, value) = Meta.isexpr(ex, :call) && _any_of(a -> _names_julias(Meta.isexpr(a, :kw, 2) ? a.args[2] : a, value) ||
    Meta.isexpr(a, :parameters) && _any_of(b -> _names_julias(Meta.isexpr(b, :kw, 2) ? b.args[2] : b, value), a.args), ex.args[2:end]) && _is_unread(value(ex.args[1]))
# A local function reads the type of an argument by a name that `where` binds, or with one name
# for two of them takes only those of one type.
function _names_a_type(ex)
    Meta.isexpr(ex, (:function, :(=), :->), 2) || return false
    signature = Meta.isexpr(ex.args[1], :(::), 2) ? ex.args[1].args[1] : ex.args[1]
    Meta.isexpr(signature, :where) || return false
    mentioned = _kernel_mentioned_names!(Set{Symbol}(), ex.args[2])
    named = _names_within(signature.args[1])
    any(signature.args[2:end]) do T
        bounded = Meta.isexpr(T, (:<:, :>:), 2)
        # `A <: T <: B` is a comparison.
        name = bounded ? T.args[1] : Meta.isexpr(T, :comparison, 5) ? T.args[3] : T
        name isa Symbol && (name in mentioned ||
            count(==(name), named) > 1 && !(bounded && _symbol_in(T.args[2], (:Number, :Real, :Integer, :AbstractFloat))))
    end
end
# Whether code that stays as it is asks something that has another answer in a slot. The type of
# the entries is the same there, and so is a test against a type that no array has.
_asks_left(ex, value) = _compares_types(ex, value) || _is_unanswered(ex, value)
# The same for code with the answers in it.
_is_unanswered(ex, value) = _names_a_type(ex) || _catches(ex) ||
    (ex isa Expr ? _isa_left(ex, value) || _size_left(ex, value) || Meta.isexpr(ex, :., 2) && _is_firm(value(ex)) : _is_firm(ex isa Function ? ex : value(ex)))
_takes_by_type(ex, value) = Meta.isexpr(ex, (:function, :(=)), 2) && _names_a_type(_with_argument_types(ex))
# All that have an answer here, but the first two (`_asks_but_for`), those for the type of the
# entries, and those that code asks of its records and modules.
_is_firm(@nospecialize(f)) = _answer_to(f) !== nothing && !any(g -> g === f, (isa, sizeof, eltype, Base.valtype, Base.keytype, hasproperty, isdefined))
# A call of `isa` with a type by its name and `sizeof` of a type have the same answer in a slot.
_isa_left(ex, value) = ex.head === :comparison ? any(k -> value(ex.args[k]) === isa && !(value(ex.args[k+1]) isa Type), 2:2:length(ex.args)-1) :
    _asks_but_for(ex -> length(ex.args) != 3 || value(ex.args[3]) isa Type, isa, ex, value)
_size_left(ex, value) = _asks_but_for(ex -> length(ex.args) == 2 && value(ex.args[2]) isa Type, sizeof, ex, value)
function _asks_but_for(same, f, ex, value)
    names(a) = (a isa Union{Symbol,GlobalRef,Function,QuoteNode} || Meta.isexpr(a, :., 2)) && value(a) === f
    ex.head === :call && value(ex.args[1]) === f && return !same(ex) || any(names, ex.args[2:end])
    ex.head === :. && return length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple) && names(ex.args[1])
    # In any other place it is a value, as in `(first ? sizeof : length)(x)`.
    any(a -> names(ex.head in (:tuple, :parameters) && Meta.isexpr(a, :(=), 2) ? a.args[2] : a), ex.head in (:call, :(=), :kw) ? ex.args[2:end] : ex.args)
end
# The default of an argument, as in `k(x; T = typeof(x))`, is a function without a source, which
# runs on what the call was given. What Julia made of it says what it calls.
_is_a_default(@nospecialize(f)) = f isa Function && startswith(String(nameof(f)), "#") && !_ours_or_julias(_module_of(f))
function _default_asks(@nospecialize(f), known = nothing, has = _has_julias)
    _is_a_default(f) || return false
    named = _named_in_default(f)
    _any_of(x -> _is_firm(x) || x === sizeof || known !== nothing && _asks_by_name(x, known, 2), named) ||
        _any_of(x -> _any_of(g -> g === x, (isa, eltype, Base.valtype, Base.keytype)), named) && _any_of(x -> x isa Type && has(x), named)
end
# The names in one method, including the code Julia makes for a default argument. A
# `catch` in code we cannot rewrite could take the signal to start again as its own.
function _lowered_names(m::Method; questions = true)
    named = Any[]
    bound = _type_variables!(Any[], m.sig)
    variables = _all_variables(m.sig)
    (Base.hasgenerator(m) || !isdefined(m, :source) || m.source === nothing) && return named
    code = Base.uncompressed_ir(m).code
    # Julia can give a global a statement of its own, and from 1.12 on also what `where` binds.
    # A constant and such a name are read where they are used. Another global can hold something
    # else by the time the code runs.
    constant(x) = x isa GlobalRef && _global_isconst(x.mod, x.name)
    fixed(x) = constant(x) || Meta.isexpr(x, :static_parameter, 1)
    function at_use(x)
        x isa Core.SSAValue || return x
        y = code[x.id]
        fixed(y) && return y
        # A qualified name such as Core.typeof or Other.Record can be a
        # getproperty call even when both names are constants.
        if Meta.isexpr(y, :call, 3) && _fixed(y.args[1], code) === getproperty && y.args[3] isa QuoteNode
            mod, name = _fixed(y.args[2], code), y.args[3].value
            mod isa Module && name isa Symbol && _global_isconst(mod, name) && return GlobalRef(mod, name)
        end
        x
    end
    function array_type(x, seen = BitSet())
        x = at_use(x)
        x isa Core.SSAValue && (x = code[x.id])
        # Two parameters can themselves name arrays, unless their bounds
        # establish that neither can hold one (e.g. Float32 or Float64).
        if Meta.isexpr(x, :static_parameter, 1)
            upper = variables[x.args[1]].ub
            return !(upper isa Type && _holds_none(upper))
        end
        if x isa Core.SlotNumber
            x.id in seen && return false
            push!(seen, x.id)
            return any(st -> Meta.isexpr(st, :(=), 2) && st.args[1] === x && array_type(st.args[2], seen), code)
        end
        Meta.isexpr(x, :call) && _fixed(x.args[1], code) === Core.apply_type &&
            return any(a -> array_type(a, seen), @view x.args[2:end])
        T = _value_named(x, nothing)
        T isa Type && _specific_array(T)
    end
    function look(x)
        x = at_use(x)
        if Meta.isexpr(x, :call)
            x = Expr(:call, map(at_use, x.args)...)
            f = _value_named(x.args[1], nothing)
            if (f === typeof || f === Core.Typeof) && length(x.args) == 2 && constant(x.args[2]) && _value_named(x.args[2], nothing) isa Function
                # The type of a function by its name, as in the warning of `@deprecate`.
                return
            elseif f === isa && length(x.args) == 3
                y, t = x.args[2], x.args[3]
                T = _value_named(t, nothing)
                # Numbers and an abstract array keep their type tests. In
                # f(x::T) where T the test x isa T always holds as well.
                T isa Type && (T <: Number && !_specific_array(T) || T === AbstractArray || T === AbstractVector ||
                    T === AbstractMatrix || T === AbstractVecOrMat) && return look(y)
                y isa Core.SlotNumber && y.id <= m.nargs && Meta.isexpr(t, :static_parameter, 1) &&
                    Base.unwrap_unionall(m.sig).parameters[y.id] === variables[t.args[1]] && return
            elseif f === eltype && length(x.args) == 2 && Meta.isexpr(x.args[2], :static_parameter, 1)
                return push!(named, f)
            elseif length(x.args) == 3 && any(g -> g === f, _TYPE_TESTS)
                # Even a parameter of a struct, or one bounded by Number, can distinguish
                # Vector from a slot's vector. Look at the type it is compared with, so
                # zero(T), T(2) and comparisons with Float64 stay ordinary arithmetic.
                for (a, b) in ((2, 3), (3, 2))
                    Meta.isexpr(x.args[a], :static_parameter, 1) || continue
                    array_type(x.args[b]) && return push!(named, x.args[a])
                    T = _value_named(x.args[b], nothing)
                    T isa Type && T <: Number && return
                end
            end
        end
        if _lowered_handler(x) || Meta.isexpr(x, :static_parameter, 1) && variables[x.args[1]] in bound
            push!(named, x)
        elseif x isa Expr
            # Later versions of Julia call `setglobal!` here.
            Meta.isexpr(x, :(=), 2) && x.args[1] isa GlobalRef && push!(named, setglobal!)
            foreach(look, x.args)
        elseif x isa Core.GotoIfNot
            look(x.cond)
        elseif x isa Core.ReturnNode
            isdefined(x, :val) && look(x.val)
        else
            v = _value_named(x, nothing)
            v === nothing || push!(named, v)
        end
    end
    captures = nothing
    for (i, x) in pairs(code)
        fixed(x) && continue
        if questions && Meta.isexpr(x, :call, 2) && x.args[1] === GlobalRef(Core, :typeof)
            captures === nothing && (captures = _closure_captures(code))
            i in captures && continue
        end
        look(x)
    end
    if any(_made_record, named) || any(_made_record, Base.unwrap_unionall(m.sig).parameters)
        _record_calls!(named, m, code, at_use)
    end
    named
end
# Julia 1.10 spells the type of each captured field with Core.typeof. It is
# private to the construction only if the type is used once, to make this
# closure with that very field. Follow the closure to its reader too: a value
# that escapes can be inspected by code we never see.
function _use_count(x, target)
    x === target && return 1
    x isa Expr && return sum(a -> _use_count(a, target), x.args; init = 0)
    x isa Core.GotoIfNot && return _use_count(x.cond, target)
    x isa Core.ReturnNode && isdefined(x, :val) && return _use_count(x.val, target)
    0
end
function _only_reader(code, made, target)
    reader = 0
    for (i, x) in pairs(code)
        i == made && continue
        n = _use_count(x, target)
        n == 0 && continue
        n == 1 && i > made && reader == 0 || return -1
        reader = i
    end
    reader
end
function _read_closure(code, made, target)
    i = _only_reader(code, made, target)
    i > 0 || return false
    x = code[i]
    x === target && return _read_closure(code, i, Core.SSAValue(i))
    Meta.isexpr(x, :call, 3) && x.args[2] === target || return false
    f = _fixed(x.args[1], code)
    (f === sum || f === map) && return true
    f === Base.Generator || return false
    j = _only_reader(code, i, Core.SSAValue(i))
    j > 0 && Meta.isexpr(code[j], :call, 2) && code[j].args[2] === Core.SSAValue(i) &&
        (_fixed(code[j].args[1], code) === collect || _fixed(code[j].args[1], code) === sum)
end
function _closure_captures(code)
    captures = BitSet()
    for (i, st) in pairs(code)
        assigned = Meta.isexpr(st, :(=), 2)
        x = assigned ? st.args[2] : st
        Meta.isexpr(x, :new) && x.args[1] isa Core.SSAValue || continue
        type = x.args[1]
        applied = code[type.id]
        Meta.isexpr(applied, :call, length(x.args) + 1) && _fixed(applied.args[1], code) === Core.apply_type || continue
        T = _fixed(applied.args[2], code)
        _closure_type(T) && _made_callable(T) && fieldcount(T) == length(x.args) - 1 || continue
        _only_reader(code, type.id, type) == i || continue
        assigned && (!(st.args[1] isa Core.SlotNumber) || _only_reader(code, i, Core.SSAValue(i)) != 0) && continue
        _read_closure(code, i, assigned ? st.args[1] : Core.SSAValue(i)) || continue
        # The type search visits the closure's body. A reader with effects
        # must not be retried if another call needs Julia's arrays.
        _in_methods(_writes_state, T, IdDict{Any,Any}()) && continue
        for k in 2:length(x.args)
            y = applied.args[k+1]
            y isa Core.SSAValue || continue
            call = code[y.id]
            Meta.isexpr(call, :call, 2) && call.args[1] === GlobalRef(Core, :typeof) &&
                call.args[2] === x.args[k] && _only_reader(code, y.id, y) == type.id && push!(captures, y.id)
        end
    end
    captures
end
# A closure, or a callable struct of the author's, is named by its type where a method makes one.
# What it does when it is called is part of what that method does.
function _made_callable(@nospecialize(x))
    D = x isa Type ? Base.unwrap_unionall(x) : nothing
    D isa DataType && !isabstracttype(D) && !(D <: Type) && !_ours_or_julias(parentmodule(D))
end
function _call_methods(@nospecialize(T))
    matches = Base._methods_by_ftype(Tuple{T,Vararg{Any}}, -1, Base.get_world_counter())
    matches isa Vector ? Method[match.method for match in matches] : nothing
end
# A call to a function of Julia can run a method of the author's. Look up the
# call with the record in its actual argument position. Only follow methods
# declared for that record, not all the methods of e.g. * or getindex.
_made_record(@nospecialize(T)) = _made_callable(T) && !(T <: Function) && !isbitstype(T) && fieldcount(T) > 0
function _record_methods!(found, @nospecialize(f), @nospecialize(T), i, n)
    f isa Function && _ours_or_julias(_module_of(f)) && !(f isa Core.Builtin) || return
    # first uses iterate, whose one-argument method can forward to the stateful one.
    f === first && i == n == 1 && _record_methods!(found, iterate, T, 1, 1)
    args = ntuple(j -> j == i ? T : Any, n)
    S = f === iterate && n == 1 ? Tuple{typeof(f),T,Vararg{Any}} : Tuple{typeof(f),args...}
    matches = Base._methods_by_ftype(S, -1, Base.get_world_counter())
    matches isa Vector || return
    for match in matches
        m = match.method
        _ours_or_julias(m.module) && continue
        params = Base.unwrap_unionall(m.sig).parameters
        i < length(params) || continue
        P = Base.unwrap_unionall(params[i+1])
        P isa DataType && P.name === Base.typename(T) && push!(found, m)
    end
end
# Follow records made here through temporaries and into the fields of a
# closure. Only the methods reached by such a value join the search.
function _record_calls!(found, method, code, at_use, captures = nothing)
    records = IdDict{Any,Any}()
    # A method can pass its argument on, e.g. +(record, x) = x + record.
    for (i, T) in enumerate(Base.unwrap_unionall(method.sig).parameters)
        _made_record(T) && (records[Core.SlotNumber(i)] = Base.rewrap_unionall(T, method.sig))
    end
    binding(x) = _fixed_global(at_use(x))
    for (j, st) in pairs(code)
        assigned = Meta.isexpr(st, :(=), 2)
        x = assigned ? st.args[2] : st
        T = get(records, x, nothing)
        if Meta.isexpr(x, :call)
            f = binding(x.args[1])
            if _made_record(f)
                T = f
            elseif captures !== nothing && f === getfield && length(x.args) == 3 &&
                    x.args[2] === Core.SlotNumber(1) && x.args[3] isa QuoteNode
                T = get(captures, x.args[3].value, nothing)
            elseif !isempty(records)
                for k in 2:length(x.args)
                    A = get(records, x.args[k], nothing)
                    A === nothing || _record_methods!(found, f, A, k - 1, length(x.args) - 1)
                end
            end
        elseif !isempty(records) && Meta.isexpr(x, :new) && x.args[1] isa Core.SSAValue
            a = code[x.args[1].id]
            Meta.isexpr(a, :call) && _fixed(a.args[1], code) === Core.apply_type || continue
            C = binding(a.args[2])
            _closure_type(C) || continue
            held = Dict(name => records[v] for (name, v) in zip(fieldnames(C), x.args[2:end]) if haskey(records, v))
            isempty(held) && continue
            for m in something(_call_methods(C), ())
                (Base.hasgenerator(m) || !isdefined(m, :source) || m.source === nothing) && continue
                inner = Base.uncompressed_ir(m).code
                _record_calls!(found, m, inner, x -> x isa Core.SSAValue ? inner[x.id] : x, held)
            end
        end
        if T !== nothing
            records[Core.SSAValue(j)] = T
            assigned && (records[st.args[1]] = T)
        end
    end
end
# In a recipe the construction and the call still have their source form.
function _record_asks(ex, value, known)
    Meta.isexpr(ex, (:call, :ref)) || return false
    f = ex.head === :ref ? getindex : value(ex.args[1])
    for (k, arg) in pairs(ex.args)
        Meta.isexpr(arg, :call) || continue
        T = value(arg.args[1])
        _made_callable(T) || continue
        # A callable may be the function itself or a value given to map or sum.
        _in_methods(_type_question, T, known) && return true
        if (k > 1 || ex.head === :ref) && _made_record(T)
            methods = Method[]
            offset = Int(ex.head === :call)
            _record_methods!(methods, f, T, k - offset, length(ex.args) - offset)
            any(m -> _in_methods(_type_question, m, known), methods) && return true
        end
    end
    false
end
function _named_in_default(@nospecialize(f))
    named, seen = reduce(append!, (_lowered_names(m) for m in methods(f)); init = Any[]), Base.IdSet{Any}()
    # The names of a closure are added to those that are still to be looked at.
    for x in named
        _made_callable(x) && !(x in seen) || continue
        push!(seen, x)
        foreach(m -> append!(named, _lowered_names(m)), something(_call_methods(x), ()))
    end
    named
end

# Follow calls outside Julia and this package, including positional defaults and the
# bodies of keyword functions. Only finished searches are cached: a recursive call
# can lead back to a question that has not been visited yet.
_user_function(@nospecialize(f)) = f isa Function && !(f isa _Fill) && !_ours_or_julias(_module_of(f))
_specific_array(@nospecialize(T)) = _has_an_array(U -> U <: AbstractArray && U.name !== Base.typename(AbstractArray), T)
_lowered_asks(@nospecialize(f), known) = _held_question(f, known) !== nothing
_type_question(named, T) = any(x -> _lowered_handler(x) || Meta.isexpr(x, :static_parameter) || _is_firm(x) || x === sizeof || x === isa, named)
# A write to a global or a captured value is visible even if the slot
# abandons its own arrays. In particular a counter can be a Ref in a closure.
# A second start would also draw other random numbers.
_writes_state(named, T) = any(_always_state, named) || any(x -> x === setindex! || x === setproperty! || x === setfield!, named) &&
    (T isa Method || !Base.issingletontype(T) || any(x -> x isa Union{Ref,AbstractArray} || ismutable(x), named))
_always_state(@nospecialize(x)) = x === setglobal! || _any_of(draw -> draw === x, _DRAWS)
_fixed_global(x) = x isa GlobalRef && _global_isconst(x.mod, x.name) ? _value_named(x, nothing) : nothing
# DataType itself is mutable. A result declaration or the type of a
# comprehension's closure can therefore look like state. Check every
# write against Julia's lowered code before allowing retry.
function _only_local_writes(named, method)
    any(x -> _always_state(x) || _user_function(x) ||
        !(x isa Type || Meta.isexpr(x, :static_parameter)) && (x isa Union{Ref,AbstractArray} || ismutable(x)), named) && return false
    code, remaining = Base.uncompressed_ir(method).code, count(_writes_first, named)
    for st in code
        Meta.isexpr(st, :call) && length(st.args) >= 2 || continue
        f = _value_named(st.args[1] isa Core.SSAValue ? code[st.args[1].id] : st.args[1], nothing)
        _writes_first(f) || continue
        _made_here(st.args[2], code, method.nargs) || return false
        _writes_first_only(f, length(st.args) - 1) ||
            all(a -> a isa Number || _made_here(a, code, method.nargs), @view st.args[3:end]) || return false
        remaining -= 1
    end
    remaining == 0
end
# By Julia's convention a function that writes into its first argument has a name that ends in `!`.
_writes_first(@nospecialize(f)) = f isa Function && f !== (!) && endswith(String(nameof(f)), "!")
# Whether a call of such a function with `n` arguments writes to no other one. What Base and Core
# export keeps to that. Of LinearAlgebra, `lmul!(A, b)`, `ldiv!(A, b)` and `rotate!(x, y, c, s)`
# write to `b` and `y`.
_writes_first_only(@nospecialize(f), n) = Base.moduleroot(parentmodule(f)) in (Base, Core) ||
    _any_of(g -> f === g, _LINEAR_FIRST) || f === LinearAlgebra.ldiv! && n > 2
const _LINEAR_FIRST = (LinearAlgebra.mul!, LinearAlgebra.kron!, LinearAlgebra.rmul!, LinearAlgebra.rdiv!,
    LinearAlgebra.transpose!, LinearAlgebra.adjoint!, LinearAlgebra.triu!, LinearAlgebra.tril!)
# Each call of these gives a new array. Writing into it changes none of the arguments.
const _MAKE_ARRAYS = (zeros, ones, fill, similar, copy)
# The two calls of a dotted expression, as Julia lowers it and as `@traceable` writes it. Without
# the inner one, `materialize` can give back an array as it is.
const _MATERIALIZE = (Base.materialize, _native_broadcast_materialize)
const _BROADCASTED = (Base.broadcasted, _native_broadcasted)
# Whether every way to `x` in lowered code is an array that the method makes itself: by one of these,
# a dotted expression (`_dots_make`), `Vector{T}(undef, n)`, a comprehension or `stack` of one, also
# where a declaration as a `Vector{T}` converts it or where `reshape` or `vec` gives its entries
# another shape. The conversion to another declared type could return a borrowed array. A variable
# that a closure takes can be in a `Core.Box`.
function _made_here(x, code, nargs, seen = Int[])
    x isa Core.SSAValue && return _made_here(code[x.id], code, nargs, seen)
    if x isa Core.SlotNumber
        x.id > nargs || return false
        x.id in seen && return true
        push!(seen, x.id)
        given = [st.args[2] for st in code if Meta.isexpr(st, :(=), 2) && st.args[1] == x]
        return !isempty(given) && all(v -> _made_here(v, code, nargs, seen), given)
    end
    called(y) = (y isa Core.SSAValue && (y = code[y.id]); Meta.isexpr(y, :call) ? _fixed(y.args[1], code) : nothing)
    f = called(x)
    among(g, fs) = _any_of(h -> h === g, fs)
    among(f, _MAKE_ARRAYS) || among(f, _MATERIALIZE) && length(x.args) == 2 && _dots_make(x.args[2], code) ||
        f === Core.Box && length(x.args) == 1 ||
        Meta.isexpr(x, :call) && length(x.args) > 2 && _fixed(x.args[2], code) === undef && _is_array_type(x.args[1], code) ||
        (f === collect || f === stack) && length(x.args) == 2 && called(x.args[2]) === Base.Generator ||
        (f === reshape || f === vec) && length(x.args) > 1 && _made_here(x.args[2], code, nargs, seen) ||
        f === Core.typeassert && _made_here(x.args[2], code, nargs, seen) ||
        f === convert && length(x.args) == 3 && _is_array_type(x.args[2], code) && _made_here(x.args[3], code, nargs, seen)
end
# Whether the dotted expression `x` gives a new array for any arguments. Where they all are a `Ref`
# or a number, its value is that of the function: `getindex.(Ref(rows), 1)`, `identity.(Ref(a))`,
# `max.(Ref(a), Ref(b))` and `(*).(Ref(a))` give back an array as it is. These functions never do.
const _DOTTED_PAIRS = (+, -, *, /, \, ^, Base.literal_pow, muladd, fma, div, rem, mod, hypot, atan, log, <, <=, >, >=, ==, !=)
# These do not either where the code gives them a number, which Julia cannot compare with an array.
# `clamp` has to get it as the upper bound: since Julia 1.12 it looks at the lower one only later.
const _DOTTED_BESIDE_A_NUMBER = (max, min)
const _DOTTED_ALONE = (-, !, inv, sqrt, cbrt, exp, exp2, exp10, expm1, log, log2, log10, log1p, sin, cos, tan, asin,
    acos, atan, sinh, cosh, tanh, asinh, acosh, atanh, abs, abs2, sign, round, floor, ceil, trunc, isnan, isfinite)
function _dots_make(x, code)
    x isa Core.SSAValue && (x = code[x.id])
    Meta.isexpr(x, :call) && length(x.args) > 2 || return false
    among(g, fs) = _any_of(h -> h === g, fs)
    f = _fixed(x.args[2], code)
    among(_fixed(x.args[1], code), _BROADCASTED) || return false
    f === clamp && return last(x.args) isa Number
    among(f, _DOTTED_ALONE) || length(x.args) > 3 && among(f, _DOTTED_PAIRS) ||
        among(f, _DOTTED_BESIDE_A_NUMBER) && any(a -> a isa Number, x.args)
end
# Julia 1.12 reads a global in a statement of its own.
_fixed(x, code) = _fixed_global(x isa Core.SSAValue ? code[x.id] : x)
function _is_array_type(x, code)
    x isa Core.SSAValue && (x = code[x.id])
    Meta.isexpr(x, :call) && _fixed(x.args[1], code) === Core.apply_type && (x = x.args[2])
    T = _fixed(x, code)
    T isa Type && T <: Array
end
# The type of a closure, as a comprehension makes one for its entries.
function _closure_type(@nospecialize(T))
    U = T isa Type ? Base.unwrap_unionall(T) : nothing
    U isa DataType && U <: Function && !_ours_or_julias(parentmodule(U))
end
function _in_methods(test, @nospecialize(F), known)
    answers = get!(() -> IdDict{Any,Bool}(), known, test)
    get!(answers, F) do
        # `inside` has the closures of a function that writes only to its own arrays, and theirs.
        seen, open, inside = Base.IdSet{Any}(), Any[F], Base.IdSet{Any}()
        while !isempty(open)
            T = pop!(open)
            T in seen && continue
            push!(seen, T)
            get(answers, T, false) && return true
            haskey(answers, T) && continue
            # A procedure input can name a closure's type without an instance.
            methods = T isa Method ? (T,) : _call_methods(T)
            methods === nothing && continue
            test === _type_question && T isa Method && _specific_array(T.sig) && return true
            if test === _type_question && length(methods) > 1
                # The first argument can itself hold the array: (f::F{<:Vector})(v).
                _different_methods(Any[m.sig for m in methods], _specific_array; callable = true) && return true
            end
            for method in methods
                # The search for writes can return to the method that made
                # the closure. Never start another capture search from it.
                named = _lowered_names(method; questions = test === _type_question)
                found = test(named, T)
                found && !(test === _writes_state && _only_local_writes(named, method)) && return true
                for x in named
                    _user_function(x) && push!(open, typeof(x))
                    (x isa Method || test === _type_question && _made_callable(x)) && push!(open, x)
                    # A closure can still write to something outside.
                    (found || T in inside) && _closure_type(x) && (push!(inside, x); push!(open, x))
                end
            end
        end
        foreach(T -> answers[T] = false, seen)
        false
    end
end
# A function can be bound under a field name. Follow records and captures, including
# fields declared as Any, without reading entries of the data or calling getproperty.
function _held_question(@nospecialize(x), known, seen = nothing)
    x isa Union{ProceduresDevice._HoldsNone,Number,AbstractArray,PreparedKernel,ADDerivativeKernel} && return nothing
    T = typeof(x)
    _user_function(x) && _in_methods(_type_question, T, known) && return x
    isstructtype(T) && fieldcount(T) > 0 || return nothing
    x isa Union{Tuple,NamedTuple,Ref,Core.Box} || !_ours_or_julias(parentmodule(T)) || return nothing
    seen === nothing && (seen = Base.IdSet{Any}())
    x in seen && return nothing
    push!(seen, x)
    _first_found(i -> isdefined(x, i) ? _held_question(getfield(x, i), known, seen) : nothing, 1:fieldcount(T))
end
# Such a function in a slot. With `Lists` it calls one that asks for the type of the entries of an
# array, which only a list shows as another one.
struct _DefaultInSlot{Lists,F}
    f::F
end
@inline function (default::_DefaultInSlot{Lists})(arguments::Vararg{Any,N}) where {Lists,N}
    Lists && _have_ours(typeof(arguments)) && _asks_in_storage()
    ProceduresDevice._julias_value(default.f(arguments...))
end
function _default_in_slot(@nospecialize(f), known)
    _is_a_default(f) || return f
    named = _named_in_default(f)
    lists = _any_of(x -> _asks_by_name(x, known, 1), named)
    lists || _any_of(x -> _answer_to(x) !== nothing || _is_unread(x), named) ? _DefaultInSlot{lists,typeof(f)}(f) : f
end
_calls_unread(ex, value) = !Meta.isexpr(ex, (:call, :block)) && _is_unread(ex isa Function ? ex : value(ex))
_compares(@nospecialize(x)) = _found_at(_compares_types, x)
_asks_for_types(@nospecialize(x)) = _found_at(_tells_a_type, x) !== nothing
# With what a function within the code is declared for, which decides whether Julia calls it.
_asking_child(@nospecialize(x)) = x isa PreparedKernel && x.asks
_asking_child(x::Union{Tuple,NamedTuple}) = any(_asking_child, x)
_asking_child(x::Base.RefValue) = isassigned(x) && x[] isa PreparedKernel && x[].asks
function _steps_ask(callables, recipes)
    known = IdDict{Any,Any}()
    asks(ex, value) = _tells_a_type(ex, value) || _is_for_julias(ex, value) || _record_asks(ex, value, known) ||
        Meta.isexpr(ex, :macrocall) && _user_function(value(ex.args[1])) ||
        !Meta.isexpr(ex, (:call, :block)) && (x = ex isa Function ? ex : value(ex); _asking_child(x) || _lowered_asks(x, known))
    _first_found(((f, r),) -> r.op isa _BoundConstant ? _held_question(r.op.value, known) : _found_in_step(asks, f, r), zip(callables, recipes)) !== nothing
end

# --- a kernel that asks -----------------------------------------------------------------

# Notes a question of the kernel that `known` belongs to which has no answer in its code for the
# slots. Without a form, the code of `found` has all its questions left.
_leave!(known, question) = (question === nothing || get!(known, :left, question); nothing)
_left(known) = get(known, :left, nothing)

# A kernel as a callee: its code in the arena, or where that asks something that only Julia's
# own arrays answer, `itself` as Julia runs it. Of a function that no code here has read the
# answer can also be to a type.
function _in_arena_or_julia(@nospecialize(k::PreparedKernel), @nospecialize(in_arena), @nospecialize(itself = k), known = IdDict{Any,Any}())
    asks = _compares(k)
    form = nothing
    if asks === nothing || _found_at(_calls_unread, k) === nothing
        form = in_arena(known)
        asks = _left(known)
    end
    asks === nothing ? form : ProceduresDevice.OnJulias(itself, _said(asks))
end
_said(asks) = string("`", _without_lines(asks), "`")
_said(asks::String) = asks
_said(asks::QuoteNode) = _said(asks.value)
_said(asks::GlobalRef) = _said(asks.name)
_said(asks::Union{Symbol,Function}) = asks isa Function && _is_a_default(asks) ? "a default value in the arguments of a kernel, or a function without a name, asks for a type" : string("`", asks, "` asks for a type")
_without_lines(ex) = ex isa Expr ? Expr(ex.head, Any[_without_lines(a) for a in ex.args if ex.head === :macrocall || !(a isa LineNumberNode)]...) : ex isa LineNumberNode ? nothing : ex
ProceduresDevice.on_julias(k::KernelCallee) = ProceduresDevice.on_julias(k.prepared)
ProceduresDevice.on_julias(k::KernelSpec) = ProceduresDevice.on_julias(KernelCallee(k))

# --- where the code of a slot does not reach -----------------------------------------------

# The type of an array of the arena is among the parameters of what holds one.
_in_storage(@nospecialize(T)) = ProceduresDevice._names_ours(T)
@generated _from_storage(::Type{A}) where {A<:Tuple} = any(_in_storage, fieldtypes(A))
# Whether the type `T` says that a value of it holds no array but those that its parameters
# name: a small union, as `Union{Missing,Float64}`, says so, and a type that comes back to
# itself. One type that does not say so ends the search, so that `seen` needs no answers.
# Of `struct Grown{T}; next::Union{Nothing,Grown{Vector{T}}}; end` every field names another type,
# without end: 50 types deep the answer is that `T` does not say so. How many types are side by
# side, as those of the functions of a large kernel, has no limit.
function _holds_none(@nospecialize(T), seen = Base.IdSet{Any}(), deep = 0)
    T <: ProceduresDevice._HoldsNone && return true
    T isa Union && return _holds_none(T.a, seen, deep) && _holds_none(T.b, seen, deep)
    isconcretetype(T) || return false
    T in seen && return true
    deep < 50 || return false
    push!(seen, T)
    ProceduresDevice._on_heap(T) && return _holds_none(eltype(T), seen, deep + 1)
    !isstructtype(T) || all(f -> _holds_none(fieldtype(T, f), seen, deep + 1), ProceduresDevice._fields_of_a_call(T))
end
# A prepared kernel that the code reaches through a value has no form in the slot. One that asks for a type
# (`PreparedKernel.asks`) needs Julia's own arrays, where the types of its arguments name one of the arena.
# A list of `Any` does not say in its type what it holds, so its entries are looked at.
@generated _can_hold_ours(::Type{A}) where {A} = _in_storage(A) || !_holds_none(A)
@inline _given_ours(arguments) = _can_hold_ours(typeof(arguments)) && (_from_storage(typeof(arguments)) || _holds_ours(arguments))
# Looks at the values one after the other, as `_holds_one_of_a_slot` does. What it finds, only a
# run can tell, and none of it is the program's: it is no finding of the type-stability check,
# and it has no derivative.
@noinline function _holds_ours(arguments)::Bool
    seen, open, k = Set{Ptr{Cvoid}}(), Any[arguments], 0
    later(@nospecialize(x)) = (x isa ProceduresDevice._PlainNumber || x isa ProceduresDevice._HoldsNone || _can_hold_ours(typeof(x)) && push!(open, x); nothing)
    while k < length(open)
        x = open[k += 1]
        _in_storage(typeof(x)) && return true
        address = ProceduresDevice._address(x)
        address in seen && continue
        push!(seen, address)
        if ProceduresDevice._on_heap(typeof(x))
            foreach(i -> isassigned(x, i) && later(x[i]), eachindex(x))
        else
            foreach(f -> isdefined(x, f) && later(getfield(x, f)), ProceduresDevice._fields_of_a_call(typeof(x)))
        end
    end
    false
end
_code_boundary_calls(::Type{typeof(_holds_ours)}, ci, statement) = ()
EnzymeCore.EnzymeRules.inactive(::typeof(_holds_ours), args...) = nothing
_asks_in_storage() = ProceduresDevice._needs_julias("a kernel that the code reaches through a value or a function asks for a type")
# A keyword takes what stands for its declared type (`_takes_device`) where another argument is
# of the arena too. Every other call is checked as in Julia, so that the type of a value that
# only a run shows is known after it.
@inline _takes_keyword(args::Tuple, ::Type{T}, value) where {T} = _keyword_in_storage(typeof(args), T) && _stands_for_one(T, value)
@generated _keyword_in_storage(::Type{A}, ::Type{T}) where {A<:Tuple,T} = any(_in_storage, fieldtypes(A)) && _has_julias(T)
@inline _stands_for_one(::Type, value) = false
@inline _stands_for_one(::Type{T}, value::Union{_HasDevice,Array}) where {T} = _takes_device(T, typeof(value))
@noinline _refuses_keyword(::Type{T}, name, value) where {T} = _stands_for_one(T, value) || _in_storage(typeof(value)) && _has_julias(T) ?
    ProceduresDevice._needs_julias(string("a kernel takes a `", T, "` for `", name, "`")) : throw(TypeError(:keyword, name, T, value))
