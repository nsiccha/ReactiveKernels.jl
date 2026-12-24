# The `@traceable` functions that a kernel's code calls by name, for the arrays they make
# to take the arena's storage, and for those that they are given to be the arena's. The source that `@traceable` keeps goes the way of the
# kernel's own code (`_with_arena_locals`). What a call has taken goes back when it
# returns, except for the arrays that it returns.

# One method of such a function: its signature `S`; how many names it has for its
# arguments, `N`, negative where the last one is for all that are left; and its code, a
# function of the arena and the arguments.
struct _TracedMethod{S,N,F}
    code::F
end
# `U` are the signatures of its methods without a source that Julia prefers to one of these.
struct _TracedFunction{F,U,M<:Tuple}
    f::F
    methods::M
end
_TracedFunction(f, methods, unmarked) = _TracedFunction{typeof(f),Tuple{unmarked...},typeof(methods)}(f, methods)
_signature(::_TracedMethod{S}) where {S} = S

# What the code that `_with_arena_locals` goes through may call: the module that gives its
# names their values, the functions looked at before, and those that this code calls. It
# reads them as the last of a kernel's callables, or by a name of its own.
struct _Around
    mod::Union{Module,Nothing}
    known::IdDict{Any,Any}
    called::Vector{Any}
    before::Union{Int,Nothing}
end
_Around(mod, known) = _Around(mod, known, Any[], nothing)
_traced_name(k) = Symbol("#traced", k)
function _reads_traced(around::_Around, t)
    k = something(findfirst(x -> x === t, around.called), length(around.called) + 1)
    k > length(around.called) && push!(around.called, t)
    around.before === nothing ? _traced_name(k) : Expr(:ref, _CALLABLES_ARG, around.before + k)
end
_traced_bindings(around::_Around) = NamedTuple{Tuple(map(_traced_name, eachindex(around.called)))}(Tuple(around.called))

# The function that a call in this code names and that takes the arena's storage, or `nothing`.
function _traced_call(ex, around::_Around)
    Meta.isexpr(ex, :call) && !any(a -> Meta.isexpr(a, (:parameters, :kw)), ex.args) || return nothing
    f = _function_named(ex.args[1], around.mod)
    f === nothing || f isa _Fill ? nothing : _traced(f, around.known)
end
_function_named(f::Function, mod) = f
_function_named(f::GlobalRef, mod) = isdefined(f.mod, f.name) && getglobal(f.mod, f.name) isa Function ? getglobal(f.mod, f.name) : nothing
_function_named(f::Symbol, mod) = mod === nothing ? nothing : _function_named(GlobalRef(mod, f), mod)
_function_named(f::Expr, mod) = Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode && f.args[2].value isa Symbol &&
    (within = _module_named(f.args[1], mod); within !== nothing) ? _function_named(GlobalRef(within, f.args[2].value), mod) : nothing
_function_named(f, mod) = nothing
_calls_traced(ex, around) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (_traced_call(ex, around) !== nothing || any(a -> _calls_traced(a, around), ex.args))

# `f` with those of its methods that take storage, or `nothing` where none does. One that
# calls itself stays Julia's own there.
function _traced(@nospecialize(f), known::IdDict{Any,Any})
    haskey(known, f) && return known[f]
    known[f] = nothing
    records = _recorded_sources(f, _traceable_source)
    isempty(records) && return nothing
    results = _recorded_sources(f, _traceable_result)
    traced = filter(!isnothing, [_traced_method(r, results, known) for r in records])
    isempty(traced) && return nothing
    unmarked = filter(S -> !any(r -> r[4] == S, records) && any(t -> Base.morespecific(S, _signature(t)), traced), [m.sig for m in methods(f)])
    known[f] = _TracedFunction(f, Tuple(traced), unmarked)
end
function _traced_method(record, results, known)
    names, body, mod, signature, parameters, more = record
    given = parameters isa NamedTuple ? collect(Symbol, keys(parameters)) : Symbol[]
    body = _kernel_native_body(body, mod, Set{Symbol}([collect(Symbol, names); given]))
    result = findfirst(r -> r[4] == signature, results)
    if result !== nothing
        returned = Symbol("#returned")
        body = Expr(:block, Expr(:(=), returned, body), Expr(:call, GlobalRef(@__MODULE__, :_arena_local), results[result][2], returned))
    end
    around = _Around(mod, known)
    types = _declared_arrays(body, mod)
    types === nothing && return nothing
    code = _with_arena_locals(body, types, around)
    _makes_arrays(body) || _calls_fill(body, mod) || _calls_one_of(body) || !isempty(around.called) || _only_julias(signature) || return nothing
    # What `where` binds comes as a type of its own, so that Julia knows it in the code.
    mentioned = _kernel_mentioned_names!(Set{Symbol}(), code)
    held(name) = Symbol("#", name)
    lets = Any[Expr(:(=), name, Expr(:call, GlobalRef(@__MODULE__, :_helper_value), held(name))) for name in given if name in mentioned]
    isempty(lets) || (code = Expr(:let, Expr(:block, lets...), code))
    arguments = (_ARENA, map(held, given)..., names...)
    bindings = _traced_bindings(around)
    _lifts(arguments, code, keys(bindings)) || return nothing
    code = _helper_record(arguments, code, mod, bindings)
    _TracedMethod{signature,more ? -length(names) : length(names),typeof(code)}(code)
end
# Whether an argument is declared as an `Array`, which no array of the arena is.
_only_julias(signature) = any(Base.unwrap_unionall(signature).parameters[2:end]) do T
    Base.isvarargtype(T) && (T = Base.unwrapva(T))
    T isa TypeVar && (T = T.ub)
    T !== Union{} && T <: Array || _declares_array(T)
end
# Whether Julia's own closures are not needed for the functions in `code`.
_lifts(arguments, code, bound) = !_kernel_source_native_scope(code) ||
    _constructor_refusal(Expr(:->, Expr(:tuple, arguments...), code), bound) === nothing

# In place of `f(arguments...)`. The name may be another function's where the code runs.
@inline _call_traced(arena, t::_TracedFunction{F}, f::F, arguments...) where {F} = t(arena, arguments...)
@inline _call_traced(arena, t, f, arguments...) = ProceduresDevice.called(arena, f, arguments...)
@inline function (t::_TracedFunction)(arena, arguments::Vararg{Any,N}) where {N}
    source = _source_called(t.f, arguments...)
    method = source === nothing ? nothing : _method_of(source[4], t.methods...)
    (method === nothing || _prefers_unmarked(t, method, arguments...)) && return ProceduresDevice.called(arena, t.f, arguments...)
    marks = ProceduresDevice.mark(arena)
    ProceduresDevice.returned(arena, marks, method.code(arena, _held(source[5])..., _formals(method, arguments)...))
end
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, t::_TracedFunction, arguments...) = t(arena, arguments...)
# The source of the method that Julia calls with the arrays that the arena's stand for.
@inline @generated _source_called(f::F, arguments::Vararg{Any,N}) where {F,N} =
    Expr(:call, GlobalRef(@__MODULE__, :_traceable_source), F, map(_stands_for, arguments)...)
# Whether Julia calls a method without a source instead. One for `Vector{Float64}` takes no
# array of the arena, and its place is not another method's.
@inline @generated function _prefers_unmarked(::_TracedFunction{F,U}, ::_TracedMethod{S}, arguments::Vararg{Any,N}) where {F,U,S,N}
    called = Tuple{F,map(_stands_for, arguments)...}
    k = findfirst(u -> called <: u && Base.morespecific(u, S), fieldtypes(U))
    k === nothing && return false
    Tuple{F,arguments...} <: fieldtypes(U)[k] && return true
    why = string("the method of `", F.instance, "` for ", join(fieldtypes(called)[2:end], ", "),
        " makes its arrays outside of the item's storage: mark it `@traceable`")
    :(throw(ArgumentError($why)))
end
@inline _method_of(signature) = nothing
# Julia may write a signature in another way where it is a parameter of a type.
@inline _method_of(signature, m::_TracedMethod{S}, others...) where {S} = signature == S ? m : _method_of(signature, others...)
@inline _held(types) = map(Val, Tuple(types))
@inline _formals(::_TracedMethod{S,N}, arguments::Tuple) where {S,N} =
    N >= 0 ? arguments : (ntuple(k -> arguments[k], Val(-1 - N))..., ntuple(k -> arguments[k-1-N], Val(length(arguments) + 1 + N)))

# --- the arrays that source code declares ------------------------------------------------

# The names in `y::Vector{Float64} = zeros(3)`, with the type as it stands there; `nothing`
# where a name has two.
function _declared_arrays(code, mod)
    found = Dict{Symbol,Any}()
    _declared_arrays!(found, code, mod) ? found : nothing
end
function _declared_arrays!(found, ex, mod)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return true
    declared = ex.head === :local ? ex.args : ex.head === :(=) ? ex.args[1:1] : ()
    for d in declared
        Meta.isexpr(d, :(::), 2) && d.args[1] isa Symbol && _names_array(d.args[2], mod) || continue
        get!(found, d.args[1], d.args[2]) == d.args[2] || return false
    end
    all(a -> _declared_arrays!(found, a, mod), ex.args)
end
function _names_array(T, mod)
    T isa Type && return T <: Array || _declares_array(T)
    Meta.isexpr(T, :curly) && return _names_array(T.args[1], mod) ||
        _last_name(T.args[1]) in (:Tuple, :NamedTuple) && any(a -> _names_array(a, mod), T.args[2:end])
    (T isa Symbol || T isa GlobalRef || Meta.isexpr(T, :.)) && mod !== nothing || return false
    value = _kernel_resolve_binding(mod, T)
    value isa Type && value !== Union{} && (value <: Array || _declares_array(value))
end
