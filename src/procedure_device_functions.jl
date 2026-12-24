# The `@traceable` functions that a kernel's code calls by name. The source that the macro
# keeps goes the way of the kernel's own code (`_with_arena_locals`), so that the arrays
# it makes take the arena's storage and those it is given can be the arena's. What a call
# has taken goes back when it returns, except for the arrays that it returns.

# One method of such a function: its signature `S`; how many names it has for its
# arguments, `N`, negative where the last one is for all that are left; and its code, a
# function of the arena and the arguments.
struct _TracedMethod{S,N,F}
    code::F
end
# `A` are the signatures of all methods of the function.
struct _TracedFunction{F,A,M<:Tuple}
    f::F
    methods::M
end
_TracedFunction(f, methods, signatures) = _TracedFunction{typeof(f),Tuple{signatures...},typeof(methods)}(f, methods)

# What the code that `_with_arena_locals` goes through may call: the module that gives its
# names their values, the functions looked at before, and those that this code calls. It
# reads them as the last of a kernel's callables, or by a name of its own. `scope` are the
# variables that the code can read at a place, `types` those of them that hold a type, and
# `unsure` those that may have no value yet where something reads them.
struct _Surroundings
    mod::Union{Module,Nothing}
    known::IdDict{Any,Any}
    called::Vector{Any}
    before::Union{Int,Nothing}
    scope::Set{Symbol}
    types::_ConstructorNames
    unsure::Set{Symbol}
end
# The names that some code may read before it gives them a value. A function in it reads
# those that are not its own.
_read_first(code) = _reads!(Set{Symbol}(), _functions_as_names(code), _ReadLater(), Set{Symbol}(), false)
_functions_as_names(ex) = !(ex isa Expr) || ex.head in (:quote, :inert) ? ex :
    _runs_later(ex) ? Expr(:tuple, _names_from_outside(ex)...) : Expr(ex.head, map(_functions_as_names, ex.args)...)
_names_from_outside(ex) = ex isa Symbol ? Set((ex,)) : Set{Symbol}()
function _names_from_outside(ex::Expr)
    ex.head === :-> && return setdiff!(_names_from_outside(ex.args[2]), _binds(ex))
    if ex.head === :generator && (parts = _history_generator_clauses(ex); parts !== nothing)
        inside = Any[ex.args[1]; parts[2]]
        return union!(setdiff!(union!(Set{Symbol}(), map(_names_from_outside, inside)...), _binds(ex)), map(c -> _names_from_outside(c[2]), parts[1])...)
    end
    ex.head in (:comprehension, :typed_comprehension) || !_runs_later(ex) || return _names_in(ex).mentioned
    ex.head in (:quote, :inert) ? Set{Symbol}() : union!(Set{Symbol}(), map(_names_from_outside, _evaluated(ex))...)
end
# For the code of a function with these arguments, and for code in it that has a scope.
_Surroundings(mod, known, code, arguments, types) =
    _Surroundings(mod, known, Any[], nothing, union!(Set{Symbol}(arguments), _locals(code, true)), types, setdiff!(_read_first(code), arguments))
function _within(a::_Surroundings, ex)
    a.mod === nothing && return a
    unsure = setdiff(a.unsure, _binds(ex))
    if ex.head === :-> || ex.head === :generator
        # A function in it has variables of its own at each call.
        code = ex.args[ex.head === :-> ? 2 : 1]
        own = setdiff!(union!(_names_in(code).mentioned, keys(_names_in(code).assigned)), a.scope)
        unsure = union!(setdiff!(unsure, own), intersect!(own, setdiff!(_read_first(code), _binds(ex))))
    end
    _Surroundings(a.mod, a.known, a.called, a.before, union!(copy(a.scope), _bound_by(ex), (_locals(x, true) for x in ex.args)...), a.types, unsure)
end
_traced_name(k) = Symbol("#traced", k)
function _reads_traced(around::_Surroundings, t)
    k = something(findfirst(x -> x === t, around.called), length(around.called) + 1)
    k > length(around.called) && push!(around.called, t)
    around.before === nothing ? _traced_name(k) : Expr(:ref, _CALLABLES_ARG, around.before + k)
end
_traced_bindings(around::_Surroundings) = NamedTuple{Tuple(map(_traced_name, eachindex(around.called)))}(Tuple(around.called))

# --- the functions within a function ----------------------------------------------------

# Generated code can have no function in it. Of `v -> v + shift` and of the entry of a
# comprehension, `_constructor_lift` makes one that holds a copy of what it reads. The code
# around may give `shift` another value later, but in the arguments of these calls the
# function runs at once. One that assigns a variable from outside stays as it is, and so
# does one that reads a variable without a value, which Julia notices only when it runs.
const _AT_ONCE = (sum, prod, maximum, minimum, extrema, any, all, count, map, reduce, foldl, foldr, mapreduce, mapfoldl, mapfoldr,
    accumulate, findfirst, findlast, findall, findmax, findmin, argmax, argmin, ntuple, broadcast, _native_broadcasted, stack, collect)
_runs_at_once(ex, around) = Meta.isexpr(ex, :call) && !(ex.args[1] isa Symbol && ex.args[1] in around.scope) &&
    (f = _function_named(ex.args[1], around.mod); any(g -> g === f, _AT_ONCE))
# Whether each `let` in the code only gives names a value, as `_constructor_lift` needs it.
_plain_lets(ex) = !(ex isa Expr) || ex.head in (:quote, :inert) ||
    (ex.head !== :let || all(b -> Meta.isexpr(b, :(=), 2) && b.args[1] isa Symbol, _scope_let_bindings(ex))) && all(_plain_lets, ex.args)
_lifted(ex, around) = ex
function _lifted(ex::Expr, around)
    around.mod !== nothing && (ex.head === :-> || ex.head === :generator) && _constructor_simple_binders(ex) && _plain_lets(ex) || return ex
    isdisjoint(intersect!(_names_from_outside(ex), around.scope), around.unsure) || return ex
    if ex.head === :->
        vars = Any[_scope_name(p) for p in (Meta.isexpr(ex.args[1], :tuple) ? ex.args[1].args : ex.args[1:1])]
        code = ex.args[2]
    else
        clauses, filters = _history_generator_clauses(ex)
        vars, code = Any[first(c) for c in clauses], Expr(:block, filters..., ex.args[1])
    end
    scope = union!(copy(around.scope), (_traced_name(k) for k in eachindex(around.called)))
    assigned = keys(_names_in(code).assigned)
    own = setdiff!(intersect!(union!(_scope_function_locals(code), assigned), scope), vars)
    outside = union!(_read_first(code), setdiff(assigned, _locals(code)))
    # A function that is left in it may run later, when the variables have changed.
    isdisjoint(own, outside) && !_kernel_source_native_scope(code) || return ex
    _constructor_lift(ex, scope, around.mod, around.types)
end
# Whether Julia's own closures are not needed for the functions left in `code`.
_lifts(arguments, code, bound) = !_kernel_source_native_scope(code) ||
    _constructor_refusal(Expr(:->, Expr(:tuple, arguments...), code), bound) === nothing

# `@inbounds` and `@simd` change no value: without them each index is checked and a loop
# runs in its order. A macro of another name stays, and with it the function is Julia's.
_plain_macros(ex) = ex
_plain_macros(ex::Expr) = ex.head in (:quote, :inert) ? ex :
    ex.head === :macrocall && _macro_name(ex.args[1]) in (Symbol("@inbounds"), Symbol("@simd")) ? _plain_macros(ex.args[end]) :
    Expr(ex.head, map(_plain_macros, ex.args)...)
_macro_name(name) = name isa GlobalRef ? name.name : Meta.isexpr(name, :., 2) && name.args[2] isa QuoteNode ? name.args[2].value : name

# --- what only Julia's own arrays can do ------------------------------------------------

# Whether the code makes an array longer or shorter, which one in the arena cannot become.
_grows(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head in (:call, :.) && _last_name(ex.args[1]) in (:push!, :pushfirst!, :append!, :prepend!, :insert!, :resize!, :pop!, :popfirst!,
        :popat!, :deleteat!, :keepat!, :splice!, :empty!, :sizehint!, :filter!, :unique!, :union!, :copy!) || any(_grows, ex.args))
# With arrays of the arena, some code would do something else than with Julia's: it compares
# a type with `Vector`, makes a place that holds a `Vector`, where another array goes as a
# copy, or calls what takes a `Vector` only. This says so, and with `:itself` that it calls
# a function that is looked at right now.
function _for_julias!(found, ex, mod, known)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return found
    walk(a) = _for_julias!(found, a, mod, known)
    note(x) = (x === nothing || push!(found, x); nothing)
    ex.head === :(::) && return walk(ex.args[1])
    if ex.head === :-> || ex.head === :function || ex.head === :(=) && _runs_later(ex)
        _takes_julias(ex.args[1], mod) && note(:julias)
        return walk(ex.args[2])
    end
    if ex.head === :call
        any(a -> _holds_julias(a, mod), ex.args[2:end]) && note(:julias)
        Meta.isexpr(ex.args[1], :curly) && any(a -> _holds_julias(a, mod), ex.args[1].args[2:end]) && note(:julias)
        note(_alone(_value_named(Meta.isexpr(ex.args[1], :curly) ? ex.args[1].args[1] : ex.args[1], mod), known))
    elseif ex.head in (:ref, :typed_comprehension)
        _holds_julias(ex.args[1], mod) && note(:julias)
    end
    foreach(walk, ex.args)
    found
end
_holds_julias(T, mod) = _names_array(T, mod) || Meta.isexpr(T, :curly) && any(a -> _holds_julias(a, mod), T.args[2:end])
_takes_julias(ex, mod) = ex isa Expr && (ex.head === :(::) ? _names_array(ex.args[end], mod) : any(a -> _takes_julias(a, mod), ex.args))
_is_julias(@nospecialize(T)) = T isa Type && T !== Union{} && (T <: Array || _declares_array(T))
_alone(@nospecialize(x), known) = nothing
function _alone(@nospecialize(f::Function), known)
    _ours_or_julias(parentmodule(f)) && return nothing
    (; alone, marked) = _looked_at(f, known)
    alone === nothing || return alone
    any(m -> _only_julias(m.sig) && !any(==(m.sig), marked), methods(f)) ? :julias : nothing
end
function _alone(@nospecialize(T::Type), known)
    (T isa Union || T === Union{}) && return nothing
    T <: Array && return _is_julias(eltype(T)) ? :julias : nothing
    D = Base.unwrap_unionall(T)
    D isa DataType && !_ours_or_julias(parentmodule(D)) && isstructtype(D) && !isabstracttype(D) && any(_is_julias, fieldtypes(D)) ? :julias : nothing
end
_ours_or_julias(m::Module) = m === (@__MODULE__) || m === ProceduresDevice || Emission.is_internal_module(m)

# --- the functions that a kernel calls --------------------------------------------------

# The function that a call in this code names and that has code for the arena, or `nothing`.
function _traced_call(ex, around::_Surroundings)
    Meta.isexpr(ex, :call) && !any(a -> Meta.isexpr(a, (:parameters, :kw)), ex.args) || return nothing
    f = _function_named(ex.args[1], around.mod)
    f === nothing || f isa _Fill ? nothing : _traced(f, around.known)
end
_function_named(f, mod) = (value = _value_named(f, mod); value isa Function ? value : nothing)
_value_named(f, mod) = nothing
_value_named(f::Union{Function,Type}, mod) = f
_value_named(f::GlobalRef, mod) = isdefined(f.mod, f.name) ? getglobal(f.mod, f.name) : nothing
_value_named(f::Symbol, mod) = mod === nothing ? nothing : _value_named(GlobalRef(mod, f), mod)
_value_named(f::Expr, mod) = Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode && f.args[2].value isa Symbol &&
    (within = _module_named(f.args[1], mod); within !== nothing) ? _value_named(GlobalRef(within, f.args[2].value), mod) : nothing
# An argument of a call that runs its functions at once: one of a kernel's module, by its
# name, or one that is written there.
function _runs(a, go, around)
    f = _function_named(a, around.mod)
    t = f === nothing || f isa _Fill ? nothing : _traced(f, around.known)
    t === nothing ? _lifted(go(a), around) : Expr(:call, GlobalRef(@__MODULE__, :_bound_traced), _ARENA, _reads_traced(around, t), a)
end

# `f` with those of its methods that need the arena, or `nothing` where none does.
_traced(@nospecialize(f), known::IdDict{Any,Any}) = _looked_at(f, known).taken
# `alone` says that `f` needs Julia's own arrays, and with it the code that gives it some:
# a marked method has no code for the arena, but makes arrays or takes a `Vector` only. A
# function that calls itself is such a one. `marked` are the signatures of its marked methods. The code is that of now: a method that is defined
# again later has another in the next preparation.
function _looked_at(@nospecialize(f), known::IdDict{Any,Any})
    haskey(known, f) && return known[f]
    records = _recorded_sources(f, _traceable_source)
    known[f] = (taken = nothing, alone = isempty(records) ? nothing : :itself, marked = Any[])
    isempty(records) && return known[f]
    all_methods, results = collect(methods(f)), _recorded_sources(f, _traceable_result)
    # A record that is older than its method belongs to one that this has replaced.
    method_of(record) = (k = findfirst(m -> m.sig == record.source[4], all_methods);
        k === nothing || all_methods[k].primary_world > record.world ? nothing : all_methods[k])
    found, marked = Any[], Any[]
    for record in records
        method_of(record) === nothing && continue
        push!(marked, record.source[4])
        result = findfirst(r -> r.source[4] == record.source[4] && method_of(r) !== nothing, results)
        push!(found, _traced_method(record.source, result === nothing ? nothing : results[result].source[2], known))
    end
    taken = filter(m -> m isa _TracedMethod, found)
    known[f] = (taken = isempty(taken) ? nothing : _TracedFunction(f, Tuple(taken), [m.sig for m in all_methods]), alone = :julias in found ? :julias : nothing, marked)
end
# A method with code for the arena; `nothing` for one that needs none, and `:julias` for one
# that needs Julia's own arrays.
function _traced_method(record, result, known)
    names, body, mod, signature, parameters, more = record
    given = parameters isa NamedTuple ? collect(Symbol, keys(parameters)) : Symbol[]
    body = _plain_macros(body)
    calls = _for_julias!(Set{Symbol}(), body, mod, known)
    (_grows(body) || :julias in calls) && return :julias
    body = _kernel_native_body(body, mod, Set{Symbol}([collect(Symbol, names); given]))
    if result !== nothing
        returned = Symbol("#returned")
        body = Expr(:block, Expr(:(=), returned, body), Expr(:call, GlobalRef(@__MODULE__, :_declared_local), result, returned))
    end
    held(name) = Symbol("#", name)
    arguments = (_ARENA, map(held, given)..., names...)
    around = _Surroundings(mod, known, body, (arguments..., given...), Tuple(given))
    code = _with_arena_locals(body, _declared_within(Dict{Symbol,Any}(), body, mod), around)
    _makes_arrays(body) || _calls_fill(body, mod) || _calls_one_of(body) || !isempty(around.called) || _only_julias(signature) || return nothing
    :itself in calls && return :julias
    # What `where` binds comes as a type of its own, so that Julia knows it in the code.
    mentioned = _kernel_mentioned_names!(Set{Symbol}(), code)
    lets = Any[Expr(:(=), name, Expr(:call, GlobalRef(@__MODULE__, :_helper_value), held(name))) for name in given if name in mentioned]
    isempty(lets) || (code = Expr(:let, Expr(:block, lets...), code))
    bindings = _traced_bindings(around)
    _lifts(arguments, code, keys(bindings)) || return :julias
    code = _helper_record(arguments, code, mod, bindings)
    _TracedMethod{signature,more ? -length(names) : length(names),typeof(code)}(code)
end
# Whether an argument is declared as an `Array`, which no array of the arena is.
_only_julias(signature) = any(Base.unwrap_unionall(signature).parameters[2:end]) do T
    Base.isvarargtype(T) && (T = Base.unwrapva(T))
    _is_julias(T isa TypeVar ? T.ub : T)
end

# In place of `f(arguments...)`. The name may be another function's where the code runs.
@inline _call_traced(arena, t::_TracedFunction{F}, f::F, arguments...) where {F} = t(arena, arguments...)
@inline _call_traced(arena, t, f, arguments...) = ProceduresDevice.called(arena, f, arguments...)
@inline _bound_traced(arena, t::_TracedFunction{F}, ::F) where {F} = _BoundToArena(t, arena)
@inline _bound_traced(arena, t, f) = f
@inline function (t::_TracedFunction)(arena, arguments::Vararg{Any,N}) where {N}
    method = _method_called(t, arguments...)
    method === nothing && return ProceduresDevice.called(arena, t.f, arguments...)
    given = (_type_arguments(t.f, method, arguments...)..., _formals(method, arguments)...)
    # What Base has for a `Vector` only fails for sure with another array.
    _only_fails(method.code, arena, given...) && return ProceduresDevice.called(arena, t.f, arguments...)
    marks = ProceduresDevice.mark(arena)
    value = method.code(arena, given...)
    ProceduresDevice.returned(arena, marks, arguments, value)
end
# With the types written out, for Julia to answer this when it compiles the call.
@inline @generated _only_fails(f, arguments...) = :(Base.promote_op(f, $(arguments...)) === Union{})
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, t::_TracedFunction, arguments...) = t(arena, arguments...)
# The signature of the method that Julia calls for a tuple type of a function and arguments.
function _signature_called(signatures, called)
    fitting = filter(S -> called <: S, collect(Any, signatures))
    k = findfirst(S -> all(other -> other == S || Base.morespecific(S, other), fitting), fitting)
    k === nothing ? nothing : fitting[k]
end
# The method that Julia calls with the arrays that the arena's stand for: one that has code
# for the arena, or `nothing` for one of Julia's own that a plain call reaches too. A plain
# call with the arena's arrays that reaches another one would give another value.
@inline @generated function _method_called(t::_TracedFunction{F,A,M}, arguments::Vararg{Any,N}) where {F,A,M,N}
    S = _signature_called(fieldtypes(A), Tuple{F,map(_stands_for, arguments)...})
    k = findfirst(m -> m.parameters[1] == S, fieldtypes(M))
    k === nothing || return :(getfield(t.methods, $k))
    S === nothing || _signature_called(fieldtypes(A), Tuple{F,arguments...}) == S && return nothing
    why = string("the method of `", F.instance, "` for ", join(map(_stands_for, arguments), ", "),
        " cannot take arrays that stand in an item's storage: mark it `@traceable`, without keyword arguments, defaults or arrays that grow")
    S === nothing ? nothing : :(throw(ArgumentError($why)))
end
# What `where` binds, from the record of that method. (Written as a parameter of a type, a
# signature can lose it.)
@inline @generated _type_arguments(f::F, ::_TracedMethod, arguments::Vararg{Any,N}) where {F,N} =
    :(map(Val, Tuple($(Expr(:call, GlobalRef(@__MODULE__, :_traceable_source), F, map(_stands_for, arguments)...))[5])))
@inline _formals(::_TracedMethod{S,N}, arguments::Tuple) where {S,N} =
    N >= 0 ? arguments : (ntuple(k -> arguments[k], Val(-1 - N))..., ntuple(k -> arguments[k-1-N], Val(length(arguments) + 1 + N)))

# One such function calls another through these methods. Julia takes that for an endless
# recursion, unless it is told otherwise (`_mark_source_call_recursion!`): each has code of
# its own, and one that calls itself has none.
_source_callable_type(::Type{<:Union{_TracedFunction,_BoundToArena}}) = true
if hasfield(Method, :recursion_relation)
    for method in (which(Tuple{_TracedFunction,Any,Vararg{Any}}), which(Tuple{_BoundToArena,Vararg{Any}}), methods(_call_traced)..., methods(_only_fails)...,
            methods(_bound_traced)..., which(Tuple{typeof(ProceduresDevice.called),ProceduresDevice.Arena,_TracedFunction,Vararg{Any}}))
        method.recursion_relation = _source_call_recursion_well_founded
    end
end

# --- the arrays that source code declares ------------------------------------------------

# The names in `y::Vector{Float64} = zeros(3)`, with the type as it stands there: those of
# the scope that `ex` is, and those from around it that it has no variable of its own for.
function _declared_within(types, ex, mod)
    scoped = ex isa Expr && _has_scope(ex)
    found = scoped ? filter(p -> !(first(p) in _bound_by(ex)), types) : copy(types)
    foreach(a -> _declared_arrays!(found, a, mod), scoped ? ex.args : (ex,))
    found
end
_declared_arrays!(found, ex, mod) = found
function _declared_arrays!(found, ex::Expr, mod)
    (ex.head in (:quote, :inert) || _has_scope(ex)) && return found
    for d in (ex.head === :local ? ex.args : ex.head === :(=) ? ex.args[1:1] : ())
        Meta.isexpr(d, :(::), 2) && d.args[1] isa Symbol && _names_array(d.args[2], mod) && (found[d.args[1]] = d.args[2])
    end
    foreach(a -> _declared_arrays!(found, a, mod), _evaluated(ex))
    found
end
function _names_array(T, mod)
    T isa Type && return T <: Array || _declares_array(T)
    Meta.isexpr(T, :curly) && return _names_array(T.args[1], mod) ||
        _last_name(T.args[1]) in (:Tuple, :NamedTuple) && any(a -> _names_array(a, mod), T.args[2:end])
    (T isa Symbol || T isa GlobalRef || Meta.isexpr(T, :.)) && mod !== nothing || return false
    value = _kernel_resolve_binding(mod, T)
    value isa Type && value !== Union{} && (value <: Array || _declares_array(value))
end
