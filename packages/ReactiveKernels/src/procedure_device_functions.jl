# The `@traceable` functions that a kernel's code calls by name. The source that the macro
# keeps goes the way of the kernel's own code (`_with_arena_locals`), so that the arrays
# it makes take the arena's storage and those it is given can be the arena's. What a call
# has taken goes back when it returns, except for the arrays that it returns.

# One method of such a function: its signature `S`; how many names it has for its
# arguments, `N`, negative where the last one is for all that are left; and its code, a
# function of the arena and the arguments. A provider gives code for just
# one concrete call C of S, even if S accepts many argument types. With `Asks`, code that
# stays as it is would ask for a type.
struct _TracedMethod{S,N,F,C,Asks}
    code::F
end
_TracedMethod{S,N}(code::F, call = nothing, asks::Bool = false) where {S,N,F} = _TracedMethod{S,N,F,call,asks}(code)
_asks_for_one(::_TracedMethod{S,N,F,C,Asks}) where {S,N,F,C,Asks} = Asks
# `A` are the signatures of all methods of the function `F`, and `f` is that function as
# plain data. `Added` are, for one of Julia's functions, those of the methods that others
# gave it, and else `nothing`.
struct _TracedFunction{F,A,M<:Tuple,G,Added}
    f::G
    methods::M
end
ProceduresDevice._has_code(::Type{<:_TracedFunction}) = true
_TracedFunction(f, methods, signatures) = (plain = _without_plans(f); _TracedFunction{typeof(f),Tuple{signatures...},typeof(methods),typeof(plain),_added_methods(f)}(plain, methods))
_added_methods(@nospecialize(f)) = f isa Function && _ours_or_julias(_module_of(f)) ?
    Tuple{(m.sig for m in Base.methods(f) if !_ours_or_julias(m.module) || _names_others(m.sig))...} : nothing
# Whether a signature has a type of someone else's, also in a method that `@eval Base` defines.
_names_others(@nospecialize(T)) =
    T isa DataType ? !_ours_or_julias(parentmodule(T)) || any(_names_others, T.parameters) :
    T isa UnionAll ? _names_others(T.var.ub) || _names_others(T.body) :
    T isa Union ? _names_others(T.a) || _names_others(T.b) :
    Base.isvarargtype(T) && isdefined(T, :T) && _names_others(T.T)

# What the code that `_with_arena_locals` goes through may call: the module that gives its
# names their values, the functions looked at before, and those that this code calls. It
# reads them as the last of a kernel's callables, or by a name of its own. `scope` are the
# variables that the code can read at a place, `types` those of them that hold a type,
# `unsure` those that may have no value yet where something reads them, and `changing`
# those that can get another value later. `named` are the names that stand for a type
# wherever the code has them, also those of the module.
struct _Surroundings
    mod::Union{Module,Nothing}
    known::IdDict{Any,Any}
    called::Vector{Any}
    before::Union{Int,Nothing}
    scope::Set{Symbol}
    types::_ConstructorNames
    unsure::Set{Symbol}
    changing::Set{Symbol}
    named::Set{Symbol}
end
# The names that some code may read before it gives them a value, where `scope` are those
# that it has from outside. A function in it reads those that are not its own.
_read_first(code, mod, scope) =
    _read_undefined!(_read_in(code, mod, scope), code, mod, scope)
function _read_in(code, mod, scope)
    assigned = collect(Symbol, keys(_names_in(code).assigned))
    ends(f) = !(f isa Symbol && (f in scope || f in assigned)) && any(g -> g === _value_named(f, mod), (throw, error, rethrow))
    _reads!(Set{Symbol}(), _for_reads(code, assigned, ends), _ReadLater(), Set{Symbol}(), false)
end
function _for_reads(ex, assigned, ends)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    _runs_later(ex) && return Expr(:tuple, _names_from_outside(ex)...)
    parts = Any[_for_reads(a, assigned, ends) for a in ex.args]
    # What comes after `throw(x)` reads nothing, as if each name got a value here.
    ex.head === :return || ex.head === :call && ends(ex.args[1]) || return Expr(ex.head, parts...)
    Expr(:(=), Expr(:tuple, assigned...), Expr(:tuple, parts...))
end
# `_reads!` takes `local s` for a value. What comes after it in its block may read `s` first.
function _read_undefined!(found, ex, mod, scope)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return found
    bare(a) = Meta.isexpr(a, :local) && !any(d -> Meta.isexpr(d, :(=)), a.args)
    if ex.head === :block && any(bare, ex.args)
        names = Set{Symbol}(name for a in ex.args if bare(a) for d in a.args for name in _targets(d))
        union!(found, intersect!(names, _read_in(Expr(:block, filter(!bare, ex.args)...), mod, scope)))
    end
    foreach(a -> _read_undefined!(found, a, mod, scope), ex.args)
    found
end
# How often each name gets a value, by its name in whatever scope: twice stands for any
# number of times. What a loop or a function binds is new each time.
function _times_given!(times, ex, each = 1)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return times
    binds = ex.head in (:for, :->, :generator)
    if binds
        clauses(a) = Meta.isexpr(a, :(=)) ? _times_given!(times, a.args[2], each) : a isa Expr && foreach(clauses, a.args)
        foreach(clauses, ex.head === :generator ? ex.args[2:end] : ex.args[1:1])
    end
    (ex.head in _LOOPS || _runs_later(ex)) && (each = 2)
    foreach(name -> times[name] = get(times, name, 0) + each, _assigned_by(ex))
    foreach(a -> _times_given!(times, a, each), !binds ? ex.args : ex.head === :generator ? ex.args[1:1] : ex.args[2:end])
    times
end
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
# For a kernel's own code, which reads the functions as the callables after `before`; for
# the code of a function with these arguments; and for code in it that has a scope.
_Surroundings(known, before::Int, named) = _Surroundings(nothing, known, Any[], before, Set{Symbol}(), (), Set{Symbol}(), Set{Symbol}(), named)
_Surroundings(mod, known, code, arguments, types) =
    _Surroundings(mod, known, Any[], nothing, union!(Set{Symbol}(arguments), _locals(code, true)), types, setdiff!(_read_first(code, mod, arguments), arguments),
        Set{Symbol}(name for (name, times) in _times_given!(Dict{Symbol,Int}(name => 1 for name in arguments), code) if times > 1),
        _type_names(code, mod, types, arguments))
function _within(a::_Surroundings, ex)
    a.mod === nothing && return a
    unsure = setdiff(a.unsure, _binds(ex))
    if ex.head === :-> || ex.head === :generator
        # A function in it has variables of its own at each call.
        code = ex.args[ex.head === :-> ? 2 : 1]
        own = setdiff!(union!(_names_in(code).mentioned, keys(_names_in(code).assigned)), a.scope)
        unsure = union!(setdiff!(unsure, own), intersect!(own, setdiff!(_read_first(code, a.mod, a.scope), _binds(ex))))
    end
    _Surroundings(a.mod, a.known, a.called, a.before, union!(copy(a.scope), _bound_by(ex), (_locals(x, true) for x in ex.args)...), a.types, unsure, a.changing, a.named)
end
_traced_name(k) = Symbol("#traced", k)
function _reads_traced(around::_Surroundings, t)
    k = something(findfirst(x -> x === t, around.called), length(around.called) + 1)
    k > length(around.called) && push!(around.called, t)
    around.before === nothing ? _traced_name(k) : Expr(:ref, _CALLABLES_ARG, around.before + k)
end
_traced_bindings(around::_Surroundings) = NamedTuple{Tuple(map(_traced_name, eachindex(around.called)))}(Tuple(around.called))

# Within one preparation, each rewrite has its own vector of callees,
# shared by its nested scopes. Only transfer the mark to code we emit.
# Looking up an unused helper or abandoning an attempted rewrite must not
# change the caller. No mark is kept in a slot or between preparations.
function _note_collection!(around, ex)
    parts = get(around.known, _keeps_parts, nothing)
    parts === nothing && return
    entry = first(last(ex.args).args)
    entry isa Number && return
    # A declared numeric entry cannot select the vector-packing method.
    # The rewrite still visits the body and every iterator for inner sites.
    declared = ex.head === :typed_comprehension ? first(ex.args) :
        Meta.isexpr(entry, :(::), 2) ? last(entry.args) : nothing
    if declared isa Symbol && around.mod !== nothing && !(declared in around.scope)
        declared = GlobalRef(around.mod, declared)
    end
    if declared isa GlobalRef && isconst(declared.mod, declared.name)
        declared = _value_named(declared, around.mod)
    end
    declared isa Type && declared <: Number && return
    push!(parts, around.called)
end
function _marked_form(around, form)
    parts = get(around.known, _keeps_parts, nothing)
    parts !== nothing && around.called in parts && push!(parts, form)
    form
end

# Follow only the retained forms, including cached methods, bindings in
# lifted generators and children with their own translation context.
function _keeps_parts(root, parts)
    seen = Base.IdSet{Any}()
    function keeps(@nospecialize(x))
        x isa Union{Tuple,NamedTuple} && return any(keeps, x)
        x in parts && return true
        x in seen && return false
        push!(seen, x)
        x isa _DeviceKernel && x.native in parts && return true
        x isa _TracedFunction && return any(keeps, x.methods)
        x isa _TracedMethod && return keeps(x.code)
        x isa _KernelSource && return keeps(_source_captures(x))
        keeps(ProceduresDevice.within(x))
    end
    keeps(root)
end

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
    read = intersect!(_names_from_outside(ex), around.scope)
    isdisjoint(read, around.unsure) || return ex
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
    outside = union!(_read_first(code, around.mod, around.scope), setdiff(assigned, _locals(code)))
    isdisjoint(own, outside) || return ex
    # A function that is left in it may run later, when variables have changed.
    !_kernel_source_native_scope(code) || isdisjoint(read, around.changing) && _lifts(vars, code, scope) || return ex
    _constructor_lift(ex, scope, around.mod, around.types)
end
# Whether Julia's own closures are not needed for the functions left in `code`.
_lifts(arguments, code, bound) = !_nests(code) ||
    _constructor_refusal(Expr(:->, Expr(:tuple, arguments...), code), bound) === nothing
_slot_record(arguments, code, mod, bound) = _helper_record(arguments, code, mod, bound, _nests(code))
# Whether the code has functions in it. A `try` alone needs nothing of that.
_nests(code) = _kernel_source_native_scope(_without_tries(code))
_without_tries(ex) = !(ex isa Expr) || ex.head in (:quote, :inert) ? ex : Expr(ex.head === :try ? :block : ex.head, map(_without_tries, ex.args)...)

# `@inbounds` and `@simd` change no value: without them each index is checked and a loop
# runs in its order. A macro of another name stays, and with it the function is Julia's.
_plain_macros(ex) = ex
_plain_macros(ex::Expr) = ex.head in (:quote, :inert) ? ex :
    ex.head === :macrocall && _macro_name(ex.args[1]) in (Symbol("@inbounds"), Symbol("@simd")) ? _plain_macros(ex.args[end]) :
    Expr(ex.head, map(_plain_macros, ex.args)...)
_macro_name(name) = name isa GlobalRef ? name.name : Meta.isexpr(name, :., 2) && name.args[2] isa QuoteNode ? name.args[2].value : name

# --- what only Julia's own arrays can do ------------------------------------------------

# Whether the code makes an array longer or shorter, which one in the arena cannot become.
_grows(ex) = ex isa Expr && ex.head in (:quote, :inert) ? false :
    _last_name(ex) in (:push!, :pushfirst!, :append!, :prepend!, :insert!, :resize!, :pop!, :popfirst!, :popat!, :deleteat!, :keepat!,
        :splice!, :empty!, :sizehint!, :filter!, :unique!, :union!, :setdiff!, :intersect!, :symdiff!, :copy!) || ex isa Expr && any(_grows, ex.args)
# What the source of a method says, by one walk over it. `julias`: with arrays of the arena
# it would do something else than with Julia's own. It makes one longer, compares a type
# with `Vector`, or makes a place for a `Vector`, where another array goes as a copy. And
# `uses`: the functions and types of its module that it names, each with whether that is
# all, so that what it gets as arguments is not to be seen. `own` are the names of
# variables, and of the names `given` that `where` binds, `types` are those in the type of
# an argument, and `arrays` those of them that are the type of an array.
function _read_source(body, mod, names, given, signature)
    bound = _type_variables!(Any[], signature)
    types, arrays = Set{Symbol}(T.name for T in bound), Set{Symbol}(T.name for T in bound if T.ub <: AbstractArray)
    found = (; julias = Ref(_grows(body)), uses = Any[], mod, given, types, arrays)
    _read_source!(found, body, union!(Set{Symbol}(names), given, _locals(body, true)), true)
    (; julias = found.julias[], found.uses)
end
# In `AbstractVector{T}`, `T` is the type of an entry, and in `Val{N}` and `Type{T}` it
# says nothing about an array. One of numbers is none either.
_type_variables!(found, T) = T isa TypeVar ? (T.ub <: Number ? found : push!(found, T)) :
    Base.isvarargtype(T) ? _type_variables!(found, Base.unwrapva(T)) :
    (D = Base.unwrap_unionall(T)) isa DataType && D <: Union{Tuple,NamedTuple,Pair,Ref} ? foldl(_type_variables!, D.parameters; init = found) : found
# Whether this names a type that has no array in it, so that a test against it is none of
# arrays.
_names_no_array(T, mod) = Meta.isexpr(T, :curly) ? _last_name(T.args[1]) === :Union && all(a -> _names_no_array(a, mod), T.args[2:end]) :
    (value = _value_named(T, mod); value isa Type && value <: Union{Number,AbstractString,AbstractChar,Symbol,Nothing,Missing})
# The functions in a constant that can hold some.
_functions_held(x) = ()
_functions_held(x::Union{Tuple,NamedTuple}) = filter(v -> v isa Function, collect(Any, values(x)))
_functions_held(x::Array) = typeintersect(eltype(x), Function) === Union{} ? () : Any[x[k] for k in eachindex(x) if isassigned(x, k) && x[k] isa Function]
_functions_held(x::Dict) = typeintersect(valtype(x), Function) === Union{} ? () : Any[v for v in values(x) if v isa Function]
function _read_source!(found, ex, own, passed)
    walk(a, own = own, passed = true) = _read_source!(found, a, own, passed)
    julias() = (found.julias[] = true; nothing)
    variable(a) = a isa Symbol ? a in own : Meta.isexpr(a, :., 2) && variable(a.args[1])
    inside(names...) = union!(copy(own), names...)
    if !(ex isa Expr) || Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode
        ex isa Symbol && ex in found.arrays && return julias()
        variable(ex) && return nothing
        _names_array(ex, found.mod) && return julias()
        value = _value_named(ex, found.mod)
        value isa Union{Function,Type} && push!(found.uses, (value, passed))
        foreach(f -> push!(found.uses, (f, true)), _functions_held(value))
        return value === nothing && ex isa Expr ? walk(ex.args[1]) : nothing
    end
    ex.head in (:quote, :inert) && return nothing
    ex.head === :curly && _names_array(ex, found.mod) && return julias()
    if ex.head === :(::)
        # `_with_arena_locals` sees to the names that are declared as an array.
        _names_array(ex.args[end], found.mod) || !_mentions_array(ex.args[end], found.mod, found.types) || julias()
        return length(ex.args) == 2 ? walk(ex.args[1]) : nothing
    end
    if ex.head in (:call, :comparison, :(<:), :(>:))
        callee = ex.head === :call ? ex.args[1] : nothing
        Meta.isexpr(callee, :curly) && (foreach(walk, callee.args[2:end]); callee = callee.args[1])
        value = variable(callee) ? nothing : _value_named(callee, found.mod)
        value isa Union{Function,Type} ? push!(found.uses, (value, false)) : callee === nothing || walk(callee)
        given = ex.args[(ex.head === :call ? 2 : 1):end]
        # A type in a test is no array: the code gets the one that Julia has (`_with_answers`).
        (ex.head !== :call || any(g -> g === value, _TYPE_TESTS)) && (given = filter(a -> variable(a) || !_names_array(a, found.mod), given))
        # In `zeros(eltype(V), n)` the entries are numbers.
        any(g -> g === value, (zeros, ones, zero, one)) && filter!(a -> !(Meta.isexpr(a, :call, 2) && _last_name(a.args[1]) === :eltype && a.args[2] isa Symbol), given)
        once = any(g -> g === value, _AT_ONCE)
        return foreach(a -> walk(a, own, !once), given)
    elseif Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
        walk(ex.args[1], own, false)
        return walk(ex.args[2])
    elseif ex.head in (:->, :function) || ex.head === :(=) && _runs_later(ex)
        _takes_julias(ex.args[1], found.mod) && julias()
        return length(ex.args) < 2 ? nothing : walk(ex.args[2], inside(_parameters(ex.args[1]), _locals(ex.args[2], true)))
    elseif _assigns(ex) || ex.head === :kw
        foreach(walk, _places(ex.args[1]))
        return walk(ex.args[2])
    elseif ex.head in (:for, :let, :generator, :while)
        # What gives a name its value does not see that name.
        within = inside(_bound_by(ex), _locals(ex.args[ex.head === :generator ? 1 : 2], true))
        ex.head === :while && (walk(ex.args[1]); return walk(ex.args[2], within))
        clauses(a) = Meta.isexpr(a, :(=)) ? walk(a.args[2]) :
            Meta.isexpr(a, :filter) ? (walk(a.args[1], within); foreach(clauses, a.args[2:end])) :
            Meta.isexpr(a, :block) ? foreach(clauses, a.args) : nothing
        foreach(clauses, ex.head === :generator ? ex.args[2:end] : ex.args[1:1])
        return walk(ex.args[ex.head === :generator ? 1 : 2], within)
    end
    within = _has_scope(ex) ? inside(_bound_by(ex)) : own
    foreach(a -> walk(a, within), ex.args)
end
# The names of a function's arguments, with its own and those that `where` binds.
_parameters(a) = _parameters!(Symbol[], a)
function _parameters!(names, a)
    a isa Symbol && return push!(names, a)
    a isa Expr || return names
    a.head in (:(::), :kw, :(=), :..., :(<:)) && !(length(a.args) < 2 && a.head === :(::)) && _parameters!(names, a.args[1])
    a.head in (:tuple, :call, :parameters, :where, :block) && foreach(b -> _parameters!(names, b), a.args)
    names
end
# The parts of an assignment's target that are no names, as `y[k]`.
_places(target) = target isa Symbol ? () : Meta.isexpr(target, (:(::), :...)) ? _places(target.args[1]) :
    Meta.isexpr(target, (:tuple, :parameters)) ? reduce(append!, map(_places, target.args); init = Any[]) : (target,)
_takes_julias(ex, mod) = ex isa Expr && (ex.head === :(::) ? _names_array(ex.args[end], mod) : any(a -> _takes_julias(a, mod), ex.args))
# A type that takes an `Array` and no array of the arena, also `DenseVector`.
_is_julias_array(@nospecialize(T)) = T isa Type && T !== Union{} && any(U -> U isa Type && U <: DenseArray || _declares_array(U), Base.uniontypes(Base.unwrap_unionall(T)))
# Whether a declared type names a `Vector` somewhere, or one of `types`.
_mentions_array(T, mod, types) = Meta.isexpr(T, :curly) ? any(a -> _mentions_array(a, mod, types), T.args) :
    T isa Symbol && T in types || _has_julias(_value_named(T, mod))
# Whether a function or a type needs Julia's own arrays that some code calls, or with
# `passed` only names.
_needs_julias(@nospecialize(x), passed, known) = false
function _needs_julias(@nospecialize(f::Function), passed, known)
    _ours_or_julias(_module_of(f)) && return false
    (; julias, marked) = _looked_at(f, known)
    julias || any(m -> _only_julias(m.sig) && (passed || !any(==(m.sig), marked)), methods(f))
end
function _needs_julias(@nospecialize(T::Type), passed, known)
    (T isa Union || T === Union{} || passed) && return false
    D = Base.unwrap_unionall(T)
    D isa DataType && any(P -> (P isa Union{Type,TypeVar} || Base.isvarargtype(P)) && _has_julias(P), D.parameters) && return true
    D isa DataType && !_ours_or_julias(parentmodule(D)) && isstructtype(D) && !isabstracttype(D) && any(_is_julias_array, fieldtypes(D))
end
# Of its type: a package that gives `parentmodule` a method for a function of its own would undo
# what Julia has compiled of a preparation.
_module_of(@nospecialize(f::Function)) = parentmodule(typeof(f))
_ours_or_julias(m::Module) = m === (@__MODULE__) || m === ProceduresDevice || Emission.is_internal_module(m)

# --- the functions that a kernel calls --------------------------------------------------

# A function that a kernel has from around it, as with `bindings = (; f = scaled)`, is a
# value that its code reads under a name of its own. In a slot the function itself stands
# there, by its name in its module where it has one, so that the code is that of a kernel
# which calls `scaled`. One that holds values stays a value, and so does one whose name
# the code also gives to something else.
_stands_for_itself(f) = f isa Function && Base.issingletontype(typeof(f))
function _function_in_place(f)
    mod, name = parentmodule(f), nameof(f)
    value = _global_value(mod, name)
    value !== nothing && something(value) === f && _global_isconst(mod, name) ? GlobalRef(mod, name) : f
end
# In the source of a step, with what is left of the values `captured`.
function _functions_in_place(source, captured, known)
    held = Dict{Symbol,Any}(name => _function_in_place(f) for (name, f) in pairs(captured)
        if _stands_for_itself(f) && _form_in(f, nothing, known) === nothing)
    isempty(held) && return source, captured
    foreach(name -> delete!(held, name), _kernel_binders!(Symbol[], source, true))
    _kernel_rename_reads(source, held), NamedTuple{Tuple(name for name in keys(captured) if !haskey(held, name))}(captured)
end
# In a kernel's own code, where a `let` gives such a value its name (`_inline_source_form`).
function _functions_in_place(code, constants)
    held, times = Dict{Symbol,Any}(), Dict{Symbol,Int}()
    _found_in(code) do ex
        ex.head === :let && for b in _bindings(ex.args[1])
            f = _function_read(b, constants)
            f === nothing || (held[b.args[1]] = _function_in_place(f); times[b.args[1]] = get(times, b.args[1], 0) + 1)
        end
        false
    end
    isempty(held) && return code
    bound = _kernel_binders!(Symbol[], code, true)
    filter!(((name, _),) -> count(==(name), bound) == times[name], held)
    given(b) = Meta.isexpr(b, :(=), 2) && b.args[1] isa Symbol && haskey(held, b.args[1])
    without(ex) = !(ex isa Expr) || ex.head in (:quote, :inert) ? ex :
        ex.head === :let ? Expr(:let, Expr(:block, map(without, filter(!given, _bindings(ex.args[1])))...), without(ex.args[2])) :
        Expr(ex.head, map(without, ex.args)...)
    _kernel_rename_reads(without(code), held)
end
# The function that `name = getfield(__constants__[k], :f)` reads, or `nothing`.
function _function_read(b, constants)
    Meta.isexpr(b, :(=), 2) && b.args[1] isa Symbol && Meta.isexpr(b.args[2], :call, 3) || return nothing
    slot = _constant_slot(b.args[2].args[2])
    slot !== nothing && _inline_capture_read(b.args[2], slot) || return nothing
    value = getfield(constants[slot], b.args[2].args[3].value)
    _stands_for_itself(value) ? value : nothing
end

# The function that a call in this code names and that has code for the arena, or `nothing`.
function _traced_call(ex, around::_Surroundings)
    Meta.isexpr(ex, :call) && !any(a -> Meta.isexpr(a, (:parameters, :kw)), ex.args) || return nothing
    _traced_by_name(ex.args[1], around)
end
# Whether a call gives a function something that needs Julia's own arrays: a function that
# does, or a type that names a `Vector`. In a `@traceable` function that has code none does.
_gives_julias(args, around) = any(args) do a
    value = a isa Symbol && a in around.scope ? nothing : _value_named(a, around.mod)
    value isa Type ? _has_julias(value) : _needs_julias(value, true, around.known)
end
function _traced_by_name(name, around)
    f = name isa Symbol && name in around.scope ? nothing : _function_named(name, around.mod)
    f === nothing || f isa _Fill ? nothing : _traced(f, around.known)
end
_function_named(f, mod) = (value = _value_named(f, mod); value isa Function ? value : nothing)
# An argument of a call that runs its functions at once: one of a kernel's module, by its
# name, or one that is written there.
function _runs(a, go, around)
    t = _traced_by_name(a, around)
    t === nothing ? _lifted(go(a), around) : Expr(:call, GlobalRef(@__MODULE__, :_bound_traced), _ARENA, _reads_traced(around, t), a)
end

# `f` with those of its methods that need the arena, or `nothing` where none does.
_traced(@nospecialize(f), known::IdDict{Any,Any}) = _looked_at(f, known).taken
# With `julias`, `f` needs Julia's own arrays, and with it the code that calls it: a marked
# method has no code for the arena, but makes arrays or takes a `Vector` only. `marked` are
# the signatures of its marked methods. The code is that of now: a method that is defined
# again later has another in the next preparation.
function _looked_at(@nospecialize(f), known::IdDict{Any,Any})
    haskey(known, f) && return known[f]
    methods = _sources_of(f, known).methods
    # A plain function can be called both on a whole array and on numbers, for
    # example by `map`. Check the actual arguments before asking for Julia's arrays.
    if isempty(methods) && _lowered_asks(f, known)
        plain = collect(Base.methods(f))
        signatures = Any[m.sig for m in plain]
        views = get(known, :plain_views, ())
        guarded = Tuple(_plain_array_method(f, m, known) for m in plain if !(m in views))
        return known[f] = (; julias = false, marked = Any[], taken = _TracedFunction(f, guarded, signatures))
    end
    state(g, julias, code = ()) = (; julias, marked = Any[m.signature for m in _sources_of(g, known).methods], taken = _with_code(g, julias, code, _sources_of(g, known).signatures))
    circle = isempty(methods) ? Any[] : _circle(f, known)
    if !isempty(circle)
        # Functions that call each other, or one that calls itself, have no code for the
        # arena. If one of them needs some, all are Julia's.
        foreach(g -> known[g] = state(g, false), circle)
        level = _level_of(f, known)
        if level > 0
            foreach(g -> known[g] = state(g, true, Tuple(map(m -> _asking_method(m, level), _sources_of(g, known).methods))), circle)
            return known[f]
        end
        julias = any(g -> any(m -> _calls_julias(m, known) || _wants_code(m) || _calls_traced(m, known), _sources_of(g, known).methods), circle)
        foreach(g -> known[g] = state(g, julias), circle)
        return known[f]
    end
    known[f] = state(f, !isempty(methods))
    found = Any[_traced_method(m, known) for m in methods]
    known[f] = state(f, any(m -> m === :julias, found), Tuple(filter(m -> m isa _TracedMethod, found)))
end
# A more specific method can do arithmetic on a Vector where the general
# method does something else. Keep its loop and run it for that exact call.
# Leave questions about the representation and further user calls to Julia.
function _plain_array_method(@nospecialize(f), method, known)
    S = method.sig
    guard = _TracedMethod{S,0}(_Unmarked())
    Base.issingletontype(typeof(f)) && isconcretetype(S) && !Base.hasgenerator(method) || return guard
    types = Base.tail(fieldtypes(S))
    any(T -> T <: Array, types) && all(T -> T <: Union{Number,Array{<:Number}}, types) || return guard
    named = _lowered_names(method)
    (_type_question(named, typeof(f)) || _writes_state(named, typeof(f)) || any(_user_function, named)) && return guard
    any(x -> (_made_callable(x) || x isa Method) && _in_methods(_type_question, x, known), named) && return guard
    source = _lowered_source(f, types; loops = true)
    source isa Tuple && last(source) === nothing || return guard
    names, body, mod, _ = source
    m = _device_source(names, body, mod, S, Symbol[], false, nothing, S)
    traced = _traced_method(m, known)
    traced isa _TracedMethod ? traced : guard
end
# Without code, a function that takes a `Vector` only is here for the message that a kernel
# gets which gives it another array (`_method_called`).
_with_code(f, julias, code, signatures) = isempty(code) && !(julias && any(_only_julias, signatures)) ? nothing : _TracedFunction(f, code, signatures)
# The marked methods of `f` with their sources, and the signatures of all its methods. Those with
# keywords are in a register of their own.
function _sources_of(@nospecialize(f), known, register = _traceable_source)
    all_sources = get!(() -> IdDict{Any,Any}(), known, register)
    get!(all_sources, f) do
        records, found = _recorded_sources(f, register), Any[]
        isempty(records) && return (; methods = found, signatures = Any[])
        all_methods, results = collect(methods(f)), _recorded_sources(f, _traceable_result)
        # A record that is older than its method belongs to one that this has replaced.
        is_now(record) = (k = findfirst(m -> m.sig == record.source[4], all_methods); k !== nothing && all_methods[k].primary_world <= record.world)
        for record in records
            is_now(record) || continue
            names, body, mod, signature, parameters, more = record.source
            if register === _traceable_keyword_source
                # A default can ask, too.
                names = (names..., (n for d in record.source[7] for n in _parameters(d))...)
                body = Expr(:block, (d.args[2] for d in record.source[7] if Meta.isexpr(d, :kw, 2))..., body)
            end
            given = parameters isa NamedTuple ? collect(Symbol, keys(parameters)) : Symbol[]
            result = findfirst(r -> r.source[4] == signature && is_now(r), results)
            push!(found, _device_source(names, body, mod, signature, given, more, result === nothing ? nothing : results[result].source[2]))
        end
        (; methods = found, signatures = Any[m.sig for m in all_methods])
    end
end
_with_keywords(@nospecialize(f), known) = _sources_of(f, known, _traceable_keyword_source).methods
_all_methods(@nospecialize(f), known) = Any[_sources_of(f, known).methods; _with_keywords(f, known)]
function _device_source(names, body, mod, signature, given, more, result, call = nothing)
    body = _plain_macros(_record_types(body, mod))
    read = _read_source(body, mod, names, given, signature)
    (; names, body, mod, signature, given, more, result, read, call)
end

# Only a source emitter asks providers or reads a method's lowered code.
# Resolve both before building the arena code, with the types at a call,
# which even a single method such as f(x) need not declare. The generated dispatch
# below then reads only this preparation's code, never the mutable registry.
function _device_source_callees(p, externals)
    ProceduresDevice._device_callees((c, calls) -> _device_source_callee(c, calls, externals), p)
end
function _device_source_callee(c::Procedures.Mapped, calls, externals)
    Procedures.MappedFunction(_device_source_callee(c.callee, ProceduresDevice._calls_of_a_slice(c, calls), externals), c.mapped)
end
function _device_source_callee(c, calls, externals)
    f = c isa KernelCallee ? c : Procedures.callable(c, externals)
    f isa KernelSpec && (f = KernelCallee(f))
    f isa Union{Function,PreparedKernel,KernelCallee} || return ProceduresDevice.device_callee(c, externals, calls)
    known = IdDict{Any,Any}()
    seen = (calls = Set{Type}(), lowered = Set{Type}(), plain = Set{Type}(), active = Base.IdSet{Any}(),
        sites = Tuple{Core.CodeInfo,Int}[])
    if f isa Function
        for types in calls
            _device_source_call!(known, seen, typeof(f), types)
        end
        _left(known) === nothing || return ProceduresDevice.OnJulias(f, _left(known))
    else
        _device_source_kernel!(known, seen, _device_prepared(f), calls)
        known[:calls] = calls
    end
    _device_binding(f, _with_called!(known, c))
end
function _device_source_kernel!(known, seen, k::PreparedKernel, calls)
    # Most kernels call only Julia and ReactiveKernels. No method of the
    # author's can need a different array signature in that case.
    no_providers = Base.@lock _SOURCE_PROVIDERS_LOCK isempty(_SOURCE_PROVIDERS)
    no_providers && _found_at(_names_helper, k) === nothing && return
    # The type of a call names a derivative rule, but not the plan of its loops.
    foreach(f -> f isa _MathRule && (_rules_by_type(known)[typeof(f)] = f), k.callables)
    native = _native_generated_function(_compile_as_written(_device_ast(k)))
    GC.@preserve native for types in calls
        signature = Base.signature_type(RuntimeGeneratedFunctions.generated_callfunc,
            (typeof(native), typeof(k.constants), typeof(k.callables), types...))
        _device_source_calls!(known, seen, signature)
    end
end
function _names_helper(ex, value)
    Meta.isexpr(ex, (:call, :block)) && return false
    f = ex isa Function ? ex : value(ex)
    f isa Function && !_ours_or_julias(_module_of(f))
end
_rules_by_type(known) = get!(() -> IdDict{Any,Any}(), known, _rules_by_type)

# Read the calls before Julia inlines them. In particular a loop body is
# visible even when the example input is empty. In a method the translator
# cannot rewrite, check dispatch without requesting any sources.
function _device_source_calls!(known, seen, signature; supplied = false, plain = false)
    entries = _code_typed_by_type(signature; optimize = false)
    length(entries) == 1 || return false
    code = first(only(entries))
    code isa Core.CodeInfo || return false
    lowered = false
    for (i, stmt) in pairs(code.code)
        ex = Meta.isexpr(stmt, :(=)) ? stmt.args[2] : stmt
        Meta.isexpr(ex, :call) || continue
        inferred(x) = Core.Compiler.widenconst(_pr_ir_value(code, x))
        callee = _pr_ir_value(code, first(ex.args))
        F = Core.Compiler.widenconst(callee)
        if F isa DataType && F <: _MathRule
            plain && continue
            rule = callee isa Core.Const ? callee.val : get(_rules_by_type(known), F, nothing)
            types = Any[inferred(x) for x in @view ex.args[2:end]]
            known_types = all(T -> T isa Type && isconcretetype(T), types)
            if rule !== nothing && known_types && !(Tuple{F,types...} in seen.calls)
                push!(seen.calls, Tuple{F,types...})
                _device_source_kernel!(known, seen, _rule_kernel(rule, known), (types,))
            end
            continue
        end
        F isa DataType && F <: Function && (F <: _KernelSource || !_ours_or_julias(parentmodule(F))) || continue
        makes = supplied && inferred(Core.SSAValue(i)) <: Array
        types = Any[inferred(x) for x in @view ex.args[2:end]]
        all(T -> T isa Type && isconcretetype(T), types) || continue
        push!(seen.sites, (code, i))
        if plain
            _check_plain_call!(known, seen, F, types)
        else
            _device_source_call!(known, seen, F, types, makes)
        end
        pop!(seen.sites)
        # A different call of the same function may still use ordinary dispatch.
        lowered |= Tuple{F,types...} in seen.lowered
    end
    lowered
end
# For a diagnostic only. These are native calls, before item status
# returns exist. A conditional that rejoins before the call does not
# give the caller a way to return a value without it.
function _can_skip_call(site)
    code, at = site
    pending, visited = Int[1], BitSet()
    while !isempty(pending)
        i = pop!(pending)
        (i == at || i in visited || !checkbounds(Bool, code.code, i)) && continue
        push!(visited, i)
        st = code.code[i]
        if st isa Core.ReturnNode
            isdefined(st, :val) && _pr_ir_value(code, st.val) !== Union{} && return true
        elseif st isa Core.GotoNode
            push!(pending, st.label)
        else
            Meta.isexpr(st, :call) && code.ssavaluetypes[i] === Union{} && continue
            st isa Core.GotoIfNot && push!(pending, st.dest)
            push!(pending, i + 1)
        end
    end
    false
end
# If a caller stays as written, so do all its calls. A broader overload
# can then give a number of its own. No missing method remains in the
# shader's code to diagnose. Check this call with the original types.
function _check_plain_call!(known, seen, F, types)
    Base.issingletontype(F) && any(T -> T <: AbstractArray, types) || return
    call = Tuple{F,types...}
    call in seen.plain && return
    push!(seen.plain, call)
    selected = Base._which(call; raise = false)
    selected === nothing && return
    f = F.instance
    method = selected.method
    view = any(T -> T <: SubArray, types)
    if view || _only_julias(method.sig)
        in_storage = _storage_call(f, types)
        if any(m -> m !== method && typeintersect(in_storage, m.sig) !== Union{} &&
                (!(in_storage <: method.sig) || !Base.morespecific(method.sig, m.sig)), methods(f))
            return _leave!(known, string("the call to `", nameof(f), "` with ", join(types, ", "),
                " could reach a different method with an item's arrays"))
        end
        view && _plain_view!(known, f, method, types)
        # A handler in a plain method guards its whole caller. Record
        # the missing call here, before that guard hides it in the item.
        if typeintersect(in_storage, method.sig) === Union{} && any(_lowered_handler, _lowered_names(method))
            name = string("`", nameof(f), "`")
            what = any(_can_skip_call, seen.sites) ? "the branch that calls $name" : "$name takes no others, and is called"
            return _leave!(known, string(what, " with arguments of the types ", join(types, ", ")))
        end
    end
    _follow_device_calls!(known, seen, f, call; plain = true)
    nothing
end
# Only omit a guard for a whole method if changing the parent, indices
# or stride of any view cannot change dispatch anywhere in its signature.
# Keep the other methods guarded, including those that inspect a parent.
function _plain_view!(known, f, method, types)
    all(T -> T <: Union{Number,SubArray}, types) || return
    broad(T) = T <: SubArray ? SubArray{eltype(T),ndims(T)} : T
    S = Tuple{typeof(f),map(broad, types)...}
    S == method.sig && !Base.hasgenerator(method) && isdefined(method, :source) && method.source !== nothing || return
    all(m -> m === method || typeintersect(S, m.sig) === Union{} || Base.morespecific(S, m.sig), methods(f)) || return
    named = _lowered_names(method)
    (_type_question(named, typeof(f)) || _writes_state(named, typeof(f)) || any(_user_function, named)) && return
    any(x -> (_made_callable(x) || x isa Method) && _in_methods(_type_question, x, known), named) && return
    push!(get!(() -> Base.IdSet{Any}(), known, :plain_views), method)
end
# A union can name a Vector in one arm and take the item's array in the
# other. Test the signatures with the types that stand for these arrays.
function _storage_call(f, types)
    function stored(T)
        T <: AbstractArray && _has_julias(T) || return T
        E, N = eltype(T), ndims(T)
        T <: Union{Array,BitArray} && return ProceduresDevice._AsArray{E,N}
        # A view of an Array in Julia can have an arena array for its parent.
        T <: SubArray && return SubArray{E,N,<:ProceduresDevice.DeviceArray}
        T <: Union{Base.ReshapedArray,PermutedDimsArray} && return ProceduresDevice._Viewed{E,N}
        AbstractArray{E,N}
    end
    Tuple{typeof(f),map(stored, types)...}
end
function _follow_device_calls!(known, seen, f, call; plain = false)
    f in seen.active && return false
    push!(seen.active, f)
    try
        _device_source_calls!(known, seen, call; plain)
    finally
        delete!(seen.active, f)
    end
end
# A package may spell an allocation in its supplied body through a dispatcher,
# e.g. make(::Val{:vector}, x, n) = fill(x, n). Accept only a direct call of a
# known constructor with the wrapper's arguments or numbers. The call still
# evaluates every argument of the wrapper once, including the dispatch tags.
function _forwarded_allocation(f, types)
    source = _lowered_source(f, types)
    source isa Tuple || return nothing
    names, body, mod, trailing = source
    trailing === nothing && Meta.isexpr(body, :call) || return nothing
    maker = first(body.args)
    _identical_in(maker, (fill, zeros, ones)) || return nothing
    args = @view body.args[2:end]
    all(a -> a isa Number || a isa Symbol && a in names, args) || return nothing
    (names, Expr(:call, GlobalRef(Base, nameof(maker)), args...), mod)
end
# A positional call can select a method for an Array that an array of the
# arena would miss. Read that method, and the functions through which it
# was called, with Julia's original argument types. An ordinary helper
# that reaches no such call keeps its original code.
function _device_lowered_method!(known, seen, f, types, signature, call)
    any(T -> T <: AbstractArray, types) || return nothing
    plain() = _check_plain_call!(known, seen, typeof(f), types)
    # An arena array of Bool can stand for either a BitArray or an Array.
    any(T -> T <: Array, types) || return plain()
    any(T -> T <: AbstractArray && eltype(T) === Bool, types) && return plain()
    f in seen.active && return plain()
    source = _lowered_source(f, types)
    source isa Tuple || return plain()
    names, body, mod, trailing = source
    trailing === nothing && length(names) == length(types) || return plain()
    m = _device_source(names, body, mod, signature, Symbol[], false, nothing, call)
    needed = _only_julias(signature)
    isempty(_called_by(m)) || (needed |= _follow_device_calls!(known, seen, f, call))
    needed || return nothing
    push!(seen.lowered, call)
    m
end
function _device_source_call!(known, seen, F, types, makes = false)
    all(T -> T isa Type && isconcretetype(T), types) || return
    call = Tuple{F,types...}
    call in seen.calls && return
    push!(seen.calls, call)
    F <: _KernelSource && return _device_source_calls!(known, seen, call)
    Base.issingletontype(F) && !_ours_or_julias(parentmodule(F)) || return
    f = F.instance
    selected = Base._which(call; raise = false)
    selected === nothing && return
    signature = selected.method.sig
    sources = _sources_of(f, known)
    recorded = findfirst(m -> m.signature == signature && m.call === nothing, sources.methods)
    if recorded === nothing
        source = _provided_source(f, types)
        source === nothing && makes && (source = _forwarded_allocation(f, types))
        if source === nothing
            m = _device_lowered_method!(known, seen, f, types, signature, call)
            m === nothing && return
        else
            # A source with keyword formals needs a keyword sorter, which the
            # arena translator does not build.
            length(source) == 3 || return _check_plain_call!(known, seen, F, types)
            m = _device_source(source..., signature, Symbol[], false, nothing, call)
        end
        isempty(sources.signatures) && append!(sources.signatures, (method.sig for method in methods(f)))
        push!(sources.methods, m)
        source === nothing && return  # already followed its native calls
    else
        m = sources.methods[recorded]
    end
    any(u -> first(u) isa Function && !_ours_or_julias(parentmodule(first(u))), m.read.uses) || return
    # A provider may spell a nested call differently from the native method.
    # A recursive group has no arena code.
    isempty(_circle(f, known)) || return
    if recorded === nothing
        body = _helper_record(m.names, _native_body(m), m.mod, (;))
        GC.@preserve body _device_source_calls!(known, seen, Tuple{typeof(body),types...}; supplied = true)
    else
        _device_source_calls!(known, seen, call)
    end
end

# Whether each comprehension that a kernel can come to, with arguments of one of
# these lists of types, is proven to have entries without an array. This reads the
# types that Julia infers for the kernel as written, before it inlines the calls.
# Only the code of the kernel and of others' functions has a form for the arena, so
# only that is read. A call that hands such a function to one of Julia's or of this
# package, or whose method is not certain, leaves it open.
function _collects_plain_data(k::PreparedKernel, calls, known, seen = Set{Type}())
    isempty(calls) && return false
    foreach(f -> f isa _MathRule && (_rules_by_type(known)[typeof(f)] = f), k.callables)
    native = _native_generated_function(_compile_as_written(_device_ast(k)))
    GC.@preserve native all(calls) do types
        all(_is_certain, types) && _collects_plain_data(Base.signature_type(RuntimeGeneratedFunctions.generated_callfunc,
            (typeof(native), typeof(k.constants), typeof(k.callables), types...)), known, seen)
    end
end
_is_certain(@nospecialize(T)) = T isa DataType && (isconcretetype(T) || T <: Type && !Base.has_free_typevars(T))
_others_function(@nospecialize(T)) = T isa DataType && T <: Function && (T <: _KernelSource || !_ours_or_julias(parentmodule(T)))
# Whether a value of type `T` is or can hold such a function. A type is none.
_holds_others_function(@nospecialize(T)) = Base.isvarargtype(T) ? _holds_others_function(Base.unwrapva(T)) : T isa TypeVar ? _holds_others_function(T.ub) :
    T isa Union ? any(_holds_others_function, Base.uniontypes(T)) : T isa UnionAll ? _holds_others_function(Base.unwrap_unionall(T)) :
    T isa DataType && !(T <: Type) && (_others_function(T) || !isconcretetype(T) && typeintersect(T, Function) !== Union{} ||
        any(P -> (P isa Union{Type,TypeVar} || Base.isvarargtype(P)) && _holds_others_function(P), T.parameters))
# Whether a call only moves its arguments or asks for their type, as a `_KernelSource` does
# before it calls its function, so that it runs none of them. A generator runs its function
# where something takes the generator.
function _only_moves(@nospecialize(callee), types)
    callee isa Core.Const || return false
    f = callee.val
    any(g -> f === g, (getfield, tuple, ===, isa, typeof, Core.Typeof, typeassert, Core.apply_type, Core.svec, isdefined, getproperty, Base.Generator)) ||
        any(g -> f === g, (getindex, iterate, Base.indexed_iterate)) && !isempty(types) && first(types) <: Union{Tuple,NamedTuple,Array}
end
# Whether a call reaches only methods of Julia or of this package.
function _in_our_methods(@nospecialize(F), types)
    F <: Core.Builtin && return true
    found = Base._methods_by_ftype(Tuple{F,types...}, -1, Base.get_world_counter())
    found !== nothing && all(m -> _ours_or_julias(m.method.module), found)
end
_is_plain_list(@nospecialize(A)) = A isa DataType && A <: Array && isconcretetype(A) && isbitstype(eltype(A))
function _collects_plain_data(signature::Type, known, seen)
    signature in seen && return true
    push!(seen, signature)
    entries = _code_typed_by_type(signature; optimize = false)
    length(entries) == 1 && first(only(entries)) isa Core.CodeInfo || return false
    code = first(only(entries))
    for (i, stmt) in pairs(code.code)
        ex = Meta.isexpr(stmt, :(=)) ? stmt.args[2] : stmt
        Meta.isexpr(ex, :new_opaque_closure) && return false
        Meta.isexpr(ex, :call) || continue
        inferred(x) = Core.Compiler.widenconst(_pr_ir_value(code, x))
        callee, types = _pr_ir_value(code, first(ex.args)), Any[inferred(x) for x in @view ex.args[2:end]]
        F, made = Core.Compiler.widenconst(callee), inferred(Core.SSAValue(i))
        plain = if callee isa Core.Const && callee.val === collect && !isempty(types) && last(types) <: Base.Generator
            _is_plain_list(made) && _runs_plain_data(last(types), known, seen)
        elseif callee isa Core.Const && callee.val === Base._array_for
            # `T[f(x) for x in xs]` is written out as a loop that fills this array.
            _is_plain_list(made)
        elseif F isa DataType && F <: _MathRule
            rule = callee isa Core.Const ? callee.val : get(_rules_by_type(known), F, nothing)
            rule !== nothing && _collects_plain_data(_rule_kernel(rule, known), (types,), known, seen)
        elseif _others_function(F)
            all(_is_certain, types) && _collects_plain_data(Tuple{F,types...}, known, seen)
        elseif !(callee isa Core.Const || _is_certain(F))
            false
        elseif !(F <: Type) && !_in_our_methods(F, types)
            all(_is_certain, types) && _collects_plain_data(Tuple{F,types...}, known, seen)
        else
            _only_moves(callee, types) || !_holds_others_function(F) && !any(_holds_others_function, types)
        end
        plain || return false
    end
    true
end
# What a generator runs for each entry. The iterator can be another generator, as in
# `[y for y in (f(x) for x in xs)]`, whose function runs here too.
function _runs_plain_data(@nospecialize(G), known, seen)
    isconcretetype(G) || return false
    I, F = G.parameters
    _holds_others_function(I) && return false
    _others_function(F) || return !_holds_others_function(F)
    entry = eltype(I)
    _is_certain(entry) && _collects_plain_data(Tuple{F,entry}, known, seen)
end

# The functions that the source of `f` names, and those that theirs do; and those of them
# that come back to `f`.
function _reached(@nospecialize(f), known, methods_of = (g, known) -> _sources_of(g, known).methods)
    found, open = Base.IdSet{Any}(), Any[f]
    while !isempty(open)
        for m in methods_of(pop!(open), known), (g, _) in m.read.uses
            g isa Function && !(g in found) && !_ours_or_julias(_module_of(g)) && (push!(found, g); push!(open, g))
        end
    end
    found
end
_circle(@nospecialize(f), known) = (reached = _reached(f, known); f in reached ? Any[g for g in reached if f in _reached(g, known)] : Any[])
_calls_julias(m, known) = m.read.julias || any(use -> _needs_julias(use..., known), m.read.uses)
_calls_traced(m, known) = any(((g, _),) -> g isa Function && !_ours_or_julias(_module_of(g)) && _traced(g, known) !== nothing, m.read.uses)
# Whether a method makes arrays or declares some.
_wants_code(m, body = _native_body(m)) = _names_array(m.result, m.mod) || _makes_arrays(body, _type_names(body, m.mod, m.given, m.names)) || _calls_fill(body, m.mod) || _calls_one_of(body) || _takes_julias(body, m.mod) || _only_julias(m.signature)
_native_body(m) = _kernel_native_body(m.body, m.mod, Set{Symbol}([collect(Symbol, m.names); m.given]))
# In place of the code of a method that asks for a type and has no code for the arena: with an
# array of one it needs Julia's own.
struct _AsksFor{Entries} end
struct _Unmarked end
_name_count(m) = m.more ? -length(m.names) : length(m.names)
_asking_method(m, level) = (asks = _AsksFor{level == 1}(); _TracedMethod{m.signature,_name_count(m)}(asks, m.call))
# What a method asks where its code stays as it is: 0 nothing, 1 the type of the entries of an
# array, 2 more. And with all marked functions that it reaches.
_own_level(m, body = _native_body(m)) = _method_left(m, body, _type_variables!(Any[], m.signature)) || any(((g, _),) -> _takes_both(g), m.read.uses) ? 2 : Int(_method_asks(m, body))
# Whether a function has a method for an `Array` and another one that takes it too, which a plain
# call with an array of the arena reaches in place of the first.
function _takes_both(@nospecialize(f), has = _has_julias)
    f isa Function && !_ours_or_julias(_module_of(f)) || return false
    _different_methods(Any[m.sig for m in methods(f)], has)
end
function _different_methods(signatures, has; callable = false)
    differs(specific) = any(S -> specific(S) && any(O -> !specific(O) && typeintersect(S, O) !== Union{}, signatures), signatures)
    differs(S -> _only_julias(S, has)) || callable && differs(S -> has(first(Base.unwrap_unionall(S).parameters)))
end
_level(m, known) = maximum(g -> _level_of(g, known), _called_by(m); init = _own_level(m))
_called_by(m) = Any[g for (g, _) in m.read.uses if g isa Function && !_ours_or_julias(_module_of(g))]
function _level_of(@nospecialize(f), known)
    levels = get!(() -> IdDict{Any,Int}(), known, _own_level)
    get!(levels, f) do
        _lowered_asks(f, known) ? 2 : maximum(g -> maximum(_own_level, _all_methods(g, known); init = 0), push!(_reached(f, known, _all_methods), f))
    end
end
# Whether this names a marked function that asks for a type, or that calls one that does. That
# of the entries of an array (level 1) is the same in a slot, unless the array is a list.
_names_asking(known, level = 2) = (ex, value) -> !Meta.isexpr(ex, (:call, :block)) &&
    (Meta.isexpr(ex, :macrocall) && _user_function(value(ex.args[1])) || _asks_by_name(ex isa Function ? ex : value(ex), known, level))
_asks_by_name(x::Union{Tuple,NamedTuple}, known, level) = any(f -> _asks_by_name(f, known, level), x)
_asks_by_name(@nospecialize(f), known, level) = f isa Function ? _user_function(f) && _level_of(f, known) >= level : _lowered_asks(f, known)
# Whether this names a marked function that tells another kind of array from an `Array`, or that
# calls one that does: a question only beside data of such a kind.
_names_telling_kind(known) = (ex, value) -> !Meta.isexpr(ex, (:call, :block)) && _tells_kind_by_name(ex isa Function ? ex : value(ex), known)
_tells_kind_by_name(x::Union{Tuple,NamedTuple}, known) = any(f -> _tells_kind_by_name(f, known), x)
function _tells_kind_by_name(@nospecialize(f), known)
    f isa Function && !(f isa _Fill) && !_ours_or_julias(_module_of(f)) || return false
    get!(get!(() -> IdDict{Any,Bool}(), known, _tells_kind_by_name), f) do
        any(push!(_reached(f, known, _all_methods), f)) do g
            _takes_both(g, _has_kind) || any(m -> _found_in_code(_tells_kind, _native_body(m), m.mod, Set{Symbol}((m.names..., m.given...))) !== nothing, _all_methods(g, known))
        end
    end
end
# The mention of such a function that code for the arena has left as it was, as in `f(; x = q)` and
# `g(f, q)`: there it runs as in Julia, on what the slot has.
_still_asks(code, mod, own, captures, known) = _found_in_code(_names_asking(known), _without_traced(code), mod, own, captures)
function _without_traced(ex)
    ex isa Expr || return ex
    if Meta.isexpr(ex, :call) && !isempty(ex.args)
        if any(f -> ex.args[1] == GlobalRef(@__MODULE__, f), (:_call_traced, :_bound_traced))
            return Expr(:call, ex.args[1:3]..., nothing, map(_without_traced, ex.args[5:end])...)
        end
        # julias_applicable checks the method table with Julia's types.
        # It never calls the named function. Still scan all computations.
        if ex.args[1] == GlobalRef(ProceduresDevice, :julias_applicable) && length(ex.args) >= 2 &&
                (ex.args[2] isa Union{Symbol,GlobalRef,Function} || ex.args[2] isa QuoteNode && ex.args[2].value isa Function)
            return Expr(:call, ex.args[1], nothing, map(_without_traced, ex.args[3:end])...)
        end
    end
    Expr(ex.head, map(_without_traced, ex.args)...)
end
# The code of a kernel without the functions that a call hands on where no array of the slot can
# come to them. Julia never stores an array inline, so there is none in a call whose arguments all
# are of types that it stores so (`isbitstype`), as in `f(loggamma, 8.5, 0.5)`. An array that `f`
# makes itself is Julia's own, unless `f` has code for the slot: there the same has to hold for
# each call that gets the function. `known[:calls]` are the types of the kernel's arguments, where
# the procedure has said them.
function _without_plain_calls(code, k::PreparedKernel, known)
    # The code is a function itself; one within it has calls that Julia's code for the kernel does not show.
    haskey(known, :calls) && !_found_in(_runs_later, code.args[2]) || return code
    typed = _typed_kernel_calls(k, known[:calls])
    function stays(callee, handed)
        calls = filter(types -> first(types) === typeof(callee), typed)
        !isempty(calls) && all(types -> _gets_no_array(typeof(handed), types, known), calls)
    end
    function go(ex)
        ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
        at = Meta.isexpr(ex, :call) && !any(a -> Meta.isexpr(a, (:parameters, :kw, :...)), ex.args) ? (ex.args[1] == GlobalRef(@__MODULE__, :_call_traced) ? 4 : 1) : 0
        callee = at == 0 ? nothing : _value_named(ex.args[at], nothing)
        plain(n, a) = callee isa Function && n > at && (f = _value_named(a, nothing); f isa Function && Base.issingletontype(typeof(f)) && stays(callee, f))
        Expr(ex.head, (plain(n, a) ? nothing : go(a) for (n, a) in enumerate(ex.args))...)
    end
    go(code)
end
# The calls in the code of a kernel as Julia types them before it inlines one: for each the types
# of the function and its arguments, and last that of the result.
function _typed_kernel_calls(k, calls)
    native = _native_generated_function(_compile_as_written(_device_ast(k)))
    GC.@preserve native reduce(vcat, (_typed_calls(Base.signature_type(RuntimeGeneratedFunctions.generated_callfunc,
        (typeof(native), typeof(k.constants), typeof(k.callables), types...))) for types in calls); init = Any[])
end
function _typed_calls(signature)
    entries = _code_typed_by_type(signature; optimize = false)
    code = length(entries) == 1 ? first(only(entries)) : nothing
    # What Julia does not show could be anything.
    code isa Core.CodeInfo || return Any[Any[Any, Any]]
    inferred(x) = Core.Compiler.widenconst(_pr_ir_value(code, x))
    calls = Any[]
    for (i, stmt) in pairs(code.code)
        ex = Meta.isexpr(stmt, :(=)) ? stmt.args[2] : stmt
        ex isa Expr && ex.head in (:call, :new, :splatnew) && push!(calls, Any[map(inferred, ex.args); inferred(Core.SSAValue(i))])
    end
    calls
end
# Whether a call of these `types` gives a function of the type `F` no array of the slot.
function _gets_no_array(F, types, known, seen = Set{Any}())
    types in seen && return true
    push!(seen, types)
    all(T -> isbitstype(T) && !ProceduresDevice._names_ours(T), types) && last(types) <: Number || return false
    G, handed = first(types), _function_types!(Any[], Tuple{types[2:end-1]...})
    # What runs as in Julia: `F` that is given no function, and a function without code for the slot
    # that is given no other than `F`. Any other could have such code, also one that is written there.
    (G === F ? isempty(handed) : handed == [F] && _is_global(G) && _traced_function(G.instance, known) === nothing) && return true
    all(inner -> !any(T -> _can_be(F, T), inner) || _gets_no_array(F, inner, known, seen), _typed_calls(Tuple{types[1:end-1]...}))
end
# The types of the functions that a value of the type `T` is or holds, as far as `T` says.
function _function_types!(found, @nospecialize(T))
    T <: Function && push!(found, T)
    T isa DataType && foreach(P -> P isa Type && _function_types!(found, P), T.parameters)
    found
end
# Whether this is the type of a function that its module has under its name, not of one written within another.
_is_global(@nospecialize(G)) = G <: Function && Base.issingletontype(G) && _value_named(GlobalRef(parentmodule(G), nameof(G.instance)), nothing) === G.instance
# Whether a value of the type `T` can be one of the type `F` or hold one, as far as `T` says.
_can_be(F, @nospecialize(T)) = F <: T || T isa Union && (_can_be(F, T.a) || _can_be(F, T.b)) || T isa DataType && any(P -> P isa Type && _can_be(F, P), T.parameters)
# With `Entries`, it asks for the type of the entries only, by a name that `where` binds.
@inline _asks_of(::_AsksFor{false}, arguments) = _given_ours(arguments)
@inline _asks_of(::_AsksFor{true}, arguments) = _have_ours(typeof(arguments))
@generated _have_ours(::Type{A}) where {A<:Tuple} = any(T -> T <: Union{AbstractArray,ProceduresDevice.ArrayList} && _in_storage(eltype(T)), fieldtypes(A))
# Whether a method asks for a type, by a function or by a name that `where` binds.
_method_asks(m, body = _native_body(m)) = _found_in_code(_tells_a_type, body, m.mod, Set{Symbol}((m.names..., m.given...))) !== nothing ||
    _names_argument_type(m, body)
_names_argument_type(m, body, names = _all_variables(m.signature)) = (mentioned = _kernel_mentioned_names!(Set{Symbol}(), body); any(T -> T.name in mentioned, names))
_all_variables(signature) = signature isa UnionAll ? [signature.var; _all_variables(signature.body)] : TypeVar[]
# Whether its code, as it stands, asks what has another answer in a slot.
_method_left(m, body, names = _all_variables(m.signature)) = _names_argument_type(m, body, names) ||
    _found_in_code((ex, value) -> _asks_left(ex, value) || _is_for_julias(ex, value), body, m.mod, Set{Symbol}((m.names..., m.given...))) !== nothing
# A method with code for the arena; `nothing` for one that needs none, and `:julias` for one
# that needs Julia's own arrays.
function _traced_method(m, known)
    (; names, mod, given) = m
    body = _native_body(m)
    asks = _method_asks(m, body)
    without_code() = (level = _level(m, known); level > 0 ? _asking_method(m, level) : :julias)
    if _calls_julias(m, known) || _found_in_code(_is_for_julias, body, mod, Set{Symbol}((names..., given...))) !== nothing
        return without_code()
    end
    asks && _holds_question(body) && return _asking_method(m, 2)
    asks && (body = _functions_as_values(_with_answers(body, mod, Set{Symbol}((names..., given...)))))
    asks && _found_in_code(_is_unanswered, body, mod, Set{Symbol}((names..., given...))) !== nothing && return _asking_method(m, 2)
    if m.result !== nothing
        returned = Symbol("#returned")
        body = Expr(:block, Expr(:(=), returned, body), Expr(:call, GlobalRef(@__MODULE__, :_declared_local), m.result, returned))
    end
    held(name) = Symbol("#", name)
    arguments = (_ARENA, map(held, given)..., names...)
    around = _Surroundings(mod, known, body, (arguments..., given...), Tuple(given))
    code = _with_arena_locals(body, _declared_within(Dict{Symbol,Any}(), body, mod), around)
    _still_asks(code, mod, Set{Symbol}((arguments..., given...)), (;), known) === nothing || return _asking_method(m, 2)
    m.call !== nothing || asks || _wants_code(m, body) || !isempty(around.called) || return nothing
    # What `where` binds comes as a type of its own, so that Julia knows it in the code.
    mentioned = _kernel_mentioned_names!(Set{Symbol}(), code)
    lets = Any[Expr(:(=), name, Expr(:call, GlobalRef(@__MODULE__, :_helper_value), held(name))) for name in given if name in mentioned]
    isempty(lets) || (code = Expr(:let, Expr(:block, lets...), code))
    bindings = _traced_bindings(around)
    _lifts(arguments, code, keys(bindings)) || return without_code()
    code = _marked_form(around, _slot_record(arguments, code, mod, bindings))
    _TracedMethod{m.signature,_name_count(m)}(code, m.call, _level(m, known) == 2)
end
# Whether a kernel that stands in the code of a function asks something that has another answer
# in a slot. It has no form of its own there, as it has in the code of a kernel.
_holds_question(ex) = _found_in(ex) do e
    any(((k, a),) -> a isa QuoteNode && !(a.value isa Union{Symbol,Function}) &&
        _found_at(_asks_left, a.value, k == 1 && e.head === :call ? length(e.args) - 1 : nothing) !== nothing, enumerate(e.args))
end
# Whether an argument is declared as an `Array`, which no array of the arena is, or as a
# type that holds some.
_only_julias(signature, has = _has_julias) = any(has, Base.unwrap_unionall(signature).parameters[2:end])

# In place of `f(arguments...)`. The name may be another function's where the code runs.
@inline _call_traced(arena, t::_TracedFunction{F}, f::F, arguments...) where {F} = t(arena, arguments...)
@inline _call_traced(arena, t, f, arguments...) = ProceduresDevice.called(arena, f, arguments...)
@inline _bound_traced(arena, t::_TracedFunction{F}, ::F) where {F} = _BoundToArena(t, arena)
@inline _bound_traced(arena, t, f) = f
@inline function (t::_TracedFunction)(arena, arguments::Vararg{Any,N}) where {N}
    method = _method_called(t, arguments...)
    method === nothing && return ProceduresDevice.called(arena, t.f, arguments...)
    if method.code isa _Unmarked
        _given_ours(arguments) && ProceduresDevice._needs_julias("a plain function asks for a type of an array in an item's storage. To give its code to the kernel, mark that function `@traceable`")
        return ProceduresDevice.called(arena, t.f, arguments...)
    end
    method.code isa _AsksFor && return _asks_of(method.code, arguments) ? _asks_in_storage() : ProceduresDevice.called(arena, t.f, arguments...)
    given = (_type_arguments(t.f, method, arguments...)..., _formals(method, arguments)...)
    # What Base has for a `Vector` only fails for sure with another array. Where a plain call
    # reaches another method than the one that is meant, that one fails here. So does a
    # question that only Julia's own arrays answer.
    _only_fails(method.code, arena, given...) && _reaches_meant(t, arguments...) &&
        return _asks_for_one(method) ? _asks_in_storage() : ProceduresDevice.called(arena, t.f, arguments...)
    marks = ProceduresDevice.mark(arena)
    value = method.code(arena, given...)
    ProceduresDevice.returned(arena, marks, arguments, value)
end
# With the types written out, for Julia to answer this when it compiles the call. Through
# `Base.promote_op`, Julia would take one such question within another for a recursion.
@inline @generated _only_fails(f, arguments...) = :(Core.Compiler.return_type(f, $(Tuple{arguments...})) === Union{})
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, t::_TracedFunction, arguments...) = t(arena, arguments...)
# Over copies of the arguments that the function writes into, as the function itself.
Procedures.by_value(t::_TracedFunction, calls) = _over_copies(t, _owned_function(t.f, calls))
_over_copies(t, f) = t
_over_copies(t, ::_OwnedFunction{Copied}) where {Copied} = _OwnedFunction{Copied,typeof(t)}(t)
# The signature of the method that Julia calls for a tuple type of a function and arguments.
function _signature_called(signatures, called)
    fitting = filter(S -> called <: S, collect(Any, signatures))
    k = findfirst(S -> all(other -> other == S || Base.morespecific(S, other), fitting), fitting)
    k === nothing ? nothing : fitting[k]
end
# Whether the methods that Julia calls and that a plain call reaches are both Julia's own, as for
# `size(A, 1)` of a matrix beside `@traceable Base.size(x::Own)`: a plain call, as without that one.
_both_julias(Added, S, reached) = Added !== nothing && S !== nothing && reached !== nothing &&
    !(S in fieldtypes(Added)) && !(reached in fieldtypes(Added))
_cannot_take(@nospecialize(F), arguments, why = ": mark it `@traceable`, without keyword arguments, defaults, arrays that grow or calls of itself") =
    :(ProceduresDevice._needs_julias($(string("the method of `", F.instance, "` for ", join(map(_stands_for, arguments), ", "),
        " cannot take arrays that stand in an item's storage", why))))
# Whether a plain call with the arena's arrays reaches the method that Julia calls.
@inline @generated _reaches_meant(::_TracedFunction{F,A}, arguments::Vararg{Any,N}) where {F,A,N} =
    _signature_called(fieldtypes(A), Tuple{F,arguments...}) == _signature_called(fieldtypes(A), Tuple{F,map(_stands_for, arguments)...})
# The method that Julia calls with the arrays that the arena's stand for: one that has code
# for the arena, or `nothing` for one of Julia's own that a plain call reaches too. A plain
# call with the arena's arrays that reaches another one would give another value. Of a
# function without any code, only a call that reaches none is stopped.
@inline @generated function _method_called(t::_TracedFunction{F,A,M,G,Added}, arguments::Vararg{Any,N}) where {F,A,M,G,Added,N}
    called = Tuple{F,map(_stands_for, arguments)...}
    S = _signature_called(fieldtypes(A), called)
    k = findfirst(m -> m.parameters[1] == S && m.parameters[4] in (nothing, called), fieldtypes(M))
    # A shared view can satisfy a declaration as an array, but cannot select
    # a method specialized for an Array. Check what Julia would actually see.
    if k !== nothing && fieldtype(M, k).parameters[4] === called
        any(T -> _stands_for(T) !== ProceduresDevice._one_in_julia(T), arguments) && return :(_asks_in_storage())
    end
    k === nothing || return :(getfield(t.methods, $k))
    reached = _signature_called(fieldtypes(A), Tuple{F,arguments...})
    (reached == S || reached !== nothing && isempty(fieldtypes(M)) || _both_julias(Added, S, reached)) && return nothing
    S === nothing ? nothing : _cannot_take(F, arguments)
end
# In place of `f(arguments...)` with something that needs Julia's own arrays: a plain call,
# so that `f` makes those.
@inline @generated function _call_plainly(arena, t::_TracedFunction{F,A,M,G,Added}, f, arguments::Vararg{Any,N}) where {F,A,M,G,Added,N}
    reached, S = (_signature_called(fieldtypes(A), Tuple{F,given...}) for given in (arguments, map(_stands_for, arguments)))
    reached == S || _both_julias(Added, S, reached) ? :(ProceduresDevice.called(arena, f, arguments...)) :
        _cannot_take(F, arguments, " with a function or a type that is for a `Vector`: declare its arrays as `AbstractVector`")
end
# What `where` binds, from the record of that method. (Written as a parameter of a type, a
# signature can lose it.)
@inline _type_arguments(f, ::_TracedMethod, arguments...) = ()
@inline @generated _type_arguments(f::F, ::_TracedMethod{S,K,B,nothing}, arguments::Vararg{Any,N}) where {F,S,K,B,N} =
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
    for d in (ex.head === :local ? ex.args : ex.head === :(=) ? Meta.isexpr(ex.args[1], :tuple) ? ex.args[1].args : ex.args[1:1] : ())
        Meta.isexpr(d, :(::), 2) && d.args[1] isa Symbol && _names_array(d.args[2], mod) && (found[d.args[1]] = d.args[2])
    end
    foreach(a -> _declared_arrays!(found, a, mod), _evaluated(ex))
    found
end
function _names_array(T, mod)
    T isa Type && return _is_julias_array(T)
    Meta.isexpr(T, :curly) && return _names_array(T.args[1], mod) ||
        _last_name(T.args[1]) in (:Tuple, :NamedTuple, :Union) && any(a -> _names_array(a, mod), T.args[2:end])
    T isa GlobalRef || (T isa Symbol || Meta.isexpr(T, :.)) && mod !== nothing || return false
    _is_julias_array(_kernel_resolve_binding(T isa GlobalRef ? T.mod : mod, T))
end
