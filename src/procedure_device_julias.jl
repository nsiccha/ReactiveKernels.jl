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

# The first question of a kernel's code for the type of an array, or `nothing`. With `known`,
# only one that the kernel's form in a slot leaves to the arrays it gets there: a child that
# has a form of its own in that slot (`_form_in`) answers for itself.
function _asks_for_a_type(k::PreparedKernel, known = nothing)
    # What it asks as Julia runs it is known since it was prepared.
    known === nothing && !k.asks && return nothing
    _asks_for_a_type(k.callables, k.lowered_recipes, known)
end
function _asks_for_a_type(@nospecialize(callables::Tuple), @nospecialize(recipes::Tuple), known = nothing)
    types = Dict{Symbol,Any}(v.name => valtype(v) for r in recipes for v in r.inputs)
    held = Dict{Symbol,Symbol}()
    for (f, r) in zip(callables, recipes)
        op = _called_on_copies(r)
        op === nothing || ((f, r) = (op.f, _before_copies(r, op)))
        asks = _asks_in_step(f, r, known, types, held)
        asks === nothing || return asks
        known === nothing && continue
        # Where the code of a step stays as Julia has it, so do the children it calls.
        asks = _asks_in_step(f, r, nothing, types, held)
        asks === nothing || f === nothing || _calls_derivative(_arena_callable(f, r, known)) || return asks
    end
    nothing
end
function _asks_in_step(f, r, known, types, held)
    asks = _question_in(f)
    asks === nothing || return asks
    # The operation of a step that is one call is the function itself.
    one = r.op isa Function && Meta.isexpr(r.source, :call)
    source = one ? Expr(:call, QuoteNode(r.op), r.source.args[2:end]...) : r.source
    mod = one ? (@__MODULE__) : hasproperty(r.op, :mod) ? r.op.mod : nothing
    mod isa Module || return nothing
    # A branch has no callable of its own: its operation holds what it reads.
    captures = merge(_captured(f), hasproperty(r.op, :f) ? _captured(r.op.f) : (;))
    around = _Names(source, mod, captures, types, held)
    own = Set{Symbol}(v.name for v in r.inputs)
    if length(r.outputs) == 1
        v = only(r.outputs)
        held[v.name], T = _type_in(source, own, around), valtype(v) === Any ? _number_type(source, own, around) : nothing
        T === nothing || (types[v.name] = T)
    end
    _asks_in(source, own, around, known)
end
# The same of a child kernel, or anything else that a kernel's code holds as a value and
# calls with `n` arguments. In a branch, a loop or a function a child is an operation, whose
# code has names of its own, or a kernel prepared for that place, where it holds a plate or
# has several results; one with keywords is inside what takes those.
_question_in(@nospecialize(x), n = nothing) = nothing
_question_in(k::PreparedKernel, n = nothing) = _asks_for_a_type(k)
_question_in(child::_KernelPreparedChild, n = nothing) = _asks_for_a_type(child.kernel)
_question_in(child::_KernelSignatureCallable, n = nothing) = _question_in(child.target, _parameter_count(child.signature))
_parameter_count(signature) = nothing
_parameter_count(::_KernelCallSignature{P,K}) where {P,K} = length(P) + length(K)
function _question_in(op::_KernelSourceOp, n = nothing, known = nothing)
    record, captures = _source_record(op.f), _captured(op.f)
    if op.source isa Expr && op.mod isa Module
        params = record === nothing || n === nothing ? nothing : _source_params(record, n)
        asks = _asks_for_a_type(op.source, op.mod, Set{Symbol}(something(params, ())), captures, known)
        asks === nothing || return asks
    end
    for value in captures
        asks = _child_asks(value, nothing, known)
        asks === nothing || return asks
    end
    nothing
end
# The same of what the code around calls, unless that has a form of its own there.
function _child_asks(@nospecialize(x), n, known)
    asks = _question_in(x, n)
    asks === nothing || known === nothing || _form_in(x, n, known) === nothing ? asks : nothing
end
# With a form for its keywords alone it still asks as its kernel does.
_child_asks(x::_KernelSignatureCallable, n, known) = _child_asks(x.target, _parameter_count(x.signature), known)
# The values that a kernel's code reads from where the kernel was defined, by their names.
_captured(@nospecialize(f)) = (record = _source_record(f); record === nothing ? (;) : _source_captures(record))
const _TYPE_TESTS = (isa, ==, ===, !=, !==, <:, >:, isequal, in, ∉)

# What a kernel's code says of its variables: `values` are all that a name gets in the code
# itself, `types` the types of those from outside, and `held` what such a one holds where it
# holds a type (`_type_in`). `captures` are the values that names have from where the kernel
# was defined, and `mod` gives the others. `methods` counts those of the functions in it.
struct _Names
    mod::Union{Module,Nothing}
    captures::NamedTuple
    types::Dict{Symbol,Any}
    held::Dict{Symbol,Symbol}
    values::Dict{Symbol,Vector{Any}}
    methods::Dict{Symbol,Int}
end
function _Names(ex, mod, captures, types = Dict{Symbol,Any}(), held = Dict{Symbol,Symbol}())
    around = _Names(mod, captures, types, held, Dict{Symbol,Vector{Any}}(), Dict{Symbol,Int}())
    _values!(around, ex)
    around
end
# An entry of `of`, and a value of which the code says nothing.
struct _EntryOf
    of::Any
end
struct _Unsaid end
_values!(around, ex) = nothing
function _values!(around, ex::Expr)
    ex.head in (:quote, :inert) && return nothing
    gets(name, value) = push!(get!(Vector{Any}, around.values, name), value)
    if _defines_function(ex)
        name = _defined_name(ex.args[1])
        name === nothing || (around.methods[name] = get(around.methods, name, 0) + 1)
        foreach(p -> gets(p, _Unsaid()), _parameters(ex.args[1]))
        length(ex.args) > 1 && _values!(around, ex.args[2])
        return nothing
    elseif ex.head in (:for, :generator)
        # A `for` has its loops first and a comprehension has them last.
        loops, body = ex.head === :for ? (_bindings(ex.args[1]), ex.args[2]) : (ex.args[2:end], ex.args[1])
        for loop in loops, a in (Meta.isexpr(loop, :filter) ? loop.args : (loop,))
            Meta.isexpr(a, :(=), 2) || (_values!(around, a); continue)
            foreach(name -> gets(name, a.args[1] isa Symbol ? _EntryOf(a.args[2]) : _Unsaid()), _targets(a.args[1]))
            _values!(around, a.args[2])
        end
        return _values!(around, body)
    end
    names = _assigned_by(ex)
    foreach(name -> gets(name, ex.head === :(=) && ex.args[1] isa Symbol ? ex.args[2] : _Unsaid()), names)
    foreach(a -> _values!(around, a), ex.args)
end
_defines_function(ex) = ex.head in (:->, :function) || ex.head === :(=) && _runs_later(ex)
_defined_name(signature) = Meta.isexpr(signature, :call) ? (first(signature.args) isa Symbol ? first(signature.args) : nothing) :
    Meta.isexpr(signature, :where) || Meta.isexpr(signature, :(::)) ? _defined_name(signature.args[1]) : nothing

# What `a` stands for in the code: a function or a type, or `nothing`.
_named(a, own, around) = !(a isa Symbol) ? _value_named(a, around.mod) : a in own ? nothing :
    haskey(around.captures, a) ? (c = around.captures[a]; c isa Union{Function,Type} ? c : nothing) : _value_named(a, around.mod)
# The type that the code has `a` with, where that holds no array, or `nothing`.
_number_type(a, own, around, seen = ()) = a isa Union{Number,AbstractString,AbstractChar,Nothing} ? typeof(a) : nothing
# A value that is a type itself says nothing of that type.
_number_type(a::Symbol, own, around, seen = ()) =
    (T = _type_of(a, own, around, seen); T isa Type && typeintersect(T, Type) === Union{} && _holds_no_array(T) ? T : nothing)
function _number_type(a::Expr, own, around, seen = ())
    if a.head === :call
        f = _named(first(a.args), own, around)
        return f in (length, ndims, firstindex, lastindex) && length(a.args) == 2 || f === size && length(a.args) == 3 ? Int : nothing
    end
    a.head === :ref && a.args[1] isa Symbol && length(a.args) > 1 || return nothing
    T = _type_of(a.args[1], own, around, seen)
    T isa Type && T <: AbstractArray && _holds_no_array(eltype(T)) || return nothing
    all(i -> (I = _number_type(i, own, around, seen); I !== nothing && I <: Integer), a.args[2:end]) ? eltype(T) : nothing
end
function _type_of(a::Symbol, own, around, seen = ())
    a in own && !(a in seen) || return nothing
    haskey(around.values, a) || return get(around.types, a, nothing)
    haskey(around.types, a) && return nothing
    types = map(around.values[a]) do v
        v isa _EntryOf || return _number_type(v, own, around, (seen..., a))
        T = v.of isa Symbol ? _type_of(v.of, own, around, (seen..., a)) : nothing
        T isa Type && T <: AbstractArray ? eltype(T) : nothing
    end
    any(isnothing, types) ? nothing : Union{types...}
end
# What a type that `a` stands for can be: one of Julia's arrays or one that holds such
# (`:julias`), the type of some value (`:of_a_value`), none of an array (`:other`), or `:unsaid`.
function _type_in(a, own, around, seen = ())
    T = _named(a, own, around)
    T isa Type && return _has_julias(T) ? :julias : :other
    T === nothing || return :other
    a isa Symbol && return _type_held(a, own, around, seen)
    a isa Expr || return a isa _EntryOf || a isa _Unsaid ? :unsaid : :other
    all_of(parts) = _joined_kinds(Symbol[_type_in(p, own, around, seen) for p in parts])
    a.head in (:curly, :where, :<:, :tuple, :vect, :braces) && return all_of(a.args)
    a.head in (:if, :elseif) && return all_of(a.args[2:end])
    a.head === :block && return isempty(a.args) ? :other : _type_in(last(a.args), own, around, seen)
    a.head === :call || return :unsaid
    f = _named(first(a.args), own, around)
    f === typeof && length(a.args) == 2 && return _number_type(a.args[2], own, around) === nothing ? :of_a_value : :other
    if f === eltype && length(a.args) == 2
        T = a.args[2] isa Symbol ? _type_of(a.args[2], own, around) : nothing
        return T isa Type && T !== Any ? (_holds_no_array(eltype(T)) ? :other : :of_a_value) : :unsaid
    end
    f in (promote_type, float, typejoin) ? all_of(a.args[2:end]) : :unsaid
end
_joined_kinds(kinds) = :julias in kinds ? :julias : :of_a_value in kinds ? :of_a_value : :unsaid in kinds ? :unsaid : :other
function _type_held(a, own, around, seen)
    # A name that `where` binds is mostly the type of a number.
    a in own || return haskey(around.captures, a) ? :other : :unsaid
    a in seen && return :other
    kinds = Symbol[_type_in(v, own, around, (seen..., a)) for v in get(around.values, a, ())]
    haskey(around.held, a) && push!(kinds, around.held[a])
    isempty(kinds) ? :unsaid : _joined_kinds(kinds)
end

# Only a question whose answer differs for an array of the arena: it names a type of Julia's
# arrays, also within another as in `Tuple{Vector{Float64},Int}`, compares the types of two
# values, as `typeof(x) == typeof(y)`, or tests against a type of which the code does not say
# that it is none of an array. `own` are the names of variables, which name nothing in the
# module. A `catch` counts too: it would also take the errors that only an array of the arena
# gives, as from a function for a `Vector`.
_asks_for_a_type(ex, mod, own, captures = (;), known = nothing) = _asks_in(ex, own, _Names(ex, mod, captures), known)
function _asks_in(ex, own, around, known)
    ex isa Expr || return _child_asks(ex isa QuoteNode ? ex.value : ex, nothing, known)
    ex.head in (:quote, :inert) && return nothing
    ex.head === :try && length(ex.args) > 2 && ex.args[3] !== false && return ex
    own = union(own, _defines_function(ex) ? _parameters(ex.args[1]) : (), _bound_by(ex), _locals(ex, true))
    # One of several methods is chosen by the type. A single one has no method for the array.
    _defines_function(ex) && get(around.methods, _defined_name(ex.args[1]), 0) > 1 && _takes_julias(ex.args[1], around.mod) && return ex
    dotted = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
    test = ex.head === :call || dotted ? _named(ex.args[1], own, around) : nothing
    if ex.head in (:comparison, :<:, :>:) || any(f -> f === test, _TYPE_TESTS)
        parts = dotted ? ex.args[2].args : test === nothing ? ex.args : ex.args[2:end]
        kinds = Symbol[_type_in(p, own, around) for p in parts]
        asks = test !== isa ? :julias in kinds || count(==(:of_a_value), kinds) + (:of_a_value in kinds) * count(==(:unsaid), kinds) > 1 :
            last(kinds) !== :other && !(length(parts) == 2 && !dotted && _number_type(first(parts), own, around) !== nothing)
        asks && return ex
    end
    called = ex.head === :call && first(ex.args) isa QuoteNode
    for (k, a) in pairs(ex.args)
        asks = called && k == 1 ? _child_asks(a.value, length(ex.args) - 1, known) : _asks_in(a, own, around, known)
        asks === nothing || return asks
    end
    nothing
end

# The search reads what the code names, and what the kernel has as bound data. A kernel that
# it reaches in another way is called itself. Where that gets an array of the arena and asks
# (`PreparedKernel.asks`), the callees of the method get Julia's own arrays.
# The type of such an array is among the parameters of what holds one. The fields of a type
# can come back to it, as in a linked list.
_in_storage(@nospecialize(T)) = T isa Union ? any(_in_storage, Base.uniontypes(T)) :
    T isa DataType && (T <: ProceduresDevice.Arena || any(P -> P isa Type && _in_storage(P), T.parameters))
# A list of arrays of different types, as one of the arena and one that all slots share.
_can_hold_storage(@nospecialize(T)) = T isa DataType && T <: Union{Array,Base.RefValue,Dict} &&
    (V = T <: Dict ? Base.valtype(T) : eltype(T); !isconcretetype(V) && typeintersect(V, ProceduresDevice.ArenaArray) !== Union{})
# Whether arguments of the types `A` hold an array of the arena; `nothing` where only the
# values say it.
@generated _from_storage(::Type{A}) where {A<:Tuple} = (types = fieldtypes(A); any(_in_storage, types) ? true : any(_can_hold_storage, types) ? nothing : false)
@inline _given_storage(arguments::Tuple) = (known = _from_storage(typeof(arguments)); known === nothing ? any(_holds_storage, arguments) : known)
@noinline _holds_storage(x) = _in_storage(typeof(x)) || _can_hold_storage(typeof(x)) && any(y -> _in_storage(typeof(y)), _held_values(x))
# A question about types, no part of a derivative.
EnzymeCore.EnzymeRules.inactive(::typeof(_holds_storage), args...) = nothing
_held_values(x::Array) = (x[i] for i in eachindex(x) if isassigned(x, i))
_held_values(x::Base.RefValue) = isassigned(x) ? (x[],) : ()
_held_values(x::Dict) = values(x)
@inline _asks_given(k, arguments) = _from_storage(typeof(arguments)) !== false && k.asks && _given_storage(arguments) && _asks_in_storage()
_asks_in_storage() = ProceduresDevice._needs_julias("a kernel that the code reaches through a value or a function asks for the type of an array, or catches errors")
# What a kernel asks that is in the bound data, also within something else there.
function _asks_in_data(@nospecialize(x), known, seen = IdDict{Any,Nothing}())
    T = typeof(x)
    x isa Union{Type,Module,Symbol,AbstractString,Number} && return nothing
    x isa Array && isconcretetype(eltype(T)) && (eltype(T) <: Union{Number,AbstractString} || eltype(T) <: Array{<:Number}) && return nothing
    x isa Union{PreparedKernel,_KernelPreparedChild,_KernelSignatureCallable} && return _child_asks(x, nothing, known)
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
