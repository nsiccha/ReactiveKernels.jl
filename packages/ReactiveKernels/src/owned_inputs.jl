# Operations that write into an argument.
#
# A recipe is a pure computation of its inputs (`Recipe`). A Julia function can
# write into an array it receives, and a recipe that calls one would write into
# its input: the caller's array, bound data, or a value another recipe reads,
# whose result would then depend on the order of the recipes. Before a native
# program is lowered, `_owned_inputs` refuses a call whose code shows such a write
# (`_refuse_writes`). The author passes a copy: `s = bump(copy(x))`.
#
# Of some calls it is not known what they write into: the later arguments of a
# function `f!` without a recorded source, or a function that only a run can tell.
# Such an operation gets an array of its own, by the rewrite an author would write:
#
#     s = fill_from!(y, x)      # becomes  s = fill_from!(y, _owned_copy(x))
#
# The recipe is then pure, as every later pass takes it to be, and the ordinary
# rules for `copy` apply to it (a non-allocating program keeps the storage). A
# plan without such an operation is returned as it is, the same object.
#
# What is seen: stores in a recipe's own source, in the recorded source of a
# `@traceable` function it calls and in a kernel it calls, however deep, and
# calls of a function whose name ends in `!`. A plain function without a recorded
# source that writes into an argument is not seen: that it does not is its
# author's promise.

# Whether no value of type `T` holds an array: a number, a string, a tuple or
# an immutable struct of such.
#
# The questions about a type in this file are not `@nospecializeinfer`: up to
# Julia 1.10.12, a loop over values of two or three types then gives each the
# answer for the first.
function _holds_no_array(@nospecialize(T))
    T isa Union && return _holds_no_array(T.a) && _holds_no_array(T.b)
    T isa Type || return false
    T <: Union{Number,AbstractString,AbstractChar,Symbol,Nothing,Missing,Type,Module} && return true
    isbitstype(T)
end

"""
    _owned_copy(x)

`x` with arrays of its own, of the same type: a copy of an array, and a tuple,
named tuple or immutable struct with copies of the arrays in it. A number is
itself, and so is a mutable object that is not an array, such as a random number
generator, whose state a call is meant to change.

Never lifted out of the call it is an argument of (`_kernel_mutating_callee`):
each evaluation of that call writes into a copy of its own.
"""
@inline _owned_copy(x) = _owned_part(x)
# Recorded as `@traceable` does, so that every reader of recorded sources, such
# as `cpp_source` of a prepared kernel, takes it for `copy`.
@inline _owned_copy(x::AbstractArray{<:Number}) = _owned_part(x)
_traceable_source(::Type{typeof(_owned_copy)}, ::Type{<:AbstractArray{<:Number}}) =
    ((:x,), :(copy(x)), @__MODULE__, Tuple{typeof(_owned_copy),AbstractArray{<:Number}}, (), false)

# The same of a tuple, a named tuple or a list of arrays, for a translator that
# reads sources: as an expression over its parts, or `nothing` for another type.
function _owned_copy_source(@nospecialize(T))
    body = _copied_parts(T, :x)
    body === nothing ? nothing : ((:x,), body, @__MODULE__, Tuple{typeof(_owned_copy),Any}, (), false)
end
function _copied_parts(@nospecialize(T), x)
    T isa DataType && isconcretetype(T) || return nothing
    _holds_no_array(T) && return x
    T <: AbstractArray{<:Number} && return :(copy($x))
    if T <: AbstractArray
        entry = gensym(:entry)
        copied = _copied_parts(eltype(T), entry)
        return copied === nothing ? nothing : :([$copied for $entry in $x])
    end
    T <: Union{Tuple,NamedTuple} || return nothing
    named = T <: NamedTuple
    names = named ? fieldnames(T) : 1:fieldcount(T)
    parts = Any[_copied_parts(fieldtype(T, k), named ? Expr(:., x, QuoteNode(k)) : :($x[$k])) for k in names]
    _any_of(isnothing, parts) && return nothing
    named ? Expr(:tuple, Expr(:parameters, (Expr(:kw, k, part) for (k, part) in _zip(names, parts))...)) :
        Expr(:tuple, parts...)
end

# `x`, an array that its expression makes for the call it is an argument of, as
# in `bump(copy(d), v)`. Never lifted out of that call either: work on bound data
# or shared by all cells is done once, and every evaluation would write into the
# one array.
@inline _owned_here(x) = x
_traceable_source(::Type{typeof(_owned_here)}, ::Type) =
    ((:x,), :x, @__MODULE__, Tuple{typeof(_owned_here),Any}, (), false)

# Before the generated functions that call it.
_with_fields(T, parts) = T <: Tuple ? Expr(:tuple, parts...) : Expr(:new, T, parts...)
# A value of type `T` whose field `i` is `copied(i)`. An array that `x` holds in two
# fields is one array in the copy too.
function _with_copies(T, copied)
    names = Symbol[Symbol(:part_, i) for i in 1:fieldcount(T)]
    steps = Any[:($(names[i]) = $(foldl((other, j) -> :(getfield(x, $i) === getfield(x, $j) ? $(names[j]) : $other),
                                       _alike_before(T, i); init = copied(i)))) for i in eachindex(names)]
    Expr(:block, steps..., _with_fields(T, names))
end
# The fields before `i` that may be the same array. An array of a slot and a view are
# immutable: `===` says that two of them are the same entries of one storage.
_alike_before(T, i) = (F = fieldtype(T, i); F <: AbstractArray && (!_holds_no_array(F) || _holds_handle(F))) ?
    Int[j for j in 1:i-1 if fieldtype(T, j) === F] : Int[]
# An array on a device may be a number and a size in the host's eyes. It has a
# method of its own, also within a tuple.
_holds_handle(@nospecialize(T)) = T isa DataType && isbitstype(T) && !(T <: Number) &&
    _any_of(F -> F <: AbstractArray || _holds_handle(F), fieldtypes(T))
# Whether an array of the entries of a view alone, at indices of the same types,
# gives a view of the same type: a view with evenly spaced indices.
# The generator below can call only methods already defined here.
_compact_view(@nospecialize(T)) = T isa DataType && T <: SubArray && T.parameters[3] <: Array &&
    _holds_no_array(eltype(T)) &&
    _all_of(I -> I in (Int, UnitRange{Int}, StepRange{Int,Int}, Base.Slice{Base.OneTo{Int}}), fieldtypes(T.parameters[4]))
@generated function _owned_part(x::T) where {T}
    result = _holds_no_array(T) && !_holds_handle(T) ? :x :
        T <: Array ? (_holds_no_array(eltype(T)) ? :(copy(x)) : :(_owned_elements(x))) :
        _compact_view(T) ? :(copyto!(_view_like(x, $(T.parameters[3])(undef, map(length, parentindices(x)))), x)) :
        ismutabletype(T) ? (T <: AbstractArray ? :(y = copy(x); y isa T ? y : deepcopy(x)::T) : :x) :
        !isstructtype(T) || fieldcount(T) == 0 ? :x :
        _with_copies(T, i -> :(_owned_part(getfield(x, $i))))
    Expr(:block, Expr(:meta, :inline), result)
end
_index_like(::Int) = 1
_index_like(i::UnitRange{Int}) = 1:length(i)
_index_like(i::StepRange{Int,Int}) = 1:1:length(i)
_index_like(i::Base.Slice{Base.OneTo{Int}}) = Base.Slice(Base.OneTo(length(i)))
# The view of all of `entries` that has the type of the view `x`.
@inline _view_like(x::V, entries::Array) where {V<:SubArray} =
    SubArray(entries, map(_index_like, parentindices(x)))::V
# Rows that are one array, as in `fill(x, 2)`, are one array in the copy too.
function _owned_elements(x::Array)
    y, first_places = similar(x), _first_places(x)
    for i in eachindex(x)
        isassigned(x, i) || continue
        k = first_places[i]
        y[i] = k < i ? y[k] : x[i] === x ? y : _owned_part(x[i])
    end
    y
end
# For each entry of `x` the place of the first that is the same object. A module of
# `js_source` has a function of its own for it.
@noinline function _first_places(x::Array)
    n = length(x)
    places = collect(1:n)
    if n <= 16
        for i in 2:n, j in i-1:-1:1
            isassigned(x, i) && isassigned(x, j) && x[i] === x[j] && (places[i] = j)
        end
        return places
    end
    # An `IdDict` would not be type stable.
    found = Dict{UInt,Int}()
    for i in 1:n
        isassigned(x, i) && !isbits(x[i]) || continue
        k = get!(found, objectid(x[i]), i)
        x[k] === x[i] && (places[i] = k)
    end
    places
end
EnzymeCore.EnzymeRules.inactive(::typeof(_first_places), args...) = nothing

# `_owned_copy(x)` in the arrays of `cache`, an earlier copy, wherever they have
# the size and share nothing with `x`: a caller may pass an earlier result. An
# array of another size is a new one, which a derivative's shadows need.
@generated function _owned_into(cache::C, x::X) where {C,X}
    result = if C !== X || _holds_no_array(X) || ismutabletype(X) && !(X <: Array)
        :(_owned_part(x))
    elseif X <: Array || _compact_view(X)
        same = X <: Array ? :(size(cache) == size(x)) : :(size(parent(cache)) == map(length, parentindices(x)))
        _holds_no_array(eltype(X)) ?
            :($same && !_replicated_alias(cache, x) ? copyto!(cache, x) : _owned_part(x)) : :(_owned_part(x))
    elseif isstructtype(X) && fieldcount(X) > 0
        # Where the last call's `x` held one array twice, `cache` has one for both.
        _with_copies(X, i -> foldl((into, j) -> :(getfield(cache, $i) === getfield(cache, $j) ?
                                                  _owned_part(getfield(x, $i)) : $into), _alike_before(X, i);
                                   init = :(_owned_into(getfield(cache, $i), getfield(x, $i))::$(fieldtype(X, i)))))
    else
        :(_owned_part(x))
    end
    Expr(:block, Expr(:meta, :inline), result)
end
# Whether the arrays of `x` are those of `cache`, so that a slot can keep the
# record it holds: a new one would be boxed.
@generated function _same_arrays(cache::C, x::X) where {C,X}
    C === X || return false
    _holds_no_array(X) && return true
    X <: AbstractArray || ismutabletype(X) || !isstructtype(X) || fieldcount(X) == 0 ? :(cache === x) :
        foldl((a, b) -> :($a && $b), Any[:(_same_arrays(getfield(cache, $i), getfield(x, $i))) for i in 1:fieldcount(X)])
end
# A non-allocating program keeps the storage of the copy (`_owned_into`).
_nonalloc_fresh_step(::typeof(_owned_copy)) = true

# --- which arguments a source writes ----------------------------------------

# What a value shares storage with, over the parameters of the source being
# read. `(x, 0)` is the array or object `x` itself, `(x, 1)` anything it holds.
# A store into the value writes `own`; its entries and fields may be `held`. So
# `copy(xs)` owns nothing of `xs` and holds `(xs, 1)`. `type` is an upper bound
# of the value's type, and a type that holds no array shares nothing.
const _Places = Set{Tuple{Symbol,Int}}
struct _Storage
    own::_Places
    held::_Places
    type::Any
end
const _NO_PLACES = _Places()
Base.@nospecializeinfer function _storage(own::_Places, held::_Places, @nospecialize(T))
    _holds_no_array(T) && !_holds_pointer(T) && return _Storage(_NO_PLACES, _NO_PLACES, T)
    _numeric_array(T) && (held = _NO_PLACES)
    _Storage(own, held, T)
end
_unnamed(@nospecialize(T)) = _Storage(_NO_PLACES, _NO_PLACES, T)
_numeric_array(@nospecialize(T)) =
    T isa Type && T !== Union{} && T <: AbstractArray && _holds_no_array(eltype(T)) && !_holds_pointer(eltype(T))
# `pointer(x)` is a number, and a store through it writes into `x`.
_holds_pointer(@nospecialize(T)) = T isa Union ? _holds_pointer(T.a) || _holds_pointer(T.b) :
    T isa Type && T !== Union{} && (T <: Ptr ||
        T isa DataType && isbitstype(T) && !(T <: Number) && _any_of(_holds_pointer, fieldtypes(T)))
# Whether a dotted call over a value of type `T` gives a new array or tuple.
_spreads(@nospecialize(T)) = T isa Type && T !== Union{} &&
    (T <: Tuple || T <: AbstractArray && typeintersect(T, AbstractArray{<:Any,0}) === Union{})
_parameter_storage(name::Symbol, @nospecialize(T)) =
    _storage(_Places(((name, 0),)), _Places(((name, 1),)), T)

_join_places(a::_Places, b::_Places) = isempty(b) || a === b ? a : isempty(a) ? b : union(a, b)
_everything(s::_Storage) = _join_places(s.own, s.held)
_everything(parts::Vector{_Storage}) = foldl((all, s) -> _join_places(all, _everything(s)), parts; init = _NO_PLACES)
function _everything(env::Dict{Symbol,_Storage})
    places = _NO_PLACES
    for (_, s) in env
        places = _join_places(places, _everything(s))
    end
    places
end
_is_unnamed(s::_Storage) = isempty(s.own) && isempty(s.held)
# What is kept of a type that a loop changes time and again.
_lasting_type(@nospecialize(T)) = T isa _OneOf || _plain_function(T) || _holds_pointer(T) ? T : Any
# Of functions, which of them it may be is kept, also next to another value, as in
# `g = nothing`.
Base.@nospecializeinfer _type_join(@nospecialize(A), @nospecialize(B)) =
    A === B ? A : _function_type(A) || _function_type(B) ? _OneOf(_joined_parts(_parts(A), _parts(B))) :
    !(A isa Type && B isa Type) ? Any : typejoin(A, B)
_joined_parts(a::Vector{Any}, b::Vector{Any}) =
    _push_each!(copy(a), p for p in b if !_any_of(q -> _same_part(q, p), a))
_function_type(@nospecialize(T)) = T isa _OneOf || T isa Type && T !== Union{} && T <: Function

# In the place of a type, for a value that may be one of several functions: their
# types, and `(parameters, body)` of one that the source defines. `Any` stands for
# whatever else it may be.
struct _OneOf
    parts::Vector{Any}
end
_parts(@nospecialize(T)) = T isa _OneOf ? T.parts : T === Union{} ? Any[] : Any[_function_type(T) ? T : Any]
_definition(parameters::Vector{Any}, body) = _unnamed(_OneOf(Any[(parameters, body)]))
# The type under which such a value is an argument of a call that is read by
# types. What a function the source defines writes is noted where it is passed.
struct _ReadFunction <: Function
    captured::Any
end
(::_ReadFunction)(@nospecialize(arguments...)) = Base.inferencebarrier(nothing)
# Whatever else the value may be.
struct _Unknown
    value::Any
end
_argument_type(@nospecialize(T)) =
    T isa _OneOf ? Union{Any[part === Any ? _Unknown : part isa Type ? part : _ReadFunction for part in T.parts]...} : T
_parameter_type(@nospecialize(T)) = !_may_be_unknown(T) ? T :
    _OneOf(_unique!(identity, Any[_function_type(part) ? part : Any for part in Base.uniontypes(T)]))
_may_be_unknown(@nospecialize(T)) = T isa Union && _any_of(part -> part === _Unknown, Base.uniontypes(T))
# Whether a type is that of a stand-in or names one, as `Base.Fix2{_ReadFunction,Int}` does.
_stands_in(@nospecialize(T)) = T === _ReadFunction || T === _Unknown ||
    (T isa Union ? _stands_in(T.a) || _stands_in(T.b) : T isa UnionAll ? _stands_in(T.body) :
     T isa Core.TypeofVararg ? isdefined(T, :T) && _stands_in(T.T) : T isa DataType && _any_of(_stands_in, T.parameters))
# A function that holds one that writes, such as `Base.Fix2(setindex!, 1)`.
_write_anything!(@nospecialize(arguments...)) = Base.inferencebarrier(nothing)
# One whose type says what it holds, and that this does not write: a closure.
_read_anything(@nospecialize(arguments...)) = Base.inferencebarrier(nothing)

# The type of a function that holds nothing, unlike that of `identity ∘ sort!`.
_plain_function(@nospecialize(T)) =
    T isa DataType && T <: Function && Base.issingletontype(T) && fieldcount(T) == 0

# One that its module has under its own name. A closure that holds nothing is a plain
# function too, but neither its name nor its type says what it does.
Base.@nospecializeinfer function _global_function(@nospecialize(T))
    _plain_function(T) || return false
    f = T.instance
    _in_latest_world(_defined_global, T.name.module, _nameof(f)) === f
end

# The functions a value of type `T` may be, as they are or as `(parameters,
# body)`, with `nothing` for one that only a run can tell.
Base.@nospecializeinfer function _callables(@nospecialize(T), memo)
    T isa Tuple && return Any[T]
    T isa _OneOf && return _callables_of(T.parts, memo)
    T isa Union && return _callables_of(Any[T.a, T.b], memo)
    _plain_function(T) && return Any[T.instance]
    Any[_type_may_store(T, memo) ? _write_anything! :
        T === _ReadFunction || T isa Type && T <: Function && isconcretetype(T) && !_may_hide_function(T) ?
        _read_anything : nothing]
end
function _callables_of(parts::Vector{Any}, memo)
    found = Any[]
    for part in parts
        _push_each!(found, _callables(part, memo))
    end
    found
end
_storage_join(a::_Storage, b::_Storage) = a === b ? a :
    _Storage(_join_places(a.own, b.own), _join_places(a.held, b.held), _type_join(a.type, b.type))
# Where two paths through a source meet: all that either gives, or what both do if only
# what is proven is asked for. A path that has left gives nothing.
function _meet(memo, a::_Storage, b::_Storage)
    memo.shown || return _storage_join(a, b)
    a === b || b.type === Union{} ? a : a.type === Union{} ? b :
        _Storage(intersect(a.own, b.own), intersect(a.held, b.held), _type_join(a.type, b.type))
end

Base.@nospecializeinfer function _joined_type(@nospecialize(types::Tuple))
    joined = Union{}
    for T in types
        joined = _type_join(joined, T)
    end
    joined
end
# An entry of a value, and a new container of values.
function _entry(s::_Storage)
    T = s.type
    E = !(T isa Type) ? Any : T === UndefInitializer ? T : T <: Union{Tuple,NamedTuple} && isconcretetype(T) ?
        _joined_type(fieldtypes(T)) :
        T !== Union{} && T <: Union{AbstractArray,Tuple,NamedTuple,Ref,Base.Iterators.Enumerate,Base.Iterators.Zip} ?
        eltype(T) : Any
    _storage(s.held, s.held, E)
end
_holding(places::_Places, @nospecialize(T)) = _storage(_NO_PLACES, places, T)
_anything(places::_Places, @nospecialize(T)) = _storage(places, places, T)
# A container that the source makes: of one that is read strictly it is not said which
# entry is whose.
_made_of(memo, places::_Places, @nospecialize(T)) = memo.shown ? _unnamed(T) : _holding(places, T)
# An entry of `s`. For certain it is one that `s` holds only if `s` is an array or a tuple,
# and a field only if Julia reads it as it is: the `U` of a factorization is computed.
_part(memo, s::_Storage) = memo.shown && !_has_entries(s.type) ? _unnamed(Any) : _entry(s)
_has_entries(@nospecialize(T)) = T isa Type && T !== Union{} && T <: Union{AbstractArray,Tuple,NamedTuple}
function _plain_field(@nospecialize(T), field)
    field isa Symbol && T isa DataType && isconcretetype(T) && T !== Module && hasfield(T, field) || return false
    methods = _seen_methods(getproperty, Tuple{T,Symbol})
    length(methods) == 1 && only(methods).sig == Tuple{typeof(getproperty),Any,Symbol}
end

# What the readings of one plan share. Functions are looked up by identity. The
# tables hold values of any type, asserted where they are read: storing into one
# of a given type calls `convert`, which other packages extend.
mutable struct _StoreMemo
    # The effect of each call read so far, by the function, its argument types,
    # its splat and its keywords (`_ReadEffect`).
    effects::IdDict{Any,Any}
    # How many readings of each function are under way, how deep they are nested,
    # those of this round, and whether one has grown (`_recorded_effect`).
    open::IdDict{Any,Any}
    depth::Int
    latest::Vector{Any}
    grew::Bool
    # The recorded sources of each function (a `Vector{Any}`), whether it may store
    # (a `Bool`), and the functions the answer being worked out has asked about.
    sources::IdDict{Any,Any}
    stores::IdDict{Any,Any}
    visited::Union{Nothing,Vector{Any}}
    # The code of each macro call, and each embedded operation with its copies.
    expanded::IdDict{Any,Any}
    embedded::IdDict{Any,Any}
    # Whether a value that the statement being read takes may hold a function that
    # writes and that its type does not name.
    loose::Bool
    # Whether reading a statement has met or made one.
    met::Bool
    # Whether a call has been given a stand-in for a function or value that is not known
    # (`_ReadFunction`, `_Unknown`). From then on a type may be another when the kernel runs:
    # `isbitstype(typeof(f))` differs. Only `_made_by_another` asks for this.
    guessed::Bool
    # A row rewrite must also see @traceable methods added to Julia's functions.
    include_extensions::Bool
    # Whether to note only what the code proves, to refuse a kernel by it (`_refuse_writes`).
    # A value then shares storage with a parameter only as that itself, a view of it
    # (`_VIEWING`) or an entry of it. All that a call might do or return is left out.
    shown::Bool
end
_StoreMemo(; include_extensions = false, shown = false) =
    _StoreMemo(IdDict{Any,Any}(), IdDict{Any,Any}(), 0, Any[], false, IdDict{Any,Any}(),
               IdDict{Any,Any}(), nothing, IdDict{Any,Any}(), IdDict{Any,Any}(),
               false, false, false, include_extensions, shown)

# One reading of a function the source defines: the call, by its arguments and the
# names in sight, and what it gives. `value`, `after` and `tried` are what is known
# so far while it is under way, and `used` says that a call has taken them. `state`
# is `:open`, then `:read` in this round, then `:known` for good or `:stale`.
mutable struct _LocalReading
    const body::Any
    const parameters::Vector{Any}
    const names::Vector{Symbol}
    const splat::Int
    const values::Vector{_Storage}
    const env::Dict{Symbol,_Storage}
    value::_Storage
    const after::Dict{Symbol,_Storage}
    const tried::Dict{Symbol,_Storage}
    # The names around it that it sets.
    const set::Set{Symbol}
    state::Symbol
    used::Bool
end
_LocalReading(body, parameters, names, splat, values, env) =
    _LocalReading(body, parameters, names, splat, values, copy(env), _unnamed(Any), copy(env),
                  Dict{Symbol,_Storage}(), Set{Symbol}(), :open, false)

mutable struct _StoreReader
    mod::Module
    captures::Any
    env::Dict{Symbol,_Storage}
    written::_Places
    returned::_Storage
    # The names at each `break` and `continue` of the loop being read.
    jumps::Vector{Dict{Symbol,_Storage}}
    # Shared by the readings of one plan (`_call_effect`, `_function_may_store`).
    memo::_StoreMemo
    # The readings of the source's own functions, by body, and those under way
    # (`_read_function!`).
    readings::IdDict{Any,Any}
    open::Vector{_LocalReading}
    latest::Vector{_LocalReading}
    round::Int
    count::Int
    grew::Bool
    # Of the body being read: the names it has set, and those at each `return`.
    set::Set{Symbol}
    leaves::Vector{Dict{Symbol,_Storage}}
    # What a name stands for outside of the loop, `let` or function that gives it
    # another value, and those of these names that a called function has set.
    hidden::Dict{Symbol,_Storage}
    rebound::Set{Symbol}
    # Whether a function that writes has been seen as a value. Then one that is not
    # known may be it. Until then, what calls of unknown ones could write.
    loose::Bool
    # Whether the source defines one and uses it as a value.
    makes::Bool
    maybe::_Places
    # How often a value has come to hold more (`_hold!`).
    holds::Int
    # A name for the value of each expression that may make a container: two of
    # the source's names may stand for the same one (`_hold!`). In a recipe's
    # own source (`sites`) for that of any array it makes, which a call may write
    # into (`_owned_here`).
    made::IdDict{Any,Symbol}
    sites::Bool
    # Every value a name has had in the `try` that is being read.
    tried::Union{Nothing,Dict{Symbol,_Storage}}
end
_store_reader(mod::Module, captures, env, memo, made = nothing) =
    _StoreReader(mod, captures, env, _Places(), _unnamed(Union{}), Dict{Symbol,_Storage}[], memo,
                 IdDict{Any,Any}(), _LocalReading[], _LocalReading[], 0, 0, false,
                 Set{Symbol}(), Dict{Symbol,_Storage}[], Dict{Symbol,_Storage}(), Set{Symbol}(),
                 !memo.shown && (memo.loose || _any_of(s -> _type_may_store(s.type, memo), values(env))), false, _Places(), 0,
                 something(made, IdDict{Any,Symbol}()), made !== nothing, nothing)
const _MAKING = (:call, :do, :., :ref, :vect, :vcat, :hcat, :ncat, :typed_vcat, :typed_hcat, :typed_ncat,
                 :comprehension, :typed_comprehension)
# Gives `name` the value `s`.
function _set!(w::_StoreReader, name::Symbol, s::_Storage)
    tried = w.tried
    tried === nothing || (tried[name] = haskey(tried, name) ? _meet(w.memo, tried[name], s) : s)
    haskey(w.env, name) || isempty(w.open) || _hide!(w, name)
    push!(w.set, name)
    w.env[name] = s
end
# Called where `name` gets a meaning of its own. A function defined outside of that
# place still sees the other one: `p = x; g() = (p[1] = 1); h(p) = g()`.
function _hide!(w::_StoreReader, name::Symbol)
    if haskey(w.env, name)
        s = w.env[name]
    else
        T = w.captures isa NamedTuple && haskey(w.captures, name) ? Core.Typeof(getfield(w.captures, name)) :
            _global_type(w.mod, name)
        _function_type(T) || return
        s = _unnamed(T)
    end
    w.hidden[name] = haskey(w.hidden, name) ? _meet(w.memo, w.hidden[name], s) : s
    nothing
end
_hide_names!(w::_StoreReader, target) = _each(name -> _hide!(w, name), _target_names!(Symbol[], target))
# The names that `target` gives a meaning of their own: none for `x[i]`, nor for `y`
# in `for outer y in rows`.
function _target_names!(names::Vector{Symbol}, target)
    if target isa Symbol
        push!(names, target)
    elseif Meta.isexpr(target, (:tuple, :parameters))
        _each(a -> _target_names!(names, a), target.args)
    elseif Meta.isexpr(target, (:(=), :kw, :..., :call, :where)) || Meta.isexpr(target, :(::), 2)
        _target_names!(names, target.args[1])
    end
    names
end
# What a function called here may see under each name.
function _in_sight(w::_StoreReader)
    isempty(w.hidden) && return w.env
    env = copy(w.env)
    for (name, s) in w.hidden
        haskey(env, name) && (env[name] = _meet(w.memo, env[name], s))
    end
    env
end
# Called where such a place ends: from there on the name has its other meaning.
function _leave_scope!(w::_StoreReader, outer::Dict{Symbol,_Storage})
    inner, w.hidden = w.hidden, outer
    for name in w.rebound
        haskey(inner, name) || continue
        s = inner[name]
        haskey(outer, name) && (outer[name] = _meet(w.memo, outer[name], s))
        haskey(w.env, name) && _set!(w, name, _meet(w.memo, w.env[name], s))
    end
end

const _WRITE_UPDATING = (:+=, :-=, :*=, :/=, ://=, :\=, :÷=, :%=, :^=, :|=, :&=, :⊻=, :<<=, :>>=, :>>>=)
_write_updating(head) = _symbol_in(head, _WRITE_UPDATING)
# `y .= v` and `y .+= v`.
_write_dotted(head) = (text = String(head); length(text) >= 2 && first(text) == '.' && last(text) == '=')

function _loosen!(w::_StoreReader)
    w.memo.shown && return
    w.loose || union!(w.written, w.maybe)
    w.loose = true
end
# Reads `ex` in the order it runs, and gives the storage of its value.
function _read_stores!(w::_StoreReader, ex)::_Storage
    value = _read_expression!(w, ex)
    w.loose || _type_may_store(value.type, w.memo) && _loosen!(w)
    made = w.made
    ex isa Expr && _symbol_in(ex.head, _MAKING) && !_holds_no_array(value.type) &&
        (w.sites || !_numeric_array(value.type)) || return value
    name = get!(() -> Symbol("#made_", length(made)), made, ex)
    _storage(_join_places(value.own, _Places(((name, 0),))), _join_places(value.held, _Places(((name, 1),))), value.type)
end
function _read_expression!(w::_StoreReader, ex)::_Storage
    ex isa Symbol && return _read_store_name!(w, ex)
    ex isa QuoteNode && return _unnamed(Core.Typeof(ex.value))
    ex isa GlobalRef && return _read_global!(w, ex.mod, ex.name)
    ex isa Expr || return _unnamed(Core.Typeof(ex))
    head, args = ex.head, ex.args
    if head === :block || head === :toplevel
        value = _unnamed(Nothing)
        for a in args
            a isa LineNumberNode && continue
            # `function f(x) … end` on its own only names `f`.
            value = Meta.isexpr(a, :function, 2) && _defined_call(a.args[1]) !== nothing ?
                _define!(w, a.args[1], a.args[2]) : _read_stores!(w, a)
        end
        return value
    elseif head === :(=)
        return _read_assignment!(w, args[1], args[2])
    elseif _write_updating(head)
        # `x += y` gives the name the value of `x + y`.
        args[1] isa Symbol && return _set!(w, args[1], _read_call!(w, Symbol(chop(String(head))), args))
        value = _read_stores!(w, args[2])
        _store!(w, args[1], value, false)
        return value
    elseif _write_dotted(head) && length(args) == 2
        value = _read_stores!(w, args[2])
        _store!(w, args[1], _entry(value), true)
        return _read_stores!(w, args[1])
    elseif head === :call
        return _read_call!(w, args[1], args[2:end])
    elseif head === :do
        call, lambda = args
        Meta.isexpr(call, :call) || return _read_all!(w, args)
        return _read_call!(w, call.args[1], _push_each!(Any[lambda], call.args[2:end]))
    elseif head === :. && length(args) == 2
        Meta.isexpr(args[2], :tuple) && return _read_dotted_call!(w, args[1], args[2].args)
        field = args[2] isa QuoteNode ? args[2].value : args[2]
        whole = _read_stores!(w, args[1])
        T = whole.type
        if T === Module && field isa Symbol
            owner = _named_callee(w.mod, args[1])
            owner isa Module && return _read_global!(w, owner, field)
        end
        # The field of an array can be its own memory.
        value = w.memo.shown && !_plain_field(T, field) ? _unnamed(Any) :
            _anything(w.memo.shown && !_is_array(T) ? whole.held : _everything(whole), field isa Symbol && T isa DataType &&
                isconcretetype(T) && T !== Module && hasfield(T, field) ? fieldtype(T, field) : Any)
        return field isa Symbol ? _by_name!(w, field, value) : value
    elseif head === :ref
        base = isempty(args) ? nothing : args[1]
        if Meta.isexpr(base, :curly) || base !== nothing &&
                !(base isa Symbol && haskey(w.env, base)) && _named_callee(w.mod, base) isa Type
            # `T[a, b]`.
            return _made_of(w.memo, _everything(_Storage[_used_anywhere!(w, _read_stores!(w, a)) for a in args[2:end]]), Any)
        end
        whole = _read_stores!(w, args[1])
        indices = Any[_read_stores!(w, a).type for a in args[2:end]]
        _numeric_array(whole.type) && return _unnamed(Any)
        # A slice of an array is a new array of entries. An index of unknown type
        # may be a range, a list or a mask, and a list may be a dictionary's key.
        slice = whole.type isa Type && whole.type !== Union{} && whole.type <: Union{AbstractArray,Tuple,NamedTuple} &&
            _any_of(T -> T isa Type && T !== Union{} && T <: AbstractArray, indices)
        (slice || _any_of(a -> a === :(:) || a isa QuoteNode && a.value === :(:), args[2:end])) &&
            return _made_of(w.memo, whole.held, Any)
        return _all_of(T -> T isa Type && T <: Union{Integer,CartesianIndex,Symbol}, indices) ? _part(w.memo, whole) :
            w.memo.shown ? _unnamed(Any) : _anything(whole.held, Any)
    elseif head === :if || head === :elseif || head === :&& || head === :||
        return _read_arms!(w, args, head === :if || head === :elseif)
    elseif head === :for || head === :while
        jumps, w.jumps = w.jumps, Dict{Symbol,_Storage}[]
        hidden, w.hidden = w.hidden, copy(w.hidden)
        # Until no name reaches further. A chain of names, `a = b; b = c`, takes a
        # pass for each. Should there be no end, each name stands for all that any
        # of them does in the last pass.
        most = 12 + length(w.env)
        for pass in 1:most
            if pass == most && !w.memo.shown
                every = _everything(w.env)
                for (name, s) in copy(w.env)
                    _set!(w, name, _Storage(every, every, _lasting_type(s.type)))
                end
            end
            before = copy(w.env)
            head === :for ? _read_iterations!(w, args[1]) : _read_stores!(w, args[1])
            _read_stores!(w, args[2])
            _each(env -> _join_env!(w, env), w.jumps)
            empty!(w.jumps)
            _join_env!(w, before)
            _same_env(w.env, before) && break
            # A type may grow without end, such as that of `x = (x, y)`.
            pass > 3 && for (name, s) in copy(w.env)
                haskey(before, name) && before[name].type === s.type ||
                    (w.env[name] = _Storage(s.own, s.held, _lasting_type(s.type)))
            end
        end
        w.jumps = jumps
        _leave_scope!(w, hidden)
        return _unnamed(Nothing)
    elseif head === :break || head === :continue
        push!(w.jumps, copy(_in_sight(w)))
        return _unnamed(Union{})
    elseif head === :try
        return _read_try!(w, args)
    elseif head === :let
        outer, hidden, shadowed = copy(w.env), w.hidden, Symbol[]
        w.hidden = copy(hidden)
        given = args[1]
        for b in (given isa Expr && given.head === :block ? given.args : Any[given])
            b isa LineNumberNode && continue
            names = _target_names!(Symbol[], b)
            # In `let v = (v = x)` the inner `v` is the outer one.
            if Meta.isexpr(b, :(=), 2) && b.args[2] isa Expr
                assigned = _nest_assigned!(Set{Symbol}(), b.args[2])
                _any_of(in(assigned), names) && _read_stores!(w, b.args[2])
            end
            for name in names
                name in shadowed && continue
                push!(shadowed, name)
                haskey(w.env, name) ? (outer[name] = w.env[name]) : delete!(outer, name)
                _hide!(w, name)
            end
            Meta.isexpr(b, :(=), 2) && _read_stores!(w, b)
        end
        value = _read_stores!(w, args[2])
        for name in shadowed
            haskey(outer, name) || (delete!(w.env, name); continue)
            w.env[name] = name in w.rebound ? _meet(w.memo, outer[name], w.hidden[name]) : outer[name]
        end
        _leave_scope!(w, hidden)
        return value
    elseif head === :local
        _each(a -> _hide_names!(w, Meta.isexpr(a, :(=), 2) ? a.args[1] : a), args)
        _each(a -> Meta.isexpr(a, :(=), 2) && _read_stores!(w, a), args)
        return _unnamed(Nothing)
    elseif head === :return
        w.returned = _meet(w.memo, w.returned, _read_stores!(w, isempty(args) ? nothing : args[1]))
        isempty(w.open) || push!(w.leaves, copy(_in_sight(w)))
        return _unnamed(Union{})
    elseif head === :tuple || head === :vect
        # `(a = value)` names a field and assigns nothing.
        if _any_of(a -> Meta.isexpr(a, (:parameters, :(=), :kw, :...)), args)
            fields = head === :tuple && length(args) == 1 ? _fields_of(args[1]) : args
            parts = _read_parts!(w, Any[Meta.isexpr(a, (:(=), :kw), 2) ? a.args[2] : a for a in fields])
            return _made_of(w.memo, _everything(parts), head === :tuple ? _record_type(fields, parts) : Any)
        end
        parts = _read_parts!(w, args)
        T = !_all_of(p -> p.type isa Type, parts) ? Any :
            head === :tuple ? Tuple{Any[p.type for p in parts]...} :
            _call_type(Base.vect, Any[p.type for p in parts])
        return _made_of(w.memo, _everything(parts), T)
    elseif _symbol_in(head, (:vcat, :hcat, :ncat, :typed_vcat, :typed_hcat, :typed_ncat, :row, :nrow))
        return _made_of(w.memo, _everything(_read_all!(w, args)), Any)
    elseif head === :-> || head === :function && length(args) == 2
        # A function defined where its value is used, or named (`function f(x)`).
        signature = args[1]
        head === :function && _defined_call(signature) !== nothing &&
            return _used_anywhere!(w, _define!(w, signature, args[2]))
        definition = _definition(_lambda_parameters(signature), args[2])
        return _used_anywhere!(w, definition)
    elseif head === :comprehension || head === :typed_comprehension
        return _read_stores!(w, args[end])
    elseif head === :generator
        outer, hidden = copy(w.env), w.hidden
        w.hidden = copy(hidden)
        _each(a -> _read_iterations!(w, a), args[2:end])
        value = _used_anywhere!(w, _read_stores!(w, args[1]))
        _join_env!(w, outer)
        _leave_scope!(w, hidden)
        return _made_of(w.memo, _everything(value), Any)
    elseif head === :macrocall
        return _read_stores!(w, _macro_code(w.mod, ex, w.memo))
    elseif head === :(::) && !isempty(args)
        return _read_stores!(w, args[1])
    elseif head === Symbol("'")
        value = _read_stores!(w, args[1])
        return _storage(value.own, value.held, _call_type(adjoint, Any[value.type]))
    elseif head === :kw && length(args) == 2
        return _read_stores!(w, args[2])
    elseif _symbol_in(head, (:quote, :inert, :meta, :inbounds, :boundscheck, :loopinfo, :line,
                             :curly, :symbolicgoto, :symboliclabel))
        return _unnamed(Any)
    end
    _read_all!(w, args)
end

_fields_of(ex) = ex isa Expr && ex.head === :parameters ? ex.args : Any[ex]
# The type of `(; f = bump, r.scale, tolerance)`.
function _record_type(fields::Vector{Any}, parts::Vector{_Storage})
    names = Any[Meta.isexpr(a, (:(=), :kw), 2) ? a.args[1] : a isa Symbol ? a :
                Meta.isexpr(a, :., 2) && a.args[2] isa QuoteNode ? a.args[2].value : nothing for a in fields]
    _all_of(n -> n isa Symbol, names) && allunique(names) &&
        _all_of(p -> p.type isa Type && isconcretetype(p.type), parts) || return Any
    NamedTuple{_tuple(names),Tuple{Any[p.type for p in parts]...}}
end
function _read_all!(w::_StoreReader, args)
    parts = _read_parts!(w, args)
    w.memo.shown ? _unnamed(Any) : _anything(_everything(parts), Any)
end
function _read_parts!(w::_StoreReader, args)
    values, holds, changing = _Storage[], w.holds, 0
    for a in args
        push!(values, a isa LineNumberNode ? _unnamed(Nothing) : _read_stores!(w, a))
        w.holds == holds || (holds = w.holds; changing = length(values))
    end
    _walk_again!(w, values, args, changing)
    # A part may end in a definition: `(sum, let k = c; step(a) = …; end)`.
    _Storage[_used_anywhere!(w, s) for s in values]
end
# Of the `values` of `parts`, that at `changing` was the last to make a value hold more
# while it was read. This may be one before it, as in `f(v, (v[1] = x; 1))`.
function _walk_again!(w::_StoreReader, values::Vector{_Storage}, parts, changing::Int)
    changing > 1 || return
    env = copy(w.env)
    for k in 1:changing-1
        ex = parts[k]
        (ex isa LineNumberNode || Meta.isexpr(ex, :->)) && continue
        again = Meta.isexpr(ex, :...) ? _part(w.memo, _read_stores!(w, ex.args[1])) :
            ex isa Symbol && haskey(w.env, ex) ? w.env[ex] : _read_stores!(w, ex)
        values[k] = _meet(w.memo, values[k], again)
    end
    _join_env!(w, env)
end

function _read_store_name!(w::_StoreReader, name::Symbol)
    haskey(w.env, name) && return _by_name!(w, name, _used_anywhere!(w, w.env[name]))
    (name === :end || name === :begin) && return _unnamed(Int)
    w.captures isa NamedTuple && haskey(w.captures, name) || return _read_global!(w, w.mod, name)
    value = getfield(w.captures, name)
    w.loose || _holds_writer(value, w.memo) && _loosen!(w)
    _by_name!(w, name, _unnamed(Core.Typeof(value)))
end
function _read_global!(w::_StoreReader, mod::Module, name::Symbol)
    w.loose || _holds_writer(_named_callee(mod, name), w.memo) && _loosen!(w)
    _by_name!(w, name, _unnamed(_global_type(mod, name)))
end
# The value `s` of `name`. Where this ends in `!` and `s` is a closure or an object,
# such as `scale!` in `foreach(scale!, rows)`, only the name says that it writes.
function _by_name!(w::_StoreReader, name::Symbol, s::_Storage)
    _writing_name(name) || return s
    T = s.type
    T isa Type && T <: Union{Number,AbstractArray,AbstractString,Symbol,Tuple,NamedTuple} && return s
    _any_of(g -> g === nothing || !(g isa Tuple) && _told_by_name(g, w.memo), _callables(T, w.memo)) || return s
    _loosen!(w)
    _Storage(s.own, s.held, _type_join(T, typeof(_write_anything!)))
end
# A function the source defines, used as a value: it may be called anywhere, on
# anything.
function _used_anywhere!(w::_StoreReader, s::_Storage)
    s.type isa _OneOf && !w.memo.shown || return s
    places = _everything(s)
    for part in s.type.parts
        part isa Tuple || continue
        given, writes = _on_anything!(w, part, _join_places(_everything(w.env), _everything(w.hidden)))
        places = _join_places(places, given)
        w.makes |= writes
    end
    _storage(places, places, s.type)
end
# The definition `f` on any of `places` and another value: what it gives of `places`,
# and whether it writes into that value.
function _on_anything!(w::_StoreReader, f::Tuple, places::_Places)
    other = Symbol("#passed_", objectid(f[2]))
    marks = _Places(((other, 0), (other, 1)))
    any = _anything(union(places, marks), Any)
    # As each argument, by position and by keyword.
    s = _read_function!(w, f..., _Arguments(_Storage[any, any], Symbol[:...], 1, Any[], Tuple{Int,Any}[]))
    setdiff(_everything(s), marks), !isdisjoint(marks, w.written)
end
# `f(x) = …` in a source adds a method to its `f`.
function _define!(w::_StoreReader, signature, body)
    call = _defined_call(signature)
    name = call.args[1]
    name isa Symbol || return _unnamed(Any)
    s = _definition(call.args[2:end], body)
    before = get(w.env, name, nothing)
    _set!(w, name, before !== nothing && before.type isa _OneOf ? _storage_join(before, s) : s)
end
# `f(x)` of `f(x::T)::S where {T}`, or `nothing`.
function _defined_call(signature)
    while Meta.isexpr(signature, (:where, :(::))) && Meta.isexpr(signature.args[1], (:where, :(::), :call))
        signature = signature.args[1]
    end
    Meta.isexpr(signature, :call) ? signature : nothing
end
_global_type(mod::Module, name::Symbol) = _in_latest_world(_constant_type, mod, name)
function _constant_type(mod::Module, name::Symbol)
    holder = _binding_holder(mod, name)
    holder !== nothing && isdefined(holder, name) && isconst(holder, name) ? Core.Typeof(getglobal(holder, name)) : Any
end
# The type of a call by the types of its arguments; `f` is `nothing` for a
# function that is not known. A call that Julia finds to throw says nothing here,
# as the types are bounds.
Base.@nospecializeinfer function _call_type(@nospecialize(f), types::Vector{Any})
    T = f !== nothing && _all_of(T -> T isa Type && T !== Any && T !== Union{} && !_may_be_unknown(T), types) ?
        _in_latest_world(_static_type, f, types...) : Any
    T isa Type && T !== Union{} && T !== Any && return T
    # The memory of a value is known as such whatever the value is, and what is
    # made of a pointer may be one, as in `convert(Ptr{UInt8}, p)`.
    f isa Function && _symbol_in(_nameof(f), (:pointer, :pointer_from_objref, :unsafe_convert)) ||
        _any_of(_holds_pointer, types) ? Ptr : Any
end

function _read_arms!(w::_StoreReader, args, conditional::Bool)
    conditional && _read_stores!(w, args[1])
    before = copy(w.env)
    value, after = nothing, nothing
    for a in (conditional ? args[2:end] : args)
        # The operands of `&&` and `||` run one after the other.
        w.env = copy(conditional || after === nothing ? before : after)
        arm = _read_stores!(w, a)
        value = value === nothing ? arm : _meet(w.memo, value, arm)
        after === nothing || _join_env!(w, after)
        after = w.env
    end
    # An `if` without `else` leaves the names as they were.
    conditional && length(args) == 3 || _join_env!(w, before)
    value === nothing ? _unnamed(Nothing) : value
end
# `try … catch err … else … finally … end`: any statement of the first part may
# be the last one that runs.
function _read_try!(w::_StoreReader, args)
    part(k) = length(args) >= k && args[k] !== false ? args[k] : nothing
    outer, w.tried = w.tried, copy(w.env)
    value = _read_stores!(w, args[1])
    part(5) === nothing || (value = _read_stores!(w, part(5)))
    if part(3) !== nothing
        after, w.env = w.env, copy(w.tried)
        # What was thrown may hold anything.
        args[2] isa Symbol && _set!(w, args[2], w.memo.shown ? _unnamed(Any) : _anything(_everything(w.env), Any))
        value = _meet(w.memo, value, _read_stores!(w, part(3)))
        _join_env!(w, after)
    end
    if part(4) !== nothing
        _join_env!(w, w.tried)
        _read_stores!(w, part(4))
    end
    tried, w.tried = w.tried, outer
    outer === nothing || mergewith!((a, b) -> _meet(w.memo, a, b), outer, tried)
    value
end
function _join_env!(w::_StoreReader, other::Dict{Symbol,_Storage})
    for (name, s) in other
        w.env[name] = haskey(w.env, name) ? _meet(w.memo, w.env[name], s) : s
    end
end
# Whether `later`, a join with `before`, says no more than it.
_same_env(later::Dict{Symbol,_Storage}, before::Dict{Symbol,_Storage}) = length(later) == length(before) &&
        _all_of(keys(later)) do name
    a, b = later[name], before[name]
    length(a.own) == length(b.own) && length(a.held) == length(b.held) &&
        (a.type isa _OneOf ? b.type isa _OneOf && length(a.type.parts) == length(b.type.parts) : a.type === b.type)
end

function _read_iterations!(w::_StoreReader, spec)
    if Meta.isexpr(spec, :block) || Meta.isexpr(spec, :filter)
        # `filter` holds its condition first.
        _each(a -> _read_iterations!(w, a), spec.head === :filter ? spec.args[2:end] : spec.args)
        spec.head === :filter && _read_stores!(w, spec.args[1])
    elseif Meta.isexpr(spec, :(=), 2)
        entry = _part(w.memo, _read_stores!(w, spec.args[2]))
        _hide_names!(w, spec.args[1])
        _bind_target!(w, spec.args[1], entry)
    end
end

# Gives the names of an assignment's target the storage of `value`.
function _bind_target!(w::_StoreReader, target, value::_Storage)
    if target isa Symbol
        _set!(w, target, value)
    elseif Meta.isexpr(target, (:tuple, :parameters))
        T = value.type
        for (k, part) in enumerate(target.args)
            positional = target.head === :tuple && !Meta.isexpr(part, (:parameters, :...))
            _bind_target!(w, part, positional && T isa DataType && T <: Tuple && isconcretetype(T) &&
                k <= fieldcount(T) ? _anything(value.held, fieldtype(T, k)) : !w.memo.shown ? _anything(_everything(value), Any) :
                _has_entries(T) ? _anything(value.held, Any) : _unnamed(Any))
        end
    elseif Meta.isexpr(target, (:(::), :..., :kw, :outer)) && !isempty(target.args)
        _bind_target!(w, target.args[1], value)
    elseif Meta.isexpr(target, (:ref, :.))
        _store!(w, target, value, false)
    end
end

function _read_assignment!(w::_StoreReader, target, value)
    if Meta.isexpr(target, (:call, :where, :(::))) && _defined_call(target) !== nothing
        return _define!(w, target, value)
    elseif target isa Symbol && Meta.isexpr(value, :->, 2)
        return _set!(w, target, _definition(_lambda_parameters(value.args[1]), value.args[2]))
    elseif Meta.isexpr(target, :tuple) && Meta.isexpr(value, :tuple) &&
            length(target.args) == length(value.args) &&
            !_any_of(args -> _any_of(a -> Meta.isexpr(a, (:parameters, :...)), args), (target.args, value.args))
        # `a, b = b, a`: every value is read before a name is given one.
        parts = _Storage[_read_stores!(w, a) for a in value.args]
        for (t, part) in _zip(target.args, parts)
            _bind_target!(w, t, part)
        end
        return _made_of(w.memo, _everything(parts), Any)
    end
    s = _read_stores!(w, value)
    _bind_target!(w, target, s)
    s
end

# A store: `x[i] = v`, or `dotted`, `x .= v`. A plain `x.f = v` replaces a field
# of a mutable object and writes into no array.
function _store!(w::_StoreReader, target, value::_Storage, dotted::Bool)
    base = target
    if Meta.isexpr(target, :ref)
        indices = Any[(T = _read_stores!(w, a).type; a === :end || a === :(:) ? Colon : T) for a in target.args[2:end]]
        base = target.args[1]
        whole = _read_stores!(w, base)
        # `xs[i] .= v` writes into the entry, or by a slice into `xs`. By `d[key] = v` or `c[] = v`
        # alone, what is stored into may be a dictionary or a `Ref`.
        (!w.memo.shown || _is_array(whole.type) || whole.type === Any &&
            _any_of(T -> T isa Type && T !== Union{} && T <: Union{Integer,AbstractArray,CartesianIndex,Colon}, indices)) &&
            union!(w.written, dotted ? _everything(whole) : whole.own)
    elseif dotted
        whole = _read_stores!(w, base)
        union!(w.written, whole.own)
    else
        whole = _read_all!(w, target isa Expr ? target.args[1:1] : Any[])
    end
    _hold!(w, base, whole, _everything(_used_anywhere!(w, value)))
end
# What `ex`, whose value is `container`, stands for may hold `places` from here
# on, under each name through which it is reached.
function _hold!(w::_StoreReader, ex, container::_Storage, places::_Places)
    (w.memo.shown || isempty(places) || _numeric_array(container.type)) && return
    stored = _stored_name(ex)
    for (name, now) in copy(w.env)
        name === stored || !_numeric_array(now.type) &&
            !(isdisjoint(now.own, container.own) && isdisjoint(now.held, container.own)) || continue
        issubset(places, now.held) && continue
        w.holds += 1
        _set!(w, name, _storage(now.own, _join_places(now.held, places), now.type))
    end
    for (name, now) in w.hidden
        _numeric_array(now.type) || isdisjoint(now.own, container.own) && isdisjoint(now.held, container.own) && continue
        s = w.hidden[name] = _storage(now.own, _join_places(now.held, places), now.type)
        push!(w.rebound, name)
        tried = w.tried
        tried === nothing || (tried[name] = haskey(tried, name) ? _meet(w.memo, tried[name], s) : s)
    end
end

_lambda_parameters(signature)::Vector{Any} = Meta.isexpr(signature, :tuple) ? signature.args :
    Meta.isexpr(signature, :block) ? _semicolon_parameters(signature) : Any[signature]
# `(x; by = 1) -> …` is a block of its parameters.
function _semicolon_parameters(signature)
    parts = Any[a for a in signature.args if !(a isa LineNumberNode)]
    isempty(parts) ? parts : Any[Expr(:parameters, parts[2:end]...), parts[1]]
end

# The arguments of a call: the positional ones, then those passed by keyword, one
# for each of `names` (`:...` for `; options...`). From position `splat` on, where
# it is not 0, they are entries of a list of unknown length.
struct _Arguments
    values::Vector{_Storage}
    names::Vector{Symbol}
    splat::Int
    # The expression of each, and `(position, a function or its (parameters,
    # body))` of each function among them.
    written_as::Vector{Any}
    functions::Vector{Tuple{Int,Any}}
end
_Arguments(values::Vector{_Storage}, splat::Int = 0) =
    _Arguments(values, Symbol[], splat, Any[], Tuple{Int,Any}[])
_positional(a::_Arguments) = length(a.values) - length(a.names)

function _read_arguments!(w::_StoreReader, arguments)
    values, written_as, functions = _Storage[], Any[], Tuple{Int,Any}[]
    names, named = Symbol[], Any[]
    splat = 0
    # The last argument whose reading has made a value hold more.
    holds, changing = Ref(w.holds), Ref(0)
    noted!() = w.holds == holds[] || (holds[] = w.holds; changing[] = length(values))
    function one!(ex)
        push!(written_as, ex)
        s = Meta.isexpr(ex, :->, 2) ? _definition(_lambda_parameters(ex.args[1]), ex.args[2]) :
            ex isa Symbol && haskey(w.env, ex) ? _by_name!(w, ex, w.env[ex]) : _read_stores!(w, ex)
        for g in _callables(s.type, w.memo)
            g === nothing || push!(functions, (length(written_as), g))
        end
        s
    end
    for a in arguments
        if Meta.isexpr(a, (:parameters, :kw))
            _push_each!(named, a.head === :kw ? Any[a] : a.args)
        elseif Meta.isexpr(a, :...)
            splat == 0 && (splat = length(values) + 1)
            push!(values, _part(w.memo, _read_stores!(w, a.args[1])))
            push!(written_as, a)
        else
            push!(values, one!(a))
        end
        noted!()
    end
    for a in named
        if Meta.isexpr(a, :...)
            push!(names, :...)
            push!(values, _part(w.memo, _read_stores!(w, a.args[1])))
            push!(written_as, a)
        else
            # `f(; x)` is `f(; x = x)`, and `f(; r.x)` is `f(; x = r.x)`.
            name, value = Meta.isexpr(a, :kw, 2) ? (a.args[1], a.args[2]) :
                a isa Symbol ? (a, a) : (Meta.isexpr(a, :.) && a.args[2] isa QuoteNode ? a.args[2].value : :..., a)
            push!(names, name isa Symbol ? name : :...)
            push!(values, one!(value))
        end
        noted!()
    end
    _walk_again!(w, values, written_as, changing[])
    _Arguments(values, names, splat, written_as, functions)
end

# Gives the parameters of a function's definition the storage of `a`, the
# arguments of a call: in order, by keyword, or by their defaults. A trailing
# `xs...` holds the rest.
function _bind_parameters!(w::_StoreReader, parameters, a::_Arguments)
    n, k = _positional(a), 0
    function joined(positions)
        s = _unnamed(Union{})
        for j in positions
            s = _meet(w.memo, s, a.values[j])
        end
        s
    end
    for p in parameters
        Meta.isexpr(p, :parameters) && continue
        k += 1
        rest = _traceable_vararg(p, k)
        if rest !== nothing
            _bind_target!(w, rest[1], _made_of(w.memo, _everything(a.values[(a.splat > 0 ? min(k, a.splat) : k):n]), Any))
            continue
        end
        target, default = Meta.isexpr(p, (:kw, :(=)), 2) ? (p.args[1], p.args[2]) : (p, nothing)
        value = a.splat > 0 && k >= a.splat ? joined(a.splat:n) : k <= n ? a.values[k] : _unnamed(Any)
        (k > n || a.splat > 0) && default !== nothing && (value = _meet(w.memo, value, _read_stores!(w, default)))
        _bind_target!(w, target, value)
    end
    for p in parameters, q in (Meta.isexpr(p, :parameters) ? p.args : ())
        if Meta.isexpr(q, :...)
            _bind_target!(w, q.args[1], _made_of(w.memo, _everything(a.values[n+1:end]), Any))
            continue
        end
        target, default = Meta.isexpr(q, (:kw, :(=)), 2) ? (q.args[1], q.args[2]) : (q, nothing)
        name = Meta.isexpr(target, :(::), 2) ? target.args[1] : target
        given = [n + j for (j, given) in enumerate(a.names) if given === name || given === :...]
        value = joined(given)
        default === nothing || _any_of(j -> a.names[j - n] === name, given) ||
            (value = _meet(w.memo, value, _read_stores!(w, default)))
        _bind_target!(w, target, value)
    end
end

# A function the source defines, over the arguments `a`. It reads and may change
# the names around it, and may call itself, also through others. Such a call takes
# what the reading under way knows so far; all are read again until none of that
# has grown. The last round's readings hold for later calls.
function _read_function!(w::_StoreReader, parameters::Vector{Any}, body, a::_Arguments)
    isempty(w.open) || return _read_local!(w, parameters, body, a)
    before, hidden, w.round = copy(w.env), copy(w.hidden), 0
    while true
        w.round += 1
        w.grew = false
        value = _read_local!(w, parameters, body, a)
        _each(r -> (r.state = w.grew ? :stale : :known), w.latest)
        empty!(w.latest)
        w.grew || return value
        w.env, w.hidden = copy(before), copy(hidden)
    end
end
function _read_local!(w::_StoreReader, parameters::Vector{Any}, body, a::_Arguments)
    readings = get!(() -> Any[], w.readings, body)::Vector{Any}
    values, env = _passed_on(w, _in_sight(w), parameters, body, a)
    k = findfirst(r -> _same_call(r::_LocalReading, parameters, a, env) &&
        _all_of(j -> _equal_storage(r.values[j], values[j]), eachindex(values)) &&
        _all_of(name -> _equal_storage(r.env[name], env[name]), keys(env)), readings)
    found = k === nothing ? nothing : readings[k]::_LocalReading
    if found === nothing || found.state === :stale
        # Beyond this it may do anything to all there is.
        w.count < 1000 && length(w.open) < 100 || return _unread!(w, a)
        w.count += 1
        if found === nothing
            found = _LocalReading(body, parameters, a.names, a.splat, values, env)
            push!(readings, found)
        end
        _read_body!(w, found, a)
    elseif found.state === :open
        found.used = true
    end
    for name in found.set
        s = found.after[name]
        if haskey(w.hidden, name)
            w.hidden[name] = _meet(w.memo, w.hidden[name], s)
            push!(w.rebound, name)
        end
        push!(w.set, name)
        before = w.env[name]
        w.env[name] = _meet(w.memo, before, s)
        _equal_storage(w.env[name], before) || (w.holds += 1)
    end
    tried = w.tried
    tried === nothing || mergewith!((a, b) -> _meet(w.memo, a, b), tried, found.tried)
    found.value
end
# The arguments and names of a call. Those of a function that keeps calling itself
# may differ each time, such as a tuple that grows: from the third time on they are
# joined with those of the last.
function _passed_on(w::_StoreReader, sight::Dict{Symbol,_Storage}, parameters::Vector{Any}, body, a::_Arguments)
    within, last = 0, 0
    for (k, r) in enumerate(w.open)
        r.body === body && _same_call(r, parameters, a, sight) && (within += 1; last = k)
    end
    within < 3 && return a.values, sight
    r = w.open[last]
    values, env = copy(a.values), copy(sight)
    for k in eachindex(values)
        values[k] = _widened(r.values[k], values[k])
    end
    for (name, s) in sight
        env[name] = _widened(r.env[name], s)
    end
    values, env
end
function _read_body!(w::_StoreReader, r::_LocalReading, a::_Arguments)
    returned, jumps, tried = w.returned, w.jumps, w.tried
    set, leaves, hidden, rebound, outer = w.set, w.leaves, w.hidden, w.rebound, w.env
    w.returned, w.jumps, w.tried = _unnamed(Union{}), Dict{Symbol,_Storage}[], Dict{Symbol,_Storage}()
    w.set, w.leaves, w.hidden, w.rebound = Set{Symbol}(), Dict{Symbol,_Storage}[], Dict{Symbol,_Storage}(), Set{Symbol}()
    w.env = copy(r.env)
    r.state = :open
    push!(w.open, r)
    bound = Symbol[]
    _each(p -> _target_names!(bound, p), r.parameters)
    _each(name -> _hide!(w, name), bound)
    _bind_parameters!(w, r.parameters, _Arguments(r.values, a.names, a.splat, a.written_as, a.functions))
    value = _meet(w.memo, _read_stores!(w, r.body), w.returned)
    _each(env -> _join_env!(w, env), w.leaves)
    pop!(w.open)
    push!(w.latest, r)
    r.state = :read
    after = Dict{Symbol,_Storage}()
    for name in w.set
        haskey(r.env, name) || continue
        # Of a parameter's name, only what a called function has set outside.
        outside = name in w.rebound && haskey(w.hidden, name)
        name in bound && !outside && continue
        s = _meet(w.memo, r.env[name], (name in bound ? w.hidden : w.env)[name])
        after[name] = outside ? _meet(w.memo, s, w.hidden[name]) : s
    end
    # A call of it before this end took less than there is.
    late, known = w.round > 3, length(r.set)
    _each(name -> push!(r.set, name), keys(after))
    grew = _grow!(r.after, after, late) | _grow!(r.tried, w.tried::Dict{Symbol,_Storage}, late) | (length(r.set) > known)
    if r.used
        value = _storage_join(r.value, value)
        w.grew |= grew || !_equal_storage(value, r.value)
    end
    r.value = value
    w.returned, w.jumps, w.tried = returned, jumps, tried
    w.set, w.leaves, w.hidden, w.rebound, w.env = set, leaves, hidden, rebound, outer
end
function _unread!(w::_StoreReader, a::_Arguments)
    w.memo.shown && return _unnamed(Any)
    every = _join_places(_join_places(_everything(w.env), _everything(w.hidden)), _everything(a.values))
    union!(w.written, every)
    for (name, s) in w.hidden
        w.hidden[name] = _Storage(every, every, _lasting_type(s.type))
        push!(w.rebound, name)
    end
    for (name, s) in copy(w.env)
        _set!(w, name, _Storage(every, every, _lasting_type(s.type)))
    end
    _anything(every, Any)
end
# Joins what was found with what was known, and gives whether that is more.
function _grow!(known::Dict{Symbol,_Storage}, found::Dict{Symbol,_Storage}, late::Bool)
    grew = false
    for (name, s) in found
        haskey(known, name) || (known[name] = s; grew = true; continue)
        before = known[name]
        joined = late ? _widened(before, s) : _storage_join(before, s)
        _equal_storage(joined, before) || (known[name] = joined; grew = true)
    end
    grew
end
function _widened(before::_Storage, s::_Storage)
    joined = _storage_join(before, s)
    _same_type(before.type, joined.type) ? joined : _Storage(joined.own, joined.held, _lasting_type(joined.type))
end
# Whether a call passes as many arguments to the same function, in sight of the
# same names.
_same_call(r::_LocalReading, parameters::Vector{Any}, a::_Arguments, env::Dict{Symbol,_Storage}) =
    r.splat == a.splat && length(r.values) == length(a.values) && length(r.env) == length(env) &&
    _same_list(r.names, a.names) && _same_list(r.parameters, parameters) && _all_of(name -> haskey(r.env, name), keys(env))
_equal_storage(a::_Storage, b::_Storage) = a === b ||
    length(a.own) == length(b.own) && length(a.held) == length(b.held) && issubset(a.own, b.own) &&
    issubset(a.held, b.held) && _same_type(a.type, b.type)
_same_type(@nospecialize(A), @nospecialize(B)) = A === B || A isa _OneOf && B isa _OneOf && _same_list(A.parts, B.parts)
_same_list(a::Vector{Symbol}, b::Vector{Symbol}) = length(a) == length(b) && _all_of(k -> a[k] === b[k], eachindex(a))
_same_list(a::Vector{Any}, b::Vector{Any}) = length(a) == length(b) && _all_of(k -> _same_part(a[k], b[k]), eachindex(a))
# The list of a function's parameters is made anew each time its definition is read.
_same_part(@nospecialize(a), @nospecialize(b)) = a === b ||
    (a isa Expr ? b isa Expr && a.head === b.head === :parameters && _same_list(a.args, b.args) :
     a isa Tuple{Vector{Any},Any} && b isa Tuple{Vector{Any},Any} && a[2] === b[2] && _same_list(a[1], b[1]))

# `Vector{T}` at the head of a call, by the type `Vector` it names. `T` may be a name
# of the source, so the type of the array it makes is not known.
struct _ParametricArray
    type::Any
end
function _parametric_array(w::_StoreReader, head)
    Meta.isexpr(head, :curly) || return nothing
    named = head.args[1]
    named isa Symbol && (haskey(w.env, named) || w.captures isa NamedTuple && haskey(w.captures, named)) && return nothing
    T = _named_callee(w.mod, named)
    T isa Type && T <: AbstractArray ? _ParametricArray(T) : nothing
end

# The functions a call's head may stand for (`_callables`), and what they hold.
function _read_callees!(w::_StoreReader, head)
    head isa Union{Function,Type,_KernelSourceOp} && return Any[head], _NO_PLACES
    Meta.isexpr(head, :->, 2) && return Any[(_lambda_parameters(head.args[1]), head.args[2])], _NO_PLACES
    if !(head isa Symbol && haskey(w.env, head))
        f = head isa Symbol && w.captures isa NamedTuple && haskey(w.captures, head) ?
            getfield(w.captures, head) : _named_callee(w.mod, head)
        f === nothing && head isa Expr || return Any[f], _NO_PLACES
        array = _parametric_array(w, head)
        array === nothing || return Any[array], _NO_PLACES
    end
    s = head isa Symbol ? w.env[head] : _read_stores!(w, head)
    T = s.type
    known = T isa Type && isconcretetype(T) && !_may_hide_function(T)
    Any[f === nothing && known ? _read_anything : f for f in _callables(T, w.memo)], w.memo.shown ? _NO_PLACES : _everything(s)
end

function _read_call!(w::_StoreReader, head, arguments)
    operator = head isa Symbol ? String(head) : ""
    length(operator) > 1 && first(operator) == '.' && head !== :(..) && head !== :(...) &&
        return _read_dotted_call!(w, Symbol(chop(operator; head = 1, tail = 0)), arguments)
    # In `(a = x; sum)(sort!(a))`, reading the function tells us what `a` names.
    callees, captured = _read_callees!(w, head)
    a = _read_arguments!(w, arguments)
    value = nothing
    for f in callees
        s = f isa Tuple ? _read_function!(w, f..., a) : _read_known_call!(w, f, a, _symbol_name(head), captured)
        value = value === nothing ? s : _meet(w.memo, value, s)
    end
    something(value, _unnamed(Any))
end
function _read_known_call!(w::_StoreReader, @nospecialize(f), a::_Arguments, name, captured::_Places)
    given = _read_passed!(w, f, a)
    s, written = _apply_call!(w, f, a, name)
    s = _storage(_join_places(s.own, captured), _join_places(s.held, captured), s.type)
    # An array that is written into may hold the other arguments from here on.
    for k in written
        _hold!(w, a.written_as[k], a.values[k], _everything(a.values))
    end
    if !w.memo.shown && _may_hide_function(s.type, 1) && _any_of(((_, g),) -> g isa Tuple ?
            last(_on_anything!(w, g, _NO_PLACES)) : _callable_may_store(g, w.memo), a.functions)
        # `Options(a -> (a[1] = 0.0; a))` holds one that writes.
        _loosen!(w)
        s = _Storage(s.own, s.held, _unnamed_function(s.type))
    end
    isempty(given) && return s
    w.memo.shown && !(f isa Function && _symbol_in(_nameof(f), _APPLYING)) && return s
    # What a function passed to `map` gives, the result holds; another call may
    # return it as it is, and so may `map` over what may be a number.
    types = Any[s.type for s in @view a.values[1:_positional(a)]]
    f isa Function && _julia_function(f) && _gathers(_nameof(f), types) &&
            (_nameof(f) !== :map || _any_of(_spreads, types[2:end])) ?
        _storage(s.own, _join_places(s.held, given), s.type) :
        _storage(_join_places(s.own, given), _join_places(s.held, given), s.type)
end
# The name through which `ex` is reached: `x` of `x[i].f`.
function _stored_name(ex)
    while Meta.isexpr(ex, (:ref, :., :...)) && !isempty(ex.args)
        ex = ex.args[1]
    end
    ex
end

# Of Julia's functions that call a function passed to them: those that call it on
# the entries of their other arguments, and those that call it on these.
const _ITERATING = (:map, :map!, :foreach, :broadcast, :broadcast!, :asyncmap, :asyncmap!, :sum, :sum!,
                    :prod, :prod!, :any, :any!, :all, :all!, :count, :count!, :filter, :filter!, :findall,
                    :findfirst, :findlast, :findnext, :findprev, :findmax, :findmin, :mapreduce, :mapfoldl,
                    :mapfoldr, :reduce, :foldl, :foldr, :maximum, :maximum!, :minimum, :minimum!, :extrema,
                    :extrema!, :argmax, :argmin, :accumulate, :accumulate!, :sort, :sort!, :sortperm,
                    :sortperm!, :partialsort, :partialsort!, :issorted, :unique, :unique!, :allunique,
                    :replace, :replace!, :mean, :ntuple)
const _APPLYING = (:|>, :invokelatest)

# Whether a value of type `T` may be a function that is not known.
_may_be_function(@nospecialize(T)) = T isa _OneOf ? _any_of(_may_be_function, T.parts) :
    T isa Union ? _may_be_function(T.a) || _may_be_function(T.b) :
    T === Any || T isa Type && T !== Union{} && T <: Function && !isconcretetype(T)

# Functions passed to `f`: Julia's own call them on the entries of the other
# arguments or on these, a recorded source is read with the function in place,
# and any other may call them on anything it is given.
function _read_passed!(w::_StoreReader, f, a::_Arguments)
    name = f isa Function && _julia_function(f) ? _nameof(f) : nothing
    if _positional(a) > 1 && (_symbol_in(name, _APPLYING) || _symbol_in(name, _ITERATING)) &&
            _may_be_function(a.values[1].type)
        # `map(first(fs), xs)`: a function that is not known, or no function.
        _apply_call!(w, nothing, a, isempty(a.written_as) ? nothing : _symbol_name(a.written_as[1]))
    end
    isempty(a.functions) && return _NO_PLACES
    recorded = name === nothing && f isa Function && !isempty(_known_sources(f, w.memo))
    applying, n = _symbol_in(name, _APPLYING), _positional(a)
    others = [k for k in eachindex(a.values) if !_any_of(q -> first(q) == k, a.functions)]
    each = _Storage[k <= n && applying ? a.values[k] : k <= n && _symbol_in(name, _ITERATING) ? _part(w.memo, a.values[k]) :
                    _anything(_everything(a.values[k]), Any) for k in others]
    any_one = w.memo.shown ? _Arguments(_Storage[_unnamed(Any), _unnamed(Any)], 1) :
        _Arguments(_Storage[_anything(_everything(each), length(each) == 1 ? only(each).type : Any)], 1)
    in_order = (applying || _symbol_in(name, (:map, :foreach, :broadcast))) && _all_of(<=(n), others) && a.splat == 0 ?
        _Arguments(each) : any_one
    places = _NO_PLACES
    for (_, g) in a.functions
        if g isa Tuple
            # What it gives may be a function too: `map(k -> (step(a) = …), 1:2)`.
            places = _join_places(places, _everything(_used_anywhere!(w, _read_function!(w, g..., in_order))))
        elseif !recorded && _callable_may_store(g, w.memo)
            places = _join_places(places, _everything(first(_apply_call!(w, g, in_order))))
        end
    end
    places
end

# `f.(x)`: `f` over the entries, and a new array of the results.
function _read_dotted_call!(w::_StoreReader, head, arguments)
    callees, _ = _read_callees!(w, head)
    a = _read_arguments!(w, arguments)
    # A dotted call over numbers and `Ref`s alone gives the result itself.
    # Its keywords are passed as they are.
    n = _positional(a)
    arrays = _any_of(p -> _spreads(p.type), @view a.values[1:n])
    single = _all_of(p -> p.type isa Type && p.type <: Union{Number,Ref,AbstractString,Symbol}, @view a.values[1:n])
    entries = _Arguments(_Storage[k <= n ? _part(w.memo, p) : p for (k, p) in enumerate(a.values)],
                         a.names, a.splat, a.written_as, a.functions)
    r = _unnamed(Union{})
    for f in callees
        s = if f isa Tuple
            _used_anywhere!(w, _read_function!(w, f..., entries))
        else
            given = _read_passed!(w, f, entries)
            result = first(_apply_call!(w, f, entries, _symbol_name(head)))
            _storage(_join_places(result.own, given), _join_places(result.held, given), result.type)
        end
        r = _meet(w.memo, r, s)
    end
    made = _made_of(w.memo, _everything(r), Any)
    arrays ? made : single ? r : _storage_join(r, made)
end

# Whether only the name a function goes by can say that it writes: a closure or a
# callable object without a recorded source.
_told_by_name(@nospecialize(f), memo) = f === _read_anything || !(f isa Union{Type,_KernelSourceOp}) &&
    !_global_function(typeof(f)) && !(f isa Function && !isempty(_known_sources(f, memo)))
# The effect of calling `f`, `name` where it is spelled: the storage of its
# result, and the arguments that are written into.
function _apply_call!(w::_StoreReader, f, a::_Arguments, name = nothing)
    n, splat = _positional(a), a.splat
    f === _owned_copy && return _unnamed(n == 1 ? a.values[1].type : Any), Int[]
    types = Any[_argument_type(s.type) for s in a.values]
    _any_of(_stands_in, types) && (w.memo.guessed = true)
    T = splat > 0 || !isempty(a.names) || f isa _ParametricArray ? Any : _call_type(f, types)
    if _all_of(_is_unnamed, a.values)
        # It has nothing to write into, but may give a function that writes.
        f === nothing || !_may_hide_function(T, 1) || !_callable_may_store(f, w.memo) ||
            (T = _given_type!(w, T, _call_effect(f, types, splat, _tuple(a.names), w.memo)))
        return _unnamed(T), Int[]
    end
    named = name isa Symbol && _writing_name(name)
    if f === nothing || named && _told_by_name(f, w.memo)
        # What it does is unknown, save by a name that says it writes.
        everything = _everything(a.values)
        if w.memo.shown
            stored = named ? _named_array(f, types[1:n], splat) : Int[]
            union!(w.written, _everything(a.values[stored]))
            return _unnamed(T), stored
        end
        if !w.loose && !named
            union!(w.maybe, everything)
            return _anything(everything, T), Int[]
        end
        union!(w.written, everything)
        return _anything(everything, T), collect(eachindex(a.values))
    end
    effect = _call_effect(f, types, splat, _tuple(a.names), w.memo)
    positions(k) = splat > 0 && splat <= k <= n ? (w.memo.shown ? (1:0) : splat:n) : k <= length(a.values) ? (k:k) : (1:0)
    function places(list)
        all = _NO_PLACES
        for (k, level) in list, j in positions(k)
            s = a.values[j]
            all = _join_places(all, level > 0 ? s.held : splat > 0 && k >= splat ? _everything(s) : s.own)
        end
        all
    end
    T = _given_type!(w, T, effect)
    effect.loose && !isempty(effect.written) && _any_of(_may_hide_function, types) && _loosen!(w)
    stored = w.loose ? _joined(effect.written, effect.maybe) : effect.written
    w.loose || union!(w.maybe, places(effect.maybe))
    union!(w.written, places(stored))
    _storage(places(effect.own), places(effect.held), T), unique!(Int[j for (k, _) in stored for j in positions(k)])
end

# What a call of `f` may write, and what the value it returns owns and holds, as
# `(position of an argument, 0 for itself or 1 for what it holds)`, with the
# arguments passed by keyword after the positional ones (`_Arguments`).
const _Shared = Vector{Tuple{Int,Int}}
struct _CallEffect
    written::_Shared
    own::_Shared
    held::_Shared
    # What it passes to functions that are not known, and whether it has seen one
    # that writes as a value (`_StoreReader`).
    maybe::_Shared
    loose::Bool
end
_CallEffect(written::_Shared, own::_Shared, held::_Shared) = _CallEffect(written, own, held, _Shared(), false)
# The type of a call's result. Where the function has seen or made one that writes,
# the result may be or hold it, and the type of a closure does not say so.
function _given_type!(w::_StoreReader, @nospecialize(T), effect::_CallEffect)
    effect.loose && _may_hide_function(T, 1) || return T
    _loosen!(w)
    _unnamed_function(T)
end
_unnamed_function(@nospecialize(T)) = T isa Type && T <: Function ? Function : Any
# One of a recorded source: what is known so far while it is being read, whether a
# call has taken that, and its state, as in `_LocalReading`.
mutable struct _ReadEffect
    effect::_CallEffect
    state::Symbol
    used::Bool
end
_shared(positions, levels = 0:1) = _Shared([(k, level) for k in positions for level in levels])

# Whether a method that is neither Julia's own nor ours may be what a call of the type `A`, or of
# `A` with its parameters, runs. The arguments from `splat` on are spread, in any number, and
# where types are `guessed`, they say nothing.
function _made_by_another(@nospecialize(A), types::Vector{Any}, splat::Int, names::Tuple, guessed::Bool)
    isempty(names) || return true
    given = Any[!guessed && T isa Type && T !== Union{} && !_may_be_unknown(T) ? T : Any for T in types]
    splat > 0 && (given = Any[given[1:splat-1]; Vararg{Any}])
    found = Base._methods_by_ftype(Tuple{Type{<:A},given...}, -1, _task_world())
    # `Type{<:A}` holds `Type{Union{}}` as well, which the constructors of any other type match.
    found === nothing || _any_of(found) do m
        !_record_library_module(m.method.module) && Base.unwrap_unionall(m.spec_types).parameters[1] !== Type{Union{}}
    end
end

function _call_effect(@nospecialize(f), types::Vector{Any}, splat::Int, names::Tuple, memo)
    n = length(types) - length(names)
    everything = _shared(1:length(types))
    f === _owned_here && return _CallEffect(_Shared(), _shared(1:1, 0:0), _shared(1:1, 1:1))
    memo.shown && f isa Union{Type,_ParametricArray} && return _CallEffect(_Shared(), _Shared(), _Shared())
    A = f isa _ParametricArray ? f.type : f
    if A isa Type && A <: AbstractArray
        empty = !isempty(types) && types[1] === UndefInitializer
        # A constructor of the author's may keep the array it is given. One call is not asked about:
        # `Vector(x)`, without parameters, with an `x` of no known type is taken for Julia's.
        open = (f === Vector || f === Matrix || f === Array) && splat == 0 && length(types) == 1 &&
            only(types) === Any && isempty(names)
        (empty || A <: Array && !open) && _made_by_another(A, types, splat, names, memo.guessed) &&
            return _CallEffect(_Shared(), everything, everything)
        # `Vector{T}(undef, n)` has nothing in it yet, and `n` is only its size.
        empty && return _CallEffect(_Shared(), _Shared(), _Shared())
        A <: Array && return _CallEffect(_Shared(), _Shared(), _shared(1:length(types), 1:1))
    end
    records = f isa _KernelSourceOp ? _operation_records(f, n) :
        f isa Function ? filter(r -> splat > 0 || _takes(r[1], n), _known_sources(f, memo)) : ()
    # A call may run a method without a recorded source beside those with one.
    memo.shown && f isa Function && !isempty(records) && length(records) <
        length(_in_latest_world(_seen_methods, f, splat > 0 ? Tuple{Vararg{Any}} : NTuple{n,Any})) &&
        return _CallEffect(_Shared(), _Shared(), _Shared())
    isempty(records) || return _recorded_effect(f, records, types, splat, names, memo)
    memo.shown && return _shown_effect(f, types[1:n], splat)
    f isa Union{Type,_KernelSourceOp} || _plain_function(typeof(f)) || !_type_may_store(typeof(f), memo) ||
        return _CallEffect(everything, everything, everything)
    f isa Function || return _CallEffect(_Shared(), everything, everything)
    writes = f !== (!) && _writing_name(_nameof(f))
    if !_julia_function(f)
        return _CallEffect(writes ? everything : _Shared(), everything, everything)
    elseif writes
        written = _shared(_mutated_positions(f, types[1:n]), 0:0)
        # An array passed by keyword is one to work in.
        return _CallEffect(_Shared([written; _shared(n+1:length(types), 0:0)]), written, everything)
    end
    own, held = _result_shares(f, types, n, splat, names)
    scratch = findfirst(name -> name === :scratch, names)
    _CallEffect(scratch === nothing ? _Shared() : _shared((n + scratch,), 0:0), own, held)
end
# What the name of a function without a recorded source proves of a call with the positional
# arguments `types`: which array a function `f!` writes into, and that a view is one.
function _shown_effect(@nospecialize(f), types::Vector{Any}, splat::Int)
    none = _Shared()
    f isa Function && splat == 0 && !isempty(types) || return _CallEffect(none, none, none)
    julia = _julia_function(f)
    if f !== (!) && _writing_name(_nameof(f))
        written = julia ? _shared(filter(k -> _is_array(types[k]), _mutated_positions(f, types, true)), 0:0) :
            _shared(_named_array(f, types, splat), 0:0)
        return _CallEffect(written, julia ? written : none, none)
    end
    julia && _symbol_in(_nameof(f), _VIEWING) && (types[1] === Any || types[1] isa Type && types[1] <: _VIEWED) ? _CallEffect(none, _shared(1:1, 0:0), _shared(1:1, 1:1)) :
        _CallEffect(none, none, none)
end
# Whether a call with `n` positional arguments may be one of a definition with
# these parameters.
function _takes(parameters, n::Int)
    formals = Any[p for p in parameters if !Meta.isexpr(p, :parameters)]
    vararg = !isempty(formals) && _traceable_vararg(last(formals), length(formals)) !== nothing
    needed = _sum_of(p -> !Meta.isexpr(p, :kw), formals) - vararg
    needed <= n && (vararg || n <= length(formals))
end

# A function may call itself, also through others. Such a call takes what the
# reading under way knows so far; all are read again until none of that has grown.
function _recorded_effect(@nospecialize(f), records, types::Vector{Any}, splat::Int, names::Tuple, memo)
    memo.depth == 0 || return _read_effect!(f, records, types, splat, names, memo)
    try
        while true
            memo.grew = false
            effect = _read_effect!(f, records, types, splat, names, memo)
            _each(r -> ((r::_ReadEffect).state = memo.grew ? :stale : :known), memo.latest)
            empty!(memo.latest)
            memo.grew || return effect
        end
    finally
        # An error leaves readings that were not finished.
        memo.depth == 0 || (memo.depth = 0; empty!(memo.open); empty!(memo.latest); empty!(memo.effects))
    end
end
function _read_effect!(@nospecialize(f), records, types::Vector{Any}, splat::Int, names::Tuple, memo)
    # A tuple that grows with every call of itself has a new type each time.
    within = get(memo.open, f, 0)::Int
    if within >= 3
        memo.shown && return _CallEffect(_Shared(), _Shared(), _Shared())
        # One of the functions that this forgets may write.
        everything = _shared(1:length(types))
        _any_of(T -> _type_may_store(T, memo), types) && return _CallEffect(everything, everything, everything)
        types = Any[Any for _ in types]
    end
    r = get!(() -> _ReadEffect(_CallEffect(_Shared(), _Shared(), _Shared()), :stale, false),
             memo.effects, (f, _tuple(types), splat, names, memo.guessed))::_ReadEffect
    r.state === :open && (r.used = true)
    r.state === :stale || return r.effect
    r.state = :open
    memo.depth += 1
    memo.open[f] = within + 1
    known, found = r.effect, _read_records(records, types, splat, names, memo)
    memo.open[f] = within
    memo.depth -= 1
    push!(memo.latest, r)
    r.state = :read
    r.effect = _CallEffect(_joined(known.written, found.written), _joined(known.own, found.own),
                           _joined(known.held, found.held), _joined(known.maybe, found.maybe), known.loose || found.loose)
    r.used && !_same_effect(r.effect, known) && (memo.grew = true)
    r.effect
end
_joined(a::_Shared, b::_Shared) = isempty(a) ? b : sort!(collect(union!(Set{Tuple{Int,Int}}(a), b)))
_same_effect(a::_CallEffect, b::_CallEffect) =
    a.written == b.written && a.own == b.own && a.held == b.held && a.maybe == b.maybe && a.loose == b.loose
function _read_records(records, types::Vector{Any}, splat::Int, names::Tuple, memo)
    # Argument `k` goes by the name `#k` here.
    argument = _symbol_dict(Int, (Symbol("#", k), k) for k in eachindex(types))
    values = _Storage[_parameter_storage(Symbol("#", k), _parameter_type(T)) for (k, T) in enumerate(types)]
    a = _Arguments(values, _push_each!(Symbol[], names), splat, Any[], Tuple{Int,Any}[])
    written, own, held, maybe = ntuple(_ -> Set{Tuple{Int,Int}}(), 4)
    given = !memo.shown && _any_of(T -> _type_may_store(T, memo), types)
    seen = given
    for (number, (parameters, body, mod, captures)) in enumerate(records)
        w, value = _read_loosely(given, memo) do loose
            reader = _store_reader(mod, captures, Dict{Symbol,_Storage}(), memo)
            reader.loose = loose
            _bind_parameters!(reader, parameters, a)
            # The value may be a function that it defines, and be called anywhere.
            reader, _used_anywhere!(reader, _meet(memo, _read_stores!(reader, body), reader.returned))
        end::Tuple{_StoreReader,_Storage}
        seen |= w.loose || w.makes
        # Which of several definitions a call runs is not asked: proven is what each of them does.
        memo.shown && number > 1 && _each(((list, places),) -> filter!(((k, level),) -> (Symbol("#", k), level) in places, list),
            ((written, w.written), (own, value.own), (held, value.held)))
        memo.shown && number > 1 && continue
        for (list, places) in ((written, w.written), (own, value.own), (held, value.held), (maybe, w.maybe)),
                (name, level) in places
            haskey(argument, name) && push!(list, (argument[name], level))
        end
    end
    _CallEffect(sort!(collect(written)), sort!(collect(own)), sort!(collect(held)), sort!(collect(maybe)), seen)
end
# Reads again from the start where a function that writes was seen only after a call
# of one that is not known: that call may have put one argument into another. Or where a type
# was guessed only after a constructor was asked about by its types.
function _read_loosely(read, loose::Bool, memo)
    guessed = memo.guessed
    w, value = read(loose)
    guessed === memo.guessed || ((w, value) = read(loose))
    loose || !w.loose || isempty(w.maybe) ? (w, value) : read(true)
end

# Whether `f` is Julia's own: of Base, Core or a standard library.
function _julia_function(@nospecialize(f))
    mod = _module_root(_parentmodule(f))
    mod === Base || mod === Core || nameof(mod) in
        (:LinearAlgebra, :Random, :Statistics, :SparseArrays, :SuiteSparse)
end

# Whether a function of this name says that it writes into an argument.
_writing_name(name::Symbol) = endswith(String(name), "!") && !_symbol_in(name, (:!, :.!))

# The positional arguments one of Julia's functions whose name ends in `!` writes
# into, by their documentation: the first that is no function, but for these.
const _MUTATED = Dict{Symbol,Vector{Int}}(
    :axpy! => [3], :axpby! => [4], :lmul! => [2], :read! => [2], :readbytes! => [2], :reflectorApply! => [3],
    # Both a result and what it is computed from, or a matrix pair.
    :rotate! => [1, 2], :reflect! => [1, 2], :eigen! => [1, 2], :eigvals! => [1, 2], :svd! => [1, 2],
    :svdvals! => [1, 2], :schur! => [1, 2], :permute!! => [1, 2], :invpermute!! => [1, 2],
    :findmax! => [1, 2], :findmin! => [1, 2], :lowrankupdate! => [1, 2], :lowrankdowndate! => [1, 2])
# The argument that a function `f!` writes into by Julia's convention: the first, or the one
# after a function.
function _named_position(types::Vector{Any})
    k = findfirst(T -> !(T isa Type && T <: Function), types)
    k === nothing ? Int[] : Int[k]
end
_is_array(@nospecialize(T)) = T isa Type && T !== Union{} && T <: AbstractArray
# Where the name is all that is known, only an array by its type counts as written into: an
# `f!(rng)` advances a generator.
_named_array(@nospecialize(f), types::Vector{Any}, splat::Int) = f === _write_anything! || f === _unexpanded! ? Int[] :
    filter(k -> _is_array(types[k]) && (splat == 0 || k < splat), _named_position(types))
# The positions that one of Julia's functions writes into. Which it is can depend on types that
# are not known, or the function has a convention of its own (BLAS): then all it may be, and
# none if only what is `certain` is asked for.
function _mutated_positions(@nospecialize(f), types::Vector{Any}, certain::Bool = false)
    types = Any[_may_be_unknown(T) ? Any : T for T in types]
    n, name = length(types), _nameof(f)
    (_symbol_in(nameof(_parentmodule(f)), (:BLAS, :LAPACK, :CHOLMOD, :UMFPACK)) || name === :sparse!) &&
        return certain ? Int[] : collect(1:n)
    certain && _symbol_in(name, (:seed!, :lowrankupdate!, :lowrankdowndate!)) && return Int[]
    haskey(_MUTATED, name) && return filter(<=(n), _MUTATED[name])
    name === :ldiv! && return Int[min(n, n == 2 ? 2 : 1)]
    # `quantile!(q, v, p)` sorts `v`, and the sparse `permute!(X, A, p, q, C)`
    # works in `C`.
    name === :quantile! && return n == 3 ? [1, 2] : Int[min(n, 1)]
    name === :permute! && n > 4 && return Int[1; 5:n]
    if _symbol_in(name, (:rand!, :randn!, :randexp!, :shuffle!, :randperm!, :randcycle!, :randsubseq!))
        # The first array, after a generator that may be left out.
        k = something(findfirst(T -> T isa Type && T <: AbstractArray, types), n)
        may = Int[j for j in 1:k if !(types[j] isa Type) || typeintersect(types[j], AbstractArray) !== Union{}]
        return certain && length(may) > 1 ? Int[] : may
    end
    _symbol_in(name, (:map!, :broadcast!, :accumulate!, :filter!, :asyncmap!, :mergewith!)) &&
        return Int[min(n, 2)]
    # `replace!(f, x)` and `sum!(f, r, A)`, also with an `f` of unknown type.
    n > 1 && types[1] === Any && _symbol_in(name, (:replace!, :unique!, :sum!, :prod!, :any!, :all!, :count!,
        :maximum!, :minimum!, :extrema!, :mapreducedim!, :get!)) && return certain ? Int[] : [1, 2]
    _named_position(types)
end

# What the result of one of Julia's functions owns and holds of its arguments
# (`_CallEffect`): nothing for `_NEW`, their entries for `_COPYING`, any of them
# for `_GATHERING`. A result of `_SAME` is an argument or a view of it.
const _NEW = (:similar, :zeros, :ones, :falses, :trues, :+, :-, :*, :/, :\, :exp, :log, :sqrt, :randn,
              :length, :size, :axes, :eachindex, :ndims, :eltype)
const _COPYING = (:copy, :collect, :sort, :reverse, :permutedims, :filter, :unique, :cumsum,
                  :cumprod, :circshift, :triu, :tril)
const _GATHERING = (:map, :fill, :vcat, :hcat, :cat, :stack, :tuple, :vect)
const _SAME = (:identity, :vec, :reshape, :view, :parent, :convert, :oftype, :adjoint, :transpose, :float,
               :real, :conj, :complex, :dropdims, :selectdim, :reinterpret)
# A result that is its first argument, or a view of it, for certain. The conversions in `_SAME`
# can make a new array: `float(x)` of whole numbers.
const _VIEWING = (:identity, :vec, :reshape, :view, :maybeview, :parent, :adjoint, :transpose, :dropdims, :selectdim)
# The `vec` or `transpose` of a static array is a new one.
const _VIEWED = Union{DenseArray,SubArray,Base.ReshapedArray,Base.ReinterpretArray,LinearAlgebra.Adjoint,LinearAlgebra.Transpose}
# Those that may give one of their arguments, also where that is an array of
# numbers and the result another.
const _CHOOSING = (:ifelse, :something, :coalesce, :get, :max, :min, :merge, :reduce, :foldl, :foldr,
                   :mapreduce, :mapfoldl, :mapfoldr, :invoke, :invokelatest, :|>,
                   :inferencebarrier,
                   :compilerbarrier, :unalias, :broadcastable, :materialize, :maybeview, :unsafe_wrap,
                   :values, :to_index)
# Whether Julia's function of this name gives a new array or tuple of what the
# function passed to it returns. Over numbers alone `map` gives the result itself,
# and so does `broadcast` over numbers and `Ref`s.
_gathers(name::Symbol, types::Vector{Any}) = name === :broadcast ? _any_of(_spreads, types) :
    name === :map ? !_all_of(T -> T isa Type && T <: Number, types[2:end]) : _symbol_in(name, _GATHERING)
# `repeat(x)` returns x itself. A splat may be empty, and a keyword
# count may still be `nothing` when the caller supplies it.
function _repeat_counted(types, n, splat, names)
    n >= 2 && (splat == 0 || splat > 2) && return true
    # Options that follow can set the count to `nothing` again.
    _any_of(name -> name === :..., names) && return false
    for (i, name) in pairs(names)
        name === :inner || name === :outer || continue
        T = types[n + i]
        T isa Type && T !== Union{} && !(Nothing <: T) && !_stands_in(T) && return true
    end
    false
end
# `n` of the arguments are positional.
function _result_shares(@nospecialize(f), types::Vector{Any}, n::Int, splat, names)
    name, each = _nameof(f), 1:length(types)
    same, all = (_shared(each, 0:0), _shared(each, 1:1)), _shared(each)
    # `pointer(x) + 8`.
    _any_of(_holds_pointer, types) && return all, all
    # Unary `+x` and `*(x)` are `x`.
    length(types) == 1 && (f === (+) || f === (*)) && return same
    _symbol_in(name, _SAME) && return same
    _symbol_in(name, _NEW) && return _Shared(), _Shared()
    # `permutedims` of a vector is a view of it in the shape of a row.
    name === :permutedims && length(types) == 1 && !(types[1] isa Type && types[1] <: Matrix) && return all, all
    f === repeat && !_repeat_counted(types, n, splat, names) && return same
    (f === repeat || _symbol_in(name, _COPYING)) && return _Shared(), _shared(each, 1:1)
    _gathers(name, types[1:n]) && return _Shared(), all
    # A plain array of numbers, computed from numbers and plain arrays of numbers.
    # `nonzeros` of a sparse matrix is a part of it.
    if !_symbol_in(name, _CHOOSING) &&
            _all_of(T -> _holds_no_array(T) || _numeric_array(T) && T <: Union{Array,BitArray}, types)
        T = _call_type(f, types)
        T isa Type && T <: Union{Array,BitArray} && _numeric_array(T) && return _Shared(), _Shared()
    end
    all, all
end

# --- recorded sources -------------------------------------------------------

# The methods of `f` for arguments of the types `types`, as the running task sees
# them, also in a generator, where Julia's `methods` has no answer.
function _seen_methods(f, types)
    found = Base._methods_by_ftype(Base.signature_type(f, types), -1, _task_world())
    found === nothing ? Method[] : Method[match.method for match in found]
end
# What `registry` (`_traceable_source` or `_traceable_keyword_source`) holds for `f`,
# one record per method `@traceable` saw.
function _registered_records(registry, f)
    f isa Type && return ()
    records = Tuple[]
    for m in _seen_methods(registry, Tuple{Type{typeof(f)},Vararg{Any}})
        signature = Base.unwrap_unionall(m.sig)
        length(signature.parameters) >= 2 && signature.parameters[2] == Type{typeof(f)} ||
            continue
        last = signature.parameters[end]
        fixed = length(signature.parameters) - 2 - Base.isvarargtype(last)
        count = Base.isvarargtype(last) && isdefined(last, :N) && last.N isa Int ? last.N : 0
        record = Base.invoke(registry, Base.tuple_type_tail(m.sig), typeof(f),
                             _ntuple(_ -> Union{}, fixed + count)...)
        record isa Tuple && length(record) >= 6 && push!(records, record)
    end
    records
end
# Every definition of `f` that `@traceable` saw, as `(parameters, body, module,
# captures)`, looked up once: also one whose signature the sources above do not
# describe, with a default, a keyword or an argument that is taken apart. None for
# Julia's own functions unless the caller asks for their extensions.
function _known_sources(@nospecialize(f), memo)
    !memo.include_extensions && _julia_function(f) && return Any[]
    get!(() -> _in_latest_world(_found_sources, f), memo.sources, f)::Vector{Any}
end
function _found_sources(f)
    found = Any[]
    for record in _registered_records(_traceable_source, f)
        parameters = _push_each!(Any[], record[1])
        record[6] === true && (parameters[end] = Expr(:..., parameters[end]))
        push!(found, (parameters, record[2], record[3], (;)))
    end
    for m in _seen_methods(_traceable_form, Tuple{Type{typeof(f)},Val})
        signature = Base.unwrap_unionall(m.sig)
        signature.parameters[2] == Type{typeof(f)} || continue
        parameters, body, mod, captures... = _traceable_form(typeof(f), signature.parameters[3].instance)
        push!(found, (_push_each!(Any[], parameters), body, mod, isempty(captures) ? (;) : _told_captures(only(captures))))
    end
    found
end
# The values a definition holds. Where the definition's name for a function ends in `!`, the
# function's own name does not, and no source of it is known, the definition's name says that
# it writes: it counts as a function that is not known. What Julia's own functions do is known.
_told_captures(captures::NamedTuple) = NamedTuple{keys(captures)}(Tuple(Any[
    _told_capture(name, getfield(captures, name)) ? _read_anything : getfield(captures, name) for name in keys(captures)]))
_told_capture(name::Symbol, @nospecialize(f)) = _writing_name(name) && f isa Function && !_julia_function(f) &&
    !_writing_name(_nameof(f)) && isempty(_registered_records(_traceable_source, f)) &&
    isempty(_seen_methods(_traceable_form, Tuple{Type{typeof(f)},Val}))
# `f(args...)` with every definition made so far, which the running task may not
# see: a helper can be defined in the call that prepares its kernel. The endpoint
# of an object's value is compiled in a generator (`_kernel_object_value_body`),
# which runs in the world the object was defined in, before its helpers may have
# been, and where `invokelatest` changes nothing.
_in_latest_world(@nospecialize(f), @nospecialize(args...)) = ccall(:jl_is_in_pure_context, Bool, ()) ?
    Core._call_in_world_total(typemax(UInt), f, args...) : Base.invokelatest(f, args...)
# The same for the operation of a kernel that another one calls in a branch, a
# loop or a closure, where it stands in the source itself.
function _operation_records(@nospecialize(op::_KernelSourceOp), n::Int)
    source = getfield(op, :source)
    source isa Expr || return ()
    names = _source_parameter_names(op, source, n)
    names === nothing && return ()
    spelled = _source_symbols!(Set{Symbol}(), source)
    ((Any[_spelled_parameter_name(name, spelled) for name in names], source,
      _kernel_endpoint_source_module(op), _operation_captures(op)),)
end

# What the head of a call names in `mod`, `nothing` where that is not fixed.
function _named_callee(mod::Module, head)
    head isa QuoteNode && return head.value
    head isa GlobalRef && return _in_latest_world(_defined_global, head.mod, head.name)
    head isa Symbol && return _in_latest_world(_defined_global, mod, head)
    if Meta.isexpr(head, :., 2) && head.args[2] isa QuoteNode
        owner = _named_callee(mod, head.args[1])
        name = head.args[2].value
        name isa Symbol && owner !== nothing || return nothing
        owner isa Module && return _in_latest_world(_defined_global, owner, name)
        return isdefined(owner, name) ? getfield(owner, name) : nothing
    end
    nothing
end
# A source's own names are looked up too. `mod` may define one of them later, so
# nothing is bound in it (`_binding_holder`).
function _defined_global(mod::Module, name::Symbol)
    holder = _binding_holder(mod, name)
    holder !== nothing && isdefined(holder, name) ? getglobal(holder, name) : nothing
end

# Whether `ex` can hold a write at all: a store, a call of a function whose name
# ends in `!`, or the name of one that can. The typed reading above runs only
# where this holds, so a plan without one costs a walk over its sources.
function _may_store(ex, mod::Module, captures, memo)
    ex isa Expr || return ex isa Symbol && _writing_name(ex) || _value_may_store(ex, mod, captures, memo)
    head, args = ex.head, ex.args
    (head === :quote || head === :inert) && return false
    if (head === :(=) || _write_updating(head)) && !isempty(args)
        Meta.isexpr(args[1], (:ref, :., :tuple)) && _stores_into(args[1]) && return true
    elseif _write_dotted(head)
        return true
    elseif head === :macrocall
        # What it stands for: `@. y = x` is a store. These only wrap code.
        _symbol_in(_named_macro(args[1]), (Symbol("@inbounds"), Symbol("@simd"), Symbol("@view"), Symbol("@views"))) ||
            return _may_store(_macro_code(mod, ex, memo), mod, captures, memo)
    elseif head === :. && length(args) == 2 && args[2] isa QuoteNode
        # `Module.f`, or a field.
        field = args[2].value
        (field isa Symbol && _writing_name(field) || _value_may_store(ex, mod, captures, memo)) && return true
        return _may_store(args[1], mod, captures, memo)
    elseif head === :call && !isempty(args) || head === :. && length(args) == 2
        name = _symbol_name(args[1])
        name !== nothing && _writing_name(name) && return true
    end
    _any_of(a -> _may_store(a, mod, captures, memo), args)
end
# The code a macro call stands for. Where it cannot be told, as for a macro that
# evaluates code while it is read in a generator, it may write into each of its
# arguments, as a call named with `!` does. Expanded once: a second expansion has
# other names for its locals.
function _macro_code(mod::Module, ex::Expr, memo)
    get!(memo.expanded, ex) do
        code = try
            macroexpand(mod, ex)
        catch
            nothing
        end
        code === nothing || Meta.isexpr(code, :macrocall) ?
            Expr(:call, GlobalRef(@__MODULE__, :_unexpanded!), ex.args[3:end]...) : code
    end
end
_unexpanded!(@nospecialize(arguments...)) = Base.inferencebarrier(nothing)
_stores_into(target) = Meta.isexpr(target, :tuple) ? _any_of(_stores_into, target.args) :
    Meta.isexpr(target, (:ref, :.))
_named_macro(m) = m isa Symbol ? m : m isa GlobalRef ? m.name :
    Meta.isexpr(m, :., 2) && m.args[2] isa QuoteNode ? m.args[2].value : :unknown
_symbol_name(head) = head isa Symbol ? head : head isa GlobalRef ? head.name :
    Meta.isexpr(head, :., 2) && head.args[2] isa QuoteNode && head.args[2].value isa Symbol ?
    head.args[2].value : nothing

# Whether what `ex` names or is can be called with a store: `bump` in
# `foreach(bump, rows)`, in `g = bump`, or at the head of a call.
function _value_may_store(ex, mod::Module, captures, memo)
    f = ex isa Symbol && captures isa NamedTuple && haskey(captures, ex) ? getfield(captures, ex) :
        ex isa Union{Function,_KernelSourceOp} ? ex : _named_callee(mod, ex)
    _callable_may_store(f, memo)
end
_callable_may_store(@nospecialize(f), memo) = f isa Union{Function,_KernelSourceOp} && _function_may_store(f, memo) ||
    !(f isa _KernelSourceOp) && (_type_may_store(typeof(f), memo) || _holds_writer(f, memo))
# Whether a value of type `T` is or holds a function that can store: `(; bump)`,
# `Base.Fix2(bump, 1.0)`. A prepared kernel holds its own and writes nothing.
Base.@nospecializeinfer function _type_may_store(@nospecialize(T), memo, depth::Int = 0)
    # `f = flag ? bump : total`.
    T isa Union && return _type_may_store(T.a, memo, depth) || _type_may_store(T.b, memo, depth)
    T isa DataType && isconcretetype(T) && !(T <: Union{Number,AbstractString,AbstractArray,Symbol,Module,Type}) ||
        return false
    _plain_function(T) && return _function_may_store(T.instance, memo)
    depth < 4 && !startswith(String(nameof(_module_root(parentmodule(T)))), "ReactiveKernels") &&
        _any_of(F -> _type_may_store(F, memo, depth + 1), fieldtypes(T))
end

# Whether a value of type `T` may hold a function that the type does not name, as a
# `Vector{Function}` may. `count`: 1 for a closure too, whose type does not say what
# it does, and 2 for any function.
Base.@nospecializeinfer function _may_hide_function(@nospecialize(T), count::Int = 0, depth::Int = 0)
    T isa Type || return true
    T === Union{} && return false
    T === Any && return true
    T isa Union && return _may_hide_function(T.a, count, depth) || _may_hide_function(T.b, count, depth)
    T <: Union{Number,AbstractString,Symbol,Module,Type} && return false
    T <: Function && count > 0 && (count == 2 || !_global_function(T)) && return true
    T <: AbstractArray && return depth < 4 && _may_hide_function(eltype(T), count, depth + 1)
    isconcretetype(T) || return T <: Union{Tuple,NamedTuple} || typeintersect(T, Function) !== Union{}
    depth < 4 && _any_of(F -> _may_hide_function(F, count, depth + 1), fieldtypes(T))
end
# Whether a value that is there already is or holds a function that can store, such as
# `Function[bump]` or `(; table = [bump])`. After `left` parts it is taken to.
_holds_writer(@nospecialize(v), memo) = _holds_writer(v, memo, Ref(1000), 0)
function _holds_writer(@nospecialize(v), memo, left::Base.RefValue{Int}, depth::Int)
    v isa Function && _function_may_store(v, memo) && return true
    T = typeof(v)
    depth < 4 && _may_hide_function(T, 2) &&
        !startswith(String(nameof(_module_root(parentmodule(T)))), "ReactiveKernels") || return false
    holds(@nospecialize(part)) = (left[] -= 1) < 0 || _holds_writer(part, memo, left, depth + 1)
    v isa Array && return _any_of(k -> isassigned(v, k) && holds(v[k]), 1:length(v))
    # Not `values(v)`, which other packages extend for their dictionaries.
    v isa Dict && return _any_of(p -> holds(p.second), v)
    v isa IdDict && return _any_of(p -> holds(p.second), v)
    _any_of(k -> isdefined(v, k) && holds(getfield(v, k)), 1:nfields(v))
end

# Every function reached is noted, `false` until a store is found. Where one is,
# what the others were noted as rests on an unfinished answer and is dropped.
function _function_may_store(@nospecialize(f), memo)
    f === (!) && return false
    haskey(memo.stores, f) && return memo.stores[f]::Bool
    before = memo.visited
    visited = memo.visited = something(before, Any[])
    memo.stores[f] = false
    push!(visited, f)
    found = if f isa _KernelSourceOp
        source = getfield(f, :source)
        source isa Expr && _may_store(source, _kernel_endpoint_source_module(f), _operation_captures(f), memo)
    else
        # A definition without a record tells by the name alone.
        _writing_name(_nameof(f)) ||
            _any_of(r -> _may_store(r[2], r[3], r[4], memo) || _any_of(p -> _may_store(p, r[3], r[4], memo), r[1]),
                    _known_sources(f, memo))
    end
    memo.stores[f] = found
    if before === nothing
        memo.visited = nothing
        found && _each(g -> memo.stores[g]::Bool || delete!(memo.stores, g), visited)
    end
    found
end

# --- the rewrite of a plan --------------------------------------------------

"""
    _owned_inputs(p::Plan; bound = (), once = true, inputs = true) -> Plan

`p` with each operation that may write into one of its inputs given a copy of
that input (see the file header), also in the cells of its plates and scans.
Returns `p` itself when there is none. The graph is unchanged. Throws where the
code of an operation shows that it does write into one.

An input needs no copy where its recipe makes a new array that only this
operation reads: the array is the operation's own already. That holds where both
run `once` per call, so not in a cell, whose shared work moves out of its loop,
and not for a value of the `bound` ports alone, which is computed once at
preparation. With `inputs = false` a statement's write into an input of `p` itself
stays, for `cpp_source` to refuse.
"""
function _owned_inputs(p::Plan; bound = (), once::Bool = true, inputs::Bool = true,
                       memo = _StoreMemo(), have_types = nothing)
    changed = nothing
    types = nothing
    given = something(have_types, _tuple(valtype(v) for v in p.have))
    # A function among the inputs may be called wherever it is read, and one that a
    # statement gives wherever another reads the value that holds it.
    called, outer = _any_of(T -> _type_may_store(T, memo), given), memo.loose
    holding = Set{ValueId}()
    outer && _each(((v, T),) -> _may_hide_function(T, 2) && push!(holding, canon_id(p.graph, v.id)), _zip(p.have, given))
    for (index, r) in enumerate(p.recipes)
        reads = !isempty(holding) && _any_of(v -> canon_id(p.graph, v.id) in holding, r.inputs)
        # A cell's inputs have no types here.
        memo.loose = reads || called
        op, own = _owned_cells(r.op, memo), r
        memo.loose = reads
        source = r.op isa _KernelSourceOp ? r.source isa Union{Expr,Symbol} : _direct_function(r) !== nothing
        if op !== r.op
            own = Recipe(r.id, r.inputs, r.outputs, op, r.cost, r.cse_key, r.effectful, r.source)
        elseif !r.effectful && (_operation_may_store(r, memo) || (called || reads) && source)
            types === nothing && (types = _nonalloc_value_types(p, given))
            memo.met = false
            own = _owned_recipe(p, r, _input_types(p, r, types), bound, once, memo; inputs)
            for v in r.outputs
                id = canon_id(p.graph, v.id)
                T = get(types, id, Any)
                # What a closure does that is made here, its type does not say.
                hides = memo.met && _may_hide_function(T, 1)
                hides && (types[id] = _unnamed_function(T))
                (hides || _type_may_store(T, memo)) && push!(holding, id)
            end
        end
        memo.loose = outer
        own === r && continue
        changed === nothing && (changed = copy(p.recipes))
        changed[index] = own
    end
    changed === nothing && return p
    by_id = _dict_from(Dict{Any,Any}, (r.id, r) for r in changed)
    producer = copy(p.producer)
    for (cid, old) in p.producer
        producer[cid] = get(by_id, old.id, old)::Recipe
    end
    Plan(p.graph, p.have, p.want, changed, producer, p.cost,
         _replaced(p.candidates, by_id), p.checks)
end

function _replaced(recipes, by_id)
    list = copy(recipes)
    for (k, r) in pairs(list)
        list[k] = get(by_id, r.id, r)::Recipe
    end
    list
end
_input_types(p::Plan, r::Recipe, types) = Any[get(types, canon_id(p.graph, v.id), Any) for v in r.inputs]
# The ports of a preparation's `bound` option.
Base.@nospecializeinfer _bound_values(@nospecialize(bound)) =
    bound === () ? Value[] : first(_partial_bound_pairs(bound))

# `f` for a procedure's steps, over copies of the arguments it writes into: a
# procedure's meaning is by value. The function itself where it writes none.
# `calls` has the types of the arguments for each number of them, and `Copied`
# which of them are copied. It comes first, as the static parameters do of a
# function that Adapt moves to a device.
struct _OwnedFunction{Copied,F} <: Function
    f::F
end
function _owned_function(@nospecialize(f), calls)
    memo = _StoreMemo()
    copied = Any[]
    for types in calls
        written = _stored_positions(f, types, memo)
        push!(copied, _tuple(k in written for k in eachindex(types)))
    end
    _any_of(any, copied) ? _OwnedFunction{_tuple(copied),typeof(f)}(f) : f
end
@inline (owned::_OwnedFunction)(arguments::Vararg{Any,N}) where {N} = owned.f(_own_arguments(owned, arguments...)...)
@generated function _own_arguments(::_OwnedFunction{Copied}, arguments::Vararg{Any,N}) where {Copied,N}
    k = findfirst(each -> length(each) == N, Copied)
    Expr(:block, Expr(:meta, :inline), Expr(:tuple, (k === nothing || Copied[k][i] ? :(_owned_copy(arguments[$i])) :
                                                     :(arguments[$i]) for i in 1:N)...))
end
function _stored_positions(@nospecialize(f), types::Vector{Any}, memo)
    f isa Function && _function_may_store(f, memo) ? _written_positions(f, types, memo) : Int[]
end
# A default of a kernel's argument, `s = bump(x)`: the function `f` of the arguments
# before it, whose text is `source`. A call fills it before the prepared program runs,
# or a recipe of the caller does, so it copies what it may write into by itself.
function _kernel_default(@nospecialize(f), source::Expr, mod::Module)
    memo, names, value = _StoreMemo(), _push_each!(Symbol[], source.args[1].args), source.args[2]
    record = _source_record(f)
    captures = record !== nothing ? _source_captures(record) : _kernel_captures(f, source)
    _may_store(value, mod, captures, memo) || return f
    _refuse_written_names(value, names, mod, captures)
    written = _written_arguments(value, names, mod, captures, memo)
    isempty(written) ? f : _OwnedFunction{(_tuple(n in written for n in names),),typeof(f)}(f)
end

# A plate in a branch, loop or function becomes a dotted call, with no cell
# plan of its own. What it may write into is copied inside its lambda, so that each
# evaluation reads the original array, whether captured or supplied as a Ref. A let binding keeps
# a reassigned name local to the cell, even when it names a captured variable.
function _owned_deferred_cell(cell, mod, locals)
    signature, body = cell.args
    memo = _StoreMemo()
    _may_store(body, mod, (;), memo) || return cell
    names = _kernel_free_ports(body, _kernel_assignment_names!(copy(locals), signature))
    written = _written_arguments(body, names, mod, (;), memo)
    isempty(written) && return cell
    _refuse_written_names(body, names, mod, (;))
    copies = Expr(:block, (Expr(:(=), n, _owned_argument(n)) for n in names if n in written)...)
    Expr(:->, signature, Expr(:let, copies, body))
end

# Default providers and deferred cells are read before argument types are known.
function _written_arguments(value, names, mod, captures, memo)
    types = Any[Any for _ in names]
    env = _symbol_dict(_Storage, (n, _parameter_storage(n, Any)) for n in names)
    w = first(_read_loosely(memo.loose, memo) do loose
        reader = _store_reader(mod, captures, copy(env), memo)
        loose && _loosen!(reader)
        reader, _used_anywhere!(reader, _read_stores!(reader, value))
    end::Tuple{_StoreReader,_Storage})
    _written_names(w, names, types)
end
# The names whose storage the value of `value` may be or hold.
_shared_names(value, names, types::Vector{Any}, mod, captures, memo) =
    _names_in(_value_storage(value, names, types, mod, captures, memo), names)
_value_storage(value, names, types::Vector{Any}, mod, captures, memo) = last(_read_loosely(memo.loose, memo) do loose
    reader = _store_reader(mod, captures, _symbol_dict(_Storage,
        (n, _parameter_storage(n, _parameter_type(T))) for (n, T) in _zip(names, types)), memo)
    loose && _loosen!(reader)
    reader, _used_anywhere!(reader, _read_stores!(reader, value))
end::Tuple{_StoreReader,_Storage})
_names_in(s::_Storage, names) = Symbol[n for n in names if _any_of(k -> (n::Symbol, k) in s.own || (n::Symbol, k) in s.held, 0:1)]
# The same for a recipe: the positions of its inputs.
function _shared_positions(r::Recipe, memo)
    all(v -> _holds_no_array(valtype(v)), r.outputs) && return Int[]
    names, s = _result_storage(r, memo)
    names === nothing && return collect(eachindex(r.inputs))
    found = _names_in(s, names)
    Int[k for (k, n) in enumerate(names) if n in found]
end
# The names of its inputs, and the storage of its value over them. No names where it has no
# source to read.
function _result_storage(r::Recipe, memo)
    f = _direct_function(r)
    unread = nothing, _unnamed(Any)
    if f === nothing
        r.op isa _KernelSourceOp && r.source isa Union{Expr,Symbol} || return unread
        names = _recipe_source_names(r)
        length(names) == length(r.inputs) || return unread
        mod, captures = _kernel_endpoint_source_module(r.op), _operation_captures(r.op)
        names, _value_storage(r.source, names, Any[valtype(v) for v in r.inputs], mod, captures, memo)
    else
        names = Symbol[Symbol("#", k) for k in eachindex(r.inputs)]
        names, last(_read_loosely(memo.loose, memo) do loose
            reader = _store_reader(@__MODULE__, (;), _symbol_dict(_Storage, (n, _parameter_storage(n, Any)) for n in names), memo)
            loose && _loosen!(reader)
            reader, _read_known_call!(reader, f, _read_arguments!(reader, Any[n for n in names]), _name_of_call(r), _NO_PLACES)
        end::Tuple{_StoreReader,_Storage})
    end
end
# Read as a call in a source is, with the functions among the arguments.
function _written_positions(@nospecialize(f), types::Vector{Any}, memo, name = nothing)
    names = Symbol[Symbol("#", k) for k in eachindex(types)]
    env = _symbol_dict(_Storage, (n, _parameter_storage(n, _parameter_type(T))) for (n, T) in _zip(names, types))
    w = first(_read_loosely(memo.loose, memo) do loose
        reader = _store_reader(@__MODULE__, (;), copy(env), memo)
        loose && _loosen!(reader)
        reader, _read_known_call!(reader, f, _read_arguments!(reader, Any[n for n in names]), name, _NO_PLACES)
    end::Tuple{_StoreReader,_Storage})
    memo.met |= w.loose || w.makes
    Int[k for (k, T) in enumerate(types) if _writes_into(w, names[k], T)]
end
# Whether `_owned_copy` of a value of type `T` may be another object.
_copies(@nospecialize(T)) = !_holds_no_array(T) &&
    !(T isa DataType && ismutabletype(T) && !(T <: AbstractArray))

_writes_into(w::_StoreReader, name::Symbol, @nospecialize(T)) = _copies(T) && (w.memo.shown ?
    (T === Any || _is_array(T)) && (name, 0) in w.written || !_may_hold_state(T) && (name, 1) in w.written :
    (name, 0) in w.written || (name, 1) in w.written)
# Whether a value of type `T` may hold a mutable object that is no array, such as a random
# number generator, whose state a call is meant to change.
function _may_hold_state(@nospecialize(T), depth::Int = 0)
    T isa Union && return _may_hold_state(T.a, depth) || _may_hold_state(T.b, depth)
    T isa Type && T !== Union{} || return true
    _holds_no_array(T) && return false
    T <: AbstractArray && return depth > 4 || _may_hold_state(eltype(T), depth + 1)
    T isa DataType && isconcretetype(T) && !ismutabletype(T) && depth <= 4 || return true
    _any_of(F -> _may_hold_state(F, depth + 1), fieldtypes(T))
end

# A plate or scan whose cells write into their inputs, over a cell kernel that
# does not.
_owned_cells(@nospecialize(op), memo) = op
Base.@nospecializeinfer function _owned_cells(@nospecialize(op::_AuthoredPlateOp), memo)
    kernel = _owned_cell_kernel(getfield(op, :kernel), memo)
    kernel === getfield(op, :kernel) ? op :
        _authored_plate_op(kernel, (typeof(op)::DataType).parameters[2], op.axis_checks)
end
function _owned_cells(op::_AuthoredPlateCellOp, memo)
    plate = _owned_cells(op.plate, memo)
    plate === op.plate ? op :
        _AuthoredPlateCellOp(plate, op.locality, op.rows, op.partitioned, op.plan, op.plan_constant)
end
function _owned_cells(op::_AuthoredScanOp{K,A,I,H}, memo) where {K,A,I,H}
    kernel = _as_inner_program(_owned_cell_kernel, op.kernel, memo)
    kernel === op.kernel ? op : _AuthoredScanOp{typeof(kernel),A,I,H}(kernel)
end
Base.@nospecializeinfer function _owned_cell_kernel(@nospecialize(kernel), memo)
    plan = getfield(kernel, :plan)
    plan isa Plan || return kernel
    owned = _owned_inputs(plan; once = false, memo)
    owned === plan ? kernel : _prepare(owned, _lower_with_ops(owned; inline_embedded = false)...)
end

# The function a recipe calls directly, or `nothing` for a captured source. Another
# object that is called is one only where its name says that it writes.
function _direct_function(r::Recipe)
    op = r.op
    op isa Function && return op isa _KernelSource ? nothing : op
    name = op isa _KernelSourceOp ? nothing : _name_of_call(r)
    name !== nothing && _writing_name(name) ? op : nothing
end

# The name it goes by there.
_name_of_call(r::Recipe) = Meta.isexpr(r.source, :call) ? _symbol_name(r.source.args[1]) : nothing

function _operation_may_store(r::Recipe, memo)
    f = _direct_function(r)
    if f !== nothing
        name = _name_of_call(r)
        return _callable_may_store(f, memo) || name !== nothing && _writing_name(name) && _told_by_name(f, memo)
    end
    r.op isa _KernelSourceOp && r.source isa Union{Expr,Symbol} || return false
    _may_store(r.source, _kernel_endpoint_source_module(r.op), _operation_captures(r.op), memo)
end
function _operation_captures(@nospecialize(op::_KernelSourceOp))
    record = _operation_record(op)
    record === nothing ? (;) : _source_captures(record)
end

# The inputs `r` may write into, and the calls in its source that make an array
# another call there may write into.
function _written_inputs(r::Recipe, types::Vector{Any}, memo)
    f = _direct_function(r)
    f === nothing || return _written_positions(f, types, memo, _name_of_call(r)), Any[]
    names = _recipe_source_names(r)
    length(names) == length(types) || return Int[], Any[]
    made = IdDict{Any,Symbol}()
    w = _read_operation(r.source, names, types, r.op, memo, made)
    written = _written_names(w, names, types)
    Int[k for (k, n) in enumerate(names) if n in written],
        Any[ex for (ex, name) in made if (name, 0) in w.written || (name, 1) in w.written]
end
# Reads `ex`, the source of `op` or a part of it, whose inputs go by `names`.
function _read_operation(ex, names, types::Vector{Any}, @nospecialize(op::_KernelSourceOp), memo, made = nothing)
    env = _symbol_dict(_Storage, (n, _parameter_storage(n, T)) for (n, T) in _zip(names, types))
    w = first(_read_loosely(memo.loose, memo) do loose
        reader = _store_reader(_kernel_endpoint_source_module(op), _operation_captures(op), copy(env), memo, made)
        loose && _loosen!(reader)
        reader, _used_anywhere!(reader, _read_stores!(reader, ex))
    end::Tuple{_StoreReader,_Storage})
    memo.met |= w.loose || w.makes
    w
end
_written_names(w::_StoreReader, names, types::Vector{Any}) =
    _push_each!(Set{Symbol}(), n for (n, T) in _zip(names, types) if _writes_into(w, n, T))

# --- the refusal ------------------------------------------------------------

# A kernel is a formula, so a call in it must not write into what the kernel was given or
# another statement computed (CONTRIBUTING.md, "Pure kernels and generated writes"). Refused
# is a write that the code proves, on one of its paths: `x[i] = v` or `x .= v` in the source
# of a `@traceable` function, or an array by its type that is handed to a function `f!`. What
# a call may write into otherwise gets a copy, and so does a value that may hold a generator
# (`_may_hold_state`).
function _refuse_writes(p::Plan, r::Recipe, types::Vector{Any}, inputs::Bool)
    memo = _StoreMemo(; shown = true)
    written, _ = _written_inputs(r, types, memo)
    isempty(written) && return
    names = _recipe_source_names(r)
    f = _direct_function(r)
    ex = f === nothing ? r.source : Expr(:call, something(_name_of_call(r), _nameof(f isa Union{Function,Type} ? f : typeof(f))), names...)
    for k in written
        found = _from_row(p, r.inputs[k], names[k], memo)
        # One made in the same statement, or by a part that `p` does not hold.
        found === nothing && continue
        value, name = found
        startswith(String(value.name), _LIFTED) && continue
        given = _any_of(v -> canon_id(p.graph, v.id) == canon_id(p.graph, value.id), p.have)
        (given ? !inputs : _made_for_one(p, value, memo)) && continue
        call = f === nothing ? something(_writing_call(ex,
            part -> names[k] in _written_names(_read_operation(part, names, types, r.op, memo), names, types)), ex) : ex
        for (n, v) in _zip(names, r.inputs)
            call = _with_name(call, n, _as_written(p, v, n))
        end
        throw(ArgumentError(_write_refusal(call, name, given ? "the kernel was given" : "another statement computes", valtype(value))))
    end
end
# The same for a default or a deferred cell, which are read where the kernel is defined.
function _refuse_written_names(ex, names, mod, captures)
    memo = _StoreMemo(; shown = true)
    written(part) = _written_arguments(part, names, mod, captures, memo)
    for name in names
        name in written(ex) || continue
        call = something(_writing_call(ex, part -> name in written(part)), ex)
        throw(ArgumentError(_write_refusal(call, name, "the kernel was given", Any)))
    end
end
const _LIFTED = "##cell_invariant#"
# The recipe of a part of a row's source that authoring has moved out of the row, or `nothing`.
function _lifted_from(p::Plan, v)
    startswith(String(v.name), _LIFTED) || return nothing
    r = get(p.producer, canon_id(p.graph, v.id), nothing)
    r isa Recipe && length(r.outputs) == 1 ? r : nothing
end
# The value that `v` is or is a view of, and its name in the source, where `v` is `name`. What a
# row takes out of its loop, `copy(x)` of `f(copy(x), yi)`, was written in the call: `nothing`
# where that makes a new array.
function _from_row(p::Plan, v, name::Symbol, memo)
    r = _lifted_from(p, v)
    r === nothing && return v, name
    kept = _inputs_kept(r, memo)
    isempty(kept) ? nothing : _from_row(p, r.inputs[first(kept)], _recipe_source_names(r)[first(kept)], memo)
end
# `v`, called `name`, as the source of the row has it.
function _as_written(p::Plan, v, name::Symbol)
    r = _lifted_from(p, v)
    r !== nothing && r.source isa Union{Expr,Symbol} || return name
    ex = r.source
    for (n, part) in _zip(_recipe_source_names(r), r.inputs)
        ex = _with_name(ex, n, _as_written(p, part, n))
    end
    ex
end
# The positions of the inputs that the result of `r` is or is a view of, as its code proves.
function _inputs_kept(r::Recipe, memo)
    names, s = _result_storage(r, memo)
    names === nothing ? Int[] : Int[k for (k, n) in enumerate(names) if (n, 0) in s.own]
end
# Whether `v` is an array that is made for one call alone, or a view of one.
function _made_for_one(p::Plan, v, memo)
    id = canon_id(p.graph, v.id)
    made = get(p.producer, id, nothing)
    made isa Recipe && length(made.outputs) == 1 && _read_by_one(p, id) &&
        !_any_of(u -> canon_id(p.graph, u.id) == id, p.have) &&
        _all_of(k -> _made_for_one(p, made.inputs[k], memo), _inputs_kept(made, memo))
end
# Whether nothing but one input of one recipe reads the value `id`.
_read_by_one(p::Plan, id) = _sum_of(q -> _sum_of(v -> canon_id(p.graph, v.id) == id, q.inputs), p.recipes) == 1 &&
    !_any_of(v -> canon_id(p.graph, v.id) == id, p.want)
# The innermost call in `ex` of which `writes(call)` holds, or `nothing`.
function _writing_call(ex, writes)
    ex isa Expr || return nothing
    for a in ex.args
        inner = _writing_call(a, writes)
        inner === nothing || return inner
    end
    _symbol_in(ex.head, (:call, :.)) && writes(ex)::Bool ? ex : nothing
end
function _write_refusal(ex, name::Symbol, whose::String, @nospecialize(T))
    shown(part) = replace(string(_display_expr(part)), r"var\"#*([^#\"]+)[^\"]*\"" => s"\1", r"^#+([^#]+)#.*" => s"\1")
    called = Meta.isexpr(ex, (:call, :.)) ? _symbol_name(ex.args[1]) : nothing
    # A copy of a list still holds its arrays.
    made = Expr(:call, _is_array(T) && !_holds_no_array(eltype(T)) ||
                       T isa Type && !(T <: AbstractArray) && T !== Any ? :deepcopy : :copy, name)
    string("@kernel: `", shown(ex), "` writes into `", shown(name), "`, which ", whose,
           ". The statements of a kernel are pure: a call must not change a value that others read. ",
           called !== nothing && _name_count(ex, name) == 1 ?
               string("Pass a copy in the same statement, `", shown(_with_name(ex, name, made)), "`") :
               string("Write into a copy made in the same statement, `", shown(made), "`"),
           called === nothing ? "." : string(", or have `", called, "` return a new array."))
end
# `ex` with `value` for the name `name`. `f(; name)` becomes `f(; name = value)`.
_with_name(ex, name::Symbol, value) = ex === name ? value : !(ex isa Expr) || _symbol_in(ex.head, (:quote, :inert)) ? ex :
    Expr(ex.head, (ex.head === :parameters && a === name && value !== name ? Expr(:kw, name, value) :
                   ex.head === :kw && k == 1 ? a : _with_name(a, name, value) for (k, a) in enumerate(ex.args))...)

# Of `sites`, calls that make an array for another call to write into, those that
# a later pass may split off to run once for all calls or cells: operands
# (`_kernel_split_children`) over inputs that are the same for all of these. In a
# cell, any input may be.
function _split_sites(p::Plan, r::Recipe, sites::Vector{Any}, bound, once::Bool)
    (isempty(sites) || once && isempty(bound)) && return Any[]
    names = _recipe_source_names(r)
    fixed = _push_each!(Set{Symbol}(), names)
    if once
        ids = _push_each!(Set{ValueId}(), canon_id(p.graph, v.id) for v in bound)
        filter!(n -> !_reads_live(p, ValueId[canon_id(p.graph, r.inputs[findfirst(==(n), names)].id)], ids), fixed)
    end
    _split_sites!(Any[], r.source, sites, _push_each!(Set{Symbol}(), names), fixed)
end
function _split_sites!(found, ex, sites, names::Set{Symbol}, fixed::Set{Symbol})
    ex = _kernel_branch_unwrap(ex)
    ex isa Expr || return found
    for part in (_symbol_in(ex.head, (:if, :elseif, :&&, :||)) ? ex.args : _kernel_split_children(ex))
        if part isa Expr && _any_of(site -> site === part, sites)
            reads = try
                _kernel_free_ports(part, names)
            catch err
                err isa ArgumentError || rethrow()
                fixed
            end
            !isempty(reads) && issubset(reads, fixed) && push!(found, part)
        end
        _split_sites!(found, part, sites, names, fixed)
    end
    found
end

# Whether input `k` of `r` is an array made for `r` alone, on every call.
function _owned_value(p::Plan, r::Recipe, k::Int, bound)
    g = p.graph
    id = canon_id(g, r.inputs[k].id)
    _sum_of(v -> canon_id(g, v.id) == id, r.inputs) == 1 || return false
    _any_of(v -> canon_id(g, v.id) == id, p.have) && return false
    _any_of(v -> canon_id(g, v.id) == id, p.want) && return false
    for q in p.recipes
        q !== r && _any_of(v -> canon_id(g, v.id) == id, q.inputs) && return false
    end
    producer = get(p.producer, id, nothing)
    producer isa Recipe && length(producer.outputs) == 1 && _makes_new_array(producer) || return false
    fixed = _push_each!(Set{ValueId}(), canon_id(g, v.id) for v in bound)
    # A recipe without inputs runs once at preparation where data are bound.
    isempty(fixed) || _reads_live(p, ValueId[canon_id(g, v.id) for v in producer.inputs], fixed)
end
_makes_new_array(r::Recipe) = _holds_no_array(eltype(valtype(only(r.outputs)))) &&
    _makes_new_container(r, v -> _spreads(valtype(v)))
# The same of the array alone: what it holds can still be arrays of others. `spreads`
# says of an input whether a dotted call goes through its elements.
function _makes_new_container(r::Recipe, @nospecialize(spreads))
    f = _direct_function(r)
    if f === nothing
        r.op isa _KernelSourceOp && r.source isa Expr || return false
        source = r.source
        Meta.isexpr(source, :comprehension) && return true
        operands = _dotted_operands(source)
        if operands !== nothing
            names = _recipe_source_names(r)
            arrays = Symbol[n for (n, v) in _zip(names, r.inputs) if spreads(v)::Bool]
            return _spreads_over(operands, arrays)
        end
        Meta.isexpr(source, :call) || return false
        head = source.args[1]
        f = _named_callee(_kernel_endpoint_source_module(r.op), head)
        f === repeat && return _repeat_counted(r, source)
        n = length(source.args) - 1
    else
        n = length(r.inputs)
        f === repeat && return n >= 2
    end
    f isa Function && _julia_function(f) && (_symbol_in(_nameof(f), _NEW) || _symbol_in(_nameof(f), _COPYING)) &&
        (n >= 2 || !(f === (+) || f === (*) || f === permutedims))
end
# When repeat makes an intermediate array, check the count before letting its only consumer write in place.
function _repeat_counted(r::Recipe, source::Expr)
    args = source.args[2:end]
    _any_of(a -> Meta.isexpr(a, (:parameters, :kw, :...)), args) || return length(args) >= 2
    names = _recipe_source_names(r)
    env = _symbol_dict(_Storage, (n, _unnamed(valtype(v))) for (n, v) in _zip(names, r.inputs))
    w = _store_reader(_kernel_endpoint_source_module(r.op), _operation_captures(r.op), env, _StoreMemo())
    a = _read_arguments!(w, args)
    _repeat_counted(Any[_argument_type(s.type) for s in a.values], _positional(a), a.splat, a.names)
end
# The arguments of a dotted call, or `nothing`, and whether one of them is an
# array by its name or is a dotted call over one.
_dotted_operands(ex) = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple) ? ex.args[2].args :
    Meta.isexpr(ex, :call) && ex.args[1] isa Symbol && startswith(String(ex.args[1]), ".") ? ex.args[2:end] : nothing
_spreads_over(operands, arrays::Vector{Symbol}) = _any_of(operands) do a
    a isa Symbol && return a in arrays
    inner = _dotted_operands(a)
    inner !== nothing && _spreads_over(inner, arrays)
end
# Whether one of the values `queue` is a HAVE that is not bound, or reads one
# through any chain of recipes.
function _reads_live(p::Plan, queue::Vector{ValueId}, bound::Set{ValueId})
    g = p.graph
    live = _push_each!(Set{ValueId}(), canon_id(g, v.id) for v in p.have)
    setdiff!(live, bound)
    seen = Set{ValueId}()
    while !isempty(queue)
        id = pop!(queue)
        id in seen && continue
        push!(seen, id)
        id in live && return true
        q = get(p.producer, id, nothing)
        q isa Recipe && _push_each!(queue, canon_id(g, v.id) for v in q.inputs)
    end
    false
end

# `r` over a copy of each input in `written`, with each expression in `sites` kept
# in its call.
function _owned_recipe(p::Plan, r::Recipe, types::Vector{Any}, bound, once::Bool, memo; inputs::Bool = true)
    source = _owned_operations(r.source, memo)
    if source !== r.source
        _refuse_writes(p, r, types, inputs)
        pure = Recipe(r.id, r.inputs, r.outputs, r.op, r.cost, r.cse_key, r.effectful, source)
        own = _owned_by_source(pure, _copied_values(p, pure, _written_inputs(pure, types, memo)..., bound, once; inputs)..., types, memo)
        own === nothing || return own
    end
    written, sites = _written_inputs(r, types, memo)
    source !== r.source || isempty(written) || _refuse_writes(p, r, types, inputs)
    written, sites = _copied_values(p, r, written, sites, bound, once; inputs)
    isempty(written) && isempty(sites) && return r
    own = _owned_by_source(r, written, sites, types, memo)
    own === nothing ? _owned_by_call(r, written) : own
end
# Which inputs of `r` are to be copied, and which calls in its source make an
# array that has to stay in the call it is made for: of those that `_written_inputs` gives.
function _copied_values(p::Plan, r::Recipe, written::Vector{Int}, sites::Vector{Any}, bound, once::Bool; inputs::Bool = true)
    given(k) = _any_of(v -> canon_id(p.graph, v.id) == canon_id(p.graph, r.inputs[k].id), p.have)
    inputs || filter!(!given, written)
    once && filter!(k -> !_owned_value(p, r, k, bound), written)
    written, _split_sites(p, r, sites, bound, once)
end
# The same by the source of `r`, or `nothing` where that is not to be compiled
# here, such as one with a generator.
function _owned_by_source(r::Recipe, written::Vector{Int}, sites::Vector{Any}, types::Vector{Any}, memo)
    r.op isa _KernelSourceOp && _is_source(r.op) || return nothing
    names = _push_each!(Symbol[], _recipe_source_names(r))
    allunique(names) || return nothing
    op, body = _owned_operation(r.op, _marked_sites(r.source, sites), names, names[written], types, memo)
    op === nothing ? nothing : Recipe(r.id, r.inputs, r.outputs, op, r.cost, r.cse_key, r.effectful, body)
end
# The same by a call of the operation as it is on the copies: by its name, which
# later passes read, or a captured one.
function _owned_by_call(r::Recipe, written::Vector{Int})
    names = Symbol[isempty(String(v.name)) ? Symbol(:input_, k) : v.name for (k, v) in enumerate(r.inputs)]
    allunique(names) || (names = Symbol[Symbol(:input_, k) for k in eachindex(names)])
    named = _global_name(r.op)
    body = Expr(:call, something(named, :owned_operation),
                (k in written ? _owned_argument(n) : n for (k, n) in enumerate(names))...)
    token = r.op isa _KernelSourceOp ? kernel_sourceop_token(r.op) : Symbol(:owned_, r.id)
    op = _partial_source_op(token, :_owned, names, body, @__MODULE__;
                            captures = named === nothing ? (; owned_operation = _with_source(r.op, r.source)) : (;))
    Recipe(r.id, r.inputs, r.outputs, op, r.cost, r.cse_key, r.effectful, body)
end
# `op` with the source of its recipe, which readers of a recorded source need.
_with_source(@nospecialize(op), source) = op
_with_source(@nospecialize(op::_KernelSourceOp), source::Expr) = getfield(op, :source) isa Expr ? op :
    _KernelSourceOp(Val(op.token), Val(op.form), op.f, op.ignored_throws, op.call_identity, op.mod, source)
# The operation that the step `r` calls on copies, with the source `r` had before
# (`_owned_by_call`), or `nothing`.
function _called_on_copies(@nospecialize(r))
    Meta.isexpr(r.source, :call) && r.source.args[1] === :owned_operation && r.op isa _KernelSourceOp || return nothing
    record = _source_record(r.op.f)
    op = record === nothing ? nothing : get(_source_captures(record), :owned_operation, nothing)
    op isa _KernelSourceOp && op.source isa Expr && op.mod isa Module ? op : nothing
end
_before_copies(r::Recipe, @nospecialize(op::_KernelSourceOp)) =
    Recipe(r.id, r.inputs, r.outputs, op, r.cost, r.cse_key, r.effectful, op.source)
# Recompile only a whole authored call. A split with precomputed operands can
# still have a source record for its captures, but its arguments have changed.
function _is_source(@nospecialize(op::_KernelSourceOp))
    getfield(op, :ignored_throws) === nothing && return false
    f = getfield(op, :f)
    while f isa Union{_KernelBranch,_KernelSplit,_KernelReduction,_KernelGatherMap}
        f = getfield(f, :call)
    end
    f isa _KernelSource
end
# The operation of `source`, that of `op`, over copies of `written` among its
# inputs `names`, and its own source.
function _owned_operation(@nospecialize(op::_KernelSourceOp), source, names::Vector{Symbol},
                          written::Vector{Symbol}, types::Vector{Any}, memo)
    body = _owned_source(source, written,
        (ex, own::Vector{Symbol}) -> (found = _written_names(_read_operation(ex, names, types, op, memo), names, types);
                      filter(in(found), own)))
    _source_op_like(op, names, body), body
end

# `ex` with each kernel operation in it over copies of what it writes into. A
# kernel that is called in a branch, a loop or a closure brings its operations
# there, and each of them reads its inputs as they were computed, on every call.
# Authoring does this too, for a source that only Julia itself can compile.
function _owned_operations(@nospecialize(ex), memo)
    ex isa Expr || return ex
    args = Any[_owned_operations(a, memo) for a in ex.args]
    if ex.head === :call && args[1] isa QuoteNode
        f, n = args[1].value, length(args) - 1
        if f isa Union{Function,_KernelSourceOp} && _function_may_store(f, memo)
            own, written = get!(() -> _owned_embedded(f, n, memo), memo.embedded, (f, n))::Tuple{Any,Vector{Int}}
            own === f || (args[1] = QuoteNode(own))
            for k in written
                args[k+1] = _owned_argument(args[k+1])
            end
        end
    end
    _all_of(k -> args[k] === ex.args[k], eachindex(args)) ? ex : Expr(ex.head, args...)
end
# The operation to call in the place of `f`, and the arguments to copy for it.
function _owned_embedded(@nospecialize(f), n::Int, memo)
    types = Any[Any for _ in 1:n]
    f isa Function && return f, _written_positions(f, types, memo)
    records = _operation_records(f, n)
    isempty(records) && return f, Int[]
    parameters, source, _ = only(records)
    names, inner = Symbol[parameters...], _owned_operations(source, memo)
    found = _written_names(_read_operation(inner, names, types, f, memo), names, types)
    inner === source && isempty(found) && return f, Int[]
    if _is_source(f) && allunique(names)
        op, body = _owned_operation(f, inner, names, filter(in(found), names), types, memo)
        # With its source, which readers of this one need.
        op === nothing || return _KernelSourceOp(Val(op.token), Val(op.form), op.f, op.ignored_throws,
                                                 op.call_identity, op.mod, body), Int[]
    end
    f, Int[k for (k, name) in enumerate(names) if name in found]
end
# The operation of `source` over `names` in the forms authoring gives one: with
# its arms (`_KernelBranch`) and with the parts that may read bound data or shared
# values alone (`_KernelSplit`). An arm's own graph is that of `op`, which
# `_plate_arm_plan` gives its copies.
function _source_op_like(@nospecialize(op::_KernelSourceOp), names::Vector{Symbol}, source)
    twin = getfield(op, :ignored_throws)
    mod, captures = _kernel_endpoint_source_module(op), _operation_captures(op)
    part(suffix, names, ex) = _partial_source_op(kernel_sourceop_token(op), suffix, names, ex, mod; captures)
    whole = part(:_owned, names, source)
    whole === nothing && return nothing
    f, ignored = _source_callables(part, names, source, getfield(op, :f), twin === nothing ? nothing : getfield(twin, :f))
    token, form = Val(getfield(whole, :token)), Val(getfield(whole, :form))
    _KernelSourceOp(token, form, f, _KernelSourceOp(token, form, ignored, nothing, nothing, mod), nothing, mod)
end
# The callable of `source` and the one that ignores its throws, for `like` and
# `twin`, or `nothing`. `part` compiles a part of the source.
function _source_callables(part, names::Vector{Symbol}, source, @nospecialize(like), @nospecialize(twin))
    whole = part(:_owned, names, source)
    whole === nothing && return nothing
    call, ignored = _both(whole)
    sides = _kernel_branch_parts(source)
    if sides === nothing
        split = _split_callable(part, names, source, call)
        return something(split, call), ignored
    end
    function reads(ex)
        read = _kernel_free_ports(ex, _push_each!(Set{Symbol}(), names))
        _tuple(k for (k, name) in enumerate(names) if name in read)
    end
    CI = reads(sides[1])
    condition = part(:_owned_condition, Symbol[names[k] for k in CI], sides[1])
    arms = map(((sides[2], :then_arm, :then_spec), (sides[3], :else_arm, :else_spec))) do (ex, arm, spec)
        nested = _kernel_branch_parts(ex) !== nothing
        positions = nested ? _tuple(eachindex(names)) : reads(ex)
        inner(@nospecialize(f)) = f isa _KernelBranch ? getfield(f, arm) : nothing
        graph(@nospecialize(f)) = nested || !(f isa _KernelBranch) || inner(f) isa _KernelBranch ? nothing : getfield(f, spec)
        (; positions, callables = _source_callables(part, Symbol[names[k] for k in positions], ex, inner(like), inner(twin)),
           graphs = (graph(like), graph(twin)))
    end
    condition === nothing || _any_of(a -> a.callables === nothing, arms) && return call, ignored
    branch(k, call) = _KernelBranch(Val(CI), Val(arms[1].positions), Val(arms[2].positions), call, _both(condition)[k],
        arms[1].callables[k], arms[2].callables[k], arms[1].graphs[k], arms[2].graphs[k])
    branch(1, call), branch(2, ignored)
end
_both(@nospecialize(op::_KernelSourceOp)) = getfield(op, :f), getfield(getfield(op, :ignored_throws), :f)
function _split_callable(part, names::Vector{Symbol}, source, @nospecialize(call))
    split = _kernel_split_nodes(source, names)
    split === nothing && return nothing
    piece(suffix, own, kids, ex) =
        part(suffix, _push_each!(names[own], _kernel_split_placeholder(k) for k in kids), ex)
    wholes = Any[piece(:_owned_part, n.own, (), n.expr) for n in split.nodes]
    splits = Any[isempty(n.kids) ? missing : piece(:_owned_split, n.direct, n.kids, n.body) for n in split.nodes]
    root = piece(:_owned_root, split.root.direct, split.root.kids, split.root.body)
    (root === nothing || _any_of(isnothing, wholes) || _any_of(isnothing, splits)) && return nothing
    of(op, k) = op === missing ? nothing : _both(op)[k]
    parts(k) = (wholes = _tuple(of(op, k) for op in wholes), splits = _tuple(of(op, k) for op in splits), root = of(root, k))
    checked = parts(1)
    _KernelSplit(Val(_kernel_split_shape(names, split)), call, checked.wholes, checked.splits, checked.root, parts(2))
end
# The constant that names the function `f`, or `nothing`.
_global_name(@nospecialize(f)) = nothing
function _global_name(@nospecialize(f::Function))
    mod, name = _parentmodule(f), _nameof(f)
    _defined_global(mod, name) === f && isconst(mod, name) ? GlobalRef(mod, name) : nothing
end
_is_owned_copy(ex) = Meta.isexpr(ex, :call, 2) && ex.args[1] isa GlobalRef && ex.args[1].name === :_owned_copy
_has_owned_copy(ex) = ex isa Expr && (_is_owned_copy(ex) || _any_of(_has_owned_copy, ex.args))
_owned_argument(ex) = Expr(:call, GlobalRef(@__MODULE__, :_owned_copy), ex)
_marked_sites(ex, sites) = isempty(sites) || !(ex isa Expr) ? ex :
    _any_of(s -> s === ex, sites) ? Expr(:call, GlobalRef(@__MODULE__, :_owned_here), ex) :
    Expr(ex.head, (_marked_sites(a, sites) for a in ex.args)...)

# `source` with the names in `written` owned. A name read once, as an argument
# of a call that runs once, is copied there; another one at the start. An arm of
# a branch copies what it writes, so a branch that is not taken copies nothing.
function _owned_source(source, written::Vector{Symbol}, writes)
    if Meta.isexpr(source, (:if, :elseif), 3) && isempty(writes(source.args[1], written))
        arm(a) = (own = writes(a, written)::Vector{Symbol}; isempty(own) ? a : _owned_source(a, own, writes))
        return Expr(source.head, source.args[1], arm(source.args[2]), arm(source.args[3]))
    end
    copies = Any[]
    for name in written
        if _name_count(source, name) == 1
            replaced = _own_single_argument(source, name)
            replaced === source || (source = replaced; continue)
        end
        push!(copies, Expr(:(=), name, _owned_argument(name)))
    end
    isempty(copies) ? source : Expr(:block, copies..., (Meta.isexpr(source, :block) ? source.args : (source,))...)
end
_name_count(ex, name::Symbol) = ex === name ? 1 :
    ex isa Expr && !(ex.head === :quote || ex.head === :inert) ? _sum_of(a -> _name_count(a, name), ex.args) : 0
function _own_single_argument(ex, name::Symbol)
    ex isa Expr || return ex    # a line of its own: `ex` keeps its type below
    _symbol_in(ex.head, (:call, :block, :tuple, :kw, :parameters)) || return ex
    args = Any[ex.head === :call && k > 1 && a === name ? _owned_argument(name) : _own_single_argument(a, name)
               for (k, a) in enumerate(ex.args)]
    _all_of(k -> args[k] === ex.args[k], eachindex(args)) ? ex : Expr(ex.head, args...)
end
